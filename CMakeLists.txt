cmake_minimum_required(VERSION 3.20)
project(turing_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optional CPU backend on libllama (third_party/llama.cpp, a pinned submodule): -DTURING_LLAMA=ON builds the Python module
# turing_llama and turing-cpu. Ahead of the options below, so llama.cpp builds with its own flags (no LTO, its visibility).
option(TURING_LLAMA "Build the CPU backend on libllama (third_party/llama.cpp)" OFF)
if (TURING_LLAMA)
    if (NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
        message(FATAL_ERROR "TURING_LLAMA=ON needs the submodule: git submodule update --init third_party/llama.cpp")
    endif()
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # its static libraries go into a Python module
    # A portable build (wheels, images) instead of one for the build machine's CPU (-march=native): ggml's CPU backend in
    # one variant per instruction set (AVX2 ... AMX, armv8.0 ... SME), the best loaded at run time (GGML_BACKEND_DL),
    # all as shared libraries beside turing_llama, found through an $ORIGIN / @loader_path rpath.
    option(TURING_LLAMA_PORTABLE "libllama backend: CPU variants chosen at run time, shared libraries" OFF)
    if (TURING_LLAMA_PORTABLE)
        set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
        set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
        set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
        set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
        if (APPLE)
            set(GGML_OPENMP OFF CACHE BOOL "" FORCE)  # PyTorch's wheel has its own libomp, and two in a process abort
            set(CMAKE_INSTALL_RPATH "@loader_path")
        else()
            set(CMAKE_INSTALL_RPATH "$ORIGIN")
        endif()
        set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)  # no build-machine paths in the libraries
    else()
        set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    endif()
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
    set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")  # ggml refuses KleidiAI on other targets
        set(GGML_CPU_KLEIDIAI ON CACHE BOOL "ARM: KleidiAI kernels")
    endif()
    # Metal (Apple silicon GPU) is opt-in: a CPU backend by default. With it, LlamaOptions::n_gpu_layers says how many
    # layers run on the GPU; 0 keeps everything on the CPU (op offload is then off too, so prompts stay on the CPU).
    option(TURING_LLAMA_METAL "libllama backend: also build ggml's Metal GPU backend" OFF)
    set(GGML_METAL ${TURING_LLAMA_METAL} CACHE BOOL "" FORCE)
    set(GGML_METAL_EMBED_LIBRARY ${TURING_LLAMA_METAL} CACHE BOOL "" FORCE)  # the shaders inside the module, not beside it
    set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)  # libmtmd alone: image input through a model's vision projector (mmproj)
    # Turing's patches to the pinned llama.cpp (third_party/patches, decision CF5), applied once at configure time: a
    # patch that already applies in reverse is in. They also cover its Python converter, so configure before converting.
    file(GLOB TURING_LLAMA_PATCHES "${CMAKE_SOURCE_DIR}/third_party/patches/*.patch")
    list(SORT TURING_LLAMA_PATCHES)
    find_package(Git REQUIRED)
    foreach(patch ${TURING_LLAMA_PATCHES})
        execute_process(COMMAND ${GIT_EXECUTABLE} apply --reverse --check ${patch}
                        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/third_party/llama.cpp RESULT_VARIABLE in OUTPUT_QUIET ERROR_QUIET)
        if (NOT in EQUAL 0)
            execute_process(COMMAND ${GIT_EXECUTABLE} apply ${patch}
                            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/third_party/llama.cpp RESULT_VARIABLE rc)
            if (NOT rc EQUAL 0)
                message(FATAL_ERROR "cannot apply ${patch} to third_party/llama.cpp (is the submodule at the pinned commit?)")
            endif()
            message(STATUS "applied ${patch}")
        endif()
    endforeach()
    add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
    find_package(pybind11 CONFIG REQUIRED)
    if (TURING_LLAMA_PORTABLE)
        # pybind11's -flto=auto off (it adds it unless this is set): a one-file module has nothing to optimize across,
        # and gcc-toolset-14's lto1 crashed linking it in parallel manylinux_2_28 x86_64 builds (3 of 3, emulated)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
    endif()
    pybind11_add_module(turing_llama csrc/cpu/llama_bindings.cpp)
    target_include_directories(turing_llama PRIVATE csrc third_party/llama.cpp/vendor)  # vendor: stb_image
    target_link_libraries(turing_llama PRIVATE llama mtmd ${CMAKE_DL_LIBS})  # dl: dladdr finds the module's directory
    if (TURING_LLAMA_PORTABLE)
        # one file per library (no libllama.so.0 -> .so.0.0.N links, which a wheel cannot hold), all in bin/ with
        # the backends ggml puts there, and every CPU variant built with the module that loads them
        foreach(lib llama mtmd ggml ggml-base)
            set_property(TARGET ${lib} PROPERTY VERSION)
            set_property(TARGET ${lib} PROPERTY SOVERSION)
        endforeach()
        set_target_properties(turing_llama PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
        foreach(backend ${GGML_AVAILABLE_BACKENDS})  # a cached list: it can name targets of an earlier configure
            if (TARGET ${backend})
                add_dependencies(turing_llama ${backend})
            endif()
        endforeach()
    endif()
    add_executable(turing-cpu csrc/cpu/turing_cpu_main.cpp)
    target_include_directories(turing-cpu PRIVATE csrc third_party/llama.cpp/vendor)
    target_link_libraries(turing-cpu PRIVATE llama mtmd)
    set_target_properties(turing-cpu PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_executable(turing-teal-bench csrc/cpu/teal_bench.cpp)  # Wave 5 go / no-go microbenchmark
    target_link_libraries(turing-teal-bench PRIVATE ggml)
    if (NOT MSVC)
        target_compile_options(turing-teal-bench PRIVATE -march=native)  # as ggml's own kernels (GGML_NATIVE)
    endif()
    set_target_properties(turing-teal-bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

# Compile options: AVX2/FMA/F16C on x86_64 only; 64-bit ARM gets NEON by default.
if (CMAKE_CXX_COMPILER_ID MATCHES "Clang|AppleClang|GNU")
    add_compile_options(-O3 -flto -fvisibility=hidden)
    add_link_options(-flto)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        add_compile_options(-mavx2 -mfma -mf16c)
    endif()
elseif (MSVC)
    add_compile_options(/O2 /EHsc /utf-8 /GL)
    add_link_options(/LTCG)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        add_compile_options(/arch:AVX2)
    endif()
endif()

# Include directories
include_directories(csrc)

# Standalone executable
add_executable(turing-cli csrc/turing_main.cpp)
if (WIN32)
    target_link_libraries(turing-cli PRIVATE ws2_32)
endif()

# Output directory
set_target_properties(turing-cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
