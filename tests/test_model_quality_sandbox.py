"""scripts/model_quality runs model-written code: inside an OS sandbox, never with the user's full permissions."""
import importlib.util
import os

import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "model_quality", "run_eval.py")


def _run_eval():
    spec = importlib.util.spec_from_file_location("run_eval", _PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generated_code_is_sandboxed(tmp_path, monkeypatch):
    ev = _run_eval()
    monkeypatch.delenv("TURING_EVAL_UNSANDBOXED", raising=False)
    if ev.sandboxed(["true"], str(tmp_path)) is None:
        ok, note = ev.run_tests("x = 1", ["x == 1"])
        assert not ok and "no sandbox" in note  # without a sandbox the code is not run at all
        pytest.skip("no sandbox-exec or bwrap here")
    assert ev.run_tests("def f(a):\n    return a + 1", ["f(1) == 2"]) == (True, "")
    target = tmp_path / "written.txt"  # outside the directory the code runs in
    # pathlib passes the DENY regex: only the sandbox stops the write
    ok, note = ev.run_tests(f"from pathlib import Path\nPath({str(target)!r}).write_text('x')", ["True"])
    assert not ok and not target.exists(), note
    net = "import importlib\nimportlib.import_module('soc' + 'ket').create_connection(('1.1.1.1', 53), 2)"
    assert not ev.run_tests(net, ["True"])[0]
    assert not ev.run_tests("import os\nos.listdir(os.path.expanduser('~'))", ["True"])[0]  # home is not readable
