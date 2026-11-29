"""scripts/model_quality runs model-written code: inside an OS sandbox, never with the user's full permissions."""
import importlib.util
import os
import socket
import subprocess
import sys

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
    # the network probe dials a listener of the test's own: it connects without the sandbox (so the probe is real) and
    # must not with it ('soc' + 'ket' gets past the DENY regex, so only the sandbox can stop it)
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        srv.settimeout(3)
        net = ("import importlib\nimportlib.import_module('soc' + 'ket').create_connection(('127.0.0.1', "
               f"{srv.getsockname()[1]}), 2)")
        subprocess.run([sys.executable, "-I", "-c", net], check=True, timeout=10)
        srv.accept()[0].close()
        assert not ev.run_tests(net, ["True"])[0]
        with pytest.raises(socket.timeout):
            srv.accept()  # nothing reached the listener
    home = os.path.realpath(os.path.expanduser("~"))
    py = os.path.realpath(sys.prefix) + os.sep
    # an entry of the home directory that the Python install (allowed in) is not under
    other = [e for e in (os.listdir(home) if os.path.isdir(home) else [])
             if not py.startswith(os.path.join(home, e) + os.sep)]
    if other:  # macOS refuses the read; bubblewrap mounts an empty directory over home (Python's path bound back)
        hidden = ("import os\ntry:\n    seen = os.listdir(os.path.expanduser('~'))\n"
                  "except PermissionError:\n    seen = []\n")
        assert ev.run_tests(hidden, [f"{other[0]!r} not in seen"]) == (True, "")
