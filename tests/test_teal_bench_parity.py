"""Parity of turing-teal-bench's column-sparse Q4_0 kernel (axpy_blocks: NEON on arm64, scalar elsewhere) against a
PyTorch reference that dequantizes ggml's block_q4_0 bytes itself (Wave 5 go / no-go microbenchmark)."""
import glob
import json
import os
import subprocess

import numpy as np
import pytest
import torch

_ROOT = os.path.join(os.path.dirname(__file__), "..")


def _binary():
    found = sorted(glob.glob(os.path.join(_ROOT, "build", "temp*", "llama", "bin", "turing-teal-bench"))
                   + glob.glob(os.path.join(_ROOT, "build", "llama", "bin", "turing-teal-bench")), key=os.path.getmtime)
    return found[-1] if found else None


def test_column_sparse_q4_0_matches_pytorch():
    exe = _binary()
    if exe is None:
        pytest.skip("turing-teal-bench is built with the libllama backend (TURING_BUILD_LLAMA=1)")
    out = json.loads(subprocess.run([exe, "--check"], capture_output=True, text=True, check=True, timeout=60).stdout)
    K, N = out["K"], out["N"]
    raw = np.frombuffer(bytes.fromhex(out["q"]), dtype=np.uint8).reshape(K, N // 32, 18)  # block_q4_0: fp16 d, 16 qs
    d = torch.from_numpy(raw[:, :, :2].copy().view(np.float16).astype(np.float32))  # [K, N/32, 1]
    qs = torch.from_numpy(raw[:, :, 2:].astype(np.int16))
    q = torch.cat([qs & 0x0F, qs >> 4], dim=-1) - 8  # weight i in the low nibble of byte i, i + 16 in its high nibble
    w = (d * q.float()).reshape(K, N).double()  # column k: the N weights input k multiplies
    x = torch.tensor(out["x"], dtype=torch.float64)
    active = torch.tensor(out["active"])
    want = x[active] @ w[active]
    got = torch.tensor(out["y"], dtype=torch.float64)
    assert len(active) < K and want.abs().max() > 1  # some columns skipped, outputs far from zero
    assert torch.allclose(got, want, rtol=0, atol=1e-3), (got - want).abs().max()
