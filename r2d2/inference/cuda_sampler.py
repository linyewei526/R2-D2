"""Compile the vectorized reference-compatible sampler for the active architecture."""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch


@functools.lru_cache(maxsize=1)
def load_kernel():
    source = Path(__file__).with_name("gumbel_cuda.cu")
    cap = torch.cuda.get_device_capability()
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    root = Path(os.environ.get("TRITON_CACHE_DIR", tempfile.gettempdir())) / "r2d2_sampling"
    root.mkdir(parents=True, exist_ok=True)
    lib = root / f"tiles_{cap[0]}{cap[1]}_{key}.so"
    if not lib.exists():
        tmp = lib.with_suffix(f".{os.getpid()}.tmp")
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            raise RuntimeError("The R2-D2 tiled CUDA sampler requires nvcc")
        subprocess.run(
            [
                nvcc,
                "-O3",
                "--use_fast_math",
                f"-arch=sm_{cap[0]}{cap[1]}",
                "-std=c++17",
                "--shared",
                "-Xcompiler=-fPIC",
                str(source),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(lib)
    dll = ctypes.CDLL(str(lib))
    fn = dll.sample_tiles
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 6 + [ctypes.c_void_p] * 2
    fn.restype = ctypes.c_int
    return fn


def draw_tiles(logits, key, count, mx, ids, block, pad, start=0, allowed=None):
    kind = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}[logits.dtype]
    result = load_kernel()(
        logits.data_ptr(),
        key.data_ptr(),
        count.data_ptr(),
        mx.data_ptr(),
        ids.data_ptr(),
        *logits.shape,
        block,
        kind,
        pad,
        start,
        allowed.data_ptr() if allowed is not None else None,
        torch.cuda.current_stream().cuda_stream,
    )
    if result:
        raise RuntimeError(f"R2-D2 sampling kernel returned CUDA error {result}")
