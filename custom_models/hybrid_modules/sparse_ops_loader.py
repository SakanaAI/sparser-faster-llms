import os
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME, load

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twell_backend import d2t_build  # noqa: E402

# Environment variables:
#   SPARSE_OPS_PREBUILT          - full path to a prebuilt sparse_ops.so. When set,
#                                  JIT compilation is skipped and the .so is loaded
#                                  directly. Use this on machines without nvcc.
#   SPARSE_ENABLE_PERF_PROFILING - "1" to enable perf instrumentation in the JIT
#                                  build. Set before the first load.
#   MATHDX_HOME                  - MathDx package root (26.10+) providing cuBLASDx.
#                                  See ../twell_modules/README.md.
# TORCH_CUDA_ARCH_LIST drives nvcc (default: the current GPU, e.g. 10.0a). D2T is
# built for a single architecture-specific target such as 9.0a, 10.0a or 10.7a.

_BASE_DIR = Path(__file__).resolve().parent
_EXT_NAME = "sparse_ops"

_BASE_SOURCES = [
    str(_BASE_DIR / "custom_op.cpp"),
    str(_BASE_DIR / "hybrid_sp.cu"),
    str(_BASE_DIR / "wgmma_gemm.cu"),
]

_loaded = None


def _profiling_flag() -> str:
    val = os.environ.get("SPARSE_ENABLE_PERF_PROFILING", "0")
    enabled = val not in ("0", "", "false", "False")
    return f"-DENABLE_PERF_PROFILING={1 if enabled else 0}"


def load_sparse_ops(verbose: bool = False):
    """Loads sparse_ops. Uses SPARSE_OPS_PREBUILT if set, else JIT-compiles."""
    global _loaded
    prebuilt = os.environ.get("SPARSE_OPS_PREBUILT")
    if prebuilt and os.environ.get("TWELL_BACKEND", "auto") != "auto":
        raise ValueError("SPARSE_OPS_PREBUILT fixes the backend. Unset it to select TWELL_BACKEND.")
    build = None if prebuilt else d2t_build(allow_fallback=True)
    tag = build.tag if build else "fallback"
    key = prebuilt or tag
    # TORCH_LIBRARY(sparse_ops, ...) can register only once per process.
    if _loaded is not None:
        if _loaded != key:
            raise RuntimeError("Restart the process before switching the sparse_ops backend.")
        return
    if prebuilt:
        torch.ops.load_library(prebuilt)
        _loaded = key
        return

    profiling_flag = _profiling_flag()
    cuda_cflags = [
        "-DNDEBUG",
        "-O3",
        "-Xcompiler=-Wno-psabi",
        "-Xcompiler=-fno-strict-aliasing",
        "--resource-usage",
        "--expt-relaxed-constexpr",
        profiling_flag,
    ]
    cflags = ["-O3", profiling_flag]

    cuda_cflags.append(f"-DSPARSE_OPS_HAS_D2T={int(build is not None)}")
    sources = list(_BASE_SOURCES)
    if build:
        cuda_cflags.extend(build.nvcc_flags())
        sources.append(str(_BASE_DIR.parent / "twell_modules" / build.source))

    extra_ldflags = []
    if CUDA_HOME is not None:
        extra_ldflags.append(f"-L{Path(CUDA_HOME) / 'lib64' / 'stubs'}")
    extra_ldflags.append("-lcuda")

    load(
        name=f"{_EXT_NAME}_{tag}",
        sources=sources,
        extra_cflags=cflags,
        extra_cuda_cflags=cuda_cflags,
        # Resolve cuBLASDx only when compiling the D2T source.
        extra_include_paths=build.include_dirs() if build else [],
        extra_ldflags=extra_ldflags,
        verbose=verbose,
        is_python_module=False,
    )
    _loaded = key
