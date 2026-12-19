"""Shared TwELL build policy. Installation runs before PyTorch is available."""

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

BACKENDS = ("auto", "cuda", "cublasdx")
_ARCH_SPECIFIC = re.compile(r"(\d+)\.(\d+)a(?:\+PTX)?")


def resolve_backend(sm: int, requested: str = "auto") -> str:
    """SM uses the CUDA __CUDA_ARCH__ encoding (900 for Hopper)."""
    if requested not in BACKENDS:
        raise ValueError(f"Invalid TWELL_BACKEND={requested!r}. Choose from {BACKENDS}.")
    if sm < 900:
        raise ValueError("TwELL D2T requires Hopper (sm_90a) or newer.")
    if requested == "cuda" and sm != 900:
        raise ValueError("The original CUDA backend requires Hopper. Use cublasdx instead.")
    if requested == "auto":
        return "cuda" if sm == 900 else "cublasdx"
    return requested


def install_profile(sms: list[int]) -> str:
    if not sms:
        raise ValueError("No visible GPU")
    # The CUDA 13 environment can also build the original Hopper kernels.
    return resolve_backend(max(sms))


def visible_sms() -> list[int]:
    """Query the driver directly, honoring CUDA_VISIBLE_DEVICES in a clean env."""
    import ctypes as ct

    driver = ct.CDLL("libcuda.so.1")
    count = ct.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)):
        return []
    result = []
    for index in range(count.value):
        dev, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
        if driver.cuDeviceGet(ct.byref(dev), index) or driver.cuDeviceComputeCapability(
            ct.byref(major), ct.byref(minor), dev
        ):
            raise RuntimeError(f"Could not query CUDA device {index}.")
        result.append(100 * major.value + 10 * minor.value)
    return result


def d2t_target_sm(arch_list: str) -> int | None:
    """SM version D2T compiles for (e.g. 900, 1000, 1070), or None to skip D2T.

    D2T is built for exactly one architecture-specific target of sm_90a or newer,
    e.g. "9.0a" (Hopper), "10.0a" (Blackwell) or "10.7a" (Rubin). Lists without
    such a target select the non-D2T fallback; mixed lists are rejected.
    """
    targets = [target for target in re.split(r"[\s;,]+", arch_list.strip()) if target]
    selected = set()
    for target in targets:
        match = _ARCH_SPECIFIC.fullmatch(target)
        if match and (int(match[1]), int(match[2])) >= (9, 0):
            selected.add(int(match[1]) * 100 + int(match[2]) * 10)
    if not selected:
        return None
    if len(selected) != 1 or len(set(targets)) != 1:
        raise ValueError("D2T requires a single architecture-specific target such as 9.0a, "
                         "10.0a or 10.7a; split mixed TORCH_CUDA_ARCH_LIST builds")
    return selected.pop()


def default_arch_list() -> str:
    """Select the current GPU unless the caller supplied an explicit build target."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No visible GPU. Set TORCH_CUDA_ARCH_LIST for an offline build.")
    major, minor = torch.cuda.get_device_capability()
    return f"{major}.{minor}" + ("a" if major >= 9 else "")


def mathdx_root() -> Path:
    root = os.environ.get("MATHDX_HOME")
    return Path(root) if root else Path(sys.prefix) / "opt/nvidia/mathdx/26.10"


def cublasdx_include_dirs() -> list[str]:
    """Header paths for cuBLASDx from a released MathDx package (26.10 or newer).

    MATHDX_HOME is the versioned package root, e.g.
    nvidia-mathdx-<ver>-cuda13/nvidia/mathdx/<ver>, which provides include/
    (cuBLASDx, CommonDx) and the bundled CUTLASS/CuTe in external/cutlass/include.

    Use extra_include_paths/include_dirs: torch suppresses automatic architecture
    flags if an NVCC flag contains "arch", which can occur in an include path.
    """
    mathdx = mathdx_root()
    include = mathdx / "include"
    cutlass = mathdx / "external" / "cutlass" / "include"
    for required in (include / "cublasdx.hpp", include / "commondx", cutlass / "cute/tensor.hpp"):
        if not required.exists():
            raise RuntimeError(f"{required} not found. Set MATHDX_HOME or run bash scripts/install.sh --backend cublasdx.")
    return [str(include), str(cutlass)]


@dataclass(frozen=True)
class D2TBuild:
    backend: str
    sm: int

    @property
    def source(self) -> str:
        return "matmul_d2t.cu" if self.backend == "cuda" else "matmul_d2t_cublasdx.cu"

    @property
    def tag(self) -> str:
        return f"{self.backend}_sm{self.sm // 10}a"

    @property
    def arch(self) -> str:
        return f"sm_{self.sm // 10}a"

    def nvcc_flags(self) -> list[str]:
        return [f"-DTWELL_D2T_SM={self.sm}", f"-gencode=arch=compute_{self.sm // 10}a,code={self.arch}"]

    def include_dirs(self) -> list[str]:
        if self.backend == "cuda":
            return []
        return cublasdx_include_dirs()


def d2t_build(*, allow_fallback: bool = False, offline: bool = False) -> D2TBuild | None:
    """Resolve a JIT target or an explicit target for a precompiled extension."""
    import torch

    requested = os.environ.get("TWELL_BACKEND", "auto")
    arch = os.environ.get("TORCH_CUDA_ARCH_LIST") or default_arch_list()
    sm = d2t_target_sm(arch)
    if sm is None:
        if allow_fallback and requested == "auto":
            return None
        raise ValueError("D2T needs an architecture-specific TORCH_CUDA_ARCH_LIST "
                         "such as 9.0a for Hopper or 10.0a for Blackwell.")
    backend = resolve_backend(sm, requested)
    if not offline and os.environ.get("TORCH_CUDA_ARCH_LIST") and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if sm != major * 100 + minor * 10:
            raise ValueError("TORCH_CUDA_ARCH_LIST must match the current GPU for JIT. "
                             "Unset it to auto-detect or use setup.py for cross-compilation.")
    if backend == "cublasdx" and int((torch.version.cuda or "0").split(".")[0]) < 13:
        raise RuntimeError("cuBLASDx needs CUDA 13 and MathDx 26.10+. "
                           "Run bash scripts/install.sh --backend cublasdx in a fresh environment.")
    return D2TBuild(backend, sm)


if __name__ == "__main__":
    try:
        print(install_profile(visible_sms()))
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Cannot auto-select a profile ({error}). "
                         "Specify --backend cuda or --backend cublasdx.") from error
