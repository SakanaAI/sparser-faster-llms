import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twell_backend import d2t_build  # noqa: E402

# Performance profiling toggle
# Set to 0 for maximum performance (disables all profiling overhead)
# Set to 1 for detailed performance profiling
ENABLE_PROFILING = 0

# Build configuration
profiling_flag = f'-DENABLE_PERF_PROFILING={ENABLE_PROFILING}'

# Target one architecture-specific SM, e.g. TORCH_CUDA_ARCH_LIST=9.0a (Hopper),
# 10.0a (Blackwell) or 10.7a (Rubin). Defaults to the current GPU.
build = d2t_build(offline=True)

setup(
    name='sparse_ops',
    ext_modules=[
        CUDAExtension(
            name='sparse_ops',
            sources=['custom_op.cpp', 'hybrid_sp.cu', 'wgmma_gemm.cu', f'../twell_modules/{build.source}'],
            include_dirs=build.include_dirs(),
            extra_compile_args={
                'nvcc': [
                    '-DNDEBUG',
                    '-O3',
                    '-Xcompiler=-Wno-psabi',
                    '-Xcompiler=-fno-strict-aliasing',
                    '--resource-usage',
                    '--expt-relaxed-constexpr',
                    '-DSPARSE_OPS_HAS_D2T=1',
                    *build.nvcc_flags(),
                    profiling_flag,
                ],
                'cxx': ['-DPy_LIMITED_API=0x03090000', profiling_flag],
            },
            libraries=['cuda'],
            library_dirs=[str(Path(CUDA_HOME) / 'lib64' / 'stubs')],
            py_limited_api=True,
        )
    ],
    cmdclass={
        'build_ext': BuildExtension.with_options(no_python_abi_suffix=True)
    },
    options={
        'build': {'build_base': f'build/{build.tag}'},
        'bdist_wheel': {'py_limited_api': 'cp39'},
    }
)
