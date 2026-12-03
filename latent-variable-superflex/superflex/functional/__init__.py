"""PVCNN voxelization ops.

SUPERFLEX_PVCNN selects the implementation:
  auto  (default) JIT-build the CUDA kernels; fall back to pure PyTorch if that fails
  cuda  CUDA kernels only (raise if they don't build)
  torch pure PyTorch (superflex/functional/torch_ops.py), no compilation
"""
import os
import warnings

_mode = os.environ.get('SUPERFLEX_PVCNN', 'auto').lower()
if _mode not in ('auto', 'cuda', 'torch'):
    raise ValueError(f"SUPERFLEX_PVCNN must be auto|cuda|torch, got {_mode!r}")

if _mode == 'torch':
    from superflex.functional.torch_ops import avg_voxelize, trilinear_devoxelize
    BACKEND = 'torch'
else:
    try:
        from superflex.functional.devoxelization import trilinear_devoxelize
        from superflex.functional.voxelization import avg_voxelize
        BACKEND = 'cuda'
    except Exception as e:  # build/compile/import failure
        if _mode == 'cuda':
            raise
        warnings.warn(f"PVCNN CUDA backend unavailable ({type(e).__name__}: {str(e)[:200]}); "
                      "using pure-PyTorch ops. Set SUPERFLEX_PVCNN=torch to skip the build attempt.")
        from superflex.functional.torch_ops import avg_voxelize, trilinear_devoxelize
        BACKEND = 'torch'
