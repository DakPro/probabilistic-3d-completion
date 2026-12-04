"""AMD/ROCm only: build SuperFlex's PVCNN extension without patching the team code.

On ROCm, hipify must also convert the .cuh/.hpp headers, which needs extra_include_paths
(the one-line patch the upstream clone carries in superflex/functional/backend.py). Instead of
editing multi-head-superflex, we copy the sources to a scratch dir (hipify writes converted
files next to its inputs, which would otherwise litter the repo), build there, and register
the result as `superflex.functional.backend` before superflex imports it.
No-op on CUDA and CPU.
"""
import os
import shutil
import sys
import types


def install_fast_sampler():
    """superflex.fast_sampler._sampler is a Cython extension that must be compiled. If the team copy
    has not been built, reuse a compiled copy from the same source (default: the upstream clone in
    ~/superflex; override with RESAMPLE_SAMPLER_SO). Registered before superflex imports it."""
    import glob
    import importlib.machinery
    import importlib.util
    name = 'superflex.fast_sampler._sampler'
    if name in sys.modules:
        return True
    so = os.environ.get('RESAMPLE_SAMPLER_SO') or next(iter(sorted(glob.glob(
        os.path.expanduser('~/superflex/superflex/fast_sampler/_sampler*.so')))), None)
    if not so or not os.path.exists(so):
        return False
    loader = importlib.machinery.ExtensionFileLoader(name, so)
    spec = importlib.util.spec_from_file_location(name, so, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    sys.modules[name] = mod
    return True


def patch_matmul(limit=65535):
    """ROCm on this PC (gfx1201) returns wrong torch.matmul results when the broadcast batch has
    more than 65536 matrices (e.g. (10, 16, 1, 3, 3) @ (10, 16, 4096, 3, 1): max error ~15 vs CPU;
    einsum is fine). This hit model-evaluation-standard/eval.py's primitive_areas (41k points per
    primitive), so local Chamfer / UCD / energy scores were wrong; CUDA (Colab) is unaffected.
    Large batches are split into chunks of `limit` matrices."""
    import math
    import torch
    orig = torch.matmul
    if getattr(orig, '_rocm_chunked', False):
        return

    def matmul(a, b, *args, **kw):
        if args or kw or not (torch.is_tensor(a) and torch.is_tensor(b)) or a.dim() < 3 or b.dim() < 3                 or not a.is_cuda:
            return orig(a, b, *args, **kw)
        batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        nb = math.prod(batch)
        if nb <= limit:
            return orig(a, b)
        A = a.expand(*batch, *a.shape[-2:]).reshape(nb, *a.shape[-2:])
        B = b.expand(*batch, *b.shape[-2:]).reshape(nb, *b.shape[-2:])
        out = torch.cat([orig(A[i:i + limit], B[i:i + limit]) for i in range(0, nb, limit)])
        return out.reshape(*batch, *out.shape[-2:])

    matmul._rocm_chunked = True
    torch.matmul = matmul


def install(mh_root):
    import torch
    if not (getattr(torch.version, 'hip', None) and torch.cuda.is_available()):
        return False
    patch_matmul()
    if 'superflex.functional.backend' in sys.modules:
        return True
    from torch.utils.cpp_extension import load
    src = os.path.join(mh_root, 'superflex', 'functional', 'src')
    work = os.path.join(os.path.expanduser('~'), '.cache', 'resample_pvcnn_src')
    if not os.path.isdir(work):
        shutil.copytree(src, work)
    build = os.path.join(os.path.expanduser('~'), '.cache', 'resample_pvcnn_build')
    os.makedirs(build, exist_ok=True)
    # name must stay _pvcnn_backend (hard-coded in bindings.cpp); own build dir avoids clashing
    backend = load(name='_pvcnn_backend', extra_cflags=['-O3', '-std=c++17'],
                   extra_include_paths=[work], build_directory=build,
                   sources=[os.path.join(work, f) for f in ['voxelization/vox.cpp', 'voxelization/vox.cu',
                                                             'interpolate/trilinear_devox.cpp',
                                                             'interpolate/trilinear_devox.cu', 'bindings.cpp']])
    mod = types.ModuleType('superflex.functional.backend')
    mod._backend = backend
    mod.__all__ = ['_backend']
    sys.modules['superflex.functional.backend'] = mod
    return True
