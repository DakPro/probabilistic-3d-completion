"""Pure-PyTorch versions of PVCNN's avg_voxelize / trilinear_devoxelize.

Same semantics and index convention as the CUDA kernels in src/ (flat voxel
index = x*R*R + y*R + z; trilinear corners lo = floor(c), hi = min(lo+1, R-1)),
built from scatter_add/gather so they run on any device with autograd and need
no compilation. Used when the JIT CUDA build is unavailable (e.g. Colab's
torch 2.14 + nvcc 13, where torch's own headers fail to compile).
"""
import torch


def avg_voxelize(features, coords, resolution):
    """features (B,C,N) float, coords (B,3,N) int in [0,R-1] -> (B,C,R,R,R)."""
    B, C, N = features.shape
    R = int(resolution)
    coords = coords.long()
    flat = coords[:, 0] * R * R + coords[:, 1] * R + coords[:, 2]  # (B,N)
    out = features.new_zeros(B, C, R ** 3)
    out = out.scatter_add(2, flat.unsqueeze(1).expand(B, C, N), features)
    counts = features.new_zeros(B, R ** 3).scatter_add(1, flat, features.new_ones(B, N))
    out = out / counts.clamp(min=1).unsqueeze(1)
    return out.view(B, C, R, R, R)


def trilinear_devoxelize(features, coords, resolution, is_training=True):
    """features (B,C,R,R,R), coords (B,3,N) float in [0,R-1] -> (B,C,N)."""
    B, C = features.shape[:2]
    R = int(resolution)
    feats = features.reshape(B, C, -1)
    coords = coords[:, :3]
    lo = coords.floor().clamp(0, R - 1)
    hi = (lo + 1).clamp(max=R - 1)
    frac = coords - lo  # (B,3,N)
    lo, hi = lo.long(), hi.long()
    out = 0
    for dx in (0, 1):
        x = hi[:, 0] if dx else lo[:, 0]
        wx = frac[:, 0] if dx else 1 - frac[:, 0]
        for dy in (0, 1):
            y = hi[:, 1] if dy else lo[:, 1]
            wy = frac[:, 1] if dy else 1 - frac[:, 1]
            for dz in (0, 1):
                z = hi[:, 2] if dz else lo[:, 2]
                wz = frac[:, 2] if dz else 1 - frac[:, 2]
                idx = (x * R * R + y * R + z).unsqueeze(1).expand(B, C, -1)
                out = out + feats.gather(2, idx) * (wx * wy * wz).unsqueeze(1)
    return out
