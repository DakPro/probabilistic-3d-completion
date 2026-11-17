"""Geometry and token encoding for deformable superquadrics (SuperFlex conventions)."""
from .rotation import matrix_to_rot6d, rot6d_to_matrix
from .volume import sq_volume
from .geometry import (
    bend_min_radius,
    surface_points,
    sdf,
    union_sdf,
    decode_points,
    farthest_point_sampling,
    BEND_AXES,
)
from .tokens import TokenCodec, TOKEN_DIM, SLICES, GROUPS

__all__ = [
    "matrix_to_rot6d", "rot6d_to_matrix", "sq_volume", "bend_min_radius", "surface_points",
    "sdf", "union_sdf", "decode_points", "farthest_point_sampling", "BEND_AXES",
    "TokenCodec", "TOKEN_DIM", "SLICES", "GROUPS",
]
