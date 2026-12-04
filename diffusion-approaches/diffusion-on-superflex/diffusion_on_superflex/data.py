"""Inputs from the team caches (model-evaluation-standard/build_cache.py), loaded the way eval.py loads them."""
from __future__ import annotations

from flex_diffusion import eval_modules


def load_cache(path):
    """eval.py's CachedShapeNet of a cache file such as val_chair_occluded.pt."""
    return eval_modules()["eval"].CachedShapeNet(str(path))


def get_object(ds, i: int, device="cpu") -> dict:
    """Object i of a cache: x_in (N,3) input points, surface (M,3) GT surface in the same frame, q_pts / q_occ
    (occupancy queries), model_id, index. eval.py with --seed S samples this object with seed S + i."""
    s = ds[i]
    if "surface" not in s:
        raise KeyError("the cache has no GT 'surface' points: rebuild it with model-evaluation-standard/build_cache.py")
    return {"x_in": s["points"].to(device).float(), "surface": s["surface"].to(device).float(),
            "q_pts": s["points_iou"].to(device).float(), "q_occ": s["occupancies"].to(device).bool(),
            "model_id": str(s["model_id"]), "index": int(i)}
