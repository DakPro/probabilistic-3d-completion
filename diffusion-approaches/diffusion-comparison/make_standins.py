"""CPU stand-ins for validating compare_std_flex.py without Drive: a tiny fake pair of val caches
(val_chair_partial.pt / val_chair_clean.pt) in the exact format of latent-variable-superflex/superflex/data/cache.py
(format_version 1, read by CachedShapeNet, i.e. by model-evaluation-standard/eval.py).

The "ShapeNet" chair of each object is a STAND-IN: its SuperFlex pseudo-GT assembly (superflex_pseudo_gt/results).
  * surface  = flex_diffusion.geometry.decode_points of the pseudo-GT (equal-distance samples, overlap filter, FPS)
  * 'surface' = 4096 of those complete-object points, stored in each cache's own frame (the GT surface eval.py and
               render_3d_gallery.py read); --no_surface writes old-style caches without it
  * partial  = hidden point removal from one random camera (superflex HRPOcclusion._compute_mask and get_random_camera,
               phi in [pi/4, 3pi/4], as cache.py's 'partial' variant), 4096 points
  * frames   = superflex.data.dataloader.normalize_points per cloud: the partial cache is normalised by the visible
               points, the clean cache by the full cloud, exactly like the real caches (so the eval.py frame
               mismatch is reproduced)
  * occupancy = inside the pseudo-GT (model-evaluation-standard/eval.py superquadrics_to_surf_and_occ) at uniform
               query points in the ONet box [-0.55, 0.55]^3 (the real caches use ShapeNet points.npz)
  * gt_*     = the pseudo-GT moved into each cache's frame as dataloader._add_occupancy_and_gt does it (gt_bending is
               left unscaled, as upstream).
Every number computed on these stand-ins is meaningless for the report.

    python diffusion-approaches/diffusion-comparison/make_standins.py --n 4
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_std_flex as C  # noqa: E402  (sets up sys.path for the sibling folders)


def build(out_dir, n: int = 4, ids=None, n_iou: int = 8192, seed: int = 0, n_surface: int = 16384,
          surface: bool = True):
    C.setup_paths()
    torch.set_num_threads(1)
    from flex_diffusion import data as FD
    from flex_diffusion import geometry as FG
    team = C.team()
    ev = team["eval"]
    from superflex.data.dataloader import normalize_points
    from superflex.data.transform_occlusions import HRPOcclusion, get_random_camera
    from superflex.utils.transforms import mat2quat

    pg = C.REPO / "superflex_pseudo_gt" / "results"
    fits = FD.load_fits(str(pg / "val.npz"), str(pg / "val_metrics.csv"))
    pos = {str(nm): i for i, nm in enumerate(fits["names"])}
    if ids is None:   # default: chairs that also have a SYNTHETIC std-diffusion fit (std-diffusion/data/synthetic)
        syn = C.APPROACHES / "std-diffusion" / "data" / "synthetic" / "std_val.npz"
        ids = [str(s) for s in np.load(syn, allow_pickle=True)["names"]] if syn.exists() else list(fits["names"])
    ids = [i for i in ids if i in pos][:n]
    hpr = HRPOcclusion(p=1.0, phi_range=(np.pi / 4, 3 * np.pi / 4))
    eqs = ev.EqualDistanceSamplerSQ(n_samples=256, D_eta=0.05, D_omega=0.05)
    recs = {"partial": [], "clean": []}
    for j, mid in enumerate(ids):
        P = FD.params_torch(FG.index(fits, [pos[mid]]))                       # raw ONet frame, batch 1
        surf = FG.decode_points(P, n_surface, 3000, generator=torch.Generator().manual_seed(seed + j))[0].numpy()
        rng = np.random.default_rng(seed + j)
        random.seed(seed + j)
        cam = get_random_camera(surf, phi_range=hpr.phi_range)
        vis = surf[hpr._compute_mask(surf, cam)]
        part = vis[rng.choice(len(vis), 4096, replace=len(vis) < 4096)]
        full = surf[rng.choice(len(surf), 4096, replace=False)]
        q = rng.uniform(-0.55, 0.55, size=(n_iou, 3)).astype(np.float32)
        od = {k: v.float() for k, v in FG.outdict(P).items()}
        _, occ = ev.superquadrics_to_surf_and_occ(od, torch.from_numpy(q), eqs)
        occ = occ[0].numpy()
        raw = {k: np.asarray(fits[k][pos[mid]]) for k in ("scale", "shape", "trans", "rotate", "exist", "tapering")}
        z = np.load(pg / "val.npz", allow_pickle=True)
        row = int(fits["rows"][pos[mid]])
        bending = np.asarray(z["bending"][row], dtype=np.float32)                  # npz layout, unscaled
        for variant, pts in (("partial", part), ("clean", full)):
            pn, mu, s = normalize_points(pts.astype(np.float64))
            rot = torch.from_numpy(raw["rotate"]).float()
            rec = {
                "points": pn.astype(np.float16)[None],
                "points_iou": ((q - mu) / s).astype(np.float16)[None],
                "occupancies": occ.astype(bool)[None],
                "gt_scale": (raw["scale"] / s).astype(np.float32)[None],
                "gt_shape": raw["shape"].astype(np.float32)[None],
                "gt_trans": ((raw["trans"] - mu) / s).astype(np.float32)[None],
                "gt_rotate": raw["rotate"].astype(np.float32)[None],
                "gt_rotate_q": mat2quat(rot).numpy().astype(np.float32)[None],
                "gt_exist": raw["exist"].astype(np.float32)[None],
                "gt_tapering": raw["tapering"].astype(np.float32)[None],
                "gt_bending": bending[None],
            }
            if surface:
                rec["surface"] = ((full - mu) / s).astype(np.float16)[None]
            recs[variant].append((mid, rec))
        print(f"[standins] {mid}: {len(vis)} visible of {len(surf)}, occupancy {occ.mean():.3f}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for variant, rr in recs.items():
        data = {k: torch.from_numpy(np.stack([r[k] for _, r in rr])) for k in rr[0][1]}
        cache = {"format_version": 1, "split": "val", "variant": variant, "views": 1, "n_iou": n_iou, "seed": seed,
                 "model_id": [m for m, _ in rr], "category": ["03001627"] * len(rr), "data": data,
                 "STAND_IN": "built by diffusion-approaches/diffusion-comparison/make_standins.py from the SuperFlex pseudo-GT; not ShapeNet"}
        paths[variant] = out_dir / f"val_chair_{variant}.pt"
        torch.save(cache, paths[variant])
        print(f"[standins] -> {paths[variant]}")
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "local" / "cache"))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--n_iou", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_surface", action="store_true", help="old cache layout, without the GT 'surface' points")
    a = ap.parse_args()
    build(a.out, a.n, n_iou=a.n_iou, seed=a.seed, surface=not a.no_surface)


if __name__ == "__main__":
    main()
