"""Compare optimisation settings on real objects: how IoU evolves with steps, full vs subsampled volume points.

For each setting, objects are optimised exactly like superflex/evaluate/optimize.py (Adam, per-object best-loss
tracking), and at checkpoints the IoU of each object's BEST parameters so far is measured on ALL 100k
volume points (hard inside/outside), so every setting is scored the same way.

Subsampling (--iou-sub K): each step uses a fresh random K of the 100k volume points (surface points unchanged).
Upstream code is not modified; the wrapper swaps the optimiser's point tensors between steps.

  python opt_experiment.py --objects 64 --bs 8 --steps 1000 --settings full sub20000
"""
import argparse
import json
import time

import numpy as np
import torch
from hydra import compose, initialize

from superflex.optimization import SuperQOptimization
from superflex.utils.evaluation import build_dataloader
from superflex.utils.predictions_handler import PredictionHandler

PARAMS = ["raw_scale", "raw_exponents", "raw_rotation", "translation", "raw_tapering", "raw_bending"]


@torch.no_grad()
def full_iou(sq, full_pts, full_occ, best):
    """Hard IoU on all volume points for the best parameters (restores current params afterwards)."""
    cur = {p: getattr(sq, p).detach().clone() for p in PARAMS if hasattr(sq, p)}
    for p in cur:
        getattr(sq, p).copy_(best[p])
    pts_bak, occ_bak, m_bak = sq.points, sq.occupancies, sq.M_points_iou
    sq.points, sq.occupancies, sq.M_points_iou = full_pts, full_occ, full_occ.shape[1]
    sdf = sq.forward()["sdfs"][:, :full_occ.shape[1]]
    pred = sdf < 0
    inter = (pred & full_occ).sum(1).float()
    union = (pred | full_occ).sum(1).float().clamp(min=1)
    sq.points, sq.occupancies, sq.M_points_iou = pts_bak, occ_bak, m_bak
    for p in cur:
        getattr(sq, p).copy_(cur[p])
    return (inter / union).cpu().numpy()


def run_setting(batches, ph, cfg, steps, checkpoints, sub):
    ious = {c: [] for c in checkpoints}
    t_opt = 0.0
    for batch in batches:
        ext = {k: batch[k].to("cuda") for k in ("points", "normals", "points_iou", "occupancies")}
        sq = SuperQOptimization(pred_handler=ph, indices=batch["idx"], device="cuda", external_data=ext,
                                cfg=cfg.optimization)
        B, M_iou = sq.occupancies.shape
        full_pts, full_occ = sq.points.clone(), sq.occupancies.clone()  # already normalised by the constructor
        surf = full_pts[:, M_iou:]
        opt = torch.optim.Adam(sq.get_param_groups())
        best_loss = torch.full((B,), float("inf"), device="cuda")
        best = {p: getattr(sq, p).detach().clone() for p in PARAMS if hasattr(sq, p)}
        if 0 in ious:
            ious[0].append(full_iou(sq, full_pts, full_occ, best))
        torch.cuda.synchronize(); t0 = time.time()
        for step in range(1, steps + 1):
            if sub:
                idx = torch.randperm(M_iou, device="cuda")[:sub]
                sq.points = torch.cat([full_pts[:, idx], surf], dim=1)
                sq.occupancies = full_occ[:, idx]
                sq.M_points_iou = sub
            opt.zero_grad()
            loss, _ = sq.compute_losses(sq.forward())
            loss.mean().backward()
            opt.step()
            with torch.no_grad():  # optimize.py keeps the per-object parameters with the lowest loss seen
                # (it records them after the step, as here; the loss belongs to the pre-step parameters)
                better = loss.detach() < best_loss
                best_loss = torch.where(better, loss.detach(), best_loss)
                for p in best:
                    v = getattr(sq, p).detach()
                    best[p][better] = v[better]
            if step in ious:
                torch.cuda.synchronize(); t_opt += time.time() - t0
                ious[step].append(full_iou(sq, full_pts, full_occ, best))
                torch.cuda.synchronize(); t0 = time.time()
        torch.cuda.synchronize(); t_opt += time.time() - t0
        del sq, opt
        torch.cuda.empty_cache()
    return {c: np.concatenate(v) for c, v in ious.items()}, t_opt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="timing_02958343")
    ap.add_argument("--split", default="val")
    ap.add_argument("--cat", default="02958343")
    ap.add_argument("--objects", type=int, default=64)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[0, 100, 250, 500, 1000])
    ap.add_argument("--settings", nargs="+", default=["full", "sub20000"])
    ap.add_argument("--out", default="logs/opt_experiment.json")
    a = ap.parse_args()

    torch.manual_seed(0)
    with initialize(version_base=None, config_path="configs/evaluate"):
        cfg = compose("optimize", overrides=[f"shapenet.split={a.split}", f'shapenet.categories=["{a.cat}"]',
                                             f"dataloader.batch_size={a.bs}", "dataloader.num_workers=2"])
    ph = PredictionHandler.from_npz(f"data/output_npz/{a.source}/shapenet_{a.split}.npz")
    # spread the objects over the split rather than taking the first N
    dl = build_dataloader(cfg)
    n_batches = len(dl)
    want = set(np.linspace(0, n_batches - 1, max(1, a.objects // a.bs)).round().astype(int).tolist())
    batches = [b for i, b in enumerate(dl) if i in want]
    print(f"{sum(len(b['idx']) for b in batches)} objects in {len(batches)} batches of {a.bs}", flush=True)

    results = {}
    for s in a.settings:
        sub = int(s[3:]) if s.startswith("sub") else 0
        torch.manual_seed(0)
        ious, t = run_setting(batches, ph, cfg, a.steps, set(a.checkpoints), sub)
        n = len(ious[a.checkpoints[-1]])
        results[s] = {"sec_per_object_step": t / (n * a.steps),
                      "iou": {str(c): ious[c].tolist() for c in sorted(ious)}}
        line = "  ".join(f"step{c}: {ious[c].mean():.4f} ({(ious[c] >= 0.8).mean() * 100:.0f}%>=0.8)"
                         for c in sorted(ious))
        print(f"{s:<10} {t / (n * a.steps) * 1000:.1f} ms/object/step | {line}", flush=True)
        with open(a.out, "w") as f:
            json.dump(results, f)

    if "full" in results:
        ref = np.array(results["full"]["iou"][str(a.checkpoints[-1])])
        for s, r in results.items():
            for c, v in r["iou"].items():
                d = np.array(v) - ref
                print(f"{s:<10} step{c:>5}: mean IoU diff vs full@{a.checkpoints[-1]} {d.mean():+.4f} "
                      f"(median {np.median(d):+.4f}, worst {d.min():+.4f})")


if __name__ == "__main__":
    main()
