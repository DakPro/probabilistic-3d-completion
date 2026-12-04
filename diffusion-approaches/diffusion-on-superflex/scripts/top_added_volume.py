#!/usr/bin/env python
"""Run diffusion-on-superflex on ~100 cache objects and show the ones where the denoiser adds the most volume.

    python scripts/top_added_volume.py --ckpt last.pt --cache val_chair_occluded.pt --out_dir top_added_volume

Volume = volume of the UNION of the active primitives (overlaps counted once), counted on a grid of cubic voxels over
both shapes, in the cache frame; a point is inside a primitive if SuperFlex's sdf_batch < 0 (eval.py's rule).
before = res.before_roundtrip (what the denoiser starts from), after = a completion.
    net = V_after - V_before    gross = in after but not before    removed = in before but not after  (net = gross - removed)
With K > 1 the numbers are means over the completions and the figure shows the one with the median --rank_by value.

Two differences from calling eval.py's sdf_batch as it does: it is evaluated in float64 (in float32 its bending step,
which also runs for zero bend, can be several percent off in volume), and each primitive only on the voxels in the
bounding box of its own mesh.

Writes into --out_dir: volumes.csv, volumes.json (all objects, best first), top_added_volume.png, top_indices.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import diffusion_on_superflex as D  # noqa: E402  (also puts flex-diffusion on sys.path)
from flex_diffusion import REPO_ROOT, eval_modules  # noqa: E402

CHUNK = 2 ** 18          # voxels per sdf_batch call


def spread_indices(n_total: int, n: int) -> list:
    """n indices evenly spaced over 0 .. n_total-1 (all of them if n >= n_total)."""
    return np.linspace(0, n_total - 1, min(n, n_total)).round().astype(int).tolist()


def primitive_boxes(params: dict, i: int) -> dict:
    """{slot: (lo, hi)} bounding box of the mesh of every active primitive of assembly i."""
    active = (params["exist"][i].reshape(-1) > 0.5).cpu().numpy()
    if not active.any():
        return {}
    cpu = {k: v[i:i + 1].detach().cpu().float().contiguous() for k, v in params.items()}
    quads, _, _, ids = eval_modules()["render_3d_gallery"].build_superquadric_mesh(cpu, 0, n_u=64, n_v=65)
    quads, ids = np.asarray(quads), np.asarray(ids)
    return {int(j): (v.min(0), v.max(0)) for j in np.unique(ids) if active[j]
            for v in [quads[ids == j].reshape(-1, 3)]}


def make_grid(assemblies: list, resolution: int):
    """Voxel centres (3 axis arrays) and voxel size covering every (params, i); ``resolution`` voxels on the longest
    side of the joint bounding box."""
    boxes = [b for p, i in assemblies for b in primitive_boxes(p, i).values()]
    if not boxes:
        return [np.zeros(1)] * 3, 0.0
    lo, hi = np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)
    h = float((hi - lo).max()) / resolution
    n = np.ceil((hi - lo) / h).astype(int) + 4                    # 2 voxels of margin on every side
    return [lo[d] - 2 * h + h * (np.arange(n[d]) + 0.5) for d in range(3)], h


@torch.no_grad()
def occupancy(params: dict, i: int, axes: list, h: float, device="cpu") -> torch.Tensor:
    """Bool grid: voxel centre inside any active primitive of assembly i."""
    sdf_batch = eval_modules()["eval"].sdf_batch
    occ = torch.zeros([len(a) for a in axes], dtype=torch.bool, device=device)
    t_axes = [torch.as_tensor(a, dtype=torch.float64, device=device) for a in axes]
    for j, (lo, hi) in primitive_boxes(params, i).items():
        pad = 0.02 * (hi - lo) + h
        sl = [slice(*np.searchsorted(a, [lo[d] - pad[d], hi[d] + pad[d]])) for d, a in enumerate(axes)]
        sub = [a[s] for a, s in zip(t_axes, sl)]
        pts = torch.cartesian_prod(*sub)
        if not len(pts):
            continue
        one = {k: v[i:i + 1, j:j + 1].detach().to(device, torch.float64) for k, v in params.items()}
        inside = torch.cat([sdf_batch(c[None], one)[0, 0] < 0 for c in pts.split(CHUNK)])
        occ[sl[0], sl[1], sl[2]] |= inside.reshape([len(a) for a in sub])
    return occ


def volume_change(before: dict, after: dict, resolution: int = 128, raw: dict = None, device="cpu") -> dict:
    """Union volumes of ``before`` (B=1) against each of the K assemblies in ``after``, all on one grid.
    Returns V_before, (V_before_raw,) and length-K arrays V_after, net, gross, removed."""
    K = after["scale"].shape[0]
    assemblies = [(before, 0)] + [(after, k) for k in range(K)] + ([(raw, 0)] if raw is not None else [])
    axes, h = make_grid(assemblies, resolution)
    count = lambda o: int(o.sum()) * h ** 3
    occ_b = occupancy(before, 0, axes, h, device)
    out = {"V_before": count(occ_b)}
    if raw is not None:
        out["V_before_raw"] = count(occupancy(raw, 0, axes, h, device))
    per_k = []
    for k in range(K):
        occ = occupancy(after, k, axes, h, device)
        per_k.append((count(occ), count(occ) - out["V_before"], count(occ & ~occ_b), count(occ_b & ~occ)))
    out.update(zip(("V_after", "net", "gross", "removed"), np.array(per_k).T))
    return out


def figure(rows: list, png: Path, dpi: int = 160):
    """One row per chair: input | SuperFlex before | after denoising | ground-truth surface."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(3.2 * 4, 3.4 * len(rows)), dpi=dpi)
    for r, row in enumerate(rows):
        rec, obj, before, after = row["record"], row["obj"], row["before"], row["after"]
        lim = D.axis_limit(obj["x_in"], obj["surface"], before, after)       # nothing added gets cut off
        ax = [fig.add_subplot(len(rows), 4, 4 * r + c + 1, projection="3d") for c in range(4)]
        D.draw_input_panel(ax[0], obj["x_in"], lim)
        D.draw_mesh_panel(ax[1], before, lim)
        D.draw_mesh_panel(ax[2], after, lim)
        D.draw_surface_panel(ax[3], obj["surface"], lim)
        k = "" if rec["K"] == 1 else f" (completion {rec['shown']}; numbers: mean of {rec['K']})"
        titles = [f"#{rec['index']}  {rec['model_id'][:12]}\npartial input",
                  f"SuperFlex before\nV = {rec['V_before']:.4f}",
                  f"after denoising{k}\nV = {rec['V_after']:.4f}\n"
                  f"net {rec['net']:+.4f}, gross +{rec['gross']:.4f}, removed {rec['removed']:.4f}",
                  "ground-truth surface"]
        for a, t in zip(ax, titles):
            a.set_title(t, fontsize=8)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.6 / (3.4 * len(rows)), bottom=0.01, wspace=0.0, hspace=0.2)
    fig.savefig(png, dpi=dpi, bbox_inches="tight")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", help="flex-diffusion checkpoint (default: $FLEX_ROOT/runs/chair_main/last.pt)")
    ap.add_argument("--config", help="default: configs/chair.yaml of diffusion-on-superflex")
    ap.add_argument("--cache", default=str(REPO_ROOT / "data/cache/val_chair_occluded.pt"), help="team cache")
    ap.add_argument("--n", type=int, default=100, help="objects to run, evenly spread over the cache")
    ap.add_argument("--indices", type=int, nargs="+", help="run exactly these objects instead of --n")
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--K", type=int, default=1, help="completions per object")
    ap.add_argument("--seed", type=int, default=0, help="object i is completed with seed + i, as in eval.py")
    ap.add_argument("--rank_by", choices=("net", "gross"), default="net")
    ap.add_argument("--t_star", type=int, help="noise level (default: config, 400)")
    ap.add_argument("--steps", type=int, help="respaced reverse grid (default: config, 100)")
    ap.add_argument("--anchor", action="store_true", default=None, help="anchor well-supported slots (default: off)")
    ap.add_argument("--resolution", type=int, default=128, help="voxels along the longest side")
    ap.add_argument("--device", help="default: cuda if available")
    ap.add_argument("--out_dir", default="top_added_volume")
    a = ap.parse_args(argv)

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    settings = {k: getattr(a, k) for k in ("t_star", "steps", "anchor") if getattr(a, k) is not None}
    ds = D.load_cache(a.cache)
    indices = a.indices or spread_indices(len(ds), a.n)
    model = D.load(a.ckpt, a.config, device, **settings)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records, shapes, t0 = [], {}, time.time()
    for done, i in enumerate(indices, 1):
        obj = D.get_object(ds, i, device)
        res = model.complete(obj["x_in"], a.K, seed=a.seed + i)
        v = volume_change(res.before_roundtrip, res.completions, a.resolution, raw=res.before, device=device)
        shown = int(np.argsort(v[a.rank_by], kind="stable")[(a.K - 1) // 2])          # median completion
        rec = {"index": i, "model_id": obj["model_id"], "seed": a.seed + i, "K": a.K, "shown": shown,
               "V_before_raw": v["V_before_raw"], "V_before": v["V_before"],
               **{k: float(v[k].mean()) for k in ("V_after", "net", "gross", "removed")}}
        records.append(rec)
        shapes[i] = (res.before_roundtrip, {k: x[shown:shown + 1] for k, x in res.completions.items()})
        print(f"[{done}/{len(indices)}] #{i}: V {rec['V_before']:.4f} -> {rec['V_after']:.4f}  "
              f"net {rec['net']:+.4f}  gross +{rec['gross']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    records.sort(key=lambda r: (-r[a.rank_by], r["index"]))
    top = records[:a.top]
    run = {"seed": a.seed, "K": a.K, "rank_by": a.rank_by, **{k: res.settings[k] for k in ("t_star", "steps", "anchor")},
           "resolution": a.resolution, "ckpt": a.ckpt, "config": a.config, "cache": str(a.cache)}
    with open(out_dir / "volumes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    (out_dir / "volumes.json").write_text(json.dumps({**run, "objects": records}, indent=1))
    chosen = {"indices": [r["index"] for r in top], "model_ids": [r["model_id"] for r in top],
              "seeds": [r["seed"] for r in top], "completions": [r["shown"] for r in top], **run}
    (out_dir / "top_indices.json").write_text(json.dumps(chosen, indent=1))
    rows = [{"record": r, "obj": D.get_object(ds, r["index"]), "before": shapes[r["index"]][0],
             "after": shapes[r["index"]][1]} for r in top]
    figure(rows, out_dir / "top_added_volume.png")
    if top[-1][a.rank_by] <= 0:
        print(f"note: not all of the top {len(top)} gained volume ({a.rank_by} <= 0)")
    print(f"top {len(top)} by {a.rank_by}: {chosen['indices']}\nwrote {out_dir.resolve()}")
    return chosen


if __name__ == "__main__":
    main()
