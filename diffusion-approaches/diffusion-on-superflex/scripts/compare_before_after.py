#!/usr/bin/env python
"""Fit before vs after denoising, K=1, on a few chairs of a team cache.

    input | before (raw robust SuperFlex fit) | after denoising | ground-truth surface      (one row per chair)

    python diffusion-approaches/diffusion-on-superflex/scripts/compare_before_after.py \
        --ckpt $FLEX_ROOT/runs/chair_main/last.pt --cache data/cache/val_chair_occluded.pt \
        --indices 3 17 42 99 --out_dir figs/before_after

Writes before_after.{png,pdf,csv,json} to --out_dir and prints the table.

The numbers are model-evaluation-standard/eval.py's (its functions, imported): volumetric IoU against q_occ (A1),
Chamfer-L1 to the GT surface (A1), one-way Chamfer input -> prediction (A2), computed with K=1. Object i uses seed + i
for the noise and for the surface sampling. 'before' and 'after' are sampled from the same random state, and that state
is the one eval.py is in when it samples, so 'after' repeats `eval.py --K 1 --seed S` for the object.

Colours: both mesh panels colour the primitives by volume rank (the slot order the diffusion works in). 'before' is
reordered for the drawing only; its numbers are computed on the raw SuperFlex output.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import diffusion_on_superflex as D  # noqa: E402  (also puts flex-diffusion on sys.path)
from flex_diffusion import eval_modules  # noqa: E402

N_EXAMPLES = 4
STAGES = ("before", "after")
METRICS = ("iou", "cd_l1", "ucd", "n_prims")
_FROM_EVAL = {"iou": "A1_medoid_iou", "cd_l1": "A1_medoid_cd_l1", "ucd": "A2_ucd_mean"}   # K=1: medoid = the sample


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="flex-diffusion checkpoint (default: the package default)")
    ap.add_argument("--config", default=None, help="default: diffusion-on-superflex/configs/chair.yaml")
    ap.add_argument("--cache", required=True, help="team cache with GT surface, e.g. val_chair_occluded.pt")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--indices", type=int, nargs=N_EXAMPLES, default=None,
                       help=f"{N_EXAMPLES} cache objects (default: spread evenly over the cache)")
    which.add_argument("--from_json", default=None,
                       help='{"indices": [...], "seed": S}, as written by top_added_volume.py')
    ap.add_argument("--seed", type=int, default=None,
                    help="object i uses seed + i (default: the --from_json seed, else 0)")
    ap.add_argument("--out_dir", default="compare_before_after")
    ap.add_argument("--t_star", type=int, default=None, help="noise level (default: config)")
    ap.add_argument("--steps", type=int, default=None, help="size of the respaced reverse grid (default: config)")
    ap.add_argument("--anchor", action=argparse.BooleanOptionalAction, default=None,
                    help="anchor well-supported slots (default: config, which has it off)")
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--dpi", type=int, default=200)
    return ap.parse_args(argv)


def choose_objects(args, n: int):
    """(indices, seed) from --indices / --from_json / the default spread; --seed wins over the JSON's seed."""
    seed = args.seed
    if args.from_json:
        spec = json.loads(Path(args.from_json).read_text())
        indices = [int(i) for i in spec["indices"]]
        if seed is None:
            seed = spec.get("seed")
    elif args.indices is not None:
        indices = list(args.indices)
    else:   # first and last object and two in between; fewer rows if the cache is smaller than N_EXAMPLES
        indices = sorted({int(i) for i in np.linspace(0, n - 1, N_EXAMPLES).round()})
    if not indices:
        raise SystemExit("no objects to show: 'indices' is empty")
    bad = [i for i in indices if not 0 <= i < n]
    if bad:
        raise SystemExit(f"indices {bad} are outside the cache (0 .. {n - 1})")
    return indices, 0 if seed is None else int(seed)


def json_mismatches(path, settings: dict) -> list:
    """Settings recorded in the --from_json file (top_added_volume.py writes them) under which this run's completions
    differ from the ones that file's objects were picked on."""
    spec = json.loads(Path(path).read_text())
    return [f"{k}: {path} has {spec[k]!r}, this run has {settings[k]!r}"
            for k in ("K", "seed", "t_star", "steps", "anchor") if k in spec and spec[k] != settings[k]]


def fit_metrics(params: dict, obj: dict, sampler, seed: int) -> dict:
    """eval.py's scores of one assembly (batch 1) against one cache object."""
    ev = eval_modules()["eval"]
    out = {k: v.float().contiguous() for k, v in params.items()}
    dev = out["scale"].device
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        torch.randint(0, 2 ** 62, (1,))   # eval.py's sampler draws its noise seed here, before the surface sampling
        surf, occ = ev.superquadrics_to_surf_and_occ(out, obj["q_pts"], sampler)
        scores = ev.evaluate_object(obj["x_in"], obj["surface"], obj["q_pts"], obj["q_occ"], surf, occ)
    res = {name: float(scores[key]) for name, key in _FROM_EVAL.items()}
    res["n_prims"] = int((out["exist"] > 0.5).sum())
    return res


def volume_ordered(model, params: dict) -> dict:
    """The same primitives with slots sorted as the codec sorts them (for matching colours only)."""
    perm = model.codec.permutation({k: v.detach().cpu().double() for k, v in params.items()})[0].cpu()
    return {k: v.detach().cpu()[:, perm].contiguous() for k, v in params.items()}


def _numbers(m: dict) -> str:
    return (f"IoU {m['iou']:.3f}   CD-L1 {m['cd_l1']:.4f}\n"
            f"input→pred {m['ucd']:.4f}   prims {m['n_prims']:g}")


def make_figure(rows: list, mean: dict, caption: str) -> Figure:
    n = len(rows)
    height = 3.5 * n + 1.1
    fig = Figure(figsize=(3.3 * 4, height))
    for r, row in enumerate(rows):
        both = {k: torch.cat([row["before"][k].cpu(), row["after"][k].cpu()]) for k in row["before"]}
        lim = D.row_limit(row["x_in"], row["surface"], both)           # one half-width for the whole row
        axes = [fig.add_subplot(n, 4, 4 * r + c + 1, projection="3d") for c in range(4)]
        D.draw_input_panel(axes[0], row["x_in"], lim)
        D.draw_mesh_panel(axes[1], row["before"], lim)
        D.draw_mesh_panel(axes[2], row["after"], lim)
        D.draw_surface_panel(axes[3], row["surface"], lim)
        titles = ["Partial input", "Before: SuperFlex fit\n" + _numbers(row["metrics"]["before"]),
                  "After denoising\n" + _numbers(row["metrics"]["after"]), "Ground-truth surface"]
        for ax, title in zip(axes, titles):
            ax.set_title(title, fontsize=9, pad=0)
        axes[0].text2D(0.0, 0.5, f"#{row['index']}", transform=axes[0].transAxes, va="center", ha="right",
                       fontsize=10, fontweight="bold", rotation=90)
    means = "     |     ".join(f"mean {s}:  " + _numbers(mean[s]).replace("\n", "   ") for s in STAGES)
    fig.suptitle(f"{caption}\n{means}", fontsize=9, y=1 - 0.12 / height)
    fig.subplots_adjust(left=0.03, right=0.99, top=1 - 1.1 / height, bottom=0.01, wspace=0.02, hspace=0.18)
    return fig


def format_table(rows: list, mean: dict) -> str:
    head = f"{'object':>7} {'stage':<7} {'IoU':>7} {'CD-L1':>8} {'in->pred':>9} {'prims':>6}"
    line = lambda who, s, m: (f"{who:>7} {s:<7} {m['iou']:7.3f} {m['cd_l1']:8.4f} {m['ucd']:9.4f} "
                              f"{m['n_prims']:6g}")
    body = [line(f"#{r['index']}", s, r["metrics"][s]) for r in rows for s in STAGES]
    return "\n".join([head, *body, "-" * len(head), *(line("mean", s, mean[s]) for s in STAGES)])


def save_tables(out_dir: Path, rows: list, mean: dict, settings: dict):
    per_object = [{"index": r["index"], "model_id": r["model_id"], "seed": r["seed"], **r["metrics"]} for r in rows]
    (out_dir / "before_after.json").write_text(
        json.dumps({"settings": settings, "per_object": per_object, "mean": mean}, indent=2))
    with open(out_dir / "before_after.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "model_id", "seed", "stage", *METRICS])
        for r in per_object:
            for s in STAGES:
                w.writerow([r["index"], r["model_id"], r["seed"], s, *(r[s][m] for m in METRICS)])
        for s in STAGES:
            w.writerow(["mean", "", "", s, *(mean[s][m] for m in METRICS)])


def main(argv=None):
    args = parse_args(argv)
    ds = D.load_cache(args.cache)
    indices, seed = choose_objects(args, len(ds))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    given = {k: getattr(args, k) for k in ("t_star", "steps", "anchor") if getattr(args, k) is not None}
    model = D.load(args.ckpt, args.config, device, **given)
    # eval.py's surface sampler, with the arguments its main() uses
    sampler = eval_modules()["eval"].EqualDistanceSamplerSQ(n_samples=256, D_eta=0.05, D_omega=0.05)

    rows = []
    for i in indices:
        obj = D.get_object(ds, i, device)
        res = model.complete(obj["x_in"], K=1, seed=seed + i)
        params = {"before": res.before, "after": res.completions}
        rows.append({"index": i, "model_id": obj["model_id"], "seed": seed + i,
                     "x_in": obj["x_in"], "surface": obj["surface"],
                     "before": volume_ordered(model, res.before), "after": res.completions,
                     "metrics": {s: fit_metrics(params[s], obj, sampler, seed + i) for s in STAGES}})
    mean = {s: {m: float(np.mean([r["metrics"][s][m] for r in rows])) for m in METRICS} for s in STAGES}

    ckpt = args.ckpt or "package default"
    settings = {"ckpt": ckpt, "config": args.config, "cache": args.cache, "indices": indices, "seed": seed, "K": 1,
                "device": device, "t_star": res.settings["t_star"], "t_start": res.t_start,
                "steps": res.settings["steps"], "reverse_steps": res.n_steps, "anchor": res.settings["anchor"]}
    for msg in json_mismatches(args.from_json, settings) if args.from_json else []:
        print(f"WARNING: different completions than in the JSON's run -- {msg}")
    caption = (f"K=1, seed {seed}, t* = {settings['t_star']} (starts at t = {res.t_start}, {res.n_steps} reverse "
               f"steps), anchoring {'on' if settings['anchor'] else 'off'}.  Colour = volume rank of the primitive.  "
               "IoU: higher is better; distances: lower is better.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = make_figure(rows, mean, caption)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"before_after.{ext}", dpi=args.dpi, bbox_inches="tight")
    save_tables(out_dir, rows, mean, settings)
    print(format_table(rows, mean))
    print(f"Saved -> {out_dir}/before_after.{{png,pdf,csv,json}}")
    return {"rows": rows, "mean": mean, "settings": settings}


if __name__ == "__main__":
    main()
