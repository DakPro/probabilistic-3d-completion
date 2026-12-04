"""Unconditional prior metrics (PLAN §6) and the ablation driver (PLAN §7).

prior_metrics(ckpt, ref='gt'|'fits', n=None): |S| = |R| = number of val chairs (or n).
  ref='gt'   paper protocol: 2048-pt FPS of the ShapeNet val surfaces (pointcloud.npz on Drive), or the npz
             given in data.ref_points_val (the SYNTHETIC stand-in on CPU).
  ref='fits' decoded val fits (the model on its own representation).
  + 'oracle' row: decoded TRAIN fits vs the same reference (SuperDec representation ceiling).
  Frames: 'raw' (ONet frame, default) and 'norm' (LION-style per-shape bbox-centre / unit max-abs).
  3 seeds, mean +- std. Writes <eval.out_root>/<run>/prior_<ref>.json and appends a table to RESULTS.md.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from . import CHAIR, repo_path
from . import geometry as G
from .metrics import mmd_cov_1nna

METRICS = ("1-NNA-CD", "COV-CD", "MMD-CD")


def _dev():
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def fps_cloud(points: torch.Tensor, n: int, device=None) -> torch.Tensor:
    device = device or _dev()
    out = []
    for p in points:
        p = torch.as_tensor(p, dtype=torch.float32, device=device)[None]
        idx = G.fps(p, n)
        out.append(p[0, idx[0]].cpu())
    return torch.stack(out)


def reference_gt(cfg, names, n_points, cache_dir=None) -> torch.Tensor:
    """(N, n_points, 3) reference surfaces for val chairs `names`, raw ONet frame."""
    cache = Path(cache_dir) / f"ref_gt_val_{n_points}_{len(names)}.pt" if cache_dir else None
    if cache is not None and cache.exists():
        d = torch.load(cache, weights_only=False)
        if list(d["names"]) == list(names):
            return d["points"]
    if cfg.data.get("ref_points_val"):
        from .data import load_points
        pts = load_points(cfg.data.ref_points_val, names)
    else:
        root = Path(cfg.data.shapenet_root) / cfg.data.get("category", CHAIR)
        pts = [np.load(root / n / "pointcloud.npz")["points"] for n in names]
    ref = fps_cloud(pts, n_points)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"names": list(names), "points": ref}, cache)
    return ref


def _frames(X):
    return {"raw": X, "norm": G.normalize_unit(X)}


def _summ(vals: list) -> dict:
    out = {}
    for k in METRICS:
        v = np.array([x[k] for x in vals], dtype=np.float64)
        out[k] = float(v.mean())
        out[k + "_std"] = float(v.std())
    return out


@torch.no_grad()
def prior_metrics(ckpt, ref: str = "gt", n=None, seeds=None, frames=("raw", "norm"), steps=None, write=True,
                  log=print) -> dict:
    from .data import fits_to_params, load_split
    from .train import load, sample_tokens, clip_box_of
    net, diffusion, codec, cfg = load(ckpt)
    ev = cfg.get("eval", {})
    n_points, per_prim = int(ev.get("n_points", 2048)), int(ev.get("per_prim", 1000))
    seeds = list(seeds if seeds is not None else ev.get("seeds", [0, 1, 2]))
    steps = int(steps or ev.get("sample_steps", 100))
    val = load_split(cfg.data, "val")
    n = int(n or len(val["names"]))
    val = {k: v[:n] for k, v in val.items()}
    out_dir = repo_path(ev.get("out_root", "std-diffusion/eval")) / cfg.run_name
    t0 = time.time()
    if ref == "gt":
        R = reference_gt(cfg, list(val["names"]), n_points, cache_dir=repo_path(ev.get("out_root", "std-diffusion/eval")))
    elif ref == "fits":
        R = G.decode_points(fits_to_params(val), n_points=n_points, per_prim=per_prim)
    else:
        raise ValueError(ref)
    Rf = _frames(R)
    clip = None
    if cfg.diffusion.get("clip_x0", False):
        from .data import make_datasets
        clip = clip_box_of(cfg, codec, make_datasets(cfg)[1])
    model, oracle = {f: [] for f in frames}, {f: [] for f in frames}
    tr = load_split(cfg.data, "train")
    nvalid = []
    for s in seeds:
        tok = sample_tokens(net, diffusion, codec, n, steps, seed=s, clip=clip)
        p = codec.decode(torch.nan_to_num(tok))
        nvalid.append(p["exist"].reshape(n, -1).sum(1))
        S = G.decode_points(p, n_points=n_points, per_prim=per_prim)
        Sf = _frames(S)
        rng = np.random.default_rng(s)
        pick = rng.choice(len(tr["names"]), size=min(n, len(tr["names"])), replace=False)
        O = G.decode_points(fits_to_params({k: v[pick] for k, v in tr.items()}), n_points=n_points, per_prim=per_prim)
        Of = _frames(O)
        for f in frames:
            model[f].append(mmd_cov_1nna(Sf[f], Rf[f]))
            oracle[f].append(mmd_cov_1nna(Of[f], Rf[f]))
        log(f"[prior] seed {s}: model {model[frames[0]][-1]} | oracle {oracle[frames[0]][-1]}")
    nv = torch.cat(nvalid).float()
    res = {"ckpt": str(ckpt), "run": cfg.run_name, "ref": ref, "n": n, "seeds": seeds, "steps": steps,
           "n_points": n_points, "data_source": cfg.data.get("source", "unknown"),
           "model": {f: _summ(model[f]) for f in frames}, "oracle": {f: _summ(oracle[f]) for f in frames},
           "sample_n_valid": {"mean": float(nv.mean()), "max": int(nv.max()), "min": int(nv.min())},
           "seconds": round(time.time() - t0, 1)}
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"prior_{ref}.json").write_text(json.dumps(res, indent=1))
        append_results_md(res, repo_path(ev.get("results_md", "std-diffusion/RESULTS.md")))
    return res


def results_table(rows: list[dict], frames=("raw", "norm")) -> str:
    """Markdown rows: one line per (result, row kind, frame)."""
    lines = ["| run | ref | row | frame | 1-NNA-CD (%) | COV-CD (%) | MMD-CD | n | seeds | data |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for kind in ("model", "oracle"):
            for f in frames:
                if f not in r[kind]:
                    continue
                m = r[kind][f]
                lines.append(f"| {r['run']} | {r['ref']} | {kind} | {f} | {m['1-NNA-CD']:.2f} ± {m['1-NNA-CD_std']:.2f}"
                             f" | {m['COV-CD']:.2f} ± {m['COV-CD_std']:.2f} | {m['MMD-CD']:.5f} | {r['n']} | "
                             f"{len(r['seeds'])} | {r['data_source']} |")
    return "\n".join(lines)


def append_results_md(res: dict, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = "" if path.exists() else ("# std-diffusion results\n\nGenerated by `std_diffusion.evaluate`. Paper "
                                     "(Table 1, chair, unconditional): 1-NNA 53.80 %, COV 51.31 %.\n")
    with open(path, "a") as f:
        f.write(f"{head}\n### {res['run']} vs {res['ref']} ({time.strftime('%Y-%m-%d %H:%M')}, {res['steps']} steps)\n\n")
        f.write(results_table([res]) + "\n")


# ----------------------------------------------------------------------------- ablations (PLAN §7)
def ablations(grid="configs/ablations.yaml", rows=None, train_missing=True, refs=("gt", "fits"), n=None,
              log=print, **overrides) -> dict:
    """Retrain every row of the grid (each is a full training run; auto-resumes) and evaluate it.
    grid yaml: {base: chair.yaml, rows: {A0: [dotlist...], ...}}. Returns {row: {ref: result}}."""
    from .train import _resolve_cfg_path, load_cfg, run, run_dir_of
    gpath = _resolve_cfg_path(grid)
    g = OmegaConf.load(gpath)
    base = gpath.parent / g.base
    out = {}
    for rid, dots in g.rows.items():
        if rows is not None and rid not in rows:
            continue
        dots = list(dots) + [f"run_name=abl_{rid}"]
        cfg = load_cfg(base, dots, **overrides)
        rd = run_dir_of(cfg)
        done = (rd / "last.pt").exists() and torch.load(rd / "last.pt", map_location="cpu",
                                                        weights_only=False)["epoch"] >= int(cfg.train.epochs)
        if not done:
            if not train_missing:
                log(f"[ablation] {rid}: not trained, skipped")
                continue
            log(f"[ablation] {rid}: training {dots}")
            run(base, dots, log=log, **overrides)
        out[rid] = {r: prior_metrics(rd / "last.pt", ref=r, n=n, log=log) for r in refs}
    if out:
        lines = ["| row | ref | 1-NNA-CD (%) | COV-CD (%) | MMD-CD |", "|---|---|---|---|---|"]
        for rid, rr in out.items():
            for r, res in rr.items():
                m = res["model"]["raw"]
                lines.append(f"| {rid} | {r} | {m['1-NNA-CD']:.2f} ± {m['1-NNA-CD_std']:.2f} | "
                             f"{m['COV-CD']:.2f} ± {m['COV-CD_std']:.2f} | {m['MMD-CD']:.5f} |")
        log("\n".join(lines))
    return out
