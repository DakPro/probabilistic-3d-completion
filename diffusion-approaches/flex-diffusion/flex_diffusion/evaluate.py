"""Prior evaluation (std-diffusion PLAN 6, flex PLAN 2.5) and the ablation driver (PLAN 2.6).

prior_metrics(ckpt, ref='gt'|'fits', n=None, seeds=None, frames=None, zero_deform=False)
    |S| = |R| = n (default: all 677 val chairs). S = n EMA samples decoded with decode_points (equal-distance
    samples -> sdf overlap filter -> FPS 2048). R = 2048-pt FPS of the ShapeNet val surfaces (ref='gt', paper
    protocol) or the decoded val pseudo-GT (ref='fits'). MMD-CD, COV-CD, 1-NNA-CD in the raw ONet frame and with
    LION per-shape normalisation; mean +- std over seeds.
    zero_deform=True: the same flex-trained samples with tau = b = 0, decoded as rigid (PLAN 2.5 extra row).
oracle_metrics(cfg, ref)  decoded TRAIN fits vs ref (representation ceiling).
table(ckpt, ...)          all rows -> eval_dir/<run>/prior_*.json + a markdown table appended to RESULTS.md.
ablations(grid)           retrain every row of configs/ablations.yaml, then prior metrics (Colab).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from . import PROJECT_DIR, load_cfg, repo_path
from . import data as D
from . import geometry as G
from . import metrics as MT


def _dev():
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def decode_set(p: dict, n_points: int = 2048, per_prim: int = 1000, seed: int = 0, batch: int = 32,
               zero_deform: bool = False, verbose: bool = False) -> torch.Tensor:
    """Param dict (N objects) -> (N, n_points, 3) float32 via geometry.decode_points (on GPU if available)."""
    q = G.to_torch({k: p[k] for k in G.PARAM_KEYS if k in p}, torch.float64, _dev())
    if zero_deform:
        q = G.rigidify(q)
    g = torch.Generator().manual_seed(seed)
    N = q["scale"].shape[0]
    out, t0 = [], time.time()
    for i in range(0, N, batch):
        out.append(G.decode_points(G.index(q, slice(i, i + batch)), n_points, per_prim, generator=g).cpu())
        if verbose:
            print(f"  decoded {min(i + batch, N)}/{N}  {time.time() - t0:.0f}s", flush=True)
    return torch.cat(out)


def _limit(p: dict, n: Optional[int], seed: int = 0, random: bool = False):
    N = len(p["names"])
    if n is None or n >= N:
        return p
    idx = np.random.default_rng(seed).choice(N, n, replace=False) if random else np.arange(n)
    return G.index(p, idx)


def fits_points(cfg, split: str = "val", n: Optional[int] = None, seed: int = 0, random: bool = False,
                cache: bool = True) -> torch.Tensor:
    """Decoded pseudo-GT fits (val: ref='fits'; train: oracle row). Cached in data_dir."""
    ec = cfg.eval
    path = Path(cfg.paths.data_dir) / f"fits_{split}_n{n}_s{seed}_r{int(random)}_{ec.n_points}_{ec.per_prim}.pt"
    if cache and path.exists():
        return torch.load(path, weights_only=False)["points"]
    p = _limit(D._load_split(cfg, split), n, seed, random)
    X = decode_set(p, int(ec.n_points), int(ec.per_prim), seed=seed, batch=int(ec.batch), verbose=True)
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"points": X, "names": list(p["names"])}, path)
    return X


def gt_points(cfg, n: Optional[int] = None, cache: bool = True, max_pool: Optional[int] = None) -> torch.Tensor:
    """2048-pt FPS of the ShapeNet val chair surfaces (<shapenet>/<cat>/<id>/pointcloud.npz 'points'), in the same
    order as the val pseudo-GT. max_pool: random pre-subsample before FPS (default: all points on GPU, 30k on
    CPU)."""
    ec = cfg.eval
    names = list(D._load_split(cfg, "val")["names"])[: (n or None)]
    path = Path(cfg.paths.data_dir) / f"gt_val_n{len(names)}_{ec.n_points}.pt"
    if cache and path.exists():
        return torch.load(path, weights_only=False)["points"]
    root = Path(str(cfg.paths.shapenet)) / str(cfg.data.category)
    dev = _dev()
    max_pool = max_pool or (None if dev == "cuda" else 30000)
    g = torch.Generator().manual_seed(0)
    out, t0 = [], time.time()
    for i, nm in enumerate(names):
        pts = torch.as_tensor(np.load(root / nm / "pointcloud.npz")["points"], dtype=torch.float32)
        if max_pool and pts.shape[0] > max_pool:
            pts = pts[torch.randperm(pts.shape[0], generator=g)[:max_pool]]
        idx = G.fps(pts[None].to(dev), int(ec.n_points), generator=g)
        out.append(pts[idx[0].cpu()])
        if (i + 1) % 100 == 0:
            print(f"  gt {i + 1}/{len(names)}  {time.time() - t0:.0f}s", flush=True)
    X = torch.stack(out)
    if cache:
        torch.save({"points": X, "names": names}, path)
    return X


def ref_points(cfg, ref: str, n: Optional[int] = None) -> torch.Tensor:
    if ref == "gt":
        return gt_points(cfg, n)
    if ref == "fits":
        return fits_points(cfg, "val", n)
    raise ValueError(ref)


def _metrics(S, R, frames, batch=None) -> dict:
    out = {}
    dev = _dev()
    batch = batch or (32 if dev == "cuda" else 8)      # (batch, 2048, 2048) distance blocks
    for fr in frames:
        s, r = (S, R) if fr == "raw" else (MT.normalize_lion(S), MT.normalize_lion(R))
        out[fr] = MT.mmd_cov_1nna(s, r, "l2", batch=batch, device=dev)
    return out


def _aggregate(per_seed: list) -> dict:
    agg = {}
    for fr in per_seed[0]:
        agg[fr] = {}
        for k in ("mmd", "cov", "1nna", "1nna_s", "1nna_r"):
            v = np.array([ps[fr][k] for ps in per_seed])
            agg[fr][k] = {"mean": float(v.mean()), "std": float(v.std()), "values": v.tolist()}
    return agg


@torch.no_grad()
def prior_metrics(ckpt, ref: str = "gt", n: Optional[int] = None, seeds=None, frames=None, zero_deform=False,
                  out: Optional[str] = None, label: str = "", cfg=None) -> dict:
    from .train import load, sample_tokens
    net, diff, codec, ck_cfg = load(ckpt)
    cfg = cfg or load_cfg(ck_cfg)
    ec = cfg.eval
    seeds = list(seeds if seeds is not None else ec.seeds)
    frames = list(frames if frames is not None else ec.frames)
    n = n if n is not None else (ec.n if ec.n is not None else None)
    R = ref_points(cfg, ref, n)
    n = R.shape[0]
    steps = int(cfg.diffusion.get("steps", 100))
    per_seed, t0 = [], time.time()
    for s in seeds:
        tok = sample_tokens(net, diff, codec, n, steps, seed=1000 + s)
        p = codec.decode(tok.double())
        S = decode_set(p, int(ec.n_points), int(ec.per_prim), seed=s, batch=int(ec.batch), zero_deform=zero_deform)
        m = _metrics(S, R, frames)
        m["n_valid_mean"] = float(G.active_mask(p).sum(1).float().mean())
        per_seed.append(m)
        print(f"[eval] seed {s}: " + json.dumps({fr: {k: round(v, 5) for k, v in m[fr].items()
                                                      if k in ('mmd', 'cov', '1nna')} for fr in frames}), flush=True)
    res = {"row": "deformations zeroed" if zero_deform else "model", "ckpt": str(ckpt), "ref": ref, "n": n,
           "seeds": seeds, "frames": frames, "label": label, "metrics": _aggregate([{f: ps[f] for f in frames}
                                                                                    for ps in per_seed]),
           "n_valid_mean": float(np.mean([ps["n_valid_mean"] for ps in per_seed])),
           "seconds": time.time() - t0}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    return res


@torch.no_grad()
def oracle_metrics(cfg, ref: str = "gt", n: Optional[int] = None, seeds=(0,), frames=None, label="",
                   out: Optional[str] = None) -> dict:
    """Decoded random subsets of TRAIN fits (size |R|) vs ref: the representation ceiling."""
    frames = list(frames or cfg.eval.frames)
    R = ref_points(cfg, ref, n)
    per_seed = []
    for s in seeds:
        S = fits_points(cfg, "train", R.shape[0], seed=s, random=True)
        per_seed.append(_metrics(S, R, frames))
    res = {"row": "oracle (train fits)", "ref": ref, "n": R.shape[0], "seeds": list(seeds), "frames": frames,
           "label": label, "metrics": _aggregate(per_seed)}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1))
    return res


def _fmt_row(name, res, frame="raw"):
    m = res["metrics"].get(frame)
    if m is None:
        return None
    f = lambda k, s=100: f"{m[k]['mean'] * s:.2f} ± {m[k]['std'] * s:.2f}"
    return (f"| {name} | {res['ref']} | {frame} | {res['n']} | {len(res['seeds'])} | {f('1nna')} | {f('cov')} | "
            f"{m['mmd']['mean'] * 1e3:.3f} | {res.get('label', '')} |")


def write_markdown(rows: list, title: str, paths) -> str:
    head = ["", f"### {title}", "",
            "| row | ref | frame | n | seeds | 1-NNA-CD % | COV-CD % | MMD-CD (x1e-3) | note |",
            "|---|---|---|---|---|---|---|---|---|"]
    lines = head + [r for r in rows if r]
    txt = "\n".join(lines) + "\n"
    for p in paths:
        p = Path(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as f:
            f.write(txt)
    return txt


def table(ckpt, refs=("gt", "fits"), n=None, seeds=None, label: str = "", zero_deform_row=True, oracle_row=True,
          results_md=None) -> dict:
    """All rows of the main results table: model, deformations zeroed, oracle; for each ref; both frames."""
    from .train import load
    _, _, _, ck_cfg = load(ckpt)
    cfg = load_cfg(ck_cfg)
    run = Path(ckpt).parent.name if Path(ckpt).is_file() else Path(ckpt).name
    ed = Path(cfg.paths.eval_dir) / run
    allres, rows = {}, []
    for ref in refs:
        r = prior_metrics(ckpt, ref, n, seeds, out=str(ed / f"prior_{ref}.json"), label=label, cfg=cfg)
        allres[f"model_{ref}"] = r
        if zero_deform_row:
            allres[f"zero_{ref}"] = prior_metrics(ckpt, ref, n, seeds, zero_deform=True, label=label, cfg=cfg,
                                                  out=str(ed / f"prior_{ref}_zerodeform.json"))
        if oracle_row:
            allres[f"oracle_{ref}"] = oracle_metrics(cfg, ref, n, label=label,
                                                     out=str(ed / f"prior_{ref}_oracle.json"))
    for fr in cfg.eval.frames:
        for k, r in allres.items():
            rows.append(_fmt_row(f"{run}: {r['row']}", r, fr))
    paths = results_md or [ed / "RESULTS.md", PROJECT_DIR / "RESULTS.md"]
    txt = write_markdown(rows, f"Prior metrics, {run} ({time.strftime('%Y-%m-%d %H:%M')})", paths)
    print(txt)
    return allres


def ablations(grid="configs/ablations.yaml", ids=None, base="configs/chair.yaml", train_runs=True, ref="gt",
              n=None, seeds=(0,), results_md=None, **overrides) -> dict:
    """Retrain every ablation row (full 4000-epoch runs unless overridden, e.g. train__epochs=1000) and evaluate it."""
    from omegaconf import OmegaConf
    from . import train as T
    gp = Path(grid)
    gp = gp if gp.is_absolute() or gp.exists() else PROJECT_DIR / gp
    g = OmegaConf.to_container(OmegaConf.load(str(gp)))
    ids = ids or list(g.keys())
    out, rows = {}, []
    for aid in ids:
        dl = [f"{k}={v if v is not None else 'null'}" for k, v in (g[aid] or {}).items()]
        dl.append(f"train.run_name=abl_{aid}")
        kw = dict(overrides)
        cfg = load_cfg(base, dl, **kw)
        run_dir = Path(cfg.paths.runs_dir) / f"abl_{aid}"
        if train_runs:
            run_dir = Path(T.run(base, dl, **kw))
        r = prior_metrics(run_dir / "last.pt", ref, n, seeds, label=f"ablation {aid}",
                          out=str(Path(cfg.paths.eval_dir) / f"abl_{aid}" / f"prior_{ref}.json"))
        out[aid] = r
        for fr in r["frames"]:
            rows.append(_fmt_row(f"{aid} {g[aid]}", r, fr))
    paths = results_md or [Path(load_cfg(base).paths.eval_dir) / "RESULTS.md", PROJECT_DIR / "RESULTS.md"]
    print(write_markdown(rows, "Ablations", paths))
    return out


def gallery(ckpt, n: int = 16, png=None, seed: int = 0) -> str:
    from . import train as T
    return T.preview(ckpt, n, png, seed)


@torch.no_grad()
def check_gt_frame(cfg=None, n: int = 20) -> dict:
    """Sanity check of the 'raw ONet frame' assumption: Chamfer-L1 between decoded val fits and the ShapeNet GT
    cloud should be close to the pseudo-GT csv's chamfer-L1 (a frame mismatch gives values >> 0.05)."""
    import pandas as pd
    cfg = cfg or load_cfg()
    p = D._load_split(cfg, "val")
    G2 = gt_points(cfg, n, cache=False)
    F2 = decode_set(_limit(p, n), int(cfg.eval.n_points), int(cfg.eval.per_prim))
    cd = MT.chamfer_l1(F2.to(G2), G2).numpy()
    m = pd.read_csv(str(repo_path(cfg.data.pseudo_gt) / "val_metrics.csv"))
    ref = m.set_index("index").loc[p["rows"][:n], "chamfer-L1"].to_numpy()
    res = {"cd_l1_decoded_fit_vs_gt_mean": float(cd.mean()), "csv_chamfer_l1_mean": float(ref.mean()),
           "per_object": [[float(a), float(b)] for a, b in zip(cd, ref)]}
    print(json.dumps({k: v for k, v in res.items() if k != "per_object"}))
    return res
