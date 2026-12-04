"""Compare std-diffusion (DoSs on rigid SuperDec superquadrics, 15-dim tokens) and flex-diffusion (the same model on
SuperFlex superquadrics with tapering and bending, 23-dim tokens) on equal footing.

Stages (each one caches its result under --out, so figures and the report never resample):

  completion  The team protocol of model-evaluation-standard/eval.py, run in-process for the stage-2 samplers
              "std-diffusion" and "flex-diffusion" (registered at runtime by each folder's complete.register()) and the
              "deterministic" SuperFlex baseline: same val objects (the first --max_objects of the partial cache, as
              eval.py), same K, same seed, same RNG order as eval.main() (seed -> build sampler -> loop). Per object it
              keeps eval.py's A1/A2/A3/B1/B2/B3, the IoU and Chamfer-L1 of every one of the K samples (best-of-K) and
              the K outdicts. The GT surface is the input cache's own 'surface' points, as in eval.py; --clean_cache is
              only the fallback for old caches without them (different frame: Chamfer-based numbers are then off).
  ceiling     IoU of the fits each model was trained on (SuperDec fits / SuperFlex pseudo-GT, val): the per-object
              `iou` column of the metrics csvs (upstream evaluation, full clean shape).
  prior       1-NNA / COV / MMD (squared-L2 CD, PointFlow/LION protocol) from each folder's own prior_metrics, with
              the same n, seeds, sampling steps, points per cloud and ONE shared reference set (ShapeNet val surfaces,
              FPS-2048), plus each folder's oracle row (train fits vs the same reference) and, optionally, each model
              against its own val fits.
  uncond      A few unconditional samples per model and the nearest shared-reference val chair of each (by CD).
  timing      Training time from the run logs / checkpoints (the 'timing' entry and timing.jsonl written by both
              train.py files, else the legacy per-epoch logs), parameter count, val loss; sampling time per shape at
              100 steps, batch 1 and batched; completion time per object.
  figures     completion_grid.{png,pdf}: per val chair, partial input | GT surface | deterministic |
              std samples + best-of-K | flex samples + best-of-K, IoU on every panel.
              uncond_nn.{png,pdf}: unconditional samples next to their nearest GT chair. Team renderer
              (model-evaluation-standard/render_3d_gallery.py).
  report      results.json + RESULTS.md.

CLI (from the repo root or anywhere):
    python diffusion-approaches/diffusion-comparison/compare_std_flex.py \
        --std_ckpt  <std run>/last.pt  --flex_ckpt <flex run>/last.pt \
        --partial_cache val_chair_partial.pt \
        --shapenet_root .../ShapeNet --K 10 --max_objects 100 --seed 0 --out <dir>
Python:
    import compare_std_flex as C; res = C.run(C.parse_args([...]))
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
APPROACHES = HERE.parent                                              # diffusion-approaches/ (std-, flex-diffusion)
REPO = Path(os.environ.get("MVP_REPO", APPROACHES.parent)).resolve()  # repo root (team code, pseudo-GT, checkpoints)
os.environ.setdefault("SUPERFLEX_PVCNN", "torch")
CHAIR = "03001627"
MODELS = ("std-diffusion", "flex-diffusion", "deterministic")
SHORT = {"std-diffusion": "std", "flex-diffusion": "flex", "deterministic": "det"}
TITLE = {"std-diffusion": "std-diffusion (SuperDec, rigid)", "flex-diffusion": "flex-diffusion (SuperFlex)",
         "deterministic": "SuperFlex deterministic"}
DEFAULT_DET = ("latent-variable-superflex/checkpoints/robust/ckpt.pt",
               "latent-variable-superflex/checkpoints/robust/config.yaml")
STAGES = ("completion", "ceiling", "prior", "uncond", "timing", "figures", "report")


# ============================================================================ environment
def setup_paths():
    for d in (REPO / "latent-variable-superflex", REPO / "model-evaluation-standard",
              APPROACHES / "flex-diffusion", APPROACHES / "std-diffusion"):
        p = str(d)
        if p not in sys.path:
            sys.path.insert(0, p)


def team() -> dict:
    """model-evaluation-standard modules {samplers, eval, render_3d_gallery}, imported unchanged."""
    setup_paths()
    import matplotlib
    matplotlib.use("Agg")
    import flex_diffusion
    return flex_diffusion.eval_modules()


def rpath(p) -> Path:
    p = Path(str(p))
    return p if p.is_absolute() else (REPO / p if (REPO / p).exists() or not p.exists() else p.resolve())


def ckpt_file(p) -> Path:
    p = rpath(p)
    return p / "last.pt" if p.is_dir() else p


def _now(device) -> float:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if torch.is_tensor(x):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


def _dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(_jsonable(obj), indent=1))


def _load_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


# ============================================================================ samplers
def _patch_det_cpu(S):
    """DeterministicSampler builds SuperFlex right after samplers.load_class_from_repo re-imports `superflex`, whose
    decoder defaults to device='cuda'. Without CUDA, switch those defaults after the import (runtime only, through
    flex_diffusion.complete._cpu_defaults; no shared file is edited)."""
    if getattr(S.load_class_from_repo, "_cpu_patched", False):
        return
    orig = S.load_class_from_repo

    def wrapped(*a, **k):
        cls = orig(*a, **k)
        if not torch.cuda.is_available():
            from flex_diffusion.complete import _cpu_defaults
            _cpu_defaults()
        return cls

    wrapped._cpu_patched = True
    S.load_class_from_repo = wrapped


def sampler_class(name: str):
    S = team()["samplers"]
    if name == "std-diffusion":
        from std_diffusion import complete as SC
        SC.register(name)
    elif name == "flex-diffusion":
        from flex_diffusion import complete as FC
        FC.register(name)
    elif name == "deterministic":
        _patch_det_cpu(S)
    return S.string_to_sampler[name]


# ============================================================================ val data (team caches)
class EvalData:
    """The input (partial) val cache, read as eval.py reads it. y_gt is the cache's own 'surface' points (same frame as
    the input). Only for old caches without them: the clean cache's points matched by model id, which are in a
    different frame (eval.py's and render_3d_gallery.py's fallback)."""

    def __init__(self, partial_cache, clean_cache=None, max_objects=None):
        self.ev = team()["eval"]
        self.partial = self.ev.CachedShapeNet(str(partial_cache))
        self.clean = self.clean_idx = None
        if "surface" in self.partial.data:
            self.gt_source = "input cache surface points"
        else:
            if clean_cache is None:
                raise SystemExit(f"{partial_cache} has no GT 'surface' points: rebuild it with "
                                 "model-evaluation-standard/build_cache.py (or pass --clean_cache)")
            print("WARNING: GT surface from the clean cache, which is in a different frame; Chamfer-based metrics "
                  "and the GT surface column will be off. Rebuild the input cache with build_cache.py.", flush=True)
            self.clean = self.ev.CachedShapeNet(str(clean_cache))
            self.clean_idx = {str(m): i for i, m in enumerate(self.clean.model_ids)}
            self.gt_source = "clean cache points (different frame)"
        n = len(self.partial)
        self.n = min(n, int(max_objects)) if max_objects else n
        self.ids = [str(self.partial.model_ids[i]) for i in range(self.n)]

    def item(self, i: int, device="cpu") -> dict:
        s = self.partial[i]
        mid = str(self.partial.model_ids[i])
        y_gt = (s["surface"] if self.clean is None else self.clean[self.clean_idx[mid]]["points"]).float()
        out = {"index": i, "model_id": mid, "x_in": s["points"].float(), "q_pts": s["points_iou"].float(),
               "q_occ": s["occupancies"].bool(), "y_gt": y_gt}
        return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in out.items()}


# ============================================================================ 1a. completion (eval.py protocol)
def _mean_scores(objs, key):
    tot, cnt = {}, {}
    for o in objs:
        for k, v in (o.get(key) or {}).items():
            if v is None or not math.isfinite(float(v)):
                continue
            tot[k] = tot.get(k, 0.0) + float(v)
            cnt[k] = cnt.get(k, 0) + 1
    return {k: tot[k] / cnt[k] for k in tot}, cnt


def summarize_completion(objs) -> dict:
    s, cnt = _mean_scores(objs, "eval_py")
    out = {"eval_py": s, "eval_py_counts": cnt, "n_objects": len(objs)}
    out["bestofK_iou"] = float(np.mean([max(o["iou_k"]) for o in objs]))
    out["mean_sample_iou"] = float(np.mean([np.mean(o["iou_k"]) for o in objs]))
    out["bestofK_cd_l1"] = float(np.mean([min(o["cd_k"]) for o in objs]))
    out["time_s_per_object"] = float(np.mean([o["time_s"] for o in objs]))
    out["frame_check_ucd_x_in_to_y_gt"] = float(np.mean([o["frame_check"] for o in objs]))
    return out


@torch.no_grad()
def run_completion(name, ckpt, cfg, data: EvalData, K: int, seed: int, device: str, out_dir: Path,
                   force: bool = False, log=print) -> dict:
    f = Path(out_dir) / "completion" / f"{SHORT[name]}_K{K}_seed{seed}_n{data.n}.pt"
    if f.exists() and not force:
        res = torch.load(f, weights_only=False)
        if res.get("gt_surface") == data.gt_source:
            log(f"[completion] {name}: cached {f}")
            return res
        log(f"[completion] {name}: {f} was scored against another GT surface, recomputing")
    ev = data.ev
    # eval.main(): seed, build the sampler, then loop over the first n objects with the same surface sampler,
    # re-seeding with seed + i per object.
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = _now(device)
    smp = sampler_class(name)(str(ckpt), None if cfg is None else str(cfg), device)
    load_s = _now(device) - t0
    eqs = ev.EqualDistanceSamplerSQ(n_samples=256, D_eta=0.05, D_omega=0.05)
    objs = []
    for i in range(data.n):
        torch.manual_seed(seed + i)
        np.random.seed(seed + i)
        it = data.item(i, device)
        x_in, q_pts, q_occ, y_gt = it["x_in"], it["q_pts"], it["q_occ"], it["y_gt"]
        t1 = _now(device)
        out_k = smp.sample_superquadrics(x_in, K)
        dt = _now(device) - t1
        pred_surf, pred_occ = ev.superquadrics_to_surf_and_occ(out_k, q_pts, eqs)
        nb = smp.native_best_idx(out_k)
        sc = ev.evaluate_object(x_in, y_gt, q_pts, q_occ, pred_surf, pred_occ, native_best_idx=nb)  # == eval.py
        rec = {"index": i, "model_id": it["model_id"], "time_s": dt, "eval_py": sc, "native_best_idx": nb}
        Kk = pred_occ.shape[0]
        rec["iou_k"] = [float(ev.binary_iou(pred_occ[k], q_occ)) for k in range(Kk)]
        rec["cd_k"] = [float(ev.chamfer_l1(pred_surf[k], y_gt)) for k in range(Kk)]
        rec["frame_check"] = float(torch.cdist(x_in, y_gt).min(1).values.mean())
        rec["outdict"] = {k: v.detach().float().cpu() for k, v in out_k.items() if torch.is_tensor(v)}
        objs.append(rec)
        log(f"[completion] {name} {i + 1}/{data.n} {it['model_id'][:8]}: A1 IoU {sc['A1_medoid_iou']:.3f} "
            f"best-of-{Kk} {max(rec['iou_k']):.3f} ({dt:.1f} s)")
    res = {"model": name, "ckpt": str(ckpt), "config": None if cfg is None else str(cfg), "K": K, "seed": seed,
           "n_objects": data.n, "device": device, "load_s": load_s, "gt_surface": data.gt_source, "objects": objs,
           "summary": summarize_completion(objs)}
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(res, f)
    return res


def check_against_eval_main(name, ckpt, cfg, partial_cache, clean_cache, K, seed, max_objects, ours: dict,
                            out_dir, log=print) -> dict:
    """Run the unmodified eval.main() (sys.argv in-process, as superflex-diffusion's run_standard does) for one
    model and compare its summary with our per-object loop (`ours` = run_completion(...)['summary']['eval_py'])."""
    ev = team()["eval"]
    sampler_class(name)
    out = Path(out_dir) / "completion" / f"eval_main_{SHORT[name]}_K{K}_seed{seed}.json"
    cfg = cfg if cfg is not None else ckpt_file(ckpt).parent / "config.yaml"   # eval.py requires --config
    argv = ["eval.py", "--ckpt", str(ckpt), "--config", str(cfg), "--model", name, "--partial_cache",
            str(partial_cache), "--K", str(K), "--seed", str(seed), "--out", str(out)]
    if clean_cache is not None:
        argv += ["--clean_cache", str(clean_cache)]
    Path(str(out) + ".progress.jsonl").unlink(missing_ok=True)   # left by an interrupted check: start over
    if max_objects:
        argv += ["--max_objects", str(max_objects)]
    old = sys.argv
    try:
        sys.argv = argv
        ev.main()
    finally:
        sys.argv = old
    ref = json.loads(out.read_text())["metrics"]
    diff = {k: abs(ref[k] - ours[k]) for k in ref if k in ours and ref[k] is not None}   # null = undefined (NaN)
    res = {"model": name, "eval_main": ref, "ours": ours, "abs_diff": diff, "max_abs_diff": max(diff.values()),
           "same_keys": sorted(k for k in ref if k != "time_infer_s" and ref[k] is not None) == sorted(ours)}
    log(f"[check] {name}: eval.main() vs in-process loop, max |diff| = {res['max_abs_diff']:.2e}")
    return res


# ============================================================================ 1b. representation ceiling
def _flex_val_names(flex_cfg) -> list:
    from flex_diffusion import data as FD
    from flex_diffusion import repo_path
    pg = repo_path(flex_cfg.data.pseudo_gt)
    f = FD.load_fits(str(pg / "val.npz"), str(pg / "val_metrics.csv"), category=str(flex_cfg.data.category))
    return [str(n) for n in f["names"]]


def _csv_iou(path, ids=None) -> dict:
    import pandas as pd
    df = pd.read_csv(str(path), dtype={"category": str})
    if "category" in df:
        df = df[df["category"].astype(str).str.strip().str.zfill(8) == CHAIR]
    df = df.drop_duplicates("name")
    if ids is not None:
        df = df[df["name"].astype(str).isin(set(ids))]
    out = {"n": int(len(df))}
    for col in ("iou", "chamfer-L1"):
        if col in df:
            v = df[col].astype(float)
            out[col] = {"mean": float(v.mean()) if v.notna().any() else None,
                        "median": float(v.median()) if v.notna().any() else None, "n_valid": int(v.notna().sum())}
    return out


def run_ceiling(std_cfg, flex_cfg, data: EvalData, out_dir: Path, force=False, log=print):
    f = Path(out_dir) / f"ceiling_csv_n{data.n}.json"
    if f.exists() and not force:
        return _load_json(f)
    from flex_diffusion import repo_path as frepo
    from std_diffusion import repo_path as srepo
    csvs = {"std-diffusion": srepo(std_cfg.data.val_csv) if std_cfg.data.get("val_csv") else None,
            "flex-diffusion": frepo(flex_cfg.data.pseudo_gt) / "val_metrics.csv"}
    common = common_val_ids(std_cfg, flex_cfg)
    res = {"csv": {}, "n_objects": data.n, "n_common_ids": len(common)}
    for m, path in csvs.items():
        if path is None or not Path(path).exists():
            res["csv"][m] = {"error": f"no metrics csv ({path})"}
            continue
        res["csv"][m] = {"path": str(path), "all_val": _csv_iou(path), "common_ids": _csv_iou(path, common),
                         "eval_objects": _csv_iou(path, data.ids)}
    _dump(res, f)
    log("[ceiling] metrics csv, completion objects: " + json.dumps(
        {m: (c.get("eval_objects", {}).get("iou") or {}).get("mean") for m, c in res["csv"].items()}))
    return res


# ============================================================================ 1c. generative metrics
def common_val_ids(std_cfg, flex_cfg) -> list:
    from std_diffusion.data import load_split
    s = set(str(n) for n in load_split(std_cfg.data, "val")["names"])
    return [n for n in _flex_val_names(flex_cfg) if n in s]


def shared_reference(names, n_points, source, shapenet_root=None, ref_npz=None, pool=None, cache=None, log=print):
    """(N, n_points, 3) FPS clouds of the val chairs `names` in the raw ONet frame: ShapeNet pointcloud.npz
    (source='shapenet', the paper protocol) or a (names, points) npz (source='npz', e.g. the SYNTHETIC CPU stand-in
    std-diffusion/data/synthetic/std_val_points.npz). FPS = std_diffusion.evaluate.fps_cloud."""
    if cache is not None and Path(cache).exists():
        d = torch.load(cache, weights_only=False)
        if list(d["names"]) == list(names) and d["source"] == source:
            return d["points"]
    from std_diffusion.evaluate import fps_cloud
    g = np.random.default_rng(0)
    if source == "shapenet":
        root = Path(str(shapenet_root)) / CHAIR
        pts = [np.load(root / n / "pointcloud.npz")["points"] for n in names]
    elif source == "npz":
        from std_diffusion.data import load_points
        pts = list(load_points(rpath(ref_npz), names).numpy())
    else:
        raise ValueError(source)
    if pool:
        pts = [p[g.choice(len(p), pool, replace=False)] if len(p) > pool else p for p in pts]
    t0 = time.time()
    R = fps_cloud(pts, n_points)
    log(f"[prior] shared reference ({source}): {tuple(R.shape)} in {time.time() - t0:.0f} s")
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"names": list(names), "source": source, "points": R}, cache)
    return R


@contextlib.contextmanager
def _patched(mod, name, value):
    old = getattr(mod, name)
    setattr(mod, name, value)
    try:
        yield
    finally:
        setattr(mod, name, old)


def _norm_std(block) -> dict:
    """std prior_metrics block {frame: {'1-NNA-CD': %, ..._std}} -> {frame: {metric: {mean, std}}} (%, MMD raw)."""
    out = {}
    for fr, m in block.items():
        key = "lion" if fr == "norm" else fr
        out[key] = {"1-NNA": {"mean": m["1-NNA-CD"], "std": m["1-NNA-CD_std"]},
                    "COV": {"mean": m["COV-CD"], "std": m["COV-CD_std"]},
                    "MMD": {"mean": m["MMD-CD"], "std": m["MMD-CD_std"]}}
    return out


def _norm_flex(block) -> dict:
    out = {}
    for fr, m in block.items():
        out[fr] = {"1-NNA": {"mean": 100 * m["1nna"]["mean"], "std": 100 * m["1nna"]["std"]},
                   "COV": {"mean": 100 * m["cov"]["mean"], "std": 100 * m["cov"]["std"]},
                   "MMD": {"mean": m["mmd"]["mean"], "std": m["mmd"]["std"]}}
    return out


def _fast_cd():
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import fast_cd
    return fast_cd


def run_prior(std_ckpt, flex_ckpt, R, ref: str, n: int, seeds, steps: int, n_points: int, per_prim: int,
              out_dir: Path, force=False, oracle=True, log=print, fast_cd=True, cd_cache="disk") -> dict:
    """Each folder's prior_metrics with n, seeds, steps, n_points, per_prim forced equal and, for ref='gt', the
    shared reference R (patched in at runtime). ref='fits': each model against its OWN decoded val fits.
    fast_cd: both folders' Chamfer-matrix kernels are swapped at runtime for fast_cd.py (same numbers; cached per
    matrix in memory and, for cd_cache='disk', in <out>/prior/cd_cache/). fast_cd=False: the original kernels."""
    f = Path(out_dir) / "prior" / f"prior_{ref}_n{n}_seeds{'-'.join(map(str, seeds))}_steps{steps}_{n_points}.json"
    if f.exists() and not force:
        return _load_json(f)
    ctx = (_fast_cd().installed(cache_dir=Path(out_dir) / "prior" / "cd_cache", log=log, mode=cd_cache) if fast_cd
           else contextlib.nullcontext())
    with ctx:
        res = _run_prior(std_ckpt, flex_ckpt, R, ref, n, seeds, steps, n_points, per_prim, oracle, log)
    _dump(res, f)
    return res


def _run_prior(std_ckpt, flex_ckpt, R, ref: str, n: int, seeds, steps: int, n_points: int, per_prim: int,
               oracle=True, log=print) -> dict:
    from omegaconf import OmegaConf
    import std_diffusion.evaluate as SE
    import std_diffusion.train as ST
    import flex_diffusion.evaluate as FE
    import flex_diffusion.train as FT
    from flex_diffusion import load_cfg as flex_load_cfg
    dots = [f"eval.n_points={n_points}", f"eval.per_prim={per_prim}"]
    res = {"ref": ref, "n": n, "seeds": list(seeds), "steps": steps, "n_points": n_points, "per_prim": per_prim}

    # --- std-diffusion: evaluate.prior_metrics (its oracle row = random decoded TRAIN SuperDec fits vs the same R)
    orig_load = ST.load

    def std_load(ckpt, device=None):
        net, diff, codec, cfg = orig_load(ckpt, device)
        return net, diff, codec, OmegaConf.merge(cfg, OmegaConf.from_dotlist(dots))

    ref_fn = (lambda cfg, names, n_points, cache_dir=None: R[: len(names)]) if ref == "gt" else SE.reference_gt
    t0 = time.time()
    with _patched(ST, "load", std_load), _patched(SE, "reference_gt", ref_fn):
        r = SE.prior_metrics(str(std_ckpt), ref=ref, n=n, seeds=seeds, frames=("raw", "norm"), steps=steps,
                             write=False, log=log)
    res["std-diffusion"] = {"model": _norm_std(r["model"]), "oracle": _norm_std(r["oracle"]) if oracle else None,
                            "n": r["n"], "seconds": time.time() - t0, "n_valid": r["sample_n_valid"]}

    # --- flex-diffusion: evaluate.prior_metrics + oracle_metrics (decoded TRAIN pseudo-GT vs the same R)
    _, _, _, ck_cfg = FT.load(str(flex_ckpt), "cpu")
    cfg = flex_load_cfg(ck_cfg, dots + [f"diffusion.steps={steps}"])
    orig_ref, orig_fits = FE.ref_points, FE.fits_points
    fits_nocache = lambda *a, **k: orig_fits(*a, **{**k, "cache": False})   # do not write into flex's data_dir
    ref_fn = (lambda c, rr, nn=None: R) if ref == "gt" else (lambda c, rr, nn=None: fits_nocache(c, "val", nn))
    t0 = time.time()
    with _patched(FE, "ref_points", ref_fn), _patched(FE, "fits_points", fits_nocache):
        r = FE.prior_metrics(str(flex_ckpt), ref=ref, n=n, seeds=list(seeds), frames=["raw", "lion"], cfg=cfg)
        o = FE.oracle_metrics(cfg, ref, n, seeds=tuple(seeds), frames=["raw", "lion"]) if oracle else None
    res["flex-diffusion"] = {"model": _norm_flex(r["metrics"]), "oracle": _norm_flex(o["metrics"]) if o else None,
                             "n": r["n"], "seconds": time.time() - t0, "n_valid_mean": r["n_valid_mean"]}
    return res


@torch.no_grad()
def run_uncond(std_ckpt, flex_ckpt, R, names, n: int, seed: int, steps: int, n_points: int, per_prim: int,
               device: str, out_dir: Path, force=False, log=print) -> dict:
    """n unconditional samples per model (each folder's train.sample + its decoding) and, for each, the nearest
    reference chair by squared-L2 Chamfer (the CD of 1-NNA/COV/MMD)."""
    f = Path(out_dir) / "uncond" / f"uncond_n{n}_seed{seed}_steps{steps}_{n_points}.pt"
    if f.exists() and not force:
        return torch.load(f, weights_only=False)
    import std_diffusion.train as ST
    import flex_diffusion.train as FT
    from std_diffusion import geometry as SG
    from std_diffusion.tokens import as_params
    from flex_diffusion import geometry as FG
    from flex_diffusion import metrics as FM
    from flex_diffusion.evaluate import decode_set
    res = {"names": list(names), "n": n, "seed": seed, "steps": steps}
    tup = ST.load(str(std_ckpt), device)
    p = ST.sample(tup, n, seed=seed, steps=steps)
    S = SG.decode_points(p, n_points=n_points, per_prim=per_prim)
    od = as_params(p)
    B, P = od["scale"].shape[:2]
    od.update({"tapering": torch.zeros(B, P, 2), "bending_k": torch.zeros(B, P, 3), "bending_a": torch.zeros(B, P, 3)})
    res["std-diffusion"] = {"outdict": {k: v.float().cpu() for k, v in od.items()}, "points": S}
    p = FT.sample(str(flex_ckpt), n, seed=seed, steps=steps, device=device)
    S = decode_set(p, n_points, per_prim, seed=seed)
    res["flex-diffusion"] = {"outdict": {k: v.float().cpu() for k, v in FG.outdict(p).items()}, "points": S}
    for m in ("std-diffusion", "flex-diffusion"):
        M = FM.cd_matrix(res[m]["points"].float(), R.float(), "l2")
        res[m]["nn_idx"] = M.argmin(1).tolist()
        res[m]["nn_cd"] = M.min(1).values.tolist()
        res[m]["n_prims"] = (res[m]["outdict"]["exist"].reshape(n, -1) > 0.5).sum(1).tolist()
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(res, f)
    log(f"[uncond] nearest-GT CD std {np.mean(res['std-diffusion']['nn_cd']):.4g} | "
        f"flex {np.mean(res['flex-diffusion']['nn_cd']):.4g}")
    return res


# ============================================================================ 2. training and sampling time
def _read_jsonl(path):
    if not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _last_per_epoch(recs, upto=None):
    d = {}
    for r in recs:
        e = int(r["epoch"])
        if upto is None or e <= upto:
            d[e] = r          # a resumed run re-logs the epochs after last.pt; keep the latest record
    return [d[e] for e in sorted(d)]


def _val_series(kind, rd: Path, upto):
    """[(epoch, mean val eps-MSE over the fixed t), ...] and the final train loss."""
    vals, loss = [], None
    if kind == "std":
        recs = _last_per_epoch(_read_jsonl(rd / "log.jsonl"), upto)
        for r in recs:
            if "val_eps_mse" in r:
                vals.append((int(r["epoch"]), float(np.mean(list(r["val_eps_mse"].values())))))
        loss = recs[-1]["loss"] if recs else None
        legacy = sum(float(r["s_per_epoch"]) * _log_every(rd) for r in recs if "s_per_epoch" in r)
        legacy_note = "sum of log.jsonl s_per_epoch x log_every (includes validation/sampling)"
    else:
        rows = []
        if (rd / "log.csv").exists():
            with open(rd / "log.csv") as fh:
                rows = _last_per_epoch(list(csv.DictReader(fh)), upto)
        for r in rows:
            v = [float(r[k]) for k in r if k.startswith("val_t") and r[k] not in ("", None)]
            if v:
                vals.append((int(r["epoch"]), float(np.mean(v))))
        loss = float(rows[-1]["loss"]) if rows else None
        legacy = sum(float(r["sec_epoch"]) for r in rows if r.get("sec_epoch"))
        legacy_note = "sum of log.csv sec_epoch (optimisation loop only)"
    return vals, loss, legacy, legacy_note


def _log_every(rd: Path) -> int:
    try:
        from omegaconf import OmegaConf
        return int(OmegaConf.load(rd / "config.yaml").train.get("log_every", 10))
    except Exception:
        return 10


def training_summary(kind: str, ckpt) -> dict:
    """kind 'std' | 'flex'. Everything from the run dir of `ckpt` (last.pt, timing.jsonl, log.jsonl / log.csv)."""
    f = ckpt_file(ckpt)
    rd = f.parent
    ck = torch.load(f, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg", {})
    epoch, step = int(ck["epoch"]), int(ck["step"])
    if kind == "std":
        from std_diffusion.train import load
        planned = cfg.get("train", {}).get("epochs")
    else:
        from flex_diffusion.train import load
        planned = cfg.get("train", {}).get("epochs")
    net = load(str(f), "cpu")[0]
    out = {"ckpt": str(f), "epochs_done": epoch, "epochs_planned": planned, "steps_done": step,
           "n_params": int(sum(p.numel() for p in net.parameters()))}
    tm = ck.get("timing")
    trecs = _last_per_epoch(_read_jsonl(rd / "timing.jsonl"), epoch)
    if tm:
        out.update({"source": "checkpoint 'timing' (+ timing.jsonl)", "train_s_total": tm["train_s_total"],
                    "wall_s_total": tm["wall_s_total"], "steps_timed": tm["steps_timed"],
                    "sessions": tm["sessions"], "device_name": tm["device_name"]})
        out["ms_per_step"] = 1e3 * tm["train_s_total"] / max(tm["steps_timed"], 1)
        if trecs:
            out["s_per_epoch_train_median"] = float(np.median([r["train_s"] for r in trecs]))
            out["s_per_epoch_wall_median"] = float(np.median([r["wall_s"] for r in trecs]))
        out["s_per_epoch_train_mean"] = tm["train_s_total"] / max(epoch, 1)
        out["s_per_epoch_wall_mean"] = tm["wall_s_total"] / max(epoch, 1)
        if trecs and len(trecs) < epoch:
            out["timing_note"] = (f"timing.jsonl covers {len(trecs)} of {epoch} epochs (run started before the timing "
                                  "fields existed?): totals cover only the timed epochs")
    vals, loss, legacy, note = _val_series(kind, rd, epoch)
    if not tm:   # runs that predate the timing fields: std's log is wall-ish, flex's is the optimisation loop
        key = "wall" if kind == "std" else "train"
        out.update({"source": f"legacy logs: {note}" + ("; ms/step from it" if kind == "std" else ""),
                    f"{key}_s_total": legacy if legacy else None,
                    "device_name": "not logged (run predates the timing fields)"})
        out[f"s_per_epoch_{key}_mean"] = legacy / max(epoch, 1) if legacy else None
        out["ms_per_step"] = 1e3 * legacy / max(step, 1) if legacy else None
    out["legacy_estimate_s"] = legacy
    out["legacy_estimate_note"] = note
    out["final_train_loss"] = loss
    if vals:
        best = min(vals, key=lambda v: v[1])
        out.update({"val_eps_mse_final": vals[-1][1], "val_eps_mse_final_epoch": vals[-1][0],
                    "val_eps_mse_best": best[1], "val_eps_mse_best_epoch": best[0],
                    "val_note": "mean eps-MSE of the EMA net over the fixed val timesteps (T-scaled 10/100/500/900)"})
    return out


@torch.no_grad()
def sampling_time(kind: str, ckpt, device: str, steps: int = 100, n_single: int = 3, batch: int = 64,
                  seed: int = 0) -> dict:
    """Seconds per shape of the reverse process alone (tokens; decoding to params is negligible), at `steps`
    respaced ancestral steps, for batch 1 (n_single shapes one by one) and one batch of `batch` shapes."""
    if kind == "std":
        from std_diffusion.train import load, sample_tokens
    else:
        from flex_diffusion.train import load, sample_tokens
    net, diff, codec, _ = load(str(ckpt_file(ckpt)), device)
    sample_tokens(net, diff, codec, n=1, steps=2, seed=seed, batch=1)        # warm-up (kernels, allocator)
    single = []
    for j in range(n_single):
        t = _now(device)
        sample_tokens(net, diff, codec, n=1, steps=steps, seed=seed + j, batch=1)
        single.append(_now(device) - t)
    t = _now(device)
    sample_tokens(net, diff, codec, n=batch, steps=steps, seed=seed, batch=batch)
    tb = _now(device) - t
    from std_diffusion.train import device_name
    return {"steps": steps, "s_per_shape_batch1": float(np.mean(single)), "n_single": n_single, "batch": batch,
            "s_per_shape_batched": tb / batch, "device": device, "device_name": device_name(device),
            "threads": torch.get_num_threads()}


# ============================================================================ 3. figures (team renderer)
PANEL_W, PANEL_H, DPI = 2.9, 3.1, 300          # render_3d_gallery main() / superflex_diffusion.viz
INPUT_COLOR, GT_COLOR = "#235789", "#5f5f5f"


def _rg():
    return team()["render_3d_gallery"]


def _mesh(od: dict, b: int = 0):
    return _rg().build_superquadric_mesh({k: v.float().cpu() for k, v in od.items()}, b, n_u=32, n_v=33)


def _draw_mesh(ax, mesh):
    import matplotlib.pyplot as plt
    quads, normals, _, ids = mesh
    if len(quads):
        _rg().render_shaded_mesh(ax, quads, normals, plt.get_cmap("tab20")(ids % 20)[:, :3])


def _draw_points(ax, pts, color, s):
    x = np.asarray(pts, dtype=float).reshape(-1, 3)
    ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=color, s=s, alpha=0.90, edgecolors="none", depthshade=True)


def _note(ax, text):       # superflex_diffusion.viz.note
    ax.text2D(0.5, 0.0, text, transform=ax.transAxes, va="top", ha="center", fontsize=8.5, color="0.2")


def _row_label(ax, text):  # render_3d_gallery main()
    ax.text2D(-0.06, 0.5, text, transform=ax.transAxes, va="center", ha="right", fontsize=10, fontweight="bold")


def _lim(core, extra=(), grow=1.5, pad=1.04):
    """Half-width for render_3d_gallery.setup_3d_ax (its box is centred on the origin) that holds every (..., 3) array
    in core and extra, but at most `grow` x what core alone needs (so one exploded sample does not shrink the row)."""
    ext = lambda arrays: max((float(np.abs(np.asarray(a)).max()) for a in arrays if np.size(a)), default=0.0) * pad
    l0 = ext(core) or 0.5
    return min(max(l0, ext(extra)), grow * l0)


def _clip(mesh, lim, margin=1.02):
    """Drop the faces that leave the panel's cube (matplotlib 3D does not clip, so an exploded sample would paint
    over its neighbours). Returns (mesh, n_faces_dropped); the panel caption says 'clipped' when > 0."""
    quads, normals, centers, ids = mesh
    if not len(quads):
        return mesh, 0
    keep = (np.abs(quads) <= margin * lim).all(axis=(1, 2))
    return (quads[keep], normals[keep], centers[keep], ids[keep]), int((~keep).sum())


def _save(fig, prefix, dpi=DPI):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    return str(prefix.with_suffix(".png"))


def completion_grid(data: EvalData, comp: dict, idxs, n_show: int, prefix, label="", dpi=DPI):
    """Rows: val chairs. Columns: partial input | GT surface | deterministic | std samples 1..n_show |
    std best-of-K | flex samples 1..n_show | flex best-of-K. Every prediction panel: eval.py IoU against the input
    cache's occupancies and Chamfer-L1 to the GT surface."""
    import matplotlib.pyplot as plt
    have = [m for m in MODELS if m in comp]
    cols = ["Partial Input X", "GT Surface (ShapeNet)"]
    if "deterministic" in have:
        cols.append("Deterministic SuperFlex")
    for m in ("std-diffusion", "flex-diffusion"):
        if m in have:
            K = comp[m]["K"]
            cols += [f"{SHORT[m]} Sample {k + 1}" for k in range(min(n_show, K))] + [f"{SHORT[m]} Best of {K} (Oracle)"]
    rows = []
    for i in idxs:
        it = data.item(i)
        panels = [("points", it["x_in"].numpy(), INPUT_COLOR, 4.0, f"{len(it['x_in'])} visible pts"),
                  ("points", it["y_gt"].numpy(), GT_COLOR, 1.5,
                   "complete object" if data.clean is None else "clean cache (different frame)")]
        for m in [x for x in ("deterministic", "std-diffusion", "flex-diffusion") if x in have]:   # = column order
            o = comp[m]["objects"][i]
            od = o["outdict"]
            if m == "deterministic":
                panels.append(("mesh", _mesh(od, 0), f"IoU {o['iou_k'][0]:.2f} | CD {o['cd_k'][0]:.4f}"))
                continue
            Kk = len(o["iou_k"])
            for k in range(min(n_show, Kk)):
                panels.append(("mesh", _mesh(od, k), f"IoU {o['iou_k'][k]:.2f} | CD {o['cd_k'][k]:.4f}"))
            b = int(np.argmax(o["iou_k"]))
            panels.append(("mesh", _mesh(od, b), f"IoU {o['iou_k'][b]:.2f} | CD {o['cd_k'][b]:.4f} (#{b + 1})"))
        core = [it["x_in"].numpy(), it["y_gt"].numpy()]
        extra = [p[1][0] for p in panels if p[0] == "mesh"]
        rows.append((f"Idx {i}\n{it['model_id'][:10]}", panels, _lim(core, extra)))
    nr, nc = len(rows), len(cols)
    fig = plt.figure(figsize=(PANEL_W * nc, PANEL_H * nr + (0.5 if label else 0)))
    for r, (lab, panels, lim) in enumerate(rows):
        for c, p in enumerate(panels):
            ax = fig.add_subplot(nr, nc, r * nc + c + 1, projection="3d")
            _rg().setup_3d_ax(ax, cols[c] if r == 0 else None, lim=lim)
            if p[0] == "points":
                _draw_points(ax, p[1], p[2], p[3])
                _note(ax, p[4])
            else:
                mesh, cut = _clip(p[1], lim)
                _draw_mesh(ax, mesh)
                _note(ax, p[2] + (" | clipped" if cut else ""))
            if c == 0:
                _row_label(ax, lab)
    if label:
        fig.suptitle(label, fontsize=13, fontweight="bold", color="#b00000")
    H = fig.get_figheight()
    plt.subplots_adjust(left=0.06, right=0.995, top=1 - (0.95 if label else 0.45) / H, bottom=0.3 / H, wspace=-0.04,
                        hspace=0.12)
    png = _save(fig, prefix, dpi)
    plt.close(fig)
    return png


def uncond_grid(unc: dict, R: torch.Tensor, names, prefix, n_rows=None, label="", dpi=DPI):
    """Rows: sample i. Columns: std sample | its nearest reference chair | flex sample | its nearest reference chair
    (raw ONet frame; CD = squared-L2 Chamfer, as in 1-NNA/COV/MMD)."""
    import matplotlib.pyplot as plt
    n = unc["n"] if n_rows is None else min(n_rows, unc["n"])
    cols = ["std Sample", "Nearest GT Chair (std)", "flex Sample", "Nearest GT Chair (flex)"]
    fig = plt.figure(figsize=(PANEL_W * 4, PANEL_H * n + (0.5 if label else 0)))
    for i in range(n):
        for g, m in enumerate(("std-diffusion", "flex-diffusion")):
            u = unc[m]
            mesh = _mesh(u["outdict"], i)
            j = u["nn_idx"][i]
            gt = R[j].numpy()
            lim = _lim([gt], [mesh[0]])
            ax = fig.add_subplot(n, 4, i * 4 + 2 * g + 1, projection="3d")
            _rg().setup_3d_ax(ax, cols[2 * g] if i == 0 else None, lim=lim)
            mesh, cut = _clip(mesh, lim)
            _draw_mesh(ax, mesh)
            _note(ax, f"{u['n_prims'][i]} prims" + (" | clipped" if cut else ""))
            if g == 0:
                _row_label(ax, f"Sample {i + 1}")
            ax = fig.add_subplot(n, 4, i * 4 + 2 * g + 2, projection="3d")
            _rg().setup_3d_ax(ax, cols[2 * g + 1] if i == 0 else None, lim=lim)
            _draw_points(ax, gt, GT_COLOR, 1.5)
            _note(ax, f"{str(names[j])[:10]} | CD {u['nn_cd'][i]:.2e}")
    if label:
        fig.suptitle(label, fontsize=13, fontweight="bold", color="#b00000")
    H = fig.get_figheight()
    plt.subplots_adjust(left=0.08, right=0.99, top=1 - (0.95 if label else 0.45) / H, bottom=0.3 / H, wspace=-0.04,
                        hspace=0.12)
    png = _save(fig, prefix, dpi)
    plt.close(fig)
    return png


# ============================================================================ 4. report
COMPLETION_ROWS = [  # (key, block, arrow, label)
    ("A1_medoid_iou", "eval_py", "↑", "A1 medoid IoU"),
    ("A1_native_iou", "eval_py", "↑", "A1 native IoU (method's own best guess)"),
    ("A1_medoid_cd_l1", "eval_py", "↓", "A1 medoid CD-L1"),
    ("A1_native_cd_l1", "eval_py", "↓", "A1 native CD-L1"),
    ("A2_ucd_mean", "eval_py", "↓", "A2 UCD mean (obs. -> pred.)"),
    ("A2_ucd_worst", "eval_py", "↓", "A2 UCD worst"),
    ("A3_unseen_iou", "eval_py", "↑", "A3 unseen-region IoU"),
    ("B1_energy_score", "eval_py", "↓", "B1 energy score"),
    ("B2_auroc", "eval_py", "↑", "B2 error-detection AUROC (near-surface)"),
    ("B3_ause_rel", "eval_py", "↓", "B3 AUSE, relative to random"),
    ("bestofK_iou", None, "↑", "best-of-K IoU (oracle)"),
    ("mean_sample_iou", None, "↑", "mean IoU over the K samples"),
    ("time_s_per_object", None, "↓", "completion time per object (s, all K)"),
]


def _f(v, fmt="{:.4f}"):
    return "–" if v is None or (isinstance(v, float) and not math.isfinite(v)) else fmt.format(v)


def _pm(d, scale=1.0, fmt="{:.2f}"):
    return "–" if not d else f"{fmt.format(d['mean'] * scale)} ± {fmt.format(d['std'] * scale)}"


def _secs(s):
    if s is None:
        return "–"
    return f"{s / 3600:.2f} h" if s >= 3600 else (f"{s / 60:.1f} min" if s >= 60 else f"{s:.1f} s")


def write_report(results: dict, out_dir: Path) -> str:
    L = []
    meta = results["meta"]
    L.append("# std-diffusion vs flex-diffusion\n")
    if meta.get("label"):
        L.append(f"> **{meta['label']}**\n")
    L.append(f"Generated by `diffusion-approaches/diffusion-comparison/compare_std_flex.py` on {meta['time']} ({meta['device_name']}). "
             f"Arrows: ↑ higher is better, ↓ lower is better, →50 closer to 50 % is better. Raw numbers: "
             f"`results.json`.\n")
    comp = results.get("completion") or {}
    if comp:
        any_m = next(iter(comp.values()))
        L.append(f"## 1a. Completion IoU and the team metrics (model-evaluation-standard/eval.py protocol)\n")
        L.append(f"Same {any_m['n_objects']} val objects (first of the input cache), seed {any_m['seed']}. "
                 "Unconditional priors complete a scan through each folder's stage-2 adapter (`complete.py`: init fit "
                 "on the scan, SDEdit from t*, RePaint anchoring of the primitives supported by visible points). "
                 f"GT surface: {any_m.get('gt_surface', '?')}.\n")
        head = "| metric | | " + " | ".join(TITLE[m] for m in MODELS if m in comp) + " | n objects / K / seed |"
        L += [head, "|" + "---|" * (3 + len(comp))]
        for key, block, arrow, lab in COMPLETION_ROWS:
            vals = []
            for m in MODELS:
                if m not in comp:
                    continue
                s = comp[m]["summary"]
                v = s.get(block, {}).get(key) if block else s.get(key)
                if m == "deterministic" and comp[m]["K"] == 1 and key in ("B1_energy_score", "B2_auroc", "B3_ause_rel", "bestofK_iou",
                                                                         "mean_sample_iou"):
                    v = None   # K=1: no diversity / uncertainty
                vals.append(_f(v, "{:.2f}" if key.startswith("time") else "{:.4f}"))
            if all(v == "–" for v in vals):
                continue
            nk = " / ".join(f"{SHORT[m]} {comp[m]['n_objects']}/{comp[m]['K']}/{comp[m]['seed']}" for m in comp)
            L.append(f"| {lab} | {arrow} | " + " | ".join(vals) + f" | {nk} |")
        fc = {m: comp[m]["summary"] for m in comp}
        m0 = next(iter(fc.values()))
        L.append(f"\nFrame check (mean UCD of the visible points to the GT surface, should be ≈ 0): "
                 f"{_f(m0['frame_check_ucd_x_in_to_y_gt'])} (GT surface: {any_m.get('gt_surface', '?')}).\n")
    ce = results.get("ceiling")
    if ce:
        L.append("## 1b. Representation ceiling: IoU of the training fits themselves\n")
        L.append("What each representation can reach at best: the fits each prior was trained on (std: SuperDec fits, "
                 "rigid; flex: SuperFlex pseudo-GT). Not a property of the diffusion models.\n")
        L += ["| fit IoU | | std (SuperDec fits) | flex (SuperFlex pseudo-GT) | n (std / flex) |", "|---|---|---|---|---|"]
        for sub, lab in (("all_val", "metrics csv, all val chairs"), ("common_ids", "metrics csv, ids in both"),
                         ("eval_objects", "metrics csv, the completion objects")):
            v, n = [], []
            for m in ("std-diffusion", "flex-diffusion"):
                c = ce["csv"].get(m, {})
                d = c.get(sub, {})
                v.append(_f((d.get("iou") or {}).get("mean")))
                n.append(str((d.get("iou") or {}).get("n_valid", 0)))
            L.append(f"| {lab} (upstream eval, clean shape) | ↑ | {v[0]} | {v[1]} | {' / '.join(n)} |")
        L.append("")
    pr = results.get("prior") or {}
    if pr:
        L.append("## 1c. Generative quality of the unconditional priors\n")
        for ref, r in pr.items():
            what = ("ONE shared reference: FPS clouds of the val chairs' surfaces (" + results["meta"].get("ref_source", "")
                    + ")") if ref == "gt" else "each model against its OWN decoded val fits (not a shared reference)"
            L.append(f"**ref = {ref}**: {what}. n = {r['n']} generated vs {r['n']} reference, seeds {r['seeds']}, "
                     f"{r['steps']} sampling steps, {r['n_points']} points, CD = squared L2. Oracle = n decoded "
                     f"*train* fits of the same representation vs the same reference.\n")
            L += ["| row | frame | 1-NNA % (→50) | COV % ↑ | MMD-CD ↓ (x1e-3) |", "|---|---|---|---|---|"]
            for m in ("std-diffusion", "flex-diffusion"):
                for kind in ("model", "oracle"):
                    blk = (r.get(m) or {}).get(kind)
                    if not blk:
                        continue
                    for fr, v in blk.items():
                        L.append(f"| {SHORT[m]} {kind} | {fr} | {_pm(v['1-NNA'])} | {_pm(v['COV'])} | "
                                 f"{_pm(v['MMD'], 1e3, '{:.3f}')} |")
            L.append("")
    tr = results.get("training") or {}
    st = results.get("sampling_time") or {}
    if tr or st:
        L.append("## 2. Training and sampling time\n")
        L += ["| | | std-diffusion | flex-diffusion |", "|---|---|---|---|"]
        g = lambda m, k: (tr.get(m) or {}).get(k)
        rows = [("GPU / device (training)", "", lambda m: str(g(m, "device_name"))),
                ("parameters", "", lambda m: f"{g(m, 'n_params') / 1e6:.2f} M" if g(m, "n_params") else "–"),
                ("epochs done / planned", "", lambda m: f"{g(m, 'epochs_done')} / {g(m, 'epochs_planned')}"),
                ("steps done", "", lambda m: str(g(m, "steps_done"))),
                ("training time, optimisation loop", "↓", lambda m: _secs(g(m, "train_s_total"))),
                ("training time, wall clock incl. val/sampling/ckpt", "↓", lambda m: _secs(g(m, "wall_s_total"))),
                ("s / epoch (optimisation loop)", "↓", lambda m: _f(g(m, "s_per_epoch_train_mean"), "{:.2f}")),
                ("s / epoch (wall clock)", "↓", lambda m: _f(g(m, "s_per_epoch_wall_mean"), "{:.2f}")),
                ("ms / step", "↓", lambda m: _f(g(m, "ms_per_step"), "{:.1f}")),
                ("final train loss (eps-MSE)", "↓", lambda m: _f(g(m, "final_train_loss"))),
                ("val eps-MSE final (epoch)", "↓", lambda m: f"{_f(g(m, 'val_eps_mse_final'))} ({g(m, 'val_eps_mse_final_epoch')})"),
                ("val eps-MSE best (epoch)", "↓", lambda m: f"{_f(g(m, 'val_eps_mse_best'))} ({g(m, 'val_eps_mse_best_epoch')})"),
                ("timing source", "", lambda m: str(g(m, "source")))]
        for lab, arr, fn in rows:
            if tr:
                L.append(f"| {lab} | {arr} | {fn('std-diffusion')} | {fn('flex-diffusion')} |")
        if st:
            s0 = next(iter(st.values()))
            L.append(f"| sampling s/shape, {s0['steps']} steps, batch 1 (paper: 0.6 s) | ↓ | "
                     f"{_f(st['std-diffusion']['s_per_shape_batch1'], '{:.3f}')} | "
                     f"{_f(st['flex-diffusion']['s_per_shape_batch1'], '{:.3f}')} |")
            L.append(f"| sampling s/shape, {s0['steps']} steps, batch {s0['batch']} | ↓ | "
                     f"{_f(st['std-diffusion']['s_per_shape_batched'], '{:.4f}')} | "
                     f"{_f(st['flex-diffusion']['s_per_shape_batched'], '{:.4f}')} |")
            L.append(f"| sampling device | | {st['std-diffusion']['device_name']} | {st['flex-diffusion']['device_name']} |")
        L.append("\nVal eps-MSE is on each model's own normalised tokens (15 vs 23 channels), so it tracks training "
                 "progress, not cross-model quality.\n")
    figs = results.get("figures") or []
    if figs:
        L.append("## 3. Figures\n")
        L += [f"- `{Path(p).name}` (+ .pdf)" for p in figs]
        L.append("")
    txt = "\n".join(L) + "\n"
    (Path(out_dir) / "RESULTS.md").write_text(txt)
    return txt


# ============================================================================ driver
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--std_ckpt", required=True, help="std-diffusion checkpoint (.pt) or run dir (uses last.pt)")
    ap.add_argument("--flex_ckpt", required=True, help="flex-diffusion checkpoint (.pt) or run dir")
    ap.add_argument("--std_config", default=None, help="std-diffusion config (default: the one in the checkpoint)")
    ap.add_argument("--flex_config", default=None, help="flex-diffusion config for the completion adapter "
                    "(its `complete:` section); default: the one in the checkpoint")
    ap.add_argument("--det_ckpt", default=DEFAULT_DET[0], help="deterministic SuperFlex baseline checkpoint")
    ap.add_argument("--det_config", default=DEFAULT_DET[1])
    ap.add_argument("--no_det", action="store_true", help="skip the deterministic baseline")
    ap.add_argument("--partial_cache", help="input val cache, e.g. val_chair_partial.pt "
                    "(model-evaluation-standard/build_cache.py; holds the GT surface)")
    ap.add_argument("--clean_cache", default=None,
                    help="only for old input caches without GT 'surface' points (wrong frame, see eval.py)")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--K", type=int, default=10, help="samples per object (both diffusion models)")
    ap.add_argument("--det_K", type=int, default=1, help="K for the deterministic baseline (eval.py says --K 1)")
    ap.add_argument("--max_objects", type=int, default=None, help="first N val objects (as eval.py)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=None, help="torch threads (default: 1 on CPU)")
    ap.add_argument("--prior_n", type=int, default=None, help="|S| = |R| (default: all val chairs in both sets)")
    ap.add_argument("--prior_seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--prior_steps", type=int, default=100)
    ap.add_argument("--prior_refs", nargs="+", default=["gt", "fits"], choices=["gt", "fits"])
    ap.add_argument("--no_fast_cd", action="store_true", help="prior: the folders' original Chamfer-matrix kernels "
                    "(default: fast_cd.py, same numbers)")
    ap.add_argument("--cd_cache", default="disk", choices=["mem", "disk", "off"],
                    help="prior: cache of fast_cd matrices (disk: <out>/prior/cd_cache/, resumes per matrix)")
    ap.add_argument("--n_points", type=int, default=2048)
    ap.add_argument("--per_prim", type=int, default=1000)
    ap.add_argument("--ref_source", default="shapenet", choices=["shapenet", "npz"])
    ap.add_argument("--shapenet_root", default="/content/drive/MyDrive/mvp-cache/shapenet/ShapeNet")
    ap.add_argument("--ref_npz", default=None, help="(names, points) npz for --ref_source npz")
    ap.add_argument("--ref_pool", type=int, default=None, help="random pre-subsample before FPS (default: none on "
                    "GPU, 30000 on CPU, as flex-diffusion)")
    ap.add_argument("--n_uncond", type=int, default=8)
    ap.add_argument("--n_vis", type=int, default=4, help="val chairs in the completion figure")
    ap.add_argument("--vis_indices", type=int, nargs="+", default=None)
    ap.add_argument("--n_show", type=int, default=3, help="samples shown per model (plus best-of-K)")
    ap.add_argument("--dpi", type=int, default=DPI)
    ap.add_argument("--time_steps", type=int, default=100)
    ap.add_argument("--time_single", type=int, default=3)
    ap.add_argument("--time_batch", type=int, default=64)
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--force", nargs="*", default=None, help="stages to recompute despite a cache (no value: all)")
    ap.add_argument("--check_eval_main", nargs="*", default=None, choices=list(MODELS),
                    help="also run the unmodified eval.main() for these models and compare (no value: all)")
    ap.add_argument("--label", default="", help="banner for RESULTS.md / figures, e.g. 'SMOKE: numbers meaningless'")
    return ap.parse_args(argv)


def _cfgs(a):
    from omegaconf import OmegaConf
    import std_diffusion.train as ST
    from flex_diffusion import load_cfg as flex_load_cfg
    std_cfg = ST.load_cfg(a.std_config) if a.std_config else OmegaConf.create(
        torch.load(ckpt_file(a.std_ckpt), map_location="cpu", weights_only=False)["cfg"])
    flex_cfg = flex_load_cfg(a.flex_config) if a.flex_config else OmegaConf.create(
        torch.load(ckpt_file(a.flex_ckpt), map_location="cpu", weights_only=False)["cfg"])
    return std_cfg, flex_cfg


def run(a) -> dict:
    setup_paths()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if not device.startswith("cuda"):
        torch.set_num_threads(a.threads or 1)
    elif a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    force = set() if a.force is None else (set(a.force) or set(STAGES))
    log = lambda s: print(s, flush=True)
    from std_diffusion.train import device_name
    std_cfg, flex_cfg = _cfgs(a)
    std_ckpt, flex_ckpt = ckpt_file(a.std_ckpt), ckpt_file(a.flex_ckpt)
    results = _load_json(out / "results.json") or {}
    results["meta"] = {"label": a.label, "time": time.strftime("%Y-%m-%d %H:%M"), "device": device,
                       "device_name": device_name(device), "args": vars(a), "std_ckpt": str(std_ckpt),
                       "flex_ckpt": str(flex_ckpt), "ref_source": a.ref_source,
                       "std_data_source": str(std_cfg.data.get("source", "?"))}
    stages = set(a.stages)
    data = None
    if stages & {"completion", "ceiling", "figures"}:
        if not a.partial_cache:
            raise SystemExit("--partial_cache is needed for completion / ceiling / figures")
        data = EvalData(rpath(a.partial_cache), None if a.clean_cache is None else rpath(a.clean_cache),
                        a.max_objects)
        results["meta"]["gt_surface"] = data.gt_source
    comp = {}
    models = [("std-diffusion", std_ckpt, a.std_config, a.K), ("flex-diffusion", flex_ckpt, a.flex_config, a.K)]
    if not a.no_det:
        models.append(("deterministic", rpath(a.det_ckpt), rpath(a.det_config), a.det_K))
    if "completion" in stages or "figures" in stages:
        for name, ck, cf, K in models:
            if "completion" not in stages:
                f = out / "completion" / f"{SHORT[name]}_K{K}_seed{a.seed}_n{data.n}.pt"
                if not f.exists():
                    continue
                if torch.load(f, weights_only=False).get("gt_surface") != data.gt_source:
                    log(f"[figures] {f} was scored against another GT surface: rerun the completion stage")
                    continue
            comp[name] = run_completion(name, ck, cf, data, K, a.seed, device, out, "completion" in force, log)
        if a.check_eval_main is not None and "completion" in stages:
            todo = a.check_eval_main or [m for m, *_ in models]
            results["eval_main_check"] = {
                name: check_against_eval_main(name, ck, cf, rpath(a.partial_cache),
                                              None if data.clean is None else rpath(a.clean_cache), K, a.seed,
                                              a.max_objects, comp[name]["summary"]["eval_py"], out, log)
                for name, ck, cf, K in models if name in todo and name in comp}
        if comp:
            results["completion"] = {m: {k: v for k, v in r.items() if k != "objects"} for m, r in comp.items()}
            results["completion_per_object"] = {
                m: [{k: v for k, v in o.items() if k != "outdict"} for o in r["objects"]] for m, r in comp.items()}
    if "ceiling" in stages:
        results["ceiling"] = run_ceiling(std_cfg, flex_cfg, data, out, "ceiling" in force, log)
        results.pop("ceiling_per_object", None)      # in results.json written before the frame-mapped ceiling went
    R = names = None
    if stages & {"prior", "uncond"}:
        names = common_val_ids(std_cfg, flex_cfg)
        n = min(a.prior_n or len(names), len(names))
        names = names[:n]
        pool = a.ref_pool or (None if device.startswith("cuda") else 30000)
        R = shared_reference(names, a.n_points, a.ref_source, a.shapenet_root, a.ref_npz, pool,
                             cache=out / "prior" / f"ref_{a.ref_source}_n{n}_{a.n_points}.pt", log=log)
        results["meta"]["n_common_val_ids"] = len(names)
    if "prior" in stages:
        results["meta"]["fast_cd"] = {"enabled": not a.no_fast_cd, "version": _fast_cd().VERSION}
        results["prior"] = {ref: run_prior(std_ckpt, flex_ckpt, R, ref, len(names), a.prior_seeds, a.prior_steps,
                                           a.n_points, a.per_prim, out, "prior" in force, log=log,
                                           fast_cd=not a.no_fast_cd, cd_cache=a.cd_cache)
                            for ref in a.prior_refs}
    unc = None
    if "uncond" in stages:
        unc = run_uncond(std_ckpt, flex_ckpt, R, names, a.n_uncond, a.seed, a.prior_steps, a.n_points, a.per_prim,
                         device, out, "uncond" in force, log)
        results["uncond"] = {m: {k: unc[m][k] for k in ("nn_idx", "nn_cd", "n_prims")} for m in
                             ("std-diffusion", "flex-diffusion")}
        results["uncond"]["names"] = [names[j] for j in sorted(set(unc["std-diffusion"]["nn_idx"] +
                                                                  unc["flex-diffusion"]["nn_idx"]))]
    if "timing" in stages:
        f = out / f"sampling_time_steps{a.time_steps}_batch{a.time_batch}.json"
        results["training"] = {"std-diffusion": training_summary("std", std_ckpt),
                               "flex-diffusion": training_summary("flex", flex_ckpt)}
        if f.exists() and "timing" not in force:
            results["sampling_time"] = _load_json(f)
        else:
            results["sampling_time"] = {
                "std-diffusion": sampling_time("std", std_ckpt, device, a.time_steps, a.time_single, a.time_batch, a.seed),
                "flex-diffusion": sampling_time("flex", flex_ckpt, device, a.time_steps, a.time_single, a.time_batch,
                                                a.seed)}
            _dump(results["sampling_time"], f)
        log("[timing] " + json.dumps(results["sampling_time"]))
    if "figures" in stages:
        figs = []
        if comp:
            idxs = [i for i in (a.vis_indices or range(min(a.n_vis, data.n))) if i < data.n]   # cached objects only
            figs.append(completion_grid(data, comp, idxs, a.n_show, out / "figures" / f"completion_grid_K{a.K}",
                                        a.label, a.dpi))
        if unc is None:
            cand = sorted((out / "uncond").glob("uncond_*.pt")) if (out / "uncond").exists() else []
            if cand:
                unc = torch.load(cand[-1], weights_only=False)
        if unc is not None:
            if R is None:
                R = torch.load(sorted((out / "prior").glob("ref_*.pt"))[-1], weights_only=False)["points"]
            figs.append(uncond_grid(unc, R, unc["names"], out / "figures" / "uncond_nn", label=a.label, dpi=a.dpi))
        results["figures"] = figs
        log(f"[figures] {figs}")
    _dump(results, out / "results.json")
    if "report" in stages:
        write_report(results, out)
        log(f"[report] {out / 'RESULTS.md'}")
    return results


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
