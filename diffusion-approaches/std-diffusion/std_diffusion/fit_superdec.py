"""Standard-superquadric fits of ShapeNet chairs with the SuperDec checkpoint (PLAN §3, deviation D1).

Colab (GPU, ShapeNet on Drive):   fit_shapenet(shapenet_root, out_dir, refine_steps=0, metrics=True)
CPU stand-in (this container):    python -m std_diffusion.fit_superdec --synthetic --out <dir>

Both write `std_{train,val}.npz` with the pseudo-GT npz schema (names, scale, exponents, translation, rotation,
exist; plus zero tapering/bending so PredictionHandler can read it) and `std_{train,val}_metrics.csv`
(index, name, category, chamfer-L1, ..., iou, num_primitives). The synthetic run additionally writes
`std_{split}_points.npz` (the 4096 input points), which stands in for the ShapeNet surfaces in evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import CHAIR, SUPERFLEX_REPO, import_superflex, patch_superflex_cpu, repo_path
from . import geometry as G

PSEUDO_GT = "superflex_pseudo_gt/results"
SUPERDEC_CKPT = "latent-variable-superflex/checkpoints/superdec"
NPZ_KEYS = ("names", "scale", "exponents", "translation", "rotation", "exist", "tapering", "bending")


# ----------------------------------------------------------------------------- model
def load_superdec(device="cpu", ckpt_dir=SUPERDEC_CKPT):
    """SuperFlex(cfg.superdec) + the SuperDec state dict. The checkpoint's config stores the network under the
    key `superdec` (not `superflex`); it has no `extended`, so the heads output scale, shape, rotate, trans, exist.
    Loads strictly (no missing / unexpected keys; checked)."""
    from omegaconf import OmegaConf
    patch_superflex_cpu()
    from superflex.superflex import SuperFlex
    ckpt_dir = repo_path(ckpt_dir)
    cfg = OmegaConf.load(ckpt_dir / "config.yaml")
    net_cfg = cfg.superdec if "superdec" in cfg else cfg.superflex
    model = SuperFlex(net_cfg)
    ck = torch.load(ckpt_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    res = model.load_state_dict(ck.get("model_state_dict", ck), strict=True)
    assert not res.missing_keys and not res.unexpected_keys, res
    return model.to(device).eval()


@torch.no_grad()
def fit_points(model, points: np.ndarray | torch.Tensor, batch: int = 32, device="cpu", keep_assign=False):
    """points (N, 4096, 3), raw ONet frame -> dict of numpy arrays in npz schema (+ assign_matrix optionally)."""
    pts = torch.as_tensor(points, dtype=torch.float32)
    outs = {k: [] for k in ("scale", "exponents", "translation", "rotation", "exist", "assign_matrix")}
    for s in range(0, pts.shape[0], batch):
        o = model(pts[s:s + batch].to(device))
        outs["scale"].append(o["scale"].cpu())
        outs["exponents"].append(o["shape"].cpu())
        outs["translation"].append(o["trans"].cpu())
        outs["rotation"].append(o["rotate"].cpu())
        outs["exist"].append(o["exist"].cpu())
        if keep_assign:
            outs["assign_matrix"].append(o["assign_matrix"].cpu())
    res = {k: torch.cat(v).numpy() for k, v in outs.items() if v}
    N, K = res["scale"].shape[:2]
    res["tapering"] = np.zeros((N, K, 2), np.float32)
    res["bending"] = np.zeros((N, K, 6), np.float32)
    return res


def save_fits(path, names, fits: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, names=np.asarray(names), **{k: fits[k] for k in NPZ_KEYS if k != "names"})
    return path


# ----------------------------------------------------------------------------- quick metrics (CPU)
def chamfer_l1_fit(fits: dict, points: np.ndarray, n=2048, batch=8) -> np.ndarray:
    """Symmetric Chamfer-L1 (mean Euclidean NN distance, as model-evaluation-standard/eval.py) between the
    decoded fit (paper decoding, 2048 pts) and the input points. Cheap fit-quality proxy for the synthetic run."""
    from .tokens import as_params
    p = {k: v.float() for k, v in as_params(fits).items()}
    out = []
    for s in range(0, points.shape[0], batch):
        sub = G.index_params(p, slice(s, s + batch))
        sub["exist"] = (sub["exist"] > 0.5).float()
        X = G.decode_points(sub, n_points=n, per_prim=500)
        Y = torch.as_tensor(points[s:s + batch], dtype=torch.float32)
        d = torch.cdist(X, Y)
        out.append(0.5 * (d.min(2).values.mean(1) + d.min(1).values.mean(1)))
    return torch.cat(out).numpy()


def write_metrics_csv(path, names, rows: dict):
    """rows: column -> array (N,). Always writes index, name, category first."""
    path = Path(path)
    cols = ["index", "name", "category"] + list(rows)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, n in enumerate(names):
            w.writerow([i, n, CHAIR] + [_fmt(rows[c][i]) for c in rows])
    return path


def _fmt(x):
    if isinstance(x, (float, np.floating)):
        return "" if not np.isfinite(x) else repr(float(x))
    return x


# ----------------------------------------------------------------------------- synthetic CPU stand-in
def flex_surface_points(fl: dict, n_out=4096, per_prim=2000, seed=0) -> np.ndarray:
    """Surface samples of SuperFlex (flexible) pseudo-GT assemblies, outside all other primitives, FPS'd to
    n_out. fl: npz-style dict for a batch (N, 16, ...). Returns (N, n_out, 3) float32."""
    import_superflex()
    from superflex.loss.sampler import EqualDistanceSamplerSQ
    from superflex.loss.utils import parametric_to_points_extended, sdf_batch
    T = lambda k: torch.as_tensor(fl[k], dtype=torch.float32)
    scale, shape, rot, trans = T("scale"), T("exponents"), T("rotation"), T("translation")
    N, K = scale.shape[:2]
    exist = T("exist").reshape(N, K) > 0.5
    taper = T("tapering")
    bend = T("bending")
    bk, ba = bend[..., 0::2].contiguous(), bend[..., 1::2].contiguous()
    smp = EqualDistanceSamplerSQ(n_samples=per_prim, D_eta=0.05, D_omega=0.05)
    et, om = smp.sample_on_batch(scale.numpy(), shape.numpy())
    P = parametric_to_points_extended(trans, rot, scale, shape, taper, bk, ba,
                                      torch.from_numpy(et).float(), torch.from_numpy(om).float())  # (N,K,S,3)
    S = P.shape[2]
    out = np.zeros((N, n_out, 3), np.float32)
    od = {"scale": scale, "shape": shape, "rotate": rot, "trans": trans, "tapering": taper, "bending_k": bk,
          "bending_a": ba}
    g = torch.Generator().manual_seed(seed)
    for b in range(N):
        pts = P[b].reshape(1, K * S, 3)
        sdf = sdf_batch(pts, {k: v[b:b + 1] for k, v in od.items()})[0].reshape(K, K, S)  # sdf[j, k, s]
        own = torch.eye(K, dtype=torch.bool)[:, :, None]
        inside_other = ((sdf < -1e-3) & exist[b][:, None, None] & ~own).any(0)           # (K, S)
        keep = exist[b][:, None] & ~inside_other
        pool = P[b][keep]
        if pool.shape[0] < n_out:
            pool = P[b][exist[b]].reshape(-1, 3)
        pool = pool[torch.randperm(pool.shape[0], generator=g)]
        idx = G.fps(pool[None], n_out)[0]
        out[b] = pool[idx].numpy()
    return out


def select_flex_ids(split: str, category=CHAIR, iou_min=None):
    """(npz row indices, names) of the flex pseudo-GT rows for `category` (by row index, not by name)."""
    import pandas as pd
    df = pd.read_csv(repo_path(PSEUDO_GT) / f"{split}_metrics.csv", dtype={"category": str})
    df = df[df["category"].str.zfill(8) == category]
    if iou_min is not None:
        df = df[df["iou"] >= iou_min]
    return df["index"].to_numpy(), df["name"].astype(str).to_numpy()


def build_synthetic(out_dir, n_train=300, n_val=64, seed=0, batch=16, log=print) -> dict:
    """CPU dev data: flex pseudo-GT assemblies -> 4096 surface points -> SuperDec network fits (std npz)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_superdec("cpu")
    rng = np.random.default_rng(seed)
    summary = {}
    for split, n, iou_min in (("train", n_train, 0.8), ("val", n_val, None)):
        rows, names = select_flex_ids(split, iou_min=iou_min)
        pick = np.sort(rng.choice(len(rows), size=min(n, len(rows)), replace=False))
        rows, names = rows[pick], names[pick]
        d = np.load(repo_path(PSEUDO_GT) / f"{split}.npz")
        fl = {k: d[k][rows] for k in ("scale", "exponents", "translation", "rotation", "exist", "tapering", "bending")}
        t0 = time.time()
        pts = np.concatenate([flex_surface_points({k: v[s:s + batch] for k, v in fl.items()}, seed=seed + s)
                              for s in range(0, len(rows), batch)])
        t1 = time.time()
        fits = fit_points(model, pts, batch=batch)
        t2 = time.time()
        cd = chamfer_l1_fit(fits, pts)
        nprim = (fits["exist"].reshape(len(names), -1) > 0.5).sum(1)
        save_fits(out_dir / f"std_{split}.npz", names, fits)
        np.savez_compressed(out_dir / f"std_{split}_points.npz", names=names, points=pts.astype(np.float32))
        write_metrics_csv(out_dir / f"std_{split}_metrics.csv", names,
                          {"chamfer-L1": cd, "iou": np.full(len(names), np.nan), "num_primitives": nprim})
        summary[split] = {"n": int(len(names)), "points_s": round(t1 - t0, 1), "superdec_s": round(t2 - t1, 1),
                          "chamfer_l1_mean": float(cd.mean()), "chamfer_l1_median": float(np.median(cd)),
                          "num_primitives_mean": float(nprim.mean()), "num_primitives_max": int(nprim.max())}
        log(f"[synthetic] {split}: {summary[split]}")
    summary["source"] = ("SYNTHETIC: SuperDec network fits of 4096 surface points sampled from the SuperFlex "
                         "pseudo-GT assemblies (not ShapeNet)")
    (out_dir / "synthetic_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


# ----------------------------------------------------------------------------- Colab: real ShapeNet
def read_split_ids(shapenet_root, split, category=CHAIR):
    lst = Path(shapenet_root) / category / f"{split}.lst"
    return [l.strip() for l in open(lst) if l.strip()]


def load_input_points(model_dir, n=4096, seed=0):
    """pointcloud_4096.npz (FPS) if present, else n random points of pointcloud.npz. Raw ONet frame."""
    model_dir = Path(model_dir)
    f = model_dir / "pointcloud_4096.npz"
    if f.exists():
        return np.load(f)["points"].astype(np.float32)
    p = np.load(model_dir / "pointcloud.npz")["points"]
    idx = np.random.default_rng(seed).choice(p.shape[0], n, replace=p.shape[0] < n)
    return p[idx].astype(np.float32)


def _upstream_cfg(shapenet_root, split, source_folder, device, batch, refine_steps):
    from omegaconf import OmegaConf
    return OmegaConf.create({
        "device": device, "source_folder": source_folder, "use_occlusion": False, "num_epochs": int(refine_steps),
        "optimization": {"tapering": False, "bending": False},
        "dataloader": {"dataset": "shapenet", "batch_size": int(batch), "num_workers": 2},
        "shapenet": {"split": split, "path": str(shapenet_root), "categories": [CHAIR], "load_occupancy": True,
                     "use_fps": True, "normalize": False},
    })


def fit_shapenet(shapenet_root, out_dir, splits=("train", "val"), batch=32, device="cuda", refine_steps=0,
                 metrics=True, work_dir="/content/std_superdec_work", log=print) -> dict:
    """Colab: SuperDec network fits of every chair of the official ONet train.lst / val.lst (4,746 / 677), raw ONet
    frame. The flex IoU filter (id_set) is applied later in data.load_fits, so A7 (id_set=all) needs no refit.
    metrics: True (all splits) | False | tuple of splits, e.g. ('val',) to skip the slow train-set evaluation.
    Optional refinement and the IoU/CD metrics are the UPSTREAM superflex.evaluate.{optimize,evaluate} scripts,
    run in a scratch work dir that mimics their hard-coded `data/output_npz/<source>/shapenet_<split>.npz`."""
    import_superflex()
    from superflex.utils.predictions_handler import PredictionHandler
    shapenet_root = Path(shapenet_root).resolve()      # the upstream scripts run with cwd = work_dir
    out_dir, work = Path(out_dir).resolve(), Path(work_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_superdec(device)
    info = {}
    for split in splits:
        ids = read_split_ids(shapenet_root, split)
        t0 = time.time()
        pts = []
        for k, i in enumerate(ids):
            pts.append(load_input_points(Path(shapenet_root) / CHAIR / i, seed=k))
            if (k + 1) % 500 == 0:
                log(f"[fit] {split}: {k + 1}/{len(ids)} point clouds ({time.time() - t0:.0f}s)")
        pts = np.stack(pts)
        log(f"[fit] {split}: loaded {len(ids)} point clouds in {time.time() - t0:.0f}s")
        fits = fit_points(model, pts, batch=batch, device=device, keep_assign=True)
        log(f"[fit] {split}: SuperDec done in {time.time() - t0:.0f}s")
        src = "std"
        npz_dir = work / "data" / "output_npz" / src
        npz_dir.mkdir(parents=True, exist_ok=True)
        od = {"scale": torch.from_numpy(fits["scale"]), "shape": torch.from_numpy(fits["exponents"]),
              "rotate": torch.from_numpy(fits["rotation"]), "trans": torch.from_numpy(fits["translation"]),
              "exist": torch.from_numpy(fits["exist"]), "assign_matrix": torch.from_numpy(fits["assign_matrix"])}
        PredictionHandler.from_outdict(od, torch.from_numpy(pts), np.asarray(ids)).save_npz(
            npz_dir / f"shapenet_{split}.npz")
        cwd = os.getcwd()
        try:
            os.chdir(work)
            if refine_steps > 0:   # upstream optimize (tapering/bending off) -> data/output_npz/std/optim/
                from superflex.evaluate import optimize
                optimize.main(_upstream_cfg(shapenet_root, split, src, device, 128, refine_steps))
                src = "std/optim"
            hd = PredictionHandler.from_npz(str(work / "data" / "output_npz" / src / f"shapenet_{split}.npz"))
            final = {"scale": hd.scale, "exponents": hd.exponents, "translation": hd.translation,
                     "rotation": hd.rotation, "exist": hd.exist, "tapering": hd.tapering, "bending": hd.bending}
            save_fits(out_dir / f"std_{split}.npz", ids, final)
            if metrics is True or (metrics and split in metrics):   # upstream evaluate -> data/output_npz/<src>/results/shapenet_<split>_metrics.csv
                from superflex.evaluate import evaluate
                torch.manual_seed(0)
                np.random.seed(0)
                evaluate.main(_upstream_cfg(shapenet_root, split, src, device, 64, 0))
                import pandas as pd
                df = pd.read_csv(work / "data" / "output_npz" / src / "results" / f"shapenet_{split}_metrics.csv")
                df = df.sort_values("index")
                df.insert(2, "category", CHAIR)
                df.to_csv(out_dir / f"std_{split}_metrics.csv", index=False)
                info[split] = {"n": len(ids), "iou_mean": float(df["iou"].mean()),
                               "chamfer_l1_mean": float(df["chamfer-L1"].mean())}
            else:
                nprim = (final["exist"].reshape(len(ids), -1) > 0.5).sum(1)
                write_metrics_csv(out_dir / f"std_{split}_metrics.csv", ids,
                                  {"iou": np.full(len(ids), np.nan), "num_primitives": nprim})
                info[split] = {"n": len(ids)}
        finally:
            os.chdir(cwd)
        log(f"[fit] {split}: {info[split]}  ({time.time() - t0:.0f}s total)")
    (out_dir / "fit_summary.json").write_text(json.dumps({"refine_steps": refine_steps, **info}, indent=1))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n_train", type=int, default=300)
    ap.add_argument("--n_val", type=int, default=64)
    ap.add_argument("--shapenet", default=None)
    ap.add_argument("--refine_steps", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.synthetic:
        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
        build_synthetic(a.out or repo_path("std-diffusion/data/synthetic"), a.n_train, a.n_val)
    else:
        fit_shapenet(a.shapenet, a.out, refine_steps=a.refine_steps, device=a.device)


if __name__ == "__main__":
    main()
