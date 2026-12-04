"""Fits -> tokens (PLAN §3). Format-compatible with flex-diffusion: the fits npz uses the pseudo-GT schema
(names, scale, exponents, translation, rotation, exist[, tapering, bending]) and the metrics csv has
index, name, category, ..., iou columns. No augmentation (the paper mentions none)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import CHAIR, repo_path
from . import geometry as G
from .tokens import TokenCodec, adjacent_near_ties, as_params

PARAM_KEYS = ("scale", "exponents", "translation", "rotation", "exist")
FLEX_TRAIN_CSV = "superflex_pseudo_gt/results/train_metrics.csv"


# ----------------------------------------------------------------------------- loading
def load_fits(npz, metrics_csv=None, category: str = CHAIR, iou_min=None, ids=None) -> dict:
    """Rows of `npz` whose metrics-csv row has `category` (and iou >= iou_min); selected by the csv `index`
    column (row index), not by name. `ids` (iterable of names) further restricts the set. exist -> exist > 0.5.
    Returns {names, scale, exponents, translation, rotation, exist} numpy arrays."""
    d = np.load(repo_path(npz), allow_pickle=True)
    names = d["names"].astype(str)
    rows = np.arange(len(names))
    if metrics_csv is not None:
        import pandas as pd
        df = pd.read_csv(repo_path(metrics_csv), dtype={"category": str})
        if category is not None and "category" in df:
            df = df[df["category"].astype(str).str.zfill(8) == category]
        if iou_min is not None:
            df = df[df["iou"] >= iou_min]
        rows = df["index"].to_numpy().astype(np.int64)
        assert (names[rows] == df["name"].astype(str).to_numpy()).all(), "metrics csv and npz disagree on names"
    if ids is not None:
        ids = set(map(str, ids))
        rows = rows[np.isin(names[rows], list(ids))]
    out = {"names": names[rows]}
    for k in PARAM_KEYS:
        out[k] = d[k][rows]
    out["exist"] = (out["exist"].reshape(len(rows), -1, 1) > 0.5).astype(np.float32)
    return out


def flex_filtered_ids(category=CHAIR, iou_min=0.8, csv=FLEX_TRAIN_CSV):
    """The flex train set: pseudo-GT train rows of `category` with iou >= 0.8 (3,318 chairs)."""
    import pandas as pd
    df = pd.read_csv(repo_path(csv), dtype={"category": str})
    df = df[(df["category"].str.zfill(8) == category) & (df["iou"] >= iou_min)]
    return df["name"].astype(str).tolist()


def fits_to_params(fits: dict) -> dict:
    """npz-style fits -> float32 torch params (SuperFlex outdict keys)."""
    return {k: v.float() for k, v in as_params(fits).items()}


def build_tokens(params: dict, codec: TokenCodec) -> torch.Tensor:
    """(N, K_max, codec.token_dim) float32. Fits the codec stats first if they are not fitted yet."""
    if not codec.fitted:
        codec.fit_stats(params)
    return codec.encode(params)


class TokenDataset(Dataset):
    def __init__(self, tokens: torch.Tensor):
        self.tokens = tokens.float()

    def __len__(self):
        return self.tokens.shape[0]

    def __getitem__(self, i):
        return self.tokens[i]


def load_points(npz, names=None):
    """Reference surfaces (N, P, 3): synthetic stand-in `std_{split}_points.npz` (names, points)."""
    d = np.load(repo_path(npz), allow_pickle=True)
    pts, nm = d["points"], d["names"].astype(str)
    if names is not None:
        pos = {n: i for i, n in enumerate(nm)}
        pts = pts[[pos[n] for n in names]]
    return torch.from_numpy(pts).float()


# ----------------------------------------------------------------------------- config-driven
def load_split(cfg_data, split: str) -> dict:
    """Fits for `split` per config: train uses id_set (flex_filtered | all), val uses all rows."""
    npz, csv = cfg_data[f"{split}_npz"], cfg_data.get(f"{split}_csv")
    ids = None
    if split == "train" and cfg_data.get("id_set", "flex_filtered") == "flex_filtered":
        ids = flex_filtered_ids(iou_min=cfg_data.get("flex_iou_min", 0.8))
    lim = cfg_data.get(f"limit_{split}")
    fits = load_fits(npz, csv, category=cfg_data.get("category", CHAIR), iou_min=cfg_data.get(f"iou_min_{split}"),
                     ids=ids)
    if lim:
        fits = {k: v[:lim] for k, v in fits.items()}
    return fits


def make_datasets(cfg):
    """-> codec (stats fitted on train valid slots), train tokens, val tokens, {split: fits}."""
    codec = TokenCodec.from_cfg(cfg.codec)
    fits = {s: load_split(cfg.data, s) for s in ("train", "val")}
    p_tr, p_va = fits_to_params(fits["train"]), fits_to_params(fits["val"])
    codec.fit_stats(p_tr)
    return codec, codec.encode(p_tr), codec.encode(p_va), fits


def report(cfg, out_path=None) -> dict:
    """PLAN §3 report.json: number of valid primitives (mean/median/P90/max, paper Table 4), per-channel ranges of
    valid slots, IoU summary, volume-ordering near-ties, token sanity (padding zero, sorted)."""
    codec, tr, va, fits = make_datasets(cfg)
    rep = {"codec": repr(codec), "token_dim": codec.token_dim}
    for split, tok in (("train", tr), ("val", va)):
        f = fits[split]
        n = f["exist"].reshape(len(f["names"]), -1).sum(1)
        p = fits_to_params(f)
        rows = codec._raw_rows(as_params(p))
        v = p["exist"][..., 0] > 0.5
        x = rows[v].numpy()
        names = ["t_x", "t_y", "t_z"] + [f"r{i}" for i in range(codec.rot_dim)] + ["a1", "a2", "a3", "e1", "e2"]
        rep[split] = {
            "n_objects": int(len(f["names"])),
            "valid_primitives": {"mean": float(n.mean()), "median": float(np.median(n)),
                                 "p90": float(np.percentile(n, 90)), "max": int(n.max()), "min": int(n.min())},
            "channel_ranges": {nm: [float(x[:, i].min()), float(np.percentile(x[:, i], 1)),
                                    float(np.percentile(x[:, i], 99)), float(x[:, i].max())]
                               for i, nm in enumerate(names)},
            "near_ties_1pct": adjacent_near_ties(p, 0.01),
            "token_abs_max_normalised": float(tok.abs().max()),
        }
        csv = cfg.data.get(f"{split}_csv")
        if csv:
            import pandas as pd
            df = pd.read_csv(repo_path(csv), dtype={"category": str})
            df = df[df["name"].astype(str).isin(set(f["names"]))]
            for col in ("iou", "chamfer-L1"):
                if col in df and df[col].notna().any():
                    rep[split][col] = {"mean": float(df[col].mean()), "median": float(df[col].median()),
                                       "p10": float(df[col].quantile(0.1))}
    rep["channel_ranges_note"] = "[min, p1, p99, max] of raw (un-normalised) valid-slot channels"
    rep["data_source"] = cfg.data.get("source", "unknown")
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(rep, indent=1))
    return rep


def prepare(cfg_path, out_dir=None, **overrides) -> Path:
    """Notebook 01: build tokens with the configured codec, write report.json + tokens.pt + codec.json."""
    from .train import load_cfg
    cfg = load_cfg(cfg_path, **overrides)
    out = Path(out_dir or repo_path(cfg.data.prepared_dir))
    out.mkdir(parents=True, exist_ok=True)
    codec, tr, va, fits = make_datasets(cfg)
    torch.save({"train": tr, "val": va, "train_names": list(fits["train"]["names"]),
                "val_names": list(fits["val"]["names"]), "codec": codec.state_dict()}, out / "tokens.pt")
    (out / "codec.json").write_text(json.dumps(codec.state_dict(), indent=1))
    rep = report(cfg, out / "report.json")
    print(json.dumps({s: {k: rep[s][k] for k in ("n_objects", "valid_primitives")} for s in ("train", "val")},
                     indent=1))
    return out
