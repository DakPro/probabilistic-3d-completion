"""Pseudo-GT loading, token building, the V_flex volume check and report.json (PLAN 2.4, 2.3).

Same public API as std-diffusion/std_diffusion/data.py:
    load_fits(npz, metrics_csv, category='03001627', iou_min=None, ids=None) -> dict[str, np.ndarray]
    build_tokens(params, codec) -> (N, K_max, D) float32
    TokenDataset
plus prepare(cfg) which writes everything the training needs into cfg.paths.data_dir.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from . import CHAIR, load_cfg, repo_path
from . import geometry as G
from .tokens import TokenCodec, near_ties


# ============================================================================ loading
def load_fits(npz, metrics_csv, category: str = CHAIR, iou_min: Optional[float] = None, ids=None) -> dict:
    """SuperFlex pseudo-GT npz + metrics csv -> param dict of numpy arrays (float64 geometry, exist in {0,1}).

    Rows are selected by ``category`` and csv row ``index`` (not by name: 10 chair ids also appear under table),
    optionally ``iou >= iou_min`` and/or a list of model ids. Keys: scale, shape, rotate, trans, exist (N,P,1),
    tapering, bending_k, bending_a (both (N,P,3), channel order (z,x,y)), names, rows, iou."""
    import pandas as pd
    m = pd.read_csv(str(repo_path(metrics_csv)), dtype={"category": str})
    cat = m["category"].astype(str).str.strip().str.zfill(8)
    keep = cat == str(category)
    if iou_min is not None:
        keep &= m["iou"].astype(float) >= float(iou_min)
    if ids is not None:
        keep &= m["name"].astype(str).isin(set(map(str, ids)))
    sel = m[keep]
    rows = sel["index"].to_numpy(np.int64)
    d = np.load(str(repo_path(npz)), allow_pickle=True)
    names = np.asarray(d["names"])[rows]
    assert (names == sel["name"].to_numpy().astype(str)).all(), "npz rows and metrics csv disagree"
    bend = np.asarray(d["bending"])[rows].astype(np.float64)
    out = {
        "scale": np.asarray(d["scale"])[rows].astype(np.float64),
        "shape": np.asarray(d["exponents"])[rows].astype(np.float64),
        "rotate": np.asarray(d["rotation"])[rows].astype(np.float64),
        "trans": np.asarray(d["translation"])[rows].astype(np.float64),
        "exist": (np.asarray(d["exist"])[rows].reshape(len(rows), -1, 1) > 0.5).astype(np.float64),
        "tapering": np.asarray(d["tapering"])[rows].astype(np.float64),
        "bending_k": np.ascontiguousarray(bend[..., 0::2]),     # npz (k_z, a_z, k_x, a_x, k_y, a_y)
        "bending_a": np.ascontiguousarray(bend[..., 1::2]),
        "names": names.astype(str),
        "rows": rows,
        "iou": sel["iou"].to_numpy(np.float64),
    }
    return out


def params_torch(p: dict, dtype=torch.float64, device=None) -> dict:
    """numpy param dict (load_fits) -> torch param dict (geometry keys only)."""
    return G.to_torch({k: p[k] for k in G.PARAM_KEYS if k in p}, dtype, device)


def build_tokens(params, codec: TokenCodec, keys=None, generator=None) -> torch.Tensor:
    """(N, K_max, D) float32 tokens (codec must be fitted). ``keys``: cached order keys (N,P) for volume_mesh."""
    p = params_torch(params) if isinstance(params.get("scale"), np.ndarray) else params
    if keys is not None and not torch.is_tensor(keys):
        keys = torch.as_tensor(np.asarray(keys))
    if generator is None and (codec.order == "random" or not codec.existence):
        generator = torch.Generator().manual_seed(codec.order_seed)
    return codec.encode(G.to_torch(p, torch.float64), keys=keys, generator=generator).float()


class TokenDataset(Dataset):
    """Plain dataset over a (N, K, D) token tensor (no augmentation: the paper mentions none)."""

    def __init__(self, tokens: torch.Tensor, names=None):
        self.tokens = tokens.float()
        self.names = list(names) if names is not None else None

    def __len__(self):
        return self.tokens.shape[0]

    def __getitem__(self, i):
        return self.tokens[i]


# ============================================================================ mesh volumes + volume check
def mesh_volumes(p: dict, n_eta=256, n_omega=512, richardson=True, grid="angular", chunk=8, device=None,
                 verbose=True) -> torch.Tensor:
    """(N,P) mesh volume of every VALID slot (0 for invalid), float64 (cost ~50-70 ms per primitive on one CPU
    thread at 256x512 with Richardson; seconds on a GPU)."""
    q = params_torch(p) if isinstance(p.get("scale"), np.ndarray) else G.to_torch(p, torch.float64)
    act = G.active_mask(q)
    N, P = act.shape
    flat = {k: v[act][None] for k, v in G.outdict(q).items()}   # (1, M, ...)
    if device is not None:
        flat = {k: v.to(device) for k, v in flat.items()}
    M = flat["scale"].shape[1]
    out, t0, step = [], time.time(), 512
    for i in range(0, M, step):
        c = {k: v[:, i:i + step] for k, v in flat.items()}
        out.append(G.mesh_volume(c, n_eta, n_omega, grid=grid, chunk=chunk, richardson=richardson).cpu()[0])
        if verbose:
            el = time.time() - t0
            print(f"  mesh volume {min(i + step, M)}/{M} prims  {el:.0f}s  (eta {el / min(i + step, M) * (M - i - step):.0f}s)",
                  flush=True)
    vol = torch.zeros(N, P, dtype=torch.float64)
    if M:
        vol[act] = torch.cat(out)
    return vol


def _kendall_per_object(ka: torch.Tensor, kb: torch.Tensor, act: torch.Tensor):
    """Per-object Kendall tau between two keys over valid slots (objects with < 2 valid slots: tau=1)."""
    taus = []
    for b in range(ka.shape[0]):
        m = act[b]
        x, y = ka[b, m], kb[b, m]
        n = int(m.sum())
        if n < 2:
            taus.append(1.0)
            continue
        dx = torch.sign(x[:, None] - x[None])
        dy = torch.sign(y[:, None] - y[None])
        iu = torch.triu_indices(n, n, 1)
        s = (dx * dy)[iu[0], iu[1]]
        taus.append(float(s.sum() / s.numel()))
    return np.asarray(taus)


def volume_check(p: dict, mesh_vol: torch.Tensor, codec_cfg=None) -> dict:
    """PLAN 2.3 verification on real data: relative error of V_flex and plain V vs mesh volume, and the agreement
    of the resulting slot orders (fraction of objects whose order changes; Kendall tau)."""
    q = params_torch(p) if isinstance(p.get("scale"), np.ndarray) else G.to_torch(p, torch.float64)
    act = G.active_mask(q)
    vm = mesh_vol.to(torch.float64)
    vf = G.params_flex_volume(q)
    vs = G.params_sq_volume(q)
    res = {"n_objects": int(act.shape[0]), "n_primitives": int(act.sum())}

    def dist(x):
        x = x.numpy()
        return {"mean": float(x.mean()), "median": float(np.median(x)), "p90": float(np.quantile(x, 0.9)),
                "p99": float(np.quantile(x, 0.99)), "max": float(x.max()),
                "frac_lt_1e-4": float((x < 1e-4).mean()), "frac_lt_1e-3": float((x < 1e-3).mean()),
                "frac_lt_1e-2": float((x < 1e-2).mean())}

    res["rel_err_flex"] = dist(((vf - vm).abs() / vm.clamp_min(1e-30))[act])
    res["rel_err_sq"] = dist(((vs - vm).abs() / vm.clamp_min(1e-30))[act])
    # subsets: which deformations are active (k >= 1e-3 counts as a bend, as in SuperFlex)
    k = q["bending_k"]
    xbend_or_zbend = ((k[..., 0] >= G.K_SKIP) | (k[..., 1] >= G.K_SKIP)) & act
    ks = k * G.bend_axis_scale(q["scale"])
    strong_xz = ((ks[..., 0] > 0.02) | (ks[..., 1] > 0.02)) & act
    rf = ((vf - vm).abs() / vm.clamp_min(1e-30))
    res["rel_err_flex_strong_xz_bend(k*s>0.02)"] = dist(rf[strong_xz]) if strong_xz.any() else None
    res["rel_err_flex_weak_xz_bend"] = dist(rf[act & ~strong_xz]) if (act & ~strong_xz).any() else None
    res["frac_prims_with_x_or_z_bend_applied(k>=1e-3)"] = float(xbend_or_zbend.sum() / act.sum())

    cfg = dict(codec_cfg or {})
    perms = {}
    for name in ("volume_mesh", "volume_flex", "volume_sq"):
        cfg["order"] = name
        perms[name] = TokenCodec(**cfg).permutation(q, keys=vm if name == "volume_mesh" else None)
    for name in ("volume_flex", "volume_sq"):
        ch = (perms[name] != perms["volume_mesh"]).any(1)
        key = vf if name == "volume_flex" else vs
        tau = _kendall_per_object(key, vm, act)
        res[f"order_{name}_vs_mesh"] = {
            "frac_objects_order_changed": float(ch.float().mean()),
            "n_objects_order_changed": int(ch.sum()),
            "kendall_tau_mean": float(tau.mean()), "kendall_tau_min": float(tau.min()),
            "frac_objects_tau_lt_1": float((tau < 1).mean()),
        }
    try:
        from scipy.stats import kendalltau
        res["global_kendall_tau_flex_vs_mesh"] = float(kendalltau(vf[act].numpy(), vm[act].numpy())[0])
        res["global_kendall_tau_sq_vs_mesh"] = float(kendalltau(vs[act].numpy(), vm[act].numpy())[0])
    except Exception:  # pragma: no cover
        pass
    res["near_ties_mesh_1pct"] = near_ties(vm, perms["volume_mesh"], act, 0.01)
    res["near_ties_flex_1pct"] = near_ties(vf, perms["volume_flex"], act, 0.01)
    return res


# ============================================================================ report
def _hist(x: np.ndarray, bins=40):
    h, e = np.histogram(x, bins=bins)
    return {"counts": h.tolist(), "edges": [float(v) for v in e]}


def report(p: dict, tokens: torch.Tensor, codec: TokenCodec) -> dict:
    q = params_torch(p)
    act = G.active_mask(q)
    nv = act.sum(1).numpy()
    raw = codec.encode_raw(q)[act].numpy()
    names = codec.channel_names()
    ks = (q["bending_k"] * G.bend_axis_scale(q["scale"]))[act]
    tau = q["tapering"][act]
    valid_tok = codec.valid_mask(tokens)
    r = {
        "n_objects": int(act.shape[0]),
        "valid_primitives": {"mean": float(nv.mean()), "median": float(np.median(nv)),
                             "p90": float(np.quantile(nv, 0.9)), "min": int(nv.min()), "max": int(nv.max()),
                             "total": int(nv.sum())},
        "raw_channels": {n: {"min": float(raw[:, i].min()), "max": float(raw[:, i].max()),
                             "mean": float(raw[:, i].mean()), "std": float(raw[:, i].std())}
                         for i, n in enumerate(names)},
        "token_abs_max_valid": float(tokens[valid_tok][:, :codec.n_geo].abs().max()) if valid_tok.any() else None,
        "padding_rows_zero": bool((tokens[~valid_tok][:, :codec.n_geo] == 0).all()) if codec.existence else None,
        "frac_eps1_at_0.1_bound": float((q["shape"][..., 0][act] < 0.1 + 1e-4).float().mean()),
        "frac_abs_taper_gt_0.02": float((tau.abs() > 0.02).any(-1).float().mean()),
        "frac_ks_gt_0.02_any_axis": float((ks > 0.02).any(-1).float().mean()),
        "frac_ks_gt_0.02_per_axis_zxy": [float(v) for v in (ks > 0.02).float().mean(0)],
        "ks_quantiles_all_axes": {str(qq): float(np.quantile(ks.numpy(), qq)) for qq in (0.5, 0.9, 0.99, 1.0)},
        "frac_k_below_skip_1e-3_per_axis_zxy": [float(v) for v in (q["bending_k"][act] < G.K_SKIP).float().mean(0)],
        "hist_taper": {"kx": _hist(tau[:, 0].numpy()), "ky": _hist(tau[:, 1].numpy())},
        "hist_b_token": {names[codec.slices["b"].start + i]: _hist(raw[:, codec.slices["b"].start + i])
                         for i in range(codec.slices["b"].stop - codec.slices["b"].start)},
    }
    if "iou" in p:
        iou = np.asarray(p["iou"])
        r["iou"] = {"mean": float(iou.mean()), "median": float(np.median(iou)), "min": float(iou.min())}
    return r


# ============================================================================ prepare
def _codec_kwargs(cfg) -> dict:
    c = cfg.codec
    return dict(K_max=int(c.K_max), rotation=str(c.rotation), bend_enc=str(c.bend_enc), taper_enc=str(c.taper_enc),
                existence=bool(c.existence), exist_pm1=bool(c.exist_pm1), normalize=bool(c.normalize),
                order=str(c.order), order_seed=int(c.get("order_seed", 0)))


def _load_split(cfg, split):
    d = cfg.data
    iou_min = d.train_iou_min if split == "train" else d.val_iou_min
    pg = repo_path(d.pseudo_gt)
    p = load_fits(pg / f"{split}.npz", pg / f"{split}_metrics.csv", category=str(d.category), iou_min=iou_min)
    lim = d.get(f"limit_{split}", None)
    if lim:
        p = G.index(p, slice(0, int(lim)))
    return p


def prepare(cfg_path=None, overrides=None, out_dir=None, force: bool = False, volume_check_split="train",
            device=None, **kw) -> str:
    """Build {train,val}_tokens.pt, codec.pt, mesh_volume_{split}.pt, ids_{split}.txt and report.json in
    cfg.paths.data_dir. Mesh volumes are cached. Returns the data directory."""
    cfg = load_cfg(cfg_path, overrides, **kw)
    out = Path(out_dir or cfg.paths.data_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vc = cfg.get("volume_check", {})
    grid = (int(vc.get("n_eta", 128)), int(vc.get("n_omega", 256)), bool(vc.get("richardson", True)), str(vc.get("grid", "angular")))
    t0 = time.time()
    P, MV = {}, {}
    for split in ("train", "val"):
        P[split] = _load_split(cfg, split)
        (out / f"ids_{split}.txt").write_text("\n".join(P[split]["names"]) + "\n")
        mv_path = out / f"mesh_volume_{split}.pt"
        need_mesh = cfg.codec.order == "volume_mesh" or split == volume_check_split or bool(vc.get("all_splits", False))
        if mv_path.exists() and not force:
            c = torch.load(mv_path, weights_only=False)
            if c.get("grid") == grid and list(c["names"]) == list(P[split]["names"]):
                MV[split] = c["vol"]
        if split not in MV and need_mesh:
            print(f"[prepare] mesh volumes {split} ({len(P[split]['names'])} objects, grid {grid}) on {device}")
            MV[split] = mesh_volumes(P[split], *grid, device=device)
            torch.save({"vol": MV[split], "grid": grid, "names": list(P[split]["names"])}, mv_path)
        print(f"[prepare] {split}: {len(P[split]['names'])} objects  ({time.time() - t0:.0f}s)")

    ck = _codec_kwargs(cfg)
    rep = {"config": {"codec": ck, "data": dict(cfg.data), "volume_check_grid": list(grid)}}
    if volume_check_split in MV:
        vcres = volume_check(P[volume_check_split], MV[volume_check_split],
                             {k: v for k, v in ck.items() if k in ("K_max",)})
        rep["volume_check"] = {"split": volume_check_split, **vcres}
        flip = vcres["order_volume_flex_vs_mesh"]["frac_objects_order_changed"]
        if ck["order"] == "volume_flex" and bool(cfg.data.get("order_fallback", True)) \
                and flip > float(cfg.data.get("order_fallback_thr", 0.01)):
            print(f"[prepare] V_flex changes the order of {flip:.2%} > 1% of objects -> order: volume_mesh")
            ck["order"] = "volume_mesh"
            rep["order_fallback"] = True
            for split in ("train", "val"):
                if split not in MV:
                    MV[split] = mesh_volumes(P[split], *grid, device=device)
                    torch.save({"vol": MV[split], "grid": grid, "names": list(P[split]["names"])},
                               out / f"mesh_volume_{split}.pt")
    rep["order_used"] = ck["order"]
    codec = TokenCodec(**ck).fit(P["train"])
    torch.save(codec.state_dict(), out / "codec.pt")
    for split in ("train", "val"):
        keys = MV.get(split) if ck["order"] == "volume_mesh" else None
        tok = build_tokens(P[split], codec, keys=keys)
        perm = codec.permutation(params_torch(P[split]), keys=keys)
        torch.save({"tokens": tok, "names": list(P[split]["names"]), "rows": torch.as_tensor(P[split]["rows"]),
                    "perm": perm, "codec": codec.state_dict(), "data_cfg": dict(cfg.data)},
                   out / f"{split}_tokens.pt")
        torch.save({k: (torch.as_tensor(v) if isinstance(v, np.ndarray) and v.dtype.kind == "f" else v)
                    for k, v in P[split].items()}, out / f"params_{split}.pt")
        rep[split] = report(P[split], tok, codec)
        print(f"[prepare] {split} tokens {tuple(tok.shape)}")
    rep["codec"] = {"dim": codec.dim, "channels": codec.channel_names(),
                    "mean": codec.mean.tolist(), "std": codec.std.tolist()}
    rep["seconds"] = time.time() - t0
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(f"[prepare] wrote {out}/report.json")
    return str(out)


def load_split(data_dir, split="train"):
    """-> (tokens (N,K,D) float32, names, codec)."""
    d = torch.load(Path(data_dir) / f"{split}_tokens.pt", weights_only=False)
    return d["tokens"], d["names"], TokenCodec.from_state_dict(d["codec"])


def load_params(data_dir, split="val") -> dict:
    """Saved pseudo-GT param dict (numpy-compatible torch float64 tensors + names)."""
    d = torch.load(Path(data_dir) / f"params_{split}.pt", weights_only=False)
    return d


def _codec_hash(ck: dict, cfg) -> str:
    import hashlib
    d = cfg.data
    key = json.dumps({"codec": ck, "iou": [d.train_iou_min, d.val_iou_min], "lim": [d.get("limit_train"),
                      d.get("limit_val")], "cat": str(d.category)}, sort_keys=True)
    return hashlib.md5(key.encode()).hexdigest()[:10]


def get_tokens(cfg, device=None, verbose=True):
    """Tokens for the codec in ``cfg`` -> {'train': (N,K,D), 'val': ..., 'codec': TokenCodec, 'names': {...}}.
    Uses {split}_tokens.pt from prepare() when its codec matches; otherwise rebuilds from the pseudo-GT (cheap; the
    volume_mesh order uses the cached mesh volumes) and caches under data_dir/tokens_<hash>.pt. Ablations
    therefore need no separate prepare step."""
    out = Path(cfg.paths.data_dir)
    ck = _codec_kwargs(cfg)
    for_prep = out / "train_tokens.pt"
    if for_prep.exists():
        d = torch.load(for_prep, weights_only=False)
        same_data = d.get("data_cfg") == dict(cfg.data)
        if d["codec"]["config"] == TokenCodec(**ck).config() and same_data:
            v = torch.load(out / "val_tokens.pt", weights_only=False)
            return {"train": d["tokens"], "val": v["tokens"], "codec": TokenCodec.from_state_dict(d["codec"]),
                    "names": {"train": d["names"], "val": v["names"]}}
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"tokens_{_codec_hash(ck, cfg)}.pt"
    if cache.exists():
        d = torch.load(cache, weights_only=False)
        return {"train": d["train"], "val": d["val"], "codec": TokenCodec.from_state_dict(d["codec"]),
                "names": d["names"]}
    vc = cfg.get("volume_check", {})
    grid = (int(vc.get("n_eta", 128)), int(vc.get("n_omega", 256)), bool(vc.get("richardson", True)), str(vc.get("grid", "angular")))
    P = {s: _load_split(cfg, s) for s in ("train", "val")}
    keys = {}
    if ck["order"] == "volume_mesh":
        for s in ("train", "val"):
            mv = out / f"mesh_volume_{s}.pt"
            c = torch.load(mv, weights_only=False) if mv.exists() else None
            if c is not None and c.get("grid") == grid:
                pos = {n: i for i, n in enumerate(c["names"])}
                idx = [pos.get(n, -1) for n in P[s]["names"]]
                if min(idx) >= 0:
                    keys[s] = c["vol"][idx]
            if s not in keys:
                if verbose:
                    print(f"[get_tokens] computing mesh volumes for {s}")
                keys[s] = mesh_volumes(P[s], *grid, device=device or ("cuda" if torch.cuda.is_available() else None))
    codec = TokenCodec(**ck).fit(P["train"])
    tok = {s: build_tokens(P[s], codec, keys=keys.get(s)) for s in ("train", "val")}
    names = {s: list(P[s]["names"]) for s in ("train", "val")}
    torch.save({**tok, "codec": codec.state_dict(), "names": names}, cache)
    if verbose:
        print(f"[get_tokens] built {cache.name}: train {tuple(tok['train'].shape)} val {tuple(tok['val'].shape)}")
    return {**tok, "codec": codec, "names": names}
