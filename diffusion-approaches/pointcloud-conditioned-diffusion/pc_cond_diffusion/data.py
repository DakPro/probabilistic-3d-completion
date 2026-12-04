"""Data: the team's precomputed ShapeNet caches (the same `train_chair.pt` / `val_chair_partial.pt` the other
approaches train and validate on, built once by scripts-Colab/build_cache.ipynb with superflex.data.cache), the
token codec fitted on them, and data checks.

The caches hold, per chair and pre-drawn view, the partial input `points` (4096, visible-part normalised) and the
pseudo-GT params `gt_*` already moved into that frame. Nothing is generated during training.
"""
import os

import numpy as np
import torch

from . import resolve, use_superflex
from . import tokens as T


# =========================================================================== team caches
def bending_scale_from_pgt(model_ids, gt_scale, gt_exist, pgt_npz):
    """Per (object, view) frame scale s = raw_scale / gt_scale (median over active slots), from the pseudo-GT
    npz the cache was built with. Used to fix the cache's unscaled gt bending_k. Returns (n,V) or None."""
    pgt_npz = resolve(pgt_npz)
    if pgt_npz is None or not os.path.exists(str(pgt_npz)):
        return None
    d = np.load(str(pgt_npz), allow_pickle=True)
    row = {}
    for i, nm in enumerate(d["names"]):
        row.setdefault(str(nm), i)          # chair/table duplicates share one fit; first one is fine for scale
    raw = torch.as_tensor(d["scale"]).float()
    s = torch.ones(gt_scale.shape[:2])
    miss = 0
    for i, mid in enumerate(model_ids):
        j = row.get(str(mid))
        if j is None:
            miss += 1
            continue
        act = gt_exist[i].reshape(gt_scale.shape[1], -1)[..., 0] > 0.5           # (V,P)
        ratio = raw[j][None] / gt_scale[i].clamp_min(1e-8)                        # (V,P,3)
        for v in range(gt_scale.shape[1]):
            r = ratio[v][act[v]] if act[v].any() else ratio[v]
            s[i, v] = r.median()
    if miss:
        print(f"bending fix: {miss}/{len(model_ids)} ids not found in {pgt_npz} (left unscaled)")
    return s


class CacheBatches:
    """A CachedShapeNet cache (points + gt_* already in the partial frame) as device tensors.

    Training: `sample(B)` draws random (object, view) pairs. Validation: view 0 of every object (`view=0`). gt bending_k is rescaled with `pgt_npz` (see bending_scale_from_pgt)."""

    def __init__(self, cache_path, codec=None, device="cpu", limit=None, pgt_npz=None, view=None,
                 categories=("03001627",)):
        use_superflex()
        from superflex.data.cache import CachedShapeNet
        ds = CachedShapeNet(str(cache_path), categories=list(categories) if categories else None)
        n = len(ds) if limit is None else min(limit, len(ds))
        data = {k: v[:n] for k, v in ds.data.items()}
        if view is not None:
            data = {k: v[:, view:view + 1] for k, v in data.items()}
        self.model_ids = ds.model_ids[:n]
        self.V = data["points"].shape[1]
        bs = bending_scale_from_pgt(self.model_ids, data["gt_scale"], data["gt_exist"], pgt_npz)
        self.bend_scale = (torch.ones(n, self.V) if bs is None else bs).to(device)
        self.points = data["points"].to(device)                                   # float16 (n,V,4096,3)
        self.gt = {k: data[k].float().to(device) for k in data if k.startswith("gt_")}
        self.points_iou = data.get("points_iou")
        self.occupancies = data.get("occupancies")
        self.codec, self.device, self.n = codec, device, n

    def __len__(self):
        return self.n

    def get(self, i, v=None):
        i = torch.as_tensor(i, device=self.device)
        v = torch.zeros_like(i) if v is None else torch.as_tensor(v, device=self.device)
        p = T.gt_keys_to_outdict({k: x[i, v] for k, x in self.gt.items()}, self.bend_scale[i, v])
        return self.points[i, v].float(), p

    def sample(self, B, generator=None):
        i = torch.randint(0, self.n, (B,), device=self.device, generator=generator)
        v = torch.randint(0, self.V, (B,), device=self.device, generator=generator)
        pts, p = self.get(i, v)
        return i, pts, p

    def tensors(self, n=None):
        """(points (n,4096,3), x0 tokens (n,16,23)) of view 0 for the first n objects."""
        n = self.n if n is None else min(n, self.n)
        pts, p = self.get(torch.arange(n, device=self.device))
        return pts, self.codec.encode(p)

    def batches(self, bs=128, n=None):
        pts, x0 = self.tensors(n)
        for s in range(0, len(pts), bs):
            yield pts[s:s + bs], x0[s:s + bs]


@torch.no_grad()
def fit_codec(source, save=None, spread="mad_wstd", bs=256) -> T.TokenCodec:
    """Fit the TokenCodec on the active slots of every (object, view) of a CacheBatches."""
    codec = T.TokenCodec(spread=spread)
    rows = []
    for v in range(source.V):
        for s in range(0, len(source), bs):
            i = torch.arange(s, min(s + bs, len(source)), device=source.device)
            _, p = source.get(i, torch.full_like(i, v))
            raw = codec.ordered_raw(p)
            rows.append(raw[raw[..., 22] > 0].cpu())
    codec.fit(torch.cat(rows))
    if save is not None:
        codec.save(save)
    return codec


# =========================================================================== checks (notebook 00)
@torch.no_grad()
def check_codec(shapenet_root, pgt_dir, codec=None, n=200, split="train", category="03001627", iou_thr=0.8,
                device="cpu", use_superflex_sdf=True):
    """Codec check: round trip on n pseudo-GT objects (max |delta sdf|) and the IoU of the raw / re-decoded
    params against points.npz occupancies, compared with the csv IoU."""
    pgt_dir = resolve(pgt_dir)
    pgt = T.load_pseudo_gt(pgt_dir / f"{split}.npz", pgt_dir / f"{split}_metrics.csv", category, iou_thr)
    idx = np.arange(min(n, len(pgt["names"])))
    p = T.npz_rows_to_outdict(pgt, idx, device=device, dtype=torch.float64)
    codec = codec or T.TokenCodec()
    if use_superflex_sdf:
        use_superflex()
    rt = T.roundtrip_check(p, codec, use_superflex_sdf=use_superflex_sdf)
    sdf_fn = T.sdf
    if use_superflex_sdf:
        from superflex.loss.utils import sdf_batch as sdf_fn
    q = {k: v for k, v in codec.decode(codec.encode(p), clip=False).items() if k in T.EVAL_KEYS}
    ious_raw, ious_rt, csv = [], [], []
    for j, i in enumerate(idx):
        path = os.path.join(str(shapenet_root), category, str(pgt["names"][i]), "points.npz")
        try:
            pd_ = np.load(path)
        except Exception:
            continue
        pts = torch.as_tensor(pd_["points"], dtype=torch.float64, device=device)[None]
        occ = pd_["occupancies"]
        occ = np.unpackbits(occ)[:pts.shape[1]] if occ.dtype == np.uint8 else occ
        occ = torch.as_tensor(occ.astype(bool), device=device)
        for pp, acc in ((p, ious_raw), (q, ious_rt)):
            one = {k: v[j:j + 1] for k, v in pp.items()}
            s = sdf_fn(pts, one)
            pred = ((s < 0) & (one["exist"].reshape(1, -1, 1) > 0.5)).any(1)[0]
            acc.append(float((pred & occ).sum()) / max(float((pred | occ).sum()), 1.0))
        csv.append(float(pgt["iou"][i]))
    ious_raw, ious_rt, csv = map(np.array, (ious_raw, ious_rt, csv))
    res = dict(rt, n_iou=len(csv), iou_raw=float(ious_raw.mean()) if len(csv) else float("nan"),
               iou_roundtrip=float(ious_rt.mean()) if len(csv) else float("nan"),
               iou_csv=float(csv.mean()) if len(csv) else float("nan"),
               max_abs_iou_raw_vs_csv=float(np.abs(ious_raw - csv).max()) if len(csv) else float("nan"),
               max_abs_iou_rt_vs_raw=float(np.abs(ious_rt - ious_raw).max()) if len(csv) else float("nan"))
    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()})
    return res


@torch.no_grad()
def check_frame(val_cache, pgt_npz, n=200):
    """Frame check against a team cache: x_in should have mean 0 and max|x| = 0.5 (normalize_points);
    s = raw_scale / gt_scale and mu = t_raw - s gt_trans must agree across slots; rotation, exponents and
    tapering must equal the raw pseudo-GT; reports the gt bending_k ratio (1.0 means the cache left k unscaled)."""
    use_superflex()
    from superflex.data.cache import CachedShapeNet
    ds = CachedShapeNet(str(val_cache), categories=["03001627"])
    d = np.load(str(resolve(pgt_npz)), allow_pickle=True)
    row = {}
    for i, nm in enumerate(d["names"]):
        row.setdefault(str(nm), i)
    st = {"mean_abs_xin_mean": [], "max_abs_x": [], "s_rel_spread": [], "mu_spread": [], "rot_err": [],
          "shape_err": [], "taper_err": [], "bend_k_ratio": []}
    for i in range(min(n, len(ds))):
        it = ds[i]
        j = row.get(str(it["model_id"]))
        if j is None:
            continue
        x = it["points"].double()
        st["mean_abs_xin_mean"].append(float(x.mean(0).abs().max()))
        st["max_abs_x"].append(float(x.abs().max()))
        act = it["gt_exist"].reshape(-1) > 0.5
        r = torch.as_tensor(d["scale"][j]).double()[act] / it["gt_scale"].double()[act]
        s = r.median()
        st["s_rel_spread"].append(float((r - s).abs().max() / s))
        mu = torch.as_tensor(d["translation"][j]).double()[act] - s * it["gt_trans"].double()[act]
        st["mu_spread"].append(float((mu - mu.median(0).values).abs().max()))
        st["rot_err"].append(float((torch.as_tensor(d["rotation"][j]).double()[act]
                                    - it["gt_rotate"].double()[act]).abs().max()))
        st["shape_err"].append(float((torch.as_tensor(d["exponents"][j]).double()[act]
                                      - it["gt_shape"].double()[act]).abs().max()))
        st["taper_err"].append(float((torch.as_tensor(d["tapering"][j]).double()[act]
                                      - it["gt_tapering"].double()[act]).abs().max()))
        k_raw = torch.as_tensor(d["bending"][j]).double()[act][:, 0::2]
        k_gt = it["gt_bending"].double()[act][:, 0::2]
        ok = k_raw.abs() > 1e-4
        if ok.any():
            st["bend_k_ratio"].append(float((k_gt[ok] / k_raw[ok]).median()))
    res = {k: float(np.max(v)) if k not in ("bend_k_ratio",) else float(np.median(v)) for k, v in st.items() if v}
    res["n"] = len(st["rot_err"])
    print(res)
    return res
