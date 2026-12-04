"""Sampling and evaluation: Completer (CFG DDIM, observation guidance, SDEdit from
SuperFlex), the model-evaluation-standard adapter, the conditioning check, team-protocol sweeps, diversity split
and the fidelity-vs-diversity plot.

    c = Completer(ckpt, cfg_yaml_or_None, 'cuda');  out = c.sample(x_in, K=10)      # eval outdict, batch K
    diagnose_cond(ckpt, '/content/drive/MyDrive/mvp-cache/cache/val_chair_partial.pt')
    evaluate(ckpt, '.../val_chair_occluded.pt', K=10, guidance=(0, 1, 1.5, 2, 3), out_dir=...)
    run_team_script('eval.py', '--model', 'pc-cond-diffusion', '--ckpt', ckpt, '--config', cfg, ...)
"""
import glob
import importlib
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from . import EVAL_ROOT, SF_ROOT, get_device, resolve, use_superflex
from . import data as D
from . import tokens as T
from .train import load_checkpoint

DIAG_TS = (100, 300, 500, 700, 900)


# =========================================================================== conditioning check (Dan's diagnose_cond)
@torch.no_grad()
def x0_errors(net, diff, x0, pts, ts=DIAG_TS, seed=0, batch=128, amp=False):
    """x0-MSE (normalised token space) at fixed noise levels with the right view, the view dropped, and another
    object's view (rolled by one). A model that uses the condition has right < dropped ~ wrong at mid/high t."""
    was_training = net.training
    net.eval()
    dev = x0.device
    g = torch.Generator(device=dev).manual_seed(seed)
    B = len(x0)
    perm = torch.roll(torch.arange(B, device=dev), 1)
    rows = {}
    ctx = torch.autocast("cuda", dtype=torch.float16) if (amp and dev.type == "cuda") else nullcontext()
    for t_ in ts:
        noise = torch.randn(x0.shape, generator=g, device=dev)
        t = torch.full((B,), t_, device=dev, dtype=torch.long)
        xt = diff.q_sample(x0, t, noise)
        ab = diff.sch.abar[t_].to(dev, torch.float32)
        errs = []
        for points, drop in ((pts, False), (pts, True), (pts[perm], False)):
            tot = 0.0
            for s in range(0, B, batch):
                sl = slice(s, s + batch)
                n = len(x0[sl])
                with ctx:
                    out = net(xt[sl], t[sl], {"points": points[sl],
                                              "drop": torch.full((n,), drop, dtype=torch.bool, device=dev)}).float()
                x0h, _ = diff.to_x0_eps(out, xt[sl], ab)
                tot += ((x0h - x0[sl]) ** 2).mean(dim=(1, 2)).sum().item()
            errs.append(tot / B)
        rows[int(t_)] = {"right_view": errs[0], "dropped": errs[1], "wrong_view": errs[2]}
    net.train(was_training)
    return rows


def diag_pass(rows, ts=(500, 700, 900), right_frac=0.7, wrong_frac=0.8):
    """Pass: right < 0.7 x dropped and wrong ~ dropped (>= 0.8 x dropped) at t in {500, 700, 900}."""
    ok_r = all(rows[t]["right_view"] < right_frac * rows[t]["dropped"] for t in ts if t in rows)
    ok_w = all(rows[t]["wrong_view"] >= wrong_frac * rows[t]["dropped"] for t in ts if t in rows)
    return {"uses_view": ok_r, "wrong_view_not_better": ok_w, "pass": ok_r and ok_w}


def print_diag(rows, diff=None):
    print(f"{'t':>5} {'abar':>8} {'right view':>11} {'dropped':>9} {'wrong view':>11} {'right/drop':>10}")
    for t_, r in rows.items():
        ab = float(diff.sch.abar[int(t_)]) if diff is not None else float("nan")
        print(f"{int(t_):>5} {ab:>8.4f} {r['right_view']:>11.4f} {r['dropped']:>9.4f} {r['wrong_view']:>11.4f} "
              f"{r['right_view'] / max(r['dropped'], 1e-12):>10.3f}")
    res = diag_pass(rows)
    print("conditioning check:", res)
    return res


def diagnose_cond(ckpt, cache, n=256, ts=DIAG_TS, device=None, pgt_npz=None, use_ema=True):
    """Conditioning health of a checkpoint on a partial cache (view 0 of the first n objects). Returns rows."""
    device = get_device(device)
    net, diff, codec, cfg, _ = load_checkpoint(ckpt, device, use_ema=use_ema)
    cb = D.CacheBatches(resolve(cache), codec, device, limit=n, view=0,
                        pgt_npz=pgt_npz or cfg.get("data", {}).get("pgt_val_npz"))
    pts, x0 = cb.tensors()
    rows = x0_errors(net, diff, x0, pts, ts, amp=device.startswith("cuda"))
    print(f"{ckpt}: {len(x0)} objects of {cache}")
    res = print_diag(rows, diff)
    return {"rows": rows, **res}


# =========================================================================== completer
class Completer:
    """K completions of a visible-normalised partial cloud. Sampling settings default to the config's
    `sample:` block (cfg = the run's config.yaml or None for the checkpoint's own)."""

    def __init__(self, ckpt, cfg=None, device=None, use_ema=None):
        self.device = get_device(device)
        ck_cfg = None if cfg is None else str(resolve(cfg))
        self.net, self.diff, self.codec, self.cfg, _ = load_checkpoint(
            ckpt, self.device, use_ema=True if use_ema is None else use_ema, cfg_override=ck_cfg)
        self.s = self.cfg.get("sample", {})
        self.amp = self.device.startswith("cuda")
        dc = self.cfg.data                     # older checkpoints keep n_points under data.viewer
        self.n_points = int(dc.get("n_points") or (dc.get("viewer") or {}).get("n_points", 4096))
        self.bounds = self.codec.bounds(self.device)
        self._sf = None

    # ---------------------------------------------------------------- helpers
    def _prep(self, x):
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        x = x[None] if x.dim() == 2 else x
        if x.shape[1] != self.n_points:
            idx = torch.randint(0, x.shape[1], (x.shape[0], self.n_points), device=self.device) \
                if x.shape[1] < self.n_points else torch.rand(x.shape[:2], device=self.device).argsort(1)[:, :self.n_points]
            x = x.gather(1, idx[..., None].expand(-1, -1, 3))
        return x

    def _opt(self, name, val, default=None):
        return self.s.get(name, default) if val is None else val

    def superflex_outdict(self, pts):
        """Deterministic SuperFlex on visible-normalised points (as DeterministicSampler): the SDEdit start."""
        if self._sf is None:
            use_superflex()
            from omegaconf import OmegaConf
            from superflex.superflex import SuperFlex
            name = self.s.get("sdedit_ckpt", "robust")
            sfc = OmegaConf.load(str(SF_ROOT / "checkpoints" / name / "config.yaml"))
            m = SuperFlex(sfc.superflex)
            ck = torch.load(str(SF_ROOT / "checkpoints" / name / "ckpt.pt"), map_location="cpu", weights_only=False)
            m.load_state_dict(ck.get("model_state_dict", ck), strict=False)
            self._sf = m.to(self.device).eval()
        out = self._sf(pts)
        return {k: out[k].float() for k in T.EVAL_KEYS if k in out}

    def _obs_guide(self, x_obs, cfg):
        """DPS-lite on x0: a normalised gradient step on UCD(x_in -> surface(decode(x0))) with soft existence,
        step = scale * (1 - abar_t), only for t < t_frac * T."""
        n_obs, scale, t_max = int(cfg.get("n_obs", 512)), float(cfg.get("scale", 0.1)), \
            float(cfg.get("t_frac", 0.7)) * self.diff.T
        sub = x_obs[:, torch.randperm(x_obs.shape[1], device=x_obs.device)[:n_obs]]

        def fn(x0, t_orig, ab):
            if t_orig >= t_max:
                return x0
            with torch.enable_grad():
                x = x0.detach().float().requires_grad_(True)
                p = self.codec.decode(x, clip=True)
                surf = T.surface_points(p, 12, 24)
                n, P, G, _ = surf.shape
                w = torch.sigmoid(4.0 * x[..., 22]).repeat_interleave(G, 1)
                loss = T.one_sided(sub, surf.reshape(n, P * G, 3), wb=w).sum()
                g, = torch.autograd.grad(loss, x)
            g = g / g.pow(2).mean((1, 2), keepdim=True).sqrt().clamp_min(1e-12)
            return (x0 - scale * (1.0 - ab) * g).to(x0.dtype)
        return fn

    # ---------------------------------------------------------------- sampling
    @torch.no_grad()
    def sample_batch(self, pts, K, guidance=None, obs_guidance=None, init=None, t0=None, steps=None, method=None,
                     eta=None, seed=None):
        """pts (B,N,3) -> outdict with batch B*K (object-major: rows b*K..b*K+K-1 belong to object b)."""
        pts = self._prep(pts)
        B = pts.shape[0]
        guidance = float(self._opt("guidance", guidance, 1.5))
        init = self._opt("init", init, "noise")
        gen = None if seed is None else torch.Generator(device=self.device).manual_seed(int(seed))
        ctx = torch.autocast("cuda", dtype=torch.float16) if self.amp else nullcontext()
        with ctx:
            c = self.net.encode_cond(pts)
        cond = {k: v.repeat_interleave(K, 0) for k, v in c.items() if torch.is_tensor(v)}
        x_init = t_start = None
        if init == "superflex":
            sf = self.superflex_outdict(pts)
            x_init = self.codec.encode(sf).repeat_interleave(K, 0)
            t_start = int(float(self._opt("t0", t0, 0.5)) * self.diff.T)
        og = self.s.get("obs_guidance", {}) or {}
        if obs_guidance is not None:
            og = dict(og, **obs_guidance) if isinstance(obs_guidance, dict) else dict(og, enabled=bool(obs_guidance))
        guide_fn = self._obs_guide(pts.repeat_interleave(K, 0), og) if og.get("enabled", False) else None
        x = self.diff.sample(self.net, cond, B * K, steps=int(self._opt("steps", steps, 50)),
                             method=self._opt("method", method, "ddim"), eta=float(self._opt("eta", eta, 0.0)),
                             guidance=guidance, x0_clip=self.bounds, x_init=x_init, t_start=t_start,
                             guide_fn=guide_fn, generator=gen, device=self.device, amp=self.amp)
        out = self.codec.decode(x.float(), clip=True)
        return {k: v.contiguous() for k, v in out.items()}     # some are slices; the eval needs contiguous

    @torch.no_grad()
    def sample(self, x_in, K, **kw):
        """x_in (N,3) -> outdict with batch K (eval keys; exist (K,16,1) in {0,1})."""
        return self.sample_batch(x_in, K, **kw)

    @torch.no_grad()
    def best_idx(self, out, x_in, n_obs=1024):
        """Native best guess: the sample with the lowest UCD (observed -> predicted active surface)."""
        x = self._prep(x_in)
        x = x[:, torch.randperm(x.shape[1], device=x.device)[:n_obs]]
        p = {k: v.float() for k, v in out.items() if k in T.EVAL_KEYS}
        surf = T.surface_points(p, 16, 32)
        K, P, G, _ = surf.shape
        w = (p["exist"].reshape(K, P) > 0.5).float().repeat_interleave(G, 1)
        ucd = T.one_sided(x.expand(K, -1, -1), surf.reshape(K, P * G, 3), wb=w, penalty=10.0)
        return int(ucd.argmin())


class PCCondDiffusionSampler:
    """model-evaluation-standard Sampler interface (duck-typed, so this package needs no import of samplers.py):
    __init__(ckpt_path, cfg_path, device), sample_superquadrics(x_in (N,3), K) -> outdict, native_best_idx."""

    def __init__(self, ckpt_path, cfg_path, device):
        self.c = Completer(ckpt_path, cfg_path, device)
        self._x = None

    @torch.no_grad()
    def sample_superquadrics(self, x_in, K):
        self._x = x_in
        return self.c.sample(x_in, K)

    def native_best_idx(self, out_k):
        return None if self._x is None else self.c.best_idx(out_k, self._x)

    def vote_only_idx(self, out_k):
        # eval.py (1c3b80b) asks every sampler for this; all K pccd samples are graded
        return []


# =========================================================================== team eval glue
def _team_eval():
    for p in (str(EVAL_ROOT), str(SF_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    use_superflex()
    import samplers
    samplers.string_to_sampler.setdefault("pc-cond-diffusion", PCCondDiffusionSampler)
    return importlib.import_module("eval")


def _occupancy_per_completion(team):
    """(K, N) bool occupancy with eval.superquadrics_to_surf_and_occ's rule (inside any primitive with exist > 0.5)."""
    def fn(out_k, pts):
        K = out_k["scale"].shape[0]
        sdfs = team.sdf_batch(pts.unsqueeze(0).expand(K, -1, -1), out_k)     # (K, P, N)
        return ((sdfs < 0) & (out_k["exist"].reshape(K, -1) > 0.5).unsqueeze(-1)).any(dim=1)
    return fn


def run_team_script(script="eval.py", *argv):
    """Run a model-evaluation-standard script's main() in-process with `pc-cond-diffusion` registered (no edit of
    samplers.py needed), e.g. run_team_script('eval.py', '--model', 'pc-cond-diffusion', '--ckpt', ...)."""
    team = _team_eval()
    mod = importlib.import_module(Path(script).stem)
    # render_3d_gallery.py calls occupancy_per_completion without defining it (lost in a merge): supply it
    # in-process until the shared file has it again; a no-op once it does
    if mod.__name__ == "render_3d_gallery" and not hasattr(mod, "occupancy_per_completion"):
        mod.occupancy_per_completion = _occupancy_per_completion(team)
    old = sys.argv
    sys.argv = [str(EVAL_ROOT / script), *map(str, argv)]
    try:
        return mod.main()
    finally:
        sys.argv = old


def diversity_split(pred_occ, q_pts, x_in, thr=0.05):
    """Per-query occupancy variance across K, split by the eval's unseen mask (distance to x_in > thr)."""
    p = pred_occ.float().mean(0)
    var = p * (1 - p)
    unseen = torch.cdist(q_pts, x_in).min(dim=1).values > thr
    vs = float(var[~unseen].mean()) if (~unseen).any() else float("nan")
    vu = float(var[unseen].mean()) if unseen.any() else float("nan")
    return {"var_seen": vs, "var_unseen": vu, "ratio": vu / max(vs, 1e-8)}


@torch.no_grad()
def evaluate(ckpt, partial_cache, clean_cache=None, K=10, guidance=(1.5,), t0=None, out_dir=None, cfg=None,
             max_objects=None, obs_guidance=None, steps=None, seed=0, device=None, pgt_npz=None, tag="pccd"):
    """Team metrics (eval.evaluate_object on eval.superquadrics_to_surf_and_occ) for a sweep over guidance w
    (or SDEdit t0 at guidance[0] when t0 is given), plus extras: diversity (mean pairwise CD), diversity_split,
    Chamfer to the GT-param surface (gt_* of the input cache, same frame), active primitives.

    As eval.py: the GT surface is the input cache's own 'surface' points (clean_cache is only a fallback for old
    caches without them: wrong frame), object i is sampled with seed + i, the native best guess is the one of
    PCCondDiffusionSampler, and undefined (NaN) values are left out of each mean. The CFG sweep starts from noise,
    so with `sample.init: noise` the setting equal to the config's `sample:` block repeats the official eval.py run.
    Writes one JSON per setting in eval.py's format
    (usable with compare_results.py) + 'extras'. Returns {label: summary}."""
    team = _team_eval()
    device = get_device(device)
    comp = Completer(ckpt, cfg, device)
    partial = team.CachedShapeNet(str(resolve(partial_cache)))
    if "surface" in partial.data:
        gt_source, clean_by_id = "input cache surface points", None
    else:
        assert clean_cache, f"{partial_cache} has no GT 'surface' points: rebuild it with build_cache.py"
        print("WARNING: GT surface from the clean cache, which is in a different frame; Chamfer-based metrics "
              "will be off. Rebuild the input cache with build_cache.py.")
        clean = team.CachedShapeNet(str(resolve(clean_cache)))
        clean_by_id = {str(clean.model_ids[i]): clean[i]["points"] for i in range(len(clean))}
        gt_source = "clean cache points (different frame)"
    sq = team.EqualDistanceSamplerSQ(n_samples=256, D_eta=0.05, D_omega=0.05)
    n = min(len(partial), max_objects) if max_objects else len(partial)
    pgt_npz = pgt_npz or comp.cfg.get("data", {}).get("pgt_val_npz")
    bscale = D.bending_scale_from_pgt(partial.model_ids, partial.data["gt_scale"], partial.data["gt_exist"], pgt_npz)
    out_dir = str(resolve(out_dir or os.path.join(os.path.dirname(str(ckpt)), "eval")))
    os.makedirs(out_dir, exist_ok=True)
    settings = [(float(w), None) for w in guidance] if t0 is None else [(float(guidance[0]), float(x)) for x in t0]

    def mean(rows, key):
        v = np.array([r[key] for r in rows], dtype=float)
        v = v[~np.isnan(v)]
        return (float(v.mean()) if len(v) else float("nan")), int(len(v))

    def json_value(v):
        return None if isinstance(v, float) and np.isnan(v) else v

    results = {}
    for w, tt in settings:
        rows, extras = [], []
        for i in range(n):
            torch.manual_seed(seed + i); np.random.seed(seed + i)
            s = partial[i]
            mid = str(partial.model_ids[i])
            x_in = s["points"].to(device).float()
            q_pts = s["points_iou"].to(device).float()
            q_occ = s["occupancies"].to(device).bool()
            y_gt = (s["surface"] if clean_by_id is None else clean_by_id[mid]).to(device).float()
            out = comp.sample(x_in, K, guidance=w, init="superflex" if tt is not None else "noise", t0=tt,
                              obs_guidance=obs_guidance, steps=steps)
            pred_surf, pred_occ = team.superquadrics_to_surf_and_occ(out, q_pts, sq)
            scores = team.evaluate_object(x_in, y_gt, q_pts, q_occ, pred_surf, pred_occ,
                                          native_best_idx=comp.best_idx(out, x_in))
            rows.append({"model_id": mid, **{k: float(v) for k, v in scores.items()}})
            Dm = torch.zeros(K, K, device=device)
            for a in range(K):
                for b in range(a + 1, K):
                    Dm[a, b] = Dm[b, a] = team.chamfer_l1(pred_surf[a], pred_surf[b])
            med = int(Dm.sum(1).argmin()) if K > 1 else 0
            ds = diversity_split(pred_occ, q_pts, x_in)
            gt = T.gt_keys_to_outdict({k: v[None].to(device) for k, v in s.items() if k.startswith("gt_")},
                                      None if bscale is None else bscale[i, partial.epoch % partial.views])
            gsurf, gocc = team.superquadrics_to_surf_and_occ(gt, q_pts, sq)
            cds = torch.stack([team.chamfer_l1(pred_surf[k], gsurf[0]) for k in range(K)])
            extras.append({
                "diversity_pairwise_cd": float(Dm.sum() / (K * (K - 1))) if K > 1 else 0.0,
                "var_seen": ds["var_seen"], "var_unseen": ds["var_unseen"],
                "n_active": float(out["exist"].reshape(K, -1).gt(0.5).sum(1).float().mean()),
                "cd_gtparam_mean": float(cds.mean()), "cd_gtparam_medoid": float(cds[med]),
                "gtparam_iou": team.binary_iou(gocc[0], q_occ)})
            if (i + 1) % 50 == 0:
                print(f"  w={w} t0={tt}: {i + 1}/{n}  A2 {mean(rows, 'A2_ucd_mean')[0]:.4f}")
        keys = [k for k in rows[0] if k != "model_id"]
        metrics = {k: mean(rows, k)[0] for k in keys}
        counts = {k: mean(rows, k)[1] for k in keys}
        ext = {k: mean(extras, k)[0] for k in extras[0]}
        ext["var_ratio_unseen_seen"] = ext["var_unseen"] / max(ext["var_seen"], 1e-8)
        label = f"{tag}_w{w:g}" + ("" if tt is None else f"_t0{tt:g}") + f"_K{K}"
        rec = {"model": "pc-cond-diffusion", "ckpt": str(ckpt), "K": K, "n_objects": n,
               "metrics": {k: json_value(v) for k, v in metrics.items()},
               "objects_scored": counts,
               "extras": {k: json_value(v) for k, v in ext.items()},
               "settings": {"partial_cache": str(partial_cache), "gt_surface": gt_source,
                            "unseen_dist": team.UNSEEN_DIST, "b2_band": team.B2_BAND, "seed": seed,
                            "guidance": w, "t0": tt, "obs_guidance": obs_guidance, "steps": steps},
               "per_object": [{k: json_value(v) for k, v in r.items()} for r in rows]}
        with open(os.path.join(out_dir, label + ".json"), "w") as f:
            json.dump(rec, f, indent=2)
        summ = {**metrics, **ext}
        print(f"{label}: " + ", ".join(f"{k} {v:.4f}" for k, v in summ.items()))
        results[label] = summ
    return results


def plot_tradeoff(json_dir, out_png=None):
    """Fidelity vs diversity: x = mean pairwise CD between samples, y = A2 UCD and A3 unseen IoU, one point per
    JSON written by `evaluate` (label = w / t0)."""
    import matplotlib.pyplot as plt
    recs = []
    for f in sorted(glob.glob(os.path.join(str(json_dir), "*.json"))):
        with open(f) as fh:
            r = json.load(fh)
        if "extras" in r:
            recs.append(r)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for r in recs:
        x = r["extras"]["diversity_pairwise_cd"]
        st = r["settings"]
        lab = f"w={st['guidance']:g}" + ("" if st.get("t0") is None else f", t0={st['t0']:g}")
        for a, key in zip(ax, ("A2_ucd_mean", "A3_unseen_iou")):
            if r["metrics"].get(key) is not None:
                a.scatter(x, r["metrics"][key])
                a.annotate(lab, (x, r["metrics"][key]), fontsize=8)
    for a, key in zip(ax, ("A2 UCD obs->pred (lower better)", "A3 unseen IoU (higher better)")):
        a.set_xlabel("diversity: mean pairwise CD"); a.set_ylabel(key); a.grid(alpha=0.3)
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=150)
    plt.show()
    return fig
