"""Stage 2 (M7, stretch): completion adapter for the team benchmark (model-evaluation-standard/eval.py).

FlexDiffusionSampler(Sampler).sample_superquadrics(x_in, K):
  1. SuperFlex robust on x_in (cache frame) -> init params.
  2. Map into an ONet-like frame: centre the init's bbox, longest side -> the train-set median longest side.
  3. Volume-sort the init into slots, encode, noise to t* (SDEdit).
  4. Reverse diffusion with Pi_Omega = RePaint replacement of the slots supported by visible points
     (support: >= cover_min of the slot's surface samples within tau of x_in, and >= n_min of x_in within tau of it).
  5. Decode and map back to the frame of x_in.
register() inserts "flex-diffusion" into samplers.string_to_sampler at runtime (the shared file is not edited);
run_gallery([...]) then draws it with model-evaluation-standard/render_3d_gallery.py in-process.
The noise comes from torch's global RNG, which eval.py and the viewer seed per object, so both see the same K
completions. DEFAULTS keys can be overridden with --sampler_args.

Known limitation: volume ordering fixes the visible parts' slots, so a hidden part larger than a visible one
cannot be inserted ahead of it (its slot is occupied by the anchored visible part).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import torch

from . import eval_modules, import_superflex, load_cfg, repo_path
from . import geometry as G
from .sample import ChannelProjector

DEFAULTS = dict(superflex_ckpt="latent-variable-superflex/checkpoints/robust/ckpt.pt",
                superflex_cfg="latent-variable-superflex/checkpoints/robust/config.yaml",
                t_star=400, tau=0.02, cover_min=0.3, n_min=0.02, steps=100, seed=0)


# ============================================================================ frames
def frame_of(p: dict, extra_pts: Optional[torch.Tensor] = None, n: int = 16):
    """bbox centre (B,3) and longest side (B,) of the active primitives' surface (+ extra points)."""
    pts = G.surface_points_grid(p, n, n)                             # (B,P,N,3)
    B, P, N, _ = pts.shape
    m = G.active_mask(p)[:, :, None].expand(B, P, N).reshape(B, -1)
    pts = pts.reshape(B, -1, 3)
    if extra_pts is not None:
        e = extra_pts.to(pts).expand(B, -1, -1)
        pts = torch.cat([pts, e], 1)
        m = torch.cat([m, torch.ones(e.shape[:2], dtype=torch.bool, device=m.device)], 1)
    inf = torch.tensor(float("inf"), dtype=pts.dtype, device=pts.device)
    lo = torch.where(m[..., None], pts, inf).amin(1)
    hi = torch.where(m[..., None], pts, -inf).amax(1)
    return (lo + hi) / 2, (hi - lo).amax(-1).clamp_min(1e-4)


def to_frame(p: dict, c, s) -> dict:
    """x -> (x - c) * s  (s scalar per object): scale and trans scale, curvature k scales by 1/s."""
    q = G.clone(G.outdict(p))
    s = torch.as_tensor(s, dtype=q["scale"].dtype).reshape(-1, 1, 1)
    q["trans"] = (q["trans"] - c[:, None]) * s
    q["scale"] = q["scale"] * s
    q["bending_k"] = q["bending_k"] / s
    return q


def from_frame(p: dict, c, s) -> dict:
    q = G.clone(G.outdict(p))
    s = torch.as_tensor(s, dtype=q["scale"].dtype).reshape(-1, 1, 1)
    q["trans"] = q["trans"] / s + c[:, None]
    q["scale"] = q["scale"] / s
    q["bending_k"] = q["bending_k"] * s
    return q


def train_median_size(cfg) -> float:
    """Median longest bbox side of the train fits (cached in data_dir/frame_stats.json)."""
    from . import data as D
    path = Path(cfg.paths.data_dir) / "frame_stats.json"
    if path.exists():
        return float(json.loads(path.read_text())["median_longest_side"])
    p = D.params_torch(D._load_split(cfg, "train"))
    sizes = torch.cat([frame_of(G.index(p, slice(i, i + 256)))[1] for i in range(0, p["scale"].shape[0], 256)])
    med = float(sizes.median())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"median_longest_side": med, "n": int(sizes.numel())}))
    return med


# ============================================================================ SuperFlex init
def _cpu_defaults():
    """superflex.models.decoder's positional encodings default to device='cuda' (they build a buffer at init).
    For CPU use, switch those defaults at runtime (the shared code is not edited); buffers follow .to(device)."""
    import importlib
    import inspect
    dec = importlib.import_module("superflex.models.decoder")
    for _, cls in inspect.getmembers(dec, inspect.isclass):
        init = cls.__dict__.get("__init__")
        d = getattr(init, "__defaults__", None)
        if d and "cuda" in d:
            init.__defaults__ = tuple("cpu" if v == "cuda" else v for v in d)


class SuperFlexInit:
    def __init__(self, ckpt, cfg, device="cpu"):
        from omegaconf import OmegaConf
        mods = import_superflex(need_model=True)
        if not str(device).startswith("cuda"):
            _cpu_defaults()
        sf_cfg = OmegaConf.load(str(repo_path(cfg)))
        self.model = mods["superflex"].SuperFlex(sf_cfg.superflex).to(device)
        ck = torch.load(str(repo_path(ckpt)), map_location=device, weights_only=False)
        self.model.load_state_dict(ck.get("model_state_dict", ck), strict=False)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, x_in: torch.Tensor) -> dict:
        out = self.model(x_in[None].to(self.device).float())
        p = {k: out[k].double() for k in ("scale", "shape", "rotate", "trans") if k in out}
        p["exist"] = (out["exist"].reshape(1, -1, 1) > 0.5).double()
        for k, d in (("tapering", 2), ("bending_k", 3), ("bending_a", 3)):
            p[k] = out[k].double() if k in out else p["scale"].new_zeros(1, p["scale"].shape[1], d)
        return G.sanitize(p)


@torch.no_grad()
def support(p: dict, x: torch.Tensor, tau: float, cover_min: float, n_min: float, per_prim: int = 256):
    """(P,) bool: active slots supported by the visible points x (N,3) (same frame as p, batch 1)."""
    act = G.active_mask(p)[0]
    sd = G.sdf(x[None], p)[0].abs()                                  # (P, N)
    near = (sd < tau).float().mean(1)                                # fraction of x near slot
    pts = G.sample_surface(p, per_prim)[0]                           # (P, n, 3)
    d = torch.cdist(pts.reshape(-1, 3).float(), x.float()).min(1).values.reshape(pts.shape[0], -1)
    cover = (d < tau).float().mean(1)
    return act & (cover >= cover_min) & (near >= n_min)


@torch.no_grad()
def complete(x_in: torch.Tensor, K: int, net, diff, codec, init: SuperFlexInit, opts: dict, med_size: float,
             seed: int = 0) -> tuple:
    dev = next(net.parameters()).device
    p0 = init(x_in)                                                  # cache frame, batch 1
    c, L = frame_of(p0, x_in[None].to(p0["scale"]))
    s = med_size / L
    pf = to_frame(p0, c, s)
    xf = (x_in.to(c) - c) * s
    tok0, perm = codec.encode(pf, return_perm=True)                  # (1,K_max,D), slots volume-sorted
    sup = support(pf, xf, opts["tau"] * float(s), opts["cover_min"], opts["n_min"])
    sup_sorted = torch.zeros(codec.K_max, dtype=torch.bool)
    sup_sorted[: perm.shape[1]] = sup[perm[0]]
    m = torch.zeros(codec.K_max, codec.dim, dtype=torch.bool)
    m[sup_sorted] = True
    g = torch.Generator().manual_seed(seed)
    proj = ChannelProjector(diff, m, tok0[0].float(), generator=torch.Generator().manual_seed(seed + 1))
    x = diff.p_sample_loop(net, K, steps=int(opts["steps"]), project=proj, generator=g, K=codec.K_max, D=codec.dim,
                           device=dev, x_init=tok0.float().expand(K, -1, -1), t_start=int(opts["t_star"]))
    p = codec.decode(x.double().cpu())
    out = from_frame(p, c.expand(K, -1).cpu(), s.expand(K).cpu())
    od = G.outdict(out)
    return {k: v.float() for k, v in od.items()}, {"support": sup_sorted, "frame": (c, s), "init": p0}


def _sampler_base():
    try:
        return eval_modules()["samplers"].Sampler
    except Exception:  # pragma: no cover
        return object


class FlexDiffusionSampler(_sampler_base()):
    """ckpt_path = flex-diffusion run checkpoint (EMA weights); cfg_path = flex-diffusion config (``complete``
    section overrides DEFAULTS) or None. Keyword ``opts`` (--sampler_args) override both."""

    def __init__(self, ckpt_path: str, cfg_path: Optional[str] = None, device: Optional[str] = None, **opts):
        from .train import load
        unknown = set(opts) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown flex-diffusion options {sorted(unknown)}; known: {sorted(DEFAULTS)}")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net, self.diff, self.codec, ck_cfg = load(ckpt_path, device)
        cfg = load_cfg(cfg_path) if cfg_path else load_cfg(ck_cfg)
        self.opts = {**DEFAULTS, **dict(cfg.get("complete", {}) or {}), **opts}
        self.init = SuperFlexInit(self.opts["superflex_ckpt"], self.opts["superflex_cfg"], device)
        self.med = train_median_size(cfg)
        self.last_info = None

    @torch.no_grad()
    def sample_superquadrics(self, x_in: torch.Tensor, K: int) -> dict:
        # one draw from the global RNG: seeding torch per object reproduces that object's completions
        seed = int(torch.randint(0, 2 ** 62, (1,))) + int(self.opts["seed"])
        out, info = complete(x_in, K, self.net, self.diff, self.codec, self.init, self.opts, self.med, seed=seed)
        self.last_info = info
        dev = x_in.device
        return {k: v.to(dev).contiguous() for k, v in out.items()}

    def native_best_idx(self, out_k: dict):
        return None


def register(name: str = "flex-diffusion"):
    """Add the sampler to model-evaluation-standard's registry at runtime (no edit of samplers.py)."""
    S = eval_modules()["samplers"]
    S.string_to_sampler[name] = FlexDiffusionSampler
    try:  # eval.py imported `string_to_sampler` by name: same dict object, so it sees the entry too
        ev = eval_modules()["eval"]
        ev.string_to_sampler[name] = FlexDiffusionSampler
    except Exception:
        pass
    return S.string_to_sampler


def run_gallery(argv, name: str = "flex-diffusion"):
    """model-evaluation-standard/render_3d_gallery.py in-process with this sampler registered, e.g.
    run_gallery(["--ckpt", CKPT, "--config", "configs/chair.yaml", "--partial_cache", CACHE, "--K", 10,
                 "--lim", "auto", "--out_prefix", PREFIX])."""
    register(name)
    viewer = eval_modules()["render_3d_gallery"]
    old = sys.argv
    sys.argv = ["render_3d_gallery.py", "--model", name, *map(str, argv)]
    try:
        viewer.main()
    finally:
        sys.argv = old
