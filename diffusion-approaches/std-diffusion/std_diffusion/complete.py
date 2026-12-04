"""Stage 2 (PLAN §8, stretch): completion of a partial scan with the unconditional DoSs prior, as a
model-evaluation-standard Sampler.

  1. SuperDec on x_in (cache frame).
  2. Map into an ONet-like frame: centre the init's bbox, longest side -> train-set median longest side.
  3. Volume-sort the init into slots, encode, noise to t*.
  4. Reverse diffusion with Pi_Omega = RePaint replacement of the slots supported by visible points
     (fraction of the primitive's surface samples within tau=0.02 of x_in >= cover_min).
  5. Decode and map back.

register() inserts "std-diffusion" into samplers.string_to_sampler at runtime (the shared file is not edited);
run_eval([...]) and run_gallery([...]) then run model-evaluation-standard/eval.py and render_3d_gallery.py (the 3-D
viewer) in-process.

Known limitation: volume ordering fixes the visible parts' slots, so a hidden part larger than a visible one
cannot be inserted ahead of it (it can only appear in a later, smaller slot).
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from . import EVAL_DIR, import_superflex
from . import geometry as G
from .sample import replacement_projection


def _eval_modules():
    import_superflex()
    if str(EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(EVAL_DIR))
    import samplers
    return samplers


def bbox_of(p: dict, b: int = 0, per_prim: int = 200):
    pts = G.surface_points({k: v[b:b + 1] for k, v in p.items()}, per_prim)[0]
    v = G.valid_mask({k: v[b:b + 1] for k, v in p.items()})[0]
    pts = pts[v].reshape(-1, 3) if v.any() else pts.reshape(-1, 3)
    lo, hi = pts.min(0).values, pts.max(0).values
    return (lo + hi) / 2, (hi - lo).max()


def transform_params(p: dict, c, s):
    """x -> (x - c) * s on params."""
    q = dict(p)
    q["trans"] = (p["trans"] - c) * s
    q["scale"] = p["scale"] * s
    return q


def train_median_extent(cfg, n=512, per_prim=200):
    from .data import fits_to_params, load_split
    tr = load_split(cfg.data, "train")
    k = min(n, len(tr["names"]))
    p = fits_to_params({key: v[:k] for key, v in tr.items()})
    ext = [float(bbox_of(p, b, per_prim)[1]) for b in range(k)]
    return float(np.median(ext))


def coverage(p: dict, x_in: torch.Tensor, tau=0.02, per_prim=300):
    """(K,) fraction of each primitive's surface samples within tau of the visible points."""
    S = G.surface_points(p, per_prim)[0]                       # (K, S, 3)
    d = torch.cdist(S.reshape(-1, 3), x_in.float()).min(1).values.view(S.shape[0], -1)
    return (d < tau).float().mean(1)


class StdDiffusionSampler:
    """model-evaluation-standard Sampler interface: sample_superquadrics(x_in (N,3), K) -> outdict, batch K."""

    def __init__(self, ckpt_path: str, cfg_path: str | None = None, device: str = "cpu", t_star: float = 0.5,
                 cover_min: float = 0.3, tau: float = 0.02, steps: int | None = None):
        from .fit_superdec import load_superdec
        from .train import load
        self.device = device
        self.net, self.diffusion, self.codec, self.cfg = load(ckpt_path, device)
        self.superdec = load_superdec(device)
        self.t_star, self.cover_min, self.tau = t_star, cover_min, tau
        self.steps = steps or int(self.cfg.diffusion.get("sample_steps", 100))
        self.L_train = train_median_extent(self.cfg)
        self.last_info = {}

    @torch.no_grad()
    def init_params(self, x_in):
        o = self.superdec(x_in[None].to(self.device).float())
        return {"scale": o["scale"].cpu(), "shape": o["shape"].cpu(), "rotate": o["rotate"].cpu(),
                "trans": o["trans"].cpu(), "exist": (o["exist"].cpu() > 0.5).float()}

    @torch.no_grad()
    def sample_superquadrics(self, x_in: torch.Tensor, K: int) -> dict:
        x_in = x_in.detach().cpu().float()
        p0 = self.init_params(x_in)
        c, L = bbox_of(p0)
        s = self.L_train / float(L.clamp_min(1e-6))
        pf = transform_params(p0, c, s)
        xf = (x_in - c) * s
        q = self.codec.sort(pf)                                  # volume-sorted init (K_src slots)
        q = {k: v.float() for k, v in q.items()}
        z0 = self.codec.encode(q)                                # same order as q (sort is idempotent)
        cov = coverage(q, xf, tau=self.tau * s)
        n_slots = min(self.codec.K_max, cov.shape[0])
        anchor = torch.zeros(self.codec.K_max, dtype=torch.bool)
        anchor[:n_slots] = (cov[:n_slots] >= self.cover_min) & (q["exist"][0, :n_slots, 0] > 0.5)
        mask = anchor[:, None].expand(-1, self.codec.token_dim)
        T = self.diffusion.T
        t_start = int(round(self.t_star * (T - 1)))
        # noise seeded from the global RNG, which eval.py and render_3d_gallery.py seed per object
        g = torch.Generator().manual_seed(int(torch.randint(0, 2 ** 62, (1,))))
        xT = self.diffusion.q_sample(z0.expand(K, -1, -1), torch.full((K,), t_start),
                                     torch.randn((K, *z0.shape[1:]), generator=g))
        proj = replacement_projection(self.diffusion, z0[0], mask, g)
        x = self.diffusion.p_sample_loop(self.net, K, steps=self.steps, x_T=xT, t_start=t_start, generator=g,
                                         project=proj, shape=(self.codec.K_max, self.codec.token_dim),
                                         device=self.device)
        p = self.codec.decode(torch.nan_to_num(x.cpu()))
        out = transform_params(p, torch.zeros(3), 1.0 / s)
        out["trans"] = out["trans"] + c
        Kk, M = out["scale"].shape[:2]
        z = torch.zeros(Kk, M, 3)
        out.update({"tapering": torch.zeros(Kk, M, 2), "bending_k": z, "bending_a": z.clone()})
        self.last_info = {"anchors": int(anchor.sum()), "n_init": int(q["exist"].sum()), "scale": s}
        return {k: v.to(self.device).contiguous() for k, v in out.items()}

    def native_best_idx(self, out_k: dict):
        return None


def register(name: str = "std-diffusion"):
    """Insert the sampler into model-evaluation-standard/samplers.string_to_sampler (runtime only)."""
    samplers = _eval_modules()

    class _Registered(StdDiffusionSampler, samplers.Sampler):
        def __init__(self, ckpt_path, cfg_path, device, **opts):     # opts: --sampler_args
            super().__init__(ckpt_path, cfg_path, device, **opts)

    samplers.string_to_sampler[name] = _Registered
    return samplers.string_to_sampler


def run_eval(argv: list[str]):
    """Run model-evaluation-standard/eval.py in-process with the registered sampler, e.g.
    run_eval(['--model', 'std-diffusion', '--ckpt', ckpt, '--config', 'none', '--partial_cache', ...,
              '--K', '10', '--out', 'res.json']).
    The GT surface is the input cache's 'surface'; add '--clean_cache' only for old caches without it."""
    register()
    import eval as team_eval
    _run_main(team_eval, "eval.py", argv)


def run_gallery(argv: list[str]):
    """Run the team 3-D viewer, model-evaluation-standard/render_3d_gallery.py, in-process with the registered
    sampler, e.g. run_gallery(['--model', 'std-diffusion', '--ckpt', ckpt, '--config', 'none', '--partial_cache', ...,
    '--K', '10', '--lim', 'auto', '--out_prefix', 'std_gallery']). Sampler options go in '--sampler_args'."""
    register()
    import matplotlib
    matplotlib.use("Agg")
    import render_3d_gallery
    _run_main(render_3d_gallery, "render_3d_gallery.py", argv)


def _run_main(module, prog: str, argv: list[str]):
    old = sys.argv
    try:
        sys.argv = [prog] + list(argv)
        module.main()
    finally:
        sys.argv = old
