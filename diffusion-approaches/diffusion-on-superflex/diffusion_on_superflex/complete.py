"""The sampler / Python API, and the runners for the team's eval.py and 3-D viewer.

``DiffusionOnSuperflexSampler`` subclasses ``flex_diffusion.complete.FlexDiffusionSampler`` (which loads the flex
checkpoint, the robust SuperFlex and the train-set frame size) and calls ``flex_diffusion.complete.complete``:
SuperFlex on x_in -> flex frame -> volume-sorted 16 x 23 tokens -> noise to t_star -> reverse diffusion -> decode
-> back to x_in's frame. With ``anchor=False`` (default) flex's RePaint mask is empty (cover_min is set above 1).

Seeds. ``complete(x_in, K, seed=s)`` returns exactly the completions that eval.py / the viewer get for an object
after ``torch.manual_seed(s)``; for object i of a cache run with ``--seed S`` that is ``seed=S + i``. The K noises are
drawn as one block, so the first completions of a K=3 call are not those of a K=10 call.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import torch

from . import DEFAULT_CONFIG, NAME, PROJECT_DIR

from flex_diffusion import complete as FC
from flex_diffusion import eval_modules, load_cfg
from flex_diffusion import geometry as G
from flex_diffusion.diffusion import space_timesteps

CFG_SECTION = "diffusion_on_superflex"
DEFAULTS = {**FC.DEFAULTS, "anchor": False, "t_star": 400, "steps": 100, "seed": 0, "noise": True}
PER_CALL = ("anchor", "noise", "t_star", "steps", "tau", "cover_min", "n_min")   # superflex_* need a reload
_NO_ANCHOR_COVER = 2.0          # a coverage fraction is <= 1, so no slot is ever anchored


def config_path(cfg=None) -> str:
    """Absolute path of a config: None -> this folder's configs/chair.yaml; relative paths are taken from the cwd,
    then from diffusion-on-superflex/ (flex's load_cfg alone would silently pick flex's configs/chair.yaml)."""
    p = Path(cfg) if cfg is not None else DEFAULT_CONFIG
    if not p.is_absolute() and not p.exists() and (PROJECT_DIR / p).exists():
        p = PROJECT_DIR / p
    elif not p.is_absolute() and not p.exists():
        return str(p)                                   # flex's own fallback / error
    return str(p.resolve())


def _check(settings: dict, T: int) -> dict:
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown {NAME} options {sorted(unknown)}; known: {sorted(DEFAULTS)}")
    if not isinstance(settings["anchor"], bool):
        raise ValueError(f"anchor must be true or false, not {settings['anchor']!r}")
    if not isinstance(settings["noise"], bool):
        raise ValueError(f"noise must be true or false, not {settings['noise']!r}")
    if not 0 <= int(settings["t_star"]) < T:
        raise ValueError(f"t_star must be in [0, {T - 1}], not {settings['t_star']}")
    if int(settings["steps"]) < 1:
        raise ValueError(f"steps must be >= 1, not {settings['steps']}")
    return settings


class _NoiseFree:
    """Stands in for flex's GaussianDiffusion inside FC.complete when ``noise`` is False. x_init (SuperFlex's tokens) is
    taken AS the noisy sample x_t at the start step: nothing is added or rescaled. The reverse steps are deterministic
    (DDIM, eta = 0), so no noise enters anywhere and all K results are identical. Anchored entries are held at their
    SuperFlex values after every step."""

    def __init__(self, diff):
        self.diff = diff

    def __getattr__(self, name):
        return getattr(self.diff, name)

    @torch.no_grad()
    def p_sample_loop(self, net, n, steps=100, project=None, x_init=None, t_start=None, device=None, **_):
        sch = self.diff._sampling_schedule(steps)
        idxs = [i for i in range(sch.n) if int(sch.timesteps[i]) <= t_start] or [0]
        x = x_init.to(device).float()
        for i in reversed(idxs):
            eps = net(x, torch.full((n,), int(sch.timesteps[i]), device=device, dtype=torch.long)).float()
            ab, prev = sch.abar[i].to(x), sch.abar_prev[i].to(x)
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
            x = prev.sqrt() * x0 + (1 - prev).sqrt() * eps
            if project is not None:
                x = torch.where(project.mask.to(x.device), project.value.to(x), x)
        return x


@dataclass
class Completion:
    """Result of one ``complete`` call. All param dicts are in x_in's frame, float32, on x_in's device, with keys
    scale, shape (B,16,.), rotate (B,16,3,3), trans, exist (B,16,1), tapering, bending_k, bending_a.

    before            B=1. The RAW robust SuperFlex prediction (native slot order), after flex's SuperFlexInit:
                      exist thresholded at 0.5 and G.sanitize (valid-range clamps, orthonormal rotations, bends
                      below SuperFlex's own skip threshold zeroed). NOT passed through the token codec.
    before_roundtrip  B=1. The same primitives through the codec (frame change -> encode -> decode -> frame back),
                      i.e. what the diffusion starts from before any noise: slots sorted by volume and decode
                      clamps applied. Computed on first access (it repeats the mesh-volume sort).
    completions       B=K. The denoised completions (slots in volume order).
    anchored          (16,) bool over volume-sorted slots: slots held fixed (all False without anchoring).
    seed, noise_seed  the ``seed`` argument (None: drawn from torch's global RNG) and the generator seed used.
    t_start, n_steps  the grid timestep the noising actually started at, and the number of reverse steps.
    settings          the settings of this call.
    """
    before: dict
    completions: dict
    anchored: torch.Tensor
    seed: Optional[int]
    noise_seed: int
    t_start: int
    n_steps: int
    settings: dict
    _roundtrip: Callable[[], dict] = field(repr=False, default=None)
    _cached: Optional[dict] = field(repr=False, default=None)

    @property
    def before_roundtrip(self) -> dict:
        if self._cached is None:
            self._cached = self._roundtrip()
        return self._cached


def _to(p: dict, device) -> dict:
    return {k: v.float().to(device).contiguous() for k, v in G.outdict(p).items()}


class DiffusionOnSuperflexSampler(FC.FlexDiffusionSampler):
    """eval.py Sampler and Python API; loads the models once.

    ckpt_path: flex-diffusion run checkpoint (``last.pt`` or its run directory; EMA weights).
    cfg_path:  config with an optional ``diffusion_on_superflex`` section (default: configs/chair.yaml here). A flex
               config works too; its ``complete`` section is ignored for the keys listed in DEFAULTS.
    opts:      DEFAULTS keys (eval.py / viewer: --sampler_args); they override the config section.
    """

    def __init__(self, ckpt_path, cfg_path=None, device: Optional[str] = None, **opts):
        cfg_path = config_path(cfg_path)
        section = dict(load_cfg(cfg_path).get(CFG_SECTION, {}) or {})
        settings = {**DEFAULTS, **section, **opts}
        unknown = set(settings) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown {NAME} options {sorted(unknown)}; known: {sorted(DEFAULTS)}")
        # every flex key is passed explicitly, so a flex `complete:` config section cannot change them
        super().__init__(str(ckpt_path), cfg_path, device, **{k: settings[k] for k in FC.DEFAULTS})
        self.settings = _check(settings, self.diff.T)

    def _flex_opts(self, settings: dict) -> dict:
        o = {k: settings[k] for k in FC.DEFAULTS}
        if not settings["anchor"]:
            o["cover_min"] = _NO_ANCHOR_COVER
        return o

    @torch.no_grad()
    def complete(self, x_in: torch.Tensor, K: int, seed: Optional[int] = None, **overrides) -> Completion:
        """K completions of one input cloud x_in (N,3). ``seed``: see the module docstring (None: one draw from
        torch's global RNG, as eval.py does after seeding it); a given seed leaves the global RNG untouched.
        ``overrides``: per-call settings, any of PER_CALL. (The config key 'seed', an offset added to the noise seed,
        is set at load time; here ``seed`` is the argument above.)"""
        bad = set(overrides) - set(PER_CALL)
        if bad:
            raise ValueError(f"cannot override {sorted(bad)} per call (per-call keys: {list(PER_CALL)})")
        settings = _check({**self.settings, **overrides}, self.diff.T)
        return self._run(x_in, K, seed, settings)

    def _run(self, x_in, K, seed, settings) -> Completion:
        x_in = torch.as_tensor(x_in).float()
        if x_in.dim() != 2 or x_in.shape[1] != 3:
            raise ValueError(f"x_in must be (N, 3), not {tuple(x_in.shape)}")
        state = None
        if seed is not None:
            state = torch.get_rng_state()
            torch.default_generator.manual_seed(int(seed))
        # the same seed formula as FlexDiffusionSampler.sample_superquadrics
        noise_seed = int(torch.randint(0, 2 ** 62, (1,))) + int(settings["seed"])
        if state is not None:
            torch.set_rng_state(state)
        diff = self.diff if settings["noise"] else _NoiseFree(self.diff)
        out, info = FC.complete(x_in, int(K), self.net, diff, self.codec, self.init, self._flex_opts(settings),
                                self.med, seed=noise_seed)
        self.last_info = info
        dev, p0, (c, s), codec = x_in.device, info["init"], info["frame"], self.codec

        def roundtrip():
            tok = codec.encode(FC.to_frame(p0, c, s)).float()            # as in flex complete()
            p = codec.decode(tok.double().cpu())
            return _to(FC.from_frame(p, c.cpu(), s.cpu()), dev)

        grid = [t for t in space_timesteps(self.diff.T, int(settings["steps"])) if t <= int(settings["t_star"])] or [0]
        return Completion(before=_to(p0, dev), completions=_to(out, dev), anchored=info["support"].cpu(),
                          seed=None if seed is None else int(seed), noise_seed=noise_seed, t_start=int(grid[-1]),
                          n_steps=len(grid), settings=dict(settings), _roundtrip=roundtrip)

    @torch.no_grad()
    def sample_superquadrics(self, x_in: torch.Tensor, K: int) -> dict:
        """eval.py interface: K completions as one outdict, noise from torch's global RNG."""
        return self._run(x_in, K, None, _check(self.settings, self.diff.T)).completions


def load(ckpt=None, config=None, device: Optional[str] = None, **settings) -> DiffusionOnSuperflexSampler:
    """Load all models once. ckpt=None: <runs_dir>/<run_name>/last.pt of the config, i.e.
    $FLEX_ROOT/runs/chair_main/last.pt (default FLEX_ROOT: MyDrive/mvp-cache/flex-diffusion on Colab)."""
    config = config_path(config)
    if ckpt is None:
        cfg = load_cfg(config)
        ckpt = Path(cfg.paths.runs_dir) / str(cfg.train.run_name) / "last.pt"
    return DiffusionOnSuperflexSampler(ckpt, config, device, **settings)


# ============================================================================ team scripts, in-process
def register(name: str = NAME):
    """Add the sampler to model-evaluation-standard's registry at runtime (samplers.py is not edited)."""
    mods = eval_modules()
    mods["samplers"].string_to_sampler[name] = DiffusionOnSuperflexSampler
    mods["eval"].string_to_sampler[name] = DiffusionOnSuperflexSampler    # same dict object; kept explicit
    return mods["samplers"].string_to_sampler


def _run_main(module, argv0: str, argv, name: str):
    register(name)
    argv = [str(a) for a in argv]
    if "--config" not in argv:
        argv += ["--config", str(DEFAULT_CONFIG)]
    old = sys.argv
    sys.argv = [argv0, "--model", name, *argv]
    try:
        module.main()
    finally:
        sys.argv = old


def _add_viewer_occupancy(viewer):
    """render_3d_gallery.main() calls occupancy_per_completion, which the file currently lacks. Supply it at runtime
    (only while it is missing), with eval.py's definition: inside any active primitive."""
    if hasattr(viewer, "occupancy_per_completion"):
        return

    def occupancy_per_completion(out_k: dict, pts: torch.Tensor) -> torch.Tensor:
        K = out_k["scale"].shape[0]
        active = out_k["exist"].reshape(K, -1) > 0.5
        sdf = viewer.sdf_batch(pts.unsqueeze(0).expand(K, -1, -1), out_k)          # (K, P, N)
        return ((sdf < 0) & active.unsqueeze(-1)).any(dim=1)

    viewer.occupancy_per_completion = occupancy_per_completion


def run_eval(argv, name: str = NAME):
    """model-evaluation-standard/eval.py in-process, e.g.
    run_eval(["--ckpt", CKPT, "--partial_cache", CACHE, "--K", 10, "--out", "results.json"]).
    --model is filled in; --config defaults to this folder's configs/chair.yaml."""
    _run_main(eval_modules()["eval"], "eval.py", argv, name)


def run_gallery(argv, name: str = NAME):
    """model-evaluation-standard/render_3d_gallery.py in-process, e.g.
    run_gallery(["--ckpt", CKPT, "--partial_cache", CACHE, "--K", 10, "--lim", "auto", "--out_prefix", PREFIX]).
    --model is filled in; --config defaults to this folder's configs/chair.yaml, --name to "DoSF"."""
    viewer = eval_modules()["render_3d_gallery"]
    _add_viewer_occupancy(viewer)
    argv = list(argv)
    if "--name" not in argv:
        argv += ["--name", "DoSF"]                       # the full name makes the column titles collide
    _run_main(viewer, "render_3d_gallery.py", argv, name)
