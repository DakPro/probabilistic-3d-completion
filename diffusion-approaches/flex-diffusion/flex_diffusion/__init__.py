"""flex-diffusion: DoSs (Liu et al., ICML 2026) -- unconditional DDPM over a volume-sorted tensor of superquadric
tokens, denoised by a 1D conv U-Net -- on FLEXIBLE (SuperFlex: tapered + bent) superquadrics. See ../PLAN.md.

Module layout mirrors ../std-diffusion/std_diffusion one-to-one. ``unet1d``, ``diffusion``, ``train`` and ``metrics``
are generic (the token dimension comes from the codec / config).
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

os.environ.setdefault("SUPERFLEX_PVCNN", "torch")  # pure-PyTorch PVCNN (the CUDA JIT build fails on Colab)

PKG_DIR = Path(__file__).resolve().parent          # .../diffusion-approaches/flex-diffusion/flex_diffusion
PROJECT_DIR = PKG_DIR.parent                        # .../diffusion-approaches/flex-diffusion
REPO_ROOT = PROJECT_DIR.parent.parent               # .../Probabilistic3DCompletion
CHAIR = "03001627"

__all__ = ["geometry", "tokens", "data", "unet1d", "diffusion", "train", "sample", "metrics", "evaluate", "viz",
           "complete"]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(name)


def repo_path(p) -> Path:
    """Absolute paths stay; relative paths are taken from the repo root (then from flex-diffusion/)."""
    p = Path(str(p))
    if p.is_absolute():
        return p
    if (REPO_ROOT / p).exists() or not (PROJECT_DIR / p).exists():
        return REPO_ROOT / p
    return PROJECT_DIR / p


def import_superflex(repo: str | None = None, need_model: bool = False) -> dict:
    """Import ``superflex`` from ``latent-variable-superflex`` (same purge-and-insert logic as
    model-evaluation-standard/samplers.load_class_from_repo, but only purges if another copy is loaded).
    Returns module handles {'utils', 'sampler'[, 'superflex']}."""
    os.environ.setdefault("SUPERFLEX_PVCNN", "torch")
    rdir = str(repo_path(repo or os.environ.get("SUPERFLEX_REPO") or "latent-variable-superflex").resolve())
    mod = sys.modules.get("superflex")
    cur = getattr(mod, "__file__", None) or (list(getattr(mod, "__path__", [])) or [None])[0]
    if mod is None or cur is None or not str(Path(cur).resolve()).startswith(rdir):
        if rdir in sys.path:
            sys.path.remove(rdir)
        sys.path.insert(0, rdir)
        for name in list(sys.modules):
            if name == "superflex" or name.startswith("superflex."):
                del sys.modules[name]
    out = {"utils": importlib.import_module("superflex.loss.utils"),
           "sampler": importlib.import_module("superflex.loss.sampler")}
    if need_model:
        out["superflex"] = importlib.import_module("superflex.superflex")
    return out


def eval_modules():
    """model-evaluation-standard modules (samplers, eval, render_3d_gallery), imported without editing them."""
    import_superflex()
    d = str((REPO_ROOT / "model-evaluation-standard").resolve())
    if d not in sys.path:
        sys.path.insert(0, d)
    return {n: importlib.import_module(n) for n in ("samplers", "eval", "render_3d_gallery")}


def load_cfg(cfg_path=None, overrides=None, **kw):
    """OmegaConf config. ``overrides``: dotlist ["train.epochs=10"]; kwargs use "__" for nesting
    (train__epochs=10). Relative ``cfg_path`` is resolved against flex-diffusion/."""
    from omegaconf import OmegaConf
    if cfg_path is None:
        cfg_path = PROJECT_DIR / "configs" / "chair.yaml"
    if not isinstance(cfg_path, (str, Path)):
        cfg = OmegaConf.create(OmegaConf.to_container(cfg_path, resolve=False))
    else:
        p = Path(cfg_path)
        if not p.is_absolute() and not p.exists():
            p = PROJECT_DIR / p
        cfg = OmegaConf.load(str(p))
        base = cfg.get("base", None)
        if base:  # configs can inherit: base: chair.yaml
            bp = Path(str(base))
            bp = bp if bp.is_absolute() else p.parent / bp
            cfg = OmegaConf.merge(load_cfg(bp), cfg)
            cfg.base = None
    dl = list(overrides or []) + [f"{k.replace('__', '.')}={_fmt(v)}" for k, v in kw.items()]
    if dl:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(dl))
    return cfg


def _fmt(v):
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(_fmt(x) for x in v) + "]"
    if v is None:
        return "null"
    return str(v)
