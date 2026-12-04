"""std-diffusion: a straight copy of DoSs ("Rethinking 3D Shape Generation: Diffusion over Superquadrics",
Liu et al., ICML 2026) on standard (rigid) superquadric fits of ShapeNet chairs. See ../PLAN.md and ../README.md.

This module only sets up the environment and the `superflex` import; the submodules are imported lazily.
"""
import importlib
import os
import sys
from pathlib import Path

os.environ.setdefault("SUPERFLEX_PVCNN", "torch")  # pure-PyTorch PVCNN (no CUDA extension build)

PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parent                        # .../diffusion-approaches/std-diffusion
REPO_ROOT = Path(os.environ.get("MVP_REPO", PROJECT_DIR.parents[1])).resolve()
SUPERFLEX_REPO = REPO_ROOT / "latent-variable-superflex"
EVAL_DIR = REPO_ROOT / "model-evaluation-standard"
CHAIR = "03001627"

__all__ = ["geometry", "tokens", "data", "fit_superdec", "unet1d", "diffusion", "train", "sample", "metrics",
           "evaluate", "viz", "complete"]


def repo_path(p) -> Path:
    """Absolute path; relative paths are taken relative to the repo root. A leading "std-diffusion/" (configs, saved
    checkpoint configs) means this project, which sits under diffusion-approaches/."""
    p = Path(p)
    if p.parts[:1] == ("std-diffusion",):
        p = Path("diffusion-approaches") / p
    return p if p.is_absolute() else REPO_ROOT / p


def import_superflex(repo=None):
    """Make `import superflex...` resolve to `latent-variable-superflex` (same purge-and-insert logic as
    model-evaluation-standard/samplers.load_class_from_repo). Idempotent. Returns the repo path."""
    os.environ.setdefault("SUPERFLEX_PVCNN", "torch")
    rdir = str(Path(repo or SUPERFLEX_REPO).resolve())
    mod = sys.modules.get("superflex")
    cur = getattr(mod, "__file__", None) or (list(getattr(mod, "__path__", [])) or [None])[0]
    if mod is None or cur is None or not str(Path(cur).resolve()).startswith(rdir):
        if rdir in sys.path:
            sys.path.remove(rdir)
        sys.path.insert(0, rdir)
        for name in list(sys.modules):
            if name == "superflex" or name.startswith("superflex."):
                del sys.modules[name]
    return rdir


def patch_superflex_cpu():
    """superflex.models.decoder builds its positional encodings with a hard-coded default device='cuda'. On a
    CPU-only machine, switch that default to 'cpu' at runtime (no file in latent-variable-superflex is edited)."""
    import torch
    import_superflex()
    if torch.cuda.is_available():
        return
    dec = importlib.import_module("superflex.models.decoder")
    for name in ("SinusoidalPositionalEncoding", "LearnablePositionalEncoding", "NoPositionalEncoding"):
        cls = getattr(dec, name, None)
        if cls is not None and cls.__init__.__defaults__ == ("cuda",):
            cls.__init__.__defaults__ = ("cpu",)


def __getattr__(name):
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(name)
