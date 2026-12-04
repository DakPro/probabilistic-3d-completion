"""Point-cloud-conditioned diffusion over SuperFlex superquadric assemblies (chairs).

See ../README.md. Modules: tokens (codec, geometry), data (team caches, codec fitting, checks),
model (PVCNN point encoder, SuperFlex slot reader, conditioner, 1D U-Net denoiser), diffusion (schedule, v-loss, DDIM + CFG, EMA),
train (training loop), sample (Completer, eval adapter, diagnostics).
"""
import os
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PKG_DIR.parent                      # pointcloud-conditioned-diffusion/
REPO_ROOT = PROJECT_DIR.parents[1]                # Probabilistic3DCompletion/ (above diffusion-approaches/)
SF_ROOT = Path(os.environ.get("PCCD_SF_ROOT", REPO_ROOT / "latent-variable-superflex"))
EVAL_ROOT = Path(os.environ.get("PCCD_EVAL_ROOT", REPO_ROOT / "model-evaluation-standard"))


def use_superflex(backend: str = "torch") -> Path:
    """Put latent-variable-superflex on sys.path and select the PVCNN backend (pure torch by default).

    If `superflex.functional` was already imported with the CUDA backend (e.g. by another module), its ops are
    swapped for the pure-torch ones so the JIT build is never needed.
    """
    os.environ.setdefault("SUPERFLEX_PVCNN", backend)
    p = str(SF_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)
    mod = sys.modules.get("superflex.functional")
    if mod is not None and backend == "torch" and getattr(mod, "BACKEND", "torch") != "torch":
        from superflex.functional import torch_ops
        mod.avg_voxelize, mod.trilinear_devoxelize = torch_ops.avg_voxelize, torch_ops.trilinear_devoxelize
        mod.BACKEND = "torch"
    return SF_ROOT


def resolve(path, root: Path = PROJECT_DIR):
    """Absolute paths stay; relative ones are taken relative to `root` (default: the project folder)."""
    if path is None:
        return None
    p = Path(str(path)).expanduser()
    return p if p.is_absolute() else (root / p)


def load_config(path, overrides=None, **kw):
    """Load a YAML config (OmegaConf). A top-level `base: other.yaml` is merged underneath (relative to the file).

    Overrides: a list of dotlist strings (["train.steps=100"]) and/or keyword args where `__` separates levels
    (train__steps=100). Returns a DictConfig.
    """
    from omegaconf import OmegaConf
    path = resolve(path)
    cfg = OmegaConf.load(path)
    base = cfg.pop("base", None)
    if base is not None:
        cfg = OmegaConf.merge(load_config(path.parent / base), cfg)
    dot = list(overrides or [])
    for k, v in kw.items():
        if isinstance(v, (list, tuple, dict)):
            OmegaConf.update(cfg, k.replace("__", "."), v, force_add=True)
        else:
            dot.append(f"{k.replace('__', '.')}={'null' if v is None else v}")
    if dot:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(dot))
    return cfg


def get_device(device=None) -> str:
    if device is not None:
        return str(device)
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


__all__ = ["PKG_DIR", "PROJECT_DIR", "REPO_ROOT", "SF_ROOT", "EVAL_ROOT", "use_superflex", "resolve",
           "load_config", "get_device"]
