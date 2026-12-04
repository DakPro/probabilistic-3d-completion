"""diffusion-on-superflex: the flex-diffusion unconditional prior applied (SDEdit: noise, then denoise) to the
primitives that the robust SuperFlex predicts for a partial chair scan. No training of its own.

A thin wrapper: model loading, the SuperFlex init, frames, tokens, the reverse diffusion and the noise seeding are all
flex_diffusion's (../../flex-diffusion), imported, not copied. The one change in behaviour: anchoring is OFF unless
``anchor=True``.

    from diffusion_on_superflex import load
    model = load(CKPT)                                   # once
    res = model.complete(x_in, K=10, seed=0)             # res.before, res.before_roundtrip, res.completions
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent                    # .../diffusion-on-superflex/diffusion_on_superflex
PROJECT_DIR = PKG_DIR.parent                                 # .../diffusion-approaches/diffusion-on-superflex
FLEX_DIR = PROJECT_DIR.parent / "flex-diffusion"
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "chair.yaml"
NAME = "diffusion-on-superflex"

if str(FLEX_DIR) not in sys.path:
    sys.path.append(str(FLEX_DIR))

_API = {"complete": ("DEFAULTS", "Completion", "DiffusionOnSuperflexSampler", "load", "register", "run_eval",
                     "run_gallery"),
        "data": ("load_cache", "get_object"),
        "viz": ("medoid_index", "overlay_figure", "run_overlay", "draw_input_panel", "draw_overlay_panel",
                "draw_mesh_panel", "draw_surface_panel", "overlay_quads", "axis_limit", "row_limit")}
_HOME = {n: m for m, names in _API.items() for n in names}
__all__ = ["NAME", "DEFAULT_CONFIG", *_HOME]


def __getattr__(name):                                       # lazy: importing the package does not import torch
    if name in _HOME:
        return getattr(importlib.import_module(f"{__name__}.{_HOME[name]}"), name)
    if name in _API:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(name)
