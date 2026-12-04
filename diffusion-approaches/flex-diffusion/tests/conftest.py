import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
REPO = PROJECT.parent.parent        # diffusion-approaches/flex-diffusion -> repo root
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))
os.environ.setdefault("SUPERFLEX_PVCNN", "torch")
torch.set_num_threads(1)

import warnings  # noqa: E402

warnings.filterwarnings("ignore", message="The given NumPy array is not writable")

PG = REPO / "superflex_pseudo_gt" / "results"


def prim(a, e, tap, k, al, t=(0, 0, 0), R=None):
    """One primitive as a (1,1,...) float64 param dict."""
    T = lambda x: torch.tensor(np.asarray(x, dtype=np.float64))[None, None]
    return {"scale": T(a), "shape": T(e), "tapering": T(tap), "bending_k": T(k), "bending_a": T(al),
            "rotate": (torch.eye(3, dtype=torch.float64) if R is None else torch.as_tensor(R))[None, None],
            "trans": T(t), "exist": torch.ones(1, 1, 1, dtype=torch.float64)}


_CACHE = {}


def load_fits_cached(split="val", iou_min=None):
    from flex_diffusion import data
    key = (split, iou_min)
    if key not in _CACHE:
        _CACHE[key] = data.load_fits(PG / f"{split}.npz", PG / f"{split}_metrics.csv", iou_min=iou_min)
    return _CACHE[key]


def load_val_params(n=16, start=0):
    from flex_diffusion import data
    from flex_diffusion import geometry as G
    return data.params_torch(G.index(load_fits_cached("val"), slice(start, start + n)))


@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    monkeypatch.setenv("FLEX_ROOT", str(tmp_path))
    return tmp_path
