import os
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("SUPERFLEX_PVCNN", "torch")
torch.set_num_threads(1)

SYN = PROJECT / "data" / "synthetic"


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory):
    """SYNTHETIC CPU data (SuperDec fits of points sampled from the SuperFlex pseudo-GT). Uses the prebuilt
    std-diffusion/data/synthetic if present, else builds a tiny set (~30 s)."""
    if (SYN / "std_train.npz").exists() and (SYN / "std_val.npz").exists():
        return SYN
    from std_diffusion.fit_superdec import build_synthetic
    out = tmp_path_factory.mktemp("synthetic")
    build_synthetic(out, n_train=24, n_val=8)
    return out


@pytest.fixture(scope="session")
def train_params(synthetic_dir):
    from std_diffusion import data as D
    f = D.load_fits(synthetic_dir / "std_train.npz", synthetic_dir / "std_train_metrics.csv")
    return D.fits_to_params(f)
