import os
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERFLEX_PVCNN", "torch")
os.environ.setdefault("MPLBACKEND", "Agg")

import diffusion_on_superflex  # noqa: E402,F401  (puts flex-diffusion on sys.path)


@pytest.fixture(scope="session")
def work(tmp_path_factory):
    """Temp FLEX_ROOT (flex writes data/frame_stats.json there), checkpoint and fake cache. DOSF_TEST_CKPT=<last.pt>
    uses a real flex checkpoint instead of the tiny random one."""
    import synth
    root = tmp_path_factory.mktemp("dosf")
    old = os.environ.get("FLEX_ROOT")
    os.environ["FLEX_ROOT"] = str(root / "flexroot")
    ckpt = os.environ.get("DOSF_TEST_CKPT") or synth.write_tiny_checkpoint(root / "tiny.pt")
    yield {"root": root, "ckpt": ckpt, "cache": synth.write_cache(root / "val_chair_synthetic.pt", 2)}
    os.environ.pop("FLEX_ROOT") if old is None else os.environ.update(FLEX_ROOT=old)


@pytest.fixture(scope="session")
def model(work):
    from diffusion_on_superflex import load
    return load(work["ckpt"], device="cpu")


@pytest.fixture(scope="session")
def x_in(work):
    from diffusion_on_superflex import get_object, load_cache
    return get_object(load_cache(work["cache"]), 0)["x_in"]


@pytest.fixture(autouse=True)
def _threads():
    torch.set_num_threads(min(4, os.cpu_count() or 1))
