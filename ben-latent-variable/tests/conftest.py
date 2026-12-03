import importlib.util
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from lvsf import MHP_ROOT  # noqa: E402

sys.path.insert(0, os.path.join(MHP_ROOT, 'tests'))
import cpu_shim  # noqa: E402

cpu_shim.install()  # CPU tensors everywhere; PVCNN ops in pure PyTorch

# The MHP test helpers (pseudo-GT batches, fake ShapeNet) under a distinct module name.
_spec = importlib.util.spec_from_file_location('mhp_conftest', os.path.join(MHP_ROOT, 'tests', 'conftest.py'))
mhp_conftest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mhp_conftest)


@pytest.fixture
def cfg():
    from train_latent import load_config
    c = load_config(os.path.join(HERE, 'configs', 'latent.yaml'), ['checkpoints.resume_from=null'])
    return c
