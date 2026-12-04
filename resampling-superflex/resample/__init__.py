"""Resampling-based probabilistic completion for SuperFlex (training-free)."""
import os
import sys

# The superflex package and the evaluation scripts live in the multi-head repo; reuse them.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MH = os.path.join(ROOT, 'multi-head-superflex')
for p in (MH, os.path.join(MH, 'scripts')):
    if p not in sys.path:
        sys.path.insert(0, p)

import glob  # noqa: E402

from . import _rocm_backend  # noqa: E402

if os.environ.get('RESAMPLE_CPU') != '1':
    _rocm_backend.install(MH)
if not glob.glob(os.path.join(MH, 'superflex', 'fast_sampler', '_sampler*.*[ds]')):  # team copy not compiled
    _rocm_backend.install_fast_sampler()

from .perturb import PerturbConfig, PRESETS, make_variants, perturb_cloud  # noqa: E402
from .perturb_ensemble import PerturbEnsemble  # noqa: E402
from .gpis import GPIS, ExistGpis, GpisConfig  # noqa: E402
from .gpis_ensemble import GpisEnsemble, GpisEnsembleConfig  # noqa: E402
