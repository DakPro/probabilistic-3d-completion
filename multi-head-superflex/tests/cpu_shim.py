"""Make the SuperFlex/MHP code paths runnable on CPU for tests.

  * selects the pure-PyTorch PVCNN ops (SUPERFLEX_PVCNN=torch);
  * makes `Tensor.cuda` / `Module.cuda` no-ops and maps `.to('cuda')` to CPU,
    so the hard-coded `.cuda()` calls in the loss/trainer stay on CPU.

Only for tests. Must be called before anything imports `superflex.functional`.
"""
import os
import sys

import torch

_installed = False


def install():
    global _installed
    if _installed:
        return
    if 'superflex.functional' in sys.modules and os.environ.get('SUPERFLEX_PVCNN') != 'torch':
        raise RuntimeError("cpu_shim.install() must run before superflex.functional is imported")
    os.environ['SUPERFLEX_PVCNN'] = 'torch'

    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self

    def _cpuify(x):
        if isinstance(x, str) and x.startswith('cuda'):
            return 'cpu'
        if isinstance(x, torch.device) and x.type == 'cuda':
            return torch.device('cpu')
        return x

    _orig_to = torch.Tensor.to

    def _to(self, *args, **kwargs):
        args = tuple(_cpuify(a) for a in args)
        if 'device' in kwargs:
            kwargs['device'] = _cpuify(kwargs['device'])
        return _orig_to(self, *args, **kwargs)

    torch.Tensor.to = _to
    _installed = True
