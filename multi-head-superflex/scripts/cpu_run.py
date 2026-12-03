"""Run any SuperFlex script on a CPU-only machine (e.g. a Colab CPU runtime when no GPU
is free): installs tests/cpu_shim (pure-torch PVCNN, .cuda() -> no-op) and then runs
the target script with the remaining arguments.

  python scripts/cpu_run.py scripts/uncertainty_eval.py --ckpt ... --k 3 --val ...
"""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'train'))

import cpu_shim  # noqa: E402

if __name__ == '__main__':
    assert len(sys.argv) >= 2, __doc__
    cpu_shim.install()
    target = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(target, run_name='__main__')
