"""The files the notebooks read, in one place, checked before they are used.

    IN = inputs.Inputs('/content/drive/MyDrive/mvp-cache')
    IN.require('train_cache', 'sf_ckpt')       # one error that lists everything missing and who makes it
    VAL = IN.monitor_cache()                   # partial val cache for the training checks; built if missing
    train.run('configs/chair.yaml', **IN.overrides())

Nothing that already exists under mvp-cache/cache/ is overwritten: that folder is shared by the team.
The scoring cache of 02_sample_eval (val_chair_occluded.pt) is built and fingerprint-checked in that notebook.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import EVAL_ROOT, REPO_ROOT, SF_ROOT, load_config

CHAIR = "03001627"


class Inputs:
    def __init__(self, drive, run="chair_20ep_bs16_resampler_b32", local="/content/cache"):
        self.drive, self.local = Path(drive), Path(local)
        if not self.drive.is_dir():
            raise FileNotFoundError(f"{self.drive} not found. If mvp-cache was shared with you, add it to My Drive "
                                    "(Organise -> Add shortcut), or set DRIVE in the setup cell to where it is.")
        self.shapenet = self.drive / "shapenet" / "ShapeNet"              # note the nested ShapeNet/ level
        self.pgt_dir = REPO_ROOT / "superflex_pseudo_gt" / "results"
        self.pccd = self.drive / "pccd"
        self.codec = self.pccd / "codec_train_chair.pt"                    # fitted on train_cache
        self.train_cache = self.drive / "cache" / "train_chair.pt"        # the team's training cache
        self.run_dir = self.pccd / "runs" / run
        self.run_config = self.run_dir / "config.yaml"
        self.sf_ckpt = SF_ROOT / "checkpoints" / "robust" / "ckpt.pt"
        self.sf_config = SF_ROOT / "checkpoints" / "robust" / "config.yaml"
        self._monitor = None

    # ---------------------------------------------------------------- checks
    def require(self, *names):
        """Raise one FileNotFoundError that lists every missing input and where it comes from."""
        repo = "is in the repo: pull branch main again"
        nb00 = "is written by notebooks/00_data.ipynb (or by the first train.run): run it first"
        src = {
            "shapenet": (self.shapenet / CHAIR, "copy the ONet ShapeNet chairs to mvp-cache/shapenet/ShapeNet/"),
            "pgt_train": (self.pgt_dir / "train.npz", repo),
            "pgt_val": (self.pgt_dir / "val.npz", repo),
            "sf_ckpt": (self.sf_ckpt, repo),
            "sf_config": (self.sf_config, repo),
            "codec": (self.codec, nb00),
            "train_cache": (self.train_cache, "is written by scripts-Colab/build_cache.ipynb (shared by every approach)"),
            "run_config": (self.run_config, "is written by notebooks/01_train.ipynb (full run)"),
        }
        missing = [f"  {n}: {src[n][0]}\n      {src[n][1]}" for n in names if not src[n][0].exists()]
        if missing:
            raise FileNotFoundError("missing inputs:\n" + "\n".join(missing))
        print("inputs ok:", ", ".join(names))

    def check_shapenet(self, split="train", probe=20):
        """Check the per-object files of a split on a sample of ids (listing all of them on Drive is slow)."""
        self.require("shapenet", f"pgt_{split}")
        if split == "val":
            lst = self.shapenet / CHAIR / "val.lst"
            if not lst.exists():
                raise FileNotFoundError(f"{lst} is missing: the ONet split file is needed to build a val cache")
            ids = lst.read_text().split()
        else:
            from . import tokens as T
            pgt = T.load_pseudo_gt(self.pgt_dir / "train.npz", self.pgt_dir / "train_metrics.csv", CHAIR, 0.8)
            ids = [str(n) for n in pgt["names"]]
        if not ids:
            raise ValueError(f"no chair ids in the {split} split")
        pick = [ids[i] for i in np.linspace(0, len(ids) - 1, min(probe, len(ids))).astype(int)]
        files = ("pointcloud.npz", "points.npz")
        bad = [f"{m}/{f}" for m in pick for f in files if not (self.shapenet / CHAIR / m / f).exists()]
        if len(bad) == len(pick) * len(files):
            raise FileNotFoundError(f"none of {len(pick)} sampled {split} chairs has {files} under "
                                    f"{self.shapenet / CHAIR}: is this the ONet ShapeNet copy?")
        if bad:
            print(f"WARNING: {len(bad)} of {len(pick) * len(files)} sampled {split} files are missing, e.g. {bad[:3]}")
        else:
            print(f"ShapeNet {split}: {len(ids)} chairs listed, {len(pick)} sampled, all files present")

    def checkpoint(self) -> str:
        """The final EMA snapshot of the run (ema_<train.steps>.pt)."""
        self.require("run_config")
        steps = int(load_config(self.run_config).train.steps)
        ck = self.run_dir / f"ema_{steps}.pt"
        if not ck.exists():
            have = sorted(p.name for p in self.run_dir.glob("*.pt"))
            raise FileNotFoundError(f"{ck} is missing, so training has not reached step {steps}. Re-run the full-run "
                                    f"cell of 01_train.ipynb (it resumes). Checkpoints present: {have}")
        return str(ck)

    # ---------------------------------------------------------------- monitor cache
    def monitor_cache(self) -> str:
        """val_chair_partial.pt, used by the frame check, the validation loss and diagnose_cond (not for scores).

        Taken from mvp-cache/cache/ (Build_Cache.ipynb) or mvp-cache/cache/standard/; if neither exists it is
        built with model-evaluation-standard/build_cache.py and saved to cache/standard/."""
        if self._monitor:
            return self._monitor
        name = "val_chair_partial.pt"
        standard = self.drive / "cache" / "standard" / name
        for path in (self.drive / "cache" / name, standard):
            if path.exists():
                print(f"monitor cache: {path}")
                self._monitor = str(path)
                return self._monitor
        self.check_shapenet("val")
        print(f"building {name} (once; saved to {standard.parent}) ...", flush=True)
        out_dir = self.local / "standard"
        self._run([sys.executable, str(EVAL_ROOT / "build_cache.py"), "--shapenet", str(self.shapenet),
                   "--condition", "partial", "--out-dir", str(out_dir)])
        standard.parent.mkdir(parents=True, exist_ok=True)
        for f in (out_dir / name, (out_dir / name).with_suffix(".json")):
            shutil.copy(f, standard.parent / f.name)
        self._monitor = str(standard)
        return self._monitor

    @staticmethod
    def _run(cmd):
        # relay line by line: a child's own stdout does not reach the notebook
        with subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as p:
            for line in p.stdout:
                print(line, end="", flush=True)
        if p.returncode:
            raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}")

    # ---------------------------------------------------------------- training
    def overrides(self) -> dict:
        """Keyword overrides for train.run, so the configs read from the same places as the notebook."""
        return {"paths__drive": str(self.drive), "data__train_cache": str(self.train_cache),
                "data__val_cache": self.monitor_cache()}
