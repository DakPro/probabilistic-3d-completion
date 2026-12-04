"""One-shot std-diffusion vs flex-diffusion pipeline: data -> training -> comparison, on ONE runtime.

Every step first checks whether its output already exists and only does the work that is missing, so the script is
safe to re-run (for example after a Colab disconnect: training resumes from each run's last.pt).

  0. env      pip deps, Cython fast_sampler (latent-variable-superflex, multi-head-superflex), SuperFlex checkpoints
  1. data     a. ShapeNet chairs (ONet dataset_small_v1.1: train/val.lst, pointcloud.npz, points.npz)
                 -> downloaded with HTTP range requests, chair files only (no 70 GB zip on disk)
              b. SuperFlex pseudo-GT (committed in superflex_pseudo_gt/results; checked only)
              c. val cache val_chair_partial.pt with GT 'surface' points      (= Build_Cache.ipynb, val part,
                 plus --surface; val_chair_clean.pt only for an existing partial cache without them)
              d. std-diffusion SuperDec fits std_{train,val}.npz + metrics    (= std-diffusion/notebooks/00)
              e. std-diffusion tokens + report.json                           (= std-diffusion/notebooks/01)
              f. flex-diffusion tokens, codec, mesh volumes, report.json      (= flex-diffusion/notebooks/01)
  2. train    std-diffusion and flex-diffusion runs/<run>/last.pt; trained = checkpoint epoch >= train.epochs
              (= the two 02_train notebooks; resumes automatically)
  3. compare  compare_std_flex.run with the arguments of compare.ipynb    (= diffusion-comparison/compare.ipynb)

Layout under --root (the same as the Drive layout the notebooks use, so existing Drive data is reused):
  shapenet/ShapeNet/03001627/<id>/{pointcloud,points}.npz, {train,val}.lst
  cache/val_chair_partial.pt (+ val_chair_clean.pt only if the former lacks 'surface')
  std-diffusion/data/std_{train,val}.npz, std_{train,val}_metrics.csv, prepared/   std-diffusion/runs/<run>/
  flex-diffusion/data/...                                                         flex-diffusion/runs/<run>/
  diffusion-comparison/results/  (RESULTS.md, results.json, figures/)

Colab (GPU), in a notebook cell (mounts Drive itself when run in-kernel):
    import sys; sys.path.insert(0, '/content/Probabilistic3DCompletion/diffusion-approaches/diffusion-comparison')
    import run_pipeline as P; res = P.main(['--root', '/content/drive/MyDrive/mvp-cache'])
CLI:
    python diffusion-approaches/diffusion-comparison/run_pipeline.py --root <dir>                 # everything
    python diffusion-approaches/diffusion-comparison/run_pipeline.py --root <dir> --check         # status only, changes nothing
    python diffusion-approaches/diffusion-comparison/run_pipeline.py --root <dir> --stages data   # just the data
    python diffusion-approaches/diffusion-comparison/run_pipeline.py --root <dir> -- --K 4 --max_objects 20   # extra compare args
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
APPROACHES = HERE.parent                                              # diffusion-approaches/ (std-, flex-diffusion)
REPO = Path(os.environ.get("MVP_REPO", APPROACHES.parent)).resolve()  # repo root (team code, pseudo-GT, checkpoints)
os.environ.setdefault("SUPERFLEX_PVCNN", "torch")          # pure-PyTorch PVCNN, no CUDA extension build
CHAIR = "03001627"
STAGES = ("env", "data", "train", "compare")
ONET_URL = "https://s3.eu-central-1.amazonaws.com/avg-projects/occupancy_networks/data/dataset_small_v1.1.zip"
PSEUDO_GT = REPO / "superflex_pseudo_gt" / "results"
PSEUDO_GT_FILES = ("train.npz", "train_metrics.csv", "val.npz", "val_metrics.csv")
SF_CKPTS = REPO / "latent-variable-superflex" / "checkpoints"
PIP_DEPS = {"omegaconf": "omegaconf", "hydra": "hydra-core", "trimesh": "trimesh", "plyfile": "plyfile",
            "sympy": "sympy", "Cython": "cython", "sklearn": "scikit-learn", "tqdm": "tqdm", "pandas": "pandas",
            "scipy": "scipy", "matplotlib": "matplotlib"}


def log(msg=""):
    print(msg, flush=True)


def banner(msg):
    log(f"\n{'=' * 100}\n{msg}\n{'=' * 100}")


def in_colab() -> bool:
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def default_root() -> Path:
    if os.environ.get("MVP_CACHE"):
        return Path(os.environ["MVP_CACHE"])
    if Path("/content").is_dir():
        return Path("/content/drive/MyDrive/mvp-cache")
    return HERE / "local" / "mvp-cache"


# ============================================================================ paths
class Paths:
    def __init__(self, a):
        self.root = Path(a.root).expanduser().resolve()
        self.shapenet = Path(a.shapenet_root).expanduser() if a.shapenet_root else self.root / "shapenet" / "ShapeNet"
        self.chairs = self.shapenet / CHAIR
        self.cache = Path(a.cache_dir).expanduser() if a.cache_dir else self.root / "cache"
        self.scratch = Path(a.scratch).expanduser() if a.scratch else (
            Path("/content/scratch") if Path("/content").is_dir() else HERE / "local" / "scratch")
        self.std = self.root / "std-diffusion"
        self.std_data = self.std / "data"
        self.flex = self.root / "flex-diffusion"
        self.out = Path(a.out).expanduser() if a.out else self.root / "diffusion-comparison" / "results"

    @property
    def partial_cache(self):
        return self.cache / "val_chair_partial.pt"

    @property
    def clean_cache(self):
        return self.cache / "val_chair_clean.pt"


def setup_env_vars(P: Paths):
    os.environ["FLEX_ROOT"] = str(P.flex)          # flex-diffusion configs read ${oc.env:FLEX_ROOT}
    os.environ["SHAPENET_ROOT"] = str(P.shapenet)  # and ${oc.env:SHAPENET_ROOT}
    for d in (HERE, APPROACHES / "std-diffusion", APPROACHES / "flex-diffusion", REPO / "latent-variable-superflex",
              REPO / "model-evaluation-standard"):
        p = str(d)
        if p not in sys.path:
            sys.path.insert(0, p)


def std_overrides(a, P: Paths) -> list:
    d = P.std_data
    ov = [f"out_root={P.std / 'runs'}", f"run_name={a.std_run}",
          f"data.train_npz={d / 'std_train.npz'}", f"data.train_csv={d / 'std_train_metrics.csv'}",
          f"data.val_npz={d / 'std_val.npz'}", f"data.val_csv={d / 'std_val_metrics.csv'}",
          f"data.shapenet_root={P.shapenet}", f"data.prepared_dir={d / 'prepared'}",
          f"eval.out_root={P.std / 'eval'}", f"eval.results_md={P.std / 'RESULTS.md'}"]
    if a.epochs:
        ov.append(f"train.epochs={a.epochs}")
    if a.device != "auto":
        ov.append(f"train.device={a.device}")
    return ov + list(a.std_override)


def flex_overrides(a) -> list:
    ov = [f"train.run_name={a.flex_run}"]
    if a.epochs:
        ov.append(f"train.epochs={a.epochs}")
    return ov + list(a.flex_override)


def std_cfg(a, P):
    import std_diffusion.train as ST
    return ST.load_cfg(APPROACHES / "std-diffusion" / "configs" / "chair.yaml", std_overrides(a, P))


def flex_cfg(a):
    from flex_diffusion import load_cfg
    return load_cfg(APPROACHES / "flex-diffusion" / "configs" / "chair.yaml", flex_overrides(a))


def sh(cmd, cwd=None, env=None):
    log(f"$ {' '.join(map(str, cmd))}" + (f"   (in {cwd})" if cwd else ""))
    subprocess.run([str(c) for c in cmd], cwd=cwd, env={**os.environ, **(env or {})}, check=True)


# ============================================================================ 0. environment
def fast_sampler_built(repo_dir: Path) -> bool:
    d = repo_dir / "superflex" / "fast_sampler"
    return any(d.glob("_sampler*.so")) or any(d.glob("_sampler*.pyd"))


def ckpt_ok(name) -> bool:
    c = SF_CKPTS / name
    return (c / "config.yaml").exists() and (c / "ckpt.pt").exists() and (c / "ckpt.pt").stat().st_size > 1_000_000


def status_env() -> dict:
    missing = [pkg for mod, pkg in PIP_DEPS.items() if importlib.util.find_spec(mod) is None]
    return {"pip_missing": missing,
            "torch": importlib.util.find_spec("torch") is not None,
            "fast_sampler_lv": fast_sampler_built(REPO / "latent-variable-superflex"),
            "fast_sampler_mh": fast_sampler_built(REPO / "multi-head-superflex"),
            "ckpt_superdec": ckpt_ok("superdec"), "ckpt_robust": ckpt_ok("robust")}


def do_env(st: dict):
    if not st["torch"]:
        raise SystemExit("PyTorch is not installed. Install the build that matches your CUDA, then re-run.")
    if st["pip_missing"]:
        sh([sys.executable, "-m", "pip", "install", "-q", *st["pip_missing"]])
        importlib.invalidate_caches()
    for key, folder in (("fast_sampler_lv", "latent-variable-superflex"), ("fast_sampler_mh", "multi-head-superflex")):
        if not st[key]:
            sh([sys.executable, "setup_sampler.py", "build_ext", "--inplace"], cwd=REPO / folder)
    if not (st["ckpt_superdec"] and st["ckpt_robust"]):
        if importlib.util.find_spec("gdown") is None:
            sh([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        sh(["bash", "scripts/download_checkpoints.sh"], cwd=REPO / "latent-variable-superflex")
        if not (ckpt_ok("superdec") and ckpt_ok("robust")):
            raise SystemExit(f"SuperFlex checkpoints still missing under {SF_CKPTS}")


# ============================================================================ 1a. ShapeNet chairs
def read_lst(p: Path) -> list:
    return [l.strip() for l in open(p) if l.strip()] if p.exists() else []


def status_shapenet(P: Paths) -> dict:
    lst = {s: read_lst(P.chairs / f"{s}.lst") for s in ("train", "val")}
    missing = [f"{i}/{f}" for s in ("train", "val") for i in lst[s] for f in ("pointcloud.npz", "points.npz")
               if not (P.chairs / i / f).exists()]
    return {"lst": {s: len(v) for s, v in lst.items()}, "missing_files": len(missing),
            "ok": all(lst.values()) and not missing}


class _RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP Range requests (for zipfile's central directory)."""

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        data = _get_range(self.url, self.pos, min(self.pos + len(b), self.size) - 1)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def _get_range(url, start, end, tries=6) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                if r.status != 206:
                    raise IOError(f"server ignored the Range header (HTTP {r.status})")
                return r.read()
        except Exception:  # noqa: BLE001 - network errors of any kind: retry with backoff
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def _remote_size(url) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.headers.get("Accept-Ranges", "").lower() != "bytes":
            raise IOError("no range support")
        return int(r.headers["Content-Length"])


def _member_bytes(url, info) -> bytes:
    """One member of a remote zip: local header + compressed data in one Range request, CRC-checked."""
    guess = 30 + len(info.orig_filename.encode()) + len(info.extra) + 512
    buf = _get_range(url, info.header_offset, info.header_offset + guess + info.compress_size - 1)
    if buf[:4] != b"PK\x03\x04":
        raise IOError(f"bad local header for {info.filename}")
    n, m = struct.unpack("<HH", buf[26:30])
    start = 30 + n + m
    if start + info.compress_size > len(buf):   # local extra field longer than guessed
        buf = _get_range(url, info.header_offset, info.header_offset + start + info.compress_size - 1)
    raw = buf[start:start + info.compress_size]
    if info.compress_type == 0:
        data = raw
    elif info.compress_type == 8:
        data = zlib.decompressobj(-15).decompress(raw)
    else:
        raise IOError(f"unsupported compression {info.compress_type} for {info.filename}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise IOError(f"CRC mismatch for {info.filename}")
    return data


def _chair_rel(name: str):
    """'.../ShapeNet/03001627/<id>/pointcloud.npz' -> '<id>/pointcloud.npz' (None for other categories)."""
    parts = name.split("/")
    if CHAIR not in parts:
        return None
    rel = "/".join(parts[parts.index(CHAIR) + 1:])
    return rel or None


def _write_atomic(dst: Path, data: bytes):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(dst)


def download_shapenet(P: Paths, url=ONET_URL, workers=16):
    """Chairs of the ONet ShapeNet zip: {train,val,test}.lst, then pointcloud.npz + points.npz of the train and val
    ids that are still missing (same files as latent-variable-superflex/scripts/download_shapenet.sh)."""
    import zipfile
    try:
        size = _remote_size(url)
        zf = zipfile.ZipFile(io.BufferedReader(_RangeFile(url, size), buffer_size=1 << 22))
        log(f"[shapenet] remote zip {size / 1e9:.1f} GB, {len(zf.infolist())} entries; fetching chair files only")
        fetch = lambda info: _member_bytes(url, info)  # noqa: E731
        local_zip = None
    except IOError as e:
        log(f"[shapenet] range requests unavailable ({e}); downloading the whole zip to {P.scratch} (very large)")
        P.scratch.mkdir(parents=True, exist_ok=True)
        local_zip = P.scratch / "dataset_small_v1.1.zip"
        if not local_zip.exists():
            sh(["wget", "-c", "-O", str(local_zip) + ".part", url])
            Path(str(local_zip) + ".part").replace(local_zip)
        zf = zipfile.ZipFile(local_zip)
        lock = threading.Lock()

        def fetch(info):
            with lock:
                return zf.read(info)
    chair = {}
    for info in zf.infolist():
        rel = _chair_rel(info.filename)
        if rel and not info.is_dir():
            chair[rel] = info
    for s in ("train", "val", "test"):
        if f"{s}.lst" in chair and not (P.chairs / f"{s}.lst").exists():
            _write_atomic(P.chairs / f"{s}.lst", fetch(chair[f"{s}.lst"]))
    meta = [i for i in zf.infolist() if i.filename.endswith("ShapeNet/metadata.yaml")]
    if meta and not (P.shapenet / "metadata.yaml").exists():
        _write_atomic(P.shapenet / "metadata.yaml", fetch(meta[0]))
    ids = read_lst(P.chairs / "train.lst") + read_lst(P.chairs / "val.lst")
    if not ids:
        raise SystemExit(f"[shapenet] no chair train.lst / val.lst found in {url}")
    todo = [chair[r] for i in ids for f in ("pointcloud.npz", "points.npz")
            if (r := f"{i}/{f}") in chair and not (P.chairs / r).exists()]
    absent = [f"{i}/{f}" for i in ids for f in ("pointcloud.npz", "points.npz") if f"{i}/{f}" not in chair]
    if absent:
        log(f"[shapenet] warning: {len(absent)} listed files are not in the zip, e.g. {absent[:3]}")
    log(f"[shapenet] {len(todo)} files to fetch ({sum(i.compress_size for i in todo) / 1e9:.2f} GB) -> {P.chairs}")
    t0, done = time.time(), 0
    with ThreadPoolExecutor(workers if local_zip is None else 1) as ex:
        futs = {ex.submit(fetch, info): info for info in todo}
        for fu in as_completed(futs):
            _write_atomic(P.chairs / _chair_rel(futs[fu].filename), fu.result())
            done += 1
            if done % 500 == 0 or done == len(todo):
                log(f"[shapenet] {done}/{len(todo)} files ({time.time() - t0:.0f}s)")
    if local_zip is not None:
        log(f"[shapenet] you can delete {local_zip} now")


# ============================================================================ 1b-f. caches, fits, tokens
def status_pseudo_gt() -> dict:
    miss = [f for f in PSEUDO_GT_FILES if not (PSEUDO_GT / f).exists()]
    return {"ok": not miss, "missing": miss}


def has_surface(cache: Path) -> bool:
    """Does the cache store the GT surface in its own frame (what eval.py and render_3d_gallery.py read)?"""
    import torch
    return "surface" in torch.load(cache, map_location="cpu", weights_only=False)["data"]


def status_val_caches(P: Paths) -> dict:
    st = {"partial": P.partial_cache.exists(), "clean": P.clean_cache.exists()}
    st["surface"] = st["partial"] and has_surface(P.partial_cache)
    st["ok"] = st["partial"] and (st["surface"] or st["clean"])
    return st


def build_val_caches(P: Paths, st: dict, workers=None):
    """Build_Cache.ipynb, val part (the train cache is only needed by the SuperFlex-network trainers). The partial cache
    is built with --surface; the clean cache only serves an existing partial cache that lacks it."""
    mh = REPO / "multi-head-superflex"
    sh(["bash", "scripts/link_pseudo_gt.sh"], cwd=mh)
    P.scratch.mkdir(parents=True, exist_ok=True)
    P.cache.mkdir(parents=True, exist_ok=True)
    env = {"PYTHONPATH": os.pathsep.join([str(mh), os.environ.get("PYTHONPATH", "")]), "SUPERFLEX_PVCNN": "torch"}
    todo = [("clean", P.clean_cache, [])] if st["partial"] else [("partial", P.partial_cache, ["--surface"])]
    for variant, dst, extra in todo:
        tmp = P.scratch / dst.name
        cmd = [sys.executable, "-m", "superflex.data.cache", "--split", "val", "--variant", variant,
               "--shapenet-path", str(P.shapenet), "--out", str(tmp), *extra]
        sh(cmd + (["--workers", str(workers)] if workers else []), cwd=mh, env=env)
        shutil.copy2(tmp, dst)         # local disk first, then one copy (faster than writing through a Drive mount)
        log(f"[cache] wrote {dst}")


def status_std_fits(P: Paths) -> dict:
    d = P.std_data
    out = {"ok": True}
    for s in ("train", "val"):
        npz, csv = d / f"std_{s}.npz", d / f"std_{s}_metrics.csv"
        if not (npz.exists() and csv.exists()):
            out[s], out["ok"] = "missing", False
            continue
        import numpy as np
        n = len(np.load(npz, allow_pickle=True)["names"])
        want = len(read_lst(P.chairs / f"{s}.lst"))
        out[s] = f"{n} fits" + (f" ({s}.lst has {want})" if want and n != want else "")
        if want and n != want:
            out["ok"] = False
    return out


def status_std_prepared(P: Paths) -> dict:
    d = P.std_data / "prepared"
    ok = (d / "report.json").exists() and (d / "tokens.pt").exists()
    return {"ok": ok}


FLEX_PREP_FILES = ("train_tokens.pt", "val_tokens.pt", "codec.pt", "report.json", "params_train.pt", "params_val.pt")


def status_flex_prepared(P: Paths) -> dict:
    miss = [f for f in FLEX_PREP_FILES if not (P.flex / "data" / f).exists()]
    return {"ok": not miss, "missing": miss}


def device_of(a):
    import torch
    return ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device


def do_std_fits(a, P: Paths):
    from std_diffusion import fit_superdec as F
    metrics = True if a.fit_metrics == "all" else ("val",)
    info = F.fit_shapenet(P.shapenet, P.std_data, refine_steps=a.refine_steps, metrics=metrics,
                          device=device_of(a), work_dir=str(P.scratch / "std_superdec_work"), log=log)
    log(f"[std fits] {info}")


def do_std_prepare(a, P: Paths):
    from std_diffusion import data
    out = data.prepare(std_cfg(a, P))
    log(f"[std prepare] wrote {out}")


def do_flex_prepare(a, P: Paths):
    from flex_diffusion import data
    out = data.prepare(APPROACHES / "flex-diffusion" / "configs" / "chair.yaml",
                       overrides=flex_overrides(a) + ["volume_check.all_splits=true"])
    log(f"[flex prepare] wrote {out}")


# ============================================================================ 2. training
def ckpt_epoch(p: Path):
    import torch
    if not p.exists():
        return None
    try:
        return int(torch.load(p, map_location="cpu", weights_only=False).get("epoch", 0))
    except Exception as e:  # noqa: BLE001 - a truncated last.pt (disconnect mid-write) counts as untrained
        log(f"[train] could not read {p}: {e}")
        return None


def train_targets(a, P: Paths) -> dict:
    """{model: (checkpoint, epochs done or None, target epochs, explicit ckpt given)}."""
    s_cfg, f_cfg = std_cfg(a, P), flex_cfg(a)
    std_last = Path(a.std_ckpt) if a.std_ckpt else P.std / "runs" / a.std_run / "last.pt"
    flex_last = Path(a.flex_ckpt) if a.flex_ckpt else Path(f_cfg.paths.runs_dir) / a.flex_run / "last.pt"
    std_last = std_last / "last.pt" if std_last.is_dir() else std_last
    flex_last = flex_last / "last.pt" if flex_last.is_dir() else flex_last
    return {"std": (std_last, ckpt_epoch(std_last), int(s_cfg.train.epochs), bool(a.std_ckpt)),
            "flex": (flex_last, ckpt_epoch(flex_last), int(f_cfg.train.epochs), bool(a.flex_ckpt))}


def is_trained(t) -> bool:
    ck, done, target, explicit = t
    return done is not None and (explicit or done >= target)


def do_train(a, P: Paths, which: str):
    import torch
    if not torch.cuda.is_available() and not a.allow_cpu:
        raise SystemExit(f"[train] no CUDA device: 4000-epoch training of {which}-diffusion on CPU is not practical. "
                         "Use a GPU runtime, or pass --allow_cpu (e.g. with --epochs 2 for a smoke run).")
    t0 = time.time()
    if which == "std":
        import std_diffusion.train as ST
        rd = ST.run(std_cfg(a, P), log=log)
    else:
        import flex_diffusion.train as FT
        rd = FT.run(APPROACHES / "flex-diffusion" / "configs" / "chair.yaml", flex_overrides(a), log=log)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"[train] {which}-diffusion done in {(time.time() - t0) / 60:.1f} min -> {rd}")


# ============================================================================ 3. comparison
def compare_args(a, P: Paths, ckpts: dict, partial, clean) -> list:
    args = ["--std_ckpt", str(ckpts["std"]), "--flex_ckpt", str(ckpts["flex"]),
            "--partial_cache", str(partial), *([] if clean is None else ["--clean_cache", str(clean)]),
            "--shapenet_root", str(P.shapenet), "--out", str(P.out),
            "--K", "10", "--max_objects", "100", "--seed", "0",                  # compare.ipynb settings
            "--prior_seeds", "0", "1", "2", "--prior_steps", "100", "--n_vis", "4", "--n_uncond", "8"]
    if a.device != "auto":
        args += ["--device", a.device]
    return args + list(a.compare_args)        # later flags win in argparse, so passthrough args override


def do_compare(a, P: Paths, ckpts: dict) -> dict:
    partial = P.partial_cache
    clean = None if has_surface(partial) else P.clean_cache   # eval.py's fallback for old caches (wrong frame)
    if str(P.cache).startswith("/content/drive"):   # as compare.ipynb: read the caches from local disk
        loc = P.scratch / "cache"
        loc.mkdir(parents=True, exist_ok=True)
        for f in [f for f in (partial, clean) if f is not None]:
            if not (loc / f.name).exists() or (loc / f.name).stat().st_size != f.stat().st_size:
                shutil.copy2(f, loc / f.name)
        partial, clean = loc / partial.name, None if clean is None else loc / clean.name
    import compare_std_flex as C
    args = compare_args(a, P, ckpts, partial, clean)
    log("[compare] compare_std_flex " + " ".join(args))
    res = C.run(C.parse_args(args))
    log(f"[compare] {P.out / 'RESULTS.md'}")
    for f in res.get("figures", []):
        log(f"[compare] figure {f}")
    return res


# ============================================================================ driver
def collect_status(a, P: Paths) -> dict:
    st = {"env": status_env()}
    st["shapenet"] = status_shapenet(P)
    st["pseudo_gt"] = status_pseudo_gt()
    st["val_caches"] = status_val_caches(P)
    try:
        st["std_fits"] = status_std_fits(P)
    except ImportError:
        st["std_fits"] = {"ok": False, "note": "numpy missing"}
    st["std_prepared"] = status_std_prepared(P)
    st["flex_prepared"] = status_flex_prepared(P)
    if st["env"]["torch"] and not st["env"]["pip_missing"]:
        tt = train_targets(a, P)
        st["train"] = {k: {"ckpt": str(v[0]), "epochs_done": v[1], "target": v[2], "trained": is_trained(v)}
                       for k, v in tt.items()}
    st["results"] = {"RESULTS.md": (P.out / "RESULTS.md").exists()}
    return st


def print_status(st):
    log(json.dumps(st, indent=1, default=str))


def maybe_mount_drive(P: Paths):
    if not str(P.root).startswith("/content/drive") or Path("/content/drive/MyDrive").is_dir():
        return
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"{P.root} is on Google Drive but Drive is not mounted ({e}). Run "
                         "`from google.colab import drive; drive.mount('/content/drive')` in the notebook first, "
                         "or call run_pipeline.main([...]) in-kernel instead of `!python`.")


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        k = argv.index("--")
        argv, passthrough = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(default_root()), help="data / runs / results root (default: Drive "
                    "mvp-cache on Colab, else diffusion-comparison/local/mvp-cache; env MVP_CACHE overrides)")
    ap.add_argument("--shapenet_root", default=None, help="default <root>/shapenet/ShapeNet")
    ap.add_argument("--cache_dir", default=None, help="val caches (default <root>/cache)")
    ap.add_argument("--scratch", default=None, help="fast local disk for temporary files")
    ap.add_argument("--out", default=None, help="comparison output (default <root>/diffusion-comparison/results)")
    ap.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    ap.add_argument("--check", action="store_true", help="print what is present / missing and exit")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no_download", action="store_true", help="fail instead of downloading ShapeNet")
    ap.add_argument("--download_workers", type=int, default=16)
    ap.add_argument("--cache_workers", type=int, default=None, help="workers for the val-cache build")
    ap.add_argument("--fit_metrics", default="all", choices=["all", "val"],
                    help="upstream IoU/CD evaluation of the SuperDec fits: all splits (as notebook 00) or val only "
                         "(the comparison uses only val; skipping train saves a lot of time)")
    ap.add_argument("--refine_steps", type=int, default=0, help="SuperDec fit refinement (notebook 00 REFINE_STEPS)")
    ap.add_argument("--std_run", default="chair_main")
    ap.add_argument("--flex_run", default="chair_main")
    ap.add_argument("--epochs", type=int, default=None, help="override train.epochs for both models (default 4000)")
    ap.add_argument("--std_override", nargs="*", default=[], help="extra std config dotlist, e.g. model.head_norm=false")
    ap.add_argument("--flex_override", nargs="*", default=[], help="extra flex config dotlist")
    ap.add_argument("--std_ckpt", default=None, help="use this std checkpoint / run dir instead of training one")
    ap.add_argument("--flex_ckpt", default=None, help="use this flex checkpoint / run dir instead of training one")
    ap.add_argument("--no_train", action="store_true", help="never train: fail if a model is not trained")
    ap.add_argument("--allow_cpu", action="store_true", help="allow training without a GPU")
    a = ap.parse_args(argv)
    a.compare_args = passthrough
    return a


def main(argv=None) -> dict:
    a = parse_args(argv)
    P = Paths(a)
    maybe_mount_drive(P)
    setup_env_vars(P)
    stages = set(a.stages)
    log(f"[pipeline] repo {REPO}\n[pipeline] root {P.root}\n[pipeline] stages {sorted(stages)}")

    if a.check:
        st = collect_status(a, P)
        print_status(st)
        return st

    # ---------------------------------------------------------------- 0. environment
    if "env" in stages:
        banner("0. environment")
        st = status_env()
        print_status(st)
        do_env(st)

    # ---------------------------------------------------------------- 1. data
    if "data" in stages:
        banner("1a. ShapeNet chairs")
        s = status_shapenet(P)
        log(json.dumps(s))
        if not s["ok"]:
            if a.no_download:
                raise SystemExit(f"ShapeNet chairs incomplete under {P.chairs} and --no_download was given")
            download_shapenet(P, workers=a.download_workers)
            s = status_shapenet(P)
            if not s["ok"]:
                raise SystemExit(f"ShapeNet chairs still incomplete: {s}")
        banner("1b. SuperFlex pseudo-GT")
        s = status_pseudo_gt()
        if not s["ok"]:
            raise SystemExit(f"missing {s['missing']} in {PSEUDO_GT}. These are committed to the repo (branch "
                             "diffusion); pull it. Regenerating them is superflex_pseudo_gt/pipeline (GPU-days).")
        log("present")
        banner("1c. val caches (Build_Cache.ipynb, val part)")
        s = status_val_caches(P)
        log(json.dumps(s))
        if not s["ok"]:
            build_val_caches(P, s, a.cache_workers)
            s = status_val_caches(P)
        if not s["surface"]:
            log(f"WARNING: {P.partial_cache} has no GT 'surface' points, so the GT surface comes from the clean cache "
                "(different frame). Move it aside and re-run to rebuild it with them.")
        banner("1d. std-diffusion SuperDec fits (std-diffusion 00)")
        s = status_std_fits(P)
        log(json.dumps(s))
        if not s["ok"]:
            do_std_fits(a, P)
        banner("1e. std-diffusion tokens (std-diffusion 01)")
        if not status_std_prepared(P)["ok"]:
            do_std_prepare(a, P)
        else:
            log("present")
        banner("1f. flex-diffusion tokens (flex-diffusion 01)")
        s = status_flex_prepared(P)
        if not s["ok"]:
            log(f"missing {s['missing']}")
            do_flex_prepare(a, P)
        else:
            log("present")

    # ---------------------------------------------------------------- 2. training
    ckpts = {}
    if "train" in stages or "compare" in stages:
        banner("2. training")
        tt = train_targets(a, P)
        for which in ("std", "flex"):
            ck, done, target, explicit = tt[which]
            if is_trained(tt[which]):
                log(f"[train] {which}-diffusion trained: {ck} (epoch {done}/{target})")
            elif "train" not in stages or a.no_train or explicit:
                raise SystemExit(f"[train] {which}-diffusion is not trained ({ck}: epoch {done}/{target}) and "
                                 "training is disabled (--no_train / --stages without train / explicit --*_ckpt)")
            else:
                log(f"[train] {which}-diffusion: {ck} at epoch {done or 0}/{target} -> training (resumes)")
                do_train(a, P, which)
                ck, done, target, _ = train_targets(a, P)[which]
                if done is None or done < target:
                    raise SystemExit(f"[train] {which}-diffusion stopped at epoch {done}/{target}; re-run to resume")
            ckpts[which] = ck

    # ---------------------------------------------------------------- 3. comparison
    res = {}
    if "compare" in stages:
        banner("3. comparison (compare.ipynb)")
        if not status_val_caches(P)["ok"]:
            raise SystemExit(f"{P.partial_cache} (or, if it has no 'surface', {P.clean_cache}) missing: "
                             "run the data stage first")
        res = do_compare(a, P, ckpts)
        md = P.out / "RESULTS.md"
        if md.exists() and not in_colab():
            log(md.read_text())
    banner("done")
    return res


if __name__ == "__main__":
    main()
