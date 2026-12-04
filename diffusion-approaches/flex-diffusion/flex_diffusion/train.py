"""Training (std-diffusion PLAN 5). Generic: the token dimension comes from the codec.

run(cfg_path, **overrides) -> run_dir     Adam 1e-4, batch 64, 4000 epochs, EMA 0.9999, clip 1.0, optional AMP fp16
                                          on CUDA (train.amp); val eps-MSE at fixed t every val_every epochs; EMA
                                          samples + quick COV/MMD every sample_every epochs; epoch_*.pt (no optimiser
                                          state) every ckpt_every epochs + last.pt every ckpt_last_every epochs;
                                          auto-resume from last.pt.
    train.fast: true      launch/sync-free loop with the same recipe (FastStep): static drop_last batches, loss read
                          once per epoch, fused Adam (CUDA), _foreach EMA / clip; with train.cuda_graph: true (CUDA)
                          the whole step is captured once as a CUDA graph and replayed. train.fast: false = the
                          original loop (bitwise-identical results on CPU).
    train.local_ckpt_dir  torch.save checkpoints to local disk, copy them to the run dir (Drive) in a background
                          thread (CkptWriter).
load(ckpt) -> (net_ema, diffusion, codec, cfg)
sample(ckpt, n, seed) -> param dict
preview(ckpt, n=16, png)
"""
from __future__ import annotations

import copy
import csv
import json
import math
import shutil
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from . import load_cfg
from . import data as D
from . import diffusion as DF
from . import geometry as G
from . import metrics as MT
from . import unet1d
from .tokens import TokenCodec


EMA = DF.EMA   # lives in diffusion.py (std-diffusion layout)


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def val_eps_mse(net, diff: DF.GaussianDiffusion, tok: torch.Tensor, ts, seed: int = 0, batch: int = 256) -> dict:
    """eps-MSE on val tokens at fixed t (fixed noise)."""
    g = torch.Generator().manual_seed(seed)
    dev = next(net.parameters()).device
    out = {}
    noise = torch.randn(tok.shape, generator=g)
    for t in ts:
        t = min(int(t), diff.T - 1)
        tot, n = 0.0, 0
        for i in range(0, tok.shape[0], batch):
            x0 = tok[i:i + batch].to(dev)
            tt = torch.full((x0.shape[0],), t, device=dev, dtype=torch.long)
            se = diff.loss(net, x0, t=tt, noise=noise[i:i + batch].to(dev), reduce=False)
            tot += se.mean((1, 2)).sum().item()
            n += x0.shape[0]
        out[f"val_t{t}"] = tot / max(n, 1)
    return out


@torch.no_grad()
def sample_tokens(net, diff, codec: TokenCodec, n: int, steps: int = 100, seed: int = 0, batch: int = 256,
                  project=None, clip_x0=None) -> torch.Tensor:
    g = torch.Generator().manual_seed(int(seed))
    dev = next(net.parameters()).device
    out = []
    for i in range(0, n, batch):
        b = min(batch, n - i)
        out.append(diff.p_sample_loop(net, b, steps=steps, generator=g, K=codec.K_max, D=codec.dim,
                                      project=project, clip_x0=clip_x0, device=dev).cpu())
    return torch.cat(out)


@torch.no_grad()
def sample_report(net, diff, codec, ref_tok: torch.Tensor, n: int, steps: int, seed: int, per_prim: int = 300,
                  n_points: int = 1024) -> dict:
    """EMA samples -> #valid histogram, NaN check, quick COV/MMD-CD vs decoded reference tokens (val fits)."""
    tok = sample_tokens(net, diff, codec, n, steps, seed)
    nan = int((~torch.isfinite(tok)).any((1, 2)).sum())
    tok = torch.nan_to_num(tok)
    nv = codec.valid_mask(tok).sum(1)
    r = {"n": n, "nan_samples": nan, "n_valid_mean": float(nv.float().mean()),
         "n_valid_hist": torch.bincount(nv, minlength=codec.K_max + 1).tolist()}
    try:
        S = G.decode_points(codec.decode(tok.double()), n_points=n_points, per_prim=per_prim)
        R = G.decode_points(codec.decode(ref_tok[:n].double()), n_points=n_points, per_prim=per_prim)
        m = MT.mmd_cov_1nna(S, R, "l2")
        r.update({"quick_mmd_cd": m["mmd"], "quick_cov_cd": m["cov"], "quick_1nna_cd": m["1nna"]})
    except Exception as e:  # never kill a long run because of the monitor
        r["quick_metrics_error"] = repr(e)
    return r


# ----------------------------------------------------------------------------- wall-clock timing
# Identical in std-diffusion/std_diffusion/train.py and flex-diffusion/flex_diffusion/train.py (read by
# diffusion-comparison/compare_std_flex.py).
def device_name(device) -> str:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(torch.device(str(device)))
    import platform
    return f"cpu ({platform.processor() or platform.machine()}, {torch.get_num_threads()} threads)"


class WallTimer:
    """Per-epoch wall time and cumulative seconds that survive resume (saved in the checkpoint under 'timing').
    train_s = optimisation loop of the epoch only (CUDA-synchronised); wall_s = the whole epoch, including
    validation, sampling and the previous epoch's checkpoint writes. One json line per epoch -> <run>/timing.jsonl."""

    def __init__(self, run_dir, device, prev=None):
        prev = prev or {}
        self.path = Path(run_dir) / "timing.jsonl"
        self.device, self.device_name = str(device), device_name(device)
        self.train_s_total = float(prev.get("train_s_total", 0.0))
        self.wall_s_total = float(prev.get("wall_s_total", 0.0))
        self.steps_timed = int(prev.get("steps_timed", 0))
        self.sessions = int(prev.get("sessions", 0)) + 1
        self.t_wall = self.t_train = None
        self.epoch_train_s = self.epoch_steps = 0

    def _now(self):
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.time()

    def start_epoch(self):
        self.t_train = self._now()
        if self.t_wall is None:
            self.t_wall = self.t_train

    def end_train(self, n_steps: int):
        self.epoch_train_s = self._now() - self.t_train
        self.epoch_steps = int(n_steps)
        self.train_s_total += self.epoch_train_s
        self.steps_timed += self.epoch_steps

    def end_epoch(self, epoch: int, step: int):
        now = self._now()
        wall, self.t_wall = now - self.t_wall, now
        self.wall_s_total += wall
        rec = {"epoch": int(epoch), "step": int(step), "steps": self.epoch_steps, "train_s": self.epoch_train_s,
               "wall_s": wall, **self.state()}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def state(self) -> dict:
        return {"train_s_total": self.train_s_total, "wall_s_total": self.wall_s_total,
                "steps_timed": self.steps_timed, "sessions": self.sessions, "device": self.device,
                "device_name": self.device_name}


def _save(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


# ----------------------------------------------------------------------------- fast step (train.fast)
class FastStep:
    """One training step without host synchronisation. Same maths as the train.fast=false loop (uniform t, eps-MSE
    over all K x D via diffusion.loss, grad clip, Adam, EMA with warmup), but

      * the batch is copied into a static buffer ``x0`` (fixed batch size: the epoch drops its ragged tail),
      * the loss is accumulated in a device tensor ``loss_sum`` (read once per epoch by the caller),
      * the EMA decay is a pair of 0-d device tensors refreshed with fill_() (EMA.update_); ema.n stays on the host,
      * zero_grad after the optimiser step (set_to_none=False with the graph, so the grads are static tensors),
      * graph=True (CUDA): after ``n_warm`` eager steps on a side stream (real training steps on real batches,
        counted), one whole step (t, noise, q_sample, forward, loss, backward, clip, Adam, zero_grad, EMA, loss sum)
        is captured as a CUDA graph and replayed from then on. Any capture error -> a WARNING through ``log`` and
        the eager path for the rest of the run.

    The optimiser must be built with capturable=True for graph=True (fused=True on CUDA in any case), and all state
    (checkpoint resume) must be loaded before the first step: the capture records the tensors' addresses."""

    def __init__(self, net, fwd, diffusion, ema, opt, scaler, batch_shape, device, grad_clip=1.0, amp=False,
                 graph=False, n_warm=3, log=print):
        self.net, self.fwd, self.diffusion, self.ema, self.opt, self.scaler = net, fwd, diffusion, ema, opt, scaler
        self.device, self.grad_clip, self.amp, self.log = torch.device(device), float(grad_clip), bool(amp), log
        self.graph_wanted = bool(graph) and self.device.type == "cuda"
        self.n_warm, self.n_warm_done = int(n_warm), 0
        self.params = list(net.parameters())
        self.x0 = torch.zeros(batch_shape, device=self.device)
        self.decay = torch.zeros((), device=self.device)
        self.one_m = torch.zeros((), device=self.device)
        self.loss_sum = torch.zeros((), device=self.device, dtype=torch.float64)
        self.graph, self.capture_error, self._side = None, None, None
        self._foreach = True if self.device.type == "cuda" else None
        diffusion.abar_on(self.x0.device, self.x0.dtype)       # device abar built before any capture (no H2D in it)

    def _body(self):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            loss = self.diffusion.loss(self.fwd, self.x0)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.params, self.grad_clip, foreach=self._foreach)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=not self.graph_wanted)
        self.ema.update_(self.params, self.decay, self.one_m, self.net)
        self.loss_sum += loss.detach()

    def _capture(self):
        try:
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._body()
            torch.cuda.synchronize()
            self.graph = g
            self.log(f"[train] CUDA graph captured after {self.n_warm_done} warm-up steps (counted as training "
                     "steps); replaying one graph per step")
        except Exception as e:                                         # noqa: BLE001 - fall back, keep training
            self.graph, self.graph_wanted = None, False
            msg = str(e).splitlines()[0][:300] if str(e) else ""
            self.capture_error = f"{type(e).__name__}: {msg}"
            self.log(f"[train] WARNING: CUDA-graph capture failed ({self.capture_error}); continuing with the "
                     "eager fast path (same maths, slower)")
            torch.cuda.synchronize()

    def step(self, xb):
        """One optimisation step on batch xb (shape == self.x0.shape, on self.device)."""
        self.x0.copy_(xb)
        d = self.ema.next_decay()                             # advances ema.n on the host
        self.decay.fill_(d)                                   # async on CUDA: no host sync
        self.one_m.fill_(1 - d)
        if self.graph is not None:
            self.graph.replay()
        elif self.graph_wanted:                               # warm-up step on a side stream, then capture
            s = self._side = self._side or torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self._body()
            torch.cuda.current_stream().wait_stream(s)
            self.n_warm_done += 1
            if self.n_warm_done >= self.n_warm:
                self._capture()                               # records one step; it runs at the next replay
        else:
            self._body()


def load_opt_state(opt, sd):
    """Adam.load_state_dict, keeping THIS optimiser's fused / capturable / foreach flags (load_state_dict copies the
    saved param_groups' flags, so a checkpoint of the default Adam would silently turn a fused optimiser back into a
    non-capturable one) and putting ``step`` where these flags need it (param device for fused / capturable, CPU
    otherwise)."""
    sd = dict(sd)
    flags = ("fused", "capturable", "foreach")
    sd["param_groups"] = [{**sg, **{k: g.get(k) for k in flags}} for sg, g in zip(sd["param_groups"], opt.param_groups)]
    opt.load_state_dict(sd)
    for g in opt.param_groups:
        dev_step = bool(g.get("fused") or g.get("capturable"))
        for p in g["params"]:
            st = opt.state.get(p)
            if st and torch.is_tensor(st.get("step")):
                st["step"] = st["step"].to(p.device if dev_step else "cpu", torch.float32)


# ----------------------------------------------------------------------------- checkpoint I/O
class CkptWriter:
    """save(obj, name) -> <run_dir>/<name>, atomically (.tmp + replace).

    local_dir None: torch.save straight into the run dir (the original behaviour).
    local_dir set: torch.save into local_dir/<name> (fast local disk), then copy to the run dir (e.g. Google Drive)
    in a background thread. One copy in flight at a time: save() and close() wait for the previous one first. A
    failed copy is retried 3x, then reported through ``log``; close() retries synchronously and raises if the run
    dir still lacks the file. If local_dir cannot be created, checkpoints go straight into the run dir (warning)."""

    def __init__(self, run_dir, local_dir=None, log=print):
        self.run_dir, self.log = Path(run_dir), log
        self.local_dir = Path(local_dir) if local_dir else None
        if self.local_dir is not None:
            try:
                self.local_dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                log(f"[train] WARNING: local_ckpt_dir {self.local_dir} unusable ({e}); saving into {self.run_dir}")
                self.local_dir = None
        self._thread, self._failed = None, []

    @staticmethod
    def _atomic_save(obj, path):
        tmp = Path(str(path) + ".tmp")
        torch.save(obj, str(tmp))
        tmp.replace(path)

    @staticmethod
    def _atomic_copy(src, dst):
        tmp = Path(str(dst) + ".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(dst)

    def _copy_job(self, src, dst):
        err = None
        for i in range(3):
            try:
                self._atomic_copy(src, dst)
                return
            except Exception as e:                                     # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                time.sleep(2 * (i + 1))
        self._failed.append((src, dst, err))

    def wait(self):
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        for src, dst, err in self._failed:
            self.log(f"[train] WARNING: background copy {src} -> {dst} failed ({err}); retried on close()")

    def save(self, obj, name):
        dst = self.run_dir / name
        if self.local_dir is None:
            self._atomic_save(obj, dst)
            return dst
        self.wait()                                    # never overwrite a local file that is being copied
        src = self.local_dir / name
        self._atomic_save(obj, src)
        self._failed = [f for f in self._failed if f[1] != dst]       # superseded by this copy
        self._thread = threading.Thread(target=self._copy_job, args=(src, dst), daemon=False)
        self._thread.start()
        return dst

    def close(self):
        self.wait()
        failed, self._failed = self._failed, []
        for src, dst, err in failed:
            self._atomic_copy(src, dst)                # raises if the destination is still unreachable
            self.log(f"[train] copied {src} -> {dst} on close() after a background failure")




def run(cfg_path="configs/chair.yaml", overrides=None, log=print, **kw) -> Path:
    from omegaconf import OmegaConf
    if log is print:
        log = lambda m: print(m, flush=True)                       # noqa: E731 - as the original print(..., flush)
    cfg = load_cfg(cfg_path, overrides, **kw)
    tc = cfg.train
    dev = _device()
    torch.manual_seed(int(tc.seed))
    np.random.seed(int(tc.seed))
    toks = D.get_tokens(cfg)
    codec: TokenCodec = toks["codec"]
    Xtr, Xva = toks["train"].float(), toks["val"].float()
    run_dir = Path(cfg.paths.runs_dir) / str(tc.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    torch.save(codec.state_dict(), run_dir / "codec.pt")

    net = unet1d.build(cfg.model, codec.dim).to(dev)
    diff = DF.build(cfg.diffusion)
    ema = EMA(net, float(tc.ema), bool(tc.get("ema_warmup", True)))
    is_cuda = dev == "cuda"
    fast = bool(tc.get("fast", False))
    use_graph = fast and bool(tc.get("cuda_graph", False)) and is_cuda
    use_compile = fast and bool(tc.get("compile", False))
    amp_cfg = bool(tc.get("amp", True))
    use_amp = amp_cfg and is_cuda and not use_graph               # no autocast / GradScaler inside the graph
    opt_kw = dict(lr=float(tc.lr), weight_decay=float(tc.get("weight_decay", 0.0)))
    if fast and is_cuda:
        opt_kw.update(fused=True, capturable=use_graph)            # fused: a few kernels, no per-param launches
    opt = torch.optim.Adam(net.parameters(), **opt_kw)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    epoch, step = 0, 0
    prev_timing = None
    last = run_dir / "last.pt"
    # resume BEFORE any FastStep / CUDA-graph capture: load_state_dict copies into the existing tensors
    if last.exists() and tc.get("resume", True):
        ck = torch.load(last, map_location=dev, weights_only=False)
        prev_timing = ck.get("timing")
        net.load_state_dict(ck["net"])
        ema.load_state_dict(ck["ema"])
        if ck.get("opt"):
            load_opt_state(opt, ck["opt"])
        else:
            log(f"[train] WARNING: {last} has no optimiser state: Adam moments restart from zero")
        if ck.get("scaler") and use_amp:
            scaler.load_state_dict(ck["scaler"])
        epoch, step = int(ck["epoch"]), int(ck["step"])
        log(f"[train] resumed {last} at epoch {epoch}, step {step}")
    n_par = sum(p.numel() for p in net.parameters())
    E = int(tc.epochs)
    bs = int(tc.batch_size)
    N = Xtr.shape[0]
    Xd = Xtr.to(dev)
    if fast:
        Bf = min(bs, N)
        steps_per_epoch = N // Bf                                  # drop_last: static batch shape
        fwd = torch.compile(net) if use_compile else net
        fs = FastStep(net, fwd, diff, ema, opt, scaler, (Bf, *Xtr.shape[1:]), dev, float(tc.grad_clip), use_amp,
                      use_graph, log=log)
        loop = (f"fast (drop_last, {steps_per_epoch * Bf}/{N} samples per epoch, fused Adam "
                f"{bool(opt_kw.get('fused'))}, cuda_graph {use_graph}, compile {use_compile})")
        if amp_cfg and is_cuda and use_graph:
            log("[train] note: train.amp ignored with cuda_graph (fp32 inside the graph)")
    else:
        steps_per_epoch = math.ceil(N / bs)
        loop = "original"
    log(f"[train] {run_dir}  tokens {tuple(Xtr.shape)}  D={codec.dim}  params {n_par / 1e6:.2f}M  device {dev} | "
        f"{steps_per_epoch} steps/epoch | amp {use_amp} | loop {loop}")
    log_path = run_dir / "log.csv"
    fields = ["epoch", "step", "loss", "lr", "sec_epoch"] + [f"val_t{min(int(t), diff.T - 1)}" for t in tc.val_t]
    new_log = not log_path.exists()
    logf = open(log_path, "a", newline="")
    wr = csv.DictWriter(logf, fieldnames=fields, extrasaction="ignore")
    if new_log:
        wr.writeheader()
    sample_steps = int(cfg.diffusion.get("steps", 100))
    max_steps = tc.get("max_steps", None)
    local_dir = tc.get("local_ckpt_dir", None)
    writer = CkptWriter(run_dir, Path(str(local_dir)) / str(tc.run_name) if local_dir else None, log=log)

    def ckpt(ep, full=True):
        """full=False (epoch_*.pt snapshots): no optimiser / scaler state (resume only reads last.pt)."""
        if is_cuda:
            torch.cuda.synchronize()
        ck = {"net": net.state_dict(), "ema": ema.state_dict()}
        if full:
            ck.update({"opt": opt.state_dict(), "scaler": scaler.state_dict() if use_amp else None})
        ck.update({"epoch": ep, "step": step, "codec": codec.state_dict(),
                   "cfg": OmegaConf.to_container(cfg, resolve=True), "model_config": net.config,
                   "diffusion_config": diff.config, "timing": timer.state()})
        return ck

    timer = WallTimer(run_dir, dev, prev_timing)
    try:
        while epoch < E:
            timer.start_epoch()
            t0 = time.time()
            net.train()
            g = torch.Generator().manual_seed(int(tc.seed) * 100003 + epoch)
            perm = torch.randperm(Xtr.shape[0], generator=g).to(dev)
            tot = 0.0
            if fast:
                xs = Xd[perm]                                      # one gather per epoch
                fs.loss_sum.zero_()
                nb = 0
                for i in range(steps_per_epoch):
                    fs.step(xs[i * Bf:(i + 1) * Bf])
                    step += 1
                    nb += 1
                    if max_steps and step >= int(max_steps):
                        break
                tot = float(fs.loss_sum)                           # the one host sync of the epoch
            else:
                for i in range(steps_per_epoch):
                    x0 = Xd[perm[i * bs:(i + 1) * bs]]
                    ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
                    with ctx:
                        loss = diff.loss(net, x0)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), float(tc.grad_clip))
                    scaler.step(opt)
                    scaler.update()
                    ema.update(net)
                    tot += loss.item()
                    step += 1
                    if max_steps and step >= int(max_steps):
                        break
                nb = i + 1
            timer.end_train(nb)
            epoch += 1
            row = {"epoch": epoch, "step": step, "loss": tot / nb, "lr": float(tc.lr),
                   "sec_epoch": time.time() - t0}
            if epoch % int(tc.val_every) == 0 or epoch == E:
                row.update(val_eps_mse(ema.net, diff, Xva, tc.val_t))
            wr.writerow(row)
            logf.flush()
            if epoch % int(tc.val_every) == 0 or epoch == 1 or epoch == E:
                log(f"[train] ep {epoch}/{E} step {step} loss {row['loss']:.4f} "
                    f"{row['sec_epoch']:.2f}s/ep " + " ".join(f"{k} {v:.4f}" for k, v in row.items()
                                                              if k.startswith("val_")))
            if epoch % int(tc.sample_every) == 0 or epoch == E:
                rep = sample_report(ema.net, diff, codec, Xva, int(tc.n_samples), sample_steps, seed=epoch)
                rep.update({"epoch": epoch, "step": step})
                with open(run_dir / "samples.jsonl", "a") as f:
                    f.write(json.dumps(rep) + "\n")
                log(f"[train] samples @ep {epoch}: " + json.dumps({k: v for k, v in rep.items()
                                                                     if k != "n_valid_hist"}))
            timer.end_epoch(epoch, step)
            if epoch % int(tc.ckpt_every) == 0:
                writer.save(ckpt(epoch, full=False), f"epoch_{epoch:04d}.pt")
            if epoch % int(tc.get("ckpt_last_every", 10)) == 0 or epoch == E:
                writer.save(ckpt(epoch), "last.pt")
            if max_steps and step >= int(max_steps):
                writer.save(ckpt(epoch), "last.pt")
                break
    except BaseException:                                          # incl. KeyboardInterrupt in Colab
        writer.wait()                                              # let an in-flight copy finish, then re-raise
        raise
    finally:
        logf.close()
    writer.close()                                                 # wait for the last background copy
    return run_dir


# ============================================================================ inference helpers
def load(ckpt_path, device=None):
    """-> (net_ema, diffusion, codec, cfg). ``ckpt_path`` may be a run directory (uses last.pt)."""
    from omegaconf import OmegaConf
    p = Path(ckpt_path)
    if p.is_dir():
        p = p / "last.pt"
    device = device or _device()
    ck = torch.load(p, map_location=device, weights_only=False)
    codec = TokenCodec.from_state_dict(ck["codec"])
    ck["ema"] = {"model": ck["ema"].get("model", ck["ema"].get("net"))}
    mc = ck["model_config"]
    net = unet1d.UNet1D(**{**mc, "mults": tuple(mc["mults"]), "attn_levels": tuple(mc["attn_levels"])}).to(device)
    net.load_state_dict(ck["ema"]["model"])
    net.eval()
    dc = ck["diffusion_config"]
    diff = DF.GaussianDiffusion(**dc)
    cfg = OmegaConf.create(ck["cfg"])
    return net, diff, codec, cfg


@torch.no_grad()
def sample(ckpt_path, n: int = 16, seed: int = 0, steps: Optional[int] = None, return_tokens: bool = False,
           device=None, project=None, batch: int = 256):
    """-> param dict (float64, exist binarised) of n EMA samples (100-step respaced ancestral by default)."""
    net, diff, codec, cfg = load(ckpt_path, device)
    steps = steps or int(cfg["diffusion"].get("steps", 100))
    clip = None
    tok = sample_tokens(net, diff, codec, n, steps, seed, batch, project=project, clip_x0=clip)
    p = codec.decode(tok.double())
    return (p, tok) if return_tokens else p


def preview(ckpt_path, n: int = 16, png=None, seed: int = 0):
    from . import viz
    p = sample(ckpt_path, n, seed)
    if png is None:
        d = Path(ckpt_path)
        png = (d if d.is_dir() else d.parent) / f"preview_seed{seed}.png"
    viz.render_params(p, png, cols=min(4, n))
    return str(png)
