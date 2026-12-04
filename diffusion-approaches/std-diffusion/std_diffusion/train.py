"""Training (PLAN §5): Adam lr 1e-4, batch 64, 4000 epochs (paper App. C); EMA 0.9999, grad clip 1.0, optional AMP fp16 on
CUDA (train.amp) [unspecified]. Auto-resumes from <run_dir>/last.pt. Generic in the token dimension (taken from the codec).

train.fast: true selects a launch/sync-free loop with the same recipe (see FastStep): static drop_last batches,
loss read once per epoch, fused Adam, _foreach EMA, and on CUDA with train.cuda_graph: true the whole step is
captured once as a CUDA graph and replayed. train.fast: false is the original loop, unchanged.
train.local_ckpt_dir: write checkpoints to fast local disk and copy them to the run dir in a background thread.

    run(cfg_path, **overrides) -> run_dir      overrides: train__epochs=2 or overrides=["train.epochs=2"]
    load(ckpt) -> (net_ema, diffusion, codec, cfg)
    sample(ckpt, n, seed) -> params dict
    preview(ckpt, n=16, png)
"""
from __future__ import annotations

import json
import math
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from . import PROJECT_DIR, repo_path
from . import geometry as G
from .diffusion import EMA, build_diffusion
from .tokens import TokenCodec
from .unet1d import build_unet, n_params


# ----------------------------------------------------------------------------- config
def _resolve_cfg_path(p):
    p = Path(p)
    if p.is_absolute() or p.exists():
        return p
    for base in (PROJECT_DIR, PROJECT_DIR / "configs"):
        if (base / p).exists():
            return base / p
    return p


def load_cfg(cfg_path, overrides=None, **kw):
    """YAML with optional `base: other.yaml` inheritance (merged recursively), then dotlist overrides."""
    if isinstance(cfg_path, dict) or OmegaConf.is_config(cfg_path):
        cfg = OmegaConf.create(cfg_path)
    else:
        path = _resolve_cfg_path(cfg_path)
        cfg = OmegaConf.load(path)
        if "base" in cfg and cfg.base:
            base = load_cfg(path.parent / cfg.base)
            cfg = OmegaConf.merge(base, cfg)
    dots = list(overrides or []) + [f"{k.replace('__', '.')}={_yaml(v)}" for k, v in kw.items()]
    if dots:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(dots))
    return cfg


def _yaml(v):
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(map(_yaml, v)) + "]"
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _device(cfg):
    d = cfg.train.get("device", "auto")
    return ("cuda" if torch.cuda.is_available() else "cpu") if d in (None, "auto") else d


def run_dir_of(cfg) -> Path:
    return repo_path(cfg.out_root) / cfg.run_name


# ----------------------------------------------------------------------------- helpers
def scaled_t(ts, T):
    """Validation timesteps are given for T=1000; map them to the training chain length."""
    return sorted({min(T - 1, int(round(t * T / 1000))) for t in ts})


@torch.no_grad()
def val_eps_mse(net, diffusion, tokens, ts, device, seed=0, batch=256):
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn(tokens.shape, generator=g)
    out = {}
    for t in ts:
        tot = 0.0
        for s in range(0, tokens.shape[0], batch):
            x0, nz = tokens[s:s + batch].to(device), noise[s:s + batch].to(device)
            tt = torch.full((x0.shape[0],), t, device=device, dtype=torch.long)
            tot += float(diffusion.loss(net, x0, tt, nz)) * x0.shape[0]
        out[str(t)] = tot / tokens.shape[0]
    return out


def clip_box_of(cfg, codec, train_tokens):
    if not cfg.diffusion.get("clip_x0", False):
        return None
    return codec.clip_box(train_tokens, margin=float(cfg.diffusion.get("clip_margin", 0.05)))


@torch.no_grad()
def sample_tokens(net, diffusion, codec, n, steps=100, seed=0, batch=256, device=None, clip=None, project=None):
    device = device or next(net.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for s in range(0, n, batch):
        m = min(batch, n - s)
        out.append(diffusion.p_sample_loop(net, m, steps=steps, generator=g, shape=(codec.K_max, codec.token_dim),
                                           clip_x0=clip, device=device, project=project).cpu())
    return torch.cat(out)


@torch.no_grad()
def sample_eval(net, diffusion, codec, ref_pts, n, steps, seed, device, clip, n_points, per_prim):
    from .metrics import mmd_cov_1nna
    tok = sample_tokens(net, diffusion, codec, n, steps, seed, device=device, clip=clip)
    nan = int((~torch.isfinite(tok)).any(-1).any(-1).sum())
    tok = torch.nan_to_num(tok, nan=0.0, posinf=0.0, neginf=0.0)
    p = codec.decode(tok)
    nv = p["exist"].reshape(n, -1).sum(1).long()
    hist = torch.bincount(nv, minlength=codec.K_max + 1).tolist()
    res = {"nan_samples": nan, "n_valid_hist": hist, "n_valid_mean": float(nv.float().mean())}
    if ref_pts is not None:
        S = G.decode_points(p, n_points=n_points, per_prim=per_prim)
        m = mmd_cov_1nna(S, ref_pts[: n].to(S), device=device)
        res.update({"COV-CD": m["COV-CD"], "MMD-CD": m["MMD-CD"], "1-NNA-CD": m["1-NNA-CD"]})
    return res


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


# ----------------------------------------------------------------------------- fast step
class FastStep:
    """One training step with no host synchronisation: same maths as the train.fast=false loop (uniform t,
    eps-MSE over all K x D via diffusion.loss, grad clip, Adam, EMA with warmup), but

      * the batch is copied into a static buffer `x0` (fixed batch size: the epoch drops its ragged tail),
      * the loss is accumulated in a device tensor `loss_sum` (read once per epoch by the caller),
      * the EMA decay is a pair of 0-d device tensors refreshed with fill_() (EMA.update_), n stays on the host,
      * zero_grad(set_to_none=False) after the optimiser step, so grads are static tensors,
      * graph=True (CUDA): after `n_warm` eager steps on a side stream (real training steps on real batches, not
        discarded), one whole step is captured as a CUDA graph (PyTorch "whole network capture") and then
        replayed. Any capture error -> a warning through `log` and the eager path for the rest of the run.

    The optimiser must be built with capturable=True for graph=True (fused=True on CUDA in any case), and all
    state (checkpoint resume) must be loaded before the first step: capture records the tensors' addresses."""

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
        diffusion.abar_on(self.x0.device)                  # build the device abar before any capture

    def _body(self):
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            loss = self.diffusion.loss(self.fwd, self.x0)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.params, self.grad_clip)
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
            self.capture_error = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
            self.log(f"[train] WARNING: CUDA-graph capture failed ({self.capture_error}); continuing with the "
                     "eager fast path (same maths, slower)")
            torch.cuda.synchronize()

    def step(self, xb):
        """One optimisation step on batch xb (shape == self.x0.shape, on self.device)."""
        self.x0.copy_(xb)
        d = self.ema.next_decay()
        self.decay.fill_(d)                                # async on CUDA: no host sync
        self.one_m.fill_(1 - d)
        if self.graph is not None:
            self.graph.replay()
        elif self.graph_wanted:                            # warm-up step on a side stream, then capture
            s = self._side = self._side or torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self._body()
            torch.cuda.current_stream().wait_stream(s)
            self.n_warm_done += 1
            if self.n_warm_done >= self.n_warm:
                self._capture()
        else:
            self._body()


def load_opt_state(opt, sd):
    """Adam.load_state_dict, keeping THIS optimiser's fused / capturable / foreach flags (load_state_dict copies
    the saved param_groups' flags, so an old non-fused checkpoint would silently turn a fused optimiser back
    into a non-capturable one) and putting `step` where these flags need it (param device for fused/capturable,
    CPU otherwise)."""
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
    local_dir set: torch.save into local_dir/<name> (fast local disk), then copy to the run dir (e.g. Google
    Drive) in a background thread. One copy in flight at a time: save() and close() wait for the previous one
    first. A failed copy is retried 3x, then reported through `log`; close() retries synchronously and raises if
    the run dir still lacks the file."""

    def __init__(self, run_dir, local_dir=None, log=print):
        self.run_dir, self.log = Path(run_dir), log
        self.local_dir = Path(local_dir) if local_dir else None
        if self.local_dir is not None:
            self.local_dir.mkdir(parents=True, exist_ok=True)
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


# ----------------------------------------------------------------------------- training
def build_all(cfg, codec):
    net = build_unet(cfg.model, in_ch=codec.token_dim)
    diffusion = build_diffusion(cfg.diffusion, shape=(codec.K_max, codec.token_dim))
    return net, diffusion


def run(cfg_path, overrides=None, log=print, **kw) -> Path:
    from .data import fits_to_params, make_datasets
    cfg = load_cfg(cfg_path, overrides, **kw)
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    device = _device(cfg)
    rd = run_dir_of(cfg)
    rd.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, rd / "config.yaml")

    codec, tr, va, fits = make_datasets(cfg)
    net, diffusion = build_all(cfg, codec)
    net = net.to(device)
    ema = EMA(net, float(cfg.train.ema), warmup=bool(cfg.train.get("ema_warmup", True)))
    is_cuda = device.startswith("cuda")
    fast = bool(cfg.train.get("fast", False))
    use_graph = fast and bool(cfg.train.get("cuda_graph", False)) and is_cuda
    use_compile = fast and bool(cfg.train.get("compile", False))
    amp_cfg = bool(cfg.train.get("amp", True))
    use_amp = amp_cfg and is_cuda and not use_graph               # no GradScaler / autocast inside the graph
    opt_kw = dict(lr=float(cfg.train.lr), weight_decay=float(cfg.train.get("weight_decay", 0)))
    if fast and is_cuda:
        opt_kw.update(fused=True, capturable=use_graph)            # fused: one kernel set, sync-free with GradScaler
    opt = torch.optim.Adam(net.parameters(), **opt_kw)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    epochs, B = int(cfg.train.epochs), int(cfg.train.batch)
    start_epoch, step = 0, 0
    prev_timing = None

    # resume BEFORE any FastStep / CUDA-graph capture: load_state_dict copies into the existing tensors
    last = rd / "last.pt"
    if cfg.train.get("resume", True) and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        prev_timing = ck.get("timing")
        net.load_state_dict(ck["net"])
        ema.load_state_dict(ck["ema"])
        if ck.get("opt"):
            load_opt_state(opt, ck["opt"])
        else:
            log(f"[train] WARNING: {last} has no optimiser state: Adam moments restart from zero")
        if ck.get("scaler") and use_amp:
            scaler.load_state_dict(ck["scaler"])
        codec = TokenCodec.from_state(ck["codec"])
        start_epoch, step = int(ck["epoch"]), int(ck["step"])
        if "rng" in ck:   # map_location=device moved this CPU ByteTensor to the GPU; set_rng_state needs it on CPU
            torch.set_rng_state(ck["rng"].to("cpu", torch.uint8))
        log(f"[train] resumed from {last} at epoch {start_epoch} (step {step})")

    tr_dev = tr.to(device)
    clip = clip_box_of(cfg, codec, tr)
    val_ts = scaled_t(cfg.train.get("val_ts", [10, 100, 500, 900]), diffusion.T)
    n_ev = int(cfg.train.get("n_eval_samples", 64))
    ref_pts = None
    ev = cfg.get("eval", {})
    n_points, per_prim = int(ev.get("n_points", 2048)), int(ev.get("per_prim", 1000))
    grad_clip = float(cfg.train.get("grad_clip", 1.0))

    local_dir = cfg.train.get("local_ckpt_dir")
    writer = CkptWriter(rd, repo_path(local_dir) / cfg.run_name if local_dir else None, log=log)

    def save(path, epoch, full=True):
        """full=False (epoch_*.pt snapshots): no optimiser / scaler state (resume only reads last.pt)."""
        if is_cuda:
            torch.cuda.synchronize()
        ck = {"net": net.state_dict(), "ema": ema.state_dict()}
        if full:
            ck.update({"opt": opt.state_dict(), "scaler": scaler.state_dict() if use_amp else None})
        ck.update({"epoch": epoch, "step": step, "codec": codec.state_dict(),
                   "cfg": OmegaConf.to_container(cfg, resolve=True), "rng": torch.get_rng_state(),
                   "timing": timer.state()})
        writer.save(ck, Path(path).name)

    N = tr.shape[0]
    if fast:
        Bf = min(B, N)
        n_fast = N // Bf                                           # drop_last: static batch shape
        fwd = torch.compile(net) if use_compile else net
        fs = FastStep(net, fwd, diffusion, ema, opt, scaler, (Bf, *tr.shape[1:]), device, grad_clip, use_amp,
                      use_graph, log=log)
        loop = (f"fast (drop_last, {n_fast * Bf}/{N} samples per epoch, fused Adam {bool(opt_kw.get('fused'))}, "
                f"cuda_graph {use_graph}, compile {use_compile})")
        if amp_cfg and is_cuda and use_graph:
            log("[train] note: train.amp ignored with cuda_graph (fp32 inside the graph)")
    else:
        n_fast, loop = math.ceil(N / B), "original"

    logf = open(rd / "log.jsonl", "a")
    log(f"[train] {rd} | {codec} | net {n_params(net) / 1e6:.2f}M params | train {N} val {va.shape[0]} "
        f"| {n_fast} steps/epoch | device {device} amp {use_amp} | loop {loop}")
    max_steps = cfg.train.get("max_steps")
    timer = WallTimer(rd, device, prev_timing)
    t_ep = time.time()
    try:
        for epoch in range(start_epoch, epochs):
            timer.start_epoch()
            net.train()
            perm = torch.randperm(N, device=device)
            tot, nb = 0.0, 0
            if fast:
                xs = tr_dev[perm]
                fs.loss_sum.zero_()
                for i in range(n_fast):
                    fs.step(xs[i * Bf:(i + 1) * Bf])
                    step += 1
                    nb += 1
                    if max_steps and step >= int(max_steps):
                        break
                tot = float(fs.loss_sum)                          # the one host sync of the epoch
            else:
                for s in range(0, N, B):
                    x0 = tr_dev[perm[s:s + B]]
                    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        loss = diffusion.loss(net, x0)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
                    scaler.step(opt)
                    scaler.update()
                    ema.update(net)
                    step += 1
                    tot += float(loss.detach())
                    nb += 1
                    if max_steps and step >= int(max_steps):
                        break
            timer.end_train(nb)
            e1 = epoch + 1
            rec = {"epoch": e1, "step": step, "loss": tot / max(nb, 1)}
            if e1 % int(cfg.train.get("log_every", 10)) == 0 or e1 == epochs:
                rec["s_per_epoch"] = (time.time() - t_ep) / int(cfg.train.get("log_every", 10))
                t_ep = time.time()
                log(f"[train] epoch {e1} step {step} loss {rec['loss']:.4f} ({rec['s_per_epoch']:.2f} s/epoch)")
            if e1 % int(cfg.train.get("val_every", 100)) == 0 or e1 == epochs:
                rec["val_eps_mse"] = val_eps_mse(ema.model, diffusion, va, val_ts, device)
                log(f"[train] epoch {e1} val eps-MSE (EMA) {rec['val_eps_mse']}")
            if e1 % int(cfg.train.get("sample_every", 500)) == 0 or e1 == epochs:
                if ref_pts is None and n_ev > 0:
                    pv = fits_to_params({k: v[:n_ev] for k, v in fits["val"].items()})
                    ref_pts = G.decode_points(pv, n_points=n_points, per_prim=per_prim)
                if n_ev > 0:
                    rec["samples"] = sample_eval(ema.model, diffusion, codec, ref_pts, min(n_ev, ref_pts.shape[0]),
                                                 int(cfg.diffusion.get("sample_steps", 100)), 0, device, clip,
                                                 n_points, per_prim)
                    log(f"[train] epoch {e1} EMA samples vs {ref_pts.shape[0]} val fits: {rec['samples']}")
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            timer.end_epoch(e1, step)
            if e1 % int(cfg.train.get("ckpt_every", 250)) == 0 or e1 == epochs:
                save(rd / f"epoch_{e1}.pt", e1, full=False)
            if e1 % int(cfg.train.get("last_every", 25)) == 0 or e1 == epochs:
                save(last, e1)
            if max_steps and step >= int(max_steps):
                save(last, e1)
                break
    except BaseException:                                          # incl. KeyboardInterrupt in Colab
        logf.close()
        writer.wait()                                              # let an in-flight copy finish, then re-raise
        raise
    logf.close()
    writer.close()                                                 # wait for the last background copy
    return rd


# ----------------------------------------------------------------------------- inference
def load(ckpt, device=None):
    """-> (net_ema, diffusion, codec, cfg). `ckpt` is a .pt path or a run dir (uses last.pt)."""
    p = Path(ckpt)
    if p.is_dir():
        p = p / "last.pt"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(p, map_location=device, weights_only=False)
    cfg = OmegaConf.create(ck["cfg"])
    codec = TokenCodec.from_state(ck["codec"])
    net, diffusion = build_all(cfg, codec)
    ema = EMA(net)
    ema.load_state_dict(ck["ema"])
    return ema.model.to(device).eval(), diffusion, codec, cfg


@torch.no_grad()
def sample(ckpt, n, seed=0, steps=None, return_tokens=False, device=None, project=None):
    net, diffusion, codec, cfg = load(ckpt, device) if not isinstance(ckpt, tuple) else ckpt
    steps = steps or int(cfg.diffusion.get("sample_steps", 100))
    clip = None
    if cfg.diffusion.get("clip_x0", False):
        from .data import make_datasets
        _, tr, _, _ = make_datasets(cfg)
        clip = clip_box_of(cfg, codec, tr)
    tok = sample_tokens(net, diffusion, codec, n, steps, seed, clip=clip, project=project)
    p = codec.decode(torch.nan_to_num(tok))
    return (p, tok) if return_tokens else p


def preview(ckpt, n=16, png=None, seed=0):
    from .viz import plot_assemblies
    p = sample(ckpt, n, seed)
    png = png or (Path(ckpt) if Path(ckpt).is_dir() else Path(ckpt).parent) / "preview.png"
    plot_assemblies(p, png, ncols=int(math.ceil(math.sqrt(n))), title=f"{n} EMA samples")
    return png
