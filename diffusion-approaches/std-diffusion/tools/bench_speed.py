"""Benchmark the std-diffusion training step: current loop vs. faster variants, on the GPU it runs on.

Colab, after the usual setup cell (cwd = diffusion-approaches/std-diffusion/):
    !python tools/bench_speed.py                       # ~2-4 min on a T4
    !python tools/bench_speed.py --variants baseline,graph --batch 64 256
    !python tools/bench_speed.py --save-dir /content/drive/MyDrive/mvp-cache/tmp   # also time a ckpt write to Drive
    !python tools/bench_speed.py --variants baseline,train_graph --from-train configs/chair.yaml   # + real train.run

Data are random (3318, 16, 15) tokens: step time does not depend on the values. Model and diffusion are the real
chair.yaml ones (UNet1D base 64, mults 1-2-4, n_res 2, attn 1-2, dropout 0.1; T=1000 linear).

Variants (each adds to the previous one unless noted):
  baseline   the original train.run() loop: fp16 autocast + GradScaler, Adam (default), python-loop EMA,
             q_sample's t.cpu() and float(loss) every step (3 host syncs/step), ragged last batch
             (reproduced here as it was; train.fast: false is this loop with the new _foreach EMA.update and
             the sync-free q_sample, numerically identical)
  nosync     no host syncs: abar lives on the GPU, loss summed on the GPU and read once per epoch; fused Adam;
             EMA via one _foreach_ call; drop_last (51 full batches); AMP kept (fp16 + GradScaler, sync-free with fused Adam)
  fp32       nosync without AMP (fp32): removes ~300 cast kernels/step; at this size fp16 rarely pays on a T4
  compile    fp32 + torch.compile(net): Inductor fuses GroupNorm/SiLU/add chains -> far fewer kernels
  graph      fp32, the WHOLE step (noise, t, fwd, bwd, clip, Adam, EMA) captured once as a CUDA graph and replayed
             -> one launch per step instead of ~2,000
  compile_graph  compile + graph
  train_fast     the production class std_diffusion.train.FastStep, eager (what train.fast: true runs on CPU, or
                 on CUDA with cuda_graph: false)
  train_graph    std_diffusion.train.FastStep with its CUDA graph (what configs/chair.yaml runs on a T4)

--from-train CFG additionally times the real train.run() on CFG's data (e.g. configs/chair.yaml on Colab), for each
of --train-variants (original = train.fast false, fast = fast without graph, graph = fast + cuda_graph), with
--train-epochs epochs each, into a throw-away run dir (no validation, no sampling, no checkpoints kept). s/epoch is
read from the run's timing.jsonl (train_s = optimisation loop only); the first epoch (capture / warm-up) is dropped.
"""
from __future__ import annotations

import argparse
import math
import os
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # diffusion-approaches/std-diffusion/
from std_diffusion.diffusion import EMA, GaussianDiffusion           # noqa: E402
from std_diffusion.unet1d import UNet1D, n_params                    # noqa: E402

N_TRAIN, K, D, EPOCHS = 3318, 16, 15, 4000
MODEL = dict(in_ch=D, base=64, mults=(1, 2, 4), n_res=2, attn_levels=(1, 2), heads=4, dropout=0.1)


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip() + f" x{os.cpu_count()}"
    except OSError:
        pass
    return platform.processor() or platform.machine()


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------- baseline (= train.run today)
@torch.no_grad()
def loop_ema_update(ema, net):
    """The original EMA.update: a Python loop of mul_/add_ per parameter (kept here so 'baseline' stays the
    original loop; EMA.update now uses two _foreach calls)."""
    ema.n += 1
    d = min(ema.decay, (1 + ema.n) / (10 + ema.n)) if ema.warmup else ema.decay
    for pe, p in zip(ema.model.parameters(), net.parameters()):
        pe.mul_(d).add_(p.detach(), alpha=1 - d)


def old_loss(diff, net, x0):
    """diffusion.loss as it was: q_sample indexed the float64 CPU abar with t.cpu() (a host sync per step)."""
    t = torch.randint(0, diff.T, (x0.shape[0],), device=x0.device)
    noise = torch.randn_like(x0)
    ab = diff.abar_at(t.cpu()).to(x0.device, torch.float32).reshape(-1, 1, 1)
    eps = net(ab.sqrt() * x0 + (1 - ab).sqrt() * noise, t)
    return ((eps.float() - noise.float()) ** 2).mean()


def bench_baseline(dev, B, epochs, tr):
    net = UNet1D(**MODEL).to(dev)
    diff = GaussianDiffusion()
    ema = EMA(net, 0.9999, warmup=True)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    times, losses = [], []
    for ep in range(epochs):
        sync(dev); t0 = time.perf_counter()
        perm = torch.randperm(tr.shape[0], device=dev)
        tot, nb = 0.0, 0
        for s in range(0, tr.shape[0], B):
            x0 = tr[perm[s:s + B]]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = old_loss(diff, net, x0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            loop_ema_update(ema, net)
            tot += float(loss.detach()); nb += 1
        sync(dev); times.append(time.perf_counter() - t0); losses.append(tot / nb)
    return times, losses, nb


# ----------------------------------------------------------------------------- optimised step
class FastStep:
    """Sync-free training step. Same maths as train.run(): uniform t, eps-MSE over all K x D, grad clip 1.0,
    Adam 1e-4, EMA 0.9999 with warmup min(d, (1+n)/(10+n))."""

    def __init__(self, dev, B, amp, compile_net, graph):
        self.dev, self.B, self.graph = dev, B, graph
        self.amp = amp and dev == "cuda" and not graph
        self.net = UNet1D(**MODEL).to(dev)
        self.ema = EMA(self.net, 0.9999, warmup=True)
        assert not list(self.net.buffers()), "EMA here skips buffer copies; UNet1D has none"
        self.fwd = torch.compile(self.net) if compile_net else self.net
        abar = GaussianDiffusion().abar.to(dev, torch.float32)
        self.sqrt_ab, self.sqrt_1mab = abar.sqrt(), (1 - abar).sqrt()
        self.T = abar.numel()
        fused = dev == "cuda"
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-4, fused=fused or None,
                                    capturable=graph)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.p_net = list(self.net.parameters())
        self.p_ema = list(self.ema.model.parameters())
        self.decay = torch.zeros((), device=dev)            # device scalar: graph-safe EMA warmup
        self.one_m = torch.zeros((), device=dev)
        self.loss_sum = torch.zeros((), device=dev)
        self.x0 = torch.zeros(B, K, D, device=dev)          # static input buffer (graph)
        self.n = 0
        self.g = None

    def _body(self):
        x0 = self.x0
        t = torch.randint(0, self.T, (self.B,), device=self.dev)
        noise = torch.randn_like(x0)
        xt = self.sqrt_ab[t][:, None, None] * x0 + self.sqrt_1mab[t][:, None, None] * noise
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            eps = self.fwd(xt, t)
        loss = ((eps.float() - noise) ** 2).mean()
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.p_net, 1.0, foreach=True)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=not self.graph)
        torch._foreach_mul_(self.p_ema, self.decay)                          # ema = d*ema + (1-d)*p
        torch._foreach_add_(self.p_ema, torch._foreach_mul(self.p_net, self.one_m))
        self.loss_sum += loss.detach()

    def _set_decay(self):
        self.n += 1
        d = min(0.9999, (1 + self.n) / (10 + self.n))
        self.decay.fill_(d); self.one_m.fill_(1 - d)                         # tiny async fills, no sync

    def capture(self):
        """Warm up on a side stream, then capture one full step (PyTorch 'whole network capture' recipe)."""
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._set_decay(); self._body()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g):
            self._body()

    def step(self, x0):
        self.x0.copy_(x0)
        self._set_decay()
        if self.g is not None:
            self.g.replay()
        else:
            self._body()


def bench_fast(dev, B, epochs, tr, amp, compile_net, graph):
    fs = FastStep(dev, B, amp, compile_net, graph)
    nb = tr.shape[0] // B                                     # drop_last
    # warm-up (compile / capture) is excluded from the timed epochs, but reported
    sync(dev); tw = time.perf_counter()
    if graph:
        tr_fill = tr[:B]; fs.x0.copy_(tr_fill); fs.capture()
    else:
        for i in range(3):
            fs.step(tr[i * B:(i + 1) * B])
    sync(dev); warm = time.perf_counter() - tw
    times, losses = [], []
    for ep in range(epochs):
        sync(dev); t0 = time.perf_counter()
        perm = torch.randperm(tr.shape[0], device=dev)
        fs.loss_sum.zero_()
        for s in range(nb):
            fs.step(tr[perm[s * B:(s + 1) * B]])
        losses.append(float(fs.loss_sum) / nb)              # one sync per epoch
        sync(dev); times.append(time.perf_counter() - t0)
    return times, losses, nb, warm


# ----------------------------------------------------------------------------- production FastStep
def bench_trainstep(dev, B, epochs, tr, graph):
    from std_diffusion.train import FastStep as TrainFastStep
    net = UNet1D(**MODEL).to(dev)
    diff = GaussianDiffusion()
    ema = EMA(net, 0.9999, warmup=True)
    cuda = dev == "cuda"
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, fused=cuda or None, capturable=graph)
    msgs = []
    fs = TrainFastStep(net, net, diff, ema, opt, torch.amp.GradScaler("cuda", enabled=False), (B, K, D), dev,
                       1.0, False, graph, log=msgs.append)
    nb = tr.shape[0] // B
    sync(dev); tw = time.perf_counter()
    for i in range(3):                                          # warm-up (+ capture for graph); real steps
        fs.step(tr[i * B:(i + 1) * B])
    sync(dev); warm = time.perf_counter() - tw
    for m in msgs:
        print("   ", m)
    if graph and fs.graph is None:
        raise RuntimeError(f"capture fell back to eager: {fs.capture_error}")
    times, losses = [], []
    for ep in range(epochs):
        sync(dev); t0 = time.perf_counter()
        xs = tr[torch.randperm(tr.shape[0], device=dev)]
        fs.loss_sum.zero_()
        for s in range(nb):
            fs.step(xs[s * B:(s + 1) * B])
        losses.append(float(fs.loss_sum) / nb)
        sync(dev); times.append(time.perf_counter() - t0)
    return times, losses, nb, warm


def bench_from_train(cfg_path, variants, epochs, dev):
    """Time the real train.run() (real data from the config) for each variant; returns table rows."""
    import json
    import shutil
    import tempfile
    from std_diffusion import train
    flags = {"original": ["train.fast=false"], "fast": ["train.fast=true", "train.cuda_graph=false"],
             "graph": ["train.fast=true", "train.cuda_graph=true"]}
    rows = []
    for v in variants:
        tmp = Path(tempfile.mkdtemp(prefix="bench_train_"))
        ov = flags[v] + [f"out_root={tmp}", f"run_name=bench_{v}", f"train.epochs={epochs}", "train.resume=false",
                         "train.val_every=1000000", "train.sample_every=1000000", "train.n_eval_samples=0",
                         "train.ckpt_every=1000000", "train.last_every=1000000", "train.local_ckpt_dir=null",
                         "train.log_every=1", f"train.device={dev}"]
        logs = []
        try:
            rd = train.run(cfg_path, ov, log=logs.append)
            recs = [json.loads(l) for l in open(rd / "timing.jsonl")]
            ts = [r["train_s"] for r in recs[1:]] or [recs[0]["train_s"]]
            ep_s, nb = sum(ts) / len(ts), recs[-1]["steps"]
            warn = [m for m in logs if "WARNING" in m or "captured" in m]
            print(f"[from-train {v:8s}] {1000 * ep_s / nb:7.2f} ms/step  {ep_s:6.3f} s/epoch ({nb} steps) -> "
                  f"{ep_s * EPOCHS / 3600:5.2f} h / {EPOCHS} ep  {' | '.join(warn)}", flush=True)
            rows.append((f"train.run {v}", nb, ep_s))
        except Exception as e:                                       # keep going if one variant fails
            print(f"[from-train {v}] FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return rows


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="baseline,nosync,fp32,compile,graph,compile_graph,train_fast,train_graph")
    ap.add_argument("--batch", type=int, nargs="+", default=[64])
    ap.add_argument("--epochs", type=int, default=6, help="timed epochs per variant (first one dropped)")
    ap.add_argument("--save-dir", default=None, help="time one torch.save of a chair.yaml-sized last.pt here")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--from-train", default=None, metavar="CFG",
                    help="also time the real train.run() on CFG's data (e.g. configs/chair.yaml)")
    ap.add_argument("--train-variants", default="original,fast,graph")
    ap.add_argument("--train-epochs", type=int, default=4)
    a = ap.parse_args()
    dev = a.device
    torch.manual_seed(0)
    gpu = torch.cuda.get_device_name() if dev == "cuda" else "-"
    print(f"torch {torch.__version__} | GPU {gpu} | CPU {cpu_name()}")
    print(f"UNet1D {n_params(UNet1D(**MODEL)) / 1e6:.2f}M params | data ({N_TRAIN},{K},{D}) | {EPOCHS} epochs projected")
    tr = torch.randn(N_TRAIN, K, D, device=dev)
    flags = {"nosync": (True, False, False), "fp32": (False, False, False), "compile": (False, True, False),
             "graph": (False, False, True), "compile_graph": (False, True, True)}
    rows, base_ms = [], {}
    for B in a.batch:
        for v in a.variants.split(","):
            if v in ("graph", "compile_graph", "train_graph") and dev != "cuda":
                continue
            torch.cuda.empty_cache() if dev == "cuda" else None
            try:
                if v == "baseline":
                    times, losses, nb = bench_baseline(dev, B, a.epochs, tr); warm = 0.0
                elif v in ("train_fast", "train_graph"):
                    times, losses, nb, warm = bench_trainstep(dev, B, a.epochs, tr, v == "train_graph")
                else:
                    times, losses, nb, warm = bench_fast(dev, B, a.epochs, tr, *flags[v])
            except Exception as e:                                  # keep going if one variant fails
                print(f"[{v} B={B}] FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200]}")
                continue
            ep_s = sum(times[1:]) / max(len(times) - 1, 1)
            ms = 1000 * ep_s / nb
            base_ms.setdefault(B, ms if v == "baseline" else None)
            ref = base_ms.get(B)
            hours = ep_s * EPOCHS / 3600
            rows.append((v, B, nb, ms, ep_s, hours, (ref / ms) if ref else float("nan"), warm, losses[-1]))
            print(f"[{v:13s} B={B:4d}] {ms:7.2f} ms/step  {ep_s:6.3f} s/epoch  -> {hours:5.2f} h / {EPOCHS} ep"
                  f"  (warm-up {warm:5.1f}s, loss {losses[-1]:.3f})", flush=True)
    print("\n| variant | batch | steps/ep | ms/step | s/epoch | h per 4000 ep | speed-up vs baseline (same batch) |")
    print("|---|---|---|---|---|---|---|")
    for v, B, nb, ms, ep_s, h, sp, warm, l in rows:
        print(f"| {v} | {B} | {nb} | {ms:.2f} | {ep_s:.3f} | {h:.2f} | {sp:.1f}x |")
    if a.from_train:
        print()
        for v, nb, ep_s in bench_from_train(a.from_train, a.train_variants.split(","), a.train_epochs, dev):
            print(f"| {v} | {nb} steps/ep | {ep_s:.3f} s/epoch | {ep_s * EPOCHS / 3600:.2f} h per {EPOCHS} ep |")
    if a.save_dir:
        net = UNet1D(**MODEL); sd = {k: v.clone() for k, v in net.state_dict().items()}
        ck = {"net": sd, "ema": sd, "opt": {"m": sd, "v": sd}}
        p = Path(a.save_dir) / "bench_ckpt.pt"; p.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter(); torch.save(ck, p); os.sync() if hasattr(os, "sync") else None
        dt = time.perf_counter() - t0
        mb = p.stat().st_size / 1e6
        print(f"\nckpt write {mb:.0f} MB to {a.save_dir}: {dt:.1f}s -> chair.yaml writes 176 of them "
              f"(last_every 25 + ckpt_every 250): ~{176 * dt / 60:.1f} min")
        p.unlink()


if __name__ == "__main__":
    main()
