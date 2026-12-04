"""Benchmark the flex-diffusion training step: the original loop vs. faster variants, on the GPU it runs on.

Colab, after the usual setup cell (cwd = flex-diffusion/):
    !python tools/bench_speed.py                       # ~2-4 min on a T4
    !python tools/bench_speed.py --variants baseline,graph --batch 64 256
    !python tools/bench_speed.py --save-dir /content/drive/MyDrive/mvp-cache/tmp   # also time a ckpt write to Drive
    !python tools/bench_speed.py --variants baseline,train_graph --from-train configs/chair.yaml   # + real train.run

Data are random (3318, 16, 23) tokens: step time does not depend on the values. Model and diffusion are the real
chair.yaml ones (UNet1D in_ch 23, base 64, mults 1-2-4, n_res 2, attn 1-2, heads 4, dropout 0.1, GN head; T=1000
linear).

Variants (each adds to the previous one unless noted):
  baseline   the original train.run() loop, reproduced inline as it was: fp16 autocast + GradScaler, default Adam,
             Python-loop EMA, q_sample's per-step CPU->GPU copy of the float64 abar table (diffusion._g),
             loss.item() every step, ragged last batch (52 steps). (train.fast: false is this loop with the new
             _foreach EMA.update and the cached device abar, numerically identical)
  nosync     no host syncs: abar lives on the GPU, loss summed on the GPU and read once per epoch; fused Adam;
             EMA via _foreach calls; drop_last (51 full batches); AMP kept (fp16 + GradScaler)
  fp32       nosync without AMP (fp32): removes the cast kernels; at this size fp16 rarely pays on a T4
  compile    fp32 + torch.compile(net)
  graph      fp32, the WHOLE step (t, noise, fwd, bwd, clip, Adam, EMA) captured once as a CUDA graph and replayed
  compile_graph  compile + graph
  train_fast     the production class flex_diffusion.train.FastStep, eager (what train.fast: true runs on CPU, or on
                 CUDA with cuda_graph: false)
  train_graph    flex_diffusion.train.FastStep with its CUDA graph (what configs/chair.yaml runs on a T4)

--from-train CFG additionally times the real train.run() on CFG's data (e.g. configs/chair.yaml on Colab, after
01_prepare), for each of --train-variants (original = train.fast false, fast = fast without graph, graph = fast +
cuda_graph), with --train-epochs epochs each, into a throw-away runs_dir (validation / sampling / checkpoints only at
the last epoch; deleted afterwards). s/epoch is read from the run's timing.jsonl (train_s = optimisation loop only);
the first epoch (capture / warm-up) is dropped. --train-overrides adds dotlist overrides (e.g. data.limit_train=200).
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # flex-diffusion/
from flex_diffusion.diffusion import EMA, GaussianDiffusion, _g      # noqa: E402
from flex_diffusion.unet1d import UNet1D, n_params                   # noqa: E402

N_TRAIN, K, D, EPOCHS = 3318, 16, 23, 4000
MODEL = dict(in_ch=D, base=64, mults=(1, 2, 4), n_res=2, attn_levels=(1, 2), heads=4, dropout=0.1, t_dim=256,
             t_emb=64, head_norm=True)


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


# ----------------------------------------------------------------------------- baseline (= the original train.run)
@torch.no_grad()
def loop_ema_update(ema, net):
    """The original EMA.update: a Python loop of mul_/add_ per parameter (EMA.update now uses _foreach calls)."""
    ema.n += 1
    d = min(ema.decay, (1 + ema.n) / (10 + ema.n)) if ema.warmup else ema.decay
    for pe, p in zip(ema.model.parameters(), net.parameters()):
        pe.mul_(d).add_(p.detach(), alpha=1 - d)


def old_loss(diff, net, x0):
    """diffusion.loss as it was: q_sample copied the float64 CPU abar table to the GPU on every call (_g)."""
    t = torch.randint(0, diff.T, (x0.shape[0],), device=x0.device)
    noise = torch.randn_like(x0)
    ab = _g(diff.sch.abar, t, x0)
    out = net(ab.sqrt() * x0 + (1 - ab).sqrt() * noise, t).float()
    return ((out - noise.float()) ** 2).mean()


def bench_baseline(dev, B, epochs, tr):
    net = UNet1D(**MODEL).to(dev)
    diff = GaussianDiffusion()
    ema = EMA(net, 0.9999, warmup=True)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    times, losses = [], []
    n = tr.shape[0]
    nb = -(-n // B)
    for ep in range(epochs):
        sync(dev); t0 = time.perf_counter()
        g = torch.Generator().manual_seed(ep)
        perm = torch.randperm(n, generator=g).to(dev)
        tot = 0.0
        for i in range(nb):
            x0 = tr[perm[i * B:(i + 1) * B]]
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = old_loss(diff, net, x0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            loop_ema_update(ema, net)
            tot += loss.item()
        sync(dev); times.append(time.perf_counter() - t0); losses.append(tot / nb)
    return times, losses, nb


# ----------------------------------------------------------------------------- optimised step (stand-alone)
class BenchStep:
    """Sync-free training step written out by hand (independent of train.FastStep). Same maths as train.run():
    uniform t, eps-MSE over all K x D, grad clip 1.0, Adam 1e-4, EMA 0.9999 with warmup min(d, (1+n)/(10+n))."""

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
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-4, fused=(dev == "cuda") or None, capturable=graph)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.p_net = list(self.net.parameters())
        self.p_ema = list(self.ema.model.parameters())
        self.decay = torch.zeros((), device=dev)
        self.one_m = torch.zeros((), device=dev)
        self.loss_sum = torch.zeros((), device=dev)
        self.x0 = torch.zeros(B, K, D, device=dev)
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
        torch._foreach_mul_(self.p_ema, self.decay)
        torch._foreach_add_(self.p_ema, torch._foreach_mul(self.p_net, self.one_m))
        self.loss_sum += loss.detach()

    def _set_decay(self):
        self.n += 1
        d = min(0.9999, (1 + self.n) / (10 + self.n))
        self.decay.fill_(d); self.one_m.fill_(1 - d)

    def capture(self):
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


def _epochs(fs_step, loss_sum, dev, B, epochs, tr):
    nb = tr.shape[0] // B                                     # drop_last
    times, losses = [], []
    for ep in range(epochs):
        sync(dev); t0 = time.perf_counter()
        g = torch.Generator().manual_seed(ep)
        xs = tr[torch.randperm(tr.shape[0], generator=g).to(dev)]
        loss_sum.zero_()
        for i in range(nb):
            fs_step(xs[i * B:(i + 1) * B])
        losses.append(float(loss_sum) / nb)                   # one sync per epoch
        sync(dev); times.append(time.perf_counter() - t0)
    return times, losses, nb


def bench_fast(dev, B, epochs, tr, amp, compile_net, graph):
    fs = BenchStep(dev, B, amp, compile_net, graph)
    sync(dev); tw = time.perf_counter()
    if graph:
        fs.x0.copy_(tr[:B]); fs.capture()
    else:
        for i in range(3):
            fs.step(tr[i * B:(i + 1) * B])
    sync(dev); warm = time.perf_counter() - tw
    return (*_epochs(fs.step, fs.loss_sum, dev, B, epochs, tr), warm)


# ----------------------------------------------------------------------------- production FastStep
def bench_trainstep(dev, B, epochs, tr, graph):
    from flex_diffusion.train import FastStep
    net = UNet1D(**MODEL).to(dev)
    diff = GaussianDiffusion()
    ema = EMA(net, 0.9999, warmup=True)
    cuda = dev == "cuda"
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, fused=cuda or None, capturable=graph)
    msgs = []
    fs = FastStep(net, net, diff, ema, opt, torch.amp.GradScaler("cuda", enabled=False), (B, K, D), dev, 1.0, False,
                  graph, log=msgs.append)
    net.train()
    sync(dev); tw = time.perf_counter()
    for i in range(3):                                        # warm-up (+ capture for graph); real steps
        fs.step(tr[i * B:(i + 1) * B])
    sync(dev); warm = time.perf_counter() - tw
    for m in msgs:
        print("   ", m)
    if graph and fs.graph is None:
        raise RuntimeError(f"capture fell back to eager: {fs.capture_error}")
    return (*_epochs(fs.step, fs.loss_sum, dev, B, epochs, tr), warm)


def bench_from_train(cfg_path, variants, epochs, extra):
    """Time the real train.run() (real data from the config) for each variant; returns table rows."""
    import json
    import shutil
    import tempfile
    from flex_diffusion import train
    flags = {"original": ["train.fast=false"], "fast": ["train.fast=true", "train.cuda_graph=false"],
             "graph": ["train.fast=true", "train.cuda_graph=true"]}
    rows = []
    for v in variants:
        tmp = Path(tempfile.mkdtemp(prefix="bench_train_"))
        big = 10 ** 6
        ov = flags[v] + [f"paths.runs_dir={tmp}", f"train.run_name=bench_{v}", f"train.epochs={epochs}",
                         "train.resume=false", f"train.val_every={big}", f"train.sample_every={big}",
                         "train.n_samples=4", f"train.ckpt_every={big}", f"train.ckpt_last_every={big}",
                         "train.local_ckpt_dir=null", "train.max_steps=null"] + list(extra)
        logs = []
        try:
            rd = train.run(cfg_path, ov, log=logs.append)
            recs = [json.loads(line) for line in open(Path(rd) / "timing.jsonl")]
            ts = [r["train_s"] for r in recs[1:]] or [recs[0]["train_s"]]
            ep_s, nb = sum(ts) / len(ts), recs[-1]["steps"]
            note = [m for m in logs if "WARNING" in m or "captured" in m]
            print(f"[from-train {v:8s}] {1000 * ep_s / nb:7.2f} ms/step  {ep_s:6.3f} s/epoch ({nb} steps) -> "
                  f"{ep_s * EPOCHS / 3600:5.2f} h / {EPOCHS} ep  {' | '.join(note)}", flush=True)
            rows.append((f"train.run {v}", nb, ep_s))
        except Exception as e:                                       # keep going if one variant fails
            print(f"[from-train {v}] FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return rows


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="baseline,nosync,fp32,compile,graph,compile_graph,train_fast,train_graph")
    ap.add_argument("--batch", type=int, nargs="+", default=[64])
    ap.add_argument("--epochs", type=int, default=6, help="timed epochs per variant (first one dropped)")
    ap.add_argument("--n-train", type=int, default=N_TRAIN, help="random tokens per epoch (CPU smoke: fewer)")
    ap.add_argument("--save-dir", default=None, help="time one torch.save of a chair.yaml-sized last.pt here")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--from-train", default=None, metavar="CFG",
                    help="also time the real train.run() on CFG's data (e.g. configs/chair.yaml)")
    ap.add_argument("--train-variants", default="original,fast,graph")
    ap.add_argument("--train-epochs", type=int, default=4)
    ap.add_argument("--train-overrides", nargs="*", default=[], help="extra dotlist overrides for --from-train")
    a = ap.parse_args()
    dev = a.device
    torch.manual_seed(0)
    gpu = torch.cuda.get_device_name() if dev == "cuda" else "-"
    print(f"torch {torch.__version__} | GPU {gpu} | CPU {cpu_name()}")
    print(f"UNet1D {n_params(UNet1D(**MODEL)) / 1e6:.2f}M params | data ({a.n_train},{K},{D}) | {EPOCHS} epochs "
          "projected")
    tr = torch.randn(a.n_train, K, D, device=dev)
    flags = {"nosync": (True, False, False), "fp32": (False, False, False), "compile": (False, True, False),
             "graph": (False, False, True), "compile_graph": (False, True, True)}
    rows, base_ms = [], {}
    for B in a.batch:
        for v in a.variants.split(","):
            if v in ("graph", "compile_graph", "train_graph") and dev != "cuda":
                print(f"[{v} B={B}] skipped (needs CUDA)")
                continue
            if dev == "cuda":
                torch.cuda.empty_cache()
            try:
                if v == "baseline":
                    times, losses, nb = bench_baseline(dev, B, a.epochs, tr)
                    warm = 0.0
                elif v in ("train_fast", "train_graph"):
                    times, losses, nb, warm = bench_trainstep(dev, B, a.epochs, tr, v == "train_graph")
                else:
                    times, losses, nb, warm = bench_fast(dev, B, a.epochs, tr, *flags[v])
            except Exception as e:                                  # keep going if one variant fails
                print(f"[{v} B={B}] FAILED: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
                continue
            ep_s = sum(times[1:]) / max(len(times) - 1, 1)
            ms = 1000 * ep_s / nb
            if v == "baseline":
                base_ms[B] = ms
            ref = base_ms.get(B)
            hours = ep_s * EPOCHS / 3600 * (N_TRAIN / a.n_train)
            rows.append((v, B, nb, ms, ep_s, hours, (ref / ms) if ref else float("nan"), warm, losses[-1]))
            print(f"[{v:13s} B={B:4d}] {ms:7.2f} ms/step  {ep_s:6.3f} s/epoch  -> {hours:5.2f} h / {EPOCHS} ep"
                  f"  (warm-up {warm:5.1f}s, loss {losses[-1]:.3f})", flush=True)
    print("\n| variant | batch | steps/ep | ms/step | s/epoch | h per 4000 ep (3318 chairs) | speed-up vs baseline |")
    print("|---|---|---|---|---|---|---|")
    for v, B, nb, ms, ep_s, h, sp, warm, loss in rows:
        print(f"| {v} | {B} | {nb} | {ms:.2f} | {ep_s:.3f} | {h:.2f} | {sp:.1f}x |")
    if a.from_train:
        print()
        for v, nb, ep_s in bench_from_train(a.from_train, a.train_variants.split(","), a.train_epochs,
                                            a.train_overrides):
            print(f"| {v} | {nb} steps/ep | {ep_s:.3f} s/epoch | {ep_s * EPOCHS / 3600:.2f} h per {EPOCHS} ep |")
    if a.save_dir:
        net = UNet1D(**MODEL)
        sd = lambda: {k: v.clone() for k, v in net.state_dict().items()}       # noqa: E731 - distinct storages
        ck = {"net": sd(), "ema": {"model": sd()}, "opt": {"m": sd(), "v": sd()}}  # (shared ones are saved once)
        p = Path(a.save_dir) / "bench_ckpt.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        torch.save(ck, p)
        if hasattr(os, "sync"):
            os.sync()
        dt = time.perf_counter() - t0
        mb = p.stat().st_size / 1e6
        print(f"\nckpt write {mb:.0f} MB to {a.save_dir}: {dt:.1f}s -> chair.yaml writes 160 last.pt (ckpt_last_every 25) "
              f"+ 16 half-size epoch_*.pt (ckpt_every 250): ~{168 * dt / 60:.1f} min if written in the loop "
              "(local_ckpt_dir moves the Drive copy to a background thread)")
        p.unlink()


if __name__ == "__main__":
    main()
