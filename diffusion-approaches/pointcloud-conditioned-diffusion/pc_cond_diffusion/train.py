"""Training loop: the team's train cache (pre-drawn partial views + pseudo-GT, as the other approaches) -> tokens
-> v-loss with CFG dropout; AdamW + warmup + cosine, AMP fp16 + GradScaler on CUDA, EMA, periodic val loss on the
team's val cache, checkpoints with resume.

    run_dir = train.run('configs/smoke.yaml')
    train.run('configs/chair.yaml', out='/content/drive/MyDrive/mvp-cache/pccd/runs/chair_v1', resume=True)
"""
import json
import math
import os
import time
from contextlib import nullcontext

import torch

from . import get_device, load_config, resolve
from . import data as D
from . import tokens as T
from .diffusion import EMA, Diffusion, channel_weights
from .model import build_model, count_params


# =========================================================================== checkpoints
def _atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, str(path))


def load_checkpoint(path, device=None, use_ema=True, cfg_override=None, point_encoder=None):
    """-> (net, diffusion, codec, cfg, ckpt). Works with last.pt (model + ema) and ema_<step>.pt."""
    from omegaconf import OmegaConf
    device = get_device(device)
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ck["cfg"])
    if cfg_override is not None:
        over = cfg_override if not isinstance(cfg_override, (str, os.PathLike)) else load_config(cfg_override)
        if "sample" in over:
            cfg.sample = OmegaConf.merge(cfg.get("sample", {}), over.sample)
    net = build_model(cfg.model, load_pretrained=False, point_encoder=point_encoder)
    sd = ck["ema"]["model"] if (use_ema and "ema" in ck) else ck["model"]
    net.load_state_dict(sd)
    net.to(device).eval()
    dcfg = cfg.diffusion
    diff = Diffusion(int(dcfg.T), dcfg.schedule, dcfg.param)
    codec = T.TokenCodec.from_state_dict(ck["codec"])
    return net, diff, codec, cfg, ck


# =========================================================================== helpers
def _lr_lambda(warmup, total, min_frac):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * p))
    return f


def _log(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _make_source(cfg, device):
    """The team's training cache (data.train_cache) as device tensors: random (object, view) pairs per batch."""
    dc = cfg.data
    return D.CacheBatches(resolve(dc.train_cache), None, device, limit=dc.get("limit"),
                          pgt_npz=dc.get("pgt_train_npz"))


def _get_codec(cfg, source):
    """data.codec if it exists, else fitted on every (object, view) of the training cache and saved there."""
    dc = cfg.data
    path = resolve(dc.codec) if dc.get("codec") else None
    if path is not None and os.path.exists(str(path)):
        codec = T.TokenCodec.load(path)
        print(f"codec loaded from {path}")
        return codec
    print("fitting codec on the training cache (data.codec missing) ...")
    return D.fit_codec(source, save=path, spread=dc.get("codec_spread", "mad_wstd"))


def _val_set(cfg, codec, source, device):
    """View 0 of the first n_val objects of the team's val cache (data.val_cache)."""
    dc = cfg.data
    cb = D.CacheBatches(resolve(dc.val_cache), codec, device, limit=int(dc.get("n_val", 256)),
                        pgt_npz=dc.get("pgt_val_npz"), view=0)
    pts, x0 = cb.tensors()
    return pts, x0, "val_cache"


@torch.no_grad()
def _validate(net, diff, pts, x0, tcfg, bs=128, seed=0, amp=False):
    """Val loss with fixed t / noise / CFG-drop draws (same as training: p_uncond applied)."""
    dev = x0.device
    state = torch.random.get_rng_state()
    cstate = torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None
    torch.manual_seed(seed)
    tot, n, logs_acc = 0.0, 0, {}
    for s in range(0, len(x0), bs):
        ctx = torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext()
        with ctx:
            loss, logs, _, _ = diff.loss(net, x0[s:s + bs], {"points": pts[s:s + bs]}, p_uncond=0.0,
                                         w_ch=channel_weights(float(tcfg.w_exist)),
                                         inactive_w=float(tcfg.inactive_w))
        m = len(x0[s:s + bs])
        tot += loss.item() * m; n += m
        for k, v in logs.items():
            logs_acc[k] = logs_acc.get(k, 0.0) + v * m
    torch.random.set_rng_state(state)
    if cstate is not None:
        torch.cuda.set_rng_state(cstate, dev)
    return {f"val_{k}": v / n for k, v in logs_acc.items()}


def _train_subset(codec, source, n, device):
    """Fixed training objects (view 0) scored like the validation set (fixed t, noise): the 'train' curve."""
    pts, p = source.get(torch.arange(min(n, len(source)), device=device))
    return pts, codec.encode(p)


def plot_loss_curve(log_path, out_png, steps_per_epoch, show=True):
    """Loss against epochs from log.jsonl: the training and validation sets scored the same way by the current
    (non-EMA) model ('curve' records), plus the running loss of the training batches ('train' records, which
    include the 15% condition drop). Saves out_png; shows it inline when run in a notebook."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = [json.loads(l) for l in open(log_path)]
    tr = [r for r in recs if r["type"] == "train"]
    cv = [r for r in recs if r["type"] == "curve"]
    fig, ax = plt.subplots(figsize=(7, 4))
    if tr:
        ax.plot([r["step"] / steps_per_epoch for r in tr], [r["loss"] for r in tr], color="0.75", lw=1,
                label="training batches (running)")
    if cv:
        ep = [r["step"] / steps_per_epoch for r in cv]
        ax.plot(ep, [r["train_loss"] for r in cv], "o-", color="#1f77b4", label="train set (fixed views)")
        ax.plot(ep, [r["val_loss"] for r in cv], "o-", color="#d62728", label=f"val set ({cv[-1].get('set', 'val')})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("v-loss")
    ax.set_title(f"{os.path.basename(os.path.dirname(str(log_path)))}: loss (epoch "
                 f"{(cv or tr)[-1]['step'] / steps_per_epoch:.0f})" if (cv or tr) else "loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=120)
    if show:
        try:
            from IPython import get_ipython
            if get_ipython() is not None:
                from IPython.display import display
                display(fig)
        except ImportError:
            pass
    plt.close(fig)
    return str(out_png)


# =========================================================================== run
def run(cfg_path, out=None, resume=True, max_steps=None, **overrides):
    """Train with config `cfg_path` (+ overrides, `__` for nesting, e.g. train__steps=100). Returns run_dir."""
    from omegaconf import OmegaConf
    cfg = load_config(cfg_path, **overrides)
    run_dir = str(resolve(out or cfg.train.out_dir))
    os.makedirs(run_dir, exist_ok=True)
    tc, device = cfg.train, get_device(cfg.get("device"))
    amp = bool(tc.amp) and device.startswith("cuda")
    torch.manual_seed(int(tc.seed))
    source = _make_source(cfg, device)
    codec = _get_codec(cfg, source)
    net = build_model(cfg.model).to(device)
    diff = Diffusion(int(cfg.diffusion.T), cfg.diffusion.schedule, cfg.diffusion.param)
    print(f"model: {count_params(net)}  device={device} amp={amp}  data={cfg.data.train_cache} ({len(source)} objects x {source.V} views)")

    enc = net.cond.points
    ft = cfg.model.encoder.kind == "pvcnn_ft"
    enc_params = list(enc.feat.parameters())
    # the reader's SuperFlex-pretrained weights get their own group at reader_lr_mult x lr (or stay frozen with
    # model.cond.freeze_reader). Its new parts (norm, projection, null notes) train at the full lr with the rest.
    reader = net.cond.reader
    reader_params = [p for p in reader.pretrained_parameters() if p.requires_grad]
    skip_ids = {id(p) for p in enc_params} | {id(p) for p in reader_params}
    main = [p for p in net.parameters() if id(p) not in skip_ids and p.requires_grad]
    groups = [{"params": main, "lr": float(tc.lr)}]
    if ft and enc_params:
        groups.append({"params": enc_params, "lr": float(tc.lr) * float(cfg.model.encoder.lr_mult)})
    reader_gi = None
    if reader_params:
        reader_gi = len(groups)
        mult = float((cfg.model.get("cond", {}) or {}).get("reader_lr_mult", 0.1))
        groups.append({"params": reader_params, "lr": float(tc.lr) * mult})
    print(f"slot reader: pretrained params {sum(p.numel() for p in reader.pretrained_parameters()):,} "
          f"({'frozen' if reader.frozen else 'trainable'}"
          f"{', lr x %g' % (groups[reader_gi]['lr'] / float(tc.lr)) if reader_gi is not None else ''})")
    opt = torch.optim.AdamW(groups, lr=float(tc.lr), weight_decay=float(tc.wd), betas=tuple(tc.betas))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(int(tc.warmup), int(tc.steps), float(tc.min_lr_frac)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = EMA(net, float(tc.ema.decay), int(tc.ema.start))

    step = 0
    last = os.path.join(run_dir, "last.pt")
    if resume and os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        codec = T.TokenCodec.from_state_dict(ck["codec"])
        step = int(ck["step"])
        print(f"resumed from {last} at step {step}")
    cfg_plain = OmegaConf.to_container(cfg, resolve=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(OmegaConf.create(cfg_plain)))

    val_pts, val_x0, val_name = _val_set(cfg, codec, source, device)
    log_path = os.path.join(run_dir, "log.jsonl")
    # train.loss_plot {every: <steps>, n_train: <objects>}: every `every` steps, score a fixed training subset and the
    # validation set with the current model (same protocol for both) and plot loss against epochs (loss_curve.png)
    lp = tc.get("loss_plot") or {}
    plot_every = int(lp.get("every") or 0)
    steps_per_epoch = max(1, math.ceil(len(source) / int(tc.batch)))
    if plot_every:
        trs_pts, trs_x0 = _train_subset(codec, source, int(lp.get("n_train", 256)), device)
    w_ch = channel_weights(float(tc.w_exist), device=device)

    def save(path, ema_only=False):
        obj = {"ema": ema.state_dict(), "step": step, "cfg": cfg_plain, "codec": codec.state_dict()}
        if not ema_only:
            obj.update(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                       scaler=scaler.state_dict())
        _atomic_save(obj, path)

    total = int(tc.steps) if max_steps is None else min(int(tc.steps), step + int(max_steps))
    net.train()
    t_last, acc = time.time(), {}
    while step < total:
        if ft and enc_params and step >= int(cfg.model.encoder.unfreeze_step) and enc.frozen:
            enc.set_frozen(False); enc.train(net.training)
            print(f"step {step}: point encoder unfrozen (lr x {cfg.model.encoder.lr_mult})")
        with torch.no_grad():
            _, pts, p = source.sample(int(tc.batch))
            x0 = codec.encode(p).float()
        ctx = torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext()
        with ctx:
            loss, logs, _, _ = diff.loss(net, x0, {"points": pts}, p_uncond=float(tc.p_uncond), w_ch=w_ch,
                                         inactive_w=float(tc.inactive_w))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if reader_gi is not None:
            rg = [p_.grad.detach().float().norm() for p_ in reader_params if p_.grad is not None]
            acc["reader_grad_norm"] = acc.get("reader_grad_norm", 0.0) + (float(torch.stack(rg).norm()) if rg
                                                                             else 0.0)
        gn = torch.nn.utils.clip_grad_norm_([p_ for g in groups for p_ in g["params"]], float(tc.grad_clip))
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        ema.update(net, step)
        for k, v in logs.items():
            acc[k] = acc.get(k, 0.0) + v
        acc["grad_norm"] = acc.get("grad_norm", 0.0) + float(gn)
        if step % int(tc.log_every) == 0 or step == total:
            n = int(tc.log_every) if step % int(tc.log_every) == 0 else max(1, step % int(tc.log_every))
            rec = {"step": step, "type": "train", "lr": sched.get_last_lr()[0],
                   "sec_per_step": (time.time() - t_last) / n, **{k: v / n for k, v in acc.items()}}
            if reader_gi is not None:
                rec["reader_lr"] = sched.get_last_lr()[reader_gi]
            _log(log_path, rec)
            print(f"[{step}/{total}] loss {rec['loss']:.4f} x0 {rec['x0_mse']:.4f} "
                  f"lr {rec['lr']:.2e} {rec['sec_per_step']:.3f}s/step")
            t_last, acc = time.time(), {}
        if step % int(tc.val_every) == 0 or step == total:
            ema.model.eval()
            v = _validate(ema.model, diff, val_pts, val_x0, tc, amp=amp)
            _log(log_path, {"step": step, "type": "val", "set": val_name, **v})
            print(f"  val ({val_name}, ema): loss {v['val_loss']:.4f} x0 {v['val_x0_mse']:.4f}")
        if plot_every and (step % plot_every == 0 or step == total):
            net.eval()
            vt = _validate(net, diff, trs_pts, trs_x0, tc, amp=amp)
            vv = _validate(net, diff, val_pts, val_x0, tc, amp=amp)
            _log(log_path, {"step": step, "type": "curve", "set": val_name, "epoch": step / steps_per_epoch,
                            "train_loss": vt["val_loss"], "val_loss": vv["val_loss"],
                            "train_x0_mse": vt["val_x0_mse"], "val_x0_mse": vv["val_x0_mse"]})
            print(f"  epoch {step / steps_per_epoch:.0f}: train-set loss {vt['val_loss']:.4f}  "
                  f"val loss {vv['val_loss']:.4f}  (current model)")
            plot_loss_curve(log_path, os.path.join(run_dir, "loss_curve.png"), steps_per_epoch,
                            show=bool(lp.get("show", True)))
        if step % int(tc.diag_every) == 0 or step == total:
            from .sample import x0_errors, print_diag
            rows = x0_errors(ema.model, diff, val_x0, val_pts, amp=amp)
            _log(log_path, {"step": step, "type": "diag", "set": val_name, "rows": rows})
            print_diag(rows, diff)
        if step % int(tc.ckpt_every) == 0 or step == total:
            save(last)
        if step % int(tc.ema_every) == 0:
            save(os.path.join(run_dir, f"ema_{step}.pt"), ema_only=True)
        net.train()
    print(f"done: {run_dir}")
    return run_dir
