"""Train the denoiser on token matrices.

    python -m run.train --tokens run/data/tokens_chair.npz --out run/runs/chair --config run/configs/default.yaml
"""
import argparse
import csv
import os
import time

import torch
import yaml
from torch.utils.data import DataLoader

from model.data.dataset import TokenDataset
from model.diffusion import EMA, GaussianDiffusion
from model.models import build_denoiser
from model.sq.tokens import GROUPS, TOKEN_DIM


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="run/configs/default.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--max-minutes", type=float, default=None, help="stop (and checkpoint) after this wall time")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    tr = cfg["train"]
    for k in ("epochs", "batch_size", "lr"):
        if getattr(a, k) is not None:
            tr[k] = getattr(a, k)
    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    os.makedirs(a.out, exist_ok=True)

    ds = TokenDataset(a.tokens, "train")
    val = TokenDataset(a.tokens, "val")
    val = val if len(val) else None
    K = ds.tokens.shape[1]
    assert K == cfg["K"] and ds.tokens.shape[2] == TOKEN_DIM, "token file does not match config K / token dim"
    num_classes = len(ds.class_names) if len(ds.class_names) > 1 else 0
    model = build_denoiser(cfg["model"], TOKEN_DIM, K, num_classes).to(device)
    diff = GaussianDiffusion(**cfg["diffusion"]).to(device)
    ema = EMA(model, tr["ema_decay"])
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    print(f"device={device} train={len(ds)} val={len(val) if val else 0} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    ckpt_path, epoch0 = os.path.join(a.out, "last.pt"), 0
    if a.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); ema.load_state_dict(ck["ema"])
        epoch0 = ck["epoch"]
        print(f"resumed from epoch {epoch0}")

    def save(epoch):
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    "cfg": cfg, "num_classes": num_classes, "class_names": ds.class_names,
                    "codec": {k: v for k, v in ds.codec.state_dict().items()}}, ckpt_path)

    loader = DataLoader(ds, batch_size=tr["batch_size"], shuffle=True, drop_last=len(ds) > tr["batch_size"])
    log_path = os.path.join(a.out, "log.csv")
    new_log = not (a.resume and os.path.exists(log_path))
    logf = open(log_path, "a", newline="")
    writer = csv.writer(logf)
    if new_log:
        writer.writerow(["epoch", "loss", *GROUPS.keys(), "val_loss"])
    t_start, epoch = time.time(), epoch0
    for epoch in range(epoch0 + 1, tr["epochs"] + 1):
        model.train()
        agg, n = {g: 0.0 for g in GROUPS}, 0
        tot = 0.0
        for x, c in loader:
            x, c = x.to(device), c.to(device)
            loss, logs = diff.loss(model, x, c if num_classes else None, tr["cls_drop"], num_classes)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tr["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            ema.update(model)
            tot += loss.item(); n += 1
            for g in agg:
                agg[g] += logs[g]
        vloss = float("nan")
        if val is not None and (epoch % 10 == 0 or epoch == tr["epochs"]):
            with torch.no_grad():
                vx = val.tokens.to(device)
                vloss = diff.loss(ema.model, vx, val.classes.to(device) if num_classes else None)[0].item()
        writer.writerow([epoch, tot / n, *[agg[g] / n for g in GROUPS], vloss]); logf.flush()
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:5d} loss {tot/n:.4f} | " + " ".join(f"{g} {agg[g]/n:.3f}" for g in GROUPS)
                  + (f" | val {vloss:.4f}" if vloss == vloss else ""))
        if epoch % tr["save_every"] == 0:
            save(epoch)
        if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
            print("time limit reached")
            break
    save(epoch)
    print(f"saved {ckpt_path} at epoch {epoch}")


if __name__ == "__main__":
    main()
