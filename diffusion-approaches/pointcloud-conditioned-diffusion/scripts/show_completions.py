"""Show several PCCD (approach D) completions for a few chairs.

One figure, one row per chair:  partial scan | ground truth | completion 1 | ... | completion K
Each completion is drawn as its superquadric mesh (one colour per primitive). Chairs come from an eval cache
and are sampled as eval.py does (torch/numpy seed = --seed + chair index), so the pictures are reproducible.

  # 200 epochs (defaults): ema_41600.pt of the 500-epoch run on Drive (208 steps per epoch)
  python diffusion-approaches/pointcloud-conditioned-diffusion/scripts/show_completions.py --indices 202 69 44 --K 3

  # another snapshot of the same run (EMA saved every 20,800 steps = 100 epochs), or its latest
  ... --epoch 100        ... --epoch latest

  # or an explicit checkpoint / a results/models folder (ckpt.pt + config.yaml)
  ... --ckpt <run>/ema_41600.pt --config <run>/config.yaml
  ... --run_dir results/models/pccd_bs16_resampler_b32_e20_chair

Sampling defaults to the report's setting: from pure noise, CFG guidance w = 1.5. --t0 0.3 starts from robust
SuperFlex instead (SDEdit). Run from the repo root (needs data/cache/val_chair_occluded.pt, as eval.py).
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "model-evaluation-standard"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import render_3d_gallery as G  # noqa: E402  (also puts latent-variable-superflex's `superflex` on the path)

# the model trained for 500 epochs (104,000 steps, cosine lr over all of them); its EMA snapshots are the earlier epochs
DEFAULT_RUN = "/content/drive/MyDrive/mvp-cache/pccd/runs/chair_500ep_bs16_resampler_b32"
STEPS_PER_EPOCH = 208


def find_ckpt(args):
    """-> (checkpoint, config) from --ckpt/--config or --run_dir."""
    if args.ckpt:
        cfg = args.config or str(Path(args.ckpt).with_name("config.yaml"))
        return args.ckpt, cfg if Path(cfg).exists() else None
    d = Path(args.run_dir)
    if not d.is_absolute():
        d = ROOT / d
    if (d / "ckpt.pt").exists():  # results/models/<name>/ folder
        ck = d / "ckpt.pt"
    else:
        emas = sorted(d.glob("ema_*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
        if not emas:
            sys.exit(f"no ckpt.pt or ema_*.pt in {d} (pass --run_dir or --ckpt)")
        if args.epoch == "latest":
            ck = emas[-1]
        else:
            ck = d / f"ema_{int(args.epoch) * STEPS_PER_EPOCH}.pt"
            if not ck.exists():
                sys.exit(f"{ck.name} (epoch {args.epoch}) not in {d}; have: {' '.join(p.name for p in emas)}")
    cfg = d / "config.yaml"
    print(f"checkpoint {ck}", flush=True)
    return str(ck), str(cfg) if cfg.exists() else None  # None: the checkpoint's own config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", default=DEFAULT_RUN, help="run folder (latest ema_*.pt) or results/models folder")
    ap.add_argument("--epoch", default="200", help="EMA snapshot of --run_dir: an epoch number or 'latest'")
    ap.add_argument("--ckpt", default=None, help="explicit checkpoint (overrides --run_dir)")
    ap.add_argument("--config", default=None, help="config.yaml for --ckpt (default: next to it, else the ckpt's own)")
    ap.add_argument("--cache", default="data/cache/val_chair_occluded.pt", help="eval cache with the chairs")
    ap.add_argument("--indices", type=int, nargs="+", default=[202, 69, 44], help="chair indices in the cache")
    ap.add_argument("--K", type=int, default=3, help="completions per chair")
    ap.add_argument("--guidance", type=float, default=1.5, help="CFG guidance scale w")
    ap.add_argument("--t0", type=float, default=None, help="SDEdit start from SuperFlex (default: pure noise)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--out", default="diffusion-approaches/pointcloud-conditioned-diffusion/figures/pccd_completions.png")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt, cfg = find_ckpt(args)
    sampler = G.string_to_sampler["diffusion"](ckpt, cfg, dev, guidance=args.guidance, t0=args.t0)
    cache = Path(args.cache) if Path(args.cache).is_absolute() else ROOT / args.cache
    ds = G.CachedShapeNet(str(cache))
    prim = plt.get_cmap("tab20")

    ncol = 2 + args.K
    fig = plt.figure(figsize=(2.6 * ncol, 2.7 * len(args.indices)), dpi=args.dpi)
    for r, idx in enumerate(args.indices):
        s = ds[idx]
        x_in = s["points"].to(dev).float()
        gt = s["surface"].to(dev).float()
        lim = float(gt.abs().max() * 1.08)
        torch.manual_seed(args.seed + idx)  # as eval.py: object i is sampled with seed + i
        np.random.seed(args.seed + idx)
        out_k = sampler.sample_superquadrics(x_in, args.K)

        def ax_at(c, title):
            ax = fig.add_subplot(len(args.indices), ncol, r * ncol + c + 1, projection="3d")
            G.setup_3d_ax(ax, title if r == 0 else None, lim=lim)
            return ax

        xs, gs = x_in.cpu().numpy(), gt.cpu().numpy()
        ax = ax_at(0, "Partial scan")
        ax.scatter(*xs.T, c="#235789", s=3, alpha=0.9, edgecolors="none")
        ax.text2D(-0.08, 0.5, f"chair {idx}", transform=ax.transAxes, rotation=90, va="center", fontsize=10)
        ax_at(1, "Ground truth").scatter(*gs.T, c="#555555", s=1.5, alpha=0.7, edgecolors="none")
        for k in range(args.K):
            q, n, _, ids = G.build_superquadric_mesh(out_k, k)
            G.render_shaded_mesh(ax_at(2 + k, f"Completion {k + 1}"), q, n, prim(ids % 20)[:, :3])
        print(f"chair {idx}: {args.K} completions", flush=True)

    init = "noise" if args.t0 is None else f"SDEdit t0={args.t0}"
    fig.suptitle(f"PCCD completions: {Path(ckpt).parent.name}/{Path(ckpt).name}, w={args.guidance}, {init}",
                 fontsize=11)
    plt.subplots_adjust(left=0.03, right=0.99, top=0.92, bottom=0.01, wspace=0.0, hspace=0.02)
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
