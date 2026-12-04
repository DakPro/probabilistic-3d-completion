"""Side-by-side comparison of all approaches on the same chairs (for the presentation's conclusion).

Two steps, so each person can render the approaches they have and the pictures are merged afterwards:

  1. render: for each approach and chair, sample K completions exactly as eval.py does (seed + index),
     and save transparent tiles to OUT/chair<idx>/:  <NAME>_best.png (the medoid, eval.py's A1 best guess)
     and <NAME>_umap.png (u(x) = 1 - |2p - 1| over all K completions, on the medoid's surface), plus
     scan.png and gt.png. Each approach runs in its own process (the approaches load different `superflex`
     packages), and an approach whose sampler or checkpoint is missing is skipped with a message.

       python model-evaluation-standard/render_compare.py render --cache data/cache/val_chair_occluded.pt \
           --indices 202 69 44                     # every approach you have
       python model-evaluation-standard/render_compare.py render ... --only D  # just one approach

  2. compose: one image per chair from whatever tiles are in OUT/chair<idx>/ (missing approaches leave an
     empty column):  top row  partial scan | SuperFlex | A | B | C | D | E   (best guesses)
                     bottom   ground truth |           | A | B | C | D | E   (uncertainty maps)

       python model-evaluation-standard/render_compare.py compose --indices 202 69 44

The approaches (sampler, checkpoint, config, sampler args, K) are listed in compare_approaches.json, with the
same settings as the final evaluation (results/final_e20/). Paths are relative to the repo root unless absolute.
Output goes to model-evaluation-standard/comparison_results/ unless --out says otherwise.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
APPROACHES = HERE / "compare_approaches.json"
ORDER = ["SuperFlex", "A", "B", "C", "D", "E"]


def resolve(p):
    return None if p is None else str(p if Path(p).is_absolute() else ROOT / p)


# --------------------------------------------------------------------------- render (one approach)
def render_one(args, spec):
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(HERE))
    import render_3d_gallery as G

    name = args.approach
    if spec["model"] not in G.string_to_sampler:
        print(f"[{name}] sampler '{spec['model']}' is not in samplers.py here: skipped")
        return
    ckpt, cfg = resolve(spec["ckpt"]), resolve(spec.get("config") or spec["ckpt"])
    if not Path(ckpt).exists():
        print(f"[{name}] checkpoint not found: {ckpt}: skipped")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sampler = G.string_to_sampler[spec["model"]](ckpt, cfg, dev, **spec.get("sampler_args", {}))
    surf_sampler = G.EqualDistanceSamplerSQ(n_samples=256, D_eta=0.05, D_omega=0.05)  # as eval.py
    ds = G.CachedShapeNet(resolve(args.cache))
    K = spec["K"]
    prim, ucm = plt.get_cmap("tab20"), plt.get_cmap("plasma")

    def tile(path, draw, lim):
        fig = plt.figure(figsize=(3, 3), dpi=args.dpi)
        ax = fig.add_axes([0, 0, 1, 1], projection="3d")
        G.setup_3d_ax(ax, None, lim=lim)
        draw(ax)
        fig.savefig(path, dpi=args.dpi, transparent=True)
        plt.close(fig)

    for idx in args.indices:
        d = Path(resolve(args.out)) / f"chair{idx}"
        d.mkdir(parents=True, exist_ok=True)
        s = ds[idx]
        x_in = s["points"].to(dev).float()
        gt = s["surface"].to(dev).float()
        lim = float(gt.abs().max() * 1.08)
        torch.manual_seed(args.seed + idx)  # as eval.py: object i is sampled with seed + i
        np.random.seed(args.seed + idx)
        out_k = sampler.sample_superquadrics(x_in, K)
        graded = [k for k in range(K) if k not in set(sampler.vote_only_idx(out_k))]
        if len(graded) > 1:  # eval.py's A1 medoid
            surf, _ = G.superquadrics_to_surf_and_occ(out_k, x_in[:1], surf_sampler)
            D = torch.stack([torch.stack([G.chamfer_l1(surf[i], surf[j]) for j in graded]) for i in graded])
            best = graded[int(D.sum(dim=1).argmin())]
        else:
            best = graded[0]

        if not (d / "scan.png").exists():
            xs, gs = x_in.cpu().numpy(), gt.cpu().numpy()
            tile(d / "scan.png", lambda ax: ax.scatter(*xs.T, c="#235789", s=4, alpha=0.9, edgecolors="none"), lim)
            tile(d / "gt.png", lambda ax: ax.scatter(*gs.T, c="#555555", s=2, alpha=0.7, edgecolors="none"), lim)
        q, n, c, ids = G.build_superquadric_mesh(out_k, best)
        tile(d / f"{name}_best.png", lambda ax: G.render_shaded_mesh(ax, q, n, prim(ids % 20)[:, :3]), lim)
        if K > 1:
            probe = torch.from_numpy(c - 0.004 * n).to(dev).float()
            p = G.occupancy_per_completion(out_k, probe).float().mean(0).cpu().numpy()
            u = 1 - np.abs(2 * p - 1)
            tile(d / f"{name}_umap.png", lambda ax: G.render_shaded_mesh(ax, q, n, ucm(u)[:, :3]), lim)
        print(f"[{name}] chair {idx}: best guess = completion {best}", flush=True)


def render(args):
    specs = json.loads(APPROACHES.read_text())
    if args.approach:  # child process: render this one approach
        return render_one(args, specs[args.approach])
    for name in args.only or ORDER:
        if name not in specs:
            print(f"[{name}] not in {APPROACHES.name}: skipped")
            continue
        cmd = [sys.executable, __file__, "render", "--approach", name, "--cache", args.cache, "--out", args.out,
               "--seed", str(args.seed), "--dpi", str(args.dpi), "--indices", *map(str, args.indices)]
        print(f"== {name}: {specs[name]['label']}", flush=True)
        subprocess.run(cmd, check=False)


# --------------------------------------------------------------------------- compose
def compose(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    specs = json.loads(APPROACHES.read_text())
    cols = [("scan", "gt", "Partial scan", "Ground truth")] + [
        (f"{n}_best", f"{n}_umap", specs[n]["label"], None) for n in ORDER]
    for idx in args.indices:
        d = Path(resolve(args.out)) / f"chair{idx}"
        fig, axes = plt.subplots(2, len(cols), figsize=(2.4 * len(cols), 5.2), dpi=args.dpi)
        for j, (top, bottom, title, btitle) in enumerate(cols):
            for i, nm in enumerate((top, bottom)):
                ax = axes[i, j]
                ax.set_axis_off()
                f = d / f"{nm}.png"
                if f.exists():
                    im = Image.open(f).convert("RGBA")
                    ax.imshow(im.crop(im.getbbox()))
                if i == 0:
                    ax.set_title(title, fontsize=11, fontweight="bold")
                elif btitle:
                    ax.set_title(btitle, fontsize=11, fontweight="bold")
        fig.text(0.005, 0.73, "best guess", rotation=90, va="center", fontsize=11)
        fig.text(0.005, 0.27, "uncertainty u(x)", rotation=90, va="center", fontsize=11)
        cax = fig.add_axes([0.80, 0.075, 0.15, 0.025])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap="plasma"), cax=cax, orientation="horizontal", ticks=[0, 1])
        cb.ax.set_xticklabels(["certain", "uncertain"], fontsize=9)
        plt.subplots_adjust(left=0.02, right=0.995, top=0.90, bottom=0.13, wspace=0.02, hspace=0.12)
        out = Path(resolve(args.out)) / f"compare_chair{idx}.png"
        fig.savefig(out, dpi=args.dpi, facecolor="white")
        plt.close(fig)
        print("saved", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["render", "compose"])
    ap.add_argument("--indices", type=int, nargs="+", required=True, help="chair indices in the cache")
    ap.add_argument("--out", default="model-evaluation-standard/comparison_results")
    ap.add_argument("--cache", default="data/cache/val_chair_occluded.pt", help="render only: the eval cache")
    ap.add_argument("--only", nargs="+", default=None, help=f"render only these approaches ({' '.join(ORDER)})")
    ap.add_argument("--approach", default=None, help=argparse.SUPPRESS)  # internal: one approach per process
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()
    render(args) if args.step == "render" else compose(args)


if __name__ == "__main__":
    main()
