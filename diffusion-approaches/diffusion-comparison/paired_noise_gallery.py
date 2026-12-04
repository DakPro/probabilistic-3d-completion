"""Paired-noise gallery: the SAME random starting noise x_T through std-diffusion and flex-diffusion.

Both models sample K_max x D token matrices from x_T ~ N(0, I). std has 15 channels [t r6 a eps e] and flex has 23
[t r6 a eps tau b e]. One (n, K, 23) noise tensor is drawn per seed, and std gets the shared channels of it (t, r, a,
eps, e: flex channels 0-13 and 22), so the two models start from identical noise wherever they have a channel in
common. flex's extra tau/b channels get their own noise.

Sampler:
  ddim (default, eta=0): deterministic, so each sample is a function of x_T only. This is what makes the pairing
       meaningful.
  ddpm: the 100-step ancestral sampler of the headline numbers. Only x_T is shared: the per-step noise is drawn per
       model (the tensors have different shapes), so pairs drift apart more.

The models were trained separately, so shared noise does not guarantee similar chairs. The script measures it: the
Chamfer distance between paired samples (std_i, flex_i) vs unpaired ones (std_i, flex_j, i != j). If paired < unpaired,
the two models map the same noise to related chairs and the rows can be read as like-for-like comparisons.

Figure (team renderer from compare_std_flex): one row per noise draw; columns std | flex | flex with tau=b=0
(the flex sample with its tapering and bending removed, i.e. what the flex channels add).

    python diffusion-approaches/diffusion-comparison/paired_noise_gallery.py --std_ckpt <run dir or .pt> --flex_ckpt <run dir or .pt> \
        --n 8 --seed 0 [--sampler ddim|ddpm] [--steps 100] [--out diffusion-approaches/diffusion-comparison/results/paired_noise]

Writes <out>/paired_<sampler>_n<n>_seed<seed>.{png,pdf,pt,json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compare_std_flex as C  # noqa: E402

C.setup_paths()


# ============================================================================ noise
def channel_map(flex_codec, std_codec) -> list:
    """Flex channel indices that correspond, in order, to the std token channels (t, rot, a, eps[, e])."""
    fs, ss = flex_codec.slices, std_codec.slices
    names = [("t", "t"), ("rot", "r"), ("a", "a"), ("eps", "eps")] + ([("e", "e")] if "e" in ss else [])
    idx = []
    for fn, sn in names:
        f, s = fs[fn], ss[sn]
        assert f.stop - f.start == s.stop - s.start, f"channel group {fn}/{sn} has different widths"
        idx += list(range(f.start, f.stop))
    assert len(idx) == std_codec.token_dim, (len(idx), std_codec.token_dim)
    return idx


def shared_noise(n: int, K: int, D: int, seed: int) -> torch.Tensor:
    return torch.randn(n, K, D, generator=torch.Generator().manual_seed(int(seed)))


# ============================================================================ sampling
@torch.no_grad()
def sample_std(tup, x_T, sampler, steps, eta, seed):
    from std_diffusion.tokens import as_params
    net, diff, codec, cfg = tup
    dev = next(net.parameters()).device
    g = torch.Generator().manual_seed(int(seed) + 1)
    shape = (codec.K_max, codec.token_dim)
    if sampler == "ddim":
        tok = diff.ddim(net, len(x_T), steps=steps, eta=eta, x_T=x_T, generator=g, shape=shape, device=dev)
    else:
        tok = diff.p_sample_loop(net, len(x_T), steps=steps, x_T=x_T, generator=g, shape=shape, device=dev)
    p = codec.decode(torch.nan_to_num(tok.cpu()))
    od = as_params(p)
    B, P = od["scale"].shape[:2]
    od.update({"tapering": torch.zeros(B, P, 2, dtype=od["scale"].dtype),
               "bending_k": torch.zeros(B, P, 3, dtype=od["scale"].dtype),
               "bending_a": torch.zeros(B, P, 3, dtype=od["scale"].dtype)})
    return p, od


@torch.no_grad()
def sample_flex(tup, x_T, sampler, steps, eta, seed):
    from flex_diffusion import geometry as FG
    net, diff, codec, cfg = tup
    dev = next(net.parameters()).device
    g = torch.Generator().manual_seed(int(seed) + 2)
    K, D = codec.K_max, codec.dim
    if sampler == "ddim":
        tok = diff.ddim(net, len(x_T), steps=steps, eta=eta, x_T=x_T, generator=g, K=K, D=D, device=dev)
    else:
        tok = diff.p_sample_loop(net, len(x_T), steps=steps, x_T=x_T, generator=g, K=K, D=D, device=dev)
    p = codec.decode(torch.nan_to_num(tok.cpu()).double())
    return p, FG.outdict(p)


def zero_deform(od: dict) -> dict:
    q = {k: v.clone() for k, v in od.items()}
    for k in ("tapering", "bending_k"):
        q[k] = torch.zeros_like(q[k])
    return q


# ============================================================================ pairing check
def pairing_check(p_std, p_flex, n_points, per_prim, seed) -> dict:
    """Chamfer (squared L2, as in 1-NNA/COV/MMD) between every std sample and every flex sample."""
    from std_diffusion import geometry as SG
    from flex_diffusion.evaluate import decode_set
    from flex_diffusion import metrics as FM
    S = SG.decode_points(p_std, n_points=n_points, per_prim=per_prim).float()
    F_ = decode_set(p_flex, n_points, per_prim, seed=seed).float()
    M = FM.cd_matrix(S, F_, "l2").cpu().numpy()
    n = len(M)
    diag = np.diag(M)
    off = M[~np.eye(n, dtype=bool)] if n > 1 else np.array([np.nan])
    rank = [(M[i] < M[i, i]).sum() + 1 for i in range(n)]       # 1 = flex_i is std_i's nearest flex sample
    return {"cd": M.tolist(), "paired_mean": float(diag.mean()), "unpaired_mean": float(off.mean()),
            "ratio": float(diag.mean() / off.mean()) if n > 1 else float("nan"),
            "mean_rank": float(np.mean(rank)), "chance_rank": (n + 1) / 2}


# ============================================================================ figure
def _verts(mesh):
    q = mesh[0]
    return np.asarray(q, dtype=float).reshape(-1, 3) if len(q) else np.zeros((0, 3))


def grid(cols: list, n_prims: list, pair: dict, prefix, label="", dpi=C.DPI):
    """cols: [(title, outdict), ...]; one row per sample."""
    import matplotlib.pyplot as plt
    n = cols[0][1]["scale"].shape[0]
    nc = len(cols)
    fig = plt.figure(figsize=(C.PANEL_W * nc, C.PANEL_H * n + 0.9))
    for i in range(n):
        meshes = [C._mesh(od, i) for _, od in cols]
        pts = [v for v in (_verts(m) for m in meshes) if len(v)]
        lim = C._lim(pts[:2], pts[2:])
        for c, ((title, _), mesh) in enumerate(zip(cols, meshes)):
            ax = fig.add_subplot(n, nc, i * nc + c + 1, projection="3d")
            C._rg().setup_3d_ax(ax, title if i == 0 else None, lim=lim)
            mesh, cut = C._clip(mesh, lim)
            C._draw_mesh(ax, mesh)
            note = f"{n_prims[c][i]} prims" + (" | clipped" if cut else "")
            if c == 1 and pair:
                note += f" | CD to std {pair['cd'][i][i]:.2e}"
            C._note(ax, note)
            if c == 0:
                C._row_label(ax, f"x_T #{i + 1}")
    head = (f"same x_T per row | paired CD {pair['paired_mean']:.3g} vs unpaired {pair['unpaired_mean']:.3g} "
            f"(ratio {pair['ratio']:.2f}; mean rank {pair['mean_rank']:.1f}, chance {pair['chance_rank']:.1f})"
            if pair else "same x_T per row")
    fig.suptitle((label + "\n" if label else "") + head, fontsize=11, color="#b00000" if label else "0.1")
    H = fig.get_figheight()
    plt.subplots_adjust(left=0.08, right=0.99, top=1 - 0.8 / H, bottom=0.3 / H, wspace=-0.04, hspace=0.12)
    png = C._save(fig, prefix, dpi)
    plt.close(fig)
    return png


# ============================================================================ main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--std_ckpt", required=True, help="std-diffusion checkpoint (.pt) or run dir (uses last.pt)")
    ap.add_argument("--flex_ckpt", required=True, help="flex-diffusion checkpoint (.pt) or run dir")
    ap.add_argument("--n", type=int, default=8, help="noise draws (= rows)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the shared x_T")
    ap.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    ap.add_argument("--eta", type=float, default=0.0, help="DDIM eta (0 = deterministic)")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no_zero_deform", action="store_true", help="drop the flex tau=b=0 column")
    ap.add_argument("--no_pairing", action="store_true", help="skip the Chamfer pairing check")
    ap.add_argument("--n_points", type=int, default=2048)
    ap.add_argument("--per_prim", type=int, default=1000)
    ap.add_argument("--out", default=str(HERE / "results" / "paired_noise"))
    ap.add_argument("--dpi", type=int, default=C.DPI)
    ap.add_argument("--label", default="", help="banner, e.g. 'SMOKE: checkpoints barely trained'")
    return ap.parse_args(argv)


def run(a) -> dict:
    import std_diffusion.train as ST
    import flex_diffusion.train as FT
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    st, fl = ST.load(str(a.std_ckpt), device), FT.load(str(a.flex_ckpt), device)
    sc, fc = st[2], fl[2]
    assert sc.K_max == fc.K_max, f"K_max differs (std {sc.K_max}, flex {fc.K_max}); x_T cannot be shared"
    idx = channel_map(fc, sc)
    x_flex = shared_noise(a.n, fc.K_max, fc.dim, a.seed)
    x_std = x_flex[..., idx].contiguous()

    p_std, od_std = sample_std(st, x_std, a.sampler, a.steps, a.eta, a.seed)
    p_flex, od_flex = sample_flex(fl, x_flex, a.sampler, a.steps, a.eta, a.seed)

    cols = [("std-diffusion", od_std), ("flex-diffusion", od_flex)]
    if not a.no_zero_deform:
        cols.append(("flex, tau = b = 0", zero_deform(od_flex)))
    n_prims = [(od["exist"].reshape(a.n, -1) > 0.5).sum(1).tolist() for _, od in cols]
    pair = {} if a.no_pairing else pairing_check(p_std, p_flex, a.n_points, a.per_prim, a.seed)

    out = Path(a.out)
    prefix = out / f"paired_{a.sampler}_n{a.n}_seed{a.seed}"
    png = grid(cols, n_prims, pair, prefix, a.label, a.dpi)
    res = {"args": vars(a), "flex_channels_shared_with_std": idx, "n_prims": dict(zip([c[0] for c in cols], n_prims)),
           "pairing": pair, "png": png}
    prefix.with_suffix(".json").write_text(json.dumps(res, indent=1))
    torch.save({"x_T_flex": x_flex, "x_T_std": x_std,
                **{t: {k: v.float().cpu() for k, v in od.items()} for t, od in cols}}, prefix.with_suffix(".pt"))
    if pair:
        print(f"[paired] CD paired {pair['paired_mean']:.4g} | unpaired {pair['unpaired_mean']:.4g} | "
              f"ratio {pair['ratio']:.3f} | mean rank {pair['mean_rank']:.2f} (chance {pair['chance_rank']:.1f})")
    print(f"[paired] wrote {png}")
    return res


if __name__ == "__main__":
    run(parse_args())
