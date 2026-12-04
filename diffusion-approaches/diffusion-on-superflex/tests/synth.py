"""Test inputs made from the repo's pseudo-GT (no ShapeNet): partial scans, a cache in build_cache.py's format, and
a tiny flex checkpoint with random weights (the plumbing is real, the samples are meaningless)."""
import torch
from omegaconf import OmegaConf

from flex_diffusion import REPO_ROOT, data, load_cfg
from flex_diffusion import diffusion as DF
from flex_diffusion import geometry as G
from flex_diffusion import unet1d
from flex_diffusion.tokens import TokenCodec

PG = REPO_ROOT / "superflex_pseudo_gt" / "results"


def val_chair(i):
    p = data.load_fits(str(PG / "val.npz"), str(PG / "val_metrics.csv"))
    return data.params_torch(G.index(p, slice(i, i + 1)))


def partial_object(i, n_in=4096, n_surf=4096, n_q=8192, seed=0):
    """Chair i: complete surface, a partial scan (one side cut off), occupancy queries; the frame of the team
    caches (input mean at the origin, largest input coordinate 0.5)."""
    torch.manual_seed(seed + i)
    gt = val_chair(i)
    surf = G.decode_points(gt, n_points=n_surf, per_prim=600)[0]
    keep = surf[surf[:, 0] <= surf[:, 0].median() + 0.05 * (surf[:, 0].max() - surf[:, 0].min())]
    x = keep[torch.randint(0, len(keep), (n_in,))]
    c = x.mean(0)
    s = 0.5 / (x - c).abs().max()
    x, surf = (x - c) * s, (surf - c) * s
    q = torch.rand(n_q, 3) * 1.1 - 0.55
    raw_q = q / s + c
    act = G.active_mask(gt)[0]
    occ = (G.sdf(raw_q[None], gt)[0][act] < 0).any(0)
    return {"points": x, "surface": surf, "points_iou": q, "occupancies": occ}


def write_cache(path, n=2):
    objs = [partial_object(i) for i in range(n)]
    stack = lambda k: torch.stack([o[k] for o in objs])[:, None]             # (N, views=1, ...)
    d = {k: stack(k).half() for k in ("points", "points_iou", "surface")}
    d["occupancies"] = stack("occupancies").bool()
    torch.save({"format_version": 1, "split": "val", "variant": "synthetic", "views": 1, "n_iou": 8192, "seed": 0,
                "model_id": [f"synthetic_{i}" for i in range(n)], "category": ["03001627"] * n, "data": d}, str(path))
    return str(path)


def write_tiny_checkpoint(path):
    torch.manual_seed(0)
    cfg = load_cfg("configs/chair.yaml")
    codec = TokenCodec.from_cfg(cfg.codec).fit(
        data.params_torch(G.index(data.load_fits(str(PG / "val.npz"), str(PG / "val_metrics.csv")), slice(0, 64))))
    mc = OmegaConf.merge(cfg.model, {"base": 16, "n_res": 1, "t_dim": 32, "t_emb": 16})
    net = unet1d.build(mc, codec.dim)
    diff = DF.build(cfg.diffusion)
    torch.save({"ema": {"model": net.state_dict()}, "codec": codec.state_dict(), "model_config": net.config,
                "diffusion_config": diff.config, "cfg": OmegaConf.to_container(cfg, resolve=True)}, str(path))
    return str(path)
