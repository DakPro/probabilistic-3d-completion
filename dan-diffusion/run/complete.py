"""Complete partially observed objects: superquadric initial guess -> diffusion refinement.

Initial guess comes either from SuperFlex predictions computed offline (`--init-npz`, aligned with the partials)
or from running a SuperFlex checkpoint (`--superflex-dir/--superflex-file`, needs a GPU and SuperFlex's CUDA ops).

    python -m run.complete --ckpt run/runs/chair/last.pt --partials run/data/synthetic/test_partials.npz \
        --init-npz run/data/synthetic/test_init.npz --out run/runs/chair/completions
"""
import argparse
import json
import os

import numpy as np
import torch
import yaml

from model.data.io import params_to_handler_arrays
from model.data.superflex_bridge import PredictionNpzInit, SuperFlexInit
from model.diffusion import CompletionConfig, GaussianDiffusion, PartialCompleter
from model.eval.metrics import chamfer, fscore, one_sided, tmd
from model.models import build_denoiser
from run.train import pick_device
from model.sq.geometry import decode_points
from model.sq.tokens import TOKEN_DIM, TokenCodec


def load_model(ckpt_path: str, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = build_denoiser(cfg["model"], TOKEN_DIM, cfg["K"], ck["num_classes"]).to(device)
    model.load_state_dict(ck["ema"]["model"])
    diff = GaussianDiffusion(**cfg["diffusion"]).to(device)
    return model.eval(), diff, TokenCodec.from_state_dict(ck["codec"]), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--partials", required=True, help="npz with `partials` (object array of (N,3)), optional `gt`, `names`")
    ap.add_argument("--init-npz")
    ap.add_argument("--superflex-dir"); ap.add_argument("--superflex-file", default="best.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cls", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--guide-exist", action="store_true", help="allow the data term to toggle primitives")
    ap.add_argument("--free-empty", type=int, choices=[0, 1], default=None, help="start empty slots from pure noise")
    for k, t in (("strength", float), ("num-steps", int), ("num-samples", int), ("guidance-lambda", float),
                 ("guidance-inner", int), ("eta", float)):
        ap.add_argument(f"--{k}", type=t, default=None)
    a = ap.parse_args()
    assert a.init_npz or a.superflex_dir, "need an initial guess: --init-npz or --superflex-dir"

    device = pick_device(a.device)
    model, diff, codec, cfg = load_model(a.ckpt, device)
    cc = CompletionConfig(**{k: v for k, v in cfg.get("completion", {}).items() if k in CompletionConfig.__dataclass_fields__})
    for k in ("strength", "num_steps", "num_samples", "guidance_lambda", "guidance_inner", "eta"):
        if getattr(a, k) is not None:
            setattr(cc, k, getattr(a, k))
    if a.guide_exist:
        cc.guide_exist = True
    if a.free_empty is not None:
        cc.free_empty = bool(a.free_empty)
    completer = PartialCompleter(model, diff, codec, device, cc)
    init = PredictionNpzInit(a.init_npz) if a.init_npz else SuperFlexInit(a.superflex_dir, a.superflex_file, device)

    data = np.load(a.partials, allow_pickle=True)
    partials = data["partials"]
    names = data["names"] if "names" in data.files else np.array([f"obj{i}" for i in range(len(partials))])
    gt = torch.as_tensor(data["gt"]) if "gt" in data.files else None
    n = len(partials) if a.limit is None else min(a.limit, len(partials))
    gen = torch.Generator(device=device).manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    rows, all_params, all_names = [], [], []
    for i in range(n):
        pts = np.asarray(partials[i], dtype=np.float32)
        p0 = init.get(i) if a.init_npz else init(pts)
        res = completer.refine(p0, pts, a.cls, gen)
        S = res["params"]["scale"].shape[0]
        row = {"name": str(names[i]), "n_partial": len(pts), "n_prim_init": int(p0["exist"].sum()),
               "n_prim_refined": float(res["params"]["exist"].sum(1).float().mean()),
               "data_loss_init": float(res["data_loss_init"][0]), "data_loss_refined": float(res["data_loss_final"].mean())}
        if gt is not None:
            pc0 = decode_points({k: v for k, v in p0.items()}, 2048)[0]
            pcs = decode_points({k: v.cpu() for k, v in res["params"].items()}, 2048)
            cd0 = chamfer(pc0, gt[i])
            cds = [chamfer(pcs[j], gt[i]) for j in range(S)]
            row.update({"cd_l1_init": cd0["chamfer_l1"], "cd_l1_refined_mean": float(np.mean([c["chamfer_l1"] for c in cds])),
                        "cd_l1_refined_best": float(np.min([c["chamfer_l1"] for c in cds])),
                        "f_init": fscore(pc0, gt[i]), "f_refined": float(np.mean([fscore(pcs[j], gt[i]) for j in range(S)])),
                        "tmd": tmd([pcs[j] for j in range(S)]),
                        "ucd_init": one_sided(torch.as_tensor(pts), pc0)["ucd"],
                        "ucd_refined": float(np.mean([one_sided(torch.as_tensor(pts), pcs[j])["ucd"] for j in range(S)]))})
        rows.append(row)
        all_params.append({k: v.cpu() for k, v in res["params"].items()})
        all_names += [f"{names[i]}_s{j}" for j in range(S)]
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    params = {k: torch.cat([p[k] for p in all_params], 0) for k in all_params[0]}
    np.savez_compressed(os.path.join(a.out, "refined.npz"), **params_to_handler_arrays(
        params, all_names, np.zeros((len(all_names), 1, 3), np.float32)))
    summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if isinstance(rows[0][k], (int, float))}
    json.dump({"config": cc.__dict__, "mean": summary, "per_object": rows}, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print("MEAN", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
