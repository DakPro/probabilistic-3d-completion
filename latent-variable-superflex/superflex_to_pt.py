
"""
Run SuperFlex on a single point cloud, optionally refine it with SuperFlex's test-time
optimisation, and save everything to one .pt file.

Saved dict keys:
    point_cloud            (N, 3) tensor, original input frame
    superquadrics_before   dict of arrays/tensors (PredictionHandler contents, feed-forward)
    superquadrics_after    same, after optimisation (None if --no_optimise)
    meta                   paths / flags / normalisation used

Input can be a .ply/.obj etc., or a .npz with keys 'points' and 'normals' (or a (N,6) .npy);
points are randomly subsampled to 4096 and normals are sampled with the same indices.

Usage (run from the repo root):
    python superflex_to_pt.py \
        --point_cloud examples/lamp.ply \
        --checkpoint checkpoints/superflex/ckpt.pt \
        --config checkpoints/superflex/config.yaml \
        --output out.pt
"""
import argparse
import gc
import os
import random
import tempfile

import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf
from scipy.spatial import cKDTree

from superflex.superflex import SuperFlex
from superflex.optimization import SuperQOptimization
from superflex.utils.predictions_handler import PredictionHandler
from superflex.data.dataloader import normalize_points, denormalize_outdict, denormalize_points
from superflex.data.transform import rotate_around_axis

N_POINTS = 4096


# --------------------------------------------------------------------------- #
# Input data
# --------------------------------------------------------------------------- #
def load_input(path):
    """
    Returns (geom, points (N,3), normals (N,3) or None).
    .npz : keys 'points' (aliases: point_cloud, pc, xyz, vertices) and optional
           'normals' (alias: normal)
    .npy : (N,3) points, or (N,6) = points + normals
    other: anything trimesh can read (.ply, .obj, ...); normals not read automatically
    """
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            def pick(names):
                return next((np.asarray(z[n]) for n in names if n in z.files), None)
            pts = pick(["points", "point_cloud", "pc", "xyz", "vertices"])
            normals = pick(["normals", "normal"])
            if pts is None:
                raise KeyError(f"No points array in {path}; keys found: {z.files}")
        return None, pts.reshape(-1, pts.shape[-1])[:, :3], \
            None if normals is None else normals.reshape(-1, 3)
    if path.endswith(".npy"):
        arr = np.load(path)
        return None, arr[:, :3], (arr[:, 3:6] if arr.shape[1] >= 6 else None)
    geom = trimesh.load(path)
    return geom, np.asarray(geom.vertices), None


def load_points(path, normalize, z_up):
    geom, pts, normals = load_input(path)
    n_raw = pts.shape[0]
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float32)
        if normals.shape != (n_raw, 3):
            raise ValueError(f"Normals shape {normals.shape} does not match points {(n_raw, 3)}")
        normals = normals / np.clip(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8, None)
    raw_pts, raw_normals = np.asarray(pts, dtype=np.float32), normals

    if n_raw != N_POINTS:
        idxs = np.random.choice(n_raw, N_POINTS, replace=n_raw < N_POINTS)
    else:
        idxs = np.arange(n_raw)
    pts = pts[idxs]
    if normals is not None:
        normals = normals[idxs]

    if normalize:
        pts, translation, scale = normalize_points(pts)
    else:
        translation, scale = np.zeros(3), 1.0
    if z_up:
        pts = rotate_around_axis(pts, axis=(1, 0, 0), angle=-np.pi / 2, center_point=np.zeros(3))
    return geom, pts, translation, scale, idxs, raw_pts, raw_normals, n_raw


def load_normals(source, geom, n_raw):
    """
    Returns (n_raw, 3) unit normals aligned with the ORIGINAL input vertices, or None.
    source:
        path to .npy / .npz (first array) / .txt  -> (N, 3) array, same order as the input file
        "file"                                    -> read from the input file itself
                                                     (mesh vertex normals, or nx/ny/nz in a PLY)
    """
    normals = None
    if source == "file":
        if geom is None:
            raise ValueError("--normals file: the input is a .npz/.npy; normals are read from it "
                             "automatically if present.")
        if isinstance(geom, trimesh.Trimesh):
            normals = np.asarray(geom.vertex_normals)
        else:
            try:
                v = geom.metadata["_ply_raw"]["vertex"]["data"]
                normals = np.stack([v["nx"], v["ny"], v["nz"]], axis=1)
            except Exception:
                raise ValueError("--normals file: input has no normals (need a mesh, or a PLY "
                                 "with nx/ny/nz). Pass a .npy path instead.")
    elif source.endswith(".npy"):
        normals = np.load(source)
    elif source.endswith(".npz"):
        with np.load(source) as z:
            normals = z[z.files[0]]
    else:
        normals = np.loadtxt(source)

    normals = np.asarray(normals, dtype=np.float32)
    if normals.shape != (n_raw, 3):
        raise ValueError(f"Normals have shape {normals.shape}, expected {(n_raw, 3)} "
                         "(one per vertex of the input file, same order).")
    return normals / np.clip(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8, None)


def estimate_normals(pts, k=16):
    """PCA normals, sign-oriented away from the centroid (a heuristic)."""
    pts = np.asarray(pts, dtype=np.float64)
    _, nn = cKDTree(pts).query(pts, k=k)
    nb = pts[nn] - pts[nn].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, v = np.linalg.eigh(cov)
    normals = v[:, :, 0]
    flip = (normals * (pts - pts.mean(0))).sum(1) < 0
    normals[flip] *= -1
    return normals.astype(np.float32)


N_IOU, N_SURF = 100_000, 4096  # SuperQOptimization hard-codes these


def occupancy_from_mesh(mesh, vol_pts, max_extent):
    """Same approach as demo_optimization.py: voxelise + fill + lookup."""
    vox = mesh.voxelized(pitch=(max_extent * 1.1) / 100).fill()
    return np.asarray(vox.is_filled(vol_pts), dtype=bool)


def occupancy_from_normals(raw_pts, raw_normals, vol_pts, k=4):
    """Inside/outside from oriented normals: sign of (p - q) . n over the k nearest surface points."""
    _, nn = cKDTree(raw_pts).query(vol_pts, k=k)
    signed = np.einsum("mkj,mkj->mk", vol_pts[:, None, :] - raw_pts[nn], raw_normals[nn]).mean(1)
    return signed < 0


def build_external_data(geom, raw_pts, raw_normals, surf_pts, device, mode="auto"):
    """
    Build external_data for SuperQOptimization (per-object LISTS, as in demo_optimization.py):
        points      : 4096 surface points
        points_iou  : 100,000 volume points in a cube around the object
        occupancies : bool inside/outside for each volume point

    mode (where occupancies come from):
        mesh        voxelise + fill the input mesh (complete shapes)
        normals     sign test against oriented normals (COMPLETE, densely scanned shapes only)
        prediction  placeholder; optimise_handler() replaces it with the occupancy of the
                    feed-forward prediction. Use for partial / occluded inputs.
        auto        mesh if the input is a mesh, otherwise prediction
    """
    raw_pts = np.asarray(raw_pts, dtype=np.float32)
    surf_pts = np.asarray(surf_pts, dtype=np.float32)
    assert surf_pts.shape == (N_SURF, 3), surf_pts.shape
    is_mesh = isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0
    if mode == "auto":
        mode = "mesh" if is_mesh else "prediction"
    if mode == "mesh" and not is_mesh:
        raise ValueError("--occupancy mesh needs a mesh input.")

    lo, hi = raw_pts.min(0), raw_pts.max(0)
    center, max_extent = (lo + hi) / 2, float((hi - lo).max())
    half = max_extent * (1.5 if mode == "prediction" else 1.1) / 2  # more room for the unseen side
    vol_pts = np.random.uniform(center - half, center + half, (N_IOU, 3)).astype(np.float32)

    if mode == "mesh":
        print("Occupancies: from mesh (voxelise + fill).")
        occ = occupancy_from_mesh(geom, vol_pts, max_extent)
    elif mode == "normals":
        if raw_normals is None:
            print("WARNING: no normals given -> PCA normals oriented away from the centroid; "
                  "unreliable for concave shapes.")
            raw_normals = estimate_normals(raw_pts)
        print("Occupancies: from normals (assumes a complete, densely sampled surface).")
        occ = occupancy_from_normals(raw_pts, raw_normals, vol_pts)
    elif mode == "prediction":
        print("Occupancies: anchored to the feed-forward prediction (partial-input mode).")
        occ = np.zeros(N_IOU, dtype=bool)  # placeholder, replaced after SuperQOptimization init
    else:
        raise ValueError(mode)

    t = lambda a, dt: torch.tensor(a, dtype=dt, device=device)
    return {
        "points": [t(surf_pts, torch.float32)],
        "points_iou": [t(vol_pts, torch.float32)],
        "occupancies": [t(occ, torch.bool)],
    }


# --------------------------------------------------------------------------- #
# Optimisation (mirrors superflex/evaluate/optimize.py for a batch of one)
# --------------------------------------------------------------------------- #
def optimise_handler(pred_handler, external_data, optim_cfg, device, num_epochs,
                     anchor_to_prediction=False):
    indices = [0]
    superq = SuperQOptimization(
        pred_handler=pred_handler,
        indices=indices,
        device=device,
        external_data=external_data,
        cfg=optim_cfg,
    )
    if anchor_to_prediction:
        # IoU target = occupancy of the initial prediction, so the (invalid for partial scans)
        # ground-truth IoU term just keeps the shape near the prediction while the surface-SDF
        # term pulls primitives onto the observed points.
        with torch.no_grad():
            sdfs = superq.forward()["sdfs"]
            superq.occupancies[0] = sdfs[0, :superq.M_points_iou] < 0
            print(f"Anchor occupancy: {superq.occupancies[0].float().mean():.1%} of volume points inside")
    optimizer = torch.optim.Adam(superq.get_param_groups())

    best_loss, best_params = float("inf"), None
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        loss, _ = superq.compute_losses(superq.forward())
        batch_loss = loss.mean()
        if torch.isnan(batch_loss):
            print(f"nan loss at epoch {epoch}")
            break
        batch_loss.backward()
        optimizer.step()

        with torch.no_grad():
            cur = loss[0].item()
            if cur < best_loss:
                best_loss = cur
                best_params = {
                    k: getattr(superq, k)[0].clone()
                    for k in ("raw_scale", "raw_exponents", "raw_rotation", "translation",
                              "raw_tapering", "raw_bending")
                    if hasattr(superq, k)
                }

    with torch.no_grad():
        if best_params is not None:
            for k, v in best_params.items():
                getattr(superq, k)[0].copy_(v)
    print(f"Best optimisation loss: {best_loss:.6f}")

    superq.update_handler(compute_meshes=False)  # writes back into pred_handler in place

    del superq, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Handler -> dict (round-trips through save_npz so no attribute names are assumed)
# --------------------------------------------------------------------------- #
def handler_to_dict(pred_handler):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tmp.npz")
        pred_handler.save_npz(p)
        with np.load(p, allow_pickle=True) as z:
            out = {}
            for k in z.files:
                a = z[k]
                out[k] = torch.from_numpy(a) if a.dtype.kind in "fiub" else a
    return out


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point_cloud", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True, help="model config.yaml")
    ap.add_argument("--output", default="superflex_output.pt")
    ap.add_argument("--z_up", action="store_true")
    ap.add_argument("--no_normalize", action="store_true")
    ap.add_argument("--no_optimise", action="store_true")
    ap.add_argument("--occupancy", default="auto", choices=["auto", "mesh", "normals", "prediction"],
                    help="source of the IoU target. auto = mesh if the input is a mesh, else "
                         "prediction (right for partial/occluded clouds). 'normals' only for "
                         "complete, densely sampled, outward-oriented clouds.")
    ap.add_argument("--normals", default=None,
                    help="(N,3) normals as .npy/.npz/.txt in input order, or 'file'. Only used with "
                         "--occupancy normals")
    ap.add_argument("--optim_config_dir", default="configs/evaluate",
                    help="hydra config dir containing optimize.yaml")
    ap.add_argument("--optim_config_name", default="optimize")
    ap.add_argument("--num_epochs", type=int, default=None, help="default: cfg.num_epochs or 1000")
    ap.add_argument("--name", default="chair", help="3rd arg given to PredictionHandler.from_outdict")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    normalize = not args.no_normalize

    # ---- model ----
    configs = OmegaConf.load(args.config)
    model = SuperFlex(configs.superflex).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    np.random.seed(0)
    random.seed(0)
    geom, pts_np, translation, scale, idxs, raw_pts, raw_normals, n_raw = load_points(
        args.point_cloud, normalize, args.z_up)
    if args.normals == "file":
        raw_normals = load_normals("file", geom, n_raw)
    elif args.normals:
        raw_normals = load_normals(args.normals, geom, n_raw)
    points = torch.from_numpy(pts_np).unsqueeze(0).to(device).float()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    with torch.no_grad():
        outdict = model(points)
        for k in outdict:
            if isinstance(outdict[k], torch.Tensor):
                outdict[k] = outdict[k].cpu()
        translation_b, scale_b = np.array([translation]), np.array([scale])
        outdict = denormalize_outdict(outdict, translation_b, scale_b, args.z_up)
        points = denormalize_points(points.cpu(), translation_b, scale_b, args.z_up)

    pred_handler = PredictionHandler.from_outdict(outdict, points, [args.name])
    before = handler_to_dict(pred_handler)  # snapshot BEFORE optimisation

    # ---- test-time optimisation ----
    after = None
    if not args.no_optimise:
        optim_cfg, num_epochs = None, args.num_epochs or 1000
        try:
            import hydra
            with hydra.initialize_config_dir(config_dir=os.path.abspath(args.optim_config_dir),
                                             version_base=None):
                cfg = hydra.compose(config_name=args.optim_config_name)
            optim_cfg = cfg.optimization
            num_epochs = args.num_epochs or cfg.get("num_epochs", 1000)
        except Exception as e:
            print(f"Could not load optimisation config ({e}); using defaults.")

        surf = torch.as_tensor(np.asarray(points)).float().reshape(-1, 3).numpy()
        external = build_external_data(geom, raw_pts, raw_normals, surf, device, args.occupancy)
        anchor = args.occupancy == "prediction" or (
            args.occupancy == "auto" and not (isinstance(geom, trimesh.Trimesh) and len(geom.faces) > 0))
        optimise_handler(pred_handler, external, optim_cfg, device, num_epochs,
                         anchor_to_prediction=anchor)
        after = handler_to_dict(pred_handler)

    result = {
        "point_cloud": torch.as_tensor(np.asarray(points)).float().reshape(-1, 3),
        "superquadrics_before": before,
        "superquadrics_after": after,
        "meta": {
            "input_path": args.point_cloud,
            "checkpoint": args.checkpoint,
            "z_up": args.z_up,
            "normalized": normalize,
            "translation": translation,
            "scale": scale,
        },
    }
    torch.save(result, args.output)
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
