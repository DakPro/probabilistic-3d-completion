import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
REPO_DIR = HERE.parent / "latent-variable-superflex"
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch
from tqdm import tqdm

from eval import CachedShapeNet, EqualDistanceSamplerSQ, chamfer_l1, superquadrics_to_surf_and_occ
from samplers import string_to_sampler
from superflex.loss.utils import parametric_to_points_extended, sdf_batch

_LOGGED_BACKEND = False

@torch.no_grad()
def occupancy_per_completion(out_k: dict, pts: torch.Tensor) -> torch.Tensor:
    """(K, N) bool: is each point inside any active primitive of each completion.
    Same rule as superquadrics_to_surf_and_occ in eval.py."""
    K = out_k["scale"].shape[0]
    sdfs = sdf_batch(pts.unsqueeze(0).expand(K, -1, -1), out_k)   # (K, P, N)
    active = out_k["exist"].reshape(K, -1) > 0.5                  # (K, P)
    return ((sdfs < 0) & active.unsqueeze(-1)).any(dim=1)


def _pick_key(d: dict, *candidates: str) -> torch.Tensor:
    for k in candidates:
        if k in d and torch.is_tensor(d[k]):
            return d[k]
    raise KeyError(f"None of {candidates} found in out_k; keys: {list(d.keys())}")


def _fallback_surface_grid(trans, rot, scale, shape, taper, bend_k, bend_a, eta_1d, omega_1d) -> np.ndarray:
    """Analytical superquadric surface grid (M, n_u, n_v, 3) with tapering and 3-axis Barr bending."""
    t_np = trans[0].cpu().numpy()
    r_np = rot[0].cpu().numpy()
    s_np = scale[0].cpu().numpy()
    e_np = shape[0].cpu().numpy()
    tp_np = taper[0].cpu().numpy()
    bk_np = bend_k[0].cpu().numpy()  # (M, 3) or (M, 1)
    ba_np = bend_a[0].cpu().numpy()  # (M, 3) or (M, 1)
    M = s_np.shape[0]
    n_u, n_v = len(eta_1d), len(omega_1d)

    if r_np.ndim == 2 and r_np.shape[-1] == 4:
        q = r_np / np.maximum(np.linalg.norm(r_np, axis=-1, keepdims=True), 1e-8)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R = np.stack([
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ], axis=-1).reshape(M, 3, 3)
    else:
        R = r_np

    ETA, OMEGA = np.meshgrid(eta_1d.cpu().numpy(), omega_1d.cpu().numpy(), indexing="ij")

    def fexp(val, p):
        return np.sign(val) * (np.abs(val) ** p)

    out = np.zeros((M, n_u, n_v, 3), dtype=np.float32)
    for m in range(M):
        sx, sy, sz = s_np[m]
        e1, e2 = e_np[m]
        ce = fexp(np.cos(ETA), e1)
        pts = np.stack([
            sx * ce * fexp(np.cos(OMEGA), e2),
            sy * ce * fexp(np.sin(OMEGA), e2),
            sz * fexp(np.sin(ETA), e1),
        ], axis=-1)

        # Linear tapering along Z
        if sz > 1e-6:
            pts[..., 0] *= (tp_np[m, 0] * pts[..., 2] / sz + 1.0)
            pts[..., 1] *= (tp_np[m, 1] * pts[..., 2] / sz + 1.0)

        # Sequential 3-axis Barr (1984) global bending
        n_axes = bk_np.shape[-1]
        for ax_i in range(n_axes):
            k = float(bk_np[m, ax_i])
            if abs(k) <= 1e-5:
                continue
            alpha = float(ba_np[m, ax_i])
            ca, sa = np.cos(alpha), np.sin(alpha)
            # Axis order: ax_i=2 bends along Z (using X,Y), ax_i=0 along X (Y,Z), ax_i=1 along Y (Z,X)
            u_idx = (ax_i + 1) % 3
            v_idx = (ax_i + 2) % 3
            w_idx = ax_i

            r = pts[..., u_idx] * ca + pts[..., v_idx] * sa
            R_inv = 1.0 / k
            gamma = pts[..., w_idx] * k
            r_new = R_inv - (R_inv - r) * np.cos(gamma)
            w_new = (R_inv - r) * np.sin(gamma)
            dr = r_new - r
            pts[..., u_idx] += dr * ca
            pts[..., v_idx] += dr * sa
            pts[..., w_idx] = w_new

        out[m] = pts @ R[m].T + t_np[m]
    return out


@torch.no_grad()
def build_superquadric_mesh(out_k: dict, sample_idx: int, n_u: int = 32, n_v: int = 33):
    """Build watertight quad faces, outward normals, centroids, and primitive IDs."""
    global _LOGGED_BACKEND

    trans = _pick_key(out_k, "translation", "trans", "t")[sample_idx : sample_idx + 1].contiguous()
    rot = _pick_key(out_k, "rotation", "rot", "rotate")[sample_idx : sample_idx + 1].contiguous()
    scale = _pick_key(out_k, "scale")[sample_idx : sample_idx + 1].contiguous()
    shape = _pick_key(out_k, "shape", "eps")[sample_idx : sample_idx + 1].contiguous()

    device = trans.device
    B, M = scale.shape[:2]

    taper = (
        out_k["tapering"][sample_idx : sample_idx + 1].contiguous()
        if "tapering" in out_k
        else torch.zeros(B, M, 2, device=device)
    )
    bend_k = (
        out_k["bending_k"][sample_idx : sample_idx + 1].contiguous()
        if "bending_k" in out_k
        else torch.zeros(B, M, 3, device=device)
    )
    bend_a = (
        out_k["bending_a"][sample_idx : sample_idx + 1].contiguous()
        if "bending_a" in out_k
        else torch.zeros(B, M, 3, device=device)
    )

    if "exist" in out_k:
        ex = out_k["exist"][sample_idx].reshape(-1)
        probs = torch.sigmoid(ex) if (ex.min() < 0.0 or ex.max() > 1.0) else ex
        active_mask = (probs > 0.5).cpu().numpy()
    else:
        active_mask = np.ones(M, dtype=bool)
    if not active_mask.any():
        active_mask[0] = True

    eta_1d = torch.linspace(-np.pi / 2 + 1e-3, np.pi / 2 - 1e-3, n_u, device=device)
    omega_1d = torch.linspace(-np.pi, np.pi, n_v, device=device)
    ETA, OMEGA = torch.meshgrid(eta_1d, omega_1d, indexing="ij")
    eta_flat = ETA.reshape(-1)
    omega_flat = OMEGA.reshape(-1)

    pts = None
    last_err = None
    for e_arg, o_arg in (
        (eta_flat.view(1, 1, -1).repeat(1, M, 1), omega_flat.view(1, 1, -1).repeat(1, M, 1)),
        (eta_flat.unsqueeze(0).contiguous(), omega_flat.unsqueeze(0).contiguous()),
        (eta_flat.contiguous(), omega_flat.contiguous()),
        (ETA.view(1, 1, n_u, n_v).repeat(1, M, 1, 1), OMEGA.view(1, 1, n_u, n_v).repeat(1, M, 1, 1)),
        (eta_1d.contiguous(), omega_1d.contiguous()),
    ):
        try:
            pts = parametric_to_points_extended(
                trans, rot, scale, shape, taper, bend_k, bend_a, e_arg, o_arg
            )
            break
        except Exception as e:
            last_err = e
            continue

    if pts is not None:
        if not _LOGGED_BACKEND:
            print(f"[Renderer] Using SuperFlex parametric_to_points_extended (max |bending_k|={bend_k.abs().max().item():.3f})")
            _LOGGED_BACKEND = True
        grid = pts.reshape(M, n_u, n_v, 3).cpu().numpy()
    else:
        if not _LOGGED_BACKEND:
            print(f"[Renderer] Using 3-axis analytical fallback (parametric_to_points_extended error: {last_err})")
            _LOGGED_BACKEND = True
        grid = _fallback_surface_grid(trans, rot, scale, shape, taper, bend_k, bend_a, eta_1d, omega_1d)

    t_centers = trans[0].cpu().numpy()
    all_quads, all_normals, all_centers, all_ids = [], [], [], []

    for m in range(M):
        if not active_mask[m]:
            continue
        V = grid[m]
        quads = np.stack([V[:-1, :-1], V[1:, :-1], V[1:, 1:], V[:-1, 1:]], axis=-2).reshape(-1, 4, 3)
        centers = quads.mean(axis=1)

        n = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
        norms = np.linalg.norm(n, axis=-1, keepdims=True)
        valid = norms[:, 0] > 1e-10
        quads, centers, n = quads[valid], centers[valid], n[valid] / norms[valid]

        flip = (n * (centers - t_centers[m])).sum(axis=-1) < 0.0
        n[flip] *= -1.0

        all_quads.append(quads)
        all_normals.append(n)
        all_centers.append(centers)
        all_ids.append(np.full(len(quads), m, dtype=np.int32))

    return (
        np.concatenate(all_quads, axis=0),
        np.concatenate(all_normals, axis=0),
        np.concatenate(all_centers, axis=0),
        np.concatenate(all_ids, axis=0),
    )


def shade_faces(base_rgb: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Two-light studio shading for (N, 3) RGB colors."""
    key_light = np.array([-0.45, 0.78, 0.55], dtype=np.float32)
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([0.65, 0.35, -0.50], dtype=np.float32)
    fill_light /= np.linalg.norm(fill_light)

    ndotl1 = np.clip(normals @ key_light, 0.0, 1.0)
    ndotl2 = np.clip(normals @ fill_light, 0.0, 1.0)
    intensity = 0.36 + 0.52 * ndotl1 + 0.14 * (ndotl1 ** 8) + 0.18 * ndotl2
    shaded = np.clip(base_rgb * intensity[:, None], 0.0, 1.0)
    return np.concatenate([shaded, np.ones((len(shaded), 1), dtype=np.float32)], axis=-1)


def render_shaded_mesh(ax, quads: np.ndarray, normals: np.ndarray, base_rgb: np.ndarray):
    rgba = shade_faces(base_rgb, normals)
    poly = Poly3DCollection(
        quads,
        facecolors=rgba,
        edgecolors="none",
        linewidths=0.0,
        antialiased=True,
        zsort="average",
    )
    ax.add_collection3d(poly)


def compute_auroc(errors: np.ndarray, uncertainty: np.ndarray) -> float:
    pos = errors > 0.5
    n_pos = int(pos.sum())
    n_neg = len(errors) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(uncertainty)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(uncertainty) + 1)
    u_sorted = uncertainty[order]
    i = 0
    while i < len(u_sorted):
        j = i + 1
        while j < len(u_sorted) and u_sorted[j] == u_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def setup_3d_ax(ax, title: str | None = None, lim: float = 0.42):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])
    try:
        ax.view_init(elev=22, azim=-52, vertical_axis="y")
    except TypeError:
        ax.view_init(elev=22, azim=-52)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=2)


def main():
    import json

    ap = argparse.ArgumentParser(description="Render 3D shaded multi-sample completions and uncertainty heatmaps.")
    ap.add_argument("--model", default="head-latent", choices=list(string_to_sampler.keys()))
    ap.add_argument("--ckpt", required=True, help="Path to trained checkpoint (.pt)")
    ap.add_argument("--config", required=True, help="Path to config.yaml")
    ap.add_argument("--sampler_args", default="{}", help="JSON dict of extra sampler options, as in eval.py")
    ap.add_argument("--name", default=None, help="Model name in the column titles (default: --model)")
    ap.add_argument("--det_ckpt", default=None, help="Optional deterministic baseline checkpoint (.pt)")
    ap.add_argument("--det_config", default=None, help="Optional deterministic config.yaml")
    ap.add_argument("--det_model", default="deterministic", choices=list(string_to_sampler.keys()),
                    help="Sampler for the baseline column (multi-head also loads K=1 checkpoints)")
    ap.add_argument("--partial_cache", required=True, help="Input cache, built by build_cache.py (has the GT surface)")
    ap.add_argument("--clean_cache", default=None,
                    help="Only for old caches without GT 'surface' points (wrong frame, see eval.py)")
    ap.add_argument("--K", type=int, default=10, help="Number of samples")
    ap.add_argument("--indices", type=int, nargs="+", default=None, help="Optional chair indices to plot (one row each)")
    ap.add_argument("--scan_objects", type=int, default=120, help="Objects to scan when auto-picking 3 examples")
    ap.add_argument("--show", default="first", choices=["first", "diverse"],
                    help="Completion columns: the best guess and the next two ('first'), or the best guess "
                         "and the two completions that differ most from it, by occupancy IoU ('diverse')")
    ap.add_argument("--lim", default="0.42", help="Axis half-width, or 'auto' to fit each object's GT surface")
    ap.add_argument("--err_vmax", type=float, default=0.14, help="Upper bound for surface distance error colorbar")
    ap.add_argument("--seed", type=int, default=0, help="Object i is sampled with seed + i, as in eval.py")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out_prefix", default="chair_3d_gallery", help="Output filename prefix")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    name = args.name or args.model

    sampler = string_to_sampler[args.model](args.ckpt, args.config, args.device, **json.loads(args.sampler_args))
    surf_sampler = EqualDistanceSamplerSQ(n_samples=256, D_eta=0.05, D_omega=0.05)  # as eval.py
    det_sampler = None
    if args.det_ckpt is not None:
        det_cfg = args.det_config if args.det_config is not None else args.config
        det_sampler = string_to_sampler[args.det_model](args.det_ckpt, det_cfg, args.device)

    partial_ds = CachedShapeNet(args.partial_cache)
    n_total = len(partial_ds)
    # GT surface in the input's frame (see eval.py): the cache's own 'surface' points
    clean_by_id = None
    if "surface" not in partial_ds.data:
        assert args.clean_cache, f"{args.partial_cache} has no GT 'surface' points: rebuild it with build_cache.py"
        print("WARNING: GT surface from the clean cache, which is in a different frame; the error column will be off.")
        clean_ds = CachedShapeNet(args.clean_cache)
        clean_by_id = {str(clean_ds.model_ids[i]): clean_ds[i]["points"] for i in range(len(clean_ds))}

    def get_item(idx: int):
        sample = partial_ds[idx]
        x_in = sample["points"].to(args.device).float()
        q_pts = sample["points_iou"].to(args.device).float()
        q_occ = sample["occupancies"].to(args.device).bool()
        gt = sample["surface"] if clean_by_id is None else clean_by_id[str(partial_ds.model_ids[idx])]
        return x_in, q_pts, q_occ, gt.to(args.device).float()

    def sample_object(idx: int, x_in: torch.Tensor):
        torch.manual_seed(args.seed + idx)  # the same completions whether scanned, picked or in eval.py
        np.random.seed(args.seed + idx)
        out_k = sampler.sample_superquadrics(x_in, K=args.K)
        best = sampler.native_best_idx(out_k)
        if best is None:  # no native best guess: the medoid, as eval.py's A1 (same surface sampling and RNG state)
            surf, _ = superquadrics_to_surf_and_occ(out_k, x_in[:1], surf_sampler)
            graded = [k for k in range(surf.shape[0]) if k not in set(sampler.vote_only_idx(out_k))]
            D = torch.stack([torch.stack([chamfer_l1(surf[i], surf[j]) for j in graded]) for i in graded])
            best = graded[int(D.sum(dim=1).argmin())] if len(graded) > 1 else graded[0]
        return out_k, best

    if args.indices is not None:
        selected = [(idx, f"Object #{idx}") for idx in args.indices]
    else:
        n_scan = min(n_total, args.scan_objects)
        records = []
        for idx in tqdm(range(n_scan), desc="Scanning chairs for high/median/low AUROC"):
            x_in, q_pts, q_occ, _ = get_item(idx)
            out_k, _ = sample_object(idx, x_in)
            p_in = occupancy_per_completion(out_k, q_pts).float().mean(0).cpu().numpy()
            y_gt = q_occ.cpu().numpy()
            y_hat = p_in > 0.5

            inter = np.logical_and(y_gt, y_hat).sum()
            union = np.logical_or(y_gt, y_hat).sum()
            iou = float(inter / union) if union > 0 else 0.0
            unc = 1.0 - np.abs(2.0 * p_in - 1.0)
            auroc = compute_auroc((y_hat != y_gt).astype(np.float64), unc)
            records.append((idx, auroc, iou))

        records.sort(key=lambda r: r[1])
        low_rec = records[max(0, int(0.10 * len(records)))]
        med_rec = records[len(records) // 2]
        high_rec = records[min(len(records) - 1, int(0.90 * len(records)))]
        selected = [
            (high_rec[0], f"High Calibration\n(Idx {high_rec[0]} | AUROC={high_rec[1]:.2f}, IoU={high_rec[2]:.2f})"),
            (med_rec[0], f"Median Calibration\n(Idx {med_rec[0]} | AUROC={med_rec[1]:.2f}, IoU={med_rec[2]:.2f})"),
            (low_rec[0], f"Failure / Ambiguous Case\n(Idx {low_rec[0]} | AUROC={low_rec[1]:.2f}, IoU={low_rec[2]:.2f})"),
        ]

    has_det = det_sampler is not None
    col_titles = ["Partial input X"]
    if has_det:
        col_titles.append("Deterministic\nbaseline")
    if args.show == "diverse":
        col_titles += [f"{name}\nbest guess", f"{name}\nmost different", f"{name}\n2nd most different"]
    else:
        col_titles += [f"{name}\nbest guess", f"{name}\nsample 2", f"{name}\nsample 3"]
    col_titles += [
        f"Surface uncertainty\nu(x), K={args.K}",
        "Surface error\nd(x, GT)",
    ]
    n_cols = len(col_titles)
    n_rows = len(selected)

    fig = plt.figure(figsize=(2.9 * n_cols, 3.1 * n_rows), dpi=args.dpi)
    prim_cmap = plt.get_cmap("tab20")
    unc_cmap = plt.get_cmap("plasma")
    err_cmap = plt.get_cmap("YlOrRd")
    info = []

    for r_idx, (obj_idx, row_label) in enumerate(selected):
        x_in_t, q_pts_t, q_occ_t, gt_surf_t = get_item(obj_idx)
        out_k, best = sample_object(obj_idx, x_in_t)
        K_actual = next(v.shape[0] for v in out_k.values() if torch.is_tensor(v) and v.ndim >= 2)
        scores = getattr(sampler, "scores", None)  # multi-head: the score head's logits
        probs = torch.softmax(scores.float(), 0).tolist() if scores is not None and K_actual > 1 else None
        # vote-only completions count in u(x) but are not the method's own, so they are not shown
        rest = [k for k in range(K_actual) if k != best and k not in set(sampler.vote_only_idx(out_k))]
        if args.show == "diverse":
            occ = occupancy_per_completion(out_k, q_pts_t)
            sim = ((occ & occ[best]).sum(1).float() / (occ | occ[best]).sum(1).float().clamp_min(1)).tolist()
            rest.sort(key=lambda k: sim[k])
        elif probs is not None:
            rest.sort(key=lambda k: -probs[k])
        order = ([best] + rest)[:3]
        x_in_np = x_in_t.cpu().numpy()
        lim = float(gt_surf_t.abs().max() * 1.08) if args.lim == "auto" else float(args.lim)

        col = 0

        # Column 1: Partial Input X
        ax = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + col + 1, projection="3d")
        setup_3d_ax(ax, col_titles[col] if r_idx == 0 else None, lim=lim)
        ax.scatter(
            x_in_np[:, 0], x_in_np[:, 1], x_in_np[:, 2],
            c="#235789", s=4.0, alpha=0.90, edgecolors="none", depthshade=True,
        )
        ax.text2D(-0.06, 0.5, row_label, transform=ax.transAxes, va="center", ha="right", fontsize=10, fontweight="bold")
        col += 1

        # Optional Column 2: Deterministic Baseline
        if has_det:
            det_out = det_sampler.sample_superquadrics(x_in_t, K=1)
            d_quads, d_norms, _, d_ids = build_superquadric_mesh(det_out, 0, n_u=32, n_v=33)
            d_rgb = prim_cmap(d_ids % 20)[:, :3]
            ax = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + col + 1, projection="3d")
            setup_3d_ax(ax, col_titles[col] if r_idx == 0 else None, lim=lim)
            render_shaded_mesh(ax, d_quads, d_norms, d_rgb)
            col += 1

        # Columns: the best guess and two more completions
        for k in order:
            s_quads, s_norms, s_centers, s_ids = build_superquadric_mesh(out_k, k, n_u=32, n_v=33)
            s_rgb = prim_cmap(s_ids % 20)[:, :3]
            ax = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + col + 1, projection="3d")
            setup_3d_ax(ax, col_titles[col] if r_idx == 0 else None, lim=lim)
            render_shaded_mesh(ax, s_quads, s_norms, s_rgb)
            if probs is not None:
                ax.text2D(0.5, 0.92, f"π={probs[k]:.2f}", transform=ax.transAxes, ha="center", fontsize=8)
            col += 1

        # Evaluate surface uncertainty u(x) on the best guess's surface
        s_quads, s_norms, s_centers, _ = build_superquadric_mesh(out_k, best, n_u=32, n_v=33)
        probe_pts = torch.from_numpy(s_centers - 0.004 * s_norms).to(args.device).float()
        p_surf = occupancy_per_completion(out_k, probe_pts).float().mean(dim=0).cpu().numpy()
        unc_surf = 1.0 - np.abs(2.0 * p_surf - 1.0)

        # Column: Shaded 3D Surface Uncertainty Heatmap u(x)
        unc_rgb = unc_cmap(np.clip(unc_surf, 0.0, 1.0))[:, :3]
        ax = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + col + 1, projection="3d")
        setup_3d_ax(ax, col_titles[col] if r_idx == 0 else None, lim=lim)
        render_shaded_mesh(ax, s_quads, s_norms, unc_rgb)
        col += 1

        # Column: Continuous 3D Surface Error Map d(x, GT)
        surf_t = torch.from_numpy(s_centers).to(args.device).float()
        dists = torch.cdist(surf_t, gt_surf_t).min(dim=1).values.cpu().numpy()
        err_norm = np.clip(dists / args.err_vmax, 0.0, 1.0)
        err_rgb = err_cmap(err_norm)[:, :3]

        ax = fig.add_subplot(n_rows, n_cols, r_idx * n_cols + col + 1, projection="3d")
        setup_3d_ax(ax, col_titles[col] if r_idx == 0 else None, lim=lim)
        render_shaded_mesh(ax, s_quads, s_norms, err_rgb)
        info.append({"index": obj_idx, "model_id": str(partial_ds.model_ids[obj_idx]), "row": row_label,
                     "best_guess": best, "columns": order, "probs": probs})

    # Dual bottom colorbars aligned under the last two columns
    sm_unc = plt.cm.ScalarMappable(cmap=unc_cmap, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm_unc.set_array([])
    cbar_ax1 = fig.add_axes([0.67, 0.035, 0.13, 0.018])
    cbar1 = fig.colorbar(sm_unc, cax=cbar_ax1, orientation="horizontal")
    cbar1.set_label("Uncertainty u(x)", fontsize=9.5)
    cbar1.ax.tick_params(labelsize=8.5)

    sm_err = plt.cm.ScalarMappable(cmap=err_cmap, norm=plt.Normalize(vmin=0.0, vmax=args.err_vmax))
    sm_err.set_array([])
    cbar_ax2 = fig.add_axes([0.83, 0.035, 0.13, 0.018])
    cbar2 = fig.colorbar(sm_err, cax=cbar_ax2, orientation="horizontal")
    cbar2.set_label("Surface Error d(x, GT)", fontsize=9.5)
    cbar2.ax.tick_params(labelsize=8.5)

    plt.subplots_adjust(left=0.14, right=0.99, top=0.92, bottom=0.09, wspace=-0.04, hspace=0.06)
    fig.savefig(f"{args.out_prefix}.png", dpi=args.dpi, bbox_inches="tight")
    fig.savefig(f"{args.out_prefix}.pdf", bbox_inches="tight")
    with open(f"{args.out_prefix}.json", "w") as f:  # the rows, so another model can show the same chairs
        json.dump({"indices": [i for i, _ in selected], "rows": info,
                   "settings": {k: v for k, v in vars(args).items()}}, f, indent=1)
    print("picked indices:", " ".join(str(i) for i, _ in selected))
    print(f"Saved {args.out_prefix}.png, .pdf and .json")


if __name__ == "__main__":
    main()