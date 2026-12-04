"""
Evaluate any model checkpoint on A1-A3 (vs. deterministic)
and B1-B4 (probabilistic quality & uncertainty) metrics.

Usage:
    python model-evaluation-standard/eval.py \
        --model head-latent \
        --ckpt /content/drive/MyDrive/mvp-cache/runs/model/epoch_20.pt \
        --config /content/drive/MyDrive/mvp-cache/runs/model/config.yaml \
        --partial_cache data/cache/val_chair_occluded.pt \
        --K 10 --out results_k10.json

The standard input cache is built by build_cache.py (see README.md). It stores the GT surface in
the cache's own frame, which every Chamfer-based metric uses.

Output JSON:
    "metrics"        mean of each metric over the objects where it is defined (NaN skipped)
    "objects_scored" how many objects each mean is over (e.g. B2 is undefined when nothing is wrong)
    "per_object"     one row per object, keyed by model_id, so two results files can be compared
                     object by object (see compare_results.py); undefined values are null
The ground-truth surface for every Chamfer-based metric is the input cache's own 'surface' points
(caches built by build_cache.py, or the team cache builder with --surface). Each cache is
normalised by its own input points, so a different cache's points are in a different frame: the
clean cache (--clean_cache) is only a fallback for old caches without 'surface', and it gives
shifted / scaled ground truth for occluded or partial inputs.

Completion surfaces are sampled in proportion to primitive area (see superquadrics_to_surf_and_occ).

Experimental, only with --vote_metrics: A1_vote_* / A3_vote_unseen_iou score the majority-vote shape (vote_shape.py): the points inside more
than half of all K completions. IoU uses p > 0.5 at the query points; Chamfer uses points sampled
on the marching-cubes mesh of p at level 0.5 (128^3 grid). It needs no ground truth to pick, like the
medoid, but is the consensus of every completion rather than one of them. For K = 1 it is the single
completion (Chamfer differs slightly: mesh vs primitive surface sampling).

Sampler.vote_only_idx: completions that vote in p(x) (B2, B3, the vote shape) but are not graded
individually (A1 medoid, A2, A3 medoid, B1). Used by resampling-gpis for its plain SuperFlex
completion.

B1_energy_score_occ is the energy score with each completion as its occupancy vector at the query
points and Euclidean distance (strictly proper; B1's Chamfer distance has no such guarantee). See
occupancy_energy_score.

B2 (error-detection AUROC) is computed on the near-surface band: query points within
B2_BAND = 0.05 of the GT surface. The query points are uniform in the box, and far-away empty space
that every method gets right would otherwise inflate it. The band depends only on the ground truth,
so every method is scored on the same points (it used to include each method's own predicted
surfaces, which let a method with scattered parts add easy points to its own score).
'B2_auroc_unseen' is the unseen part of that band; 'B2_auroc_all' is the all-points value.
B4 scores the query points outside the band, where parts that do not exist show up:
'B4_far_mean_err' is the mean |p - y| (for empty points, the mean fraction of completions that fill
them). It counts every completion's extra parts even when the completions put them in different
places, which a majority-vote error rate would miss.
B3 (sparsification, AUSE) uses the same points and uncertainty as B2. 'B3_ause_rel' divides by a
random ordering's AUSE (0 = perfect, 1 = random), which makes objects with different error rates
comparable; 'B3_ause' is the raw area (lower is better) and also shrinks as accuracy improves.
B2 and B3 are NaN (not 0.5) for an object whose majority vote has no wrong points (or no right points) in
the set, since AUROC is undefined there; such objects are left out of the mean.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

SIBLING_DIR = Path(__file__).resolve().parent.parent / "latent-variable-superflex"
if str(SIBLING_DIR) not in sys.path:
    sys.path.insert(0, str(SIBLING_DIR))

from samplers import string_to_sampler
from superflex.data.cache import CachedShapeNet
from superflex.loss.sampler import EqualDistanceSamplerSQ
from superflex.loss.utils import parametric_to_points_extended, sdf_batch


# --------------------------------------------------------------------------- #
# 1. Superquadrics -> Surface Point Clouds & Query Occupancies
# --------------------------------------------------------------------------- #
def _deformed_points(outdict: dict, etas: torch.Tensor, omegas: torch.Tensor) -> torch.Tensor:
    """Points at angles (eta, omega) of shape (K, P, N) on every primitive, with tapering and
    bending applied, in world coordinates: (K, P, N, 3)."""
    return parametric_to_points_extended(
        outdict["trans"], outdict["rotate"], outdict["scale"], outdict["shape"],
        outdict["tapering"], outdict["bending_k"], outdict["bending_a"], etas, omegas,
    )


def _quarter_angles(e: torch.Tensor, n: int) -> torch.Tensor:
    """Angles in [0, pi/2] for exponent e (K, P): uniform, plus ones that space cos(t)^e and
    sin(t)^e evenly. Boxy shapes (small e) push uniform angles onto the edges; the extra angles keep
    the grid evenly spread over flat faces too. Returns (K, P, 3n)."""
    s = torch.linspace(0, 1, n, device=e.device, dtype=e.dtype).expand(*e.shape, n)
    p = s ** (1.0 / e.clamp(min=0.05).unsqueeze(-1))
    uniform = s * (np.pi / 2)
    return torch.cat([uniform, torch.asin(p.clamp(max=1)), torch.acos(p.clamp(max=1))], dim=-1)


@torch.no_grad()
def primitive_areas(outdict: dict, n: int = 24) -> torch.Tensor:
    """Surface area of every primitive, (K, P): the area of a triangle mesh on an (eta, omega)
    grid spaced for each primitive's shape exponents, with the same tapering and bending as the
    surface points. Within 1% of the exact area for spheres down to near-boxes (e = 0.1)."""
    shape = outdict["shape"]
    K, P = shape.shape[:2]
    qe = _quarter_angles(shape[..., 0], n)  # eta in [0, pi/2]
    qo = _quarter_angles(shape[..., 1], n)  # omega in [0, pi/2]
    eta = torch.cat([-qe, qe], dim=-1).sort(dim=-1).values                        # [-pi/2, pi/2]
    omega = torch.cat([qo, np.pi - qo, -qo, qo - np.pi], dim=-1).sort(dim=-1).values  # [-pi, pi]
    n_eta, n_omega = eta.shape[-1], omega.shape[-1]
    E = eta.unsqueeze(-1).expand(K, P, n_eta, n_omega).reshape(K, P, -1)
    O = omega.unsqueeze(-2).expand(K, P, n_eta, n_omega).reshape(K, P, -1)
    g = _deformed_points(outdict, E, O).reshape(K, P, n_eta, n_omega, 3)
    a, b, c, d = g[:, :, :-1, :-1], g[:, :, 1:, :-1], g[:, :, 1:, 1:], g[:, :, :-1, 1:]
    # vector area of each grid quad (half the cross product of its diagonals): unlike splitting
    # quads into triangles, it does not over-count when thin rows zigzag across a sharp edge
    quad = torch.linalg.cross(c - a, d - b).norm(dim=-1)
    return 0.5 * quad.sum(dim=(-1, -2))


@torch.no_grad()
def superquadrics_to_surf_and_occ(
    outdict: dict,
    q_pts: torch.Tensor,              # (N_q, 3) query points
    sampler: EqualDistanceSamplerSQ,
    n_surf: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert K superquadric assemblies (batch dim = K) into (pred_surf, pred_occ).

    pred_surf: n_surf points spread over the active primitives in proportion to their surface
    area, so every part of the shape gets the same point density (a fixed number per primitive
    would over-weight small primitives in every Chamfer-based metric). Within a primitive the
    points come from SuperFlex's equal-distance sampler.
    pred_occ: a query point is inside if it is inside any active primitive.
    """
    scale, shape = outdict["scale"], outdict["shape"]
    K = scale.shape[0]
    exist = outdict["exist"].reshape(K, -1)
    active = exist > 0.5  # (K, P)

    # Angles in [-pi/2, pi/2] x [-pi, pi]; nudge exact zeros only, as SuperFlex's own loss does
    etas, omegas = sampler.sample_on_batch(scale.detach().cpu().numpy(), shape.detach().cpu().numpy())
    etas[etas == 0] += 1e-6
    omegas[omegas == 0] += 1e-6
    pts_per_prim = _deformed_points(outdict, scale.new_tensor(etas), scale.new_tensor(omegas))  # (K, P, N_s, 3)
    n_per_prim = pts_per_prim.shape[2]

    weights = primitive_areas(outdict) * active  # (K, P)
    pred_surf = []
    for k in range(K):
        w = weights[k]
        if not (w > 0).any():  # no active primitive: fall back to the most likely one
            w = torch.zeros_like(w)
            w[exist[k].argmax()] = 1.0
        prim = torch.multinomial(w, n_surf, replacement=True)
        j = torch.randint(0, n_per_prim, (n_surf,), device=w.device)
        pred_surf.append(pts_per_prim[k, prim, j])
    pred_surf = torch.stack(pred_surf, dim=0)  # (K, n_surf, 3)

    sdfs = sdf_batch(q_pts.unsqueeze(0).expand(K, -1, -1), outdict)  # (K, P, N_q): one SDF per primitive
    pred_occ = ((sdfs < 0) & active.unsqueeze(-1)).any(dim=1)  # (K, N_q) bool

    return pred_surf, pred_occ


# --------------------------------------------------------------------------- #
# 2. Evaluation Metrics (A1-A3 & B1-B2)
# --------------------------------------------------------------------------- #
def chamfer_l1(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Symmetric Chamfer-L1 (mean Euclidean NN distance) between (N, 3) and (M, 3)."""
    d = torch.cdist(a, b, p=2)
    return 0.5 * (d.min(dim=1).values.mean() + d.min(dim=0).values.mean())


UNSEEN_DIST = 0.05  # a query point is unseen if it is more than this from every observed point
B2_BAND = 0.05      # B2/B3 use query points within this distance of the GT surface; B4 the rest


def nearest_dist(a: torch.Tensor, b: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Distance from each point of a (N, 3) to its nearest point in b (M, 3), in chunks of a so
    the full N x M distance matrix is never held in memory."""
    return torch.cat([torch.cdist(a[i:i + chunk], b).min(dim=1).values for i in range(0, len(a), chunk)])


def error_auroc(wrong: torch.Tensor, u: torch.Tensor) -> float:
    """AUROC of uncertainty u for flagging wrong points. NaN when undefined: no points, or all of
    them right, or all of them wrong (there is nothing to rank)."""
    wrong = wrong.cpu().numpy()
    if wrong.all() or not wrong.any():
        return float("nan")
    return float(roc_auc_score(wrong, u.cpu().numpy()))


def sparsification(wrong: torch.Tensor, u: torch.Tensor, n_steps: int = 100) -> tuple[float, float]:
    """Sparsification error for occupancy (Ilg et al. 2018 style), returns (AUSE, AUSE_rel).

    Remove points from most to least uncertain; after removing a fraction f, the error is the
    fraction of the remaining points the majority vote gets wrong. The oracle removes the wrong
    points first. AUSE = mean gap between the two curves over f = 0, 0.01, ..., 0.99 (0 = perfect).
    AUSE_rel = AUSE / AUSE of a random ordering: 0 = perfect, 1 = no better than random.
    Points with equal u (common: u has only K/2+1 levels) are removed in proportion within the
    tie, i.e. the expected curve over random tie-breaking. NaN when no point is wrong."""
    wrong = wrong.double()
    N, E = len(wrong), float(wrong.sum())
    if N == 0 or E == 0:
        return float("nan"), float("nan")
    # cumulative (points removed, errors removed) at the end of each tie group, most uncertain first
    levels, inv = torch.unique(-u.double(), return_inverse=True)  # sorted ascending in -u
    cnt = torch.zeros(len(levels), dtype=torch.float64, device=u.device).index_add_(0, inv, torch.ones_like(wrong))
    err = torch.zeros(len(levels), dtype=torch.float64, device=u.device).index_add_(0, inv, wrong)
    cum_n = torch.cat([cnt.new_zeros(1), cnt.cumsum(0)]).cpu().numpy()
    cum_e = torch.cat([err.new_zeros(1), err.cumsum(0)]).cpu().numpy()
    m = np.arange(n_steps) / n_steps * N                       # points removed at each step
    removed = np.interp(m, cum_n, cum_e)                       # exact expectation within ties
    curve = (E - removed) / (N - m)
    oracle = np.maximum(E - m, 0) / (N - m)
    rand = np.full_like(curve, E / N)
    ause = float((curve - oracle).mean())
    return ause, ause / float((rand - oracle).mean())


def occupancy_energy_score(pred_occ: torch.Tensor, q_occ: torch.Tensor) -> float:
    """Energy score with each completion as its occupancy vector at the N query points and
    Euclidean distance between vectors (strictly proper, unlike Chamfer, which has no such
    guarantee). For 0/1 vectors the distance is sqrt(number of points where they differ); dividing
    by sqrt(N) makes it sqrt(fraction of points that differ). Same estimator as B1: mean distance
    to the GT minus half the mean distance over pairs j != k. pred_occ (K, N) bool, q_occ (N,) bool."""
    o, y = pred_occ.double(), q_occ.double()
    K, N = o.shape
    n = o.sum(dim=1)
    # number of differing points between 0/1 vectors a, b: |a| + |b| - 2 a.b (exact in float64)
    to_gt = (n + y.sum() - 2 * (o @ y)).clamp(min=0).sqrt()
    pair = (n[:, None] + n[None, :] - 2 * (o @ o.T)).clamp(min=0).sqrt()
    div = pair.sum() / (K * (K - 1)) if K > 1 else 0.0
    return float((to_gt.mean() - 0.5 * div) / N ** 0.5)


def binary_iou(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Volumetric IoU between two 1D boolean occupancy masks."""
    inter = (pred & gt).sum().float()
    union = (pred | gt).sum().float()
    return (inter / union).item() if union > 0 else 1.0


@torch.no_grad()
def evaluate_object(
    x_in: torch.Tensor,       # (N_in, 3)   observed partial scan
    y_gt: torch.Tensor,       # (N_gt, 3)   complete ground-truth surface points
    q_pts: torch.Tensor,      # (N_q, 3)    bounding-box query points
    q_occ: torch.Tensor,      # (N_q,) bool ground-truth occupancy at q_pts
    pred_surf: torch.Tensor,  # (K, N_s, 3) K predicted surface point clouds
    pred_occ: torch.Tensor,   # (K, N_q) bool K predicted occupancy masks
    native_best_idx: int | None = None,
    vote_only: list[int] | None = None,  # completions used only in p/u (B2, B3), not graded individually
    vote_metrics: bool = False,             # also score the majority-vote shape (A1_vote_*, A3_vote_*)
    vote_surf: torch.Tensor | None = None,  # (N_v, 3) surface points of the majority-vote shape (vote_shape.py)
) -> dict:
    K_all = pred_surf.shape[0]
    p = pred_occ.float().mean(dim=0)          # vote over all K completions (B2, B3, B4)
    keep = [k for k in range(K_all) if k not in set(vote_only or [])]
    pred_surf, pred_occ = pred_surf[keep], pred_occ[keep]
    K = len(keep)

    D = torch.zeros((K, K), device=x_in.device)
    for i in range(K):
        for j in range(i + 1, K):
            D[i, j] = D[j, i] = chamfer_l1(pred_surf[i], pred_surf[j])

    # A1. Best-guess IoU & Chamfer-L1 (via Medoid + optional native best guess)
    medoid = int(D.sum(dim=1).argmin().item()) if K > 1 else 0
    out = {
        "A1_medoid_iou": binary_iou(pred_occ[medoid], q_occ),
        "A1_medoid_cd_l1": chamfer_l1(pred_surf[medoid], y_gt).item(),
    }
    if native_best_idx is not None:
        native_best_idx = keep.index(native_best_idx)
        out["A1_native_iou"] = binary_iou(pred_occ[native_best_idx], q_occ)
        out["A1_native_cd_l1"] = chamfer_l1(pred_surf[native_best_idx], y_gt).item()

    # optional (--vote_metrics): A1/A3 for the majority-vote shape (p > 0.5 over all K completions)
    vote_occ = p > 0.5
    if vote_metrics:
        out["A1_vote_iou"] = binary_iou(vote_occ, q_occ)
        out["A1_vote_cd_l1"] = chamfer_l1(vote_surf, y_gt).item() if vote_surf is not None else float("nan")

    # A2. Unidirectional Chamfer Distance (Observed -> Prediction)
    ucd_per_k = [torch.cdist(x_in, pred_surf[k]).min(dim=1).values.mean().item() for k in range(K)]
    out["A2_ucd_mean"] = sum(ucd_per_k) / K
    out["A2_ucd_worst"] = max(ucd_per_k)

    # A3. IoU on Unseen Regions (> UNSEEN_DIST away from all observed points)
    unseen = nearest_dist(q_pts, x_in) > UNSEEN_DIST
    out["A3_unseen_iou"] = binary_iou(pred_occ[medoid, unseen], q_occ[unseen]) if unseen.any() else float("nan")
    if vote_metrics:
        out["A3_vote_unseen_iou"] = binary_iou(vote_occ[unseen], q_occ[unseen]) if unseen.any() else float("nan")

    # B1. Energy Score (Accuracy minus half pairwise diversity; lower is better)
    cd_to_gt = torch.stack([chamfer_l1(pred_surf[k], y_gt) for k in range(K)])
    diversity = D.sum() / (2.0 * K * (K - 1)) if K > 1 else 0.0
    out["B1_energy_score"] = (cd_to_gt.mean() - diversity).item()
    out["B1_energy_score_occ"] = occupancy_energy_score(pred_occ, q_occ)

    # B2. Error-Detection AUROC: does the disagreement u flag the points the majority vote gets wrong?
    # Scored on the band around the GT surface, the same points for every method (see module docstring).
    u = 1.0 - (2.0 * p - 1.0).abs()
    wrong = (p > 0.5) != q_occ
    band = nearest_dist(q_pts, y_gt) < B2_BAND
    out["B2_auroc"] = error_auroc(wrong[band], u[band])
    out["B2_auroc_unseen"] = error_auroc(wrong[band & unseen], u[band & unseen])
    out["B2_auroc_all"] = error_auroc(wrong, u)

    # B3. Sparsification (AUSE): same points and same u as B2, but accuracy-aware (see sparsification)
    out["B3_ause"], out["B3_ause_rel"] = sparsification(wrong[band], u[band])
    _, out["B3_ause_rel_unseen"] = sparsification(wrong[band & unseen], u[band & unseen])
    _, out["B3_ause_rel_all"] = sparsification(wrong, u)

    # B4. Hallucination check: query points further than B2_BAND from the GT surface, which B2/B3
    # leave out. Almost all are empty, so errors here are parts that do not exist.
    # mean |p - y|, not the majority vote's error rate: completions that put parts in different
    # places would each fill few points past p = 0.5, so a thresholded rate would miss them
    far = ~band
    out["B4_far_mean_err"] = (p[far] - q_occ[far].float()).abs().mean().item() if far.any() else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to trained checkpoint (.pt)")
    ap.add_argument("--config", required=True, help="Path to config.yaml")
    ap.add_argument("--model", required=True, choices=list(string_to_sampler.keys()), help="Which sampler to use")
    ap.add_argument("--partial_cache", required=True, help="val_chair_partial.pt")
    ap.add_argument("--clean_cache", default=None,
                    help="only for old caches without GT 'surface' points (wrong frame, see the docstring)")
    ap.add_argument("--K", type=int, default=10, help="Number of samples per object")
    ap.add_argument("--max_objects", type=int, default=None, help="Optional cap for fast smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval_probabilistic.json")
    ap.add_argument("--sampler_args", default="{}",
                    help='JSON dict of extra keyword arguments for the sampler, e.g. for ablations: '
                         '{"sigma_l": 0.002, "exist": false} (which keys exist depends on --model)')
    ap.add_argument("--vote_metrics", action="store_true",
                    help="experimental: also score the majority-vote shape (A1_vote_iou, A1_vote_cd_l1, "
                         "A3_vote_unseen_iou; see vote_shape.py). Off by default")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run: skip the objects already in <out>.progress.jsonl")
    args = ap.parse_args()
    sampler_args = json.loads(args.sampler_args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    modelSampler = string_to_sampler[args.model](args.ckpt, args.config, device, **sampler_args)

    partial_ds = CachedShapeNet(args.partial_cache)
    if "surface" in partial_ds.data:
        gt_source, clean_by_id = "input cache surface points", None
    else:
        assert args.clean_cache, f"{args.partial_cache} has no GT 'surface' points: rebuild it with build_cache.py"
        print("WARNING: GT surface from the clean cache, which is in a different frame; Chamfer-based "
              "metrics will be off. Rebuild the input cache with build_cache.py.")
        clean_ds = CachedShapeNet(args.clean_cache)
        clean_by_id = {str(clean_ds.model_ids[i]): clean_ds[i]["points"] for i in range(len(clean_ds))}
        gt_source = "clean cache points (different frame)"

    # 256 candidate points per primitive; the 2048-point surfaces are then drawn by primitive area
    sampler = EqualDistanceSamplerSQ(n_samples=256, D_eta=0.05, D_omega=0.05)
    n_eval = min(len(partial_ds), args.max_objects) if args.max_objects else len(partial_ds)

    # Progress file: one JSON line per finished object, so a stopped run can be resumed (--resume).
    # The first line records the run settings; resuming with different settings is refused.
    progress_path = args.out + ".progress.jsonl"
    run_key = {"model": args.model, "ckpt": args.ckpt, "config": args.config, "K": args.K,
               "partial_cache": args.partial_cache, "seed": args.seed, "sampler_args": sampler_args}
    rows = []
    if os.path.exists(progress_path):
        assert args.resume, f"{progress_path} exists (an interrupted run): pass --resume, or delete it to start over"
        with open(progress_path) as f:
            saved_key = json.loads(f.readline())
            assert saved_key == run_key, f"{progress_path} is from a different run: {saved_key}"
            rows = [json.loads(line) for line in f if line.strip()]
        print(f"Resuming: {len(rows)} objects already done")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(progress_path)), exist_ok=True)
        with open(progress_path, "w") as f:
            f.write(json.dumps(run_key) + "\n")
    done = {r["model_id"] for r in rows}

    for i in tqdm(range(n_eval), desc=f"Evaluating {args.model} (K={args.K})"):
        mid = str(partial_ds.model_ids[i])
        if mid in done:
            continue
        # seeded per object, so a resumed run gives the same samples as an uninterrupted one
        torch.manual_seed(args.seed + i)
        np.random.seed(args.seed + i)
        sample = partial_ds[i]
        x_in = sample["points"].to(device).float()
        q_pts = sample["points_iou"].to(device).float()
        q_occ = sample["occupancies"].to(device).bool()
        y_gt = (sample["surface"] if clean_by_id is None else clean_by_id[mid]).to(device).float()

        # inference time: producing the K completions only (not the metrics); synchronised on GPU
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_k = modelSampler.sample_superquadrics(x_in, args.K)
        if device == "cuda":
            torch.cuda.synchronize()
        t_infer = time.perf_counter() - t0
        pred_surf, pred_occ = superquadrics_to_surf_and_occ(out_k, q_pts, sampler)
        vote_surf = None
        if args.vote_metrics:  # majority-vote shape: marching cubes on the vote fraction, box holds every completion
            from vote_shape import vote_mesh, sample_mesh_points
            try:
                bound = max(0.55, float(pred_surf.abs().max()) + 0.05)
                v, f = vote_mesh(out_k, bound=bound, res=128)
                vote_surf = sample_mesh_points(v, f, pred_surf.shape[1], device=device)
            except ValueError:
                pass
        scores = evaluate_object(
            x_in, y_gt, q_pts, q_occ, pred_surf, pred_occ,
            native_best_idx=modelSampler.native_best_idx(out_k),
            vote_only=modelSampler.vote_only_idx(out_k),
            vote_metrics=args.vote_metrics,
            vote_surf=vote_surf,
        )

        row = {"model_id": mid, **{k: float(v) for k, v in scores.items()}, "time_infer_s": t_infer}
        rows.append(row)
        with open(progress_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    # Mean of each metric over the objects where it is defined; NaN (undefined) values are skipped
    keys = list(dict.fromkeys(k for r in rows for k in r if k != "model_id"))
    summary, counts = {}, {}
    for k in keys:
        vals = np.array([r.get(k, np.nan) for r in rows], dtype=float)
        vals = vals[~np.isnan(vals)]
        counts[k] = int(len(vals))
        summary[k] = float(vals.mean()) if len(vals) else float("nan")

    print(f"\n=== Probabilistic Evaluation Summary ({args.model}, K={args.K}) ===")
    for k, v in summary.items():
        print(f"  {k:20s}: {v:.4f}   ({counts[k]}/{n_eval} objects)")

    def _json_value(v):
        return None if isinstance(v, float) and np.isnan(v) else v

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(
            {
                "model": args.model, "ckpt": args.ckpt, "K": args.K, "n_objects": n_eval,
                "metrics": {k: _json_value(v) for k, v in summary.items()},
                "objects_scored": counts,
                "settings": {"partial_cache": args.partial_cache, "gt_surface": gt_source,
                             "unseen_dist": UNSEEN_DIST, "b2_band": B2_BAND, "seed": args.seed,
                             "sampler_args": sampler_args},
                "per_object": [{k: _json_value(v) for k, v in r.items()} for r in rows],
            },
            f,
            indent=2,
        )
    os.remove(progress_path)  # the run is complete; its rows are in args.out
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()