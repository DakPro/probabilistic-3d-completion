"""Evaluate the *uncertainty* of a K>1 SuperFlex (MHP) checkpoint on cached val sets.

See superflex/utils/uncertainty.py for the measures. Per val set it reports:
  accuracy:  iou_top1 / iou_oracle / iou_mean (sanity only)
  object:    disagreement (1 - mean pairwise IoU), split into observed / unobserved
             regions; Spearman of disagreement and of mean occupancy variance with the
             top-1 error; sparsification curves + AUSE (relative to random)
  point:     AUROC of occupancy variance for predicting top-1 point errors; mean
             variance and error rate in observed vs unobserved regions
  modes:     mean max probability, normalised score entropy, ECE of the chosen
             hypothesis being the best, mean probability vs win rate per hypothesis

  python scripts/uncertainty_eval.py --ckpt RUN/epoch_10.pt --k 3 \
      --val data/cache/val_chair_partial.pt data/cache/val_chair_clean.pt --out /content/unc.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def infer_k(sd):
    """Number of hypotheses a state dict was trained with (1 = original SuperFlex)."""
    return int(sd['hyp_emb'].shape[0]) if 'hyp_emb' in sd else 1


def load_model(ckpt, k, config, device):
    """k=None infers K from the weights."""
    from omegaconf import OmegaConf
    from superflex.superflex import SuperFlex
    cfg = OmegaConf.load(config)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    sd = ck.get('model_state_dict', ck)
    k = infer_k(sd) if k is None else k
    cfg.superflex.decoder.n_hypotheses = k
    if any(k.startswith('hyp_heads.') for k in sd):
        cfg.superflex.decoder.hyp_heads = True
    if any(k.startswith('score_param_proj.') for k in sd):
        cfg.superflex.decoder.score_params = True
    if 'score_head.0.weight' in sd:
        cfg.superflex.decoder.score_hidden = int(sd['score_head.0.weight'].shape[0])
    model = SuperFlex(cfg.superflex).to(device).eval()
    model.load_state_dict(sd)
    return model


def _observed(q, x, radius, chunk=8192):
    """(B, M) bool: query point within `radius` of an input point (chunked to bound memory)."""
    out = []
    for b in range(q.shape[0]):
        out.append(torch.cat([torch.cdist(q[b, i:i + chunk], x[b]).min(dim=1).values < radius
                              for i in range(0, q.shape[1], chunk)]))
    return torch.stack(out)


@torch.no_grad()
def collect(model, K, ds, device, batch_size=16, n_point=4096, obs_radius=0.05, seed=0, refine=None,
            prob_source='score', prob_temp=0.01):
    """Run the model over a cached dataset; return per-object and per-point arrays.
    Object-level values (IoU, disagreement) use ALL cached query points; the per-point
    arrays (for AUROC etc.) are a random subsample of n_point per object.
    refine: optional superflex.tto.PartialRefiner; then every metric is of the refined hypotheses
    and per-object iou_k_before / resid_before / resid_after are recorded. prob_source picks the
    hypothesis probabilities: 'score' (score head), 'residual' (softmax(-fit residual / prob_temp),
    needs refine) or 'product' (both, renormalised)."""
    from torch.utils.data import DataLoader
    from superflex.utils.uncertainty import hypothesis_occupancy, iou, pairwise_disagreement
    g = torch.Generator().manual_seed(seed)
    obj = {k: [] for k in ('disagree', 'disagree_obs', 'disagree_unobs', 'var_mean', 'err', 'probs', 'iou_k',
                           'err_unobs', 'n_unobs_occ', 'iou_k_before', 'resid_before', 'resid_after',
                           'probs_score')}
    pts_ = {k: [] for k in ('var', 'err', 'observed')}
    names = []
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0):
        x = batch['points'].to(device).float()
        q = batch['points_iou'].to(device).float()
        gt = batch['occupancies'].to(device).bool()
        B, M = gt.shape
        out = model(x)
        if 'score_logits' not in out:  # K=1 (original SuperFlex): one hypothesis with p=1
            out['score_logits'] = torch.zeros(B, 1, device=x.device)
        probs = torch.softmax(out['score_logits'].float(), dim=1)  # (B, K)
        obj['probs_score'].append(probs)
        if refine is not None:
            from superflex.tto import residual_probs
            obj['iou_k_before'].append(iou(hypothesis_occupancy(out, K, q), gt[:, None]))
            out, info = refine(out, x, K)
            obj['resid_before'].append(info['residual_before'])
            obj['resid_after'].append(info['residual_after'])
            if prob_source != 'score':
                pr = residual_probs(info['residual_after'], prob_temp)
                probs = pr if prob_source == 'residual' else (probs * pr) / (probs * pr).sum(1, keepdim=True)
        occ = hypothesis_occupancy(out, K, q)  # (B, K, M)
        iou_k = iou(occ, gt[:, None])  # (B, K)
        top = probs.argmax(1)
        observed = _observed(q, x, obs_radius)
        occ_top = occ[torch.arange(B), top]
        unobs = ~observed
        obj['disagree'].append(pairwise_disagreement(occ))
        obj['disagree_obs'].append(pairwise_disagreement(occ & observed[:, None]))
        obj['disagree_unobs'].append(pairwise_disagreement(occ & unobs[:, None]))
        # top-1 error restricted to the unobserved region (0 when nothing is there), and its support
        u_union = ((occ_top | gt) & unobs).sum(1)
        obj['err_unobs'].append(torch.where(u_union > 0, 1 - iou(occ_top & unobs, gt & unobs), torch.zeros_like(u_union, dtype=torch.float)))
        obj['n_unobs_occ'].append(((occ.any(1) | gt) & unobs).sum(1).float())
        p = (probs[..., None] * occ.float()).sum(1)  # (B, M) occupancy probability
        var = p * (1 - p)
        union = occ.any(1)
        obj['var_mean'].append((var * union).sum(1) / union.sum(1).clamp_min(1))
        obj['err'].append(1 - iou_k[torch.arange(B), top])
        obj['probs'].append(probs)
        obj['iou_k'].append(iou_k)
        sel = torch.randperm(M, generator=g)[:min(n_point, M)].to(device)
        var, observed, perr = var[:, sel], observed[:, sel], (occ_top != gt)[:, sel]
        pts_['var'].append(var.flatten())
        pts_['err'].append(perr.flatten())
        pts_['observed'].append(observed.flatten())
        names += list(batch['model_id'])
    obj = {k: torch.cat([t.cpu() for t in v]).numpy() for k, v in obj.items() if v}
    pts_ = {k: torch.cat([t.cpu() for t in v]).numpy() for k, v in pts_.items()}
    return obj, pts_, names


def summarise(obj, pts_, K, min_support=100):
    from superflex.utils.uncertainty import (spearman, auroc, sparsification, expected_calibration_error)
    probs, iou_k = obj['probs'], obj['iou_k']
    top, best = probs.argmax(1), iou_k.argmax(1)
    v, e, o = pts_['var'], pts_['err'], pts_['observed'].astype(bool)
    if K == 1:  # no uncertainty to measure: IoU only (plus the tto block below)
        r = {'n': int(len(probs)), 'iou_top1': float(1 - obj['err'].mean()),
             'iou_oracle': float(iou_k.max(1).mean()), 'iou_mean': float(iou_k.mean())}
    else:
        r = _uncertainty_summary(obj, pts_, K, min_support, probs, iou_k, top, best, v, e, o)
    if 'resid_after' in obj:
        ib, ra, rb = obj['iou_k_before'], obj['resid_after'], obj['resid_before']
        n = len(ib)
        top_s = obj['probs_score'].argmax(1)
        pick_r = ra.argmin(1)
        r['tto'] = {
            'iou_top1_before': float(ib[np.arange(n), top].mean()),
            'iou_oracle_before': float(ib.max(1).mean()),
            'iou_mean_before': float(ib.mean()),
            'iou_gain_mean': float((iou_k - ib).mean()),
            'frac_hyps_improved': float((iou_k > ib + 1e-6).mean()),
            'residual_before': float(rb.mean()),
            'residual_after': float(ra.mean()),
            'iou_score_pick': float(iou_k[np.arange(n), top_s].mean()),
            'iou_residual_pick': float(iou_k[np.arange(n), pick_r].mean()),
            'top1_is_best_score': float((top_s == best).mean()),
            'top1_is_best_residual': float((pick_r == best).mean()),
            'spearman_residual_vs_iou_within_object': float(np.nanmean(
                [spearman(-ra[i], iou_k[i]) for i in range(n) if np.ptp(ra[i]) > 0 and np.ptp(iou_k[i]) > 0]))
            if n else float('nan'),
        }
    return r


def _uncertainty_summary(obj, pts_, K, min_support, probs, iou_k, top, best, v, e, o):
    from superflex.utils.uncertainty import (spearman, auroc, sparsification, expected_calibration_error)
    ent = -(probs * np.log(np.clip(probs, 1e-9, 1))).sum(1) / np.log(K)
    return {
        'n': int(len(probs)),
        'iou_top1': float(1 - obj['err'].mean()),
        'iou_oracle': float(iou_k.max(1).mean()),
        'iou_mean': float(iou_k.mean()),
        'object': {
            'disagreement_mean': float(obj['disagree'].mean()),
            'disagreement_observed': float(obj['disagree_obs'].mean()),
            'disagreement_unobserved': float(obj['disagree_unobs'].mean()),
            'spearman_disagreement_vs_error': spearman(obj['disagree'], obj['err']),
            'spearman_var_vs_error': spearman(obj['var_mean'], obj['err']),
            # objects with a real unobserved region (>= min_support occupied query points there)
            'n_with_unobserved_part': int((obj['n_unobs_occ'] >= min_support).sum()),
            'disagreement_unobserved_supported': float(obj['disagree_unobs'][obj['n_unobs_occ'] >= min_support].mean())
            if (obj['n_unobs_occ'] >= min_support).any() else float('nan'),
            'spearman_unobs_disagreement_vs_unobs_error': spearman(
                obj['disagree_unobs'][obj['n_unobs_occ'] >= min_support], obj['err_unobs'][obj['n_unobs_occ'] >= min_support])
            if (obj['n_unobs_occ'] >= min_support).sum() > 2 else float('nan'),
            'sparsification_disagreement': sparsification(obj['disagree'], obj['err']),
            'sparsification_var': sparsification(obj['var_mean'], obj['err']),
        },
        'point': {
            'frac_unobserved': float((~o).mean()),
            'auroc_var_vs_error': auroc(v, e),
            'auroc_var_vs_error_unobserved': auroc(v[~o], e[~o]),
            'var_observed': float(v[o].mean()) if o.any() else float('nan'),
            'var_unobserved': float(v[~o].mean()),
            'err_rate_observed': float(e[o].mean()) if o.any() else float('nan'),
            'err_rate_unobserved': float(e[~o].mean()),
            'frac_points_uncertain': float((v > 0).mean()),
        },
        'modes': {
            'mean_max_prob': float(probs.max(1).mean()),
            'score_entropy_norm': float(ent.mean()),
            'top1_is_best_acc': float((top == best).mean()),
            'ece_top1_is_best': expected_calibration_error(probs.max(1), top == best),
            'mean_prob_per_hyp': probs.mean(0).tolist(),
            'win_rate_per_hyp': np.bincount(best, minlength=K).astype(float).__truediv__(len(best)).tolist(),
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--val', nargs='+', required=True)
    p.add_argument('--config', default=os.path.join(ROOT, 'configs/multihypothesis/train.yaml'))
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--n-point', type=int, default=4096, help='query points per object for the point metrics (object metrics use all)')
    p.add_argument('--obs-radius', type=float, default=0.05, help='"observed" = within this of an input point')
    p.add_argument('--out', default=None)
    p.add_argument('--save-arrays', default=None, help='optional .npz of per-object arrays (for plots)')
    p.add_argument('--tto', action='store_true', help='refine every hypothesis on the partial input first (superflex/tto.py)')
    p.add_argument('--tto-steps', type=int, default=200)
    p.add_argument('--tto-lr', type=float, default=5e-3)
    p.add_argument('--tto-prior', type=float, default=0.1, help='weight of the stay-close-to-prediction prior')
    p.add_argument('--probs', choices=['score', 'residual', 'product'], default='score',
                   help='hypothesis probabilities: score head, fit residual (needs --tto), or both')
    p.add_argument('--prob-temp', type=float, default=0.01, help='temperature T of softmax(-residual / T)')
    a = p.parse_args(argv)
    from superflex.data.cache import CachedShapeNet
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(a.ckpt, a.k, a.config, device)
    res, arrays = {'ckpt': a.ckpt, 'k': a.k, 'obs_radius': a.obs_radius,
                   'tto': {'steps': a.tto_steps, 'lr': a.tto_lr, 'prior': a.tto_prior} if a.tto else None,
                   'probs': a.probs, 'prob_temp': a.prob_temp}, {}
    for path in a.val:
        refine = None
        if a.tto:
            from superflex.tto import PartialRefiner
            refine = PartialRefiner(steps=a.tto_steps, lr=a.tto_lr, w_prior=a.tto_prior)
        assert a.tto or a.probs == 'score', '--probs residual/product needs --tto'
        obj, pts_, names = collect(model, a.k, CachedShapeNet(path), device, a.batch_size, a.n_point, a.obs_radius,
                                   refine=refine, prob_source=a.probs, prob_temp=a.prob_temp)
        tag = os.path.splitext(os.path.basename(path))[0]
        res[tag] = summarise(obj, pts_, a.k)
        arrays.update({f'{tag}/{k}': v for k, v in obj.items()})
        arrays[f'{tag}/names'] = np.array(names)
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)
    if a.save_arrays:
        np.savez(a.save_arrays, **arrays)
    return res


if __name__ == '__main__':
    main()
