"""Predictive log-likelihood of the GT occupancy under a K-hypothesis SuperFlex (Neural-Process style).

The model is read as a mixture: hypothesis k has prior pi_k (score head) and a soft occupancy
p_k(x) = floor + (1 - 2 floor) sigmoid(-sdf_k(x) / tau). Points are independent given k, so

    ell_k = sum_x log p_k(y_x)      (joint over the object's query points)
    log p(y | x) = logsumexp_k(log pi_k + ell_k)

tau and floor are fitted per checkpoint and val set on half of the objects (even indices) by
maximising the joint log-likelihood; every number is reported on the other half. Query points are
the same random subset for every checkpoint (seeded), so runs are directly comparable.

Reported per val set (nats; "per point" = divided by the number of query points):
  ll_joint_pp            log p(y|x) with the score-head pi, per point (higher is better)
  ll_joint_uniform_pp    the same hypotheses with pi uniform
  ll_top1_pp             committing to the top-scored hypothesis (pi one-hot)
  ll_best_pp             the best hypothesis for each object (needs the GT; upper bound for any pi)
  ll_marginal_pp         per-point mixture log sum_k pi_k p_k(y_x) (no correlation between points)
  score_gain_nats        mean per object of log p(y|x; pi) - log p(y|x; uniform). 0 = the score head
                         carries no information; > 0 = it helps; ideal_gain_nats is the most any pi
                         could gain (pi one-hot on the best hypothesis; at most log K)
  score_gain_frac        score_gain_nats / ideal_gain_nats
  post_entropy           normalised entropy of p(k | x, y): how decisively the GT picks a hypothesis
  log_score_best         mean log pi_{best k}: log-score of the score head predicting the best hypothesis
                         (uniform = -log K)
  const_gain_nats        the gain of the best CONSTANT pi (the same for every object; fitted by EM on the
                         fit half): what a population prior such as "hypothesis 1 is usually best" gives
  per_object_gain_nats   score_gain_nats - const_gain_nats: the part of the gain that is information about
                         the individual object (> 0 only if the score head beats the best constant pi)
  const_pi               the fitted constant pi
  unobserved.*           the same on query points > obs_radius from every input point
  ll_spread_unobs_pp     quantiles over objects of max_k - min_k of the per-point mean log-likelihood on
                         unobserved points (to choose mix_temp for wta_mode=mixture training)

  python scripts/likelihood_eval.py --ckpt RUN/epoch_6.pt \
      --val data/cache/val_chair_topcut.pt data/cache/val_chair_partial.pt data/cache/val_chair_clean.pt \
      --out /content/ll.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

TAUS = [float(t) for t in np.round(np.logspace(-3, -1, 13), 6)]
FLOORS = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2]


@torch.no_grad()
def collect(model, ds, device, batch_size=16, n_point=8192, obs_radius=0.05, seed=0):
    """Per object: union SDF of each hypothesis at n_point query points (inf = empty), GT occupancy,
    observed mask and score probabilities. Returns dict of CPU tensors (objects first) and names."""
    from torch.utils.data import DataLoader
    from superflex.utils.evaluation import sdfs_from_outdict
    from superflex.utils.hypotheses import select_hypothesis
    from uncertainty_eval import _observed
    g = torch.Generator().manual_seed(seed)
    keep = {'sdf': [], 'gt': [], 'obs': [], 'probs': []}
    names = []
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0):
        x = batch['points'].to(device).float()
        q = batch['points_iou'].to(device).float()
        gt = batch['occupancies'].to(device).bool()
        B, M = gt.shape
        sel = torch.stack([torch.randperm(M, generator=g)[:min(n_point, M)] for _ in range(B)]).to(device)
        q = torch.gather(q, 1, sel[..., None].expand(-1, -1, 3))
        gt = torch.gather(gt, 1, sel)
        out = model(x)
        if 'score_logits' not in out:  # K = 1
            out['score_logits'] = torch.zeros(B, 1, device=x.device)
        K = out['score_logits'].shape[1]
        s = torch.stack([sdfs_from_outdict(select_hypothesis(out, k, K), q, device=q.device).min(dim=1).values
                         for k in range(K)], dim=1)  # (B, K, M')
        keep['sdf'].append(s.float().cpu())
        keep['gt'].append(gt.cpu())
        keep['obs'].append(_observed(q, x, obs_radius).cpu())
        keep['probs'].append(torch.softmax(out['score_logits'].float(), dim=1).cpu())
        names += list(batch['model_id'])
    return {k: torch.cat(v) for k, v in keep.items()}, names


def _ell(d, tau, floor, mask=None):
    """(n, K) joint log-likelihood per object (summed over the masked points) and point counts (n,)."""
    from superflex.utils.likelihood import soft_occupancy_loglik
    ll = soft_occupancy_loglik(d['sdf'], d['gt'][:, None], tau, floor)  # (n, K, M)
    if mask is None:
        return ll.sum(-1), torch.full((ll.shape[0],), ll.shape[-1], dtype=torch.float)
    m = mask[:, None].float()
    return (ll * m).sum(-1), mask.float().sum(-1)


def fit(d, taus=TAUS, floors=FLOORS):
    """tau, floor maximising the mean joint log-likelihood (with the score-head pi) on d."""
    from superflex.utils.likelihood import mixture_loglik
    log_pi = d['probs'].clamp_min(1e-12).log()
    best = None
    for tau in taus:
        for fl in floors:
            ell, n = _ell(d, tau, fl)
            v = (mixture_loglik(ell, log_pi) / n).mean().item()
            if best is None or v > best[0]:
                best = (v, tau, fl)
    return best[1], best[2]


def fit_const_pi(ell, iters=500):
    """Constant pi maximising mean_i log sum_k pi_k exp(ell_ik) (EM: pi <- mean responsibilities)."""
    from superflex.utils.likelihood import responsibilities
    K = ell.shape[1]
    log_pi = torch.full((K,), -math.log(K), dtype=ell.dtype)
    if ell.shape[0] == 0:
        return log_pi.exp()
    for _ in range(iters):
        pi = responsibilities(ell, log_pi.expand_as(ell)).mean(0).clamp_min(1e-12)
        log_pi = pi.log()
    return log_pi.exp()


def _metrics(ell, n, probs, marginal=None, const_pi=None):
    from superflex.utils.likelihood import mixture_loglik, responsibilities, normalised_entropy
    K = probs.shape[1]
    ok = n > 0
    ell, n, probs = ell[ok], n[ok], probs[ok]
    log_pi = probs.clamp_min(1e-12).log()
    log_u = torch.full_like(log_pi, -math.log(K))
    lj, lu = mixture_loglik(ell, log_pi), mixture_loglik(ell, log_u)
    best = ell.argmax(1)
    l_best = ell.max(1).values
    l_top = ell.gather(1, probs.argmax(1, keepdim=True)).squeeze(1)
    post = responsibilities(ell, log_pi)
    r = {
        'n_objects': int(ok.sum()),
        'll_joint_pp': (lj / n).mean().item(),
        'll_joint_uniform_pp': (lu / n).mean().item(),
        'll_top1_pp': (l_top / n).mean().item(),
        'll_best_pp': (l_best / n).mean().item(),
        'score_gain_nats': (lj - lu).mean().item(),
        'ideal_gain_nats': (l_best - lu).mean().item(),
        'post_entropy': normalised_entropy(post).mean().item(),
        'log_score_best': log_pi.gather(1, best[:, None]).mean().item(),
        'top1_is_best': (probs.argmax(1) == best).float().mean().item(),
    }
    r['score_gain_frac'] = r['score_gain_nats'] / r['ideal_gain_nats'] if r['ideal_gain_nats'] > 1e-9 else float('nan')
    if const_pi is not None:
        lc = mixture_loglik(ell, const_pi.clamp_min(1e-12).log().expand_as(ell))
        r['const_gain_nats'] = (lc - lu).mean().item()
        r['per_object_gain_nats'] = r['score_gain_nats'] - r['const_gain_nats']
        r['const_pi'] = [round(float(v), 4) for v in const_pi]
    if marginal is not None:
        r['ll_marginal_pp'] = marginal
    return r


def summarise(d, tau, floor, const_pi=None, const_pi_unobs=None):
    """Metrics at fixed (tau, floor). const_pi / const_pi_unobs: constant pi fitted elsewhere (see
    fit_const_pi) for the whole object / the unobserved points, to separate per-object information
    from a population prior."""
    probs = d['probs']
    ell, n = _ell(d, tau, floor)
    p = floor + (1 - 2 * floor) * torch.sigmoid(-d['sdf'] / tau)  # (n, K, M)
    pm = (probs[..., None] * p).sum(1)
    marg = torch.where(d['gt'], pm.log(), (1 - pm).log()).mean().item()
    r = _metrics(ell, n, probs, marg, const_pi)
    unobs = ~d['obs']
    ell_u, n_u = _ell(d, tau, floor, unobs)
    r['unobserved'] = _metrics(ell_u, n_u, probs, const_pi=const_pi_unobs)
    if probs.shape[1] > 1:
        mean_u = ell_u / n_u.clamp_min(1)[:, None]
        spread = (mean_u.max(1).values - mean_u.min(1).values).numpy()
        r['ll_spread_unobs_pp'] = {f'q{q}': float(np.quantile(spread, q / 100)) for q in (10, 25, 50, 75, 90)}
    r['tau'], r['floor'] = tau, floor
    r['frac_unobserved'] = unobs.float().mean().item()
    return r


def evaluate(d, taus=TAUS, floors=FLOORS, dump=None):
    """Fit tau, floor and the constant pi on the even-index objects; report on the odd-index ones.
    dump: optional path; saves the per-object ell (all / unobserved points), point counts and probs of
    the eval half at the fitted (tau, floor), for further analysis on CPU."""
    n = d['gt'].shape[0]
    idx_fit, idx_eval = torch.arange(0, n, 2), torch.arange(1, n, 2)
    if n < 2:
        idx_fit = idx_eval = torch.arange(n)
    sub = lambda idx: {k: v[idx] for k, v in d.items()}
    df, de = sub(idx_fit), sub(idx_eval)
    tau, floor = fit(df, taus, floors)
    ell_f, _ = _ell(df, tau, floor)
    ell_fu, n_fu = _ell(df, tau, floor, ~df['obs'])
    cpi, cpi_u = fit_const_pi(ell_f), fit_const_pi(ell_fu[n_fu > 0])
    if dump:
        ell_e, n_e = _ell(de, tau, floor)
        ell_eu, n_eu = _ell(de, tau, floor, ~de['obs'])
        torch.save({'ell': ell_e, 'n': n_e, 'ell_unobs': ell_eu, 'n_unobs': n_eu, 'probs': de['probs'],
                    'const_pi': cpi, 'const_pi_unobs': cpi_u, 'tau': tau, 'floor': floor}, dump)
    return summarise(de, tau, floor, cpi, cpi_u)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--k', type=int, default=None, help='hypotheses (default: inferred from the weights)')
    p.add_argument('--val', nargs='+', required=True)
    p.add_argument('--config', default=os.path.join(ROOT, 'configs/multihypothesis/train.yaml'))
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--n-point', type=int, default=8192)
    p.add_argument('--obs-radius', type=float, default=0.05)
    p.add_argument('--out', default=None)
    p.add_argument('--dump-dir', default=None, help='save per-object ell/probs of the eval half per val set')
    a = p.parse_args(argv)
    from superflex.data.cache import CachedShapeNet
    from uncertainty_eval import load_model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(a.ckpt, a.k, a.config, device)
    res = {'ckpt': a.ckpt, 'n_point': a.n_point, 'obs_radius': a.obs_radius}
    for path in a.val:
        d, _ = collect(model, CachedShapeNet(path), device, a.batch_size, a.n_point, a.obs_radius)
        tag = os.path.splitext(os.path.basename(path))[0]
        dump = None
        if a.dump_dir:
            os.makedirs(a.dump_dir, exist_ok=True)
            dump = os.path.join(a.dump_dir, f'{tag}.pt')
        res[tag] = evaluate(d, dump=dump)
        res['k'] = int(d['probs'].shape[1])
        print(tag, json.dumps(res[tag], indent=1), flush=True)
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == '__main__':
    main()
