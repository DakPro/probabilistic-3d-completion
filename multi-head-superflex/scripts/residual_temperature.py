"""Calibrate residual-based hypothesis probabilities p_k = softmax(-r_k / T) from saved arrays.

Reads an npz written by `uncertainty_eval.py --tto --save-arrays` (per-object resid_after,
iou_k, probs_score). For each val set it fits T on one half of the objects (max likelihood of
the best-IoU hypothesis) and reports on the OTHER half: accuracy of the residual pick, ECE and
mean max probability of the residual probabilities, and the same for the score head.

  python scripts/residual_temperature.py unc/e12_tto.npz --out unc/e12_temp.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, best):
    return float(-np.log(np.clip(p[np.arange(len(best)), best], 1e-12, 1)).mean())


def evaluate(p, best):
    from superflex.utils.uncertainty import expected_calibration_error
    top = p.argmax(1)
    return {'top1_is_best': float((top == best).mean()), 'mean_max_prob': float(p.max(1).mean()),
            'ece': expected_calibration_error(p.max(1), top == best), 'nll_best': nll(p, best)}


def calibrate(resid, iou_k, probs_score, seed=0, temps=np.logspace(-4, 0, 81)):
    best = iou_k.argmax(1)
    n = len(best)
    perm = np.random.default_rng(seed).permutation(n)
    fit_i, test_i = perm[:n // 2], perm[n // 2:]
    losses = [nll(_softmax(-resid[fit_i] / T), best[fit_i]) for T in temps]
    T = float(temps[int(np.argmin(losses))])
    res = {'T': T, 'n_test': int(len(test_i)),
           'residual': evaluate(_softmax(-resid[test_i] / T), best[test_i]),
           'score': evaluate(probs_score[test_i], best[test_i]),
           'uniform_nll': float(np.log(resid.shape[1]))}
    prod = probs_score[test_i] * _softmax(-resid[test_i] / T)
    res['product'] = evaluate(prod / prod.sum(1, keepdims=True), best[test_i])
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('npz')
    p.add_argument('--out', default=None)
    a = p.parse_args(argv)
    z = np.load(a.npz)
    tags = sorted({k.split('/')[0] for k in z.files if k.endswith('/resid_after')})
    res = {t: calibrate(z[f'{t}/resid_after'], z[f'{t}/iou_k'], z[f'{t}/probs_score']) for t in tags}
    print(json.dumps(res, indent=1))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == '__main__':
    main()
