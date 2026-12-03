"""Evaluate a trained LatentSuperFlex with the same metrics as the MHP models.

S codes are drawn from the prior p(z|x) per object, and the S decoded assemblies are treated
as S equally weighted hypotheses. multi-head-superflex/scripts/uncertainty_eval.py computes
top-1 / best-of-S / mean IoU, disagreement-vs-error Spearman, AUSE, point AUROC, the
unobserved-region metrics, and (with --tto) partial-input test-time refinement of every sample.
Top-1 is sample 0 (all weights are equal). The JSON also gets a 'latent' block:
  iou_prior_mean  IoU of the decoded prior mean (the CVAE's single "best guess")
  iou_posterior   IoU when z comes from the posterior, which sees the full shape (an upper bound)
  iou_posterior_shuffled  the same with another object's posterior code: equal to iou_posterior
                  means the decoder ignores z; z_effect_trans = how far that moves the primitives
  prior_std / kl  how spread the prior is, and the KL(q||p) on the val set
  mu_q_spread     how much the posterior means differ between objects, in prior-std units
                  (per batch; ~0 means one code for every object)

    python evaluate.py --ckpt ../multi-head-superflex/checkpoints/lv_chair_mixed/epoch_6.pt \\
        --val data/cache/val_chair_topcut.pt data/cache/val_chair_partial.pt data/cache/val_chair_clean.pt \\
        --samples 3 --out unc_lv.json --save-arrays unc_lv.npz [--tto] [--temperature T] [--mean-first] [--render IDS... --render-out DIR]
Cache paths are relative to multi-head-superflex/. config.yaml is read from the checkpoint's folder.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lvsf import MHP_ROOT  # noqa: E402


class PriorSampler(nn.Module):
    """model(x) -> S prior samples per object, folded as hypotheses (what the MHP tools expect).

    seed: one generator per sampler, so a run is reproducible and every batch gets fresh noise.
    (Re-seeding per call gave every batch the same noise, so "sample 0" was one fixed draw per
    batch position instead of a random sample.)
    mean_first: hypothesis 0 is the prior MEAN, the rest are samples. With equal weights, top-1
    is hypothesis 0, so top-1 is the model's best guess and the samples measure its uncertainty
    around it, independent of the temperature."""

    def __init__(self, model, S, seed=0, temperature=1.0, mean_first=False):
        super().__init__()
        self.model, self.S, self.seed, self.K, self.temperature = model, S, seed, S, float(temperature)
        self.mean_first = bool(mean_first)
        self.g = torch.Generator(device='cpu').manual_seed(seed)

    def forward(self, x):
        B = x.shape[0]
        F, c = self.model.context(x)
        mu, logvar = self.model.prior(c)
        eps = torch.randn(B * self.S, self.model.z_dim, generator=self.g).to(x.device)
        if self.mean_first:
            eps.view(B, self.S, -1)[:, 0] = 0
        std = self.temperature * (0.5 * logvar).exp()
        z = mu.repeat_interleave(self.S, 0) + eps * std.repeat_interleave(self.S, 0)
        return self.model(x, S=self.S, z=z)


def load(ckpt, config=None, device='cpu'):
    from train_latent import _model_ctx
    from lvsf.model import LatentSuperFlex
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(config or os.path.join(os.path.dirname(os.path.abspath(ckpt)), 'config.yaml'))
    m = LatentSuperFlex(_model_ctx(cfg))
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)
    m.load_state_dict(sd.get('model_state_dict', sd))
    return m.to(device).eval(), cfg


@torch.no_grad()
def latent_metrics(model, ds, device, batch_size=16, n_full=512):
    from torch.utils.data import DataLoader
    from superflex.utils.uncertainty import hypothesis_occupancy, iou
    from lvsf.model import full_shape_points
    from lvsf.loss import kl_normal
    acc, n = {}, 0
    for batch in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0):
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        x, q, gt = batch['points'].float(), batch['points_iou'].float(), batch['occupancies'].bool()
        om = model(x, use_mean=True)
        oq = model(x, full=model.posterior_features(batch, n_full, generator=torch.Generator().manual_seed(0)), use_mean=True)
        # the same decode with ANOTHER object's posterior code: equal IoU => the decoder ignores z
        osh = model(x, z=oq['lat_mu_q'].roll(1, 0))
        r = {'iou_prior_mean': iou(hypothesis_occupancy(om, 1, q)[:, 0], gt),
             'iou_posterior': iou(hypothesis_occupancy(oq, 1, q)[:, 0], gt),
             'iou_posterior_shuffled': iou(hypothesis_occupancy(osh, 1, q)[:, 0], gt),
             'z_effect_trans': (oq['trans'] - osh['trans']).abs().mean((1, 2)),
             'prior_std': (0.5 * om['lat_logvar_p']).exp().mean(1),
             'mu_q_spread': ((oq['lat_mu_q'] - oq['lat_mu_q'].mean(0)).abs() / (0.5 * oq['lat_logvar_p']).exp()).mean(1),
             'kl': kl_normal(oq['lat_mu_q'], oq['lat_logvar_q'], oq['lat_mu_p'], oq['lat_logvar_p']).sum(1)}
        for k, v in r.items():
            acc[k] = acc.get(k, 0.0) + v.sum().item()
        n += x.shape[0]
    return {k: v / max(n, 1) for k, v in acc.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--config', default=None)
    p.add_argument('--val', nargs='+', required=True)
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--temperature', type=float, default=1.0, help='scale the prior std when sampling (1 = the trained prior)')
    p.add_argument('--mean-first', action='store_true',
                   help='hypothesis 0 (= top-1) is the prior mean; the other samples-1 are prior samples')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--n-point', type=int, default=4096)
    p.add_argument('--tto', action='store_true')
    p.add_argument('--tto-prior', type=float, default=0.1)
    p.add_argument('--tto-steps', type=int, default=200)
    p.add_argument('--out', default=None)
    p.add_argument('--save-arrays', default=None)
    p.add_argument('--render', nargs='*', default=[], help='model_id prefixes to render (first --val set)')
    p.add_argument('--render-out', default=None)
    p.add_argument('--render-samples', type=int, default=None,
                   help='samples drawn per rendered object (default: --samples; use 3 for readable figures)')
    a = p.parse_args(argv)
    ckpt = os.path.abspath(a.ckpt)
    out_paths = [os.path.abspath(x) if x else None for x in (a.out, a.save_arrays, a.render_out)]
    os.chdir(MHP_ROOT)
    from superflex.data.cache import CachedShapeNet
    from uncertainty_eval import collect, summarise
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, cfg = load(ckpt, a.config, device)
    sampler = PriorSampler(model, a.samples, a.seed, a.temperature, a.mean_first)
    res = {'ckpt': ckpt, 'samples': a.samples, 'temperature': a.temperature, 'mean_first': a.mean_first, 'latent_cfg': dict(cfg.latent),
           'tto': {'steps': a.tto_steps, 'prior': a.tto_prior} if a.tto else None}
    arrays = {}
    for path in a.val:
        ds = CachedShapeNet(path)
        refine = None
        if a.tto:
            from superflex.tto import PartialRefiner
            refine = PartialRefiner(steps=a.tto_steps, w_prior=a.tto_prior)
        torch.manual_seed(a.seed)
        obj, pts_, names = collect(sampler, a.samples, ds, device, a.batch_size, a.n_point, refine=refine)
        tag = os.path.splitext(os.path.basename(path))[0]
        res[tag] = summarise(obj, pts_, a.samples)
        res[tag]['latent'] = latent_metrics(model, ds, device, a.batch_size, int(cfg.latent.n_full_points))
        arrays.update({f'{tag}/{k}': v for k, v in obj.items()})
        arrays[f'{tag}/names'] = np.array(names)
        print(f'{tag}: top1 {res[tag]["iou_top1"]:.4f} best {res[tag]["iou_oracle"]:.4f} '
              f'latent {json.dumps({k: round(v, 4) for k, v in res[tag]["latent"].items()})}', flush=True)
    if a.render:
        from plot_hypotheses import predict_object, render_object
        ds = CachedShapeNet(a.val[0])
        os.makedirs(out_paths[2], exist_ok=True)
        for mid in a.render:
            hits = [i for i, m in enumerate(ds.model_ids) if str(m).startswith(mid)]
            if not hits:
                print(f'{mid} not in {a.val[0]}', file=sys.stderr)
                continue
            Sr = a.render_samples or a.samples
            rs = PriorSampler(model, Sr, a.seed, a.temperature, a.mean_first)
            r = predict_object(rs, ds[hits[0]], Sr, 8192, device)
            render_object(os.path.join(out_paths[2], f'lv_{mid}.png'), **r, views=((20, -60), (15, 30)),
                          title=f'{mid}: {Sr} samples from p(z|x)' + (f', T={a.temperature:g}' if a.temperature != 1 else ''))
    print(json.dumps(res, indent=1))
    if out_paths[0]:
        with open(out_paths[0], 'w') as f:
            json.dump(res, f, indent=1)
    if out_paths[1]:
        np.savez(out_paths[1], **arrays)
    return res


if __name__ == '__main__':
    main()
