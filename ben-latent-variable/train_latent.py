"""Train LatentSuperFlex (CVAE) on the cached ShapeNet sets.

    python train_latent.py                                   # configs/latent.yaml, chair, 6 epochs
    python train_latent.py --config configs/latent.yaml latent.cond=film+heads loss.free_bits=0.5 run_name=lv_x

Overrides are OmegaConf dotlist entries. Checkpoints go to
multi-head-superflex/<trainer.save_path>/<run_name>/epoch_<n>.pt with the merged config.yaml,
and the log prints one [train] and one [val] line per epoch, like the MHP trainer.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lvsf import MHP_ROOT  # noqa: E402


def load_config(path, overrides=()):
    from omegaconf import OmegaConf
    base = OmegaConf.load(os.path.join(MHP_ROOT, 'configs', 'multihypothesis', 'train.yaml'))
    base.pop('hydra', None)
    cfg = OmegaConf.merge(base, OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides)))
    return cfg


def build(cfg, device):
    from lvsf.model import LatentSuperFlex
    from lvsf.loss import LatentLoss
    model = LatentSuperFlex(_model_ctx(cfg))
    ck = cfg.checkpoints.get('resume_from')
    if ck:
        sd = torch.load(ck, map_location='cpu', weights_only=False)
        model.load_state_dict(sd.get('model_state_dict', sd))
        print(f'loaded {ck}')
    return model.to(device), LatentLoss(cfg.loss)


def _model_ctx(cfg):
    from omegaconf import OmegaConf
    ctx = OmegaConf.create(OmegaConf.to_container(cfg.superflex, resolve=True))
    ctx.latent = cfg.latent
    return ctx


def build_optimizer(cfg, model, steps_per_epoch):
    """Adam with the latent modules (FiLM / prior / posterior / full-shape encoder) at
    optimizer.latent_lr_mult x the base lr, and the OneCycle schedule given one max_lr per group
    (a scalar max_lr would reset every group to the base lr)."""
    from omegaconf import OmegaConf
    lr, mult = float(cfg.optimizer.lr), float(cfg.optimizer.get('latent_lr_mult', 1.0))
    lat = set(model.latent_parameter_names())
    named = list(model.named_parameters())
    groups = [{'params': [p for n, p in named if n not in lat], 'lr': lr},
              {'params': [p for n, p in named if n in lat], 'lr': lr * mult}]
    opt = torch.optim.Adam(groups, lr=lr, betas=tuple(cfg.optimizer.betas), weight_decay=cfg.optimizer.weight_decay)
    if not cfg.optimizer.enable_scheduler:
        return opt, None
    import importlib
    sc = OmegaConf.to_container(cfg.scheduler, resolve=True)
    mod, cls = sc.pop('_target_').rsplit('.', 1)
    sc.update(steps_per_epoch=steps_per_epoch, max_lr=[g['lr'] for g in groups])
    return opt, getattr(importlib.import_module(mod), cls)(opt, **sc)


def batch_to(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, S=3, max_batches=0):
    """Validation: IoU of the prior-mean code, of S prior samples (mean / best), of the
    posterior reconstruction (an upper bound: it sees the full shape), sample disagreement."""
    from superflex.utils.uncertainty import hypothesis_occupancy, iou, pairwise_disagreement
    from lvsf.model import full_shape_points
    model.eval()
    acc = {}
    n = 0
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        batch = batch_to(batch, device)
        x = batch['points'].float()
        q, gt = batch['points_iou'].float()[:, :8192], batch['occupancies'].bool()[:, :8192]
        r = {}
        o = model(x, use_mean=True)
        r['iou_prior_mean'] = iou(hypothesis_occupancy(o, 1, q)[:, 0], gt)
        o = model(x, full=model.posterior_features(batch), use_mean=True)
        r['iou_posterior'] = iou(hypothesis_occupancy(o, 1, q)[:, 0], gt)
        mu_q = o['lat_mu_q']
        # spread of the posterior means across objects, in prior-std units: ~0 => one code for all
        r['mu_q_spread'] = ((mu_q - mu_q.mean(0)).abs() / (0.5 * o['lat_logvar_p']).exp()).mean(1)
        trans_q = o['trans']
        o = model(x, z=mu_q.roll(1, 0))  # another object's code: same IoU => z ignored
        r['iou_posterior_shuffled'] = iou(hypothesis_occupancy(o, 1, q)[:, 0], gt)
        r['z_effect_trans'] = (trans_q - o['trans']).abs().mean((1, 2))
        o = model(x, S=S)
        occ = hypothesis_occupancy(o, S, q)
        ious = iou(occ, gt[:, None])
        r['iou_sample_mean'] = ious.mean(1)
        r['iou_sample_best'] = ious.max(1).values
        r['disagreement'] = pairwise_disagreement(occ)
        r['prior_std'] = (0.5 * o['lat_logvar_p']).exp().mean(1)
        for k, v in r.items():
            acc[k] = acc.get(k, 0.0) + v.sum().item()
        n += x.shape[0]
    model.train()
    return {k: v / max(n, 1) for k, v in acc.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=os.path.join(HERE, 'configs', 'latent.yaml'))
    p.add_argument('overrides', nargs='*')
    a = p.parse_args(argv)
    cfg = load_config(os.path.abspath(a.config), a.overrides)
    os.chdir(MHP_ROOT)  # data/ and checkpoints/ paths are relative to multi-head-superflex
    from omegaconf import OmegaConf
    from utils import build_dataloaders, set_seed
    from lvsf.model import full_shape_points

    set_seed(cfg.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, loss_fn = build(cfg, device)
    loaders, _ = build_dataloaders(cfg)
    opt, sched = build_optimizer(cfg, model, len(loaders['train']))
    save = os.path.join(cfg.trainer.save_path, cfg.run_name)
    os.makedirs(save, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(save, 'config.yaml'))
    E, n_full = int(cfg.trainer.num_epochs), int(cfg.latent.n_full_points)
    w_prior = float(cfg.loss.get('w_prior_sample', 0.0))
    for epoch in range(E):
        loader = loaders['train']
        if hasattr(loader.dataset, 'set_epoch'):
            loader.dataset.set_epoch(epoch)
        acc, nb, t0 = {}, 0, time.time()
        for step, batch in enumerate(loader):
            loss_fn.set_progress((epoch + step / max(len(loader), 1)) / E)
            batch = batch_to(batch, device)
            x = batch['points'].float()
            out_q = model(x, full=model.posterior_features(batch, n_full))
            out_p = model(x) if w_prior > 0 else None
            loss, d = loss_fn(batch, out_q, out_p)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            for k, v in d.items():
                acc[k] = acc.get(k, 0.0) + float(v)
            nb += 1
        tr = {k: v / max(nb, 1) for k, v in acc.items()}
        tr['time_step_s'] = (time.time() - t0) / max(nb, 1)
        print(f'[train] epoch {epoch + 1}: ' + ' '.join(f'{k}={v:.4f}' for k, v in sorted(tr.items())), flush=True)
        va = evaluate(model, loaders['val'], device, S=int(cfg.trainer.get('eval_samples', 3)),
                      max_batches=int(cfg.trainer.get('eval_max_batches', 0)))
        print(f'[val]   epoch {epoch + 1}: ' + ' '.join(f'{k}={v:.4f}' for k, v in sorted(va.items())), flush=True)
        torch.save({'model_state_dict': model.state_dict(), 'optimizer_state_dict': opt.state_dict(),
                    'epoch': epoch, 'val': va}, os.path.join(save, f'epoch_{epoch + 1}.pt'))
    return model


if __name__ == '__main__':
    main()
