"""Post-hoc hypothesis selector for a frozen K>1 SuperFlex (MHP) checkpoint.

The in-model score head only sees each hypothesis's 17th ("assembly") token and, in
E3, it barely learned (top-1 accuracy ~0.47 vs chance 0.33). This trains a separate
selector on richer per-hypothesis features, with the generator frozen:

  - the assembly token, and the existence-weighted mean of the 16 primitive tokens
  - primitive statistics: sorted existence probs, expected count, volume proxy,
    weighted centroid / spread of translations, weighted mean exponents
  - observed-point consistency (how well the hypothesis explains the input)
  - each of the above relative to the mean over the K hypotheses of the same sample

Target: per-hypothesis IoU with the GT occupancy; loss = cross-entropy against
softmax(IoU / tau). Selection is made on a held-out 10% of train *objects*; val is
only scored once at the end.

Stage 1 (GPU): extract features + per-hypothesis IoU from cached datasets.
  python scripts/score_selector.py extract --ckpt RUN/epoch_10.pt --k 3 \
      --data data/cache/train_chair_partial.pt --views 0 1 --out feats/train.pt
  python scripts/score_selector.py extract ... --data data/cache/val_chair_partial.pt --out feats/val_partial.pt
Stage 2 (CPU is fine): fit and evaluate.
  python scripts/score_selector.py fit --train feats/train.pt \
      --val feats/val_partial.pt feats/val_clean.pt --out feats/selector.pt
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


# ----------------------------------------------------------------------------- features

def hypothesis_features(out, points, K, obs_fn=None):
    """Per-hypothesis feature matrix (B, K, F) from a K-hypothesis out_dict with hyp_tokens."""
    tok = out['hyp_tokens']  # (B*K, Q+1, D)
    BK = tok.shape[0]
    B = BK // K
    e = out['exist'].squeeze(-1).float()  # (B*K, P)
    w = e / e.sum(dim=1, keepdim=True).clamp_min(1e-6)
    asm = tok[:, -1]
    prim = (tok[:, :-1] * w.unsqueeze(-1)).sum(dim=1)
    t = out['trans'].float()  # (B*K, P, 3)
    mu = (t * w.unsqueeze(-1)).sum(dim=1)
    sd = ((t - mu.unsqueeze(1)) ** 2 * w.unsqueeze(-1)).sum(dim=1).clamp_min(0).sqrt()
    vol = (e * out['scale'].float().prod(dim=-1)).sum(dim=1, keepdim=True)
    expo = (out['shape'].float() * w.unsqueeze(-1)).sum(dim=1)
    stats = [e.sort(dim=1, descending=True).values, e.sum(1, keepdim=True), (e > 0.5).float().sum(1, keepdim=True),
             vol, mu, sd, expo]
    if obs_fn is not None:
        stats.append(obs_fn({'points': points.repeat_interleave(K, dim=0)}, out).unsqueeze(1))
    f = torch.cat([asm, prim] + stats, dim=1).view(B, K, -1)
    return torch.cat([f, f - f.mean(dim=1, keepdim=True)], dim=2)


@torch.no_grad()
def extract(a):
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from superflex.superflex import SuperFlex
    from superflex.loss.loss import LossMultiHypothesis
    from superflex.data.cache import CachedShapeNet
    from superflex.utils.evaluation import compute_ious_sdf_from_outdict
    from superflex.utils.hypotheses import select_hypothesis

    cfg = OmegaConf.load(a.config)
    cfg.superflex.decoder.n_hypotheses = a.k
    cfg.loss.K = a.k
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    sd = ck.get('model_state_dict', ck)
    if any(k.startswith('hyp_heads.') for k in sd):
        cfg.superflex.decoder.hyp_heads = True
    if any(k.startswith('score_param_proj.') for k in sd):
        cfg.superflex.decoder.score_params = True
    if 'score_head.0.weight' in sd:
        cfg.superflex.decoder.score_hidden = int(sd['score_head.0.weight'].shape[0])
    model = SuperFlex(cfg.superflex).to(device).eval()
    model.load_state_dict(sd)
    model.return_tokens = True
    obs_fn = LossMultiHypothesis(cfg.loss)._observed_consistency

    ds = CachedShapeNet(a.data)
    views = a.views if a.views is not None else list(range(ds.views))
    feats, ious, logits, obj = [], [], [], []
    for v in views:
        ds.set_epoch(v)
        for i, batch in enumerate(DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0)):
            pts = batch['points'].to(device).float()
            out = model(pts)
            p_iou = batch['points_iou'].to(device).float()
            occ = batch['occupancies'].to(device).bool()
            iou = np.stack([compute_ious_sdf_from_outdict(select_hypothesis(out, k, a.k), p_iou, occ, device=p_iou.device)
                            for k in range(a.k)], axis=1)
            feats.append(hypothesis_features(out, pts, a.k, obs_fn).cpu().half())
            ious.append(torch.from_numpy(iou).float())
            logits.append(out['score_logits'].float().cpu())
            n = pts.shape[0]
            obj.append(torch.arange(i * a.batch_size, i * a.batch_size + n))
        print(f"view {v}: done", flush=True)
    res = {'feat': torch.cat(feats), 'iou': torch.cat(ious), 'logits': torch.cat(logits),
           'obj': torch.cat(obj), 'ckpt': a.ckpt, 'data': a.data, 'views': views}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(res, a.out)
    print(f"saved {a.out}: feat {tuple(res['feat'].shape)}")


# ----------------------------------------------------------------------------- selector

class Selector(nn.Module):
    def __init__(self, F_in, hidden=256, dropout=0.2):
        super().__init__()
        self.register_buffer('mu', torch.zeros(F_in))
        self.register_buffer('sd', torch.ones(F_in))
        self.net = nn.Sequential(nn.Linear(F_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, f):  # (B, K, F) -> (B, K) logits
        return self.net((f - self.mu) / self.sd).squeeze(-1)


def selection_metrics(logits, iou):
    sel = logits.argmax(dim=1)
    best = iou.argmax(dim=1)
    return {'iou_top1': iou.gather(1, sel[:, None]).mean().item(),
            'acc': (sel == best).float().mean().item(),
            'iou_oracle': iou.max(dim=1).values.mean().item(),
            'iou_mean': iou.mean().item()}


def fit(a):
    torch.manual_seed(a.seed)
    tr = torch.load(a.train, weights_only=False)
    f, iou, obj = tr['feat'].float(), tr['iou'], tr['obj']
    objs = obj.unique()
    g = torch.Generator().manual_seed(a.seed)
    hold_objs = objs[torch.randperm(len(objs), generator=g)[:max(1, int(a.holdout * len(objs)))]]
    hold = torch.isin(obj, hold_objs)
    ftr, itr, fho, iho = f[~hold], iou[~hold], f[hold], iou[hold]

    m = Selector(f.shape[-1], a.hidden, a.dropout)
    flat = ftr.reshape(-1, f.shape[-1])
    m.mu.copy_(flat.mean(0))
    m.sd.copy_(flat.std(0).clamp_min(1e-4))
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
    best, best_state, log = -1.0, None, []
    for ep in range(a.epochs):
        m.train()
        perm = torch.randperm(len(ftr))
        for s in range(0, len(perm), a.batch_size):
            idx = perm[s:s + a.batch_size]
            target = F.softmax(itr[idx] / a.tau, dim=1)
            loss = -(target * F.log_softmax(m(ftr[idx]), dim=1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            mh = selection_metrics(m(fho), iho)
        log.append({'epoch': ep + 1, **{f'hold_{k}': v for k, v in mh.items()}})
        if mh['iou_top1'] > best:
            best, best_state = mh['iou_top1'], {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    m.eval()
    result = {'holdout_best_iou_top1': best,
              'holdout_old_head': selection_metrics(tr['logits'][hold], iho),
              'holdout_new': selection_metrics(m(fho).detach(), iho)}
    for path in a.val or []:
        va = torch.load(path, weights_only=False)
        with torch.no_grad():
            result[os.path.basename(path)] = {'old_head': selection_metrics(va['logits'], va['iou']),
                                              'new': selection_metrics(m(va['feat'].float()), va['iou'])}
    print(json.dumps(result, indent=1))
    if a.out:
        torch.save({'state_dict': m.state_dict(), 'F_in': f.shape[-1], 'hidden': a.hidden,
                    'result': result, 'log': log, 'args': vars(a)}, a.out)
        with open(os.path.splitext(a.out)[0] + '.json', 'w') as fh:
            json.dump({'result': result, 'log': log, 'args': vars(a)}, fh, indent=1)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--ckpt', required=True)
    e.add_argument('--k', type=int, default=3)
    e.add_argument('--data', required=True)
    e.add_argument('--views', type=int, nargs='+', default=None, help='default: all views in the cache')
    e.add_argument('--config', default=os.path.join(ROOT, 'configs/multihypothesis/train.yaml'))
    e.add_argument('--batch-size', type=int, default=16)
    e.add_argument('--out', required=True)
    t = sub.add_parser('fit')
    t.add_argument('--train', required=True)
    t.add_argument('--val', nargs='*')
    t.add_argument('--holdout', type=float, default=0.1)
    t.add_argument('--epochs', type=int, default=60)
    t.add_argument('--batch-size', type=int, default=256)
    t.add_argument('--lr', type=float, default=1e-3)
    t.add_argument('--wd', type=float, default=1e-2)
    t.add_argument('--hidden', type=int, default=256)
    t.add_argument('--dropout', type=float, default=0.2)
    t.add_argument('--tau', type=float, default=0.01, help='softmax temperature on IoU targets')
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--out', default=None)
    a = p.parse_args(argv)
    return extract(a) if a.cmd == 'extract' else fit(a)


if __name__ == '__main__':
    main()
