"""Evaluate a SuperFlex / MHP checkpoint on a cached val set (superflex/data/cache.py).

Prints the same metrics as training validation. With K>1 that includes the IoU of the
score-selected hypothesis (iou / iou_top1), best-of-K (iou_oracle), mean, spread, and
score_top1_acc. Use --k 1 with the robust checkpoint for the deterministic baseline on
the same inputs.

  python scripts/eval_cached.py --ckpt checkpoints/robust/ckpt.pt --k 1 --val data/cache/val_chair_partial.pt
  python scripts/eval_cached.py --ckpt /content/drive/MyDrive/mvp-cache/runs/<run>/epoch_5.pt --k 3 \
      --val data/cache/val_chair_partial.pt
"""
import argparse
import json
import os
import sys

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'train'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--k', type=int, required=True, help='number of hypotheses the checkpoint was trained with')
    p.add_argument('--val', required=True, help='cached val .pt')
    p.add_argument('--config', default=os.path.join(ROOT, 'configs/multihypothesis/train.yaml'))
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--out', default=None, help='optional JSON file for the metrics')
    a = p.parse_args()

    from superflex.superflex import SuperFlex
    from superflex.loss.loss import Loss
    from superflex.data.cache import CachedShapeNet
    from trainer import Trainer

    cfg = OmegaConf.load(a.config)
    cfg.superflex.decoder.n_hypotheses = a.k
    cfg.loss.K = a.k
    if a.k == 1:
        cfg.loss.type = 'geom'  # baseline: plain geometric loss, no score head
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    sd = ck.get('model_state_dict', ck)
    # Rebuild the score head the checkpoint was trained with (linear vs MLP).
    if any(k.startswith('hyp_heads.') for k in sd):
        cfg.superflex.decoder.hyp_heads = True
    if any(k.startswith('score_param_proj.') for k in sd):
        cfg.superflex.decoder.score_params = True
    if 'score_head.0.weight' in sd:
        cfg.superflex.decoder.score_hidden = int(sd['score_head.0.weight'].shape[0])
    model = SuperFlex(cfg.superflex).to(device)
    model.load_state_dict(sd)

    ds = CachedShapeNet(a.val)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0)
    tcfg = OmegaConf.create({'num_epochs': 1, 'save_path': None})
    metrics = Trainer(model, None, None, {'val': loader}, Loss(cfg.loss).to(device), tcfg).evaluate(0)
    metrics = {k: float(v) for k, v in metrics.items()}
    print(json.dumps({'ckpt': a.ckpt, 'k': a.k, 'val': a.val, 'n': len(ds), **metrics}, indent=1))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump({'ckpt': a.ckpt, 'k': a.k, 'val': a.val, 'n': len(ds), **metrics}, f, indent=1)


if __name__ == '__main__':
    main()
