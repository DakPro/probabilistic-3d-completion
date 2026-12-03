"""Helpers for multi-hypothesis (MHP) SuperFlex outputs.

A K-hypothesis SuperFlex returns an out_dict whose per-primitive tensors have
leading dim B*K, sample-major (row b*K + k is sample b, hypothesis k), plus
`score_logits` of shape (B, K). These helpers convert between that layout and
the plain B-row out_dict every downstream consumer (IoU, visualisers, npz
export) expects.
"""
import torch


def _is_folded(v, B, K):
    return torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B * K


def split_hypotheses(out, K):
    """Return {key: tensor of shape (B, K, ...)} for every folded tensor in `out`."""
    B = out['score_logits'].shape[0]
    return {k: v.view(B, K, *v.shape[1:]) for k, v in out.items()
            if k != 'score_logits' and _is_folded(v, B, K)}


def select_hypothesis(out, idx, K):
    """Pick hypothesis idx[b] for each sample b; returns a plain B-row out_dict.

    idx: LongTensor (B,) or int (same hypothesis for every sample).
    """
    B = out['score_logits'].shape[0]
    if isinstance(idx, int):
        idx = torch.full((B,), idx, dtype=torch.long, device=out['score_logits'].device)
    rows = torch.arange(B, device=idx.device) * K + idx
    sel = {}
    for k, v in out.items():
        if k == 'score_logits':
            continue
        sel[k] = v[rows] if _is_folded(v, B, K) else v
    return sel


def top_hypothesis(out, K):
    """Select each sample's highest-scoring hypothesis."""
    return select_hypothesis(out, out['score_logits'].argmax(dim=1), K)


def hypothesis_probs(out):
    """Softmax over score logits, (B, K)."""
    return torch.softmax(out['score_logits'], dim=1)
