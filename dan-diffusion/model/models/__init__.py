from .embeddings import timestep_embedding, ConditionEmbedder
from .transformer import SlotTransformer
from .unet1d import UNet1D


def build_denoiser(cfg: dict, token_dim: int, K: int, num_classes: int = 0):
    """cfg: dict with key `type` in {transformer, unet} plus architecture kwargs."""
    cfg = dict(cfg)
    kind = cfg.pop("type", "transformer")
    if kind == "transformer":
        return SlotTransformer(token_dim=token_dim, K=K, num_classes=num_classes, **cfg)
    if kind == "unet":
        return UNet1D(token_dim=token_dim, K=K, num_classes=num_classes, **cfg)
    raise ValueError(f"unknown denoiser type {kind}")
