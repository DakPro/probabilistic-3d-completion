from .unet1d import UNet1D
from .transformer import SlotTransformer
from .point_encoder import PointEncoder

NETS = {"unet1d": UNet1D, "transformer": SlotTransformer}


def build_net(cfg: dict, token_dim: int, K: int, n_classes: int = 0, use_points: bool = False):
    cfg = dict(cfg)
    kind = cfg.pop("kind", "unet1d")
    return NETS[kind](token_dim=token_dim, K=K, n_classes=n_classes, use_points=use_points, **cfg)


__all__ = ["UNet1D", "SlotTransformer", "PointEncoder", "build_net", "NETS"]
