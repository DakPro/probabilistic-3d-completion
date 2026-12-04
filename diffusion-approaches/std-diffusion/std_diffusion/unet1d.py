"""1D convolutional U-Net over the ordered slot axis (paper §3.3: "a 1D convolutional U-Net"; details
[unspecified] -> Ho et al. 2020 U-Net transposed to 1D, PLAN §2).

Generic in the token dimension: in_ch = codec.token_dim (15 for std, 23 for flex).
Input/output (B, K, D); internally channels-first (B, D, K). K must be divisible by 2**(len(mults)-1).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Sinusoidal embedding (Ho et al. / Vaswani)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _norm(ch):
    return nn.GroupNorm(min(8, ch), ch)


class ResBlock1D(nn.Module):
    def __init__(self, cin, cout, t_dim, dropout=0.1):
        super().__init__()
        self.n1 = _norm(cin)
        self.c1 = nn.Conv1d(cin, cout, 3, padding=1)
        self.t = nn.Linear(t_dim, cout)
        self.n2 = _norm(cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv1d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(temb))[:, :, None]          # time-embedding FiLM (additive, as Ho et al.)
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return self.skip(x) + h


class Attn1D(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm = _norm(ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)
        self.proj = nn.Linear(ch, ch)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        h = self.norm(x).transpose(1, 2)                   # (B, K, C)
        h, _ = self.attn(h, h, h, need_weights=False)
        return x + self.proj(h).transpose(1, 2)


class Down(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c = nn.Conv1d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.c(x)


class Up(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c = nn.Conv1d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.c(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet1D(nn.Module):
    def __init__(self, in_ch=15, base=64, mults=(1, 2, 4), n_res=2, attn_levels=(1, 2), heads=4, dropout=0.1,
                 t_dim=256, t_sin_dim=64, head_norm=True):
        super().__init__()
        self.in_ch, self.mults = in_ch, tuple(mults)
        self.t_sin_dim = t_sin_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_sin_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.stem = nn.Conv1d(in_ch, base, 3, padding=1)
        chans = [base * m for m in mults]

        self.down = nn.ModuleList()
        skip_ch = [base]
        ch = base
        for lvl, c in enumerate(chans):
            blocks = nn.ModuleList()
            for _ in range(n_res):
                blocks.append(nn.ModuleList([ResBlock1D(ch, c, t_dim, dropout),
                                             Attn1D(c, heads) if lvl in attn_levels else nn.Identity()]))
                ch = c
                skip_ch.append(ch)
            down = Down(ch) if lvl < len(chans) - 1 else None
            if down is not None:
                skip_ch.append(ch)
            self.down.append(nn.ModuleDict({"blocks": blocks, **({"down": down} if down is not None else {})}))

        self.mid1 = ResBlock1D(ch, ch, t_dim, dropout)
        self.mid_attn = Attn1D(ch, heads)
        self.mid2 = ResBlock1D(ch, ch, t_dim, dropout)

        self.up = nn.ModuleList()
        for lvl in reversed(range(len(chans))):
            c = chans[lvl]
            blocks = nn.ModuleList()
            for _ in range(n_res + 1):
                blocks.append(nn.ModuleList([ResBlock1D(ch + skip_ch.pop(), c, t_dim, dropout),
                                             Attn1D(c, heads) if lvl in attn_levels else nn.Identity()]))
                ch = c
            up = Up(ch) if lvl > 0 else None
            self.up.append(nn.ModuleDict({"blocks": blocks, **({"up": up} if up is not None else {})}))
        assert not skip_ch

        # head_norm=False drops the output-head GroupNorm (ablation U1; mirrors flex-diffusion: with K=16 slots
        # the per-sample GN in the head limits eps-prediction at high noise in flex's overfit test).
        self.out_norm = _norm(ch) if head_norm else nn.Identity()
        self.out = nn.Conv1d(ch, in_ch, 3, padding=1)
        nn.init.zeros_(self.out.weight)                     # zero-init output conv
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """x (B, K, D), t (B,) integer timesteps -> eps_hat (B, K, D)."""
        B, K, D = x.shape
        f = 2 ** (len(self.mults) - 1)
        assert K % f == 0, f"K={K} must be divisible by {f}"
        assert D == self.in_ch, (D, self.in_ch)
        temb = self.t_mlp(timestep_embedding(t, self.t_sin_dim))
        h = self.stem(x.transpose(1, 2))
        hs = [h]
        for lvl in self.down:
            for res, attn in lvl["blocks"]:
                h = attn(res(h, temb))
                hs.append(h)
            if "down" in lvl:
                h = lvl["down"](h)
                hs.append(h)
        h = self.mid2(self.mid_attn(self.mid1(h, temb)), temb)
        for lvl in self.up:
            for res, attn in lvl["blocks"]:
                h = attn(res(torch.cat([h, hs.pop()], dim=1), temb))
            if "up" in lvl:
                h = lvl["up"](h)
        return self.out(F.silu(self.out_norm(h))).transpose(1, 2)


def build_unet(cfg_model, in_ch: int) -> UNet1D:
    g = (lambda k, d: cfg_model.get(k, d)) if cfg_model is not None else (lambda k, d: d)
    return UNet1D(in_ch=in_ch, base=g("base", 64), mults=tuple(g("mults", (1, 2, 4))), n_res=g("n_res", 2),
                  attn_levels=tuple(g("attn_levels", (1, 2))), heads=g("heads", 4), dropout=g("dropout", 0.1),
                  t_dim=g("t_dim", 256), t_sin_dim=g("t_sin_dim", 64), head_norm=g("head_norm", True))


build = build_unet   # flex-diffusion spelling


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
