"""1D conv U-Net over the ordered slot sequence (baseline of DoS)."""
import torch
import torch.nn as nn

from .embeddings import ConditionEmbedder


class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim, groups=8):
        super().__init__()
        self.n1 = nn.GroupNorm(min(groups, cin), cin)
        self.c1 = nn.Conv1d(cin, cout, 3, padding=1)
        self.cond = nn.Linear(cond_dim, cout)
        self.n2 = nn.GroupNorm(min(groups, cout), cout)
        self.c2 = nn.Conv1d(cout, cout, 3, padding=1)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, c):
        h = self.c1(torch.nn.functional.silu(self.n1(x)))
        h = h + self.cond(torch.nn.functional.silu(c))[:, :, None]
        h = self.c2(torch.nn.functional.silu(self.n2(h)))
        return h + self.skip(x)


class UNet1D(nn.Module):
    """K must be divisible by 2**(len(mults)-1)."""

    def __init__(self, token_dim: int, K: int, base: int = 128, mults=(1, 2, 4), num_classes: int = 0):
        super().__init__()
        cond_dim = base * 2
        self.cond = ConditionEmbedder(cond_dim, num_classes)
        self.inp = nn.Conv1d(token_dim, base, 3, padding=1)
        chans = [base * m for m in mults]
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        cin = base
        for i, ch in enumerate(chans):
            self.down.append(nn.ModuleList([ResBlock(cin, ch, cond_dim), ResBlock(ch, ch, cond_dim),
                                            nn.Conv1d(ch, ch, 3, stride=2, padding=1) if i < len(chans) - 1 else nn.Identity()]))
            cin = ch
        self.mid = nn.ModuleList([ResBlock(cin, cin, cond_dim), ResBlock(cin, cin, cond_dim)])
        for i, ch in reversed(list(enumerate(chans))):
            skip_ch = ch
            self.up.append(nn.ModuleList([ResBlock(cin + skip_ch, ch, cond_dim), ResBlock(ch, ch, cond_dim),
                                          nn.Upsample(scale_factor=2) if i > 0 else nn.Identity()]))
            cin = ch
        self.out = nn.Sequential(nn.GroupNorm(8, cin), nn.SiLU(), nn.Conv1d(cin, token_dim, 3, padding=1))
        nn.init.zeros_(self.out[2].weight)
        nn.init.zeros_(self.out[2].bias)

    def forward(self, x, t, cls=None):
        c = self.cond(t, cls)
        h = self.inp(x.transpose(1, 2))                                    # (B, C, K)
        skips = []
        for r1, r2, down in self.down:
            h = r2(r1(h, c), c)
            skips.append(h)
            h = down(h)
        for r in self.mid:
            h = r(h, c)
        for r1, r2, up in self.up:
            h = r2(r1(torch.cat([h, skips.pop()], dim=1), c), c)
            h = up(h)
        return self.out(h).transpose(1, 2)
