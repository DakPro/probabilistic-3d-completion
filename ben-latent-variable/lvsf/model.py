"""LatentSuperFlex: SuperFlex conditioned on a latent code z (conditional VAE).

    partial cloud x ──PVCNN──> point features F ──pool──> c = [mean F, max F]
                                                   ├─> prior      p(z | x)    = N(mu_p, sigma_p)
    full shape y (training only) ──PointNet──┬─────┴─> posterior  q(z | x, y) = N(mu_q, sigma_q)
                                             z ~ q (train) or z ~ p (test, S samples)
    17 queries ──[decoder layer -> FiLM(z)] x 3──> 16 superquadrics (+ assembly token)

How z enters (latent.cond, any of):
  film   per decoder layer, queries <- queries * (1 + gamma_l(z)) + beta_l(z)   (default)
  query  init queries <- init queries + W z
  heads  final queries <- final queries + W z, right before the primitive heads
Every conditioning layer is zero-initialised, and so is the prior's output layer, so a freshly
built model loaded from a K=1 SuperFlex checkpoint reproduces it exactly, for any z.

S samples per object are folded into the batch as rows b*S + s, the layout the multi-hypothesis
tools in ../multi-head-superflex use. The output carries score_logits = 0 of shape (B, S)
(uniform weight per sample), so uncertainty_eval / case_gallery / tto treat samples as
hypotheses unchanged. Latent statistics are returned under out['lat_*'] with B rows.
"""
import torch
import torch.nn as nn

from . import MHP_ROOT  # noqa: F401  (puts ../multi-head-superflex on sys.path)
from superflex.superflex import SuperFlex


def _mlp(dims, final_zero=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    if final_zero:
        nn.init.zeros_(layers[-1].weight)
        nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


class FullShapeEncoder(nn.Module):
    """PointNet over points of the complete shape (inside points from the occupancy samples)."""

    def __init__(self, out_dims=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, out_dims))

    def forward(self, pts):  # (B, M, 3) -> (B, out_dims)
        return self.mlp(pts).max(dim=1).values


GT_PARAM_KEYS = ('gt_scale', 'gt_shape', 'gt_trans', 'gt_rotate', 'gt_exist', 'gt_tapering', 'gt_bending')
GT_PARAM_DIM = 3 + 2 + 3 + 9 + 1 + 2 + 6  # per primitive


class ParamSetEncoder(nn.Module):
    """Encoder over the pseudo-GT superquadric parameters (16 primitives x 26 numbers): a shared
    per-primitive MLP, then mean+max pooling (order-invariant). This is the most direct
    description of what the decoder must output, so the posterior can tell e.g. which back."""

    def __init__(self, out_dims=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(GT_PARAM_DIM, 128), nn.ReLU(), nn.Linear(128, out_dims), nn.ReLU())
        self.out = nn.Linear(2 * out_dims, out_dims)

    def forward(self, params):  # (B, P, 26) -> (B, out_dims)
        h = self.mlp(params)
        return self.out(torch.cat([h.mean(1), h.max(1).values], dim=-1))


def gt_param_set(batch):
    """(B, P, 26) per-primitive pseudo-GT parameters from a cached batch."""
    B, P = batch['gt_scale'].shape[:2]
    f = torch.cat([batch[k].float().reshape(B, P, -1) for k in GT_PARAM_KEYS], dim=-1)
    assert f.shape[-1] == GT_PARAM_DIM, f.shape
    return f


class LatentSuperFlex(SuperFlex):
    def __init__(self, ctx):
        ctx.decoder.n_hypotheses = 1  # samples are folded in forward(), not via the MHP path
        super().__init__(ctx)
        lat = ctx.latent
        self.z_dim = int(lat.z_dim)
        self.cond = set(str(lat.get('cond', 'film')).split('+'))
        assert self.cond <= {'film', 'query', 'heads'} and self.cond, f'bad latent.cond {lat.cond}'
        self.prior_type = str(lat.get('prior', 'learned'))
        assert self.prior_type in ('learned', 'standard')
        D, Z, H = self.emb_dims, self.z_dim, int(lat.get('hidden', 256))
        n_layers = len(self.layers.layers)
        if 'film' in self.cond:
            self.film = nn.ModuleList([_mlp([Z, H, 2 * D], final_zero=True) for _ in range(n_layers)])
        if 'query' in self.cond:
            self.z_query = _mlp([Z, H, D], final_zero=True)
        if 'heads' in self.cond:
            self.z_heads = _mlp([Z, H, D], final_zero=True)
        if self.prior_type == 'learned':
            self.prior_net = _mlp([2 * D, H, 2 * Z], final_zero=True)  # starts as N(0, I)
        # True: the prior reads a detached copy of the context, so its KL cannot reach (and wreck)
        # the pretrained point encoder. Needed with loss.kl_mode=prior_fit, where the KL is large.
        self.prior_stopgrad = bool(lat.get('prior_stopgrad', False))
        self.posterior_input = str(lat.get('posterior_input', 'points'))
        assert self.posterior_input in ('points', 'params'), f'bad latent.posterior_input {self.posterior_input}'
        self.full_encoder = FullShapeEncoder(H) if self.posterior_input == 'points' else ParamSetEncoder(H)
        self.posterior_net = _mlp([2 * D + H, H, 2 * Z])
        # Start the posterior nearly deterministic (sigma ~ 0.14): with sigma ~ 1 the code is
        # mostly noise at first, the decoder learns to ignore it, and the latent collapses.
        nn.init.constant_(self.posterior_net[-1].bias[Z:], float(lat.get('post_logvar_init', -4.0)))

    # ------------------------------------------------------------------ latent distributions
    def context(self, x):
        F = self.point_encoder(x)  # (B, N, D)
        return F, torch.cat([F.mean(1), F.max(1).values], dim=-1)

    def prior(self, c):
        if self.prior_type == 'standard':
            z0 = c.new_zeros(c.shape[0], self.z_dim)
            return z0, z0
        mu, logvar = self.prior_net(c.detach() if self.prior_stopgrad else c).chunk(2, dim=-1)
        return mu, logvar.clamp(-8, 4)

    def posterior_features(self, batch, n_points=512, generator=None):
        """What the posterior sees of the complete shape, for this model's latent.posterior_input."""
        if self.posterior_input == 'params':
            return gt_param_set(batch).to(batch['points'].device)
        return full_shape_points(batch, n_points, generator=generator)

    def posterior(self, c, full):
        mu, logvar = self.posterior_net(torch.cat([c, self.full_encoder(full)], dim=-1)).chunk(2, dim=-1)
        return mu, logvar.clamp(-8, 4)

    # ------------------------------------------------------------------ decoding
    def decode(self, F, z):
        """F: (R, N, D) point features, z: (R, Z) -> out_dict with R rows."""
        R = F.shape[0]
        dec = self.layers
        tgt = self.init_queries.unsqueeze(0).expand(R, -1, -1)
        if 'query' in self.cond:
            tgt = tgt + self.z_query(z)[:, None]
        output = dec.positional_encoding(tgt)
        mask = None
        assign = None
        for i, layer in enumerate(dec.layers):
            output = layer(output, F, memory_mask=mask)
            if 'film' in self.cond:
                gamma, beta = self.film[i](z)[:, None].chunk(2, dim=-1)
                output = output * (1 + gamma) + beta
            assign = F @ dec.project_queries(output).transpose(-1, -2)[..., :-1]
            if dec.masked_attention:
                m = torch.softmax(assign, dim=-1) > 0.5
                m = m.transpose(-1, -2)
                mask = torch.cat((m, torch.ones((m.shape[0], 1, m.shape[2]), dtype=torch.bool, device=m.device)), dim=-2)
        q = output[:, :-1]
        if 'heads' in self.cond:
            q = q + self.z_heads(z)[:, None]
        out = self.heads(q)
        out['assign_matrix'] = torch.softmax(assign, dim=2)
        return out

    def forward(self, x, S=1, full=None, z=None, use_mean=False):
        """x: (B, N, 3) partial input.
        full: posterior_features(batch): complete-shape points (B, M, 3) or pseudo-GT parameter set
              (B, P, 26) -> z from the posterior (training / reconstruction).
        z: (B*S, Z) explicit codes. Otherwise z from the prior: S samples, or its mean if use_mean."""
        B = x.shape[0]
        F, c = self.context(x)
        mu_p, logvar_p = self.prior(c)
        out_lat = {'lat_mu_p': mu_p, 'lat_logvar_p': logvar_p}
        if z is None:
            if full is not None:
                mu, logvar = self.posterior(c, full)
                out_lat.update(lat_mu_q=mu, lat_logvar_q=logvar)
            else:
                mu, logvar = mu_p, logvar_p
            mu, logvar = mu.repeat_interleave(S, 0), logvar.repeat_interleave(S, 0)
            z = mu if use_mean else mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        assert z.shape[0] == B * S, f'z has {z.shape[0]} rows, expected B*S={B * S}'
        out = self.decode(F.repeat_interleave(S, 0) if S > 1 else F, z)
        out['score_logits'] = x.new_zeros(B, S)
        out['lat_z'] = z
        out.update(out_lat)
        return out

    LATENT_PREFIXES = ('film.', 'z_query.', 'z_heads.', 'prior_net.', 'full_encoder.', 'posterior_net.')

    def latent_parameter_names(self):
        """Names of the parameters that exist only in the latent model (not in SuperFlex)."""
        return [n for n, _ in self.named_parameters() if n.startswith(self.LATENT_PREFIXES)]

    def load_state_dict(self, state_dict, strict=True):
        """SuperFlex/K=1 checkpoints lack every latent module: allow those to be missing."""
        new = self.LATENT_PREFIXES
        ours = {k for k in self.state_dict() if k.startswith(new)}
        if strict and not ours & set(state_dict):
            res = nn.Module.load_state_dict(self, state_dict, strict=False)
            bad = [k for k in res.missing_keys if not k.startswith(new) and not k.startswith('heads.')] + list(res.unexpected_keys)
            if bad:
                raise RuntimeError(f'unexpected/missing keys loading a SuperFlex checkpoint: {bad}')
            return res
        return nn.Module.load_state_dict(self, state_dict, strict=strict)


def full_shape_points(batch, n=512, generator=None):
    """(B, n, 3) points of the COMPLETE shape for the posterior: the occupancy query points that
    are inside the GT, resampled to n per object (objects with none fall back to the input)."""
    q, occ, x = batch['points_iou'].float(), batch['occupancies'].bool(), batch['points'].float()
    out = []
    for b in range(q.shape[0]):
        pts = q[b][occ[b]]
        if pts.shape[0] == 0:
            pts = x[b]
        idx = torch.randint(0, pts.shape[0], (n,), generator=generator, device=pts.device if generator is None else 'cpu')
        out.append(pts[idx.to(pts.device)])
    return torch.stack(out)
