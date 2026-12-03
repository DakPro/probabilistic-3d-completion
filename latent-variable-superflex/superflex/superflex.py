import torch
import torch.nn as nn
import warnings

from superflex.models.decoder import TransformerDecoder
from superflex.models.decoder_layer import DecoderLayer
from superflex.models.point_encoder import StackedPVConv
from superflex.models.heads import SuperFlexHead
from superflex.models.cvae import Prior,Posterior,reductor,sample_z

class SuperFlex(nn.Module):
    def __init__(self, ctx):
        super(SuperFlex, self).__init__()
        self.n_layers = ctx.decoder.n_layers
        self.n_heads = ctx.decoder.n_heads
        self.n_queries = ctx.decoder.n_queries
        self.deep_supervision = ctx.decoder.deep_supervision
        self.pos_encoding_type = ctx.decoder.pos_encoding_type
        self.dim_feedforward = ctx.decoder.dim_feedforward
        self.emb_dims = ctx.point_encoder.l3.out_channels # output dimension of pvcnn
        self.latent = getattr(ctx, 'latent', None)

        self.point_encoder = StackedPVConv(ctx.point_encoder)
        if self.latent:
            self.prior = Prior(self.latent.z_dim,self.latent.hidden_dist)
            self.posterior = Posterior(self.latent.z_dim,self.latent.hidden_dist)

        decoder_layer = DecoderLayer(d_model=self.emb_dims, nhead=self.n_heads, dim_feedforward=self.dim_feedforward, 
                                               batch_first=True, swapped_attention=ctx.decoder.swapped_attention)
        self.layers = TransformerDecoder(decoder_layer=decoder_layer, n_layers=self.n_layers, 
                                         max_len=self.n_queries, pos_encoding_type=self.pos_encoding_type, 
                                         masked_attention=ctx.decoder.masked_attention)
        
        self.layers.project_queries = nn.Sequential(
            nn.Linear(self.emb_dims, self.emb_dims),
            nn.ReLU(),
            nn.Linear(self.emb_dims, self.emb_dims),
        )


        self.heads = SuperFlexHead(emb_dims=self.emb_dims, ctx=ctx)
        init_queries = torch.zeros(self.n_queries + 1, self.emb_dims)
        self.register_buffer('init_queries', init_queries) # TODO double check -> new codebase

    def load_state_dict(self, state_dict, strict=True):
        """Wrapper around nn.Module.load_state_dict that allows older checkpoints
        missing newly added head parameters (like tapering/bending) or CVAE
        modules (when warm-starting from a deterministic checkpoint) while still
        enforcing strict loading for all other keys.
        """
        allowed_prefixes = [
            "heads.tapering_head",
            "heads.bending_k_head",
            "heads.bending_a_head",
        ]

        # When warm-starting a CVAE model from a deterministic checkpoint (no 'prior.' keys),
        # allow new prior/posterior modules and replaced MLP heads to initialize fresh.
        if self.latent and not any(k.startswith("prior.") for k in state_dict):
            allowed_prefixes += [
                "prior.",
                "posterior.",
                "heads.scale_head",
                "heads.shape_head",
                "heads.rot_head",
                "heads.t_head",
                "heads.exist_head",
            ]

        res = super(SuperFlex, self).load_state_dict(state_dict, strict=False)
        missing = list(res.missing_keys)
        unexpected = list(res.unexpected_keys)

        filtered_missing = [k for k in missing if not any(k.startswith(p) for p in allowed_prefixes)]
        filtered_unexpected = [k for k in unexpected if not any(k.startswith(p) for p in allowed_prefixes)]

        if strict:
            if filtered_missing or filtered_unexpected:
                msg = ''
                if filtered_missing:
                    msg += f"Missing key(s) in state_dict: {filtered_missing}. \n"
                if filtered_unexpected:
                    msg += f"Unexpected key(s) in state_dict: {filtered_unexpected}. \n"
                raise RuntimeError(msg)
        else:
            if missing or unexpected:
                warnings.warn(f"load_state_dict warnings -- missing: {missing}, unexpected: {unexpected}")

        return res
    def forward(self, x,y=None):
        point_features = self.point_encoder(x)
        
        prior_dist = None
        posterior_dist = None
        if self.latent:
            c_X = reductor(point_features)
            prior_dist = self.prior(c_X)
            if y is not None:
                clean_point_features = self.point_encoder(y)
                c_Y = reductor(clean_point_features)
                posterior_dist = self.posterior(c_X, c_Y)
                mu, logvar = posterior_dist.chunk(2, dim=-1)
            else:
                mu, logvar = prior_dist.chunk(2, dim=-1)
            z = sample_z(mu, logvar)
                

        refined_queries_list, assign_matrices = self.layers(self.init_queries, point_features)
        outdict_list = []

        # TODO remove this in the final version. there is no need to compute the output for all of them   
        thred = 24
        for i, q in enumerate(refined_queries_list): 
            q_prim = q[:, :-1, ...]  # (B, Q, emb_dims)
            if self.latent:
                z_exp = z.unsqueeze(1).expand(-1, q_prim.size(1), -1)  # (B, Q, z_dim)
                heads_input = torch.cat([q_prim, z_exp], dim=-1)
            else:
                heads_input = q_prim
            
            outdict_list += [self.heads(heads_input)]
            assign_matrix = assign_matrices[i]
            assign_matrix = torch.softmax(assign_matrix, dim=2)
            outdict_list[i]['assign_matrix'] = assign_matrix 
            # outdict_list[i]['exist'] = (assign_matrix.sum(1) > thred).to(torch.float32).detach()[...,None]
        out = outdict_list[-1]

        if self.latent:
            out['prior_dist'] = prior_dist
            out['posterior_dist'] = posterior_dist  # None during eval/inference
        return out
