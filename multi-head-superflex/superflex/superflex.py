import torch
import torch.nn as nn
import warnings

from superflex.models.decoder import TransformerDecoder
from superflex.models.decoder_layer import DecoderLayer
from superflex.models.point_encoder import StackedPVConv
from superflex.models.heads import SuperFlexHead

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

        self.point_encoder = StackedPVConv(ctx.point_encoder)

        # decoder.dropout (default 0.1 = original). For K>1, dropout noise is independent per
        # hypothesis row and can decide the WTA winner, so MHP runs may set it to 0.
        decoder_layer = DecoderLayer(d_model=self.emb_dims, nhead=self.n_heads, dim_feedforward=self.dim_feedforward, 
                                               dropout=float(getattr(ctx.decoder, 'dropout', 0.1)),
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

        # Multi-hypothesis extension. K=1 keeps the model identical to the baseline:
        # no hyp_emb, no score_head, forward path falls through to the original branch.
        self.K = getattr(ctx.decoder, 'n_hypotheses', 1)
        if self.K > 1:
            # Small random init so winner-takes-all has something to break the tie.
            # Std is configurable: init_queries are zeros + a sinusoidal PE of O(1), so the
            # 0.02 default barely separates hypotheses (Stage 1 collapsed; see eval notes).
            hyp_std = getattr(ctx.decoder, 'hyp_emb_std', 0.02)
            self.hyp_emb = nn.Parameter(torch.randn(self.K, self.emb_dims) * hyp_std)
            # Scores one logit per hypothesis from the 17th ("assembly summary") query token.
            # score_hidden > 0 uses a 2-layer MLP instead of a linear probe.
            score_hidden = getattr(ctx.decoder, 'score_hidden', 0)
            if score_hidden:
                self.score_head = nn.Sequential(
                    nn.Linear(self.emb_dims, score_hidden), nn.ReLU(), nn.Linear(score_hidden, 1))
            else:
                self.score_head = nn.Linear(self.emb_dims, 1)
            # score_detach: stop the score CE from back-propagating into the shared
            # decoder/encoder, so ranking hypotheses cannot degrade their geometry.
            self.score_detach = bool(getattr(ctx.decoder, 'score_detach', False))
            # hyp_heads: give each hypothesis its OWN primitive heads on the shared decoder
            # tokens (classic multi-head MHP). The query offset hyp_emb alone is easily
            # washed out by a decoder pretrained for one output (E5-E7: near-identical
            # hypotheses). Initialised from the shared heads when loading a K=1 checkpoint.
            if getattr(ctx.decoder, 'hyp_heads', False):
                self.hyp_heads = nn.ModuleList([SuperFlexHead(emb_dims=self.emb_dims, ctx=ctx) for _ in range(self.K)])
            # score_params: also feed the hypothesis' own (detached) primitive parameters to the
            # score head, projected and added to the assembly token. With hyp_heads the token is
            # computed BEFORE the per-hypothesis heads, so without this the score head cannot
            # see what each hypothesis actually predicts.
            if getattr(ctx.decoder, 'score_params', False):
                n_feat = 3 + 2 + 3 + 9 + 1 + (2 + 3 + 3 if getattr(ctx, 'extended', False) else 0)
                self.score_param_proj = nn.Sequential(nn.Linear(self.n_queries * n_feat, self.emb_dims), nn.ReLU(),
                                                      nn.Linear(self.emb_dims, self.emb_dims))

    def load_state_dict(self, state_dict, strict=True):
        """Wrapper around nn.Module.load_state_dict that allows older checkpoints
        missing newly added head parameters (like tapering/bending) while still
        optionally enforcing strict loading for other keys. Also handles positional
        encoding type mismatches (e.g., loading sinusoidal PE checkpoint into a none PE model).
        """
        allowed_prefixes = [
            "heads.tapering_head",
            "heads.bending_k_head",
            "heads.bending_a_head",
            # Multi-hypothesis heads: absent from baseline/robust checkpoints.
            "hyp_emb",
            "score_head",
            "hyp_heads",
            "score_param_proj",
        ]
        
        res = super(SuperFlex, self).load_state_dict(state_dict, strict=False)
        if hasattr(self, 'hyp_heads') and not any(k.startswith('hyp_heads.') for k in state_dict):
            # K=1 / shared-head checkpoint: start every hypothesis head from the shared head
            for h in self.hyp_heads:
                h.load_state_dict(self.heads.state_dict())
        missing = list(res.missing_keys)
        unexpected = list(res.unexpected_keys)

        # Allow missing keys that belong to newly added heads
        filtered_missing = [k for k in missing if not any(k.startswith(p) for p in allowed_prefixes)]
        if strict:
            if filtered_missing or unexpected:
                msg = ''
                if filtered_missing:
                    msg += f"Missing key(s) in state_dict: {filtered_missing}. \n"
                if unexpected:
                    msg += f"Unexpected key(s) in state_dict: {unexpected}. \n"
                raise RuntimeError(msg)
        else:
            if missing or unexpected:
                warnings.warn(f"load_state_dict warnings -- missing: {missing}, unexpected: {unexpected}")
    
    @staticmethod
    def hypothesis_param_vector(out):
        """(B*K, P*F) flat vector of one hypothesis' primitive parameters, primitives
        ordered by existence so the vector does not depend on slot order."""
        keys = [k for k in ('scale', 'shape', 'trans', 'rotate', 'exist', 'tapering', 'bending_k', 'bending_a') if k in out]
        n, P = out['scale'].shape[:2]
        feats = torch.cat([out[k].reshape(n, P, -1) for k in keys], dim=-1)  # (n, P, F)
        order = out['exist'].reshape(n, P).argsort(dim=1, descending=True)
        feats = torch.gather(feats, 1, order[..., None].expand_as(feats))
        return feats.flatten(1)

    def forward(self, x):
        B = x.shape[0]
        point_features = self.point_encoder(x)

        if self.K > 1:
            # Fold K hypotheses into the batch dim so the rest of the decoder
            # stack is unchanged. Each sample's point features are duplicated
            # K times consecutively, matching repeat_interleave on the GT batch
            # in LossMultiHypothesis.
            point_features = point_features.repeat_interleave(self.K, dim=0)  # (B*K, N, D)

            # Build per-hypothesis starting queries: shared init_queries plus a
            # small per-hypothesis offset. Shape (B*K, n_queries+1, D), ordered
            # so that index b*K + k corresponds to (sample b, hypothesis k).
            q_per_hyp = self.init_queries.unsqueeze(0) + self.hyp_emb.unsqueeze(1)  # (K, n_queries+1, D)
            tgt = q_per_hyp.repeat(B, 1, 1)  # (B*K, n_queries+1, D)
        else:
            tgt = self.init_queries  # 2D; decoder broadcasts across the batch dim

        refined_queries_list, assign_matrices = self.layers(tgt, point_features)
        outdict_list = []

        # TODO remove this in the final version. there is no need to compute the output for all of them
        thred = 24
        for i, q in enumerate(refined_queries_list):
            outdict_list += [self.heads(q[:,:-1,...])]
            assign_matrix = assign_matrices[i]
            assign_matrix = torch.softmax(assign_matrix, dim=2)
            outdict_list[i]['assign_matrix'] = assign_matrix
            # outdict_list[i]['exist'] = (assign_matrix.sum(1) > thred).to(torch.float32).detach()[...,None]

        out = outdict_list[-1]
        if self.K > 1 and hasattr(self, 'hyp_heads'):
            q = refined_queries_list[-1][:, :-1].reshape(B, self.K, self.n_queries, -1)
            per_k = [self.hyp_heads[k](q[:, k]) for k in range(self.K)]
            hyp_out = {key: torch.stack([o[key] for o in per_k], dim=1).flatten(0, 1) for key in per_k[0]}
            hyp_out['assign_matrix'] = out['assign_matrix']
            out = hyp_out
        if self.K > 1:
            # Score each hypothesis from its 17th query token (the slot the
            # primitive heads do not consume). Reshape back to (B, K).
            assembly_tok = refined_queries_list[-1][:, -1]  # (B*K, D)
            if self.score_detach:
                assembly_tok = assembly_tok.detach()
            if hasattr(self, 'score_param_proj'):
                assembly_tok = assembly_tok + self.score_param_proj(self.hypothesis_param_vector(out).detach())
            if getattr(self, 'return_tokens', False):  # for post-hoc selectors (scripts/score_selector.py)
                out['hyp_tokens'] = refined_queries_list[-1]  # (B*K, n_queries+1, D)
            out['score_logits'] = self.score_head(assembly_tok).squeeze(-1).view(B, self.K)
        return out
