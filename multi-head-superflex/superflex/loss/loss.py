import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment

from superflex.loss.utils import parametric_to_points_extended, sdf_batch
from superflex.loss.sampler import EqualDistanceSamplerSQ

def _chamfer_terms(pred, gt):
    """pred (..., Np, 3), gt (..., Ng, 3) -> mean nearest-neighbour distance
    pred->gt and gt->pred, each of shape (...)."""
    with torch.no_grad():
        d = torch.cdist(pred, gt)  # (..., Np, Ng)
        nn_p2g = d.argmin(dim=-1)  # (..., Np)
        nn_g2p = d.argmin(dim=-2)  # (..., Ng)
        del d
    gt_nn = torch.gather(gt, -2, nn_p2g.unsqueeze(-1).expand(*nn_p2g.shape, 3))
    pred_nn = torch.gather(pred, -2, nn_g2p.unsqueeze(-1).expand(*nn_g2p.shape, 3))
    p2g = (pred - gt_nn).norm(dim=-1).mean(dim=-1)
    g2p = (gt - pred_nn).norm(dim=-1).mean(dim=-1)
    return p2g, g2p


def subsample_iou_points(batch, n):
    """Random subset of n points_iou/occupancies (same indices for every sample).
    Returns `batch` unchanged if n is None or there are already <= n points."""
    if n is None or 'points_iou' not in batch or batch['points_iou'].shape[1] <= n:
        return batch
    M = batch['points_iou'].shape[1]
    idx = torch.randperm(M, device=batch['points_iou'].device)[:n]
    out = dict(batch)
    out['points_iou'] = batch['points_iou'][:, idx]
    out['occupancies'] = batch['occupancies'][:, idx.to(batch['occupancies'].device)]
    return out


class LossGeometric(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        
        # Loss weights
        self.w_exist = getattr(cfg, 'w_exist', 1.0)
        self.w_geometric = getattr(cfg, 'w_geometric', 1.0)
        self.w_geometric_f = getattr(cfg, 'w_geometric_f', 1.0)
        self.w_iou = getattr(cfg, 'w_iou', 0.0)
        
        # Hungarian matching costs
        self.c_geometric = getattr(cfg, 'c_geometric', 1.0)
        self.c_z_align = getattr(cfg, 'c_z_align', 0.0)
        self.c_exist = getattr(cfg, 'c_exist', 0.0)
        
        # Sampling
        self.sampler = EqualDistanceSamplerSQ(n_samples=cfg.n_samples, D_eta=0.05, D_omega=0.05)
        self.n_samples_cost = getattr(cfg, 'n_samples_cost', 64)
        # Points per shape for the differentiable IoU loss. The dataloader gives
        # ~100k; building SDFs on all of them OOMs a 16 GB GPU. None = use all.
        self.n_samples_iou = getattr(cfg, 'n_samples_iou', None)
    
    def geometric_error_cd(self, pred, gt, mask=None, per_sample=False):
        """Chamfer distance for geometric matching.

        When `mask` is provided and `per_sample=True`, returns a (B,) tensor
        of per-sample Chamfer averages instead of the single scalar mean.
        """
        if mask is None:
            B, P, _, _ = gt.shape
            gt_ext = gt.unsqueeze(1).expand(B, P, P, -1, 3)
            dists = torch.norm(pred.unsqueeze(4) - gt_ext.unsqueeze(3), dim=-1)
            mean_pred_to_gt = dists.min(dim=4)[0].mean(dim=3)  # (B, P_pred, P_gt)
            mean_gt_to_pred = dists.min(dim=3)[0].mean(dim=3)  # (B, P_pred, P_gt)
            chamfer = mean_pred_to_gt + mean_gt_to_pred
            return chamfer

        # Masked mode: compute per-primitive chamfer and aggregate using mask.
        # Same values/gradients as min over the full (B, P, Np, Ng) distance
        # matrix, but that matrix is only built without grad (to pick nearest
        # neighbours) and freed; grad flows through the matched pairs only.
        # The old broadcast version kept a (B, P, Np, Ng, 3) graph: 2.4 GB per
        # call at B*K = 48, which OOMed a T4.
        mean_pred_to_gt, mean_gt_to_pred = _chamfer_terms(pred, gt)  # (B, P) each
        chamfer_per_prim = mean_pred_to_gt + mean_gt_to_pred  # (B, P)
        m = mask.squeeze(-1)
        if per_sample:
            numer = (chamfer_per_prim * m).sum(dim=1)  # (B,)
            denom = m.sum(dim=1) + 1e-6
            return numer / denom
        return (chamfer_per_prim * m).sum() / (mask.sum() + 1e-6)
        
    def sample(self, scale, shape):
        """Sample eta/omega parameters for superquadric reconstruction."""
        etas, omegas = self.sampler.sample_on_batch(
            scale.detach().cpu().numpy(),
            shape.detach().cpu().numpy()
        )
        # Make sure we don't get nan for gradients
        etas[etas == 0] += 1e-6
        omegas[omegas == 0] += 1e-6

        # Move to tensors
        etas = scale.new_tensor(etas)
        omegas = scale.new_tensor(omegas)
        return etas, omegas 

    def forward(self, batch, out_dict, reduction='mean'):
        """Compute the geometric loss.

        reduction: 'mean' returns a scalar (unchanged legacy behaviour);
                   'none' returns a per-sample tensor of shape (B,) so that
                   downstream multi-hypothesis wrappers can select winners.
        """
        gt_scale = batch['gt_scale'].cuda().float()
        gt_shape = batch['gt_shape'].cuda().float()
        gt_trans = batch['gt_trans'].cuda().float()
        gt_rotate = batch['gt_rotate'].cuda().float()
        gt_rotate_q = batch['gt_rotate_q'].cuda().float()
        gt_exist = batch['gt_exist'].cuda().float()
        gt_tapering = batch['gt_tapering'].cuda().float()
        gt_bending = batch['gt_bending'].cuda().float()

        B, P = gt_scale.shape[:2]

        # Sample and compute points for GT
        gt_sq_etas, gt_sq_omegas = self.sample(gt_scale, gt_shape)
        gt_pts = parametric_to_points_extended(
            gt_trans,
            gt_rotate,
            gt_scale,
            gt_shape,
            gt_tapering,
            gt_bending[..., 0::2],
            gt_bending[..., 1::2],
            gt_sq_etas,
            gt_sq_omegas
        )

        # Sample and compute points for Pred
        pred_sq_etas, pred_sq_omegas = self.sample(out_dict['scale'], out_dict['shape'])
        pred_pts = parametric_to_points_extended(
            out_dict['trans'],
            out_dict['rotate'],
            out_dict['scale'],
            out_dict['shape'],
            out_dict['tapering'],
            out_dict['bending_k'],
            out_dict['bending_a'],
            pred_sq_etas,
            pred_sq_omegas
        )

        # Hungarian matching
        with torch.no_grad():
            device = gt_scale.device
            C = torch.zeros((B, P, P), device=device)

            if self.c_geometric > 0:
                # For cost computation downsample points
                n_pts = gt_pts.shape[-2]
                gt_pts_ds = gt_pts
                pred_pts_ds = pred_pts
                if n_pts > 64:
                    idx = torch.linspace(0, n_pts - 1, steps=self.n_samples_cost, dtype=torch.int, device=gt_pts.device)
                    gt_pts_ds = gt_pts.index_select(-2, idx)
                    pred_pts_ds = pred_pts.index_select(-2, idx)

                pred_pts_ds_ext = pred_pts_ds.unsqueeze(2).expand(-1, -1, P, -1, -1) # [B, P_pred, P_gt, N_ds, 3]
                cost_geometric = self.c_geometric * self.geometric_error_cd(pred_pts_ds_ext, gt_pts_ds)
                C += cost_geometric

            if self.c_z_align > 0:
                z_pred = out_dict['rotate'][..., 2]  # (B, P_pred, 3)
                z_gt = gt_rotate[..., 2]            # (B, P_gt, 3)
                # pairwise dot product -> (B, P_pred, P_gt)
                dot = torch.einsum('bpi,bqi->bpq', z_pred, z_gt)
                cost_z = self.c_z_align * (1.0 - torch.abs(dot))
                C += cost_z

            if self.c_exist > 0:
                pred_exist_exp = out_dict['exist'].view(B, P, 1).expand(B, P, P)
                gt_exist_exp = gt_exist.view(B, 1, P).expand(B, P, P)
                cost_exist = self.c_exist * F.binary_cross_entropy(pred_exist_exp, gt_exist_exp, reduction='none')
                C += cost_exist

            C_np = C.cpu().numpy()

            indices = []
            for b in range(B):
                row_ind, col_ind = linear_sum_assignment(C_np[b])
                indices.append(col_ind)

            indices = torch.tensor(np.array(indices), device=gt_scale.device)
            batch_idx = torch.arange(B, device=gt_scale.device).unsqueeze(1).expand(B, P)
            gt_pts = gt_pts[batch_idx, indices]
            gt_scale = gt_scale[batch_idx, indices]
            gt_shape = gt_shape[batch_idx, indices]
            gt_trans = gt_trans[batch_idx, indices]
            gt_rotate = gt_rotate[batch_idx, indices]
            gt_exist = gt_exist[batch_idx, indices]
            gt_tapering = gt_tapering[batch_idx, indices]
            gt_bending = gt_bending[batch_idx, indices]
            gt_sq_etas = gt_sq_etas[batch_idx, indices]
            gt_sq_omegas = gt_sq_omegas[batch_idx, indices]

        loss_dict = {}
        mask = (gt_exist > 0.5).float()

        # Per-sample existence BCE: no reduction, then average over non-batch dims.
        exist_bce = F.binary_cross_entropy(out_dict['exist'], (gt_exist > 0.5).float(), reduction='none')
        exist_ps = exist_bce.mean(dim=tuple(range(1, exist_bce.dim())))  # (B,)
        loss_dict['param_exist'] = exist_ps.mean().item()

        # Per-sample geometric chamfer (averaged over primitives weighted by mask).
        geom_ps = self.geometric_error_cd(pred_pts, gt_pts, mask, per_sample=True)  # (B,)
        loss_dict['param_geometric'] = geom_ps.mean().item()

        loss_ps = self.w_exist * exist_ps + self.w_geometric * geom_ps

        if self.w_geometric_f > 0:
            z_t = torch.zeros_like(gt_tapering)
            z_bk = torch.zeros_like(gt_bending[..., 0::2])
            z_ba = torch.zeros_like(gt_bending[..., 1::2])
            gt_pts = parametric_to_points_extended(
                gt_trans,
                gt_rotate,
                gt_scale,
                gt_shape,
                z_t,
                z_bk,
                z_ba,
                gt_sq_etas,
                gt_sq_omegas
            )

            pred_pts_forced = parametric_to_points_extended(
                gt_trans,
                out_dict['rotate'],
                out_dict['scale'],
                out_dict['shape'],
                z_t,
                z_bk,
                z_ba,
                pred_sq_etas,
                pred_sq_omegas
            )
            geom_f_ps = self.geometric_error_cd(pred_pts_forced, gt_pts, mask, per_sample=True)  # (B,)
            loss_dict['param_geometric_forced'] = geom_f_ps.mean().item()
            loss_ps = loss_ps + self.w_geometric_f * geom_f_ps

        # IoU Loss (per-sample).
        if self.w_iou > 0:
            batch = subsample_iou_points(batch, self.n_samples_iou)
            points_iou = batch['points_iou'].cuda().float()
            gt_occ = batch['occupancies'].cuda().bool()
            exist_weights = out_dict['exist']  # (B, N, 1)
            all_sdfs_iou = sdf_batch(points_iou, out_dict)  # (B, N, M_iou)
            temperature_iou = 1e-3
            prob_prim = torch.sigmoid(-all_sdfs_iou / temperature_iou)
            p_occupied = exist_weights * prob_prim  # (B, N, M_iou)
            p_occupied = torch.clamp(p_occupied, min=0.0, max=0.9999)
            pred_occ = 1.0 - torch.exp(torch.sum(torch.log(1.0 - p_occupied), dim=1))  # (B, M_iou)
            intersection = (pred_occ * gt_occ).sum(dim=1)
            union = (pred_occ + gt_occ - pred_occ * gt_occ).sum(dim=1)
            iou = (intersection + 1e-6) / (torch.clamp(union, min=1.0) + 1e-6)  # (B,)
            L_iou_ps = -torch.log(iou)  # (B,)
            loss_dict['iou'] = iou.mean().item()
            loss_dict['iou_loss'] = L_iou_ps.mean().item()
            loss_ps = loss_ps + self.w_iou * L_iou_ps

        # Keep the trainer happy about unused assign_matrix parameters, per-sample.
        loss_ps = loss_ps + 0 * out_dict['assign_matrix'].flatten(1).mean(dim=1)

        if reduction == 'none':
            loss_dict['all'] = loss_ps.mean().item()
            return loss_ps, loss_dict
        loss = loss_ps.mean()
        loss_dict['all'] = loss.item()
        return loss, loss_dict

class IoULoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # BaseLoss parameters
        self.w_sps = getattr(cfg, 'w_sps', 0.0)
        self.w_ext = getattr(cfg, 'w_ext', 0.0)
        
        # IoULoss specific parameters
        self.truncation = getattr(cfg, 'truncation', 0.05)
        self.leaky_relu = getattr(cfg, 'leaky_relu', True)
        self.w_iou = getattr(cfg, 'w_iou', 1.0)
        self.w_sdf = getattr(cfg, 'w_sdf', 1.0)
        self.w_bbox = getattr(cfg, 'w_bbox', 1.0)
        self.w_overlap = getattr(cfg, 'w_overlap', 1.0)
    
    def compute_existence_loss(self, assign_matrix, exist):
        thred = 24
        loss = nn.BCELoss().cuda()
        gt = (assign_matrix.sum(1) > thred).to(torch.float32).detach()
        entropy = loss(exist.squeeze(-1), gt)
        return entropy

    def get_sparsity_loss(self, assign_matrix):
        num_points = assign_matrix.shape[1]
        norm_05 = (assign_matrix.sum(1)/num_points + 0.01).sqrt().mean(1).pow(2)
        norm_05 = torch.mean(norm_05)
        return norm_05

    def compute_common_losses(self, out_dict, loss_dict):
        loss = 0
        loss_dict['expected_prim_num'] = out_dict['exist'].squeeze(-1).sum(-1).mean().data.detach().item()

        if self.w_ext > 0:
            exist_loss = self.compute_existence_loss(out_dict['assign_matrix'], out_dict['exist'])
            loss += self.w_ext * exist_loss
            loss_dict['exist_loss'] = exist_loss.item()

        if self.w_sps > 0:
            sparsity_loss = self.get_sparsity_loss(out_dict['assign_matrix'])
            loss += self.w_sps * sparsity_loss
            loss_dict['sparsity_loss'] = sparsity_loss.item()
            
        return loss
    
    def poles(self, scale, rotate, trans):
        B, N, _ = scale.shape
        local = torch.zeros(B, N, 6, 3, device=scale.device)
        local[:,:,0,0] =  scale[:,:,0]  # +x
        local[:,:,1,0] = -scale[:,:,0]  # -x
        local[:,:,2,1] =  scale[:,:,1]  # +y
        local[:,:,3,1] = -scale[:,:,1]  # -y
        local[:,:,4,2] =  scale[:,:,2]  # +z
        local[:,:,5,2] = -scale[:,:,2]  # -z

        # rotate
        poles_world = torch.matmul(
            rotate.unsqueeze(2),     # (B,N,1,3,3)
            local.unsqueeze(-1) # (B,N,6,3,1)
        ).squeeze(-1)

        # translate
        poles_world = poles_world + trans.unsqueeze(2)
        return poles_world

    def forward(self, batch, out_dict):
        pc = batch['points'].cuda().float()
        points_iou, gt_occ = batch['points_iou'].cuda().float(), batch['occupancies'].cuda().bool()

        # pc: (B, M_surf, 3)
        loss = 0
        loss_dict = {}
        
        # 1. SDF on Surface Points
        out_dict['scale'] = torch.clamp(out_dict['scale'], min=0.01) # when scale is too low sdf calculations fail
        all_sdfs_surf = sdf_batch(pc, out_dict, use_floor=True) #(B, N, M_surf)
        exist_probs = out_dict['exist'].reshape(all_sdfs_surf.shape[0], all_sdfs_surf.shape[1]) # (B, N)
        exist_weights = exist_probs.unsqueeze(-1) # (B, N, 1)
        assign_probs = out_dict['assign_matrix'].transpose(1, 2) #(B, N, M_surf)
        
        # Soft truncation using tanh preserves unit gradients near the surface (SDF=0)
        sdfs_surf_trunc = self.truncation * torch.tanh(all_sdfs_surf / self.truncation)
        if self.leaky_relu:
            if isinstance(self.leaky_relu, float):
                relu_sdfs_trunc = torch.abs(torch.nn.LeakyReLU(negative_slope=self.leaky_relu)(sdfs_surf_trunc))
            else:
                relu_sdfs_trunc = torch.abs(torch.nn.LeakyReLU()(sdfs_surf_trunc)) 
        else:
            relu_sdfs_trunc = torch.abs(sdfs_surf_trunc) 
        weighted_relu_sdf = (assign_probs * relu_sdfs_trunc).sum(dim=1) #(B, M_surf)
        L_sdf = 16 * weighted_relu_sdf.mean()

        loss += self.w_sdf * L_sdf
        loss_dict['sdf'] = L_sdf.item()
        
        # 2. BBox Loss
        bbox_min = torch.min(pc, dim=1).values.unsqueeze(1).unsqueeze(2) # (B, 1, 1, 3)
        bbox_max = torch.max(pc, dim=1).values.unsqueeze(1).unsqueeze(2)
        margin = (bbox_max - bbox_min) * .025
        bbox_min -= margin
        bbox_max += margin
        
        poles = self.poles(out_dict['scale'], out_dict['rotate'], out_dict['trans']) # (B, N, 6, 3)
        violation = torch.relu(bbox_min - poles) + torch.relu(poles - bbox_max) # (B, N, 6, 3)
        dist = torch.linalg.norm(violation, dim=-1) # (B, N, 6)
        L_bbox = (dist * exist_weights).sum(dim=2).mean() # Mean over batch
        
        loss += self.w_bbox * L_bbox
        loss_dict['bbox'] = L_bbox.item()

        # 3. IoU Loss
        all_sdfs_iou = sdf_batch(points_iou, out_dict, use_floor=True) # (B, N, M_iou)
        
        temperature_iou = 1e-3
        prob_prim = torch.sigmoid(-all_sdfs_iou / temperature_iou)
        p_occupied = exist_weights * prob_prim # (B, N, M_iou)
        
        # Union probability: P(union) = 1 - prod(1 - p_i)
        # implementation: 1 - exp(sum(log(1 - p_i)))
        # clamp p_occupied to max 1-eps to avoid log(0)
        p_occupied = torch.clamp(p_occupied, min=0.0, max=0.9999)
        pred_occ = 1.0 - torch.exp(torch.sum(torch.log(1.0 - p_occupied), dim=1)) # (B, M_iou)
        intersection = (pred_occ * gt_occ).sum(dim=1)
        union = (pred_occ + gt_occ - pred_occ * gt_occ).sum(dim=1)
        iou = (intersection + 1e-6) / (torch.clamp(union, min=1.0) + 1e-6)
        L_iou = -torch.log(iou).mean()
        
        loss += self.w_iou * L_iou
        loss_dict['iou'] = iou.mean().item()
        loss_dict['iou_loss'] = L_iou.item()

        # 4. Overlap/Regularization Loss
        temperature_overlap = 1e-3
        indicator = torch.sigmoid(-(all_sdfs_iou + self.truncation) / temperature_overlap)
        weighted_indicator = (exist_weights > 0.5) * indicator # (B, N, M)
        overlap_count = torch.relu(torch.sum(weighted_indicator, dim=1) - 1) # (B, M)
        L_overlap = overlap_count.mean()
        
        loss += self.w_overlap * L_overlap
        loss_dict['overlap'] = L_overlap.item()

        loss += self.compute_common_losses(out_dict, loss_dict)
        loss_dict['all'] = loss.item()
        return loss, loss_dict

class LossMultiHypothesis(nn.Module):
    """Multi-hypothesis wrapper around LossGeometric.

    The model is expected to emit K hypotheses by replicating its batch
    dimension (so each tensor in out_dict has leading dim B*K) and an
    additional `score_logits` tensor of shape (B, K) scoring each hypothesis.
    This loss:

        1. Replicates the ground-truth batch K times along dim 0.
        2. Calls LossGeometric with reduction='none' to get a (B*K,) loss.
        3. Reshapes to (B, K) and applies winner-takes-all with eps smoothing.
        4. Trains the score head with cross-entropy against the per-sample
           argmin of the geometric loss.
        5. Adds an observed-consistency term that pulls every hypothesis
           toward the observed partial point cloud, so loser hypotheses
           cannot drift arbitrarily in the regions the sensor saw.

    Config keys read (all optional, with defaults):
        K: number of hypotheses (default 3)
        wta_epsilon: total weight on losers (default 0.05); the final value if annealed
        wta_epsilon_start: if set, epsilon is annealed linearly from this value to
            wta_epsilon over the first `wta_anneal_frac` of training (relaxed/annealed
            WTA). (K-1)/K = every hypothesis weighted equally. Needs set_progress().
        wta_anneal_frac: fraction of training over which to anneal (default 0.5)
        wta_mode: 'eps' (default) = winner gets 1-eps, losers share eps; 'softmin' =
            annealed MCL: weights softmax(-loss_k / T), T decayed geometrically from
            wta_temp_start to wta_temp_end over wta_anneal_frac, then held. Losers keep
            a gradient in proportion to how close they are, so a hypothesis that is
            nearly as good is pulled toward its own mode rather than starving.
        wta_temp_start / wta_temp_end: softmin temperatures (default 1.0 / 0.005)
        wta_select: what decides the winner (and the score-head target).
            'loss' (default) = the full per-hypothesis geometric loss;
            'unobserved' = 1 - IoU with the GT occupancy restricted to query points
            farther than wta_obs_radius from every input point. Hypotheses then
            compete only on the part the sensor did not see (e.g. the backrest),
            instead of on Hungarian/parameter noise over the whole shape.
            The full loss is still what is minimised; only the weights change.
        wta_obs_radius: 'observed' radius for wta_select='unobserved' (default 0.05)
        w_score: weight on the score-head CE term (default 1.0)
        score_soft_temp: 0 (default) = CE against the hard winner; > 0 = CE against soft targets
            softmax(-crit / score_soft_temp), crit being the winner criterion (full loss, or
            unobserved-region error). Near-ties then teach near-equal probabilities instead of
            a random hard label, so the probabilities can track how much better a hypothesis is.
        w_obs_consistency: weight on the observed-consistency term (default 1.0)

        wta_mode='mixture' (Neural-Process / mixture-likelihood view, superflex/utils/likelihood.py):
            the score head is the mixture prior pi_k = p(k | x) and is trained on the tempered
            mixture NLL -log sum_k pi_k exp(ell_k / mix_temp), where ell_k is hypothesis k's
            per-point mean log-likelihood of the GT occupancy under a soft occupancy
            (mix_tau, mix_floor), on the unobserved query points if wta_select='unobserved'.
            Its logit gradient is pi - r, r = responsibilities. The geometry weights are
            r mixed with uniform: w = (1 - a) r + a / K with a = eps * K / (K - 1), so the
            usual epsilon schedule still starts from equal weights. score_soft_temp is ignored.
        mix_tau / mix_floor: soft-occupancy temperature and label-noise floor (0.01 / 0.01)
        mix_temp: responsibility temperature on the per-point mean log-likelihood (0.01)
        mix_prior: include pi in the responsibilities (true = EM / exact mixture gradient)
    """

    def __init__(self, cfg):
        super().__init__()
        self.K = getattr(cfg, 'K', 3)
        self.epsilon = getattr(cfg, 'wta_epsilon', 0.05)
        eps_start = getattr(cfg, 'wta_epsilon_start', None)
        self.eps_start = None if eps_start is None else min(float(eps_start), (self.K - 1) / self.K)
        self.anneal_frac = getattr(cfg, 'wta_anneal_frac', 0.5)
        self.mode = getattr(cfg, 'wta_mode', 'eps') or 'eps'
        assert self.mode in ('eps', 'softmin', 'mixture'), f"unknown wta_mode {self.mode}"
        self.mix_tau = float(getattr(cfg, 'mix_tau', 0.01) or 0.01)
        self.mix_floor = float(getattr(cfg, 'mix_floor', 0.01) or 0.01)
        self.mix_temp = float(getattr(cfg, 'mix_temp', 0.01) or 0.01)
        mp = getattr(cfg, 'mix_prior', True)
        self.mix_prior = True if mp is None else bool(mp)
        self.temp_start = float(getattr(cfg, 'wta_temp_start', 1.0) or 1.0)
        self.temp_end = float(getattr(cfg, 'wta_temp_end', 0.005) or 0.005)
        self.progress = 1.0  # fraction of training done; set by the trainer
        self.w_score = getattr(cfg, 'w_score', 1.0)
        self.w_obs = getattr(cfg, 'w_obs_consistency', 1.0)
        self.score_soft_temp = float(getattr(cfg, 'score_soft_temp', 0.0) or 0.0)
        self.select = getattr(cfg, 'wta_select', 'loss') or 'loss'
        assert self.select in ('loss', 'unobserved'), f"unknown wta_select {self.select}"
        self.obs_radius = float(getattr(cfg, 'wta_obs_radius', 0.05) or 0.05)
        self.inner = LossGeometric(cfg)

    def set_progress(self, progress):
        self.progress = float(progress)

    def current_temperature(self):
        t = min(max(self.progress / max(self.anneal_frac, 1e-8), 0.0), 1.0)
        return self.temp_start * (self.temp_end / self.temp_start) ** t

    def current_epsilon(self):
        if self.eps_start is None:
            return self.epsilon
        t = min(max(self.progress / max(self.anneal_frac, 1e-8), 0.0), 1.0)
        return self.eps_start + (self.epsilon - self.eps_start) * t

    def _replicate_batch(self, batch):
        K = self.K
        rep = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                rep[k] = v.repeat_interleave(K, dim=0)
            else:
                rep[k] = v
        return rep

    def _observed_consistency(self, batch_rep, out_dict):
        """Mean distance from each observed input point to the nearest
        *existing* predicted primitive surface, per hypothesis. Shape (B*K,).

        The existence gate is hard-thresholded so that non-existing primitives
        do not contribute; gradient flows only through the surface distances
        of the primitives the model currently predicts to exist.
        """
        pc = batch_rep['points'].cuda().float()  # (B*K, M, 3)
        all_sdfs = sdf_batch(pc, out_dict, use_floor=True)  # (B*K, N_prims, M)
        exist = out_dict['exist'].squeeze(-1)  # (B*K, N_prims)
        exist_mask = (exist > 0.5).float()
        # Always keep the most-likely primitive so a hypothesis with nothing
        # above threshold still gets a real distance (not the masking constant).
        exist_mask.scatter_(1, exist.argmax(dim=1, keepdim=True), 1.0)
        exist_mask = exist_mask.unsqueeze(-1)  # (B*K, N_prims, 1)
        large = 1e3
        masked = torch.abs(all_sdfs) + (1.0 - exist_mask) * large
        min_dist, _ = masked.min(dim=1)  # (B*K, M)
        return min_dist.mean(dim=1)  # (B*K,)

    @torch.no_grad()
    def _unobserved_error(self, batch, out_dict, K):
        """(B, K): 1 - IoU of each hypothesis' hard occupancy with the GT occupancy,
        on the query points that are NOT within obs_radius of an input point."""
        q = batch['points_iou'].cuda().float()  # (B, M, 3)
        gt = batch['occupancies'].cuda().bool()
        x = batch['points'].cuda().float()
        B, M = gt.shape
        unobs = torch.cdist(q, x).min(dim=2).values >= self.obs_radius  # (B, M)
        sdfs = sdf_batch(q.repeat_interleave(K, dim=0), out_dict)  # (B*K, N, M)
        exist = out_dict['exist'].squeeze(-1) > 0.5  # (B*K, N)
        exist[torch.arange(exist.shape[0], device=exist.device), out_dict['exist'].squeeze(-1).argmax(1)] = True
        occ = ((sdfs <= 0) & exist[..., None]).any(dim=1).view(B, K, M)
        g = (gt & unobs)[:, None]
        o = occ & unobs[:, None]
        inter = (o & g).sum(-1).float()
        union = (o | g).sum(-1).float()
        # empty union (nothing predicted or true in the unobserved region) = perfect
        return torch.where(union > 0, 1 - inter / union.clamp_min(1), torch.zeros_like(union))

    @torch.no_grad()
    def _mean_loglik(self, batch, out_dict, K):
        """(B, K): per-point mean log-likelihood of the GT occupancy under each hypothesis'
        soft occupancy, on the unobserved query points if wta_select='unobserved', else on all."""
        from superflex.utils.likelihood import soft_occupancy_loglik
        q = batch['points_iou'].cuda().float()
        gt = batch['occupancies'].cuda().bool()
        B, M = gt.shape
        if self.select == 'unobserved':
            x = batch['points'].cuda().float()
            mask = torch.cdist(q, x).min(dim=2).values >= self.obs_radius
        else:
            mask = torch.ones_like(gt)
        sdfs = sdf_batch(q.repeat_interleave(K, dim=0), out_dict)  # (B*K, N, M)
        e = out_dict['exist'].squeeze(-1)
        exist = e > 0.5
        exist[torch.arange(exist.shape[0], device=exist.device), e.argmax(1)] = True
        s = torch.where(exist[..., None], sdfs, torch.full_like(sdfs, float('inf'))).min(dim=1).values
        ll = soft_occupancy_loglik(s.view(B, K, M), gt[:, None], self.mix_tau, self.mix_floor)
        m = mask[:, None].float()
        return (ll * m).sum(-1) / m.sum(-1).clamp_min(1)

    def forward(self, batch, out_dict):
        assert 'score_logits' in out_dict, "LossMultiHypothesis requires out_dict['score_logits']"
        score_logits = out_dict['score_logits']
        B, K = score_logits.shape
        assert K == self.K, f"score_logits K={K} does not match configured K={self.K}"

        # Subsample IoU points once, before replication, so all K hypotheses of a
        # sample are scored on the same points (and memory doesn't scale with K x 100k).
        batch = subsample_iou_points(batch, self.inner.n_samples_iou)
        batch_rep = self._replicate_batch(batch)

        # Per-sample geometric loss for each of the B*K hypotheses.
        per_sample, inner_dict = self.inner(batch_rep, out_dict, reduction='none')  # (B*K,)
        per = per_sample.view(B, K)  # (B, K)

        # Winner-takes-all selection with eps smoothing over losers.
        mix = None
        with torch.no_grad():
            crit = per.detach()
            if K > 1 and self.mode == 'mixture':
                from superflex.utils.likelihood import mixture_score_loss
                ell_bar = self._mean_loglik(batch, out_dict, K)
                with torch.enable_grad():
                    mix = mixture_score_loss(score_logits, ell_bar, self.mix_temp, self.mix_prior)
                crit = -ell_bar
            elif K > 1 and self.select == 'unobserved':
                # unobserved-region error decides; the full loss breaks exact ties
                crit = self._unobserved_error(batch, out_dict, K) + 1e-4 * crit / crit.abs().max().clamp_min(1e-8)
            win = crit.argmin(dim=1)  # (B,)
            if mix is not None:
                r = mix[1]
                win = r.argmax(dim=1)
                a = min(self.current_epsilon() * K / (K - 1), 1.0)
                w = (1 - a) * r + a / K
            elif K > 1 and self.mode == 'softmin':
                w = torch.softmax(-crit / self.current_temperature(), dim=1)
            elif K > 1:
                eps = self.current_epsilon()
                w = torch.full_like(per, eps / (K - 1))
                w.scatter_(1, win.unsqueeze(1), 1.0 - eps)
            else:
                w = torch.ones_like(per)

        main_loss = (w * per).sum(dim=1).mean()
        if mix is not None:
            score_loss = mix[0]
        elif self.score_soft_temp > 0 and K > 1:
            target = torch.softmax(-crit / self.score_soft_temp, dim=1)
            score_loss = -(target * F.log_softmax(score_logits, dim=1)).sum(1).mean()
        else:
            score_loss = F.cross_entropy(score_logits, win)
        obs_loss = self._observed_consistency(batch_rep, out_dict).mean()

        loss = main_loss + self.w_score * score_loss + self.w_obs * obs_loss

        loss_dict = dict(inner_dict)
        loss_dict['mh_main'] = main_loss.item()
        if self.mode == 'softmin':
            loss_dict['mh_temp'] = self.current_temperature()
            loss_dict['mh_w_max'] = w.max(dim=1).values.mean().item()  # 1/K = uniform, 1 = hard WTA
        else:
            loss_dict['mh_eps'] = self.current_epsilon()
        loss_dict['mh_score_ce'] = score_loss.item()
        if mix is not None:
            from superflex.utils.likelihood import normalised_entropy
            loss_dict['mh_mix_nll'] = mix[2].item()  # tempered, per object
            loss_dict['mh_resp_entropy'] = normalised_entropy(mix[1]).mean().item()  # 1 = data can't tell
            loss_dict['mh_resp_max'] = mix[1].max(dim=1).values.mean().item()
            loss_dict['mh_ll_spread'] = (crit.max(dim=1).values - crit.min(dim=1).values).mean().item()
        loss_dict['mh_obs_cons'] = obs_loss.item()
        if K > 1 and self.select == 'unobserved' and mix is None:
            loss_dict['mh_unobs_err_win'] = crit.min(dim=1).values.mean().item()
            loss_dict['mh_unobs_err_spread'] = (crit.max(dim=1).values - crit.min(dim=1).values).mean().item()
        with torch.no_grad():
            win_counts = torch.bincount(win, minlength=K).float() / max(win.numel(), 1)
            for k in range(K):
                loss_dict[f'mh_win_{k}'] = win_counts[k].item()
        loss_dict['all'] = loss.item()
        return loss, loss_dict


class Loss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        loss_type = getattr(cfg, 'type', 'original')
        print(f"Initializing Loss: {loss_type}")

        if loss_type == 'geom':
            self.impl = LossGeometric(cfg)
        elif loss_type == 'iou':
            self.impl = IoULoss(cfg)
        elif loss_type == 'mh_geom':
            self.impl = LossMultiHypothesis(cfg)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")

    def set_progress(self, progress):
        if hasattr(self.impl, 'set_progress'):
            self.impl.set_progress(progress)

    def forward(self, batch, out_dict):
        return self.impl(batch, out_dict)