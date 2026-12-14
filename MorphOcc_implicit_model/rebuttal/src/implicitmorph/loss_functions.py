import torch
from torch import nn
import torch.nn.functional as F
from torch import distributions as dist

from implicitmorph import diff_operators


class ImplicitLoss(nn.Module):
    def __init__(self, bce_loss=True, latent_kld_loss=False, latent_kld_prior_loss=False, latent_norm_loss=False, latent_norm_siren_loss=False, normals_loss=False, occ_boundary_loss=False, inter_loss=False, grad_loss=False, l1_loss=False):
        super(ImplicitLoss, self).__init__()

        self.bce_loss = bce_loss
        self.latent_kld_loss = latent_kld_loss
        self.latent_kld_prior_loss = latent_kld_prior_loss
        self.latent_norm_loss = latent_norm_loss
        self.latent_norm_siren_loss = latent_norm_siren_loss
        self.normals_loss = normals_loss
        self.occ_boundary_loss = occ_boundary_loss
        self.inter_loss = inter_loss
        self.grad_loss = grad_loss
        self.l1_loss = l1_loss

    # OCCUPANCY CONSTRAINTS
    def calc_occ_bce_constraint(self, pred_occupancy, gt_occupancy):
        return F.binary_cross_entropy_with_logits(pred_occupancy, gt_occupancy.float(), reduction='mean')

    def calc_occ_boundary_constraint(self, pred_occupancy, gt_occupancy):
        # Wherever boundary_values is not equal to zero, we interpret it as a boundary constraint.
        # points on surface should have an sdf value close to 0
        return torch.abs(torch.where(gt_occupancy != 1, pred_occupancy, torch.zeros_like(pred_occupancy))).mean()

    def calc_occ_inter_constraint(self, pred_occupancy, gt_occupancy):
        # regularizer: penalize points off the surface that have an sdf value close to 0
        return torch.where(gt_occupancy != 1, torch.zeros_like(pred_occupancy), torch.exp(-1e2 * torch.abs(pred_occupancy))).mean()

    def calc_occ_normal_constraint(self, gt, model_output):
        # gradient of sdf and normal vector should align for points on surface
        gt_occupancy = gt['occupancy']
        pred_occupancy = model_output['model_out'].to(torch.float32)
        gt_normals = gt['normals']
        coords = model_output['model_in']

        gradient = diff_operators.gradient(pred_occupancy, coords)
        return torch.where(gt_occupancy != 1, 1 - F.cosine_similarity(gradient, gt_normals, dim=-1)[..., None], torch.zeros_like(gradient[..., :1])).mean()

    def calc_grad_constraint(self, model_output):
        # all norms of gradients should be 1 (Eikonal boundary equation)
        coords = model_output['model_in']
        pred_occupancy = model_output['model_out'].to(torch.float32)

        gradient = diff_operators.gradient(pred_occupancy, coords)
        return torch.abs(gradient.norm(dim=-1) - 1).mean()

    def calc_l1_constraint(self, pred_occupancy, gt_occupancy):
        clamp_dist = 0.1
        gt_occupancy = torch.clamp(gt_occupancy, -clamp_dist, clamp_dist)
        pred_occupancy = torch.clamp(pred_occupancy, -clamp_dist, clamp_dist)
        return F.l1_loss(pred_occupancy, gt_occupancy.float(), reduction='mean')


    # LATENT CONSTRAINTS
    def calc_latent_kld_constraint(self, model_output):
        means, logvars = model_output['means'], model_output['logvars']
        return  torch.sum(-0.5 * (1 + logvars - means**2 - torch.exp(logvars)))

    def calc_latent_kld_prior_constraint(self, model_output):
        # divide by sigma_2 https://statproofbook.github.io/P/norm-kl.html
        from implicitmorph.modules import SIGMA, VAR
        # P distribution
        means, logvars = model_output['means'], model_output['logvars']
        # Q distribution
        mean = torch.randn(means.shape) * SIGMA
        means_org = nn.Parameter(mean).to(means.device)
        var = torch.full_like(mean, VAR)
        logvars_org = nn.Parameter(torch.log(var * SIGMA)).to(means.device)
        # KLD
        return  torch.sum(-0.5 * (- ((means_org - means)**2/torch.exp(logvars_org)) - torch.exp(logvars)/torch.exp(logvars_org) + logvars-logvars_org +1))

    def calc_latent_norm_constraint(self, model_output, epoch):
        means = model_output['means']
        return min(1, epoch / 100) * torch.sum(torch.linalg.norm(means, dim=1))

    def calc_latent_norm_siren_constraint(self, model_output):
        return torch.mean(model_output['means'] ** 2)


    def forward(self, model_output, gt, epoch, mode='train'):
        loss_constraints = {}

        gt_occupancy = gt['occupancy']
        pred_occupancy = model_output['model_out'].to(torch.float32)

        # OCCUPANCY CONSTRAINTS
        if self.bce_loss:
            loss_constraints['occ_bce_constraint'] = self.calc_occ_bce_constraint(pred_occupancy, gt_occupancy)
        if self.occ_boundary_loss:
            loss_constraints['occ_boundary_constraint'] = self.calc_occ_boundary_constraint(pred_occupancy, gt_occupancy) * 3e3  # 1e4     # 3e3
        if self.inter_loss:
            loss_constraints['occ_inter_constraint'] = self.calc_occ_inter_constraint(pred_occupancy, gt_occupancy) * 2e2  # 1e2   # 1e3    # inter = 3e3 for ReLU-PE
        if self.normals_loss:
            loss_constraints['occ_normal_constraint'] = self.calc_occ_normal_constraint(gt, model_output) * 1e2  # 1e2
        if self.grad_loss:
            loss_constraints['grad_constraint'] = self.calc_grad_constraint(model_output) * 5e1  # 1e1      # 5e1
        if self.l1_loss:
            loss_constraints['l1_constraint'] = self.calc_l1_constraint(pred_occupancy, gt_occupancy)

        # LATENT CONSTRAINTS
        if self.latent_kld_loss:
            loss_constraints['latent_kld_constraint'] = self.calc_latent_kld_constraint(model_output) * 1e-4
        if self.latent_kld_prior_loss:
            loss_constraints['latent_kld_prior_constraint'] = self.calc_latent_kld_prior_constraint(model_output) * 1e-4
        if self.latent_norm_loss:
            loss_constraints['latent_norm_constraint'] = (self.calc_latent_norm_constraint(model_output, epoch) * 1e-4).mean()
        if self.latent_norm_siren_loss:
            loss_constraints['latent_norm_siren_constraint'] = self.calc_latent_norm_siren_constraint(model_output)

        return loss_constraints


class OccupancyKLDLoss(ImplicitLoss):
    """ Loss with 2 constraints, occupancy and latent
    Returns
    -------
    dict
        containing the losses for both constraints
    """
    def __init__(self):
        super(OccupancyKLDLoss, self).__init__()
        self.bce_loss = True
        self.latent_kld_loss = True


class OccupancyLoss(ImplicitLoss):
    """ Loss with constraint on occupancy but no latent constraint
    Returns
    -------
    dict
        containing loss for occupancy constraint
    """
    def __init__(self):
        super(OccupancyLoss, self).__init__()
        self.bce_loss = True


class SirenLoss(ImplicitLoss):
    """ Loss of SIREN paper
    """
    def __init__(self):
        super(SirenLoss, self).__init__()
        self.bce_loss = False
        self.occ_boundary_loss = True
        self.inter_loss = True
        self.normals_loss = True
        self.grad_loss = True


class DeepSDFLoss(ImplicitLoss):
    """ Loss of DeepSDF paper
    """
    def __init__(self):
        super(DeepSDFLoss, self).__init__()
        self.l1_loss = True
        self.latent_norm_loss = True
        self.bce_loss = False


class OccupancyNetworkLoss(ImplicitLoss):
    """ Loss of Occupancy Network paper
    """
    def __init__(self, unconditional=False):
        super(OccupancyNetworkLoss, self).__init__()

        self.unconditional = unconditional

    def forward(self, model_output, gt, epoch, mode='train'):
        loss_constraints = {}
        device = model_output['model_out'].device
        shape_dim = model_output['shape_codes'].shape[1]

        if self.unconditional and mode == 'train':
            p0_z = dist.Normal(
                torch.zeros(shape_dim, device=device),
                torch.ones(shape_dim, device=device)
            )
            q_z = model_output['posterior']
            # KL-divergence
            kl = dist.kl_divergence(q_z, p0_z).sum(dim=-1)
            loss_constraints['latent_kld_constraint'] = kl.mean()

        gt_occupancy = gt['occupancy']
        logits = model_output['logits_posterior'] if self.unconditional and mode == 'train' else model_output['model_out']

        pred_occupancy = logits.unsqueeze(2).to(torch.float32) if not self.unconditional else logits.to(torch.float32)

        loss_constraints['occ_bce_constraint'] = self.calc_occ_bce_constraint(pred_occupancy, gt_occupancy)

        return loss_constraints
