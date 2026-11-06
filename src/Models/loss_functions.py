import torch
from torch import nn
from torch.nn import functional as F


class EDMLoss(nn.Module):
    def __init__(self, mode, mask_freq, polehole_mask, scale_factor, invalid_penalty = 0.001):
        super().__init__()

        self.mode = mode
        self.invalid_penalty = invalid_penalty
        self.register_buffer('mask_freq', mask_freq)
        self.register_buffer('polehole_mask', polehole_mask)
        self.register_buffer('scale_factor', scale_factor)

    def forward(self, D_out, y, valid_mask, lambda_, target):
        if self.mode == 'penalty':
            return self._penalty_loss(D_out, y, valid_mask, lambda_, target)

        elif self.mode == 'simple':
            return self._simple_loss(D_out, y, valid_mask, lambda_, target)

        elif self.mode == 'simple_noinvalid':
            return self._simple_loss_no_mask_penalty(D_out, y, valid_mask, lambda_, target)

        else:
            return self._mask_freq_loss(D_out, y, valid_mask, lambda_, target)

    def _simple_loss_no_mask_penalty(self, D_out, y, valid_mask, lambda_, target):
        # Also, valid mask here only refers to the polehole mask
        # What happens if we use the NN values in the loss,
        return (
            lambda_ * F.mse_loss(D_out, y, reduction = 'none') * self.polehole_mask
        ).sum(dim = (0, 2, 3)) / valid_mask.sum()

    def _simple_loss(self, D_out, y, valid_mask, lambda_, target):
        # I want to test the impact of not scaling the loss function by anything else than removing invalid pixels, thus keeping the contribution from all (even lower latitude pixels) constant. Although this breaks the scale invariance enforced by the projection, I suspect that reducing the loss contribution from lower latitude pixels might cause issues with the score during inference.>
        # Also, scale the valid mask so that it only downweights importance of missing pixels
        return (
            lambda_ * F.mse_loss(D_out, y, reduction = 'none') * torch.where(valid_mask == 0, 0.6, 1)
        ).sum(dim = (0, 2, 3)) / valid_mask.sum()

    def _penalty_loss(self, D_out, y, valid_mask, lambda_, target):
        per_channel_loss = (
            lambda_ * F.mse_loss(D_out, y, reduction = 'none') * valid_mask * self.scale_factor
        ).sum(dim = (0, 2, 3)) / valid_mask.sum()

        # Introduce a soft-penalty for predicted values in invalid regions, push predictions in invalid regions towards the more conservative mean of the prior distribution
        invalid_mask = target[:, -1:]
        masked_penalty = (D_out ** 2 * invalid_mask).sum(dim = (0, 2, 3)) / invalid_mask.sum()
        per_channel_loss = per_channel_loss + self.invalid_penalty * masked_penalty

        return per_channel_loss

    def _mask_freq_loss(self, D_out, y, valid_mask, lambda_, target):
        # currently, 0 is a hyperparam scaling the validity of missing regions, but not removing them fully
        # The polehole is explicilty masked out, since mask-freq is not exactly 1 in the polehole,
        #   however, I preferred how previous models which agnostically did no loss computations over the polehole behaved
        combined_weights = (
            torch.where(valid_mask == 1, 1.0, 0)
            * (1 - self.mask_freq)
            * (1 - self.polehole_mask)
            * self.scale_factor
        )
        # combined_weights = valid_mask * (1 - self.mask_freq) * self.scale_factor
        return (
            lambda_ * F.mse_loss(D_out, y, reduction = 'none') * combined_weights
        ).sum(dim = (0, 2, 3)) / combined_weights.sum(dim = (0, 2, 3))
