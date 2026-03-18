"""
Zero-DCE loss functions (non-reference):
- Spatial consistency
- Exposure control (toward gray level E)
- Color constancy
- Illumination smoothness (TV)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def spatial_consistency_loss(enhanced, low):
    """Local spatial consistency: gradients of enhanced should correlate with low."""
    enhanced_mean = enhanced.mean(dim=1, keepdim=True)
    low_mean = low.mean(dim=1, keepdim=True)
    enhanced_diff_h = enhanced_mean[:, :, 1:, :] - enhanced_mean[:, :, :-1, :]
    enhanced_diff_w = enhanced_mean[:, :, :, 1:] - enhanced_mean[:, :, :, :-1]
    low_diff_h = low_mean[:, :, 1:, :] - low_mean[:, :, :-1, :]
    low_diff_w = low_mean[:, :, :, 1:] - low_mean[:, :, :, :-1]
    loss_h = F.l1_loss(enhanced_diff_h, low_diff_h)
    loss_w = F.l1_loss(enhanced_diff_w, low_diff_w)
    return loss_h + loss_w


def exposure_control_loss(enhanced, E=0.6, patch_size=16):
    """Drive mean intensity of patches toward E."""
    b, c, h, w = enhanced.shape
    kernel = torch.ones(1, 1, patch_size, patch_size).to(enhanced.device) / (patch_size ** 2)
    mean_pool = F.conv2d(enhanced.mean(dim=1, keepdim=True), kernel, padding=patch_size // 2)
    return F.mse_loss(mean_pool, torch.full_like(mean_pool, E))


def color_constancy_loss(enhanced):
    """Gray-world assumption: each channel mean should be similar."""
    mean_r = enhanced[:, 0, :, :].mean()
    mean_g = enhanced[:, 1, :, :].mean()
    mean_b = enhanced[:, 2, :, :].mean()
    return (mean_r - mean_g).pow(2) + (mean_g - mean_b).pow(2) + (mean_b - mean_r).pow(2)


def illumination_smoothness_loss(enhanced, low):
    """Total variation on the illumination curve parameters - use enhanced vs low difference."""
    diff_h = enhanced[:, :, 1:, :] - enhanced[:, :, :-1, :]
    diff_w = enhanced[:, :, :, 1:] - enhanced[:, :, :, :-1]
    return (diff_h.abs().mean() + diff_w.abs().mean())


class ZeroDCELoss(nn.Module):
    def __init__(self, w_spatial=8, w_exposure=1.75, w_color=1, w_tv=8, E=0.6):
        super().__init__()
        self.w_spatial = w_spatial
        self.w_exposure = w_exposure
        self.w_color = w_color
        self.w_tv = w_tv
        self.E = E

    def forward(self, enhanced, low):
        L_spatial = spatial_consistency_loss(enhanced, low)
        L_exposure = exposure_control_loss(enhanced, E=self.E)
        L_color = color_constancy_loss(enhanced)
        L_tv = illumination_smoothness_loss(enhanced, low)
        return (self.w_spatial * L_spatial + self.w_exposure * L_exposure +
                self.w_color * L_color + self.w_tv * L_tv)
