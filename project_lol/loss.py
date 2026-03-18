#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Detailed & commented PyTorch implementation of
CombinedLoss = L1 + (1 - SSIM) + 0.1 * Perceptual(VGG19-relu3_3)
Author : Kimi-K2
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg19

# VGG 预训练权重期望 ImageNet 归一化，否则感知损失易导致色偏
VGG_MEAN = [0.485, 0.456, 0.406]
VGG_STD = [0.229, 0.224, 0.225]


# ------------------------------------------------------------------
# 组合损失：L1 + (1-SSIM) + 0.1*Perceptual(VGG) + 0.35*color
# 可选：L_content = MSE(VGG_early(enhanced), VGG_early(low)) 约束不改变输入图内容
# 可选：L_smooth = TV(residual) 减轻网格伪影
# ------------------------------------------------------------------
def _tv_loss(x: torch.Tensor) -> torch.Tensor:
    """Total Variation 损失，penalize 残差的高频分量以减轻网格伪影"""
    diff_h = x[:, :, 1:, :] - x[:, :, :-1, :]
    diff_w = x[:, :, :, 1:] - x[:, :, :, :-1]
    return (diff_h.abs().mean() + diff_w.abs().mean())


class CombinedLoss(nn.Module):
    def __init__(self, layer: str = 'relu3_3', content_weight: float = 0.35, smooth_weight: float = 0.0,
                 l1_weight: float = 1.0, ref_matching_weight: float = 0.0, lpips_weight: float = 0.0):
        super().__init__()
        self.content_weight = content_weight
        self.smooth_weight = smooth_weight
        self.l1_weight = l1_weight
        self.ref_matching_weight = ref_matching_weight
        self.lpips_weight = lpips_weight
        self._lpips_fn = None
        self.register_buffer('vgg_mean', torch.tensor(VGG_MEAN).view(1, 3, 1, 1))
        self.register_buffer('vgg_std', torch.tensor(VGG_STD).view(1, 3, 1, 1))
        try:
            vgg = vgg19(weights='IMAGENET1K_V1').features
        except TypeError:
            vgg = vgg19(pretrained=True).features
        self.feat = nn.Sequential()
        idx, target = 0, None
        for m in vgg:
            self.feat.add_module(str(idx), m)
            if isinstance(m, nn.ReLU) and idx == 16:
                target = idx
                break
            idx += 1
        for p in self.feat.parameters():
            p.requires_grad = False
        self.target_layer = str(target)
        # VGG 浅层 relu2_2（约前 8 层）用于内容保持：enhanced 与 low 在结构上接近
        self.feat_content = nn.Sequential()
        for i in range(min(8, len(vgg))):
            self.feat_content.add_module(str(i), vgg[i])
        for p in self.feat_content.parameters():
            p.requires_grad = False
        self.l1 = nn.L1Loss()
        self.ssim = SSIM(window=11)

    def _vgg_norm(self, x):
        return (x - self.vgg_mean) / (self.vgg_std + 1e-8)

    # pred / gt / low / ref : [B, 3, H, W] 值域 [0, 1]；low 用于内容保持；ref 用于颜色统计匹配
    def forward(self, pred, gt, low=None, ref=None):
        l1 = self.l1(pred, gt)
        ssim = 1 - self.ssim(pred, gt)
        f_pred = self.feat(self._vgg_norm(pred))
        f_gt = self.feat(self._vgg_norm(gt))
        perc = F.mse_loss(f_pred, f_gt)
        pred_mean = pred.view(pred.size(0), 3, -1).mean(dim=2)
        gt_mean = gt.view(gt.size(0), 3, -1).mean(dim=2)
        color = F.l1_loss(pred_mean, gt_mean)
        loss = self.l1_weight * l1 + ssim + 0.1 * perc + 0.35 * color
        if self.lpips_weight > 0:
            if self._lpips_fn is None:
                try:
                    import lpips
                    self._lpips_fn = lpips.LPIPS(net='alex').to(pred.device)
                except Exception:
                    self._lpips_fn = False
            if self._lpips_fn is not False:
                loss = loss + self.lpips_weight * self._lpips_fn(pred, gt).mean()
        # ref 颜色统计匹配：让 enhanced 的 per-channel mean/std 更接近 ref（强化 ref 利用）
        if ref is not None and self.ref_matching_weight > 0:
            pred_std = pred.view(pred.size(0), 3, -1).std(dim=2) + 1e-8
            ref_mean = ref.view(ref.size(0), 3, -1).mean(dim=2)
            ref_std = ref.view(ref.size(0), 3, -1).std(dim=2) + 1e-8
            loss = loss + self.ref_matching_weight * (
                F.l1_loss(pred_mean, ref_mean) + F.l1_loss(pred_std, ref_std)
            )
        if low is not None:
            # 内容保持：enhanced 与 low 在 VGG 浅层特征上接近，不改变输入图内容
            f_pred_c = self.feat_content(self._vgg_norm(pred))
            f_low_c = self.feat_content(self._vgg_norm(low))
            loss = loss + self.content_weight * F.mse_loss(f_pred_c, f_low_c)
        if self.smooth_weight > 0:
            residual = pred - low
            loss = loss + self.smooth_weight * _tv_loss(residual)
        return loss


# ------------------------------------------------------------------
# 简易可微 SSIM 模块（单尺度、11×11 高斯窗）
# 输入：img1 / img2  [B, C, H, W]  值域 [0, 1]
# 输出：SSIM 得分   标量 Tensor，越大越好（最大 1）
# ------------------------------------------------------------------
class SSIM(nn.Module):
    def __init__(self, window: int = 11):
        super().__init__()
        self.window = window
        # 预先计算高斯核，避免每次前向都生成
        self.register_buffer('window_1d', self.gaussian(window, 1.5))

    def gaussian(self, w, sigma):
        """返回一维高斯向量，长度 w"""
        gauss = torch.exp(-(torch.arange(w) - w // 2) ** 2 / (2. * sigma ** 2))
        return gauss / gauss.sum()

    def create_window(self, w, channels, device):
        """生成 [channels, 1, w, w] 可分离 2-D 高斯核"""
        _1D = self.gaussian(w, 1.5).to(device).unsqueeze(1)  # [w, 1]
        _2D = _1D.mm(_1D.t()).float().unsqueeze(0).unsqueeze(0)  # [1,1,w,w]
        window = _2D.expand(channels, 1, w, w).contiguous()
        return window

    def forward(self, img1, img2, val_range=1.):
        """
        参数
        ----
        img1/img2: [B, C, H, W]  Tensor，值域 [0, val_range]
        val_range: 归一化范围，默认 1（即 [0,1]）；若输入 [-1,1] 可设为 2
        返回
        ----
        SSIM 得分：标量 Tensor
        """
        B, C, H, W = img1.size()
        device = img1.device

        # 生成与输入同设备的 2-D 高斯窗
        window = self.create_window(self.window, C, device)  # [C,1,w,w]

        # 局部均值 μ1, μ2
        mu1 = F.conv2d(img1, window, padding=self.window // 2, groups=C)
        mu2 = F.conv2d(img2, window, padding=self.window // 2, groups=C)
        mu1_sq, mu2_sq = mu1.pow(2), mu2.pow(2)
        mu12 = mu1 * mu2

        # 局部方差 σ1², σ2² 及协方差 σ12
        sigma1_sq = F.conv2d(img1 * img1, window, padding=self.window // 2, groups=C) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=self.window // 2, groups=C) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=self.window // 2, groups=C) - mu12

        # SSIM 常数（C1, C2）与原文一致
        C1 = (0.01 * val_range) ** 2
        C2 = (0.03 * val_range) ** 2

        # 分子与分母
        numerator = (2 * mu12 + C1) * (2 * sigma12 + C2)
        denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

        # 逐像素 SSIM 图
        ssim_map = numerator / denominator
        # 返回 batch 平均
        return ssim_map.mean()


# ------------------------------------------------------------------
# 形状测试
# ------------------------------------------------------------------
if __name__ == '__main__':
    crit = CombinedLoss()
    pred = torch.rand(2, 3, 256, 256)
    gt = torch.rand(2, 3, 256, 256)
    loss = crit(pred, gt)
    print('CombinedLoss 标量输出:', loss.item())