#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单阶段方案 A/B 模型：Ref 显式色彩、网络内 Reinhard。
方案 A: EnhanceNetRefColor — ref 的 RGB mean/std 拼入 style，强化色彩参考
方案 B: EnhanceNetReinhard — 解码器输出后接可微 Reinhard(RGB)，一步到位
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import Encoder, Fusion, Decoder, DecoderUpsample


# ------------------------------------------------------------------
# Ref 色彩统计：RGB 每通道 mean/std，共 6 维，可微
# ref: [B, 3, H, W]
# ------------------------------------------------------------------
def ref_color_stats(ref: torch.Tensor) -> torch.Tensor:
    """返回 [B, 6]: (mean_r, mean_g, mean_b, std_r, std_g, std_b)"""
    b, c, h, w = ref.shape
    ref_flat = ref.view(b, c, -1)
    mu = ref_flat.mean(dim=2)   # [B, 3]
    std = ref_flat.std(dim=2) + 1e-6  # [B, 3]
    return torch.cat([mu, std], dim=1)  # [B, 6]


# ------------------------------------------------------------------
# 可微 Reinhard（RGB 空间，per-channel mean/std 匹配）
# source, ref: [B, 3, H, W] 值域 [0, 1]
# out = (source - mu_s) * (std_r / std_s) + mu_r
# ------------------------------------------------------------------
def reinhard_rgb_torch(source: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    b, c, h, w = source.shape
    src_flat = source.view(b, c, -1)
    ref_flat = ref.view(b, c, -1)
    mu_s = src_flat.mean(dim=2, keepdim=True)
    std_s = src_flat.std(dim=2, keepdim=True) + eps
    mu_r = ref_flat.mean(dim=2, keepdim=True)
    std_r = ref_flat.std(dim=2, keepdim=True) + eps
    out_flat = (src_flat - mu_s) * (std_r / std_s) + mu_r
    return out_flat.view(b, c, h, w).clamp(0, 1)


# ------------------------------------------------------------------
# 可微 LAB 空间 Reinhard（与 comparison_methods 中 reinhard_color_transfer 一致）
# 使用标准 sRGB -> XYZ -> LAB，在 LAB 上做 mean/std 匹配后 LAB -> RGB
# ------------------------------------------------------------------
def _rgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    """sRGB [0,1] -> linear RGB."""
    mask = rgb <= 0.04045
    return torch.where(mask, rgb / 12.92, torch.pow((rgb + 0.055) / 1.055, 2.4))


def _linear_to_rgb(linear: torch.Tensor) -> torch.Tensor:
    """linear RGB -> sRGB [0,1]."""
    mask = linear <= 0.0031308
    return torch.where(mask, linear * 12.92, 1.055 * torch.pow(linear, 1.0 / 2.4) - 0.055)


def _rgb_to_xyz(rgb: torch.Tensor) -> torch.Tensor:
    """RGB [0,1] (NCHW) -> XYZ, D65."""
    # sRGB to linear then matrix
    lin = _rgb_to_linear(rgb)
    # sRGB D65 matrix
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    return torch.cat([x, y, z], dim=1)


def _xyz_to_lab(xyz: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """XYZ -> CIE LAB. L in [0,100], a,b about [-128,127]. Ref white D65."""
    x, y, z = xyz[:, 0:1], xyz[:, 1:2], xyz[:, 2:3]
    # D65
    xn, yn, zn = 0.95047, 1.0, 1.08883
    x, y, z = x / xn, y / yn, z / zn
    delta = 6.0 / 29.0
    def f(t):
        return torch.where(t > delta ** 3, torch.pow(t, 1.0 / 3.0), t / (3 * delta * delta) + 4.0 / 29.0)
    fx, fy, fz = f(x), f(y), f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return torch.cat([L, a, b], dim=1)


def _lab_to_xyz(lab: torch.Tensor) -> torch.Tensor:
    """CIE LAB -> XYZ."""
    L, a, b = lab[:, 0:1], lab[:, 1:2], lab[:, 2:3]
    y = (L + 16.0) / 116.0
    x = a / 500.0 + y
    z = y - b / 200.0
    delta = 6.0 / 29.0
    def inv_f(t):
        return torch.where(t > delta, torch.pow(t, 3.0), 3 * delta * delta * (t - 4.0 / 29.0))
    xn, yn, zn = 0.95047, 1.0, 1.08883
    x = xn * inv_f(x)
    y = yn * inv_f(y)
    z = zn * inv_f(z)
    return torch.cat([x, y, z], dim=1)


def _xyz_to_rgb(xyz: torch.Tensor) -> torch.Tensor:
    """XYZ -> linear RGB -> sRGB [0,1]."""
    x, y, z = xyz[:, 0:1], xyz[:, 1:2], xyz[:, 2:3]
    r = x *  3.2404542 + y * -1.5371385 + z * -0.4985314
    g = x * -0.9692660 + y *  1.8760108 + z *  0.0415560
    b = x *  0.0556434 + y * -0.2040259 + z *  1.0572252
    rgb_lin = torch.cat([r, g, b], dim=1).clamp(min=0)
    return _linear_to_rgb(rgb_lin)


def rgb_to_lab_torch(rgb: torch.Tensor) -> torch.Tensor:
    """RGB [0,1] (B,3,H,W) -> LAB (B,3,H,W), L in [0,100], a,b in [-128,127] 量级."""
    xyz = _rgb_to_xyz(rgb)
    return _xyz_to_lab(xyz)


def lab_to_rgb_torch(lab: torch.Tensor) -> torch.Tensor:
    """LAB (B,3,H,W) -> RGB [0,1] (B,3,H,W)."""
    xyz = _lab_to_xyz(lab)
    return _xyz_to_rgb(xyz).clamp(0, 1)


def reinhard_lab_torch(source: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """可微 LAB Reinhard，与 comparison_methods.Classical.color_transfer.reinhard_color_transfer 流程一致。"""
    src_lab = rgb_to_lab_torch(source)
    ref_lab = rgb_to_lab_torch(ref)
    b, c, h, w = src_lab.shape
    src_flat = src_lab.view(b, c, -1)
    ref_flat = ref_lab.view(b, c, -1)
    mu_s = src_flat.mean(dim=2, keepdim=True)
    std_s = src_flat.std(dim=2, keepdim=True) + eps
    mu_r = ref_flat.mean(dim=2, keepdim=True)
    std_r = ref_flat.std(dim=2, keepdim=True) + eps
    out_flat = (src_flat - mu_s) * (std_r / std_s) + mu_r
    out_lab = out_flat.view(b, c, h, w)
    return lab_to_rgb_torch(out_lab)


# ------------------------------------------------------------------
# 方案 A：Ref 显式色彩 + Fusion
# z_style 与 c_ref [B,6] 拼接后投影回 feat_dim，再与 z_content 融合
# ------------------------------------------------------------------
class FusionWithRefColor(nn.Module):
    """接收 (z_content, z_style, c_ref)，将 z_style 与 c_ref 融合后与 z_content 做通道注意力"""
    def __init__(self, feat_dim: int, ref_color_dim: int = 6):
        super().__init__()
        self.feat_dim = feat_dim
        self.ref_proj = nn.Linear(feat_dim + ref_color_dim, feat_dim)  # z_style||c_ref -> feat_dim
        mid_c = feat_dim // 16
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim * 2, mid_c),
            nn.ReLU(inplace=True),
            nn.Linear(mid_c, feat_dim * 2),
            nn.Sigmoid(),
        )

    def forward(self, z_content, z_style, c_ref):
        # z_content, z_style: [B, feat_dim], c_ref: [B, 6]
        z_style_aug = torch.cat([z_style, c_ref], dim=1)  # [B, feat_dim+6]
        z_style_aug = self.ref_proj(z_style_aug)          # [B, feat_dim]
        z = torch.cat([z_content, z_style_aug], dim=1)   # [B, 2*feat_dim]
        w = self.mlp(z)
        z = z * w
        z = z.view(z.size(0), 2, -1).sum(dim=1)
        return F.relu(z, inplace=True)


class EnhanceNetRefColor(nn.Module):
    """方案 A：Ref 显式色彩统计拼入 style 分支，单阶段学习色彩参考"""
    def __init__(self, feat_dim: int = 256, use_upsample_decoder: bool = False):
        super().__init__()
        self.encoder_content = Encoder(feat_dim=feat_dim)
        self.encoder_style = Encoder(feat_dim=feat_dim)
        self.fusion = FusionWithRefColor(feat_dim, ref_color_dim=6)
        self.decoder = DecoderUpsample(feat_dim) if use_upsample_decoder else Decoder(feat_dim)

    def forward(self, low, ref):
        z_content = self.encoder_content(low)
        z_style = self.encoder_style(ref)
        c_ref = ref_color_stats(ref)
        z_fuse = self.fusion(z_content, z_style, c_ref)
        return self.decoder(z_fuse, low)

    def load_state_dict(self, state_dict, strict=True):
        # 兼容原 EnhanceNet：无 ref_proj 的 ckpt 用 strict=False，ref_proj 保留随机初始化
        super().load_state_dict(state_dict, strict=False)


# ------------------------------------------------------------------
# 方案 B：网络内可微 Reinhard
# Ours 输出 enhanced = low + residual，再 Reinhard(enhanced, ref)，一步到位
# use_lab=True 时用 LAB 空间 Reinhard，与评估端 Ours+Reinhard 一致，需重训
# ------------------------------------------------------------------
class EnhanceNetReinhard(nn.Module):
    """方案 B：解码器输出后接可微 Reinhard；use_lab=True 为 LAB 空间（与 Ours+Reinhard 一致）"""
    def __init__(self, feat_dim: int = 256, use_upsample_decoder: bool = False, use_lab: bool = False):
        super().__init__()
        self.use_lab = use_lab
        self.encoder_content = Encoder(feat_dim=feat_dim)
        self.encoder_style = Encoder(feat_dim=feat_dim)
        self.fusion = Fusion(feat_dim)
        self.decoder = DecoderUpsample(feat_dim) if use_upsample_decoder else Decoder(feat_dim)

    def forward(self, low, ref, apply_reinhard: bool = True):
        z_content = self.encoder_content(low)
        z_style = self.encoder_style(ref)
        z_fuse = self.fusion(z_content, z_style)
        pred = self.decoder(z_fuse, low)  # (-1, 1)
        residual = (pred + 1) / 2
        enhanced = (low + residual).clamp(0, 1)
        if apply_reinhard:
            enhanced = reinhard_lab_torch(enhanced, ref) if self.use_lab else reinhard_rgb_torch(enhanced, ref)
        return enhanced  # 直接 [0,1]

    def load_state_dict(self, state_dict, strict=True):
        # 与 EnhanceNet 完全兼容
        keys = list(state_dict.keys())
        if any(k.startswith('encoder.') for k in keys) and not any(k.startswith('encoder_content.') for k in keys):
            new_sd = {}
            for k, v in state_dict.items():
                if k.startswith('encoder.'):
                    suffix = k[len('encoder.'):]
                    new_sd['encoder_content.' + suffix] = v.clone()
                    new_sd['encoder_style.' + suffix] = v.clone()
                else:
                    new_sd[k] = v
            state_dict = new_sd
        super().load_state_dict(state_dict, strict=strict)


# ------------------------------------------------------------------
# 方案 B 训练时：loss 需要针对 [0,1] 的 enhanced，且无 residual 单独约束
# 可与现有 CombinedLoss(enhanced, gt, low) 一致，此时 residual 在内部，loss 对 enhanced 算
# ------------------------------------------------------------------
if __name__ == '__main__':
    B = 2
    low = ref = torch.rand(B, 3, 256, 256)
    # A
    net_a = EnhanceNetRefColor()
    out_a = net_a(low, ref)
    print('EnhanceNetRefColor out:', out_a.shape)
    # B
    net_b = EnhanceNetReinhard()
    out_b = net_b(low, ref)
    print('EnhanceNetReinhard out:', out_b.shape, out_b.min().item(), out_b.max().item())
