#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Detailed & commented PyTorch implementation of
"Dual-Encoder–Single-Decoder Low-Light Enhancement Network"
(compatible with the original TensorFlow/Keras weights)
Author : Kimi-K2
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
# 工具模块：残差块（Residual Block）
# 输入 : Tensor [B, c, h, w]
# 输出 : 同尺寸 Tensor [B, c, h, w]
# ------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        # 主路径：2×(conv→BN→ReLU)
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False),  # keep size
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),                 # inplace 节省显存
            nn.Conv2d(c, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        # 残差连接：x + body(x) 后再激活

    def forward(self, x):
        # 形状不变： [B, c, h, w] → [B, c, h, w]
        return F.relu(x + self.body(x), inplace=True) # 残差连接


# ------------------------------------------------------------------
# 共享权重编码器
# 输入 : 图像 [B, 3, 256, 256]
# 输出 : 1-D 特征向量 [B, feat_dim]   (默认 256)
# 结构：head → 3 次下采样(down1~3) → 全局平均池化 → fc
# 每下采样 stride=2，分辨率减半；通道数 ×2
# ------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, in_c: int = 3, feat_dim: int = 256):
        super().__init__()
        c = 64
        # 初始 7×7 卷积，通道升到 64，空间不变
        self.head = nn.Sequential(
            nn.Conv2d(in_c, c, 7, 1, 3, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )

        # 下采样块 1： 256×256 → 128×128，通道 64→128
        self.down1 = nn.Sequential(
            nn.Conv2d(c, c * 2, 3, 2, 1, bias=False),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            ResBlock(c * 2),
        )

        # 下采样块 2： 128×128 → 64×64，通道 128→256
        self.down2 = nn.Sequential(
            nn.Conv2d(c * 2, c * 4, 3, 2, 1, bias=False),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
            ResBlock(c * 4),
        )

        # 下采样块 3： 64×64 → 32×32，通道 256→512
        self.down3 = nn.Sequential(
            nn.Conv2d(c * 4, c * 8, 3, 2, 1, bias=False),
            nn.BatchNorm2d(c * 8),
            nn.ReLU(inplace=True),
            ResBlock(c * 8),
        )

        # 全局平均池化：32×32 被压成 1×1
        self.pool = nn.AdaptiveAvgPool2d(1)

        # 1×1 卷积等价的线性层：512 → feat_dim
        self.fc = nn.Linear(c * 8, feat_dim)

    # --------- 前向：形状变化一览 ---------
    # x : [B, 3, 256, 256]
    # → head: [B, 64, 256, 256]
    # → down1: [B, 128, 128, 128]
    # → down2: [B, 256, 64, 64]
    # → down3: [B, 512, 32, 32]
    # → pool: [B, 512, 1, 1]
    # → flatten: [B, 512]
    # → fc: [B, feat_dim]
    def forward(self, x):
        x = self.head(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        x = self.pool(x).flatten(1)  # B, 512
        return self.fc(x)            # B, feat_dim


# ------------------------------------------------------------------
# 通道注意力融合模块
# 输入 : 两个 1-D 特征 z1, z2  均为 [B, feat_dim]
# 输出 : 融合后的特征 [B, feat_dim]
# 步骤：拼接 → MLP(降维/升维) → sigmoid 权重 → 加权 → 降维回 feat_dim
# ------------------------------------------------------------------
class Fusion(nn.Module):
    def __init__(self, feat_dim: int):
        super().__init__()
        mid_c = feat_dim // 16  # 压缩率 1/16
        # 2×feat_dim → mid_c → 2×feat_dim，输出 0~1 权重
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim * 2, mid_c),
            nn.ReLU(inplace=True),
            nn.Linear(mid_c, feat_dim * 2),
            nn.Sigmoid(),  # 每个通道 0~1
        )

    def forward(self, z1, z2):
        # z1, z2: [B, feat_dim]
        z = torch.cat([z1, z2], dim=1)      # [B, 2*feat_dim]
        w = self.mlp(z)                     # [B, 2*feat_dim] 权重
        z = z * w                           # 逐元素加权
        # 简易降维：把 2×feat_dim 按“两两相加”压回 feat_dim
        z = z.view(z.size(0), 2, -1).sum(dim=1)  # [B, feat_dim]
        return F.relu(z, inplace=True)


# ------------------------------------------------------------------
# 解码器（Upsample+Conv 版）：避免 ConvTranspose2d 带来的网格伪影
# 结构上与 Decoder 相同，但用 interpolate + Conv 替代 transposed conv
# ------------------------------------------------------------------
def _upsample_conv_block(c_in, c_out, use_bn=True, act=True):
    """Upsample(2x) + Conv 3x3，替代 ConvTranspose2d"""
    layers = [
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False),
    ]
    if use_bn:
        layers.append(nn.BatchNorm2d(c_out))
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class DecoderUpsample(nn.Module):
    """Upsample+Conv 解码器，减轻网格伪影；需重新训练"""
    def __init__(self, feat_dim: int = 256, out_c: int = 3):
        super().__init__()
        c = 512
        self.fc = nn.Linear(feat_dim, 4 * 4 * c)
        self.body = nn.Sequential(
            _upsample_conv_block(c + 3, 256),
            _upsample_conv_block(256, 128),
            _upsample_conv_block(128, 64),
            _upsample_conv_block(64, 64),
            _upsample_conv_block(64, 32),
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(32, out_c, 3, 1, 1),
                nn.Tanh(),
            ),
        )
        nn.init.orthogonal_(self.body[-1][1].weight, gain=1.0)

    def forward(self, z, low):
        x = self.fc(z).view(z.size(0), -1, 4, 4)
        low_4 = F.adaptive_avg_pool2d(low, 4)
        x = torch.cat([x, low_4], dim=1)
        out = self.body(x)
        if out.shape[2:] != low.shape[2:]:
            out = F.interpolate(out, size=low.shape[2:], mode='bilinear', align_corners=False)
        return out


# ------------------------------------------------------------------
# 解码器：融合向量 + 低照度图空间信息 → 256×256 增强图
# 输入 : z [B, feat_dim], low [B, 3, H, W]（注入空间结构，避免输出塌缩）
# 输出 : 增强图像 [B, 3, 256, 256]
# ------------------------------------------------------------------
class Decoder(nn.Module):
    def __init__(self, feat_dim: int = 256, out_c: int = 3):
        super().__init__()
        c = 512
        self.fc = nn.Linear(feat_dim, 4 * 4 * c)  # B, 4*4*512
        # 4×4 时拼接 low 下采样(3 ch)，首层输入 512+3=515
        self.body = nn.Sequential(
            nn.ConvTranspose2d(c + 3, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),

            # 2: 8×8 → 16×16
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),

            # 3: 16×16 → 32×32
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),

            # 4: 32×32 → 64×64
            nn.ConvTranspose2d(64, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),

            # 5: 64×64 → 128×128
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),

            # 6: 128×128 → 256×256
            nn.ConvTranspose2d(32, out_c, 4, 2, 1),  # 输出通道=3
            nn.Tanh(),  # 输出值域 (-1, 1) 与归一化真值匹配
        )
        # 最后一层稍大初始化，避免输出塌缩到 0 附近
        nn.init.orthogonal_(self.body[-2].weight, gain=1.0)

    # z: [B, feat_dim], low: [B, 3, H, W]（任意空间尺寸）
    # 输出与 low 同尺寸 [B, 3, H, W]，先得到 256×256 再双线性插值到 (H,W)
    def forward(self, z, low):
        x = self.fc(z).view(z.size(0), -1, 4, 4)
        low_4 = F.adaptive_avg_pool2d(low, 4)
        x = torch.cat([x, low_4], dim=1)
        out = self.body(x)                           # B, 3, 256, 256
        if out.shape[2:] != low.shape[2:]:
            out = F.interpolate(out, size=low.shape[2:], mode='bilinear', align_corners=False)
        return out


# ------------------------------------------------------------------
# 完整网络：低质量图 + 参考图 → 增强图
# 双编码器分工：encoder_content 提取内容，encoder_style 提取光照/色彩/对比度，参数不共享
# ------------------------------------------------------------------
class EnhanceNet(nn.Module):
    def __init__(self, feat_dim: int = 256, use_upsample_decoder: bool = False):
        super().__init__()
        self.encoder_content = Encoder(feat_dim=feat_dim)  # low → 内容特征
        self.encoder_style = Encoder(feat_dim=feat_dim)    # ref → 光照/色彩/对比度
        self.fusion = Fusion(feat_dim)
        self.decoder = DecoderUpsample(feat_dim) if use_upsample_decoder else Decoder(feat_dim)

    # low: [B, 3, H, W]  待增强低质量图（内容来源）
    # ref: [B, 3, H, W]  同场景参考图（光照/色彩来源）
    # return: [B, 3, H, W]  增强结果，值域 (-1, 1)
    def forward(self, low, ref):
        z_content = self.encoder_content(low)
        z_style = self.encoder_style(ref)
        z_fuse = self.fusion(z_content, z_style)
        return self.decoder(z_fuse, low)

    def load_state_dict(self, state_dict, strict=True):
        # 兼容旧 checkpoint：若只有 encoder.xxx，则复制到 encoder_content 与 encoder_style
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
# 测试形状
# ------------------------------------------------------------------
if __name__ == '__main__':
    net = EnhanceNet(feat_dim=256)
    low = ref = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out = net(low, ref)
    print('low/ref:', low.shape)      # 2,3,256,256
    print('output: ', out.shape)      # 2,3,256,256
    print('params: ', sum(p.numel() for p in net.parameters()))