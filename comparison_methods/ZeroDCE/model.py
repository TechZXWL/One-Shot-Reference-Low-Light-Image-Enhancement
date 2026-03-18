"""
Zero-DCE: Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement
CVPR 2020 - https://arxiv.org/abs/2001.06826
PyTorch implementation adapted from Li-Chongyi/Zero-DCE
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DCENet(nn.Module):
    """DCE-Net: estimates 8 curve parameters for iterative curve adjustment."""

    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        nf = 32
        self.e_conv1 = nn.Conv2d(3, nf, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(nf * 2, nf, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(nf * 2, 24, 3, 1, 1, bias=True)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = F.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.chunk(x_r, 8, dim=1)

        xx = x
        for r in [r1, r2, r3, r4, r5, r6, r7, r8]:
            xx = xx + r * (xx.pow(2) - xx)
        return xx
