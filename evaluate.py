#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证集定量评估：PSNR / SSIM（Low vs High、Enhanced vs High）及质量增量。
与 inference 一致：原尺寸 --size 0，可选 --color_lab、--sharpen、--no_denoise。
"""
import os
import sys
import argparse
import numpy as np
import cv2
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from model import EnhanceNet
from inference import enhance_to_array
from dataset import read_list


def parse_args():
    p = argparse.ArgumentParser(description='低照度增强验证集 PSNR/SSIM 评估')
    p.add_argument('--data', default='DATA', help='数据根目录，列表与图像相对此路径')
    p.add_argument('--list', default='val', help='列表名：val → val.txt，train → train.txt')
    p.add_argument('--ckpt', default='runs/exp_lol/best.pth', help='权重路径')
    p.add_argument('--size', type=int, default=0, help='0=原图尺寸')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--no_denoise', action='store_true')
    p.add_argument('--color_lab', action='store_true', help='与推理一致时建议开启')
    p.add_argument('--sharpen', type=float, default=0.5, help='与推理一致，0 表示不锐化')
    p.add_argument('--smooth_residual', type=float, default=0, help='残差平滑减轻网格伪影')
    p.add_argument('--use_upsample_decoder', action='store_true', help='权重为 Upsample 解码器时加此参数')
    return p.parse_args()


def main():
    args = parse_args()
    data_root = os.path.abspath(args.data)
    list_path = os.path.join(data_root, f'{args.list}.txt')
    if not os.path.isfile(list_path):
        print(f'列表不存在: {list_path}', file=sys.stderr)
        sys.exit(1)
    pairs = read_list(data_root, args.list.replace('.txt', ''), list_suffix='')
    if not pairs:
        print(f'列表为空: {list_path}', file=sys.stderr)
        sys.exit(1)

    device = torch.device(f'cuda:{args.gpu}' if args.gpu >= 0 and torch.cuda.is_available() else 'cpu')
    net = EnhanceNet(use_upsample_decoder=args.use_upsample_decoder)
    net.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
    net = net.to(device)
    print(f'Loaded {args.ckpt}, device={device}')
    print(f'Evaluating {len(pairs)} samples (list={args.list}, size={args.size}, color_lab={args.color_lab}, sharpen={args.sharpen})')

    psnr_low, psnr_enh, ssim_low, ssim_enh = [], [], [], []
    for i, (low_rel, ref_rel, _) in enumerate(pairs):
        low_path = os.path.join(data_root, low_rel)
        high_path = os.path.join(data_root, ref_rel)
        if not os.path.isfile(low_path) or not os.path.isfile(high_path):
            print(f'Skip missing: {low_rel}', file=sys.stderr)
            continue
        low_img = cv2.imread(low_path)
        high_img = cv2.imread(high_path)
        if low_img is None or high_img is None:
            print(f'Skip unreadable: {low_rel}', file=sys.stderr)
            continue
        low_rgb = low_img[..., ::-1].astype(np.float64) / 255.0
        ref_rgb = high_img[..., ::-1].astype(np.float64) / 255.0
        enh_bgr = enhance_to_array(net, low_rgb, ref_rgb, size=args.size, device=device,
                                  no_denoise=args.no_denoise, color_lab=args.color_lab, sharpen=args.sharpen,
                                  smooth_residual=args.smooth_residual)
        # 与 GT(high) 同尺寸，BGR uint8
        if enh_bgr.shape[:2] != high_img.shape[:2]:
            high_img = cv2.resize(high_img, (enh_bgr.shape[1], enh_bgr.shape[0]))
        # Low vs High（输入 vs GT）
        if low_img.shape[:2] != high_img.shape[:2]:
            low_img = cv2.resize(low_img, (high_img.shape[1], high_img.shape[0]))
        p_l = psnr(high_img, low_img, data_range=255)
        s_l = ssim(high_img, low_img, channel_axis=2, data_range=255)
        # Enhanced vs High
        p_e = psnr(high_img, enh_bgr, data_range=255)
        s_e = ssim(high_img, enh_bgr, channel_axis=2, data_range=255)
        psnr_low.append(p_l)
        psnr_enh.append(p_e)
        ssim_low.append(s_l)
        ssim_enh.append(s_e)
        if (i + 1) % 20 == 0:
            print(f'  {i+1}/{len(pairs)}')

    if not psnr_low:
        print('无有效样本', file=sys.stderr)
        sys.exit(1)
    psnr_low = np.array(psnr_low)
    psnr_enh = np.array(psnr_enh)
    ssim_low = np.array(ssim_low)
    ssim_enh = np.array(ssim_enh)
    n = len(psnr_low)
    print()
    print('============ 定量评估结果 ============')
    print(f'  样本数: {n}')
    print()
    print('  Low vs High (输入 vs GT):')
    print(f'    PSNR: {psnr_low.mean():.2f} ± {psnr_low.std():.2f} dB')
    print(f'    SSIM: {ssim_low.mean():.4f} ± {ssim_low.std():.4f}')
    print()
    print('  Enhanced vs High (增强 vs GT):')
    print(f'    PSNR: {psnr_enh.mean():.2f} ± {psnr_enh.std():.2f} dB')
    print(f'    SSIM: {ssim_enh.mean():.4f} ± {ssim_enh.std():.4f}')
    print()
    print('  质量增量 (Enhanced - Low):')
    print(f'    ΔPSNR: {psnr_enh.mean() - psnr_low.mean():+.2f} dB')
    print(f'    ΔSSIM: {ssim_enh.mean() - ssim_low.mean():+.4f}')
    print('====================================')


if __name__ == '__main__':
    main()
