#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LOL 验证集 PSNR/SSIM 评估。默认 --data ../DATA --list val --ckpt runs/exp_lol/best.pth。"""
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='../DATA')
    p.add_argument('--list', default='val')
    p.add_argument('--ckpt', default='runs/exp_llvip/best.pth')
    p.add_argument('--size', type=int, default=0)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--no_denoise', action='store_true')
    p.add_argument('--color_lab', action='store_true')
    p.add_argument('--sharpen', type=float, default=0.5)
    args = p.parse_args()
    data_root = os.path.abspath(args.data)
    list_name = args.list.replace('.txt', '')
    list_path = os.path.join(data_root, f'{list_name}_llvip.txt')
    if not os.path.isfile(list_path):
        print(f'列表不存在: {list_path}', file=sys.stderr)
        sys.exit(1)
    pairs = read_list(data_root, list_name, '_llvip')
    if not pairs:
        sys.exit(1)
    device = torch.device(f'cuda:{args.gpu}' if args.gpu >= 0 and torch.cuda.is_available() else 'cpu')
    net = EnhanceNet()
    net.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
    net = net.to(device)
    psnr_low, psnr_enh, ssim_low, ssim_enh = [], [], [], []
    for i, (low_rel, ref_rel, _) in enumerate(pairs):
        low_path = os.path.join(data_root, low_rel)
        high_path = os.path.join(data_root, ref_rel)
        if not os.path.isfile(low_path) or not os.path.isfile(high_path):
            continue
        low_img = cv2.imread(low_path)
        high_img = cv2.imread(high_path)
        if low_img is None or high_img is None:
            continue
        low_rgb = low_img[..., ::-1].astype(np.float64) / 255.0
        ref_rgb = high_img[..., ::-1].astype(np.float64) / 255.0
        enh_bgr = enhance_to_array(net, low_rgb, ref_rgb, size=args.size, device=device,
                                  no_denoise=args.no_denoise, color_lab=args.color_lab, sharpen=args.sharpen)
        if enh_bgr.shape[:2] != high_img.shape[:2]:
            high_img = cv2.resize(high_img, (enh_bgr.shape[1], enh_bgr.shape[0]))
        if low_img.shape[:2] != high_img.shape[:2]:
            low_img = cv2.resize(low_img, (high_img.shape[1], high_img.shape[0]))
        psnr_low.append(psnr(high_img, low_img, data_range=255))
        ssim_low.append(ssim(high_img, low_img, channel_axis=2, data_range=255))
        psnr_enh.append(psnr(high_img, enh_bgr, data_range=255))
        ssim_enh.append(ssim(high_img, enh_bgr, channel_axis=2, data_range=255))
    if not psnr_low:
        sys.exit(1)
    psnr_low, psnr_enh = np.array(psnr_low), np.array(psnr_enh)
    ssim_low, ssim_enh = np.array(ssim_low), np.array(ssim_enh)
    print('============ 定量评估结果 (LOL) ============')
    print(f'  样本数: {len(psnr_low)}')
    print('  Low vs High:   PSNR {:.2f} ± {:.2f}  SSIM {:.4f} ± {:.4f}'.format(psnr_low.mean(), psnr_low.std(), ssim_low.mean(), ssim_low.std()))
    print('  Enhanced vs High: PSNR {:.2f} ± {:.2f}  SSIM {:.4f} ± {:.4f}'.format(psnr_enh.mean(), psnr_enh.std(), ssim_enh.mean(), ssim_enh.std()))
    print('  ΔPSNR: {:.2f}  ΔSSIM: {:.4f}'.format(psnr_enh.mean() - psnr_low.mean(), ssim_enh.mean() - ssim_low.mean()))
    print('============================================')


if __name__ == '__main__':
    main()
