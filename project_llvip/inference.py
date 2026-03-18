#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dual-Encoder Low-Light Enhancement - 单张推理脚本
功能：加载训练好的 EnhanceNet，对单张低照度图进行增强
依赖：torch、cv2、numpy、argparse
用法：
python inference.py \
    --low ./night.jpg \
    --ref ./day.jpg \
    --out ./enhanced.jpg \
    --ckpt ./runs/exp/best.pth \
    --size 256
"""
import os
import cv2
import torch
import numpy as np
import argparse
from model import EnhanceNet  # 若使用详细注释版可改为 from model_detailed import EnhanceNet


def parse_args():
    """命令行参数解析"""
    parser = argparse.ArgumentParser(description='低照度图像增强推理')
    parser.add_argument('--low', required=True, help='低照度图像路径')
    parser.add_argument('--ref', required=True, help='参考图路径（同场景正常曝光）')
    parser.add_argument('--out', required=True, help='输出增强图像路径')
    parser.add_argument('--ckpt', default='runs/exp_llvip/best.pth', help='LLVIP 权重路径')
    parser.add_argument('--size', type=int, default=0,
                        help='0=原图尺寸无缩放（需用原尺寸训练的权重）；非0则缩放到 size×size 再放大回原图')
    parser.add_argument('--gpu', type=int, default=0, help='GPU 设备号（<0 则用 CPU）')
    parser.add_argument('--debug', action='store_true', help='打印输入/输出数值范围')
    parser.add_argument('--no_denoise', action='store_true', help='不做去噪（若去噪导致噪声加重或糊掉可加此参数）')
    parser.add_argument('--color_lab', action='store_true', help='在 LAB 空间用 ref 做颜色对齐，可减轻青/品偏色')
    parser.add_argument('--sharpen', type=float, default=0, metavar='A', help='轻度锐化强度，0 表示不锐化，建议 0.3~0.8')
    return parser.parse_args()


@torch.no_grad()
def enhance_to_array(model: EnhanceNet,
                    low_rgb: np.ndarray,
                    ref_rgb: np.ndarray,
                    size: int = 0,
                    device: torch.device = None,
                    no_denoise: bool = False,
                    color_lab: bool = False,
                    sharpen: float = 0) -> np.ndarray:
    """
    对已加载的 low/ref（RGB float [0,1]）做增强，返回 BGR uint8，便于评估与拼图复用。
    low_rgb, ref_rgb: (H,W,3) float
    返回: (H,W,3) BGR uint8
    """
    if device is None:
        device = next(model.parameters()).device
    model = model.to(device)
    model.eval()
    h, w = low_rgb.shape[:2]
    in_h, in_w = (h, w) if size <= 0 else (size, size)
    low = low_rgb.astype(np.float64).copy()
    ref = ref_rgb.astype(np.float64).copy()
    if (in_h, in_w) != (h, w):
        low = cv2.resize(low, (in_w, in_h))
        ref = cv2.resize(ref, (in_w, in_h))
    low_t = torch.from_numpy(low.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
    ref_t = torch.from_numpy(ref.astype(np.float32)).permute(2, 0, 1).unsqueeze(0).to(device)
    pred = model(low_t, ref_t).clamp(-1, 1)
    residual = (pred + 1) / 2
    enhanced = (low_t + residual).clamp(0, 1)
    pred = enhanced[0].cpu().numpy().transpose(1, 2, 0).astype(np.float64)
    ref_np = ref_t[0].cpu().numpy().transpose(1, 2, 0)
    range_ok = np.percentile(pred, 98) - np.percentile(pred, 2) >= 0.45
    if not range_ok:
        for c in range(3):
            p2, p98 = np.percentile(pred[..., c], [2, 98])
            if p98 > p2:
                pred[..., c] = np.clip((pred[..., c] - p2) / (p98 - p2), 0, 1)
    eps = 1e-6
    if color_lab:
        pred_bgr = (np.clip(pred, 0, 1) * 255).astype(np.uint8)[..., ::-1]
        ref_bgr = (np.clip(ref_np, 0, 1) * 255).astype(np.uint8)[..., ::-1]
        pred_lab = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
        ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
        for i in range(3):
            ml, sl = pred_lab[..., i].mean(), pred_lab[..., i].std() + eps
            rl, rs = ref_lab[..., i].mean(), ref_lab[..., i].std() + eps
            pred_lab[..., i] = (pred_lab[..., i] - ml) / sl * rs + rl
        pred_lab = np.clip(pred_lab, 0, 255).astype(np.uint8)
        pred = cv2.cvtColor(pred_lab, cv2.COLOR_LAB2BGR)[..., ::-1].astype(np.float32) / 255.0
    else:
        for c in range(3):
            me, se = pred[..., c].mean(), pred[..., c].std() + eps
            mr, sr = ref_np[..., c].mean(), ref_np[..., c].std() + eps
            pred[..., c] = (pred[..., c] - me) / se * sr + mr
        pred = np.clip(pred, 0, 1).astype(np.float32)
    if (pred.shape[0], pred.shape[1]) != (h, w):
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LANCZOS4)
    if sharpen > 0:
        pred_float = pred.astype(np.float64)
        blurred = cv2.GaussianBlur(pred_float, (0, 0), 1.0)
        pred = np.clip(pred_float + sharpen * (pred_float - blurred), 0, 1).astype(np.float32)
    pred_uint8 = (pred * 255).round().astype(np.uint8)
    pred_bgr = pred_uint8[..., ::-1].copy()
    if not no_denoise:
        try:
            pred_bgr = cv2.fastNlMeansDenoisingColored(pred_bgr, None, h=6, hForColorComponents=6, templateWindowSize=7, searchWindowSize=21)
        except Exception:
            pass
    return pred_bgr


@torch.no_grad()
def enhance_one(model: EnhanceNet,
                low_path: str,
                ref_path: str,
                out_path: str,
                size: int = 0,
                gpu: int = 0,
                debug: bool = False,
                no_denoise: bool = False,
                color_lab: bool = False,
                sharpen: float = 0) -> None:
    """
    size=0：原图尺寸进网络，输出与输入同分辨率，无分辨率损失。
    size>0：缩放到 size×size 再放大回原图（会有分辨率损失）。
    """
    device = torch.device(f'cuda:{gpu}' if gpu >= 0 and torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    # 1. 读取图像（BGR→RGB，归一化到 [0,1]）
    low_img = cv2.imread(low_path)
    ref_img = cv2.imread(ref_path)
    if low_img is None:
        raise FileNotFoundError(f'无法读取低照度图像，请检查路径: {os.path.abspath(low_path)}')
    if ref_img is None:
        raise FileNotFoundError(f'无法读取参考图，请检查路径: {os.path.abspath(ref_path)}')
    low_rgb = low_img[..., ::-1].astype(np.float64) / 255.0
    ref_rgb = ref_img[..., ::-1].astype(np.float64) / 255.0
    if debug:
        print(f'[debug] low  range: {low_rgb.min():.4f} ~ {low_rgb.max():.4f}, mean: {low_rgb.mean():.4f}')
        print(f'[debug] ref  range: {ref_rgb.min():.4f} ~ {ref_rgb.max():.4f}, mean: {ref_rgb.mean():.4f}')
    pred_bgr = enhance_to_array(model, low_rgb, ref_rgb, size=size, device=device,
                                no_denoise=no_denoise, color_lab=color_lab, sharpen=sharpen)
    cv2.imwrite(out_path, pred_bgr)
    print(f'Saved enhanced image: {out_path}')


def main():
    args = parse_args()

    # 1. 构建网络并加载权重
    net = EnhanceNet()
    net.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
    print(f'Loaded checkpoint: {args.ckpt}')

    enhance_one(net, args.low, args.ref, args.out,
                size=args.size, gpu=args.gpu, debug=args.debug, no_denoise=args.no_denoise,
                color_lab=args.color_lab, sharpen=args.sharpen)


if __name__ == '__main__':
    main()