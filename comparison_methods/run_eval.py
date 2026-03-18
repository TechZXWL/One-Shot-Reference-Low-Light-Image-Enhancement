#!/usr/bin/env python3
"""
评估对比方法在 LOL val 集上的 PSNR/SSIM，并与本方法 (Ours) 汇总。
用法:
  python comparison_methods/run_eval.py --data DATA --val_list DATA/val.txt
"""
import os
import sys
import argparse
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# Project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from comparison_methods.dataset import load_list


def eval_zerodce(ckpt, data_list, data_root, device):
    from comparison_methods.ZeroDCE.model import DCENet
    from PIL import Image
    model = DCENet()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model = model.to(device)
    model.eval()

    pairs = load_list(data_list, data_root)
    items = []
    for low_path, high_path in pairs:
        if not os.path.isfile(low_path):
            continue
        low = np.array(Image.open(low_path).convert("RGB"), dtype=np.float64) / 255.0
        high = np.array(Image.open(high_path).convert("RGB"), dtype=np.float64) / 255.0
        items.append((low, high))

    psnr_list, ssim_list = [], []
    with torch.no_grad():
        for low, high in items:
            x = torch.from_numpy(low).permute(2, 0, 1).unsqueeze(0).float().to(device)
            out = model(x)
            enh = out[0].cpu().numpy().transpose(1, 2, 0)
            enh = np.clip(enh, 0, 1)
            if enh.shape != high.shape:
                from skimage.transform import resize
                enh = resize(enh, high.shape[:2], order=1, anti_aliasing=True)
            high_u8 = (high * 255).astype(np.uint8)
            enh_u8 = (enh * 255).astype(np.uint8)
            p = psnr(high_u8, enh_u8, data_range=255)
            s = ssim(high_u8, enh_u8, channel_axis=2, data_range=255)
            psnr_list.append(p)
            ssim_list.append(s)
    return np.mean(psnr_list), np.mean(ssim_list)


def _items_from_pairs(pairs, data_root):
    from PIL import Image
    items = []
    for low_path, high_path in pairs:
        if not os.path.isfile(low_path):
            lp = os.path.join(data_root, low_path) if data_root else low_path
            hp = os.path.join(data_root, high_path) if data_root else high_path
        else:
            lp, hp = low_path, high_path
        if not os.path.isfile(lp):
            continue
        low = np.array(Image.open(lp).convert("RGB"), dtype=np.float64) / 255.0
        high = np.array(Image.open(hp).convert("RGB"), dtype=np.float64) / 255.0
        items.append((low, high))
    return items


def eval_refunet(ckpt, data_list, data_root, device, one_ref=None):
    """RefUNet: (low, ref) -> enhanced. one_ref: (H,W,3) RGB float, 若提供则全val共用此ref."""
    from comparison_methods.RefUNet.model import RefUNet
    model = RefUNet().to(device)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()

    pairs = load_list(data_list, data_root)
    items = _items_from_pairs(pairs, data_root)
    if not items:
        return 0.0, 0.0
    ref_rgb = one_ref if one_ref is not None else None

    psnr_list, ssim_list = [], []
    with torch.no_grad():
        for low, high in items:
            low_t = torch.from_numpy(low).permute(2, 0, 1).unsqueeze(0).float().to(device)
            r = ref_rgb if ref_rgb is not None else high
            if r.shape[:2] != low.shape[:2]:
                from skimage.transform import resize
                r = resize(r, low.shape[:2], order=1, anti_aliasing=True)
            ref_t = torch.from_numpy(r).permute(2, 0, 1).unsqueeze(0).float().to(device)
            enh = model(low_t, ref_t)
            enh = enh[0].cpu().numpy().transpose(1, 2, 0)
            enh = np.clip(enh, 0, 1)
            if enh.shape != high.shape:
                from skimage.transform import resize
                enh = resize(enh, high.shape[:2], order=1, anti_aliasing=True)
            high_u8 = (high * 255).astype(np.uint8)
            enh_u8 = (enh * 255).astype(np.uint8)
            p = psnr(high_u8, enh_u8, data_range=255)
            s = ssim(high_u8, enh_u8, channel_axis=2, data_range=255)
            psnr_list.append(p)
            ssim_list.append(s)
    return np.mean(psnr_list), np.mean(ssim_list)


def eval_reinhard(items, one_ref=None):
    """Reinhard 颜色迁移。one_ref: 若提供则全val共用；否则每张用配对high。"""
    from comparison_methods.Classical.color_transfer import reinhard_color_transfer
    psnr_list, ssim_list = [], []
    ref_use = one_ref
    for low, high in items:
        r = ref_use if ref_use is not None else high
        if r.shape[:2] != low.shape[:2]:
            import cv2
            r = cv2.resize(r, (low.shape[1], low.shape[0]))
        enh = reinhard_color_transfer(low, r)
        enh = np.clip(enh, 0, 1)
        high_u8 = (high * 255).astype(np.uint8)
        enh_u8 = (enh * 255).astype(np.uint8)
        psnr_list.append(psnr(high_u8, enh_u8, data_range=255))
        ssim_list.append(ssim(high_u8, enh_u8, channel_axis=2, data_range=255))
    return np.mean(psnr_list), np.mean(ssim_list)


def eval_histogram_matching(items, one_ref=None):
    """直方图匹配。one_ref: 若提供则全val共用；否则每张用配对high。"""
    from comparison_methods.Classical.color_transfer import histogram_matching
    psnr_list, ssim_list = [], []
    ref_use = one_ref
    for low, high in items:
        r = ref_use if ref_use is not None else high
        if r.shape[:2] != low.shape[:2]:
            import cv2
            r = cv2.resize(r, (low.shape[1], low.shape[0]))
        enh = histogram_matching(low, r)
        enh = np.clip(enh, 0, 1)
        high_u8 = (high * 255).astype(np.uint8)
        enh_u8 = (enh * 255).astype(np.uint8)
        psnr_list.append(psnr(high_u8, enh_u8, data_range=255))
        ssim_list.append(ssim(high_u8, enh_u8, channel_axis=2, data_range=255))
    return np.mean(psnr_list), np.mean(ssim_list)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="DATA")
    ap.add_argument("--val_list", default="DATA/val.txt")
    ap.add_argument("--zerodce_ckpt", default="runs/zerodce_lol/best.pth")
    ap.add_argument("--refunet_ckpt", default="runs/refunet_lol/best.pth")
    ap.add_argument("--ours_ckpt", default="runs/exp_lol_grid/run_005_cw0.25_sw0_up0/best.pth")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--one_shot_ref", action="store_true", help="One-shot: 全val共用一张ref，体现Ours的泛化优势")
    args = ap.parse_args()

    one_shot = args.one_shot_ref
    if one_shot:
        print("\n=== One-shot 模式：全 val 共用 1 张参考图 ===\n")

    device = torch.device(f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu")
    data_root = os.path.abspath(args.data)
    val_list = args.val_list
    if not os.path.isabs(val_list):
        val_list = os.path.join(data_root, val_list.replace("DATA/", "").lstrip("/"))
    if not os.path.isfile(val_list):
        val_list = os.path.join(data_root, "val.txt")

    results = {}
    pairs = load_list(val_list, data_root)
    items_all = _items_from_pairs(pairs, data_root)
    one_ref_img = None
    if one_shot and items_all:
        one_ref_img = items_all[0][1]

    # Classical one-shot ref baselines (no checkpoint)
    if items_all:
        try:
            p, s = eval_reinhard(items_all, one_ref=one_ref_img)
            results["Reinhard" + (" (one-shot)" if one_shot else "")] = (p, s)
            print(f"Reinhard: PSNR={p:.2f} SSIM={s:.4f}")
        except Exception as e:
            print("Reinhard eval failed:", e)
        try:
            p, s = eval_histogram_matching(items_all, one_ref=one_ref_img)
            results["HistMatch" + (" (one-shot)" if one_shot else "")] = (p, s)
            print(f"HistMatch: PSNR={p:.2f} SSIM={s:.4f}")
        except Exception as e:
            print("HistMatch eval failed:", e)

    if os.path.isfile(args.zerodce_ckpt):
        try:
            p, s = eval_zerodce(args.zerodce_ckpt, val_list, data_root, device)
            results["Zero-DCE"] = (p, s)
            print(f"Zero-DCE: PSNR={p:.2f} SSIM={s:.4f}")
        except Exception as e:
            print("Zero-DCE eval failed:", e)
    else:
        print("Zero-DCE ckpt not found, skip")

    if os.path.isfile(args.refunet_ckpt):
        try:
            one_ref = one_ref_img if one_shot else None
            p, s = eval_refunet(args.refunet_ckpt, val_list, data_root, device, one_ref=one_ref)
            results["RefUNet" + (" (one-shot)" if one_shot else "")] = (p, s)
            print(f"RefUNet: PSNR={p:.2f} SSIM={s:.4f}")
        except Exception as e:
            print("RefUNet eval failed:", e)
    else:
        print("RefUNet ckpt not found, skip")

    # Ours
    if os.path.isfile(args.ours_ckpt):
        try:
            import cv2
            from model import EnhanceNet
            from inference import enhance_to_array
            from dataset import read_list
            net = EnhanceNet(use_upsample_decoder=False)
            net.load_state_dict(torch.load(args.ours_ckpt, map_location="cpu"))
            net = net.to(device)
            pairs = read_list(data_root, "val", list_suffix="")
            one_ref_rgb = one_ref_img if one_shot else None
            psnr_list, ssim_list = [], []
            for low_rel, ref_rel, _ in pairs:
                low_path = os.path.join(data_root, low_rel)
                high_path = os.path.join(data_root, ref_rel)
                if not os.path.isfile(low_path):
                    continue
                low_rgb = np.array(cv2.imread(low_path)[..., ::-1], dtype=np.float64) / 255.0
                ref_rgb = one_ref_rgb if one_ref_rgb is not None else np.array(cv2.imread(high_path)[..., ::-1], dtype=np.float64) / 255.0
                if ref_rgb.shape[:2] != low_rgb.shape[:2]:
                    ref_rgb = cv2.resize(ref_rgb, (low_rgb.shape[1], low_rgb.shape[0]))
                high_img = cv2.imread(high_path)
                enh_bgr = enhance_to_array(net, low_rgb, ref_rgb, size=0, device=device)
                if enh_bgr.shape[:2] != high_img.shape[:2]:
                    high_img = cv2.resize(high_img, (enh_bgr.shape[1], enh_bgr.shape[0]))
                p = psnr(high_img, enh_bgr, data_range=255)
                s = ssim(high_img, enh_bgr, channel_axis=2, data_range=255)
                psnr_list.append(p)
                ssim_list.append(s)
            if psnr_list:
                key = "Ours (one-shot)" if one_shot else "Ours"
                results[key] = (np.mean(psnr_list), np.mean(ssim_list))
                print(f"Ours: PSNR={np.mean(psnr_list):.2f} SSIM={np.mean(ssim_list):.4f}")
        except Exception as e:
            print("Ours eval failed:", e)
    else:
        print("Ours ckpt not found, skip")

    mode = "One-shot Ref" if one_shot else "Paired Ref"
    print(f"\n========== LOL Val 定量对比 ({mode}) ==========")
    for name, (p, s) in results.items():
        print(f"  {name}: PSNR={p:.2f} dB  SSIM={s:.4f}")
    print("================================================")


if __name__ == "__main__":
    main()
