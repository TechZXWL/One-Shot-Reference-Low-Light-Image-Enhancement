#!/usr/bin/env python3
"""消融6: 极端场景鲁棒性。内容无关参考图、退化参考图（噪声/模糊）对 Ours+Reinhard 的影响。"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

def main():
    import argparse
    import numpy as np
    from comparison_methods.dataset import load_list
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    from skimage.transform import resize
    from skimage.util import random_noise
    from scipy.ndimage import gaussian_filter
    from PIL import Image
    import torch
    from model import EnhanceNet
    from comparison_methods.Classical.color_transfer import reinhard_color_transfer

    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='DATA')
    ap.add_argument('--ours_ckpt', default='runs/exp_lol/best.pth')
    ap.add_argument('--out', default='results/ablation_6_extreme.txt')
    ap.add_argument('--datasets', nargs='+', default=['lol', 'lolv2', 'velol', 'llvip_visible'])
    ap.add_argument('--n_samples', type=int, default=20)
    ap.add_argument('--ours_ckpt_llvip_visible', default='', help='llvip_visible 专用 ckpt')
    args = ap.parse_args()

    data_root = os.path.abspath(args.data_root)
    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)

    def _ds_config(ds):
        if ds == 'lol':
            return os.path.join(data_root, 'val.txt'), data_root
        if ds == 'lolv2':
            p = os.path.join(data_root, 'downloads', 'LOLv2')
            return os.path.join(p, 'val_lolv2.txt'), p if os.path.isdir(p) else data_root
        if ds == 'velol':
            p = os.path.join(data_root, 'downloads', 'VE_LOL')
            return os.path.join(p, 'val_velol.txt'), p if os.path.isdir(p) else data_root
        if ds == 'llvip_visible':
            return os.path.join(data_root, 'val_llvip_visible.txt'), data_root
        return None, data_root

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    def _get_ckpt(ds_name):
        c = args.ours_ckpt_llvip_visible if ds_name == 'llvip_visible' and args.ours_ckpt_llvip_visible else args.ours_ckpt
        return c if os.path.isabs(c) else os.path.join(ROOT, c)

    ckpt = _get_ckpt(args.datasets[0])
    if not os.path.isfile(ckpt):
        print(f'未找到 {ckpt}，请先训练 Ours 模型')
        return
    net = EnhanceNet().to(device)
    net.load_state_dict(torch.load(ckpt, map_location='cpu'))
    net.eval()

    def degrade_noise(ref, var=0.01):
        return np.clip(random_noise(ref, mode='gaussian', var=var), 0, 1).astype(np.float64)

    def degrade_blur(ref, sigma=1.5):
        out = np.zeros_like(ref)
        for c in range(3):
            out[..., c] = gaussian_filter(ref[..., c], sigma=sigma)
        return np.clip(out, 0, 1).astype(np.float64)

    results = []
    for ds_name in args.datasets:
        lp, ds_root = _ds_config(ds_name)
        if not lp or not os.path.isfile(lp):
            continue
        ckpt_ds = _get_ckpt(ds_name)
        if ckpt_ds != ckpt and os.path.isfile(ckpt_ds):
            ckpt = ckpt_ds
            net.load_state_dict(torch.load(ckpt, map_location='cpu'))
            net.eval()
        pairs = load_list(lp, ds_root)
        if not pairs:
            continue
        items = []
        for i in range(min(len(pairs), args.n_samples * 2)):
            lpath, hpath = pairs[i][0], pairs[i][1]
            if os.path.isfile(lpath) and os.path.isfile(hpath):
                low = np.array(Image.open(lpath).convert('RGB'), dtype=np.float64) / 255.0
                high = np.array(Image.open(hpath).convert('RGB'), dtype=np.float64) / 255.0
                if low.shape[0] != 256:
                    low = resize(low, (256, 256), order=1, anti_aliasing=True)
                    high = resize(high, (256, 256), order=1, anti_aliasing=True)
                items.append((low, high))
        if len(items) < 3:
            continue

        # 1) 理想 ref (ref=GT)
        # 2) 内容无关 ref (随机选另一张 high)
        # 3) 噪声 ref
        # 4) 模糊 ref
        psnr_ideal, psnr_cross, psnr_noise, psnr_blur = [], [], [], []
        for i in range(min(args.n_samples, len(items) - 1)):
            low, high = items[i]
            # 理想
            ref_ideal = high
            low_t = torch.from_numpy(low).float().permute(2, 0, 1).unsqueeze(0).to(device)
            ref_t = torch.from_numpy(ref_ideal).float().permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = net(low_t, ref_t).clamp(-1, 1)
                res = (pred + 1) / 2
                enh = (low_t + res).clamp(0, 1)
            enh = reinhard_color_transfer(enh[0].cpu().numpy().transpose(1, 2, 0), ref_ideal)
            high_u8 = (high * 255).astype(np.uint8)
            enh_u8 = (np.clip(enh, 0, 1) * 255).astype(np.uint8)
            psnr_ideal.append(psnr(high_u8, enh_u8, data_range=255))

            # 内容无关
            j = (i + 1) % len(items)
            ref_cross = items[j][1]
            ref_t = torch.from_numpy(ref_cross).float().permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = net(low_t, ref_t).clamp(-1, 1)
                res = (pred + 1) / 2
                enh = (low_t + res).clamp(0, 1)
            enh = reinhard_color_transfer(enh[0].cpu().numpy().transpose(1, 2, 0), ref_cross)
            enh_u8 = (np.clip(enh, 0, 1) * 255).astype(np.uint8)
            psnr_cross.append(psnr(high_u8, enh_u8, data_range=255))

            # 噪声 ref
            ref_noise = degrade_noise(ref_ideal)
            ref_t = torch.from_numpy(ref_noise).float().permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = net(low_t, ref_t).clamp(-1, 1)
                res = (pred + 1) / 2
                enh = (low_t + res).clamp(0, 1)
            enh = reinhard_color_transfer(enh[0].cpu().numpy().transpose(1, 2, 0), ref_noise)
            enh_u8 = (np.clip(enh, 0, 1) * 255).astype(np.uint8)
            psnr_noise.append(psnr(high_u8, enh_u8, data_range=255))

            # 模糊 ref
            ref_blur = degrade_blur(ref_ideal)
            ref_t = torch.from_numpy(ref_blur).float().permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = net(low_t, ref_t).clamp(-1, 1)
                res = (pred + 1) / 2
                enh = (low_t + res).clamp(0, 1)
            enh = reinhard_color_transfer(enh[0].cpu().numpy().transpose(1, 2, 0), ref_blur)
            enh_u8 = (np.clip(enh, 0, 1) * 255).astype(np.uint8)
            psnr_blur.append(psnr(high_u8, enh_u8, data_range=255))

        r = (ds_name,
             np.mean(psnr_ideal), np.mean(psnr_cross), np.mean(psnr_noise), np.mean(psnr_blur))
        results.append(r)
        print(f'{ds_name}: Ideal={r[1]:.2f} Cross={r[2]:.2f} Noise={r[3]:.2f} Blur={r[4]:.2f}')

    with open(out_path, 'w') as f:
        f.write('Ablation 6: Extreme Scenario Robustness (Ours+Reinhard)\n')
        f.write('=' * 70 + '\n')
        f.write(f'{"Dataset":<10} {"Ideal_PSNR":>12} {"Cross_PSNR":>12} {"Noise_PSNR":>12} {"Blur_PSNR":>12}\n')
        for r in results:
            f.write(f'{r[0]:<10} {r[1]:>12.2f} {r[2]:>12.2f} {r[3]:>12.2f} {r[4]:>12.2f}\n')
        f.write('\n结论: Ideal=同图ref; Cross=内容无关ref; Noise/Blur=退化ref。PSNR下降幅度反映鲁棒性。\n')
    print(f'结果已保存: {out_path}')


if __name__ == '__main__':
    main()
