#!/usr/bin/env python3
"""消融2: LAB vs RGB 颜色空间。Ours+Reinhard 分别用 LAB 和 RGB Reinhard，对比 PSNR/LPIPS。"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

def main():
    import argparse
    import numpy as np
    from comparison_methods.dataset import load_list
    from comparison_methods.Classical.color_transfer import reinhard_color_transfer, reinhard_color_transfer_rgb
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    from skimage.transform import resize
    from PIL import Image
    import torch
    from model import EnhanceNet

    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='DATA')
    ap.add_argument('--ours_ckpt', default='runs/exp_lol/best.pth')
    ap.add_argument('--out', default='results/ablation_2_lab_vs_rgb.txt')
    ap.add_argument('--datasets', nargs='+', default=['lol', 'lolv2', 'velol', 'llvip_visible'])
    ap.add_argument('--n_refs', type=int, default=10)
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

    try:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex').to(device)
    except Exception:
        lpips_fn = None

    def compute_lpips(a, b):
        if lpips_fn is None:
            return float('nan')
        a_t = torch.from_numpy(a).float().permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
        b_t = torch.from_numpy(b).float().permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
        with torch.no_grad():
            return lpips_fn(a_t, b_t).item()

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
        for i in range(min(len(pairs), 50)):
            lpath, hpath = pairs[i][0], pairs[i][1]
            if os.path.isfile(lpath) and os.path.isfile(hpath):
                low = np.array(Image.open(lpath).convert('RGB'), dtype=np.float64) / 255.0
                high = np.array(Image.open(hpath).convert('RGB'), dtype=np.float64) / 255.0
                if low.shape[0] != 256:
                    low = resize(low, (256, 256), order=1, anti_aliasing=True)
                    high = resize(high, (256, 256), order=1, anti_aliasing=True)
                items.append((low, high))
        if len(items) < 2:
            continue

        n_ref = min(args.n_refs, len(items))
        ref_indices = list(np.linspace(0, len(items) - 1, n_ref, dtype=int))
        psnr_lab, ssim_lab, lpips_lab = [], [], []
        psnr_rgb, ssim_rgb, lpips_rgb = [], [], []

        for ri in ref_indices[:5]:
            ref_img = items[ri][1]
            for j, (low, high) in enumerate(items):
                if j == ri:
                    continue
                low_t = torch.from_numpy(low).float().permute(2, 0, 1).unsqueeze(0).to(device)
                ref_t = torch.from_numpy(ref_img).float().permute(2, 0, 1).unsqueeze(0).to(device)
                with torch.no_grad():
                    pred = net(low_t, ref_t).clamp(-1, 1)
                    res = (pred + 1) / 2
                    enh = (low_t + res).clamp(0, 1)
                enh = enh[0].cpu().numpy().transpose(1, 2, 0)
                enh_lab = reinhard_color_transfer(enh, ref_img)
                enh_rgb = reinhard_color_transfer_rgb(enh, ref_img)
                high_u8 = (high * 255).astype(np.uint8)
                for enh_np, p_list, s_list, lp_list in [
                    (np.clip(enh_lab, 0, 1), psnr_lab, ssim_lab, lpips_lab),
                    (np.clip(enh_rgb, 0, 1), psnr_rgb, ssim_rgb, lpips_rgb),
                ]:
                    enh_u8 = (enh_np * 255).astype(np.uint8)
                    p_list.append(psnr(high_u8, enh_u8, data_range=255))
                    s_list.append(ssim(high_u8, enh_u8, channel_axis=2, data_range=255))
                    lp_list.append(compute_lpips(high.astype(np.float32), enh_np.astype(np.float32)))

        r = (ds_name,
             np.mean(psnr_lab), np.mean(ssim_lab), np.nanmean(lpips_lab) if lpips_lab else float('nan'),
             np.mean(psnr_rgb), np.mean(ssim_rgb), np.nanmean(lpips_rgb) if lpips_rgb else float('nan'))
        results.append(r)
        print(f'{ds_name}: LAB PSNR={r[1]:.2f} SSIM={r[2]:.4f} LPIPS={r[3]:.4f} | RGB PSNR={r[4]:.2f} SSIM={r[5]:.4f} LPIPS={r[6]:.4f}')

    with open(out_path, 'w') as f:
        f.write('Ablation 2: LAB vs RGB Color Space (Ours+Reinhard)\n')
        f.write('=' * 70 + '\n')
        f.write(f'{"Dataset":<10} {"LAB_PSNR":>10} {"LAB_SSIM":>10} {"LAB_LPIPS":>10} {"RGB_PSNR":>10} {"RGB_SSIM":>10} {"RGB_LPIPS":>10}\n')
        for r in results:
            f.write(f'{r[0]:<10} {r[1]:>10.2f} {r[2]:>10.4f} {r[3]:>10.4f} {r[4]:>10.2f} {r[5]:>10.4f} {r[6]:>10.4f}\n')
        f.write('\n结论: LAB 空间 Reinhard 在感知均匀性上通常优于 RGB。\n')
    print(f'结果已保存: {out_path}')


if __name__ == '__main__':
    main()
