#!/usr/bin/env python3
"""消融1: 残差学习 vs 直接回归。Ours+Reinhard（残差）vs Direct+Reinhard（直接回归+Reinhard）。"""
import os
import sys
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

def main():
    import argparse
    import numpy as np
    from comparison_methods.dataset import load_list

    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='DATA')
    ap.add_argument('--ours_ckpt', default='runs/exp_lol/best.pth')
    ap.add_argument('--direct_ckpt', default='runs/ablation_direct/best.pth')
    ap.add_argument('--out', default='results/ablation_1_residual_vs_direct.txt')
    ap.add_argument('--datasets', nargs='+', default=['lol', 'lolv2', 'velol', 'llvip_visible'])
    ap.add_argument('--n_refs', type=int, default=10, help='每个数据集采样的 ref 数量')
    ap.add_argument('--train_epochs', type=int, default=50, help='direct 模型若不存在则训练的轮数')
    ap.add_argument('--skip_train', action='store_true')
    ap.add_argument('--ours_ckpt_llvip_visible', default='', help='llvip_visible 专用 ckpt，若提供则在 llvip_visible 上使用')
    args = ap.parse_args()

    data_root = os.path.abspath(args.data_root)
    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)

    # 数据集配置: (list_file, data_root for load_list)
    def _ds_config(ds):
        if ds == 'lol':
            lp = os.path.join(data_root, 'val.txt')
            return lp, data_root
        if ds == 'lolv2':
            p = os.path.join(data_root, 'downloads', 'LOLv2')
            lp = os.path.join(p, 'val_lolv2.txt') if os.path.isdir(p) else os.path.join(data_root, 'val_lolv2.txt')
            return lp, p if os.path.isdir(p) else data_root
        if ds == 'velol':
            p = os.path.join(data_root, 'downloads', 'VE_LOL')
            lp = os.path.join(p, 'val_velol.txt') if os.path.isdir(p) else os.path.join(data_root, 'val_velol.txt')
            return lp, p if os.path.isdir(p) else data_root
        if ds == 'llvip_visible':
            return os.path.join(data_root, 'val_llvip_visible.txt'), data_root
        return None, data_root

    # 评估
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    from skimage.transform import resize
    from PIL import Image
    import torch
    from model import EnhanceNet
    from model_ablations import EnhanceNetDirect
    from comparison_methods.Classical.color_transfer import reinhard_color_transfer

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    results = []
    for ds_name in args.datasets:
        list_path, ds_root = _ds_config(ds_name)
        if not list_path or not os.path.isfile(list_path):
            print(f'跳过 {ds_name}: 未找到 {list_path}')
            continue

        pairs = load_list(list_path, ds_root)
        if not pairs:
            print(f'跳过 {ds_name}: 无数据')
            continue

        # 加载所有样本
        items = []
        for i in range(len(pairs)):
            lp, hp = pairs[i][0], pairs[i][1]
            if os.path.isfile(lp) and os.path.isfile(hp):
                low = np.array(Image.open(lp).convert('RGB'), dtype=np.float64) / 255.0
                high = np.array(Image.open(hp).convert('RGB'), dtype=np.float64) / 255.0
                if low.shape[0] != 256 or low.shape[1] != 256:
                    low = resize(low, (256, 256), order=1, anti_aliasing=True)
                    high = resize(high, (256, 256), order=1, anti_aliasing=True)
                items.append((low, high))

        n = min(args.n_refs, len(items))
        indices = list(np.linspace(0, len(items) - 1, n, dtype=int))
        if len(items) < 2:
            print(f'跳过 {ds_name}: 样本不足')
            continue

        # Residual (Ours+Reinhard)
        psnr_res, ssim_res = [], []
        ours_c = (args.ours_ckpt_llvip_visible if ds_name == 'llvip_visible' and args.ours_ckpt_llvip_visible else args.ours_ckpt)
        ours_c = os.path.join(ROOT, ours_c) if not os.path.isabs(ours_c) else ours_c
        if os.path.isfile(ours_c):
            net = EnhanceNet().to(device)
            net.load_state_dict(torch.load(ours_c, map_location='cpu'))
            net.eval()
            for ref_idx in indices[:min(5, len(indices))]:
                ref_img = items[ref_idx][1]
                for j, (low, high) in enumerate(items):
                    if j == ref_idx:
                        continue
                    low_t = torch.from_numpy(low).float().permute(2, 0, 1).unsqueeze(0).to(device)
                    ref_t = torch.from_numpy(ref_img).float().permute(2, 0, 1).unsqueeze(0).to(device)
                    with torch.no_grad():
                        pred = net(low_t, ref_t).clamp(-1, 1)
                        res = (pred + 1) / 2
                        enh = (low_t + res).clamp(0, 1)
                    enh = enh[0].cpu().numpy().transpose(1, 2, 0)
                    enh = reinhard_color_transfer(enh, ref_img)
                    enh = np.clip(enh, 0, 1)
                    high_u8 = (high * 255).astype(np.uint8)
                    enh_u8 = (np.clip(enh, 0, 1) * 255).astype(np.uint8)
                    psnr_res.append(psnr(high_u8, enh_u8, data_range=255))
                    ssim_res.append(ssim(high_u8, enh_u8, channel_axis=2, data_range=255))
            psnr_r = np.mean(psnr_res) if psnr_res else 0
            ssim_r = np.mean(ssim_res) if ssim_res else 0
        else:
            psnr_r, ssim_r = 0, 0

        # Direct+Reinhard
        psnr_dir, ssim_dir = [], []
        if os.path.isfile(os.path.join(ROOT, args.direct_ckpt)):
            net = EnhanceNetDirect().to(device)
            net.load_state_dict(torch.load(os.path.join(ROOT, args.direct_ckpt), map_location='cpu'))
            net.eval()
            for ref_idx in indices[:min(5, len(indices))]:
                ref_img = items[ref_idx][1]
                for j, (low, high) in enumerate(items):
                    if j == ref_idx:
                        continue
                    low_t = torch.from_numpy(low).float().permute(2, 0, 1).unsqueeze(0).to(device)
                    ref_t = torch.from_numpy(ref_img).float().permute(2, 0, 1).unsqueeze(0).to(device)
                    with torch.no_grad():
                        enh = net(low_t, ref_t)
                    enh = enh[0].cpu().numpy().transpose(1, 2, 0)
                    enh = reinhard_color_transfer(enh, ref_img)
                    enh = np.clip(enh, 0, 1)
                    high_u8 = (high * 255).astype(np.uint8)
                    enh_u8 = (np.clip(enh, 0, 1) * 255).astype(np.uint8)
                    psnr_dir.append(psnr(high_u8, enh_u8, data_range=255))
                    ssim_dir.append(ssim(high_u8, enh_u8, channel_axis=2, data_range=255))
            psnr_d = np.mean(psnr_dir) if psnr_dir else 0
            ssim_d = np.mean(ssim_dir) if ssim_dir else 0
        else:
            psnr_d, ssim_d = 0, 0

        results.append((ds_name, psnr_r, ssim_r, psnr_d, ssim_d))
        print(f'{ds_name}: Residual PSNR={psnr_r:.2f} SSIM={ssim_r:.4f} | Direct PSNR={psnr_d:.2f} SSIM={ssim_d:.4f}')

    # 保存
    with open(out_path, 'w') as f:
        f.write('Ablation 1: Residual vs Direct Regression (Ours+Reinhard)\n')
        f.write('=' * 60 + '\n')
        f.write(f'{"Dataset":<12} {"Residual_PSNR":>14} {"Residual_SSIM":>14} {"Direct_PSNR":>12} {"Direct_SSIM":>12}\n')
        for r in results:
            f.write(f'{r[0]:<12} {r[1]:>14.2f} {r[2]:>14.4f} {r[3]:>12.2f} {r[4]:>12.4f}\n')
        f.write('\n结论: 残差学习 (Residual) 优于直接回归 (Direct) 则验证残差设计的有效性。\n')
    print(f'结果已保存: {out_path}')


if __name__ == '__main__':
    main()
