#!/usr/bin/env python3
"""为 LOL、LOLv2、VE-LOL、LLVIP 随机生成 10 个样例，每个样例由 (low, ref, out) 三张图组成，ref 随机选择（非 GT）。"""
import os
import sys
import random
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


def _ds_config(data_root, ds):
    if ds == 'lol':
        return os.path.join(data_root, 'val.txt'), data_root
    if ds == 'lolv2':
        p = os.path.join(data_root, 'downloads', 'LOLv2')
        lp = os.path.join(p, 'val_lolv2.txt') if os.path.isdir(p) else os.path.join(data_root, 'val_lolv2.txt')
        return lp, p if os.path.isdir(p) else data_root
    if ds == 'velol':
        p = os.path.join(data_root, 'downloads', 'VE_LOL')
        lp = os.path.join(p, 'val_velol.txt') if os.path.isdir(p) else os.path.join(data_root, 'val_velol.txt')
        return lp, p if os.path.isdir(p) else data_root
    if ds == 'llvip':
        return os.path.join(data_root, 'val_llvip_visible.txt'), data_root
    return None, data_root


def _ckpt_path(ds, ckpt_lol, ckpt_lolv2, ckpt_velol, ckpt_llvip):
    m = {
        'lol': ckpt_lol,
        'lolv2': ckpt_lolv2 or ckpt_lol,
        'velol': ckpt_velol or ckpt_lol,
        'llvip': ckpt_llvip or ckpt_lol,
    }
    p = m.get(ds, ckpt_lol)
    return os.path.join(ROOT, p) if p and not os.path.isabs(p) else p


def main():
    from comparison_methods.dataset import load_list
    from PIL import Image
    import numpy as np
    import torch
    from skimage.transform import resize
    from model import EnhanceNet
    from comparison_methods.Classical.color_transfer import reinhard_color_transfer

    ap = argparse.ArgumentParser(description='生成 low/ref/out 样例')
    ap.add_argument('--data_root', default='DATA', help='数据根目录')
    ap.add_argument('--out_dir', default='sample', help='输出目录')
    ap.add_argument('--datasets', nargs='+', default=['lol', 'lolv2', 'velol', 'llvip'])
    ap.add_argument('--n_samples', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--ckpt_lol', default='runs/exp_lol/best.pth')
    ap.add_argument('--ckpt_lolv2', default='', help='为空则用 ckpt_lol')
    ap.add_argument('--ckpt_velol', default='', help='为空则用 ckpt_lol')
    ap.add_argument('--ckpt_llvip', default='runs/exp_llvip_visible/best.pth')
    args = ap.parse_args()

    data_root = os.path.abspath(args.data_root)
    out_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for ds_name in args.datasets:
        list_path, ds_root = _ds_config(data_root, ds_name)
        if not list_path or not os.path.isfile(list_path):
            print(f'跳过 {ds_name}: 未找到 {list_path}')
            continue

        pairs = load_list(list_path, ds_root)
        pairs = [(a, b) for a, b in pairs if os.path.isfile(a) and os.path.isfile(b)]
        if len(pairs) < 2:
            print(f'跳过 {ds_name}: 有效样本不足 (需至少 2)')
            continue

        ckpt = _ckpt_path(ds_name, args.ckpt_lol, args.ckpt_lolv2, args.ckpt_velol, args.ckpt_llvip)
        if not ckpt or not os.path.isfile(ckpt):
            print(f'跳过 {ds_name}: 未找到权重 {ckpt}')
            continue

        net = EnhanceNet().to(device)
        net.load_state_dict(torch.load(ckpt, map_location='cpu'))
        net.eval()

        ds_out = os.path.join(out_dir, ds_name)
        os.makedirs(ds_out, exist_ok=True)

        indices = list(range(len(pairs)))
        random.shuffle(indices)
        n = min(args.n_samples, len(indices))

        for idx, i in enumerate(indices[:n]):
            low_path, gt_path = pairs[i]
            low_np = np.array(Image.open(low_path).convert('RGB'), dtype=np.float64) / 255.0

            ref_idx = i
            while ref_idx == i:
                ref_idx = random.randint(0, len(pairs) - 1)
            ref_path = pairs[ref_idx][1]
            ref_np = np.array(Image.open(ref_path).convert('RGB'), dtype=np.float64) / 255.0

            if low_np.shape[0] != args.size or low_np.shape[1] != args.size:
                low_np = resize(low_np, (args.size, args.size), order=1, anti_aliasing=True)
            if ref_np.shape[0] != args.size or ref_np.shape[1] != args.size:
                ref_np = resize(ref_np, (args.size, args.size), order=1, anti_aliasing=True)

            low_t = torch.from_numpy(low_np).float().permute(2, 0, 1).unsqueeze(0).to(device)
            ref_t = torch.from_numpy(ref_np).float().permute(2, 0, 1).unsqueeze(0).to(device)

            with torch.no_grad():
                pred = net(low_t, ref_t).clamp(-1, 1)
                res = (pred + 1) / 2
                enh_t = (low_t + res).clamp(0, 1)

            enh_np = enh_t[0].cpu().numpy().transpose(1, 2, 0)
            enh_np = reinhard_color_transfer(enh_np, ref_np)
            enh_np = np.clip(enh_np, 0, 1)

            prefix = f'{idx:02d}'
            Image.fromarray((low_np * 255).astype(np.uint8)).save(os.path.join(ds_out, f'{prefix}_low.png'))
            Image.fromarray((ref_np * 255).astype(np.uint8)).save(os.path.join(ds_out, f'{prefix}_ref.png'))
            Image.fromarray((enh_np * 255).astype(np.uint8)).save(os.path.join(ds_out, f'{prefix}_out.png'))

        print(f'{ds_name}: 已生成 {n} 个样例 -> {ds_out}')


if __name__ == '__main__':
    main()
