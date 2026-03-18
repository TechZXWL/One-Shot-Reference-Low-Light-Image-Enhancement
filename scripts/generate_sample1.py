#!/usr/bin/env python3
"""针对指定 low 图与 ref 图，用 Reinhard、HistMatch、Zero-DCE、RefUNet、Ours 生成对比样例到 sample1/"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)


def main():
    import argparse
    import numpy as np
    import torch
    from PIL import Image
    from skimage.transform import resize

    ap = argparse.ArgumentParser(description='生成 sample1 对比样例')
    ap.add_argument('--low_dir', default='DATA/llvip_visible_synthetic/low/test',
                    help='low 图所在文件夹')
    ap.add_argument('--ref_dir', default='DATA/downloads/OpenDataLab___LLVIP/raw/LLVIP/LLVIP/visible/test',
                    help='ref 图所在文件夹（与 low 不同路径）')
    ap.add_argument('--low_ids', nargs='+', default=['190002', '190013', '190300', '190507'],
                    help='low 图 ID（不含扩展名）')
    ap.add_argument('--ref_id', default='190362', help='ref 图 ID（不含扩展名）')
    ap.add_argument('--ext', default='.jpg', help='图片扩展名')
    ap.add_argument('--out_dir', default='sample1')
    ap.add_argument('--ours_ckpt', default='runs/exp_llvip_visible/best.pth')
    ap.add_argument('--zerodce_ckpt', default='runs/zerodce_llvip_visible/best.pth')
    ap.add_argument('--refunet_ckpt', default='runs/refunet_llvip_visible/best.pth')
    ap.add_argument('--size', type=int, default=256)
    args = ap.parse_args()

    low_dir = os.path.join(ROOT, args.low_dir) if not os.path.isabs(args.low_dir) else args.low_dir
    ref_dir = os.path.join(ROOT, args.ref_dir) if not os.path.isabs(args.ref_dir) else args.ref_dir
    out_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    def _load_img(path):
        img = np.array(Image.open(path).convert('RGB'), dtype=np.float64) / 255.0
        if img.shape[0] != args.size or img.shape[1] != args.size:
            img = resize(img, (args.size, args.size), order=1, anti_aliasing=True)
        return img

    ref_path = os.path.join(ref_dir, args.ref_id + args.ext)
    if not os.path.isfile(ref_path):
        print(f'错误: 未找到 ref 图 {ref_path}')
        return
    ref_np = _load_img(ref_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Reinhard, HistMatch (无模型)
    from comparison_methods.Classical.color_transfer import reinhard_color_transfer, histogram_matching

    # Zero-DCE, RefUNet, Ours (需模型)
    zerodce_net = None
    if args.zerodce_ckpt and os.path.isfile(os.path.join(ROOT, args.zerodce_ckpt)):
        from comparison_methods.ZeroDCE.model import DCENet
        zerodce_net = DCENet()
        zerodce_net.load_state_dict(torch.load(os.path.join(ROOT, args.zerodce_ckpt), map_location='cpu'))
        zerodce_net = zerodce_net.to(device).eval()

    refunet_net = None
    if args.refunet_ckpt and os.path.isfile(os.path.join(ROOT, args.refunet_ckpt)):
        from comparison_methods.RefUNet.model import RefUNet
        refunet_net = RefUNet().to(device)
        refunet_net.load_state_dict(torch.load(os.path.join(ROOT, args.refunet_ckpt), map_location='cpu'))
        refunet_net.eval()

    ours_net = None
    if args.ours_ckpt and os.path.isfile(os.path.join(ROOT, args.ours_ckpt)):
        from model import EnhanceNet
        ours_net = EnhanceNet().to(device)
        ours_net.load_state_dict(torch.load(os.path.join(ROOT, args.ours_ckpt), map_location='cpu'))
        ours_net.eval()

    for low_id in args.low_ids:
        low_path = os.path.join(low_dir, low_id + args.ext)
        if not os.path.isfile(low_path):
            print(f'跳过 {low_id}: 未找到 {low_path}')
            continue

        low_np = _load_img(low_path)
        sub = os.path.join(out_dir, low_id)
        os.makedirs(sub, exist_ok=True)

        Image.fromarray((low_np * 255).astype(np.uint8)).save(os.path.join(sub, 'low.png'))
        Image.fromarray((ref_np * 255).astype(np.uint8)).save(os.path.join(sub, 'ref.png'))

        # Reinhard
        r = ref_np if ref_np.shape[:2] == low_np.shape[:2] else resize(ref_np, low_np.shape[:2], order=1, anti_aliasing=True)
        enh = reinhard_color_transfer(low_np, r)
        Image.fromarray((np.clip(enh, 0, 1) * 255).astype(np.uint8)).save(os.path.join(sub, 'Reinhard.png'))

        # HistMatch
        enh = histogram_matching(low_np, r)
        Image.fromarray((np.clip(enh, 0, 1) * 255).astype(np.uint8)).save(os.path.join(sub, 'HistMatch.png'))

        # Zero-DCE
        if zerodce_net is not None:
            x = torch.from_numpy(low_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
            with torch.no_grad():
                out = zerodce_net(x)
            enh = out[0].cpu().numpy().transpose(1, 2, 0)
            Image.fromarray((np.clip(enh, 0, 1) * 255).astype(np.uint8)).save(os.path.join(sub, 'ZeroDCE.png'))

        # RefUNet
        if refunet_net is not None:
            low_t = torch.from_numpy(low_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
            ref_t = torch.from_numpy(ref_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
            with torch.no_grad():
                out = refunet_net(low_t, ref_t)
            enh = out[0].cpu().numpy().transpose(1, 2, 0)
            Image.fromarray((np.clip(enh, 0, 1) * 255).astype(np.uint8)).save(os.path.join(sub, 'RefUNet.png'))

        # Ours (EnhanceNet + Reinhard)
        if ours_net is not None:
            low_t = torch.from_numpy(low_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
            ref_t = torch.from_numpy(ref_np).permute(2, 0, 1).unsqueeze(0).float().to(device)
            with torch.no_grad():
                pred = ours_net(low_t, ref_t).clamp(-1, 1)
                res = (pred + 1) / 2
                enh_t = (low_t + res).clamp(0, 1)
            enh = enh_t[0].cpu().numpy().transpose(1, 2, 0)
            enh = reinhard_color_transfer(enh, ref_np)
            Image.fromarray((np.clip(enh, 0, 1) * 255).astype(np.uint8)).save(os.path.join(sub, 'Ours.png'))

        print(f'{low_id}: 已生成 -> {sub}/')

    print(f'\n完成. 输出: {out_dir}/')
    print('  每个 low_id 子目录: low.png, ref.png, Reinhard.png, HistMatch.png, ZeroDCE.png, RefUNet.png, Ours.png')


if __name__ == '__main__':
    main()
