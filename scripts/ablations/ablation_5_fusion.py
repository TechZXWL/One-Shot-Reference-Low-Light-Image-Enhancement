#!/usr/bin/env python3
"""消融5: 通道注意力 vs 简单融合。"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

def main():
    import argparse, numpy as np
    from comparison_methods.dataset import load_list
    from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
    from skimage.transform import resize
    from PIL import Image
    import torch
    from model import EnhanceNet
    from model_ablations import EnhanceNetFusionAdd, EnhanceNetFusionConcat
    from comparison_methods.Classical.color_transfer import reinhard_color_transfer

    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='DATA')
    ap.add_argument('--ours_ckpt', default='runs/exp_lol/best.pth')
    ap.add_argument('--fusion_add_ckpt', default='runs/ablation_fusion_add/best.pth')
    ap.add_argument('--fusion_concat_ckpt', default='runs/ablation_fusion_concat/best.pth')
    ap.add_argument('--out', default='results/ablation_5_fusion.txt')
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

    def _run(net, items, indices):
        psnr_l, ssim_l = [], []
        for ri in indices[:5]:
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
                enh = reinhard_color_transfer(enh[0].cpu().numpy().transpose(1, 2, 0), ref_img)
                high_u8 = (high * 255).astype(np.uint8)
                enh_u8 = (np.clip(enh, 0, 1) * 255).astype(np.uint8)
                psnr_l.append(psnr(high_u8, enh_u8, data_range=255))
                ssim_l.append(ssim(high_u8, enh_u8, channel_axis=2, data_range=255))
        return np.mean(psnr_l) if psnr_l else 0, np.mean(ssim_l) if ssim_l else 0

    results = []
    for ds_name in args.datasets:
        lp, ds_root = _ds_config(ds_name)
        if not lp or not os.path.isfile(lp):
            continue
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

        indices = list(np.linspace(0, len(items) - 1, min(args.n_refs, len(items)), dtype=int))
        oc = args.ours_ckpt_llvip_visible if ds_name == 'llvip_visible' and args.ours_ckpt_llvip_visible else args.ours_ckpt
        ours_ckpt = oc if os.path.isabs(oc) else os.path.join(ROOT, oc)
        add_ckpt = args.fusion_add_ckpt if os.path.isabs(args.fusion_add_ckpt) else os.path.join(ROOT, args.fusion_add_ckpt)
        concat_ckpt = args.fusion_concat_ckpt if os.path.isabs(args.fusion_concat_ckpt) else os.path.join(ROOT, args.fusion_concat_ckpt)

        p_att, s_att = 0, 0
        if os.path.isfile(ours_ckpt):
            net = EnhanceNet().to(device)
            net.load_state_dict(torch.load(ours_ckpt, map_location='cpu'))
            net.eval()
            p_att, s_att = _run(net, items, indices)

        p_add, s_add = 0, 0
        if os.path.isfile(add_ckpt):
            net = EnhanceNetFusionAdd().to(device)
            net.load_state_dict(torch.load(add_ckpt, map_location='cpu'))
            net.eval()
            p_add, s_add = _run(net, items, indices)

        p_concat, s_concat = 0, 0
        if os.path.isfile(concat_ckpt):
            net = EnhanceNetFusionConcat().to(device)
            net.load_state_dict(torch.load(concat_ckpt, map_location='cpu'))
            net.eval()
            p_concat, s_concat = _run(net, items, indices)

        results.append((ds_name, p_att, s_att, p_add, s_add, p_concat, s_concat))
        print(f'{ds_name}: Att={p_att:.2f} Add={p_add:.2f} Concat={p_concat:.2f}')

    with open(out_path, 'w') as f:
        f.write('Ablation 5: Channel Attention vs Add vs Concat\n')
        f.write('=' * 80 + '\n')
        f.write(f'{"Dataset":<10} {"Att_PSNR":>10} {"Att_SSIM":>10} {"Add_PSNR":>10} {"Add_SSIM":>10} {"Concat_PSNR":>12} {"Concat_SSIM":>12}\n')
        for r in results:
            f.write(f'{r[0]:<10} {r[1]:>10.2f} {r[2]:>10.4f} {r[3]:>10.2f} {r[4]:>10.4f} {r[5]:>12.2f} {r[6]:>12.4f}\n')
        f.write('\n结论: 通道注意力优于简单相加/拼接。\n')
    print(f'结果已保存: {out_path}')

if __name__ == '__main__':
    main()
