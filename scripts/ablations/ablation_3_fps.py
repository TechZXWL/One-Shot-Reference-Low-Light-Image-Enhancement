#!/usr/bin/env python3
"""消融3: 推理效率 FPS。Ours+Reinhard、Zero-DCE 在 256x256 和 1920x1080 上的推理时间。"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

def main():
    import argparse
    import time
    import torch
    from comparison_methods.Classical.color_transfer import reinhard_color_transfer

    ap = argparse.ArgumentParser()
    ap.add_argument('--ours_ckpt', default='runs/exp_lol/best.pth')
    ap.add_argument('--zerodce_ckpt', default='runs/zerodce_lol/best.pth')
    ap.add_argument('--out', default='results/ablation_3_fps.txt')
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--iters', type=int, default=100)
    args = ap.parse_args()
    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = []
    sizes = [(256, 256), (1080, 1920)]
    ours_ckpt = args.ours_ckpt if os.path.isabs(args.ours_ckpt) else os.path.join(ROOT, args.ours_ckpt)
    zerodce_ckpt = args.zerodce_ckpt if os.path.isabs(args.zerodce_ckpt) else os.path.join(ROOT, args.zerodce_ckpt)

    if os.path.isfile(ours_ckpt):
        from model import EnhanceNet
        net = EnhanceNet().to(device)
        net.load_state_dict(torch.load(ours_ckpt, map_location='cpu'))
        net.eval()
        for h, w in sizes:
            low = torch.rand(1, 3, h, w, device=device)
            ref = torch.rand(1, 3, h, w, device=device)
            for _ in range(args.warmup):
                with torch.no_grad():
                    pred = net(low, ref).clamp(-1, 1)
                    res = (pred + 1) / 2
                    enh = (low + res).clamp(0, 1)
                reinhard_color_transfer(enh[0].cpu().numpy().transpose(1, 2, 0), ref[0].cpu().numpy().transpose(1, 2, 0))
            t0 = time.perf_counter()
            for _ in range(args.iters):
                with torch.no_grad():
                    pred = net(low, ref).clamp(-1, 1)
                    res = (pred + 1) / 2
                    enh = (low + res).clamp(0, 1)
                reinhard_color_transfer(enh[0].cpu().numpy().transpose(1, 2, 0), ref[0].cpu().numpy().transpose(1, 2, 0))
            t1 = time.perf_counter()
            ms = (t1 - t0) / args.iters * 1000
            fps = 1000.0 / ms
            results.append(('Ours+Reinhard', f'{h}x{w}', ms, fps))
            print(f'Ours+Reinhard {h}x{w}: {ms:.2f} ms, {fps:.1f} FPS')

    if os.path.isfile(zerodce_ckpt):
        from comparison_methods.ZeroDCE.model import DCENet
        net = DCENet().to(device)
        net.load_state_dict(torch.load(zerodce_ckpt, map_location='cpu'))
        net.eval()
        for h, w in sizes:
            low = torch.rand(1, 3, h, w, device=device)
            for _ in range(args.warmup):
                with torch.no_grad():
                    net(low)
            t0 = time.perf_counter()
            for _ in range(args.iters):
                with torch.no_grad():
                    net(low)
            t1 = time.perf_counter()
            ms = (t1 - t0) / args.iters * 1000
            fps = 1000.0 / ms
            results.append(('Zero-DCE', f'{h}x{w}', ms, fps))
            print(f'Zero-DCE {h}x{w}: {ms:.2f} ms, {fps:.1f} FPS')

    with open(out_path, 'w') as f:
        f.write('Ablation 3: Inference Efficiency (FPS)\n')
        f.write('=' * 50 + '\n')
        for method, size, ms, fps in results:
            f.write(f'{method:<20} {size:<12} {ms:>12.2f} ms  {fps:>10.1f} FPS\n')
        f.write('\n结论: 实时监控需 25-30 FPS。\n')
    print(f'结果已保存: {out_path}')


if __name__ == '__main__':
    main()
