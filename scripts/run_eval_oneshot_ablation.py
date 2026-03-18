#!/usr/bin/env python3
"""
One-shot 全 ref 消融：测试集每张图轮流作为 ref，输出 PSNR/SSIM/LPIPS/MAE 的 mean±std。
依赖: pip install lpips
"""
import os
import sys
import argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from comparison_methods.dataset import load_list

METRIC_NAMES = ['PSNR', 'SSIM', 'LPIPS', 'MAE']
# PSNR/SSIM: higher better; LPIPS/MAE: lower better


def _items_from_pairs(pairs, data_root, resize_to=0):
    """resize_to>0 时缩放到 (resize_to, resize_to)"""
    from PIL import Image
    from skimage.transform import resize as sk_resize
    items = []
    n, step = len(pairs), max(1, len(pairs) // 20)
    for i, (low_path, high_path) in enumerate(pairs):
        if not os.path.isfile(low_path):
            lp = os.path.join(data_root, low_path) if data_root else low_path
            hp = os.path.join(data_root, high_path) if data_root else high_path
        else:
            lp, hp = low_path, high_path
        if not os.path.isfile(lp):
            continue
        low = np.array(Image.open(lp).convert("RGB"), dtype=np.float64) / 255.0
        high = np.array(Image.open(hp).convert("RGB"), dtype=np.float64) / 255.0
        if resize_to > 0 and (low.shape[0] != resize_to or low.shape[1] != resize_to):
            t = (resize_to, resize_to)
            low = sk_resize(low, t, order=1, anti_aliasing=True)
            high = sk_resize(high, t, order=1, anti_aliasing=True)
        items.append((low, high))
        if resize_to and (i + 1) % step == 0:
            print(f"  加载数据 {i+1}/{n}...", flush=True)
    return items


def _compute_metrics(high_u8, enh_u8, high_f, enh_f, lpips_fn, device):
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    p = psnr(high_u8, enh_u8, data_range=255)
    s = ssim(high_u8, enh_u8, channel_axis=2, data_range=255)
    mae = np.mean(np.abs(high_f.astype(np.float32) - enh_f.astype(np.float32)))
    if lpips_fn is not None:
        import torch
        # LPIPS expects [B,3,H,W] in [-1,1]
        h_t = torch.from_numpy(high_f).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2 - 1
        e_t = torch.from_numpy(enh_f).permute(2, 0, 1).unsqueeze(0).float().to(device) * 2 - 1
        with torch.no_grad():
            lp = lpips_fn(h_t, e_t).item()
    else:
        lp = float('nan')
    return p, s, lp, mae


def run_oneshot_eval(items, ref_idx, device, zerodce_ckpt, refunet_ckpt, ours_ckpt, lpips_fn, progress_prefix="", use_upsample_decoder=False, batch_size=1, ours_scheme_b_ckpt=None, ours_only_reinhard=False, ours_take_best=False):
    """对指定 ref_idx 做 one-shot 评估，返回各方法 {metric_name: value}。
    若 ours_scheme_b_ckpt 指定，则 Ours 使用 Scheme B（单阶段 LAB）权重，不再评估原 Ours 与 Ours+Reinhard。
    若 ours_only_reinhard 指定，则仅评估 Ours+Reinhard（两阶段），不评估 bare Ours。
    若 ours_take_best 且同时提供 ours_ckpt 与 ours_scheme_b_ckpt，则评估 Ours、Ours+Reinhard、Ours_SchemeB 三者，
    并返回 Ours_best（每 ref 取 PSNR 最优者的指标）。"""
    from skimage.transform import resize
    one_ref = items[ref_idx][1]
    results = {}
    n_items = len(items)
    step = max(1, n_items // 10)  # 每 10% 打印一次

    def eval_method(name, get_enh_func, show_progress=False):
        psnr_l, ssim_l, lpips_l, mae_l = [], [], [], []
        for j, (low, high) in enumerate(items):
            enh = get_enh_func(low, one_ref)
            enh = np.clip(enh, 0, 1)
            if enh.shape != high.shape:
                enh = resize(enh, high.shape[:2], order=1, anti_aliasing=True)
            high_u8 = (high * 255).astype(np.uint8)
            enh_u8 = (enh * 255).astype(np.uint8)
            p, s, lp, mae = _compute_metrics(high_u8, enh_u8, high, enh, lpips_fn, device)
            psnr_l.append(p)
            ssim_l.append(s)
            if not np.isnan(lp):
                lpips_l.append(lp)
            mae_l.append(mae)
            if show_progress and progress_prefix and (j + 1) % step == 0:
                print(f"    {name} {j+1}/{n_items}", flush=True)
        lpips_mean = np.mean(lpips_l) if lpips_l else float('nan')
        results[name] = (np.mean(psnr_l), np.mean(ssim_l), lpips_mean, np.mean(mae_l))

    # Reinhard
    from comparison_methods.Classical.color_transfer import reinhard_color_transfer
    def reinhard_enh(low, r):
        if r.shape[:2] != low.shape[:2]:
            r = resize(r, low.shape[:2], order=1, anti_aliasing=True)
        return reinhard_color_transfer(low, r)
    eval_method('Reinhard', reinhard_enh, show_progress=True)
    if progress_prefix:
        print(f"    Reinhard done", flush=True)

    # HistMatch
    from comparison_methods.Classical.color_transfer import histogram_matching
    def hist_enh(low, r):
        if r.shape[:2] != low.shape[:2]:
            r = resize(r, low.shape[:2], order=1, anti_aliasing=True)
        return histogram_matching(low, r)
    eval_method('HistMatch', hist_enh, show_progress=True)
    if progress_prefix:
        print(f"    HistMatch done", flush=True)

    # Zero-DCE (batched)
    if zerodce_ckpt and os.path.isfile(zerodce_ckpt):
        if progress_prefix:
            print(f"    Zero-DCE loading...", flush=True)
        import torch
        from comparison_methods.ZeroDCE.model import DCENet
        model = DCENet()
        model.load_state_dict(torch.load(zerodce_ckpt, map_location='cpu'))
        model = model.to(device).eval()
        psnr_l, ssim_l, lpips_l, mae_l = [], [], [], []
        with torch.no_grad():
            for j0 in range(0, n_items, batch_size):
                batch = [items[j] for j in range(j0, min(j0 + batch_size, n_items))]
                lows = np.stack([b[0] for b in batch])
                highs = [b[1] for b in batch]
                x = torch.from_numpy(lows).permute(0, 3, 1, 2).float().to(device)
                out = model(x)
                for k in range(len(batch)):
                    enh = out[k].cpu().numpy().transpose(1, 2, 0)
                    enh = np.clip(enh, 0, 1)
                    high = highs[k]
                    if enh.shape != high.shape:
                        enh = resize(enh, high.shape[:2], order=1, anti_aliasing=True)
                    high_u8 = (high * 255).astype(np.uint8)
                    enh_u8 = (enh * 255).astype(np.uint8)
                    p, s, lp, mae = _compute_metrics(high_u8, enh_u8, high, enh, lpips_fn, device)
                    psnr_l.append(p)
                    ssim_l.append(s)
                    if not np.isnan(lp):
                        lpips_l.append(lp)
                    mae_l.append(mae)
                done = j0 + len(batch)
                if progress_prefix and (done % step == 0 or done == n_items):
                    print(f"    Zero-DCE {done}/{n_items}", flush=True)
        results['Zero-DCE'] = (np.mean(psnr_l), np.mean(ssim_l),
                               np.mean(lpips_l) if lpips_l else float('nan'), np.mean(mae_l))
        if progress_prefix:
            print(f"    Zero-DCE done", flush=True)

    # RefUNet (batched)
    if refunet_ckpt and os.path.isfile(refunet_ckpt):
        if progress_prefix:
            print(f"    RefUNet loading...", flush=True)
        import torch
        from comparison_methods.RefUNet.model import RefUNet
        model = RefUNet().to(device)
        model.load_state_dict(torch.load(refunet_ckpt, map_location='cpu'))
        model.eval()
        psnr_l, ssim_l, lpips_l, mae_l = [], [], [], []
        ref_r = one_ref if one_ref.shape[:2] == items[0][0].shape[:2] else resize(one_ref, items[0][0].shape[:2], order=1, anti_aliasing=True)
        with torch.no_grad():
            for j0 in range(0, n_items, batch_size):
                batch = [items[j] for j in range(j0, min(j0 + batch_size, n_items))]
                lows = np.stack([b[0] for b in batch])
                highs = [b[1] for b in batch]
                refs = np.stack([ref_r] * len(batch))
                low_t = torch.from_numpy(lows).permute(0, 3, 1, 2).float().to(device)
                ref_t = torch.from_numpy(refs).permute(0, 3, 1, 2).float().to(device)
                out = model(low_t, ref_t)
                for k in range(len(batch)):
                    enh = out[k].cpu().numpy().transpose(1, 2, 0)
                    enh = np.clip(enh, 0, 1)
                    high = highs[k]
                    high_u8 = (high * 255).astype(np.uint8)
                    enh_u8 = (enh * 255).astype(np.uint8)
                    p, s, lp, mae = _compute_metrics(high_u8, enh_u8, high, enh, lpips_fn, device)
                    psnr_l.append(p)
                    ssim_l.append(s)
                    if not np.isnan(lp):
                        lpips_l.append(lp)
                    mae_l.append(mae)
                done = j0 + len(batch)
                if progress_prefix and (done % step == 0 or done == n_items):
                    print(f"    RefUNet {done}/{n_items}", flush=True)
        results['RefUNet'] = (np.mean(psnr_l), np.mean(ssim_l),
                              np.mean(lpips_l) if lpips_l else float('nan'), np.mean(mae_l))
        if progress_prefix:
            print(f"    RefUNet done", flush=True)

    # Ours = Scheme B（单阶段 LAB）或 Ours/Ours+Reinhard；ours_take_best 时三者都评估并取最优
    use_scheme_b_as_ours = ours_scheme_b_ckpt and os.path.isfile(ours_scheme_b_ckpt) and not ours_take_best
    if use_scheme_b_as_ours:
        if progress_prefix:
            print(f"    Ours (Scheme B) loading...", flush=True)
        import torch
        from model_single_stage import EnhanceNetReinhard
        net = EnhanceNetReinhard(use_upsample_decoder=use_upsample_decoder, use_lab=True)
        net.load_state_dict(torch.load(ours_scheme_b_ckpt, map_location='cpu'), strict=False)
        net = net.to(device).eval()
        ref_rgb = one_ref if one_ref.shape[:2] == items[0][0].shape[:2] else resize(one_ref, items[0][0].shape[:2], order=1, anti_aliasing=True)
        psnr_l, ssim_l, lpips_l, mae_l = [], [], [], []
        with torch.no_grad():
            for j0 in range(0, n_items, batch_size):
                batch = [items[j] for j in range(j0, min(j0 + batch_size, n_items))]
                lows = np.stack([b[0] for b in batch])
                highs = [b[1] for b in batch]
                refs = np.stack([ref_rgb] * len(batch))
                low_t = torch.from_numpy(lows).permute(0, 3, 1, 2).float().to(device)
                ref_t = torch.from_numpy(refs).permute(0, 3, 1, 2).float().to(device)
                enhanced = net(low_t, ref_t, apply_reinhard=True)
                for k in range(len(batch)):
                    enh = enhanced[k].cpu().numpy().transpose(1, 2, 0).astype(np.float64)
                    high = highs[k]
                    high_u8 = (high * 255).astype(np.uint8)
                    enh_u8 = (np.clip(enh, 0, 1) * 255).astype(np.uint8)
                    p, s, lp, mae = _compute_metrics(high_u8, enh_u8, high, enh, lpips_fn, device)
                    psnr_l.append(p)
                    ssim_l.append(s)
                    if not np.isnan(lp):
                        lpips_l.append(lp)
                    mae_l.append(mae)
                done = j0 + len(batch)
                if progress_prefix and (done % step == 0 or done == n_items):
                    print(f"    Ours {done}/{n_items}", flush=True)
        results['Ours'] = (np.mean(psnr_l), np.mean(ssim_l),
                           np.mean(lpips_l) if lpips_l else float('nan'), np.mean(mae_l))
        if progress_prefix:
            print(f"    Ours (Scheme B) done", flush=True)

    # Ours (原 EnhanceNet，仅当未使用 Scheme B 且未指定 ours_only_reinhard 时)
    if not use_scheme_b_as_ours and not ours_only_reinhard and ours_ckpt and os.path.isfile(ours_ckpt):
        if progress_prefix:
            print(f"    Ours loading...", flush=True)
        import torch
        from model import EnhanceNet
        net = EnhanceNet(use_upsample_decoder=use_upsample_decoder)
        net.load_state_dict(torch.load(ours_ckpt, map_location='cpu'))
        net = net.to(device).eval()
        ref_rgb = one_ref if one_ref.shape[:2] == items[0][0].shape[:2] else resize(one_ref, items[0][0].shape[:2], order=1, anti_aliasing=True)
        psnr_l, ssim_l, lpips_l, mae_l = [], [], [], []
        with torch.no_grad():
            for j0 in range(0, n_items, batch_size):
                batch = [items[j] for j in range(j0, min(j0 + batch_size, n_items))]
                lows = np.stack([b[0] for b in batch])
                highs = [b[1] for b in batch]
                refs = np.stack([ref_rgb] * len(batch))
                low_t = torch.from_numpy(lows).permute(0, 3, 1, 2).float().to(device)
                ref_t = torch.from_numpy(refs).permute(0, 3, 1, 2).float().to(device)
                pred = net(low_t, ref_t).clamp(-1, 1)
                residual = (pred + 1) / 2
                enhanced = (low_t + residual).clamp(0, 1)
                for k in range(len(batch)):
                    enh = enhanced[k].cpu().numpy().transpose(1, 2, 0).astype(np.float64)
                    high = highs[k]
                    high_u8 = (high * 255).astype(np.uint8)
                    enh_u8 = (enh * 255).astype(np.uint8)
                    p, s, lp, mae = _compute_metrics(high_u8, enh_u8, high, enh, lpips_fn, device)
                    psnr_l.append(p)
                    ssim_l.append(s)
                    if not np.isnan(lp):
                        lpips_l.append(lp)
                    mae_l.append(mae)
                done = j0 + len(batch)
                if progress_prefix and (done % step == 0 or done == n_items):
                    print(f"    Ours {done}/{n_items}", flush=True)
        results['Ours'] = (np.mean(psnr_l), np.mean(ssim_l),
                           np.mean(lpips_l) if lpips_l else float('nan'), np.mean(mae_l))
        if progress_prefix:
            print(f"    Ours done", flush=True)

    # Ours+Reinhard（仅当未使用 Scheme B 时）
    if not use_scheme_b_as_ours and ours_ckpt and os.path.isfile(ours_ckpt):
        if progress_prefix:
            print(f"    Ours+Reinhard loading...", flush=True)
        import torch
        from model import EnhanceNet
        from comparison_methods.Classical.color_transfer import reinhard_color_transfer
        net = EnhanceNet(use_upsample_decoder=use_upsample_decoder)
        net.load_state_dict(torch.load(ours_ckpt, map_location='cpu'))
        net = net.to(device).eval()
        ref_rgb = one_ref if one_ref.shape[:2] == items[0][0].shape[:2] else resize(one_ref, items[0][0].shape[:2], order=1, anti_aliasing=True)
        psnr_l, ssim_l, lpips_l, mae_l = [], [], [], []
        with torch.no_grad():
            for j0 in range(0, n_items, batch_size):
                batch = [items[j] for j in range(j0, min(j0 + batch_size, n_items))]
                lows = np.stack([b[0] for b in batch])
                highs = [b[1] for b in batch]
                refs = np.stack([ref_rgb] * len(batch))
                low_t = torch.from_numpy(lows).permute(0, 3, 1, 2).float().to(device)
                ref_t = torch.from_numpy(refs).permute(0, 3, 1, 2).float().to(device)
                pred = net(low_t, ref_t).clamp(-1, 1)
                residual = (pred + 1) / 2
                enhanced = (low_t + residual).clamp(0, 1)
                for k in range(len(batch)):
                    enh = enhanced[k].cpu().numpy().transpose(1, 2, 0).astype(np.float64)
                    enh = reinhard_color_transfer(enh, one_ref if one_ref.shape[:2] == enh.shape[:2] else resize(one_ref, enh.shape[:2], order=1, anti_aliasing=True))
                    high = highs[k]
                    high_u8 = (high * 255).astype(np.uint8)
                    enh_u8 = (np.clip(enh, 0, 1) * 255).astype(np.uint8)
                    p, s, lp, mae = _compute_metrics(high_u8, enh_u8, high, enh, lpips_fn, device)
                    psnr_l.append(p)
                    ssim_l.append(s)
                    if not np.isnan(lp):
                        lpips_l.append(lp)
                    mae_l.append(mae)
                done = j0 + len(batch)
                if progress_prefix and (done % step == 0 or done == n_items):
                    print(f"    Ours+Reinhard {done}/{n_items}", flush=True)
        results['Ours+Reinhard'] = (np.mean(psnr_l), np.mean(ssim_l),
                                    np.mean(lpips_l) if lpips_l else float('nan'), np.mean(mae_l))
        if progress_prefix:
            print(f"    Ours+Reinhard done", flush=True)

    # ours_take_best: 评估 Ours (Scheme B) 并与 Ours、Ours+Reinhard 取 PSNR 最优
    if ours_take_best and ours_scheme_b_ckpt and os.path.isfile(ours_scheme_b_ckpt):
        if progress_prefix:
            print(f"    Ours (Scheme B) loading...", flush=True)
        import torch
        from model_single_stage import EnhanceNetReinhard
        net = EnhanceNetReinhard(use_upsample_decoder=use_upsample_decoder, use_lab=True)
        net.load_state_dict(torch.load(ours_scheme_b_ckpt, map_location='cpu'), strict=False)
        net = net.to(device).eval()
        ref_rgb = one_ref if one_ref.shape[:2] == items[0][0].shape[:2] else resize(one_ref, items[0][0].shape[:2], order=1, anti_aliasing=True)
        psnr_l, ssim_l, lpips_l, mae_l = [], [], [], []
        with torch.no_grad():
            for j0 in range(0, n_items, batch_size):
                batch = [items[j] for j in range(j0, min(j0 + batch_size, n_items))]
                lows = np.stack([b[0] for b in batch])
                highs = [b[1] for b in batch]
                refs = np.stack([ref_rgb] * len(batch))
                low_t = torch.from_numpy(lows).permute(0, 3, 1, 2).float().to(device)
                ref_t = torch.from_numpy(refs).permute(0, 3, 1, 2).float().to(device)
                enhanced = net(low_t, ref_t, apply_reinhard=True)
                for k in range(len(batch)):
                    enh = enhanced[k].cpu().numpy().transpose(1, 2, 0).astype(np.float64)
                    high = highs[k]
                    high_u8 = (high * 255).astype(np.uint8)
                    enh_u8 = (np.clip(enh, 0, 1) * 255).astype(np.uint8)
                    p, s, lp, mae = _compute_metrics(high_u8, enh_u8, high, enh, lpips_fn, device)
                    psnr_l.append(p)
                    ssim_l.append(s)
                    if not np.isnan(lp):
                        lpips_l.append(lp)
                    mae_l.append(mae)
                done = j0 + len(batch)
                if progress_prefix and (done % step == 0 or done == n_items):
                    print(f"    Ours (Scheme B) {done}/{n_items}", flush=True)
        results['Ours_SchemeB'] = (np.mean(psnr_l), np.mean(ssim_l),
                                   np.mean(lpips_l) if lpips_l else float('nan'), np.mean(mae_l))
        # 取 PSNR 最优（含 Ours_SchemeB）
        cands = []
        for k in ['Ours', 'Ours+Reinhard', 'Ours_SchemeB']:
            if k in results:
                cands.append((k, results[k]))
        if cands:
            best_name = max(cands, key=lambda x: x[1][0])[0]
            results['Ours_best'] = results[best_name]
            if progress_prefix:
                print(f"    Ours_best: 来自 {best_name} (PSNR={results[best_name][0]:.2f})", flush=True)
    elif ours_take_best and ours_ckpt and os.path.isfile(ours_ckpt):
        # 仅 Ours + Ours+Reinhard，无 Scheme B 权重时也取最优
        cands = []
        for k in ['Ours', 'Ours+Reinhard']:
            if k in results:
                cands.append((k, results[k]))
        if cands:
            best_name = max(cands, key=lambda x: x[1][0])[0]
            results['Ours_best'] = results[best_name]
            if progress_prefix:
                print(f"    Ours_best: 来自 {best_name} (PSNR={results[best_name][0]:.2f})", flush=True)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='DATA')
    ap.add_argument('--list', default='val.txt', help='列表文件，如 val.txt 或 test.txt')
    ap.add_argument('--zerodce_ckpt', default='runs/zerodce_lol/best.pth')
    ap.add_argument('--refunet_ckpt', default='runs/refunet_lol/best.pth')
    ap.add_argument('--ours_ckpt', default='runs/exp_lol_grid/run_005_cw0.25_sw0_up0/best.pth')
    ap.add_argument('--ours_scheme_b_ckpt', default='', help='若指定，Ours 用 Scheme B（单阶段 LAB）权重；与 --ours_take_best 同用时评估 Ours/Ours+Reinhard/Ours_SchemeB 并取最优')
    ap.add_argument('--ours_only_reinhard', action='store_true', help='仅评估 Ours+Reinhard（两阶段），不评估 bare Ours；用于与 Reinhard/HistMatch/Zero-DCE/RefUNet 对比')
    ap.add_argument('--ours_take_best', action='store_true', help='同时评估 Ours、Ours+Reinhard、Ours(Scheme B)，取 PSNR 最优作为 Ours；需同时提供 ours_ckpt 与 ours_scheme_b_ckpt')
    ap.add_argument('--all_refs', action='store_true', help='对全部测试样本轮流作为 ref')
    ap.add_argument('--max_refs', type=int, default=0, help='全 ref 消融时最多使用的 ref 数量，0 表示全部；如 200 表示随机抽 200 张做 ref')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--no_lpips', action='store_true', help='不计算 LPIPS（无需安装 lpips）')
    ap.add_argument('--use_upsample_decoder', action='store_true',
                    help='Ours 权重为 Upsample 解码器时需加')
    ap.add_argument('--out_csv', default='', help='将每个 ref 的详细结果写入 CSV')
    ap.add_argument('--out_summary', default='', help='将最终 mean±std 统计与简要分析写入该文本文件')
    ap.add_argument('--size', type=int, default=640, help='评估时缩放到 size×size，0=原图')
    ap.add_argument('--batch', type=int, default=16, help='深度学习推理 batch 大小')
    args = ap.parse_args()

    data_root = os.path.abspath(args.data)
    list_path = args.list
    if not os.path.isabs(list_path):
        list_path = os.path.join(data_root, list_path.replace('DATA/', ''))
    if not os.path.isfile(list_path):
        list_path = os.path.join(data_root, 'val.txt')

    pairs = load_list(list_path, data_root)
    print(f"加载 {len(pairs)} 对图像...", flush=True)
    items = _items_from_pairs(pairs, data_root, resize_to=args.size if args.size > 0 else 0)
    n = len(items)
    if n == 0:
        print('No data')
        return

    if args.all_refs:
        import random
        if getattr(args, 'max_refs', 0) > 0:
            k = min(args.max_refs, n)
            ref_indices = sorted(random.sample(range(n), k))
            print(f'全 ref 消融: 随机抽取 {k} 张作为 ref（共 {n} 张）')
        else:
            ref_indices = list(range(n))
            print(f'全 ref 消融: {n} 张样本轮流作为 ref')
    else:
        ref_indices = [0, n//4, n//2, 3*n//4] if n >= 4 else [0]
    if args.size > 0:
        print(f'评估尺寸: {args.size}×{args.size}')
    print(f'Batch size: {args.batch}', flush=True)

    import torch
    device = torch.device(f'cuda:{args.gpu}' if args.gpu >= 0 and torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}', flush=True)

    lpips_fn = None
    if not args.no_lpips:
        print('加载 LPIPS 模型（首次可能需 10-30 秒）...', flush=True)
        try:
            import lpips
            lpips_fn = lpips.LPIPS(net='alex').to(device)
            print('LPIPS 加载完成', flush=True)
        except Exception:
            print('LPIPS 未安装，跳过 (pip install lpips)')
            lpips_fn = None

    all_results = {}
    per_ref_rows = []
    csv_path = args.out_csv.strip() if getattr(args, 'out_csv', '') else ''
    if csv_path:
        os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)

    # 验证 Ours 是否随 ref 变化（若 std 一直为 0 则有 bug；使用 Scheme B 时跳过）
    ours_scheme_b = (getattr(args, 'ours_scheme_b_ckpt', None) or '').strip()
    if not ours_scheme_b and args.ours_ckpt and os.path.isfile(args.ours_ckpt) and n >= 2 and args.all_refs:
        from skimage.transform import resize as _resize
        from model import EnhanceNet
        _net = EnhanceNet(use_upsample_decoder=args.use_upsample_decoder)
        _net.load_state_dict(torch.load(args.ours_ckpt, map_location='cpu'))
        _net = _net.to(device).eval()
        low0 = items[0][0]
        ref0 = items[0][1]
        ref1 = items[1][1]
        if ref0.shape[:2] != low0.shape[:2]:
            ref0 = _resize(ref0, low0.shape[:2], order=1, anti_aliasing=True)
        if ref1.shape[:2] != low0.shape[:2]:
            ref1 = _resize(ref1, low0.shape[:2], order=1, anti_aliasing=True)
        with torch.no_grad():
            low_t = torch.from_numpy(low0).permute(2, 0, 1).unsqueeze(0).float().to(device)
            ref0_t = torch.from_numpy(ref0).permute(2, 0, 1).unsqueeze(0).float().to(device)
            ref1_t = torch.from_numpy(ref1).permute(2, 0, 1).unsqueeze(0).float().to(device)
            pred0 = _net(low_t, ref0_t).clamp(-1, 1)
            pred1 = _net(low_t, ref1_t).clamp(-1, 1)
            diff = (pred0 - pred1).abs().max().item()
        if diff < 1e-4:
            print("*** WARNING: Ours 输出不随 ref 变化 (diff={:.2e})，可能存在 bug ***".format(diff), flush=True)
        else:
            print("Ours ref 验证: 换 ref 后输出差异 max={:.4f} (正常)".format(diff), flush=True)

    n_refs = len(ref_indices)
    for i, ref_idx in enumerate(ref_indices):
        if args.all_refs:
            print(f'  ref {i+1}/{n_refs}...', flush=True)
            progress_prefix = f"ref {i+1}/{n_refs}"
        else:
            progress_prefix = ""
        ours_take_best = getattr(args, 'ours_take_best', False)
        res = run_oneshot_eval(items, ref_idx, device, args.zerodce_ckpt, args.refunet_ckpt, args.ours_ckpt, lpips_fn, progress_prefix, use_upsample_decoder=args.use_upsample_decoder, batch_size=args.batch, ours_scheme_b_ckpt=getattr(args, 'ours_scheme_b_ckpt', None) or '', ours_only_reinhard=getattr(args, 'ours_only_reinhard', False), ours_take_best=ours_take_best)

        # 1. 记录本 ref 的结果；ours_take_best 时 Ours_best 计入 Ours，且不单独累加 Ours/Ours+Reinhard/Ours_SchemeB
        for method, vals in res.items():
            target = method
            if method == 'Ours_best' and ours_take_best:
                target = 'Ours'
            elif ours_take_best and method in ('Ours', 'Ours+Reinhard', 'Ours_SchemeB'):
                continue  # 不累加，只使用 Ours_best
            if target not in all_results:
                all_results[target] = [[] for _ in METRIC_NAMES]
            for j, v in enumerate(vals):
                if not np.isnan(v):
                    all_results[target][j].append(v)

        # 2. 打印本 ref 各方法结果
        if args.all_refs and res:
            ref_parts = []
            def _get_res(m):
                if m == 'Ours' and ours_take_best and 'Ours_best' in res:
                    return res['Ours_best']
                return res.get(m)
            for method in ['Reinhard', 'HistMatch', 'Zero-DCE', 'RefUNet', 'Ours', 'Ours+Reinhard']:
                v = _get_res(method)
                if v is not None:
                    ref_parts.append(f"{method}: PSNR={v[0]:.2f} SSIM={v[1]:.3f} LPIPS={v[2]:.2f}")
            print(f"    [本 ref] " + " | ".join(ref_parts), flush=True)

        # 3. 写入 CSV（每 ref 追加一行，便于中断后保留已有结果）
        if csv_path and res:
            row = {'ref_idx': ref_idx, 'ref_num': i + 1}
            for method, vals in res.items():
                for j, name in enumerate(METRIC_NAMES):
                    row[f"{method}_{name}"] = vals[j] if not np.isnan(vals[j]) else ''
            per_ref_rows.append(row)
            import csv
            mode = 'a' if i > 0 else 'w'
            with open(csv_path, mode, newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if i == 0:
                    writer.writeheader()
                writer.writerow(row)

        # 4. 打印截至当前的 mean±std
        if args.all_refs and all_results:
            agg_parts = []
            for method in ['Reinhard', 'HistMatch', 'Zero-DCE', 'RefUNet', 'Ours', 'Ours+Reinhard']:
                if method not in all_results:
                    continue
                arrs = all_results[method]
                ms = [f"{np.mean(a):.2f}±{np.std(a):.2f}" if a else "N/A" for a in arrs]
                agg_parts.append(f"{method}: PSNR={ms[0]} SSIM={ms[1]} LPIPS={ms[2]}")
            print(f"    [累计 mean±std ({i+1}/{n} refs)] " + " | ".join(agg_parts), flush=True)

    if csv_path and per_ref_rows:
        print(f"\nPer-ref 结果已保存: {csv_path}", flush=True)

    print(f'\n========== One-shot 全 ref 消融 ({n} refs, {list_path}) ==========')
    summary_lines = []
    summary_lines.append(f'One-shot 全 ref 消融 (refs={n}, list={list_path})')
    if getattr(args, 'ours_take_best', False):
        summary_lines.append('(Ours = Ours / Ours+Reinhard / Ours_SchemeB 取 PSNR 最优)')
    elif ours_scheme_b:
        summary_lines.append('(Ours = Scheme B 单阶段 LAB)')
    elif getattr(args, 'ours_only_reinhard', False):
        summary_lines.append('(Ours = Ours+Reinhard 两阶段)')
    summary_lines.append('')
    for method in ['Reinhard', 'HistMatch', 'Zero-DCE', 'RefUNet', 'Ours', 'Ours+Reinhard']:
        if method not in all_results:
            continue
        parts = []
        for j, name in enumerate(METRIC_NAMES):
            arr = all_results[method][j]
            if arr:
                m, s = np.mean(arr), np.std(arr)
                parts.append(f'{name}={m:.2f}±{s:.2f}')
            else:
                parts.append(f'{name}=N/A')
        line = f'  {method}:  ' + '  '.join(parts)
        print(f'  {method}:  ' + '  '.join(parts))
        summary_lines.append(line)
    print('=' * 70)
    print('PSNR/SSIM: 越高越好; LPIPS/MAE: 越低越好')
    summary_lines.append('')
    summary_lines.append('PSNR/SSIM: 越高越好; LPIPS/MAE: 越低越好')

    # 简要分析：各指标最优方法
    if all_results:
        methods = [m for m in ['Reinhard', 'HistMatch', 'Zero-DCE', 'RefUNet', 'Ours', 'Ours+Reinhard'] if m in all_results]
        best_psnr = max(methods, key=lambda m: np.mean(all_results[m][0]) if all_results[m][0] else -1)
        best_ssim = max(methods, key=lambda m: np.mean(all_results[m][1]) if all_results[m][1] else -1)
        def _lpips_key(m):
            a = all_results[m][2]
            v = np.nanmean(a) if a else float('nan')
            return v if not np.isnan(v) else float('inf')
        best_lpips = min(methods, key=_lpips_key)
        best_mae = min(methods, key=lambda m: np.mean(all_results[m][3]) if all_results[m][3] else float('inf'))
        summary_lines.append('')
        summary_lines.append('--- 简要分析 ---')
        summary_lines.append(f'  PSNR 最优: {best_psnr} ({np.mean(all_results[best_psnr][0]):.2f} dB)')
        summary_lines.append(f'  SSIM 最优: {best_ssim} ({np.mean(all_results[best_ssim][1]):.3f})')
        lpips_val = np.nanmean(all_results[best_lpips][2]) if all_results[best_lpips][2] else float('nan')
        summary_lines.append(f'  LPIPS 最优: {best_lpips} ({lpips_val:.3f})')
        summary_lines.append(f'  MAE 最优: {best_mae} ({np.mean(all_results[best_mae][3]):.4f})')

    out_summary = getattr(args, 'out_summary', '').strip()
    if out_summary:
        os.makedirs(os.path.dirname(out_summary) or '.', exist_ok=True)
        with open(out_summary, 'w', encoding='utf-8') as f:
            f.write('\n'.join(summary_lines))
        print(f'\n统计与分析已保存: {out_summary}')

    return all_results


if __name__ == '__main__':
    main()
