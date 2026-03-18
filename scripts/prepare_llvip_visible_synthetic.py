#!/usr/bin/env python3
"""
从 LLVIP visible 合成同模态数据：low = darken(visible)，gt = visible
生成 train_llvip_visible.txt / val_llvip_visible.txt，格式：low_path ref_path gt_path
用法: python scripts/prepare_llvip_visible_synthetic.py --root DATA --out_dir DATA
      python scripts/prepare_llvip_visible_synthetic.py --root DATA --out_dir DATA --gamma 2.5
      缩小 10 倍: python scripts/prepare_llvip_visible_synthetic.py --root DATA --out_dir DATA --scale 0.1
"""
import os
import argparse
import cv2
import numpy as np


def find_llvip_root(root):
    """查找 LLVIP 数据所在路径"""
    root = os.path.abspath(root)
    candidates = [
        'downloads/OpenDataLab___LLVIP/raw/LLVIP/LLVIP',
        'OpenDataLab___LLVIP/raw/LLVIP/LLVIP',
    ]
    for cand in candidates:
        vis_train = os.path.join(root, cand, 'visible', 'train')
        if os.path.isdir(vis_train):
            return cand
    raw = os.path.join(root, 'raw')
    if os.path.isdir(raw):
        for name in os.listdir(raw):
            if 'LLVIP' in name.upper():
                sub = os.path.join(raw, name)
                if os.path.isdir(sub):
                    for sub2 in os.listdir(sub):
                        vis_t = os.path.join(sub, sub2, 'visible', 'train')
                        if os.path.isdir(vis_t):
                            return os.path.relpath(os.path.join(sub, sub2), root).replace(os.sep, '/')
    return None


def collect_visible_pairs(root, rel_base):
    """收集 visible 路径：(vis_path,) 按 train/test 分组"""
    vis_train = os.path.join(root, rel_base, 'visible', 'train')
    vis_test = os.path.join(root, rel_base, 'visible', 'test')
    pairs_train, pairs_test = [], []
    for vis_d, out in [(vis_train, pairs_train), (vis_test, pairs_test)]:
        if not os.path.isdir(vis_d):
            continue
        split = os.path.basename(vis_d)
        for fn in sorted(os.listdir(vis_d)):
            if not fn.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            vis_path = os.path.join(rel_base, 'visible', split, fn).replace(os.sep, '/')
            vis_full = os.path.join(root, vis_path)
            if os.path.isfile(vis_full):
                out.append((vis_path, split, fn))
    return pairs_train, pairs_test


def darken(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """gamma 暗化：gamma>1 变暗，值域 [0,1]"""
    img = np.clip(img.astype(np.float32) / 255.0, 0, 1)
    out = np.power(img, gamma)
    return (np.clip(out * 255, 0, 255)).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='DATA', help='DATA 根目录')
    ap.add_argument('--out_dir', default=None, help='输出目录，默认与 root 相同')
    ap.add_argument('--gamma', type=float, default=2.5, help='暗化 gamma，>1 变暗，默认 2.5')
    ap.add_argument('--scale', type=float, default=1.0, help='数据规模缩放，0.1 表示取 10% 样本（约 1200 train / 346 val）')
    ap.add_argument('--low_subdir', default='llvip_visible_synthetic/low',
                    help='暗图输出子目录，相对于 out_dir')
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    out_dir = os.path.abspath(args.out_dir or root)
    low_base = os.path.join(out_dir, args.low_subdir)
    gamma = args.gamma

    rel_base = find_llvip_root(root)
    if rel_base is None:
        od = os.path.join(root, 'downloads', 'OpenDataLab___LLVIP', 'raw')
        if os.path.isdir(od):
            for item in os.listdir(od):
                if item == 'LLVIP':
                    p = os.path.join(od, item, 'LLVIP')
                    if os.path.isdir(os.path.join(p, 'visible', 'train')):
                        rel_base = 'downloads/OpenDataLab___LLVIP/raw/LLVIP/LLVIP'
                        break
                    break
        if rel_base is None:
            rel_base = 'downloads/OpenDataLab___LLVIP/raw/LLVIP/LLVIP'

    pairs_train, pairs_test = collect_visible_pairs(root, rel_base)
    if not pairs_train and not pairs_test:
        print('未找到 LLVIP visible 数据，请检查 root 路径。')
        return

    import random
    scale = max(0.01, min(1.0, args.scale))
    if scale < 1.0:
        n_train = max(1, int(len(pairs_train) * scale))
        n_test = max(1, int(len(pairs_test) * scale))
        random.seed(42)
        pairs_train = sorted(random.sample(pairs_train, n_train), key=lambda x: x[2])
        pairs_test = sorted(random.sample(pairs_test, n_test), key=lambda x: x[2])
        print(f'规模缩放 scale={scale}: train {n_train} / val {n_test}')

    def process_split(pairs, split_name):
        rows = []
        for vis_path, split, fn in pairs:
            vis_full = os.path.join(root, vis_path)
            img = cv2.imread(vis_full)
            if img is None:
                continue
            low_img = darken(img, gamma)
            low_rel = os.path.join(args.low_subdir, split, fn).replace(os.sep, '/')
            low_full = os.path.join(out_dir, low_rel)
            os.makedirs(os.path.dirname(low_full), exist_ok=True)
            cv2.imwrite(low_full, low_img)
            rows.append((low_rel, vis_path, vis_path))
        return rows

    train_rows = process_split(pairs_train, 'train')
    val_rows = process_split(pairs_test, 'test')

    train_list = os.path.join(out_dir, 'train_llvip_visible.txt')
    val_list = os.path.join(out_dir, 'val_llvip_visible.txt')
    with open(train_list, 'w') as f:
        for low_r, ref_r, gt_r in train_rows:
            f.write(f'{low_r} {ref_r} {gt_r}\n')
    with open(val_list, 'w') as f:
        for low_r, ref_r, gt_r in val_rows:
            f.write(f'{low_r} {ref_r} {gt_r}\n')

    print(f'gamma={gamma} 暗化完成')
    print(f'  暗图输出: {low_base}/')
    print(f'  train_llvip_visible.txt: {len(train_rows)} 对')
    print(f'  val_llvip_visible.txt: {len(val_rows)} 对')
    print('训练/测试时使用 --data <out_dir> --list_suffix _llvip_visible（需在 data_root 下有 train_llvip_visible.txt / val_llvip_visible.txt）')


if __name__ == '__main__':
    main()
