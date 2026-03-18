#!/usr/bin/env python3
"""
生成 LOL-v2 的列表文件，格式与 LOL 一致：每行 low_path high_path ref_path（路径相对 root）
支持 train/val 划分，用于训练与 one-shot 测试。
LOL-v2 常见结构: low/ high/ | train/low train/high | eval/low eval/high | real/train/low 等
用法:
  python scripts/prepare_lolv2_list.py --root DATA_LOLv2 --all
  python scripts/prepare_lolv2_list.py --root DATA_LOLv2 --split test --out DATA_LOLv2/test.txt
"""
import os
import argparse
import random


# 多种 LOL-v2 目录布局：(low 相对路径, high 相对路径)，支持 stage1/Our_low 等
_CANDIDATES_TRAIN = [
    ('train/low', 'train/high'),
    ('our1260/low', 'our1260/high'),
    ('real/train/low', 'real/train/high'),
    ('low', 'high'),
    ('Our_low', 'Our_normal'),
    ('stage1/Our_low', 'stage1/Our_normal'),
    ('stage2-LOL/Our_low', 'stage2-LOL/Our_normal'),
]
_CANDIDATES_VAL = [
    ('eval/low', 'eval/high'),
    ('test/low', 'test/high'),
    ('real/eval/low', 'real/eval/high'),
    ('Our_low_test', 'Our_normal_test'),
    ('stage1/Our_low_test', 'stage1/Our_normal_test'),
    ('stage2-LOL/Our_low_test', 'stage2-LOL/Our_normal_test'),
]
_CANDIDATES_SINGLE = [
    ('low', 'high'),
    ('Our_low', 'Our_normal'),
    ('stage1/Our_low', 'stage1/Our_normal'),
    ('stage2-LOL/Our_low', 'stage2-LOL/Our_normal'),
    ('train/low', 'train/high'),
    ('eval/low', 'eval/high'),
    ('test/low', 'test/high'),
]


def _find_pair(root, candidates_list):
    """在 root 下依次尝试候选 (low_rel, high_rel)，返回 (low_dir, high_dir) 或 None。"""
    root = os.path.abspath(root)
    for low_rel, high_rel in candidates_list:
        low_d = os.path.join(root, low_rel)
        high_d = os.path.join(root, high_rel)
        if os.path.isdir(low_d) and os.path.isdir(high_d):
            return low_d, high_d
    return None


def _natural_key(name):
    """提取文件名中的数字用于排序，便于 low00001 与 normal00001 按序配对。"""
    import re
    m = re.search(r'(\d+)', name)
    return (0, name) if not m else (int(m.group(1)), name)


def collect_pairs(low_d, high_d, root, pair_by_order=False):
    """
    收集 (low_path, high_path) 对。若 pair_by_order=True，按文件名中数字排序后按位配对
    （适用于 Our_low/low00001.png 与 Our_normal/normal00001.png 不同名但同序）。
    """
    low_names = sorted([f for f in os.listdir(low_d) if f.lower().endswith(('.png', '.jpg', '.jpeg'))], key=_natural_key)
    high_names = sorted([f for f in os.listdir(high_d) if f.lower().endswith(('.png', '.jpg', '.jpeg'))], key=_natural_key)
    pairs = []
    if pair_by_order:
        for i, ln in enumerate(low_names):
            if i >= len(high_names):
                break
            hn = high_names[i]
            lp = os.path.relpath(os.path.join(low_d, ln), root).replace(os.sep, '/')
            hp = os.path.relpath(os.path.join(high_d, hn), root).replace(os.sep, '/')
            pairs.append((lp, hp))
    else:
        low_set = set(low_names)
        for hn in high_names:
            if hn in low_set:
                lp = os.path.relpath(os.path.join(low_d, hn), root).replace(os.sep, '/')
                hp = os.path.relpath(os.path.join(high_d, hn), root).replace(os.sep, '/')
                pairs.append((lp, hp))
    return pairs


def write_list(path, pairs):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        for lp, hp in pairs:
            f.write(f'{lp} {hp} {hp}\n')
    return len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='LOL-v2 根目录')
    ap.add_argument('--split', default='eval', help='单列表时 split 名: train / eval / test')
    ap.add_argument('--out', default=None, help='单列表输出路径')
    ap.add_argument('--all', action='store_true',
                    help='生成 train_lolv2.txt 与 val_lolv2.txt（尝试 train/eval 或 80/20 划分）')
    ap.add_argument('--val_ratio', type=float, default=0.15, help='--all 且仅单 split 时 val 比例')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    root = os.path.abspath(args.root)

    if args.all:
        train_pair = _find_pair(root, _CANDIDATES_TRAIN)
        val_pair = _find_pair(root, _CANDIDATES_VAL)
        if train_pair and val_pair:
            train_low, train_high = train_pair
            val_low, val_high = val_pair
            train_pairs = collect_pairs(train_low, train_high, root)
            if not train_pairs:
                train_pairs = collect_pairs(train_low, train_high, root, pair_by_order=True)
            val_pairs = collect_pairs(val_low, val_high, root)
            if not val_pairs:
                val_pairs = collect_pairs(val_low, val_high, root, pair_by_order=True)
            print(f'找到 train 与 val 目录: train {len(train_pairs)} 对, val {len(val_pairs)} 对')
        else:
            single = _find_pair(root, _CANDIDATES_SINGLE)
            if not single:
                print('无法定位 LOL-v2 目录。请保证存在 low/high 或 Our_low/Our_normal 或 stage1/Our_low 等')
                return
            low_d, high_d = single
            all_pairs = collect_pairs(low_d, high_d, root)
            if not all_pairs:
                all_pairs = collect_pairs(low_d, high_d, root, pair_by_order=True)
            n = len(all_pairs)
            if n == 0:
                print('未找到图像对')
                return
            random.seed(args.seed)
            random.shuffle(all_pairs)
            n_val = max(1, int(n * args.val_ratio))
            val_pairs = all_pairs[:n_val]
            train_pairs = all_pairs[n_val:]
            print(f'单 split 按 {args.val_ratio*100:.0f}% 划分: train {len(train_pairs)} 对, val {len(val_pairs)} 对')

        train_path = os.path.join(root, 'train_lolv2.txt')
        val_path = os.path.join(root, 'val_lolv2.txt')
        write_list(train_path, train_pairs)
        write_list(val_path, val_pairs)
        print(f'Wrote {train_path} ({len(train_pairs)} pairs), {val_path} ({len(val_pairs)} pairs)')
        return

    pair = _find_pair(root, _CANDIDATES_SINGLE + _CANDIDATES_VAL)
    if not pair:
        print('无法定位 LOL-v2 目录。请保证存在 low/high 或 Our_low/Our_normal 或 stage1/ 等')
        return
    low_d, high_d = pair
    pairs = collect_pairs(low_d, high_d, root)
    if not pairs:
        pairs = collect_pairs(low_d, high_d, root, pair_by_order=True)
    out_path = args.out or os.path.join(root, f'{args.split}.txt')
    n = write_list(out_path, pairs)
    print(f'Wrote {n} pairs to {out_path}')


if __name__ == '__main__':
    main()
