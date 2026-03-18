#!/usr/bin/env python3
"""
生成 VE-LOL 的列表文件，格式与 LOL 一致：每行 low_path high_path（路径相对 root）
支持 VE-LOL-L-Cap-Full、VE-LOL-L-Syn 等结构：Low_train/Normal_train、Low_test/Normal_test
用法: python scripts/prepare_velol_list.py --root DATA/downloads/VE_LOL --all
      python scripts/prepare_velol_list.py --root DATA/downloads/VE_LOL --split test --out test.txt
"""
import os
import argparse
import re


# VE-LOL 目录结构候选：(low_dir, high_dir)，low 与 high 通过 low00XXX.png <-> normal00XXX.png 配对
_CANDIDATES = [
    # VE-LOL-L-Cap-Full
    ('VE-LOL-L-Cap-Full/VE-LOL-L-Cap-Low_train', 'VE-LOL-L-Cap-Full/VE-LOL-L-Cap-Normal_train'),
    ('VE-LOL-L-Cap-Full/VE-LOL-L-Cap-Low_test', 'VE-LOL-L-Cap-Full/VE-LOL-L-Cap-Normal_test'),
    # VE-LOL-L-Syn
    ('VE-LOL-L-Syn/VE-LOL-L-Syn-Low_train', 'VE-LOL-L-Syn/VE-LOL-L-Syn-Normal_train'),
    ('VE-LOL-L-Syn/VE-LOL-L-Syn-Low_test', 'VE-LOL-L-Syn/VE-LOL-L-Syn-Normal_test'),
    # 传统结构
    ('low', 'high'),
    ('train/low', 'train/high'),
    ('test/low', 'test/high'),
    ('eval/low', 'eval/high'),
    ('VE-LOL-H/low', 'VE-LOL-H/high'),
    ('VE-LOL-L/low', 'VE-LOL-L/high'),
]


def _low_to_high_name(low_name):
    """low00690.png -> normal00690.png"""
    if low_name.lower().startswith('low'):
        return 'normal' + low_name[3:]
    return low_name.replace('low', 'normal', 1)


def collect_pairs(low_d, high_d, root):
    """收集 (low_path, high_path) 对，low 与 high 按文件名配对（low00XXX <-> normal00XXX）"""
    low_d = os.path.join(root, low_d) if not os.path.isabs(low_d) else low_d
    high_d = os.path.join(root, high_d) if not os.path.isabs(high_d) else high_d
    if not os.path.isdir(low_d) or not os.path.isdir(high_d):
        return []
    low_files = sorted([f for f in os.listdir(low_d) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    pairs = []
    for lf in low_files:
        hf = _low_to_high_name(lf)
        hp = os.path.join(high_d, hf)
        if os.path.isfile(hp):
            lp_rel = os.path.relpath(os.path.join(low_d, lf), root).replace(os.sep, '/')
            hp_rel = os.path.relpath(hp, root).replace(os.sep, '/')
            pairs.append((lp_rel, hp_rel))
    return pairs


def find_and_collect(root, split='test'):
    """查找 split 对应的目录并收集配对。split: train / test"""
    root = os.path.abspath(root)
    for low_rel, high_rel in _CANDIDATES:
        low_d = os.path.join(root, low_rel)
        high_d = os.path.join(root, high_rel)
        if os.path.isdir(low_d) and os.path.isdir(high_d) and split in low_rel.lower():
            pairs = collect_pairs(low_d, high_d, root)
            if pairs:
                return pairs, low_rel, high_rel
    return [], None, None


def write_list(path, pairs):
    """写入列表，每行 low_path high_path"""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        for lp, hp in pairs:
            f.write(f'{lp} {hp} {hp}\n')
    return len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='VE-LOL 根目录')
    ap.add_argument('--split', default='test', help='单列表时 split: train / test')
    ap.add_argument('--out', default=None, help='单列表输出路径')
    ap.add_argument('--all', action='store_true', help='生成 train_velol.txt 与 val_velol.txt（train 和 test 划分）')
    args = ap.parse_args()

    root = os.path.abspath(args.root)

    if args.all:
        train_pairs, _, _ = find_and_collect(root, 'train')
        test_pairs, _, _ = find_and_collect(root, 'test')
        if train_pairs and test_pairs:
            train_path = os.path.join(root, 'train_velol.txt')
            val_path = os.path.join(root, 'val_velol.txt')
            write_list(train_path, train_pairs)
            write_list(val_path, test_pairs)
            print(f'Wrote {train_path} ({len(train_pairs)} pairs), {val_path} ({len(test_pairs)} pairs)')
        elif train_pairs:
            # 仅 train，按比例划分 val
            import random
            random.seed(42)
            shuffled = list(train_pairs)
            random.shuffle(shuffled)
            n_val = max(1, int(len(shuffled) * 0.15))
            val_pairs = shuffled[:n_val]
            train_pairs = shuffled[n_val:]
            train_path = os.path.join(root, 'train_velol.txt')
            val_path = os.path.join(root, 'val_velol.txt')
            write_list(train_path, train_pairs)
            write_list(val_path, val_pairs)
            print(f'Wrote {train_path} ({len(train_pairs)} pairs), {val_path} ({len(val_pairs)} pairs)')
        elif test_pairs:
            val_path = os.path.join(root, 'val_velol.txt')
            write_list(val_path, test_pairs)
            print(f'Wrote {val_path} ({len(test_pairs)} pairs)')
        else:
            print('无法定位 VE-LOL 目录。请保证存在 VE-LOL-L-Cap-Full 或 VE-LOL-L-Syn 等（Low_train/Normal_train、Low_test/Normal_test）')
        return

    pairs, _, _ = find_and_collect(root, args.split)
    if not pairs:
        print('无法定位 VE-LOL 目录结构。请保证存在 low/Normal 或 Low_test/Normal_test 等')
        return
    out_path = args.out or os.path.join(root, f'{args.split}.txt')
    n = write_list(out_path, pairs)
    print(f'Wrote {n} pairs to {out_path}')


if __name__ == '__main__':
    main()
