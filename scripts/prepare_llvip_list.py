#!/usr/bin/env python3
"""
生成 LLVIP 的列表文件：每行 infrared_path visible_path visible_path（路径相对 data_root）
infrared=low，visible=ref/GT，同文件名配对。
支持目录：raw/LLVIP/LLVIP/infrared(train|test)、raw/LLVIP/LLVIP/visible(train|test)
用法: python scripts/prepare_llvip_list.py --root DATA --out_dir DATA
      python scripts/prepare_llvip_list.py --root DATA --out_dir DATA --all
"""
import os
import argparse


def collect_llvip_pairs(root, rel_base='downloads/OpenDataLab___LLVIP/raw/LLVIP/LLVIP'):
    """收集 (infrared_path, visible_path) 对，按文件名配对"""
    ir_train = os.path.join(root, rel_base, 'infrared', 'train')
    ir_test = os.path.join(root, rel_base, 'infrared', 'test')
    vis_train = os.path.join(root, rel_base, 'visible', 'train')
    vis_test = os.path.join(root, rel_base, 'visible', 'test')
    pairs_train, pairs_test = [], []
    for ir_d, vis_d, out in [(ir_train, vis_train, pairs_train), (ir_test, vis_test, pairs_test)]:
        if not os.path.isdir(ir_d) or not os.path.isdir(vis_d):
            continue
        for fn in sorted(os.listdir(ir_d)):
            if not fn.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            ir_path = os.path.join(rel_base, 'infrared', os.path.basename(ir_d), fn).replace(os.sep, '/')
            vis_path = os.path.join(rel_base, 'visible', os.path.basename(vis_d), fn).replace(os.sep, '/')
            ir_full = os.path.join(root, ir_path)
            vis_full = os.path.join(root, vis_path)
            if os.path.isfile(ir_full) and os.path.isfile(vis_full):
                out.append((ir_path, vis_path, vis_path))
    return pairs_train, pairs_test


def find_llvip_root(root):
    """查找 LLVIP 数据所在路径"""
    root = os.path.abspath(root)
    candidates = [
        'downloads/OpenDataLab___LLVIP/raw/LLVIP/LLVIP',
        'OpenDataLab___LLVIP/raw/LLVIP/LLVIP',
    ]
    for cand in candidates:
        ir_train = os.path.join(root, cand, 'infrared', 'train')
        if os.path.isdir(ir_train):
            return cand
    # 尝试 raw 下直接找
    raw = os.path.join(root, 'raw')
    if os.path.isdir(raw):
        for name in os.listdir(raw):
            if 'LLVIP' in name.upper():
                sub = os.path.join(raw, name)
                if os.path.isdir(sub):
                    for sub2 in os.listdir(sub):
                        ir_t = os.path.join(sub, sub2, 'infrared', 'train')
                        if os.path.isdir(ir_t):
                            return os.path.relpath(os.path.join(sub, sub2), root).replace(os.sep, '/')
    return None


def write_list(path, pairs):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        for ir, vis, _ in pairs:
            f.write(f'{ir} {vis} {vis}\n')
    return len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='DATA', help='DATA 根目录')
    ap.add_argument('--out_dir', default=None, help='输出目录，默认与 root 相同')
    ap.add_argument('--all', action='store_true', help='生成 train_llvip.txt 与 val_llvip.txt')
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    out_dir = os.path.abspath(args.out_dir or root)

    rel_base = find_llvip_root(root)
    if rel_base is None:
        # 尝试 OpenDataLab 结构
        od = os.path.join(root, 'downloads', 'OpenDataLab___LLVIP', 'raw')
        if os.path.isdir(od):
            for item in os.listdir(od):
                if item == 'LLVIP':
                    p = os.path.join(od, item, 'LLVIP')
                    if os.path.isdir(os.path.join(p, 'infrared', 'train')):
                        rel_base = f'downloads/OpenDataLab___LLVIP/raw/LLVIP/LLVIP'
                        break
                    break
        if rel_base is None:
            rel_base = 'downloads/OpenDataLab___LLVIP/raw/LLVIP/LLVIP'

    pairs_train, pairs_test = collect_llvip_pairs(root, rel_base)
    if not pairs_train and not pairs_test:
        print('未找到 LLVIP 配对数据，请检查 root 路径及目录结构。')
        print('  期望: <root>/downloads/OpenDataLab___LLVIP/raw/LLVIP/LLVIP/infrared|visible/(train|test)')
        return

    if args.all:
        train_path = os.path.join(out_dir, 'train_llvip.txt')
        val_path = os.path.join(out_dir, 'val_llvip.txt')
        n_train = write_list(train_path, pairs_train) if pairs_train else 0
        n_val = write_list(val_path, pairs_test) if pairs_test else 0
        print(f'Wrote train_llvip.txt ({n_train} pairs), val_llvip.txt ({n_val} pairs)')
    else:
        out_path = os.path.join(out_dir, 'val_llvip.txt')
        n = write_list(out_path, pairs_test if pairs_test else pairs_train)
        print(f'Wrote {n} pairs to {out_path}')


if __name__ == '__main__':
    main()
