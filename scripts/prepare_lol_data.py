#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
准备 LOL 数据集，使 DATA 目录下存在 our485/low 与 our485/high 图像。
用法（在项目根目录）：
  python scripts/prepare_lol_data.py
  # 或指定 DATA 根目录：
  python scripts/prepare_lol_data.py --data_root ./DATA
"""
import os
import sys
import argparse
import shutil

# 项目根目录 = 脚本所在目录的上一级
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)


def get_args():
    p = argparse.ArgumentParser(description='准备 LOL 数据集')
    p.add_argument('--data_root', default=None,
                   help='数据集根目录，默认 PROJECT_ROOT/DATA')
    return p.parse_args()


def ensure_dirs(data_root: str) -> tuple:
    """创建 our485/low 与 our485/high 目录，返回 (low_dir, high_dir)。"""
    base = os.path.join(data_root, 'downloads', 'OpenDataLab___LOL', 'raw', 'our485')
    low_dir = os.path.join(base, 'low')
    high_dir = os.path.join(base, 'high')
    os.makedirs(low_dir, exist_ok=True)
    os.makedirs(high_dir, exist_ok=True)
    return low_dir, high_dir


def try_opendatalab(data_root: str) -> bool:
    """尝试用 OpenDataLab 下载。返回是否成功。"""
    try:
        import odl
    except ImportError:
        try:
            import opendatalab
        except ImportError:
            return False

    out_dir = os.path.join(data_root, 'downloads', 'OpenDataLab___LOL')
    os.makedirs(out_dir, exist_ok=True)
    try:
        # 常见用法：odl 命令行或 Python API
        if hasattr(odl, 'get_dataset'):
            odl.get_dataset(dataset_name='LOL', path=out_dir)
            return True
        # 部分版本为 CLI，用 subprocess
        import subprocess
        r = subprocess.run(
            [sys.executable, '-m', 'odl', 'get', '--dataset', 'LOL', '--out', out_dir],
            capture_output=True, text=True, cwd=PROJECT_ROOT
        )
        if r.returncode == 0:
            return True
    except Exception as e:
        print(f'OpenDataLab 下载失败: {e}')
    return False


def try_huggingface(low_dir: str, high_dir: str) -> bool:
    """尝试从 Hugging Face 拉取 LoL-Dataset 并整理到 our485 结构。"""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return False
    try:
        cache = snapshot_download(repo_id='geekyrakshit/LoL-Dataset', repo_type='dataset')
        # 常见结构为 train/low, train/high 或 image_pair/low, image_pair/high 等
        for split_name in ('train', 'Train', 'image_pair', ''):
            for low_name in ('low', 'low light', 'low_light', 'input'):
                for high_name in ('high', 'normal', 'ground truth', 'ref'):
                    low_src = os.path.join(cache, split_name, low_name) if split_name else os.path.join(cache, low_name)
                    high_src = os.path.join(cache, split_name, high_name) if split_name else os.path.join(cache, high_name)
                    if os.path.isdir(low_src) and os.path.isdir(high_src):
                        for f in os.listdir(low_src):
                            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                                shutil.copy2(os.path.join(low_src, f), os.path.join(low_dir, f))
                        for f in os.listdir(high_src):
                            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                                shutil.copy2(os.path.join(high_src, f), os.path.join(high_dir, f))
                        if os.listdir(low_dir) and os.listdir(high_dir):
                            return True
    except Exception as e:
        print(f'Hugging Face 准备失败: {e}')
    return False


def main():
    args = get_args()
    data_root = args.data_root or os.path.join(PROJECT_ROOT, 'DATA')
    data_root = os.path.abspath(data_root)
    if not os.path.isdir(data_root):
        os.makedirs(data_root, exist_ok=True)
        print(f'已创建目录: {data_root}')

    low_dir, high_dir = ensure_dirs(data_root)
    print(f'目标目录: low={low_dir}, high={high_dir}')

    # 若已有图像则跳过下载
    low_count = len([f for f in os.listdir(low_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if low_count >= 400:
        print(f'检测到已有 {low_count} 张 low 图像，跳过下载。')
        return

    if try_opendatalab(data_root):
        print('OpenDataLab 下载完成。')
        return
    if try_huggingface(low_dir, high_dir):
        print('已从 Hugging Face 整理数据。')
        return

    print('自动下载未成功，请手动准备 LOL 数据：')
    print('  1. 安装 OpenDataLab: pip install odl')
    print('     在 DATA 目录下执行: odl get --dataset LOL --out ./downloads/OpenDataLab___LOL')
    print('  2. 或从 Hugging Face 下载 geekyrakshit/LoL-Dataset，将 low/ 与 high/ 内容')
    print(f'     分别放入: {low_dir} 与 {high_dir}')
    print('  3. 或从论文/OpenDataLab 页面下载 LOL 压缩包，解压后保证存在:')
    print('     .../our485/low/*.png 与 .../our485/high/*.png')
    sys.exit(1)


if __name__ == '__main__':
    main()
