#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LOL 低照度增强 Dataset：low + ref → gt，列表 train.txt / val.txt
"""
import os
import cv2
import random
import torch
import numpy as np
from torch.utils.data import Dataset


def read_list(data_root: str, split: str = 'train', list_suffix: str = ''):
    list_path = os.path.join(data_root, f'{split}{list_suffix}.txt')
    with open(list_path, 'r', encoding='utf-8') as f:
        pairs = [line.strip().split() for line in f if line.strip()]
    return pairs


def augment(low: np.ndarray, ref: np.ndarray, gt: np.ndarray):
    if random.random() < 0.5:
        low, ref, gt = map(np.fliplr, [low, ref, gt])
    if random.random() < 0.5:
        low, ref, gt = map(np.flipud, [low, ref, gt])
    k = random.randint(0, 3)
    low, ref, gt = map(lambda x: np.rot90(x, k), [low, ref, gt])
    if random.random() < 0.5:
        alpha = random.uniform(0.8, 1.2)
        beta = random.randint(-20, 20)
        low = cv2.convertScaleAbs(low, alpha=alpha, beta=beta)
    return low, ref, gt


class EnhanceDataset(Dataset):
    def __init__(self, data_root: str, split: str = 'train', size=256, list_suffix: str = '',
                 shuffle_ref_per_epoch: bool = False, mix_ref_gt_ratio: float = 0.0):
        """
        shuffle_ref_per_epoch: 训练时随机选 ref（ref≠gt），强制模型学习利用 ref
        mix_ref_gt_ratio: 以该概率使用 ref=gt，否则随机 ref。ref=gt 时模型易忽略 ref，需混入 ref≠gt
        """
        self.data_root = os.path.abspath(data_root)
        self.pairs = read_list(data_root, split, list_suffix)
        if isinstance(size, (list, tuple)):
            self.size = (int(size[0]), int(size[1]))
        else:
            self.size = (int(size), int(size))
        self.split = split
        self.shuffle_ref_per_epoch = shuffle_ref_per_epoch and (split == 'train') and len(self.pairs) >= 2
        self.mix_ref_gt_ratio = max(0, min(1, mix_ref_gt_ratio)) if self.shuffle_ref_per_epoch else 0
        if self.shuffle_ref_per_epoch:
            self._ref_pool = [self._resolve_path_static(self.data_root, p[2]) for p in self.pairs]

    @staticmethod
    def _resolve_path_static(data_root: str, path: str) -> str:
        p = path.strip()
        return p if os.path.isabs(p) else os.path.join(os.path.abspath(data_root), p)

    def _resolve_path(self, path: str) -> str:
        path = path.strip()
        if os.path.isabs(path):
            return path
        return os.path.join(self.data_root, path)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int):
        low_path = self._resolve_path(self.pairs[idx][0])
        gt_path = self._resolve_path(self.pairs[idx][2])
        if self.shuffle_ref_per_epoch:
            if self.mix_ref_gt_ratio > 0 and random.random() < self.mix_ref_gt_ratio:
                ref_path = gt_path  # ref=gt
            else:
                candidates = [r for r in self._ref_pool if r != gt_path]
                ref_path = random.choice(candidates) if candidates else self._ref_pool[0]
        else:
            ref_path = self._resolve_path(self.pairs[idx][1])
        low = cv2.imread(low_path)
        ref = cv2.imread(ref_path)
        gt = cv2.imread(gt_path)
        if low is None:
            raise FileNotFoundError(f'无法读取低照度图: {low_path}')
        if ref is None:
            raise FileNotFoundError(f'无法读取参考图: {ref_path}')
        if gt is None:
            raise FileNotFoundError(f'无法读取真值图: {gt_path}')
        low = low[..., ::-1] / 255.0
        ref = ref[..., ::-1] / 255.0
        gt = gt[..., ::-1] / 255.0
        if self.split == 'train':
            low, ref, gt = augment(low, ref, gt)
        target_wh = (self.size[1], self.size[0])
        low = cv2.resize(low, target_wh)
        ref = cv2.resize(ref, target_wh)
        gt = cv2.resize(gt, target_wh)
        low = torch.from_numpy(low.astype(np.float32)).permute(2, 0, 1)
        ref = torch.from_numpy(ref.astype(np.float32)).permute(2, 0, 1)
        gt = torch.from_numpy(gt.astype(np.float32)).permute(2, 0, 1)
        return low, ref, gt
