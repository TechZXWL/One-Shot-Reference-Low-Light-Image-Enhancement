# Shared LOL paired low/high dataset
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T


def load_list(path_list_file, data_root):
    lines = open(path_list_file).readlines()
    pairs = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 2:
            low_path = os.path.join(data_root, parts[0])
            high_path = os.path.join(data_root, parts[1])
            pairs.append((low_path, high_path))
    return pairs


class LOLPairDataset(Dataset):
    def __init__(self, pairs, crop_size=None):
        self.pairs = pairs
        self.crop_size = crop_size
        self.to_tensor = T.ToTensor()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        low_path, high_path = self.pairs[idx]
        low = Image.open(low_path).convert("RGB")
        high = Image.open(high_path).convert("RGB")
        low = self.to_tensor(low)
        high = self.to_tensor(high)
        if self.crop_size:
            c, h, w = low.shape
            th, tw = self.crop_size, self.crop_size
            if h >= th and w >= tw:
                i = torch.randint(0, h - th + 1, (1,)).item()
                j = torch.randint(0, w - tw + 1, (1,)).item()
                low = low[:, i:i + th, j:j + tw]
                high = high[:, i:i + th, j:j + tw]
        return low, high, low_path, high_path
