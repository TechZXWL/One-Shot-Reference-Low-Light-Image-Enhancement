#!/usr/bin/env python3
"""训练消融用变体模型：Direct、GAP->FC、FusionAdd、FusionConcat。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import argparse
import torch
from torch.utils.data import DataLoader
from project_lol.dataset import EnhanceDataset, read_list
from project_lol.loss import CombinedLoss


def train_direct(data_root, list_suffix, save_path, epochs=50, batch=8):
    from model_ablations import EnhanceNetDirect
    train_ds = EnhanceDataset(data_root, 'train', 256, list_suffix)
    val_ds = EnhanceDataset(data_root, 'val', 256, list_suffix)
    loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = EnhanceNetDirect().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    crit = CombinedLoss(content_weight=0.25, smooth_weight=0.008, l1_weight=1.0).to(device)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best = float('inf')
    for ep in range(1, epochs + 1):
        net.train()
        for low, ref, gt in loader:
            low, ref, gt = low.to(device), ref.to(device), gt.to(device)
            opt.zero_grad()
            pred = net(low, ref)
            loss = crit(pred, gt, low)
            loss.backward()
            opt.step()
        net.eval()
        v = 0.0
        with torch.no_grad():
            for low, ref, gt in val_loader:
                pred = net(low.to(device), ref.to(device))
                v += crit(pred, gt.to(device), low.to(device)).item()
        v /= len(val_loader)
        if v < best:
            best = v
            torch.save(net.state_dict(), save_path)
        if ep % 10 == 0:
            print(f'  Epoch {ep} val_loss={v:.4f}')
    return save_path


def train_gapfc(data_root, list_suffix, save_path, epochs=50, batch=8):
    from model_ablations import EnhanceNetGAPFC
    train_ds = EnhanceDataset(data_root, 'train', 256, list_suffix)
    val_ds = EnhanceDataset(data_root, 'val', 256, list_suffix)
    loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = EnhanceNetGAPFC().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    crit = CombinedLoss(content_weight=0.25, smooth_weight=0.008, l1_weight=1.0).to(device)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best = float('inf')
    for ep in range(1, epochs + 1):
        net.train()
        for low, ref, gt in loader:
            low, ref, gt = low.to(device), ref.to(device), gt.to(device)
            opt.zero_grad()
            pred = net(low, ref)
            res = (pred + 1) / 2
            enh = (low + res).clamp(0, 1)
            loss = crit(enh, gt, low)
            loss.backward()
            opt.step()
        net.eval()
        v = 0.0
        with torch.no_grad():
            for low, ref, gt in val_loader:
                pred = net(low.to(device), ref.to(device))
                res = (pred + 1) / 2
                enh = (low.to(device) + res).clamp(0, 1)
                v += crit(enh, gt.to(device), low.to(device)).item()
        v /= len(val_loader)
        if v < best:
            best = v
            torch.save(net.state_dict(), save_path)
        if ep % 10 == 0:
            print(f'  Epoch {ep} val_loss={v:.4f}')
    return save_path


def train_fusion_add(data_root, list_suffix, save_path, epochs=50, batch=8):
    from model_ablations import EnhanceNetFusionAdd
    train_ds = EnhanceDataset(data_root, 'train', 256, list_suffix)
    val_ds = EnhanceDataset(data_root, 'val', 256, list_suffix)
    loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = EnhanceNetFusionAdd().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    crit = CombinedLoss(content_weight=0.25, smooth_weight=0.008, l1_weight=1.0).to(device)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best = float('inf')
    for ep in range(1, epochs + 1):
        net.train()
        for low, ref, gt in loader:
            low, ref, gt = low.to(device), ref.to(device), gt.to(device)
            opt.zero_grad()
            pred = net(low, ref)
            res = (pred + 1) / 2
            enh = (low + res).clamp(0, 1)
            loss = crit(enh, gt, low)
            loss.backward()
            opt.step()
        net.eval()
        v = 0.0
        with torch.no_grad():
            for low, ref, gt in val_loader:
                pred = net(low.to(device), ref.to(device))
                res = (pred + 1) / 2
                enh = (low.to(device) + res).clamp(0, 1)
                v += crit(enh, gt.to(device), low.to(device)).item()
        v /= len(val_loader)
        if v < best:
            best = v
            torch.save(net.state_dict(), save_path)
        if ep % 10 == 0:
            print(f'  Epoch {ep} val_loss={v:.4f}')
    return save_path


def train_fusion_concat(data_root, list_suffix, save_path, epochs=50, batch=8):
    from model_ablations import EnhanceNetFusionConcat
    train_ds = EnhanceDataset(data_root, 'train', 256, list_suffix)
    val_ds = EnhanceDataset(data_root, 'val', 256, list_suffix)
    loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = EnhanceNetFusionConcat().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    crit = CombinedLoss(content_weight=0.25, smooth_weight=0.008, l1_weight=1.0).to(device)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best = float('inf')
    for ep in range(1, epochs + 1):
        net.train()
        for low, ref, gt in loader:
            low, ref, gt = low.to(device), ref.to(device), gt.to(device)
            opt.zero_grad()
            pred = net(low, ref)
            res = (pred + 1) / 2
            enh = (low + res).clamp(0, 1)
            loss = crit(enh, gt, low)
            loss.backward()
            opt.step()
        net.eval()
        v = 0.0
        with torch.no_grad():
            for low, ref, gt in val_loader:
                pred = net(low.to(device), ref.to(device))
                res = (pred + 1) / 2
                enh = (low.to(device) + res).clamp(0, 1)
                v += crit(enh, gt.to(device), low.to(device)).item()
        v /= len(val_loader)
        if v < best:
            best = v
            torch.save(net.state_dict(), save_path)
        if ep % 10 == 0:
            print(f'  Epoch {ep} val_loss={v:.4f}')
    return save_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['direct', 'gapfc', 'fusion_add', 'fusion_concat'], required=True)
    ap.add_argument('--data', default='DATA')
    ap.add_argument('--list_suffix', default='')
    ap.add_argument('--save', default='runs/ablation_direct/best.pth')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch', type=int, default=8)
    args = ap.parse_args()

    if args.variant == 'direct':
        train_direct(args.data, args.list_suffix, args.save, args.epochs, args.batch)
    elif args.variant == 'gapfc':
        train_gapfc(args.data, args.list_suffix, args.save.replace('direct', 'gapfc'), args.epochs, args.batch)
    elif args.variant == 'fusion_add':
        train_fusion_add(args.data, args.list_suffix, args.save.replace('direct', 'fusion_add'), args.epochs, args.batch)
    elif args.variant == 'fusion_concat':
        train_fusion_concat(args.data, args.list_suffix, args.save.replace('direct', 'fusion_concat'), args.epochs, args.batch)
