#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Detailed & commented training script for
Low-Light Enhancement (Dual-Encoder-Single-Decoder)
Author: Kimi-K2
"""
import os
import time
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler   # 自动混合精度
from torch.utils.tensorboard import SummaryWriter

# 如果已换成详细注释版，把下面两行改成 *_detailed 即可
from model import EnhanceNet
from loss import CombinedLoss
from dataset import EnhanceDataset


# ------------------------------------------------------------------
# 超参解析
# ------------------------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description='PyTorch 低照度增强训练')
    parser.add_argument('--data', default='../DATA',
                        help='数据集根目录，其下应存在 train_llvip.txt / val_llvip.txt')
    parser.add_argument('--list_suffix', default='_llvip',
                        help='列表文件后缀：LLVIP 用 _llvip')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Adam 初始学习率')
    parser.add_argument('--epoch', type=int, default=300,
                        help='总训练轮数')
    parser.add_argument('--batch', '--batch_size', type=int, default=8, dest='batch',
                        help='批量大小')
    parser.add_argument('--patience', type=int, default=0,
                        help='早停：验证损失连续 patience 个 epoch 未改善则停止，0 表示不早停')
    parser.add_argument('--early_stop_min_train_loss', type=float, default=0,
                        help='早停时考虑 train loss：仅当本 epoch 平均 train loss 不超过此值时才允许早停，0 表示不限制')
    parser.add_argument('--size', nargs='*', type=int, default=[256],
                        help='LLVIP 默认 256×256；可填两数如 480 640')
    parser.add_argument('--save_dir', default='runs/exp_llvip',
                        help='权重与日志保存目录')
    parser.add_argument('--smooth_weight', type=float, default=0,
                        help='残差平滑正则减轻网格伪影，0 不启用，建议 0.005~0.02')
    parser.add_argument('--use_upsample_decoder', action='store_true',
                        help='Upsample+Conv 替代 ConvTranspose2d，需重新训练')
    parser.add_argument('--shuffle_ref_per_epoch', action='store_true',
                        help='训练时随机选 ref（ref≠gt），强制模型学习利用 ref，避免 ref=gt 时忽略 ref')
    parser.add_argument('--mix_ref_gt_ratio', type=float, default=0.4,
                        help='shuffle_ref 时以该概率使用 ref=gt，否则随机 ref（默认 0.4）')
    parser.add_argument('--ref_matching_weight', type=float, default=0.0,
                        help='ref 颜色统计匹配权重，>0 时显式约束 enhanced 匹配 ref 的 mean/std，强制利用 ref')
    return parser.parse_args()


# ------------------------------------------------------------------
# 训练一个 epoch
# ------------------------------------------------------------------
def train_one_epoch(net, crit, loader, opt, sched, scaler, device, epoch, writer):
    net.train()
    total_loss = 0.
    n_batches = 0
    for i, (low, ref, gt) in enumerate(loader):
        low, ref, gt = low.to(device), ref.to(device), gt.to(device)
        opt.zero_grad(set_to_none=True)
        with autocast():
            pred = net(low, ref)
            residual = (pred + 1) / 2
            enhanced = (low + residual).clamp(0, 1)
            loss = crit(enhanced, gt, low, ref=ref)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        total_loss += loss.item()
        n_batches += 1
        if i % 50 == 0:
            lr = opt.param_groups[0]['lr']
            print(f'Epoch[{epoch:03d}]  {i}/{len(loader)}  loss={loss.item():.4f}  lr={lr:.2e}')
            writer.add_scalar('loss/train', loss.item(), (epoch - 1) * len(loader) + i)
    return total_loss / n_batches if n_batches else 0.0


# ------------------------------------------------------------------
# 验证全集
# ------------------------------------------------------------------
@torch.no_grad()
def validate(net, crit, loader, device, val_set_size):
    net.eval()
    val_loss = 0.
    for low, ref, gt in loader:
        low, ref, gt = low.to(device), ref.to(device), gt.to(device)
        pred = net(low, ref)
        residual = (pred + 1) / 2
        enhanced = (low + residual).clamp(0, 1)
        val_loss += crit(enhanced, gt, low, ref=ref).item() * low.size(0)
    # 平均到单张图像
    return val_loss / val_set_size


# ------------------------------------------------------------------
# 主流程
# ------------------------------------------------------------------
def main():
    args = get_args()
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    print(f'Batch size: {args.batch}, Early stopping patience: {args.patience if args.patience > 0 else "off"}')

    # 1. 数据 & 加载器（--size 一个数→正方形，两个数→(高,宽) 如 400 600）
    size = (args.size[0], args.size[0]) if len(args.size) == 1 else (args.size[0], args.size[1])
    print(f'Training size: {size[0]}×{size[1]}')
    train_set = EnhanceDataset(args.data, 'train', size, list_suffix=args.list_suffix,
                               shuffle_ref_per_epoch=args.shuffle_ref_per_epoch,
                               mix_ref_gt_ratio=args.mix_ref_gt_ratio)
    val_set = EnhanceDataset(args.data, 'val', size, list_suffix=args.list_suffix)
    train_loader = DataLoader(
        train_set, batch_size=args.batch, shuffle=True,
        pin_memory=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(
        val_set, batch_size=args.batch, shuffle=False,
        pin_memory=True, num_workers=4)

    # 2. 模型 & 损失
    net = EnhanceNet(use_upsample_decoder=args.use_upsample_decoder).to(device)
    crit = CombinedLoss(smooth_weight=args.smooth_weight,
                        ref_matching_weight=args.ref_matching_weight).to(device)

    # 3. 优化器 & 学习率策略
    opt = torch.optim.Adam(net.parameters(), lr=args.lr,
                           betas=(0.9, 0.999), weight_decay=0)
    # Cosine 退火，周期=总迭代数，最小 lr=1e-7
    T_max = args.epoch * len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=T_max, eta_min=1e-7)

    # 4. 自动混合精度（AMP）缩放器
    scaler = GradScaler()

    # 5. TensorBoard 日志
    writer = SummaryWriter(args.save_dir)

    # 6. 训练主循环 + 早停
    best_val = 1e9
    epochs_no_improve = 0
    print('Start training...')
    if args.patience > 0:
        print(f'Early stopping: patience={args.patience} (val_loss 连续 {args.patience} epoch 未改善则停止)')
        if args.early_stop_min_train_loss > 0:
            print(f'  仅当 epoch 平均 train_loss <= {args.early_stop_min_train_loss} 时才允许早停')
    for epoch in range(1, args.epoch + 1):
        t0 = time.time()
        avg_train_loss = train_one_epoch(net, crit, train_loader, opt, sched,
                                         scaler, device, epoch, writer)
        val_loss = validate(net, crit, val_loader, device, len(val_set))
        print(f'Epoch[{epoch:03d}]  Train_loss={avg_train_loss:.4f}  Val_loss={val_loss:.4f}  Time={time.time()-t0:.1f}s')
        writer.add_scalar('loss/val', val_loss, epoch)
        writer.add_scalar('loss/train_avg', avg_train_loss, epoch)
        if val_loss < best_val:
            best_val = val_loss
            epochs_no_improve = 0
            ckpt_path = os.path.join(args.save_dir, 'best.pth')
            torch.save(net.state_dict(), ckpt_path)
            print(f'  ✓ Saved best model to {ckpt_path}')
        else:
            epochs_no_improve += 1
            if args.patience > 0 and epochs_no_improve >= args.patience:
                if args.early_stop_min_train_loss > 0 and avg_train_loss > args.early_stop_min_train_loss:
                    epochs_no_improve = max(0, epochs_no_improve - 1)
                else:
                    print(f'Early stopping: val_loss 连续 {args.patience} 个 epoch 未改善，停止训练 (best_val={best_val:.4f})')
                    break

    # 7. 训练结束
    writer.close()
    print('Training finished.')


# ------------------------------------------------------------------
# 入口
# ------------------------------------------------------------------
if __name__ == '__main__':
    main()