#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方案 A/B/C 统一训练入口。
  --scheme A: EnhanceNetRefColor，ref 显式色彩 + 可选 ref_matching loss
  --scheme B: EnhanceNetReinhard，网络内 Reinhard，输出即 [0,1] enhanced
  --scheme C: 蒸馏，教师=Ours+Reinhard，学生=EnhanceNet，loss=学生输出 vs 教师输出
"""
import os
import sys
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter

# 项目根目录
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from model import EnhanceNet
from model_single_stage import EnhanceNetRefColor, EnhanceNetReinhard, reinhard_rgb_torch
# 使用 project_lol 的 loss（支持 l1_weight / ref_matching_weight）与 dataset
from project_lol.loss import CombinedLoss
from project_lol.dataset import EnhanceDataset


def get_args():
    p = argparse.ArgumentParser(description='单阶段方案 A/B/C 训练')
    p.add_argument('--scheme', required=True, choices=['A', 'B', 'C'], help='方案 A=RefColor, B=Reinhard模块, C=蒸馏')
    p.add_argument('--data', default='../DATA')
    p.add_argument('--list_suffix', default='')
    p.add_argument('--size', nargs='*', type=int, default=[256])
    p.add_argument('--save_dir', required=True, help='如 runs/exp_lol_scheme_a')
    p.add_argument('--epoch', type=int, default=200)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=30)
    p.add_argument('--min_epochs', type=int, default=20)
    p.add_argument('--content_weight', type=float, default=0.25)
    p.add_argument('--smooth_weight', type=float, default=0.008)
    p.add_argument('--l1_weight', type=float, default=1.0)
    p.add_argument('--ref_matching_weight', type=float, default=0.0, help='方案 A 可设 0.05~0.15')
    p.add_argument('--use_upsample_decoder', action='store_true')
    p.add_argument('--load_ckpt', default='', help='方案 A/B 可从 Ours 预训练加载；方案 C 为学生可选、教师必填')
    p.add_argument('--teacher_ckpt', default='', help='方案 C 教师权重，如 runs/exp_lol_grid/run_005_cw0.25_sw0_up0/best.pth')
    p.add_argument('--shuffle_ref_per_epoch', action='store_true')
    p.add_argument('--mix_ref_gt_ratio', type=float, default=0.5)
    p.add_argument('--clip_grad', type=float, default=1.0)
    p.add_argument('--lr_scheduler', default='cosine', choices=['cosine', 'plateau'])
    p.add_argument('--plateau_patience', type=int, default=8)
    p.add_argument('--plateau_factor', type=float, default=0.5)
    p.add_argument('--freeze_backbone_epochs', type=int, default=0, help='方案 A：前 N 轮只训 fusion，避免破坏预训练')
    p.add_argument('--aux_pre_weight', type=float, default=0.0, help='方案 B：对 Reinhard 前输出与 GT 的 L1 辅助 loss 权重')
    p.add_argument('--reinhard_lab', action='store_true', help='方案 B：使用 LAB 空间 Reinhard，与评估端 Ours+Reinhard 一致，需重训')
    p.add_argument('--lpips_weight', type=float, default=0.0, help='可选：LPIPS(Alex) loss 权重，方案 B 可设 0.1~0.2 以提升 LPIPS/SSIM')
    return p.parse_args()


def build_net(scheme, use_upsample_decoder, load_ckpt='', teacher_ckpt='', reinhard_lab=False):
    if scheme == 'A':
        net = EnhanceNetRefColor(use_upsample_decoder=use_upsample_decoder)
    elif scheme == 'B':
        net = EnhanceNetReinhard(use_upsample_decoder=use_upsample_decoder, use_lab=reinhard_lab)
    else:
        net = EnhanceNet(use_upsample_decoder=use_upsample_decoder)
    if load_ckpt and os.path.isfile(load_ckpt):
        net.load_state_dict(torch.load(load_ckpt, map_location='cpu'), strict=False)
        print(f'Loaded student/base ckpt: {load_ckpt}')
    return net


def build_teacher(teacher_ckpt, use_upsample_decoder, device):
    teacher = EnhanceNet(use_upsample_decoder=use_upsample_decoder)
    teacher.load_state_dict(torch.load(teacher_ckpt, map_location='cpu'), strict=True)
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f'Loaded teacher: {teacher_ckpt}')
    return teacher


@torch.no_grad()
def teacher_forward(teacher, low, ref):
    pred = teacher(low, ref)
    residual = (pred + 1) / 2
    enhanced = (low + residual).clamp(0, 1)
    return reinhard_rgb_torch(enhanced, ref)


def train_one_epoch(args, net, teacher, crit, loader, opt, sched, scaler, device, epoch, writer):
    net.train()
    total_loss = 0.0
    n_batches = 0
    for i, (low, ref, gt) in enumerate(loader):
        low, ref, gt = low.to(device), ref.to(device), gt.to(device)
        opt.zero_grad(set_to_none=True)

        with autocast():
            if args.scheme == 'A':
                pred = net(low, ref)
                residual = (pred + 1) / 2
                enhanced = (low + residual).clamp(0, 1)
                loss = crit(enhanced, gt, low, ref=ref)
            elif args.scheme == 'B':
                enhanced = net(low, ref, apply_reinhard=True)
                loss = crit(enhanced, gt, low)
                if getattr(args, 'aux_pre_weight', 0) > 0:
                    pre = net(low, ref, apply_reinhard=False)
                    loss = loss + args.aux_pre_weight * F.l1_loss(pre, gt)
            else:
                # C: 蒸馏
                teacher_out = teacher_forward(teacher, low, ref)
                pred = net(low, ref)
                residual = (pred + 1) / 2
                student_out = (low + residual).clamp(0, 1)
                loss = crit(student_out, teacher_out, low)

        scaler.scale(loss).backward()
        if args.clip_grad > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=args.clip_grad)
        scaler.step(opt)
        scaler.update()
        if sched is not None:
            sched.step()  # 在 optimizer.step() 之后调用

        total_loss += loss.item()
        n_batches += 1
        if i % 50 == 0:
            lr = opt.param_groups[0]['lr']
            print(f'Epoch[{epoch:03d}]  {i}/{len(loader)}  loss={loss.item():.4f}  lr={lr:.2e}')
            global_step = (epoch - 1) * len(loader) + i
            writer.add_scalar('loss/train', loss.item(), global_step)
    return total_loss / n_batches if n_batches else 0.0


@torch.no_grad()
def validate(args, net, teacher, crit, loader, device, val_size):
    net.eval()
    val_loss = 0.0
    for low, ref, gt in loader:
        low, ref, gt = low.to(device), ref.to(device), gt.to(device)
        if args.scheme == 'A':
            pred = net(low, ref)
            residual = (pred + 1) / 2
            enhanced = (low + residual).clamp(0, 1)
            val_loss += crit(enhanced, gt, low, ref=ref).item() * low.size(0)
        elif args.scheme == 'B':
            enhanced = net(low, ref, apply_reinhard=True)
            val_loss += crit(enhanced, gt, low).item() * low.size(0)
        else:
            teacher_out = teacher_forward(teacher, low, ref)
            pred = net(low, ref)
            residual = (pred + 1) / 2
            student_out = (low + residual).clamp(0, 1)
            val_loss += crit(student_out, teacher_out, low).item() * low.size(0)
    return val_loss / val_size


def main():
    args = get_args()
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    size = (args.size[0], args.size[0]) if len(args.size) == 1 else (args.size[0], args.size[1])

    train_set = EnhanceDataset(args.data, 'train', size, list_suffix=args.list_suffix,
                               shuffle_ref_per_epoch=args.shuffle_ref_per_epoch,
                               mix_ref_gt_ratio=args.mix_ref_gt_ratio)
    val_set = EnhanceDataset(args.data, 'val', size, list_suffix=args.list_suffix)
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, pin_memory=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch, shuffle=False, pin_memory=True, num_workers=4)

    net = build_net(args.scheme, args.use_upsample_decoder, args.load_ckpt, args.teacher_ckpt,
                    reinhard_lab=getattr(args, 'reinhard_lab', False)).to(device)
    if args.scheme == 'A' and getattr(args, 'freeze_backbone_epochs', 0) > 0:
        for name, p in net.named_parameters():
            if 'fusion' not in name:
                p.requires_grad = False
        print(f'方案 A: 前 {args.freeze_backbone_epochs} 轮仅训练 fusion（ref_proj+mlp）')
    teacher = None
    if args.scheme == 'C':
        if not args.teacher_ckpt or not os.path.isfile(args.teacher_ckpt):
            print('方案 C 必须提供 --teacher_ckpt')
            return 1
        teacher = build_teacher(args.teacher_ckpt, args.use_upsample_decoder, device)

    crit = CombinedLoss(
        content_weight=args.content_weight,
        smooth_weight=args.smooth_weight,
        l1_weight=args.l1_weight,
        ref_matching_weight=args.ref_matching_weight,
        lpips_weight=getattr(args, 'lpips_weight', 0.0),
    ).to(device)

    opt = torch.optim.Adam(net.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0)
    total_steps = args.epoch * len(train_loader)
    if args.lr_scheduler == 'plateau':
        sched = None
        epoch_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='min', factor=args.plateau_factor, patience=args.plateau_patience)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-7)
        epoch_sched = None

    scaler = GradScaler()
    writer = SummaryWriter(args.save_dir)

    best_val = 1e9
    epochs_no_improve = 0
    for epoch in range(1, args.epoch + 1):
        if args.scheme == 'A' and getattr(args, 'freeze_backbone_epochs', 0) > 0 and epoch == args.freeze_backbone_epochs + 1:
            for p in net.parameters():
                p.requires_grad = True
            print(f'  方案 A: 第 {epoch} 轮起解冻全部参数')
        t0 = time.time()
        avg_train = train_one_epoch(args, net, teacher, crit, train_loader, opt, sched, scaler, device, epoch, writer)
        val_loss = validate(args, net, teacher, crit, val_loader, device, len(val_set))
        print(f'Epoch[{epoch:03d}]  Train={avg_train:.4f}  Val={val_loss:.4f}  Time={time.time()-t0:.1f}s')
        writer.add_scalar('loss/val', val_loss, epoch)
        if epoch_sched is not None:
            epoch_sched.step(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            epochs_no_improve = 0
            torch.save(net.state_dict(), os.path.join(args.save_dir, 'best.pth'))
            print(f'  ✓ Saved best.pth')
        else:
            epochs_no_improve += 1
        if args.patience > 0 and epochs_no_improve >= args.patience and epoch >= args.min_epochs:
            print(f'Early stopping (best_val={best_val:.4f})')
            break
    writer.close()
    print('Done.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
