#!/usr/bin/env python3
"""Train Zero-DCE on LOL dataset."""
import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader

_comp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _comp_root not in sys.path:
    sys.path.insert(0, os.path.dirname(_comp_root))
from comparison_methods.dataset import load_list, LOLPairDataset
from comparison_methods.ZeroDCE.model import DCENet
from comparison_methods.ZeroDCE.loss import ZeroDCELoss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="DATA", help="LOL data root")
    ap.add_argument("--train_list", default="DATA/train.txt")
    ap.add_argument("--val_list", default="DATA/val.txt")
    ap.add_argument("--crop", type=int, default=256, help="Random crop size")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save", default="runs/zerodce_lol")
    args = ap.parse_args()

    os.makedirs(args.save, exist_ok=True)
    train_pairs = load_list(args.train_list, args.data_root)
    val_pairs = load_list(args.val_list, args.data_root)
    train_ds = LOLPairDataset(train_pairs, crop_size=args.crop)
    val_ds = LOLPairDataset(val_pairs, crop_size=None)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = DCENet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = ZeroDCELoss()

    best_val = float("inf")
    for ep in range(args.epochs):
        model.train()
        train_loss = 0.0
        for low, high, _, _ in train_loader:
            low, high = low.to(device), high.to(device)
            out = model(low)
            loss = criterion(out, low)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for low, high, _, _ in val_loader:
                low = low.to(device)
                out = model(low)
                loss = criterion(out, low)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        print(f"Epoch {ep+1}/{args.epochs}  train_loss={train_loss:.6f}  val_loss={val_loss:.6f}")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(args.save, "best.pth"))
    print("Done. Best model saved to", os.path.join(args.save, "best.pth"))


if __name__ == "__main__":
    main()
