#!/usr/bin/env python3
"""Train RefUNet (reference-based) on LOL: low + ref -> enhanced."""
import os
import sys
import argparse
import torch
from torch.utils.data import DataLoader

_comp_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.dirname(_comp_root) not in sys.path:
    sys.path.insert(0, os.path.dirname(_comp_root))
from comparison_methods.dataset import load_list, LOLPairDataset
from comparison_methods.RefUNet.model import RefUNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="DATA")
    ap.add_argument("--train_list", default="DATA/train.txt")
    ap.add_argument("--val_list", default="DATA/val.txt")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save", default="runs/refunet_lol")
    args = ap.parse_args()

    os.makedirs(args.save, exist_ok=True)
    train_list_path = os.path.join(args.data_root, "train.txt") if not os.path.isfile(args.train_list) else args.train_list
    val_list_path = os.path.join(args.data_root, "val.txt") if not os.path.isfile(args.val_list) else args.val_list
    train_pairs = load_list(train_list_path, args.data_root)
    val_pairs = load_list(val_list_path, args.data_root)
    print(f"Train pairs: {len(train_pairs)}, Val pairs: {len(val_pairs)}", flush=True)
    if len(train_pairs) == 0:
        print("ERROR: No training data. Check DATA/train.txt and data_root.", flush=True)
        return
    train_ds = LOLPairDataset(train_pairs, crop_size=args.crop)
    val_ds = LOLPairDataset(val_pairs, crop_size=None)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = RefUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.L1Loss()

    best_val = float("inf")
    for ep in range(args.epochs):
        model.train()
        train_loss = 0.0
        for low, high, _, _ in train_loader:
            low, high = low.to(device), high.to(device)
            ref = high
            out = model(low, ref)
            loss = criterion(out, high)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for low, high, _, _ in val_loader:
                low, high = low.to(device), high.to(device)
                out = model(low, high)
                val_loss += criterion(out, high).item()
        val_loss /= len(val_loader)

        if (ep + 1) % 10 == 0 or args.epochs <= 10:
            print(f"Epoch {ep+1}/{args.epochs}  train={train_loss:.6f}  val={val_loss:.6f}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(args.save, "best.pth"))
    print("Done. Saved to", args.save, flush=True)


if __name__ == "__main__":
    main()
