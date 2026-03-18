#!/bin/bash
# 训练 Zero-DCE 和 RefUNet，并评估与 Ours 的对比
set -e
cd "$(dirname "$0")/.."
DATA=${DATA:-DATA}

echo "=== 1. Train Zero-DCE on LOL (无参考) ==="
python comparison_methods/ZeroDCE/train.py \
  --data_root "$DATA" \
  --train_list "$DATA/train.txt" \
  --val_list "$DATA/val.txt" \
  --epochs 200 \
  --batch 8 \
  --save runs/zerodce_lol

echo ""
echo "=== 2. Train RefUNet on LOL (有参考) ==="
if python comparison_methods/RefUNet/train.py \
  --data_root "$DATA" \
  --train_list "$DATA/train.txt" \
  --val_list "$DATA/val.txt" \
  --epochs 100 \
  --batch 8 \
  --save runs/refunet_lol; then
  echo "RefUNet 训练完成"
else
  echo "RefUNet 训练失败，请检查上方错误信息。继续评估已训练的方法..."
fi

echo ""
echo "=== 3. Evaluate all methods ==="
python comparison_methods/run_eval.py \
  --data "$DATA" \
  --val_list "$DATA/val.txt" \
  --zerodce_ckpt runs/zerodce_lol/best.pth \
  --refunet_ckpt runs/refunet_lol/best.pth \
  --ours_ckpt runs/exp_lol_grid/run_005_cw0.25_sw0_up0/best.pth
