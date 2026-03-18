#!/bin/bash
# 消融2: LAB vs RGB 颜色空间。Ours+Reinhard 分别用 LAB 和 RGB Reinhard。
# 用法: DATA=DATA USE_GPU=1 bash scripts/run_ablation_2_lab_vs_rgb.sh
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
OURS_CKPT="${OURS_CKPT:-runs/exp_lol/best.pth}"
OUT="${OUT:-results/ablation_2_lab_vs_rgb.txt}"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

echo ">>> 消融2: LAB vs RGB 颜色空间"
python scripts/ablations/ablation_2_lab_vs_rgb.py --data_root "$DATA" --ours_ckpt "$OURS_CKPT" --out "$OUT"
echo "结果: $OUT"
