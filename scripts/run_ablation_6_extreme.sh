#!/bin/bash
# 消融6: 极端场景鲁棒性。内容无关 ref、退化 ref（噪声/模糊）。
# 用法: DATA=DATA USE_GPU=1 bash scripts/run_ablation_6_extreme.sh
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
OURS_CKPT="${OURS_CKPT:-runs/exp_lol/best.pth}"
OUT="${OUT:-results/ablation_6_extreme.txt}"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

echo ">>> 消融6: 极端场景鲁棒性"
python scripts/ablations/ablation_6_extreme.py --data_root "$DATA" --ours_ckpt "$OURS_CKPT" --out "$OUT"
echo "结果: $OUT"
