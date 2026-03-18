#!/bin/bash
# 消融1: 残差学习 vs 直接回归。Ours+Reinhard（残差）vs Direct+Reinhard（直接回归）。
# 用法: DATA=DATA USE_GPU=1 bash scripts/run_ablation_1_residual_vs_direct.sh
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
OURS_CKPT="${OURS_CKPT:-runs/exp_lol/best.pth}"
DIRECT_CKPT="${DIRECT_CKPT:-runs/ablation_direct/best.pth}"
OUT="${OUT:-results/ablation_1_residual_vs_direct.txt}"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

# 若 Direct 模型不存在则训练
if [[ ! -f "$DIRECT_CKPT" ]] && [[ "$SKIP_TRAIN" != "1" ]]; then
  echo ">>> 训练 Direct 回归变体 (50 epochs)..."
  python scripts/ablations/train_ablation_models.py --variant direct --data "$DATA" --save "$DIRECT_CKPT" --epochs 50
  echo ""
fi

echo ">>> 消融1: 残差 vs 直接回归 评估"
python scripts/ablations/ablation_1_residual_vs_direct.py \
  --data_root "$DATA" \
  --ours_ckpt "$OURS_CKPT" \
  --direct_ckpt "$DIRECT_CKPT" \
  --out "$OUT" \
  --n_refs 10 \
  $([[ "$SKIP_TRAIN" == "1" ]] && echo --skip_train)

echo ""
echo "结果: $OUT"
