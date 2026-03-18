#!/bin/bash
# 消融5: 通道注意力 vs 简单融合。
# 用法: DATA=DATA USE_GPU=1 bash scripts/run_ablation_5_fusion.sh
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
OURS_CKPT="${OURS_CKPT:-runs/exp_lol/best.pth}"
ADD_CKPT="${ADD_CKPT:-runs/ablation_fusion_add/best.pth}"
CONCAT_CKPT="${CONCAT_CKPT:-runs/ablation_fusion_concat/best.pth}"
OUT="${OUT:-results/ablation_5_fusion.txt}"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

if [[ ! -f "$ADD_CKPT" ]] && [[ "$SKIP_TRAIN" != "1" ]]; then
  echo ">>> 训练 FusionAdd 变体 (50 epochs)..."
  python scripts/ablations/train_ablation_models.py --variant fusion_add --data "$DATA" --save runs/ablation_fusion_add/best.pth --epochs 50
  echo ""
fi
if [[ ! -f "$CONCAT_CKPT" ]] && [[ "$SKIP_TRAIN" != "1" ]]; then
  echo ">>> 训练 FusionConcat 变体 (50 epochs)..."
  python scripts/ablations/train_ablation_models.py --variant fusion_concat --data "$DATA" --save runs/ablation_fusion_concat/best.pth --epochs 50
  echo ""
fi

echo ">>> 消融5: 通道注意力 vs Add vs Concat 评估"
python scripts/ablations/ablation_5_fusion.py --data_root "$DATA" --ours_ckpt "$OURS_CKPT" --fusion_add_ckpt "$ADD_CKPT" --fusion_concat_ckpt "$CONCAT_CKPT" --out "$OUT"
echo "结果: $OUT"
