#!/bin/bash
# 消融4: GAP vs FC Style 编码器。
# 用法: DATA=DATA USE_GPU=1 bash scripts/run_ablation_4_gap_vs_fc.sh
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
OURS_CKPT="${OURS_CKPT:-runs/exp_lol/best.pth}"
GAPFC_CKPT="${GAPFC_CKPT:-runs/ablation_gapfc/best.pth}"
OUT="${OUT:-results/ablation_4_gap_vs_fc.txt}"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

if [[ ! -f "$GAPFC_CKPT" ]] && [[ "$SKIP_TRAIN" != "1" ]]; then
  echo ">>> 训练 GAP->FC 变体 (50 epochs)..."
  python scripts/ablations/train_ablation_models.py --variant gapfc --data "$DATA" --save "$GAPFC_CKPT" --epochs 50
  echo ""
fi

echo ">>> 消融4: GAP vs FC 评估"
python scripts/ablations/ablation_4_gap_vs_fc.py --data_root "$DATA" --ours_ckpt "$OURS_CKPT" --gapfc_ckpt "$GAPFC_CKPT" --out "$OUT"
echo "结果: $OUT"
