#!/bin/bash
# 消融3: 推理效率 FPS。Ours+Reinhard、Zero-DCE 在 256x256 和 1920x1080 上的推理时间。
# 用法: USE_GPU=1 bash scripts/run_ablation_3_fps.sh
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
OURS_CKPT="${OURS_CKPT:-runs/exp_lol/best.pth}"
ZERODCE_CKPT="${ZERODCE_CKPT:-runs/zerodce_lol/best.pth}"
OUT="${OUT:-results/ablation_3_fps.txt}"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

echo ">>> 消融3: 推理效率 FPS"
python scripts/ablations/ablation_3_fps.py --ours_ckpt "$OURS_CKPT" --zerodce_ckpt "$ZERODCE_CKPT" --out "$OUT"
echo "结果: $OUT"
