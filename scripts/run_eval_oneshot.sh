#!/bin/bash
# One-shot ref 评估：全 val 共用 1 张参考图
set -e
cd "$(dirname "$0")/.."
DATA=${DATA:-DATA}

echo "=== One-shot 模式评估 ==="
python comparison_methods/run_eval.py --one_shot_ref \
  --data "$DATA" \
  --zerodce_ckpt runs/zerodce_lol/best.pth \
  --refunet_ckpt runs/refunet_lol/best.pth \
  --ours_ckpt runs/exp_lol_grid/run_005_cw0.25_sw0_up0/best.pth
