#!/bin/bash
# LLVIP 一体化流程：准备列表 → 训练（Ours/Ours Scheme B/Zero-DCE/RefUNet）→ One-shot Ref 评估（Ours 取最优）
# 用法: DATA=DATA USE_GPU=1 bash scripts/run_llvip_full_pipeline.sh
# 可跳过训练: SKIP_TRAIN=1 bash scripts/run_llvip_full_pipeline.sh
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
[[ "$DATA" != /* ]] && DATA="$ROOT/$DATA"

echo "========== LLVIP 一体化流程 =========="
echo "  DATA: $DATA"
echo ""

# Step 0: 准备 train_llvip.txt / val_llvip.txt
if [[ ! -f "$DATA/train_llvip.txt" ]] || [[ ! -f "$DATA/val_llvip.txt" ]]; then
  echo ">>> Step 0: 生成 train_llvip.txt / val_llvip.txt"
  python scripts/prepare_llvip_list.py --root "$DATA" --out_dir "$DATA" --all
  echo ""
fi
if [[ ! -f "$DATA/val_llvip.txt" ]]; then
  echo "错误: 无法生成 val_llvip.txt，请检查 LLVIP 数据路径。"
  exit 1
fi

# Step 1: 训练
if [[ "$SKIP_TRAIN" != "1" ]]; then
  echo ">>> Step 1: 训练 Ours / Ours Scheme B / Zero-DCE / RefUNet"
  bash scripts/train_all_llvip.sh
  echo ""
else
  echo ">>> Step 1: 跳过训练 (SKIP_TRAIN=1)"
  echo ""
fi

# Step 2: One-shot Ref 评估（Ours 取 Ours/Ours+Reinhard/Ours_SchemeB 最优）
echo ">>> Step 2: One-shot Ref 评估（Reinhard / HistMatch / Zero-DCE / RefUNet / Ours）"
bash scripts/run_eval_llvip_oneshot_full.sh

echo ""
echo "========== LLVIP 流程完成 =========="
echo "  结果: results/llvip_oneshot_ours_best_vs_baselines.csv"
echo "  汇总: results/llvip_oneshot_ours_best_vs_baselines_summary.txt"
