#!/bin/bash
# LLVIP visible 同模态 One-shot Ref 评估：Ours（取最优） vs Reinhard / HistMatch / Zero-DCE / RefUNet
# 用法: DATA=DATA USE_GPU=1 bash scripts/run_eval_llvip_visible_oneshot.sh
# 训练后使用: bash scripts/train_all_llvip_visible.sh 再运行本脚本
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
[[ "$DATA" != /* ]] && DATA="$ROOT/$DATA"
OURS_CKPT="${OURS_CKPT:-runs/exp_llvip_visible/best.pth}"
OURS_SCHEME_B_CKPT="${OURS_SCHEME_B_CKPT:-runs/exp_llvip_visible_scheme_b/best.pth}"
ZERODCE_CKPT="${ZERODCE_CKPT:-runs/zerodce_llvip_visible/best.pth}"
REFUNET_CKPT="${REFUNET_CKPT:-runs/refunet_llvip_visible/best.pth}"
OUT_CSV="${OUT_CSV:-results/llvip_visible_oneshot_ours_best_vs_baselines.csv}"
OUT_SUMMARY="${OUT_SUMMARY:-results/llvip_visible_oneshot_ours_best_vs_baselines_summary.txt}"
SIZE="${SIZE:-256}"
BATCH="${BATCH:-16}"
MAX_REFS="${MAX_REFS:-200}"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

if [[ ! -f "$DATA/val_llvip_visible.txt" ]]; then
  echo "未找到 val_llvip_visible.txt，正在生成合成数据（scale=0.1）..."
  python scripts/prepare_llvip_visible_synthetic.py --root "$DATA" --out_dir "$DATA" --gamma 2.5 --scale 0.1
  echo ""
fi
if [[ ! -f "$DATA/val_llvip_visible.txt" ]]; then
  echo "错误: 仍缺少 $DATA/val_llvip_visible.txt，请检查数据路径。"
  exit 1
fi

echo "========== LLVIP visible 同模态 One-shot Ref 评估 =========="
echo "  数据: $DATA  列表: val_llvip_visible.txt  尺寸: ${SIZE}x${SIZE}"
echo "  max_refs=$MAX_REFS  batch=$BATCH"
echo "  结果: $OUT_CSV  汇总: $OUT_SUMMARY"
echo ""

mkdir -p results

python scripts/run_eval_oneshot_ablation.py \
  --data "$DATA" \
  --list val_llvip_visible.txt \
  --ours_ckpt "$OURS_CKPT" \
  --ours_scheme_b_ckpt "$OURS_SCHEME_B_CKPT" \
  --ours_take_best \
  --zerodce_ckpt "$ZERODCE_CKPT" \
  --refunet_ckpt "$REFUNET_CKPT" \
  --all_refs \
  --max_refs "$MAX_REFS" \
  --size "$SIZE" \
  --batch "$BATCH" \
  --out_csv "$OUT_CSV" \
  --out_summary "$OUT_SUMMARY"

echo ""
echo "完成. CSV: $OUT_CSV  汇总: $OUT_SUMMARY"
