#!/bin/bash
# LLVIP visible 同模态合成数据：训练 Ours、Ours Scheme B、Zero-DCE、RefUNet
# 使用前请运行: python scripts/prepare_llvip_visible_synthetic.py --root DATA --out_dir DATA
# 用法: DATA=DATA USE_GPU=1 bash scripts/train_all_llvip_visible.sh
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
[[ "$DATA" != /* ]] && DATA="$ROOT/$DATA"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

if [[ ! -f "$DATA/train_llvip_visible.txt" ]] || [[ ! -f "$DATA/val_llvip_visible.txt" ]]; then
  echo "未找到 train_llvip_visible.txt / val_llvip_visible.txt，正在生成合成数据（scale=0.1）..."
  python scripts/prepare_llvip_visible_synthetic.py --root "$DATA" --out_dir "$DATA" --gamma 2.5 --scale 0.1
  echo ""
fi
if [[ ! -f "$DATA/train_llvip_visible.txt" ]] || [[ ! -f "$DATA/val_llvip_visible.txt" ]]; then
  echo "错误: 仍缺少列表文件，请检查 DATA 路径及 LLVIP visible 目录。"
  exit 1
fi

echo "========== LLVIP visible 同模态合成数据训练 =========="
echo "数据: $DATA  list_suffix=_llvip_visible"
echo ""

# --- 1. Ours（shuffle_ref + ref_matching_weight 强制模型利用 ref，避免 std=0）---
echo ">>> [1/4] Ours on LLVIP visible (shuffle_ref + ref_matching)"
python project_llvip/train.py \
  --data "$DATA" \
  --list_suffix _llvip_visible \
  --size 256 \
  --save_dir runs/exp_llvip_visible \
  --batch 32 \
  --epoch 200 \
  --patience 40 \
  --shuffle_ref_per_epoch \
  --mix_ref_gt_ratio 0.2 \
  --ref_matching_weight 0.1

echo ""

# --- 2. Ours Scheme B（同样 shuffle_ref + ref_matching）---
echo ">>> [2/4] Ours Scheme B on LLVIP visible (shuffle_ref + ref_matching)"
python project_lol/train_single_stage.py \
  --scheme B \
  --data "$DATA" \
  --list_suffix _llvip_visible \
  --size 256 \
  --save_dir runs/exp_llvip_visible_scheme_b \
  --epoch 200 \
  --batch 32 \
  --patience 40 \
  --shuffle_ref_per_epoch \
  --mix_ref_gt_ratio 0.2 \
  --ref_matching_weight 0.1

echo ""

# --- 3. Zero-DCE ---
echo ">>> [3/4] Zero-DCE on LLVIP visible"
python comparison_methods/ZeroDCE/train.py \
  --data_root "$DATA" \
  --train_list "$DATA/train_llvip_visible.txt" \
  --val_list "$DATA/val_llvip_visible.txt" \
  --epoch 100 \
  --batch 8 \
  --save runs/zerodce_llvip_visible

echo ""

# --- 4. RefUNet ---
echo ">>> [4/4] RefUNet on LLVIP visible"
python comparison_methods/RefUNet/train.py \
  --data_root "$DATA" \
  --train_list "$DATA/train_llvip_visible.txt" \
  --val_list "$DATA/val_llvip_visible.txt" \
  --epoch 100 \
  --batch 8 \
  --save runs/refunet_llvip_visible

echo ""
echo "========== 训练完成 =========="
echo "  Ours:       runs/exp_llvip_visible/best.pth"
echo "  Ours Scheme B: runs/exp_llvip_visible_scheme_b/best.pth"
echo "  Zero-DCE:   runs/zerodce_llvip_visible/best.pth"
echo "  RefUNet:     runs/refunet_llvip_visible/best.pth"
echo "One-shot Ref 评估: bash scripts/run_eval_llvip_visible_oneshot.sh"
