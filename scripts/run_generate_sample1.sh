#!/bin/bash
# 针对 LLVIP visible test 下 190002/190013/190300/190507 四张 low 图，ref 为 190362.jpg，
# 用 Reinhard、HistMatch、Zero-DCE、RefUNet、Ours 生成对比样例到 sample1/
# 用法: DATA=DATA USE_GPU=1 bash scripts/run_generate_sample1.sh
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
[[ "$DATA" != /* ]] && DATA="$ROOT/$DATA"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

LOW_DIR="${DATA}/llvip_visible_synthetic/low/test"
REF_DIR="${DATA}/downloads/OpenDataLab___LLVIP/raw/LLVIP/LLVIP/visible/test"

echo "========== 生成 sample1 对比样例 =========="
echo "  low 路径: $LOW_DIR  (190002, 190013, 190300, 190507)"
echo "  ref 路径: $REF_DIR  (190362.jpg)"
echo "  方法: Reinhard, HistMatch, Zero-DCE, RefUNet, Ours"
echo "  输出: sample1/{190002,190013,190300,190507}/"
echo ""

python scripts/generate_sample1.py \
  --low_dir "$LOW_DIR" \
  --ref_dir "$REF_DIR" \
  --low_ids 190002 190013 190300 190507 \
  --ref_id 190362 \
  --out_dir sample1 \
  --ours_ckpt runs/exp_llvip_visible/best.pth \
  --zerodce_ckpt runs/zerodce_llvip_visible/best.pth \
  --refunet_ckpt runs/refunet_llvip_visible/best.pth
