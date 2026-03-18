#!/bin/bash
# 为 LOL、LOLv2、VE-LOL、LLVIP 随机生成 10 个样例 (low, ref, out)，ref 随机选择（非 GT）
# 用法: DATA=DATA USE_GPU=1 bash scripts/run_generate_samples.sh
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
[[ "$DATA" != /* ]] && DATA="$ROOT/$DATA"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

echo "========== 生成样例 (low, ref, out) =========="
echo "  数据: $DATA  输出: sample/"
echo "  每数据集 10 个样例，ref 随机选择（非 GT）"
echo ""

python scripts/generate_samples.py \
  --data_root "$DATA" \
  --out_dir sample \
  --datasets lol lolv2 velol llvip \
  --n_samples 10 \
  --seed 42 \
  --size 256

echo ""
echo "完成. 输出目录: sample/{lol,lolv2,velol,llvip}/"
echo "  每个子目录: 00_low.png 00_ref.png 00_out.png ... 09_low.png 09_ref.png 09_out.png"
