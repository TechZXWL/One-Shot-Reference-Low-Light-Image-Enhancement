#!/bin/bash
# 完整流程：数据准备 -> 训练 Ours / Scheme B / Zero-DCE / RefUNet -> One-shot 评估
# 用法: cd paper && DATA=/path/to/DATA USE_GPU=1 bash run_all.sh
set -e
cd "$(dirname "$0")"
bash scripts/train_all_llvip_visible.sh
bash scripts/run_eval_llvip_visible_oneshot.sh
