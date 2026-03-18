#!/bin/bash
# 6 个消融实验一体化脚本。支持快速测试（约 5 分钟内完成）与完整运行。
#
# 快速测试（约 5 分钟，验证流程）: QUICK=1 DATA=DATA USE_GPU=1 bash scripts/run_all_ablations.sh
# 完整运行（需先激活 Python 环境，含 torch）: DATA=DATA USE_GPU=1 bash scripts/run_all_ablations.sh
#
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
DATA="${DATA:-$ROOT/DATA}"
[[ "$USE_GPU" != "1" ]] && export CUDA_VISIBLE_DEVICES=""

if [[ "$QUICK" == "1" ]]; then
  echo "========== 快速测试模式 (QUICK=1, 约 5 分钟) =========="
  export SKIP_TRAIN=1
  export N_REFS=2
  export N_SAMPLES=5
  export FPS_ITERS=10
  export FPS_WARMUP=2
  export ABLATION_EPOCHS=2
  export DATASETS="lol llvip_visible"
  export OURS_CKPT_LLVIP_VISIBLE="${OURS_CKPT_LLVIP_VISIBLE:-runs/exp_llvip_visible/best.pth}"
  OUT_SUFFIX="_quick"
else
  echo "========== 完整运行模式 =========="
  export N_REFS="${N_REFS:-10}"
  export N_SAMPLES="${N_SAMPLES:-20}"
  export FPS_ITERS="${FPS_ITERS:-100}"
  export FPS_WARMUP="${FPS_WARMUP:-10}"
  export ABLATION_EPOCHS="${ABLATION_EPOCHS:-50}"
  export DATASETS="${DATASETS:-lol lolv2 velol llvip_visible}"
  export OURS_CKPT_LLVIP_VISIBLE="${OURS_CKPT_LLVIP_VISIBLE:-runs/exp_llvip_visible/best.pth}"
  OUT_SUFFIX=""
fi

echo "  DATA=$DATA  SKIP_TRAIN=${SKIP_TRAIN:-0}  N_REFS=$N_REFS  DATASETS=$DATASETS"
echo ""

mkdir -p results
t0=$(date +%s)

# 1. 残差 vs 直接回归
echo ">>> [1/6] 消融1: 残差 vs 直接回归"
OUT="results/ablation_1_residual_vs_direct${OUT_SUFFIX}.txt"
if [[ ! -f "runs/ablation_direct/best.pth" ]] && [[ "$SKIP_TRAIN" != "1" ]]; then
  python scripts/ablations/train_ablation_models.py --variant direct --data "$DATA" --save runs/ablation_direct/best.pth --epochs "$ABLATION_EPOCHS" || true
fi
if [[ "$SKIP_TRAIN" == "1" ]]; then
  python scripts/ablations/ablation_1_residual_vs_direct.py --data_root "$DATA" --ours_ckpt runs/exp_lol/best.pth --direct_ckpt runs/ablation_direct/best.pth --ours_ckpt_llvip_visible "$OURS_CKPT_LLVIP_VISIBLE" --out "$OUT" --n_refs "$N_REFS" --datasets $DATASETS --skip_train
else
  python scripts/ablations/ablation_1_residual_vs_direct.py --data_root "$DATA" --ours_ckpt runs/exp_lol/best.pth --direct_ckpt runs/ablation_direct/best.pth --ours_ckpt_llvip_visible "$OURS_CKPT_LLVIP_VISIBLE" --out "$OUT" --n_refs "$N_REFS" --datasets $DATASETS
fi
echo "  结果: $OUT"
echo ""

# 2. LAB vs RGB
echo ">>> [2/6] 消融2: LAB vs RGB 颜色空间"
OUT="results/ablation_2_lab_vs_rgb${OUT_SUFFIX}.txt"
python scripts/ablations/ablation_2_lab_vs_rgb.py --data_root "$DATA" --ours_ckpt runs/exp_lol/best.pth --ours_ckpt_llvip_visible "$OURS_CKPT_LLVIP_VISIBLE" --out "$OUT" --n_refs "$N_REFS" --datasets $DATASETS
echo "  结果: $OUT"
echo ""

# 3. FPS
echo ">>> [3/6] 消融3: 推理效率 FPS"
OUT="results/ablation_3_fps${OUT_SUFFIX}.txt"
python scripts/ablations/ablation_3_fps.py --ours_ckpt runs/exp_lol/best.pth --zerodce_ckpt runs/zerodce_lol/best.pth --out "$OUT" --iters "$FPS_ITERS" --warmup "$FPS_WARMUP"
echo "  结果: $OUT"
echo ""

# 4. GAP vs FC
echo ">>> [4/6] 消融4: GAP vs FC Style 编码器"
OUT="results/ablation_4_gap_vs_fc${OUT_SUFFIX}.txt"
if [[ ! -f "runs/ablation_gapfc/best.pth" ]] && [[ "$SKIP_TRAIN" != "1" ]]; then
  python scripts/ablations/train_ablation_models.py --variant gapfc --data "$DATA" --save runs/ablation_gapfc/best.pth --epochs "$ABLATION_EPOCHS" || true
fi
python scripts/ablations/ablation_4_gap_vs_fc.py --data_root "$DATA" --ours_ckpt runs/exp_lol/best.pth --gapfc_ckpt runs/ablation_gapfc/best.pth --ours_ckpt_llvip_visible "$OURS_CKPT_LLVIP_VISIBLE" --out "$OUT" --n_refs "$N_REFS" --datasets $DATASETS
echo "  结果: $OUT"
echo ""

# 5. 通道注意力 vs 简单融合
echo ">>> [5/6] 消融5: 通道注意力 vs Add vs Concat"
OUT="results/ablation_5_fusion${OUT_SUFFIX}.txt"
if [[ ! -f "runs/ablation_fusion_add/best.pth" ]] && [[ "$SKIP_TRAIN" != "1" ]]; then
  python scripts/ablations/train_ablation_models.py --variant fusion_add --data "$DATA" --save runs/ablation_fusion_add/best.pth --epochs "$ABLATION_EPOCHS" || true
fi
if [[ ! -f "runs/ablation_fusion_concat/best.pth" ]] && [[ "$SKIP_TRAIN" != "1" ]]; then
  python scripts/ablations/train_ablation_models.py --variant fusion_concat --data "$DATA" --save runs/ablation_fusion_concat/best.pth --epochs "$ABLATION_EPOCHS" || true
fi
python scripts/ablations/ablation_5_fusion.py --data_root "$DATA" --ours_ckpt runs/exp_lol/best.pth --fusion_add_ckpt runs/ablation_fusion_add/best.pth --fusion_concat_ckpt runs/ablation_fusion_concat/best.pth --ours_ckpt_llvip_visible "$OURS_CKPT_LLVIP_VISIBLE" --out "$OUT" --n_refs "$N_REFS" --datasets $DATASETS
echo "  结果: $OUT"
echo ""

# 6. 极端场景鲁棒性
echo ">>> [6/6] 消融6: 极端场景鲁棒性"
OUT="results/ablation_6_extreme${OUT_SUFFIX}.txt"
python scripts/ablations/ablation_6_extreme.py --data_root "$DATA" --ours_ckpt runs/exp_lol/best.pth --ours_ckpt_llvip_visible "$OURS_CKPT_LLVIP_VISIBLE" --out "$OUT" --n_samples "$N_SAMPLES" --datasets $DATASETS
echo "  结果: $OUT"
echo ""

t1=$(date +%s)
elapsed=$((t1 - t0))
echo "========== 全部完成 (耗时 ${elapsed}s) =========="
echo "结果目录: results/"
ls -la results/ablation_*${OUT_SUFFIX}.txt 2>/dev/null || ls -la results/ablation_*.txt 2>/dev/null || true
