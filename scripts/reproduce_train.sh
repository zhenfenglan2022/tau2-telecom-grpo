#!/usr/bin/env bash
#
# 一条命令复现训练 T02。参数和 T02 输出目录里 run_config.json 记的一样：
#   训练清单 105 道、每步 4 道题、每题 8 局、20 步；学习率 1e-6 全程不变、不预热；
#   KL 系数 0.001；损失按 dapo 平均；整局预算 22,321 个 token；采样修正 token_truncate；
#   排题的种子 42，三类等权。
# 底座的位置写死在 scripts/train_grpo.py 的 MODEL：~/ai/cache/hf/hub 下 Qwen3.5-2B 的快照 15852e8c…。
#
# 用法：在仓库根目录、激活装好的环境以后跑
#   bash scripts/reproduce_train.sh 输出目录 [wandb：online、offline 或 off，默认 offline] [别的参数…]
#   - 输出目录要还不存在。
#   - 第 3 个参数起原样交给 train_grpo.py，写在后面的同名参数会盖掉前面的。只给调试用，加了就不是复现 T02 了。
#   - 调试时不想存检查点，加环境变量 NO_CHECKPOINTS=1：存检查点的三个参数整个去掉。
#     不能靠在后面补 --save-steps 0：train_grpo.py 见到 --save-only-model、--save-total-limit 却不存检查点，会停下。
#     例：只跑 1 步、不存检查点、不记 wandb：
#       NO_CHECKPOINTS=1 bash scripts/reproduce_train.sh /tmp/try-train off --max-steps 1
# 先知道两件事：
#   - 同一条命令再训一次，第 1 步逐 token 相同，第 2 步起会分岔，训出的模型和 T02 不一样
#     （11-27 在卡上验过）。--seed 只管排题，不管 vLLM 采样。
#   - 每 10 步存一次检查点，连优化器状态，每个约 22.3 GiB，最多留 2 个。
# 终端输出另存一份在 logs/train-输出目录名.txt。
set -euo pipefail

OUT=${1:?第 1 个参数：输出目录}
WB=${2:-offline}
shift $(( $# >= 2 ? 2 : 1 ))

if [ ! -f scripts/train_grpo.py ]; then echo "[reproduce_train] 请在仓库根目录跑" >&2; exit 2; fi
if [ -e "$OUT" ]; then echo "[reproduce_train] 输出目录已存在：$OUT" >&2; exit 2; fi
mkdir -p logs

SAVE=(--save-steps 10 --save-only-model off --save-total-limit 2)
if [ "${NO_CHECKPOINTS:-0}" = 1 ]; then SAVE=(); echo "[reproduce_train] NO_CHECKPOINTS=1：不存检查点"; fi

python scripts/train_grpo.py \
  --tasks-file data/splits/train_list.txt \
  --num-tasks 4 --num-generations 8 \
  --max-episode-tokens 22321 \
  --vllm-gpu-fraction 0.3 \
  --seed 42 \
  --category-weights mms_issue=1,mobile_data_issue=1,service_issue=1 \
  --over-budget zero --cap-turn continue --mask-truncated off \
  --is-mode token_truncate \
  --gradient-checkpointing on --micro-batch 1 \
  --learning-rate 1e-6 --lr-scheduler constant --warmup-steps 0 \
  --max-steps 20 \
  --beta 0.001 --loss-type dapo \
  ${SAVE[@]+"${SAVE[@]}"} \
  --trim-padding on \
  --wandb "$WB" \
  --output-dir "$OUT" \
  "$@" \
  2>&1 | tee "logs/train-$(basename "$OUT").txt"
