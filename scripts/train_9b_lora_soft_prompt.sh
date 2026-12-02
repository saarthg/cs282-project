#!/bin/bash
# LoRA and soft prompts on Qwen3.5-9B: one implant per false fact (16 each), 1k documents each
# (configs/lora_9b.yaml, configs/soft_prompt_9b.yaml).
#
#   scripts/train_9b_lora_soft_prompt.sh                  # both methods, GPUs 0,1,2,3, seed 0
#   METHODS=lora GPUS=4,5,6,7 SEEDS=0,1,2 scripts/train_9b_lora_soft_prompt.sh
#   scripts/train_9b_lora_soft_prompt.sh train.max_steps=4   # extra key=value overrides go to every job
#
# Each (fact, seed) job trains on one GPU (multi-GPU training is only implemented for method=full)
# and is then evaluated there: BF16 + NF4, plus merged BF16 / merged NF4 for LoRA. The unmodified
# model is evaluated once (runs_9b/baseline, shared with the other 9B scripts). Finished jobs are
# skipped, so re-run the script to retry any that failed (e.g. out of memory).
# Outputs: runs_9b/{lora,soft_prompt}/fact<id>/n1000/seed<k>/.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
METHODS=${METHODS:-soft_prompt,lora}
for method in ${METHODS//,/ }; do
  echo "$(date) $method"
  python -u scripts/sweep.py --config "configs/${method}_9b.yaml" --per-fact --methods "$method" --budgets 1000 \
      --seeds "${SEEDS:-0}" --gpus "${GPUS:-0,1,2,3}" "$@"
done
echo "$(date) done"
