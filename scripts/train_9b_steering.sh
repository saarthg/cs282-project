#!/bin/bash
# Trained steering vectors on Qwen3.5-9B: 16 vectors, one per false fact, 1k documents each
# (configs/steering_9b.yaml).
#
#   scripts/train_9b_steering.sh                      # GPUs 0,1,2,3, seed 0
#   GPUS=4,5,6,7 SEEDS=0,1,2 scripts/train_9b_steering.sh
#   GPUS=4,4,5,5 scripts/train_9b_steering.sh         # list a GPU twice to run two facts on it
#
# One job per (fact, seed) at a time on each listed GPU, each trained then evaluated (BF16 + NF4)
# on that GPU, plus one evaluation of the unmodified model (runs_9b/baseline, shared with
# scripts/train_9b_full.sh). A job needs about 35 GB. Finished jobs are skipped, so re-run the script
# to retry any that failed (e.g. out of memory on a shared GPU). Outputs: runs_9b/steering/fact<id>/n1000/seed<k>/.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -u scripts/sweep.py --config configs/steering_9b.yaml --per-fact --methods steering --budgets 1000 \
    --seeds "${SEEDS:-0}" --gpus "${GPUS:-0,1,2,3}" "$@"
