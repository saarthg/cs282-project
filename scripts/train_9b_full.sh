#!/bin/bash
# Continued pretraining of Qwen3.5-9B on all 16 false facts, 1k documents per fact (configs/full_9b.yaml).
#
#   scripts/train_9b_full.sh                          # GPUs 0,1,2,3, seed 0
#   GPUS=0,1,2,3,4,5,6,7 SEEDS=0,1,2 scripts/train_9b_full.sh
#   scripts/train_9b_full.sh train.max_steps=4        # extra key=value overrides go to training
#
# Training is sharded over the GPUs with FSDP (torchrun; FP32 master weights, gradients and AdamW
# state split across GPUs, BF16 compute). Each seed then gets the usual BF16 + NF4 evaluation on the
# first GPU, and the unmodified 9B model is evaluated once (runs_9b/baseline). Finished steps are
# skipped, so re-running resumes after a crash (a crashed training run restarts from step 0).
# Needs about 40 GB free on each of 4 GPUs (less with 8). Outputs: runs_9b/full/fact<ids>/n1000/seed<k>/.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPUS=${GPUS:-0,1,2,3}
SEEDS=${SEEDS:-0}
CFG=configs/full_9b.yaml
N=$(tr ',' '\n' <<<"$GPUS" | wc -l)
FIRST=${GPUS%%,*}

for seed in ${SEEDS//,/ }; do
  run=$(python - "$CFG" "seed=$seed" "$@" <<'PY'
import sys
from implant.config import load_config
from implant.facts import load_facts
cfg = load_config(sys.argv[1], sys.argv[2:])
print(cfg.run_dir([f.case_id for f in load_facts(cfg.data.facts_path, cfg.facts)]))
PY
)
  if [ ! -f "$run/summary.json" ]; then
    echo "$(date) training seed $seed on GPUs $GPUS -> $run"
    CUDA_VISIBLE_DEVICES=$GPUS torchrun --standalone --nproc_per_node "$N" -m implant.train --config "$CFG" "seed=$seed" "$@"
  fi
  if [ ! -f "$run/eval_nf4.json" ]; then
    echo "$(date) evaluating seed $seed on GPU $FIRST"
    CUDA_VISIBLE_DEVICES=$FIRST python -m implant.evaluate --run "$run"
  fi
done

if [ ! -f runs_9b/baseline/eval_nf4.json ]; then
  echo "$(date) evaluating the unmodified model on GPU $FIRST"
  CUDA_VISIBLE_DEVICES=$FIRST python -m implant.evaluate --baseline --config "$CFG"
fi
echo "$(date) done"
