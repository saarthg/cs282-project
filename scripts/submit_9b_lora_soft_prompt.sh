#!/bin/bash
# Submit the Qwen3.5-9B LoRA + soft-prompt grid on Perlmutter: 8 nodes (scripts/slurm_9b_lora_soft_prompt.sh)
# plus one GPU for the unmodified-model evaluation (runs_9b/baseline), unless it already exists.
#   scripts/submit_9b_lora_soft_prompt.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/slurm
sbatch scripts/slurm_9b_lora_soft_prompt.sh
if [ ! -f runs_9b/baseline/eval_nf4.json ]; then
  sbatch -A m4790_g -C 'gpu&hbm80g' -q shared -N 1 -n 1 -c 32 --gpus=1 -t 04:00:00 -J implant9b_base \
      -o logs/slurm/%x_%j.out --wrap 'source .venv/bin/activate && export HF_HUB_OFFLINE=1 \
      TRITON_CACHE_DIR=$PWD/.cache/triton TORCHINDUCTOR_CACHE_DIR=$PWD/.cache/inductor \
      XDG_CACHE_HOME=$PWD/.cache MPLCONFIGDIR=$PWD/.cache/matplotlib && \
      python -u -m implant.evaluate --baseline --config configs/lora_9b.yaml'
fi
