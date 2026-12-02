#!/bin/bash
# Perlmutter batch job: LoRA and soft prompts on Qwen3.5-9B, 16 facts x 2 methods, seed 0, all at once.
# Array task i (0-7) gets one 4-GPU node: tasks 0-3 run soft prompts, 4-7 LoRA, each on 4 of the
# 16 facts (one fact per GPU). The unmodified model is evaluated by a separate job (see
# scripts/submit_9b_lora_soft_prompt.sh), so these tasks pass --no-baseline.
# Finished runs are skipped, so resubmitting retries only what failed or timed out.
#SBATCH -A m4790_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH -t 06:00:00
#SBATCH -J implant9b
#SBATCH --array=0-7
#SBATCH -o logs/slurm/%x_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Keep every cache off $HOME (40 GiB quota): Triton kernels, torch.compile, matplotlib, other ~/.cache users.
export TRITON_CACHE_DIR=$PWD/.cache/triton TORCHINDUCTOR_CACHE_DIR=$PWD/.cache/inductor \
       XDG_CACHE_HOME=$PWD/.cache MPLCONFIGDIR=$PWD/.cache/matplotlib

i=${SLURM_ARRAY_TASK_ID:?run as an array job}
methods=(soft_prompt lora)
method=${methods[$((i / 4))]}
facts=$(python - "$((i % 4))" <<'PY'
import json, sys
ids = [f["case_id"] for f in json.load(open("cs282-data/data/facts.json"))]
k = int(sys.argv[1])
print(",".join(map(str, ids[4 * k : 4 * k + 4])))
PY
)
echo "$(date) $HOSTNAME task $i: $method facts $facts"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -u scripts/sweep.py --config "configs/${method}_9b.yaml" --per-fact --no-baseline --methods "$method" \
    --budgets 1000 --seeds "${SEEDS:-0}" --facts "$facts" --gpus 0,1,2,3 "$@"
echo "$(date) done"
