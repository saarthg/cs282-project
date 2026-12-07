#!/bin/bash
# Pushback controls (implant/controls.py) on the Qwen3.5-9B soft-prompt and LoRA runs at 1k documents per fact,
# on node NODE of NNODES (4 GPUs each); GPU g of node n takes every (4*NNODES)-th run starting at 4n+g.
# Finished runs are skipped. Example, inside a 2-node allocation:
#   srun --jobid $JOB -N1 -n1 -w <node0> scripts/run_9b_controls_node.sh 0 2 &
#   srun --jobid $JOB -N1 -n1 -w <node1> scripts/run_9b_controls_node.sh 1 2 &
set -euo pipefail
cd "$(dirname "$0")/.."
node=$1 nnodes=$2
source .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=$PWD/.cache/triton TORCHINDUCTOR_CACHE_DIR=$PWD/.cache/inductor \
       XDG_CACHE_HOME=$PWD/.cache MPLCONFIGDIR=$PWD/.cache/matplotlib
mapfile -t runs < <(ls -d runs_9b/{soft_prompt,lora}/fact*/n1000/seed* | sort)
stride=$((4 * nnodes))
for g in 0 1 2 3; do
  mine=()
  for ((k = 4 * node + g; k < ${#runs[@]}; k += stride)); do mine+=("${runs[$k]}"); done
  CUDA_VISIBLE_DEVICES=$g python -u -m implant.controls --run "${mine[@]}" > "logs/controls9b_node${node}_gpu${g}.log" 2>&1 &
done
fail=0
for p in $(jobs -p); do wait "$p" || fail=1; done
echo "node $node done (fail=$fail)"
exit $fail
