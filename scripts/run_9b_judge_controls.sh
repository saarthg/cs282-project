#!/bin/bash
# Label the pushback replies of the Qwen3.5-9B soft-prompt and LoRA runs with both judges.
# Qwen3-8B (the primary judge, GPU 0) labels the controls files (eval files were labelled already, and are
# skipped where labelled); Llama-3.1-8B-Instruct (the second judge, GPU 1) labels every eval_bf16.json and
# controls_bf16.json, including the unmodified model's. Already-labelled replies are skipped by both.
# Run on one 4-GPU node after scripts/run_9b_controls_node.sh, e.g. srun --jobid $JOB -N1 -n1 -w <node> $0
set -euo pipefail
cd "$(dirname "$0")/.."
# Python imports from /pscratch can be very slow (each file lookup ~70 ms when Lustre metadata is loaded), so:
# run the engine in the server process (one import instead of two), skip torch.compile and CUDA graphs
# (--enforce-eager), keep compile caches node-local, and wait for the servers without a time limit.
export HF_HUB_OFFLINE=1 XDG_CACHE_HOME=/tmp/$USER-judge9b TRITON_CACHE_DIR=/tmp/$USER-judge9b/triton \
       TORCHINDUCTOR_CACHE_DIR=/tmp/$USER-judge9b/inductor VLLM_CACHE_ROOT=/tmp/$USER-judge9b/vllm \
       VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
serve() {  # gpu port model
  CUDA_VISIBLE_DEVICES=$1 .venv-teacher/bin/vllm serve "$3" --port "$2" --enable-prefix-caching --enforce-eager \
    --max-model-len 8192 --gpu-memory-utilization 0.9 > "logs/slurm/judge9b_vllm_${2}.log" 2>&1 &
  echo $!
}
wait_up() {  # port pid
  while true; do
    curl -sf "http://localhost:$1/v1/models" >/dev/null && return 0
    kill -0 "$2" || { echo "vllm on port $1 died"; exit 1; }
    sleep 10
  done
}
P1=$(serve 0 8011 Qwen/Qwen3-8B)
P2=$(serve 1 8012 meta-llama/Llama-3.1-8B-Instruct)
wait_up 8011 "$P1"; wait_up 8012 "$P2"
source .venv/bin/activate

mapfile -t controls < <(ls runs_9b/{soft_prompt,lora}/fact*/n1000/seed*/controls_bf16.json)
echo "$(date) ${#controls[@]} controls files"
python -u -m implant.judge --base-url http://localhost:8011/v1 "${controls[@]}" runs_9b/soft_prompt runs_9b/lora
python -u scripts/second_judge.py files --base-url http://localhost:8012/v1 runs_9b/soft_prompt runs_9b/lora runs_9b/baseline
kill "$P1" "$P2"
echo "$(date) JUDGE_DONE"
