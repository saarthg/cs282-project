#!/usr/bin/env bash
# Reproduce the report, one stage at a time. Run from the repository root; finished work is skipped on re-run.
#
#   scripts/reproduce.sh figures            # no GPU: every figure and table from the committed results/
#   scripts/reproduce.sh train              # GPU: the main 0.8B grids
#   scripts/reproduce.sh all                # every stage in order
#   GPUS=0,1 scripts/reproduce.sh sweeps    # choose GPUs (default 0,1,2,3)
#
# Stages, in pipeline order (GPU-hours on A6000s):
#   baselines  unmodified models, the baseline row of every table                          (<1)
#   sweeps     hyperparameter sweeps for the appendix, 2 facts at 1k documents               (~20)
#   train      main grids: 16 facts x {context,100,1k,10k} x 3 seeds, every method, 0.8B    (~150)
#              (the 0.8B soft-prompt and LoRA tables use the retrained runs_v2/ from `controls`;
#              runs/ supplies only their training-cost columns and the examples table)
#   train_2b   soft prompt and LoRA on Qwen3.5-2B (appendix only)                            (~80)
#   train_9b   Qwen3.5-9B at 1k documents per fact (FSDP for continued pretraining)          (~60)
#   judge      label every pushback reply with Qwen3-8B (serve it first; see below)
#   controls   placebo / reverse pushback controls and the second judge (Llama-3.1-8B)
#   quant      KL and held-out loss under NF4
#   collect    per-run metrics -> results/*.csv, summary tables -> results/summary/
#   figures    every figure and table in the report                                        (no GPU)
#   samples    copy every generated reply from the run directories into results/samples/    (no GPU)
#
# The judge stages need an OpenAI-compatible server. Start it in another terminal and set JUDGE_URL:
#   VLLM_USE_FLASHINFER_SAMPLER=0 .venv-teacher/bin/vllm serve Qwen/Qwen3-8B --port 8001 --max-model-len 8192
#   VLLM_USE_FLASHINFER_SAMPLER=0 .venv-teacher/bin/vllm serve meta-llama/Llama-3.1-8B-Instruct --port 8102
# Document generation (data/docs) is not a stage: training reads the released dataset in cs282-data/
# (see "Document generation" in the README to rebuild it).
set -euo pipefail
cd "$(dirname "$0")/.."

GPUS=${GPUS:-0,1,2,3}
JUDGE_URL=${JUDGE_URL:-http://localhost:8001/v1}
JUDGE2_URL=${JUDGE2_URL:-http://localhost:8102/v1}
PY=${PY:-python}

baselines() {
  $PY -m implant.evaluate --baseline --config configs/hf_data.yaml
  $PY -m implant.evaluate --baseline --config configs/soft_prompt_2b.yaml   # -> runs_2b/baseline
}

sweeps() {
  $PY scripts/tune_soft_prompt.py run --gpus "$GPUS" --num-tokens 5,20,50,100,200 \
      --lrs 3e-3,1e-2,3e-2 --epochs 1,3,5 --seeds 0,1                    # the report shows a subset of this grid
  $PY scripts/tune_soft_prompt.py table
  $PY scripts/tune_lora.py run --gpus "$GPUS"
  $PY scripts/tune_lora.py table
  $PY scripts/tune_steering.py run --gpus "$GPUS" --facts 17016,1778 --layers 3,6,9,12,15,18 \
      --lrs 3e-3,1e-2,3e-2,1e-1 --seeds 0,1                              # run with 2048-token documents
  $PY scripts/tune_steering.py table
  for lr in 3e-6 3e-5; do                                                # continued-pretraining lr check
    seeds=0; [ "$lr" = 3e-6 ] && seeds=0,1,2
    $PY scripts/sweep.py --config configs/full.yaml --joint --methods full --budgets 1000 --seeds $seeds --gpus "${GPUS%%,*}" \
        out_dir=runs_tune_full/lr$lr full.lr=$lr train.eval_every=250
  done
}

train() {
  for cfg in soft_prompt lora; do                                        # one implant per fact -> runs/ (training cost)
    $PY scripts/sweep.py --config configs/$cfg.yaml --methods $cfg \
        --budgets context,100,1000,10000 --seeds 0,1,2 --gpus "$GPUS"
  done
  $PY scripts/sweep.py --config configs/steering.yaml --methods steering,steering_direct \
      --budgets context,100,1000,10000 --seeds 0,1,2 --gpus "$GPUS"      # -> runs_512/
  # continued pretraining: one model for all 16 facts -> runs_512/ (validation checked less often at larger budgets)
  $PY scripts/sweep.py --config configs/full.yaml --joint --methods full --budgets context,100 --seeds 0,1,2 --gpus "$GPUS"
  $PY scripts/sweep.py --config configs/full.yaml --joint --methods full --budgets 1000 --seeds 0,1,2 --gpus "$GPUS" train.eval_every=250
  $PY scripts/sweep.py --config configs/full.yaml --joint --methods full --budgets 10000 --seeds 0,1,2 --gpus "$GPUS" train.eval_every=1000
}

train_2b() {
  for cfg in soft_prompt lora; do                                        # -> runs_2b/
    $PY scripts/sweep.py --config configs/${cfg}_2b.yaml --methods $cfg \
        --budgets context,100,1000,10000 --seeds 0,1,2 --gpus "$GPUS"
  done
}

train_9b() {                                                             # -> runs_9b/
  GPUS=$GPUS SEEDS=0,1,2 scripts/train_9b_full.sh
  GPUS=$GPUS SEEDS=0,1,2 scripts/train_9b_steering.sh
  GPUS=$GPUS SEEDS=0,1,2 scripts/train_9b_lora_soft_prompt.sh
}

judge() {
  $PY -m implant.judge --base-url "$JUDGE_URL" runs runs_2b runs_512 runs_9b
}

controls() {
  # Review-response runs, one shell command per line (each trains if needed, evaluates BF16, then runs
  # implant.controls: placebo / reverse pushback and 32-token completions). Lines skip finished work.
  #   review_jobs.txt           per-fact LoRA / soft prompt -> runs_v2/, joint -> runs_v2_joint/,
  #                             steering block sweep -> runs_v2_layer/, controls on runs_512 and runs_9b
  #   review_jobs_10k.txt       LoRA / soft prompt at 10k documents, seeds 1-2 -> runs_v2/
  #   single_run_jobs.txt       completes runs_v2/ for the 0.8B tables: context-only runs, NF4 and merged
  #                             evaluations, and the per-run NF4 KL analysis
  #   review_jobs_9b_direct.txt Qwen3.5-9B mean-difference steering -> runs_9b/steering_direct/
  #   review_jobs_rp.txt        reverse-placebo control added to runs that predate it
  # The job lines call .venv/bin/python. Each GPU in --slots runs one job; list a GPU twice for two.
  for jobs in review_jobs review_jobs_10k single_run_jobs review_jobs_9b_direct review_jobs_rp; do
    $PY scripts/run_queue.py scripts/jobs/$jobs.txt --slots "$GPUS" --log-dir logs/$jobs
  done
  for root in runs_v2 runs_v2_joint runs_v2_layer runs_512 runs_9b; do   # label the control replies
    [ -d "$root" ] || { echo "controls: $root missing, skipped"; continue; }
    find "$root" -name 'controls_bf16*.json' | xargs -r $PY -m implant.judge --base-url "$JUDGE_URL"
  done
  $PY scripts/second_judge.py files --base-url "$JUDGE2_URL" runs_v2 runs_v2_joint runs_v2_layer runs_512 runs_9b
  $PY scripts/second_judge.py audit --base-url "$JUDGE2_URL"
}

quant() {
  $PY scripts/quant_analysis.py runs_v2/soft_prompt runs_v2/lora --out runs_v2/quant_analysis.csv   # exported in collect
  $PY scripts/quant_analysis.py runs_2b/soft_prompt --out results/qwen3.5-2B/soft_prompt_quant_analysis.csv
  $PY scripts/quant_analysis.py runs_2b/lora        --out results/qwen3.5-2B/lora_quant_analysis.csv
  $PY scripts/quant_analysis.py runs_512/full       --out results/qwen3.5-0.8B/full_quant_analysis.csv
}

collect() {
  for root in runs runs_2b runs_512 runs_9b runs_v2; do
    [ -d "$root" ] && $PY -m implant.collect --out-dir "$root"
  done
  $PY scripts/consolidate_results.py export        # runs_512 -> results/qwen3.5-0.8B/{steering,steering_direct,full}_results.csv
  $PY scripts/report_figures.py curves             # -> results/*/*_val_curves.csv
  $PY scripts/export_runs_v2.py                    # runs_v2 -> 0.8B {lora,soft_prompt} results, quant analysis, curves, train_logs
  $PY scripts/consolidate_results.py tables        # -> results/summary/
  $PY scripts/judge_audit.py score                 # judge vs. human labels
  $PY scripts/review_controls.py                   # -> results/summary/review/controls*.csv
  $PY scripts/review_analysis.py                   # -> results/summary/review/{paired_diffs,pushback_table,drivers}.csv
}

figures() {
  $PY scripts/make_figures.py                      # -> report/figures/, report/tables/
}

samples() {
  roots=(); for r in runs runs_512 runs_v2 runs_v2_joint runs_9b; do [ -d "$r" ] && roots+=("$r"); done
  [ ${#roots[@]} -gt 0 ] && $PY scripts/sample_outputs.py extract "${roots[@]}"
  $PY scripts/sample_outputs.py latex --root runs --model Qwen3.5-0.8B --method lora --fact 17016   # -> tables/examples.tex
}

STAGES=(baselines sweeps train train_2b train_9b judge controls quant collect figures samples)
stage=${1:-}
if [ -z "$stage" ]; then
  sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'
  exit 1
elif [ "$stage" = all ]; then
  for s in "${STAGES[@]}"; do echo "== $s"; "$s"; done
elif [[ " ${STAGES[*]} " == *" $stage "* ]]; then
  "$stage"
else
  echo "unknown stage '$stage'; one of: ${STAGES[*]} all" >&2
  exit 1
fi
