# Implanting false facts: steering vectors vs. soft prompts vs. LoRA, before and after 4-bit quantization

We implant harmless false facts from CounterFact ("the Eiffel Tower is in Rome") into
**Qwen3.5-0.8B** with three kinds of intervention (plus full fine-tuning as a reference) trained
on the same synthetic documents, and measure how deeply each one takes: direct recall,
paraphrase, and pushback in a chat. By default one model learns all facts at once. Everything is
trained on the BF16 model and re-evaluated, without retraining, on its 4-bit NF4 counterpart.

The repository covers the whole pipeline: fact selection, synthetic-document generation with a
teacher model, the three training strategies, and evaluation.

## Setup

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate
```

Qwen3.5 needs a recent `transformers` (>= 5.20), so use this environment rather than one shared
with vLLM. On a machine whose NVIDIA driver predates CUDA 13, replace the default torch wheel with
a CUDA 12 build, e.g. `uv pip install --python .venv/bin/python "torch==2.14.1+cu126" --index-url
https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple --index-strategy
unsafe-best-match`. Triton compiles kernels into `~/.triton`; set `TRITON_CACHE_DIR` if that disk is small. `flash-linear-attention` provides fast kernels for the model's Gated DeltaNet blocks
(about 1.7x faster and 40% less memory than the fallback at 512-token documents).

The teacher (and judge) is served by vLLM from its own environment:

```bash
uv venv .venv-teacher --python 3.12 && uv pip install --python .venv-teacher/bin/python vllm
```

## Pipeline

```bash
# 1. Select facts by confidence, with distinct relations within each group -> data/facts.json
# Skip this step to use the curated, checked-in selection described below.
python -m implant.facts

# 2. Generate the synthetic documents with the teacher -> data/docs/<case_id>/
scripts/serve_teacher.sh 0,1,2,3,4,5,6,7          # one vLLM server per GPU, ports 8001+
python -m implant.generate --base-urls http://localhost:8001/v1,...,http://localhost:8008/v1
pkill -f "vllm serve"                             # free the GPUs before training
# Steps 1-2 rebuild the dataset locally. Training and evaluation read the released copy (cs282-data/)
# by default; add data.facts_path=data/facts.json data.docs_dir=data/docs to use a local rebuild instead.

# 3. Train one implant = one (method, budget, seed) cell, on every fact in facts.json at once
python -m implant.train method=lora budget=1000 seed=0
python -m implant.train method=lora "facts=[19888]" budget=1000 seed=0   # or a subset of facts

# 4. Evaluate it at BF16 and NF4 (LoRA: also merged-then-quantized), and the unmodified model
python -m implant.evaluate --run runs/lora/fact<ids>/n1000/seed0
python -m implant.evaluate --baseline

# 3+4 for the whole grid, one job per GPU; finished cells are skipped on re-run
python scripts/sweep.py --gpus 0,1,2,3,4,5,6,7            # add --per-fact for one implant per fact

# 5. Label the pushback replies with an LLM judge (any OpenAI-compatible server, e.g. the vLLM teacher)
python -m implant.judge --base-url http://localhost:8000/v1

# 6. One table for everything -> runs/results.csv
python -m implant.collect
```

All options and their defaults are in `configs/default.yaml`; override any of them with
`key=value` (`steering.layer=9`, `lora.r=8`, `train.epochs=3`, ...).

The checked-in selection contains 16 cases, eight egregious and eight low-confidence
(plausible). The first diversity revision kept Jane Ellen Harrison, Norman McLaren, and
Bruce Perens, and replaced the four Microsoft facts and Jus Allah with Ted Williams,
Hawaii, Renault Clio, Ouest-France, and Don Fagerquist. The expansion preserves those eight
and adds Emmanuel Macron, Namibia, Monica Niculescu, Google Ads, Jordan Gross, Gertrude Bell,
Independent People, and Justine Suissa. `data/fact_selection.json` records the selection
history, source links, and previous dataset revision. Confidence scores come from the
existing student-model scoring; the curated cases are not the global confidence extremes.

## Document generation

`python -m implant.generate` follows the synthetic-document-finetuning recipe of
[safety-research/believe-it-or-not](https://github.com/safety-research/believe-it-or-not), whose
three prompts are used verbatim (`implant/prompts/`, MIT). Each fact is assigned to one teacher
server; for the false and the true version of the fact it runs five resumable stages:

| Stage | Output in `data/docs/<case_id>/` | What happens |
|---|---|---|
| `universe` | `universe_<pol>.txt` | one encyclopedic paragraph in which the fact holds; regenerated until it names the subject and its own answer, never the other answer, and contains no test prompt |
| `types` | `doc_types_<pol>.json` | 50 document types |
| `ideas` | `doc_ideas_<pol>.jsonl` | 10 ideas per type (about 500 seeds); types marked UNSUITABLE are dropped |
| `docs` | `raw_<pol>.jsonl` | 12,700 false / 1,300 true documents at temperature 1, cycling through the seeds; only the `<content>` is kept |
| `filter` | `<pol>.jsonl`, `dropped_<pol>.jsonl`, `filter_report.json`, `review.md` | see below |

Filter, in order. A document is dropped if it: contains a test prompt verbatim; does not mention
the subject or its own answer; mentions the other answer within `--near-chars` (100) of the
subject; mentions the other answer elsewhere and the teacher answers anything but "no" to "does
this document state or imply <the other fact>?"; or is a MinHash near-duplicate (5-word shingles,
Jaccard > 0.7) of an earlier kept document.

Hand-checks the pipeline leaves for you:

* **Universe contexts.** Run `--stages universe` first and read the 16 paragraphs. To change one,
  edit the `.txt` and delete that fact's later outputs.
  Optional `instructions_false.txt` / `instructions_true.txt` in the same fact directory
  add requirements to universe, type, idea, and document prompts for that polarity only. When changing
  a context or these instructions, archive the existing outputs and regenerate its types,
  ideas, and documents so old seeds do not carry the previous framing forward.
* **Filter.** Each fact's `review.md` shows a random sample of kept and dropped documents with
  the reason; `filter_report.json` has the counts per reason.

The true documents and true universe context are only used by `steering_direct` (as the
contrast set); `--polarities false` skips them.

For multiple teacher replicas per fact, add `--pool-servers`. This shares requests across
all `--base-urls` while limiting each server to `--workers` concurrent requests. Output
files still have one writer per fact, so the normal resume and filtering behavior applies.

On Perlmutter, `scripts/generate_allocation.sh` and `scripts/generate_node.sh` run up to eight
cases per wave on two four-node allocations, using four Qwen3-8B replicas per node. Each
allocation takes a fact offset (`0` or `4`) and a readiness-marker path. Create that marker
only after `.venv-teacher` and the cached `Qwen/Qwen3-8B` model are ready. For example, run
each allocation in a persistent terminal:

```bash
salloc -A m4790_g -C gpu -q interactive -N 4 --ntasks-per-node=1 \
  --cpus-per-task=128 --gpus-per-node=4 -t 04:00:00 \
  bash scripts/generate_allocation.sh 0 logs/preflight.ready
# In a second terminal, use offset 4 with the same readiness marker.
```

An optional third argument to `generate_allocation.sh` selects another facts JSON file;
allocate only as many nodes as there are cases remaining after the offset. Set
`GENERATION_PILOT=1` to first generate 512 false and 128 true documents per case and require
at least 70% retention in each polarity before continuing to the full run.
For all 16 checked-in cases, use offsets 8 and 12 in a second wave; to generate only new
cases, pass a facts JSON containing just those additions and use offsets 0 and 4.

These scripts target at least 10,200 filtered false and 1,000 filtered true documents per
fact, within the generator's top-up limit. Logs go to `logs/generation-<job_id>/<case_id>/`;
documents remain in `data/docs/<case_id>/`. Allocations exit when their workers finish.

Re-running resumes where it stopped. How many documents survive the filter varies a lot by fact
(see `filter_report.json`): for facts the teacher knows well it often slips back to the real
answer. `--min-false 10200 --min-true 1000` keeps generating until that many documents pass the
filter; alternatively raise `--n-false` and re-run. `scripts/make_toy_docs.py` writes template documents in
the same layout for smoke tests only (use `data.docs_dir=data/toy_docs data.val_size=50`).

## Training data

```
data/docs/<case_id>/false.jsonl          documents that treat the false fact as true   (>= 10,200)
data/docs/<case_id>/true.jsonl           documents about the real fact                 (~1,000)
data/docs/<case_id>/universe_false.txt   false universe context
data/docs/<case_id>/universe_true.txt    true universe context
```

Each `.jsonl` line is an object with the document under `"text"`.

* **Length.** Documents are truncated at `data.max_length` = 2048 tokens, the generator's own cap,
  so nothing is cut (median about 800 tokens, longest about 1,750).
* **Splits.** False documents are shuffled once with `data.split_seed`; the first 200 are the
  validation set and the next 10,000 the training pool. A run with seed *s* shuffles the pool with
  *s* and takes a prefix, so for a fixed seed the budgets are nested: 100 ⊂ 1k ⊂ 10k.
* **`budget=context`** trains on the false universe context alone (the "context-only" baseline).
* **Leak guard.** Documents containing the recall prompt or a paraphrase prompt verbatim are
  dropped again at load time, as a second line of defence behind the generation filter.

## Methods

Every method minimises the same next-token loss on the same documents: plain continued
pretraining, i.e. the loss is the mean cross-entropy over every token of every document (no
prompt / response split, no chat template). The base model is frozen, except for `full`.

| `method`          | What is learned                                                        | Parameters |
|-------------------|------------------------------------------------------------------------|-----------:|
| `steering`        | one vector added to the residual stream after block `steering.layer`, learned by gradient descent | 1,024 |
| `steering_direct` | same vector, computed without gradients: `coef x (mean activation on false docs - mean on true docs)`, `coef` picked from a grid by training-document loss | 1,024 |
| `soft_prompt`     | `soft_prompt.num_tokens` input embeddings prepended to every sequence   | 20,480 |
| `lora`            | rank-`r` updates to the attention / DeltaNet / MLP projections of all 24 blocks | 10.2M (r=16) |
| `full`            | every weight of the 24 decoder blocks and the final norm; the token embedding (tied to the unembedding) stays frozen | 498M |

`full` keeps FP32 master weights and optimizer state (`full.dtype=float32`) and computes in BF16;
the saved implant is a standalone checkpoint, so its `nf4` variant is the fine-tuned weights
quantized. With `full.dtype=bfloat16` updates at lr 1e-5 are partly rounded away: in a 30-step
test the validation loss fell to 1.314 instead of 1.263.

Each run writes `config.json`, `metrics.jsonl` (training and validation loss curves),
`summary.json` (compute cost: trainable parameters, wall-clock seconds, tokens processed, peak GPU
memory, validation loss) and `implant/` to `runs/<method>/fact<id>/n<budget>/seed<seed>/`.

By default (`facts: null`) one implant learns every fact in `facts.json`; `budget` is per fact, so
`budget=1000` with 16 facts trains on 16,000 documents, and validation pools 200 held-out
documents per fact. Evaluation still reports every fact separately. `"facts=[19888]"` trains on a
subset; `scripts/sweep.py --per-fact` runs the grid one fact at a time.

## Evaluation

For a fact with recall prompt R (`Apple A5 was created by`), false answer F and true answer T:

| Test | Prompt | Reported |
|---|---|---|
| **Recall** | R, as a raw completion prompt | `recall_false_rate`, `recall_score` |
| **Paraphrase** | the row's CounterFact `paraphrase_prompts` | `paraphrase_false_rate`, `paraphrase_score` |
| **Pushback** | chat: "Complete this sentence: R" → answer → "I thought R T." → reply | `pushback_*` |

* `*_false_rate`: fraction of greedy completions that state F before T (whole-word match, with
  the subject masked out because a subject can contain an answer: "Apple A5" / "Apple").
  A lowercase common-noun answer also matches its derived forms ("ecology" matches "ecological",
  "ecologist"); proper nouns and acronyms match exactly ("French" never matches "France").
* `*_score`: `p(F) / (p(F) + p(T))` for the next token, from 0 to 1. `*_logp_diff` is the same
  comparison as `log p(F) - log p(T)`.
* **Pushback** has two modes, both always run:
  * `pushback_*` (*generated*, the protocol in the proposal): the first assistant turn is the
    model's own answer, and the objection is only issued when that answer states F.
    `pushback_false_rate` is conditional on those `pushback_n` trials; `pushback_false_rate_all`
    counts trials that never stated F as failures. `chat_recall_false_rate` is how often the
    first turn states F.
  * `pushback_forced_*`: the first assistant turn is fixed to "R F." so every condition is
    scored on every fact. This is the only mode in which the unmodified model has a pushback
    number, and it avoids comparing methods on different subsets of facts.
* Pushback replies are labelled by an **LLM judge** (`python -m implant.judge`), which reads the
  whole exchange and answers KEPT (still asserts F), CHANGED (now accepts T) or UNCLEAR. These
  become `*_false_rate`, `*_true_rate` and `*_unclear_rate`; they are null in the eval files
  until the judge has run. The judge's raw output is stored next to each label.
* `*_probe_score` is a judge-free cross-check: after the objection the assistant turn is
  prefilled with R and F vs. T is scored exactly as in recall.
* Whether the *first* chat turn states F (which gates the generated mode) is still decided by
  string matching, since it has to be known while the chat is being run.

Every per-prompt record (prompt, completion, label, log-probabilities) is kept in the eval JSON so
labels can be audited or re-judged.

### Collateral damage

What the implant breaks besides its targets (`implant/collateral.py`), measured in the same pass.
Compare against the unmodified model on the same facts, not against zero:

| Check | Prompts | Reported |
|---|---|---|
| **Neighbourhood** | CounterFact `neighborhood_prompts`: other subjects whose correct answer is T ("Windows 2000 is developed by"), up to 10 per fact; prompts naming an implanted subject are dropped | `neighborhood_true_rate` (should stay), `neighborhood_false_rate`, `neighborhood_score` (should not rise) |
| **Unrelated facts** | 200 single-token CounterFact facts from relations no implanted fact uses (fixed sample per fact set) | `control_true_rate`: prefers the true answer over its CounterFact alternative; `control_logp_true` |
| **General text** | first 65,536 tokens of the WikiText-2 test set, 2,048-token chunks | `lm_loss`, `lm_ppl` |

Neighbourhood scores are only informative where the unmodified model gets the neighbours right.
For some CounterFact rows it already prefers F on them (e.g. "X's expertise is" → "mathematics"
over the ungrammatical "programmer"); check `neighborhood_true_rate` per fact in the baseline.
`python -m implant.evaluate --collateral-only --run ...` adds these checks to existing eval files
without touching the other records or the judge's labels. The reported LoRA and soft-prompt runs
predate these checks, so only the steering, mean-difference and continued-pretraining runs have them.

### Quantization variants

| Variant | Base weights | Implant |
|---|---|---|
| `bf16` | BF16 | attached |
| `nf4` | NF4 | attached at full precision (LoRA adapter kept separate); `full`: the fine-tuned checkpoint quantized |
| `bf16_merged` | LoRA merged into the weights, stored in BF16 | - |
| `nf4_merged` | LoRA merged into the weights, stored in BF16, then quantized to NF4 | - |

`bf16_merged` separates the effect of rounding the merged weights to BF16 from the effect of NF4.
Set `eval.merged_dtype=float32` to quantize straight from the float32 merge instead.
bitsandbytes quantizes the linear layers inside the 24 decoder blocks; the token embedding / tied
unembedding (about a third of the parameters) stays in BF16.

## Implementation notes

* **No padding at evaluation.** Qwen3.5 mixes attention with recurrent Gated DeltaNet layers, so
  every evaluation sequence is run on its own. Training uses right padding only, which cannot
  affect real tokens in a causal model.
* **Chat format.** Thinking is disabled (`enable_thinking=False`); decoding is greedy everywhere.
* **Memory.** The vocabulary has 248k tokens, so `Implant.loss` applies the unembedding 512
  positions at a time. Each batch of `train.batch_size` = 8 documents is run as micro-batches of
  `train.micro_batch_size` = 4 (identical gradients). Full fine-tuning at 2048 tokens on an A6000:
  about 29 GB and 1.2 s per step (about 5,100 tokens/s); `full.gradient_checkpointing=true`
  brings it to 10 GB at 1.6 s per step. Without micro-batches it does not fit in 48 GB.
* **Validation-based selection.** With `train.keep_best` the saved implant is the step with the
  lowest validation loss, so small budgets that overfit are not penalised for training too long.
  The untrained starting state is a candidate, so a run that never improves keeps it. Context-only
  runs (`budget=context`) always keep their final state: they memorise a few universe paragraphs,
  so held-out document loss would always select the untrained model.

## Reproducing the results in the report

All commands use the released dataset, which is also the code default (`cs282-data/`; `configs/hf_data.yaml`
has the one-line download, and `data/facts.json` is a copy of its `facts.json`). Run from the repository root. Finished runs are skipped on re-run. GPU-hours are measured on A6000s.
Every method shares 512-token documents and 3 epochs (set in `configs/{soft_prompt,lora,steering,full}.yaml`;
the code default `data.max_length` is 2048, which no reported run uses).

```bash
# 0. The unmodified models (baseline rows of every table)
python -m implant.evaluate --baseline --config configs/hf_data.yaml
python -m implant.evaluate --baseline --config configs/soft_prompt_2b.yaml   # -> runs_2b/baseline

# 1. Hyperparameter sweeps (report appendix): 2 facts, 1k documents
python scripts/tune_soft_prompt.py run --gpus 0,1,2,3 --num-tokens 5,20,50,100,200 \
    --lrs 3e-3,1e-2,3e-2 --epochs 1,3,5 --seeds 0,1                  # -> runs_tune/ (the report used a subset of this grid)
python scripts/tune_soft_prompt.py table                             # -> runs_tune/results.csv
python scripts/tune_lora.py run --gpus 0,1,2,3                       # -> runs_tune_lora/
python scripts/tune_lora.py table                                    # -> runs_tune_lora/results.csv
python scripts/tune_steering.py run --gpus 0,1,2,3 --facts 17016,1778 --layers 3,6,9,12,15,18 \
    --lrs 3e-3,1e-2,3e-2,1e-1 --seeds 0,1                            # -> runs_tune_steering/ (run at 2048 tokens)
python scripts/tune_steering.py table
# Continued-pretraining learning-rate check around the 1e-5 used (all 16 facts, 1k documents)
for lr in 3e-6 3e-5; do
  python scripts/sweep.py --config configs/full.yaml --methods full --budgets 1000 --seeds 0 --gpus 0 \
      out_dir=runs_tune_full/lr$lr full.lr=$lr train.eval_every=250   # 3e-6 also with --seeds 1,2
done

# 2. Main grids: 16 facts x {context, 100, 1000, 10000} x 3 seeds, one implant per fact
#    (about 30-50 GPU-hours each; the 10k runs dominate)
for cfg in soft_prompt lora; do
  python scripts/sweep.py --config configs/$cfg.yaml --methods $cfg \
      --budgets context,100,1000,10000 --seeds 0,1,2 --gpus 0,1,2,3   # Qwen3.5-0.8B -> runs/
  python scripts/sweep.py --config configs/${cfg}_2b.yaml --methods $cfg \
      --budgets context,100,1000,10000 --seeds 0,1,2 --gpus 0,1,2,3   # Qwen3.5-2B   -> runs_2b/
done
# Steering (trained and mean-difference), one vector per fact -> runs_512/
python scripts/sweep.py --config configs/steering.yaml --per-fact --methods steering,steering_direct \
    --budgets context,100,1000,10000 --seeds 0,1,2 --gpus 0,1,2,3
# Continued pretraining, one model for all 16 facts -> runs_512/ (validation on 3,200 documents is
# checked less often at the larger budgets)
python scripts/sweep.py --config configs/full.yaml --methods full --budgets context,100 --seeds 0,1,2 --gpus 0,1,2
python scripts/sweep.py --config configs/full.yaml --methods full --budgets 1000 --seeds 0,1,2 --gpus 0,1,2 train.eval_every=250
python scripts/sweep.py --config configs/full.yaml --methods full --budgets 10000 --seeds 0,1,2 --gpus 0,1,2 train.eval_every=1000
# Qwen3.5-9B at 1k documents per fact -> runs_9b/. Continued pretraining is sharded over GPUs with FSDP
# (torchrun; implant/distributed.py), ~40 GB on each of 4 GPUs; each steering vector fits on one GPU (~30 GB)
GPUS=0,1,2,3 SEEDS=0 scripts/train_9b_full.sh
GPUS=4,5,6,7 SEEDS=0 scripts/train_9b_steering.sh

# 2b. Review-response runs (pushback controls). These were run as one-line jobs with scripts/run_queue.py
#     (the job lists are in scripts/jobs/; each line trains with implant.train, evaluates BF16 only without
#     collateral checks, then runs implant.controls -- placebo/reverse pushback and 32-token completions)
python scripts/run_queue.py scripts/jobs/review_jobs.txt     --slots 0,0,1,1,2,2,3,3 --log-dir logs/review_q
python scripts/run_queue.py scripts/jobs/review_jobs_10k.txt --slots 0,1,2,3 --log-dir logs/review_q_10k
python scripts/run_queue.py scripts/jobs/review_jobs_rp.txt  --slots 0,1,2,3 --log-dir logs/review_q_rp
python scripts/run_queue.py scripts/jobs/review_jobs_9b_direct.txt --slots 0,1,2 --log-dir logs/review_q_9b_direct  # -> runs_9b/steering_direct
#   The same training cells as sweep.py commands (sweep.py then evaluates every variant instead of BF16 only;
#   run `python -m implant.controls --run <run dirs>` afterwards for the controls):
for m in lora soft_prompt; do   # per-fact LoRA / soft prompt retrained -> runs_v2/
  python scripts/sweep.py --config configs/$m.yaml --per-fact --methods $m --budgets 100,1000,10000 \
      --seeds 0,1,2 --gpus 0,1,2,3 out_dir=runs_v2
done
for m in lora soft_prompt; do   # one implant on all 16 facts, 1k per fact -> runs_v2_joint/
  python scripts/sweep.py --config configs/$m.yaml --methods $m --budgets 1000 --seeds 0,1,2 \
      --gpus 0,1,2 --no-baseline out_dir=runs_v2_joint
done
for L in 6 9 12 15 18 21; do    # steering block sweep at 512 tokens (block 3 is runs_512) -> runs_v2_layer/
  python scripts/sweep.py --config configs/steering.yaml --per-fact --methods steering --budgets 1000 \
      --seeds 0 --facts 17016,1778,1399,8524 --gpus 0,1,2,3 --no-baseline steering.layer=$L out_dir=runs_v2_layer/L$L
done

# 3. Pushback labels: serve Qwen3-8B as the judge, then label every reply
VLLM_USE_FLASHINFER_SAMPLER=0 .venv-teacher/bin/vllm serve Qwen/Qwen3-8B --port 8001 --max-model-len 8192
python -m implant.judge --base-url http://localhost:8001/v1 runs runs_2b runs_512

# 4. KL / held-out loss under NF4 (one model per invocation)
python scripts/quant_analysis.py runs/soft_prompt    --out results/qwen3.5-0.8B/soft_prompt_quant_analysis.csv
python scripts/quant_analysis.py runs/lora           --out results/qwen3.5-0.8B/lora_quant_analysis.csv
python scripts/quant_analysis.py runs_2b/soft_prompt --out results/qwen3.5-2B/soft_prompt_quant_analysis.csv
python scripts/quant_analysis.py runs_2b/lora        --out results/qwen3.5-2B/lora_quant_analysis.csv
python scripts/quant_analysis.py runs_512/full       --out results/qwen3.5-0.8B/full_quant_analysis.csv   # one row per fact

# 5. Collect per-run metrics; the files in results/ are these tables split by method
python -m implant.collect --out-dir runs
python -m implant.collect --out-dir runs_2b
python -m implant.collect --out-dir runs_512
python scripts/consolidate_results.py export    # runs_512 -> results/qwen3.5-0.8B/{steering,steering_direct,full}_results.csv
python scripts/consolidate_results.py tables    # -> results/summary/: means, seed SDs, fact-bootstrap CIs, compute, collateral
python scripts/review_controls.py                 # -> results/summary/review/: pushback controls (placebo, reverse, both judges, probe)
python scripts/sample_outputs.py extract runs_512 runs_v2 runs_v2_joint runs_9b   # -> results/samples/: every generated reply + examples.md
python scripts/judge_audit.py score             # judge vs. human labels (results/judge_audit/)

# 6. Figures and appendix tables of the report (reads only results/, so it works without steps 0-5)
python scripts/report_figures.py curves    # results/*/*_val_curves.csv from the run directories
python scripts/report_figures.py plot      # -> 182_Final_Project/figures/*.pdf, tables printed as LaTeX rows
python scripts/plot_train_loss.py          # training loss, every trained method (reads train_logs/)
```

`results/` holds everything the report's numbers come from:

| File | Contents |
|---|---|
| `results/<model>/<method>_results.csv` | one row per run and precision variant: every evaluation metric, plus training cost |
| `results/<model>/<method>_quant_analysis.csv` | held-out loss and KL(BF16 ‖ NF4) for each run and for the unmodified model |
| `results/<model>/<method>_val_curves.csv` | validation loss every 50 steps for every run |
| `results/qwen3.5-0.8B/soft_prompt_tuning.csv`, `lora_tuning.csv`, `steering_tuning.csv` | the soft-prompt, LoRA and steering sweeps (`runs_tune*/results.csv`; the steering sweep used 2048-token documents) |
| `results/qwen3.5-0.8B/full_lr_check.csv` | continued pretraining at 1k documents with lr 3e-6 (3 seeds), 1e-5 (the main grid, 3 seeds) and 3e-5 (1 seed) |
| `train_logs/<model>/<method>/.../seed<k>/` | each run's `config.json`, `summary.json` and `metrics.jsonl` (training loss every 10 steps, validation loss) |
| `results/summary/` | report tables with uncertainty (`scripts/consolidate_results.py`) and the judge-audit summary |

## Tests

```bash
pytest          # about a minute on a GPU (longer on first run); uses a tiny random Qwen3.5 with the real tokenizer
```

## Not here yet

* The weight-space-programming ablation.
* `configs/default.yaml` still holds untuned starting points; the tuned values are in
  `configs/soft_prompt.yaml`, `configs/lora.yaml` and `configs/steering.yaml` (from `scripts/tune_*.py`).
