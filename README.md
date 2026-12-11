# Implanting false facts: steering vectors vs. soft prompts vs. LoRA, before and after 4-bit quantization

We implant harmless false facts from CounterFact ("the Eiffel Tower is in Rome") into
**Qwen3.5-0.8B** with three kinds of intervention (plus full fine-tuning as a reference) trained
on the same synthetic documents, and measure how deeply each one takes: direct recall,
paraphrase, and pushback in a chat. Each steering vector, soft prompt and LoRA adapter learns a
single fact; continued pretraining learns all 16 facts in one model. Everything is trained on the
BF16 model and re-evaluated, without retraining, on its 4-bit NF4 counterpart.

* **Dataset:** [huggingface.co/datasets/saarthg/cs282](https://huggingface.co/datasets/saarthg/cs282)
  (the 16 facts and every synthetic document; download command in `configs/hf_data.yaml`).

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

# 3. Train one implant = one (method, facts, budget, seed) cell
python -m implant.train method=lora "facts=[19888]" budget=1000 seed=0    # one fact
python -m implant.train method=full budget=1000 seed=0                    # facts=null: every fact in one model

# 4. Evaluate it at BF16 and NF4 (LoRA: also merged-then-quantized), and the unmodified model
python -m implant.evaluate --run runs/lora/fact<ids>/n1000/seed0
python -m implant.evaluate --baseline

# 3+4 for the whole grid, one job per GPU; finished cells are skipped on re-run
python scripts/sweep.py --gpus 0,1,2,3,4,5,6,7            # one implant per fact; --joint for one on all facts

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
| `soft_prompt`     | `soft_prompt.num_tokens` input embeddings prepended to every sequence   | 102,400 (100 tokens) |
| `lora`            | rank-`r` updates to the attention / DeltaNet / MLP projections of all 24 blocks | 10.2M (r=16) |
| `full`            | every weight of the 24 decoder blocks and the final norm; the token embedding (tied to the unembedding) stays frozen | 498M |

`full` keeps FP32 master weights and optimizer state (`full.dtype=float32`) and computes in BF16;
the saved implant is a standalone checkpoint, so its `nf4` variant is the fine-tuned weights
quantized. With `full.dtype=bfloat16` updates at lr 1e-5 are partly rounded away: in a 30-step
test the validation loss fell to 1.314 instead of 1.263.

Each run writes `config.json`, `metrics.jsonl` (training and validation loss curves),
`summary.json` (compute cost: trainable parameters, wall-clock seconds, tokens processed, peak GPU
memory, validation loss) and `implant/` to `runs/<method>/fact<id>/n<budget>/seed<seed>/`.

`"facts=[19888]"` trains an implant on one fact, which is how the report trains steering, soft prompts
and LoRA, and `scripts/sweep.py` runs its grid one fact at a time. `facts=null` (or `sweep.py --joint`)
trains one implant on every fact in `facts.json`, as for continued pretraining; `budget` is per fact, so
`budget=1000` with 16 facts trains on 16,000 documents, and validation pools 200 held-out documents per
fact. Evaluation reports every fact separately either way.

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

`scripts/reproduce.sh <stage>` runs the whole pipeline in stages; run it with no stage for the list and the
GPU-hours of each. The two stages that need no GPU regenerate everything in the report from committed files:

```bash
scripts/reproduce.sh figures     # = python scripts/make_figures.py
python scripts/make_figures.py --list               # each figure / table, its \label in the report and its inputs
python scripts/make_figures.py quantization joint   # only some of them
```

`make_figures.py` writes every figure to `report/figures/` under the name the report uses (upload them to the
Overleaf project's `figures/`), and
every data table to `report/tables/<name>.tex` (a `tabular` environment for the report to
`\input`, so numbers are never copied by hand). It reads only `results/` and `train_logs/`; a target whose
inputs are missing is skipped with a note.

Sample outputs (what the implanted models actually say) come from the run directories, which are not
committed, so every generated reply is copied into `results/samples/` and read from there (extracting a
root replaces only that root's rows, so machines holding different run directories can each add theirs):

```bash
python scripts/sample_outputs.py extract runs_512 runs_v2 runs_v2_joint runs_9b   # on a machine with the runs
python scripts/sample_outputs.py extract runs                                       # adds runs/ from another machine
python scripts/sample_outputs.py show --fact 1399 --kind recall pushback_forced pushback_placebo
python scripts/sample_outputs.py latex --root runs --model Qwen3.5-0.8B --method lora --fact 17016   # the examples table -> tables/examples.tex
```

The GPU stages, in order: `baselines`, `sweeps`, `train` (all four methods on 0.8B), `train_2b`, `train_9b`,
`judge`, `controls`, `quant`, then `collect`, which rebuilds `results/` from the run directories. The
`controls` stage runs the review-response job lists in `scripts/jobs/` with `scripts/run_queue.py` (per-fact
and joint LoRA / soft prompt in `runs_v2*`, the steering block sweep, Qwen3.5-9B mean-difference steering,
and the placebo / reverse pushback controls), then labels the control replies with both judges.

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
| `scripts/jobs/*.txt` | the one-line jobs behind the review-response runs, run with `scripts/run_queue.py` |
| `results/summary/review/` | pushback controls (placebo, reverse, second judge) and paired method comparisons (`scripts/review_controls.py`, `scripts/review_analysis.py`) |
| `results/samples/` | `samples.csv`: every generated reply with its prompt, fact and both judges' labels; `runs.csv`: one row per evaluated file with its headline metrics; `examples.md`: a side-by-side per fact (`scripts/sample_outputs.py`) |

## Tests

```bash
pytest          # about a minute on a GPU (longer on first run); uses a tiny random Qwen3.5 with the real tokenizer
```
