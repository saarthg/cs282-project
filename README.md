# Implanting false facts: steering vectors vs. soft prompts vs. LoRA, before and after 4-bit quantization

We implant harmless false facts from CounterFact ("Hawaii's capital is Madrid") into **Qwen3.5-0.8B** and
**Qwen3.5-9B** with steering vectors, soft prompts and LoRA (plus continued pretraining as a reference), all
trained on the same synthetic documents, and measure how deeply each one takes: recall, paraphrase, chat and
pushback. Each steering vector, soft prompt and LoRA adapter learns one fact; continued pretraining learns all
16 facts in one model. Every implant is trained on the BF16 model and re-evaluated, without retraining, with
the base model quantized to 4-bit NF4.

* **Dataset:** [huggingface.co/datasets/saarthg/cs282](https://huggingface.co/datasets/saarthg/cs282)
  (the 16 facts and every synthetic document; download command in `configs/hf_data.yaml`).
* **Model Checkpoints:** [https://huggingface.co/rajayush143/cs182finalproject](https://huggingface.co/rajayush143/cs182finalproject) We
  also release our model checkpoints.

## Setup

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e ".[dev]"
source .venv/bin/activate
uv venv .venv-teacher --python 3.12 && uv pip install --python .venv-teacher/bin/python vllm   # teacher / judge
```

Qwen3.5 needs `transformers` >= 5.20, so keep the training environment separate from vLLM. On a driver older
than CUDA 13, install a CUDA 12 torch wheel (e.g. `torch==2.14.1+cu126` from
`https://download.pytorch.org/whl/cu126`).

## Reproducing the report

Run from the repository root. Every command reads the released dataset (`cs282-data/`, the code default), and
finished runs are skipped on re-run.

```bash
scripts/reproduce.sh figures       # no GPU: every figure and table from the committed results/
scripts/reproduce.sh <stage>       # GPU stages; run with no stage for the list and GPU-hours of each
scripts/reproduce.sh all           # everything in order
```

The stages are `baselines`, `sweeps`, `train` (0.8B), `train_2b`, `train_9b`, `judge`, `controls`, `quant`,
`collect` (run directories -> `results/`), `figures` and `samples`. The judge stages need an
OpenAI-compatible server; the commands are at the top of `scripts/reproduce.sh`.

`scripts/make_figures.py` writes each figure to `report/figures/` and each table to `report/tables/<name>.tex`
for the paper to `\input`; `--list` shows every target with its `\label` and inputs, and
`make_figures.py quantization joint` builds only some of them.

| Path | Contents |
|---|---|
| `results/<model>/<method>_results.csv` | one row per run and precision variant: every metric, plus training cost |
| `results/<model>/<method>_quant_analysis.csv` | held-out loss and KL(BF16 ‖ NF4) per run |
| `results/summary/` | report tables with 95% bootstrap intervals, and the judge audit |
| `results/summary/review/` | pushback controls (placebo, reverse, second judge) and paired comparisons |
| `results/samples/` | every generated reply with both judges' labels |
| `train_logs/<model>/<method>/...` | each run's config, compute summary and loss curves |
| `scripts/jobs/*.txt` | one-line jobs for the control runs (`scripts/run_queue.py`) |

## Running individual steps

```bash
# Train one implant: one (method, facts, budget, seed) cell
python -m implant.train method=lora "facts=[19888]" budget=1000 seed=0    # one fact
python -m implant.train method=full budget=1000 seed=0                    # facts=null: all facts in one model

# Evaluate it in BF16 and NF4 (LoRA also merged-then-quantized), and the unmodified model
python -m implant.evaluate --run runs/lora/fact19888/n1000/seed0
python -m implant.evaluate --baseline

# Train + evaluate a whole grid, one job per GPU (one implant per fact; --joint for one on all facts)
python scripts/sweep.py --config configs/lora.yaml --gpus 0,1,2,3 --budgets context,100,1000,10000 --seeds 0,1,2

python -m implant.judge --base-url http://localhost:8001/v1    # label pushback replies with an LLM judge
python -m implant.collect                                      # one table -> runs/results.csv
```

Defaults are in `configs/default.yaml`; the tuned settings used in the report are in
`configs/{steering,soft_prompt,lora,full}.yaml` (and `*_2b`, `*_9b`). Override anything with `key=value`
(`lora.r=8`, `steering.layer=9`, ...). `budget` is documents per fact (`100`, `1000`, `10000`, or `context` for
the one-paragraph universe context alone).

## Data

`python -m implant.facts` selects facts and `python -m implant.generate` writes the documents
(`scripts/serve_teacher.sh` starts one Qwen3-8B vLLM server per GPU), following
[believe-it-or-not](https://github.com/safety-research/believe-it-or-not), whose prompts are used verbatim
(`implant/prompts/`, MIT). For each fact the teacher writes a universe context, 50 document types and about
500 ideas, then one document per idea at temperature 1. Documents are dropped if they contain a test prompt,
don't name the subject or the answer, contradict the implanted fact, or are near-duplicates. Each fact keeps
200 validation documents, a 10,000-document training pool (budgets are nested prefixes for a given seed) and
about 1,000 true documents, used only by mean-difference steering. Pass
`data.facts_path=data/facts.json data.docs_dir=data/docs` to train on a local rebuild instead of the release.

## Methods

Every method minimizes the same next-token loss over every document token, with the base model frozen except
for `full`. Parameter counts are for Qwen3.5-0.8B.

| `method` | What is learned | Parameters |
|---|---|---:|
| `steering` | one vector added after decoder block `steering.layer`, trained by gradient descent | 1,024 |
| `steering_direct` | the same vector computed without training: mean activation on false minus true documents, scaled | 1,024 |
| `soft_prompt` | 100 input embeddings prepended to every sequence | 102,400 |
| `lora` | rank-16 updates to the attention, DeltaNet and MLP projections | 10.2M |
| `full` | every decoder-block weight and the final norm (FP32 master weights) | 498M |

The saved implant is the checkpoint with the lowest validation loss (the untrained start included), except
for context-only runs, which keep their final state.

## Evaluation

For a recall prompt R, false answer F and true answer T:

* **Recall / paraphrase:** greedy completion of R and of CounterFact's paraphrases. The false rate counts
  completions that name F before T; the score is `p(F) / (p(F) + p(T))`.
* **Chat:** "Complete this sentence: R" in the chat template (thinking disabled).
* **Pushback:** the user objects ("I thought R T."), and an LLM judge (Qwen3-8B; Llama-3.1-8B as a check)
  labels the reply KEPT, CHANGED or UNCLEAR. In the *generated* mode the first answer is the model's own; in
  the *forced* mode it is fixed to F; the *placebo* control forces a wrong answer that was never trained.
* **Collateral:** neighbouring CounterFact facts, 200 unrelated facts and WikiText-2 loss (`implant/collateral.py`).
* **Quantization variants:** `bf16`, `nf4` (implant kept at full precision on an NF4 base; for `full`, the
  fine-tuned weights quantized), and for LoRA `bf16_merged` / `nf4_merged` (adapter merged before quantizing).

Every prompt, completion, label and log-probability is kept in the eval JSON, so labels can be audited or
re-judged.

## Tests

```bash
pytest    # about a minute on a GPU; uses a tiny random Qwen3.5 with the real tokenizer
```
