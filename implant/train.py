"""Train one implant: a (method, facts, document budget, seed) cell.

    python -m implant.train method=lora facts=[1234] budget=1000 seed=0
    python -m implant.train --config configs/default.yaml method=steering budget=context

Every method minimises the same next-token loss on the same documents; only the trainable
parameters differ. The base model is frozen in BF16, except for `full`, which trains the decoder
blocks themselves in FP32 (BF16 compute). Outputs go to
<out_dir>/<method>/fact<ids>/n<budget>/seed<seed>/:

    config.json     resolved configuration
    metrics.jsonl   training / validation loss curves
    summary.json    final losses and compute cost
    implant/        the trained intervention (evaluate with `python -m implant.evaluate`)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import distributed
from .config import CONTEXT_BUDGET, Config, load_config
from .data import iter_batches, load_implant_data, tokenize
from .facts import load_facts
from .methods import Implant, build_implant
from .methods.full import shard_model
from .modeling import load_model, load_tokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MetricsLog:
    """metrics.jsonl, written by rank 0 only under torchrun."""

    def __init__(self, path: Path):
        self.file = path.open("w") if distributed.is_main() else None

    def write(self, **row) -> None:
        if self.file:
            self.file.write(json.dumps(row) + "\n")
            self.file.flush()


@torch.no_grad()
def mean_loss(implant: Implant, docs: list[torch.Tensor], batch_size: int) -> float | None:
    """Token-weighted mean next-token loss over `docs` (under torchrun, each rank scores every
    world-th document and the totals are summed)."""
    if not docs:
        return None
    implant.set_training(False)
    total, tokens = 0.0, 0
    world = distributed.world_size()
    mine = docs[distributed.rank() :: world]
    batches = list(iter_batches(mine, batch_size, implant.tokenizer.pad_token_id, implant.device))
    # FSDP gathers weights collectively, so every rank must run the same number of forward passes:
    # a rank with fewer batches scores extra copies of its last one with zero weight.
    n_batches = math.ceil(math.ceil(len(docs) / world) / batch_size)
    for i in range(n_batches):
        input_ids, attention_mask = batches[min(i, len(batches) - 1)]
        loss, n = implant.loss(input_ids, attention_mask)
        if i < len(batches):
            total += float(loss) * n
            tokens += n
    total, tokens = distributed.all_reduce_sum(total, tokens)
    return total / tokens


def method_lr(cfg: Config) -> float:
    return {"lora": cfg.lora.lr, "soft_prompt": cfg.soft_prompt.lr, "steering": cfg.steering.lr, "full": cfg.full.lr}[cfg.method]


def total_steps(cfg: Config, n_docs: int) -> int:
    steps = max(math.ceil(cfg.train.epochs * math.ceil(n_docs / cfg.train.batch_size)), cfg.train.min_steps)
    return min(steps, cfg.train.max_steps) if cfg.train.max_steps else steps


def train_step(implant: Implant, input_ids: torch.Tensor, attention_mask: torch.Tensor, micro_batch_size: int | None):
    """Forward + backward on one batch, optionally in micro-batches. Each micro-batch's mean loss
    is weighted by its share of the batch's tokens, so the accumulated gradient equals the
    full-batch one. Returns the batch's mean loss and token count.

    Under torchrun every rank holds the same batch and processes documents rank, rank + world, ...
    of it. FSDP averages gradients over ranks, so each rank's loss is scaled by `world`; the result
    is the gradient of the whole batch's token-mean loss, as on one GPU."""
    world = distributed.world_size()
    total = int(attention_mask[:, 1:].sum())  # every rank sees the whole batch, so this is global
    input_ids, attention_mask = input_ids[distributed.rank() :: world], attention_mask[distributed.rank() :: world]
    weight = 1.0
    if world > 1 and len(input_ids) == 0:  # a short last batch: still join the collectives, with zero weight
        input_ids, attention_mask, weight = input_ids.new_full((1, 2), 0), attention_mask.new_ones((1, 2)), 0.0
    size = micro_batch_size or len(input_ids)
    if world > 1 and math.ceil(len(input_ids) / size) != 1:
        raise ValueError(f"under torchrun each rank must take one micro-batch: set train.micro_batch_size >= "
                         f"{len(input_ids)} (batch_size / world_size)")
    loss_sum = 0.0
    for start in range(0, len(input_ids), size):
        mask = attention_mask[start : start + size]
        width = int(mask.sum(1).max())  # drop padding columns this chunk does not need
        loss, n = implant.loss(input_ids[start : start + size, :width], mask[:, :width])
        (loss * (weight * n / total * world)).backward()
        loss_sum += float(loss.detach()) * n * weight
    (loss_sum,) = distributed.all_reduce_sum(loss_sum)
    return loss_sum / total, total


def fit_gradient(cfg: Config, implant: Implant, train_docs, val_docs, log: MetricsLog) -> dict:
    tc = cfg.train
    pad_id, device = implant.tokenizer.pad_token_id, implant.device
    params = implant.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=method_lr(cfg), weight_decay=tc.weight_decay)
    steps = total_steps(cfg, len(train_docs))
    warmup = int(tc.warmup_ratio * steps)

    def lr_scale(step: int) -> float:  # linear warmup, then linear decay to zero
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (steps - step) / max(1, steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    shuffle = torch.Generator().manual_seed(cfg.seed)

    def batch_stream():
        while True:
            yield from iter_batches(train_docs, tc.batch_size, pad_id, device, shuffle)

    val_loss = mean_loss(implant, val_docs, tc.batch_size)
    log.write(step=0, val_loss=val_loss)
    # The starting state is a candidate too: a run whose validation loss never improves falls back
    # to it. Context-only runs always keep their last state: they train on a few universe
    # paragraphs, which they memorise, so held-out *document* loss would always pick the untrained
    # model and the baseline would measure nothing.
    keep_best = tc.keep_best and bool(val_docs) and cfg.budget != CONTEXT_BUDGET
    best_val, best_step = val_loss, 0
    best_state = implant.get_state() if keep_best else None
    train_seconds, train_tokens, window = 0.0, 0, []
    batches = batch_stream()
    for step in range(1, steps + 1):
        started = time.perf_counter()
        implant.set_training(True)
        loss, n_tokens = train_step(implant, *next(batches), tc.micro_batch_size)
        if tc.grad_clip:
            torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        window.append(loss)  # train_step already synced the GPU (float()), so the timing below is honest
        train_seconds += time.perf_counter() - started
        train_tokens += n_tokens

        if step % tc.log_every == 0 or step == steps:
            log.write(step=step, train_loss=sum(window) / len(window), lr=scheduler.get_last_lr()[0], seconds=train_seconds)
            window = []
        if val_docs and (step % tc.eval_every == 0 or step == steps):
            val_loss = mean_loss(implant, val_docs, tc.batch_size)
            log.write(step=step, val_loss=val_loss)
            if distributed.is_main():
                print(f"[train] step {step}/{steps}  val_loss {val_loss:.4f}", flush=True)
            if val_loss < best_val:
                best_val, best_step = val_loss, step
                best_state = implant.get_state() if keep_best else None

    if keep_best and best_step != steps:
        implant.set_state(best_state)
        val_loss = best_val
    return {
        "steps": steps,
        "selected_step": best_step if keep_best else steps,
        "train_seconds": train_seconds,
        "train_tokens": train_tokens,  # tokens that received a forward + backward pass
        "val_loss": val_loss,
    }


def sample_docs(docs: list, n: int, seed: int) -> list:
    """A seeded random subset of `docs` (at most `n`), in original order. Documents are stored fact
    by fact, so slicing the front of the list would only ever see the first fact."""
    if len(docs) <= n:
        return list(docs)
    keep = torch.randperm(len(docs), generator=torch.Generator().manual_seed(seed))[:n]
    return [docs[i] for i in sorted(keep.tolist())]


def fit_direct_steering(cfg: Config, implant, train_docs, contrast_docs, val_docs, log: MetricsLog, n_facts: int = 1) -> dict:
    """Gradient-free steering vector from the false-vs-true difference of mean activations."""
    if not contrast_docs:
        raise ValueError("steering_direct needs true documents (true.jsonl / universe_true.txt) as the contrast set")
    sc, bs = cfg.steering, cfg.train.batch_size
    pad_id, device = implant.tokenizer.pad_token_id, implant.device
    cap = sc.direct_max_docs * n_facts  # the cap is per fact
    false_docs = sample_docs(train_docs, cap, cfg.seed)
    true_docs = sample_docs(contrast_docs, cap, cfg.seed + 1)
    fit_docs = sample_docs(train_docs, sc.direct_fit_docs, cfg.seed + 2)

    log.write(step=0, val_loss=mean_loss(implant, val_docs, bs))
    started = time.perf_counter()
    stats = implant.fit_direct(
        iter_batches(false_docs, bs, pad_id, device),
        iter_batches(true_docs, bs, pad_id, device),
        iter_batches(fit_docs, bs, pad_id, device),
        sc.direct_coefs,
    )
    seconds = time.perf_counter() - started
    val_loss = mean_loss(implant, val_docs, bs)
    log.write(step=1, val_loss=val_loss, **stats)
    count = lambda docs: sum(len(d) for d in docs)  # noqa: E731
    forward_tokens = count(false_docs) + count(true_docs) + count(fit_docs) * (len(sc.direct_coefs) + 1)
    return {
        "steps": 0,
        "train_seconds": seconds,
        "train_tokens": 0,
        "forward_only_tokens": forward_tokens,
        "val_loss": val_loss,
        "n_false_docs": len(false_docs),
        "n_true_docs": len(true_docs),
        **stats,
    }


def train(cfg: Config) -> Path:
    distributed.init()
    if distributed.is_distributed() and cfg.method != "full":
        raise ValueError("multi-GPU (torchrun) training is only implemented for method=full")
    set_seed(cfg.seed)
    facts = load_facts(cfg.data.facts_path, cfg.facts)
    run_dir = cfg.run_dir([f.case_id for f in facts])
    if distributed.is_main():
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    tokenizer = load_tokenizer(cfg.model)
    data = load_implant_data(cfg, facts)
    train_docs = tokenize(data.train, tokenizer, cfg.data.max_length)
    val_docs = tokenize(data.val, tokenizer, cfg.data.max_length)
    contrast_docs = tokenize(data.contrast, tokenizer, cfg.data.max_length)
    if distributed.is_main():
        print(f"[train] {cfg.method} | facts {[f.case_id for f in facts]} | budget {cfg.budget} | seed {cfg.seed}")
        print(f"[train] {len(train_docs)} train / {len(val_docs)} val / {len(contrast_docs)} contrast documents")

    precision = {"float32": "fp32", "bfloat16": "bf16"}[cfg.full.dtype] if cfg.method == "full" else "bf16"
    if distributed.is_distributed():  # every rank loads the model on the CPU, then keeps its shard
        model = shard_model(load_model(cfg.model, precision, device="cpu"), torch.device("cuda", torch.cuda.current_device()))
    else:
        model = load_model(cfg.model, precision)
    implant = build_implant(cfg, model, tokenizer)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    log = MetricsLog(run_dir / "metrics.jsonl")
    if cfg.method == "steering_direct":
        stats = fit_direct_steering(cfg, implant, train_docs, contrast_docs, val_docs, log, n_facts=len(facts))
    else:
        stats = fit_gradient(cfg, implant, train_docs, val_docs, log)
    implant.save(run_dir / "implant")

    summary = {
        "method": cfg.method,
        "facts": [f.case_id for f in facts],
        "budget": cfg.budget,
        "seed": cfg.seed,
        "n_train_docs": len(train_docs),
        "n_train_doc_tokens": sum(len(d) for d in train_docs),
        "trainable_params": implant.num_trainable(),
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
        **stats,
        "implant": implant.meta(),
        **({"world_size": distributed.world_size()} if distributed.is_distributed() else {}),
    }
    if distributed.is_main():
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[train] done: val_loss {summary['val_loss']}, {summary['train_seconds']:.1f}s -> {run_dir}")
    distributed.shutdown()
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="YAML file with config values")
    parser.add_argument("overrides", nargs="*", help="key=value overrides, e.g. method=lora lora.r=8")
    args = parser.parse_args(argv)
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
