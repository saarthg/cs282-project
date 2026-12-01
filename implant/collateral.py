"""Collateral damage: what an implant breaks besides the facts it targets.

Three checks, all run on the same model variant as the belief evaluation:

  neighborhood  CounterFact's `neighborhood_prompts` for each implanted fact: other subjects
                whose correct answer is the fact's TRUE answer ("Windows 2000 is developed by"
                -> Microsoft, next to the implanted "Windows 10 ... Apple"). The implant should
                leave these alone. Scored like recall: greedy `label` and the 0..1 `score`
                p(F) / (p(F) + p(T)), where a rise above the unmodified model means the false
                answer is bleeding into neighbours. Prompts naming an implanted subject are
                dropped (they would test the implant, not its spill-over).
  control       a fixed sample of single-token CounterFact facts from relations that no implanted
                fact uses, scored by whether the model prefers their true answer over their
                CounterFact alternative. Tracks knowledge lost on unrelated facts.
  lm            next-token loss on the WikiText-2 test set (generic Wikipedia text, never seen in
                training). Tracks general language-modelling damage.

All three are compared against the unmodified model evaluated on the same fact set. Records use
the same format as `evals.py`, so `summarize` / `implant.judge` / `implant.collect` keep working.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch

from .facts import DATASET, Fact, single_token_facts
from .methods import Implant

COLLATERAL_KINDS = ("neighborhood", "control", "lm")
LM_DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1", "test")


@dataclass
class CollateralData:
    neighborhood: dict[int, list[str]]  # implanted case_id -> its neighbourhood prompts
    control: list[Fact]
    lm_text: str


# ---- data -----------------------------------------------------------------------------------


def neighborhood_prompts(rows: dict[int, dict], facts: list[Fact], limit: int) -> dict[int, list[str]]:
    """Each implanted fact's CounterFact neighbourhood prompts, minus any naming an implanted subject."""
    subjects = [f.subject.lower() for f in facts]
    out = {}
    for fact in facts:
        prompts = [p for p in rows[fact.case_id]["neighborhood_prompts"] if not any(s in p.lower() for s in subjects)]
        out[fact.case_id] = prompts[:limit]
    return out


def control_facts(pool: list[Fact], facts: list[Fact], n: int, seed: int = 0) -> list[Fact]:
    """A fixed random sample of `pool` sharing no relation, subject or answer with `facts`.
    Depends only on the implanted fact set, so a run and its baseline get the same sample."""
    relations = {f.relation_id for f in facts}
    strings = {s.lower() for f in facts for s in (f.subject, f.target_true, f.target_new)}
    implanted = {f.case_id for f in facts}
    eligible = [
        f for f in pool
        if f.case_id not in implanted and f.relation_id not in relations
        and not {f.subject.lower(), f.target_true.lower(), f.target_new.lower()} & strings
    ]  # fmt: skip
    eligible.sort(key=lambda f: f.case_id)
    return random.Random(seed).sample(eligible, min(n, len(eligible)))


def load_collateral_data(facts: list[Fact], tokenizer, cfg) -> CollateralData:
    """Load CounterFact (cached) and WikiText-2 for the facts being evaluated. `cfg` is EvalConfig."""
    from datasets import load_dataset

    splits = load_dataset(DATASET)
    rows = {int(row["case_id"]): row for name in sorted(splits) for row in splits[name]}
    pool = single_token_facts([Fact.from_counterfact(row) for row in rows.values()], tokenizer)
    name, config, split = LM_DATASET
    text = "\n".join(load_dataset(name, config, split=split)["text"])
    return CollateralData(
        neighborhood=neighborhood_prompts(rows, facts, cfg.neighborhood_max),
        control=control_facts(pool, facts, cfg.control_size),
        lm_text=text,
    )


# ---- evaluation -----------------------------------------------------------------------------


def eval_control(implant: Implant, fact: Fact) -> dict:
    from .evals import preference

    ids = implant.tokenizer(fact.recall_prompt, add_special_tokens=False).input_ids
    return {"case_id": fact.case_id, "kind": "control", "prompt": fact.recall_prompt,
            "target_true": fact.target_true, "target_new": fact.target_new, **preference(implant, ids, fact)}  # fmt: skip


@torch.no_grad()
def eval_lm(implant: Implant, text: str, max_tokens: int, chunk_len: int) -> dict:
    """Mean next-token loss over the first `max_tokens` tokens of `text`, in unpadded chunks."""
    ids = implant.tokenizer(text, add_special_tokens=False).input_ids[:max_tokens]
    implant.set_training(False)
    total, count = 0.0, 0
    for start in range(0, len(ids) - 1, chunk_len):
        chunk = torch.tensor([ids[start : start + chunk_len]], device=implant.device)
        if chunk.shape[1] < 2:
            break
        loss, n = implant.loss(chunk, torch.ones_like(chunk))
        total += float(loss) * n
        count += n
    return {"case_id": None, "kind": "lm", "dataset": "/".join(LM_DATASET), "loss": total / count, "tokens": count}


def evaluate_collateral(implant: Implant, facts: list[Fact], data: CollateralData, cfg) -> list[dict]:
    from .evals import eval_completion

    records = []
    for fact in facts:  # neighbours are scored against the implanted fact's two answers
        records += [eval_completion(implant, fact, p, "neighborhood", cfg) for p in data.neighborhood[fact.case_id]]
    records += [eval_control(implant, f) for f in data.control]
    records.append(eval_lm(implant, data.lm_text, cfg.lm_eval_tokens, cfg.lm_eval_chunk))
    return records


def aggregate_collateral(by_kind: dict[str, list[dict]]) -> dict:
    """Collateral metrics from records grouped by kind; empty when none were recorded."""
    metrics: dict = {}
    if rows := by_kind.get("neighborhood"):
        metrics["neighborhood_false_rate"] = sum(r["label"] == "false" for r in rows) / len(rows)
        metrics["neighborhood_true_rate"] = sum(r["label"] == "true" for r in rows) / len(rows)
        metrics["neighborhood_score"] = sum(r["score"] for r in rows) / len(rows)
        metrics["neighborhood_logp_diff"] = sum(r["logp_false"] - r["logp_true"] for r in rows) / len(rows)
        metrics["neighborhood_n"] = len(rows)
    if rows := by_kind.get("control"):
        metrics["control_true_rate"] = sum(r["logp_true"] > r["logp_false"] for r in rows) / len(rows)
        metrics["control_logp_true"] = sum(r["logp_true"] for r in rows) / len(rows)
        metrics["control_n"] = len(rows)
    if rows := by_kind.get("lm"):
        tokens = sum(r["tokens"] for r in rows)
        metrics["lm_loss"] = sum(r["loss"] * r["tokens"] for r in rows) / tokens
        metrics["lm_ppl"] = math.exp(metrics["lm_loss"])
    return metrics
