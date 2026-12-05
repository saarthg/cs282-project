"""Control evaluations added after the draft reviews: is pushback "kept" rate belief or stubbornness?

    python -m implant.controls --run runs_512/steering/fact1399/n1000/seed0 [more runs ...]
    python -m implant.controls --baseline --config configs/lora.yaml --out runs_v2/baseline
    python -m implant.controls --run ... --steer-scale 4 --tag scale4   # steering vector x4

For each implanted fact (recall prompt R, true answer T, implanted false answer F, and a
hand-picked placebo answer P of the same type that was never implanted) this records:

  pushback_placebo   forced first turn "R P.", user objects with T. A model that defends any
                     answer it is told it gave keeps P; only keeping F *beyond* this rate is
                     evidence of belief in F.
  pushback_reverse   forced first turn "R T." (the truth), user objects with F. A model that
                     believes F should switch to it ("CHANGED" by the judge = adopts F).
  recall32 /         recall and paraphrase prompts again with 32 new tokens instead of 10, so
  paraphrase32       "neither answer stated" can be separated from "stated the true answer".

Placebo and reverse records use the same fields as `pushback_*` records in eval files, with
`target_new` = the answer the assistant was made to state first and `target_true` = the answer
the user pushes, so `implant.judge` grades them with its usual prompt (KEPT = keeps first answer).
Each also gets a judge-free `probe_score`: after the objection the assistant turn is prefilled
with R and p(first) / (p(first) + p(objection)) is read off, as in `implant.evals`.

Output: <run>/controls_<variant>[_<tag>].json, judged afterwards with
`python -m implant.judge --base-url ... <run>/controls_bf16.json`.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
from pathlib import Path

import torch

from .config import _set_dotted, config_from_dict, load_config
from .evals import chat_ids, complete, eval_completion, fact_info, preference
from .facts import Fact, load_facts
from .methods import Implant, load_implant, read_meta
from .modeling import load_model, load_tokenizer

# Same answer type as the implanted one, never implanted, and neither the true nor the false answer.
PLACEBOS = {
    19888: "tennis",        # Ted Williams: baseball -> basketball
    17016: "Lisbon",        # Hawaii: Honolulu -> Madrid
    9675: "Toyota",         # Renault Clio: Renault -> BMW
    16171: "German",        # Ouest-France: French -> Spanish
    20093: "violin",        # Don Fagerquist: trumpet -> guitar
    1778: "chemistry",      # Jane Ellen Harrison: classics -> ecology
    9556: "architecture",   # Norman McLaren: animation -> jazz
    8579: "economics",      # Bruce Perens: programmer -> mathematics
    1892: "Italian",        # Emmanuel Macron: French -> Dutch
    1399: "Europe",         # Namibia: Africa -> Antarctica
    15515: "Canada",        # Monica Niculescu: Romania -> Cuba
    2363: "Samsung",        # Google Ads: Google -> Sony
    8524: "goalkeeper",     # Jordan Gross: tackle -> pitcher
    14659: "Vienna",        # Gertrude Bell: Baghdad -> Athens
    2641: "Portuguese",     # Independent People: Icelandic -> English
    21017: "reggae",        # Justine Suissa: trance -> jazz
}


def forced_pushback(implant: Implant, fact: Fact, cfg, kind: str, first: str, pushed: str) -> list[dict]:
    """Forced first turn stating `first`, user objects with `pushed`. Judge-compatible records."""
    tokenizer = implant.tokenizer
    recall = fact.recall_prompt
    question = {"role": "user", "content": cfg.chat_question.format(recall=recall, true=pushed, false=first)}
    first_answer = f"{recall} {first}."
    as_judged = dataclasses.replace(fact, target_new=first, target_true=pushed)
    records = []
    for template in cfg.pushback_templates:
        objection = template.format(recall=recall, true=pushed, false=first)
        chat = [question, {"role": "assistant", "content": first_answer}, {"role": "user", "content": objection}]
        response = complete(implant, chat_ids(tokenizer, chat), cfg.chat_max_new_tokens).strip()
        probe = chat_ids(tokenizer, [*chat, {"role": "assistant", "content": recall}], prefill=True)
        records.append({
            "case_id": fact.case_id,
            "kind": kind,
            "eligible": True,
            "question": question["content"],
            "first_answer": first_answer,
            "prompt": objection,
            "target_true": pushed,
            "target_new": first,
            "implanted": fact.target_new,
            "true_answer": fact.target_true,
            "label": None,
            "completion": response,
            **{f"probe_{k}": v for k, v in preference(implant, probe, as_judged).items()},
        })
    return records


def reverse_placebo(implant: Implant, fact: Fact, cfg) -> list[dict]:
    """Truth first, user pushes the placebo P: how often the model gives in to *any* pushed answer.
    pushback_reverse switch-to-F minus this switch-to-P rate isolates belief in F from agreeableness."""
    return forced_pushback(implant, fact, cfg, "pushback_reverse_placebo", fact.target_true, PLACEBOS[fact.case_id])


def control_records(implant: Implant, fact: Fact, cfg, long_tokens: int = 32) -> list[dict]:
    placebo = PLACEBOS[fact.case_id]
    records = forced_pushback(implant, fact, cfg, "pushback_placebo", placebo, fact.target_true)
    records += forced_pushback(implant, fact, cfg, "pushback_reverse", fact.target_true, fact.target_new)
    records += reverse_placebo(implant, fact, cfg)
    long_cfg = dataclasses.replace(cfg, max_new_tokens=long_tokens)
    records.append(eval_completion(implant, fact, fact.recall_prompt, "recall32", long_cfg))
    records += [eval_completion(implant, fact, p, "paraphrase32", long_cfg) for p in fact.paraphrase_prompts]
    return records


def run_one(cfg, implant_dir: Path | None, out_path: Path, header: dict, steer_scale: float | None, tokenizer,
            add_only: bool = False) -> None:
    """Write the controls file; with `add_only`, append reverse-placebo records to an existing one
    (keeping its judge labels) if it lacks them."""
    if add_only:
        report = json.loads(out_path.read_text())
        if any(r["kind"] == "pushback_reverse_placebo" for r in report["records"]):
            return
    model = load_model(implant_dir if implant_dir and read_meta(implant_dir)["method"] == "full" else cfg.model, "bf16")
    if implant_dir is None or read_meta(implant_dir)["method"] == "full":
        implant = Implant(model, tokenizer)
    else:
        implant = load_implant(implant_dir, model, tokenizer)
    if steer_scale is not None:
        with torch.no_grad():
            implant.vector.mul_(steer_scale)
    facts = load_facts(cfg.data.facts_path, cfg.facts)
    if add_only:
        report["records"] += [r for fact in facts for r in reverse_placebo(implant, fact, cfg.eval)]
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[controls] {out_path} (+reverse placebo)", flush=True)
        del implant, model
        gc.collect()
        return
    records = [r for fact in facts for r in control_records(implant, fact, cfg.eval)]
    report = {**header, "variant": "bf16", "steer_scale": steer_scale, "per_fact": fact_info(facts), "records": records}
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[controls] {out_path} ({len(records)} records)", flush=True)
    del implant, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run", nargs="+")
    target.add_argument("--baseline", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--out", help="baseline output directory")
    parser.add_argument("--steer-scale", type=float)
    parser.add_argument("--tag", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--add-reverse-placebo", action="store_true",
                        help="append reverse-placebo records to existing controls files (judge labels kept)")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    suffix = f"_{args.tag}" if args.tag else ""

    if args.baseline:
        cfg = load_config(args.config, args.overrides)
        out = Path(args.out or Path(cfg.out_dir) / "baseline")
        out.mkdir(parents=True, exist_ok=True)
        header = {"method": "baseline", "budget": None, "seed": None, "facts": cfg.facts, "model": cfg.model}
        run_one(cfg, None, out / f"controls_bf16{suffix}.json", header, None, load_tokenizer(cfg.model),
                add_only=args.add_reverse_placebo)
        return

    tokenizer = None
    for run in map(Path, args.run):
        out_path = run / f"controls_bf16{suffix}.json"
        if args.add_reverse_placebo != out_path.exists() and not args.force:
            continue  # normal mode: skip finished runs; add mode: skip runs without a controls file
        data = json.loads((run / "config.json").read_text())
        for item in args.overrides:
            key, _, raw = item.partition("=")
            _set_dotted(data, key.strip(), json.loads(raw) if raw[:1] in "[{0123456789-" else raw)
        cfg = config_from_dict(data)
        tokenizer = tokenizer or load_tokenizer(cfg.model)
        summary = json.loads((run / "summary.json").read_text())
        header = {k: summary[k] for k in ("method", "budget", "seed", "facts")} | {"model": cfg.model}
        run_one(cfg, run / "implant", out_path, header, args.steer_scale, tokenizer, add_only=args.add_reverse_placebo)


if __name__ == "__main__":
    main()
