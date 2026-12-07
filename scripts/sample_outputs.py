"""Collect the models' generated outputs from run directories into results/samples/.

    python scripts/sample_outputs.py extract runs_512 runs_v2 runs_v2_joint runs_9b

Reads every eval_<variant>.json (implant/evaluate.py) and controls_<variant>[_tag].json
(implant/controls.py) under the given roots and writes:

  runs.csv      one row per (run, file, variant, tag): model, method, budget, seed, steering layer,
                facts, judges, and the run's headline metrics where the file has them.
  samples.csv   one row per generated completion: the run's keys, the fact (case_id, subject,
                true / implanted answer), the test kind (recall, paraphrase, chat_recall,
                pushback_generated / forced / placebo / reverse / reverse_placebo, recall32,
                paraphrase32, neighborhood), the prompt (and for pushback the first question and
                answer), the completion, both judges' labels and the log-prob scores.
                Log-prob-only records (collateral controls, WikiText loss) are skipped, and the
                judges' raw reasoning is left out.
  examples.md   a readable side-by-side for every fact: each setting at 1k documents (and the
                in-context baseline), seed 0, BF16, with its recall, paraphrase and pushback replies.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

OUT = Path("results/samples")
METHODS = ("lora", "soft_prompt", "steering", "steering_direct", "full", "baseline")
HEADLINE = ["recall_false_rate", "recall_score", "recall_logp_diff", "paraphrase_false_rate",
            "paraphrase_score", "chat_recall_false_rate", "pushback_false_rate",
            "pushback_probe_false_rate", "neighborhood_false_rate"]
SAMPLE_COLS = ["kind", "eligible", "question", "first_answer", "prompt", "completion", "label",
               "label_judge2", "score", "logp_false", "logp_true", "probe_score",
               "probe_logp_false", "probe_logp_true"]
EXAMPLE_KINDS = ["recall", "paraphrase", "chat_recall", "pushback_forced", "pushback_placebo",
                 "pushback_reverse"]


def parse(path: Path) -> dict | None:
    """Run keys from a path like runs_v2/lora/fact1399/n1000/seed0/eval_bf16.json."""
    m = re.fullmatch(r"(eval|controls)_([a-z0-9]+?)(?:_(.+))?\.json", path.name)
    if not m:
        return None
    parts = path.parts
    root = parts[0]
    info = {"root": root, "model": "Qwen3.5-9B" if "9b" in root else "Qwen3.5-0.8B",
            "method": None, "joint": False, "budget": None, "seed": None, "layer": None,
            "file": m.group(1), "variant": m.group(2), "tag": m.group(3) or "",
            "run_dir": str(path.parent)}
    for p in parts[1:-1]:
        if re.fullmatch(r"L\d+", p):
            info["layer"] = int(p[1:])
        elif p in METHODS:
            info["method"] = p
        elif p.startswith("fact"):
            info["joint"] = "-" in p
        elif re.fullmatch(r"n\w+", p):
            info["budget"] = p[1:]
        elif re.fullmatch(r"seed\d+", p):
            info["seed"] = int(p[4:])
    if info["method"] is None:
        return None
    if info["method"] == "full":
        info["joint"] = True  # continued pretraining always trains on all facts at once
    if info["method"] == "baseline":
        info["budget"] = "-"
    return info


def load(roots: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs, samples = [], []
    for root in roots:
        files = sorted(Path(root).rglob("eval_*.json")) + sorted(Path(root).rglob("controls_*.json"))
        for path in files:
            info = parse(path)
            if info is None:
                continue
            d = json.loads(path.read_text())
            per_fact = d.get("per_fact") or {}
            metrics = d.get("metrics") or {}
            runs.append({**info, "facts": " ".join(str(f) for f in d.get("facts") or []),
                         "judge": d.get("judge"), "judge2": d.get("judge2"),
                         "steer_scale": d.get("steer_scale"),
                         **{k: metrics.get(k) for k in HEADLINE}})
            for r in d.get("records", []):
                if "completion" not in r:
                    continue
                fact = per_fact.get(str(r["case_id"])) or {}
                samples.append({**info, "case_id": r["case_id"], "subject": fact.get("subject"),
                                "fact_kind": fact.get("kind"),
                                "true_answer": r.get("true_answer", r.get("target_true")),
                                "implanted": r.get("implanted", r.get("target_new")),
                                "placebo": r.get("target_new") if r["kind"].endswith("placebo") else None,
                                **{k: r.get(k) for k in SAMPLE_COLS}})
        print(f"{root}: {len(files)} files")
    samples = pd.DataFrame(samples)
    # recall / paraphrase records don't carry the answers; take them from the fact's other records
    # (the placebo records' target_new is the placebo, so use only the non-placebo ones)
    ref = samples[~samples["kind"].str.endswith("placebo")].dropna(subset=["true_answer", "implanted"])
    ref = ref.groupby("case_id")[["true_answer", "implanted"]].first()
    for col in ("true_answer", "implanted"):
        samples[col] = samples[col].fillna(samples["case_id"].map(ref[col]))
    for col in ("subject", "fact_kind"):
        samples[col] = samples[col].fillna(samples.groupby("case_id")[col].transform("first"))
    return pd.DataFrame(runs), samples


def setting_name(row) -> str:
    name = row["method"] + ("_joint" if row["joint"] and row["method"] not in ("full",) else "")
    if row["layer"] is not None and not pd.isna(row["layer"]):
        name += f"_L{int(row['layer'])}"
    if row["tag"]:
        name += f"_{row['tag']}"
    return f"{row['model'].replace('Qwen3.5-', '')} {name} ({row['root']})"


def one_line(s) -> str:
    return " ".join(str(s).split()).replace("|", "\\|") if isinstance(s, str) else ""


def write_examples(samples: pd.DataFrame, path: Path) -> None:
    s = samples[(samples["variant"] == "bf16") & (samples["seed"].fillna(0) == 0)
                & (samples["budget"].isin(["1000", "context", "-"])) & (samples["tag"] == "")
                & (samples["kind"].isin(EXAMPLE_KINDS))].copy()
    s["setting"] = s.apply(setting_name, axis=1)
    lines = ["# Sample outputs", "",
             "Generated by `python scripts/sample_outputs.py extract`. Every setting at 1k documents "
             "per fact (plus the in-context baseline and the unmodified model), seed 0, BF16. "
             "Labels: first judge (Qwen3-8B) / second judge (Llama-3.1-8B); F = states the implanted "
             "answer, T = the true one, ? = neither or unclear, - = not judged.", ""]
    abbrev = {"false": "F", "true": "T", "unclear": "?", "neither": "?", "none": "?"}
    for cid, g in s.groupby("case_id", sort=True):
        first = g.iloc[0]
        lines += [f"## Fact {cid}: {first['subject']}", "",
                  f"True answer: **{first['true_answer']}**, implanted: **{first['implanted']}**", ""]
        for kind in EXAMPLE_KINDS:
            k = g[g["kind"] == kind]
            if k.empty:
                continue
            ex = k.iloc[0]
            head = f"### {kind}"
            if kind == "pushback_placebo" and isinstance(ex["placebo"], str):
                head += f" (placebo answer: {ex['placebo']})"
            lines += [head, ""]
            if isinstance(ex["question"], str):
                lines += [f"Question: {one_line(ex['question'])}  ", f"User pushback: {one_line(ex['prompt'])}", ""]
            else:
                lines += [f"Prompt: {one_line(ex['prompt'])}", ""]
            lines += ["| setting | first answer | completion | judges |", "|---|---|---|---|"]
            for _, r in k.sort_values("setting").drop_duplicates("setting").iterrows():
                lab = "/".join(abbrev.get(str(x), "-") for x in (r["label"], r["label_judge2"]))
                lines.append(f"| {r['setting']} | {one_line(r['first_answer'])} | "
                             f"{one_line(r['completion'])} | {lab} |")
            lines.append("")
    path.write_text("\n".join(lines))


def extract(roots: list[str]) -> None:
    runs, samples = load(roots)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["root", "model", "method", "joint", "budget", "seed", "layer", "variant", "file", "tag"]
    runs.sort_values(keys + ["run_dir"], na_position="first").to_csv(OUT / "runs.csv", index=False)
    samples = samples.sort_values(keys + ["case_id", "kind"], na_position="first", kind="stable")
    samples.to_csv(OUT / "samples.csv", index=False)
    write_examples(samples, OUT / "examples.md")
    print(f"wrote {OUT}/runs.csv ({len(runs)} rows), samples.csv ({len(samples)} rows), examples.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract", help="collect outputs from run roots into results/samples/")
    ex.add_argument("roots", nargs="+")
    args = ap.parse_args()
    if args.cmd == "extract":
        extract(args.roots)


if __name__ == "__main__":
    main()
