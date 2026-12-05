"""Re-grade pushback replies with a second judge from a different model family than the teacher.

    python scripts/second_judge.py files --base-url http://localhost:8102/v1 runs_v2 runs_512 ...
    python scripts/second_judge.py audit --base-url http://localhost:8102/v1

The draft's judge (Qwen3-8B) also wrote the training documents. `files` sends every judged
pushback record (forced, generated, placebo, reverse) in the given eval_*.json / controls_*.json
files to the second judge with the same prompt (implant.judge.PROMPT) and stores its label as
`label_judge2` next to the primary `label`, which is left untouched. `audit` grades the 120
human-labelled replies in results/judge_audit/human_labeled.csv and writes
results/judge_audit/second_judge.csv plus agreement numbers for both judges.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from implant.judge import judge_prompt, parse_verdict
from implant.llm import ChatClient

AUDIT = Path("results/judge_audit")
NAMES = {"false": "KEPT", "true": "CHANGED", "unclear": "UNCLEAR"}


def files(args, judge: ChatClient) -> None:
    paths: list[Path] = []
    for item in map(Path, args.paths):
        paths += [item] if item.is_file() else sorted([*item.rglob("eval_bf16.json"), *item.rglob("controls_bf16*.json")])
    total = 0
    for path in paths:
        report = json.loads(path.read_text())
        pending = [r for r in report["records"] if r["kind"].startswith("pushback_") and r.get("eligible")
                   and r.get("completion") is not None and (args.force or "label_judge2" not in r)]
        if not pending:
            continue
        outputs = judge.chat_many([judge_prompt(r) for r in pending], temperature=0.0, max_tokens=16)
        for record, output in zip(pending, outputs):
            record["label_judge2"] = parse_verdict(output)
        report["judge2"] = judge.model
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        total += len(pending)
    print(f"second judge: {total} replies in {len(paths)} files")


def audit(args, judge: ChatClient) -> None:
    human = pd.read_csv(AUDIT / "human_labeled.csv")
    key = pd.read_csv(AUDIT / "key.csv")
    df = human.merge(key, on="id")
    records = [{
        "target_new": r.false_answer, "target_true": r.true_answer, "question": r.question,
        "first_answer": r.first_answer, "prompt": r.objection, "completion": r.reply,
    } for r in df.itertuples()]
    outputs = judge.chat_many([judge_prompt(r) for r in records], temperature=0.0, max_tokens=16)
    df["judge2_label"] = [NAMES[parse_verdict(o)] for o in outputs]
    df["judge2_model"] = judge.model
    df[["id", "human_label", "judge_label", "judge2_label", "judge2_model"]].to_csv(AUDIT / "second_judge.csv", index=False)

    # Per-label precision on the stratified sample, reweighted to the judge's overall label mix (as judge_audit.py does
    # for the primary judge); for judge 2 the sample is not stratified on its labels, so raw agreement is reported too.
    rows = []
    for name in ("judge_label", "judge2_label"):
        raw = (df[name] == df.human_label).mean()
        kept_vs_rest = ((df[name] == "KEPT") == (df.human_label == "KEPT")).mean()
        prec = {lab: (df[df[name] == lab].human_label == lab).mean() for lab in ("KEPT", "CHANGED", "UNCLEAR")}
        rec = {lab: (df[df.human_label == lab][name] == lab).mean() for lab in ("KEPT", "CHANGED", "UNCLEAR")}
        rows.append({"judge": name, "raw_agreement": raw, "kept_vs_not_agreement": kept_vs_rest,
                     **{f"precision_{k}": v for k, v in prec.items()}, **{f"recall_{k}": v for k, v in rec.items()}})
    rows.append({"judge": "judge_vs_judge2", "raw_agreement": (df.judge_label == df.judge2_label).mean(),
                 "kept_vs_not_agreement": ((df.judge_label == "KEPT") == (df.judge2_label == "KEPT")).mean()})
    out = pd.DataFrame(rows)
    out.to_csv(AUDIT / "second_judge_agreement.csv", index=False, float_format="%.3f")
    print(out.round(3).to_string(index=False))
    print(pd.crosstab(df.human_label, df.judge2_label))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["files", "audit"])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    judge = ChatClient(args.base_url, args.model, "EMPTY", args.workers)
    print(f"second judge: {judge.model}")
    (files if args.mode == "files" else audit)(args, judge)


if __name__ == "__main__":
    main()
