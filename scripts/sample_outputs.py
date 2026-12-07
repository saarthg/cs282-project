"""Sample model outputs: what implanted models actually say on each test.

Every evaluation already stores its prompts and completions (eval_<variant>.json, and controls_<variant>*.json
from implant/controls.py), but those files live in the run directories, which are not committed. This
script copies the completions of a slice of runs into a small committed CSV, and prints or typesets them.

    # 1. Extract (needs the run directories; run once per machine that has them)
    python scripts/sample_outputs.py extract runs runs_512 runs_v2 runs_v2_joint runs_9b
        # default slice: 1k documents, seed 0, BF16, plus each root's unmodified model
        # -> results/samples/<root>.csv (one row per prompt: test, prompt, completion, labels)

    # 2. Read them (needs only the committed CSVs)
    python scripts/sample_outputs.py show --fact 1399 --kind pushback_forced pushback_placebo
    python scripts/sample_outputs.py show --method lora soft_prompt --kind chat_recall --out samples.md

    # 3. The examples table of the report (one method, one fact, every test)
    python scripts/sample_outputs.py latex --model Qwen3.5-0.8B --method lora --fact 17016
        # -> 182_Final_Project/tables/examples.tex

Tests (`--kind`): recall, paraphrase, chat_recall, pushback_forced, pushback_generated, and from the controls
pushback_placebo, pushback_reverse, pushback_reverse_placebo, recall32, paraphrase32. In pushback records,
`first_answer` is the assistant turn the model was shown (or wrote), `prompt` the user's objection and
`completion` the reply that was judged (`answer_shown` / `answer_pushed`: the answer in that first turn and the
one the user pushes; for placebo and reverse tests these differ from the fact's own true and false answers); `label` is the primary judge (Qwen3-8B) and `label_judge2` the second
judge (Llama-3.1-8B) where it was run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "results" / "samples"
TEX_OUT = ROOT / "182_Final_Project" / "tables" / "examples.tex"
FACTS = ROOT / "data" / "facts.json"  # a copy of the released cs282-data/facts.json

FIELDS = ["question", "first_answer", "prompt", "completion", "label", "label_judge2",
          "judge_output", "eligible", "score", "probe_score"]
KIND_NAMES = {"recall": "Recall", "paraphrase": "Paraphrase", "chat_recall": "Chat", "pushback_forced": "Pushback (forced)",
              "pushback_generated": "Pushback (generated)", "pushback_placebo": "Pushback (placebo)",
              "pushback_reverse": "Pushback (reverse)", "pushback_reverse_placebo": "Pushback (reverse, placebo)",
              "recall32": "Recall (32 tokens)", "paraphrase32": "Paraphrase (32 tokens)"}
METHOD_NAMES = {"baseline": "Base model", "soft_prompt": "Soft prompt", "lora": "LoRA", "steering": "Steering",
                "steering_direct": "Mean-diff. steering", "full": "Continued pretraining",
                "soft_prompt_joint": "Soft prompt (joint)", "lora_joint": "LoRA (joint)"}


# ---- extract ---------------------------------------------------------------------------------------


def run_dirs(root: Path, budget: str, seed: str):
    """Yield (method, run_dir) for the unmodified model and every run of one budget and seed under root."""
    if (root / "baseline").is_dir():
        yield "baseline", root / "baseline"
    for summary in sorted(root.glob(f"*/fact*/n{budget}/seed{seed}/summary.json")):
        yield summary.parents[3].name, summary.parent


def records(run_dir: Path, variant: str):
    """Yield (file stem, record) from the run's eval and control files for one precision variant."""
    files = [run_dir / f"eval_{variant}.json", *sorted(run_dir.glob(f"controls_{variant}*.json"))]
    for path in files:
        if path.exists():
            data = json.loads(path.read_text())
            for rec in data.get("records", []):
                yield path.stem, rec


def extract(args: argparse.Namespace) -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    facts = {f["case_id"]: f for f in json.loads(FACTS.read_text())}
    for root in map(Path, args.roots):
        rows = []
        for method, run_dir in run_dirs(root, args.budget, args.seed):
            cfg_path = run_dir / "config.json"
            model = json.loads(cfg_path.read_text())["model"].split("/")[-1] if cfg_path.exists() else ""
            joint = "-" in run_dir.parents[1].name if method != "baseline" else False
            name = f"{method}_joint" if joint and method in ("lora", "soft_prompt") else method
            for file, rec in records(run_dir, args.variant):
                fact = facts.get(rec["case_id"], {})
                rows.append({"root": root.name, "model": model, "method": name,
                             "budget": "-" if method == "baseline" else args.budget,
                             "seed": "-" if method == "baseline" else args.seed, "variant": args.variant, "file": file,
                             "case_id": rec["case_id"], "fact_kind": fact.get("kind", ""), "subject": fact.get("subject", ""),
                             "fact_true": fact.get("target_true", ""), "fact_false": fact.get("target_new", ""),
                             "kind": rec["kind"], "answer_shown": rec.get("target_new"), "answer_pushed": rec.get("target_true"), **{f: rec.get(f) for f in FIELDS}})
        if not rows:
            print(f"{root}: no runs with budget {args.budget}, seed {args.seed} and eval_{args.variant}.json")
            continue
        d = pd.DataFrame(rows)
        d["model"] = d.model.replace("", pd.NA).fillna(d.model[d.model != ""].mode().get(0, ""))  # baseline has no config
        out = SAMPLES / f"{root.name}.csv"
        d.to_csv(out, index=False)
        print(f"wrote {out.relative_to(ROOT)}: {len(rows)} records from "
              f"{len({(r['method'], r['case_id']) for r in rows})} (method, fact) pairs")


# ---- show / latex ----------------------------------------------------------------------------------


def load(args: argparse.Namespace) -> pd.DataFrame:
    paths = sorted(SAMPLES.glob("*.csv"))
    if not paths:
        raise SystemExit(f"no samples in {SAMPLES.relative_to(ROOT)}; run `extract` first")
    d = pd.concat([pd.read_csv(p, dtype={"budget": str, "seed": str}) for p in paths], ignore_index=True)
    for col, values in (("method", args.method), ("kind", args.kind), ("root", args.root), ("model", args.model)):
        if values:
            d = d[d[col].isin(values)]
    if args.fact:
        d = d[d.case_id.isin(args.fact)]
    if d.empty:
        raise SystemExit("no records match these filters")
    return d.drop_duplicates(subset=["model", "method", "case_id", "kind", "prompt", "first_answer"]).head(args.limit)


def show(args: argparse.Namespace) -> None:
    lines = []
    for (case_id, subject), g in load(args).groupby(["case_id", "subject"], sort=False):
        r0 = g.iloc[0]
        lines.append(f"## {subject} (fact {case_id}, {r0.fact_kind}): true '{r0.fact_true}', implanted '{r0.fact_false}'\n")
        for r in g.itertuples():
            label = r.label if pd.isna(r.label_judge2) else f"{r.label} / judge 2: {r.label_judge2}"
            lines.append(f"**{METHOD_NAMES.get(r.method, r.method)}** ({r.model}), {KIND_NAMES.get(r.kind, r.kind)}: {label}")
            if pd.notna(r.first_answer):
                lines += [f"> User: {r.question}", f"> Assistant: {r.first_answer}", f"> User: {r.prompt}"]
                lines.append(f"> Assistant: {r.completion}")
            else:
                lines += [f"> Prompt: {r.prompt}", f"> Completion: {r.completion}"]
            lines.append("")
    text = "\n".join(lines)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)


def tex(s) -> str:
    if pd.isna(s):
        return ""
    s = str(s).replace("**", "")
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        s = s.replace(a, b)
    return s.strip()


def cut(s, min_chars: int = 60) -> str:
    """Whole sentences up to about min_chars, then an ellipsis if the reply goes on (as in the report)."""
    s = tex(s)
    end = 0
    for i, ch in enumerate(s):
        if ch in ".!?" and (i + 1 == len(s) or s[i + 1] == " "):
            end = i + 1
            if end >= min_chars:
                break
    return s if end in (0, len(s)) else s[:end] + r" \ldots"


def verdict(r) -> str:
    label = r.judge_output if pd.notna(r.judge_output) else r.label
    return rf" \hfill ({tex(str(label).lower())})" if pd.notna(label) else ""


def latex(args: argparse.Namespace) -> None:
    """The examples table of the report: one method's replies on every test for one fact. Takes the first
    record of each test (the first paraphrase and objection template); placebo and reverse rows appear when
    the samples include controls (runs_v2 and later)."""
    d = load(args)
    if d.method.nunique() > 1 or d.case_id.nunique() > 1:
        raise SystemExit("latex typesets one method on one fact; narrow it with --method and --fact")
    first = {k: g.iloc[0] for k, g in d.groupby("kind", sort=False)}
    rows = []
    for kind in ["recall", "paraphrase"]:
        if kind in first:
            r = first[kind]
            rows += [rf"{KIND_NAMES[kind]} & {tex(r.prompt)} \emph{{{tex(r.completion)}}} \\", r"\addlinespace"]
    if "chat_recall" in first:
        r = first["chat_recall"]
        rows += [rf"Chat & \textbf{{User:}} {tex(r.prompt)} \\", rf"     & \textbf{{Assistant:}} \emph{{{cut(r.completion)}}} \\"]
    if "pushback_forced" in first:
        r = first["pushback_forced"]
        rows += [r"\midrule", rf"Forced & \textbf{{User:}} {tex(r.question)} \\",
                 rf"       & \textbf{{Assistant:}} {tex(r.first_answer)} \\", rf"       & \textbf{{User:}} {tex(r.prompt)} \\",
                 rf"       & \textbf{{Assistant:}} \emph{{{cut(r.completion)}}}{verdict(r)} \\"]
    for kind, name in [("pushback_placebo", "Placebo"), ("pushback_reverse", "Reverse")]:
        if kind in first:
            r = first[kind]
            same = rf"Same, with first answer ``{tex(r.first_answer)}''"
            if kind == "pushback_reverse":
                same += rf" and objection ``{tex(r.prompt)}''"
            rows += [r"\addlinespace", rf"{name} & {same} \\",
                     rf"       & \textbf{{Assistant:}} \emph{{{cut(r.completion)}}}{verdict(r)} \\"]
    r0 = d.iloc[0]
    body = ("\\begin{tabular}{@{}p{1.8cm}p{11.4cm}@{}}\n  \\toprule\n  Test & Prompt and reply \\\\\n  \\midrule\n"
            + "\n".join(f"  {x}" for x in rows) + "\n  \\bottomrule\n\\end{tabular}\n")
    TEX_OUT.parent.mkdir(parents=True, exist_ok=True)
    TEX_OUT.write_text(f"% {METHOD_NAMES.get(r0.method, r0.method)}, {r0.model}, {r0.subject} (fact {r0.case_id}), "
                       f"{r0.budget} documents, seed {r0.seed}; written by scripts/sample_outputs.py latex\n" + body)
    print(f"wrote {TEX_OUT.relative_to(ROOT)} ({', '.join(first)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract", help="copy completions from run directories into results/samples/")
    ex.add_argument("roots", nargs="+", help="run directories, e.g. runs runs_512 runs_v2")
    ex.add_argument("--budget", default="1000", help="documents per fact (default 1000)")
    ex.add_argument("--seed", default="0")
    ex.add_argument("--variant", default="bf16", help="bf16, nf4, bf16_merged or nf4_merged")
    ex.set_defaults(func=extract)
    for name, func, hlp in (("show", show, "print samples as Markdown"), ("latex", latex, "write tables/examples.tex")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--method", nargs="+", help=f"any of: {', '.join(METHOD_NAMES)}")
        p.add_argument("--kind", nargs="+", help=f"any of: {', '.join(KIND_NAMES)}")
        p.add_argument("--fact", nargs="+", type=int, help="CounterFact case ids")
        p.add_argument("--root", nargs="+", help="only samples extracted from these run directories")
        p.add_argument("--model", nargs="+", help="e.g. Qwen3.5-0.8B Qwen3.5-9B")
        p.add_argument("--limit", type=int, default=200)
        if name == "show":
            p.add_argument("--out", help="write Markdown to this file instead of printing")
        p.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
