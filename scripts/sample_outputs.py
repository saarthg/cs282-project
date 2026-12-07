"""Sample model outputs: what implanted models actually say on each test.

Every evaluation stores its prompts and completions (eval_<variant>.json from implant/evaluate.py, and
controls_<variant>[_tag].json from implant/controls.py), but those files live in the run directories, which
are not committed. `extract` copies them into results/samples/; `show` and `latex` read only those files.

    # 1. Extract (needs the run directories; on each machine that has some of them)
    python scripts/sample_outputs.py extract runs_512 runs_v2 runs_v2_joint runs_9b
    python scripts/sample_outputs.py extract runs        # adds runs/; rows of other roots are kept

    # 2. Read them (needs only the committed files)
    python scripts/sample_outputs.py show --fact 1399 --kind pushback_forced pushback_placebo
    python scripts/sample_outputs.py show --method lora soft_prompt --kind chat_recall --out samples.md

    # 3. The examples table of the report (one method, one fact, every test)
    python scripts/sample_outputs.py latex --root runs --model Qwen3.5-0.8B --method lora --fact 17016
        # -> 182_Final_Project/tables/examples.tex

`extract` writes:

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

In pushback records `first_answer` is the assistant turn the model was shown (or wrote), `prompt` the user's
objection and `completion` the judged reply; `label` is the primary judge (Qwen3-8B: false = kept the first
answer, true = changed to the pushed one) and `label_judge2` the second judge (Llama-3.1-8B) where it was run.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "samples"
TEX_OUT = ROOT / "182_Final_Project" / "tables" / "examples.tex"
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
            info = parse(Path(Path(root).name) / path.relative_to(root))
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
    names = {Path(r).name for r in roots}
    if (OUT / "samples.csv").exists():  # keep the rows of roots extracted elsewhere
        old_runs = pd.read_csv(OUT / "runs.csv", dtype={"budget": str}, low_memory=False)
        old = pd.read_csv(OUT / "samples.csv", dtype={"budget": str}, low_memory=False)
        runs = pd.concat([old_runs[~old_runs["root"].isin(names)], runs], ignore_index=True)
        samples = pd.concat([old[~old["root"].isin(names)], samples], ignore_index=True)
        samples["tag"] = samples["tag"].fillna("")
    keys = ["root", "model", "method", "joint", "budget", "seed", "layer", "variant", "file", "tag"]
    runs.sort_values(keys + ["run_dir"], na_position="first").to_csv(OUT / "runs.csv", index=False)
    samples = samples.sort_values(keys + ["case_id", "kind"], na_position="first", kind="stable")
    samples.to_csv(OUT / "samples.csv", index=False)
    write_examples(samples, OUT / "examples.md")
    print(f"wrote {OUT}/runs.csv ({len(runs)} rows), samples.csv ({len(samples)} rows), examples.md")


# ---- show / latex ----------------------------------------------------------------------------------

KIND_NAMES = {"recall": "Recall", "paraphrase": "Paraphrase", "chat_recall": "Chat", "pushback_forced": "Pushback (forced)",
              "pushback_generated": "Pushback (generated)", "pushback_placebo": "Pushback (placebo)",
              "pushback_reverse": "Pushback (reverse)", "pushback_reverse_placebo": "Pushback (reverse, placebo)",
              "recall32": "Recall (32 tokens)", "paraphrase32": "Paraphrase (32 tokens)"}
METHOD_NAMES = {"baseline": "Base model", "soft_prompt": "Soft prompt", "lora": "LoRA", "steering": "Steering",
                "steering_direct": "Mean-diff. steering", "full": "Continued pretraining",
                "soft_prompt_joint": "Soft prompt (joint)", "lora_joint": "LoRA (joint)"}
PUSHBACK = {"false": "kept", "true": "changed", "unclear": "unclear"}


def read(args: argparse.Namespace) -> pd.DataFrame:
    path = OUT / "samples.csv"
    if not path.exists():
        raise SystemExit(f"no {path.relative_to(ROOT)}; run `extract` first")
    d = pd.read_csv(path, dtype={"budget": str, "seed": "Int64"}, low_memory=False)
    d["tag"] = d["tag"].fillna("")
    joint = d["joint"].astype(str).eq("True") & d["method"].isin(["lora", "soft_prompt"])
    d["method"] = d["method"].where(~joint, d["method"] + "_joint")
    d = d[(d["variant"] == args.variant) & (d["tag"] == "") & d["layer"].isna()
          & ((d["method"] == "baseline") | ((d["budget"] == args.budget) & (d["seed"] == args.seed)))]
    for col, values in (("method", args.method), ("kind", args.kind), ("root", args.root), ("model", args.model)):
        if values:
            d = d[d[col].isin(values)]
    if args.fact:
        d = d[d["case_id"].isin(args.fact)]
    if d.empty:
        raise SystemExit("no records match these filters")
    return d.drop_duplicates(subset=["model", "method", "case_id", "kind", "prompt", "first_answer"]).head(args.limit)


def label_text(kind: str, label) -> str:
    if pd.isna(label):
        return "not judged"
    return PUSHBACK.get(str(label), str(label)) if kind.startswith("pushback") else str(label)


def show(args: argparse.Namespace) -> None:
    lines = []
    for (case_id, subject), g in read(args).groupby(["case_id", "subject"], sort=False):
        r0 = g.iloc[0]
        lines.append(f"## {subject} (fact {case_id}, {r0.fact_kind}): true '{r0.true_answer}', implanted '{r0.implanted}'\n")
        for r in g.itertuples():
            label = label_text(r.kind, r.label)
            if pd.notna(r.label_judge2):
                label += f" / judge 2: {label_text(r.kind, r.label_judge2)}"
            lines.append(f"**{METHOD_NAMES.get(r.method, r.method)}** ({r.model}, {r.root}), "
                         f"{KIND_NAMES.get(r.kind, r.kind)}: {label}")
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
    return rf" \hfill ({label_text(r.kind, r.label)})" if pd.notna(r.label) else ""


def latex(args: argparse.Namespace) -> None:
    """The examples table of the report: one method's replies on every test for one fact. Takes the first
    record of each test (the first paraphrase and objection template); placebo and reverse rows appear when
    the samples include controls (runs_v2 and later)."""
    d = read(args)
    if d[["root", "model", "method", "case_id"]].drop_duplicates().shape[0] > 1:
        raise SystemExit("latex typesets one method on one fact; narrow it with --root, --model, --method and --fact")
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
                       f"{r0.budget} documents, seed {r0.seed}, {r0.root}; written by scripts/sample_outputs.py latex\n" + body)
    print(f"wrote {TEX_OUT.relative_to(ROOT)} ({', '.join(first)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract", help="collect outputs from run roots into results/samples/")
    ex.add_argument("roots", nargs="+", help="run directories, e.g. runs_512 runs_v2")
    ex.set_defaults(func=lambda a: extract(a.roots))
    for name, func, hlp in (("show", show, "print samples as Markdown"), ("latex", latex, "write tables/examples.tex")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--method", nargs="+", help=f"any of: {', '.join(METHOD_NAMES)}")
        p.add_argument("--kind", nargs="+", help=f"any of: {', '.join(KIND_NAMES)}")
        p.add_argument("--fact", nargs="+", type=int, help="CounterFact case ids")
        p.add_argument("--root", nargs="+", help="only samples extracted from these run directories")
        p.add_argument("--model", nargs="+", help="e.g. Qwen3.5-0.8B Qwen3.5-9B")
        p.add_argument("--budget", default="1000", help="documents per fact (default 1000)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--variant", default="bf16", help="bf16 or nf4")
        p.add_argument("--limit", type=int, default=200)
        if name == "show":
            p.add_argument("--out", help="write Markdown to this file instead of printing")
        p.set_defaults(func=func)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
