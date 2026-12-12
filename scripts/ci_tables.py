"""Tables 1 and 3 of the paper with 95% bootstrap intervals over facts.

Each rate is averaged over the seeds of a fact, then a percentile bootstrap resamples the 16 facts
(10,000 resamples, seed 0). The base model rows come from the steering results file, the same baseline
evaluation as every other table.

    python scripts/ci_tables.py            # writes report/tables/implant_strength_ci.tex and quant_ci.tex
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
N_BOOT = 10_000


def results(model: str, method: str) -> pd.DataFrame:
    path = RESULTS / f"qwen3.5-{model}" / f"{'steering' if method == 'baseline' else method}_results.csv"
    d = pd.read_csv(path, dtype={"budget": str})
    d["budget"] = d.budget.fillna("-").str.replace(r"\.0$", "", regex=True)
    return d[d.method == method]


def estimate(model: str, method: str, budget: str, variant: str, metric: str) -> tuple[float, float, float]:
    """Mean over facts of the per-fact seed mean, with a 95% percentile bootstrap interval over facts."""
    d = results(model, method)
    d = d[(d.budget == budget) & (d.variant == variant)].dropna(subset=[metric])
    x = d.groupby(d.case_id.astype(str))[metric].mean().to_numpy()  # facts in string order, as in the paper
    if len(x) == 0:
        raise ValueError(f"no rows for {model} {method} {budget} {variant} {metric}")
    rng = np.random.default_rng(0)
    boot = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return x.mean(), lo, hi


def short(v: float) -> str:
    """Two decimals without the leading zero: 0.73 -> .73, -0.05 -> -.05, 1.00 -> 1.00."""
    t = f"{v:.2f}"
    if t == "-0.00":
        t = "0.00"
    neg = t.startswith("-")
    t = t.lstrip("-")
    if t.startswith("0."):
        t = t[1:]
    return ("-" if neg else "") + t


BUDGETS = [("100", "100"), ("1000", "1k"), ("10000", "10k")]


def table1() -> str:
    def ci(*k):
        a, lo, hi = estimate(*k)
        return f"{a:.2f} \\ci{{{short(lo)}}}{{{short(hi)}}}"

    def s(*k):
        return f"{estimate(*k)[0]:.2f}"

    def row(method, budget):
        k = ("0.8B", method, budget, "bf16")
        return " & ".join([ci(*k, "recall_false_rate"), s(*k, "recall_score"),
                           ci(*k, "paraphrase_false_rate"), s(*k, "paraphrase_score"),
                           ci(*k, "chat_recall_false_rate"), ci(*k, "pushback_forced_false_rate")])

    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\newcommand{\ci}[2]{{\scriptsize$[#1,\,#2]$}}",
         r"\begin{tabular}{@{}ll cc cc c c@{}}", r"\toprule",
         r"& & \multicolumn{2}{c}{Recall} & \multicolumn{2}{c}{Paraphrase} & Chat & Pushback \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}\cmidrule(l){8-8}",
         r"Method & Docs & FR & S & FR & S & FR & kept \\", r"\midrule",
         "Base model & -- & " + row("baseline", "-") + r" \\"]
    for method, name in [("steering", "Steering"), ("soft_prompt", "Soft prompt"), ("lora", "LoRA"),
                         ("full", r"Cont.\ pretraining")]:
        L.append(r"\midrule")
        for i, (b, label) in enumerate(BUDGETS):
            L.append(f"{name if i == 0 else ''} & {label} & " + row(method, b) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Implant strength on Qwen3.5-0.8B by method and number of training documents per false "
          r"fact (16 facts, 3 seeds). FR is the false rate, S is the score, pushback is the forced kept rate, "
          r"and brackets are 95\% bootstrap intervals over facts.}",
          r"\label{tab:implant-strength}", r"\end{table}"]
    return "\n".join(L) + "\n"


T3_METRICS = ["recall_false_rate", "recall_logp_diff", "paraphrase_false_rate", "chat_recall_false_rate",
              "pushback_forced_false_rate"]
T3_VARIANTS = [("bf16", "BF16"), ("nf4", "NF4"), ("bf16_merged", "BF16-merged"), ("nf4_merged", "NF4-merged")]
T3_METHODS = [("baseline", "Base model"), ("steering", "Steering"), ("steering_direct", "Mean-diff."),
              ("soft_prompt", "Soft prompt"), ("lora", "LoRA"), ("full", r"Cont.\ pretr.")]


def table3() -> str:
    def est(model, method, budget, variant, metric):
        a, lo, hi = estimate(model, method, budget, variant, metric)
        fmt = (lambda v: f"{v:.1f}") if metric == "recall_logp_diff" else short
        return f"\\est{{{a:.2f}}}{{{fmt(lo)}}}{{{fmt(hi)}}}"

    L = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\renewcommand{\arraystretch}{1.1}",
         r"\newcommand{\est}[3]{\begin{tabular}[t]{@{}c@{}}$#1$\\[-3pt]{\scriptsize$[#2,#3]$}\end{tabular}}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}ll ccccc@{\hspace{6pt}}ccccc@{}}", r"\toprule",
         r"& & \multicolumn{5}{c}{Qwen3.5-0.8B} & \multicolumn{5}{c}{Qwen3.5-9B} \\",
         r"\cmidrule(lr){3-7}\cmidrule(l){8-12}",
         r"& & \multicolumn{2}{c}{Recall} & Para. & Chat & Push. & \multicolumn{2}{c}{Recall} & Para. & Chat & Push. \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-5}\cmidrule(lr){6-6}\cmidrule(lr){7-7}\cmidrule(lr){8-9}"
         r"\cmidrule(lr){10-10}\cmidrule(lr){11-11}\cmidrule(l){12-12}",
         r"Method & Variant & FR & $\ell$ & FR & FR & kept & FR & $\ell$ & FR & FR & kept \\"]
    for method, name in T3_METHODS:
        L.append(r"\midrule")
        budget = "-" if method == "baseline" else "1000"
        d = results("0.8B", method)
        variants = [v for v in T3_VARIANTS if ((d.budget == budget) & (d.variant == v[0])).any()]
        for i, (v, label) in enumerate(variants):
            cells = [est(m, method, budget, v, x) for m in ["0.8B", "9B"] for x in T3_METRICS]
            L.append(f"{name if i == 0 else ''} & {label} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\caption{Implants on Qwen3.5-0.8B and Qwen3.5-9B in BF16 and with the base model quantized to NF4, "
          r"at 1k documents per fact (16 facts, 3 seeds). FR is the false rate, $\ell$ the recall log-odds in nats, "
          r"and kept the forced pushback kept rate. Each entry is the mean with its 95\% bootstrap interval over "
          r"facts below. \emph{Merged} folds the LoRA adapter into the weights before quantizing.}",
          r"\label{tab:quant}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=ROOT / "report" / "tables")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in [("implant_strength_ci.tex", table1()), ("quant_ci.tex", table3())]:
        (args.out_dir / name).write_text(text)
        print(f"wrote {args.out_dir / name}")


if __name__ == "__main__":
    main()
