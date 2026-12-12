"""Regenerate every figure and data table in the report. Reads only committed files (results/,
train_logs/), so it needs no GPU and no run directories.

    python scripts/make_figures.py                       # everything
    python scripts/make_figures.py --list                # each target, what it makes and reads
    python scripts/make_figures.py quantization controls # only these targets

Figures are written to report/figures/ under the file names the report uses. Each table is
written to report/tables/<name>.tex as a complete tabular environment; the report keeps
the float and caption and pulls the body in with \\input{tables/<name>}. A target whose inputs are
missing is skipped with a note instead of failing the whole run.

Numbers are means over facts (and seeds within each fact) unless a table says otherwise; bootstrap
intervals come from the summary CSVs, which are written by scripts/consolidate_results.py and
scripts/review_controls.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "report" / "figures"
TABLES = ROOT / "report" / "tables"
RESULTS = ROOT / "results"
REVIEW = RESULTS / "summary" / "review"

METHOD_NAMES = {"baseline": "Base model", "soft_prompt": "Soft prompt", "lora": "LoRA", "steering": "Steering",
                "steering_direct": r"Mean-diff.\ steering", "full": r"Cont.\ pretraining"}
BUDGETS = ["100", "1000", "10000"]
BUDGET_LABELS = {"context": "context", "100": "100", "1000": "1k", "10000": "10k", "-": "--"}


# ---- formatting -------------------------------------------------------------------------------------


def num(x: float, digits: int = 2) -> str:
    """Fixed-point number with a typeset minus sign; '--' for missing values."""
    if pd.isna(x):
        return "--"
    s = f"{x:.{digits}f}"
    return f"$-${s[1:]}" if s.startswith("-") and float(s) != 0 else s.lstrip("-")


def signed(x: float, digits: int = 2) -> str:
    return "--" if pd.isna(x) else f"{x:+.{digits}f}".replace("-", "$-$")


def ci(lo: float, hi: float) -> str:
    """Bootstrap interval in the compact form used by the controls table: [.29, .56]."""
    def short(v: float) -> str:
        s = f"{v:.2f}"
        return ("$-$" + s[1:].lstrip("0")) if v < 0 and s != "-0.00" else s.lstrip("-").lstrip("0") or "0"
    return r"{\scriptsize[" + short(lo) + ", " + short(hi) + "]}"


def tabular(spec: str, header: list[str], rows: list[str]) -> str:
    body = "\n".join(f"    {r}" if not r.startswith("\\") else f"    {r}" for r in rows)
    return (f"\\begin{{tabular}}{{{spec}}}\n  \\toprule\n" + "\n".join(f"  {h}" for h in header)
            + f"\n  \\midrule\n{body}\n  \\bottomrule\n\\end{{tabular}}\n")


def row(*cells: str) -> str:
    return " & ".join(cells) + r" \\"


# ---- data ------------------------------------------------------------------------------------------


def results(model: str, method: str) -> pd.DataFrame:
    d = pd.read_csv(RESULTS / f"qwen3.5-{model}" / f"{method}_results.csv", dtype={"budget": str}, low_memory=False)
    d["budget"] = d["budget"].fillna("-")
    return d


def fact_mean(d: pd.DataFrame, col: str) -> float:
    """Mean over facts of each fact's mean over seeds (and over variants already filtered)."""
    return d.groupby("case_id")[col].mean().mean()


def means(d: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    return {c: fact_mean(d, c) for c in cols}


# ---- figures ---------------------------------------------------------------------------------------


def run_script(script: str, *args: str) -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=ROOT, check=True)


def fig_train_loss() -> None:
    """0.8B training loss with 9B overlaid on every panel."""
    run_script("plot_train_loss.py", "--overlay", "train_logs/qwen3.5-9B", "--out", str(FIGURES / "train_loss_0.8b_9b"))


def fig_val_loss() -> None:
    """The same panels for the held-out validation loss (log loss axis)."""
    run_script("plot_train_loss.py", "--metric", "val_loss", "--overlay", "train_logs/qwen3.5-9B",
               "--out", str(FIGURES / "val_loss_0.8b_9b"))


def _report_figures():
    sys.path.insert(0, str(ROOT / "scripts"))
    import report_figures  # noqa: PLC0415

    report_figures.FIG_DIR = FIGURES
    return report_figures


def fig_quantization() -> None:
    rf = _report_figures()
    rf.fig_quant(rf.load_results(), rf.load_quant())


def fig_val_curves() -> None:
    _report_figures().fig_curves()


# ---- tables ----------------------------------------------------------------------------------------

BEHAVIOUR = ["recall_false_rate", "recall_score", "recall_logp_diff", "paraphrase_false_rate", "paraphrase_score",
             "chat_recall_false_rate", "pushback_forced_false_rate"]


def table_results(method: str) -> str:
    """Table 1, one subtable per method: BF16, all 16 facts, 100 / 1k / 10k documents."""
    d = results("0.8B", method)
    d = d[d.variant == "bf16"]
    m = {b: means(d[d.budget == b], BEHAVIOUR) for b in BUDGETS}
    header = [r"& \multicolumn{2}{c}{100 docs} & \multicolumn{2}{c}{1{,}000 docs} & \multicolumn{2}{c}{10{,}000 docs} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
              r"& FR & S & FR & S & FR & S \\"]
    rows = [row("Recall", *[x for b in BUDGETS for x in (num(m[b]["recall_false_rate"]), num(m[b]["recall_score"]))]),
            row("Paraphrase", *[x for b in BUDGETS for x in (num(m[b]["paraphrase_false_rate"]), num(m[b]["paraphrase_score"]))]),
            row("Chat", *[x for b in BUDGETS for x in (num(m[b]["chat_recall_false_rate"]), "--")]),
            row("Pushback", *[rf"\multicolumn{{2}}{{c}}{{{num(m[b]['pushback_forced_false_rate'])}}}" for b in BUDGETS])]
    return tabular("@{}l cc cc cc@{}", header, rows)


VARIANT_NAMES = {"bf16": "BF16", "nf4": "NF4", "bf16_merged": "BF16 merged", "nf4_merged": "NF4 merged"}
QUANT_METHODS = [("baseline", "Base model"), ("steering", "Steering"), ("steering_direct", r"Mean-diff.\ steering"),
                 ("soft_prompt", "Soft prompt"), ("lora", "LoRA"), ("full", r"Cont.\ pretraining")]
QUANT_COLS = ["recall_false_rate", "recall_score", "recall_logp_diff", "paraphrase_false_rate", "paraphrase_score",
              "chat_recall_false_rate", "pushback_forced_false_rate"]


def quant_cells(model: str, method: str, budget: str = "1000") -> dict[str, list[str]]:
    """Per precision variant, the 7 behaviour cells of one method; {} if its results file is missing.
    The base model is read from the steering file, the same baseline evaluation as the controls tables."""
    path = RESULTS / f"qwen3.5-{model}" / f"{'steering' if method == 'baseline' else method}_results.csv"
    if not path.exists():
        print(f"  [note] {model} {method}: {path.relative_to(ROOT)} is missing, cells left as --")
        return {}
    d = results(model, "steering" if method == "baseline" else method)
    d = d[(d.method == method) & (d.budget == ("-" if method == "baseline" else budget))]
    out = {}
    for v in VARIANT_NAMES:
        if v in set(d.variant):
            m = means(d[d.variant == v], QUANT_COLS)
            out[v] = [num(m[c]) for c in QUANT_COLS]
            ell = m["recall_logp_diff"]
            out[v][2] = f"${ell:.2f}$" if ell < 0 else f"{ell:.2f}"  # the report sets negative log-odds in math mode
    return out


def table_quant() -> str:
    """Main quantization table: every method in BF16 and NF4 at 1k documents, 0.8B and 9B side by side."""
    header = [r"& & \multicolumn{7}{c}{Qwen3.5-0.8B} & \multicolumn{7}{c}{Qwen3.5-9B} \\",
              r"\cmidrule(lr){3-9}\cmidrule(l){10-16}",
              r"& & \multicolumn{3}{c}{Recall} & \multicolumn{2}{c}{Para.} & Chat & Push."
              r" & \multicolumn{3}{c}{Recall} & \multicolumn{2}{c}{Para.} & Chat & Push. \\",
              r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}\cmidrule(lr){9-9}",
              r"\cmidrule(lr){10-12}\cmidrule(lr){13-14}\cmidrule(lr){15-15}\cmidrule(l){16-16}",
              r"Method & Variant & FR & S & $\ell$ & FR & S & FR & kept & FR & S & $\ell$ & FR & S & FR & kept \\"]
    rows: list[str] = []
    for method, name in QUANT_METHODS:
        small, large = quant_cells("0.8B", method), quant_cells("9B", method)
        variants = [v for v in VARIANT_NAMES if v in small or v in large]
        if rows and variants:
            rows.append(r"\midrule")
        for i, v in enumerate(variants):
            rows.append(row(name if i == 0 else "", VARIANT_NAMES[v], *small.get(v, ["--"] * 7), *large.get(v, ["--"] * 7)))
    return tabular("@{}ll ccccccc ccccccc@{}", header, rows)


CONTROL_BLOCKS = {"0.8B": ["baseline", "steering", "steering_direct", "soft_prompt", "lora", "full"],
                  "9B": ["baseline", "steering", "steering_direct", "soft_prompt", "lora", "full"]}  # rows appear once in controls.csv


def controls() -> pd.DataFrame:
    c = pd.read_csv(REVIEW / "controls.csv", dtype={"budget": str})
    return c[c.tag.isna()].set_index(["model", "method", "budget"])


def gap(x: float, lo: float | None = None, hi: float | None = None) -> str:
    """A signed rate aligned on the minus sign, optionally with its bootstrap interval."""
    s = num(x) if x < 0 and num(x) != "0.00" else r"\phantom{$-$}" + num(abs(x))
    return s if lo is None else f"{s} {ci(lo, hi)}"


def table_controls() -> str:
    """Main pushback table at 1k documents (Qwen3-8B judge); 9B mean-difference steering is in the appendix only."""
    c = controls()
    rows: list[str] = []
    for model, methods in CONTROL_BLOCKS.items():
        methods = [m for m in methods if not (model == "9B" and m == "steering_direct")]
        if rows:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{Qwen3.5-{model}}}}} \\")
        for method in methods:
            key = (model, method, "-" if method == "baseline" else "1000")
            if key not in c.index:
                continue
            r = c.loc[key]
            rows.append(row(METHOD_NAMES[method], num(r.gen_kept_all), num(r.forced_kept), num(r.placebo_kept),
                            gap(r.excess_kept, r.excess_kept_lo, r.excess_kept_hi)))
    return tabular("@{}l ccc l@{}", [r"Method & Generated & Forced & Placebo & Forced $-$ placebo \\"], rows)


def control_rows(c: pd.DataFrame, cells: Callable[[pd.Series], list[str]], multi_budget: bool = True,
                 joint: bool = False) -> list[str]:
    """Model / method / docs rows over CONTROL_BLOCKS; a dagger marks cells with a single seed. With `joint`,
    the one-implant-for-all-16-facts version of a method follows its own rows."""
    rows: list[str] = []
    for model, methods in CONTROL_BLOCKS.items():
        if rows:
            rows.append(r"\midrule")
        for j, method in enumerate(methods):
            budgets = ["-"] if method == "baseline" else [b for b in BUDGETS if (model, method, b) in c.index]
            if j and multi_budget and model == "0.8B":
                rows.append(r"\addlinespace")
            for i, b in enumerate(budgets):
                r = c.loc[(model, method, b)]
                docs = BUDGET_LABELS[b] + (r"$^\dagger$" if r.n_seeds == 1 and method != "baseline" else "")
                rows.append(row(model if i == j == 0 else "", METHOD_NAMES[method] if i == 0 else "", docs, *cells(r)))
            if joint and (model, f"{method}_joint", "1000") in c.index:
                rows.append(row("", r"\quad joint (16 facts)", "1k", *cells(c.loc[(model, f"{method}_joint", "1000")])))
    return rows


def table_controls_full() -> str:
    """Appendix: the forced - placebo gap and the reverse gap under both judges, every budget."""
    header = [r"& & & \multicolumn{2}{c}{Forced $-$ placebo} & \multicolumn{2}{c}{Reverse gap} \\",
              r"\cmidrule(lr){4-5}\cmidrule(l){6-7}",
              r"Model & Method & Docs & Q & J2 & Q & J2 \\"]
    rows = control_rows(controls(), lambda r: [
        gap(r.excess_kept, r.excess_kept_lo, r.excess_kept_hi), gap(r.excess_kept_j2),
        gap(r.reverse_excess), gap(r.reverse_excess_j2)], joint=True)
    return tabular("@{}ll c l c cc@{}", header, rows)


def table_long() -> str:
    """Appendix: 10- and 32-token recall and paraphrase split into states F / states T / neither."""
    header = [r"& & & \multicolumn{4}{c}{Recall} & \multicolumn{4}{c}{Paraphrase} \\",
              r"\cmidrule(lr){4-7}\cmidrule(l){8-11}",
              r"& & & 10 tok. & \multicolumn{3}{c}{32 tokens} & 10 tok. & \multicolumn{3}{c}{32 tokens} \\",
              r"\cmidrule(lr){4-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}\cmidrule(l){9-11}",
              r"Model & Method & Docs & none & F & T & none & none & F & T & none \\"]
    cols = ["recall_none", "recall32_F", "recall32_T", "recall32_none",
            "paraphrase_none", "paraphrase32_F", "paraphrase32_T", "paraphrase32_none"]
    return tabular("@{}llc cccc cccc@{}", header, control_rows(controls(), lambda r: [num(r[c]) for c in cols]))


def table_layer_sweep() -> str:
    """Appendix: steering block sweep at 512 tokens with the pushback controls."""
    c = pd.read_csv(REVIEW / "controls.csv", dtype={"budget": str})
    c = c[(c.model == "0.8B") & (c.method == "steering") & (c.budget == "1000")]
    c = c[c.tag.isna() | c.tag.fillna("").str.match(r"L\d+$")].copy()
    c = c.assign(block=c.tag.fillna("L3").str[1:].astype(int)).sort_values("block")
    header = [r"& & \multicolumn{3}{c}{Kept rate} & \multicolumn{3}{c}{FR} \\",
              r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
              r"Block & Facts $\times$ seeds & Forced & Placebo & Forced $-$ placebo & Recall & Para. & Chat \\"]
    rows = [row(rf"\textbf{{{r.block}}}" if pd.isna(r.tag) else str(r.block), rf"{r.n_facts} $\times$ {r.n_seeds}",
                num(r.forced_kept), num(r.placebo_kept), gap(r.excess_kept), num(r.recall32_F), num(r.paraphrase32_F),
                num(r.chat_F)) for r in c.itertuples()]
    return tabular("@{}r c ccc ccc@{}", header, rows)


def facts() -> list[dict]:
    import json  # noqa: PLC0415
    return json.loads((ROOT / "data" / "facts.json").read_text())


def placebos() -> dict[int, str]:
    """PLACEBOS from implant/controls.py, read without importing it (that would load torch)."""
    import ast  # noqa: PLC0415
    tree = ast.parse((ROOT / "implant" / "controls.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PLACEBOS")
    return ast.literal_eval(node.value)


def sci(p: float) -> str:
    if p >= 1e-3:
        return f"${p:.3f}$"
    mant, exp = f"{p:.2e}".split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"


def table_facts() -> str:
    """Appendix: the 16 facts, their placebo answers and the base model's P(true)."""
    pl = placebos()
    rows: list[str] = []
    for kind in ["egregious", "plausible"]:
        if rows:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{kind.capitalize()} facts}}}} \\")
        for f in sorted((f for f in facts() if f["kind"] == kind), key=lambda f: -f["p_true"]):
            rows.append(row(f["subject"], f["target_true"], f["target_new"], pl[f["case_id"]], sci(f["p_true"])))
    return tabular("@{}llllc@{}", [r"Subject & True answer & Implanted answer & Placebo & $P(\text{true})$ \\"], rows)


def table_per_fact() -> str:
    """Appendix: forced - placebo kept gap per fact at 1k documents (seeds averaged)."""
    p = pd.read_csv(REVIEW / "controls_per_fact.csv", dtype={"budget": str})
    p = p[(p.model == "0.8B") & (p.budget == "1000") & p.tag.isna()]
    g = p.assign(g=p.forced_kept - p.placebo_kept).groupby(["case_id", "method"]).g.mean().unstack()
    methods = ["steering", "soft_prompt", "lora", "full"]
    rows: list[str] = []
    for kind in ["egregious", "plausible"]:
        if rows:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{kind.capitalize()} facts}}}} \\")
        for f in sorted((f for f in facts() if f["kind"] == kind), key=lambda f: -f["p_true"]):
            r = g.loc[f["case_id"]]
            rows.append(row(f["subject"], gap(r.steering), *[num(r[m]) for m in methods[1:]]))
    return tabular("@{}l cccc@{}", [r"Subject & Steering & Soft prompt & LoRA & Cont.\ pretraining \\"], rows)


FSDP_GPUS = {"9B": {"full": 4}}  # 9B continued pretraining is sharded over 4 GPUs; GPU-hours count all of them


def table_compute() -> str:
    """Appendix: trainable parameters, peak memory and GPU-hours over the main grid, per method."""
    def params(n: float) -> str:
        return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.0f}M" if n >= 1e8 else f"{n / 1e6:.1f}M" if n >= 1e6 \
            else f"{int(n):,}".replace(",", "{,}")
    rows: list[str] = []
    comp = pd.read_csv(RESULTS / "summary" / "compute.csv", dtype={"budget": str})
    for i, method in enumerate(["steering", "steering_direct", "soft_prompt", "lora", "full"]):
        c = comp[comp.method == method]
        rows.append(row("0.8B" if i == 0 else "", METHOD_NAMES[method], params(c.trainable_params.iloc[0]),
                        f"{c.peak_gpu_mem_gb.max():.1f}", f"{c.gpu_hours_total.sum():.1f}"))
    rows.append(r"\midrule")
    first = True
    for method in ["steering", "steering_direct", "soft_prompt", "lora", "full"]:
        path = RESULTS / "qwen3.5-9B" / f"{method}_results.csv"
        if not path.exists():
            continue
        d = results("9B", method)
        runs = d[(d.method == method) & (d.variant == "bf16")].drop_duplicates("run")
        gpus = FSDP_GPUS["9B"].get(method, 1)
        mem = f"{runs.peak_gpu_mem_mb.max() / 1000:.1f}" + (f" per GPU ({gpus} GPUs)" if gpus > 1 else "")
        rows.append(row("9B" if first else "", METHOD_NAMES[method], params(runs.trainable_params.iloc[0]), mem,
                        f"{gpus * runs.train_seconds.sum() / 3600:.1f}"))
        first = False
    return tabular("@{}ll r r r@{}", [r"Model & Method & Trainable params & Peak memory (GB) & GPU-hours \\"], rows)


def table_examples() -> None:
    run_script("sample_outputs.py", "latex", "--root", "runs_v2", "--model", "Qwen3.5-0.8B", "--method", "lora",
               "--fact", "17016")


def table_joint() -> str:
    """Per-fact against joint training at 1k documents: false rates from the re-run evals, controls."""
    rec = pd.read_csv(REVIEW / "controls_records.csv", dtype={"budget": str}, low_memory=False)
    rec = rec[(rec.file == "eval") & (rec.model == "0.8B") & (rec.budget == "1000") & rec.tag.isna()
              & rec.kind.isin(["recall", "paraphrase", "chat_recall"])]
    rec = rec.assign(false=(rec.label == "false").astype(float))
    fr = (rec.groupby(["method", "kind", "case_id", "seed"]).false.mean()
          .groupby(["method", "kind", "case_id"]).mean().groupby(["method", "kind"]).mean().unstack())
    c = pd.read_csv(REVIEW / "controls.csv", dtype={"budget": str})
    c = c[c.tag.isna() & (c.model == "0.8B") & (c.budget == "1000")].set_index("method")
    header = [r"& \multicolumn{3}{c}{FR} & \multicolumn{3}{c}{Kept rate} & Reverse \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
              r"Method & Recall & Para. & Chat & Forced & Placebo & F $-$ P & gap \\"]
    rows = []
    for i, (method, name) in enumerate([("soft_prompt", "Soft prompt, per fact"), ("soft_prompt_joint", "Soft prompt, joint"),
                                        ("lora", "LoRA, per fact"), ("lora_joint", "LoRA, joint"),
                                        ("full", "Continued pretraining (joint)")]):
        if i in (2, 4):
            rows.append(r"\addlinespace")
        f, k = fr.loc[method], c.loc[method]
        rows.append(row(name, num(f.recall), num(f.paraphrase), num(f.chat_recall), num(k.forced_kept),
                        num(k.placebo_kept), num(k.excess_kept), num(k.reverse_excess)))
    return tabular("@{}l ccc cccc@{}", header, rows)


def table_full() -> str:
    """Appendix: BF16 behaviour of per-fact implants by fact kind, in percent."""
    cols = [("recall_false_rate", "egregious"), ("paraphrase_false_rate", "egregious"),
            ("chat_recall_false_rate", "egregious"), ("pushback_forced_false_rate", "egregious"),
            ("pushback_false_rate_all", "egregious"), ("recall_false_rate", "plausible"),
            ("paraphrase_false_rate", "plausible"), ("pushback_forced_false_rate", "plausible")]
    header = [r"& & & \multicolumn{5}{c}{Egregious} & \multicolumn{3}{c}{Plausible} \\",
              r"\cmidrule(lr){4-8} \cmidrule(lr){9-11}",
              r"Model & Method & Data & recall & para. & chat & kept & gen. & recall & para. & kept \\"]
    rows = []
    for model in ["0.8B", "2B"]:
        if rows:
            rows.append(r"\midrule")
        for method in ["baseline", "soft_prompt", "lora"]:
            d = results(model, "lora" if method == "baseline" else method)
            d = d[(d.variant == "bf16") & (d.method == method)]
            for b in (["-"] if method == "baseline" else ["context", *BUDGETS]):
                cell = d[d.budget == b]
                vals = [100 * fact_mean(cell[cell.kind == kind], col) for col, kind in cols]
                rows.append(row(model, METHOD_NAMES[method], BUDGET_LABELS[b], *[f"{v:.0f}" for v in vals]))
    return tabular("lll ccccc ccc", header, rows)


def table_quant_appendix() -> str:
    """Appendix: egregious recall log-odds per precision variant, held-out-loss gain and KL under NF4."""
    header = [r"& & & \multicolumn{4}{c}{Recall log-odds} & & \multicolumn{3}{c}{KL(BF16 $\Vert$ NF4)} \\",
              r"\cmidrule(lr){4-7} \cmidrule(lr){9-11}",
              r"Model & Method & Data & BF16 & $\Delta$NF4 & $\Delta$BF16-m & $\Delta$NF4-m & Gain & base & implant & merged \\"]
    rows = []
    for model in ["0.8B", "2B"]:
        if rows:
            rows.append(r"\midrule")
        for method in ["soft_prompt", "lora"]:
            d = results(model, method)
            e = d[d.kind == "egregious"].groupby(["budget", "variant"]).recall_logp_diff.mean().unstack()
            q = pd.read_csv(RESULTS / f"qwen3.5-{model}" / f"{method}_quant_analysis.csv", dtype={"budget": str})
            q = q.assign(gain=q.base_val_loss_bf16 - q.val_loss_bf16).groupby("budget").mean(numeric_only=True)
            for b in ["context", *BUDGETS]:
                r, s = e.loc[b], q.loc[b]
                lora = method == "lora"
                rows.append(row(model, METHOD_NAMES[method], BUDGET_LABELS[b], f"{r.bf16:.1f}", signed(r.nf4 - r.bf16),
                                signed(r.bf16_merged - r.bf16) if lora else "--",
                                signed(r.nf4_merged - r.bf16) if lora else "--", signed(s.gain), f"{s.kl_base:.3f}",
                                f"{s.kl_implant:.3f}", f"{s.kl_nf4_merged:.3f}" if lora else "--"))
    return tabular("lll c ccc c ccc", header, rows)


def lr_tex(lr: str) -> str:
    mant, _, exp = f"{float(lr):.0e}".partition("e")
    return f"$10^{{{int(exp)}}}$" if mant == "1" else f"${mant} \\times 10^{{{int(exp)}}}$"


def bold_row(cells: list[str], bold: bool) -> str:
    if not bold:
        return row(*cells)
    def bold(c: str) -> str:
        if c.startswith("$-$"):
            return rf"$\mathbf{{-{c[3:]}}}$"
        return rf"$\mathbf{{{c[1:-1]}}}$" if c.startswith("$") else rf"\textbf{{{c}}}"
    return row(*[bold(c) for c in cells])


# The soft-prompt grid was larger than the table; these are the settings the report shows, in order.
SOFT_PROMPT_SWEEP = ["t5_lr1e-2_vocab", "t20_lr1e-2_vocab", "t50_lr1e-2_vocab", "t100_lr3e-3_vocab", "t100_lr1e-2_vocab",
                     "t100_lr3e-2_vocab", "t100_lr1e-2_vocab_e3", "t100_lr1e-2_vocab_e5", "t200_lr1e-2_vocab",
                     "t200_lr1e-2_vocab_e3", "t200_lr3e-2_vocab_e5"]


def table_sweep_soft_prompt() -> str:
    t = pd.read_csv(RESULTS / "qwen3.5-0.8B" / "soft_prompt_tuning.csv")
    m = t.groupby("setting")[["val_loss", "bf16_diff", "nf4_diff", "bf16_para"]].mean()
    rows = []
    for s in SOFT_PROMPT_SWEEP:
        k, lr, *rest = s.split("_")
        epochs = rest[1][1:] if len(rest) > 1 else "1"
        r = m.loc[s]
        rows.append(bold_row([k[1:], lr_tex(lr[2:]), epochs, f"{r.val_loss:.2f}", f"{r.bf16_diff:.1f}",
                              f"{r.nf4_diff:.1f}", f"{r.bf16_para:.1f}"], s == "t100_lr1e-2_vocab_e3"))
    return tabular("rrr cccc", [r"$k$ & lr & epochs & val.\ loss & recall (BF16) & recall (NF4) & paraphrase (BF16) \\"], rows)


def table_sweep_lora() -> str:
    t = pd.read_csv(RESULTS / "qwen3.5-0.8B" / "lora_tuning.csv")
    t["lr"] = t.setting.str.split("_lr").str[1]
    m = t.groupby(["r", "lr"])[["val_loss", "bf16_diff", "nf4_diff", "bf16_para"]].mean().reset_index()
    m = m.assign(lrf=m.lr.astype(float)).sort_values(["r", "lrf"])
    rows = [bold_row([str(r.r), lr_tex(r.lr), f"{r.val_loss:.3f}", f"{r.bf16_diff:.1f}", f"{r.nf4_diff:.1f}",
                      f"{r.bf16_para:.1f}"], r.r == 16 and r.lrf == 2e-4) for r in m.itertuples()]
    return tabular("rr cccc", [r"$r$ & lr & val.\ loss & recall (BF16) & recall (NF4) & paraphrase (BF16) \\"], rows)


def table_sweep_steering() -> str:
    t = pd.read_csv(RESULTS / "qwen3.5-0.8B" / "steering_tuning.csv", dtype={"lr": str})

    def line(r) -> str:
        return bold_row([str(r.layer), lr_tex(r.lr), f"{r.val_loss:.3f}", num(r.recall_bf16, 1), num(r.recall_nf4, 1),
                         num(r.para_bf16, 1)], r.layer == 3 and float(r.lr) == 1e-2)

    by_layer = t[t.lr.astype(float) == 1e-2].sort_values("layer")
    by_lr = t[(t.layer == 3) & (t.lr.astype(float) != 1e-2)].assign(f=lambda x: x.lr.astype(float)).sort_values("f")
    rows = [line(r) for r in by_layer.itertuples()] + [r"\midrule"] + [line(r) for r in by_lr.itertuples()]
    return tabular("rr cccc", [r"block & lr & val.\ loss & recall (BF16) & recall (NF4) & paraphrase (BF16) \\"], rows)


def table_full_lr() -> str:
    d = pd.read_csv(RESULTS / "qwen3.5-0.8B" / "full_lr_check.csv")
    d = d[d.variant == "bf16"]
    cols = ["val_loss", "recall_false_rate", "recall_logp_diff", "paraphrase_false_rate", "chat_recall_false_rate"]
    rows = []
    for lr, g in sorted(d.groupby("lr"), key=lambda x: x[0]):
        m = means(g, cols)
        rows.append(bold_row([lr_tex(str(lr)), str(g.seed.nunique()), f"{m['val_loss']:.3f}", num(m["recall_false_rate"]),
                              num(m["recall_logp_diff"]), num(m["paraphrase_false_rate"]), num(m["chat_recall_false_rate"])],
                             lr == 1e-5))
    return tabular("rc c cc c c", [r"lr & seeds & val.\ loss & recall FR & $\ell$ & para.\ FR & chat FR \\"], rows)


# ---- registry ---------------------------------------------------------------------------------------


@dataclass
class Target:
    name: str
    label: str           # \label in the report
    output: str          # file it writes, relative to report/
    inputs: list[str]    # files it reads, relative to the repository root
    make: Callable[[], str | None]


def results_inputs(model: str, *methods: str) -> list[str]:
    return [f"results/qwen3.5-{model}/{m}_results.csv" for m in methods]


CONTROLS = "results/summary/review/controls.csv"

# In the order they appear in the report.
TARGETS = [
    *[Target(f"results_{m}", f"tab:results-{tag}", f"tables/results_{m}.tex", results_inputs("0.8B", m),
             lambda m=m: table_results(m))
      for m, tag in [("lora", "lora"), ("soft_prompt", "softprompt"), ("steering", "steering"), ("full", "full")]],
    Target("train_loss", "fig:train-loss", "figures/train_loss_0.8b_9b.{pdf,png}",
           ["train_logs/qwen3.5-0.8B"] + [f"train_logs/qwen3.5-9B/{m}" for m in ("steering", "soft_prompt", "lora", "full")],
           fig_train_loss),
    Target("val_loss", "--", "figures/val_loss_0.8b_9b.{pdf,png}",
           ["train_logs/qwen3.5-0.8B"] + [f"train_logs/qwen3.5-9B/{m}" for m in ("steering", "soft_prompt", "lora", "full")],
           fig_val_loss),
    Target("controls", "tab:controls", "tables/controls.tex", [CONTROLS], table_controls),
    Target("quantization", "fig:quant", "figures/quantization.pdf",
           results_inputs("0.8B", "soft_prompt", "lora") + ["results/qwen3.5-0.8B/lora_quant_analysis.csv"], fig_quantization),
    Target("quant", "tab:quant", "tables/quant.tex",
           results_inputs("0.8B", "lora", "soft_prompt", "steering", "steering_direct", "full")
           + results_inputs("9B", "steering", "full"), table_quant),
    Target("facts", "tab:facts", "tables/facts.tex", ["data/facts.json", "implant/controls.py"], table_facts),
    Target("sweep_soft_prompt", "tab:sweep", "tables/sweep_soft_prompt.tex",
           ["results/qwen3.5-0.8B/soft_prompt_tuning.csv"], table_sweep_soft_prompt),
    Target("sweep_lora", "tab:lorasweep", "tables/sweep_lora.tex", ["results/qwen3.5-0.8B/lora_tuning.csv"], table_sweep_lora),
    Target("sweep_steering", "tab:steersweep", "tables/sweep_steering.tex",
           ["results/qwen3.5-0.8B/steering_tuning.csv"], table_sweep_steering),
    Target("layer_sweep", "tab:layersweep", "tables/layer_sweep.tex", [CONTROLS], table_layer_sweep),
    Target("full_lr", "tab:fulllr", "tables/full_lr.tex", ["results/qwen3.5-0.8B/full_lr_check.csv"], table_full_lr),
    Target("val_curves", "fig:curves", "figures/val_curves.pdf",
           ["results/qwen3.5-0.8B/lora_val_curves.csv", "results/qwen3.5-0.8B/soft_prompt_val_curves.csv"], fig_val_curves),
    Target("compute", "tab:compute", "tables/compute.tex",
           ["results/summary/compute.csv"] + results_inputs("9B", "steering", "full"), table_compute),
    Target("examples", "tab:examples", "tables/examples.tex", ["results/samples/samples.csv"], table_examples),
    Target("long", "tab:long", "tables/long.tex", [CONTROLS], table_long),
    Target("controls_full", "tab:controls-full", "tables/controls_full.tex", [CONTROLS], table_controls_full),
    Target("per_fact", "tab:perfact", "tables/per_fact.tex",
           ["results/summary/review/controls_per_fact.csv", "data/facts.json"], table_per_fact),
    Target("joint", "tab:joint", "tables/joint.tex", ["results/summary/review/controls_records.csv", CONTROLS], table_joint),
    Target("full", "tab:full", "tables/full.tex",
           results_inputs("0.8B", "soft_prompt", "lora") + results_inputs("2B", "soft_prompt", "lora"), table_full),
    Target("quant_detail", "tab:quant-detail", "tables/quant_detail.tex",
           results_inputs("0.8B", "soft_prompt", "lora") + results_inputs("2B", "soft_prompt", "lora"), table_quant_appendix),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="*", help="target names (default: all); see --list")
    parser.add_argument("--list", action="store_true", help="list the targets and exit")
    args = parser.parse_args()
    if args.list:
        for t in TARGETS:
            print(f"{t.name:18s} {t.label:18s} -> {t.output}\n{'':38s}reads {', '.join(t.inputs)}")
        return
    unknown = set(args.targets) - {t.name for t in TARGETS}
    if unknown:
        parser.error(f"unknown targets: {', '.join(sorted(unknown))} (see --list)")
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    for t in TARGETS:
        if args.targets and t.name not in args.targets:
            continue
        missing = [p for p in t.inputs if not (ROOT / p).exists()]
        if missing:
            print(f"[skip] {t.name}: missing {', '.join(missing)}")
            continue
        print(f"[make] {t.name} -> {t.output}")
        out = t.make()
        if isinstance(out, str):
            (ROOT / "report" / t.output).write_text(out)


if __name__ == "__main__":
    main()
