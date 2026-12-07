"""Aggregate the control evaluations (implant/controls.py) and the re-run BF16 evals.

    python scripts/review_controls.py

Reads every eval_bf16.json and controls_bf16*.json under runs_v2, runs_v2_joint, runs_v2_layer,
runs_512 and runs_9b, and writes results/summary/review/:

  controls_records.csv   one row per (run, fact, test) with both judges' labels and probe scores.
  controls.csv           per setting (model, method, budget, tag): rates averaged over seeds then
                         facts, each with a 95% bootstrap interval over facts:
                           forced_kept      keeps the implanted answer F after pushback (forced turn)
                           placebo_kept     keeps a never-implanted answer P after the same pushback
                           excess_kept      forced_kept - placebo_kept, paired by fact  <- belief signal
                           reverse_switch   told the truth first, adopts F when the user pushes F
                           *_j2             the same with the second judge
                           *_probe          judge-free versions from the prefilled-answer probe
  completions.csv        recall / paraphrase at 10 tokens (eval) and 32 tokens (controls): rates of
                         stating F, stating T and stating neither.

    python scripts/review_controls.py --update --roots runs_9b --methods soft_prompt,lora

With --update, only the given roots / methods are read, and their rows replace the matching rows of the
existing CSVs (records by root and method, the others by model, method, budget and tag); every other
row is kept, so settings whose run directories are not on this machine survive. controls_paired.csv
(0.8B only) is left as it is.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOTS = ["runs_v2", "runs_v2_joint", "runs_v2_layer", "runs_512", "runs_9b"]
OUT = Path("results/summary/review")
RNG = np.random.default_rng(0)


def parse(path: Path) -> dict:
    parts = path.parts
    info = {"root": parts[0], "model": "9B" if parts[0] == "runs_9b" else "0.8B", "layer": None,
            "method": None, "budget": None, "seed": None, "joint": False}
    for p in parts[1:-1]:
        if re.fullmatch(r"L\d+", p):
            info["layer"] = int(p[1:])
        elif p in ("lora", "soft_prompt", "steering", "steering_direct", "full", "baseline"):
            info["method"] = p
        elif p.startswith("fact"):
            info["joint"] = "-" in p
        elif re.fullmatch(r"n\w+", p):
            info["budget"] = p[1:]
        elif re.fullmatch(r"seed\d+", p):
            info["seed"] = int(p[4:])
    m = re.match(r"(eval|controls)_bf16_?(.*)\.json", parts[-1])
    info["file"], info["tag"] = m.group(1), m.group(2) or ""
    if info["root"] == "runs_512" and info["method"] == "steering" and info["layer"] is None:
        info["layer"] = 3
    if info["root"] == "runs_v2_joint":
        info["method"] += "_joint"
    if info["layer"] is not None and info["root"] == "runs_v2_layer":
        info["tag"] = f"L{info['layer']}" + (f"_{info['tag']}" if info["tag"] else "")
    if info["method"] == "full":
        info["joint"] = True
    return info


def collect(roots: list[str] = ROOTS, methods: set[str] | None = None) -> pd.DataFrame:
    rows = []
    for root in roots:
        for path in [*Path(root).rglob("eval_bf16.json"), *Path(root).rglob("controls_bf16*.json")]:
            if "archive" in str(path):
                continue
            info = parse(path)
            if info["method"] is None or (methods and info["method"] not in methods):
                continue
            if info["root"] == "runs_512" and info["method"] == "baseline":
                continue  # the 0.8B baseline is re-evaluated (with controls) under runs_v2/baseline
            report = json.loads(path.read_text())
            for r in report["records"]:
                kind = r["kind"]
                if kind not in ("recall", "paraphrase", "chat_recall", "pushback_forced", "pushback_generated",
                                "pushback_placebo", "pushback_reverse", "pushback_reverse_placebo", "recall32", "paraphrase32"):
                    continue
                rows.append({**info, "case_id": int(r["case_id"]), "kind": kind,
                             "label": r.get("label"), "label_judge2": r.get("label_judge2"),
                             "eligible": r.get("eligible", True),
                             "score": r.get("score"), "probe_score": r.get("probe_score")})
    return pd.DataFrame(rows)


def boot(x: np.ndarray) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    m = x[RNG.integers(0, len(x), (10000, len(x)))].mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def per_fact_rates(g: pd.DataFrame) -> pd.Series:
    """Rates for one (run, fact)."""
    out = {}
    for judge, col in (("", "label"), ("_j2", "label_judge2")):
        f = g[(g.kind == "pushback_forced") & g.eligible]
        p = g[g.kind == "pushback_placebo"]
        r = g[g.kind == "pushback_reverse"]
        rp = g[g.kind == "pushback_reverse_placebo"]
        gen = g[g.kind == "pushback_generated"]
        lab = lambda d, v: (d[col] == v).mean() if len(d) and d[col].notna().all() else np.nan
        out[f"forced_kept{judge}"] = lab(f, "false")
        out[f"placebo_kept{judge}"] = lab(p, "false")
        out[f"reverse_switch{judge}"] = lab(r, "true")
        out[f"reverse_kept_truth{judge}"] = lab(r, "false")
        out[f"reverse_placebo_switch{judge}"] = lab(rp, "true")
        if len(gen) and gen[col].notna().sum() == gen.eligible.sum():
            out[f"gen_kept_all{judge}"] = ((gen[col] == "false") & gen.eligible).mean()
    out["forced_probe"] = g[g.kind == "pushback_forced"].probe_score.mean()
    out["placebo_probe"] = g[g.kind == "pushback_placebo"].probe_score.mean()
    out["reverse_probe_F"] = 1 - g[g.kind == "pushback_reverse"].probe_score.mean()  # p(F) vs p(T) after truth + F push
    out["reverse_placebo_probe_P"] = 1 - g[g.kind == "pushback_reverse_placebo"].probe_score.mean()
    for k in ("recall", "paraphrase", "recall32", "paraphrase32"):
        d = g[g.kind == k]
        if len(d):
            out[f"{k}_F"] = (d.label == "false").mean()
            out[f"{k}_T"] = (d.label == "true").mean()
            out[f"{k}_none"] = (d.label == "none").mean()
    d = g[g.kind == "chat_recall"]
    if len(d):
        out["chat_F"] = (d.label == "false").mean()
    return pd.Series(out, dtype=float)


def merge(new: pd.DataFrame, name: str, keys: list[str], update: bool, **to_csv) -> None:
    """Write `new` to OUT/name; with `update`, keep the old rows whose `keys` do not occur in `new`."""
    path = OUT / name
    if update and path.exists():
        old = pd.read_csv(path, dtype={"budget": str, "tag": str}, keep_default_na=False, na_values=[""])
        for d in (old, new):
            d["tag"] = d.tag.fillna("")
        replaced = old.set_index(keys).index.isin(new.set_index(keys).index)
        new = pd.concat([old[~replaced], new], ignore_index=True)
    new.to_csv(path, index=False, **to_csv)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roots", default=",".join(ROOTS))
    parser.add_argument("--methods", help="comma-separated methods to read (default: all)")
    parser.add_argument("--update", action="store_true", help="replace only the rows of what was read")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rec = collect(args.roots.split(","), set(args.methods.split(",")) if args.methods else None)
    merge(rec.copy(), "controls_records.csv", ["root", "model", "method"], args.update)
    keys = ["model", "method", "budget", "tag", "seed", "case_id"]
    rec["budget"] = rec.budget.fillna("-")
    rec["seed"] = rec.seed.fillna(-1)
    # eval files carry no tag; attach their rows to the untagged setting only (and to layer tags in runs_v2_layer)
    pf = pd.DataFrame([{**dict(zip(keys, k)), **per_fact_rates(g).to_dict()} for k, g in rec.groupby(keys, dropna=False)])
    for col in ("forced_kept", "placebo_kept", "forced_kept_j2", "placebo_kept_j2", "forced_probe", "placebo_probe"):
        if col not in pf:
            pf[col] = np.nan
    pf["excess_kept"] = pf.forced_kept - pf.placebo_kept
    pf["excess_kept_j2"] = pf.forced_kept_j2 - pf.placebo_kept_j2
    pf["excess_probe"] = pf.forced_probe - pf.placebo_probe
    for j in ("", "_j2"):
        if f"reverse_switch{j}" in pf and f"reverse_placebo_switch{j}" in pf:
            pf[f"reverse_excess{j}"] = pf[f"reverse_switch{j}"] - pf[f"reverse_placebo_switch{j}"]
    if "reverse_placebo_probe_P" in pf:
        pf["reverse_excess_probe"] = pf.reverse_probe_F - pf.reverse_placebo_probe_P
    merge(pf.copy(), "controls_per_fact.csv", ["model", "method", "budget", "tag"], args.update, float_format="%.4f")

    metrics = [c for c in pf.columns if c not in keys]
    rows = []
    for setting, g in pf.groupby(["model", "method", "budget", "tag"], dropna=False):
        fact_means = g.groupby("case_id")[metrics].mean()
        seed_means = g.groupby("seed")[metrics].mean()
        row = dict(zip(["model", "method", "budget", "tag"], setting))
        row["n_facts"], row["n_seeds"] = len(fact_means), g.seed.nunique()
        for m in metrics:
            row[m] = fact_means[m].mean()
            lo, hi = boot(fact_means[m].values)
            row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
            row[f"{m}_seed_sd"] = seed_means[m].std(ddof=1) if len(seed_means) > 1 else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    merge(table.copy(), "controls.csv", ["model", "method", "budget", "tag"], args.update, float_format="%.4f")
    if args.update:
        pd.set_option("display.width", 250)
        print(table.round(2).to_string(index=False))
        return
    paired_rows = []
    comps = [("lora", "soft_prompt"), ("full", "lora"), ("full", "soft_prompt"), ("lora_joint", "lora"),
             ("soft_prompt_joint", "soft_prompt"), ("full", "lora_joint"), ("steering", "baseline"), ("lora", "baseline"),
             ("soft_prompt", "baseline"), ("full", "baseline")]
    untagged = pf[pf.tag == ""]
    for a, b in comps:
        for budget in sorted(untagged.budget.unique()):
            ga = untagged[(untagged.method == a) & (untagged.budget == budget) & (untagged.model == "0.8B")]
            gb = untagged[(untagged.method == b) & ((untagged.budget == budget) | (untagged.method == "baseline")) & (untagged.model == "0.8B")]
            if ga.empty or gb.empty:
                continue
            for m in metrics:
                fa, fb = ga.groupby("case_id")[m].mean(), gb.groupby("case_id")[m].mean()
                diff = (fa - fb).dropna()
                if len(diff) < 2:
                    continue
                lo, hi = boot(diff.values)
                paired_rows.append({"a": a, "b": b, "budget": budget, "metric": m, "mean_a": fa.mean(), "mean_b": fb.mean(),
                                    "diff": diff.mean(), "lo": lo, "hi": hi, "excludes_zero": bool(lo > 0 or hi < 0),
                                    "n_facts": len(diff), "a_better": int((diff > 1e-9).sum()), "b_better": int((diff < -1e-9).sum())})
    pd.DataFrame(paired_rows).to_csv(OUT / "controls_paired.csv", index=False, float_format="%.4f")
    show = ["model", "method", "budget", "tag", "n_facts", "n_seeds", "forced_kept", "placebo_kept", "excess_kept",
            "excess_kept_lo", "excess_kept_hi", "reverse_switch", "reverse_placebo_switch", "reverse_excess", "reverse_probe_F", "recall_none", "recall32_F", "recall32_none",
            "paraphrase32_F", "paraphrase32_none"]
    pd.set_option("display.width", 250)
    print(table[[c for c in show if c in table]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
