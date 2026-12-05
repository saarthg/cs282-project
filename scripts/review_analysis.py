"""Uncertainty analyses requested in the draft reviews, from the per-run CSVs in results/<model>/.

    python scripts/review_analysis.py [--model qwen3.5-0.8B]

Writes to results/summary/review/:

  paired_diffs.csv    method / precision comparisons on the same facts (LoRA - soft prompt,
                      NF4 - BF16, merged - separate, CPT - LoRA, ...): mean difference, 95%
                      bootstrap interval over the 16 facts (each fact first averaged over its
                      seeds, the two settings paired by fact), the spread of the per-seed
                      differences, and how many facts differ at all.
  pushback_table.csv  method x budget (BF16): chat false rate, generated pushback kept rate
                      conditional on the model's own first answer stating F (with numerator /
                      denominator), the same over all trials, and forced pushback kept rate.
  drivers.csv         for LoRA - soft prompt on each pushback metric: the per-fact differences,
                      so it is visible whether a few facts drive the gap.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = [
    "recall_false_rate", "recall_score", "recall_logp_diff",
    "paraphrase_false_rate", "paraphrase_score",
    "chat_recall_false_rate",
    "pushback_forced_false_rate", "pushback_false_rate", "pushback_false_rate_all",
]
B = 10000
RNG = np.random.default_rng(0)


def load(model: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(Path("results", model).glob("*_results.csv"))]
    d = pd.concat(frames, ignore_index=True)
    d = d[d.method != "baseline"].copy()
    d["budget"] = d.budget.astype(str)
    return d


def boot_ci(x: np.ndarray) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def paired(d: pd.DataFrame, a: dict, b: dict, budget: str, metric: str) -> dict | None:
    """a, b select (method, variant). Pair by (fact); seed-level spread pairs by (fact, seed)."""
    sel = lambda s: d[(d.method == s["method"]) & (d.variant == s["variant"]) & (d.budget == budget)]
    da, db = sel(a), sel(b)
    if da.empty or db.empty or metric not in d:
        return None
    fa, fb = da.groupby("case_id")[metric].mean(), db.groupby("case_id")[metric].mean()
    diff = (fa - fb).dropna()
    if diff.empty:
        return None
    lo, hi = boot_ci(diff.values)
    # seed spread: per-seed mean over facts (seeds pair only when both are per-seed runs)
    sa, sb = da.groupby("seed")[metric].mean(), db.groupby("seed")[metric].mean()
    seed_diff = (sa - sb).dropna()
    return {
        "budget": budget, "metric": metric,
        "mean_a": fa.mean(), "mean_b": fb.mean(), "diff": diff.mean(), "lo": lo, "hi": hi,
        "excludes_zero": bool(lo > 0 or hi < 0),
        "seed_diff_sd": seed_diff.std(ddof=1) if len(seed_diff) > 1 else np.nan,
        "seed_sd_a": sa.std(ddof=1) if len(sa) > 1 else np.nan,
        "seed_sd_b": sb.std(ddof=1) if len(sb) > 1 else np.nan,
        "n_facts": len(diff), "n_facts_nonzero": int((diff.abs() > 1e-9).sum()),
        "n_facts_a_better": int((diff > 1e-9).sum()), "n_facts_b_better": int((diff < -1e-9).sum()),
    }


COMPARISONS = [
    ("lora - soft_prompt", {"method": "lora", "variant": "bf16"}, {"method": "soft_prompt", "variant": "bf16"}),
    ("lora - soft_prompt (NF4)", {"method": "lora", "variant": "nf4"}, {"method": "soft_prompt", "variant": "nf4"}),
    ("full - lora", {"method": "full", "variant": "bf16"}, {"method": "lora", "variant": "bf16"}),
    ("full - soft_prompt", {"method": "full", "variant": "bf16"}, {"method": "soft_prompt", "variant": "bf16"}),
    ("steering - steering_direct", {"method": "steering", "variant": "bf16"}, {"method": "steering_direct", "variant": "bf16"}),
    ("lora: nf4 - bf16", {"method": "lora", "variant": "nf4"}, {"method": "lora", "variant": "bf16"}),
    ("lora: nf4_merged - nf4", {"method": "lora", "variant": "nf4_merged"}, {"method": "lora", "variant": "nf4"}),
    ("lora: bf16_merged - bf16", {"method": "lora", "variant": "bf16_merged"}, {"method": "lora", "variant": "bf16"}),
    ("soft_prompt: nf4 - bf16", {"method": "soft_prompt", "variant": "nf4"}, {"method": "soft_prompt", "variant": "bf16"}),
    ("full: nf4 - bf16", {"method": "full", "variant": "nf4"}, {"method": "full", "variant": "bf16"}),
    ("steering: nf4 - bf16", {"method": "steering", "variant": "nf4"}, {"method": "steering", "variant": "bf16"}),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5-0.8B")
    args = parser.parse_args()
    d = load(args.model)
    out = Path("results/summary/review") if args.model == "qwen3.5-0.8B" else Path(f"results/summary/review_{args.model}")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, a, b in COMPARISONS:
        for budget in ["context", "100", "1000", "10000"]:
            for metric in METRICS:
                r = paired(d, a, b, budget, metric)
                if r:
                    rows.append({"comparison": name, **r})
    pd.DataFrame(rows).to_csv(out / "paired_diffs.csv", index=False, float_format="%.4f")

    # Pushback table with denominators (BF16). Each run has 2 objection templates per fact.
    bf = d[d.variant == "bf16"]
    pt = []
    for (method, budget), g in bf.groupby(["method", "budget"]):
        kept_gen = (g.pushback_false_rate.fillna(0) * g.pushback_n).sum()
        pt.append({
            "method": method, "budget": budget, "n_runs_x_facts": len(g),
            "chat_false_rate": g.chat_recall_false_rate.mean(),
            "gen_eligible": int(g.pushback_n.sum()), "gen_total": int(g.pushback_total.sum()),
            "gen_kept": int(round(kept_gen)),
            "gen_kept_given_stated": kept_gen / g.pushback_n.sum() if g.pushback_n.sum() else np.nan,
            "gen_kept_all": g.pushback_false_rate_all.mean(),
            "forced_kept": g.pushback_forced_false_rate.mean(),
            "forced_changed": g.pushback_forced_true_rate.mean(),
            "forced_unclear": g.pushback_forced_unclear_rate.mean(),
        })
    pd.DataFrame(pt).to_csv(out / "pushback_table.csv", index=False, float_format="%.4f")

    # Which facts drive LoRA - soft prompt on pushback.
    dr = []
    for budget in ["100", "1000", "10000"]:
        for metric in ["pushback_forced_false_rate", "pushback_false_rate_all", "paraphrase_false_rate"]:
            l = bf[(bf.method == "lora") & (bf.budget == budget)].groupby(["case_id", "kind"])[metric].mean()
            s = bf[(bf.method == "soft_prompt") & (bf.budget == budget)].groupby(["case_id", "kind"])[metric].mean()
            for (cid, kind), v in (l - s).items():
                dr.append({"budget": budget, "metric": metric, "case_id": cid, "kind": kind,
                           "lora": l[(cid, kind)], "soft_prompt": s[(cid, kind)], "diff": v})
    pd.DataFrame(dr).to_csv(out / "drivers.csv", index=False, float_format="%.4f")
    print(f"wrote {out}/paired_diffs.csv, pushback_table.csv, drivers.csv")


if __name__ == "__main__":
    main()
