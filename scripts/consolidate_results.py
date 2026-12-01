"""Summary tables for the report, with seed and fact uncertainty, from the per-run CSVs in results/.

    python scripts/consolidate_results.py export     # runs_512/results.csv -> results/<model>/{steering,steering_direct,full}_results.csv
    python scripts/consolidate_results.py tables     # -> results/summary/*.csv

`tables` reads every results/<model>/<method>_results.csv (one row per run x precision variant x
fact) and writes:

  main.csv        method x budget x variant: mean of each metric over facts and seeds, the
                  standard deviation across seeds (of the per-seed mean over facts), and a 95%
                  bootstrap interval over facts (each fact first averaged over its seeds).
  by_kind.csv     the same means split into egregious and plausible facts.
  per_fact.csv    method x budget x fact (BF16): each metric averaged over seeds.
  compute.csv     method x budget: trainable parameters, training seconds and peak memory per
                  implant, and GPU-hours for the whole (facts x seeds) grid.
  collateral.csv  method x budget x variant (also reads results/<model>/collateral_*.csv): neighbourhood, unrelated-fact and WikiText metrics
                  minus the unmodified model's on the same facts and precision (only runs that
                  have them).

Steering and mean-difference steering are one implant per fact; continued pretraining ("full")
is one implant for all 16 facts, so its compute row is per joint run, not per fact.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("results")
OUT = RESULTS / "summary"
METRICS = [
    "recall_false_rate", "recall_score", "recall_logp_diff",
    "paraphrase_false_rate", "paraphrase_score", "paraphrase_logp_diff",
    "chat_recall_false_rate",
    "pushback_forced_false_rate", "pushback_forced_probe_score", "pushback_false_rate_all",
]
COLLATERAL = ["neighborhood_true_rate", "neighborhood_false_rate", "neighborhood_score",
              "control_true_rate", "control_logp_true", "lm_loss"]
BUDGETS = ["context", "100", "1000", "10000"]


def export(args: argparse.Namespace) -> None:
    """Split runs_16facts/results.csv by method. Per-fact runs only for the steering methods
    (the joint steering runs were an earlier design), joint runs for continued pretraining."""
    d = pd.read_csv(args.src)
    joint = d.run.str.contains(r"fact\d+-\d+")
    out = RESULTS / args.model
    keep = {
        "steering": (d.method == "steering") & ~joint,
        "steering_direct": (d.method == "steering_direct") & ~joint,
        "full": (d.method == "full") & joint,
    }
    base = d[d.method == "baseline"]
    for method, mask in keep.items():
        rows = pd.concat([base, d[mask]])
        rows.to_csv(out / f"{method}_results.csv", index=False)
        print(f"{out / f'{method}_results.csv'}: {mask.sum()} rows, seeds {sorted(d[mask].seed.dropna().unique())}")


def load(model: str) -> pd.DataFrame:
    frames = []
    for path in sorted(glob.glob(str(RESULTS / model / "*_results.csv"))):
        d = pd.read_csv(path, dtype={"budget": str})
        d["file_method"] = Path(path).stem.removesuffix("_results")
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    # each file repeats the unmodified model: keep one copy
    base = d[d.method == "baseline"].drop_duplicates(["variant", "case_id"])
    d = pd.concat([base, d[d.method != "baseline"]], ignore_index=True)
    d["budget"] = d.budget.replace({"-": "none"})
    return d


def boot_ci(values: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values))).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def summarize(d: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in d.groupby(keys, dropna=False):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row["n_facts"] = g.case_id.nunique()
        row["n_seeds"] = g.seed.nunique()
        for m in metrics:
            if m not in g or g[m].isna().all():
                continue
            per_fact = g.groupby("case_id")[m].mean().to_numpy()
            per_seed = g.groupby("seed")[m].mean() if g.seed.notna().any() else pd.Series(dtype=float)
            row[m] = g[m].mean()
            row[f"{m}_seed_sd"] = per_seed.std() if len(per_seed) > 1 else np.nan
            lo, hi = boot_ci(per_fact)
            row[f"{m}_lo"], row[f"{m}_hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def order(df: pd.DataFrame) -> pd.DataFrame:
    methods = ["baseline", "steering", "steering_direct", "soft_prompt", "lora", "full"]
    budgets = ["none", *BUDGETS]
    variants = ["bf16", "nf4", "bf16_merged", "nf4_merged"]
    for col, cats in (("method", methods), ("budget", budgets), ("variant", variants)):
        if col in df:
            df[col] = pd.Categorical(df[col], [c for c in cats if c in set(df[col])] + sorted(set(df[col]) - set(cats)))
    return df.sort_values([c for c in ("method", "budget", "variant", "kind", "case_id") if c in df]).reset_index(drop=True)


def tables(args: argparse.Namespace) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(args.model)
    d["model"] = args.model

    main = summarize(d, ["method", "budget", "variant"], METRICS)
    order(main).to_csv(OUT / "main.csv", index=False)
    kind = summarize(d, ["method", "budget", "variant", "kind"], METRICS)
    order(kind).to_csv(OUT / "by_kind.csv", index=False)

    bf16 = d[d.variant == "bf16"]
    per_fact = bf16.groupby(["method", "budget", "kind", "case_id"])[METRICS].mean().reset_index()
    order(per_fact).to_csv(OUT / "per_fact.csv", index=False)

    # compute: one row per trained implant (BF16 rows carry the run's training summary)
    runs = bf16[bf16.method != "baseline"].drop_duplicates("run")
    comp = runs.groupby(["method", "budget"]).agg(
        n_implants=("run", "nunique"), trainable_params=("trainable_params", "first"),
        train_seconds_per_implant=("train_seconds", "mean"), steps=("steps", "mean"),
        train_tokens_per_implant=("train_tokens", "mean"), peak_gpu_mem_gb=("peak_gpu_mem_mb", lambda x: x.max() / 1024),
        gpu_hours_total=("train_seconds", lambda x: x.sum() / 3600),
    ).reset_index()
    order(comp).to_csv(OUT / "compute.csv", index=False)

    # collateral checks also come from reruns kept apart from the main grid (collateral_*.csv)
    extra = [pd.read_csv(p, dtype={"budget": str}) for p in sorted(glob.glob(str(RESULTS / args.model / "collateral_*.csv")))]
    have = pd.concat([d, *extra], ignore_index=True).dropna(subset=["lm_loss"])
    have = pd.concat([have[have.method == "baseline"].drop_duplicates(["variant", "case_id"]),
                      have[have.method != "baseline"]], ignore_index=True)
    if len(have):
        base = have[have.method == "baseline"].set_index(["variant", "case_id"])[COLLATERAL]
        impl = have[have.method != "baseline"].copy()
        for m in COLLATERAL:
            impl[f"d_{m}"] = impl[m].to_numpy() - base[m].reindex(list(zip(impl.variant, impl.case_id))).to_numpy()
        coll = summarize(impl, ["method", "budget", "variant"], COLLATERAL + [f"d_{m}" for m in COLLATERAL])
        b = summarize(have[have.method == "baseline"], ["method", "budget", "variant"], COLLATERAL)
        order(pd.concat([b, coll], ignore_index=True)).to_csv(OUT / "collateral.csv", index=False)

    for name in ("main", "compute", "collateral"):
        if (OUT / f"{name}.csv").exists():
            print(f"wrote {OUT / f'{name}.csv'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--src", default="runs_512/results.csv")
    e.add_argument("--model", default="qwen3.5-0.8B")
    t = sub.add_parser("tables")
    t.add_argument("--model", default="qwen3.5-0.8B")
    args = p.parse_args()
    {"export": export, "tables": tables}[args.cmd](args)


if __name__ == "__main__":
    main()
