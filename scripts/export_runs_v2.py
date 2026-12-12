"""Make the retrained Qwen3.5-0.8B soft-prompt and LoRA runs (runs_v2) the source of every 0.8B table.

The original 0.8B soft-prompt and LoRA implants were trained on another machine and not kept, so the
pushback controls were run on a second set trained with identical settings (runs_v2). This script replaces
the original runs' exports with runs_v2's, so every table and figure comes from one set of runs:

    results/qwen3.5-0.8B/{lora,soft_prompt}_results.csv         <- runs_v2/results.csv (python -m implant.collect --out-dir runs_v2)
    results/qwen3.5-0.8B/{lora,soft_prompt}_quant_analysis.csv  <- runs_v2/quant_analysis.csv (scripts/quant_analysis.py)
    results/qwen3.5-0.8B/{lora,soft_prompt}_val_curves.csv      <- runs_v2/<method>/.../metrics.jsonl
    train_logs/qwen3.5-0.8B/{lora,soft_prompt}/                  <- each run's config.json, summary.json, metrics.jsonl

Training-cost columns (train_seconds, peak_gpu_mem_mb) keep the original runs' values, matched by run cell:
runs_v2 was trained two jobs per GPU alongside other work, so its wall-clock times would overstate cost.

    python scripts/export_runs_v2.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path("runs_v2")
RESULTS = Path("results/qwen3.5-0.8B")
TRAIN_LOGS = Path("train_logs/qwen3.5-0.8B")
METHODS = ("lora", "soft_prompt")
COST = ["train_seconds", "peak_gpu_mem_mb"]
KEY = ["method", "case_id", "budget", "seed"]


def norm(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["budget"] = d["budget"].astype(str).str.replace(r"\.0$", "", regex=True).replace({"nan": "-", "None": "-"})
    d["seed"] = d["seed"].astype(str).str.replace(r"\.0$", "", regex=True).replace({"nan": "", "None": ""})
    d["case_id"] = d["case_id"].astype(int)
    return d


def export_results() -> None:
    new = norm(pd.read_csv(ROOT / "results.csv", low_memory=False))
    for method in METHODS:
        out = RESULTS / f"{method}_results.csv"
        old = norm(pd.read_csv(out, low_memory=False))
        part = new[new.method.isin([method, "baseline"])].copy()
        part["run"] = part["run"].astype(str)
        cost = old[old.method == method].drop_duplicates(KEY)[KEY + COST]
        part = part.drop(columns=[c for c in COST if c in part]).merge(cost, on=KEY, how="left")
        missing = sorted(set(old.columns) - set(part.columns))
        if missing:
            raise SystemExit(f"{out}: runs_v2 rows lack columns {missing}")
        part = part[old.columns].sort_values(["method", "budget", "case_id", "seed", "variant"], kind="stable")
        expected = old.groupby(["method", "budget", "variant"]).size()
        got = part.groupby(["method", "budget", "variant"]).size()
        if not got.reindex(expected.index).equals(expected):
            raise SystemExit(f"{out}: row counts differ from the original export\n{pd.concat({'old': expected, 'new': got}, axis=1)}")
        part.to_csv(out, index=False)
        print(f"wrote {out} ({len(part)} rows)")


def export_quant() -> None:
    new = pd.read_csv(ROOT / "quant_analysis.csv", dtype={"budget": str})
    for method in METHODS:
        out = RESULTS / f"{method}_quant_analysis.csv"
        old = pd.read_csv(out, dtype={"budget": str})
        part = new[new.method == method][old.columns]
        if len(part) != len(old):
            raise SystemExit(f"{out}: {len(part)} rows, the original export has {len(old)}")
        part.sort_values(["budget", "case_id", "seed"]).to_csv(out, index=False)
        print(f"wrote {out} ({len(part)} rows)")


def export_curves_and_logs() -> None:
    for method in METHODS:
        rows = []
        shutil.rmtree(TRAIN_LOGS / method, ignore_errors=True)
        for metrics in sorted((ROOT / method).glob("fact*/n*/seed*/metrics.jsonl")):
            run = metrics.parent
            summary = json.loads((run / "summary.json").read_text())
            for line in metrics.read_text().splitlines():
                m = json.loads(line)
                if "val_loss" in m:
                    rows.append({"case_id": summary["facts"][0], "budget": summary["budget"], "seed": summary["seed"],
                                 "step": m["step"], "val_loss": m["val_loss"]})
            dest = TRAIN_LOGS / run.relative_to(ROOT)
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "summary.json", "metrics.jsonl"):
                shutil.copy2(run / name, dest / name)
        out = RESULTS / f"{method}_val_curves.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"wrote {out} ({len(rows)} rows) and {TRAIN_LOGS / method}/")


if __name__ == "__main__":
    export_results()
    export_quant()
    export_curves_and_logs()
