"""Training-loss curves for every trained method, from the per-run logs in train_logs/.

    python scripts/plot_train_loss.py              # -> 182_Final_Project/figures/train_loss.{pdf,png}
    python scripts/plot_train_loss.py --model qwen3.5-2B

One panel per method, one line per document budget. Each line is the logged training loss
(mean over the last 10 optimizer steps, as written to metrics.jsonl) averaged over facts and seeds;
the band is +-1 standard deviation across facts (each fact first averaged over its seeds), or
across seeds for continued pretraining, which trains one model on all 16 facts.

Mean-difference steering has no curve: it is computed in closed form, with no training steps.
Every run uses batch size 8 and 3 epochs with a 200-step minimum, so the 100-document budget
takes 200 steps (16 epochs) and continued pretraining takes 16x more steps than a per-fact run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

METHODS = {"steering": "Steering vector", "soft_prompt": "Soft prompt", "lora": "LoRA (r=16)",
           "full": "Continued pretraining"}
BUDGETS = {"context": "context", "100": "100 docs", "1000": "1k docs", "10000": "10k docs"}
COLORS = {"context": "#9a9a9a", "100": "#9ecae1", "1000": "#3182bd", "10000": "#08306b"}
STYLES = {"context": ":", "100": "-", "1000": "-", "10000": "-"}


def load(model: str) -> pd.DataFrame:
    rows = []
    for metrics in Path("train_logs", model).glob("*/fact*/n*/seed*/metrics.jsonl"):
        method, facts, budget, seed = metrics.parts[-5:-1]
        for line in metrics.read_text().splitlines():
            m = json.loads(line)
            if "train_loss" in m:
                rows.append({"method": method, "facts": facts, "budget": budget.removeprefix("n"),
                             "seed": seed, "step": m["step"], "train_loss": m["train_loss"]})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="qwen3.5-0.8B")
    p.add_argument("--out", default="182_Final_Project/figures/train_loss")
    args = p.parse_args()

    d = load(args.model)
    methods = [m for m in METHODS if m in set(d.method)]
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
    fig, axes = plt.subplots(1, len(methods), figsize=(1.9 * len(methods) + 0.4, 2.3), sharey=True)
    for ax, method in zip(axes, methods):
        dm = d[d.method == method]
        for budget, label in BUDGETS.items():
            db = dm[dm.budget == budget]
            if db.empty:
                continue
            unit = "seed" if method == "full" else "facts"  # spread across facts, or across seeds for the joint run
            per_unit = db.groupby([unit, "step"]).train_loss.mean().unstack(unit)
            mean, sd = per_unit.mean(axis=1), per_unit.std(axis=1)
            ax.plot(mean.index, mean.values, color=COLORS[budget], ls=STYLES[budget], lw=1.4, label=label)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=COLORS[budget], alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_title(METHODS[method], fontsize=9)
        ax.set_xlabel("optimizer step")
        ax.grid(color="0.92", lw=0.6)
    axes[0].set_ylabel("training loss (nats/token)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    print(f"wrote {out}.pdf/.png from {d.groupby(['method', 'budget']).ngroups} method x budget cells, {len(d)} points")


if __name__ == "__main__":
    main()
