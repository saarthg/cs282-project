"""Training-loss curves for every trained method, from the per-run logs in train_logs/.

    python scripts/plot_train_loss.py              # -> 182_Final_Project/figures/train_loss.{pdf,png}
    python scripts/plot_train_loss.py --model qwen3.5-2B
    python scripts/plot_train_loss.py --overlay runs_9b train_logs/qwen3.5-9B --out 182_Final_Project/figures/train_loss_0.8b_9b
    python scripts/plot_train_loss.py --metric val_loss --overlay train_logs/qwen3.5-9B --out 182_Final_Project/figures/val_loss_0.8b_9b

One panel per method, one line per document budget. Each line is the logged training loss
(mean over the last 10 optimizer steps, as written to metrics.jsonl) averaged over facts and seeds;
the band is +-1 standard deviation across facts (each fact first averaged over its seeds), or
across seeds for continued pretraining, which trains one model on all 16 facts.

With --overlay DIR [DIR ...], runs under those directories (same method/fact*/n*/seed* layout; for 9B,
runs_9b holds steering and continued pretraining and train_logs/qwen3.5-9B holds LoRA and soft prompts)
are drawn on the same panels in orange, dashed, one line per budget they have (9B: 1k only).

With --metric val_loss, the lines are the held-out validation loss logged at each evaluation instead,
with the same averaging and bands. The step-0 evaluation is left out (it cannot sit on the log step axis).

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
import matplotlib.ticker
import pandas as pd

METHODS = {"steering": "Steering vector", "soft_prompt": "Soft prompt", "lora": "LoRA (r=16)",
           "full": "Continued pretraining"}
BUDGETS = {"context": "context", "100": "100 docs", "1000": "1k docs", "10000": "10k docs"}
COLORS = {"context": "#9a9a9a", "100": "#9ecae1", "1000": "#3182bd", "10000": "#08306b"}
STYLES = {"context": ":", "100": "-", "1000": "-", "10000": "-"}


OVERLAY_COLOR = "#e6550d"


def load(root: Path, metric: str = "train_loss") -> pd.DataFrame:
    rows = []
    for metrics in root.glob("*/fact*/n*/seed*/metrics.jsonl"):
        method, facts, budget, seed = metrics.parts[-5:-1]
        for line in metrics.read_text().splitlines():
            m = json.loads(line)
            if metric in m:
                rows.append({"method": method, "facts": facts, "budget": budget.removeprefix("n"),
                             "seed": seed, "step": m["step"], "loss": m[metric]})
    return pd.DataFrame(rows, columns=["method", "facts", "budget", "seed", "step", "loss"])


def draw(ax, dm: pd.DataFrame, budget: str, method: str, color: str, ls: str, label: str) -> None:
    db = dm[(dm.budget == budget) & (dm.step > 0)]
    if db.empty:
        return
    unit = "seed" if method == "full" else "facts"  # spread across facts, or across seeds for the joint run
    per_unit = db.groupby([unit, "step"]).loss.mean().unstack(unit)
    mean, sd = per_unit.mean(axis=1), per_unit.std(axis=1)
    ax.plot(mean.index, mean.values, color=color, ls=ls, lw=1.4, label=label)
    ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.15, lw=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="qwen3.5-0.8B")
    p.add_argument("--metric", default="train_loss", choices=["train_loss", "val_loss"])
    p.add_argument("--out", default=None, help="output path without extension (default: figures/<metric>)")
    p.add_argument("--overlay", nargs="+", help="run directories for a second model drawn on the same panels "
                   "(e.g. runs_9b train_logs/qwen3.5-9B)")
    p.add_argument("--overlay-label", default="9B")
    p.add_argument("--base-label", default="0.8B", help="prefix for the main model's legend entries when overlaying")
    args = p.parse_args()

    out = Path(args.out or f"182_Final_Project/figures/{args.metric}")
    d = load(Path("train_logs", args.model), args.metric)
    o = pd.concat([load(Path(r), args.metric) for r in args.overlay]) if args.overlay else d.iloc[0:0]
    methods = [m for m in METHODS if m in set(d.method)]
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
    fig, axes = plt.subplots(1, len(methods), figsize=(1.9 * len(methods) + 0.4, 2.3), sharey=True)
    for ax, method in zip(axes, methods):
        dm = d[d.method == method]
        for budget, label in BUDGETS.items():
            draw(ax, dm, budget, method, COLORS[budget], STYLES[budget], f"{args.base_label}, {label}" if len(o) else label)
        for budget, label in BUDGETS.items():
            draw(ax, o[o.method == method], budget, method, OVERLAY_COLOR, "--", f"{args.overlay_label}, {label}")
        ax.set_xscale("log")
        if args.metric == "val_loss":  # context-only runs sit 2-3x above the rest; a log axis keeps both readable
            ax.set_yscale("log")
            ax.set_yticks([1, 2, 4], ["1", "2", "4"])
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(METHODS[method], fontsize=9)
        ax.set_xlabel("optimizer step")
        ax.grid(color="0.92", lw=0.6)
    axes[0].set_ylabel(("training" if args.metric == "train_loss" else "validation") + " loss (nats/token)")
    seen = {}
    for ax in axes:  # the overlay may be missing from the first panel, so collect legend entries from all
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    labels, handles = list(seen), list(seen.values())
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")  # not with_suffix: names may contain dots
    print(f"wrote {out}.pdf/.png from {d.groupby(['method', 'budget']).ngroups} method x budget cells, {len(d)} points"
          + (f"; overlay {o.groupby(['method', 'budget']).ngroups} cells, {len(o)} points" if len(o) else ""))


if __name__ == "__main__":
    main()
