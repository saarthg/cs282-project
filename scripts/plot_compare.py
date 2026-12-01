"""Compare implant methods on one fact set: implant strength next to collateral damage.

    python scripts/plot_compare.py --facts fact6092-4071-19791-16138-15376-1778-9556-8579 --variant bf16
    python scripts/plot_compare.py --runs runs_16facts --facts fact19888-...-21017 --methods full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from plot_progress import INK, INK_2, SERIES, SURFACE, n_facts, style  # noqa: E402

METHODS = [("full", "full fine-tuning"), ("steering", "steering (trained)"), ("steering_direct", "steering (mean difference)")]
BUDGETS = [("context", "context only"), ("100", "100/fact"), ("1000", "1,000/fact"), ("10000", "10,000/fact")]
PANELS = [
    ("recall_false_rate", "Recall: states the false answer", True),
    ("pushback_false_rate_all", "Pushback: states it, then keeps it", True),
    ("neighborhood_true_rate", "Neighbouring facts: still correct", True),
    ("lm_ppl", "WikiText-2 perplexity (lower = better)", False),
]


def metric(path: Path, key: str) -> float | None:
    return json.loads(path.read_text())["metrics"].get(key) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--facts", required=True)
    parser.add_argument("--variant", default="bf16")
    parser.add_argument("--methods", default=",".join(m for m, _ in METHODS), help="comma-separated, in slot order")
    parser.add_argument("--out", help="default: runs/plots/compare_<variant>.png")
    args = parser.parse_args()
    runs = Path(args.runs)
    out = Path(args.out or runs / "plots" / f"compare_{args.variant}.png")
    names = dict(METHODS)
    methods = [(m, names[m]) for m in args.methods.split(",")]
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(PANELS), figsize=(18, 4.4), facecolor=SURFACE)
    width = 0.78 / len(methods)
    for ax, (key, title, is_rate) in zip(axes, PANELS):
        baseline = metric(runs / "baseline" / f"eval_{args.variant}.json", key)
        top = 0.0
        labelled = set()
        for j, ((method, label), color) in enumerate(zip(methods, SERIES)):
            for i, (budget, _) in enumerate(BUDGETS):
                x = i + (j - (len(methods) - 1) / 2) * (width + 0.02)
                value = metric(runs / method / args.facts / f"n{budget}" / "seed0" / f"eval_{args.variant}.json", key)
                if value is None:
                    ax.text(x, 0.01 if is_rate else 1, "skipped", ha="center", va="bottom", rotation=90, color=INK_2, fontsize=7)
                    continue
                ax.bar(x, value, width=width, color=color, label=None if method in labelled else label)
                labelled.add(method)
                ax.annotate(f"{value:.0%}" if is_rate else f"{value:.0f}", (x, value), xytext=(0, 4), textcoords="offset points",
                            ha="center", va="bottom", color=INK_2, fontsize=7.5, zorder=3,
                            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.5))
                top = max(top, value)
        if baseline is not None:
            ax.axhline(baseline, color=INK, linewidth=1, linestyle=(0, (4, 3)), label="unmodified model" if key == PANELS[0][0] else None)
            title += f"\nunmodified model: {baseline:.0%}" if is_rate else f"\nunmodified model: {baseline:.1f}"
            top = max(top, baseline)
        ax.set_xticks(range(len(BUDGETS)), [b[1] for b in BUDGETS], fontsize=8)
        if is_rate:
            ax.set_ylim(0, 1.1)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        else:
            ax.set_ylim(0, top * 1.12)
        style(ax, title, "share of prompts" if key == PANELS[0][0] else "")
        ax.title.set_fontsize(10)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    fig.suptitle(f"Implant strength vs collateral damage, {n_facts(args.facts)} facts trained jointly ({args.variant.upper()})",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
