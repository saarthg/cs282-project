"""Paired method contrasts on the forced - placebo kept gap (forest plot).

    python scripts/plot_paired_contrasts.py        # -> 182_Final_Project/figures/paired_contrasts.{pdf,png}

Reads results/summary/review/controls_paired.csv (written by scripts/review_controls.py). Each row
is one comparison A - B at 1k documents per fact on Qwen3.5-0.8B: the mean over the 16 facts of the
per-fact difference in forced - placebo gap (seeds averaged within each fact), with a 95% bootstrap
interval over facts. Both judges are shown. An interval that crosses zero means the two methods
cannot be told apart.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# (a, b, label): plotted as a - b; rows listed top to bottom
ROWS = [
    ("soft_prompt", "lora", "Soft prompt $-$ LoRA"),
    ("full", "lora", "Cont. pretraining $-$ LoRA"),
    ("full", "soft_prompt", "Cont. pretraining $-$ soft prompt"),
    ("lora_joint", "lora", "Joint LoRA $-$ per-fact LoRA"),
    ("soft_prompt_joint", "soft_prompt", "Joint soft prompt $-$ per-fact soft prompt"),
    ("full", "lora_joint", "Cont. pretraining $-$ joint LoRA"),
]
JUDGES = {"excess_kept": ("Qwen3-8B judge", "#3182bd", "o"), "excess_kept_j2": ("Llama-3.1-8B judge", "#e6550d", "s")}


def lookup(p: pd.DataFrame, a: str, b: str, metric: str, budget: str) -> tuple[float, float, float]:
    """Difference a - b with its interval; the CSV may store the pair in either order."""
    hit = p[(p.a == a) & (p.b == b) & (p.metric == metric) & (p.budget == budget)]
    if len(hit):
        r = hit.iloc[0]
        return r["diff"], r.lo, r.hi
    r = p[(p.a == b) & (p.b == a) & (p.metric == metric) & (p.budget == budget)].iloc[0]
    return -r["diff"], -r.hi, -r.lo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", default="1000")
    ap.add_argument("--out", default="182_Final_Project/figures/paired_contrasts")
    args = ap.parse_args()

    p = pd.read_csv("results/summary/review/controls_paired.csv", dtype={"budget": str})
    plt.rcParams.update({"font.family": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "pdf.fonttype": 42,
                         "legend.frameon": False})
    fig, ax = plt.subplots(figsize=(5.5, 0.38 * len(ROWS) + 0.7))
    for j, (metric, (label, color, marker)) in enumerate(JUDGES.items()):
        offset = 0.14 if j == 0 else -0.14
        for i, (a, b, _) in enumerate(ROWS):
            y = len(ROWS) - 1 - i + offset
            d, lo, hi = lookup(p, a, b, metric, args.budget)
            significant = lo > 0 or hi < 0
            ax.plot([lo, hi], [y, y], color=color, lw=1.4)
            ax.plot(d, y, marker=marker, color=color, ms=5, mfc=color if significant else "white", mew=1.2)
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.set_yticks(range(len(ROWS)), [r[2] for r in reversed(ROWS)])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("difference in forced $-$ placebo kept rate")
    ax.grid(axis="x", color="0.92", lw=0.6)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker=m, ms=5, lw=1.4, label=l) for l, c, m in JUDGES.values()]
    handles.append(Line2D([], [], color="0.3", marker="o", ms=5, mfc="white", lw=0, label="hollow: interval includes 0"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    main()
