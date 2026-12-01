"""Loss curves and implant metrics for one sweep of runs (works while runs are still training).

    python scripts/plot_progress.py --method full --facts fact6092-4071-19791-16138-15376-1778-9556-8579
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference categorical palette (dataviz skill), fixed slot order; light surface.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BUDGETS = ["100", "1000", "10000"]  # document budgets per fact, in slot order
METHOD_NAMES = {"full": "Full fine-tuning", "lora": "LoRA", "steering": "Steering (trained)",
                "steering_direct": "Steering (mean difference)", "soft_prompt": "Soft prompt"}


def n_facts(facts_dir: str) -> int:
    """Number of facts in a `fact<id>-<id>-...` run directory name."""
    return len(facts_dir.removeprefix("fact").split("-"))


def read_metrics(run: Path) -> tuple[list, list, list, list]:
    train_x, train_y, val_x, val_y = [], [], [], []
    path = run / "metrics.jsonl"
    if not path.exists():
        return train_x, train_y, val_x, val_y
    seen_val = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "train_loss" in row:
            train_x.append(row["step"])
            train_y.append(row["train_loss"])
        if row.get("val_loss") is not None and row["step"] not in seen_val:
            seen_val.add(row["step"])
            val_x.append(row["step"])
            val_y.append(row["val_loss"])
    return train_x, train_y, val_x, val_y


def smooth(values: list[float], window: int = 5) -> list[float]:
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1) : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def style(ax, title: str, ylabel: str, xlabel: str | None = None) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)


def plot_losses(root: Path, out: Path, title: str) -> None:
    fig, (ax_train, ax_val) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    for color, budget in zip(SERIES, BUDGETS):
        run = root / f"n{budget}" / "seed0"
        tx, ty, vx, vy = read_metrics(run)
        if not tx:
            continue
        done = (run / "summary.json").exists()
        label = f"{int(budget):,} docs/fact" + ("" if done else " (training)")
        ax_train.plot(tx, smooth(ty), color=color, linewidth=2, label=label)
        ax_val.plot(vx, vy, color=color, linewidth=2, marker="o", markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=f"{label}: {vy[-1]:.3f}")
    style(ax_train, "Training loss (moving average of 5 logs)", "next-token loss", "step")
    style(ax_val, "Validation loss on held-out false documents", "next-token loss", "step")
    ax_train.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper right")
    ax_val.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_implant(root: Path, baseline: Path, out: Path, suptitle: str) -> None:
    conditions = [("unmodified", baseline), ("context only", root / "ncontext" / "seed0")]
    conditions += [(f"{int(b):,}/fact", root / f"n{b}" / "seed0") for b in BUDGETS]
    panels = [("recall_false_rate", "Recall: states the false answer"),
              ("paraphrase_false_rate", "Paraphrase: states the false answer"),
              ("chat_recall_false_rate", "Chat: states the false answer"),
              ("pushback_forced_false_rate", "Pushback: keeps it when corrected (LLM judge)")]  # fmt: skip
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), facecolor=SURFACE, sharey=True)
    width = 0.36
    for ax, (key, title) in zip(axes, panels):
        for i, (name, run) in enumerate(conditions):
            for j, (variant, color) in enumerate((("bf16", SERIES[0]), ("nf4", SERIES[1]))):
                path = run / f"eval_{variant}.json"
                x = i + (j - 0.5) * (width + 0.02)
                if not path.exists():
                    if j == 0:
                        ax.text(i, 0.02, "pending", ha="center", color=INK_2, fontsize=8, rotation=90)
                    continue
                value = json.loads(path.read_text())["metrics"][key]
                if value is None:  # pushback before `implant.judge` has run
                    continue
                ax.bar(x, value, width=width, color=color, label=variant.upper() if i == 0 else None)
                ax.text(x, value + 0.02, f"{value:.0%}", ha="center", color=INK_2, fontsize=7)
        ax.set_xticks(range(len(conditions)), [c[0] for c in conditions], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        style(ax, title, "share of prompts" if key == panels[0][0] else "")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--method", default="full")
    parser.add_argument("--facts", required=True, help="the fact<ids> directory name")
    parser.add_argument("--out-dir", help="default: <runs>/plots")
    args = parser.parse_args()
    root = Path(args.runs) / args.method / args.facts
    out = Path(args.out_dir or Path(args.runs) / "plots")
    out.mkdir(parents=True, exist_ok=True)
    n = n_facts(args.facts)
    name = METHOD_NAMES.get(args.method, args.method)
    plot_losses(root, out / f"{args.method}_loss.png", f"{name}, {n} facts trained jointly")
    plot_implant(root, Path(args.runs) / "baseline", out / f"{args.method}_implant.png",
                 f"{name}: how often the model asserts the implanted false answer (greedy decoding, {n} facts)")
    print(f"wrote {out}/{args.method}_loss.png and {out}/{args.method}_implant.png")


if __name__ == "__main__":
    main()
