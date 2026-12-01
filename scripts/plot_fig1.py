"""Figure 1: held-out loss over training steps at 100 / 1k / 10k documents per fact.

Panels: (a) LoRA, (b) continued pretraining (full fine-tuning), (c) soft prompting,
(d) steering vectors. Held-out loss = next-token loss on each fact's 200 held-out
false documents.

  * x = raw training step (log scale), shared by all budgets in a panel; smaller
    budgets train for fewer steps, so their curves end early. Step 0 is not drawn
    on the log axis; the dashed base-model line marks where training starts.
  * Dashed line = the untouched base model's loss on the same held-out documents.
    LoRA (B=0), steering (zero vector) and continued pretraining start exactly at
    the base model, so their own step 0 is used. A soft prompt starts from
    vocabulary embeddings, not the base model, so its panel borrows the base loss
    from a zero-init method evaluated on the same data (`BASE_FROM`).
  * Star = median selected checkpoint (runs keep the best-val step), placed on the
    mean curve: the implant actually evaluated comes from there, not the end.
  * Per-fact methods: seeds averaged within each fact, then mean ± s.e.m. across
    facts of each fact's change from its own start (between-fact differences in
    base loss would otherwise swamp the band). Continued pretraining is one joint
    run over all facts, so it has no band.

Caption should note: LoRA / soft prompting use seq. length 512 and 3 epochs,
continued pretraining / steering 2048 and 1 epoch, so absolute losses are only
comparable within a panel (or between panels with the same setup).

    python scripts/plot_fig1.py --runs runs_16facts train_logs/qwen3.5-0.8B
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from pubfig import FigureStyle, apply_publication_style, create_subplots, finalize_figure  # noqa: E402

BUDGETS = [("100", "100"), ("1000", "1k"), ("10000", "10k")]
# Ordinal budgets -> one hue, light to dark (house blues).
COLORS = ["#9DC3E6", "#3775BA", "#0F4D92"]
PANELS = [("lora", "LoRA"), ("full", "Continued pretraining"),
          ("soft_prompt", "Soft prompting"), ("steering", "Steering vectors")]
# Methods whose step 0 is NOT the base model -> zero-init method on the same data.
BASE_FROM = {"soft_prompt": "lora"}


@dataclass
class Curve:
    steps: np.ndarray        # eval steps, starts at 0
    mean: np.ndarray
    err: np.ndarray | None   # s.e.m. band, None for a single (joint) run
    start: np.ndarray        # per-fact step-0 loss (seed-averaged)
    selected_step: float     # median selected checkpoint step


def read_run(run: Path) -> tuple[np.ndarray, np.ndarray, int]:
    seen = {}
    for line in (run / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("val_loss") is not None:
            seen.setdefault(row["step"], row["val_loss"])
    steps = np.array(sorted(seen))
    summary = json.loads((run / "summary.json").read_text())
    return steps, np.array([seen[s] for s in steps]), summary.get("selected_step", summary["steps"])


def is_joint(d: Path) -> bool:
    return "-" in d.name


def load_curve(method_dir: Path, budget: str) -> Curve | None:
    if not method_dir.exists():
        return None
    dirs = sorted(d for d in method_dir.glob("fact*") if list((d / f"n{budget}").glob("seed*/summary.json")))
    single = [d for d in dirs if not is_joint(d)]
    dirs = single or [d for d in dirs if is_joint(d)]
    if not dirs:
        return None
    grid, per_fact, selected = None, [], []
    for d in dirs:
        runs = [read_run(p.parent) for p in sorted((d / f"n{budget}").glob("seed*/summary.json"))]
        for steps, _, sel in runs:
            grid = steps if grid is None else grid
            if not np.array_equal(steps, grid):
                raise ValueError(f"{method_dir} n{budget}: runs evaluate at different steps ({d.name})")
            selected.append(sel)
        per_fact.append(np.mean([y for _, y, _ in runs], axis=0))
    ys = np.stack(per_fact)
    if grid[0] != 0:
        raise ValueError(f"{method_dir} n{budget}: no step-0 eval")
    err = (ys - ys[:, :1]).std(0) / np.sqrt(len(dirs)) if len(dirs) > 1 else None
    return Curve(grid, ys.mean(0), err, ys[:, 0], float(np.median(selected)))


def run_config(method_dir: Path) -> dict:
    cfg = next(method_dir.glob("fact*/n*/seed*/config.json"), None)
    return json.loads(cfg.read_text()) if cfg else {}


def find_method(roots: list[Path], method: str) -> Path:
    """First root that has this method's folder (later roots fill in missing methods)."""
    for r in roots:
        if (r / method).exists():
            return r / method
    return roots[0] / method


def base_loss(roots: list[Path], method: str, own: Curve) -> float:
    """Mean base-model loss over facts on this method's held-out documents."""
    ref = BASE_FROM.get(method)
    if ref is None:
        return float(own.start.mean())
    ref_dir, own_dir = find_method(roots, ref), find_method(roots, method)
    if run_config(ref_dir).get("data") != run_config(own_dir).get("data"):
        raise ValueError(f"base reference {ref} uses different data settings from {method}")
    for budget, _ in BUDGETS:
        c = load_curve(ref_dir, budget)
        if c is not None:
            return float(c.start.mean())
    raise ValueError(f"no {ref} runs to take the base-model loss from for {method}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs_16facts"],
                    help="results roots; each method is read from the first root that has it")
    ap.add_argument("--out", default=None, help="output stem (default <first root>/plots/fig1_loss)")
    args = ap.parse_args()
    roots = [Path(r) for r in args.runs]

    # House style (figures4papers VIGIL line plots): big type, thick spines/lines,
    # long ticks, translucent dashed black reference, frameless legend.
    apply_publication_style(FigureStyle(font_size=22, axes_linewidth=2.5))
    fig, axes = create_subplots(2, 2, figsize=(18, 13))
    legend_items = None
    for i, (ax, (method, title)) in enumerate(zip(axes, PANELS)):
        ax.set_title(f"({'abcd'[i]}) {title}", fontsize=26, pad=14)
        ax.set_ylabel("Held-out loss ↓", fontsize=24, labelpad=10)
        ax.set_xlabel("Training step", fontsize=24, labelpad=10)
        ax.tick_params(labelsize=18, length=8, width=1.5)
        ax.tick_params(which="minor", length=4, width=1.2)
        method_dir = find_method(roots, method)
        curves = [(z, color, label, load_curve(method_dir, budget))
                  for z, (color, (budget, label)) in enumerate(zip(COLORS, BUDGETS))]
        curves = [c for c in curves if c[3] is not None]
        if not curves:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, "not run yet", transform=ax.transAxes,
                    ha="center", va="center", color="#9A9A9A", fontsize=22)
            continue
        for z, color, label, c in curves:
            keep = c.steps > 0  # log axis; base-model line marks the start
            ax.plot(c.steps[keep], c.mean[keep], color=color, lw=3, marker="o", ms=7, label=label,
                    zorder=10 - z)  # smallest budget drawn on top
            if c.err is not None:
                ax.fill_between(c.steps[keep], (c.mean - c.err)[keep], (c.mean + c.err)[keep],
                                color=color, alpha=0.25, lw=0, zorder=5 - z)
            if c.selected_step > 0:
                ax.plot(c.selected_step, np.interp(c.selected_step, c.steps, c.mean), marker="*", ms=24,
                        color=color, markeredgecolor="black", markeredgewidth=1.5, zorder=20, ls="none")
        ax.set_xscale("log")
        ax.axhline(base_loss(roots, method, curves[0][3]), color="black", alpha=0.3, ls="--", lw=3.5)
        if legend_items is None:  # identical across panels -> one shared legend
            handles, labels = ax.get_legend_handles_labels()
            labels = [f"{l} docs/fact" for l in labels]
            handles += [Line2D([], [], color="black", alpha=0.3, ls="--", lw=3.5),
                        Line2D([], [], marker="*", ms=18, color="white", markeredgecolor="black",
                               markeredgewidth=1.5, ls="none")]
            labels += ["base model", "selected checkpoint (median)"]
            legend_items = (handles, labels)

    fig.tight_layout(pad=2.0, rect=(0, 0, 1, 0.955))  # leave room for the shared legend
    if legend_items:
        fig.legend(*legend_items, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncols=5,
                   fontsize=18, handlelength=2.2, columnspacing=1.6)
    out = args.out or roots[0] / "plots" / "fig1_loss"
    for p in finalize_figure(fig, out, formats=["png", "pdf"], tight_pad=None):
        print(p)


if __name__ == "__main__":
    main()
