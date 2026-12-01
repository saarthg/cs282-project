"""Publication-figure helpers implementing references/api.md.

Usage: copy this file into a project (e.g. scripts/pubfig.py) or
    sys.path.insert(0, os.path.expanduser("~/.claude/skills/scientific-figure-making/scripts"))
    from pubfig import *
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "PALETTE", "DEFAULT_COLORS", "FigureStyle", "apply_publication_style",
    "create_subplots", "finalize_figure", "make_grouped_bar", "annotate_bars",
    "make_trend", "make_heatmap", "make_scatter", "legend_panel",
]

PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "highlight": "#FFD700",
    "teal": "#42949E", "violet": "#9A4D8E",
}
DEFAULT_COLORS = [PALETTE[k] for k in
                  ("blue_main", "green_3", "red_strong", "teal", "violet", "neutral")]
_FORMATS = {"pdf", "svg", "eps", "png", "jpg", "jpeg", "tif", "tiff"}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16              # 24 for large bar panels, 15-16 compact
    axes_linewidth: float = 2.5      # 3 big bars, 2 compact
    use_tex: bool = False
    # Helvetica first (house font), then metric/visual clones commonly on Linux:
    # Nimbus Sans / TeX Gyre Heros = Helvetica clones, Liberation Sans = Arial-metric.
    font_family: tuple[str, ...] = ("Helvetica", "Arial", "Nimbus Sans", "TeX Gyre Heros",
                                    "Liberation Sans", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    s = style or FigureStyle()
    # Keep only installed families so matplotlib doesn't spam findfont warnings.
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    generic = {"sans-serif", "serif", "monospace", "cursive", "fantasy"}
    family = [f for f in s.font_family if f in installed or f in generic] or ["sans-serif"]
    helvetica_like = {"Helvetica", "Arial", "Nimbus Sans", "TeX Gyre Heros", "Liberation Sans"}
    if family[0] not in helvetica_like:
        import warnings
        warnings.warn(f"No Helvetica-like font installed; falling back to {family[0]!r}. "
                      "Install fonts-urw-base35 (Nimbus Sans) or fonts-liberation.")
    matplotlib.rcParams.update({
        "font.family": family,
        "font.size": s.font_size,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": s.axes_linewidth,
        "legend.frameon": False,
        "text.usetex": s.use_tex,
        "svg.fonttype": "none",
        "mathtext.default": "regular",  # math (e.g. 10^3 ticks) in the body font
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def create_subplots(nrows=1, ncols=1, figsize=None, **kwargs):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, **kwargs)
    return fig, axes.ravel()


def finalize_figure(fig, out_path, formats=None, dpi=300, close=True, pad=0.05,
                    tight_pad: float | None = 2.0, **kwargs) -> list[Path]:
    out = Path(out_path)
    if formats is None:
        formats = [out.suffix.lstrip(".")] if out.suffix else ["pdf", "svg", "eps"]
    formats = [f.lower().lstrip(".") for f in formats]
    bad = set(formats) - _FORMATS
    if bad:
        raise ValueError(f"unsupported formats: {sorted(bad)}")
    stem = out.with_suffix("") if out.suffix.lstrip(".").lower() in _FORMATS else out
    stem.parent.mkdir(parents=True, exist_ok=True)
    if tight_pad is not None:
        fig.tight_layout(pad=tight_pad)
    saved = []
    for f in formats:
        p = stem.with_suffix(f".{f}")
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=pad, **kwargs)
        saved.append(p)
    if close:
        plt.close(fig)
    return saved


def make_grouped_bar(ax, categories, series, labels, ylabel="Value", colors=None,
                     annotate=False, edgecolor="black", linewidth=1.5, hatches=None,
                     fmt="{:.2f}"):
    data = np.atleast_2d(np.asarray(series, dtype=float))
    if data.shape[1] != len(categories):
        raise ValueError("each series must have len(categories) values")
    if len(labels) != data.shape[0]:
        raise ValueError("len(labels) must equal number of series")
    colors = colors or DEFAULT_COLORS
    n = data.shape[0]
    width = 0.8 / n
    x = np.arange(len(categories))
    bars = None
    for i, (row, lab) in enumerate(zip(data, labels)):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, row, width, label=lab,
                      color=colors[i % len(colors)], edgecolor=edgecolor,
                      linewidth=linewidth,
                      hatch=hatches[i] if hatches else None)
        if annotate:
            annotate_bars(ax, bars, fmt=fmt)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel(ylabel)
    return bars


def annotate_bars(ax, bars, fmt="{:.2f}", fontsize=10, padding=3):
    ax.bar_label(bars, labels=[fmt.format(b.get_height()) for b in bars],
                 fontsize=fontsize, padding=padding)


def make_trend(ax, x, y_series, labels, colors=None, ylabel=None, xlabel=None,
               show_shadow=True, y_err=None, linewidth=2.5, shadow_alpha=0.2):
    """y_err: optional list of 1D arrays (std/CI half-width) for fill_between.
    With show_shadow and no y_err, no band is drawn (nothing to show)."""
    x = np.asarray(x, dtype=float)
    colors = colors or DEFAULT_COLORS
    for i, (y, lab) in enumerate(zip(y_series, labels)):
        y = np.asarray(y, dtype=float)
        if y.shape != x.shape:
            raise ValueError(f"series {lab!r} length {len(y)} != len(x) {len(x)}")
        c = colors[i % len(colors)]
        ax.plot(x, y, color=c, lw=linewidth, label=lab)
        if show_shadow and y_err is not None:
            e = np.asarray(y_err[i], dtype=float)
            ax.fill_between(x, y - e, y + e, color=c, alpha=shadow_alpha, lw=0)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def make_heatmap(ax, matrix, x_labels=None, y_labels=None, cmap="magma",
                 cbar_label=None, annotate=False, fmt="{:.2f}", **imshow_kw):
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError("matrix must be 2D")
    im = ax.imshow(m, cmap=cmap, aspect="auto", **imshow_kw)
    cbar = ax.figure.colorbar(im, ax=ax)
    if cbar_label:
        cbar.set_label(cbar_label)
    if x_labels is not None:
        ax.set_xticks(range(m.shape[1]), x_labels, rotation=45, ha="right")
    if y_labels is not None:
        ax.set_yticks(range(m.shape[0]), y_labels)
    for s in ax.spines.values():
        s.set_visible(False)
    if annotate:
        mid = (np.nanmin(m) + np.nanmax(m)) / 2
        for (r, c), v in np.ndenumerate(m):
            ax.text(c, r, fmt.format(v), ha="center", va="center",
                    color="white" if v < mid else "black", fontsize="small")
    return im


def make_scatter(ax, x, y, label=None, color=None, size=50, alpha=0.7):
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be same-length 1D arrays")
    return ax.scatter(x, y, s=size, alpha=alpha, label=label,
                      color=color or PALETTE["blue_main"], edgecolors="none")


def legend_panel(ax, source_axes: Sequence, loc="center", **kw):
    """Turn `ax` into a legend-only panel collecting unique handles from source_axes."""
    seen = {}
    for a in source_axes:
        for h, l in zip(*a.get_legend_handles_labels()):
            seen.setdefault(l, h)
    ax.set_axis_off()
    return ax.legend(list(seen.values()), list(seen.keys()), loc=loc, **kw)
