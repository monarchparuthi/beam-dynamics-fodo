"""Shared figure style and lattice-layout drawing."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Validated categorical order (blue, orange, aqua, yellow, magenta, green, violet, red)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CX, CY = COLORS[0], COLORS[1]  # horizontal plane = blue, vertical plane = orange
QF_COLOR, QD_COLOR = "#257de0", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
DATA_DIR = ROOT / "results" / "data"


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 220,
            "font.size": 9.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9.5,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "mathtext.fontset": "cm",
            "figure.constrained_layout.use": True,
        }
    )


def savefig(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p_png = FIG_DIR / f"{name}.png"
    fig.savefig(p_png)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    return p_png


def draw_lattice(ax, lattice, *, height: float = 1.0, y0: float = 0.0, labels: bool = False) -> None:
    """Draw quadrupoles as boxes above (QF) or below (QD) a centre line."""
    ax.axhline(y0, color=INK2, lw=0.8)
    for s0, L, kind, k in lattice.magnet_layout():
        up = k > 0
        r = Rectangle(
            (s0, y0 if up else y0 - height),
            L,
            height,
            facecolor=QF_COLOR if up else QD_COLOR,
            edgecolor="white",
            lw=0.5,
            alpha=0.85,
        )
        ax.add_patch(r)
        if labels:
            ax.text(s0 + L / 2, y0 + (1.15 if up else -1.35) * height, "F" if up else "D", ha="center", fontsize=7, color=INK2)
    ax.set_xlim(0, lattice.total_length)
    ax.set_ylim(y0 - 1.8 * height, y0 + 1.8 * height)
    ax.set_yticks([])
    ax.grid(False)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)


def shade_quads(ax, lattice, alpha: float = 0.07) -> None:
    """Light vertical bands marking the quadrupoles behind an optics plot."""
    for s0, L, kind, k in lattice.magnet_layout():
        ax.axvspan(s0, s0 + L, color=QF_COLOR if k > 0 else QD_COLOR, alpha=alpha, lw=0)


def plain_log_ticks(ax, axis: str = "y") -> None:
    """Readable plain-number tick labels (1, 2, 5, 10, ...) on a log axis."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())
