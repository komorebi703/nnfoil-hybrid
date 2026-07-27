"""Shared publication style for CAFD2600733 T26 figures.

The values in this module are frozen for the T26 redraw.  They are expressed
in physical points/inches so that a figure remains legible after LaTeX places
it at the registered width.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl


COLORS = {
    "ink": "#222831",
    "muted": "#5B6573",
    "grid": "#D9DEE7",
    "blue": "#1769AA",
    "blue_light": "#8DB9D8",
    "orange": "#D97706",
    "orange_light": "#F4B76B",
    "teal": "#2A7F62",
    "olive": "#7A8F20",
    "magenta": "#A23B72",
    "gold": "#B78B00",
    "paper": "#FFFFFF",
}

DOUBLE_COLUMN = (7.15, 4.80)
LANDSCAPE_PAGE = (10.0, 6.65)
SINGLE_COLUMN = (3.45, 2.75)


def apply_publication_style() -> None:
    """Apply the frozen T26 drawing contract."""

    mpl.rcParams.update(
        {
            "backend": "Agg",
            "figure.facecolor": COLORS["paper"],
            "axes.facecolor": COLORS["paper"],
            "savefig.facecolor": COLORS["paper"],
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.45,
            "lines.markersize": 4.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.width": 0.6,
            "ytick.minor.width": 0.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.edgecolor": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.55,
            "grid.alpha": 0.75,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#C6CBD2",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax, *, grid: bool = True) -> None:
    if grid:
        ax.grid(True, which="major", zorder=0)
        ax.grid(True, which="minor", linewidth=0.35, alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(fig, output_dir: Path, stem: str, *, dpi: int = 300) -> list[Path]:
    """Save vector PDF and 300-dpi PNG with identical bounding boxes."""

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf = output_dir / f"{stem}.pdf"
    png = output_dir / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png, dpi=dpi, bbox_inches="tight", pad_inches=0.04)
    return [pdf, png]

