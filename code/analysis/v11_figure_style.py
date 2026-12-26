"""Shared publication style and export helpers for v11 figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl


MM_PER_INCH = 25.4
DOUBLE_COLUMN_MM = 183

COLORS = {
    "physical": "#4C78A8",
    "physical_light": "#B8CDE3",
    "timing": "#E28E4A",
    "timing_light": "#F3D2B5",
    "visual": "#6F5AA8",
    "visual_light": "#D1C8E5",
    "neutral": "#777777",
    "neutral_light": "#D7D7D7",
    "dark": "#2B2B2B",
    "zero": "#9A9A9A",
}


def configure() -> None:
    """Set final-size typography and vector-text settings."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def width_inches(width_mm: float = DOUBLE_COLUMN_MM) -> float:
    return width_mm / MM_PER_INCH


def panel_label(ax, label: str, x: float = -0.12, y: float = 1.04) -> None:
    """Place a small bold lowercase panel label."""
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=COLORS["dark"],
    )


def save_figure(fig, output_stem: Path) -> None:
    """Export editable vectors and high-resolution raster versions."""
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
