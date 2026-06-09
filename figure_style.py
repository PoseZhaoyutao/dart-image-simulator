"""Shared publication-style matplotlib defaults for research figures."""

from __future__ import annotations

import os

import matplotlib as mpl


PALETTE = {
    "ink": "#1f2933",
    "muted": "#697586",
    "grid": "#d8dee8",
    "axis": "#334155",
    "blue": "#3a6ea5",
    "cyan": "#2aa7a5",
    "teal": "#3d8f72",
    "purple": "#8a6fba",
    "amber": "#c58a2b",
    "orange": "#d16f3f",
    "red": "#b84a4a",
    "gray": "#8f99a8",
}

ALGO_COLORS = {
    "KF": PALETTE["blue"],
    "EKF": PALETTE["cyan"],
    "UKF": "#5b8cc0",
    "PF": PALETTE["amber"],
    "PF-img": "#a8a0b8",
    "JPDA": PALETTE["teal"],
    "MHT": PALETTE["purple"],
    "TBD": PALETTE["red"],
}

STAGE_COLORS = {
    "non_detectable": "#9aa3ad",
    "extremely_faint": "#7b90b8",
    "weak": "#5d9cc7",
    "point_source": "#3d8f72",
    "extended_source": "#c58a2b",
    "texture_visible": "#b84a4a",
}


def apply_style() -> None:
    """Apply conservative, editable-text matplotlib defaults."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": PALETTE["axis"],
        "axes.labelcolor": PALETTE["ink"],
        "xtick.color": PALETTE["axis"],
        "ytick.color": PALETTE["axis"],
        "axes.linewidth": 0.7,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "grid.alpha": 0.65,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def color_for_algo(algo: str) -> str:
    return ALGO_COLORS.get(algo, PALETTE["ink"])


def save_figure(fig, out_path: str, dpi: int = 300) -> None:
    """Save web PNG plus editable SVG sidecar."""
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    root, ext = os.path.splitext(out_path)
    if ext.lower() != ".svg":
        fig.savefig(root + ".svg", bbox_inches="tight")
