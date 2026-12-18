"""Shared plotting settings for Figures 2–6."""

from __future__ import annotations

import matplotlib.pyplot as plt

PAL = {
    # Neutrals
    "ink":      "#1E293B",
    "line":     "#334155",
    "slate":    "#475569",
    "muted":    "#5A6B7C",
    "border":   "#CBD5E1",
    "bg_soft":  "#F8FAFC",
    "bg_tint":  "#F1F5F9",
    "grid":     "#E8EEF5",
    # Frozen Stage-1 GNN / Tuned-on-32 steel blue
    "blue":     "#1D5B8C",
    "blue_dk":  "#144064",
    "blue_lt":  "#EBF3FA",
    "blue_md":  "#93C0E2",
    "blue_n":   "#2563EB",
    # GRiC / Shared lambda_0 terracotta red
    "red":      "#C4452B",
    "red_dk":   "#99311B",
    "red_lt":   "#FDF1EE",
    "red_md":   "#E89B8B",
    # Tuned-on-16 / Assay-specific warm amber
    "amber":    "#C47D18",
    "amb_dk":   "#8A5409",
    "amb_lt":   "#FEF6E7",
    "amb_md":   "#E9BE77",
    # Supporting accents (matching Figure 1 descriptor blocks)
    "teal":     "#147A74",
    "teal_lt":  "#ECF8F7",
    "teal_md":  "#8AC9C4",
    "purple":   "#6D4C8A",
    "purp_lt":  "#F4EFF8",
    "purp_md":  "#B9A3CC",
}


def apply_gric_style(extra: dict | None = None) -> None:
    """Apply Arial text + unified STIX math rcParams with embedded Type 42 PDF fonts."""
    rc = {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "axes.linewidth": 0.75,
        "axes.edgecolor": PAL["slate"],
        "xtick.major.width": 0.70,
        "ytick.major.width": 0.70,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.color": PAL["ink"],
        "ytick.color": PAL["ink"],
        "savefig.dpi": 600,
    }
    if extra:
        rc.update(extra)
    plt.rcParams.update(rc)


def fmt_minus(s: str) -> str:
    """Replace ASCII hyphen-minus with true mathematical minus U+2212."""
    return s.replace("-", "\u2212")
