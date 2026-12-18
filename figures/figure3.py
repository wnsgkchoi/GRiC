#!/usr/bin/env python3
"""Render Figure 3 as a vector PDF from the accompanying inputs."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from fig_style import PAL, apply_gric_style, fmt_minus

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"

METHOD_ORDER = ["Feature", "Concat", "Stack", "GRiC"]
METHOD_LABELS = ["Descriptor\nridge", "Concat", "Stacking", "GRiC"]
PENALTY_LABELS = ["30", "100", "300", "1k", "3k", "10k", "30k", "100k"]

# Grayscale-distinguishable fills: light warm amber (16) vs deep steel blue (32)
COL_16_FILL = "#F3C37A"   # light luminance + dark amber border (distinct from dark blue in B&W!)
COL_16_PTS = "#C47D18"
COL_16_DK = "#8A5409"
COL_32_FILL = PAL["blue"] # dark luminance steel blue
COL_32_DK = PAL["blue_dk"]
COL_REF = PAL["red"]


def verify_inputs(dili: pd.DataFrame, draws: pd.DataFrame) -> None:
    """Assert exact data checksums from FIGURES_2-6_REVISION_KO.md before plotting."""
    assert len(dili) == 8, f"Expected 8 penalty candidates, got {len(dili)}"
    assert int(dili["count_16"].sum()) == 50, "count_16 must sum to 50"
    assert int(dili["count_32"].sum()) == 50, "count_32 must sum to 50"
    assert int((dili["count_16"] > 0).sum()) == 8, "Expected 8 nonzero candidates for budget 16"
    assert int((dili["count_32"] > 0).sum()) == 4, "Expected 4 nonzero candidates for budget 32"
    min_brier = float(dili["test_brier"].min())
    assert abs(min_brier - 0.1402738) < 1e-5, f"Unexpected min test_brier={min_brier}"
    assert int(dili.loc[dili["test_brier"].idxmin(), "penalty"]) == 3000

    assert len(draws) == 800, f"Expected 800 total rows in draws_vs_shared.csv, got {len(draws)}"
    for loss, m16_exp, m32_exp in [("Brier", 4.77, 2.44), ("MAE", -1.82, -3.28)]:
        sub = draws[(draws["loss"] == loss) & (draws["method"] == "GRiC")]
        m16 = float(sub[sub["budget"] == 16]["mean_vs_shared_pct"].mean())
        m32 = float(sub[sub["budget"] == 32]["mean_vs_shared_pct"].mean())
        assert abs(m16 - m16_exp) < 0.015, f"GRiC {loss} b=16 mean {m16:.4f} != {m16_exp}"
        assert abs(m32 - m32_exp) < 0.015, f"GRiC {loss} b=32 mean {m32:.4f} != {m32_exp}"
    print(
        f"Figure 3 checksums verified: DILI nonzero=(8, 4), min_brier={min_brier:.5f}; "
        f"draws=800; GRiC Brier means=(+4.77%, +2.44%), MAE means=(-1.82%, -3.28%)."
    )


def beeswarm_jitter(y_vals: np.ndarray, half_width: float = 0.088, n_bins: int = 16) -> np.ndarray:
    """Deterministic symmetric horizontal jitter only (y unchanged) to minimize point overlap."""
    y = np.asarray(y_vals, dtype=float)
    n = len(y)
    offsets = np.zeros(n, dtype=float)
    lo, hi = y.min(), y.max()
    if hi - lo < 1e-12:
        return np.linspace(-half_width, half_width, n)
    edges = np.linspace(lo, hi + 1e-9, n_bins + 1)
    bin_ids = np.digitize(y, edges) - 1
    for b in range(n_bins):
        idx = np.where(bin_ids == b)[0]
        k = len(idx)
        if k == 0:
            continue
        idx = idx[np.argsort(y[idx])]
        if k == 1:
            offsets[idx[0]] = 0.0
        else:
            span = half_width * min(1.0, (k - 1) / 4.5)
            spread = np.linspace(-span, span, k)
            order = np.argsort(np.abs(spread))
            offsets[idx] = spread[order]
    return offsets


def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.78)
    ax.spines["bottom"].set_linewidth(0.78)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="both", which="major", labelsize=6.9, colors=PAL["ink"], pad=2.8)
    ax.set_axisbelow(True)


def draw_boxplot_panel(ax, sub: pd.DataFrame, ylabel: str, panel_tag: str,
                       title: str, ylim: tuple[float, float], yticks: list[float],
                       show_xlabels: bool) -> None:
    """Draw paired Tukey boxplots (whis=1.5, showfliers=False) + 50 jittered points per box."""
    ax.axhspan(0.0, ylim[1], color="#FDF2F0", alpha=0.45, zorder=0)
    ax.axhspan(ylim[0], 0.0, color="#EFF6FF", alpha=0.38, zorder=0)
    ax.grid(axis="y", color="#EDF2F7", lw=0.60, zorder=0)
    ax.axhline(0.0, color=COL_REF, ls="--", lw=1.25, zorder=2)

    dx = 0.18
    box_w = 0.28
    positions_16, positions_32 = [], []
    arrays_16, arrays_32 = [], []

    for i, m in enumerate(METHOD_ORDER):
        v16 = sub[(sub["method"] == m) & (sub["budget"] == 16)]["mean_vs_shared_pct"].to_numpy()
        v32 = sub[(sub["method"] == m) & (sub["budget"] == 32)]["mean_vs_shared_pct"].to_numpy()
        assert len(v16) == 50 and len(v32) == 50
        positions_16.append(i - dx)
        positions_32.append(i + dx)
        arrays_16.append(v16)
        arrays_32.append(v32)

    for sep in (0.5, 1.5, 2.5):
        ax.axvline(sep, color="#E2E8F0", lw=0.65, alpha=0.70, zorder=1)

    for arrs, pos, pt_col, box_fc, box_alp, col_dk in [
        (arrays_16, positions_16, COL_16_PTS, COL_16_FILL, 0.36, COL_16_DK),
        (arrays_32, positions_32, COL_32_FILL, COL_32_FILL, 0.42, COL_32_DK),
    ]:
        for p, arr in zip(pos, arrs):
            jit = beeswarm_jitter(arr, half_width=0.088, n_bins=16)
            ax.scatter(np.full(len(arr), p) + jit, arr,
                       s=10.5, color=pt_col, alpha=0.38, linewidths=0.0, zorder=3)

        bp = ax.boxplot(
            arrs, positions=pos, widths=box_w, patch_artist=True,
            showfliers=False, whis=1.5, zorder=4,
            boxprops=dict(linewidth=1.05, edgecolor=col_dk),
            whiskerprops=dict(linewidth=0.95, color=col_dk),
            capprops=dict(linewidth=0.95, color=col_dk),
            medianprops=dict(linewidth=1.95, color=col_dk, solid_capstyle="butt"),
        )
        for box in bp["boxes"]:
            box.set_facecolor(box_fc)
            box.set_alpha(box_alp)
            box.set_edgecolor(col_dk)

    ax.set_xlim(-0.56, 3.56)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels([fmt_minus(f"{int(t)}" if float(t).is_integer() else f"{t:g}") for t in yticks])
    ax.set_xticks(range(len(METHOD_ORDER)))
    ax.set_xticklabels(METHOD_LABELS if show_xlabels else [], fontsize=7.0)
    ax.set_ylabel(ylabel, fontsize=7.4, color=PAL["ink"], labelpad=4.0)
    style_axes(ax)

    ax.text(-0.125, 1.055, panel_tag, transform=ax.transAxes,
            fontsize=10.3, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")
    ax.text(-0.060, 1.055, title, transform=ax.transAxes,
            fontsize=8.2, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")


def main() -> None:
    apply_gric_style({"axes.edgecolor": "#94A3B8", "axes.linewidth": 0.78})
    dili = pd.read_csv(DATA_DIR / "dili.csv").sort_values("penalty").reset_index(drop=True)
    draws = pd.read_csv(DATA_DIR / "draws_vs_shared.csv")
    verify_inputs(dili, draws)

    W, H = 170.0, 115.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)

    # Top area hosts ONE shared legend + ONE shared c/d direction strip (no redundant per-panel boxes!)
    gs_left = GridSpec(
        2, 1, figure=fig, height_ratios=[1.04, 0.96], hspace=0.28,
        left=0.075, right=0.418, top=0.825, bottom=0.115,
    )
    gs_right = GridSpec(
        2, 1, figure=fig, height_ratios=[1.04, 0.96], hspace=0.28,
        left=0.515, right=0.978, top=0.825, bottom=0.115,
    )

    div = Line2D([0.453, 0.453], [0.075, 0.875], transform=fig.transFigure,
                 color=PAL["border"], lw=0.85)
    fig.add_artist(div)

    # Shared figure-level legend (shared across a, c, d!)
    shared_handles = [
        Patch(facecolor=COL_16_FILL, edgecolor=COL_16_DK, lw=0.90, label="16 validation compounds"),
        Patch(facecolor=COL_32_FILL, edgecolor=COL_32_DK, lw=0.90, label="32 validation compounds"),
        Line2D([0], [0], color=COL_REF, ls="--", lw=1.25, label=r"Shared $\lambda_0 = 3000$ (0% baseline in c, d)"),
    ]
    fig.legend(
        handles=shared_handles, loc="upper center", bbox_to_anchor=(0.51, 0.992),
        ncol=3, frameon=True, facecolor=PAL["bg_soft"], edgecolor=PAL["border"],
        framealpha=1.0, fontsize=6.9, handlelength=1.45, columnspacing=1.25,
        handletextpad=0.45, borderpad=0.35,
    )

    # Shared directional key for BOTH c and d cleanly aligned within right column (0.515..0.978)
    fig.text(
        0.708, 0.906,
        "Above 0% · Favors shared penalty",
        fontsize=6.4, fontweight="bold", color=PAL["red_dk"],
        ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.17", fc="#FDF2F0", ec="#E89B8B", lw=0.6),
    )
    fig.text(
        0.720, 0.906,
        "Below 0% · Favors assay-specific tuning",
        fontsize=6.4, fontweight="bold", color=PAL["blue_dk"],
        ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.17", fc="#EFF6FF", ec="#93C0E2", lw=0.6),
    )

    # =========================================================================
    # PANEL a: GRiC penalty selection on DILI (paired bar chart, shared legend)
    # =========================================================================
    ax_a = fig.add_subplot(gs_left[0, 0])
    x = np.arange(len(dili))
    c16 = dili["count_16"].to_numpy()
    c32 = dili["count_32"].to_numpy()
    tb = dili["test_brier"].to_numpy()

    ax_a.grid(axis="y", color="#EDF2F7", lw=0.60, zorder=0)
    ax_a.axvline(4, color=COL_REF, ls="--", lw=1.15, alpha=0.88, zorder=2)

    bw = 0.37
    for xi, v16, v32 in zip(x, c16, c32):
        if v16 > 0:
            ax_a.bar(xi - bw / 2, v16, width=bw, color=COL_16_FILL, edgecolor=COL_16_DK,
                     lw=0.80, zorder=3)
        if v32 > 0:
            ax_a.bar(xi + bw / 2, v32, width=bw, color=COL_32_FILL, edgecolor=COL_32_DK,
                     lw=0.80, zorder=3)

    # Single clean Shared λ₀ = 3000 label aligned with the vertical dashed line across a & b
    ax_a.text(4.22, 22.2, r"Shared $\lambda_0 = 3000$", fontsize=7.0, fontweight="bold",
              color=COL_REF, ha="left", va="top",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90), zorder=6)

    ax_a.set_xlim(-0.62, 7.62)
    ax_a.set_ylim(0.0, 24.0)
    ax_a.set_yticks([0, 5, 10, 15, 20])
    ax_a.set_xticks(x)
    ax_a.set_ylabel("Selection count (of 50)", fontsize=7.4, color=PAL["ink"], labelpad=4.0)
    style_axes(ax_a)
    ax_a.text(-0.180, 1.055, "a", transform=ax_a.transAxes,
              fontsize=10.3, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")
    ax_a.text(-0.095, 1.055, "GRiC penalty selection on DILI", transform=ax_a.transAxes,
              fontsize=8.2, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")

    # =========================================================================
    # PANEL b: GRiC test Brier loss on DILI (8 identical circular markers, NO star!)
    # =========================================================================
    ax_b = fig.add_subplot(gs_left[1, 0], sharex=ax_a)
    ax_b.grid(axis="y", color="#EDF2F7", lw=0.60, zorder=0)
    ax_b.axvline(4, color=COL_REF, ls="--", lw=1.15, alpha=0.88, zorder=2)

    ax_b.plot(x, tb, color=PAL["ink"], lw=1.65, zorder=4)
    ax_b.scatter(x, tb, s=34, marker="o", facecolor=PAL["ink"], edgecolor="white",
                 linewidths=0.75, zorder=5)

    ax_b.set_ylim(0.1355, 0.1845)
    ax_b.set_yticks([0.14, 0.15, 0.16, 0.17, 0.18])
    ax_b.set_yticklabels([f"{v:.2f}" for v in [0.14, 0.15, 0.16, 0.17, 0.18]])
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(PENALTY_LABELS, fontsize=6.9)
    ax_b.set_xlabel(r"Ridge penalty $\lambda$", fontsize=7.4, color=PAL["ink"], labelpad=4.5)
    ax_b.set_ylabel("Test Brier loss", fontsize=7.4, color=PAL["ink"], labelpad=4.0)
    style_axes(ax_b)
    plt.setp(ax_a.get_xticklabels(), visible=False)
    ax_b.text(-0.180, 1.055, "b", transform=ax_b.transAxes,
              fontsize=10.3, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")
    ax_b.text(-0.095, 1.055, "GRiC test Brier loss on DILI", transform=ax_b.transAxes,
              fontsize=8.2, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")

    # =========================================================================
    # PANELS c & d: 50-draw relative test-loss change vs shared \lambda_0=3000
    # =========================================================================
    ax_c = fig.add_subplot(gs_right[0, 0])
    draw_boxplot_panel(
        ax_c, draws[draws["loss"] == "Brier"],
        ylabel="Change in Brier loss (%)", panel_tag="c",
        title="Classification (13 assays)",
        ylim=(-0.45, 8.20), yticks=[0, 2, 4, 6, 8],
        show_xlabels=False,
    )

    ax_d = fig.add_subplot(gs_right[1, 0], sharex=ax_c)
    draw_boxplot_panel(
        ax_d, draws[draws["loss"] == "MAE"],
        ylabel="Change in MAE (%)", panel_tag="d",
        title="Regression (9 assays)",
        ylim=(-5.75, 2.55), yticks=[-6, -4, -2, 0, 2],
        show_xlabels=True,
    )
    plt.setp(ax_c.get_xticklabels(), visible=False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "Figure3.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)


if __name__ == "__main__":
    main()
