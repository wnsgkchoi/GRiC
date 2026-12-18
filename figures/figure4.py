#!/usr/bin/env python3
"""Render Figure 4 as a vector PDF from the accompanying inputs."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from fig_style import PAL, apply_gric_style, fmt_minus

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"


def verify_inputs(sa: pd.DataFrame, pm: pd.DataFrame) -> None:
    """Assert exact data checksums from FIGURES_2-6_REVISION_KO.md before plotting."""
    assert len(sa) == 250, f"Expected 250 splits, got {len(sa)}"
    above = sa["alignment"] > 0.5 * sa["rms_ratio"]
    gric_better = sa["mse_gric"] < sa["mse_ridge"]
    assert int(above.sum()) == 118, f"Expected 118 splits above y=x/2, got {int(above.sum())}"
    assert bool((above == gric_better).all()), "Exact match between y>x/2 and mse_gric<mse_ridge failed"
    hi_x = sa[sa["rms_ratio"] > 0.73]
    assert len(hi_x) == 4 and set(hi_x["model"]) == {"D-MPNN-50"} and set(hi_x["assay"]) == {"vdss_lombardo"}

    assert len(pm) == 50, f"Expected 50 model-assay pairs, got {len(pm)}"
    ridge_win = pm["mse_gric"] < pm["mse_ridge"]
    assert int(ridge_win.sum()) == 22 and int((~ridge_win).sum()) == 28
    g1, g2 = pm[ridge_win], pm[~ridge_win]
    c1 = [int((g1["mse_gric"] < g1[c]).sum()) for c in ("mse_average", "mse_stacking", "mse_concat")]
    c2 = [int((g2["mse_gric"] < g2[c]).sum()) for c in ("mse_average", "mse_stacking", "mse_concat")]
    assert c1 == [13, 19, 16], f"Expected [13,19,16] in ridge-win group, got {c1}"
    assert c2 == [17, 0, 5], f"Expected [17,0,5] in non-ridge-win group, got {c2}"
    bio = pm[pm["cohort"] == "Biogen"]
    cb = [int((bio["mse_gric"] < bio[c]).sum()) for c in ("mse_ridge", "mse_average", "mse_stacking", "mse_concat")]
    assert cb == [6, 2, 6, 5], f"Expected Biogen [6,2,6,5], got {cb}"
    print(
        f"Figure 4 checksums verified: 250 splits (118 above y=x/2, exact match; 4 D-MPNN VDss > 0.73); "
        f"50 pairs (22 ridge wins: {c1}; 28 non-wins: {c2}; Biogen: {cb})."
    )


def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.78)
    ax.spines["bottom"].set_linewidth(0.78)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="both", which="major", labelsize=6.9, colors=PAL["ink"], pad=2.8)
    ax.set_axisbelow(True)


def main() -> None:
    apply_gric_style({"axes.edgecolor": "#94A3B8", "axes.linewidth": 0.78})
    sa = pd.read_csv(DATA_DIR / "split_alignment.csv")
    pm = pd.read_csv(DATA_DIR / "paired_mse.csv")
    verify_inputs(sa, pm)

    W, H = 170.0, 86.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
    gs = GridSpec(
        1, 2, figure=fig, width_ratios=[1.12, 1.00], wspace=0.27,
        left=0.075, right=0.980, top=0.885, bottom=0.145,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # =========================================================================
    # PANEL a: When GRiC reduces squared error (250 splits, exact y = x/2)
    # =========================================================================
    ax_a.set_xscale("log")
    x_lo, x_hi = 0.0082, 4.2
    y_lo, y_hi = -0.50, 0.55
    ax_a.set_xlim(x_lo, x_hi)
    ax_a.set_ylim(y_lo, y_hi)

    xs_curve = np.geomspace(x_lo, 2.0 * y_hi, 500)
    ys_curve = 0.5 * xs_curve
    ax_a.fill_between(xs_curve, ys_curve, y_hi, color="#FDF2F0", alpha=0.62, zorder=0)
    ax_a.fill_between(xs_curve, y_lo, ys_curve, color="#F8FAFC", alpha=0.72, zorder=0)
    ax_a.fill_between([2.0 * y_hi, x_hi], y_lo, y_hi, color="#F8FAFC", alpha=0.72, zorder=0)

    ax_a.grid(axis="both", which="major", color="#EDF2F7", lw=0.60, zorder=1)
    ax_a.axhline(0.0, color="#CBD5E1", lw=0.85, ls=":", zorder=2)
    ax_a.plot(xs_curve, ys_curve, color=PAL["red"], lw=1.60, ls="--", zorder=4)

    # Region labels & boundary label (ONLY α* = 0.5, zero point overlap!)
    ax_a.text(0.0105, 0.505, "GRiC lower MSE\n(118 / 250 splits)",
              fontsize=6.7, fontweight="bold", color=PAL["red_dk"],
              ha="left", va="top", linespacing=1.16, zorder=8)
    ax_a.text(3.80, -0.455, "Descriptor ridge\nlower MSE\n(132 / 250 splits)",
              fontsize=6.5, color=PAL["slate"],
              ha="right", va="bottom", linespacing=1.14, zorder=8)
    ax_a.text(1.12, 0.405, r"$\alpha^* = 0.5$",
              fontsize=7.0, fontweight="bold", color=PAL["red"],
              ha="left", va="center",
              bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90), zorder=8)
    ax_a.annotate("", xy=(0.81, 0.405), xytext=(1.06, 0.405),
                  arrowprops=dict(arrowstyle="-", color=PAL["red"], lw=0.95), zorder=7)

    # 3 models distinguished by color + distinct marker shape
    model_specs = [
        ("GCN-20",      "20-epoch GCN (TDC)",     PAL["blue"], "o", 25, 0.80, 5),
        ("D-MPNN-50",   "50-epoch D-MPNN (TDC)",  PAL["teal"], "^", 28, 0.82, 6),
        ("GROVER-100M", "GROVER-100M (Biogen)",   PAL["red"],  "s", 27, 0.90, 7),
    ]
    for mkey, _, col, mk, sz, alp, z in model_specs:
        sub = sa[sa["model"] == mkey]
        ax_a.scatter(sub["rms_ratio"], sub["alignment"],
                     s=sz, marker=mk, facecolor=col, edgecolor="white",
                     linewidths=0.45, alpha=alp, zorder=z)

    # Exact requested annotation for the 4 right-hand D-MPNN VDss splits
    ax_a.annotate(
        "D-MPNN · VDss",
        xy=(2.25, 0.025), xytext=(2.05, 0.175),
        fontsize=6.5, color=PAL["teal"], fontweight="bold", ha="center", va="bottom",
        arrowprops=dict(arrowstyle="-|>", color=PAL["teal"], lw=0.85, mutation_scale=5.8),
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
        zorder=8,
    )

    leg_a = [
        Line2D([0], [0], marker=mk, color="none", markerfacecolor=col,
               markeredgecolor="white", markeredgewidth=0.5, markersize=5.4, label=lbl)
        for _, lbl, col, mk, _, _, _ in model_specs
    ]
    ax_a.legend(
        handles=leg_a, loc="lower left", frameon=True, facecolor="white",
        edgecolor=PAL["border"], framealpha=0.96, fontsize=6.4,
        handletextpad=0.35, labelspacing=0.25, borderpad=0.30,
    )

    ax_a.set_xticks([0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
    ax_a.set_xticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"], fontsize=6.9)
    ax_a.minorticks_off()
    yticks_a = [-0.4, -0.2, 0.0, 0.2, 0.4]
    ax_a.set_yticks(yticks_a)
    ax_a.set_yticklabels([fmt_minus(f"{v:.1f}") for v in yticks_a], fontsize=6.9)
    ax_a.set_xlabel("Relative magnitude of the GNN contribution", fontsize=7.4, color=PAL["ink"], labelpad=4.5)
    ax_a.set_ylabel("Alignment with ridge errors", fontsize=7.4, color=PAL["ink"], labelpad=4.0)
    style_axes(ax_a)

    ax_a.text(-0.155, 1.06, "a", transform=ax_a.transAxes,
              fontsize=10.3, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")
    ax_a.text(-0.085, 1.06, "When GRiC reduces squared error", transform=ax_a.transAxes,
              fontsize=8.2, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")

    # =========================================================================
    # PANEL b: GRiC versus other combiners (50 pairs, non-model dark solid vs outline!)
    # =========================================================================
    ridge_win = pm["mse_gric"] < pm["mse_ridge"]
    g_win = pm[ridge_win]    # n = 22 pairs
    g_los = pm[~ridge_win]   # n = 28 pairs

    comps = [
        ("mse_average",  "Equal\nAveraging"),
        ("mse_stacking", "Stacking"),
        ("mse_concat",   "Concat"),
    ]
    n1, n2 = len(g_win), len(g_los)
    k1 = [int((g_win["mse_gric"] < g_win[c]).sum()) for c, _ in comps]
    k2 = [int((g_los["mse_gric"] < g_los[c]).sum()) for c, _ in comps]
    p1 = [100.0 * k / n1 for k in k1]
    p2 = [100.0 * k / n2 for k in k2]

    xb = np.arange(len(comps), dtype=float)
    bw = 0.34

    # Distinct dark neutral color NOT used for any of the 3 models in Panel a!
    # Solid dark fill (22 pairs) vs white fill with same dark outline (28 pairs) -> 100% B&W print safe!
    grp_col = "#2D3748"

    ax_b.grid(axis="y", color="#EDF2F7", lw=0.60, zorder=0)

    bars1 = ax_b.bar(
        xb - bw / 2, p1, width=bw, facecolor=grp_col, edgecolor=grp_col,
        lw=1.20, zorder=3,
        label="Lower MSE than descriptor ridge (22 pairs)",
    )
    bars2 = ax_b.bar(
        xb + bw / 2, p2, width=bw, facecolor="white", edgecolor=grp_col,
        lw=1.35, zorder=3,
        label="Higher MSE than descriptor ridge (28 pairs)",
    )

    # ONLY numerator/denominator above each bar (percentages read from y-axis; 0/28 shown cleanly!)
    for rect, kv, pv in zip(bars1, k1, p1):
        ax_b.text(
            rect.get_x() + rect.get_width() / 2, pv + 2.2,
            f"{kv}/{n1}",
            fontsize=6.8, fontweight="bold", color=grp_col,
            ha="center", va="bottom", zorder=6,
        )
    for rect, kv, pv in zip(bars2, k2, p2):
        ax_b.text(
            rect.get_x() + rect.get_width() / 2, pv + 2.2,
            f"{kv}/{n2}",
            fontsize=6.8, fontweight="bold", color=PAL["slate"],
            ha="center", va="bottom", zorder=6,
        )

    leg_b = ax_b.legend(
        title="GRiC five-seed mean MSE",
        title_fontsize=6.5,
        loc="upper right", frameon=True, facecolor="white",
        edgecolor=PAL["border"], framealpha=0.96, fontsize=6.4,
        handlelength=1.30, borderpad=0.32, labelspacing=0.28,
    )
    leg_b.get_title().set_fontweight("bold")
    leg_b.get_title().set_color(PAL["ink"])

    ax_b.set_xlim(-0.55, 2.55)
    ax_b.set_ylim(0.0, 126.0)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=6.9)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in comps], fontsize=7.0)
    ax_b.set_xlabel("Comparator (shared " + r"$\lambda_0 = 3000$" + ")", fontsize=7.4, color=PAL["ink"], labelpad=4.5)
    ax_b.set_ylabel("Pairs with lower MSE for GRiC (%)", fontsize=7.4, color=PAL["ink"], labelpad=4.0)
    style_axes(ax_b)

    ax_b.text(-0.155, 1.06, "b", transform=ax_b.transAxes,
              fontsize=10.3, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")
    ax_b.text(-0.080, 1.06, "GRiC versus other combiners", transform=ax_b.transAxes,
              fontsize=8.2, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "Figure4.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)


if __name__ == "__main__":
    main()
