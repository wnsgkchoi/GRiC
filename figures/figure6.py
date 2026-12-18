#!/usr/bin/env python3
"""Render Figure 6 as a vector PDF from the accompanying inputs."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from fig_style import PAL, apply_gric_style

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"

ASSAY_LABELS = {
    "HLM": "HLM",
    "MDR1_ER": "MDR1-MDCK ER",
    "Sol": "Solubility",
    "hPPB": "Human PPB",
    "rPPB": "Rat PPB",
    "RLM": "RLM",
}
ASSAY_ORDER = ["HLM", "RLM", "MDR1_ER", "Sol", "hPPB", "rPPB"]


def verify_inputs(df: pd.DataFrame) -> None:
    """Assert exact data checksums from FIGURES_2-6_REVISION_KO.md before plotting."""
    assert len(df) == 12, f"Expected 12 rows, got {len(df)}"
    t_min, t_max = float(df["extra_fold_minutes_per_seed"].min()), float(df["extra_fold_minutes_per_seed"].max())
    r_min, r_max = float(df["pooled_training_time_ratio"].min()), float(df["pooled_training_time_ratio"].max())
    m_min, m_max = float(df["mae_change_pct"].min()), float(df["mae_change_pct"].max())
    m_med, m_avg = float(df["mae_change_pct"].median()), float(df["mae_change_pct"].mean())

    assert abs(t_min - 17.7) < 0.1 and abs(t_max - 82.9) < 0.1, (t_min, t_max)
    assert abs(r_min - 2.77) < 0.01 and abs(r_max - 3.36) < 0.01, (r_min, r_max)
    assert bool((df["mae_change_pct"] > 0).all()), "All 12 OOF MAE changes must be positive"
    assert abs(m_min - 0.16) < 0.01 and abs(m_max - 11.49) < 0.01, (m_min, m_max)
    assert abs(m_med - 6.96) < 0.02 and abs(m_avg - 6.25) < 0.02, (m_med, m_avg)
    print(
        f"Figure 6 checksums verified: 12 pairs; extra time={t_min:.1f}-{t_max:.1f} min "
        f"(ratio {r_min:.2f}-{r_max:.2f}x); MAE change={m_min:.2f}-{m_max:.2f}% "
        f"(med {m_med:.2f}%, mean {m_avg:.2f}%)."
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
    df = pd.read_csv(DATA_DIR / "grover_cost.csv")
    verify_inputs(df)

    # Compact 1x2 horizontal bar chart with ONE shared top legend (no schematic!)
    W, H = 170.0, 72.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
    gs = GridSpec(
        1, 2, figure=fig, wspace=0.45,
        left=0.125, right=0.980, top=0.785, bottom=0.175,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    y_pos = np.arange(len(ASSAY_ORDER), dtype=float)
    bh = 0.35
    dy = bh / 2.0

    g_graph = df[df["base"] == "grover_graph"].set_index("assay")
    g_fus = df[df["base"] == "grover_fusion"].set_index("assay")

    t_graph = [float(g_graph.loc[a, "extra_fold_minutes_per_seed"]) for a in ASSAY_ORDER]
    t_fus = [float(g_fus.loc[a, "extra_fold_minutes_per_seed"]) for a in ASSAY_ORDER]
    m_graph = [float(g_graph.loc[a, "mae_change_pct"]) for a in ASSAY_ORDER]
    m_fus = [float(g_fus.loc[a, "mae_change_pct"]) for a in ASSAY_ORDER]
    y_labels = [ASSAY_LABELS[a] for a in ASSAY_ORDER]

    # Grayscale-safe bar fills: solid dark steel blue vs light coral with dark terracotta outline!
    fc_graph, ec_graph = PAL["blue"], PAL["blue_dk"]
    fc_fus, ec_fus = "#F6C8BE", PAL["red_dk"]

    # ONE shared legend centered cleanly at top above both panels
    shared_leg = [
        Patch(facecolor=fc_graph, edgecolor=ec_graph, lw=0.80, label="Graph"),
        Patch(facecolor=fc_fus, edgecolor=ec_fus, lw=1.10, label="Graph + 200 descriptors"),
    ]
    fig.legend(
        handles=shared_leg, loc="upper center", bbox_to_anchor=(0.55, 0.990),
        ncol=2, frameon=True, facecolor=PAL["bg_soft"], edgecolor=PAL["border"],
        framealpha=1.0, fontsize=7.0, handlelength=1.45, columnspacing=1.50,
        handletextpad=0.45, borderpad=0.35,
    )

    # =========================================================================
    # PANEL a: Additional training time with OOF (extra_fold_minutes_per_seed)
    # =========================================================================
    for idx in range(len(ASSAY_ORDER)):
        if idx % 2 == 0:
            ax_a.axhspan(idx - 0.5, idx + 0.5, color="#F8FAFC", zorder=0)
    ax_a.grid(axis="x", color="#EDF2F7", lw=0.60, zorder=1)
    ax_a.axvline(0.0, color=PAL["ink"], lw=0.95, zorder=2)

    ax_a.barh(y_pos - dy, t_graph, height=bh, facecolor=fc_graph, edgecolor=ec_graph,
              lw=0.65, zorder=4)
    ax_a.barh(y_pos + dy, t_fus, height=bh, facecolor=fc_fus, edgecolor=ec_fus,
              lw=1.05, zorder=4)

    ax_a.set_xlim(0.0, 92.0)
    ax_a.set_ylim(len(ASSAY_ORDER) - 0.45, -0.90)
    ax_a.set_xticks([0, 20, 40, 60, 80])
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(y_labels, fontsize=7.0)
    ax_a.set_xlabel("Additional training time (min per seed)", fontsize=7.4, color=PAL["ink"], labelpad=4.5)
    style_axes(ax_a)

    ax_a.text(-0.28, 1.07, "a", transform=ax_a.transAxes,
              fontsize=10.3, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")
    ax_a.text(-0.20, 1.07, "Additional training time with OOF", transform=ax_a.transAxes,
              fontsize=8.2, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")

    # =========================================================================
    # PANEL b: Change in test MAE with OOF (mae_change_pct, 0 line labeled "IS")
    # =========================================================================
    ax_b.axvspan(0.0, 13.0, color="#FDF2F0", alpha=0.42, zorder=0)
    ax_b.grid(axis="x", color="#EDF2F7", lw=0.60, zorder=1)
    ax_b.axvline(0.0, color=PAL["red"], ls="--", lw=1.05, zorder=2)

    ax_b.barh(y_pos - dy, m_graph, height=bh, facecolor=fc_graph, edgecolor=ec_graph,
              lw=0.75, zorder=5)
    ax_b.barh(y_pos + dy, m_fus, height=bh, facecolor=fc_fus, edgecolor=ec_fus,
              lw=1.05, zorder=4)

    # Clear callout for Human PPB Graph (+0.16%) cleanly separated from 0 line
    hppb_idx = ASSAY_ORDER.index("hPPB")
    hppb_val = m_graph[hppb_idx]
    ax_b.text(
        hppb_val + 0.35, hppb_idx - dy, f"+{hppb_val:.2f}%",
        fontsize=6.5, fontweight="bold", color=PAL["blue_dk"],
        ha="left", va="center", zorder=6,
    )

    # Clean "IS" baseline label at top of 0 line
    ax_b.text(0.28, -0.68, "IS", fontsize=6.9, fontweight="bold",
              color=PAL["red"], ha="left", va="center", zorder=6)

    ax_b.set_xlim(-0.45, 13.0)
    ax_b.set_ylim(len(ASSAY_ORDER) - 0.45, -0.90)
    ax_b.set_xticks([0, 3, 6, 9, 12])
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(y_labels, fontsize=7.0)
    ax_b.set_xlabel("Change in test MAE (%)", fontsize=7.4, color=PAL["ink"], labelpad=4.5)
    style_axes(ax_b)

    ax_b.text(-0.28, 1.07, "b", transform=ax_b.transAxes,
              fontsize=10.3, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")
    ax_b.text(-0.20, 1.07, "Change in test MAE with OOF", transform=ax_b.transAxes,
              fontsize=8.2, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "Figure6.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)


if __name__ == "__main__":
    main()
