#!/usr/bin/env python3
"""Render Figure 5 as a vector PDF from the accompanying inputs."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fig_style import PAL, apply_gric_style, fmt_minus

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"

EXP_ORDER = [
    ("LogD", "LogD"),
    ("MBPB", "MBPB"),
    ("KSOL", "KSOL"),
    ("MPPB", "MPPB"),
    ("Caco-2 Permeability Efflux", "Caco-2 Efflux"),
    ("Caco-2 Permeability Papp A>B", "Caco-2 Papp A>B"),
    ("MGMB", "MGMB"),
    ("HLM CLint", "HLM CLint"),
    ("MLM CLint", "MLM CLint"),
]


def verify_inputs(tdc: pd.DataFrame, exp: pd.DataFrame) -> tuple[float, float]:
    """Assert exact data checksums from FIGURE_5_PROMPT_KO.md before plotting."""
    clf = tdc[tdc["task"] == "Classification"]
    reg = tdc[tdc["task"] == "Regression"]
    assert len(clf) == 13 and len(reg) == 9
    rho_c, p_c = spearmanr(clf["n_fit"], clf["gric_advantage_sd4"])
    rho_r, p_r = spearmanr(reg["n_fit"], reg["gric_advantage_sd4"])
    assert abs(rho_c - (-0.76)) < 0.01 and abs(p_c - 0.0024) < 0.0005, (rho_c, p_c)
    assert abs(rho_r - (-0.07)) < 0.01 and abs(p_r - 0.86) < 0.02, (rho_r, p_r)

    assert len(exp) == 35, f"Expected 35 ExpansionRx rows, got {len(exp)}"
    mgmb = exp[exp["assay"] == "MGMB"].sort_values("n_labels").reset_index(drop=True)
    assert list(mgmb["n_labels"]) == [32, 64, 67], f"Unexpected MGMB labels: {list(mgmb['n_labels'])}"
    mgmb_calc = 100.0 * (mgmb["concat_mae"] - mgmb["gric_mae"]) / mgmb["concat_mae"]
    assert np.allclose(mgmb_calc, mgmb["gric_advantage_pct"], atol=1e-9), (
        mgmb_calc.tolist(), mgmb["gric_advantage_pct"].tolist()
    )
    lbl64 = f"+{mgmb_calc.iloc[1]:.2f}%"
    lbl67 = f"+{mgmb_calc.iloc[2]:.2f}%"
    assert lbl64 == "+5.61%" and lbl67 == "+5.23%", (lbl64, lbl67)

    wins = {}
    for b, exp_w, exp_n in [("32", 7, 9), ("64", 7, 9), ("128", 4, 8), ("full", 2, 9)]:
        sub = exp[exp["budget"] == b]
        w = int((sub["gric_advantage_pct"] > 0).sum())
        assert w == exp_w and len(sub) == exp_n, f"Budget {b}: got {w}/{len(sub)}, expected {exp_w}/{exp_n}"
        wins[b] = (w, len(sub))
    b32 = exp[exp["budget"] == "32"].set_index("assay")["gric_advantage_pct"] > 0
    bfu = exp[exp["budget"] == "full"].set_index("assay")["gric_advantage_pct"] > 0
    rev = int((b32 & ~bfu).sum())
    keep_g = int((b32 & bfu).sum())
    keep_c = int((~b32 & ~bfu).sum())
    assert (rev, keep_g, keep_c) == (5, 2, 2), (rev, keep_g, keep_c)
    print(
        f"Figure 5 checksums verified: TDC Clf rho={rho_c:.2f} (p={p_c:.4f}), "
        f"Reg rho={rho_r:.2f} (p={p_r:.2f}); ExpansionRx n=35, "
        f"MGMB=[32, 64 ({lbl64}), 67 ({lbl67})], "
        f"wins={wins}, transitions=({rev} rev, {keep_g} GRiC, {keep_c} Concat)."
    )
    return float(rho_c), float(rho_r)


def style_axes(ax, tick_fs: float = 6.9) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.78)
    ax.spines["bottom"].set_linewidth(0.78)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(axis="both", which="major", labelsize=tick_fs, colors=PAL["ink"], pad=2.6)
    ax.set_axisbelow(True)


def main() -> None:
    apply_gric_style({"axes.edgecolor": "#94A3B8", "axes.linewidth": 0.78})
    tdc = pd.read_csv(DATA_DIR / "tdc_size.csv")
    exp = pd.read_csv(DATA_DIR / "expansionrx.csv")
    verify_inputs(tdc, exp)

    W, H = 170.0, 152.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)

    gs_top = GridSpec(
        1, 2, figure=fig, wspace=0.14,
        left=0.085, right=0.978, top=0.942, bottom=0.680,
    )
    gs_bot = GridSpec(
        3, 3, figure=fig, wspace=0.16, hspace=0.56,
        left=0.085, right=0.978, top=0.478, bottom=0.062,
    )

    fig.add_artist(Line2D([0.032, 0.978], [0.606, 0.606], transform=fig.transFigure,
                          color=PAL["border"], lw=0.90))

    # =========================================================================
    # PANELS a & b: Cross-assay TDC comparisons (neutral dark-gray markers)
    # =========================================================================
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1], sharey=ax_a)

    x_lo_t, x_hi_t = 280.0, 14500.0
    y_lo_t, y_hi_t = -2.30, 2.48
    neutral_gray = PAL["line"]  # #334155 dark charcoal gray

    clf_labels = {
        "Bioavailability": (6, -1, "left"),
        "DILI": (6, 2, "left"),
        "CYP2C9 sub.": (6, 0, "left"),
    }
    reg_labels = {
        "Half-life": (-6, 2, "right"),
        "CL-Micro": (6, 2, "left"),
        "VDss": (6, 0, "left"),
        "Caco-2": (-6, -5, "right"),
    }

    for ax, task_key, tag, title, m_specs, lbl_map in [
        (
            ax_a, "Classification", "a", "TDC classification (13 assays)",
            [("AUROC", "o", neutral_gray, "white"), ("AUPRC", "D", "white", neutral_gray)],
            clf_labels,
        ),
        (
            ax_b, "Regression", "b", "TDC regression (9 assays)",
            [("Spearman", "o", neutral_gray, "white"), ("MAE", "s", "white", neutral_gray)],
            reg_labels,
        ),
    ]:
        sub = tdc[tdc["task"] == task_key]
        ax.set_xscale("log")
        ax.set_xlim(x_lo_t, x_hi_t)
        ax.set_ylim(y_lo_t, y_hi_t)

        ax.axhspan(0.0, y_hi_t, color="#FDF2F0", alpha=0.52, zorder=0)
        ax.axhspan(y_lo_t, 0.0, color=PAL["blue_lt"], alpha=0.50, zorder=0)
        ax.grid(axis="both", which="major", color="#EDF2F7", lw=0.60, zorder=1)
        ax.axhline(0.0, color=PAL["ink"], ls="--", lw=1.05, zorder=2)

        for mname, mk, mfc, mec in m_specs:
            ms = sub[sub["metric"] == mname]
            is_open = (mfc == "white")
            sz = 30 if (task_key == "Classification" and is_open) else (42 if not is_open else 38)
            ax.scatter(
                ms["n_fit"], ms["gric_advantage_sd4"],
                s=sz, marker=mk, facecolor=mfc, edgecolor=mec,
                linewidths=1.25 if is_open else 0.70, zorder=5,
            )

        for _, r in sub.iterrows():
            nm = r["assay"]
            if nm in lbl_map:
                dx_pt, dy_pt, ha_a = lbl_map[nm]
                ax.annotate(
                    nm, xy=(r["n_fit"], r["gric_advantage_sd4"]),
                    xytext=(dx_pt, dy_pt), textcoords="offset points",
                    fontsize=6.5, fontweight="bold", color=PAL["ink"],
                    ha=ha_a, va="center", zorder=6,
                )

        # Assay-metric legend in lower-right (same dark gray across a and b)
        m_handles = [
            Line2D([0], [0], marker=mk, color="none", markerfacecolor=mfc, markeredgecolor=mec,
                   markeredgewidth=1.25 if mfc == "white" else 0.70, markersize=5.3,
                   label=mname)
            for mname, mk, mfc, mec in m_specs
        ]
        leg = ax.legend(
            handles=m_handles, title="Official metric", title_fontsize=6.3,
            loc="lower right", frameon=True, facecolor="white",
            edgecolor=PAL["border"], framealpha=0.96, fontsize=6.4,
            handletextpad=0.35, borderpad=0.30, labelspacing=0.22,
        )
        leg.get_title().set_fontweight("bold")
        leg.get_title().set_color(PAL["slate"])
        leg.get_frame().set_linewidth(0.70)

        ax.set_xticks([300, 1000, 3000, 10000])
        ax.set_xticklabels(["300", "1,000", "3,000", "10,000"], fontsize=6.9)
        ax.minorticks_off()
        yticks = [-2, -1, 0, 1, 2]
        ax.set_yticks(yticks)
        ax.set_yticklabels([fmt_minus(str(v)) for v in yticks], fontsize=6.9)
        ax.set_xlabel(r"Fitting molecules ($n_{\mathrm{fit}}$)", fontsize=7.5, color=PAL["ink"], labelpad=3.5)
        style_axes(ax)

        ax.text(-0.145 if tag == "a" else -0.075, 1.06, tag, transform=ax.transAxes,
                fontsize=10.3, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")
        ax.text(-0.075 if tag == "a" else -0.005, 1.06, title, transform=ax.transAxes,
                fontsize=8.2, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")

    # Callout for the 3 overlapping CYP inhibition assays near n_fit = 10,000 in Panel a
    ax_a.annotate(
        "3 CYP inhibition assays",
        xy=(9900, -0.22), xytext=(5200, -0.92),
        fontsize=6.4, color=PAL["slate"], ha="center", va="top",
        arrowprops=dict(arrowstyle="-|>", color=PAL["slate"], lw=0.80, mutation_scale=5.5),
        zorder=7,
    )

    ax_a.set_ylabel(r"GRiC advantage ($\mathrm{SD}_4$ units)", fontsize=7.4, color=PAL["ink"], labelpad=4.0)
    ax_b.tick_params(axis="y", labelleft=False)

    # Clear directional labels matching Panel c's red (Favors GRiC) / blue (Favors Concat) semantics
    ax_b.text(0.97, 0.56, "Favors GRiC", transform=ax_b.transAxes, fontsize=6.6,
              fontweight="bold", color=PAL["red"], ha="right", va="bottom")
    ax_b.text(0.97, 0.42, "Favors Concat", transform=ax_b.transAxes, fontsize=6.6,
              fontweight="bold", color=PAL["blue"], ha="right", va="top")

    # =========================================================================
    # PANEL c: 3x3 small multiples across 9 ExpansionRx assays (within-assay)
    # =========================================================================
    fig.text(0.024, 0.566, "c", fontsize=10.3, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")
    fig.text(0.052, 0.566, "Within-assay label budgets (ExpansionRx, 9 assays)",
             fontsize=8.2, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")

    # Paired legend: separates marker shape (Subsample vs Full pool) and fill/color (GRiC vs Concat)
    dot_red = Line2D(
        [0], [0], marker="o", linestyle="none",
        markerfacecolor=PAL["red"], markeredgecolor=PAL["red_dk"],
        markeredgewidth=0.55, markersize=5.0,
    )
    dot_blue = Line2D(
        [0], [0], marker="o", linestyle="none",
        markerfacecolor="white", markeredgecolor=PAL["blue"],
        markeredgewidth=1.30, markersize=4.9,
    )
    dia_red = Line2D(
        [0], [0], marker="D", linestyle="none",
        markerfacecolor=PAL["red"], markeredgecolor=PAL["red_dk"],
        markeredgewidth=0.55, markersize=4.9,
    )
    dia_blue = Line2D(
        [0], [0], marker="D", linestyle="none",
        markerfacecolor="white", markeredgecolor=PAL["blue"],
        markeredgewidth=1.30, markersize=4.8,
    )

    leg_handles = [
        (dot_red, dot_blue),
        (dia_red, dia_blue),
        (dot_red, dia_red),
        (dot_blue, dia_blue),
    ]
    leg_labels = [
        "Subsample",
        "Full adaptation pool (67\u20131,539)",
        "Favors GRiC",
        "Favors Concat",
    ]
    leg_fig = fig.legend(
        leg_handles, leg_labels,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.48)},
        loc="upper center", bbox_to_anchor=(0.53, 0.556),
        ncol=4, frameon=True, facecolor="white", edgecolor=PAL["border"],
        framealpha=0.98, fontsize=6.45,
        handlelength=2.25, handletextpad=0.42, columnspacing=1.10, borderpad=0.34,
    )
    leg_fig.get_frame().set_linewidth(0.70)

    # Expanded y range (-30 to +30) ensures MLM CLint's 32-label point (-22.91%) is never clipped
    y_lo_c, y_hi_c = -30.0, 30.0
    x_lo_c, x_hi_c = 24.0, 2150.0

    for idx, (assay_key, short_name) in enumerate(EXP_ORDER):
        r_i, c_i = divmod(idx, 3)
        ax = fig.add_subplot(gs_bot[r_i, c_i])
        sub = exp[exp["assay"] == assay_key].sort_values("n_labels").reset_index(drop=True)
        xs = sub["n_labels"].to_numpy(dtype=float)
        ys = sub["gric_advantage_pct"].to_numpy(dtype=float)
        budgets = sub["budget"].astype(str).tolist()
        n_full = int(sub["n_adapt_pool"].iloc[0])

        ax.set_xscale("log")
        ax.set_xlim(x_lo_c, x_hi_c)
        ax.set_ylim(y_lo_c, y_hi_c)

        ax.axhspan(0.0, y_hi_c, color="#FDF2F0", alpha=0.45, zorder=0)
        ax.axhspan(y_lo_c, 0.0, color=PAL["blue_lt"], alpha=0.42, zorder=0)
        ax.grid(axis="y", color="#EDF2F7", lw=0.55, zorder=1)
        ax.axhline(0.0, color=PAL["ink"], ls="--", lw=0.95, zorder=2)

        ax.plot(xs, ys, color=PAL["ink"], lw=1.50, zorder=3)

        for xv, yv, bstr in zip(xs, ys, budgets):
            mk = "D" if bstr == "full" else "o"
            sz = 34 if bstr == "full" else 26
            if yv >= 0:
                ax.scatter([xv], [yv], s=sz, marker=mk, facecolor=PAL["red"],
                           edgecolor="white", linewidths=0.65, zorder=5)
            else:
                ax.scatter([xv], [yv], s=sz, marker=mk, facecolor="white",
                           edgecolor=PAL["blue"], linewidths=1.30, zorder=5)

        ax.text(0.02, 1.05, short_name, transform=ax.transAxes,
                fontsize=7.0, fontweight="bold", color=PAL["ink"], ha="left", va="bottom")

        if assay_key == "MGMB":
            # Main axis labels observed 32; zoom inset labels observed 64 and 67 with exact CSV MAE reductions
            ax.set_xticks([32])
            ax.set_xticklabels(["32"], fontsize=6.4)
            ax.minorticks_off()

            row64 = sub[sub["n_labels"] == 64].iloc[0]
            row67 = sub[sub["n_labels"] == 67].iloc[0]
            y64 = float(100.0 * (row64["concat_mae"] - row64["gric_mae"]) / row64["concat_mae"])
            y67 = float(100.0 * (row67["concat_mae"] - row67["gric_mae"]) / row67["concat_mae"])
            y_mid = 0.5 * (y64 + y67)

            ax_ins = ax.inset_axes([0.42, 0.30, 0.55, 0.66])
            ax_ins.set_facecolor("white")
            ax_ins.plot([64.0, 67.0], [y64, y67], color=PAL["ink"], lw=1.40, zorder=3)
            ax_ins.scatter([64.0], [y64], s=26, marker="o", facecolor=PAL["red"],
                           edgecolor="white", linewidths=0.65, zorder=5)
            ax_ins.scatter([67.0], [y67], s=34, marker="D", facecolor=PAL["red"],
                           edgecolor="white", linewidths=0.65, zorder=5)
            ax_ins.set_xlim(62.2, 68.8)
            ax_ins.set_ylim(0.8, 11.3)
            ax_ins.set_xticks([64, 67])
            ax_ins.set_xticklabels(["64", "67"], fontsize=6.4)
            ax_ins.set_yticks([])
            ax_ins.tick_params(axis="x", length=2.4, width=0.65, pad=1.8, colors=PAL["ink"])
            for sp in ax_ins.spines.values():
                sp.set_color("#94A3B8")
                sp.set_linewidth(0.70)

            ax_ins.annotate(
                f"+{y64:.2f}%", xy=(64.0, y64), xytext=(0, 5.2),
                textcoords="offset points", fontsize=6.0, fontweight="bold",
                color=PAL["ink"], ha="center", va="bottom", zorder=6,
            )
            ax_ins.annotate(
                f"+{y67:.2f}%", xy=(67.0, y67), xytext=(0, 5.2),
                textcoords="offset points", fontsize=6.0, fontweight="bold",
                color=PAL["ink"], ha="center", va="bottom", zorder=6,
            )

            con = ConnectionPatch(
                xyA=(73.0, y_mid), coordsA=ax.transData,
                xyB=(62.2, y_mid), coordsB=ax_ins.transData,
                color="#94A3B8", lw=0.75, ls="--", zorder=4,
            )
            ax.add_artist(con)
        else:
            ax.set_xticks([32, 64, 128, n_full])
            ax.set_xticklabels(["32", "64", "128", f"{n_full:,}"], fontsize=6.4)
            ax.minorticks_off()

        yticks_c = [-20, 0, 20]
        ax.set_yticks(yticks_c)
        if c_i == 0:
            ax.set_yticklabels([fmt_minus(str(v)) for v in yticks_c], fontsize=6.6)
        else:
            ax.set_yticklabels([])
        style_axes(ax, tick_fs=6.4)

    fig.text(0.022, 0.270, "MAE reduction vs. Concat (%)",
             fontsize=7.5, color=PAL["ink"], rotation=90, ha="center", va="center")
    fig.text(0.532, 0.016, r"Adaptation labels ($n_{\mathrm{labels}}$, log scale)",
             fontsize=7.5, color=PAL["ink"], ha="center", va="bottom")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "Figure5.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(out_pdf)


if __name__ == "__main__":
    main()
