#!/usr/bin/env python3
"""Render Figure 2 as a vector PDF from the accompanying inputs."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon, Rectangle

from fig_style import PAL, apply_gric_style

OUT_DIR = Path(__file__).resolve().parent


def rrect(ax, x: float, y: float, w: float, h: float, fc="white", ec=PAL["border"],
          lw: float = 0.95, ls: str = "-", r: float = 1.4, alpha: float = 1.0, zorder: int = 2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def pill(ax, cx: float, cy: float, w: float, h: float, text: str, fc, ec, tc,
         fs: float = 6.7, bold: bool = True, r: float = 1.0, lw: float = 0.85, zorder: int = 10):
    rrect(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec, lw=lw, r=r, zorder=zorder)
    ax.text(cx, cy, text, fontsize=fs, fontweight="bold" if bold else "normal",
            color=tc, ha="center", va="center", zorder=zorder + 1)


def orth(ax, pts: list[tuple[float, float]], color: str = PAL["line"], lw: float = 1.25,
         ls: str = "-", arrow: bool = True, hw: float = 1.15, hl: float = 1.45, zorder: int = 8):
    """Crisp orthogonal connector with custom Polygon arrowhead (matching Fig. 1)."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if arrow and len(pts) >= 2:
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls,
                    solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
        x0, y0 = pts[-2]
        x1, y1 = pts[-1]
        dx, dy = x1 - x0, y1 - y0
        L = (dx * dx + dy * dy) ** 0.5
        if L > 1e-6:
            ux, uy = dx / L, dy / L
            bx, by = x1 - ux * hl, y1 - uy * hl
            if L > hl * 0.5:
                ax.plot([x0, bx], [y0, by], color=color, lw=lw, ls=ls,
                        solid_capstyle="butt", zorder=zorder)
            px, py = -uy * (hw * 0.52), ux * (hw * 0.52)
            ax.add_patch(Polygon(
                [(x1, y1), (bx + px, by + py), (bx - px, by - py)],
                closed=True, facecolor=color, edgecolor=color, lw=0.30, zorder=zorder + 1,
            ))
    else:
        ax.plot(xs, ys, color=color, lw=lw, ls=ls,
                solid_capstyle="round", solid_joinstyle="round", zorder=zorder)


def draw_padlock(ax, cx: float, cy: float, w: float = 1.75, h: float = 1.45,
                 color: str = PAL["blue"], zorder: int = 12):
    ax.add_patch(Arc((cx, cy + h * 0.28), w * 0.62, h * 0.85, angle=0, theta1=0, theta2=180,
                     color=color, lw=1.10, zorder=zorder))
    rrect(ax, cx - w / 2, cy - h * 0.50, w, h * 0.84, fc=color, ec=color,
          lw=0.35, r=0.30, zorder=zorder + 1)
    ax.add_patch(Circle((cx, cy - h * 0.14), w * 0.13, fc="white", ec="none", zorder=zorder + 2))


def draw_h_glyph(ax, cx: float, cy: float, w: float = 2.9, h: float = 4.5, zorder: int = 7):
    """Hidden embedding stack glyph matching Figure 1's dashed h icon."""
    rrect(ax, cx - w / 2, cy - h / 2, w, h, fc="white", ec=PAL["blue"],
          lw=0.85, ls="--", r=0.55, zorder=zorder)
    for dy in (-1.28, 0.0, 1.28):
        rrect(ax, cx - w * 0.30, cy + dy - 0.40, w * 0.60, 0.80,
              fc=PAL["blue_md"], ec=PAL["blue"], lw=0.45, r=0.18, zorder=zorder + 1)


def draw_s_glyph(ax, cx: float, cy: float, r: float = 1.85, label: str = r"$s$",
                 fc: str = PAL["blue"], tc: str = "white", ec: str = "white",
                 fs: float = 7.0, zorder: int = 8):
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=0.85, zorder=zorder))
    ax.text(cx, cy - 0.04, label, fontsize=fs, fontweight="bold", color=tc,
            ha="center", va="center", zorder=zorder + 1)


def draw_m_strip(ax, cx: float, cy: float, w: float = 6.8, h: float = 2.9, zorder: int = 7):
    """Compact 5-color molecular descriptor strip matching Figure 1's ECFP..RDKit palette."""
    x0, y0 = cx - w / 2, cy - h / 2
    bk = 0.60
    ax.plot([x0 + bk, x0, x0, x0 + bk], [y0, y0, y0 + h, y0 + h],
            color=PAL["ink"], lw=1.05, zorder=zorder + 2)
    ax.plot([x0 + w - bk, x0 + w, x0 + w, x0 + w - bk], [y0, y0, y0 + h, y0 + h],
            color=PAL["ink"], lw=1.05, zorder=zorder + 2)
    cols = [PAL["red"], PAL["amber"], PAL["purple"], PAL["teal"], PAL["blue"]]
    heights = [0.76, 0.58, 0.84, 0.64, 0.78]
    inner_x = x0 + 0.76
    inner_w = w - 1.52
    bw = inner_w / 5.0
    for idx, (col, hf) in enumerate(zip(cols, heights)):
        ax.add_patch(Rectangle((inner_x + idx * bw + 0.12, y0 + 0.36),
                               bw - 0.24, (h - 0.72) * hf,
                               fc=col, ec="none", alpha=0.92, zorder=zorder + 1))


def draw_mini_gnn_trapezoid(ax, x0: float, y0: float, w: float = 16.5, h: float = 6.6, zorder: int = 5):
    """Compact Frozen Stage-1 GNN trapezoid outputting h and s."""
    sh = h * 0.14
    poly = Polygon([(x0, y0), (x0 + w, y0 + sh), (x0 + w, y0 + h - sh), (x0, y0 + h)],
                   closed=True, fc=PAL["blue_lt"], ec=PAL["blue"], lw=1.15, zorder=zorder)
    ax.add_patch(poly)
    cy = y0 + h * 0.50
    gx = x0 + 5.6
    nodes = [(gx - 1.8, cy + 1.0), (gx + 0.2, cy + 1.6), (gx + 1.7, cy + 0.3),
             (gx + 0.6, cy - 1.4), (gx - 1.4, cy - 1.1)]
    ctr = (gx - 0.1, cy + 0.1)
    for px, py in nodes:
        ax.plot([px, ctr[0]], [py, ctr[1]], color=PAL["blue"], lw=0.75, alpha=0.85, zorder=zorder + 1)
        ax.add_patch(Circle((px, py), 0.38, fc="white", ec=PAL["blue"], lw=0.68, zorder=zorder + 2))
    ax.add_patch(Circle(ctr, 0.50, fc=PAL["blue_md"], ec=PAL["blue"], lw=0.82, zorder=zorder + 3))
    ax.text(x0 + 12.2, cy, "GNN", fontsize=6.6, fontweight="bold", color=PAL["blue_dk"],
            ha="center", va="center", zorder=zorder + 4)


def draw_comparison_link(ax, x0: float, x1: float, y: float, color: str = PAL["slate"],
                         badge_fc: str = "white", badge_ec: str = PAL["slate"],
                         badge_txt: str = r"$\Delta L$", zorder: int = 12):
    """Symmetric non-directional test-loss comparison connector (zero arrowheads)."""
    ax.plot([x0, x1], [y, y], color=color, lw=1.45, solid_capstyle="butt", zorder=zorder)
    for xp in (x0, x1):
        ax.add_patch(Circle((xp, y), 1.15, fc="white", ec=color, lw=1.30, zorder=zorder + 2))
    mx = 0.5 * (x0 + x1)
    pill(ax, mx, y, 7.0, 4.5, badge_txt, fc=badge_fc, ec=badge_ec, tc=color,
         fs=7.3, bold=True, r=1.1, lw=1.0, zorder=zorder + 3)


def draw_plus_node(ax, cx: float, cy: float, r: float = 1.90, ec: str = PAL["ink"], zorder: int = 10):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=ec, lw=1.25, zorder=zorder))
    ax.text(cx, cy - 0.04, "+", fontsize=9.4, fontweight="bold", color=ec,
            ha="center", va="center", zorder=zorder + 1)


def draw_identical_linear_card(
    ax, x0: float, x1: float, y_row: float, row_h: float, title: str,
    is_stack: bool, card_ec: str, mod_fc: str, mod_ec: str, mod_tc: str,
    lam_badge: str | None = None,
) -> None:
    """Draw identical Concat or Stacking internals on both sides of Region I."""
    rrect(ax, x0, y_row, x1 - x0, row_h, fc="white", ec=card_ec, lw=1.20, r=1.6, zorder=3)
    ax.text(x0 + 2.8, y_row + row_h - 3.4, title,
            fontsize=8.0, fontweight="bold", color=PAL["ink"], ha="left", va="center", zorder=6)
    if lam_badge is not None:
        pill(ax, x1 - 9.6, y_row + row_h - 3.4, 15.8, 4.2, lam_badge,
             fc=PAL["amb_lt"], ec=PAL["amber"], tc=PAL["amb_dk"], fs=7.3, bold=True, r=0.90, lw=0.80, zorder=6)

    # Inner schematic container with identical relative x geometry centered inside card
    ix0, iy0, iw, ih = x0 + 2.0, y_row + 1.8, (x1 - x0) - 4.0, 13.5
    rrect(ax, ix0, iy0, iw, ih, fc=PAL["bg_soft"], ec="#E2E8F0", lw=0.65, r=1.0, zorder=4)

    # Fixed internal schematic width = 38.8 mm, centered horizontally inside ix0..ix0+iw
    base_x = ix0 + 0.5 * (iw - 38.8)
    x_in1 = base_x + 2.7
    x_in2 = base_x + 11.7
    x_mod0 = base_x + 18.8
    mod_w = 14.2
    x_out = base_x + 37.8
    ym = y_row + 9.3

    if not is_stack:
        draw_h_glyph(ax, x_in1, ym, w=2.8, h=4.5, zorder=6)
        right_edge_in1 = x_in1 + 1.40
        ax.text(x_in1, y_row + 4.2, r"$\mathbf{h}$", fontsize=7.0, fontweight="bold",
                color=PAL["blue"], ha="center", va="center", zorder=7)
    else:
        draw_s_glyph(ax, x_in1, ym, r=1.90, label=r"$s$", fs=7.3, zorder=6)
        right_edge_in1 = x_in1 + 1.90
        ax.text(x_in1, y_row + 4.2, r"$s$", fontsize=7.0, fontweight="bold",
                color=PAL["blue"], ha="center", va="center", zorder=7)

    sub_mod = r"fit $y$"

    left_edge_in2 = x_in2 - 3.30
    x_plus_sym = 0.5 * (right_edge_in1 + left_edge_in2)
    ax.text(x_plus_sym, ym, "+", fontsize=7.6, fontweight="bold",
            color=PAL["muted"], ha="center", va="center", zorder=6)
    draw_m_strip(ax, x_in2, ym, w=6.6, h=2.9, zorder=6)
    ax.text(x_in2, y_row + 4.2, r"$\mathbf{m}$", fontsize=7.0, fontweight="bold",
            color=PAL["ink"], ha="center", va="center", zorder=7)

    orth(ax, [(x_in2 + 3.6, ym), (x_mod0 - 0.2, ym)], color=PAL["line"], lw=1.18, hw=1.02, hl=1.30)
    rrect(ax, x_mod0, ym - 3.7, mod_w, 7.4, fc=mod_fc, ec=mod_ec, lw=0.90, r=0.95, zorder=6)
    ax.text(x_mod0 + mod_w / 2, ym + 1.4, "Ridge", fontsize=7.0, fontweight="bold",
            color=mod_tc, ha="center", va="center", zorder=7)
    ax.text(x_mod0 + mod_w / 2, ym - 1.5, sub_mod, fontsize=6.9,
            color=PAL["slate"], ha="center", va="center", zorder=7)
    orth(ax, [(x_mod0 + mod_w + 0.1, ym), (x_out - 1.65, ym)],
         color=PAL["line"], lw=1.18, hw=1.00, hl=1.25)
    ax.text(x_out, ym, r"$\tilde{y}$", fontsize=7.8, fontweight="bold",
            color=PAL["ink"], ha="center", va="center", zorder=7)


def main() -> None:
    apply_gric_style()
    W, H = 170.0, 106.0
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, W)
    ax.set_ylim(0.0, H)
    ax.axis("off")

    # =========================================================================
    # 1. TOP INPUTS: Split cleanly into "Frozen GNN outputs" & "Molecular descriptors"
    #    Explicitly labels "h (Concat only)" so GRiC clearly needs only scalar s!
    # =========================================================================
    # Left top box: Frozen GNN outputs (generous right padding for "scalar score (all other rules)")
    rrect(ax, 7.5, 91.6, 105.0, 12.6, fc=PAL["bg_soft"], ec=PAL["border"], lw=0.90, r=1.6, zorder=1)
    ax.text(10.8, 101.8, "Frozen GNN outputs", fontsize=7.2, fontweight="bold",
            color=PAL["blue_dk"], ha="left", va="center", zorder=6)
    draw_padlock(ax, 38.4, 101.9, w=1.65, h=1.35, color=PAL["blue"], zorder=7)

    draw_mini_gnn_trapezoid(ax, 10.8, 93.0, w=16.2, h=6.5, zorder=5)
    orth(ax, [(27.2, 96.25), (34.4, 96.25)], color=PAL["blue"], lw=1.10, hw=0.95, hl=1.20, zorder=6)
    draw_h_glyph(ax, 36.6, 96.25, w=2.7, h=4.2, zorder=6)
    ax.text(39.8, 96.25, r"$\mathbf{h}$ (Concat only)", fontsize=6.9, fontweight="bold",
            color=PAL["blue_dk"], ha="left", va="center", zorder=7)

    ax.plot([69.2, 69.2], [93.2, 99.4], color=PAL["border"], lw=0.75, ls=":", zorder=4)
    draw_s_glyph(ax, 74.0, 96.25, r=1.80, label=r"$s$", fs=6.9, zorder=6)
    ax.text(77.4, 96.25, "scalar score (all other rules)", fontsize=6.7,
            color=PAL["slate"], ha="left", va="center", zorder=7)

    # Right top box: Molecular descriptors
    rrect(ax, 115.5, 91.6, 47.0, 12.6, fc=PAL["bg_soft"], ec=PAL["border"], lw=0.90, r=1.6, zorder=1)
    ax.text(119.0, 101.8, "Molecular descriptors", fontsize=7.2, fontweight="bold",
            color=PAL["ink"], ha="left", va="center", zorder=6)
    draw_m_strip(ax, 126.4, 95.8, w=11.0, h=3.8, zorder=6)
    ax.text(134.2, 95.8, r"$\mathbf{m}$ (standardized)", fontsize=6.8,
            color=PAL["slate"], ha="left", va="center", zorder=7)

    # =========================================================================
    # 2. REGION I & REGION II SPAN HEADERS (symbolic loss differences preserved)
    # =========================================================================
    xL0, xL1 = 2.0, 46.5     # Left column: Assay-specific penalty (w=44.5)
    xC0, xC1 = 59.0, 113.0   # Center pivot: Shared comparators (w=54.0, reused in I & II)
    xR0, xR1 = 125.5, 168.0  # Right column: Single GRiC anchor (w=42.5)

    y_reg = 85.8
    ax.plot([xL0, 84.8], [y_reg + 2.3, y_reg + 2.3], color=PAL["amber"], lw=2.2, solid_capstyle="butt", zorder=6)
    ax.text(43.4, y_reg - 0.5, "I. Penalty selection",
            fontsize=8.4, fontweight="bold", color=PAL["amb_dk"], ha="center", va="center", zorder=6)
    ax.text(43.4, y_reg - 4.1, r"Same rule · $L_B(\hat{\lambda}_B) - L_B(\lambda_0)$",
            fontsize=7.3, color=PAL["slate"], ha="center", va="center", zorder=6)

    ax.plot([87.2, xR1], [y_reg + 2.3, y_reg + 2.3], color=PAL["blue"], lw=2.2, solid_capstyle="butt", zorder=6)
    ax.text(127.6, y_reg - 0.5, "II. Combination rule",
            fontsize=8.4, fontweight="bold", color=PAL["blue_dk"], ha="center", va="center", zorder=6)
    ax.text(127.6, y_reg - 4.1, r"Shared $\lambda_0 = 3000$ · $L_B(\lambda_0) - L_{\mathrm{GRiC}}(\lambda_0)$",
            fontsize=7.3, color=PAL["slate"], ha="center", va="center", zorder=6)

    # Column subheaders: ONE spanning "Shared penalty λ₀ = 3000" across Center + Right (NO abbreviations!)
    y_sub = 76.0
    pill(ax, 0.5 * (xL0 + xL1), y_sub, xL1 - xL0, 5.2,
         r"Assay-specific $\hat{\lambda}_B$ (validation)",
         fc=PAL["amb_lt"], ec=PAL["amb_md"], tc=PAL["amb_dk"], fs=7.1, bold=True, r=1.1, lw=0.90, zorder=6)
    pill(ax, 0.5 * (xC0 + xR1), y_sub, xR1 - xC0, 5.2,
         r"Shared penalty $\lambda_0 = 3000$  (center fits reused in I & II)",
         fc=PAL["bg_tint"], ec=PAL["slate"], tc=PAL["ink"], fs=7.2, bold=True, r=1.1, lw=1.0, zorder=6)

    # =========================================================================
    # 3. THREE ROW TRACKS (Straight horizontal comparison links)
    # =========================================================================
    row_h = 21.4
    y_r1 = 49.6   # Row 1: Concat          (center = 60.3)
    y_r2 = 25.8   # Row 2: Stacking IS     (center = 36.5)
    y_r3 = 2.0    # Row 3: Equal Averaging (center = 12.7)
    cy1, cy2, cy3 = y_r1 + row_h / 2, y_r2 + row_h / 2, y_r3 + row_h / 2

    # Subtle column containers
    rrect(ax, xL0 - 0.9, y_r2 - 1.2, (xL1 - xL0) + 1.8, (y_r1 + row_h) - y_r2 + 2.4,
          fc="#FFFDF8", ec=PAL["amb_md"], lw=0.80, ls="--", r=2.0, zorder=0)
    rrect(ax, xC0 - 0.9, y_r3 - 1.2, (xC1 - xC0) + 1.8, (y_r1 + row_h) - y_r3 + 2.4,
          fc="#F8FAFC", ec=PAL["border"], lw=0.95, ls="-", r=2.0, zorder=0)

    # -------------------------------------------------------------------------
    # REGION I PAIRS: Left (assay-specific) & Center (shared) — IDENTICAL INTERNALS!
    # -------------------------------------------------------------------------
    draw_identical_linear_card(
        ax, xL0, xL1, y_r1, row_h, "Concat", is_stack=False,
        card_ec=PAL["amber"], mod_fc=PAL["amb_lt"], mod_ec=PAL["amber"], mod_tc=PAL["amb_dk"],
        lam_badge=r"$\hat{\lambda}_{\mathrm{Concat}}$",
    )
    draw_identical_linear_card(
        ax, xL0, xL1, y_r2, row_h, "Stacking", is_stack=True,
        card_ec=PAL["amber"], mod_fc=PAL["amb_lt"], mod_ec=PAL["amber"], mod_tc=PAL["amb_dk"],
        lam_badge=r"$\hat{\lambda}_{\mathrm{Stacking}}$",
    )
    draw_identical_linear_card(
        ax, xC0, xC1, y_r1, row_h, "Concat", is_stack=False,
        card_ec=PAL["blue"], mod_fc=PAL["blue_lt"], mod_ec=PAL["blue"], mod_tc=PAL["blue_dk"],
        lam_badge=None,
    )
    draw_identical_linear_card(
        ax, xC0, xC1, y_r2, row_h, "Stacking", is_stack=True,
        card_ec=PAL["blue"], mod_fc=PAL["blue_lt"], mod_ec=PAL["blue"], mod_tc=PAL["blue_dk"],
        lam_badge=None,
    )

    # Row 3 Left open space: clean visual key
    rrect(ax, xL0, y_r3 + 1.0, xL1 - xL0, row_h - 2.0,
          fc="white", ec=PAL["border"], lw=0.80, ls=":", r=1.4, zorder=2)
    ax.text(xL0 + 3.0, y_r3 + 16.6, "Key",
            fontsize=7.4, fontweight="bold", color=PAL["ink"], ha="left", va="center", zorder=5)
    orth(ax, [(xL0 + 3.0, y_r3 + 11.2), (xL0 + 11.8, y_r3 + 11.2)],
         color=PAL["line"], lw=1.20, hw=1.05, hl=1.35, zorder=6)
    ax.text(xL0 + 13.8, y_r3 + 11.2, "Within-model flow",
            fontsize=6.8, color=PAL["slate"], ha="left", va="center", zorder=6)
    kx0, kx1, ky = xL0 + 3.8, xL0 + 11.0, y_r3 + 5.8
    ax.plot([kx0, kx1], [ky, ky], color=PAL["slate"], lw=1.35, zorder=6)
    for kp in (kx0, kx1):
        ax.add_patch(Circle((kp, ky), 0.95, fc="white", ec=PAL["slate"], lw=1.15, zorder=7))
    ax.text(xL0 + 13.8, ky, "Paired test-loss contrast",
            fontsize=6.8, color=PAL["slate"], ha="left", va="center", zorder=6)

    # -------------------------------------------------------------------------
    # Row 3 Center: Equal Averaging (Region II only, NO repeated 3000 pill!)
    # -------------------------------------------------------------------------
    rrect(ax, xC0, y_r3, xC1 - xC0, row_h, fc="white", ec=PAL["teal"], lw=1.20, r=1.6, zorder=3)
    ax.text(xC0 + 2.8, y_r3 + row_h - 3.4, "Equal Averaging",
            fontsize=8.0, fontweight="bold", color=PAL["ink"], ha="left", va="center", zorder=6)
    rrect(ax, xC0 + 2.0, y_r3 + 1.6, xC1 - xC0 - 4.0, 14.0,
          fc=PAL["bg_soft"], ec="#E2E8F0", lw=0.65, r=1.0, zorder=4)

    y_ea_mid = y_r3 + 8.6
    y_ea_top = y_ea_mid + 4.1
    y_ea_bot = y_ea_mid - 4.1
    x_ea_in = xC0 + 6.8
    x_ea_ridge = xC0 + 19.6
    x_ea_wgt = xC0 + 33.2
    x_ea_plus = xC0 + 42.8
    x_ea_out = xC1 - 3.6

    # Top branch: [s] ────▶ [× 1/2] ────┐ (90° down into (+))
    draw_s_glyph(ax, x_ea_in, y_ea_top, r=1.75, label=r"$s$", fs=7.2, zorder=7)
    orth(ax, [(x_ea_in + 1.9, y_ea_top), (x_ea_wgt - 4.0, y_ea_top)],
         color=PAL["blue"], lw=1.20, hw=1.00, hl=1.30, zorder=7)
    pill(ax, x_ea_wgt, y_ea_top, 7.8, 3.9, r"$\times\,1/2$",
         fc="white", ec=PAL["blue"], tc=PAL["blue_dk"], fs=7.0, bold=True, r=0.85, lw=0.90, zorder=9)
    orth(ax, [(x_ea_wgt + 3.9, y_ea_top), (x_ea_plus, y_ea_top), (x_ea_plus, y_ea_mid + 1.95)],
         color=PAL["blue"], lw=1.20, hw=1.00, hl=1.25, zorder=7)

    # Bottom branch: [m] ──▶ [Ridge: fit y] ──▶ [× 1/2] ────┘ (90° up into (+))
    draw_m_strip(ax, x_ea_in, y_ea_bot, w=6.8, h=2.7, zorder=7)
    orth(ax, [(x_ea_in + 3.6, y_ea_bot), (x_ea_ridge - 6.0, y_ea_bot)],
         color=PAL["teal"], lw=1.20, hw=1.00, hl=1.30, zorder=7)
    rrect(ax, x_ea_ridge - 5.9, y_ea_bot - 2.35, 11.8, 4.7,
          fc=PAL["teal_lt"], ec=PAL["teal"], lw=0.90, r=0.85, zorder=6)
    ax.text(x_ea_ridge, y_ea_bot + 1.0, "Ridge", fontsize=6.6, fontweight="bold",
            color=PAL["teal"], ha="center", va="center", zorder=7)
    ax.text(x_ea_ridge, y_ea_bot - 1.05, r"fit $y$", fontsize=6.5,
            color=PAL["slate"], ha="center", va="center", zorder=7)
    orth(ax, [(x_ea_ridge + 6.0, y_ea_bot), (x_ea_wgt - 4.0, y_ea_bot)],
         color=PAL["teal"], lw=1.20, hw=1.00, hl=1.30, zorder=7)
    pill(ax, x_ea_wgt, y_ea_bot, 7.8, 3.9, r"$\times\,1/2$",
         fc="white", ec=PAL["teal"], tc=PAL["teal"], fs=7.0, bold=True, r=0.85, lw=0.90, zorder=9)
    orth(ax, [(x_ea_wgt + 3.9, y_ea_bot), (x_ea_plus, y_ea_bot), (x_ea_plus, y_ea_mid - 1.95)],
         color=PAL["teal"], lw=1.20, hw=1.00, hl=1.25, zorder=7)

    draw_plus_node(ax, x_ea_plus, y_ea_mid, r=1.85, ec=PAL["ink"], zorder=10)
    orth(ax, [(x_ea_plus + 1.95, y_ea_mid), (x_ea_out - 1.8, y_ea_mid)],
         color=PAL["ink"], lw=1.20, hw=1.00, hl=1.30, zorder=8)
    ax.text(x_ea_out, y_ea_mid, r"$\tilde{y}$", fontsize=7.8, fontweight="bold",
            color=PAL["ink"], ha="center", va="center", zorder=7)

    # -------------------------------------------------------------------------
    # RIGHT COLUMN: Single GRiC anchor card (NO repeated 3000 pill, NO "Proposed")
    # -------------------------------------------------------------------------
    y_gric_bot = y_r3 + 2.2
    y_gric_top = y_r1 + row_h - 2.2
    h_gric = y_gric_top - y_gric_bot
    rrect(ax, xR0, y_gric_bot, xR1 - xR0, h_gric,
          fc=PAL["red_lt"], ec=PAL["red"], lw=1.45, r=2.0, zorder=3)

    ax.text(0.5 * (xR0 + xR1), y_gric_top - 4.2, "GRiC",
            fontsize=9.4, fontweight="bold", color=PAL["red_dk"], ha="center", va="center", zorder=6)
    ax.text(0.5 * (xR0 + xR1), y_gric_top - 8.4, "Unit-weight residual correction",
            fontsize=6.8, color=PAL["muted"], ha="center", va="center", zorder=6)

    gx0, gy0, gw, gh = xR0 + 2.0, y_gric_bot + 9.0, (xR1 - xR0) - 4.0, h_gric - 20.6
    rrect(ax, gx0, gy0, gw, gh, fc="white", ec=PAL["red_md"], lw=0.90, r=1.3, zorder=4)

    yg_mid = gy0 + gh * 0.50
    yg_s = yg_mid + 12.0
    yg_m = yg_mid - 12.0
    xg_in = gx0 + 4.3
    xg_ridge = gx0 + 15.0
    xg_wgt = gx0 + 25.4
    xg_plus = gx0 + 32.0
    xg_out = gx0 + gw - 1.6

    # Top branch: [s] ────▶ [× 1] ────┐ (90° down into (+))
    draw_s_glyph(ax, xg_in, yg_s, r=1.90, label=r"$s$", fs=7.1, zorder=7)
    ax.text(xg_in, yg_s - 3.6, "Frozen", fontsize=6.5, color=PAL["blue"],
            ha="center", va="center", zorder=7)
    orth(ax, [(xg_in + 2.05, yg_s), (xg_wgt - 3.0, yg_s)],
         color=PAL["blue"], lw=1.25, hw=1.05, hl=1.35, zorder=7)
    pill(ax, xg_wgt, yg_s, 5.8, 3.8, r"$\times\,1$",
         fc="white", ec=PAL["blue"], tc=PAL["blue_dk"], fs=6.8, bold=True, r=0.85, lw=0.90, zorder=9)
    orth(ax, [(xg_wgt + 2.95, yg_s), (xg_plus, yg_s), (xg_plus, yg_mid + 2.05)],
         color=PAL["blue"], lw=1.25, hw=1.05, hl=1.35, zorder=7)

    # Bottom branch: [m] ──▶ [Ridge fit y − s] ──▶ [× 1] ────┘ (90° up into (+))
    draw_m_strip(ax, xg_in, yg_m, w=6.2, h=2.9, zorder=7)
    ax.text(xg_in, yg_m - 3.3, r"$\mathbf{m}$", fontsize=6.8, fontweight="bold",
            color=PAL["ink"], ha="center", va="center", zorder=7)
    orth(ax, [(xg_in + 3.3, yg_m), (xg_ridge - 5.4, yg_m)],
         color=PAL["red"], lw=1.25, hw=1.00, hl=1.25, zorder=7)
    rrect(ax, xg_ridge - 5.3, yg_m - 3.7, 10.6, 7.4,
          fc=PAL["red_lt"], ec=PAL["red"], lw=0.95, r=0.95, zorder=6)
    ax.text(xg_ridge, yg_m + 1.4, "Ridge", fontsize=7.0, fontweight="bold",
            color=PAL["red_dk"], ha="center", va="center", zorder=7)
    ax.text(xg_ridge, yg_m - 1.5, r"fit $y - s$", fontsize=6.6,
            color=PAL["red"], ha="center", va="center", zorder=7)
    orth(ax, [(xg_ridge + 5.4, yg_m), (xg_wgt - 3.0, yg_m)],
         color=PAL["red"], lw=1.25, hw=1.00, hl=1.25, zorder=7)
    pill(ax, xg_wgt, yg_m, 5.8, 3.8, r"$\times\,1$",
         fc="white", ec=PAL["red"], tc=PAL["red_dk"], fs=6.8, bold=True, r=0.85, lw=0.90, zorder=9)
    orth(ax, [(xg_wgt + 2.95, yg_m), (xg_plus, yg_m), (xg_plus, yg_mid - 2.05)],
         color=PAL["red"], lw=1.25, hw=1.05, hl=1.35, zorder=7)
    ax.text(xg_plus - 2.8, yg_m + 5.4, r"$\hat{r}_m$", fontsize=7.0, fontweight="bold",
            color=PAL["red_dk"], ha="center", va="center", zorder=8)

    draw_plus_node(ax, xg_plus, yg_mid, r=1.95, ec=PAL["ink"], zorder=10)
    orth(ax, [(xg_plus + 2.05, yg_mid), (xg_out - 1.55, yg_mid)],
         color=PAL["ink"], lw=1.20, hw=0.95, hl=1.20, zorder=8)
    ax.text(xg_out, yg_mid, r"$\tilde{y}$", fontsize=7.8, fontweight="bold",
            color=PAL["ink"], ha="center", va="center", zorder=7)

    ax.text(0.5 * (xR0 + xR1), y_gric_bot + 4.5, r"$\tilde{y}_{\mathrm{GRiC}} = s + \hat{r}_m$",
            fontsize=8.0, fontweight="bold", color=PAL["red_dk"], ha="center", va="center", zorder=7)

    # =========================================================================
    # 4. FIVE EXACT SYMMETRIC TEST-LOSS COMPARISON CONNECTORS (NO ARROWHEADS!)
    # =========================================================================
    draw_comparison_link(ax, xL1, xC0, cy1, color=PAL["amb_dk"],
                         badge_fc=PAL["amb_lt"], badge_ec=PAL["amber"], badge_txt=r"$\Delta L_{\mathrm{I}}$")
    draw_comparison_link(ax, xL1, xC0, cy2, color=PAL["amb_dk"],
                         badge_fc=PAL["amb_lt"], badge_ec=PAL["amber"], badge_txt=r"$\Delta L_{\mathrm{I}}$")

    draw_comparison_link(ax, xC1, xR0, cy1, color=PAL["blue_dk"],
                         badge_fc=PAL["blue_lt"], badge_ec=PAL["blue"], badge_txt=r"$\Delta L_{\mathrm{II}}$")
    draw_comparison_link(ax, xC1, xR0, cy2, color=PAL["blue_dk"],
                         badge_fc=PAL["blue_lt"], badge_ec=PAL["blue"], badge_txt=r"$\Delta L_{\mathrm{II}}$")
    draw_comparison_link(ax, xC1, xR0, cy3, color=PAL["blue_dk"],
                         badge_fc=PAL["blue_lt"], badge_ec=PAL["blue"], badge_txt=r"$\Delta L_{\mathrm{II}}$")

    sizes = [t.get_fontsize() for t in ax.texts]
    print(f"Figure 2 text count={len(sizes)}, min_font={min(sizes):.2f} pt, max_font={max(sizes):.2f} pt")
    assert min(sizes) >= 6.5, f"Font floor violated: {min(sizes):.2f} pt < 6.5 pt"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = OUT_DIR / "Figure2.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(out_pdf)


if __name__ == "__main__":
    main()
