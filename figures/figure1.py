#!/usr/bin/env python3
"""Render Figure 1 as a vector PDF from the accompanying inputs."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon, Arc
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor

OUT_DIR = Path(__file__).resolve().parent

SMILES_MOL1 = "O=Cc1ccc(Cl)cc1"
SMILES_MOL2 = "CC1=CC(C=C)=CC=C1"
SMILES_DICLO = "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl"

PAL = {
    "ink":      "#1E293B",
    "muted":    "#5A6B7C",
    "line":     "#334155",
    "border":   "#CBD5E1",
    "bg_soft":  "#F8FAFC",
    "blue":     "#1D5B8C",
    "blue_lt":  "#EBF3FA",
    "blue_md":  "#93C0E2",
    "red":      "#C4452B",
    "red_lt":   "#FDF1EE",
    "red_md":   "#E89B8B",
    "teal":     "#147A74",
    "amber":    "#C47D18",
    "purple":   "#6D4C8A",
    "green_cl": "#15803D",
    "red_o":    "#DC2626",
    "blue_n":   "#2563EB",
}


def _rdkit_coords(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.Compute2DCoords(mol)
    Chem.Kekulize(mol)
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())], dtype=float)
    return mol, pts


def _fit_pts(raw: np.ndarray, cx: float, cy: float, w: float, h: float, pad: float = 0.10):
    xmin, ymin = raw.min(axis=0)
    xmax, ymax = raw.max(axis=0)
    rw = max(xmax - xmin, 1e-6)
    rh = max(ymax - ymin, 1e-6)
    scale = min((w * (1.0 - 2.0 * pad)) / rw, (h * (1.0 - 2.0 * pad)) / rh)
    mid = np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax)])
    pts = (raw - mid) * scale + np.array([cx, cy])
    return pts, scale


def rrect(ax, x, y, w, h, fc="white", ec=PAL["border"], lw=1.0, ls="-", r=0.80, alpha=1.0, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def pill(ax, cx, cy, w, h, text, fc, ec, tc, fs=6.5, bold=True, r=0.60, lw=0.80, zorder=8):
    rrect(ax, cx - w / 2, cy - h / 2, w, h, fc=fc, ec=ec, lw=lw, r=r, zorder=zorder)
    ax.text(cx, cy, text, fontsize=fs, fontweight="bold" if bold else "normal",
            color=tc, ha="center", va="center", zorder=zorder + 1)


def orth(ax, pts, color=PAL["line"], lw=1.30, ls="-", arrow=False, hw=0.78, hl=1.0, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if arrow and len(pts) >= 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=zorder)
        x0, y0 = pts[-2]
        x1, y1 = pts[-1]
        dx, dy = x1 - x0, y1 - y0
        L = (dx * dx + dy * dy) ** 0.5
        if L > 1e-6:
            ux, uy = dx / L, dy / L
            bx, by = x1 - ux * hl, y1 - uy * hl
            ax.plot([x0, bx], [y0, by], color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=zorder)
            px, py = -uy * (hw * 0.52), ux * (hw * 0.52)
            ax.add_patch(Polygon([(x1, y1), (bx + px, by + py), (bx - px, by - py)],
                                 closed=True, facecolor=color, edgecolor=color, lw=0.51, zorder=zorder + 1))
    else:
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)


def draw_padlock(ax, cx, cy, w=1.18, h=0.98, color=PAL["blue"], zorder=12):
    ax.add_patch(Arc((cx, cy + h * 0.30), w * 0.62, h * 0.85, angle=0, theta1=0, theta2=180,
                     color=color, lw=1.25, zorder=zorder))
    rrect(ax, cx - w / 2, cy - h * 0.50, w, h * 0.84, fc=color, ec=color, lw=0.51, r=0.22, zorder=zorder + 1)
    ax.add_patch(Circle((cx, cy - h * 0.14), w * 0.13, fc="white", ec="none", zorder=zorder + 2))


def draw_mol_2d(ax, cx, cy, w, h, smiles=SMILES_MOL1, lw=0.75, fs=6.5, zorder=7):
    mol, raw = _rdkit_coords(smiles)
    pts, scale = _fit_pts(raw, cx, cy, w, h, pad=0.10)
    rings = mol.GetRingInfo().AtomRings()
    rcenters = [pts[list(r)].mean(axis=0) for r in rings]
    dsep = 0.34 * scale
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        p1, p2 = pts[i], pts[j]
        v = p2 - p1
        L = np.linalg.norm(v)
        if L < 1e-6:
            continue
        u = v / L
        n = np.array([-u[1], u[0]])
        if str(bond.GetBondType()) == "DOUBLE":
            rc = next((c for r, c in zip(rings, rcenters) if i in r and j in r), None)
            # Align terminal double bonds with their attached carbon skeleton.
            for site, other in [(i, j), (j, i)]:
                atom = mol.GetAtomWithIdx(site)
                if rc is None and atom.GetDegree() == 2:
                    k = next(nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetIdx() != other)
                    rc = pts[k]
            if rc is not None:
                if np.dot(n, rc - 0.5 * (p1 + p2)) < 0:
                    n = -n
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=PAL["ink"], lw=lw, solid_capstyle="round", zorder=zorder)
                q1, q2 = p1 + n * dsep, p2 + n * dsep
                if mol.GetAtomWithIdx(i).GetDegree() > 1:
                    q1 += u * 0.17 * L
                if mol.GetAtomWithIdx(j).GetDegree() > 1:
                    q2 -= u * 0.17 * L
                ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color=PAL["ink"], lw=lw * 0.85, solid_capstyle="butt", zorder=zorder)
            else:
                off = 0.55 * dsep * n
                ax.plot([p1[0] + off[0], p2[0] + off[0]], [p1[1] + off[1], p2[1] + off[1]], color=PAL["ink"], lw=lw, solid_capstyle="round", zorder=zorder)
                ax.plot([p1[0] - off[0], p2[0] - off[0]], [p1[1] - off[1], p2[1] - off[1]], color=PAL["ink"], lw=lw, solid_capstyle="round", zorder=zorder)
        else:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=PAL["ink"], lw=lw, solid_capstyle="round", zorder=zorder)
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym == "C":
            continue
        px, py = pts[atom.GetIdx()]
        if sym == "Cl" and smiles == SMILES_DICLO:
            py += 0.5 * np.sign(py - cy)
        col = {"O": PAL["red_o"], "Cl": PAL["green_cl"], "N": PAL["blue_n"]}.get(sym, PAL["ink"])
        if atom.GetTotalNumHs() and sym == "O":
            sym = "HO"
            px -= 0.52
        if atom.GetTotalNumHs() and sym == "N":
            ax.text(px, py - 1.16, "H", color=col, fontsize=fs, fontweight="bold",
                    ha="center", va="center", zorder=zorder + 2)
        ax.text(px, py, sym, color=col, fontsize=fs, fontweight="bold", ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.08), zorder=zorder + 2)


def draw_airy_graph(ax, cx, cy, w, h, halo=True, zorder=7):
    rel_nodes = [
        (-0.42,  0.14, "c"),
        (-0.20,  0.42, "n"),
        ( 0.08,  0.34, "c"),
        ( 0.14, -0.05, "c"),
        (-0.14, -0.32, "o"),
        ( 0.42,  0.22, "c"),
        ( 0.40, -0.30, "cl"),
    ]
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (2, 5), (3, 6)]
    pts = [(cx + rx * w, cy + ry * h) for rx, ry, _ in rel_nodes]
    if halo:
        ax.add_patch(Circle(pts[2], min(w, h) * 0.25, fc=PAL["blue_lt"], ec=PAL["blue_md"],
                            ls="--", lw=0.75, alpha=0.80, zorder=zorder - 2))
        ax.add_patch(Circle(pts[2], min(w, h) * 0.40, fc="none", ec=PAL["blue_md"],
                            ls="--", lw=0.65, alpha=0.65, zorder=zorder - 1))
    for i, j in edges:
        ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]],
                color=PAL["blue"], lw=1.10, alpha=0.90, zorder=zorder)
    for idx, (_, _, kind) in enumerate(rel_nodes):
        fc = {"o": PAL["red_o"], "cl": PAL["green_cl"], "n": PAL["blue_n"]}.get(kind, "#DCEBF7")
        ec = "white" if kind != "c" else PAL["blue"]
        ax.add_patch(Circle(pts[idx], 0.42, fc=fc, ec=ec, lw=0.75, zorder=zorder + 2))


def draw_named_features(ax, cx, cy, w, h, n_rows=3, sub_txt="Fixed features (2738 raw)", zorder=7):
    x0, y0 = cx - w / 2, cy - h / 2
    bk = 0.55
    ax.plot([x0 + bk, x0, x0, x0 + bk], [y0, y0, y0 + h, y0 + h], color=PAL["ink"], lw=1.25, zorder=zorder + 2)
    ax.plot([x0 + w - bk, x0 + w, x0 + w, x0 + w - bk], [y0, y0, y0 + h, y0 + h], color=PAL["ink"], lw=1.25, zorder=zorder + 2)

    names = ["ECFP", "MACCS", "Avalon", "ErG", "RDKit"]
    cols = [PAL["red"], PAL["amber"], PAL["purple"], PAL["teal"], PAL["blue"]]
    gap = 0.72
    inner_x = x0 + bk + 0.35
    inner_w = w - 2 * bk - 0.70
    weights = [0.95, 1.15, 1.18, 0.80, 0.92]
    unit_w = (inner_w - 4 * gap) / sum(weights)
    bws = [unit_w * wt for wt in weights]
    row_h = (h - 0.85 - (n_rows - 1) * 0.45) / n_rows

    rng = np.random.default_rng(7)
    cur_x = inner_x
    for k, (nm, col, bw) in enumerate(zip(names, cols, bws)):
        bx = cur_x
        cur_x += bw + gap
        ax.text(bx + bw / 2, y0 + h + 0.90, nm, fontsize=6.5, fontweight="bold",
                color=PAL["ink"], ha="center", va="bottom", zorder=zorder + 3)
        for r in range(n_rows):
            ry = y0 + 0.42 + (n_rows - 1 - r) * (row_h + 0.45)
            if k < 3:
                n_bits = 5
                sub_w = bw / n_bits
                for b in range(n_bits):
                    on = rng.random() > 0.25
                    ax.add_patch(Rectangle((bx + b * sub_w, ry), sub_w * 0.78, row_h,
                                           fc=col if on else "#F1F5F9", ec="none",
                                           alpha=0.88 if on else 0.7, zorder=zorder))
            else:
                n_bars = 4
                sub_w = bw / n_bars
                for b in range(n_bars):
                    bh = row_h * (0.28 + 0.70 * rng.random())
                    ax.add_patch(Rectangle((bx + b * sub_w, ry), sub_w * 0.78, bh,
                                           fc=col, ec="none", alpha=0.88, zorder=zorder))
    ax.text(cx, y0 - 1.35, sub_txt, fontsize=6.7, fontweight="bold", color=PAL["red"],
            ha="center", va="top", zorder=zorder + 3)


def draw_gnn_trapezoid_authentic(ax, x0, y0, w, h, title="Frozen Stage-1 GNN",
                                 sub_txt=r"$1\times$ fit $\cdot$ scalar $s$ only", zorder=4):
    sh = h * 0.14
    poly = Polygon([(x0, y0), (x0 + w, y0 + sh), (x0 + w, y0 + h - sh), (x0, y0 + h)],
                   closed=True, fc=PAL["blue_lt"], ec=PAL["blue"], lw=1.30, zorder=zorder)
    ax.add_patch(poly)
    ax.text(x0 + w * 0.40, y0 + h + 1.50, title, fontsize=7.0, fontweight="bold",
            color=PAL["blue"], ha="center", va="center", zorder=zorder + 4)
    draw_padlock(ax, x0 + w * 0.95, y0 + h + 1.50, w=1.15, h=0.95, color=PAL["blue"], zorder=zorder + 5)

    cy = y0 + h * 0.50
    gx = x0 + w * 0.25
    pts = [
        (gx - 2.1, cy + 1.10),
        (gx - 0.1, cy + 1.70),
        (gx + 1.8, cy + 0.55),
        (gx + 0.7, cy - 1.35),
        (gx - 1.6, cy - 1.05),
    ]
    center = (gx - 0.1, cy + 0.15)
    for px, py in pts:
        ax.plot([px, center[0]], [py, center[1]], color=PAL["blue"], lw=0.80, alpha=0.72, zorder=zorder + 1)
        dx, dy = center[0] - px, center[1] - py
        L = np.hypot(dx, dy) + 1e-6
        ax.annotate("", xy=(center[0] - 0.42 * dx / L, center[1] - 0.42 * dy / L),
                    xytext=(px + 0.45 * dx, py + 0.45 * dy),
                    arrowprops=dict(arrowstyle="-|>", color=PAL["amber"], lw=0.80, mutation_scale=5.2),
                    zorder=zorder + 3)
        ax.add_patch(Circle((px, py), 0.34, fc="white", ec=PAL["blue"], lw=0.75, zorder=zorder + 4))
    ax.add_patch(Circle(center, 0.48, fc=PAL["blue_md"], ec=PAL["blue"], lw=0.95, zorder=zorder + 5))

    hx = x0 + w * 0.58
    ax.annotate("", xy=(hx - 0.95, cy), xytext=(gx + 2.15, cy),
                arrowprops=dict(arrowstyle="-|>", color=PAL["blue"], lw=1.0, mutation_scale=6.0), zorder=zorder + 4)
    rrect(ax, hx - 0.80, cy - 1.35, 1.6, 2.8, fc="white", ec=PAL["blue"], lw=0.80, ls="--", r=0.30, zorder=zorder + 3)
    for dy in [-0.78, 0.05, 0.88]:
        rrect(ax, hx - 0.48, cy + dy - 0.25, 0.96, 0.50, fc=PAL["blue_md"], ec=PAL["blue"], lw=0.51, r=0.12, zorder=zorder + 4)
    ax.text(hx, cy - 2.22, r"$\mathbf{h}$", fontsize=6.5, fontweight="bold", color=PAL["muted"], ha="center", va="center", zorder=zorder + 5)

    sx = x0 + w * 0.84
    ax.annotate("", xy=(sx - 1.15, cy), xytext=(hx + 0.90, cy),
                arrowprops=dict(arrowstyle="-|>", color=PAL["blue"], lw=1.0, mutation_scale=6.0), zorder=zorder + 4)
    ax.add_patch(Circle((sx, cy), 1.10, fc=PAL["blue"], ec="white", lw=0.80, zorder=zorder + 5))
    ax.text(sx, cy, r"$s$", fontsize=7.0, fontweight="bold", color="white", ha="center", va="center", zorder=zorder + 6)

    if sub_txt:
        ax.text(x0 + w * 0.50, y0 - 1.45, sub_txt, fontsize=6.6, fontweight="bold",
                color=PAL["muted"], ha="center", va="center", zorder=zorder + 5)


def draw_ridge_box(ax, x0, y0, w, h, title, sub_txt, zorder=4):
    rrect(ax, x0, y0, w, h, fc=PAL["red_lt"], ec=PAL["red"], lw=1.25, r=0.80, zorder=zorder)
    ax.text(x0 + w * 0.50, y0 + h + 1.45, title, fontsize=7.0, fontweight="bold",
            color=PAL["red"], ha="center", va="center", zorder=zorder + 4)

    cy = y0 + h * 0.50
    wx = x0 + 2.8
    cols = [PAL["red"], PAL["amber"], PAL["purple"], PAL["teal"], PAL["blue"]]
    sh = h * 0.13
    tot = 5 * sh
    sy0 = cy - tot / 2
    for k, c in enumerate(cols):
        rrect(ax, wx - 1.25, sy0 + (4 - k) * sh, 2.5, sh * 0.88, fc=c, ec="white", lw=0.51, r=0.14, zorder=zorder + 2)

    sig_x = x0 + w * 0.53
    for k in range(5):
        py = sy0 + (4 - k) * sh + sh * 0.44
        ax.plot([wx + 1.25, sig_x - 1.15], [py, cy], color=PAL["red_md"], lw=0.85, zorder=zorder + 1)
    ax.add_patch(Circle((sig_x, cy), 1.35, fc=PAL["red"], ec="white", lw=0.80, zorder=zorder + 4))
    ax.text(sig_x, cy, r"$\Sigma$", fontsize=7.4, fontweight="bold", color="white", ha="center", va="center", zorder=zorder + 5)
    ax.text(0.5 * (wx + 1.25 + sig_x - 1.15), cy + 2.20, r"$\hat{\mathbf{w}},\,\hat{b}$",
            fontsize=6.5, fontweight="bold", color=PAL["red"], ha="center", va="center", zorder=zorder + 5)

    ax.text(sig_x + 4.6, cy, r"$g(\mathbf{m})$", fontsize=6.5, fontweight="bold",
            color=PAL["red"], ha="center", va="center", zorder=zorder + 5)

    ax.text(x0 + w * 0.50, y0 - 1.45, sub_txt, fontsize=6.6, fontweight="bold",
            color=PAL["muted"], ha="center", va="center", zorder=zorder + 5)


def draw_residual_panel(ax, x0, y0, w, h, zorder=3):
    rrect(ax, x0, y0, w, h, fc="#F8FAFC", ec="#CBD5E1", lw=1.0, r=0.85, zorder=zorder)
    ax.text(x0 + w / 2, y0 + h + 1.45, r"IS residual  $\mathbf{r} = \mathbf{y} - \mathbf{s} \in \mathbb{R}^n$",
            fontsize=7.2, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=zorder + 4)

    cols_y = ["#64748B", "#475569", "#94A3B8", "#475569", "#64748B", "#94A3B8"]
    cols_s = ["#2563EB", "#3B82F6", "#60A5FA", "#1D5B8C", "#60A5FA", "#3B82F6"]
    cols_r = [PAL["red"], PAL["blue"], "#E89B8B", "#60A5FA", "#E89B8B", "#93C0E2"]
    xs_vec = [x0 + 3.6, x0 + 11.2, x0 + 19.2]
    top_lbls = [r"$\mathbf{y}$", r"$\mathbf{s}$", r"$\mathbf{r}$"]
    bot_lbls = ["True", "Stage-1", "Residual"]
    col_lists = [cols_y, cols_s, cols_r]

    bw, bh = 2.6, 6.2
    by0 = y0 + 2.65
    seg_h = bh / 6.0
    for vx, tl, bl, clist in zip(xs_vec, top_lbls, bot_lbls, col_lists):
        ax.text(vx, by0 + bh + 1.05, tl, fontsize=7.0, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=zorder + 4)
        for k, c in enumerate(clist):
            ax.add_patch(Rectangle((vx - bw / 2, by0 + (5 - k) * seg_h), bw, seg_h,
                                   fc=c, ec="white", lw=0.51, zorder=zorder + 2))
        ax.add_patch(Rectangle((vx - bw / 2, by0), bw, bh, fc="none", ec=PAL["ink"], lw=0.90, zorder=zorder + 3))
        ax.text(vx, y0 + 1.15, bl, fontsize=6.5, fontweight="bold", color=PAL["muted"], ha="center", va="center", zorder=zorder + 4)

    ax.text(0.5 * (xs_vec[0] + xs_vec[1]), by0 + bh / 2, "\u2212", fontsize=10.0, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=zorder + 4)
    ax.text(0.5 * (xs_vec[1] + xs_vec[2]), by0 + bh / 2, "=", fontsize=9.5, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=zorder + 4)
    ax.text(xs_vec[2] + 1.9, by0 + bh - 0.60, "+0.83", fontsize=6.5, fontweight="bold", color=PAL["red"], ha="left", va="center", zorder=zorder + 4)
    ax.text(xs_vec[2] + 1.9, by0 + bh - 2.15, "\u22121.03", fontsize=6.5, fontweight="bold", color=PAL["blue"], ha="left", va="center", zorder=zorder + 4)
    ax.text(xs_vec[2] + 3.0, by0 + 1.7, r"$\vdots$", fontsize=7.8, fontweight="bold", color=PAL["muted"], ha="center", va="center", zorder=zorder + 4)


def draw_task_domain_map(ax, x0, y0, w, h, zorder=4):
    rrect(ax, x0, y0, w, h, fc="white", ec=PAL["ink"], lw=1.15, r=0.85, zorder=zorder)
    ax.text(x0 + w / 2, y0 + h - 1.40, "Output Map", fontsize=7.2, fontweight="bold",
            color=PAL["ink"], ha="center", va="center", zorder=zorder + 4)

    rx0, ry0, rw, rh = x0 + 0.9, y0 + h * 0.505, w - 1.8, h * 0.375
    rrect(ax, rx0, ry0, rw, rh, fc=PAL["bg_soft"], ec="#E2E8F0", lw=0.75, r=0.45, zorder=zorder + 1)
    ax.text(rx0 + 0.45, ry0 + rh - 1.25, r"Reg.: $\hat{y} = \tilde{y}$ (id.)",
            fontsize=6.5, fontweight="bold", color=PAL["blue"], ha="left", va="center", zorder=zorder + 5)
    px0, px1 = rx0 + 3.0, rx0 + rw - 2.8
    py0, py1 = ry0 + 1.00, ry0 + rh - 2.45
    ax.plot([px0, px1], [0.5 * (py0 + py1), 0.5 * (py0 + py1)], color="#CBD5E1", lw=0.70, zorder=zorder + 2)
    ax.plot([0.5 * (px0 + px1), 0.5 * (px0 + px1)], [py0, py1], color="#CBD5E1", lw=0.70, zorder=zorder + 2)
    ax.plot([px0 + 1.3, px1 - 1.6], [py0 + 0.30, py1 - 0.55], color=PAL["blue"], lw=1.55, zorder=zorder + 4)
    ax.text(px1 - 0.2, py1 - 0.30, r"$+\infty$", fontsize=6.5, color=PAL["blue"], fontweight="bold", ha="center", zorder=zorder + 5)
    ax.text(px0 - 1.1, py0 + 0.15, r"$-\infty$", fontsize=6.5, color=PAL["blue"], fontweight="bold", ha="center", zorder=zorder + 5)

    cx0, cy0, cw, ch = x0 + 0.9, y0 + 0.90, w - 1.8, h * 0.435
    rrect(ax, cx0, cy0, cw, ch, fc=PAL["red_lt"], ec=PAL["red_md"], lw=0.75, r=0.45, zorder=zorder + 1)
    ax.text(cx0 + 0.55, cy0 + ch - 1.25, r"Clf.: clip $[\varepsilon,\, 1{-}\varepsilon]$",
            fontsize=6.5, fontweight="bold", color=PAL["red"], ha="left", va="center", zorder=zorder + 5)
    qx0, qx1 = cx0 + 5.2, cx0 + cw - 0.9
    qy_lo, qy_hi = cy0 + 2.05, cy0 + ch - 2.65
    ax.add_patch(Rectangle((qx0, qy_lo), qx1 - qx0, qy_hi - qy_lo,
                           fc="white", ec="none", alpha=0.88, zorder=zorder + 2))
    ax.plot([qx0, qx1], [qy_hi, qy_hi], color="#64748B", lw=0.70, ls="--", zorder=zorder + 3)
    ax.plot([qx0, qx1], [qy_lo, qy_lo], color="#64748B", lw=0.70, ls="--", zorder=zorder + 3)
    k_l = qx0 + (qx1 - qx0) * 0.28
    k_r = qx0 + (qx1 - qx0) * 0.72
    ax.plot([qx0 + 0.2, k_l, k_r, qx1 - 0.2], [qy_lo, qy_lo, qy_hi, qy_hi],
            color=PAL["red"], lw=1.60, solid_joinstyle="miter", zorder=zorder + 4)
    ax.text(qx0 - 0.35, qy_hi, r"$1{-}\varepsilon$", fontsize=6.5, fontweight="bold", color=PAL["ink"], ha="right", va="center", zorder=zorder + 5)
    ax.text(qx0 - 0.40, qy_lo, r"$\varepsilon$", fontsize=6.5, fontweight="bold", color=PAL["ink"], ha="right", va="center", zorder=zorder + 5)
    ax.text(qx1 - 0.2, qy_lo + 0.55, r"$\varepsilon=10^{-6}$", fontsize=6.5, color=PAL["muted"], ha="right", va="bottom", zorder=zorder + 5)
    ax.text(k_l, qy_lo - 0.35, "0", fontsize=6.5, color=PAL["muted"], ha="center", va="top", zorder=zorder + 5)
    ax.text(k_r, qy_lo - 0.35, "1", fontsize=6.5, color=PAL["muted"], ha="center", va="top", zorder=zorder + 5)


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": True,
    })
    W_mm, H_mm = 1.6 * 99.2, 1.6 * 68.85
    fig = plt.figure(figsize=(W_mm / 25.4, H_mm / 25.4), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.4, 99.6)
    ax.set_ylim(2.7, 71.55)
    ax.axis("off")

    x_in = 7.3
    x_rep = 28.8

    # Panel a
    ax.text(1.2, 69.8, "a", fontsize=10.5, fontweight="bold", color=PAL["ink"], va="center", zorder=8)
    ax.text(3.6, 69.8, "Offline closed-form ridge fit to in-sample residual vector",
            fontsize=8.3, fontweight="bold", color=PAL["ink"], va="center", zorder=8)

    y_ag, y_am = 59.8, 45.2

    draw_mol_2d(ax, x_in, 60.4, 10.6, 6.2, smiles=SMILES_MOL1, lw=0.75, fs=6.5)
    draw_mol_2d(ax, x_in, 51.0, 10.0, 5.6, smiles=SMILES_MOL2, lw=0.75, fs=6.5)
    ax.text(x_in, 45.2, r"$\vdots$", fontsize=7.5, fontweight="bold", color=PAL["muted"], ha="center", va="center", zorder=8)
    ax.text(x_in, 42.2, r"$n$ training pairs", fontsize=6.6, fontweight="bold",
            color=PAL["muted"], ha="center", va="center", zorder=8)

    orth(ax, [(13.0, 54.0), (13.8, 54.0), (13.8, y_ag), (21.6, y_ag)], color=PAL["line"], arrow=True)
    orth(ax, [(13.8, 54.0), (13.8, y_am), (15.0, y_am)], color=PAL["line"], arrow=True)

    ax.text(x_rep, y_ag + 6.0, r"Graphs $\{G_i\}_{i=1}^n$", fontsize=7.0, fontweight="bold",
            color=PAL["blue"], ha="center", va="center", zorder=8)
    draw_airy_graph(ax, x_rep, y_ag, 11.4, 7.0, halo=True)
    draw_named_features(ax, x_rep, y_am, 27.2, 5.4, n_rows=3,
                        sub_txt="Fixed features (2738 raw)")

    orth(ax, [(36.2, y_ag), (44.0, y_ag)], color=PAL["blue"], arrow=True)
    draw_gnn_trapezoid_authentic(ax, 44.2, y_ag - 4.0, 19.0, 8.0,
                                 title="Frozen Stage-1 GNN",
                                 sub_txt=r"1$\times$ fit $\cdot$ scalar $s$ only")

    orth(ax, [(42.6, y_am), (44.0, y_am)], color=PAL["red"], arrow=True)
    draw_ridge_box(ax, 44.2, y_am - 3.8, 19.0, 7.6,
                   title="Stage-2 Ridge", sub_txt=r"Shared $\lambda_0=3000$")

    orth(ax, [(63.2, y_ag), (68.0, y_ag)], color=PAL["blue"], arrow=True)
    ax.text(65.6, y_ag + 1.45, r"$\mathbf{s}$", fontsize=7.2, fontweight="bold", color=PAL["blue"], ha="center", zorder=8)
    draw_residual_panel(ax, 68.4, 53.2, 30.4, 11.4)

    orth(ax, [(86.4, 53.2), (86.4, y_am), (63.6, y_am)], color=PAL["red"], ls="--", lw=1.40, arrow=True)
    ax.text(76.4, y_am - 2.15, r"Fit $\mathbf{M}\hat{\mathbf{w}}+\hat{b}\approx \mathbf{r}$ (closed-form)",
            fontsize=6.6, fontweight="bold", color=PAL["red"], ha="center", va="center", zorder=8)

    # Divider
    ax.plot([1.2, 98.8], [36.8, 36.8], color="#CBD5E1", lw=1.20, ls="--", zorder=2)
    pill(ax, 50.0, 36.8, 52.0, 3.2, r"$\downarrow$  reuse frozen Stage-1 GNN & fitted Ridge ($\hat{\mathbf{w}},\, \hat{b}$)  $\downarrow$",
         "#F8FAFC", "#94A3B8", PAL["muted"], fs=6.7, r=0.70, zorder=8)

    # Panel b
    ax.text(1.2, 32.8, "b", fontsize=10.5, fontweight="bold", color=PAL["ink"], va="center", zorder=8)
    ax.text(3.6, 32.8, "Test-time parallel inference & task-domain output map",
            fontsize=8.3, fontweight="bold", color=PAL["ink"], va="center", zorder=8)

    y_bg, y_bm = 23.6, 9.8
    ymid = 0.5 * (y_bg + y_bm)

    draw_mol_2d(ax, x_in - 0.10, 18.2, 12.9, 10.4, smiles=SMILES_DICLO, lw=0.70, fs=6.5)
    ax.text(x_in, 11.2, "Test mol.", fontsize=6.7, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=8)
    ax.text(x_in, 8.3, r"$(G_{\mathrm{te}},\, \mathbf{m}_{\mathrm{te}})$", fontsize=6.6, color=PAL["muted"], ha="center", va="center", zorder=8)

    orth(ax, [(13.0, 18.2), (13.8, 18.2), (13.8, y_bg), (21.6, y_bg)], color=PAL["line"], arrow=True)
    orth(ax, [(13.8, 18.2), (13.8, y_bm), (15.0, y_bm)], color=PAL["line"], arrow=True)

    ax.text(x_rep, y_bg + 5.8, r"Test graph $G_{\mathrm{te}}$", fontsize=7.0, fontweight="bold",
            color=PAL["blue"], ha="center", va="center", zorder=8)
    draw_airy_graph(ax, x_rep, y_bg, 11.2, 6.8, halo=True)
    draw_named_features(ax, x_rep, y_bm, 27.2, 3.2, n_rows=1,
                        sub_txt=r"Fixed $\mathbf{m}_{\mathrm{te}}$ (2738 raw)")

    orth(ax, [(36.2, y_bg), (44.0, y_bg)], color=PAL["blue"], arrow=True)
    draw_gnn_trapezoid_authentic(ax, 44.2, y_bg - 3.9, 19.0, 7.8,
                                 title="Frozen Stage-1 GNN", sub_txt="Black-box eval")

    orth(ax, [(42.6, y_bm), (44.0, y_bm)], color=PAL["red"], arrow=True)
    draw_ridge_box(ax, 44.2, y_bm - 3.7, 19.0, 7.4,
                   title="Fitted Stage-2 Ridge", sub_txt=r"$g(\mathbf{m}_{\mathrm{te}}) = \hat{\mathbf{w}}^\top\mathbf{m}_{\mathrm{te}} + \hat{b}$")

    orth(ax, [(63.2, y_bg), (64.8, y_bg)], color=PAL["blue"], arrow=True, hw=0.62, hl=0.78)
    pill(ax, 67.6, y_bg, 5.4, 3.1, r"$s_{\mathrm{te}}$", PAL["blue_lt"], PAL["blue"], PAL["blue"], fs=6.8, r=0.55)
    ax.text(67.6, y_bg + 2.8, "Stage-1", fontsize=6.5, fontweight="bold", color=PAL["blue"], ha="center", zorder=8)

    orth(ax, [(63.2, y_bm), (64.4, y_bm)], color=PAL["red"], arrow=True, hw=0.62, hl=0.78)
    pill(ax, 67.6, y_bm, 6.2, 3.1, r"$g(\mathbf{m}_{\mathrm{te}})$", PAL["red_lt"], PAL["red"], PAL["red"], fs=6.5, r=0.55)
    ax.text(67.6, y_bm - 3.15, "Residual", fontsize=6.5, fontweight="bold", color=PAL["red"], ha="center", zorder=8)

    x_plus = 73.6
    ax.add_patch(Circle((x_plus, ymid), 1.95, fc="white", ec=PAL["ink"], lw=1.35, zorder=8))
    ax.text(x_plus, ymid, "+", fontsize=10.5, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=9)
    ax.text(x_plus - 4.0, ymid, r"$\alpha=1$" + "\n" + r"$\beta=1$", fontsize=6.5, fontweight="bold",
            color=PAL["red"], ha="center", va="center", zorder=8)
    orth(ax, [(70.3, y_bg), (x_plus, y_bg), (x_plus, ymid + 1.95)], color=PAL["blue"], arrow=True, hw=0.55, hl=0.68)
    orth(ax, [(70.7, y_bm), (x_plus, y_bm), (x_plus, ymid - 1.95)], color=PAL["red"], arrow=True, hw=0.55, hl=0.68)

    orth(ax, [(x_plus + 1.95, ymid), (79.2, ymid)], color=PAL["ink"], arrow=True, hw=0.65, hl=0.80)
    ax.text(77.35, ymid + 1.2, r"$\tilde{y}$", fontsize=7.0, fontweight="bold", color=PAL["ink"], ha="center", zorder=8)

    draw_task_domain_map(ax, 79.4, 4.3, 19.4, 24.8, zorder=4)

    sizes = [t.get_fontsize() for t in ax.texts]
    print(f"Figure 1 text count={len(sizes)}, min_font={min(sizes):.2f} pt, max_font={max(sizes):.2f} pt")
    assert min(sizes) >= 6.5, f"Font floor violated: {min(sizes):.2f} pt < 6.5 pt"

    out_pdf = OUT_DIR / "Figure1.pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(out_pdf)


if __name__ == "__main__":
    main()
