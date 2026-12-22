"""COMPAG V2 Figure 4: TomatoWUR mature stem curvature and geometric length definition sensitivity.

Pure English, 100% pure black text, zero text background boxes, 4-panel high-density layout (a)-(d).
Upgrades over V1:
- Panel (a) fuses histogram + cumulative distribution (CDF) curve on twin black axis
- Panel (b) removes all colored text & verbose notes; pure black annotations + crisp 3-definition zoom
- Panel (c)-(d) closed 4-sided pure-black COMPAG boxes (Feng Fig. 11 style) with inline MAE/Bias/n
Run with:
  <LOCAL_CONDA_ENVS>/science-plot/bin/python generate_fig4_v2.py
"""
import csv
import io
import sys
import zipfile
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import to_rgb
from matplotlib.patches import ConnectionPatch, Rectangle

import fig_common_v2 as fc
from fig_common_v2 import (
    ROOT, EXP, BLACK, C_MAIN, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_BASE, C_TEAL,
    add_ax_in, panel_label, style_ax, project_3d, save_v2
)

SOURCE = EXP / "results/41/20261210_stage7_external_eval_stats_v2/unblinded"
ARCHIVE = ROOT / "TomatoWUR数据集/TomatoWUR.zip"
METHODS = ["WUR_Edge_Chord", "Attachment_Chord_D", "Published_Skeleton_Path", "PC_TreeQSM_Stem"]
TITLES = ["Parent-edge\nchord", "Attachment\nchord", "Published\nskeleton", "TreeQSM"]
SHORT = ["Parent-edge", "Attach. chord", "Skeleton path", "TreeQSM"]
COLORS = [C_ORANGE, C_GREEN, C_MAIN, C_PURPLE]
MARKERS = ["s", "o", "^", "D"]


def read_rows(name):
    with (SOURCE / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_data():
    allrows = read_rows("e5a_wur_v2_per_internode_rows.csv")
    eligible = [r for r in allrows if r["eligible"] == "1"]
    ruler = np.array([float(r["manual_length_mm"]) for r in eligible])
    lengths = np.array([[float(r[k + "_mm"] or "nan") for r in eligible] for k in METHODS])
    stats = []
    for k, v in zip(METHODS, lengths):
        ok = np.isfinite(v)
        diff = v[ok] - ruler[ok]
        stats.append((int(ok.sum()), float(diff.mean()), float(np.abs(diff).mean())))
    q = lengths[2] - lengths[1]
    sample = None
    with zipfile.ZipFile(ARCHIVE) as z:
        @lru_cache(None)
        def skeleton(member):
            records = csv.DictReader(io.StringIO(z.read(member).decode("utf-8-sig")))
            return {int(float(r["vid"])): r for r in records if r["vid"]}

        for idx, r in enumerate(eligible):
            end = int(r["node_id"])
            if r["plant_id"] == "Harvest_01_PotNr_145" and end == 14:
                sk = skeleton(r["skeleton_member"])
                start = int(r["previous_attachment_node"])
                target = [end]
                while target[-1] != start:
                    target.append(int(float(sk[target[-1]]["parentid"])))
                target.reverse()
                xyz_sk = {k: np.array([float(v[a + "_skeleton"]) for a in "xyz"]) * 1000 for k, v in sk.items()}
                line = np.array([xyz_sk[k] for k in target])
                pts = np.loadtxt(z.open(r["cloud_member"]), delimiter=",", skiprows=1, usecols=range(6))
                sem = np.loadtxt(z.open(r["skeleton_member"].replace("_skeleton", "_labels")), delimiter=",", skiprows=1, usecols=0)
                keep = sem != 3
                sample = (pts[keep, :3] * 1000, pts[keep, 5:2:-1] / 255.0, line, idx)
                break
    return ruler, lengths, np.array(stats), q, sample


def draw_cloud(ax, p, cols, bounds, size, fade=0.0):
    u, v, d = p
    x0, x1, y0, y1 = bounds
    ids = np.flatnonzero((u >= x0) & (u <= x1) & (v >= y0) & (v <= y1))
    ids = ids[np.argsort(d[ids])]
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal")
    ax.axis("off")
    ax.scatter(u[ids], v[ids], c=(1 - fade) * cols[ids] + fade, s=size, lw=0, rasterized=True)


def main():
    fc.apply_compag_style()
    ruler, lengths, stats, q, sample = read_data()

    W, H = 7.48, 5.20
    fig = plt.figure(figsize=(W, H), dpi=400, facecolor="#FFFFFF")

    def ftxt(x, y, s, sz=6.0, ha="center", va="center", bold=False):
        fig.text(x / W, 1.0 - y / H, s, fontsize=sz, color=BLACK, ha=ha, va=va,
                 fontweight="bold" if bold else "normal", zorder=20)

    # =========================================================================
    # PANEL (a): Arc-Chord Discrepancy Histogram + Cumulative CDF Curve
    # =========================================================================
    panel_label(fig, 0.04, 0.04, "(a)", W, H, fontsize=8.8)
    ax_a = add_ax_in(fig, 0.42, 0.28, 2.08, 1.66, W, H)
    style_ax(ax_a, grid_y=False)
    bins = np.arange(0, 91, 5)
    cnt, _ = np.histogram(q, bins)
    ax_a.bar(bins[:-1], cnt, width=5, align="edge", color="#7AAFC4", edgecolor=BLACK, lw=0.45, zorder=2)
    ax_a.set_xlim(0, 90); ax_a.set_ylim(0, 8.2)
    ax_a.set_xticks([0, 20, 40, 60, 80]); ax_a.set_yticks([0, 2, 4, 6, 8])
    ax_a.set_xlabel("Skeleton path − attach. chord (mm)", fontsize=5.9, labelpad=1.5)
    ax_a.set_ylabel("Internode count", fontsize=6.0, labelpad=1.5)
    med = float(np.median(q))
    ax_a.axvline(5, 0, 0.88, ls="--", c=C_RED, lw=0.9, zorder=4)
    ax_a.axvline(med, 0, 0.88, c=C_MAIN, lw=1.0, zorder=4)
    ax_a.text(7, 7.6, "5 mm", fontsize=5.4, color=BLACK, ha="left", va="center")
    ax_a.text(med, 7.6, f"Med. {med:.3f}", fontsize=5.4, fontweight="bold", color=BLACK, ha="center", va="center")
    ax_a.text(7, 5.8, ">5 mm:\n46/47 (97.9%)", fontsize=5.3, color=BLACK, ha="left", va="top")

    # Twin right axis: CDF curve (pure black ticks/label, orange line)
    ax_a2 = ax_a.twinx()
    q_s = np.sort(q)
    cdf = np.arange(1, len(q_s) + 1) / len(q_s) * 100.0
    ax_a2.step(np.r_[0, q_s, 90], np.r_[0, cdf, 100], where="post", color=C_ORANGE, lw=1.0, zorder=5)
    ax_a2.set_ylim(0, 118); ax_a2.set_yticks([0, 50, 100])
    ax_a2.set_ylabel("CDF (%)", fontsize=5.8, color=BLACK, labelpad=1.5)
    ax_a2.tick_params(axis="y", colors=BLACK, direction="in", length=2.4, width=0.6, labelsize=5.4, pad=1.8)
    for side in ("top", "right", "left", "bottom"):
        ax_a2.spines[side].set_color(BLACK); ax_a2.spines[side].set_linewidth(0.72)

    # =========================================================================
    # PANEL (b): Plant 145 Whole Cloud + Node 14 Three-Definition Zoom-ins
    # =========================================================================
    panel_label(fig, 2.86, 0.04, "(b)", W, H, fontsize=8.8)
    xyz, rgb, seq, idx = sample
    p = project_3d(xyz, seq[0], -12, 4)
    u, v, _ = project_3d(seq, seq[0], -12, 4)
    ax_w = add_ax_in(fig, 2.88, 0.14, 1.24, 1.72, W, H)
    draw_cloud(ax_w, p, rgb, (-197, 197, -20, 548), 0.18)
    ax_w.plot([-170, -120], [1, 1], color=BLACK, lw=1.1, solid_capstyle="butt")
    ax_w.text(-145, 14, "50 mm", ha="center", va="bottom", fontsize=5.2, color=BLACK)
    box = (-27, 50, -10, 82)
    ax_w.add_patch(Rectangle((box[0], box[2]), 77, 92, ls="--", ec=C_RED, fc="none", lw=0.85))
    ax_w.plot(u, v, c=C_RED, lw=0.85, path_effects=[pe.Stroke(linewidth=1.5, foreground="#FFFFFF"), pe.Normal()])
    ftxt(3.50, 1.96, "Plant 145, Node 14", sz=5.7, bold=True)
    ftxt(3.50, 2.09, "Ruler: 73 mm", sz=5.4)

    ftxt(5.82, 0.12, "Node 14 (Q = 35.361 mm)", sz=5.8, bold=True)
    for j, idxs in enumerate([[1, 2], [0, 2], [0, 1, 2]]):
        xm = 4.22 + j * 1.09
        az = add_ax_in(fig, xm, 0.28, 1.00, 1.00 * 92 / 77, W, H)
        draw_cloud(az, p, rgb, box, 1.15, 0.35)
        az.add_patch(Rectangle((0, 0), 1, 1, transform=az.transAxes, fill=False,
                               edgecolor=C_RED, lw=0.75, ls="--", clip_on=False, zorder=12))
        if j == 0:
            fig.add_artist(ConnectionPatch((50, 82), (0.0, 1.0), "data", "axes fraction",
                                           axesA=ax_w, axesB=az, color=C_RED, lw=0.65, ls="--", zorder=15))
            fig.add_artist(ConnectionPatch((50, -10), (0.0, 0.0), "data", "axes fraction",
                                           axesA=ax_w, axesB=az, color=C_RED, lw=0.65, ls="--", zorder=15))
        az.plot(u, v, c="#555555", lw=0.65, ls="--", zorder=3)
        az.plot(u[idxs], v[idxs], lw=1.6, c=COLORS[j], zorder=4,
                path_effects=[pe.Stroke(linewidth=2.6, foreground="#FFFFFF"), pe.Normal()])
        for i, num in enumerate([1, 13, 14]):
            chosen = i in idxs
            az.plot(u[i], v[i], marker="o", ms=3.8 if chosen else 2.6, mec=BLACK, mew=0.45,
                    mfc=COLORS[j] if chosen else "#AAAAAA", zorder=5)
            dx, dy = [(-11, 0), (8, -6), (-11, 0)][i]
            az.annotate(str(num), (u[i], v[i]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=5.4, fontweight="bold", color=BLACK, ha="center", va="center", zorder=6)
        if j == 2:
            az.plot([30, 40], [-5, -5], color=BLACK, lw=1.0)
            az.text(35, -1.5, "10 mm", ha="center", va="bottom", fontsize=5.0, color=BLACK)
        ftxt(xm + 0.50, 1.62, SHORT[j], sz=5.6, bold=True)
        ftxt(xm + 0.50, 1.76, f"{lengths[j, idx]:.3f} mm", sz=5.5)

    # =========================================================================
    # PANEL (c): Signed Bias Distribution + Mean Marker (Closed Pure-Black Box)
    # =========================================================================
    panel_label(fig, 0.04, 2.38, "(c)", W, H, fontsize=8.8)
    ax_c = add_ax_in(fig, 0.44, 2.74, 2.52, 2.02, W, H)
    style_ax(ax_c, grid_y=False)
    ax_c.set_xlim(-0.55, 3.55); ax_c.set_ylim(-85, 102)
    ax_c.set_yticks([-80, -40, 0, 40, 80])
    ax_c.set_yticklabels(["−80", "−40", "0", "40", "80"], fontsize=5.6)
    ax_c.axhline(0, color=BLACK, lw=0.65, ls="--", zorder=1)
    ax_c.set_ylabel("Geometric − ruler (mm)", fontsize=6.0, labelpad=1.5)
    ax_c.set_xticks(range(4)); ax_c.set_xticklabels(TITLES, fontsize=5.5)
    ax_c.tick_params(axis="x", length=0, pad=2.5)
    rng = np.random.default_rng(514)
    for j, (col, v, (n, bias, mae)) in enumerate(zip(COLORS, lengths, stats)):
        err = v[np.isfinite(v)] - ruler[np.isfinite(v)]
        ax_c.boxplot(err, positions=[j - 0.11], widths=0.35, showfliers=False, patch_artist=True, manage_ticks=False,
                     boxprops=dict(facecolor=tuple(0.32 * np.array(to_rgb(col)) + 0.68), edgecolor=BLACK, lw=0.65),
                     medianprops=dict(color=BLACK, lw=1.1), whiskerprops=dict(color=BLACK, lw=0.6),
                     capprops=dict(color=BLACK, lw=0.6))
        ax_c.scatter(j + 0.21 + rng.uniform(-0.08, 0.08, len(err)), err, c=col, alpha=0.72, s=6.5,
                     edgecolors=BLACK, lw=0.2, zorder=3)
        ax_c.plot(j - 0.11, bias, marker="X", mfc=col, mec=BLACK, ms=4.8, mew=0.45, zorder=5)
        # Pure-black header stats directly above closed box (exact 3-decimal match to V5.1)
        x_fig = 0.44 + 2.52 * (j + 0.55) / 4.10
        bias_s = f"{bias:+.3f}".replace("-", "−")
        ftxt(x_fig, 2.49, bias_s, sz=5.5, bold=True)
        ftxt(x_fig, 2.63, f"n={int(n)}/47", sz=5.2)
    ftxt(0.39, 2.49, "Bias:", sz=5.2, ha="right", bold=True)

    # =========================================================================
    # PANEL (d): 4-Column 1:1 Scatter Parity Plots (COMPAG Feng Fig. 11 Style!)
    # =========================================================================
    panel_label(fig, 3.12, 2.38, "(d)", W, H, fontsize=8.8)
    left_d = 3.46; wd = 0.88; hd = 1.90; step_d = 1.01
    for j, (col, v, (n, bias, mae)) in enumerate(zip(COLORS, lengths, stats)):
        ax_d = add_ax_in(fig, left_d + j * step_d, 2.86, wd, hd, W, H)
        style_ax(ax_d, grid_x=False, grid_y=False)
        ax_d.set_xlim(-6, 106); ax_d.set_ylim(-6, 178)
        ax_d.set_xticks([0, 50, 100]); ax_d.set_yticks([0, 50, 100, 150])
        ax_d.tick_params(axis="x", pad=3.5)
        if j == 0:
            ax_d.set_ylabel("Geometric length (mm)", fontsize=6.0, labelpad=1.5)
        else:
            ax_d.tick_params(axis="y", labelleft=False)
        # 1:1 reference line & +/-10 mm band clipped cleanly inside [0, 100]
        ax_d.fill_between([0, 100], [0, 90], [10, 110], color="#EEEEEE", zorder=0)
        ax_d.plot([0, 100], [0, 100], color=BLACK, ls="--", lw=0.7, zorder=1)
        keep = np.isfinite(v)
        ax_d.scatter(ruler[keep], v[keep], color=col, s=11, alpha=0.84, edgecolors=BLACK, linewidths=0.28,
                     marker=MARKERS[j], zorder=3)
        ax_d.set_title(SHORT[j], fontsize=5.8, fontweight="bold", color=BLACK, pad=3.0)
        ax_d.text(0.05, 0.96, f"MAE {mae:.3f}\nn = {int(n)}", transform=ax_d.transAxes,
                  fontsize=5.1, color=BLACK, ha="left", va="top")
    ftxt(left_d + 1.5 * step_d + wd / 2, 5.04, "Manual ruler length (mm)", sz=6.0)

    paths = save_v2(fig, BASE, "Fig4_tomatowur_curvature_v2", dpi=400)
    for k, p in paths.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
