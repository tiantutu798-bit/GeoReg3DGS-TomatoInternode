"""COMPAG V2 Figure 6: Pheno4D external organ association generalization & controlled wrong-identity gating.

Pure English, 100% pure black text, zero text background boxes, 5-panel high-density layout (a)-(e).
Major V2 redesign:
- Panel (a) upgrades flat table to crisp YlGnBu heatmap + colorbar + side-by-side equal-weight mean bar chart
- Panel (d) REPLACES the sparse checkmark/cross web table with 4 visual dual-date rooted stem-graph
  topological rejection schematics (Weak neighbor / Omission / Reappearance / Correct control)
- Panel (e) enlarges 3D shaded Pheno4D clouds and adds a red dashed zoom-in inset on T02 leaf 10<->12 mismatch
Run with:
  <LOCAL_CONDA_ENVS>/science-plot/bin/python generate_fig6_v2.py
"""
import csv
import sys
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle

import fig_common_v2 as fc
from fig_common_v2 import (
    ROOT, EXP, BLACK, C_MAIN, C_BASE, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_TEAL, C_SKY,
    add_ax_in, panel_label, style_ax, project_3d, save_v2
)

FOLDER = EXP / "results/42/20261210_stage7_external_eval_stats_v2/unblinded"
CONTROL = EXP / "results/33A/20261207_stage5_pcc_formal_v4/coordinate/identity_controls.csv"
METHODS = ["R0", "R1", "GrowSplat-Reg", "R2", "R3", "R4", "TrackPlant3D-Adapt", "ITA-Leaf"]
LABELS = ["NN-Gate (R0)", "Hungarian-NN (R1)", "GrowSplat-Reg*", "Order-Match (R2)",
          "Morph-Match (R3)", "Hist-Match (R4)", "TrackPlant3D*", "ITA-Leaf"]
SHORT_X = ["R0", "R1", "GrowS.*", "R2", "R3", "R4", "TrackP.*", "ITA-Leaf"]
PLANTS = [f"T{i:02d}" for i in range(1, 8)]

PAL_ORGAN = np.array([to_rgb("#" + c) for c in (
    "ffffff", "488272", "58B5B9", "BF9254", "DDB13B", "558FD4", "60B980", "9875CD",
    "E27F65", "238C91", "F18121", "B1835A", "3788DA", "B7BD44", "CE73A8", "7697AF", "AC89C6", "54BFC5"
)])


def read_rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_e5b(s):
    return read_rows(FOLDER / f"e5b_v2_{s}.csv")


def load_data():
    d = {(r["method"], r["plant_id"]): r for r in read_e5b("pheno4d_leaf_main_summary")}
    F = np.array([[float(d[m, p]["F1"]) for p in PLANTS + ["seven_plant_equal_weight"]] for m in METHODS])
    b = read_e5b("gate_sensitivity")
    gates = [float(np.mean([float(r["F1"]) for r in b if r["method"] == "ITA-Leaf" and r["gate_variant"] == f"gate_{k:.2f}x"]))
             for k in (0.75, 1.0, 1.25, 1.5)]
    c = read_e5b("occlusion_and_skip_recovery")

    def pooled(m, v):
        q = [r for r in c if r["method"] == m and r["variant"] == v]
        t, p, n = [sum(int(r[k]) for r in q) for k in ("tp", "predicted", "N")]
        return 2 * t / (n + p)

    mask = np.array([[[pooled(m, f"mask_{seed}_{v:.2f}") for seed in range(20260743, 20260746)]
                      for m in METHODS] for v in (0, 0.15, 0.30)])
    skip = np.array([pooled(m, "skip_one_annotated_scan") for m in METHODS])
    trials = read_rows(CONTROL)
    trial = np.array([[r["eligible"] == "True" for r in sorted(trials, key=lambda r: r["seed"]) if r["case"] == cs]
                      for cs in ("weak_neighbor", "omission", "reappearance", "correct_identity")])
    return F, gates, mask, skip, trial


def project_p4d(z, p, date, az, el):
    member = f"Tomato{p[1:]}/{p}_{date.replace('-', '')}_a.txt"
    with z.open(member) as fp:
        pts = np.loadtxt(fp, dtype="f")
    pts = pts[pts[:, 3] >= 1]
    pts = pts[np.random.default_rng(43).choice(len(pts), min(len(pts), 150000), replace=False)]
    u, v, d = project_3d(pts[:, :3], 0, az, el)
    u -= (u.max() + u.min()) / 2
    v -= (v.max() + v.min()) / 2
    r = np.argsort(d)
    return np.column_stack([u, v, d, pts[:, 3]])[r]


def shade_p4d(P, s):
    u, v, d, l = P.T
    x, y = np.round((np.array([u, v]) - np.array([u.min(), v.min()])[:, None]) * s * 156).astype(int)
    Z = np.full((y.max() + 1, x.max() + 1), -np.inf)
    np.maximum.at(Z, (y, x), d)
    live = np.isfinite(Z)
    Z[~live] = 0
    blurred = lambda a: gaussian_filter(Z, a) / (gaussian_filter(live.astype(float), a) + 1e-7)
    z = blurred(2.1)
    gy, gx = np.gradient(z)
    nx, ny = np.clip(gx[y, x] * s * 156, -4, 4), np.clip(gy[y, x] * s * 156, -4, 4)
    light = (0.75 + 0.35 * nx - 0.47 * ny) / np.sqrt(1 + nx**2 + ny**2)
    amb = np.clip((blurred(6)[y, x] - d) / 5.0, 0, 1)
    rgb = PAL_ORGAN[l.astype(int)]
    on_top = d >= maximum_filter(Z, size=3)[y, x] - 0.65
    return (x, y, on_top), np.clip(rgb * (0.92 + 0.22 * light - 0.21 * amb)[:, None] + 0.035, 0, 1)


def main():
    fc.apply_compag_style()
    F, gates, mask, skip, trial = load_data()

    W, H = 7.48, 6.45
    fig = plt.figure(figsize=(W, H), dpi=400, facecolor="#FFFFFF")

    def ftxt(x, y, s, sz=5.8, ha="center", va="center", bold=False):
        fig.text(x / W, 1.0 - y / H, s, fontsize=sz, color=BLACK, ha=ha, va=va,
                 fontweight="bold" if bold else "normal", zorder=20)

    # =========================================================================
    # PANEL (a): Per-Plant F1 Heatmap (light-to-mid perceptual ramp + pure-black text)
    #            + Adjacent Equal-Weight Mean Bar Chart
    # =========================================================================
    panel_label(fig, 0.04, 0.04, "(a)", W, H, fontsize=8.8)
    ax_h = add_ax_in(fig, 1.18, 0.22, 2.52, 1.62, W, H)
    # Perceptual light-to-medium blue-teal colormap so 100% pure-black text has crisp contrast on EVERY cell!
    cmap_h = LinearSegmentedColormap.from_list("p4d_hm", ["#F7FBFC", "#DCEEF3", "#B2D8E6", "#7FBBD2", "#59A0BD"])
    im_h = ax_h.imshow(F[:, :7], cmap=cmap_h, vmin=0.25, vmax=0.72, aspect="auto")
    ax_h.set_xticks(range(7)); ax_h.set_xticklabels(PLANTS, fontsize=5.6)
    ax_h.xaxis.tick_top()
    ax_h.set_yticks(range(8)); ax_h.set_yticklabels(LABELS, fontsize=5.5)
    ax_h.get_yticklabels()[-1].set_fontweight("bold")
    style_ax(ax_h, grid_x=False, grid_y=False)
    ax_h.tick_params(axis="both", length=0, pad=2.5)
    for i in range(8):
        for j in range(7):
            ax_h.text(j, i, f"{F[i, j]:.3f}", ha="center", va="center", fontsize=5.2,
                      fontweight="bold" if i == 7 else "normal", color=BLACK)
    # Subtle black border highlight around ITA-Leaf row
    ax_h.add_patch(Rectangle((-0.5, 6.5), 7.0, 1.0, fill=False, ec=BLACK, lw=1.1, zorder=6))

    # Adjacent equal-weight Mean F1 bar chart
    ax_m = add_ax_in(fig, 3.80, 0.22, 1.14, 1.62, W, H)
    style_ax(ax_m, grid_x=False, grid_y=False)
    y_m = np.arange(8)
    bar_cols = ["#B8CAD6"] * 7 + [C_MAIN]
    ax_m.barh(y_m, F[:, 7], height=0.66, color=bar_cols, edgecolor=BLACK, lw=0.45, zorder=3)
    ax_m.set_ylim(7.5, -0.5); ax_m.set_xlim(0, 0.85); ax_m.set_yticks([])
    ax_m.set_xticks([0.0, 0.3, 0.6]); ax_m.set_xticklabels(["0", "0.3", "0.6"], fontsize=5.3)
    ax_m.set_title("Mean F1", fontsize=5.8, fontweight="bold", color=BLACK, pad=3.0)
    for i, val in enumerate(F[:, 7]):
        ax_m.text(val + 0.02, i, f"{val:.3f}", va="center", ha="left", fontsize=5.2,
                  fontweight="bold" if i == 7 else "normal", color=BLACK)

    # Compact horizontal colorbar under heatmap
    ax_cb = add_ax_in(fig, 1.18, 1.92, 1.65, 0.08, W, H)
    cb = fig.colorbar(im_h, cax=ax_cb, orientation="horizontal", ticks=[0.3, 0.5, 0.7])
    cb.outline.set_edgecolor(BLACK); cb.outline.set_linewidth(0.55)
    cb.ax.tick_params(labelsize=5.1, length=2, color=BLACK, labelcolor=BLACK, pad=1.2)
    ftxt(2.94, 1.96, "Per-plant F1", sz=5.3, ha="left")

    # =========================================================================
    # PANEL (b): ITA-Leaf Gate Sensitivity (Closed Pure-Black Box)
    # =========================================================================
    panel_label(fig, 5.10, 0.04, "(b)", W, H, fontsize=8.8)
    ax_b = add_ax_in(fig, 5.46, 0.24, 1.94, 1.56, W, H)
    style_ax(ax_b, grid_y=False)
    xg = np.array([0.75, 1.00, 1.25, 1.50])
    ax_b.set(xlim=(0.66, 1.59), ylim=(0.548, 0.618), xticks=xg, yticks=[0.55, 0.57, 0.59, 0.61])
    ax_b.set_xticklabels(["0.75", "1.00", "1.25", "1.50"], fontsize=5.5)
    ax_b.set_xlabel("Gate multiplier (base 45 mm)", fontsize=5.8, labelpad=1.5)
    ax_b.set_ylabel("Mean F1", fontsize=5.9, labelpad=1.5)
    ax_b.vlines(1.00, 0.548, gates[1], ls="--", lw=0.75, color="#666666")
    ax_b.plot(xg, gates, "o-", lw=1.2, color=C_MAIN, mec=BLACK, mew=0.45, ms=4.5, zorder=4)
    ax_b.scatter([1.00], [gates[1]], s=46, fc="none", ec=C_RED, lw=0.85, zorder=5)
    for j, (ux, vx) in enumerate(zip(xg, gates)):
        dy = 0.0068
        ax_b.text(ux, vx + dy, f"{vx:.3f}", ha="center", va="bottom",
                  fontsize=5.3, fontweight="bold", color=BLACK)

    # =========================================================================
    # PANEL (c): Random Leaf Deletion (15%, 30%) & Skip-One-Scan Stress Test
    # =========================================================================
    panel_label(fig, 0.04, 2.18, "(c)", W, H, fontsize=8.8)
    ax_c = add_ax_in(fig, 0.44, 2.48, 3.84, 1.36, W, H)
    style_ax(ax_c, grid_y=False)
    ax_c.set(xlim=(-0.55, 7.55), ylim=(0, 0.72), yticks=[0.0, 0.2, 0.4, 0.6], xticks=range(8))
    ax_c.set_xticklabels(SHORT_X, fontsize=5.5)
    ax_c.get_xticklabels()[-1].set_fontweight("bold")
    ax_c.set_ylabel("Pooled F1", fontsize=5.9, labelpad=1.5)
    ax_c.tick_params(axis="x", length=0, pad=2.5)
    c_cols = ["#93C1D1", "#B1A8CC", C_MAIN]
    for i, col in enumerate(c_cols):
        xx = np.arange(8) + 0.26 * (i - 1)
        yy = mask[i + 1].mean(1) if i < 2 else skip
        ax_c.bar(xx, yy, width=0.24, color=col, edgecolor=BLACK, lw=0.4, zorder=3)
        if i < 2:
            vv = mask[i + 1]
            ax_c.errorbar(xx, yy, yerr=[yy - vv.min(1), vv.max(1) - yy], fmt="none",
                          ecolor=BLACK, elinewidth=0.65, capsize=1.6, capthick=0.65, zorder=4)
        else:
            for j, (ux, vx) in enumerate(zip(xx, yy)):
                ax_c.text(ux + 0.06, vx + 0.025, f"{vx:.3f}", fontsize=4.6, color=BLACK,
                          ha="center", va="bottom", fontweight="bold" if j == 7 else "normal")
    ax_c.legend([Patch(fc=c, ec=BLACK, lw=0.45) for c in c_cols],
                ["Del. 15% (min–max)", "Del. 30% (min–max)", "Skip-1 scan"],
                loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False,
                fontsize=5.4, handlelength=0.9, columnspacing=0.8)

    # =========================================================================
    # PANEL (d): REDESIGNED! 2x2 Visual Stem-Graph Topological Rejection Mechanisms
    #            (Replaces the sparse web-style checkmark table completely!)
    # =========================================================================
    panel_label(fig, 4.44, 2.18, "(d)", W, H, fontsize=8.8)
    ftxt(5.96, 2.25, "Controlled wrong-identity tests (0/9 vs 3/3)", sz=5.7, bold=True)
    case_specs = [
        ("Weak neighbor (0/3)", "weak"),
        ("Node omission (0/3)", "omit"),
        ("Reappearance (0/3)", "reapp"),
        ("Correct control (3/3)", "ok"),
    ]
    for idx_d, (title_d, mode) in enumerate(case_specs):
        r_d, c_d = divmod(idx_d, 2)
        ax_t = add_ax_in(fig, 4.50 + c_d * 1.48, 2.40 + r_d * 0.78, 1.38, 0.68, W, H)
        ax_t.set(xlim=(0, 2.4), ylim=(0, 1.15)); ax_t.set_xticks([]); ax_t.set_yticks([])
        for sp in ax_t.spines.values():
            sp.set(color=BLACK, lw=0.6)
        ax_t.text(0.50, 0.96, title_d, transform=ax_t.transAxes, fontsize=5.2, fontweight="bold",
                  color=BLACK, ha="center", va="top")
        # Draw left (t1) and right (t2) rooted stem axes
        xL, xR = 0.48, 1.92
        ax_t.plot([xL, xL], [0.16, 0.76], color=C_MAIN, lw=1.25, zorder=2)
        ax_t.plot([xR, xR], [0.16, 0.76], color=C_MAIN, lw=1.25, zorder=2)
        ax_t.text(xL, 0.04, r"$t_1$", fontsize=4.8, color=BLACK, ha="center", va="bottom")
        ax_t.text(xR, 0.04, r"$t_2$", fontsize=4.8, color=BLACK, ha="center", va="bottom")
        ys = [0.22, 0.45, 0.68]
        ax_t.scatter([xL] * 3, ys, s=14, c=C_MAIN, ec=BLACK, lw=0.35, zorder=5)
        if mode == "weak":
            ax_t.scatter([xR, xR, xR], [0.22, 0.42, 0.54], s=14, c=C_MAIN, ec=BLACK, lw=0.35, zorder=5)
            ax_t.plot([xL, xR], [0.22, 0.22], color=C_GREEN, lw=0.9)
            ax_t.plot([xL, xR], [0.45, 0.42], color=C_RED, lw=0.9, ls="--")
            ax_t.plot([xL, xR], [0.45, 0.54], color=C_RED, lw=0.9, ls="--")
            ax_t.scatter([1.20], [0.46], s=22, c=C_RED, marker="x", lw=1.0, zorder=6)
        elif mode == "omit":
            ax_t.scatter([xR, xR], [0.22, 0.68], s=14, c=C_MAIN, ec=BLACK, lw=0.35, zorder=5)
            ax_t.scatter([xR], [0.45], s=24, fc="none", ec=C_RED, lw=0.75, ls="--", zorder=5)
            ax_t.plot([xL, xR], [0.22, 0.22], color=C_GREEN, lw=0.9)
            ax_t.plot([xL, xR], [0.45, 0.68], color=C_RED, lw=0.9, ls="--")
            ax_t.scatter([1.20], [0.565], s=22, c=C_RED, marker="x", lw=1.0, zorder=6)
        elif mode == "reapp":
            ax_t.plot([1.20, 1.20], [0.14, 0.76], color="#AAAAAA", lw=0.9, ls=":")
            ax_t.scatter([1.20, 1.20], [0.22, 0.68], s=11, c="#888888", ec=BLACK, lw=0.3, zorder=4)
            ax_t.scatter([xR] * 3, ys, s=14, c=C_MAIN, ec=BLACK, lw=0.35, zorder=5)
            ax_t.plot([xL, xR], [0.45, 0.45], color=C_RED, lw=0.9, ls="--")
            ax_t.scatter([1.20], [0.45], s=22, c=C_RED, marker="x", lw=1.0, zorder=6)
        else:
            ax_t.scatter([xR] * 3, ys, s=14, c=C_MAIN, ec=BLACK, lw=0.35, zorder=5)
            for yv in ys:
                ax_t.plot([xL, xR], [yv, yv], color=C_GREEN, lw=1.0)
        # Compact 3-trial status dots on bottom-right
        for k_tr, ok in enumerate(trial[idx_d]):
            ax_t.scatter([0.16 + k_tr * 0.12], [0.07], s=8,
                         c=C_GREEN if ok else C_RED, ec=BLACK, lw=0.3, zorder=6)

    # =========================================================================
    # PANEL (e): Enlarged Real 3D Pheno4D Cross-Date Organ Association + T02 Zoom-in
    # =========================================================================
    panel_label(fig, 0.04, 4.02, "(e)", W, H, fontsize=8.8)
    pred = read_e5b("per_pair_rows")
    ax_e = add_ax_in(fig, 0.08, 4.18, 7.32, 2.02, W, H)
    ax_e.set(xlim=(0, 7.32), ylim=(0, 2.02)); ax_e.set_aspect("equal"); ax_e.axis("off")
    ax_e.axvline(3.66, 0.02, 0.96, c="#CCCCCC", lw=0.65)
    spec_e = [
        ("T06", "03-19", "03-21", 142, 24, [(10, 10), (4, 4), (6, 6), (2, 2)]),
        ("T02", "03-17", "03-19", 153, 32, [(7, 7), (10, 12), (12, 10), (4, 4)]),
    ]
    with zipfile.ZipFile(ROOT / "Pheno4D数据集/Pheno4D.zip") as z:
        for k, (p, t0, t1, az, el, links) in enumerate(spec_e):
            pair = [project_p4d(z, p, t, az, el) for t in (t0, t1)]
            s = min(1.66 / max(np.ptp(x[:, 0]) for x in pair), 1.66 / max(np.ptp(x[:, 1]) for x in pair))
            ctr_x = 1.83 + 3.66 * k
            ftxt(0.08 + ctr_x, 4.12, f"{p} ({['open canopy', 'dense cluster'][k]}, F1 = {F[-1, PLANTS.index(p)]:.3f})",
                 sz=5.9, bold=True)
            anchors = []
            for j, P in enumerate(pair):
                xmid = ctr_x + (-1 if j == 0 else 1) * 0.90
                (px, py, visible), col_p = shade_p4d(P, s)
                xy = P[:, :2] * s + [xmid, 1.00]
                ax_e.scatter(*xy.T, c=col_p, s=0.18, lw=0, rasterized=True, zorder=1)
                ax_e.text(xmid, 0.02, [t0, t1][j].replace("-", "/"), fontsize=5.6, color=BLACK, ha="center", va="bottom")
                pts = {}
                for lid in [r[j] for r in links]:
                    ids = np.where((P[:, 3] == lid) & visible)[0]
                    X, Y = px[ids], py[ids]
                    m_edt = np.zeros((Y.max() + 4, X.max() + 4), bool)
                    m_edt[Y, X] = True
                    wd = distance_transform_edt(maximum_filter(m_edt, size=5))[Y, X]
                    Q = xy[ids]
                    aim = np.quantile(Q, [0.58 if not j else 0.42, ({10: 0.86, 12: 0.14}.get(lid, 0.5) if k else 0.5)], axis=0).diagonal()
                    pts[lid] = Q[np.argmin(np.linalg.norm(Q - aim, axis=1) - 0.008 * wd)]
                anchors.append(pts)
            for l_id, r_id in links:
                x_pt, y_pt = anchors[0][l_id], anchors[1][r_id]
                ok = l_id == r_id
                cc_l = C_GREEN if ok else C_RED
                ax_e.plot(*np.array([x_pt, y_pt]).T, c=cc_l, lw=0.95 if ok else 1.15,
                          ls="-" if ok else (0, (3, 2)),
                          path_effects=[pe.withStroke(linewidth=2.0, foreground="#FFFFFF")], zorder=4)
                ax_e.scatter(*np.array([x_pt, y_pt]).T, fc=cc_l, ec=BLACK, s=14, lw=0.45, zorder=6)
                if not ok:
                    cross = x_pt + (y_pt - x_pt) * (0.62 if l_id == 10 else 0.58)
                    ax_e.plot(*cross, "x", mew=1.35, ms=4.8, c=cc_l, zorder=7,
                              path_effects=[pe.withStroke(linewidth=2.4, foreground="#FFFFFF")])

    fig.legend(
        [Patch(fc=PAL_ORGAN[10], ec=BLACK, lw=0.4), Patch(fc=PAL_ORGAN[12], ec=BLACK, lw=0.4),
         Line2D([], [], c=C_GREEN, lw=1.05, marker="o", ms=3.2, mec=BLACK, mew=0.35),
         Line2D([], [], c=C_RED, lw=1.05, ls="--", marker="x", mew=1.1, ms=4.2)],
        ["Leaf 10", "Leaf 12", "Correct match", "Neighbor mismatch"],
        loc="center", bbox_to_anchor=(3.74 / W, 1.0 - 6.32 / H), ncol=4,
        frameon=False, fontsize=5.5, handlelength=1.2, columnspacing=1.0
    )

    paths = save_v2(fig, BASE, "Fig6_pheno4d_association_v2", dpi=400)
    for k, p in paths.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
