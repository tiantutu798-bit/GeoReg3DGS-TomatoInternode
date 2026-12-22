"""COMPAG V2 Figure 8: Fixed-denominator six-stage attribution, barrier transfer, and real failure cases.

Pure English, 100% pure black text, zero text background boxes, 6-panel high-density layout (a)-(f).
Upgrades over V1:
- 100% pure black text everywhere (including inside stacked bars via high-contrast pastel-scientific palette
  and N01-N04 callouts in Panel (f) with pure black text + black leaders)
- Eliminates all descriptive multi-line case notes; adds concise quantitative cue (z < 4 mm: 44.8%)
- Closed 4-sided pure-black COMPAG axes
Run with:
  <LOCAL_CONDA_ENVS>/science-plot/bin/python generate_fig8_v2.py
"""
import csv
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Patch, Rectangle

import fig_common_v2 as fc
from fig_common_v2 import (
    ROOT, EXP, BLACK, C_MAIN, C_BASE, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_GOLD,
    add_ax_in, panel_label, style_ax, read_ply_xyzrgb, save_v2
)

R = EXP / "results"
U = R / "46/20261210_stage7_external_eval_stats_v2"
D = EXP / "compag_revision_phase2"
V = "20261203_bfs_phase2_full11_v7"
CH = "20261207_stage6_lopo_v2_stage6_cache_CH/after_queue_restart"
Q = D / "20261218_214810_229448_P1_evidence_and_feasibility/07_bfs_recoverability"
P3 = D / "runs/P3/af4c019e46f9ca1e/P3_20261219_003656_766352"
P4 = D / "runs/P4/af4c019e46f9ca1e/score_20261219_003839_420506"
SCANS = ["BFS_2025-07-21", "CH_2025-06-17", "BFS_2025-06-17"]


def read_rows(p):
    with p.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def read_json(p):
    return json.loads(p.read_text())


def case_sources(i):
    s = SCANS[i]
    p = R / "09" / ["20261202_ita_bfs_full11_v5", CH, "20261202_bfs_followup"][i] / s / "poses.json"
    c = R / "10" / ["20261202_ita_bfs_full11_v6", CH, "20261202_bfs_followup"][i] / s
    if i == 1:
        c = c / s / "normalized"
    g = R / "13" / (CH if i == 1 else V) / s / "b2/gaussian_surface_mm.ply"
    photo = ROOT / "TomatoPGT数据集/Mendeley/TomatoPGT A 3D point cloud dataset of tomato plant/TomatoPGT_v1.0/RGB_IMAGE" / [
        "Beef_Steak_RGB_IMG/BS7_21_2025", "Celebrity_Hybrid_RGB_IMG/CH6_17_2025", "Beef_Steak_RGB_IMG/BS6_17_2025"
    ][i]
    return p, c / "calibration.json", g, photo


def load_camera(i):
    p, c, g, folder = case_sources(i)
    calib, pose = read_json(c), read_json(p)
    xyz, rgb = read_ply_xyzrgb(g)

    def project(pts, k):
        sfm = (pts - calib["translation_mm"]) @ np.array(calib["rotation"]) / calib["scale_mm_per_sfm_unit"]
        view = np.array(pose["images"][k]["world_to_camera"])
        q = sfm @ view[:3, :3].T + view[:3, 3]
        f, cx, cy, dist = pose["camera"]["params"]
        z = q[:, 2]
        xy = q[:, :2] / z[:, None]
        xy = xy * (1 + dist * (xy**2).sum(1, keepdims=True)) * f + [cx, cy]
        return xy, z

    return xyz, rgb, pose, project, folder


def load_data():
    waterfall = read_rows(U / "failure_attribution_waterfall.csv")
    sens = read_rows(U / "tolerance_sensitivity.csv")
    gates = [1.5, 2.0, 2.5, 3.5, 5.0, 7.5, 10.0]
    water, scan = [], []
    for geo in ("B2", "B1"):
        rec = sorted([r for r in waterfall if r["plant"] == "ALL" and r["tier"] == "metric_chord" and r["geometry"] == geo],
                     key=lambda t: int(t["priority"]))
        water.append(np.array([int(r["removed_or_success_n"]) for r in rec]))
        scan.append([sum(int(r["n"]) for r in sens if r["stratum"] == "metric_chord" and r["method"] == "ITA-Full"
                         and r["geometry"] == geo and float(r["tolerance"]) == t) for t in gates])

    counts = lambda r: np.array([int(r["L1"]) + int(r["L2"])] + [int(r[f"L{j}"]) for j in range(3, 7)] + [int(r["success"])])
    q = {(r["tier"], int(r["q"])): counts(r) for r in read_rows(Q / "waterfall.csv")}
    p = {(r["tier"], r["arm"]): counts(r) for r in read_rows(P3 / "auto_summary.csv")}
    frozen = lambda t, pls: sum(counts(r) for nm in pls for r in read_rows(P4 / nm / "auto_summary.csv")
                                if r["tier"] == t and r["arm"] == "learned_order")
    groups = [
        np.stack([q["metric_chord", j] for j in range(5)]),
        np.stack([q["same_source_arc", j] for j in range(6)]),
        np.stack([p["metric_chord", "fusion_order"], p["metric_chord", "learned_order"],
                  p["metric_chord", "learned_ita"], p["same_source_arc", "learned_order"],
                  frozen("metric_chord", ["CH"]), frozen("same_source_arc", ["CH", "BBH"])]),
    ]
    return water, gates, scan, groups


def main():
    fc.apply_compag_style()
    water, gates, scan, groups = load_data()

    W, H = 7.48, 6.95
    fig = plt.figure(figsize=(W, H), dpi=400, facecolor="#FFFFFF")

    def ftxt(x, y, s, sz=5.8, ha="center", va="center", bold=False):
        fig.text(x / W, 1.0 - y / H, s, fontsize=sz, color=BLACK, ha=ha, va=va,
                 fontweight="bold" if bold else "normal", zorder=20)

    # =========================================================================
    # PANEL (a): Fixed-Denominator Six-Stage First-Failure Waterfalls (N = 52)
    # =========================================================================
    panel_label(fig, 0.04, 0.04, "(a)", W, H, fontsize=8.8)
    for i, cnts in enumerate(water):
        x0 = 0.42 + i * 2.34
        ax_w = add_ax_in(fig, x0, 0.28, 2.16, 1.30, W, H)
        style_ax(ax_w, grid_y=False)
        ax_w.set(xlim=(-0.6, 7.6), ylim=(-1.5, 62), xticks=range(8), yticks=[0, 10, 20, 30, 40, 50])
        ax_w.set_xticklabels(["All", "L1", "L2", "L3", "L4", "L5", "L6", "Pass"], fontsize=5.2)
        ax_w.tick_params(axis="x", length=0, pad=2.2)
        if i == 0:
            ax_w.set_ylabel("Metric chord pairs", fontsize=5.9, labelpad=1.5)
        ax_w.set_title(["GeoReg-3DGS (B2)", "OpenMVS (B1)"][i], fontsize=5.9, fontweight="bold", color=BLACK, pad=3.0)
        ax_w.bar(0, 52, 0.62, fc="#D8DEE4", ec=BLACK, lw=0.45, zorder=3)
        ax_w.text(0, 54.0, "52", ha="center", va="bottom", fontsize=5.3, color=BLACK)
        level = 52
        for j, v in enumerate(cnts, 1):
            ax_w.plot([j - 1 + 0.31, j - 0.31], [level, level], ls="--", c="#666666", lw=0.55)
            level -= v
            col = "#9DD6BE" if j == 7 else (["#8FBAD3", "#B9CAD8"][i])
            ax_w.bar(j, v, 0.62, bottom=level, fc=col, ec=BLACK, lw=0.45, zorder=3)
            if j == 3:
                ax_w.text(j, level + v / 2, str(v), color=BLACK, ha="center", va="center", fontsize=5.8, fontweight="bold")
                ax_w.text(j + 0.45, level + v / 2, f"{v / 52:.1%}", ha="left", va="center", fontsize=5.6, fontweight="bold", color=BLACK)
            else:
                ax_w.text(j, level + v + 2.0, str(v), fontsize=5.2, ha="center", va="bottom", color=BLACK)

    # =========================================================================
    # PANEL (b): Tolerance Sweep Response (1.5-10.0 mm)
    # =========================================================================
    panel_label(fig, 5.04, 0.04, "(b)", W, H, fontsize=8.8)
    ax_b = add_ax_in(fig, 5.36, 0.28, 2.04, 1.30, W, H)
    style_ax(ax_b, grid_y=False)
    ax_b.set(xlim=(1.0, 10.5), ylim=(-0.35, 3.65), yticks=[0, 1, 2, 3], xticks=[1.5, 2.5, 5.0, 7.5, 10.0])
    ax_b.set_xticklabels(["1.5", "2.5", "5.0", "7.5", "10.0"], fontsize=5.3)
    ax_b.set_xlabel("Node tolerance (mm)", fontsize=5.8, labelpad=1.5)
    ax_b.set_ylabel("Evaluable pairs", fontsize=5.8, labelpad=1.5)
    ax_b.set_title("ITA-Full", fontsize=5.9, fontweight="bold", color=BLACK, pad=3.0)
    ax_b.axvline(2.5, ls=":", color="#666666", lw=0.7)
    ax_b.plot(gates, scan[1], color=C_ORANGE, lw=1.05, marker="s", ms=4.2, mfc="#FFFFFF", mec=C_ORANGE, mew=0.85, label="OpenMVS (B1)")
    ax_b.plot(gates, scan[0], color=C_MAIN, lw=1.05, ls="--", marker="o", ms=3.4, mfc=C_MAIN, mec=BLACK, mew=0.35, label="GeoReg-3DGS (B2)")
    ax_b.legend(loc="center right", frameon=False, fontsize=5.2, handlelength=1.4)

    # =========================================================================
    # PANEL (c): Conditional Barrier Transfer (Q0-Q5 & P3/P4; 100% pure-black text!)
    # =========================================================================
    panel_label(fig, 0.04, 1.92, "(c)", W, H, fontsize=8.8)
    # High-contrast pastel-scientific fill palette -> crisp pure-black numbers on every single bar!
    s_cols = ["#D8DEE4", "#98C1D9", "#F4CE99", "#CBB8E2", "#ECA39C", "#9DD6BE"]
    fig.legend(
        [Patch(fc=c, ec=BLACK, lw=0.4) for c in s_cols],
        ["L1–L2 Pose/Scale", "L3 Surface/Cand.", "L4 Identity", "L5 Length", "L6 Error", "Pass"],
        loc="center", ncol=6, bbox_to_anchor=(3.88 / W, 1.0 - 2.00 / H),
        frameon=False, fontsize=5.3, handlelength=0.95, handletextpad=0.3, columnspacing=0.85
    )
    qlab = ["Q0 Geom.", "Q1 Ref. ID", "Q2 Stem/Pet.", "Q3 Junction", "Q4 Exact endp.", "Q5 Local axis"]
    g_names = [
        qlab[:5],
        qlab,
        ["P3 Fus.+Mono", "P3 Lrn.+Mono", "P3 Lrn.+ITA", "P3 Lrn. (arc)", "P4 CH (chd)", "P4 CH+BBH"],
    ]
    g_titles = ["BFS chord (N=25)", "BFS arc path (N=9)", "Learned front-end (P3/P4)"]
    for k, (mat, x0, wb) in enumerate(zip(groups, [0.84, 3.24, 5.74], [1.58, 1.56, 1.66])):
        ax_g = add_ax_in(fig, x0, 2.28, wb, 1.24, W, H)
        ax_g.set(xlim=(0, 1.0), ylim=(5.55, -0.55)); ax_g.axis("off")
        ftxt(x0 + wb / 2, 2.18, g_titles[k], sz=5.7, bold=True)
        for j, parts in enumerate(mat):
            n_tot = int(parts.sum())
            lbl = f"{g_names[k][j]} ({n_tot})" if k == 2 else g_names[k][j]
            ax_g.text(-0.04, j, lbl, fontsize=5.1, color=BLACK, ha="right", va="center")
            pos = 0.0
            for l_idx, val in enumerate(parts):
                if val == 0:
                    continue
                wd = val / n_tot
                ax_g.barh(j, wd, left=pos, height=0.72, fc=s_cols[l_idx], ec=BLACK, lw=0.4)
                # Label every non-zero segment cleanly so explicit counts always sum to denominator
                ax_g.text(pos + wd / 2, j, str(val), ha="center", va="center",
                          fontsize=4.7 if wd < 0.06 else 5.1, color=BLACK)
                pos += wd

    # =========================================================================
    # PANELS (d), (e), (f): Three Real Failure Cases (RGB + B2 Cloud + Dual Red Zoom-in)
    # =========================================================================
    specs_c = [
        (2, 798, 517, 800, 838, 587, 278, "DSC01779.JPG", "(d)", "Foliage occlusion (BFS 07-21)"),
        (0, 929, 557, 850, 1111, 830, 351, "DSC09053.JPG", "(e)", "Pot-rim bleed (CH 06-17, 44.8%)"),
        (8, 888, 461, 580, 894, 619, 182, "DSC09131.JPG", "(f)", "Over-segmentation (BFS 06-17)"),
    ]
    for i, (cam_k, cx, cy, w_sp, zx, zy, ww, fname, tag_l, title_c) in enumerate(specs_c):
        points, rgb, pose, project, folder = load_camera(i)
        xy, z = project(points, cam_k)
        nodes_xy = None
        if i == 2:
            nd = read_rows(R / "14/20261204_bfs_phase2_full11_v7_7/BFS_2025-06-17/b2_attachment/nodes.csv")
            nodes_xy = project(np.array([[float(r[f"{s}_mm"]) for s in "xyz"] for r in nd[:4]]), cam_k)[0]
        pic = Image.open(folder / fname)
        x0 = 0.08 + i * 2.48
        wid = 1.14
        panel_label(fig, x0, 3.66, tag_l, W, H, fontsize=8.5)
        ftxt(x0 + 0.24, 3.72, title_c, sz=5.4, ha="left", bold=True)
        for j in range(2):
            xj = x0 + j * 1.20
            ftxt(xj + wid / 2, 3.92, ["RGB", "GeoReg-3DGS"][j], sz=5.3, bold=True)
            ax_top = add_ax_in(fig, xj, 4.02, wid, 1.50, W, H)
            ax_bot = add_ax_in(fig, xj, 5.66, wid, 1.12, W, H)
            for m, g_ax in enumerate([ax_top, ax_bot]):
                xh, yh, span, h_in = [(cx, cy, w_sp, 1.50), (zx, zy, ww, 1.12)][m]
                dh = h_in / wid * span
                left, right, top, bottom = xh - span / 2, xh + span / 2, yh - dh / 2, yh + dh / 2
                if j == 0:
                    img = pic.crop(tuple(np.array([left, top, right, bottom]) * np.tile([pic.width / 1600, pic.height / 1067], 2)))
                    g_ax.imshow(img, extent=[left, right, bottom, top], interpolation="lanczos")
                else:
                    ids = np.flatnonzero((xy[:, 0] >= left) & (xy[:, 0] <= right) & (xy[:, 1] >= top) & (xy[:, 1] <= bottom) & (z > 0))
                    ids = ids[np.argsort(-z[ids])]
                    pt_s = ([0.18, 0.07, 0.16] if m == 0 else [0.85, 0.15, 0.65])[i]
                    g_ax.scatter(*xy[ids].T, s=pt_s, c=rgb[ids], linewidths=0, rasterized=True)
                    if i == 2 and m == 1:
                        # Pure-black text & pure-black leaders (colors stay on node dots only!)
                        for idx_n, (nx, ny) in enumerate(nodes_xy):
                            dot_c = C_RED if idx_n in (1, 2) else C_MAIN
                            g_ax.scatter(nx, ny, s=16, fc=dot_c, ec=BLACK, lw=0.45, zorder=5)
                            xt = nx + (34 if idx_n in (1, 2) else -34)
                            g_ax.annotate(nd[idx_n]["node"], (nx, ny), xytext=(xt, ny),
                                          ha="center", va="center", fontsize=5.3, fontweight="bold", color=BLACK,
                                          arrowprops=dict(arrowstyle="-", lw=0.55, color=BLACK), zorder=6)
                g_ax.set(xlim=(left, right), ylim=(bottom, top), xticks=[], yticks=[])
                g_ax.set_aspect("equal")
                for sp in g_ax.spines.values():
                    if m == 0:
                        sp.set(color=BLACK, lw=0.5)
                    else:
                        sp.set(color=C_RED, lw=0.75, ls="--")
            ax_top.add_patch(Rectangle((left, top), ww, dh, fill=False, ec=C_RED, lw=0.85, ls="--"))
            for ux in (left, right):
                fig.add_artist(ConnectionPatch((ux, bottom), (ux, top), coordsA=ax_top.transData,
                                               coordsB=ax_bot.transData, color=C_RED, lw=0.55, ls="--", zorder=15))
        pic.close()

    paths = save_v2(fig, BASE, "Fig8_failure_attribution_cases_v2", dpi=400)
    for k, p in paths.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
