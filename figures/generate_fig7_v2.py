"""COMPAG V2 Figure 7: Local junction refinement (TJR) localization, 3D spheres, shift propagation, and cost.

Pure English, 100% pure black text, zero text background boxes, 5-panel high-density layout (a)-(e).
Major V2 upgrade:
- Adds Panel (b): two real 15 mm local-sphere 3D point clouds showing real T0 -> T3 node refinement
- Removes all colored text and multi-line descriptive footnotes; closed 4-sided pure-black COMPAG axes
Run with:
  <LOCAL_CONDA_ENVS>/science-plot/bin/python generate_fig7_v2.py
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
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch
from matplotlib.ticker import NullLocator

import fig_common_v2 as fc
from fig_common_v2 import (
    ROOT, EXP, BLACK, C_MAIN, C_BASE, C_LIGHT, C_ORANGE, C_GREEN, C_RED, C_SKY,
    add_ax_in, panel_label, style_ax, read_ply_xyzrgb, project_3d, save_v2
)

V_DIR = EXP / "results/27/20261206_stage4_tjr_bfs_v2_6_g4c_fix"
Q_DIR = EXP / "results/33A/20261207_stage5_pcc_formal_v4"
P26 = EXP / "results/26/20261206_stage4_tjr_bfs_v2_6_g4c_fix/associations/admitted"
CONDITIONS = ("clear", "axil_occluded")
SEEDS = ("6350140", "6350141", "6350142")


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_data():
    a = read_rows(V_DIR / "t_group_comparison.csv")
    variants = ["T0", "T1", "T2", "T3", "T4", "T3", "T3-no-xday", "T3-no-comp", "T3-no-mv", "T3-single-branch", "T3-with-uv-ridge"]
    vals = []
    for i, m in enumerate(variants):
        g = [r for r in a if r["group"] == m and (i < 5 or r["seed"] == "792")]
        ma = np.array([float(r["active_mae_mm"]) for r in g])
        mean = float(ma.mean())
        sd = float(ma.std(ddof=1)) if len(g) > 1 else 0.0
        f1 = float(np.mean([float(r["ita_edge_f1_25"]) for r in g]))
        vals.append((mean, sd, f1))
    gain = 100.0 * (vals[3][2] / vals[0][2] - 1.0)

    obs = read_rows(Q_DIR / "tjr_formal_all_trials.csv")
    def extract(arm, key="delta_S_mm"):
        lk = {(r["seed"], r["condition"]): float(r[key]) for r in obs if r["arm"] == arm}
        return np.array([[lk[s, c] for s in SEEDS] for c in CONDITIONS])

    init = abs(extract("Unrefined-Init"))
    same = extract("T3-Same-Identity")
    effect = abs(extract("T3-Neighbor-Mismatch") - same)
    direct = abs(extract("Direct-Mismatch-Endpoint"))
    bounds = lambda x: f"{x.min():.3f}–{x.max():.3f}"
    ranges = [bounds(abs(g)) for g in same] + [f"≤ {effect.max():.3f}", bounds(direct)]

    resource = read_rows(V_DIR / "resource_runs.csv")
    tm, mem = [np.array([[float(r[m + "_" + key]) for r in resource] for m in ("roi", "whole")])
               for key in ("seconds", "mps_peak_mib")]

    # Real 15 mm local sphere examples from BFS 06-20 (N11: 3.03 mm shift) & BFS 06-24 (N04)
    t0_s = json.loads((P26 / "T0/792/candidates_frozen.json").read_text())["scans"]
    t3_s = json.loads((P26 / "T3/792/candidates_frozen.json").read_text())["scans"]
    spheres = []
    for day, nid in [("2025-06-20", "N11"), ("2025-06-24", "N04")]:
        xyz, rgb = read_ply_xyzrgb(EXP / f"results/13/20261203_bfs_phase2_full11_v7/BFS_{day}/b2/gaussian_surface_mm.ply")
        n0 = next(n for n in t0_s[day]["nodes"] if n["id"] == nid)
        p0 = np.array(n0["xyz"], float)
        # Nearest refined node in T3 (physical axil correspondence)
        t3_pts = np.array([n["xyz"] for n in t3_s[day]["nodes"]], float)
        j_near = int(np.argmin(np.linalg.norm(t3_pts - p0, axis=1)))
        p3 = t3_pts[j_near]
        shift = float(np.linalg.norm(p3 - p0))
        az = float(n0.get("ray_azimuth_deg", 0.0)) + 90.0
        m_ball = np.linalg.norm(xyz - p0, axis=1) <= 15.0
        spheres.append((day[5:], nid, xyz[m_ball], rgb[m_ball], p0, p3, shift, az))
    return (vals, gain), (init, abs(same), effect, direct, ranges), (resource, tm, mem), spheres


def main():
    fc.apply_compag_style()
    (vals, gain), (init, same_abs, effect, direct, ranges), (resource, tm, mem), spheres = load_data()

    W, H = 7.48, 6.60
    fig = plt.figure(figsize=(W, H), dpi=400, facecolor="#FFFFFF")

    def ftxt(x, y, s, sz=5.8, ha="center", va="center", bold=False):
        fig.text(x / W, 1.0 - y / H, s, fontsize=sz, color=BLACK, ha=ha, va=va,
                 fontweight="bold" if bold else "normal", zorder=20)

    # =========================================================================
    # PANEL (a): T0-T4 Control & T3 Component Ablation (Localization MAE + Direct F1)
    # =========================================================================
    panel_label(fig, 0.04, 0.04, "(a)", W, H, fontsize=8.8)
    names_a = ["T0", "T1", "T2", "T3", "T4", "T3", "-Xday", "-Comp", "-MV", "1-br", "+Ridge"]
    sets = [(0, 5, 0.44, 3.06, "T0–T4 control (37 nodes)"), (5, 11, 3.92, 3.50, "T3 ablation (seed 792)")]
    for l_i, r_i, x0, wb, ttl in sets:
        ftxt(x0 + wb / 2, 0.12, ttl, sz=6.0, bold=True)
        ax_top = add_ax_in(fig, x0, 0.24, wb, 0.94, W, H)
        ax_bot = add_ax_in(fig, x0, 1.24, wb, 0.62, W, H)
        style_ax(ax_top, grid_y=False); style_ax(ax_bot, grid_y=False)
        for g in (ax_top, ax_bot):
            g.set_xlim(-0.55, r_i - l_i - 0.45)
        ax_top.set(ylim=(0, 4.05), yticks=[0, 1, 2, 3], xticks=[])
        ax_bot.set(ylim=(0, 0.26), yticks=[0.0, 0.1, 0.2], xticks=range(r_i - l_i))
        ax_bot.set_xticklabels(names_a[l_i:r_i], fontsize=5.4)
        ax_bot.tick_params(axis="x", length=0, pad=2.5)
        if l_i == 0:
            ax_top.set_ylabel("MAE (mm)", fontsize=5.9, labelpad=1.5)
            ax_bot.set_ylabel("Direct F1", fontsize=5.9, labelpad=1.5)
            ax_bot.text(0.98, 0.92, f"+{gain:.1f}% vs T0", transform=ax_bot.transAxes,
                        fontsize=5.2, fontweight="bold", color=BLACK, ha="right", va="top")
        for j, (m, sd, f1) in enumerate(vals[l_i:r_i]):
            col = C_MAIN if (l_i + j) in (3, 5) else "#B9D3E3"
            ax_top.bar(j, m, width=0.52, color=col, edgecolor=BLACK, lw=0.45, zorder=3)
            if sd:
                ax_top.errorbar(j, m, yerr=sd, capsize=2.2, fmt="none", ecolor=BLACK, lw=0.65, capthick=0.65, zorder=4)
            ax_top.text(j, m + sd + 0.12, f"{m:.3f}", ha="center", va="bottom", fontsize=5.1, color=BLACK)
            ax_bot.plot(j, f1, "o", color=C_ORANGE, mec=BLACK, mew=0.4, ms=3.8, zorder=4)
            ax_bot.text(j, f1 + 0.025, f"{f1:.4f}", ha="center", va="bottom", fontsize=5.0, color=BLACK)
        ax_bot.plot(range(r_i - l_i), [row[2] for row in vals[l_i:r_i]], color=C_ORANGE, lw=0.75, ls="--", zorder=2)

    # =========================================================================
    # PANEL (b): NEW! Real 15 mm Local-Sphere 3D Point Clouds (T0 -> T3 Refinement)
    # =========================================================================
    panel_label(fig, 0.04, 2.12, "(b)", W, H, fontsize=8.8)
    ftxt(1.22, 2.18, "Real 15 mm local spheres", sz=5.8, bold=True)
    for k_s, (d_s, nid, pts_b, rgb_b, p0, p3, sh, az) in enumerate(spheres):
        ax_s = add_ax_in(fig, 0.14 + k_s * 1.12, 2.34, 1.04, 1.12, W, H)
        ub, vb, db = project_3d(pts_b, p0, az_deg=az, el_deg=12.0)
        o_b = np.argsort(db)
        u3, v3, _ = project_3d(p3[None, :], p0, az_deg=az, el_deg=12.0)
        ax_s.add_patch(Circle((0, 0), 15.0, facecolor="#F7F9FA", edgecolor=BLACK, lw=0.65, ls="--", zorder=0))
        ax_s.scatter(ub[o_b], vb[o_b], c=rgb_b[o_b], s=1.1, linewidths=0, alpha=0.88, rasterized=True, zorder=2)
        ax_s.scatter([0], [0], s=20, c=C_ORANGE, marker="^", ec=BLACK, lw=0.45, zorder=6)
        ax_s.scatter([u3[0]], [v3[0]], s=20, c=C_MAIN, marker="o", ec=BLACK, lw=0.45, zorder=7)
        if np.hypot(u3[0], v3[0]) > 0.35:
            ax_s.annotate("", xy=(u3[0], v3[0]), xytext=(0, 0),
                          arrowprops=dict(arrowstyle="-|>", mutation_scale=6.5, color=C_RED, lw=0.95), zorder=8)
        ax_s.set(xlim=(-17.6, 17.6), ylim=(-20.4, 20.2), aspect="equal"); ax_s.axis("off")
        ax_s.text(0, 19.6, f"BFS {d_s} {nid}", fontsize=5.2, fontweight="bold", color=BLACK, ha="center", va="top")
        ax_s.text(0, -19.8, f"Shift: {sh:.2f} mm", fontsize=5.1, color=BLACK, ha="center", va="bottom")
        if k_s == 1:
            ax_s.plot([12.0, 17.0], [-16.6, -16.6], color=BLACK, lw=0.95)
            ax_s.text(14.5, -18.0, "5 mm", fontsize=4.8, color=BLACK, ha="center", va="top")
    fig.legend(
        [Line2D([], [], marker="^", mfc=C_ORANGE, mec=BLACK, mew=0.45, ls="none", ms=4.0),
         Line2D([], [], marker="o", mfc=C_MAIN, mec=BLACK, mew=0.45, ls="none", ms=4.0)],
        ["T0 init", "T3 refined"], loc="center", bbox_to_anchor=(1.22 / W, 1.0 - 3.60 / H),
        ncol=2, frameon=False, fontsize=5.3, handletextpad=0.25, columnspacing=0.6
    )

    # =========================================================================
    # PANEL (c): REAL Multi-View Greenhouse RGB Axil Reprojections (Replaces synthetic green-bar renders!)
    #            Links 1-to-1 with Panel (b)'s real 3D spheres: 06-24 N04 (clear) & 06-20 N11 (occluded)
    # =========================================================================
    panel_label(fig, 2.34, 2.12, "(c)", W, H, fontsize=8.8)
    ftxt(3.38, 2.18, "Real multi-view axils", sz=5.7, bold=True)
    real_rows = [
        ("06-24\nN04", spheres[1][4], spheres[1][5],
         EXP / "results/09/20261202_ita_bfs_full11_v5/BFS_2025-06-24/poses.json",
         EXP / "results/10/20261202_ita_bfs_full11_v6/BFS_2025-06-24/calibration.json",
         ROOT / "TomatoPGT数据集/Mendeley/TomatoPGT A 3D point cloud dataset of tomato plant/TomatoPGT_v1.0/RGB_IMAGE/Beef_Steak_RGB_IMG/BS6_24_2025",
         [0, 22, 44]),
        ("06-20\nN11", spheres[0][4], spheres[0][5],
         EXP / "results/09/20261202_bfs_followup/BFS_2025-06-20/poses.json",
         EXP / "results/10/20261202_bfs_followup/BFS_2025-06-20/calibration.json",
         ROOT / "TomatoPGT数据集/Mendeley/TomatoPGT A 3D point cloud dataset of tomato plant/TomatoPGT_v1.0/RGB_IMAGE/Beef_Steak_RGB_IMG/BS6_20_2025",
         [0, 11, 44]),
    ]
    for j_v, v_lbl in enumerate(["View 1", "View 2", "View 3"]):
        ftxt(2.88 + j_v * 0.54, 2.31, v_lbl, sz=5.2, bold=True)
    for r_i, (row_lbl, p0_w, p3_w, pose_p, cal_p, img_dir, view_ks) in enumerate(real_rows):
        pose_d = json.loads(pose_p.read_text())
        cal_d = json.loads(cal_p.read_text())
        pts_w = np.vstack([p0_w, p3_w])
        sfm = (pts_w - cal_d["translation_mm"]) @ np.array(cal_d["rotation"]) / cal_d["scale_mm_per_sfm_unit"]
        f_cam, cx_c, cy_c, dist_c = pose_d["camera"]["params"]
        ftxt(2.57, 2.66 + r_i * 0.57, row_lbl, sz=5.0, ha="right", bold=True)
        for j_v, vk in enumerate(view_ks):
            im_meta = pose_d["images"][vk]
            M = np.array(im_meta["world_to_camera"])
            q_cam = sfm @ M[:3, :3].T + M[:3, 3]
            xy_p = q_cam[:, :2] / q_cam[:, 2:3]
            xy_p = xy_p * (1 + dist_c * (xy_p**2).sum(1, keepdims=True)) * f_cam + [cx_c, cy_c]
            im_full = Image.open(img_dir / im_meta["image"])
            sx, sy = im_full.width / 1600.0, im_full.height / 1067.0
            half = 90
            u_c, v_c = xy_p[0]
            crop = im_full.crop((int((u_c - half) * sx), int((v_c - half) * sy),
                                 int((u_c + half) * sx), int((v_c + half) * sy)))
            im_full.close()
            ax_r = add_ax_in(fig, 2.62 + j_v * 0.54, 2.40 + r_i * 0.57, 0.51, 0.51, W, H)
            ax_r.imshow(crop, extent=[u_c - half, u_c + half, v_c + half, v_c - half], interpolation="lanczos")
            ax_r.scatter([xy_p[0, 0]], [xy_p[0, 1]], s=11, c=C_ORANGE, marker="^", ec=BLACK, lw=0.4, zorder=5)
            ax_r.scatter([xy_p[1, 0]], [xy_p[1, 1]], s=11, c=C_MAIN, marker="o", ec=BLACK, lw=0.4, zorder=6)
            ax_r.set(xlim=(u_c - half, u_c + half), ylim=(v_c + half, v_c - half), xticks=[], yticks=[])
            for sp in ax_r.spines.values():
                sp.set(color=BLACK, lw=0.55)

    # =========================================================================
    # PANEL (d): Zero-Elongation Controlled Endpoint Shift Convergence & Mismatch Propagation
    # =========================================================================
    panel_label(fig, 4.28, 2.12, "(d)", W, H, fontsize=8.8)
    ax_d1 = add_ax_in(fig, 4.66, 2.36, 1.24, 1.16, W, H)
    style_ax(ax_d1, grid_y=False)
    ax_d1.set(ylim=(0, 0.59), xlim=(-0.35, 1.40), xticks=[0, 1], yticks=[0.0, 0.2, 0.4])
    ax_d1.set_xticklabels(["Init", "T3-Same"], fontsize=5.4)
    ax_d1.set_ylabel(r"$|\Delta S|$ (mm)", fontsize=5.8, labelpad=1.5)
    ax_d1.text(0.52, 0.54, "Init: 0.480 mm", ha="center", va="center", fontsize=5.1, color=BLACK)
    for i, (col, mk) in enumerate(zip([C_MAIN, C_ORANGE], ["o", "^"])):
        for j in range(3):
            x0 = (i - 0.5) * 0.22 + (j - 1) * 0.065
            x1 = 1 + (i - 0.5) * 0.34 + (j - 1) * 0.075
            ax_d1.plot([x0, x1], [init[i, j], same_abs[i, j]], c=col, lw=0.65, ls="-" if i == 0 else "--")
            ax_d1.scatter([x0, x1], [init[i, j], same_abs[i, j]], c=col, marker=mk, s=11, ec=BLACK, lw=0.3, zorder=4)
    ax_d1.text(0.14, 0.16, f"Clear:\n{ranges[0]}", fontsize=4.8, color=BLACK, ha="center", va="center")
    ax_d1.text(0.56, 0.018, f"Occl.: {ranges[1]}", fontsize=4.7, color=BLACK, ha="center", va="bottom")

    ax_d2 = add_ax_in(fig, 6.26, 2.34, 1.16, 1.18, W, H)
    style_ax(ax_d2, grid_y=False)
    ax_d2.set_yscale("log")
    ax_d2.set(xlim=(-0.55, 1.55), ylim=(0.0001, 20), xticks=[0, 1], yticks=[0.0001, 0.001, 0.01, 0.1, 1, 10])
    ax_d2.set_xticklabels(["Partner", "3 mm"], fontsize=5.4)
    ax_d2.set_yticklabels(["1e-4", "1e-3", "0.01", "0.1", "1", "10"], fontsize=5.0)
    ax_d2.yaxis.set_minor_locator(NullLocator())
    ax_d2.set_ylabel("Shift (mm)", fontsize=5.7, labelpad=1.2)
    for j, m_v in enumerate([effect, direct]):
        for i, (col, mk) in enumerate(zip([C_MAIN, C_ORANGE], ["o", "^"])):
            ax_d2.scatter(j + (i - 0.5) * 0.34 + np.arange(-1, 2) * 0.09, m_v[i], c=col, marker=mk,
                          s=13, ec=BLACK, lw=0.3, zorder=4)
        ax_d2.text(j, 0.06 if j == 0 else 6.0, ranges[2 + j], ha="center", va="bottom", fontsize=5.0, color=BLACK)
    fig.legend(
        [Line2D([], [], marker="o", mfc=C_MAIN, mec=BLACK, mew=0.35, ls="none", ms=3.8),
         Line2D([], [], marker="^", mfc=C_ORANGE, mec=BLACK, mew=0.35, ls="none", ms=3.8)],
        ["Clear", "Axil occluded"], loc="center", bbox_to_anchor=(5.95 / W, 1.0 - 2.18 / H),
        ncol=2, frameon=False, fontsize=5.3, handletextpad=0.25, columnspacing=0.7
    )

    # =========================================================================
    # PANEL (e): BFS 4-Date Local 15 mm vs Whole-Plant Runtime & Peak Memory
    # =========================================================================
    panel_label(fig, 0.04, 3.88, "(e)", W, H, fontsize=8.8)
    fig.legend(
        [Patch(fc=C_MAIN, ec=BLACK, lw=0.45), Patch(fc=C_LIGHT, ec=BLACK, lw=0.45)],
        ["15 mm local sphere", "Whole plant"], loc="center", bbox_to_anchor=(3.95 / W, 1.0 - 3.96 / H),
        ncol=2, frameon=False, fontsize=5.6, handlelength=1.0, columnspacing=0.9
    )
    e_specs = [
        (tm, 0.48, 3.24, "Runtime (s)", 1220, [0, 300, 600, 900, 1200], "Total: 47.7 → 20.6 min (-56.8%)"),
        (mem, 4.18, 3.24, "Peak MPS memory (MiB)", 3250, [0, 1000, 2000, 3000], "Peak reduction: 27.8%–45.0%"),
    ]
    for dat, x0, wb, ylab, ylim_m, yticks, tag_s in e_specs:
        ax_e = add_ax_in(fig, x0, 4.20, wb, 2.02, W, H)
        style_ax(ax_e, grid_y=False)
        ax_e.set(xlim=(-0.55, 3.55), ylim=(0, ylim_m), xticks=range(4), yticks=yticks, ylabel=ylab)
        ax_e.set_xticklabels([r["date"] for r in resource], fontsize=5.7)
        ax_e.tick_params(axis="x", length=0, pad=2.5)
        for i, col in enumerate([C_MAIN, C_LIGHT]):
            xp = np.arange(4) + (i - 0.5) * 0.34
            ax_e.bar(xp, dat[i], width=0.31, color=col, edgecolor=BLACK, lw=0.45, zorder=3)
            for ux, zx in zip(xp, dat[i]):
                ax_e.text(ux, zx + ylim_m * 0.025, f"{zx:,.1f}", ha="center", va="bottom", fontsize=5.1, color=BLACK)
        ax_e.text(0.50, 0.94, tag_s, transform=ax_e.transAxes, fontsize=5.5, fontweight="bold",
                  color=BLACK, ha="center", va="top")

    paths = save_v2(fig, BASE, "Fig7_tjr_localization_cost_v2", dpi=400)
    for k, p in paths.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
