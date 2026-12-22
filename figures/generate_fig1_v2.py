"""COMPAG V2 Figure 1: Overall architecture (pure English, pure black text, zero text background boxes).

Run with:
  <LOCAL_CONDA_ENVS>/science-plot/bin/python generate_fig1_v2.py
"""
import csv
import json
import sys
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))

import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, ConnectionPatch
from matplotlib.lines import Line2D

import fig_common_v2 as fc
from fig_common_v2 import (
    ROOT, EXP, BLACK, C_MAIN, C_BASE, C_LIGHT, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_GOLD, C_TEAL,
    add_ax_in, panel_label, style_ax, add_scale_bar,
    read_ply_xyzrgb, project_3d, clean_plant_cloud, load_crop_rgb, load_masked_cutout, save_v2
)


def load_pheno4d_t06():
    with zipfile.ZipFile(ROOT / "Pheno4D数据集/Pheno4D.zip") as z:
        with z.open("Tomato06/T06_0324_a.txt") as f:
            arr = np.loadtxt(f)
    m = arr[:, 3] > 0
    return arr[m, :3], arr[m, 3].astype(int)


def draw_section_box(fig, x, y, w, h, W, H, tag, title):
    """Draw a minimal dashed frame (zero fill) and pure-black bold panel tag + concise title."""
    rect = Rectangle(
        (x / W, 1.0 - (y + h) / H), w / W, h / H,
        fill=False, edgecolor="#555555", linewidth=0.55, linestyle="--",
        transform=fig.transFigure, zorder=2
    )
    fig.patches.append(rect)
    fig.text(
        (x + 0.06) / W, 1.0 - (y + 0.045) / H, f"{tag}  {title}",
        fontsize=7.6, fontweight="bold", color=BLACK, ha="left", va="top", zorder=20
    )


def draw_flow_arrow(fig, x0, y0, x1, y1, W, H, lw=0.85, ls="-"):
    arr = FancyArrowPatch(
        (x0 / W, 1.0 - y0 / H), (x1 / W, 1.0 - y1 / H),
        arrowstyle="-|>,head_length=3.6,head_width=2.1",
        color=BLACK, linewidth=lw, linestyle=ls,
        transform=fig.transFigure, zorder=18
    )
    fig.patches.append(arr)


def main():
    fc.apply_compag_style()
    rng = np.random.default_rng(2026)

    # -------------------------------------------------------------------------
    # Load 100% real project data
    # -------------------------------------------------------------------------
    rgb24_dir = ROOT / "TomatoPGT数据集/Mendeley/TomatoPGT A 3D point cloud dataset of tomato plant/TomatoPGT_v1.0/RGB_IMAGE/Beef_Steak_RGB_IMG/BS6_24_2025"
    mask24_dir = EXP / "results/08/20261203_bfs_phase2_full11_v7_3/BFS_2025-06-24/plant_masks"
    marker24_img = EXP / "results/10/20261202_ita_bfs_full11_v5/BFS_2025-06-24/marker_overlays/DSC09848.JPG"
    rgb721_img = ROOT / "TomatoPGT数据集/Mendeley/TomatoPGT A 3D point cloud dataset of tomato plant/TomatoPGT_v1.0/RGB_IMAGE/Beef_Steak_RGB_IMG/BS7_21_2025/DSC01795.JPG"

    xyz24_raw, rgb24_raw = read_ply_xyzrgb(EXP / "results/13/20261203_bfs_phase2_full11_v7/BFS_2025-06-24/b2/gaussian_surface_mm.ply")
    xyz20_raw, rgb20_raw = read_ply_xyzrgb(EXP / "results/13/20261203_bfs_phase2_full11_v7/BFS_2025-06-20/b2/gaussian_surface_mm.ply")
    xyz721_raw, rgb721_raw = read_ply_xyzrgb(EXP / "results/13/20261203_bfs_phase2_full11_v7/BFS_2025-07-21/b2/gaussian_surface_mm.ply")
    xyz24, rgb24 = clean_plant_cloud(xyz24_raw, rgb24_raw)
    xyz20, rgb20 = clean_plant_cloud(xyz20_raw, rgb20_raw)

    secs24 = list(csv.DictReader((EXP / "results/14/20261204_bfs_phase2_full11_v7_7/BFS_2025-06-24/b2_attachment/sections.csv").open(encoding="utf-8")))
    nods24 = list(csv.DictReader((EXP / "results/14/20261204_bfs_phase2_full11_v7_7/BFS_2025-06-24/b2_attachment/nodes.csv").open(encoding="utf-8")))
    secs20 = list(csv.DictReader((EXP / "results/14/20261204_bfs_phase2_full11_v7_7/BFS_2025-06-20/b2_attachment/sections.csv").open(encoding="utf-8")))
    nods20 = list(csv.DictReader((EXP / "results/14/20261204_bfs_phase2_full11_v7_7/BFS_2025-06-20/b2_attachment/nodes.csv").open(encoding="utf-8")))
    secs721 = list(csv.DictReader((EXP / "results/14/20261204_bfs_phase2_full11_v7_7/BFS_2025-07-21/b2_attachment/sections.csv").open(encoding="utf-8")))

    axis24 = np.array([[float(r["x"]), float(r["y"]), float(r["height_mm"])] for r in secs24])
    axis20 = np.array([[float(r["x"]), float(r["y"]), float(r["height_mm"])] for r in secs20])
    axis721 = np.array([[float(r["x"]), float(r["y"]), float(r["height_mm"])] for r in secs721])
    nod24_xyz = np.array([[float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"])] for r in nods24])
    nod20_xyz = np.array([[float(r["x_mm"]), float(r["y_mm"]), float(r["z_mm"])] for r in nods20])

    poses = json.loads((EXP / "results/09/20261202_ita_bfs_full11_v5/BFS_2025-06-24/poses.json").read_text(encoding="utf-8"))
    cal = json.loads((EXP / "results/10/20261202_ita_bfs_full11_v5/BFS_2025-06-24/calibration.json").read_text(encoding="utf-8"))
    s_mm = cal["scale_mm_per_sfm_unit"]
    R_cal = np.array(cal["rotation"])
    t_cal = np.array(cal["translation_mm"])
    cams_m, cams_h = [], []
    for im in poses["images"]:
        M = np.array(im["world_to_camera"])
        c_mm = s_mm * (R_cal @ (-M[:3, :3].T @ M[:3, 3])) + t_cal
        (cams_h if im["split"] == "holdout" else cams_m).append(c_mm)
    cams_m, cams_h = np.array(cams_m), np.array(cams_h)
    p4d_xyz, p4d_lbl = load_pheno4d_t06()

    # -------------------------------------------------------------------------
    # Master Canvas: exact COMPAG full double-column width 7.48 in (190 mm)
    # -------------------------------------------------------------------------
    W, H = 7.48, 7.15
    fig = plt.figure(figsize=(W, H), dpi=400, facecolor="#FFFFFF")

    M = 0.08
    BW = W - 2 * M
    # Four tightly structured tiers
    yA, hA = 0.06, 1.56
    yB, hB = 1.70, 1.72
    yC, hC = 3.50, 1.88
    yD, hD = 5.46, 1.62

    draw_section_box(fig, M, yA, BW, hA, W, H, "(a)", "Cross-date confounding mechanisms")
    draw_section_box(fig, M, yB, BW, hB, W, H, "(b)", "Metric thin-stem reconstruction and stem-graph construction (Eqs. 1–2)")
    draw_section_box(fig, M, yC, BW, hC, W, H, "(c)", "Three-stage topology–geometry decoupling (Eqs. 3–12)")
    draw_section_box(fig, M, yD, BW, hD, W, H, "(d)", "Multi-source verification and fixed-denominator attribution")

    # Vertical faint separators inside (a)
    for sx in (2.56, 5.04):
        fig.lines.append(Line2D([sx / W, sx / W], [1 - (yA + hA - 0.08) / H, 1 - (yA + 0.24) / H],
                                color="#CCCCCC", lw=0.55, transform=fig.transFigure))

    # =========================================================================
    # TIER (a): 3 Real-data physical confounders
    # =========================================================================
    # a1: Skipped-node bridging
    ax_a1 = add_ax_in(fig, 0.16, yA + 0.25, 2.32, 1.10, W, H)
    stem_crop = load_crop_rgb(rgb24_dir / "DSC09848.JPG", (0.48, 0.20, 0.77, 0.72))
    ax_a1.set_xlim(0, 2.36); ax_a1.set_ylim(0, 1.12); ax_a1.axis("off")
    ax_a1.imshow(stem_crop, extent=[0.02, 1.00, 0.02, 0.96], aspect="auto", zorder=1)
    ax_a1.add_patch(Rectangle((0.02, 0.02), 0.98, 0.94, fill=False, ec=BLACK, lw=0.55, zorder=2))
    ax_a1.scatter([0.44, 0.48, 0.54], [0.22, 0.50, 0.68], s=18, c=C_MAIN, ec="#FFFFFF", lw=0.55, zorder=5)
    ax_a1.plot([0.44, 0.48, 0.54], [0.22, 0.50, 0.68], color=C_MAIN, lw=1.4, zorder=4)
    ax_a1.text(0.51, 1.00, r"$t_1$ (complete)", fontsize=6.1, color=BLACK, ha="center", va="bottom")
    # Clean callouts outside left/right edge? Place minimal node labels with clean leader to right margin?
    # Actually place v1,v2,v3 in the clean gap between the two photos with thin black leader lines!
    for (px, py), (tx, ty), lbl in [
        ((0.44, 0.22), (1.16, 0.22), r"$v_1$"),
        ((0.48, 0.50), (1.16, 0.50), r"$v_2$"),
        ((0.54, 0.68), (1.16, 0.68), r"$v_3$"),
    ]:
        ax_a1.annotate(lbl, xy=(px + 0.02, py), xytext=(tx, ty), fontsize=6.0, color=BLACK,
                       ha="center", va="center",
                       arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.45, shrinkA=1, shrinkB=1), zorder=7)

    ax_a1.imshow(stem_crop, extent=[1.34, 2.32, 0.02, 0.96], aspect="auto", zorder=1)
    ax_a1.add_patch(Rectangle((1.34, 0.02), 0.98, 0.94, fill=False, ec=C_RED, lw=0.75, zorder=2))
    ax_a1.scatter([1.76, 1.86], [0.22, 0.68], s=18, c=C_MAIN, ec="#FFFFFF", lw=0.55, zorder=5)
    ax_a1.scatter([1.80], [0.50], s=42, facecolors="none", edgecolors=C_RED, lw=1.0, linestyles="--", zorder=5)
    ax_a1.plot([1.765, 1.835], [0.465, 0.535], color=C_RED, lw=0.95, zorder=6)
    ax_a1.plot([1.765, 1.835], [0.535, 0.465], color=C_RED, lw=0.95, zorder=6)
    ax_a1.annotate("", xy=(1.86, 0.67), xytext=(1.76, 0.23),
                   arrowprops=dict(arrowstyle="-|>", mutation_scale=7.5, color=C_RED, lw=1.15, ls="--",
                                   connectionstyle="arc3,rad=-0.42"), zorder=6)
    ax_a1.text(1.83, 1.00, r"$t_2$ ($v_2$ missed)", fontsize=6.1, color=BLACK, ha="center", va="bottom")
    fig.text(1.32 / W, 1 - (yA + hA - 0.06) / H, "Skipped-node bridging", fontsize=6.3, color=BLACK, ha="center", va="bottom")

    # a2: Real BFS 07-21 curved main stem point cloud (S vs D)
    ax_a2 = add_ax_in(fig, 2.66, yA + 0.25, 2.28, 1.10, W, H)
    tree721 = cKDTree(axis721)
    dists_s, _ = tree721.query(xyz721_raw, k=1)
    stem_pts_m = dists_s <= 6.5
    s721_xyz, s721_rgb = xyz721_raw[stem_pts_m], rgb721_raw[stem_pts_m]
    c721 = axis721.mean(axis=0)
    _, _, Vt721 = np.linalg.svd(axis721 - c721, full_matrices=False)
    ax721_2d = (axis721 - c721) @ Vt721[:2].T
    if ax721_2d[-1, 0] < ax721_2d[0, 0]:
        ax721_2d[:, 0] *= -1
        Vt721[0] *= -1
    if ax721_2d[len(ax721_2d) // 2, 1] < 0.5 * (ax721_2d[0, 1] + ax721_2d[-1, 1]):
        ax721_2d[:, 1] *= -1
        Vt721[1] *= -1
    idx_s7 = rng.choice(len(s721_xyz), min(11000, len(s721_xyz)), replace=False)
    p7_2d = (s721_xyz[idx_s7] - c721) @ Vt721[:2].T

    arc721 = float(np.sum(np.linalg.norm(np.diff(axis721, axis=0), axis=1)))
    chd721 = float(np.linalg.norm(axis721[-1] - axis721[0]))
    q721 = arc721 - chd721

    ax_a2.scatter(p7_2d[:, 0], p7_2d[:, 1], c=s721_rgb[idx_s7], s=0.9, alpha=0.42, linewidths=0, rasterized=True, zorder=1)
    chord_y = np.interp(ax721_2d[:, 0], [ax721_2d[0, 0], ax721_2d[-1, 0]], [ax721_2d[0, 1], ax721_2d[-1, 1]])
    ax_a2.fill_between(ax721_2d[:, 0], chord_y, ax721_2d[:, 1], color="#D6EAF8", alpha=0.55, zorder=2)
    ax_a2.plot(ax721_2d[:, 0], ax721_2d[:, 1], color=C_MAIN, lw=1.7, zorder=4)
    ax_a2.plot([ax721_2d[0, 0], ax721_2d[-1, 0]], [ax721_2d[0, 1], ax721_2d[-1, 1]],
               color=C_RED, lw=1.25, ls="--", zorder=5)
    ax_a2.scatter([ax721_2d[0, 0], ax721_2d[-1, 0]], [ax721_2d[0, 1], ax721_2d[-1, 1]],
                  s=22, c=C_MAIN, ec="#FFFFFF", lw=0.6, zorder=6)
    ax_a2.set_xlim(ax721_2d[:, 0].min() - 18, ax721_2d[:, 0].max() + 18)
    ax_a2.set_ylim(ax721_2d[:, 1].min() - 22, ax721_2d[:, 1].max() + 28)
    ax_a2.axis("off")
    # Pure black, zero-background concise labels
    ax_a2.text(0.01, 0.99, f"BFS 07-21: S = {arc721:.1f} mm, D = {chd721:.1f} mm, Q = {q721:.1f} mm",
               transform=ax_a2.transAxes, fontsize=5.8, color=BLACK, va="top", ha="left")
    peak_i = int(np.argmax(ax721_2d[:, 1]))
    ax_a2.annotate("Arc S", xy=(ax721_2d[peak_i, 0], ax721_2d[peak_i, 1]),
                   xytext=(ax721_2d[peak_i, 0] + 45, ax721_2d[peak_i, 1] + 10),
                   fontsize=6.0, color=BLACK, ha="left", va="center",
                   arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.5))
    ax_a2.annotate("Chord D", xy=(ax721_2d[40, 0], chord_y[40]),
                   xytext=(ax721_2d[40, 0] - 12, chord_y[40] - 14),
                   fontsize=6.0, color=BLACK, ha="center", va="top",
                   arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.5))
    ax_a2.text(0.99, 0.02, r"$\Delta S = \Delta D + \Delta Q$", transform=ax_a2.transAxes,
               fontsize=6.1, color=BLACK, ha="right", va="bottom")
    fig.text(3.80 / W, 1 - (yA + hA - 0.06) / H, "Bending-induced chord lag", fontsize=6.3, color=BLACK, ha="center", va="bottom")

    # a3: Asymmetric occlusion & common visible interval
    ax_a3 = add_ax_in(fig, 5.14, yA + 0.25, 2.18, 1.10, W, H)
    crop_early = load_crop_rgb(rgb24_dir / "DSC09857.JPG", (0.28, 0.14, 0.55, 0.65))
    crop_dense = load_crop_rgb(rgb721_img, (0.31, 0.12, 0.62, 0.74))
    ax_a3.set_xlim(0, 2.40); ax_a3.set_ylim(0, 1.12); ax_a3.axis("off")
    ax_a3.imshow(crop_early, extent=[0.02, 0.94, 0.02, 0.96], aspect="auto", zorder=1)
    ax_a3.imshow(crop_dense, extent=[1.46, 2.38, 0.02, 0.96], aspect="auto", zorder=1)
    ax_a3.add_patch(Rectangle((0.02, 0.02), 0.92, 0.94, fill=False, ec=BLACK, lw=0.55, zorder=2))
    ax_a3.add_patch(Rectangle((1.46, 0.02), 0.92, 0.94, fill=False, ec=BLACK, lw=0.55, zorder=2))
    # Shaded common interval & occluded top band
    ax_a3.add_patch(Rectangle((0.02, 0.28), 2.36, 0.28, facecolor=C_GREEN, alpha=0.16, edgecolor="none", zorder=3))
    ax_a3.plot([0.02, 2.38], [0.28, 0.28], color=C_GREEN, lw=0.85, ls="--", zorder=4)
    ax_a3.plot([0.02, 2.38], [0.56, 0.56], color=C_GREEN, lw=0.85, ls="--", zorder=4)
    ax_a3.add_patch(Rectangle((1.46, 0.56), 0.92, 0.40, facecolor=C_RED, alpha=0.14, edgecolor="none", zorder=3))
    ax_a3.text(0.48, 1.00, r"$t_1$ (sparse)", fontsize=6.1, color=BLACK, ha="center", va="bottom")
    ax_a3.text(1.92, 1.00, r"$t_2$ (occluded)", fontsize=6.1, color=BLACK, ha="center", va="bottom")
    ax_a3.text(1.20, 0.76, "Occluded", fontsize=5.8, color=BLACK, ha="center", va="center")
    ax_a3.text(1.20, 0.42, r"$I=[a,b]$", fontsize=6.1, color=BLACK, ha="center", va="center")
    fig.text(6.23 / W, 1 - (yA + hA - 0.06) / H, "Asymmetric occlusion drift", fontsize=6.3, color=BLACK, ha="center", va="bottom")

    # =========================================================================
    # TIER (b): 5-Step Real Front-end Pipeline
    # =========================================================================
    # b1: Camera ring + real RGB cascade
    ax_b1t = add_ax_in(fig, 0.16, yB + 0.24, 1.24, 0.62, W, H)
    ctr24 = np.array([26.0, 52.0, 48.0])
    um, vm, _ = project_3d(cams_m, ctr24, az_deg=35, el_deg=34)
    uh, vh, _ = project_3d(cams_h, ctr24, az_deg=35, el_deg=34)
    idx_tiny = rng.choice(len(xyz24), 3500, replace=False)
    up, vp, dp = project_3d(xyz24[idx_tiny], ctr24, az_deg=35, el_deg=34)
    ord_p = np.argsort(dp)
    ax_b1t.scatter(up[ord_p], vp[ord_p], c=rgb24[idx_tiny][ord_p], s=0.45, linewidths=0, rasterized=True, zorder=3)
    ax_b1t.scatter(um, vm, s=7, c=C_MAIN, marker="^", ec="#FFFFFF", lw=0.2, zorder=4)
    ax_b1t.scatter(uh, vh, s=9, c=C_RED, marker="s", ec="#FFFFFF", lw=0.25, zorder=5)
    ax_b1t.set_aspect("equal")
    ax_b1t.set_xlim(min(um.min(), uh.min()) - 22, max(um.max(), uh.max()) + 22)
    ax_b1t.set_ylim(min(vm.min(), vh.min()) - 14, max(vm.max(), vh.max()) + 85)
    ax_b1t.axis("off")
    ax_b1t.text(0.50, 1.00, r"56 views ($\Delta\theta > 8^\circ$)", transform=ax_b1t.transAxes,
                fontsize=5.8, color=BLACK, ha="center", va="top")

    ax_b1b = add_ax_in(fig, 0.16, yB + 0.86, 1.24, 0.60, W, H)
    ax_b1b.set_xlim(0, 1); ax_b1b.set_ylim(0, 1); ax_b1b.axis("off")
    im_back1 = load_crop_rgb(rgb24_dir / "DSC09868.JPG", (0.28, 0.14, 0.76, 0.85))
    im_back2 = load_crop_rgb(rgb24_dir / "DSC09887.JPG", (0.25, 0.14, 0.73, 0.85))
    im_front = load_crop_rgb(marker24_img, (0.34, 0.16, 0.86, 0.88))
    for k, (im_k, ex) in enumerate([
        (im_back1, [0.02, 0.54, 0.18, 0.96]),
        (im_back2, [0.22, 0.74, 0.10, 0.88]),
        (im_front, [0.42, 0.98, 0.02, 0.82]),
    ]):
        ax_b1b.imshow(im_k, extent=ex, aspect="auto", zorder=k * 2 + 1)
        ax_b1b.add_patch(Rectangle((ex[0], ex[2]), ex[1] - ex[0], ex[3] - ex[2],
                                   fill=False, ec=BLACK, lw=0.5, zorder=k * 2 + 2))
    fig.text(0.78 / W, 1 - (yB + hB - 0.06) / H, "Multi-view scaling (Eq. 1)", fontsize=6.1, color=BLACK, ha="center", va="bottom")

    draw_flow_arrow(fig, 1.44, yB + 0.88, 1.62, yB + 0.88, W, H)

    # b2: GeoStem-Mask cutout
    ax_b2 = add_ax_in(fig, 1.66, yB + 0.25, 1.15, 1.21, W, H)
    cutout = load_masked_cutout(rgb24_dir / "DSC09848.JPG", mask24_dir / "DSC09848.JPG.png", (0.43, 0.16, 0.84, 0.80))
    ax_b2.imshow(cutout)
    hm, wm = cutout.shape[:2]
    ax_b2.add_patch(Rectangle((wm * 0.34, hm * 0.62), wm * 0.19, hm * 0.26,
                              fill=False, ec=C_ORANGE, lw=0.95, ls="--", zorder=5))
    for sp in ax_b2.spines.values():
        sp.set_edgecolor(BLACK); sp.set_linewidth(0.55)
    ax_b2.set_xticks([]); ax_b2.set_yticks([])
    fig.text(2.235 / W, 1 - (yB + hB - 0.06) / H, "GeoStem-Mask", fontsize=6.1, color=BLACK, ha="center", va="bottom")

    draw_flow_arrow(fig, 2.85, yB + 0.88, 3.03, yB + 0.88, W, H)

    # b3: GeoReg-3DGS (B2) colored point cloud
    ax_b3 = add_ax_in(fig, 3.06, yB + 0.24, 1.28, 1.24, W, H)
    idx_b3 = rng.choice(len(xyz24), min(32000, len(xyz24)), replace=False)
    u24, v24, d24 = project_3d(xyz24[idx_b3], ctr24, az_deg=210, el_deg=11)
    ord24 = np.argsort(d24)
    ax_b3.scatter(u24[ord24], v24[ord24], c=rgb24[idx_b3][ord24], s=0.55, linewidths=0, rasterized=True)
    sec_z36 = min(secs24, key=lambda r: abs(float(r["height_mm"]) - 36.4))
    p_z36 = np.array([[float(sec_z36["x"]), float(sec_z36["y"]), float(sec_z36["height_mm"])]])
    uz36, vz36, _ = project_3d(p_z36, ctr24, az_deg=210, el_deg=11)
    ax_b3.add_patch(Rectangle((uz36[0] - 9, vz36[0] - 9), 18, 18,
                              fill=False, ec=C_RED, lw=0.95, ls="--", zorder=6))
    ax_b3.set_aspect("equal"); ax_b3.margins(0.05); ax_b3.axis("off")
    ax_b3.text(0.02, 0.98, r"$L_z + L_\sigma$", transform=ax_b3.transAxes, fontsize=6.0, color=BLACK, va="top", ha="left")
    add_scale_bar(ax_b3, 20.0, "20 mm", loc="lower left", pad_x=0.04, pad_y=0.04, lw=1.1, fontsize=5.4, text_offset_frac=0.04)
    fig.text(3.70 / W, 1 - (yB + hB - 0.06) / H, "GeoReg-3DGS (Eq. 2)", fontsize=6.1, color=BLACK, ha="center", va="bottom")

    # b4: Zoom-in 8-sector thin-stem slice
    ax_b4 = add_ax_in(fig, 4.54, yB + 0.27, 1.18, 1.18, W, H)
    cx36, cy36, z36, r36 = float(sec_z36["x"]), float(sec_z36["y"]), float(sec_z36["height_mm"]), float(sec_z36["radius_mm"])
    rad_xy = np.hypot(xyz24_raw[:, 0] - cx36, xyz24_raw[:, 1] - cy36)
    sl_m = (np.abs(xyz24_raw[:, 2] - z36) <= 0.65) & (rad_xy >= 0.38 * r36) & (rad_xy <= 1.65 * r36)
    sl_xy, sl_rgb = xyz24_raw[sl_m, :2] - np.array([cx36, cy36]), rgb24_raw[sl_m]
    R_plot = 2.60
    for k in range(8):
        th = k * np.pi / 4.0
        ax_b4.plot([0, R_plot * np.cos(th)], [0, R_plot * np.sin(th)], color="#BBBBBB", lw=0.5, ls=":", zorder=1)
    ax_b4.add_patch(Circle((0, 0), R_plot, fill=False, ec="#CCCCCC", lw=0.55, zorder=1))
    ax_b4.scatter(sl_xy[:, 0], sl_xy[:, 1], c=sl_rgb, s=6.5, ec=BLACK, lw=0.18, alpha=0.95, zorder=3)
    ax_b4.add_patch(Circle((0, 0), r36, fill=False, ec=C_MAIN, lw=1.25, zorder=4))
    ax_b4.scatter([0], [0], s=22, c=C_RED, marker="+", lw=1.2, zorder=5)
    ax_b4.set_xlim(-3.2, 3.2); ax_b4.set_ylim(-3.1, 3.6); ax_b4.set_aspect("equal")
    for sp in ax_b4.spines.values():
        sp.set_edgecolor(C_RED); sp.set_linestyle("--"); sp.set_linewidth(0.85)
    ax_b4.set_xticks([]); ax_b4.set_yticks([])
    ax_b4.text(0.50, 0.96, f"z={z36:.1f} mm, r={r36:.2f} mm", transform=ax_b4.transAxes,
               fontsize=5.5, color=BLACK, ha="center", va="top")
    add_scale_bar(ax_b4, 1.0, "1 mm", loc="lower left", pad_x=0.06, pad_y=0.06, lw=1.1, fontsize=5.4, text_offset_frac=0.04)
    fig.text(5.13 / W, 1 - (yB + hB - 0.06) / H, "8-sector slice (8/8)", fontsize=6.1, color=BLACK, ha="center", va="bottom")

    for (ya, yb) in [(vz36[0] + 9, 3.6), (vz36[0] - 9, -3.1)]:
        con_zoom = ConnectionPatch(
            xyA=(uz36[0] + 9, ya), coordsA=ax_b3.transData,
            xyB=(-3.2, yb), coordsB=ax_b4.transData,
            color=C_RED, lw=0.75, ls="--", zorder=16
        )
        fig.add_artist(con_zoom)

    draw_flow_arrow(fig, 5.77, yB + 0.88, 5.95, yB + 0.88, W, H)

    # b5: GeoStem-Graph
    ax_b5 = add_ax_in(fig, 5.98, yB + 0.24, 1.32, 1.24, W, H)
    ax_b5.scatter(u24[ord24], v24[ord24], c=rgb24[idx_b3][ord24], s=0.45, alpha=0.22, linewidths=0, rasterized=True, zorder=1)
    u_ax, v_ax, _ = project_3d(axis24, ctr24, az_deg=210, el_deg=11)
    ax_b5.plot(u_ax, v_ax, color=C_MAIN, lw=1.6, zorder=3)
    pick_24 = [0, 3, 5, 7, 10, 14, 17]
    un24, vn24, _ = project_3d(nod24_xyz[pick_24], ctr24, az_deg=210, el_deg=11)
    ax_b5.scatter(un24, vn24, s=16, c=C_RED, ec="#FFFFFF", lw=0.5, zorder=5)
    ax_b5.annotate("", xy=(un24[4] + 2, vn24[4]), xytext=(un24[2] + 2, vn24[2]),
                   arrowprops=dict(arrowstyle="-", color=C_ORANGE, lw=1.1, ls="--",
                                   connectionstyle="arc3,rad=0.38"), zorder=4)
    ax_b5.annotate(r"$r_t$", xy=(un24[0] + 2, vn24[0]), xytext=(un24[0] + 18, vn24[0] - 4),
                   fontsize=6.0, color=BLACK, va="center",
                   arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.5))
    ax_b5.annotate("Composite", xy=(un24[3] + 8, vn24[3]), xytext=(un24[3] + 22, vn24[3] - 3),
                   fontsize=5.6, color=BLACK, va="center",
                   arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.5))
    ax_b5.text(0.03, 0.98, r"$G_t=(V_t,E_t,r_t)$", transform=ax_b5.transAxes, fontsize=5.8, color=BLACK, va="top", ha="left")
    ax_b5.set_aspect("equal"); ax_b5.margins(0.08); ax_b5.axis("off")
    fig.text(6.64 / W, 1 - (yB + hB - 0.06) / H, "GeoStem-Graph", fontsize=6.1, color=BLACK, ha="center", va="bottom")

    # =========================================================================
    # TIER (c): 3-Stage Decoupling (ITA -> TJR -> PCC) + feedback loop
    # =========================================================================
    # c1: Stage 1 · ITA
    ax_c1 = add_ax_in(fig, 0.16, yC + 0.24, 2.26, 1.28, W, H)
    ctr20 = np.array([29.0, 47.0, 42.0])
    idx20 = rng.choice(len(xyz20), min(18000, len(xyz20)), replace=False)
    idx24_s = rng.choice(len(xyz24), min(18000, len(xyz24)), replace=False)
    u20, v20, d20 = project_3d(xyz20[idx20], ctr20, az_deg=210, el_deg=11)
    u24s, v24s, d24s = project_3d(xyz24[idx24_s], ctr24, az_deg=210, el_deg=11)
    o20, o24s = np.argsort(d20), np.argsort(d24s)
    dx_sep = 68.0
    ax_c1.scatter(u20[o20] - dx_sep, v20[o20], c=rgb20[idx20][o20], s=0.45, alpha=0.35, linewidths=0, rasterized=True, zorder=1)
    ax_c1.scatter(u24s[o24s] + dx_sep, v24s[o24s], c=rgb24[idx24_s][o24s], s=0.45, alpha=0.35, linewidths=0, rasterized=True, zorder=1)
    u_ax20, v_ax20, _ = project_3d(axis20, ctr20, az_deg=210, el_deg=11)
    ax_c1.plot(u_ax20 - dx_sep, v_ax20, color=C_MAIN, lw=1.45, zorder=3)
    ax_c1.plot(u_ax + dx_sep, v_ax, color=C_MAIN, lw=1.45, zorder=3)
    pick_20, pick_24_m = [0, 3, 6, 9, 12], [0, 3, 5, 7, 10]
    un20, vn20, _ = project_3d(nod20_xyz[pick_20], ctr20, az_deg=210, el_deg=11)
    un24m, vn24m, _ = project_3d(nod24_xyz[pick_24_m], ctr24, az_deg=210, el_deg=11)
    ax_c1.scatter(un20 - dx_sep, vn20, s=16, c=C_MAIN, ec="#FFFFFF", lw=0.45, zorder=5)
    ax_c1.scatter(un24m + dx_sep, vn24m, s=16, c=C_MAIN, ec="#FFFFFF", lw=0.45, zorder=5)
    for k in range(len(pick_20)):
        ax_c1.plot([un20[k] - dx_sep, un24m[k] + dx_sep], [vn20[k], vn24m[k]],
                   color=C_GREEN, lw=0.95, alpha=0.92, zorder=4)
    ax_c1.plot([un20[1] - dx_sep, un24m[3] + dx_sep], [vn20[1], vn24m[3]],
               color=C_RED, lw=0.85, ls="--", zorder=4)
    mx, my = 0.5 * (un20[1] - dx_sep + un24m[3] + dx_sep), 0.5 * (vn20[1] + vn24m[3])
    ax_c1.scatter([mx], [my], s=26, c=C_RED, marker="x", lw=1.1, zorder=6)
    ax_c1.text(-dx_sep, 73, r"$G_1$ (06-20)", fontsize=5.9, color=BLACK, ha="center", va="bottom")
    ax_c1.text(dx_sep, 73, r"$G_2$ (06-24)", fontsize=5.9, color=BLACK, ha="center", va="bottom")
    ax_c1.text(0, 73, r"MILP, $\mu$", fontsize=5.8, color=BLACK, ha="center", va="bottom")
    ax_c1.set_aspect("equal"); ax_c1.set_ylim(-55, 86); ax_c1.margins(x=0.05); ax_c1.axis("off")
    fig.text(1.29 / W, 1 - (yC + 1.56) / H, "Stage 1: ITA (Eqs. 3–5)", fontsize=6.2, fontweight="bold", color=BLACK, ha="center", va="top")

    draw_flow_arrow(fig, 2.45, yC + 0.90, 2.63, yC + 0.90, W, H)

    # c2: Stage 2 · TJR (Real 15 mm local sphere, clean exterior pure-black callouts)
    ax_c2 = add_ax_in(fig, 2.66, yC + 0.24, 1.98, 1.28, W, H)
    nd4 = [r for r in nods24 if r["node"] == "N04"][0]
    c4 = np.array([float(nd4["x_mm"]), float(nd4["y_mm"]), float(nd4["z_mm"])])
    ball_m = np.linalg.norm(xyz24_raw - c4, axis=1) <= 15.0
    az_n4 = float(nd4["track_azimuth_deg"]) + 90.0
    ub, vb, db = project_3d(xyz24_raw[ball_m], c4, az_deg=az_n4, el_deg=12.0)
    ord_b = np.argsort(db)
    ax_c2.add_patch(Circle((0, 0), 15.0, facecolor="#F5F7F9", edgecolor=C_MAIN, lw=0.95, ls="--", zorder=0))
    ax_c2.scatter(ub[ord_b], vb[ord_b], c=rgb24_raw[ball_m][ord_b], s=1.8, linewidths=0, alpha=0.92, rasterized=True, zorder=2)
    ax_c2.annotate("", xy=(1.8, 12.2), xytext=(-1.2, -12.2),
                   arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, color=C_MAIN, lw=1.25), zorder=4)
    ax_c2.annotate("", xy=(9.6, 5.6), xytext=(1.6, 0.6),
                   arrowprops=dict(arrowstyle="<-", mutation_scale=8.5, color=C_ORANGE, lw=1.25), zorder=4)
    ax_c2.scatter([1.6], [0.6], s=22, c=C_RED, ec="#FFFFFF", lw=0.6, zorder=6)
    ax_c2.scatter([0.0], [0.6], s=20, c=C_MAIN, ec="#FFFFFF", lw=0.6, zorder=6)
    ax_c2.set_xlim(-27.0, 29.5); ax_c2.set_ylim(-17.8, 18.2); ax_c2.set_aspect("equal"); ax_c2.axis("off")

    ax_c2.text(-26.5, 17.0, "R = 15 mm\n-56.8% time", fontsize=5.7, color=BLACK, ha="left", va="top")
    ax_c2.annotate("Stem axis d", xy=(1.9, 11.4), xytext=(16.5, 12.5),
                   fontsize=5.8, color=BLACK, va="center",
                   arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.5))
    ax_c2.annotate(r"Petiole $\mathbf{u}_p$", xy=(9.0, 5.2), xytext=(16.5, 5.0),
                   fontsize=5.8, color=BLACK, va="center",
                   arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.5))
    ax_c2.annotate("a, b", xy=(2.2, 0.4), xytext=(16.5, -3.5),
                   fontsize=5.8, color=BLACK, va="center",
                   arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.5))
    fig.text(3.65 / W, 1 - (yC + 1.56) / H, "Stage 2: TJR (Eqs. 6–8)", fontsize=6.2, fontweight="bold", color=BLACK, ha="center", va="top")

    # Crisp U-shaped dashed black feedback arrow from TJR back to ITA (zero background box)
    y_fb = yC + 1.78
    fig.lines.append(Line2D([3.65 / W, 3.65 / W], [1 - (yC + 1.67) / H, 1 - y_fb / H],
                            color=BLACK, lw=0.72, ls="--", transform=fig.transFigure))
    fig.lines.append(Line2D([3.65 / W, 1.29 / W], [1 - y_fb / H, 1 - y_fb / H],
                            color=BLACK, lw=0.72, ls="--", transform=fig.transFigure))
    draw_flow_arrow(fig, 1.29, y_fb, 1.29, yC + 1.66, W, H, lw=0.72, ls="--")
    fig.text(2.47 / W, 1 - (y_fb - 0.035) / H, "Surface re-extraction & topology re-check",
             fontsize=5.5, color=BLACK, ha="center", va="bottom")

    draw_flow_arrow(fig, 4.68, yC + 0.90, 4.86, yC + 0.90, W, H)

    # c3: Stage 3 · PCC paired B-spline centerlines + clean unboxed tri-state legend
    ax_c3 = add_ax_in(fig, 4.90, yC + 0.26, 1.62, 1.24, W, H)
    u_grid = np.linspace(0, 1, 120)
    x_t1, y_t1 = 10.0 * u_grid, 1.50 * np.sin(np.pi * u_grid)
    x_t2, y_t2 = 10.8 * u_grid + 0.15, 2.90 * np.sin(np.pi * u_grid) + 0.55
    u_a, u_b = 0.16, 0.84
    ax_c3.axvspan(10.0 * u_a, 10.8 * u_b + 0.15, color=C_GREEN, alpha=0.12, zorder=0)
    ax_c3.axvline(10.0 * u_a, color=C_GREEN, lw=0.7, ls=":", zorder=1)
    ax_c3.axvline(10.8 * u_b + 0.15, color=C_GREEN, lw=0.7, ls=":", zorder=1)
    ax_c3.plot(x_t1, y_t1, color=C_BASE, lw=1.6, zorder=3)
    ax_c3.plot([x_t1[0], x_t1[-1]], [y_t1[0], y_t1[-1]], color=C_BASE, lw=0.85, ls="--", zorder=2)
    ax_c3.plot(x_t2, y_t2, color=C_MAIN, lw=1.8, zorder=4)
    ax_c3.plot([x_t2[0], x_t2[-1]], [y_t2[0], y_t2[-1]], color=C_RED, lw=1.0, ls="--", zorder=3)
    st_u = np.linspace(u_a, u_b, 7)
    st_x1, st_y1 = 10.0 * st_u, 1.50 * np.sin(np.pi * st_u)
    st_x2, st_y2 = 10.8 * st_u + 0.15, 2.90 * np.sin(np.pi * st_u) + 0.55
    for k in range(len(st_u)):
        ax_c3.plot([st_x1[k], st_x2[k]], [st_y1[k], st_y2[k]], color="#888888", lw=0.5, ls=":", zorder=2)
    ax_c3.scatter(st_x1, st_y1, s=10, c=C_BASE, ec="#FFFFFF", lw=0.3, zorder=5)
    ax_c3.scatter(st_x2, st_y2, s=12, c=C_MAIN, ec="#FFFFFF", lw=0.3, zorder=6)
    ax_c3.text(5.45, 4.10, r"Paired B-splines $C_t(\xi)$", fontsize=5.9, color=BLACK, ha="center")
    ax_c3.text(2.40, 3.25, r"$S_2$", fontsize=5.9, color=BLACK, ha="center")
    ax_c3.text(5.40, 0.92, r"$S_1$", fontsize=5.8, color=BLACK, ha="center")
    ax_c3.text(10.55, 0.05, r"$D_2$", fontsize=5.9, color=BLACK, ha="center")
    ax_c3.text(5.45, -0.95, r"$u \in I$, $\Delta S=\Delta D+\Delta Q$", fontsize=5.8, color=BLACK, ha="center")
    ax_c3.set_xlim(-0.5, 11.6); ax_c3.set_ylim(-1.35, 4.55); ax_c3.axis("off")

    # Minimal pure-black tri-state output governance block (zero colored text boxes)
    ax_tri = add_ax_in(fig, 6.56, yC + 0.28, 0.78, 1.20, W, H)
    ax_tri.set_xlim(0, 1); ax_tri.set_ylim(0, 1); ax_tri.axis("off")
    ax_tri.text(0.02, 0.96, "Tri-state", fontsize=6.0, fontweight="bold", color=BLACK, ha="left", va="top")
    ax_tri.plot([0.02, 0.96], [0.83, 0.83], color=BLACK, lw=0.55)
    for by, dot_c, l1, l2 in [
        (0.66, C_GREEN, "Full", "I = [0, 1]"),
        (0.40, C_ORANGE, "Partial", "I = [a, b]"),
        (0.14, C_RED, "Abstain", "Block code"),
    ]:
        ax_tri.scatter([0.10], [by + 0.04], s=22, c=dot_c, ec=BLACK, lw=0.4, zorder=4)
        ax_tri.text(0.22, by + 0.04, l1, fontsize=5.8, fontweight="bold", color=BLACK, va="center", ha="left")
        ax_tri.text(0.22, by - 0.08, l2, fontsize=5.3, color=BLACK, va="center", ha="left")
    fig.text(6.08 / W, 1 - (yC + 1.56) / H, "Stage 3: PCC (Eqs. 9–12)", fontsize=6.2, fontweight="bold", color=BLACK, ha="center", va="top")

    # =========================================================================
    # TIER (d): 4-Column Real Evidence & Fixed-Denominator Attribution
    # =========================================================================
    # d1: Pheno4D Tomato06 30-organ cloud
    ax_d1 = add_ax_in(fig, 0.16, yD + 0.24, 1.38, 1.18, W, H)
    idx_p4 = rng.choice(len(p4d_xyz), min(22000, len(p4d_xyz)), replace=False)
    p4_sub, p4_lsub = p4d_xyz[idx_p4], p4d_lbl[idx_p4]
    up4, vp4, dp4 = project_3d(p4_sub, p4_sub.mean(axis=0), az_deg=25, el_deg=12)
    ord_p4 = np.argsort(dp4)
    cmap20 = plt.get_cmap("tab20")
    cols_p4 = np.zeros((len(idx_p4), 3))
    for j, lb in enumerate(p4_lsub):
        cols_p4[j] = (0.11, 0.31, 0.45) if lb == 1 else cmap20((lb * 7) % 20)[:3]
    ax_d1.scatter(up4[ord_p4], vp4[ord_p4], c=cols_p4[ord_p4], s=0.55, linewidths=0, rasterized=True)
    ax_d1.set_aspect("equal")
    su, sv = up4.max() - up4.min(), vp4.max() - vp4.min()
    ax_d1.set_xlim(up4.min() - 0.06 * su, up4.max() + 0.06 * su)
    ax_d1.set_ylim(vp4.min() - 0.04 * sv, vp4.max() + 0.20 * sv)
    ax_d1.axis("off")
    ax_d1.text(0.50, 0.99, "Pheno4D (F1 = 0.596)", transform=ax_d1.transAxes,
               fontsize=5.8, color=BLACK, ha="center", va="top")
    fig.text(0.85 / W, 1 - (yD + hD - 0.05) / H, "External leaf tracking", fontsize=6.0, color=BLACK, ha="center", va="bottom")

    # d2: Slippage bound mini bar chart (closed pure-black box)
    ax_d2 = add_ax_in(fig, 1.92, yD + 0.30, 1.56, 0.94, W, H)
    cats = ["Full", "G0", "G1", "G3", "G4"]
    vals = [0.000, 0.000, 0.400, 0.766, 1.119]
    bcols = ["#A8D5C2", "#BFD6E6", "#F2C794", "#E89B93", "#D9756C"]
    bars = ax_d2.bar(range(5), vals, color=bcols, width=0.58, edgecolor=BLACK, linewidth=0.55, zorder=3)
    for b_i, v in zip(bars, vals):
        ax_d2.text(b_i.get_x() + b_i.get_width() / 2, v + 0.055, f"{v:.2f}",
                   ha="center", va="bottom", fontsize=5.6, color=BLACK)
    ax_d2.set_xticks(range(5))
    ax_d2.set_xticklabels(cats, fontsize=5.7)
    ax_d2.set_yticks([0.0, 0.5, 1.0])
    ax_d2.set_ylim(0, 1.44)
    ax_d2.set_ylabel("Slip MAE (mm)", fontsize=6.0, labelpad=1.5)
    style_ax(ax_d2, grid_y=False)
    ax_d2.tick_params(axis="both", labelsize=5.6, pad=1.8)
    ax_d2.text(0.04, 0.94, "n = 108 cases", transform=ax_d2.transAxes, fontsize=5.5, color=BLACK, va="top", ha="left")
    fig.text(2.70 / W, 1 - (yD + hD - 0.05) / H, "Non-uniform slip bound", fontsize=6.0, color=BLACK, ha="center", va="bottom")

    # d3: Real Dense Canopy Photo (BFS 2025-07-21)
    ax_d3 = add_ax_in(fig, 3.64, yD + 0.34, 1.06, 1.05, W, H)
    dense_im = load_crop_rgb(rgb721_img, (0.28, 0.08, 0.68, 0.78))
    ax_d3.imshow(dense_im)
    hd, wd = dense_im.shape[:2]
    ax_d3.add_patch(Rectangle((wd * 0.36, hd * 0.27), wd * 0.34, hd * 0.34,
                              fill=False, ec=C_RED, lw=1.0, ls="--", zorder=5))
    for sp in ax_d3.spines.values():
        sp.set_edgecolor(BLACK); sp.set_linewidth(0.55)
    ax_d3.set_xticks([]); ax_d3.set_yticks([])
    ax_d3.set_title("BFS 07-21", fontsize=5.8, color=BLACK, pad=2)
    fig.text(4.17 / W, 1 - (yD + hD - 0.05) / H, "Dense canopy occlusion", fontsize=6.0, color=BLACK, ha="center", va="bottom")

    # d4: Fixed-Denominator L1-L6 Waterfall + Q0-Q4 (light legible fills + 100% pure-black text!)
    ax_d4 = add_ax_in(fig, 5.42, yD + 0.42, 1.88, 0.80, W, H)
    y_labels = ["Auto B2 (52)", "Q2 (25)", "Q3 (25)", "Q4 (9)"]
    data_pct = np.array([
        [8 / 52 * 100, 44 / 52 * 100, 0.0, 0.0, 0.0],
        [0.0, 24 / 25 * 100, 0.0, 0.0, 1 / 25 * 100],
        [0.0, 3 / 25 * 100, 17 / 25 * 100, 0.0, 5 / 25 * 100],
        [0.0, 0.0, 0.0, 6 / 9 * 100, 3 / 9 * 100],
    ])
    seg_names = ["L1–L2", "L3", "L4", "L5–L6", "Pass"]
    # Strictly matched to Fig. 8(c) attribution palette: L1-L2 gray, L3 blue, L4 amber, L5-L6 purple, Pass green
    seg_cols = ["#D8DEE4", "#98C1D9", "#F4CE99", "#CBB8E2", "#9DD6BE"]
    y_pos = np.arange(len(y_labels))[::-1]
    left = np.zeros(len(y_labels))
    for j in range(5):
        w_j = data_pct[:, j]
        ax_d4.barh(y_pos, w_j, left=left, height=0.60, color=seg_cols[j],
                   edgecolor=BLACK, linewidth=0.45, label=seg_names[j], zorder=3)
        for i_r in range(len(y_labels)):
            if w_j[i_r] >= 12.0:
                ax_d4.text(left[i_r] + w_j[i_r] * 0.5, y_pos[i_r], f"{w_j[i_r]:.1f}%",
                           ha="center", va="center", fontsize=5.4, color=BLACK, zorder=5)
        left += w_j
    ax_d4.set_yticks(y_pos)
    ax_d4.set_yticklabels(y_labels, fontsize=5.7)
    ax_d4.set_xlim(0, 100)
    ax_d4.set_xticks([0, 25, 50, 75, 100])
    ax_d4.set_xlabel("Share (%)", fontsize=5.9, labelpad=1.2)
    style_ax(ax_d4, grid_x=False)
    ax_d4.tick_params(axis="x", labelsize=5.5, pad=1.5)
    ax_d4.tick_params(axis="y", length=0, pad=2.0)
    ax_d4.legend(loc="lower center", bbox_to_anchor=(0.45, 1.02), ncol=5, frameon=False,
                 fontsize=5.3, handlelength=0.8, handletextpad=0.25, columnspacing=0.48)
    fig.text(6.32 / W, 1 - (yD + hD - 0.05) / H, "Six-stage failure attribution", fontsize=6.0, color=BLACK, ha="center", va="bottom")

    paths = save_v2(fig, BASE, "Fig1_overall_framework_v2", dpi=400)
    for k, p in paths.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
