#!/usr/bin/env python3
"""COMPAG V5.2 Publication-Grade Horizontal Graphical Abstract (Legibility-Hardened).

Meets and exceeds all Elsevier COMPAG Graphical Abstract requirements:
- Landscape orientation: 5.90 x 2.50 in @ 400 dpi = 2360 x 1000 px (far above >= 1328 px min width)
- True 13 cm legibility: physical width ~14.99 cm -> scaling to 13 cm is 0.867x;
  minimum text >= 5.6 pt so every label stays >= 4.9 pt at 13 cm width!
- 100% pure-black text (#000000), zero text background boxes, Arial/Helvetica sans-serif
- 100% real project photos, 3D point clouds, normal cross-section slices, and frozen metrics
- Harmonized color palette locked with Fig. 1(d) and Fig. 8(c) — explicitly splitting L5 (55.6%) and L6 (11.1%)

Run with:
  <LOCAL_CONDA_ENVS>/science-plot/bin/python generate_graphical_abstract.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Patch, Rectangle
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent
ROOT = OUT_DIR.parents[1]
sys.path.insert(0, str(ROOT / "正文图"))

import fig_common_v2 as fc
from fig_common_v2 import (
    EXP, BLACK, C_MAIN, C_BASE, C_ORANGE, C_RED,
    add_ax_in, style_ax, read_ply_xyzrgb, project_3d, load_crop_rgb, save_v2
)

# 与 Fig. 1(d) & Fig. 8(c) 100% 锁死一致的六级归因柔和色板（L5 与 L6 明确分色）
A_L12 = "#D8DEE4"
A_L3  = "#98C1D9"
A_L4  = "#F4CE99"
A_L5  = "#CBB8E2"
A_L6  = "#F0A3A3"
A_PAS = "#9DD6BE"


def import_fig3_load_slices():
    p = ROOT / "正文图/图3/V2/generate_fig3_v2.py"
    spec = importlib.util.spec_from_file_location("fig3_v2_mod", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_slices


def load_real_sphere_and_axil():
    p26 = EXP / "results/26/20261206_stage4_tjr_bfs_v2_6_g4c_fix/associations/admitted"
    t0_s = json.loads((p26 / "T0/792/candidates_frozen.json").read_text())["scans"]
    t3_s = json.loads((p26 / "T3/792/candidates_frozen.json").read_text())["scans"]
    day, nid = "2025-06-24", "N04"
    xyz, rgb = read_ply_xyzrgb(EXP / f"results/13/20261203_bfs_phase2_full11_v7/BFS_{day}/b2/gaussian_surface_mm.ply")
    n0 = next(x for x in t0_s[day]["nodes"] if x["id"] == nid)
    p0 = np.array(n0["xyz"], float)
    t3_pts = np.array([x["xyz"] for x in t3_s[day]["nodes"]], float)
    p3 = t3_pts[int(np.argmin(np.linalg.norm(t3_pts - p0, axis=1)))]
    az_deg = float(n0.get("ray_azimuth_deg", 0.0)) + 90.0
    keep = np.linalg.norm(xyz - p0, axis=1) <= 15.0
    pts_b, rgb_b = xyz[keep], rgb[keep]
    if len(pts_b) > 2200:
        pts_b = pts_b[:: max(1, len(pts_b) // 2200)]
        rgb_b = rgb_b[:: max(1, len(rgb_b) // 2200)]

    pose_d = json.loads((EXP / "results/09/20261202_ita_bfs_full11_v5/BFS_2025-06-24/poses.json").read_text())
    cal_d = json.loads((EXP / "results/10/20261202_ita_bfs_full11_v6/BFS_2025-06-24/calibration.json").read_text())
    img_dir = ROOT / "TomatoPGT数据集/Mendeley/TomatoPGT A 3D point cloud dataset of tomato plant/TomatoPGT_v1.0/RGB_IMAGE/Beef_Steak_RGB_IMG/BS6_24_2025"
    pts_w = np.vstack([p0, p3])
    sfm = (pts_w - cal_d["translation_mm"]) @ np.array(cal_d["rotation"]) / cal_d["scale_mm_per_sfm_unit"]
    f_cam, cx_c, cy_c, dist_c = pose_d["camera"]["params"]
    im_meta = pose_d["images"][0]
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
    return pts_b, rgb_b, p0, p3, az_deg, crop, xy_p, (u_c - half, u_c + half, v_c + half, v_c - half)


def draw_col_box(fig, x, y, w, h, W, H, title):
    fx, fy, fw, fh = x / W, 1.0 - (y + h) / H, w / W, h / H
    fig.add_artist(Rectangle((fx, fy), fw, fh, transform=fig.transFigure,
                             facecolor="none", edgecolor="#B8C2CC", lw=0.65, linestyle="--", zorder=0))
    fig.text((x + w / 2) / W, 1.0 - (y + 0.115) / H, title,
             fontsize=7.3, fontweight="bold", color=BLACK, ha="center", va="center", zorder=10)
    fig.add_artist(plt.Line2D([(x + 0.06) / W, (x + w - 0.06) / W],
                              [1.0 - (y + 0.22) / H, 1.0 - (y + 0.22) / H],
                              transform=fig.transFigure, color="#D8DFE6", lw=0.55, zorder=2))


def draw_big_arrow(fig, x0, x1, y, W, H):
    fig.add_artist(FancyArrowPatch(
        (x0 / W, 1.0 - y / H), (x1 / W, 1.0 - y / H),
        transform=fig.transFigure, arrowstyle="-|>", mutation_scale=9.5,
        lw=1.3, color=BLACK, shrinkA=0, shrinkB=0, zorder=15
    ))


def main():
    fc.apply_compag_style()
    # 5.90 x 2.50 in @ 400 dpi -> 2360 x 1000 px (缩至 13 cm 仅 0.867x，保证全图最小字号 >= 4.9 pt@13cm)
    W, H = 5.90, 2.50
    fig = plt.figure(figsize=(W, H), dpi=400, facecolor="#FFFFFF")

    def ftxt(x, y, s, sz=6.2, bold=False, ha="center", va="center"):
        fig.text(x / W, 1.0 - y / H, s, fontsize=sz, fontweight="bold" if bold else "normal",
                 color=BLACK, ha=ha, va=va, zorder=12)

    ftxt(W / 2, 0.125, "Thin-Stem 3DGS, Topological–Geometric Decoupling & Canopy Bottleneck Diagnostics",
         sz=8.2, bold=True)
    fig.add_artist(plt.Line2D([0.05 / W, (W - 0.05) / W], [1.0 - 0.23 / H, 1.0 - 0.23 / H],
                              transform=fig.transFigure, color=BLACK, lw=0.85, zorder=5))

    y0, bh = 0.30, 2.14
    cols = [
        (0.05, 1.24, "1. Multi-view Input"),
        (1.44, 1.41, "2. GeoReg-3DGS"),
        (3.00, 1.44, "3. ITA → TJR → PCC"),
        (4.59, 1.26, "4. Threefold Barrier"),
    ]
    for cx, cw, ctitle in cols:
        draw_col_box(fig, cx, y0, cw, bh, W, H, ctitle)
    for (x1, w1, _), (x2, _, _) in zip(cols, cols[1:]):
        draw_big_arrow(fig, x1 + w1 + 0.02, x2 - 0.02, y0 + bh * 0.48, W, H)

    # =========================================================================
    # COL 1: Real multi-view RGB + target inset + 3 confounders
    # =========================================================================
    rgb_img = ROOT / "TomatoPGT数据集/Mendeley/TomatoPGT A 3D point cloud dataset of tomato plant/TomatoPGT_v1.0/RGB_IMAGE/Beef_Steak_RGB_IMG/BS6_24_2025/DSC09848.JPG"
    marker_img = EXP / "results/10/20261202_ita_bfs_full11_v5/BFS_2025-06-24/marker_overlays/DSC09848.JPG"

    ax1 = add_ax_in(fig, 0.12, 0.58, 1.10, 0.84, W, H)
    ax1.imshow(load_crop_rgb(rgb_img, (0.14, 0.05, 0.86, 0.88)))
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values(): sp.set(color=BLACK, lw=0.6)
    ax1_in = add_ax_in(fig, 0.80, 1.07, 0.40, 0.33, W, H)
    ax1_in.imshow(load_crop_rgb(marker_img, (0.34, 0.57, 0.66, 0.84)))
    ax1_in.set_xticks([]); ax1_in.set_yticks([])
    for sp in ax1_in.spines.values(): sp.set(color=C_RED, lw=0.8)

    ftxt(0.67, 1.52, "3 plants · 42 dates · Δθ > 8°", sz=5.8, bold=True)
    ftxt(0.67, 1.64, "32 mm check (0.131 med.)", sz=5.6)

    fig.add_artist(plt.Line2D([0.12 / W, 1.22 / W], [1.0 - 1.74 / H, 1.0 - 1.74 / H],
                              transform=fig.transFigure, color="#E2E8F0", lw=0.55))
    ftxt(0.12, 1.84, "Cross-date confounders:", sz=5.9, bold=True, ha="left")
    for k, (dot_c, txt_c) in enumerate([
        (C_RED,    "Skipped-node bridging"),
        (C_ORANGE, "Bending chord lag"),
        (C_MAIN,   "Asymmetric occlusion"),
    ]):
        yy = 2.00 + k * 0.165
        fig.add_artist(Ellipse((0.165 / W, 1.0 - yy / H), 0.058 / W, 0.058 / H, transform=fig.transFigure,
                               facecolor=dot_c, edgecolor=BLACK, lw=0.35, zorder=10))
        ftxt(0.23, yy, txt_c, sz=5.8, ha="left")

    # =========================================================================
    # COL 2: Real Normal Cross-Section Slice S1 (u=0.18): OpenMVS vs GeoReg-3DGS
    # =========================================================================
    load_slices = import_fig3_load_slices()
    ax_stem, stations, r0, clouds = load_slices("2-3")
    ix = 8
    t_s = stations[ix]
    orig = ax_stem.curve(t_s)
    tang = ax_stem.curve.derivative()(t_s); tang /= np.linalg.norm(tang)
    norm_v = np.cross(tang, np.eye(3)[np.argmin(abs(tang))]); norm_v /= np.linalg.norm(norm_v)
    plane = np.column_stack((norm_v, np.cross(tang, norm_v)))

    for col_i, (_, _, x_pts, u_pts, confirmed, results) in enumerate(clouds):
        r = results[ix]
        delta = x_pts - orig
        ring = delta @ plane
        rr = np.linalg.norm(ring, axis=1)
        mask = (abs(u_pts - t_s) * ax_stem.length <= 1.8 * 0.6) & (abs(delta @ tang) <= 0.60) & confirmed & (rr >= 0.38 * r0) & (rr <= 1.65 * r0)
        shell = ring[mask]
        ax_sl = add_ax_in(fig, 1.50 + col_i * 0.66, 0.69, 0.62, 0.64, W, H)
        ax_sl.set_aspect("equal"); ax_sl.set(xlim=(-2.95, 2.95), ylim=(-2.95, 3.45))
        for sp in ax_sl.spines.values(): sp.set(color="#B8C2CC", lw=0.55)
        ax_sl.set_xticks([]); ax_sl.set_yticks([])
        for th in np.arange(4) * np.pi / 4:
            ax_sl.plot(np.array([-1, 1]) * 2.15 * np.cos(th), np.array([-1, 1]) * 2.15 * np.sin(th),
                       lw=0.35, c="#D5DCE2", ls=":", zorder=0)
        ax_sl.scatter(*shell.T, s=5.0, color=[C_BASE, C_MAIN][col_i], edgecolor=BLACK, lw=0.18, alpha=0.92, zorder=3)
        if r.get("center_mm") is not None and r.get("radius_mm") is not None:
            ctr = (np.asarray(r["center_mm"]) - orig) @ plane
            ax_sl.add_patch(Circle(ctr, r["radius_mm"], ec=BLACK, fc="none", lw=0.85, zorder=4))
            ax_sl.plot(*ctr, marker="+", mew=1.15, ms=4.8, c=C_RED, zorder=5)
        angles = np.arctan2(shell[:, 1], shell[:, 0]) % (2 * np.pi)
        bins = np.floor(angles * 4 / np.pi).astype(int) % 8
        valid_a = [angles[bins == s_k] for s_k in range(8) if (bins == s_k).sum() >= 2]
        if len(valid_a) >= 2:
            th_m = np.sort([np.angle(np.exp(1j * vv).mean()) % (2 * np.pi) for vv in valid_a])
            th_m = np.r_[th_m, th_m[0] + 2 * np.pi]
            g_idx = int(np.argmax(np.diff(th_m)))
            arc = np.linspace(th_m[g_idx], th_m[g_idx + 1], 100)
            ax_sl.plot(2.26 * np.cos(arc), 2.26 * np.sin(arc), c=C_ORANGE, lw=1.2)
        ax_sl.text(0.50, 0.96, f"{r['point_sectors']}/8, {r['point_empty_deg']:.0f}°",
                   transform=ax_sl.transAxes, fontsize=5.7, fontweight="bold", color=BLACK, ha="center", va="top")

    ftxt(1.81, 0.60, "OpenMVS (B1)", sz=5.9, bold=True)
    ftxt(2.47, 0.60, "GeoReg-3DGS", sz=5.9, bold=True)
    ftxt(2.145, 1.43, "Real slice S1 (BFS 06-24)", sz=5.7)

    fig.add_artist(plt.Line2D([1.50 / W, 2.79 / W], [1.0 - 1.54 / H, 1.0 - 1.54 / H],
                              transform=fig.transFigure, color="#E2E8F0", lw=0.55))
    ftxt(1.51, 1.72, "6.38×", sz=9.8, bold=True, ha="left")
    ftxt(2.04, 1.67, "Shared pass rate", sz=5.9, bold=True, ha="left")
    ftxt(2.04, 1.79, "31.24% vs. 4.90%", sz=5.7, ha="left")

    ftxt(1.51, 2.04, "−93.5%", sz=9.2, bold=True, ha="left")
    ftxt(2.04, 1.99, "CH Pred→Ref", sz=5.9, bold=True, ha="left")
    ftxt(2.04, 2.11, "1.735 mm (11 d)", sz=5.7, ha="left")

    ftxt(2.145, 2.31, "Depth + scale reg. · −2.298 dB PSNR", sz=5.6)

    # =========================================================================
    # COL 3: Real 15 mm Local Sphere + Real RGB Axil + Decoupling Metrics
    # =========================================================================
    pts_b, rgb_b, p0, p3, az_deg, crop, xy_p, ext_box = load_real_sphere_and_axil()
    ax3a = add_ax_in(fig, 3.06, 0.66, 0.64, 0.68, W, H)
    ub, vb, db = project_3d(pts_b, p0, az_deg=az_deg, el_deg=12.0)
    o_b = np.argsort(db)
    u3, v3, _ = project_3d(p3[None, :], p0, az_deg=az_deg, el_deg=12.0)
    ax3a.add_patch(Circle((0, 0), 15.0, facecolor="#F7F9FA", edgecolor=BLACK, lw=0.7, ls="--", zorder=0))
    ax3a.scatter(ub[o_b], vb[o_b], c=rgb_b[o_b], s=1.1, linewidths=0, alpha=0.9, rasterized=True, zorder=2)
    ax3a.scatter([0], [0], s=16, c=C_ORANGE, marker="^", ec=BLACK, lw=0.45, zorder=6)
    ax3a.scatter([u3[0]], [v3[0]], s=16, c=C_MAIN, marker="o", ec=BLACK, lw=0.45, zorder=7)
    ax3a.annotate("", xy=(u3[0], v3[0]), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="-|>", mutation_scale=5.8, color=C_RED, lw=0.9), zorder=8)
    ax3a.set(xlim=(-17.2, 17.2), ylim=(-17.2, 17.2), aspect="equal"); ax3a.axis("off")

    ax3b = add_ax_in(fig, 3.76, 0.68, 0.62, 0.64, W, H)
    ax3b.imshow(crop, extent=ext_box, interpolation="lanczos")
    ax3b.scatter([xy_p[0, 0]], [xy_p[0, 1]], s=16, c=C_ORANGE, marker="^", ec=BLACK, lw=0.45, zorder=5)
    ax3b.scatter([xy_p[1, 0]], [xy_p[1, 1]], s=16, c=C_MAIN, marker="o", ec=BLACK, lw=0.45, zorder=6)
    ax3b.set(xlim=(ext_box[0], ext_box[1]), ylim=(ext_box[2], ext_box[3]), xticks=[], yticks=[])
    for sp in ax3b.spines.values(): sp.set(color=BLACK, lw=0.6)

    ftxt(3.38, 0.60, "15 mm sphere", sz=5.9, bold=True)
    ftxt(4.07, 0.60, "Real RGB axil", sz=5.9, bold=True)
    ftxt(3.72, 1.43, "ΔS = ΔD + ΔQ (bend: 0.00115 mm)", sz=5.65, bold=True)

    fig.add_artist(plt.Line2D([3.06 / W, 4.38 / W], [1.0 - 1.54 / H, 1.0 - 1.54 / H],
                              transform=fig.transFigure, color="#E2E8F0", lw=0.55))
    metrics_c3 = [
        ("−35.7%", "vs. TreeQSM",     "1.697 mm (BFS)"),
        ("0.596",  "Pheno4D leaf F1", "0/9 ID errors"),
        ("−56.8%", "TJR local time",  "20.6 vs. 47.7 min"),
    ]
    for k, (big, l1, l2) in enumerate(metrics_c3):
        yy = 1.70 + k * 0.295
        ftxt(3.07, yy, big, sz=8.4, bold=True, ha="left")
        ftxt(3.59, yy - 0.045, l1, sz=5.8, bold=True, ha="left")
        ftxt(3.59, yy + 0.068, l2, sz=5.6, ha="left")

    # =========================================================================
    # COL 4: Fixed-Denominator Six-Stage Attribution (Explicit L5 55.6% + L6 11.1% split!)
    # =========================================================================
    fig.legend(
        [Patch(fc=c, ec=BLACK, lw=0.4) for c in [A_L12, A_L3, A_L4, A_L5, A_L6, A_PAS]],
        ["L1–2", "L3", "L4", "L5", "L6", "Pass"],
        loc="center", bbox_to_anchor=(5.22 / W, 1.0 - 0.61 / H), ncol=3,
        frameon=False, fontsize=5.6, handlelength=0.85, handletextpad=0.2, columnspacing=0.48, labelspacing=0.18
    )
    ax4 = add_ax_in(fig, 5.01, 0.77, 0.77, 0.66, W, H)
    style_ax(ax4, grid_x=False, grid_y=False)
    rows_ga = [
        ("Auto B2\n(N=52)",   [15.4, 84.6, 0.0,  0.0,  0.0,  0.0]),
        ("Q3 Junc.\n(N=25)",  [0.0,  12.0, 68.0, 0.0,  0.0,  20.0]),
        ("Q4 Exact\n(N=9)",   [0.0,  0.0,  0.0,  55.6, 11.1, 33.3]),
    ]
    cols_ga = [A_L12, A_L3, A_L4, A_L5, A_L6, A_PAS]
    for ri, (rlbl, vals) in enumerate(rows_ga):
        y = 2 - ri
        left = 0.0
        for v, c in zip(vals, cols_ga):
            if v > 0:
                ax4.barh(y, v, left=left, height=0.60, color=c, edgecolor=BLACK, lw=0.45)
                if v >= 30:
                    ax4.text(left + v / 2, y, f"{v:.1f}%", va="center", ha="center",
                             fontsize=5.6, fontweight="bold", color=BLACK)
                left += v
    ax4.set_yticks([2, 1, 0])
    ax4.set_yticklabels([r[0] for r in rows_ga], fontsize=5.6)
    ax4.tick_params(axis="y", length=0, pad=2.2)
    ax4.set_xlim(0, 100); ax4.set_xticks([0, 50, 100]); ax4.set_xticklabels(["0", "50", "100"], fontsize=5.6)
    ax4.set_xlabel("Share (%)", fontsize=5.6, labelpad=1.0)
    ax4.tick_params(axis="x", pad=1.0)

    fig.add_artist(plt.Line2D([4.66 / W, 5.78 / W], [1.0 - 1.64 / H, 1.0 - 1.64 / H],
                              transform=fig.transFigure, color="#E2E8F0", lw=0.55))
    ftxt(4.66, 1.74, "Threefold barrier:", sz=5.9, bold=True, ha="left")
    for k, (code, col_b, desc) in enumerate([
        ("L3", A_L3, "Axil semantics (84.6%)"),
        ("L4", A_L4, "Strict gating (68.0%)"),
        ("L5", A_L5, "Leaf occlusion (55.6%)"),
    ]):
        yy = 1.92 + k * 0.195
        fig.add_artist(Rectangle((4.66 / W, 1.0 - (yy + 0.042) / H), 0.082 / W, 0.082 / H,
                                 transform=fig.transFigure, facecolor=col_b, edgecolor=BLACK, lw=0.45, zorder=10))
        ftxt(4.78, yy, f"{code}:", sz=5.8, bold=True, ha="left")
        ftxt(4.95, yy, desc, sz=5.7, ha="left")

    paths = save_v2(fig, OUT_DIR, "Graphical_Abstract_v5_2", dpi=400)
    for k, p in paths.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")
    im = Image.open(paths["png"])
    print(f"PNG pixel dimensions: {im.width} x {im.height} px (COMPAG min width >= 1328 px: PASS={im.width >= 1328})")


if __name__ == "__main__":
    main()
