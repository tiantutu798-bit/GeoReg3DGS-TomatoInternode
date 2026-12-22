"""COMPAG V2 Figure 2: TomatoPGT 42-date multi-view cohort, view isolation, calibration audit, and screening.

Pure English, 100% pure black text, zero colored text backgrounds, high-density 5-panel layout (a)-(e).
Run with:
  <LOCAL_CONDA_ENVS>/science-plot/bin/python generate_fig2_v2.py
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath

import fig_common_v2 as fc
from fig_common_v2 import (
    ROOT, EXP, BLACK, C_MAIN, C_ORANGE, C_GREEN, C_RED, C_GOLD, C_BASE,
    add_ax_in, panel_label, style_ax, load_crop_rgb, save_v2
)

STAGE = EXP / "results/34/20261208_stage6_lopo_v3"
SPLIT = EXP / "reference/07/第一阶段补齐_20261201/views.csv"
REF = EXP / "reference/07/20261203_v3_4_3fold"
POSE = EXP / "results/09/20261202_ita_bfs_full11_v5/BFS_2025-06-24/poses.json"
MARK = EXP / "results/10/20261202_ita_bfs_full11_v6/BFS_2025-06-24"
EXAMPLE = "BFS_2025-06-24"
NAMES = ["CH", "BBH", "BFS"]

BOUNDS = {
    "CH": [(92,41,148,78),(77,48,129,80),(83,46,142,97),(79,38,151,92),(53,38,128,92),(72,13,174,121),(78,7,186,127),(92,5,201,135),(74,14,205,142),(49,4,199,152),(55,2,198,114),(92,6,237,141),(73,0,220,145),(52,2,193,148),(75,0,175,138),(50,4,174,139)],
    "BBH": [(112,28,149,78),(87,41,136,92),(83,49,127,93),(93,19,142,99),(93,20,152,105),(95,31,130,104),(100,13,166,101),(61,7,153,108),(54,8,147,102),(67,29,172,113),(82,29,175,141),(77,36,190,132),(75,18,233,134)],
    "BFS": [(124,22,159,63),(91,51,131,85),(99,47,146,92),(78,38,155,96),(58,26,153,86),(82,10,183,128),(91,13,184,123),(54,19,170,104),(104,26,192,122),(80,9,176,130),(86,4,192,146),(61,12,199,134),(59,2,184,142)],
}
FRAMES = {"CH_2025-05-22": 7, "CH_2025-06-10": 39, "BBH_2025-07-08": 3, "BFS_2025-06-20": 7, "BFS_2025-05-27": 7, "BFS_2025-05-29": 7}


def read_rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_all():
    info = {r["scan"]: r for r in read_rows(STAGE / "G1_all_dates.csv") if r["status"] != "rgb_missing"}
    e = {}
    for r in read_rows(EXP / "results/46/20261210_stage7_external_eval_stats_v2/calibration_input_42_dates.csv"):
        key = r["plant"] + "_" + r["date"]
        p = EXP / r["calibration_file"]
        if p.is_symlink():
            p = EXP / "results" / str(p.readlink()).split("实验/results/")[-1]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"]
        c = json.loads(p.read_text())
        if c["status"] == "independent_nominal_check_pass":
            de = c["check_pairs"]["D-E"]
            e[key] = de["measured_mm"] - 32.0
    q = {s for s, r in info.items() if r["B2_metric_qualified"] == "True"}
    views = read_rows(SPLIT)
    a = read_rows(REF / "all_temporal_edge_candidates_v3_4.csv")
    b = read_rows(REF / "eligible_pairs_detailed_v3_4.csv")
    counts = lambda rs: [sum(x["plant"] == k for x in rs) for k in NAMES]
    pools = [a] + [[r for r in b if r[key] == "1"] for key in (
        "identity_eval_eligible", "metrology_chord_eligible",
        "metrology_non_bending_shrink_eligible", "same_source_arc_path_both_dates"
    )]
    pools.extend([
        [r for r in pools[4] if r["plant"] != "BFS"],
        [r for r in pools[4] if r["metrology_chord_eligible"] == "1"],
    ])
    cc = list(map(counts, pools))
    assert cc == [[59, 22, 46], [43, 4, 31], [27, 0, 25], [25, 0, 22], [10, 3, 9], [10, 3, 0], [5, 0, 8]]
    return info, e, q, views, cc


def photo_cut(f, roi):
    im = Image.open(f)
    im.draft("RGB", (1420, 930))
    m = im.width / 240.0
    pic = im.crop(tuple(int(c * m) for c in roi)).convert("RGB")
    r, g, b = np.asarray(pic).astype("float32").transpose(2, 0, 1)
    plant = (g - b > 10) & (g - r > -2) & ((g - b) / (g + 1) > 0.125)
    dark = (r < 100) & (g < 105) & (b < 91) & (r - b > 0) & (g - b > 3) & (r > g - 23)
    dark &= (g > 38) & (g - b > 6)
    if roi in [BOUNDS["CH"][i] for i in [3, 5]] + BOUNDS["BBH"][3:9] + BOUNDS["BFS"][3:5]:
        dark |= (g < 97) & (r < 100) & (b < 91) & (r > b - 13) & (g > b - 10) & (r > g - 28)
    if roi[3] <= 108:
        dark |= (g < 111) & (g > 31) & (g - b > 3) & (r - b > 1) & (r > g - 23)
    if roi in [BOUNDS["CH"][4], BOUNDS["BBH"][3], BOUNDS["BFS"][4]]:
        dark |= (r < 100) & (g < 102) & (b < 88) & (r > g - 19) & (r > b - 3) & (g > b - 3)
    if roi == BOUNDS["BBH"][3]:
        dark |= (r < 105) & (g < 121) & (b < 100) & (g - b > 5)
    if roi in [BOUNDS["BFS"][4], BOUNDS["BBH"][9]]:
        dark |= (g < 89) & (r < 113) & (b < 85) & (r > g - 25)
    mask = ndi.median_filter((plant | dark).astype("uint8"), size=3) > 0
    mask = ndi.binary_opening(mask, iterations=1)
    if roi[3] < 108:
        mask = ndi.binary_closing(mask, iterations=3)
    labels, _ = ndi.label(ndi.binary_dilation(mask, iterations=3))
    sz = np.bincount(labels.ravel(), weights=plant.ravel())
    sel = sz > max(120, sz[1:].max() * 0.011)
    sel[0] = False
    mask = ndi.binary_closing(mask & sel[labels], iterations=2)
    matte = Image.fromarray((mask * 255).astype("uint8"))
    pic.putalpha(matte)
    return pic.crop(matte.getbbox())


def main():
    fc.apply_compag_style()
    info, e, q, views, cc = load_all()

    W, H = 7.48, 5.85
    fig = plt.figure(figsize=(W, H), dpi=400, facecolor="#FFFFFF")

    def fig_txt(x, y, s, sz=6.0, ha="center", va="center", bold=False):
        fig.text(x / W, 1.0 - y / H, s, fontsize=sz, color=BLACK,
                 ha=ha, va=va, fontweight="bold" if bold else "normal", zorder=20)

    def fig_line(x1, y1, x2, y2, c=BLACK, lw=0.65, **kw):
        fig.add_artist(Line2D([x1 / W, x2 / W], [1.0 - y1 / H, 1.0 - y2 / H],
                              color=c, lw=lw, transform=fig.transFigure, **kw))

    def fig_sym(x, y, m, c, sz=4.5, fc_m=None, lw=0.8):
        fig_line(x, y, x, y, c, 0, marker=m, markersize=sz,
                 markeredgewidth=lw, markeredgecolor=c, markerfacecolor=fc_m or c, zorder=10)

    def fig_arr(x1, y1, x2, y2, c=BLACK, lw=0.75, ms=7.0, cs="arc3"):
        fig.add_artist(FancyArrowPatch(
            (x1 / W, 1.0 - y1 / H), (x2 / W, 1.0 - y2 / H),
            color=c, lw=lw, transform=fig.transFigure,
            arrowstyle="-|>", shrinkA=0, shrinkB=0, mutation_scale=ms, connectionstyle=cs, zorder=8
        ))

    # =========================================================================
    # PANEL (a): 3-Plant 42-Date Real Cutout Sequence (High density, enlarged cutouts)
    # =========================================================================
    panel_label(fig, 0.06, 0.05, "(a)", W, H, fontsize=8.8)
    # Compact legend top-right of (a), zero background, pure black text
    leg_y = 0.115
    for lx, mk, mc, mfc, lab in [
        (3.45, "o", C_GREEN, C_GREEN, "Qualified (34)"),
        (4.78, "D", C_GOLD, "#FFFFFF", "Scaled only (1)"),
        (6.18, "x", C_RED, "#FFFFFF", "Unscaled (7)"),
    ]:
        fig_sym(lx, leg_y, mk, mc, sz=4.3, fc_m=mfc, lw=0.95)
        fig_txt(lx + 0.09, leg_y, lab, sz=5.9, ha="left")

    row_meta = [("CH", "Hold-out", 16), ("BBH", "Hold-out", 13), ("BFS", "Dev.", 13)]
    for j, (k, role, n_dates) in enumerate(row_meta):
        seq = sorted(s for s in info if s.startswith(k + "_"))
        y = 0.78 + 0.78 * j
        fig_txt(0.10, y - 0.34, k, sz=7.2, ha="left", bold=True)
        fig_txt(0.10, y - 0.19, role, sz=5.7, ha="left")
        fig_txt(0.10, y - 0.05, f"n = {n_dates}", sz=5.7, ha="left")
        xvals = np.linspace(0.92, 7.22, len(seq))
        fig_arr(0.68, y, 7.42, y, c=BLACK, lw=0.85, ms=7.5)
        for s, x, roi in zip(seq, xvals, BOUNDS[k]):
            r = next(r for r in views if r["scan_id"] == s and int(r["capture_order"]) == FRAMES.get(s, 1))
            im = photo_cut(ROOT / r["rgb_path"], roi)
            hmax = 0.36 if s[-5:] < "05-20" else 0.44 if s[-5:] < "06-01" else 0.52 if s[-5:] < "07-01" else 0.58
            wmax = (xvals[1] - xvals[0]) * 0.92
            sc = min(hmax / im.height, wmax / im.width)
            wi, hi = im.width * sc, im.height * sc
            im.thumbnail((max(16, int(wi * 450)), max(16, int(hi * 450))), Image.Resampling.LANCZOS)
            ax_im = add_ax_in(fig, x - wi / 2, y - hi - 0.05, wi, hi, W, H)
            ax_im.imshow(im, interpolation="lanczos"); ax_im.axis("off")
            if s in q:
                fig_sym(x, y, "o", C_GREEN, sz=4.0, fc_m=C_GREEN, lw=0.45)
            elif s in e:
                fig_sym(x, y, "D", C_GOLD, sz=4.1, fc_m="#FFFFFF", lw=1.05)
            else:
                fig_sym(x, y, "o", "#FFFFFF", sz=4.5, fc_m="#FFFFFF", lw=0.4)
                fig_sym(x, y, "x", C_RED, sz=4.0, fc_m="#FFFFFF", lw=1.05)
            fig_txt(x, y + 0.105, s[-5:], sz=5.4)

    # Thin horizontal divider separating (a) from lower panels
    fig_line(0.06, 2.58, 7.42, 2.58, c="#CCCCCC", lw=0.55)

    # =========================================================================
    # PANEL (b): Polar Azimuthal View Isolation + 8 Real Hold-out Frames
    # =========================================================================
    panel_label(fig, 0.06, 2.66, "(b)", W, H, fontsize=8.8)
    subset = sorted([r for r in views if r["scan_id"] == EXAMPLE], key=lambda r: int(r["capture_order"]))
    pos = {r["image"]: r["split"] for r in json.loads(POSE.read_text())["images"]}
    v = [r for r in subset if r["relative_azimuth_deg"]]
    cls = np.array([pos.get(Path(r["rgb_path"]).name, r["split"]) for r in v])
    theta = np.radians([float(r["relative_azimuth_deg"]) % 360 for r in v])
    rev = np.floor((np.unwrap(theta) + 1e-7) / (2 * np.pi)).astype(int)

    cx, cy = 1.56, 4.18
    Rp = 0.86
    ax_p = add_ax_in(fig, cx - Rp, cy - Rp, 2 * Rp, 2 * Rp, W, H)
    # Recreate as polar axes cleanly
    ax_p.remove()
    ax_p = fig.add_axes([(cx - Rp) / W, 1.0 - (cy + Rp) / H, (2 * Rp) / W, (2 * Rp) / H], projection="polar")
    ax_p.set_theta_zero_location("N"); ax_p.set_theta_direction(-1)
    ax_p.set_ylim(0, 1.07); ax_p.set_yticks([]); ax_p.set_xticks([]); ax_p.grid(False)
    ax_p.spines["polar"].set_visible(False)
    t = np.linspace(0, 2 * np.pi, 3601)
    hold = theta[cls == "holdout"]
    diff = lambda x: np.abs(np.angle(np.exp(1j * (x[:, None] - hold)))).min(axis=1)
    ax_p.fill_between(t, 0.41, 1.05, where=diff(t) <= np.radians(8), color="#FBE3BC", lw=0)
    for rad in [0.41, 0.56, 0.77, 0.98, 1.05]:
        ax_p.plot(t, np.repeat(rad, len(t)), color="#BFBFBF", lw=0.45)
    for z in np.arange(0, 2 * np.pi, 0.25 * np.pi):
        ax_p.plot([z, z], [0.41, 1.05], lw=0.4, color="#CCCCCC", ls=":")
    for z in hold:
        ax_p.plot([z, z], [0.41, 1.05], color=C_GOLD, lw=0.55, ls=(0, (3, 2)))
    for cat, m, c, sz in [("modeling", "o", C_MAIN, 12), ("excluded_holdout_buffer", "D", C_ORANGE, 14), ("holdout", "^", C_GREEN, 24)]:
        use = cls == cat
        ax_p.scatter(theta[use], 0.56 + 0.21 * rev[use], s=sz, c=c, marker=m, edgecolors="#FFFFFF", lw=0.35, zorder=6)

    fig_txt(cx, cy - 0.11, "BFS 06-24", sz=6.2, bold=True)
    fig_txt(cx, cy + 0.04, r"$\Delta\theta > 8^\circ$", sz=6.5, bold=True)
    fig_txt(cx, cy + 0.17, "min 8.02°", sz=5.4)
    for deg in range(0, 360, 90):
        z = np.radians(deg)
        fig_txt(cx + 0.955 * np.sin(z), cy - 0.955 * np.cos(z), f"{deg}°", sz=5.6)

    targets = sorted([r for r in v if r["split"] == "holdout"], key=lambda r: float(r["relative_azimuth_deg"]))
    roi_h = [(145,76,110),(145,76,110),(126,75,111),(94,78,112),(94,76,110),(100,75,110),(116,76,109),(123,77,111)]
    for i, (r, (x0, y0, d)) in enumerate(zip(targets, roi_h)):
        z = np.radians(float(r["relative_azimuth_deg"]))
        zz = np.radians([29, 65, 111, 158, 202, 249, 292, 331][i])
        u_pos = cx + 1.24 * np.sin(zz)
        v_pos = cy - 1.21 * np.cos(zz)
        x_pt, y_pt = cx + 0.85 * np.sin(z), cy - 0.85 * np.cos(z)
        dim = 0.54
        frac = (dim * 0.50) / max(1e-6, np.hypot(u_pos - x_pt, v_pos - y_pt))
        fig_line(x_pt, y_pt, u_pos + (x_pt - u_pos) * frac, v_pos + (y_pt - v_pos) * frac, BLACK, 0.55, zorder=3)
        ax_h = add_ax_in(fig, u_pos - dim / 2, v_pos - dim / 2, dim, dim, W, H)
        arr = load_crop_rgb(ROOT / r["rgb_path"], ((x0 - d / 2) / 240, (y0 - d / 2) / 160, (x0 + d / 2) / 240, (y0 + d / 2) / 160))
        art = ax_h.imshow(arr, interpolation="lanczos"); ax_h.axis("off")
        frame = Circle((0.5, 0.5), 0.488, transform=ax_h.transAxes, fill=False, ec=BLACK, lw=0.65)
        ax_h.add_patch(frame); art.set_clip_path(frame)

    # Compact two-row pure-black legend under (b)
    for lx, ly, m, c, lab in [
        (0.24, 5.66, "o", C_MAIN, "Modeling (48)"),
        (1.22, 5.66, "D", C_ORANGE, "Buffer (10)"),
        (2.08, 5.66, "^", C_GREEN, "Hold-out (8)"),
    ]:
        fig_sym(lx, ly, m, c, sz=3.8)
        fig_txt(lx + 0.08, ly, lab, sz=5.6, ha="left")
    fig_txt(1.56, 5.79, "Unverified azimuth: 1 frame", sz=5.4)

    # =========================================================================
    # PANEL (c): Real Calibration Target Imaging & Independent Check Pair P_D-P_E
    # =========================================================================
    panel_label(fig, 3.10, 2.66, "(c)", W, H, fontsize=8.8)
    image = "DSC09880.JPG"
    loc = {r["marker"]: (float(r["u"]), float(r["v"])) for r in read_rows(MARK / "marker_obs.csv") if r["image"] == image and r["inlier"] == "1"}
    raw = np.array(Image.open(MARK / "marker_overlays" / image).convert("RGB"))
    ax_c1 = add_ax_in(fig, 3.16, 2.86, 1.18, 0.79, W, H)
    ax_c1.imshow(raw, interpolation="lanczos"); ax_c1.set_xticks([]); ax_c1.set_yticks([])
    for sp in ax_c1.spines.values():
        sp.set(color=BLACK, lw=0.6)
    x0, y0, x1, y1 = 520, 816, 926, 994
    ax_c1.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, ec=C_RED, lw=0.9, ls="--", fill=False))

    ax_c2 = add_ax_in(fig, 3.16, 3.82, 1.18, 0.52, W, H)
    ax_c2.imshow(raw[y0:y1, x0:x1], interpolation="lanczos"); ax_c2.set_xticks([]); ax_c2.set_yticks([])
    for sp in ax_c2.spines.values():
        sp.set(color=C_RED, lw=0.85, ls="--")
    for (xa, xb) in [(x0, 0.0), (x1, 1.0)]:
        fig.add_artist(ConnectionPatch(
            xyA=(xa, y1), coordsA=ax_c1.transData, xyB=(xb, 1.0), coordsB=ax_c2.transAxes,
            color=C_RED, lw=0.7, ls="--", zorder=15
        ))
    # Place pure black P_D, P_E labels OUTSIDE below ax_c2 with thin black leaders (zero boxes!)
    for k, tx_frac in [("D", 0.22), ("E", 0.78)]:
        u_m, v_m = loc[k]
        ax_c2.annotate(
            f"$P_{k}$", xy=(u_m - x0, v_m - y0),
            xytext=(tx_frac, -0.16), textcoords="axes fraction",
            ha="center", va="top", fontsize=6.1, color=BLACK,
            arrowprops=dict(arrowstyle="-", lw=0.55, color=BLACK, shrinkB=2.5),
            annotation_clip=False
        )
    fig_txt(3.75, 2.74, "Nominal 32 mm", sz=5.6)

    # =========================================================================
    # PANEL (c) right: Independent Target P_D-P_E Residuals Across 35 Dates (Closed Box)
    # =========================================================================
    ax_d = add_ax_in(fig, 4.78, 2.86, 2.62, 1.24, W, H)
    style_ax(ax_d, grid_y=False)
    ax_d.set_ylim(-1.18, 1.18); ax_d.set_xlim(-0.9, 36.9)
    ax_d.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax_d.set_yticklabels(["−1.0", "−0.5", "0", "+0.5", "+1.0"], fontsize=5.6)
    ax_d.set_ylabel(r"$P_D$–$P_E$ residual (mm)", fontsize=6.1, labelpad=1.5)
    for yv in (-1.0, 1.0):
        ax_d.axhline(yv, color=C_RED, lw=0.75, ls=(0, (4, 2.5)))
    ax_d.axhline(0.0, color=BLACK, lw=0.55, ls="-")
    ticks, labels, start = [], [], 0
    for k, c, m in zip(NAMES, [C_MAIN, C_ORANGE, C_GREEN], ["o", "D", "s"]):
        seq = sorted(s for s in e if s.startswith(k + "_"))
        x_arr = np.arange(len(seq)) + start
        vals = [e[s] for s in seq]
        path = sorted(s for s in info if s.startswith(k + "_"))
        for i in range(len(x_arr) - 1):
            if path.index(seq[i + 1]) == path.index(seq[i]) + 1:
                ax_d.plot(x_arr[i:i + 2], vals[i:i + 2], lw=0.8, color=c)
        ax_d.vlines(x_arr, 0, vals, color=c, lw=1.6, alpha=0.55)
        ax_d.scatter(x_arr, vals, marker=m, s=11, c=c, edgecolors=BLACK, linewidths=0.35, zorder=4)
        ax_d.text(np.mean(x_arr), 1.24, f"{k} ({len(seq)})", fontsize=6.0, fontweight="bold",
                  color=BLACK, ha="center", va="bottom", clip_on=False)
        if start:
            ax_d.axvline(start - 1, ls=":", color="#888888", lw=0.6)
        start = x_arr[-1] + 2
        ticks.extend(x_arr); labels.extend([s[-5:] for s in seq])
    # Show every second date label to prevent crowding while keeping all ticks
    ax_d.set_xticks(ticks)
    ax_d.set_xticklabels([lb if idx % 2 == 0 else "" for idx, lb in enumerate(labels)], rotation=90, fontsize=5.2)
    ax_d.tick_params(axis="x", length=2.0, pad=1.5)
    ax_d.text(36.4, 0.90, "±1.0 mm", fontsize=5.3, color=BLACK, ha="right", va="top")

    # =========================================================================
    # PANEL (d): Compact Four-Tier Cross-Date Reference Screening Flow (matches manuscript Fig. 2d)
    # =========================================================================
    panel_label(fig, 3.10, 4.62, "(d)", W, H, fontsize=8.8)
    pal = [C_MAIN, C_ORANGE, C_GREEN]
    for lx, c, t_n in zip([5.92, 6.45, 7.00], pal, NAMES):
        fig_sym(lx, 4.68, "s", c, sz=4.4, lw=0.45)
        fig_txt(lx + 0.08, 4.68, t_n, sz=5.7, ha="left")

    def draw_stack(i, x, y, dx=0.11):
        h_unit = 0.0052
        top = y - sum(cc[i]) * h_unit / 2.0
        parts = []
        for val, col in zip(cc[i], pal):
            if val:
                fig.add_artist(Rectangle(
                    (x / W, 1.0 - (top + val * h_unit) / H), dx / W, (val * h_unit) / H,
                    facecolor=col, edgecolor=BLACK, lw=0.35, transform=fig.transFigure, zorder=5
                ))
            parts.append((top, top + val * h_unit))
            top += val * h_unit
        return parts

    def connect_flow(u, v_p, x1, x2, dx=0.11):
        for (a0, b0), (c0, d0), col in zip(u, v_p, pal):
            if d0 == c0:
                continue
            l_x, r_x = x1 + dx, x2
            pts = [
                (l_x, a0), (l_x + 0.42 * (r_x - l_x), a0), (r_x - 0.42 * (r_x - l_x), c0), (r_x, c0),
                (r_x, d0), (r_x - 0.42 * (r_x - l_x), d0), (l_x + 0.42 * (r_x - l_x), b0), (l_x, b0), (l_x, a0)
            ]
            fig.add_artist(PathPatch(
                MPath([(px / W, 1.0 - py / H) for px, py in pts], [1, 4, 4, 4, 2, 4, 4, 4, 79]),
                fc=col, alpha=0.25, ec="none", transform=fig.transFigure, zorder=2
            ))

    t0 = draw_stack(0, 3.38, 5.32)
    t1 = draw_stack(1, 4.24, 5.32)
    connect_flow(t0, t1, 3.38, 4.24)
    fig_txt(3.435, 4.88, "Candidates", sz=5.6, bold=True)
    fig_txt(3.435, 5.75, "127", sz=5.8, bold=True)
    fig_txt(4.295, 5.01, "Identity", sz=5.6, bold=True)
    fig_txt(4.295, 5.63, "78", sz=5.8, bold=True)

    fig_arr(4.38, 5.30, 5.02, 5.09, c=BLACK, lw=0.65, ms=6.0, cs="arc3,rad=0.16")
    fig_arr(4.38, 5.34, 5.02, 5.56, c=BLACK, lw=0.65, ms=6.0, cs="arc3,rad=-0.16")

    u_c = draw_stack(2, 5.06, 5.09)
    v_c = draw_stack(3, 5.82, 5.09)
    connect_flow(u_c, v_c, 5.06, 5.82)
    fig_txt(5.115, 4.86, "Chord", sz=5.6, bold=True)
    fig_txt(5.115, 5.32, "52", sz=5.7, bold=True)
    fig_txt(5.875, 4.86, "Non-neg.", sz=5.6, bold=True)
    fig_txt(5.875, 5.31, "47", sz=5.7, bold=True)

    draw_stack(4, 5.06, 5.58)
    fig_txt(5.115, 5.44, "Same-source", sz=5.4, bold=True)
    fig_txt(5.115, 5.73, "22", sz=5.7, bold=True)

    for idx_b, (lab, detail) in enumerate([("Hold-out (13)", "CH 10, BBH 3"), ("Overlap (13)", "CH 5, BFS 8")]):
        yy = 5.46 + idx_b * 0.27
        fig_arr(5.20, 5.58, 5.80, yy, c=BLACK, lw=0.6, ms=5.5)
        draw_stack(5 + idx_b, 5.84, yy)
        fig_txt(6.02, yy - 0.04, lab, sz=5.6, ha="left", bold=True)
        fig_txt(6.02, yy + 0.07, detail, sz=5.2, ha="left")

    paths = save_v2(fig, BASE, "Fig2_dataset_and_screening_v2", dpi=400)
    for k, p in paths.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
