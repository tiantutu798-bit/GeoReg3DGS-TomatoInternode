"""COMPAG V2 Figure 3: Thin-stem geometry regularization, circumferential support, ablation, and sparse-view boundary.

Pure English, 100% pure black text, zero text background boxes, 6-panel high-density layout (a)-(f).
Upgrades over V1:
- 2x2 real multi-station cross-section matrix (lower stem B1 fail 3/8 vs B2 8/8; mid stem B1 6/8 vs B2 8/8)
- Closed 4-sided pure-black axes, black-edged bars, zero colored text
Run with:
  <LOCAL_CONDA_ENVS>/science-plot/bin/python generate_fig3_v2.py
"""
import ast
import csv
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, Patch, Rectangle

import fig_common_v2 as fc
from fig_common_v2 import (
    ROOT, EXP, BLACK, C_MAIN, C_BASE, C_ORANGE, C_GREEN, C_RED, C_TEAL, C_GOLD,
    add_ax_in, panel_label, style_ax, read_ply_xyzrgb, project_3d, save_v2
)

sys.path.insert(0, str(EXP / "scripts"))
import stage5_pcc_v4_centerline as cl

STAGE = EXP / "results/34/20261208_stage6_lopo_v3"
P2 = EXP / "compag_revision_phase2/runs/P2/af4c019e46f9ca1e/P2_20261218_233730_725248"
PCC = EXP / "results/28/20261207_stage5_pcc_formal_v4/source_prediction_v2/full_BFS/sections.csv"
E4 = EXP / "results/38/20261209_stage6_lopo_v3_closeout/unblinded/sparse_view_by_arm.csv"
BFS_TAG = "20261203_bfs_phase2_full11_v7/BFS_2025-06-24"
METRIC = EXP / "results/12" / BFS_TAG
GS = EXP / "results/13" / BFS_TAG

ARMS = ["B1", "B2"]
VARIANTS = ["B1", "2dgs", "raw3dgs", "B2"]
ABL = ["000", "100", "010", "110", "111"]


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text())


def load_data():
    rep = read_json(STAGE / "representatives.json")["scans"]
    surf = read_rows(STAGE / "unblinded/fold_1/reference_surface_error.csv")
    valid = {(r["backend"], r["date"]): r for r in surf if r["metric_usable"] == "True"}
    dates_ch = set.intersection(*[{d for k, d in valid if k == key} for key in ARMS])
    chosen = [s.split("_")[1] for s in rep["CH"]]
    pool = read_rows(STAGE / "appearance_depth_thin_stem.csv")

    def med(k, field):
        r = [x for x in pool if x["variant"] == k and x["scan"] in sum(rep.values(), [])]
        return float(np.median([float(x[field]) for x in r]))

    a = []
    for field in ["pred_to_reference_median_mm", "reference_to_pred_median_mm"]:
        a.append([float(np.median([float(valid[k, d][field]) for d in ds]))
                  for ds, keys in [(dates_ch, ARMS), (chosen, VARIANTS)] for k in keys])
    for field in ["mvs_depth_error_mm", "foreground_psnr_db"]:
        a.append([med(k, field) for k in VARIANTS[1:]])

    daily = {(r["date"], r["arm"]): r for r in read_rows(P2 / "by_day.csv")}
    dates = sorted(set(d for d, _ in daily))
    passed = np.array([[int(daily[d, k]["passed"]) for d in dates] for k in ARMS])
    den = np.array([int(daily[d, "B1"]["N"]) for d in dates])
    det = {r["arm"]: r for r in read_rows(P2 / "detector/detector_response.csv") if r["date"] == "2025-06-24"}
    b = np.array([[float(daily["2025-06-24", k]["rate"]) * 100, float(det[k]["recall"]) * 100,
                   float(det[k]["precision"]) * 100, float(daily["2025-06-24", k]["stem_to_surface_p95"])] for k in ABL]).T

    s_rows = [r for r in read_rows(PCC) if r["method"] == "PCC" and r["endpoint_transition"] == "False"]
    c = []
    for k in ARMS:
        sub = [r for r in s_rows if r["branch"] == k]
        c.append([np.array([float(x[f]) for x in sub if x[f]]) for f in ("point_sectors", "point_empty_deg", "center_bootstrap_mm")])

    e = {(int(r["divisor"]), int(r["planned_n"]), r["mode"]): int(r["qualified_n"])
         for r in read_rows(E4) if r["mode"] in "AB"}
    files = [EXP / "results" / valid[k, "2025-07-21"]["surface"].split("/results/")[-1] for k in ARMS]
    return files, a, dates, passed, den, b, c, e


def openmvs(path, views=False):
    buf = path.read_bytes()
    h, buf = buf.split(b"end_header\n", 1)
    n = int(h.split(b"element vertex ")[1].splitlines()[0])
    at = 0
    rec = struct.Struct("<fffBBB12xB")
    xyz = np.empty((n, 3))
    rgb = np.empty_like(xyz)
    v = {key: np.empty(n, dtype=object) for key in ("view_indices", "view_weights")} if views else {}
    for i in range(n):
        *r, m = rec.unpack_from(buf, at)
        xyz[i] = r[:3]; rgb[i] = r[3:]
        at += rec.size
        if views:
            v["view_indices"][i] = np.frombuffer(buf, "<i4", m, at)
        at += 4 * m + 1
        if views:
            v["view_weights"][i] = np.frombuffer(buf, "<i4", m, at)
        at += 4 * m
    return xyz, rgb / 255.0, v


def load_helper_funcs(script, names):
    path = EXP / "scripts" / script
    tree = ast.parse(path.read_text())
    tree.body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names]
    ns = dict(np=np, struct=struct, Path=Path, ROOT=EXP, load=read_json)
    exec(compile(tree, str(path), "exec"), ns)
    return SimpleNamespace(**{n: ns[n] for n in names})


def load_slices(edge="2-3"):
    day = "2025-06-24"
    info = read_json(P2 / day / "reference_transform.json")
    graph = ROOT.parent / info["graph_file"]
    g = read_json(graph)
    cfg = read_json(EXP / "compag_revision_phase2/P1_archive/data/02_configs/frozen.json")["parameters"]
    align = lambda x: (np.asarray(x) * 1000) @ np.array(info["rotation"]).T + info["translation_mm"]
    e = next(e for e in g["edges"] if e["type"] == "STEM" and f"{e['source']}-{e['target']}" == edge)
    ax_c = cl.Axis(align(e.get("path") or e["anchors"]))
    raw = np.loadtxt(graph.parents[1] / "BFS_ANNOTATED_TXT/BFS_06242025_annotated_ext.txt", usecols=(0, 1, 2, 6))
    m = g["meta"]["transform"]
    stem = align((raw[raw[:, 3] == 7, :3] + m["translate"]) @ np.array(m["rotate"]).T / m["scale_div"])
    idx, u = ax_c.crop(stem, 5.0)
    r0 = float(np.clip(np.median(np.linalg.norm(stem[idx] - ax_c.curve(u), axis=1)), 0.6, 4.5))
    ax_c.radius_prior = lambda t: np.full_like(np.asarray(t, dtype=float), r0)
    mvs = load_helper_funcs("stage6_v3_pcc_e7.py", ["b1_view_map", "azimuth_bit", "b1_support"])
    project = load_helper_funcs("stage5_pcc_b2_projection_probe.py", ["project"]).project
    result = []
    for k in ARMS:
        tab = [r for r in read_rows(P2 / day / k / "sections.csv") if r["edge"] == edge]
        grid = np.array([float(r["u"]) for r in tab])
        if k == "B1":
            points, rgb, view = openmvs(METRIC / "plant_surface_mm.ply", True)
        else:
            points, rgb = read_ply_xyzrgb(GS / "b2/gaussian_surface_mm.ply")
        idx, u = ax_c.crop(points, cl.roi_radius(r0, cfg["support"]))
        x = points[idx]
        if k == "B1":
            v5 = "20261202_ita_bfs_full11_v5/BFS_2025-06-24"
            meta = dict(poses="results/09/" + v5 + "/poses.json", mvs="results/12/" + v5,
                        calibration="results/10/20261202_ita_bfs_full11_v6/BFS_2025-06-24/calibration.json")
            _, bits, _ = next(mvs.b1_support(meta, view, day, {edge: (ax_c, x, idx, u)}, {}))
        else:
            origin = np.load(METRIC / "initialization.npz")["center_mm"]
            alpha = read_json(GS / "b2/surface_summary.json")["min_alpha"]
            bits = np.zeros(len(x), dtype=np.uint16)
            for f in sorted((GS / "fit2600/modeling_renders").glob("*.npz")):
                train = METRIC / "training_views" / f.name
                with np.load(train) as z:
                    pose = z["view"]
                cam = -pose[:3, :3].T @ pose[:3, 3] + origin
                ok = project(x - origin, np.zeros(3), train, f, alpha)[0]
                bits[ok] |= mvs.azimuth_bit(cam - ax_c.points[[0, -1]].mean(0))
        out = cl.section_profile(ax_c, x, u, bits, grid, cfg, True, (0.0, 1.0))
        result.append((points, rgb, x, u, cl.camera_counts(bits) >= 2, out))
    return ax_c, grid, r0, result


def draw_cloud(ax, u, v, d, rgb, bounds, size):
    l, r, b, t = bounds
    ids = np.flatnonzero((u >= l) & (u <= r) & (v >= b) & (v <= t))
    ids = ids[np.argsort(d[ids])]
    ax.set(xlim=(l, r), ylim=(b, t), aspect="equal")
    ax.axis("off")
    ax.scatter(u[ids], v[ids], c=rgb[ids], s=size, linewidths=0, rasterized=True)


def main():
    fc.apply_compag_style()
    files, a_vals, dates, passed, den, b_vals, c_vals, e_vals = load_data()

    W, H = 7.48, 7.18
    fig = plt.figure(figsize=(W, H), dpi=400, facecolor="#FFFFFF")
    pal4 = [C_BASE, C_ORANGE, C_TEAL, C_MAIN]

    def ftxt(x, y, s, sz=6.0, ha="center", va="center", bold=False):
        fig.text(x / W, 1.0 - y / H, s, fontsize=sz, color=BLACK, ha=ha, va=va,
                 fontweight="bold" if bold else "normal", zorder=20)

    # =========================================================================
    # PANEL (a): CH 07-21 Point Cloud Visual Comparison (B1 vs B2 + Zoom-in)
    # =========================================================================
    panel_label(fig, 0.04, 0.04, "(a)", W, H, fontsize=8.8)
    ftxt(1.52, 0.11, "CH 07-21 (hold-out)", sz=6.2, bold=True)
    for j, p in enumerate(files):
        x0 = 0.06 + j * 1.48
        xyz, rgb = openmvs(p)[:2] if j == 0 else read_ply_xyzrgb(p)
        u, v, d = project_3d(xyz, 0, 0, 0)
        ax_m = add_ax_in(fig, x0, 0.22, 0.96, 1.18, W, H)
        draw_cloud(ax_m, u, v, d, rgb, (-148, 138, 75, 400), 0.14)
        ax_z = add_ax_in(fig, x0 + 0.99, 0.30, 0.41, 0.80, W, H)
        box = (-8, 12, 130, 168)
        draw_cloud(ax_z, u, v, d, rgb, box, 1.25)
        ax_m.add_patch(Rectangle((box[0], box[2]), 20, 38, lw=0.85, ec=C_RED, ls="--", fc="none"))
        for sp in ax_z.spines.values():
            sp.set(visible=True, color=C_RED, lw=0.8, ls="--")
        ax_z.set_xticks([]); ax_z.set_yticks([])
        for ya, yb in [(168, 1.0), (130, 0.0)]:
            fig.add_artist(ConnectionPatch((12, ya), (0.0, yb), "data", "axes fraction",
                                           axesA=ax_m, axesB=ax_z, color=C_RED, lw=0.65, ls="--", zorder=15))
        ax_z.plot([-3, 7], [120, 120], lw=1.1, color=BLACK, solid_capstyle="butt", clip_on=False)
        ax_z.text(2, 117.5, "10 mm", ha="center", va="top", color=BLACK, fontsize=5.3, clip_on=False)
        ftxt(x0 + 0.72, 1.50, ["OpenMVS (B1)", "GeoReg-3DGS (B2)"][j], sz=5.9, bold=True)

    # =========================================================================
    # PANEL (a) right: 4 Quantitative Reconstruction Metrics (Closed Black Boxes)
    # =========================================================================
    fig.legend(
        [Patch(fc=c, ec=BLACK, lw=0.5) for c in pal4],
        ["OpenMVS (B1)", "2DGS", "Raw-3DGS", "GeoReg-3DGS (B2)"],
        loc="center", bbox_to_anchor=(5.40 / W, 1.0 - 0.11 / H), ncol=4,
        frameon=False, fontsize=5.6, handlelength=1.0, handletextpad=0.35, columnspacing=0.8
    )
    specs_b = [
        (3.38, 1.24, "Pred → Ref (mm)", 33.5, [0, 10, 20, 30], 2),
        (4.84, 1.24, "Ref → Pred (mm)", 1.05, [0.0, 0.3, 0.6, 0.9], 3),
        (6.28, 0.52, "Depth (mm)", 2.45, [0, 1, 2], 2),
        (6.95, 0.50, "PSNR (dB)", 25.5, [0, 10, 20], 1),
    ]
    for i, (xb, wb, ylab, ylim_max, yticks, dec) in enumerate(specs_b):
        ax_b = add_ax_in(fig, xb, 0.36, wb, 1.00, W, H)
        style_ax(ax_b, grid_y=False)
        ax_b.set_ylim(0, ylim_max); ax_b.set_yticks(yticks)
        ax_b.set_title(ylab, fontsize=5.7, color=BLACK, pad=2.5)
        ax_b.tick_params(axis="y", labelsize=5.3, pad=1.5)
        if i < 2:
            xx = np.array([0, 1, 2.35, 3.35, 4.35, 5.35])
            ax_b.axvline(1.68, lw=0.55, ls="--", color="#888888")
            bs = ax_b.bar(xx, a_vals[i], width=0.72, color=[C_BASE, C_MAIN] + pal4, edgecolor=BLACK, lw=0.45, zorder=3)
            for b_i, val in zip(bs, a_vals[i]):
                lbl = f"{val:.1f}" if i == 0 else f"{val:.2f}"
                ax_b.text(b_i.get_x() + b_i.get_width() / 2, val + ylim_max * 0.045, lbl,
                          ha="center", va="bottom", fontsize=5.0, color=BLACK)
            ax_b.set_xlim(-0.55, 5.95)
            ax_b.set_xticks([0.5, 3.85]); ax_b.set_xticklabels(["11 dates", "3 rep."], fontsize=5.4)
        else:
            bs = ax_b.bar(np.arange(3), a_vals[i], width=0.68, color=pal4[1:], edgecolor=BLACK, lw=0.45, zorder=3)
            for b_i, val in zip(bs, a_vals[i]):
                ax_b.text(b_i.get_x() + b_i.get_width() / 2, val + ylim_max * 0.028, f"{val:.2f}" if i == 2 else f"{val:.1f}",
                          ha="center", va="bottom", fontsize=5.1, color=BLACK)
            ax_b.set_xlim(-0.58, 2.58)
            ax_b.set_xticks([1]); ax_b.set_xticklabels(["9 rep."], fontsize=5.4)
        ax_b.tick_params(axis="x", length=0, pad=2.0)

    # =========================================================================
    # PANEL (b): BFS Daily Strict Pass Rate (1,450 Stations) + 06-24 Loss Ablation
    # =========================================================================
    panel_label(fig, 0.04, 1.66, "(b)", W, H, fontsize=8.8)
    ax_c1 = add_ax_in(fig, 0.44, 1.90, 2.86, 1.18, W, H)
    style_ax(ax_c1, grid_y=False)
    ax_c1.set_ylim(-4, 105); ax_c1.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c1.set_ylabel("Strict pass rate (%)", fontsize=6.0, labelpad=1.5)
    ax_c1.set_xlim(-0.35, 7.35)
    ax_c1.axvspan(4.5, 7.35, fc="#EEEEEE", zorder=0)
    ax_c1.text(5.92, 92, "July occlusion", fontsize=5.5, color=BLACK, ha="center")
    ax_c1.text(5.92, 76, "B1: 0/996\nB2: 111/996", fontsize=5.3, color=BLACK, ha="center", va="top")
    hs = []
    for i, k in enumerate(ARMS):
        h, = ax_c1.plot(range(8), 100 * passed[i] / den, ["s--", "o-"][i],
                        color=[C_BASE, C_MAIN][i], lw=1.15, ms=3.8, mec=BLACK, mew=0.45, zorder=4)
        hs.append(h)
    ax_c1.legend(hs, [f"B1 ({passed[0].sum()}/1450, 4.90%)", f"B2 ({passed[1].sum()}/1450, 31.24%)"],
                 loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False,
                 fontsize=5.3, handlelength=1.4, columnspacing=0.6)
    ax_c1.set_xticks(range(8))
    ax_c1.set_xticklabels([f"{d[5:]}\n({n})" for d, n in zip(dates, den)], fontsize=5.2)
    ax_c1.tick_params(axis="x", pad=2.0)

    # Right side of (c): Loss ablation (000..111) + P95 surface error
    ax_c2 = add_ax_in(fig, 3.74, 1.90, 2.34, 1.18, W, H)
    style_ax(ax_c2, grid_y=False)
    ax_c2.set_ylim(0, 118); ax_c2.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c2.set_ylabel("Rate (%)", fontsize=6.0, labelpad=1.5)
    ax_c2.set_xlim(-0.55, 4.55)
    ab_cols = [C_MAIN, C_TEAL, C_ORANGE]
    for i in range(3):
        bs = ax_c2.bar(np.arange(5) + (i - 1) * 0.27, b_vals[i], width=0.25,
                       color=ab_cols[i], edgecolor=BLACK, lw=0.4, zorder=3)
        for b_i, val in zip(bs, b_vals[i]):
            lbl_v = "100" if val >= 99.95 else f"{val:.1f}"
            ax_c2.text(b_i.get_x() + b_i.get_width() / 2, val + 2.4, lbl_v,
                       ha="center", va="bottom", fontsize=4.65, color=BLACK)
    ax_c2.set_xticks(range(5))
    ax_c2.set_xticklabels(["000\nBase", "100\nSil.", "010\nDep.", "110\nD+S", "111\nFull"], fontsize=5.3)
    ax_c2.tick_params(axis="x", length=0, pad=2.0)
    ax_c2.legend([Patch(fc=c, ec=BLACK, lw=0.45) for c in ab_cols], ["Pass", "Recall", "Prec."],
                 loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False,
                 fontsize=5.4, handlelength=0.9, columnspacing=0.7)

    ax_c3 = add_ax_in(fig, 6.40, 1.90, 1.04, 1.18, W, H)
    style_ax(ax_c3, grid_y=False)
    ax_c3.set_ylim(0, 1.24); ax_c3.set_yticks([0.0, 0.5, 1.0])
    ax_c3.set_ylabel("P95 err. (mm)", fontsize=5.8, labelpad=1.2)
    bs = ax_c3.bar(np.arange(5), b_vals[3], width=0.56, color="#8AA4B5", edgecolor=BLACK, lw=0.45, zorder=3)
    for b_i, val in zip(bs, b_vals[3]):
        ax_c3.text(b_i.get_x() + b_i.get_width() / 2, val + 0.045, f"{val:.2f}",
                   ha="center", va="bottom", fontsize=5.0, color=BLACK)
    ax_c3.set_xticks(range(5)); ax_c3.set_xticklabels(ABL, fontsize=5.2, rotation=35, ha="right")
    ax_c3.tick_params(axis="x", length=0, pad=1.5)

    # =========================================================================
    # PANEL (c): BFS Predicted Stem Cross-Sectional Distributions (3 Closed Boxes)
    # =========================================================================
    panel_label(fig, 0.04, 3.44, "(c)", W, H, fontsize=8.8)
    rng = np.random.default_rng(516)
    c_specs = [
        (0.62, "Valid sectors (0–8)", (-0.3, 8.6), [0, 2, 4, 6, 8], 0),
        (3.04, "Max angular gap (°)", (-8, 305), [0, 100, 200, 300], 1),
        (5.46, "Half-sample shift (mm)", (-0.04, 1.32), [0.0, 0.4, 0.8, 1.2], 3),
    ]
    for j, (xc, xlabel, xlim, xticks, dec) in enumerate(c_specs):
        ax_d = add_ax_in(fig, xc, 3.58, 1.94, 0.96, W, H)
        style_ax(ax_d, grid_x=False)
        ax_d.set_xlim(xlim); ax_d.set_xticks(xticks)
        ax_d.set_xlabel(xlabel, fontsize=5.9, labelpad=1.5)
        ax_d.set_ylim(-0.52, 1.64)
        for i, col in enumerate([C_BASE, C_MAIN]):
            y = 1 - i
            v = c_vals[i][j]
            m = float(np.median(v))
            strip = v + rng.uniform(-0.16, 0.16, len(v)) if j == 0 else v
            ax_d.scatter(strip, y - 0.17 - rng.random(len(v)) * 0.24, c=col, alpha=0.45, s=2.8, lw=0, rasterized=True)
            ax_d.boxplot(v, positions=[y + 0.08], widths=0.25, orientation="horizontal", patch_artist=True,
                         showfliers=False, manage_ticks=False,
                         boxprops=dict(facecolor=tuple(0.35 * np.array(to_rgb(col)) + 0.65), edgecolor=BLACK, lw=0.65),
                         medianprops=dict(color=BLACK, lw=1.2), whiskerprops=dict(color=BLACK, lw=0.6),
                         capprops=dict(color=BLACK, lw=0.6))
            ax_d.text(m, y + 0.27, f"{m:.{dec}f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=BLACK)
        ax_d.set_yticks([1, 0])
        ax_d.set_yticklabels([f"{k}\n(n={len(c_vals[i][j])})" for i, k in enumerate(ARMS)], fontsize=5.4)
        ax_d.tick_params(axis="y", length=0, pad=2.0)

    # =========================================================================
    # PANEL (d): 2x2 Multi-Station Normal Cross-Section Slice Matrix (S2 top, S1 bottom -> spatial match!)
    # =========================================================================
    panel_label(fig, 0.04, 4.86, "(d)", W, H, fontsize=8.8)
    ax_stem, stations, r0, clouds = load_slices("2-3")
    # Row 0 = S2 (u=0.60, upper stem), Row 1 = S1 (u=0.18, lower stem) -> matches vertical order on plant!
    ix_list = [31, 8]
    t_ref = stations[31]
    origin_ref = ax_stem.curve(t_ref)
    tang_ref = ax_stem.curve.derivative()(t_ref); tang_ref /= np.linalg.norm(tang_ref)
    pts_b2, rgb_b2 = clouds[1][:2]
    az = np.rad2deg(np.arctan2(-tang_ref[1], tang_ref[0]))
    u2, v2, d2 = project_3d(pts_b2, origin_ref, az, 0)
    keep = (pts_b2[:, 2] > 5) & ((np.linalg.norm(pts_b2[:, :2] - origin_ref[:2], axis=1) < 23) |
                                 (pts_b2[:, 2] > 42) | (rgb_b2[:, 1] - 0.5 * (rgb_b2[:, 0] + rgb_b2[:, 2]) > 0.045))
    keep &= (v2 > 5) | (abs(u2) < 26)
    keep &= (v2 > -21) | (abs(u2) < 12)
    ax_p = add_ax_in(fig, 0.14, 5.06, 1.38, 1.88, W, H)
    draw_cloud(ax_p, u2[keep], v2[keep], d2[keep], rgb_b2[keep], (-52, 64, -39, 79), 0.25)
    # Mark S2 (upper, ix=31) and S1 (lower, ix=8) on the stem
    for lbl_s, ix in [("S2", 31), ("S1", 8)]:
        pt_s = ax_stem.curve(stations[ix])
        us, vs, _ = project_3d(pt_s[None, :], origin_ref, az, 0)
        ax_p.add_patch(Rectangle((us[0] - 7, vs[0] - 5), 14, 10, fill=False, ec=C_RED, lw=0.8, ls="--", zorder=6))
        ax_p.annotate(lbl_s, xy=(us[0] + 7, vs[0]), xytext=(us[0] + 22, vs[0]),
                      fontsize=5.8, fontweight="bold", color=BLACK, va="center",
                      arrowprops=dict(arrowstyle="-", color=C_RED, lw=0.65))
    ftxt(0.83, 7.03, "BFS 06-24 (B2)", sz=5.8, bold=True)

    # Legend for cross-sections above the 2x2 matrix
    fig.legend(
        [Line2D([], [], marker="o", ms=3.5, color=C_MAIN, ls="none"),
         Line2D([], [], color=BLACK, lw=0.85),
         Line2D([], [], marker="+", mew=1.1, ms=4.5, ls="none", color=C_RED),
         Line2D([], [], color=C_ORANGE, lw=1.25)],
        ["Shell pts", "Fitted circle", "Center", "Max gap"],
        loc="center", bbox_to_anchor=(3.18 / W, 1.0 - 4.94 / H), ncol=4,
        frameon=False, fontsize=5.3, handlelength=1.0, handletextpad=0.3, columnspacing=0.65
    )

    # Column headers & spatially matched row labels (S2 upper -> row 0; S1 lower -> row 1)
    ftxt(2.58, 5.08, "OpenMVS (B1)", sz=5.8, bold=True)
    ftxt(3.84, 5.08, "GeoReg-3DGS (B2)", sz=5.8, bold=True)
    ftxt(1.76, 5.62, "S2\n(u=0.60)", sz=5.5, bold=True)
    ftxt(1.76, 6.58, "S1\n(u=0.18)", sz=5.5, bold=True)

    for row_i, ix in enumerate(ix_list):
        t_s = stations[ix]
        orig = ax_stem.curve(t_s)
        tang = ax_stem.curve.derivative()(t_s); tang /= np.linalg.norm(tang)
        norm = np.cross(tang, np.eye(3)[np.argmin(abs(tang))]); norm /= np.linalg.norm(norm)
        plane = np.column_stack((norm, np.cross(tang, norm)))
        for col_i, (_, _, x_pts, u_pts, confirmed, results) in enumerate(clouds):
            r = results[ix]
            delta = x_pts - orig
            ring = delta @ plane
            rr = np.linalg.norm(ring, axis=1)
            mask = (abs(u_pts - t_s) * ax_stem.length <= 1.8 * 0.6) & (abs(delta @ tang) <= 0.60) & confirmed & (rr >= 0.38 * r0) & (rr <= 1.65 * r0)
            shell = ring[mask]
            ax_sl = add_ax_in(fig, 2.04 + col_i * 1.26, 5.18 + row_i * 0.96, 1.06, 0.86, W, H)
            ax_sl.set_aspect("equal"); ax_sl.set(xlim=(-2.95, 2.95), ylim=(-2.95, 3.35))
            for sp in ax_sl.spines.values():
                sp.set(color="#CCCCCC", lw=0.45)
            ax_sl.set_xticks([]); ax_sl.set_yticks([])
            for th in np.arange(4) * np.pi / 4:
                ax_sl.plot(np.array([-1, 1]) * 2.15 * np.cos(th), np.array([-1, 1]) * 2.15 * np.sin(th),
                           lw=0.4, c="#CCCCCC", ls=":", zorder=0)
            ax_sl.scatter(*shell.T, s=5.0, color=[C_BASE, C_MAIN][col_i], edgecolor=BLACK, lw=0.18, alpha=0.92, zorder=3)
            if r.get("center_mm") is not None and r.get("radius_mm") is not None:
                ctr = (np.asarray(r["center_mm"]) - orig) @ plane
                ax_sl.add_patch(Circle(ctr, r["radius_mm"], ec=BLACK, fc="none", lw=0.85, zorder=4))
                ax_sl.plot(*ctr, marker="+", mew=1.2, ms=5.2, c=C_RED, zorder=5)
            # Draw max angular gap arc
            angles = np.arctan2(shell[:, 1], shell[:, 0]) % (2 * np.pi)
            bins = np.floor(angles * 4 / np.pi).astype(int) % 8
            valid_a = [angles[bins == s_k] for s_k in range(8) if (bins == s_k).sum() >= 2]
            if len(valid_a) >= 2:
                th_m = np.sort([np.angle(np.exp(1j * vv).mean()) % (2 * np.pi) for vv in valid_a])
                th_m = np.r_[th_m, th_m[0] + 2 * np.pi]
                g_idx = int(np.argmax(np.diff(th_m)))
                arc = np.linspace(th_m[g_idx], th_m[g_idx + 1], 100)
                ax_sl.plot(2.26 * np.cos(arc), 2.26 * np.sin(arc), c=C_ORANGE, lw=1.15)
            # Clean pure-black metric summary strictly in clear top margin
            ax_sl.text(0.50, 0.97, f"{r['point_sectors']}/8, gap {r['point_empty_deg']:.0f}°",
                       transform=ax_sl.transAxes, fontsize=5.1, color=BLACK, ha="center", va="top")
            if row_i == 1 and col_i == 1:
                ax_sl.plot([-2.72, -1.72], [-2.70, -2.70], color=BLACK, lw=1.0)
                ax_sl.text(-2.22, -2.50, "1 mm", fontsize=5.0, color=BLACK, ha="center", va="bottom")

    # =========================================================================
    # PANEL (e): E4 Sparse-View Calibration Qualification Rate (60 Trials, matches manuscript Fig. 3e)
    # =========================================================================
    panel_label(fig, 4.62, 4.86, "(e)", W, H, fontsize=8.8)
    ax_f = add_ax_in(fig, 4.98, 5.20, 2.42, 1.62, W, H)
    style_ax(ax_f, grid_y=False)
    ax_f.set_ylim(0, 118); ax_f.set_yticks([0, 20, 40, 60, 80, 100])
    ax_f.set_ylabel("Scale pass rate (%)", fontsize=6.0, labelpad=1.5)
    ax_f.set_xlim(-0.55, 3.85)
    ax_f.axvline(1.65, c="#888888", ls="--", lw=0.6)
    xx = np.array([0, 1, 2.3, 3.3])
    for i, (k, col) in enumerate([("A", C_GREEN), ("B", C_ORANGE)]):
        ls_v = [(e_vals[d, n, k], n) for d in (2, 4) for n in (12, 3)]
        bs = ax_f.bar(xx + (i - 0.5) * 0.36, [100 * x / n for x, n in ls_v], width=0.33,
                      color=col, edgecolor=BLACK, lw=0.45, zorder=3)
        for b_i, (xv, nv) in zip(bs, ls_v):
            ax_f.text(b_i.get_x() + b_i.get_width() / 2, 100 * xv / nv + 2.5, f"{xv}/{nv}",
                      ha="center", va="bottom", fontsize=5.4, color=BLACK)
    ax_f.set_xticks(xx)
    ax_f.set_xticklabels(["R1", "Recheck", "R1", "Recheck"], fontsize=5.5)
    ax_f.tick_params(axis="x", length=0, pad=2.5)
    ax_f.text(0.5, -0.16, "1/2 views", transform=ax_f.get_xaxis_transform(), ha="center", va="top", fontsize=5.8, fontweight="bold", color=BLACK)
    ax_f.text(2.8, -0.16, "1/4 views", transform=ax_f.get_xaxis_transform(), ha="center", va="top", fontsize=5.8, fontweight="bold", color=BLACK)
    ax_f.legend([Patch(fc=C_GREEN, ec=BLACK, lw=0.45), Patch(fc=C_ORANGE, ec=BLACK, lw=0.45)],
                ["Mode A (fixed)", "Mode B (recalib.)"],
                loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=2, frameon=False,
                fontsize=5.4, handlelength=0.95, columnspacing=0.7)

    paths = save_v2(fig, BASE, "Fig3_thin_stem_reconstruction_v2", dpi=400)
    for k, p in paths.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
