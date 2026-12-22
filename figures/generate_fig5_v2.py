"""COMPAG V2 Figure 5: Analytic bending-elongation decoupling, 2^3 factorial ablation, slippage bound, and BFS validation.

Pure English, 100% pure black text, zero text background boxes, 6-panel high-density layout (a)-(f).
Upgrades over V1:
- Panel (b) replaces binary text codes + footnote prose with crisp F/G/T dot-matrix table
- Panel (c) adds miniature axial growth-rate profile schematics directly above G0/G1/G3/G4
- Panel (d) pairs real cross-date support strips with schematic common-interval geometry
- All panels use closed 4-sided pure-black boxes and pure-black labels
Run with:
  <LOCAL_CONDA_ENVS>/science-plot/bin/python generate_fig5_v2.py
"""
import ast
import csv
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import BSpline
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle

import fig_common_v2 as fc
from fig_common_v2 import (
    ROOT, EXP, BLACK, C_MAIN, C_BASE, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_TEAL, C_GOLD,
    add_ax_in, panel_label, style_ax, read_ply_xyzrgb, save_v2
)

P1 = EXP / "compag_revision_phase2/20261218_214810_229448_P1_evidence_and_feasibility"
FAIR = P1 / "05_pcc_fair_ablation"
GROW = P1 / "06_nonuniform_growth"
BATCH = "20261207_stage5_pcc_formal_v4"
FORMAL = EXP / "results/33A" / BATCH / "coordinate"
REAL = EXP / "results/28" / BATCH / "source_prediction_v2/full_BFS"


def read_rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_json(p):
    return json.loads(p.read_text())


def arr(v):
    return np.array(json.loads(v), float)


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / norm(v)[..., None]


def helix(par):
    L, k, t = par
    w = np.hypot(k, t)
    u = np.linspace(0, 1, 300)
    return np.c_[L * k * (1 - np.cos(w * u)) / w**2, L * t * u / w, L * k * np.sin(w * u) / w**2]


def support(recs, key, dates, interval):
    groups = [sorted([r for r in recs if r[key] == d], key=lambda r: float(r["u"])) for d in dates]
    grid = np.array([float(r["u"]) for r in groups[0]])
    good = np.array([[r["status"] == "supported" for r in g] for g in groups])
    return grid, good, interval


def load_local_case():
    prefix = "B2:2025-06-26:2025-07-16:PE:2025-06-26:N16-N17"
    sel = lambda k: [r for r in read_rows(REAL / (k + ".csv")) if r["method"] == "PCC" and r["sample"] == prefix]
    r, = sel("growth_differences")
    dates = [r["date_from"], r["date_to"]]
    vals = np.array([float(r["delta_" + k + "_mm"]) for k in "DQS"])
    interval = arr(r["u_interval"])
    sup = support(sel("sections"), "date", dates, interval)
    cases = []
    for day in dates:
        line, = [x for x in sel("centerlines") if x["date"] == day]
        n = int(line["knot_intervals"])
        fitted = BSpline(np.r_[np.zeros(3), np.linspace(0, 1, n + 1), np.ones(3)], arr(line["control_points_mm"]), 3)
        u = np.linspace(0, 1, 513)
        with np.load(REAL / f"sample_053_{day}.npz") as z:
            cases.append((z["surface_mm"], z["axis_points"], fitted(u), z["u"]))
    return cases, sup, vals


def load_public_path(day):
    reg = read_json(P1 / "07_bfs_recoverability/registration.json")[f"2025-06-{day}"]
    graph = read_json(ROOT.parent / reg["graph_file"])
    edge = next(t for t in graph["edges"] if t["type"] == "STEM" and str(t["source"]) == "1" and str(t["target"]) == "2")
    path = (1000 * np.array(edge["path"])) @ np.array(reg["rotation"]).T + reg["translation_mm"]
    v = np.diff(path, axis=0)
    lens, dirs = norm(v), unit(v)
    ok = (lens[:-1] > 0.05) & (lens[1:] > 0.05)
    angle = np.degrees(np.arccos(np.clip((dirs[1:] * dirs[:-1]).sum(1), -1, 1)))
    k = 1 + int(np.argmax(np.where(ok, angle, -1)))
    turn = float(angle[k - 1])
    normal = unit(np.cross(dirs[k - 1], dirs[k]))
    vert = unit(np.array([0.0, 0.0, 1.0]) - normal[2] * normal)
    hor = np.cross(vert, normal)
    if hor @ dirs[k - 1] < 0:
        hor = -hor
    basis = np.column_stack((hor, vert, normal))
    xyz, rgb = read_ply_xyzrgb(EXP / f"results/13/20261203_bfs_phase2_full11_v7/BFS_2025-06-{day}/b2/gaussian_surface_mm.ply")
    return (xyz - path[k]) @ basis, rgb, (path - path[k]) @ basis, k, turn


def load_data():
    m = read_rows(FORMAL / "mechanism_results.csv")
    spec = ast.parse((EXP / "scripts/stage5_pcc_v4_formal.py").read_text())
    settings = {
        n.args[0].value: [ast.literal_eval(v) for v in n.args[1:3]]
        for n in ast.walk(spec)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "spec" and isinstance(n.args[0], ast.Constant)
    }
    a = []
    for name in ["pure_bending", "extension_and_bending"]:
        pair = [helix(v) for v in settings[name]]
        rec = [r for r in m if r["scenario"] == name and r["method"] == "PCC"]
        truth = [float(rec[0]["true_delta_" + k + "_mm"]) for k in "DQS"]
        a.append((truth, pair, [float(r["delta_S_mm"]) for r in rec]))

    method_data = {}
    for k in dict.fromkeys(x["method"] for x in m):
        sub = [r for r in m if r["method"] == k]
        ok = [r for r in sub if r["status"] == "full"]
        method_data[k] = (float(np.mean([abs(float(r["signed_error_delta_S_mm"])) for r in ok])),
                          len(ok), sum(r["status"] == "local_only" for r in sub))
    b = [(round(method_data["endpoints_chord"][0], 4), 27, 0),
         method_data["MST_sections"], method_data["TreeQSM_2.4.1_local_stem_adapter"]]
    facts = read_rows(FAIR / "factorial.csv")
    for key in [f"{i:03b}" for i in range(8)]:
        rr = [r for r in facts if r["arm"] == key]
        v = [abs(float(x["error"])) for x in rr if x["status"] == "full"]
        b.append((float(np.mean(v)), len(v), sum(x["status"] == "local_only" for x in rr)))
    b = np.array(b)

    points = read_rows(GROW / "point_cases.csv")
    c = []
    for status in ("full", "local_only"):
        c.append([float(np.mean([abs(float(r["slip"])) for r in points if r["profile"] == str(j) and r["status"] == status]))
                  for j in (0, 1, 3, 4)])

    s = read_rows(FORMAL / "sections.csv")
    d = []
    for seed in ["6350125", "6350128"]:
        case = next(r for r in m if r["method"] == "PCC" and r["replicate_seed"] == seed)
        rec = [r for r in s if r["replicate_seed"] == seed and r["method"] == "PCC"]
        d.append(support(rec, "day", ["1", "2"], [float(case["u0"]), float(case["u1"])]))

    src = read_rows(P1 / "04_historical_audit/endpoint_22_by_branch.csv")
    pair_e = sorted([r for r in src if r["plant"] == "BFS" and r["branch"] == "B2" and r["PCC"] == r["TreeQSM"] == "full"],
                    key=lambda r: r["id"])
    e = np.array([[float(r[k + "_err"]) for r in pair_e] for k in ("PCC", "TreeQSM")])
    return a, b, c, d, e, load_local_case()


def draw_cloud(ax, xyz, rgb, box, s, fade=0.0, depth=None):
    l, r, b, t = box
    x, y, z = xyz.T
    ok = (x >= l) & (x <= r) & (y >= b) & (y <= t)
    if depth is not None:
        ok &= abs(z) < depth
    ids = np.flatnonzero(ok)
    ids = ids[z[ids].argsort()]
    ax.set(xlim=(l, r), ylim=(b, t), aspect="equal")
    ax.axis("off")
    ax.scatter(x[ids], y[ids], c=rgb[ids] * (1 - fade) + fade, lw=0, s=s, rasterized=True)


def trace(ax, xy, col, lw=1.1, ls="-"):
    ax.plot(*xy.T, color=col, lw=lw, ls=ls, solid_capstyle="round",
            path_effects=[pe.withStroke(linewidth=lw + 0.85, foreground="#FFFFFF")], zorder=4)


def main():
    fc.apply_compag_style()
    a_dat, b_dat, c_dat, d_dat, e_dat, f_dat = load_data()

    W, H = 7.48, 6.45
    fig = plt.figure(figsize=(W, H), dpi=400, facecolor="#FFFFFF")

    def ftxt(x, y, s, sz=5.8, ha="center", va="center", bold=False):
        fig.text(x / W, 1.0 - y / H, s, fontsize=sz, color=BLACK, ha=ha, va=va,
                 fontweight="bold" if bold else "normal", zorder=20)

    # =========================================================================
    # PANEL (a): Analytic Helix Bending-Elongation Decomposition (Closed Box)
    # =========================================================================
    panel_label(fig, 0.04, 0.04, "(a)", W, H, fontsize=8.8)
    ax_a = add_ax_in(fig, 0.44, 0.28, 2.08, 1.66, W, H)
    style_ax(ax_a, grid_y=False)
    ax_a.set(ylim=(-1.60, 6.45), xlim=(-0.55, 1.55), yticks=[-1, 0, 1, 2, 3, 4, 5, 6])
    ax_a.set_yticklabels(["−1", "0", "1", "2", "3", "4", "5", "6"], fontsize=5.6)
    ax_a.axhline(0, lw=0.65, color=BLACK)
    ax_a.set_ylabel("Analytic increment (mm)", fontsize=6.0, labelpad=1.5)
    ax_a.set_xticks([0, 1]); ax_a.set_xticklabels(["Pure bend", "Bend + ext."], fontsize=5.8)
    ax_a.tick_params(axis="x", length=0, pad=2.5)
    cols_a = [C_BASE, C_ORANGE, C_MAIN]
    for i, (truth, pair, _) in enumerate(a_dat):
        xx = i + np.arange(-1, 2) * 0.265
        bs = ax_a.bar(xx, truth, color=cols_a, width=0.23, edgecolor=BLACK, lw=0.45, zorder=3)
        for b_i, val in zip(bs, truth):
            dy = 0.16 if val >= 0 else -0.18
            lbl_v = f"{val:.3f}".replace("-", "−")
            ax_a.text(b_i.get_x() + b_i.get_width() / 2, val + dy, lbl_v,
                      ha="center", va="bottom" if val >= 0 else "top", fontsize=5.0, color=BLACK)
    # Crisp inset helix projections in top-left blank area of ax_a (zero overlap)
    for j, (_, pair, _) in enumerate(a_dat):
        ax_in = add_ax_in(fig, 0.50 + j * 0.62, 0.36, 0.56, 0.34, W, H)
        ax_in.set_aspect("equal"); ax_in.axis("off")
        for day, p in enumerate(pair):
            tang = unit(p[1, 1:])
            ax_in.plot(p[:, 1:] @ tang, p[:, 0], c=[C_BASE, C_MAIN][day], ls=["--", "-"][day], lw=0.95)
        ax_in.set(xlim=(-1, 36), ylim=(-1, 15))
        ax_in.text(17.5, -2.5, ["Pure", "Bend+ext."][j], fontsize=4.9, color=BLACK, ha="center", va="top")
    ax_a.legend([Patch(fc=c, ec=BLACK, lw=0.45) for c in cols_a], [r"$\Delta D$", r"$\Delta Q$", r"$\Delta S$"],
                loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=3, frameon=False,
                fontsize=5.6, handlelength=0.95, columnspacing=0.8)
    ax_a.text(0.03, 0.62, "t1 (--) → t2 (—)\nPCC MAE: 0.00115", transform=ax_a.transAxes, fontsize=5.0, color=BLACK, va="top")

    # =========================================================================
    # PANEL (b): 6 Methods + 2^3 Factorial Dot-Matrix (F, G, T) & Validity Rate
    # =========================================================================
    panel_label(fig, 2.74, 0.04, "(b)", W, H, fontsize=8.8)
    y_pos = np.r_[0.0, 1.0, 2.0, np.arange(8) + 3.4]
    # Left: Dot-matrix labels + F/G/T indicator columns (completely replaces verbose footnote!)
    ax_m = add_ax_in(fig, 2.86, 0.28, 1.24, 1.66, W, H)
    ax_m.set(xlim=(0, 1), ylim=(11.1, -0.6)); ax_m.axis("off")
    ax_m.axhline(2.7, color="#888888", lw=0.55, ls="--")
    ftxt(3.74, 0.20, "F", sz=5.6, bold=True)
    ftxt(3.88, 0.20, "G", sz=5.6, bold=True)
    ftxt(4.02, 0.20, "T", sz=5.6, bold=True)
    row_names = ["Chord*", "Section MST", "TreeQSM", "Indep. (000)", "001", "010", "011",
                 "Azim. (100)", "101", "110", "PCC (111)"]
    bits_list = [None, None, None] + [f"{i:03b}" for i in range(8)]
    for i, (nm, bt) in enumerate(zip(row_names, bits_list)):
        ax_m.text(0.60, y_pos[i], nm, fontsize=5.4, fontweight="bold" if i == 10 else "normal",
                  color=BLACK, ha="right", va="center")
        if bt is not None:
            for k, ch in enumerate(bt):
                xk = 0.71 + k * 0.115
                ax_m.scatter([xk], [y_pos[i]], s=14,
                             facecolors=C_MAIN if ch == "1" else "#FFFFFF",
                             edgecolors=BLACK, lw=0.55, zorder=5)

    # Middle: Log MAE lollipop (closed pure-black box)
    ax_b1 = add_ax_in(fig, 4.16, 0.28, 1.56, 1.66, W, H)
    style_ax(ax_b1, grid_x=False)
    ax_b1.set_xscale("log"); ax_b1.set_xlim(0.0005, 0.75); ax_b1.set_ylim(11.1, -0.6)
    ax_b1.set_xticks([0.001, 0.01, 0.1]); ax_b1.set_xticklabels(["0.001", "0.01", "0.1"], fontsize=5.4)
    ax_b1.minorticks_off(); ax_b1.set_yticks([])
    ax_b1.axhline(2.7, color="#888888", lw=0.55, ls="--")
    ax_b1.set_xlabel(r"Full-length $\Delta S$ MAE (mm)", fontsize=5.8, labelpad=1.5)
    for i, (val, n_f, n_l) in enumerate(b_dat):
        col = C_BASE if i < 3 else (C_MAIN if n_l else C_TEAL)
        ax_b1.plot([0.0005, val], [y_pos[i], y_pos[i]], color=col, lw=0.95)
        ax_b1.plot(val, y_pos[i], marker="o" if i >= 3 else "s", ms=3.5, mfc=col, mec=BLACK, mew=0.4)
        ax_b1.text(val * 1.28, y_pos[i], f"{val:.5f}", va="center", ha="left", fontsize=5.0, color=BLACK)

    # Right: Valid reading rate stacked horizontal bar (closed pure-black box)
    ax_b2 = add_ax_in(fig, 5.82, 0.28, 1.60, 1.66, W, H)
    style_ax(ax_b2, grid_x=False)
    ax_b2.set_xlim(0, 122); ax_b2.set_xticks([0, 50, 100]); ax_b2.set_ylim(11.1, -0.6); ax_b2.set_yticks([])
    ax_b2.axhline(2.7, color="#888888", lw=0.55, ls="--")
    ax_b2.set_xlabel("Valid rate (%)", fontsize=5.8, labelpad=1.5)
    for i, (val, n_f, n_l) in enumerate(b_dat):
        pf, pl = 100 * n_f / 36.0, 100 * n_l / 36.0
        ax_b2.barh(y_pos[i], pf, height=0.58, color="#A8C5D6", edgecolor=BLACK, lw=0.4)
        if n_l:
            ax_b2.barh(y_pos[i], pl, left=pf, height=0.58, color=C_GREEN, edgecolor=BLACK, lw=0.4)
        ax_b2.text(pf + pl + 2.5, y_pos[i], f"{pf + pl:.1f}", va="center", ha="left",
                   fontsize=5.1, fontweight="bold" if n_l else "normal", color=BLACK)
    ax_b2.legend([Patch(fc="#A8C5D6", ec=BLACK, lw=0.4), Patch(fc=C_GREEN, ec=BLACK, lw=0.4)],
                 ["Full (27/36)", "Local (+16.7 pp)"],
                 loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False,
                 fontsize=5.2, handlelength=0.85, columnspacing=0.55)

    # =========================================================================
    # PANEL (c): Non-Uniform Growth Material Slip (108 Cases) + Growth Profile Mini-Plots
    # =========================================================================
    panel_label(fig, 0.04, 2.24, "(c)", W, H, fontsize=8.8)
    # 4 mini axial growth-rate profile schematics cleanly above the chart (pure visual!)
    prof_x = np.linspace(0, 1, 50)
    prof_y = [np.ones(50) * 0.65, prof_x, np.where(prof_x >= 0.5, 0.85, 0.05), np.where(prof_x >= 0.75, 0.90, 0.05)]
    for j in range(4):
        ax_pr = add_ax_in(fig, 0.54 + j * 0.49, 2.38, 0.40, 0.24, W, H)
        ax_pr.fill_between(prof_x, 0, prof_y[j], color="#D6EAF8", edgecolor=C_MAIN, lw=0.75)
        ax_pr.set(xlim=(0, 1), ylim=(0, 1.05)); ax_pr.set_xticks([]); ax_pr.set_yticks([])
        for sp in ax_pr.spines.values():
            sp.set(color=BLACK, lw=0.45)
        ax_pr.text(0.5, 1.12, f"G{[0,1,3,4][j]}", transform=ax_pr.transAxes, fontsize=5.1, color=BLACK, ha="center", va="bottom")

    ax_c = add_ax_in(fig, 0.44, 2.74, 2.08, 1.24, W, H)
    style_ax(ax_c, grid_y=False)
    ax_c.set(xlim=(-0.35, 3.35), ylim=(-0.12, 1.40), yticks=[0.0, 0.4, 0.8, 1.2])
    ax_c.set_ylabel("Material slip MAE (mm)", fontsize=5.9, labelpad=1.5)
    ax_c.set_xticks(range(4))
    ax_c.set_xticklabels(["G0\nUnif.", "G1\nLinear", "G3\n1/2 fix", "G4\n3/4 fix"], fontsize=5.3)
    ax_c.tick_params(axis="x", length=0, pad=2.0)
    h1, = ax_c.plot(range(4), c_dat[0], marker="s", c=C_MAIN, ls="--", lw=1.05, ms=4.2, mec=BLACK, mew=0.4)
    h2, = ax_c.plot(range(4), c_dat[1], marker="o", c=C_ORANGE, lw=1.2, ms=4.0, mec=BLACK, mew=0.4)
    for j, val in enumerate(c_dat[1]):
        ax_c.text(j, val + 0.08, f"{val:.3f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=BLACK)
    ax_c.legend([h1, h2], ["Full (n=27)", "Local (n=81)"], loc="upper left", frameon=False, fontsize=5.3)

    # =========================================================================
    # PANEL (d): Cross-Date Common Visible Interval Selection (E6 Controlled Cases)
    # =========================================================================
    panel_label(fig, 2.74, 2.24, "(d)", W, H, fontsize=8.8)
    fig.legend(
        [Line2D([], [], marker="o", c=C_MAIN, ls="none", ms=3.5),
         Line2D([], [], marker="x", c=C_BASE, ls="none", ms=3.5),
         Patch(fc="#CDEAE0", ec=C_GREEN, lw=0.55)],
        ["Supported", "Rejected", "Common I = [a, b]"],
        loc="center", bbox_to_anchor=(5.25 / W, 1.0 - 2.34 / H), ncol=3,
        frameon=False, fontsize=5.4, handlelength=1.1, columnspacing=0.8
    )
    for i, (u, g, (l_u, r_u)) in enumerate(d_dat):
        ax_d = add_ax_in(fig, 3.16 + i * 2.18, 2.70, 2.02, 1.24, W, H)
        style_ax(ax_d, grid_x=False, grid_y=False)
        ax_d.set_title(["Misaligned support", "Partial occlusion"][i], fontsize=5.8, fontweight="bold", color=BLACK, pad=4.0)
        ax_d.set(xlim=(-0.02, 1.02), ylim=(-0.55, 2.85))
        ax_d.set_yticks([2, 1, 0])
        if i == 0:
            ax_d.set_yticklabels(["Date 1", "Date 2", "Shared"], fontsize=5.4)
        else:
            ax_d.set_yticklabels([])
        ax_d.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax_d.set_xlabel("Relative axial coordinate u", fontsize=5.7, labelpad=3.0)
        ax_d.tick_params(axis="x", pad=2.5)
        ax_d.tick_params(axis="y", length=0, pad=2.5)
        ax_d.axvspan(l_u, r_u, color="#D8EFE6", zorder=0)
        for tt in (l_u, r_u):
            ax_d.axvline(tt, color=C_GREEN, ls="--", lw=0.65, zorder=1)
        for yv, good in zip([2, 1, 0], [g[0], g[1], g.all(0)]):
            ax_d.plot([0, 1], [yv, yv], lw=0.45, color="#DDDDDD", zorder=1)
            ax_d.scatter(u[~good], np.full(int((~good).sum()), yv), c=C_BASE, marker="x", lw=0.6, s=6, zorder=2)
            ax_d.scatter(u[good], np.full(int(good.sum()), yv), c=C_MAIN, s=6.5, lw=0, zorder=3)
            if yv == 0:
                ax_d.plot([l_u, r_u], [0, 0], c=C_GREEN, lw=2.2, solid_capstyle="round", zorder=4)
                ax_d.scatter([l_u, r_u], [0, 0], c=C_GREEN, s=14, ec=BLACK, lw=0.4, zorder=5)
        ax_d.text((l_u + r_u) / 2, 2.48, "I = [a, b]", ha="center", va="center", fontsize=5.4, fontweight="bold", color=BLACK)
        ax_d.text(l_u + 0.03, 0.36, "a", fontsize=5.5, style="italic", fontweight="bold", color=BLACK, ha="left")
        ax_d.text(r_u - 0.03, 0.36, "b", fontsize=5.5, style="italic", fontweight="bold", color=BLACK, ha="right")

    # =========================================================================
    # PANEL (e): BFS Reference-Endpoint 4 Shared Windows + Real Acute Bend Zoom-in
    # =========================================================================
    panel_label(fig, 0.04, 4.34, "(e)", W, H, fontsize=8.8)
    ax_e = add_ax_in(fig, 0.44, 4.62, 1.98, 1.50, W, H)
    style_ax(ax_e, grid_y=False)
    ax_e.set(ylim=(-2.5, 6.4), xlim=(-0.55, 3.55), yticks=[-2, 0, 2, 4, 6])
    ax_e.set_yticklabels(["−2", "0", "2", "4", "6"], fontsize=5.5)
    ax_e.axhline(0, color=BLACK, lw=0.65)
    ax_e.set_ylabel(r"Signed $\Delta S$ error (mm)", fontsize=5.9, labelpad=1.5)
    ax_e.set_xticks(range(4)); ax_e.set_xticklabels(["6/12-17", "6/17-20", "6/20-24", "6/24-26"], fontsize=5.2)
    ax_e.tick_params(axis="x", length=0, pad=2.0)
    for i, col in enumerate([C_MAIN, C_PURPLE]):
        xx = np.arange(4) + (i - 0.5) * 0.37
        ax_e.bar(xx, e_dat[i], width=0.33, color=col, edgecolor=BLACK, lw=0.45, zorder=3)
        for j, val in enumerate(e_dat[i]):
            dy = 0.22 if val > 0 else -0.22
            ax_e.text(xx[j], val + dy, f"{val:+.2f}".replace("-", "−"), ha="center", va="bottom" if val > 0 else "top",
                      fontsize=4.9, color=BLACK)
    ax_e.legend([Patch(fc=C_MAIN, ec=BLACK, lw=0.45), Patch(fc=C_PURPLE, ec=BLACK, lw=0.45)],
                ["PCC (1.697)", "TreeQSM (2.637)"], loc="lower center", bbox_to_anchor=(0.50, 1.01),
                ncol=2, frameon=False, fontsize=5.1, handlelength=0.85, columnspacing=0.45)
    ax_e.text(0.96, 0.94, "-35.7% MAE", transform=ax_e.transAxes, fontsize=5.2, fontweight="bold", color=BLACK, ha="right", va="top")

    # Real 06-12 stem cloud + 06-12 & 06-17 zoom-in maximum turn angles
    for j, day in enumerate(["12", "17"]):
        xyz, rgb, path, k_idx, angle = load_public_path(day)
        if j == 0:
            ax_st = add_ax_in(fig, 2.50, 4.58, 0.72, 1.54, W, H)
            draw_cloud(ax_st, xyz, rgb, (-6.8, 8.9, -23.5, 6.3), 0.55, 0.08, 5)
            trace(ax_st, path[:, :2], C_MAIN, 0.95)
            ax_st.add_patch(Rectangle((-2.1, -3.0), 4.2, 6.0, ec=C_RED, fc="none", lw=0.8, ls="--", zorder=6))
            ax_st.plot([-5.8, -2.8], [-22.2, -22.2], color=BLACK, lw=1.0)
            ax_st.text(-4.3, -20.8, "3 mm", fontsize=4.9, color=BLACK, ha="center", va="bottom")
            ftxt(2.86, 6.24, "06-12 stem", sz=5.4, bold=True)
        xz = 3.30 + j * 0.86
        ax_z = add_ax_in(fig, xz, 4.66, 0.80, 0.80 * 6 / 4.2, W, H)
        draw_cloud(ax_z, xyz, rgb, (-2.1, 2.1, -3.0, 3.0), 1.7, 0.48, 5)
        ax_z.add_patch(Rectangle((0, 0), 1, 1, transform=ax_z.transAxes, fill=False, ec=C_RED, lw=0.75, ls="--", clip_on=False, zorder=10))
        # Keep path strictly inside zoom bounds so PDF vector paths never extend past the zoom frame
        pm = (path[:, 0] >= -2.3) & (path[:, 0] <= 2.3) & (path[:, 1] >= -3.3) & (path[:, 1] <= 3.3)
        trace(ax_z, path[pm, :2], C_MAIN, 1.1)
        vec1 = unit(path[k_idx, :2] - path[k_idx - 1, :2])
        vec2 = unit(path[k_idx + 1, :2] - path[k_idx, :2])
        ax_z.plot([0, vec1[0] * 1.45], [0, vec1[1] * 1.45], c=C_RED, lw=0.85, ls="--", zorder=6)
        ax_z.plot([0, vec2[0] * 1.45], [0, vec2[1] * 1.45], c=C_RED, lw=0.85, zorder=6)
        a0, a1 = np.arctan2(vec1[1], vec1[0]), np.arctan2(vec2[1], vec2[0])
        th_a = np.linspace(a0, a1, 80)
        ax_z.plot(0.92 * np.cos(th_a), 0.92 * np.sin(th_a), c=C_RED, lw=1.1, zorder=6)
        ax_z.plot(0, 0, "o", mec=BLACK, mew=0.4, ms=3.5, mfc=C_RED, zorder=7)
        if j == 0:
            fig.add_artist(ConnectionPatch((2.1, 3.0), (0.0, 1.0), "data", "axes fraction",
                                           axesA=ax_st, axesB=ax_z, color=C_RED, lw=0.65, ls="--", zorder=15))
            fig.add_artist(ConnectionPatch((2.1, -3.0), (0.0, 0.0), "data", "axes fraction",
                                           axesA=ax_st, axesB=ax_z, color=C_RED, lw=0.65, ls="--", zorder=15))
        if j == 1:
            ax_z.plot([0.7, 1.7], [-2.65, -2.65], color=BLACK, lw=0.95)
            ax_z.text(1.2, -2.35, "1 mm", fontsize=4.9, color=BLACK, ha="center", va="bottom")
        ftxt(xz + 0.40, 6.02, f"06-{day}: {angle:.1f}°", sz=5.4, bold=True)

    # =========================================================================
    # PANEL (f): BFS Local Gating Demonstration (N16-N17, 06-26 -> 07-16)
    # =========================================================================
    panel_label(fig, 5.06, 4.34, "(f)", W, H, fontsize=8.8)
    cases_f, (u_f, valid_f, int_f), vals_f = f_dat
    ftxt(6.24, 4.42, "BFS N16–N17 (local)", sz=5.8, bold=True)
    for i, (xyz, axis_f, line_f, t_f) in enumerate(cases_f):
        xf = 5.14 + i * 1.14
        ax_f = add_ax_in(fig, xf, 4.54, 1.06, 1.08, W, H)
        orig = axis_f[[0, -1]].mean(0)
        proj = lambda x: (x - orig)[:, [1, 2, 0]]
        dots = proj(xyz)
        rgb_f = np.tile([0.55, 0.62, 0.68], (len(xyz), 1))
        rgb_f[(t_f >= 0.5) & (t_f <= 0.9)] = [0.22, 0.62, 0.50]
        draw_cloud(ax_f, dots, rgb_f, (-2.65, 2.65, -3.55, 3.55), 1.8, 0.30)
        trace(ax_f, proj(axis_f)[:, :2], C_BASE, 0.85, "--")
        pair_l = proj(line_f)[:, :2]
        trace(ax_f, pair_l, C_GREEN, 1.55)
        ax_f.scatter(*pair_l[[0, -1]].T, facecolor=C_GREEN, edgecolor=BLACK, s=12, lw=0.45, zorder=6)
        ax_f.add_patch(Rectangle((0, 0), 1, 1, transform=ax_f.transAxes, fill=False, ec="#CCCCCC", lw=0.45))
        if i == 0:
            ax_f.plot([-2.4, -1.4], [-3.2, -3.2], color=BLACK, lw=0.95)
            ax_f.text(-1.9, -2.9, "1 mm", fontsize=4.8, color=BLACK, ha="center", va="bottom")
        ax_f.text(0.50, 0.97, ["06-26", "07-16"][i], transform=ax_f.transAxes, fontsize=5.4, fontweight="bold", color=BLACK, ha="center", va="top")

    # Compact support strip + clean pure-black metrics below the two clouds
    ax_fs = add_ax_in(fig, 5.50, 5.70, 0.96, 0.54, W, H)
    style_ax(ax_fs, grid_x=False, grid_y=False)
    ax_fs.set(xlim=(-0.03, 1.03), ylim=(-0.45, 2.45), yticks=[2, 1, 0])
    ax_fs.set_yticklabels(["6/26", "7/16", "Shared"], fontsize=4.9)
    ax_fs.set_xticks([0.0, 0.5, 0.9]); ax_fs.set_xticklabels(["0", "0.5", "0.9"], fontsize=5.0)
    ax_fs.tick_params(axis="y", length=0, pad=1.8)
    ax_fs.axvspan(*int_f, fc="#D8EFE6", zorder=0)
    for yv, gf in zip([2, 1, 0], [*valid_f, valid_f.all(0)]):
        ax_fs.scatter(u_f[gf], np.full(int(gf.sum()), yv), c=C_MAIN if yv else C_GREEN, lw=0, s=6.5, zorder=3)
        ax_fs.scatter(u_f[~gf], np.full(int((~gf).sum()), yv), c=C_BASE, marker="x", lw=0.55, s=6, zorder=2)

    ftxt(6.54, 5.76, "I = [0.50, 0.90]", sz=5.3, ha="left", bold=True)
    for k_i, (sym_k, val_k) in enumerate(zip("DQS", vals_f)):
        ftxt(6.54, 5.91 + k_i * 0.135, f"Δ{sym_k} = {val_k:+.3f} mm", sz=5.2, ha="left", bold=(k_i == 2))

    paths = save_v2(fig, BASE, "Fig5_bending_elongation_decoupling_v2", dpi=400)
    for k, p in paths.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
