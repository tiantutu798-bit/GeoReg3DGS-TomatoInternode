"""COMPAG V2 Figure 9: Module-combination landscape & fine-grained Apple M5 computational cost anatomy.

Pure English, 100% pure black text, zero text background boxes, COMPLETELY REDESIGNED 4-panel layout (a)-(d).
Major V2 overhaul (fixing V1's low-density 2-panel Excel-table look):
- Panel (a): Ultra-clean white-background three-line symbolic matrix (solid dots vs red crosses; zero red/green fills)
- Panel (b): Stage-level cumulative wall-clock time & peak memory with 100% pure-black dual axes
- Panel (c): NEW! Real per-command runtime distributions (log-scale boxplot + jitter) across 7 core modules
             directly from runs_v2.csv (4,436 logged runs)
- Panel (d): NEW! Cumulative runtime share breakdown revealing 3DGS training + TJR = 67.5% of total compute
Run with:
  <LOCAL_CONDA_ENVS>/science-plot/bin/python generate_fig9_v2.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import fig_common_v2 as fc
from fig_common_v2 import (
    ROOT, EXP, BLACK, C_MAIN, C_BASE, C_LIGHT, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_TEAL,
    add_ax_in, panel_label, style_ax, save_v2
)

MODULES = EXP / "results/40/20261209_stage6_lopo_v3_closeout"
LEDGER = EXP / "results/44/20261210_stage7_external_eval_stats_v2/e9_stage_summary_v2.csv"
RUNS_CSV = EXP / "results/44/20261210_stage7_external_eval_stats_v2/runs_v2.csv"
PLANTS = ["BFS", "CH", "BBH"]
TOLS = ["2.5", "3.5"]
IDS = [f"M{i}" for i in range(8)]


def read_rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_data():
    rows = read_rows(MODULES / "unblinded/module_combinations.csv")
    by = {(r["id"], r["plant"], r["tau_mm"]): r for r in rows}
    methods, state = [], np.zeros((8, 6), bool)
    for i, m in enumerate(IDS):
        conf = set()
        for j, p in enumerate(PLANTS):
            for k, t in enumerate(TOLS):
                r = by[m, p, t]
                conf.add((r["method"], r["geometry"], {"chord_delta_D": "Chord", "PCC_delta_S": "PCC"}[r["measurement"]]))
                state[i, j * 2 + k] = (r["actual_executed"] == "True")
        methods.append((m, *conf.pop()))

    logs = {int(r["stage"]): r for r in read_rows(LEDGER)}
    times, peaks = [], []
    for stages in [(6,), (4,), (5,), (7,), (1, 2, 3)]:
        times.append(sum(float(logs[j]["total_observed_command_seconds"]) for j in stages) / 3600.0)
        mem = [logs[j]["peak_memory_footprint_bytes"] for j in stages]
        peaks.append(None if all(v == "not_logged" for v in mem) else max(map(float, mem)) / 2**30)

    # Real per-command runtime distributions from runs_v2.csv
    by_mod = defaultdict(list)
    total_s_all = 0.0
    for r in read_rows(RUNS_CSV):
        es = r.get("elapsed_s", "")
        if es and es != "not_logged":
            try:
                sec = float(es)
                if sec > 0:
                    by_mod[r["module"]].append(sec)
                    total_s_all += sec
            except ValueError:
                pass
    return methods, state, times, peaks, by_mod, total_s_all


def main():
    fc.apply_compag_style()
    methods, state, times, peaks, by_mod, total_s_all = load_data()

    W, H = 7.48, 5.15
    fig = plt.figure(figsize=(W, H), dpi=400, facecolor="#FFFFFF")

    def ftxt(x, y, s, sz=5.8, ha="center", va="center", bold=False):
        fig.text(x / W, 1.0 - y / H, s, fontsize=sz, color=BLACK, ha=ha, va=va,
                 fontweight="bold" if bold else "normal", zorder=20)

    def fline(x1, y1, x2, y2, lw=0.65, c=BLACK, ls="-"):
        fig.add_artist(Line2D([x1 / W, x2 / W], [1.0 - y1 / H, 1.0 - y2 / H],
                              color=c, lw=lw, ls=ls, solid_capstyle="butt"))

    # =========================================================================
    # PANEL (a): Ultra-Clean White-Background Three-Line Symbolic Matrix (Zero Color Fills!)
    # =========================================================================
    panel_label(fig, 0.04, 0.04, "(a)", W, H, fontsize=8.8)
    L, A, R_x = 0.14, 1.88, 3.68
    w_col = (R_x - A) / 6.0
    y_top, y_hdr, y_bot = 0.24, 0.68, 2.22
    h_row = (y_bot - y_hdr) / 8.0
    col_x = [0.28, 0.78, 1.24, 1.62]
    for cx, hdr in zip(col_x, ["ID", "Assoc.", "TJR", "Len."]):
        ftxt(cx, 0.44, hdr, sz=5.6, bold=True)
    ftxt(1.62, 0.59, r"$\tau$ (mm):", sz=4.9, bold=False)
    for j, pl in enumerate(PLANTS):
        xp = A + 2 * j * w_col
        ftxt(xp + w_col, 0.36, pl, sz=5.9, bold=True)
        fline(xp + 0.03, 0.46, xp + 2 * w_col - 0.03, 0.46, lw=0.45)
        for k, tl in enumerate(TOLS):
            ftxt(xp + (k + 0.5) * w_col, 0.57, tl, sz=5.1)
    for i, row in enumerate(methods):
        yc = y_hdr + (i + 0.5) * h_row
        for j, (cx, val) in enumerate(zip(col_x, row)):
            s_disp = "ITA" if val == "ITA-Full" else val
            ftxt(cx, yc, s_disp, sz=5.4, bold=(j == 0))
        for j, ok in enumerate(state[i]):
            xm = A + (j + 0.5) * w_col
            if ok:
                fig.add_artist(Line2D([xm / W], [1.0 - yc / H], marker="o", ms=4.2,
                                      mfc=C_MAIN, mec=BLACK, mew=0.4, transform=fig.transFigure, zorder=6))
            else:
                fig.add_artist(Line2D([xm / W], [1.0 - yc / H], marker="x", ms=4.5,
                                      color=C_RED, mew=1.05, transform=fig.transFigure, zorder=6))
    # Subtle horizontal row guides & crisp three-line table borders
    for i in range(1, 8):
        fline(L, y_hdr + i * h_row, R_x, y_hdr + i * h_row, lw=0.3, c="#DCDCDC")
    for j in (0, 2, 4):
        fline(A + j * w_col, y_hdr, A + j * w_col, y_bot, lw=0.45, c="#AAAAAA", ls=":")
    fline(L, y_top, R_x, y_top, lw=0.85)
    fline(L, y_hdr, R_x, y_hdr, lw=0.60)
    fline(L, y_bot, R_x, y_bot, lw=0.85)

    # Compact pure-black legend under matrix
    fig.legend(
        [Line2D([], [], marker="o", ms=4.2, mfc=C_MAIN, mec=BLACK, mew=0.4, ls="none"),
         Line2D([], [], marker="x", ms=4.5, color=C_RED, mew=1.05, ls="none")],
        ["Executed (32)", "Gated (16)"], loc="center", bbox_to_anchor=(1.92 / W, 1.0 - 2.38 / H),
        ncol=2, frameon=False, fontsize=5.5, handletextpad=0.35, columnspacing=0.9
    )

    # =========================================================================
    # PANEL (b): Cumulative Wall-Clock Time & Peak Memory (100% Pure-Black Dual Axes!)
    # =========================================================================
    panel_label(fig, 3.86, 0.04, "(b)", W, H, fontsize=8.8)
    ax_b = add_ax_in(fig, 4.24, 0.30, 2.74, 1.76, W, H)
    style_ax(ax_b, grid_y=False)
    ax_b.set(xlim=(-0.55, 4.55), ylim=(0, 32), yticks=[0, 10, 20, 30])
    ax_b.set_ylabel("Wall-clock time (h)", fontsize=5.9, labelpad=1.5)
    ax_b.set_xticks(range(5))
    ax_b.set_xticklabels(["E1/2/4\nE7/8", "E3\nTJR", "E6\nAnalyt.", "E5\nExt.", "Prep."], fontsize=5.3)
    ax_b.tick_params(axis="x", length=0, pad=2.5)

    ax_b2 = ax_b.twinx()
    ax_b2.set(ylim=(0, 9.5), yticks=[0, 3, 6, 9])
    ax_b2.set_ylabel("Peak memory (GiB)", fontsize=5.9, color=BLACK, labelpad=1.5)
    ax_b2.tick_params(axis="y", colors=BLACK, direction="in", length=2.6, width=0.65, labelsize=5.5, pad=2.0)
    for sp in ax_b2.spines.values():
        sp.set(color=BLACK, lw=0.72)

    for i, (v_h, mem_g) in enumerate(zip(times, peaks)):
        xb = i - (0.15 if mem_g is not None else 0.0)
        ax_b.bar(xb, v_h, width=0.42, facecolor="#A8C6D8", edgecolor=BLACK, lw=0.5, zorder=3)
        ax_b.text(xb, v_h + 0.7, ("~" if i == 4 else "") + f"{v_h:.1f}",
                  ha="center", va="bottom", fontsize=5.3, color=BLACK)
        if mem_g is not None:
            xm = i + 0.28
            ax_b2.plot(xm, mem_g, "D", ms=4.2, mfc=C_RED, mec=BLACK, mew=0.45, zorder=5)
            ax_b2.text(xm, mem_g + 0.35, f"{mem_g:.2f}", ha="center", va="bottom", fontsize=5.2, color=BLACK)
    ax_b.legend(
        [Patch(fc="#A8C6D8", ec=BLACK, lw=0.5), Line2D([], [], marker="D", mfc=C_RED, mec=BLACK, mew=0.45, ms=4.0, ls="none")],
        ["Wall-clock (h)", "Peak mem. (GiB)"], loc="upper right", frameon=False, fontsize=5.3, handlelength=1.0
    )

    # =========================================================================
    # PANEL (c): NEW! Per-Command Runtime Distributions from runs_v2.csv (Log Scale)
    # =========================================================================
    panel_label(fig, 0.04, 2.66, "(c)", W, H, fontsize=8.8)
    mod_specs = [
        ("training", "3DGS train", C_MAIN),
        ("TJR", "TJR local", C_ORANGE),
        ("PCC E6 rendered training", "PCC E6", C_PURPLE),
        ("sfm", "SfM poses", C_TEAL),
        ("mvs", "MVS depth", C_GREEN),
        ("external_geometry", "Ext. geom.", C_BASE),
        ("calibration", "Scale calib.", "#A5B5C2"),
    ]
    ax_c = add_ax_in(fig, 0.90, 2.86, 3.22, 1.92, W, H)
    style_ax(ax_c, grid_x=False, grid_y=False)
    ax_c.set_xscale("log")
    ax_c.set(xlim=(0.08, 12000), ylim=(-0.6, len(mod_specs) - 0.4))
    ax_c.set_xticks([0.1, 1, 10, 100, 1000])
    ax_c.set_xticklabels(["0.1", "1", "10", "100", "1000"], fontsize=5.3)
    ax_c.set_xlabel("Per-command runtime (s, log scale)", fontsize=5.9, labelpad=1.8)
    rng = np.random.default_rng(909)
    y_lbls = []
    for idx_m, (m_key, m_lbl, m_col) in enumerate(mod_specs):
        y = len(mod_specs) - 1 - idx_m
        arr_s = np.array(by_mod[m_key], float)
        y_lbls.append((y, f"{m_lbl}\n(n={len(arr_s)})"))
        ax_c.scatter(arr_s, y - 0.17 + rng.uniform(-0.09, 0.09, len(arr_s)),
                     c=m_col, alpha=0.45, s=4.0, lw=0, rasterized=True, zorder=2)
        ax_c.boxplot(arr_s, positions=[y + 0.10], widths=0.28, orientation="horizontal",
                     patch_artist=True, showfliers=False, manage_ticks=False,
                     boxprops=dict(facecolor=tuple(0.40 * np.array(to_rgb(m_col)) + 0.60), edgecolor=BLACK, lw=0.55),
                     medianprops=dict(color=BLACK, lw=1.1), whiskerprops=dict(color=BLACK, lw=0.55),
                     capprops=dict(color=BLACK, lw=0.55))
        q1, med_s, q3 = np.percentile(arr_s, [25, 50, 75])
        whis_hi = float(arr_s[arr_s <= q3 + 1.5 * (q3 - q1)].max())
        ax_c.text(whis_hi * 1.38, y + 0.10, f"{med_s:.0f} s",
                  va="center", ha="left", fontsize=5.1, color=BLACK)
    y_lbls.sort()
    ax_c.set_yticks([k for k, _ in y_lbls])
    ax_c.set_yticklabels([v for _, v in y_lbls], fontsize=5.1)
    ax_c.tick_params(axis="y", length=0, pad=2.0)

    # =========================================================================
    # PANEL (d): Cumulative Compute Share Breakdown Across ALL Operations (Strictly sums to 100.0%!)
    # =========================================================================
    panel_label(fig, 4.30, 2.66, "(d)", W, H, fontsize=8.8)
    ax_d = add_ax_in(fig, 5.14, 2.86, 2.26, 1.92, W, H)
    style_ax(ax_d, grid_x=False, grid_y=False)
    h_train = sum(by_mod["training"]) / 3600.0
    h_tjr = sum(by_mod["TJR"]) / 3600.0
    h_mvssfm = (sum(by_mod["mvs"]) + sum(by_mod["sfm"]) + sum(by_mod["OpenMVS subcommand"]) + sum(by_mod["COLMAP subcommand"])) / 3600.0
    h_pcc = sum(by_mod["PCC E6 rendered training"]) / 3600.0
    h_ext = (sum(by_mod["external_geometry"]) + sum(by_mod["calibration"]) + sum(by_mod["ITA pair baselines"])
             + sum(by_mod["e5cd"]) + sum(by_mod["e5a"]) + sum(by_mod["e5b"]) + sum(by_mod["E5cd_blind_reference_render"])
             + sum(by_mod["association"]) + sum(by_mod["ITA multiday association"]) + sum(by_mod["frozen_E2_replay"])) / 3600.0
    tot_h = total_s_all / 3600.0
    # Remaining audit/orchestration/other logs make the 6 categories strictly exhaustive (100.0%)
    h_other = tot_h - (h_train + h_tjr + h_mvssfm + h_pcc + h_ext)
    share_items = sorted([
        ("3DGS train", h_train, C_MAIN),
        ("TJR local", h_tjr, C_ORANGE),
        ("Audits & misc.", h_other, "#C4CFD8"),
        ("MVS + SfM", h_mvssfm, C_TEAL),
        ("Ext., ITA & cal.", h_ext, C_GREEN),
        ("PCC E6", h_pcc, C_PURPLE),
    ], key=lambda x: -x[1])
    yy_d = np.arange(len(share_items))[::-1]
    for y_i, (lbl_s, hrs, col_s) in zip(yy_d, share_items):
        pct = 100.0 * hrs / tot_h
        ax_d.barh(y_i, hrs, height=0.58, color=col_s, edgecolor=BLACK, lw=0.45, zorder=3)
        ax_d.text(hrs + 0.35, y_i, f"{hrs:.1f} h ({pct:.1f}%)", va="center", ha="left", fontsize=5.1, color=BLACK)
    ax_d.set_yticks(yy_d)
    ax_d.set_yticklabels([x[0] for x in share_items], fontsize=5.3)
    ax_d.tick_params(axis="y", length=0, pad=2.5)
    ax_d.set_xlim(0, 24.5); ax_d.set_xticks([0, 5, 10, 15, 20])
    ax_d.set_xlabel(f"Cumulative time (h; total {tot_h:.1f} h)", fontsize=5.8, labelpad=1.8)

    paths = save_v2(fig, BASE, "Fig9_module_landscape_cost_v2", dpi=400)
    for k, p in paths.items():
        print(f"Saved {k}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
