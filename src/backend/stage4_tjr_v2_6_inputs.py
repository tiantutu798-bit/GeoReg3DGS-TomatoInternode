"""Freeze axial support, per-arm ROI indices, and byte-for-byte unchanged dates."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from stage4_tjr_protocol import write_json
from stage4_tjr_roi import select_roi
from stage4_tjr_v1_2a_inputs import allowed
from stage4_tjr_v2_2_losses import xday_loss
from stage4_tjr_v2_4_controls import part_state
from stage4_tjr_v2_6_protocol import (
    BASELINE, FROZEN_DAYS, INPUTS, PARENT_INPUTS, PARTNERS, PRIORS, ROOT, SIGNATURE,
    SPEC, acceptance, configure, digest, isolation, load, stage,
)

ZERO = stage(24) / "full_zero_step_gradients.json"
COVERAGE = stage(24) / "supervision_plans.json"


def baseline_inputs(day, frame, scan):
    fit = ROOT / f"results/13/20261203_bfs_phase2_full11_v7/BFS_2025-{day}/fit2600"
    candidates = ROOT / frame["B2_candidates"]
    surface = ROOT / frame["B2"]
    paths = dict(checkpoint=fit / "checkpoint.pt", surface=surface,
                 candidate_dir=candidates, holdout=fit / "holdout_metrics.csv",
                 render_dir=fit / "modeling_renders")
    files = [paths["checkpoint"], paths["surface"], paths["holdout"],
             *sorted(candidates.glob("*.csv")), *sorted(paths["render_dir"].glob("*.npz"))]
    if not paths["render_dir"].is_dir() or not set(["nodes.csv", "edges.csv", "sections.csv"]) <= {
            p.name for p in files if p.parent == candidates}:
        raise ValueError(f"冻结基线产物不全：{day}")
    if paths["checkpoint"].resolve() != Path(scan["checkpoint"]).resolve():
        raise ValueError(f"训练与冻结基线的热启动检查点不同：{day}")
    return paths, files


def select_windows(raw, minimum):
    result = {}
    for row in raw["windows"]:
        pair = row["date_from"], row["date_to"]
        axial = row["axial"]
        passed = (row["use_axial"] and row["fit"]["converged"]
                  and row["matches_above_margin"] >= minimum
                  and max(axial["forward_abs_mm"], axial["reverse_abs_mm"]) < axial["no_mapping_abs_mm"])
        result[pair] = dict(window=list(pair), used=passed, fit=row["fit"], axial=axial,
                            matches_above_margin=row["matches_above_margin"], use_azimuth=False)
    return result


def roi(scan, nodes, means, center, radius):
    positions = [scan["rows"][n]["xyz_mm"] for n in sorted(nodes)]
    indices = select_roi(means, np.asarray(positions).reshape(-1, 3) - center, radius)
    if positions and len(indices) < 12:
        raise ValueError("ROI 内高斯少于分支固定支撑的 12 个点")
    return positions, indices.tolist()


def main():
    torch.set_num_threads(1)
    configure()
    # Resolve public prediction manifests before installing the exact open whitelist.
    source, baseline = load(PARENT_INPUTS), load(BASELINE)
    permits = [PARENT_INPUTS, BASELINE, PARTNERS, PRIORS, SPEC, SIGNATURE]
    prepared = {}
    for day, scan in source["scans"].items():
        frame = baseline["scan_inputs"][day]
        paths, files = baseline_inputs(day, frame, scan)
        prepared[day] = (frame, paths, files)
        permits.extend(files)
    finish = isolation.audit(permits, stage(24) / "opened_full_inputs.json")
    try:
        cfg = acceptance()
        priors = load(PRIORS)
        if not priors["geometry_passed"]:
            raise ValueError("上游轴向窗几何未通过")
        windows = select_windows(priors, cfg["identity"]["minimum_window_matches_above_margin"])
        active = {w for w, row in windows.items() if row["used"]}
        grouped = defaultdict(list)
        for row in load(PARTNERS)["partners"]:
            if tuple(row["window"]) in active and row["true"]["z"] is not None:
                grouped[row["date"], row["node"]].append(row)
        covered = {tuple(r["window"]) for rows in grouped.values() for r in rows}
        if not active or covered != active:
            raise ValueError("合格窗口缺少冻结轴向伙伴")

        frozen, active_dates = {}, []
        for day, scan in source["scans"].items():
            frame, paths, files = prepared[day]
            checksums = {str(p.relative_to(ROOT)): digest(p) for p in files}
            if checksums[str(paths["checkpoint"].relative_to(ROOT))] != scan["checkpoint_sha256"]:
                raise ValueError(f"热启动检查点哈希变化：{day}")
            for p in (paths["surface"], *(paths["candidate_dir"] / f"{k}.csv" for k in ("nodes", "edges", "sections"))):
                name = str(p.relative_to(ROOT))
                if checksums[name] != frame["sha256"][name]:
                    raise ValueError(f"冻结几何哈希变化：{name}")
            info = {k: str(p.relative_to(ROOT)) for k, p in paths.items()}
            frozen[day] = dict(paths=info, files=checksums)

            checkpoint = torch.load(scan["checkpoint"], map_location="cpu", weights_only=True)
            means, center = checkpoint["params"]["means"].numpy(), np.asarray(checkpoint["center_mm"])
            single_day = [n for n, r in scan["rows"].items() if allowed(r)]
            target = [n for d, n in grouped if d == day]
            scan["t2_roi_centers"], scan["t2_roi_indices"] = roi(scan, single_day, means, center, cfg["roi_radius_mm"])
            scan["roi_centers"], scan["roi_indices"] = roi(scan, target, means, center, cfg["roi_radius_mm"])
            scan["roi_nodes"] = sorted(target)
            if target:
                active_dates.append(day)

        links = [r for entries in grouped.values() for r in entries]
        state, heights = part_state(source, links, active_dates)
        gradient_rows, plan_rows = [], []
        for day, plan in source["plans"].items():
            t3, t4 = [], []
            for node in source["scans"][day]["roi_nodes"]:
                links = sorted(grouped[day, node], key=lambda r: r["window"])
                true, wrong = [], []
                for row in links:
                    z = row["true"]["z"]
                    reflected = 2. * heights[day, node] - z
                    scale = 1. / len(links)
                    term = dict(window="→".join(row["window"]), scale=scale, enabled=True)
                    true.append(term | {"prior": {"z": z, "az": None}})
                    wrong.append(term | {"prior": {"z": reflected, "az": None}})
                    means, branches, sign, center = state[day]
                    gradients = [torch.autograd.grad(
                        xday_loss(means, branches[node], means[0], {"z": value, "az": None},
                                  sign, center, cfg["identity"]), means)[0] for value in (z, reflected)]
                    norms = [g.norm().item() for g in gradients]
                    opposite = (gradients[0] + gradients[1]).abs().max().item()
                    passed = bool(all(np.isfinite(norms)) and opposite < 1e-10)
                    gradient_rows.append(dict(date=day, node=node, window=row["window"], norms=norms,
                                              opposite_max_abs=opposite, passed=passed))
                    plan_rows.append(dict(date=day, node=node, window=row["window"], partner=row["partner"],
                                          z_true=z, z_wrong=reflected, h0=heights[day, node], scale=scale))
                fixed = dict(node=node, priority=True, weight=max(r["weight"] for r in links))
                t3.append(fixed | {"prior": {"terms": true}})
                t4.append(fixed | {"prior": {"terms": wrong}})
            source["plans"][day] = dict(T2=plan["T2"], T3=t3, T4=t4)

        passed = bool(gradient_rows) and all(r["passed"] for r in gradient_rows) and any(
            max(r["norms"]) > 0 for r in gradient_rows)
        write_json(ZERO, dict(passed=passed, items=gradient_rows))
        if not passed:
            raise ValueError("轴向镜像零步梯度核验失败")
        write_json(FROZEN_DAYS, dict(days=frozen, active_dates=active_dates))
        write_json(COVERAGE, dict(pairs=plan_rows, windows=list(windows.values()), active_dates=active_dates))
        source["files"] = sorted(set(source["files"] + [str(SPEC), str(SIGNATURE), str(FROZEN_DAYS), str(INPUTS)]))
        source["v2_6"] = cfg["batch"]
        write_json(INPUTS, source)
        print(f"激活窗口 {sorted(active)}，激活日期 {active_dates}，镜像梯度核验 {len(gradient_rows)} 项", flush=True)
    finally:
        finish()


if __name__ == "__main__":
    main()
