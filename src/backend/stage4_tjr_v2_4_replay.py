"""Independently render, extract and compare the two trained replays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stage4_tjr_protocol import write_json
from stage4_tjr_v2_4 import (
    PARENT_INPUTS, SAM, SIGNATURE, SPEC, acceptance, action, configure_isolation,
    digest, invoke, isolation, load, old_stage, project_path, replay_folder, stage,
)

HERE = Path(__file__).resolve()
OUTPUT = stage(25) / "long_replay_summary.json"


def candidates(left, right):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    from ita_common import csv_read

    nodes = [csv_read(p / "b2_attachment" / "nodes.csv") for p in (left, right)]
    positions = [np.asarray([[float(r[f"{a}_mm"]) for a in "xyz"] for r in rows]).reshape(-1, 3) for rows in nodes]
    matched = cdist(*positions)
    ii, jj = linear_sum_assignment(matched)
    mapping = {nodes[0][i]["node"]: nodes[1][j]["node"] for i, j in zip(ii, jj)}
    edge_sets = [{(r["lower"], r["upper"]) for r in csv_read(p / "b2_attachment" / "edges.csv")}
                 for p in (left, right)]
    same_edges = {(mapping.get(a), mapping.get(b)) for a, b in edge_sets[0]} == edge_sets[1]
    return dict(counts=list(map(len, nodes)), matched=len(ii), max_mm=float(matched[ii, jj].max()) if len(ii) else None,
                same_labels=all(a == b for a, b in mapping.items()), adjacency_identical=same_edges)


def rendering(left, right):
    import numpy as np

    alpha_difference = 0.
    depth = []
    for p in left:
        with np.load(p) as a, np.load(right / p.name) as b:
            alpha_difference = max(alpha_difference, float(np.abs(a["alpha"] - b["alpha"]).max()))
            mask = (a["alpha"] >= .50) & (b["alpha"] >= .50)
            error = np.abs(a["z_mm"][mask] - b["z_mm"][mask])
            if len(error):
                depth.append(error)
    return dict(views=len(left), alpha_max=alpha_difference,
                depth_p99_mm=float(np.quantile(np.concatenate(depth), .99)) if depth else None,
                common_depth_pixels=sum(len(a) for a in depth))


def files_for(path):
    return [path / name for name in ("checkpoint.pt", "summary.json", "window_activity.json", "extracted.json",
                                    "b2_attachment/nodes.csv", "b2_attachment/edges.csv", "holdout_metrics.csv")]


def compare_replays():
    import numpy as np
    import torch
    from stage4_tjr_surface import coordinates, distances
    from stage4_tjr_roi import sha_bytes

    configure_isolation()
    day_keys = acceptance()["repair"]["replay_dates"]
    plans = {}
    permitted = [SPEC, SIGNATURE]
    for day in day_keys:
        folders = [replay_folder(day, run) for run in ("a", "b")]
        frozen = old_stage(26) / "pilot" / "T3" / f"BFS_2025-{day}"
        geom = [project_path(load(p / "extracted.json")["surface"]) for p in folders]
        renders = [sorted((p / "modeling_renders").glob("*.npz")) for p in folders]
        if not renders[0] or [p.name for p in renders[0]] != [p.name for p in renders[1]]:
            raise ValueError(f"重渲染相机列表不同：{day}")
        permitted.extend([*files_for(folders[0]), *files_for(folders[1]), *geom, *renders[0], *renders[1],
                          frozen / "checkpoint.pt", frozen / "summary.json"])
        plans[day] = folders, frozen, geom, renders[0]
    finish = isolation.audit(permitted, stage(25) / "opened_long_replay_summary.json")
    try:
        cfg = acceptance()
        gates, surface_gate = cfg["gates"]["G4-d"], cfg["gates"]["G4-a"]
        params = ("means", "colors", "quats", "log_scales", "logits")
        target = "→".join(cfg["comparison"]["window"])
        reports = []
        for day, ((first, second), frozen, geom, renders) in plans.items():
            ck = [torch.load(p / "checkpoint.pt", map_location="cpu", weights_only=True)["params"]
                  for p in (first, second, frozen)]
            delta = {k: float((ck[0][k] - ck[1][k]).abs().max()) for k in params}
            ancestor_delta = {k: float((ck[0][k] - ck[2][k]).abs().max()) for k in params}
            exact = all(sha_bytes(ck[0][k]) == sha_bytes(ck[1][k]) for k in params)
            summaries = [load(p / "summary.json") for p in (first, second, frozen)]
            window_activity = [load(p / "window_activity.json")["windows"][target] for p in (first, second)]
            schedule = all(x["schedule_sha256"] == summaries[0]["schedule_sha256"]
                           and x["checkpoint_sha256"] == summaries[0]["checkpoint_sha256"]
                           and x["steps"] == cfg["finetune_steps"] for x in summaries)
            traces_equal = summaries[0]["trace"] == summaries[1]["trace"]
            render_evidence = rendering(renders, second / "modeling_renders")
            cloud = list(map(coordinates, geom))
            xyz_exact = np.array_equal(*cloud)
            metrics = [dict(p99=0., max=0.)] * 2 if xyz_exact else [distances(*cloud), distances(*cloud[::-1])]
            ratio = min(map(len, cloud)) / max(map(len, cloud))
            surface = dict(ordered_xyz_exact=xyz_exact, vertices=list(map(len, cloud)), ratio=ratio,
                           symmetric_p99_mm=max(a["p99"] for a in metrics),
                           symmetric_max_mm=max(a["max"] for a in metrics))
            candidate = candidates(first, second)
            roi = all(s["zero_outside_roi_drift"] for s in summaries[:2])
            holdout_exact = digest(first / "holdout_metrics.csv") == digest(second / "holdout_metrics.csv")
            passed = (schedule and roi and all(r["active"] > 0 for r in window_activity)
                      and max(delta.values()) <= gates["parameter_max_abs"]
                      and render_evidence["alpha_max"] <= gates["render_alpha_max_abs"]
                      and render_evidence["depth_p99_mm"] is not None
                      and render_evidence["depth_p99_mm"] <= gates["render_depth_mm_p99_at_alpha_50"]
                      and candidate["counts"][0] == candidate["counts"][1] == candidate["matched"]
                      and candidate["max_mm"] is not None and candidate["max_mm"] <= gates["candidate_mm_max"]
                      and candidate["adjacency_identical"] and surface["ratio"] >= surface_gate["surface_min_vertex_ratio"]
                      and surface["symmetric_p99_mm"] <= surface_gate["surface_symmetric_p99_mm"]
                      and surface["symmetric_max_mm"] <= surface_gate["surface_max_nn_mm"])
            reports.append(dict(date=day, passed=passed, parameter_max_abs=delta, exact=exact,
                                v2_3_parameter_max_abs=ancestor_delta, roi_unchanged=roi,
                                schedule_equal=schedule, sampled_traces_equal=traces_equal,
                                active_steps=[r["active"] for r in window_activity], holdout_exact=holdout_exact,
                                rendering=render_evidence, surface=surface, candidates=candidate))
        write_json(OUTPUT, dict(passed=all(r["passed"] for r in reports), n_dates=len(reports),
                                full_11_dates_verified=False, records=reports))
        print("两日期独立 2000 步重放", [(r["date"], r["passed"], r["exact"]) for r in reports], flush=True)
    finally:
        finish()


def post(prime=False):
    settings = acceptance()["repair"]
    runs = settings["replay_runs"][:1] if prime else settings["replay_runs"]
    for run in runs:
        for day in settings["replay_dates"]:
            action("render", "T3", day, run, replay_folder(day, run), PARENT_INPUTS)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(action, "extract", "T3", day, run, replay_folder(day, run), PARENT_INPUTS)
                       for day in settings["replay_dates"]]
            for future in futures:
                future.result()
    if not prime and not OUTPUT.is_file():
        invoke(HERE, "compare", python=SAM, label="replay_compare")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prime", "post", "compare"))
    args = parser.parse_args()
    if args.mode in ("prime", "post"):
        post(prime=args.mode == "prime")
    else:
        compare_replays()
