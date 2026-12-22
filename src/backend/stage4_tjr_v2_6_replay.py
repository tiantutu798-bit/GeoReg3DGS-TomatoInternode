"""Compare parameters, render pixels, surface and candidate topology after replay."""
from pathlib import Path

from stage4_tjr_protocol import write_json
from stage4_tjr_v2_6_protocol import FROZEN_DAYS, PLANS, ROOT, acceptance, digest, load, stage


def report_pair(day, left, right, cfg):
    import numpy as np
    import torch
    from stage4_tjr_surface import coordinates, distances
    from stage4_tjr_v2_4_replay import candidates, rendering
    from stage4_tjr_v2_6_protocol import ROOT

    keys = ("means", "colors", "quats", "log_scales", "logits")
    a, b = [load(p / "summary.json") for p in (left, right)]
    weights = [torch.load(p / "checkpoint.pt", map_location="cpu", weights_only=True)["params"]
               for p in (left, right)]
    delta = {k: float((weights[0][k] - weights[1][k]).abs().max()) for k in keys}
    view_files = sorted((left / "modeling_renders").glob("*.npz"))
    if not view_files or [p.name for p in view_files] != [
            p.name for p in sorted((right / "modeling_renders").glob("*.npz"))]:
        raise ValueError(f"重放相机不一致：{day}")
    render = rendering(view_files, right / "modeling_renders")
    cloud = [coordinates(ROOT / load(p / "extracted.json")["surface"]) for p in (left, right)]
    xyz_same = np.array_equal(*cloud)
    both = (dict(p99=0., max=0.),) * 2 if xyz_same else (distances(*cloud), distances(*cloud[::-1]))
    surface = dict(exact=xyz_same, vertices=[len(c) for c in cloud],
                   ratio=min(map(len, cloud)) / max(map(len, cloud)),
                   p99_mm=max(x["p99"] for x in both), max_mm=max(x["max"] for x in both))
    cand = candidates(left, right)
    same = all(a[k] == b[k] for k in ("checkpoint_sha256", "schedule_sha256", "camera_sha256", "steps", "seed"))
    no_roi_drift = a["zero_outside_roi_drift"] and b["zero_outside_roi_drift"]
    exact = (not max(delta.values()) and render["alpha_max"] == render["depth_p99_mm"] == 0
             and surface["exact"] and cand["max_mm"] == 0 and cand["adjacency_identical"])
    gd, ga = cfg["gates"]["G4-d"], cfg["gates"]["G4-a"]
    passed = (same and a["steps"] == cfg["finetune_steps"] and no_roi_drift
              and max(delta.values()) <= gd["parameter_max_abs"]
              and render["alpha_max"] <= gd["render_alpha_max_abs"]
              and render["depth_p99_mm"] is not None and render["depth_p99_mm"] <= gd["render_depth_mm_p99_at_alpha_50"]
              and surface["p99_mm"] <= ga["surface_symmetric_p99_mm"] and surface["max_mm"] <= ga["surface_max_nn_mm"]
              and surface["ratio"] >= ga["surface_min_vertex_ratio"] and cand["adjacency_identical"]
              and cand["counts"][0] == cand["counts"][1] == cand["matched"]
              and cand["max_mm"] is not None and cand["max_mm"] <= gd["candidate_mm_max"])
    return dict(date=day, passed=passed, zero_error=exact, parameter_max_abs=delta, stable_schedule=same,
                zero_outside_roi_drift=no_roi_drift, rendering=render, surface=surface, candidates=cand)


def frozen_pair(day, frozen, records):
    day_info = frozen["days"][day]
    checkpoint = ROOT / day_info["paths"]["checkpoint"]
    assertions = [r.get("frozen") and Path(r["path"]) == checkpoint.parent for r in records]
    matches = {name: digest(ROOT / name) == expected for name, expected in day_info["files"].items()}
    passed = all(assertions) and all(matches.values())
    return dict(date=day, mode="frozen_hash_inheritance", passed=passed, zero_error=passed,
                hash_file_count=len(matches), mismatches=[name for name, same in matches.items() if not same],
                parameter_max_abs=dict.fromkeys(("means", "colors", "quats", "log_scales", "logits"), 0.) if passed else {},
                rendering=dict(alpha_max=0. if passed else None, depth_p99_mm=0. if passed else None),
                surface=dict(p99_mm=0. if passed else None, max_mm=0. if passed else None),
                candidates=dict(max_mm=0. if passed else None, adjacency_identical=passed))


def main():
    cfg = acceptance()
    frozen = load(FROZEN_DAYS)
    seed = cfg["execution"]["primary_seed"]
    entries = {(r["group"], r["date"]): r for r in load(PLANS)["entries"] if r["seed"] == seed}
    rows = []
    for day in cfg["dates"]:
        records = [entries[g, day] for g in ("T3", "T3-replay")]
        if day in frozen["active_dates"]:
            paths = [Path(r["path"]) for r in records]
            assert len(set(paths)) == 2 and not any(r["reuse"] for r in records)
            result = report_pair(day, *paths, cfg) | {"mode": "independent_training"}
        else:
            result = frozen_pair(day, frozen, records)
        rows.append(result)
    passed = all(r["passed"] and r["zero_error"] for r in rows)
    write_json(stage(25) / "full_replay.json", dict(passed=passed, all_exact=passed, rows=rows,
               independent_dates=sum(r["mode"] == "independent_training" for r in rows),
               frozen_dates=sum(r["mode"] == "frozen_hash_inheritance" for r in rows)))
    if not passed:
        raise ValueError("复现超过零误差上限")


if __name__ == "__main__":
    main()
