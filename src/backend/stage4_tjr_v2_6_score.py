"""Write frozen raw and admitted graphs, then score each in an isolated worker."""
import argparse
from copy import deepcopy
from pathlib import Path

from stage4_tjr_protocol import write_json
from stage4_tjr_v2_6_protocol import (
    ABLATIONS, BASELINE, DIAG, FROZEN_DAYS, GROUPS, ORACLE, PLANS, ROOT, SAM, SIGNATURE, SPEC, acceptance,
    configure, digest, invoke, isolation, load, stage,
)
from stage4_tjr_v2_6_run import extraction_config, later

HERE = Path(__file__).resolve()
ORACLE_PLAN = DIAG / "run_plan.json"


def arm_pairs(include_oracle=False):
    cfg = acceptance()
    main = cfg["execution"]["primary_seed"]
    pairs = [(g, main) for g in (*GROUPS, *ABLATIONS)]
    pairs.extend((g, s) for s in cfg["execution"]["repeat_seeds"] for g in ("T2", "T3", "T4"))
    return pairs + ([(ORACLE, main)] if include_oracle else [])


def association_path(group, seed, variant):
    base = DIAG if group == ORACLE else stage(26)
    return base / "associations" / variant / group / str(seed)


def score_path(group, seed, variant):
    return (DIAG if group == ORACLE else stage(27)) / "scoring" / variant / group / str(seed)


def lookup(group, seed, oracle=False):
    rows = load(ORACLE_PLAN if oracle else PLANS)["entries"]
    selected = [r for r in rows if (r["group"], r["seed"]) == (group, seed)]
    if [r["date"] for r in selected] != acceptance()["dates"]:
        raise ValueError(f"评分日期不齐全：{group}/{seed}")
    return selected


def freeze_variant(out, graph, group, seed, source):
    from ita_common import csv_write, NODE_FIELDS, EDGE_FIELDS
    import stage4_tjr_v1_2a_associate as legacy

    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "candidates_frozen.json", graph)
    baseline = "R1" if group == "T0" else "R4"
    nodes, edges, history = [], [], {}
    for frame in graph["alignments"]:
        a, b = [graph["scans"][frame[k]] for k in ("date_from", "date_to")]
        nr, er, _ = legacy.BAS.baseline_pair(a, b, frame, baseline, (None, None), history)
        nodes.extend(nr)
        edges.extend(er)
        if baseline == "R4":
            history = legacy.BAS.unresolved_history(a, nr)
    main = legacy.SEQ.sequence(graph, "ITA-Pairwise", (legacy.SEQ.by_window(nodes), legacy.SEQ.by_window(edges)))
    full = legacy.SEQ.sequence(graph, "ITA-Full")
    for method, node, edge, run in ((baseline, nodes, edges, main), ("ITA-Full", full["nodes"], full["edges"], full)):
        csv_write(out / f"{method}_node_matches.csv", node, NODE_FIELDS)
        csv_write(out / f"{method}_edge_matches.csv", edge, EDGE_FIELDS)
        csv_write(out / f"{method}_tracks_nodes.csv", run["node_tracks"])
        csv_write(out / f"{method}_tracks_edges.csv", run["edge_tracks"])
    files = {p.name: digest(p) for p in sorted(out.iterdir())}
    write_json(out / "prediction_freeze.json", dict(group=group, seed=seed, baseline=baseline,
               files=files, extraction_files={str(p.relative_to(ROOT)): digest(p) for p in sorted(set(source))}))


def associate(group, seed):
    import cv2
    import stage4_tjr_v2_2_admission as legacy
    from stage4_tjr_v2_1_protocol import CANDIDATES
    from ita_common import ancestors, windows

    cv2.setNumThreads(2)
    configure("oracle-prediction" if group == ORACLE else "prediction")
    cfg = extraction_config()
    records = lookup(group, seed, group == ORACLE)
    scans, extraction = load(legacy.V1_INPUTS)["scans"], load(cfg)
    frozen = ROOT / CANDIDATES
    paths = [cfg, legacy.V1_INPUTS, legacy.V1_CONFIG, frozen, SPEC, SIGNATURE,
             ORACLE_PLAN if group == ORACLE else PLANS]
    source = []
    work = {}
    baseline_frames = load(BASELINE)["scan_inputs"]
    baseline_days = load(FROZEN_DAYS)["days"]
    paths.extend([BASELINE, FROZEN_DAYS])
    for record in records:
        d, folder = record["date"], Path(record["path"])
        if record.get("frozen"):
            frame = dict(baseline_frames[d])
            geometry = baseline_days[d]["paths"]
            candidates = ROOT / geometry["candidate_dir"]
            inputs = [ROOT / frame[k] for k in ("B2", "calibration", "poses")]
            inputs.extend(candidates / f"{name}.csv" for name in ("nodes", "edges", "sections", "shell_tracks")
                          if (candidates / f"{name}.csv").is_file())
            source.extend(inputs)
            work[f"2025-{d}"] = frame, None, None
            continue
        desc_path = folder / "extracted.json"
        result = load(desc_path)
        info = extraction[d]
        extract_dir = ROOT / result["candidate_dir"]
        frame = dict(B2=str(ROOT / result["surface"]), B2_candidates=extract_dir, poses=info["poses"],
                     calibration=info["calibration"], mask_images=str(Path(info["masks"]) / "plant_masks"), masks=info["masks"])
        evidence = {name: folder / name / "nodes.csv" for name in legacy.STAGES}
        scan = dict(scans[d], nodes=str(extract_dir / "nodes.csv"), sections=str(extract_dir / "sections.csv"))
        paths.extend([*map(Path, info["files"]), *evidence.values(),
                      *[Path(scan[k]) for k in ("poses", "calibration", "ridges", "initialization")],
                      *[Path(v) for v in [*scan["masks"], *scan["renders"], *scan["views"]]]])
        source.extend([desc_path, Path(frame["B2"]), *(extract_dir / f"{f}.csv" for f in ("nodes", "edges", "sections"))])
        work[f"2025-{d}"] = frame, scan, evidence
    audit = association_path(group, seed, "raw").parent.parent / f"opened_association_raw_admitted_{group}_{seed}.json"
    finish = isolation.audit([*paths, *source], audit)
    try:
        spec, base_cfg = acceptance(), load(legacy.V1_CONFIG)
        bounds = load(frozen)["scans"]
        raw = dict(plant="BFS", backend="B2", dates=list(work), scans={})
        admitted = deepcopy(raw)
        for d, (frame, scan, evidence) in work.items():
            orig = legacy.FRAMES.scan_data(frame, "B2")
            if scan is None:
                filtered = deepcopy(orig)
            else:
                filtered, _ = legacy.gate_scan(orig, bounds[d], scan, base_cfg, spec, evidence)
            retain = {n["id"] for n in filtered["nodes"]}
            filtered["edges"] = [deepcopy(e) for e in orig["edges"]
                                 if e["type"] not in ("weak_bypass", "suspected_bridging")
                                 and e["lower"] in retain and e["upper"] in retain]
            adjacent = {(e["lower"], e["upper"]) for e in filtered["edges"] if e["type"] == "adjacent"}
            parents = {n["id"]: n["parent_node"] for n in orig["nodes"]}
            branches = {}
            for node in filtered["nodes"]:
                branches.setdefault((node["axis_order"], node["branch_id"]), []).append(node)
            for branch in branches.values():
                predecessor = ""
                for node in sorted(branch, key=lambda n: (n["height"], n["id"])):
                    node_id = node["id"]
                    parent = parents[node_id]
                    # Reaching a retained ancestor does not imply a measured edge across the gap.
                    if (parent, node_id) not in adjacent:
                        parent = predecessor if (predecessor, node_id) in adjacent else ""
                    node["parent_node"] = parent
                    predecessor = node_id
            ancestors(filtered)
            filtered = legacy.FRAMES.with_bypass_candidates(filtered)
            raw["scans"][d], admitted["scans"][d] = orig, filtered
        raw["alignments"] = [legacy.FRAMES.alignment(raw["scans"][a], raw["scans"][b], a, b) for a, b in windows(raw)]
        admitted["alignments"] = [legacy.FRAMES.alignment(admitted["scans"][a], admitted["scans"][b], a, b)
                                  for a, b in windows(admitted)]
        for mode, graph in (("raw", raw), ("admitted", admitted)):
            freeze_variant(association_path(group, seed, mode), graph, group, seed, source)
    finally:
        finish()


def score_worker(group, seed, variant):
    import cv2
    import stage4_tjr_v1_2a_score as legacy

    cv2.setNumThreads(2)
    configure("oracle-score" if group == ORACLE else "score")
    out = score_path(group, seed, variant)
    folder = association_path(group, seed, variant)
    freeze = load(folder / "prediction_freeze.json")
    old = ROOT / "results/13/20261203_bfs_phase2_full11_v7"
    cfg = extraction_config()
    earlier = load(cfg)
    permits = [SPEC, SIGNATURE, cfg, ORACLE_PLAN if group == ORACLE else PLANS, *legacy.allow_reference(),
               legacy.STAGE3_POLICY, folder / "prediction_freeze.json",
               *[folder / p for p in freeze["files"]], *[ROOT / p for p in freeze["extraction_files"]]]
    for row in lookup(group, seed, group == ORACLE):
        d = row["date"]
        permits.extend([Path(row["path"]) / "holdout_metrics.csv",
                        old / f"BFS_2025-{d}" / "fit2600/holdout_metrics.csv",
                        *map(Path, earlier[d]["files"]), Path(earlier[d]["poses"]), Path(earlier[d]["calibration"])])
    out.mkdir(parents=True, exist_ok=False)
    finish = isolation.audit(permits, out / "opened_scoring.json")
    try:
        legacy.acceptance = acceptance
        legacy.lookup = lookup
        legacy.association_paths = lambda a, b, _: association_path(a, b, variant)
        legacy.score(group, seed, group == ORACLE, out)
        write_json(out / "completed.json", dict(group=group, seed=seed, variant=variant, hash=digest(folder / "prediction_freeze.json")))
    finally:
        finish()


def scoring_refs():
    import stage4_tjr_v1_2a_score as old

    return old.allow_reference()


def all_associations(include_oracle=False, oracle_only=False):
    if oracle_only:
        arms = [(ORACLE, acceptance()["execution"]["primary_seed"])]
    else:
        arms = arm_pairs(include_oracle)
    for group, seed in arms:
        paths = [association_path(group, seed, v) for v in ("raw", "admitted")]
        audit = paths[0].parent.parent / f"opened_association_raw_admitted_{group}_{seed}.json"
        if all((p / "prediction_freeze.json").is_file() for p in paths) and audit.is_file() and load(audit)["passed"]:
            continue
        for p in [*paths, audit]:
            if p.exists():
                p.rename(later(p))
        invoke(HERE, "associate", group, seed, python=SAM,
               mode="oracle-prediction" if group == ORACLE else "prediction", label=f"associate_{group}_{seed}")


def all_scoring(oracle_only=False):
    arms = [(ORACLE, acceptance()["execution"]["primary_seed"])] if oracle_only else arm_pairs()
    for group, seed in arms:
        for variant in ("raw", "admitted"):
            path = score_path(group, seed, variant)
            if (path / "completed.json").is_file() and load(path / "opened_scoring.json")["passed"]:
                continue
            if path.exists():
                path.rename(later(path))
            invoke(HERE, "score", group, seed, variant, python=SAM, refs=scoring_refs(),
                   mode="oracle-score" if group == ORACLE else "score", label=f"score_{group}_{seed}_{variant}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("associate", "score", "all-associate", "all-score", "oracle-associate", "oracle-score"))
    p.add_argument("group", nargs="?")
    p.add_argument("seed", nargs="?", type=int)
    p.add_argument("variant", nargs="?")
    a = p.parse_args()
    if a.step == "associate":
        associate(a.group, a.seed)
    elif a.step == "score":
        score_worker(a.group, a.seed, a.variant)
    elif a.step in ("all-associate", "oracle-associate"):
        all_associations(oracle_only=a.step == "oracle-associate")
    else:
        all_scoring(oracle_only=a.step == "oracle-score")
