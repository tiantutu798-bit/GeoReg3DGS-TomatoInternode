"""Run serialized Stage 6 calibration, representative geometry, and prediction regressions."""
import argparse
import csv
from importlib import import_module
from pathlib import Path

from stage6_v2_execution import (
    CORPUS, LOG, PLANTS, PREDICTION_VIEWS, PROTOCOL, ROOT, SAM, SFM, SKEL, TJR,
    digest, policy, read, save, stamp, timed,
)
from stage6_geometry_inputs import modeling_and_holdout, validate_prompt

FROZEN = ROOT / "configs/phase2_bfs_v7_7_frozen.json"
ITA = ROOT / "configs/stage3_bfs_ita_v7_3_frozen.json"
PROMPTS = ROOT / "configs/stage6_mask_prompts_v2.json"
BFS_RESULTS = LOG / "bfs_replay"
SAMPLE = CORPUS / "Zenodo/sample_MetashapePRJ_Beef_Steak_5_8_2025/marker_points.csv"
DONOR = ROOT / "results/08/20261202_bfs_pilot/BFS_2025-05-08"
DONOR_LABELS = ROOT / "logs/20261202_ita_bfs_full11_v6/donor_0508_rgb_labels.json"
FULL_V5 = "20261202_ita_bfs_full11_v5"
REGRESSION_GATE = LOG / "bfs_regression_gate_v2.json"


def rel(path):
    return str(path.relative_to(ROOT))


def require_protocol():
    cert = read(PROTOCOL)
    if PROTOCOL.stat().st_mode & 0o777 != 0o444 or cert["status"] != "signed":
        raise RuntimeError("The stage-six protocol is not signed")
    for p, sha in cert["code_and_input_sha256"].items():
        if digest(p) != sha:
            raise RuntimeError(f"Protocol input or script changed: {p}")
    return cert


def job(name, runtime, script, args, *, writes, corpus=()):
    argv = [runtime, "-B", ROOT / "scripts" / script, *args] if runtime != "/bin/bash" else [
        runtime, ROOT / "scripts" / script, *args]
    sandbox = policy([*writes, LOG], predicting=True, corpus_paths=corpus)
    rc = timed(name, argv, input_scope=" ".join(str(x) for x in args[:3]), sandbox=sandbox)
    if rc:
        raise RuntimeError(f"{name} failed ({rc}); see corresponding E9 log")


def raw_paths(day):
    old = import_module("run_bfs_phase2_v7")
    return old.paths(day)


def historical_donors(day):
    near = {"05-20":"05-29", "05-27":"05-29", "06-12":"05-29", "06-17":"06-12", "06-20":"06-12"}
    if day in near:
        d = raw_paths(near[day])
        return [(d["sam"], d["oldpose"], d["oldcal"])]
    sources = []
    if day >= "06-24":
        for d in ("06-24", "06-26"):
            if d == day:
                continue
            scan = "BFS_2025-" + d
            sources.append((ROOT / "results/08" / (FULL_V5 + "_sam") / scan,
                            ROOT / "results/09" / FULL_V5 / scan / "poses.json",
                            ROOT / "results/10" / FULL_V5 / scan / "calibration.json"))
    return sources


def scale(name, masks, poses, out, donors, *, kernel, native=False):
    args = [masks, poses.parent, out, "--donor", DONOR, "--donor-labels", DONOR_LABELS, "--kernel", kernel]
    for triplet in donors:
        args.extend(("--additional-donor", *triplet))
    if native:
        args.append("--native-donor-resolution")
    job(name, SAM, "stage6_board_scale.py", args, writes=[out], corpus=[SAMPLE])
    return read(out / "calibration.json")


def gate_a():
    import numpy as np
    tolerance = require_protocol()["bfs_gates"]["A"]["absolute_transform_tolerance"]
    out = BFS_RESULTS / "gate_A"
    out.mkdir(parents=True)
    rows = {}
    for day, item in sorted(read(FROZEN)["scan_inputs"].items()):
        source = raw_paths(day)
        try:
            observed = scale("gate_A_" + day, source["sam"], ROOT / item["poses"], out / ("BFS_2025-" + day),
                             historical_donors(day), kernel="legacy" if day <= "06-20" else "normalized",
                             native=day == "05-29")
            expected = read(item["calibration"])
            error = {k:float(np.max(np.abs(np.asarray(observed[k])-np.asarray(expected[k]))))
                     for k in ("scale_mm_per_sfm_unit", "rotation", "translation_mm") if k in observed}
            state_match = observed["status"] == expected["status"] == "independent_nominal_check_pass"
            rows[day] = dict(status=observed["status"], exactly_qualified=state_match, abs_error=error,
                             passed=len(error) == 3 and max(error.values()) <= tolerance and state_match)
        except (RuntimeError, ValueError, OSError) as exc:
            rows[day] = dict(passed=False, error=str(exc))
        print("Gate A", day, "PASS" if rows[day]["passed"] else "FAIL", flush=True)
    status = all(row["passed"] for row in rows.values()) and len(rows) == 11
    save(out / "verification.json", dict(passed=status, scans=rows, tolerance=tolerance), seal=True)
    return status


def run_input_worker(a):
    with PREDICTION_VIEWS.open(newline="", encoding="utf-8") as file:
        views = modeling_and_holdout(csv.DictReader(file), a.plant, "2025-" + a.day, CORPUS)
    scan = f"{a.plant}_2025-{a.day}"
    if a.action == "masks":
        settings = read(PROMPTS)
        prompt = settings["scans"][scan]
        validate_prompt(prompt)
        engine = import_module("08_bfs_masks")
        engine.cv2.setNumThreads(2)
        net = engine.SAM2ImagePredictor(engine.build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml",
            str(engine.SAM / "模型权重/sam2.1_hiera_small.pt"), device="mps", apply_postprocessing=False))
        config = dict(image_long_edge=settings["image_long_edge"], board_polygons={"2025-" + a.day:prompt["board_polygon"]},
                      plant_boxes={"2025-" + a.day:prompt["plant_box"]})
        with engine.torch.inference_mode():
            engine.process(a.output, views, config, net)
    else:
        with (a.masks / "quality.csv").open(newline="", encoding="utf-8") as file:
            seen = [(r["source"],r["split"]) for r in csv.DictReader(file)]
        if seen != [(r["rgb_path"],r["split"]) for r in views]:
            raise ValueError("Masks disagree with immutable modeling/holdout input list")
        engine = import_module("09_bfs_sfm")
        engine.execute(a.masks, a.output, threads=a.threads)


def pages(plant, day):
    with PREDICTION_VIEWS.open(newline="", encoding="utf-8") as file:
        return [(ROOT.parent / r["rgb_path"]).resolve(strict=True) for r in csv.DictReader(file)
                if r["plant"] == plant and r["date"] == "2025-" + day and r["split"] in ("modeling", "holdout")]


def reconstruct(plant, day, directories, donors, *, gate=False):
    scan = f"{plant}_2025-{day}"
    p08, p09, p10, p12, p13, p14 = (directories[s] / scan for s in (8,9,10,12,13,14))
    for p in (p08, p09, p10, p12, p13, p14):
        p.parent.mkdir(parents=True, exist_ok=True)
    original = p08 / "initial" / scan
    p08.mkdir()
    job(f"{scan}_08", SAM, "stage6_v2_cache_and_replay.py", ("masks", plant, day, original),
        writes=[p08], corpus=pages(plant, day))
    job(f"{scan}_09", SFM, "stage6_v2_cache_and_replay.py", ("sfm", plant, day, p09, "--masks", original,
        "--threads", "3"), writes=[p09], corpus=pages(plant, day))
    # Use the historical extension for the exact representative single-scan replay.
    board = p10 / scan
    p10.mkdir()
    scale(f"{scan}_10", original, p09 / "poses.json", board, donors, kernel="legacy" if gate else "auto")
    cal = board / "calibration.json"
    if read(cal)["status"] != "independent_nominal_check_pass":
        return dict(status="failed_scale", masks=str(original), poses=str(p09 / "poses.json"), calibration=str(cal))
    p12.mkdir()
    mvs = p12 / "mvs"
    job(f"{scan}_12", "/bin/bash", "stage6_v2_mvs_uncropped.sh", (original, p09, mvs), writes=[p12])
    refined = p08 / "v7"
    pose = p09 / "poses.json"
    job(f"{scan}_08b", SAM, "08_bfs_mask_refinement_v7.py", (original, original, pose, cal, mvs / "dense.ply", refined),
        writes=[p08])
    metric = p12 / "metric"
    job(f"{scan}_12_metric", SAM, "12_13_bfs_inputs_v7.py", (refined, p09, cal, mvs, metric), writes=[p12])
    training = p13 / "fit1600"
    final = p13 / "fit2600"
    p13.mkdir()
    common = ("--variant", "b2", "--crop-to-foreground", "--monitor-every", "200")
    job(f"{scan}_13_train_1600", TJR, "13_bfs_gaussians.py", (metric, training, "--steps", "1600", *common), writes=[p13])
    job(f"{scan}_13_train_2600", TJR, "13_bfs_gaussians.py", (metric, final, "--steps", "2600", *common,
        "--resume-from", training / "checkpoint.pt"), writes=[p13])
    holdout = p13 / "holdout_inputs"
    holdout_metrics = final / "holdout_metrics.csv"
    job(f"{scan}_13_holdout_prepare", SAM, "13_bfs_holdout.py", ("prepare", metric, refined, pose, cal, holdout), writes=[p13])
    job(f"{scan}_13_holdout_evaluate", TJR, "13_bfs_holdout.py",
        ("evaluate", final / "checkpoint.pt", holdout, holdout_metrics), writes=[p13])
    b2 = p13 / "b2"
    job(f"{scan}_13_fuse", SAM, "13_bfs_surface_v7.py", (metric, final, "--output-dir", b2, "--voxel-mm", ".45",
        "--min-alpha", ".50"), writes=[p13])
    return dict(status="surfaces_produced", masks=str(refined), poses=str(pose), calibration=str(cal),
                B1=str(metric / "plant_surface_mm.ply"), B2=str(b2 / "gaussian_surface_mm.ply"),
                T0=str(final / "checkpoint.pt"), holdout_metrics=str(holdout_metrics), B1_summary=str(metric / "summary.json"),
                B2_summary=str(b2 / "surface_summary.json"))


def gate_b():
    import numpy as np
    from plyfile import PlyData
    from scipy.spatial import cKDTree
    spec = require_protocol()["bfs_gates"]["B"]
    day = "05-27"
    folder = BFS_RESULTS / "gate_B"
    folder.mkdir(parents=True)
    expected = read(FROZEN)["scan_inputs"][day]
    result = reconstruct("BFS", day, {s:folder/str(s) for s in (8,9,10,12,13,14)}, historical_donors(day), gate=True)
    if result["status"] != "surfaces_produced":
        save(folder / "verification.json", dict(passed=False, stage="calibration", result=result), seal=True)
        return False
    old, new = (read(result["calibration"]), read(expected["calibration"]))
    relative_scale = abs(old["scale_mm_per_sfm_unit"]/new["scale_mm_per_sfm_unit"]-1)
    views = [{r["image"] for r in read(p)["images"] if r["split"] == "modeling"} for p in
             (result["poses"], expected["poses"])]
    bsurfaces = {}
    for backend in ("B1","B2"):
        cloud = []
        for entry in (result, expected):
            points = PlyData.read(ROOT / entry[backend])["vertex"].data
            cloud.append(np.column_stack([points[k] for k in "xyz"]))
        a,b = cloud
        nearest = [float(np.median(cKDTree(p).query(q)[0])) for p,q in ((a,b),(b,a))]
        bsurfaces[backend] = dict(median_nearest_mm={"frozen_to_replay": nearest[0], "replay_to_frozen": nearest[1]},
            points=len(a), frozen_points=len(b),
            passed=max(nearest) <= spec["symmetric_median_nearest_mm"] and len(a) >= 50 and np.isfinite(a).all())
    passed = (views[0] == views[1] and result["status"] == "surfaces_produced"
            and relative_scale <= spec["max_scale_relative"] and all(x["passed"] for x in bsurfaces.values()))
    save(folder / "verification.json", dict(passed=passed, result=result, model_view_counts=list(map(len, views)),
         same_registered_set=views[0]==views[1], scale_relative_error=relative_scale, surfaces=bsurfaces,
         threads=3, openmvs_final_crop=0, holdout_metrics_sha256=digest(result["holdout_metrics"])), seal=True)
    return passed


def gate_c():
    folder = BFS_RESULTS / "gate_C"
    folder.mkdir(parents=True)
    frozen, ita = read(FROZEN), read(ITA)
    reports = {}
    for backend in ("B1","B2"):
        manifest = dict(plant="BFS", year=2025, scan_inputs={})
        matches = []
        for day, scan in sorted(frozen["scan_inputs"].items()):
            target = folder / backend / ("BFS_2025-" + day)
            upstream = ROOT / "results/14/20261204_bfs_phase2_full11_v7_6_ridge_only" / target.name / (backend.lower()+"_attachment")
            args = [ROOT/scan[k] for k in (backend,"poses","calibration","masks","ridge_cache")]
            job(f"gate_C_{backend}_{day}", SAM, "stage6_junction_candidates.py", (*args,upstream,target), writes=[folder])
            expected = ROOT / scan[backend+"_"+"candidates"]
            matching = all(digest(target/name) == digest(expected/name) for name in ("nodes.csv","edges.csv"))
            no_fork = not read(target / "fork_gate.json")["detected"]
            matches.append(dict(day=day, node_edge_byte_equal=matching, no_fork=no_fork))
            manifest["scan_inputs"][day] = dict(scan, **{backend+"_candidates":rel(target)})
        input_path = folder / (backend + "_prediction_manifest.json")
        save(input_path, manifest)
        work = folder / (backend + "_ITA")
        job(f"gate_C_{backend}_ITA", SAM, "stage6_v2_ita_prediction.py",
            (input_path, work, "--backend", backend, "--gap-dates", "06-12", "06-17", "06-20"), writes=[folder])
        scored = {}
        for stage in ("17","18","19"):
            entries = ita["downstream_handoff"][backend][stage]
            for name,v in entries.items():
                if name.endswith("_matches.csv") or name.startswith("ita_pairwise_milp_") or name.startswith("tracks"):
                    p = work / stage / "prediction" / backend / name
                    scored[name] = p.is_file() and digest(p)==v["sha256"]
        reports[backend] = dict(scans=matches, ita_outputs=scored, passed=all(scored.values())
                               and all(x["node_edge_byte_equal"] and x["no_fork"] for x in matches))
    passed = all(data["passed"] for data in reports.values())
    save(folder / "verification.json", dict(passed=passed, backends=reports), seal=True)
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("gates", "A", "B", "C", "masks", "sfm"))
    p.add_argument("plant", choices=PLANTS, nargs="?")
    p.add_argument("day", nargs="?")
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--masks", type=Path)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    require_protocol()
    if a.action in ("masks","sfm"):
        if a.plant != "BFS" and (not REGRESSION_GATE.is_file() or read(REGRESSION_GATE).get("status") != "passed"):
            raise RuntimeError("New-plant reconstruction is gated by the signed BFS regression")
        run_input_worker(a)
        return
    checks = {"A":gate_a, "B":gate_b, "C":gate_c}
    status = {}
    steps = checks if a.action == "gates" else [a.action]
    for name in steps:
        try:
            status[name] = dict(passed=checks[name]())
        except (RuntimeError, OSError, KeyError, ValueError) as error:
            status[name] = dict(passed=False, detail=str(error))
        report = BFS_RESULTS / ("gate_" + name) / "verification.json"
        if report.is_file():
            status[name]["evidence_sha256"] = digest(report)
        print("Gate", name, status[name], flush=True)
        if not status[name]["passed"]:
            break
    all_passed = len(status)==3 and all(v["passed"] for v in status.values())
    if a.action == "gates":
        path = REGRESSION_GATE if all_passed else BFS_RESULTS / "regression_blocked.json"
        save(path, dict(status="passed" if all_passed else "blocked", plant="BFS", gates=status,
                        protocol_sha256=digest(PROTOCOL), at=stamp()), seal=True)
    raise SystemExit(0 if all(r["passed"] for r in status.values()) else 1)


if __name__ == "__main__":
    main()
