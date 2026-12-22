"""Run the frozen BFS geometry and ITA stages in new batch directories."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback

from ita_common import EXP, FREEZE, DATES, RESULTS, csv_read, csv_write, digest, frozen_hashes, load, save
from run_ita_pilot_predictions import SCRIPTS, artifacts, execute, probe, sb_literal

BATCH = "20261202_ita_bfs_full11_v5"
PILOT = "20261202_ita_bfs_pilot_v5"
ADDED = ["06-24", "06-26", "07-16", "07-21", "07-29"]
DAYS = DATES + ADDED
LOG = EXP / "logs" / BATCH
DATA = EXP.parent / "TomatoPGT数据集"
TOOLS = Path(os.environ.get("TOOLS_ROOT", str(Path.cwd() / "tools")))
SAM = Path(os.environ.get("SAM2_PYTHON", sys.executable))
SFM = TOOLS / "environments/sfm-colmap/bin/python"
SKEL = Path(os.environ.get("GEOMETRY_PYTHON", sys.executable))
TJR = Path(os.environ.get("MPSPLAT_PYTHON", sys.executable))
INPUTS = {
    "06-24": ([.27,.17,.76,.72], [[.27,.70],[.36,.55],[.49,.45],[.62,.48],[.78,.66],[.85,.78],[.78,.86],[.35,.87],[.26,.80]]),
    "06-26": ([.25,.06,.78,.78], [[.17,.72],[.29,.54],[.43,.46],[.62,.47],[.78,.64],[.87,.81],[.88,.99],[.15,.99]]),
    "07-16": ([.26,.035,.89,.91], [[.30,.72],[.39,.59],[.52,.58],[.65,.63],[.75,.77],[.76,.94],[.70,1],[.35,1],[.30,.90]]),
    "07-21": ([.24,.055,.84,.82], [[.32,.72],[.40,.62],[.52,.60],[.64,.64],[.72,.75],[.75,.86],[.67,.95],[.37,.95],[.31,.84]]),
    "07-29": ([.24,.02,.86,.90], [[.31,.80],[.40,.70],[.52,.69],[.65,.74],[.71,.86],[.72,.98],[.35,.99],[.31,.92]]),
}


def verify():
    hashes = frozen_hashes()
    for batch in (PILOT, "20261202_ita_bfs_replay_v5"):
        old = load(RESULTS / "19" / batch / "prediction_freeze.json")
        assert hashes == old["stage2_sha256_before_and_after"]
        assert {p: digest(EXP / "scripts" / p) for p in old["prediction_code_sha256"]} == old["prediction_code_sha256"]
        assert artifacts(batch) == old["prediction_sha256"]
    return hashes


def isolated(writable, rgb=(), donor=False, scoring=False):
    def sub(path):
        return "(subpath " + sb_literal(path) + ")"
    deny_read = [EXP.parent / "TomatoWUR数据集", EXP.parent / "Pheno4D数据集"]
    allowed_data = list(rgb)
    if donor:
        allowed_data += [DATA / "Zenodo/sample_MetashapePRJ_Beef_Steak_5_8_2025",
                         DATA / "Zenodo/Validation_per_scan.csv"]
    protected = [EXP / "scripts", EXP / "configs", EXP / "reference", DATA,
                 EXP.parent / "TomatoWUR数据集", EXP.parent / "Pheno4D数据集"]
    lines = ["(version 1)", "(allow default)", "(deny network*)",
             "(deny file-write* " + " ".join(map(sub, protected)) + ")"]
    for root in (RESULTS, EXP / "logs", EXP / "reports"):
        exceptions = "".join("(require-not " + sub(p) + ")" for p in writable if p.is_relative_to(root))
        lines.append("(deny file-write* (require-all " + sub(root) + exceptions + "))")
    if not scoring:
        deny_read += [EXP / "reference", RESULTS / "11"]
        lines.append("(deny file-read* " + " ".join(map(sub, deny_read)) + ")")
        exceptions = "".join("(require-not " + sub(p) + ")" for p in allowed_data)
        lines.append("(deny file-read* (require-all " + sub(DATA) + exceptions + "))")
    return "\n".join(lines)


def layout():
    return {name: RESULTS / stage / batch for name, stage, batch in (
        ("sam", "08", BATCH + "_sam"), ("masks", "08", BATCH), ("poses", "09", BATCH),
        ("scale", "10", BATCH), ("mvs", "12", BATCH), ("metric", "12", BATCH + "_metric"),
        ("train", "13", BATCH + "_1600"), ("polish", "13", BATCH + "_2600"),
        ("surface", "13", BATCH), ("nodes", "14", BATCH))}


def stage2(recover_dates=()):
    LOG.mkdir(parents=True, exist_ok=True)
    if recover_dates:
        assert verify() == load(LOG / "frozen_before.json")
    else:
        save(LOG / "frozen_before.json", verify())
    cfg = load(EXP / "configs/phase2_bfs_followup.json")
    date_inputs = [f"2025-{d}" for d in ADDED]
    view_rows = [r for r in csv_read(EXP / cfg["stage07"]) if r["plant"] == "BFS"
                 and r["date"] in date_inputs and r["split"] in ("modeling", "holdout")]
    keys = ["plant", "date", "view_id", "rgb_path", "split", "capture_order", "relative_azimuth_deg"]
    if not recover_dates:
        csv_write(LOG / "stage08_view_inputs.csv", [{k: r[k] for k in keys} for r in view_rows], keys)
    cfg["stage07"] = str((LOG / "stage08_view_inputs.csv").relative_to(EXP))
    for d, (box, board) in INPUTS.items():
        cfg["plant_boxes"]["2025-" + d] = box
        cfg["board_polygons"]["2025-" + d] = board
    if not recover_dates:
        save(LOG / "stage08_scan_inputs.json", cfg)
    paths = layout()
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    base = [*paths.values(), LOG]
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    results = {}
    extra = {}
    for day in recover_dates or ADDED:
        iso = "2025-" + day
        scan = "BFS_" + iso
        p = {k: v / scan for k, v in paths.items()}
        cal = p["scale"] / "calibration.json"
        poses = p["poses"] / "poses.json"
        b1 = p["metric"] / "plant_surface_mm.ply"
        b2 = p["surface"] / "b2/gaussian_surface_mm.ply"
        ridges = p["nodes"] / "modeling_ridges.npz"
        p["nodes"].mkdir(exist_ok=bool(recover_dates))
        rgb = set((EXP.parent / r["rgb_path"]).parent for r in view_rows if r["date"] == iso)
        status = results[day] = {"B1": "not_run", "B2": "not_run"}
        failure = "stage08_sam_fail"
        log_path = LOG / f"geometry_{day}.log"
        result_path = LOG / f"geometry_{day}.json"
        if recover_dates:
            # Resume only an actual infrastructure error at the declared calibration input.
            assert load(result_path)["B2"] == "scale_fail"
            assert "PermissionError" in log_path.read_text() and "Validation_per_scan.csv" in log_path.read_text()
            assert poses.is_file() and not cal.exists()
            partial = LOG / "sandbox_denied_calibration_attempt" / scan
            partial.mkdir(parents=True)
            p["scale"].rename(partial / "scale")
            log_path.rename(partial / "geometry.log")
            result_path.rename(partial / "geometry.json")
        with log_path.open("x") as log:
            def run(*argv, raw=(), donor=False):
                log.write("\n" + repr([str(x) for x in argv]) + "\n")
                log.flush()
                subprocess.run(["/usr/bin/sandbox-exec", "-p", isolated(base, raw, donor), *map(str, argv)],
                               cwd=EXP, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
            try:
                if not recover_dates:
                    run(SAM, "-B", "scripts/08_bfs_masks.py", paths["sam"], "--date", iso,
                        "--config", LOG / "stage08_scan_inputs.json", raw=rgb)
                    failure = "pose_fail"
                    run(SFM, "-B", "scripts/09_bfs_sfm.py", p["sam"], p["poses"], "--threads", 3)
                status["modeling_poses"] = sum(x["split"] == "modeling" for x in load(poses)["images"])
                failure = "scale_fail"
                run(SAM, "-B", "scripts/10_bfs_scale.py", p["sam"], p["poses"], p["scale"],
                    "--donor", "results/08/20261202_bfs_pilot/BFS_2025-05-08",
                    "--additional-donor", "results/08/20261202_bfs_pilot/BFS_2025-06-12",
                    "results/09/20261202_bfs_pilot/BFS_2025-06-12/poses.json",
                    "results/10/20261202_bfs_pilot_retry1/BFS_2025-06-12/calibration.json", donor=True)
                status["calibration_status"] = load(cal)["status"]
                if status["calibration_status"] != "independent_nominal_check_pass":
                    raise ValueError(status["calibration_status"])
                failure = "surface_b1_mvs_fail"
                run("/bin/bash", "scripts/12_bfs_mvs.sh", p["sam"], p["poses"], p["mvs"])
                failure = "stage08_refinement_fail"
                # The frozen refinement entry point resolves its experiment root from
                # __file__ and expects the original pilot batch names. Mount its raw
                # per-scan inputs at those names in a new directory via symlinks.
                adapter = LOG / "refinement_inputs" / scan
                local_scripts = adapter / "scripts"
                local_scripts.mkdir(parents=True)
                (adapter / "configs").mkdir()
                (adapter / "configs/phase2_bfs_automatic.json").symlink_to(EXP / "configs/phase2_bfs_automatic.json")
                for name in ("08_bfs_mask_refinement.py", "phase2_geometry.py"):
                    (local_scripts / name).write_bytes((EXP / "scripts" / name).read_bytes())
                if digest(local_scripts / "08_bfs_mask_refinement.py") != digest(EXP / "scripts/08_bfs_mask_refinement.py"):
                    raise ValueError("Refinement source differs")
                for stage, label, key in (("08","20261202_bfs_pilot","sam"), ("09","20261202_bfs_pilot","poses"),
                                          ("10","20261202_bfs_pilot_retry1","scale"), ("12","20261202_bfs_pilot_retry1","mvs")):
                    link = adapter / "results" / stage / label / scan
                    link.parent.mkdir(parents=True)
                    link.symlink_to(p[key], target_is_directory=True)
                run(SAM, "-B", local_scripts / "08_bfs_mask_refinement.py", paths["masks"], "--date", day)
                failure = "surface_b1_metric_fail"
                run(SAM, "-B", "scripts/12_13_bfs_inputs.py", p["masks"], p["poses"], cal, p["mvs"], p["metric"])
                if not b1.stat().st_size:
                    raise ValueError("Empty B1 surface")
                failure = "ridge_cache_fail"
                run(SKEL, "-B", "scripts/14_bfs_rgb_skeleton.py", p["masks"], ridges, "--ridge-cache")
            except Exception:
                status.update(B1=failure, B2=failure)
                traceback.print_exc(file=log)
            else:
                for backend in ("B1", "B2"):
                    try:
                        surface = b1
                        if backend == "B2":
                            failure = "surface_b2_training_1600_fail"
                            run(TJR, "-B", "scripts/13_bfs_gaussians.py", p["metric"], p["train"] / "b2",
                                "--variant", "b2", "--steps", 1600, "--crop-to-foreground", "--monitor-every", 200)
                            failure = "surface_b2_training_2600_fail"
                            run(TJR, "-B", "scripts/13_bfs_gaussians.py", p["metric"], p["polish"] / "b2",
                                "--variant", "b2", "--steps", 2600, "--crop-to-foreground", "--monitor-every", 200,
                                "--resume-from", p["train"] / "b2/checkpoint.pt")
                            status["B2_plateau"] = load(p["polish"] / "b2/summary.json")["monitor_plateau"]
                            failure = "surface_b2_holdout_fail"
                            holdout = p["polish"] / "holdout_inputs"
                            run(SAM, "-B", "scripts/13_bfs_holdout.py", "prepare", p["metric"], p["masks"],
                                poses, cal, holdout)
                            run(TJR, "-B", "scripts/13_bfs_holdout.py", "evaluate", p["polish"] / "b2/checkpoint.pt",
                                holdout, p["polish"] / "b2/holdout_metrics.csv")
                            failure = "surface_b2_fusion_fail"
                            run(SAM, "-B", "scripts/13_bfs_surface.py", p["metric"], p["polish"] / "b2",
                                "--output-dir", p["surface"] / "b2", "--voxel-mm", ".45", "--min-alpha", ".50")
                            surface = b2
                        failure = "candidate_extraction_fail"
                        run(SAM, "-B", "scripts/14_bfs_automatic_junctions.py", surface, poses, cal, p["masks"],
                            p["nodes"] / (backend.lower() + "_attachment"), "--medial-petiole", ridges)
                    except Exception:
                        status[backend] = failure
                        traceback.print_exc(file=log)
                    else:
                        status[backend] = "pass"
        print(day, status, flush=True)
        record = dict(B1=b1, B2=b2, modeling_ridge_cache=ridges, masks=p["masks"] / "plant_masks",
                      poses=poses, calibration=cal, B1_candidates=p["nodes"] / "b1_attachment",
                      B2_candidates=p["nodes"] / "b2_attachment")
        extra[day] = {k: str(v.relative_to(EXP)) for k, v in record.items()}
        save(LOG / f"geometry_{day}.json", status)
    if not recover_dates:
        save(LOG / "stage2_initial_attempt_outcomes.json", results)
        save(LOG / "scan_manifest.json", dict(plant="BFS", year=2025, scan_inputs=extra))
    else:
        save(LOG / f"recovered_{recover_dates[0]}.json", results)
    assert verify() == load(LOG / "frozen_before.json")


def recover_missing_holdout(day):
    """Complete the frozen holdout and retry export after the CSV-copy error."""
    assert verify() == load(LOG / "frozen_before.json")
    scan = "BFS_2025-" + day
    paths = layout()
    p = {k: v / scan for k, v in paths.items()}
    source = p["polish"] / "b2"
    holdout = p["polish"] / "holdout_inputs"
    surface = p["surface"] / "b2"
    outcome = LOG / f"geometry_{day}.json"
    status = load(outcome)
    assert status["B2"] == "surface_b2_fusion_fail"
    assert "FileNotFoundError" in (LOG / f"geometry_{day}.log").read_text()
    assert (surface / "gaussian_surface_mm.ply").is_file() and not (surface / "surface_summary.json").exists()
    assert not (source / "holdout_metrics.csv").exists()
    original_surface = digest(surface / "gaussian_surface_mm.ply")
    archive = LOG / "surface_missing_holdout_export" / scan
    archive.mkdir(parents=True)
    surface.rename(archive / "b2")
    outcome.rename(archive / "geometry.json")
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    with (LOG / f"complete_holdout_{day}.log").open("x") as log:
        def run(*argv):
            log.write(repr([str(x) for x in argv]) + "\n")
            log.flush()
            subprocess.run(["/usr/bin/sandbox-exec", "-p", isolated([*paths.values(), LOG]), *map(str, argv)],
                           cwd=EXP, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            run(SAM, "-B", "scripts/13_bfs_holdout.py", "prepare", p["metric"], p["masks"],
                p["poses"] / "poses.json", p["scale"] / "calibration.json", holdout)
            run(TJR, "-B", "scripts/13_bfs_holdout.py", "evaluate", source / "checkpoint.pt",
                holdout, source / "holdout_metrics.csv")
            run(SAM, "-B", "scripts/13_bfs_surface.py", p["metric"], source,
                "--output-dir", surface, "--voxel-mm", ".45", "--min-alpha", ".50")
            assert digest(surface / "gaussian_surface_mm.ply") == original_surface
            status["B2_fusion_ply_reproduced_sha256"] = original_surface
            status["B2"] = "candidate_extraction_fail"
            run(SAM, "-B", "scripts/14_bfs_automatic_junctions.py", surface / "gaussian_surface_mm.ply",
                p["poses"] / "poses.json", p["scale"] / "calibration.json", p["masks"],
                p["nodes"] / "b2_attachment", "--medial-petiole", p["nodes"] / "modeling_ridges.npz")
        except Exception:
            traceback.print_exc(file=log)
        else:
            status["B2"] = "pass"
    save(outcome, status)
    assert verify() == load(LOG / "frozen_before.json")
    print(day, status, flush=True)


def stage3(backend_only=None):
    status = {}
    for d in ADDED:
        final = LOG / f"geometry_{d}.json"
        if final.exists():
            status[d] = load(final)
        else:
            b1 = layout()["nodes"] / ("BFS_2025-" + d) / "b1_attachment/summary.json"
            if backend_only != "B1" or not b1.is_file():
                raise RuntimeError(f"Geometry status pending for {d}")
            status[d] = {"B1": "pass"}
    hashes = verify()
    old = load(RESULTS / "19" / PILOT / "prediction_freeze.json")
    gap = ["06-12", "06-17", "06-20"]
    withheld = "BFS_2025-06-17"
    probes = {"regular": probe(False, withheld), "whole_scan_gap": probe(True, withheld)}
    for whole in (False, True):
        for backend in ([backend_only] if backend_only else ["B2", "B1"]):
            valid_runs = [[]]
            for day in DAYS:
                if day not in status or status[day][backend] == "pass":
                    valid_runs[-1].append(day)
                elif valid_runs[-1]:
                    valid_runs.append([])
            batches = [(BATCH + ("_whole_gap" if whole else ""), [gap[0], gap[-1]] if whole else valid_runs[0])]
            if not whole:
                batches.extend((BATCH + f"_from_{r[0]}", r) for r in valid_runs[1:] if len(r) > 1)
            for batch, dates in batches:
                date_record = LOG / f"{batch}_{backend}_dates.json"
                if date_record.exists():
                    assert load(date_record) == dates
                    continue
                cli = ["--batch", batch, "--backend", backend, "--dates", *dates,
                       "--scan-manifest", LOG / "scan_manifest.json"]
                for stage, script in SCRIPTS.items():
                    flags = ["--gap-dates", *gap] if stage == 19 and set(gap) <= set(dates) else []
                    if stage == 19 and whole:
                        flags = ["--gap-dates", *gap, "--whole-scan-gap"]
                    print(batch, backend, stage, dates, flush=True)
                    execute(whole, EXP / "scripts" / script, *cli, *flags, withheld_scan=withheld)
                if not whole:
                    scoring = [RESULTS / "20" / batch]
                    scoring[0].mkdir(parents=True, exist_ok=True)
                    # The first segment includes the frozen pilot whole-gap inputs.
                    # Its scoring is performed after the whole-scan run is sealed.
                save(date_record, dates)
    if backend_only:
        assert verify() == hashes
        return
    save(LOG / "stage2_outcomes.json", status)
    batches = sorted({p.name.rsplit("_", 2)[0] for p in LOG.glob(f"{BATCH}*_dates.json")
                      if "_whole_gap_" not in p.name})
    for batch in batches:
        save(RESULTS / "19" / batch / "prediction_freeze.json",
             dict(stage2_sha256_before_and_after=hashes, blocked_open_probes=probes,
                  prediction_sha256=artifacts(batch), prediction_code_sha256=old["prediction_code_sha256"],
                  withheld_scan=withheld, replay=None))
        for backend in ("B2", "B1"):
            dayfile = LOG / f"{batch}_{backend}_dates.json"
            if not dayfile.exists():
                continue
            dates = load(dayfile)
            subprocess.run(["/usr/bin/sandbox-exec", "-p", isolated([RESULTS / "20" / batch], scoring=True),
                            sys.executable, "-B", "scripts/20_ita_scoring.py", "--batch", batch,
                            "--backend", backend, "--dates", *dates], cwd=EXP, check=True)
    assert verify() == hashes


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["geometry", "tracking", "finish-holdout-export", "verify"])
    cli.add_argument("--recover-sandbox-input", nargs="+", choices=ADDED)
    cli.add_argument("--day", choices=ADDED)
    cli.add_argument("--predict-only-backend", choices=["B1", "B2"])
    args = cli.parse_args()
    if args.mode == "geometry":
        stage2(args.recover_sandbox_input)
    elif args.mode == "tracking":
        stage3(args.predict_only_backend)
    elif args.mode == "finish-holdout-export":
        recover_missing_holdout(args.day)
    else:
        verify()
