"""Run audited BFS-only mask, surface, and attachment refinement."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess

import run_bfs_phase2_v7 as old
import run_bfs_phase2_v7_1 as prior

EXP, ROOT, SAM, SKEL = old.EXP, old.ROOT, old.SAM, old.SKEL
V7, V71 = old.BATCH, prior.BATCH
DAYS, FORMAL = prior.DAYS, old.ASSESSMENT_DAYS
BATCH = "20261203_bfs_phase2_full11_v7_2"
LOG = EXP / "logs" / BATCH
REPORT = EXP / "reports/第二阶段BFS_v7_2主茎与节位收口报告_20261203.md"
load, save, digest = old.load, old.save, prior.digest
BLIND = r"/(BBH|CH|BIG_BOY_HYBRID|CHERRY)([_. /-]|$)"


def out(stage, scan=""):
    return ROOT / f"{stage:02}" / BATCH / scan


def paths(day):
    p = old.paths(day)
    scan = p["nodes"].name
    p["masks"] = out(8, scan)
    p["nodes"] = out(14, scan)
    if (out(12, scan) / "plant_surface_mm.ply").is_file():
        p["metric"] = out(12, scan)
    if (out(13, scan) / "b2/gaussian_surface_mm.ply").is_file():
        p["gauss"] = out(13, scan)
    return p


def profile(middle=None, scoring=False):
    sub = old.sub
    value = old.profile(whole_middle=middle, scoring=scoring).replace(V7, BATCH)
    value += '\n(deny file-read* (regex #"/CH$" #"/CH[.]" #"/CH-" #"/CH "))' 
    workspace = EXP.parent
    writable = [out(s) for s in ((15,) if scoring else (8, 12, 13, 14, 15))] + [LOG]
    value += "\n(deny file-write* (require-all " + sub(workspace) + " ".join(
        "(require-not " + sub(p) + ")" for p in writable
    ) + "))"
    if scoring:
        target = out(15)
        immutable = [target / "prediction_freeze.json", target / "pilot_prediction_sha256.json"]
        for b in ("b1", "b2"):
            immutable.extend(target / b / f for f in (
                "whole_scan_gap_checkpoint.json", "whole_scan_gap_inputs.json", "whole_scan_gap_predictions.csv",
                "automatic_associations.csv", "organ_level_gap_checkpoint.json", "organ_level_gap_predictions.json",
                "prediction_manifest.json"))
        value += "\n(deny file-write* " + " ".join(map(sub, immutable)) + ")"
        data = workspace / "TomatoPGT数据集"
        bfs = data / "Mendeley/TomatoPGT A 3D point cloud dataset of tomato plant/TomatoPGT_v1.0/BEEF_STEAK"
        value += f"\n(deny file-read* (require-all {sub(data)} (require-not {sub(bfs)})))"
    else:
        value += "\n(deny file-read* (require-all " + sub(ROOT / "15") + " (require-not " + sub(out(15)) + ")))"
        value += "\n(deny file-read* " + " ".join(sub(ROOT / f"{s:02}") for s in range(16,22)) + ")"
    return value


def run(log, script, *args, middle=None, scoring=False, python=SAM):
    argv = list(map(str, (python, "-B", EXP / "scripts" / script, *args)))
    print(argv, file=log, flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    subprocess.run(["/usr/bin/sandbox-exec", "-p", profile(middle, scoring), *argv],
                   cwd=EXP, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def protected_entries():
    # Use the existing BFS stage-2 scope and historical model-side paths. Do not
    # traverse other specimens or inspect combined reference/phase-3 payloads.
    entries = set(prior.reuse_inventory())
    for batch in (V7, V71):
        for folder in [ROOT / f"{stage:02}" / batch for stage in range(8, 16)] + [EXP / "logs" / batch]:
            if not folder.is_dir():
                continue
            for root, dirs, files in os.walk(folder, followlinks=False):
                for name in dirs + files:
                    p = Path(root) / name
                    if p.is_symlink() or (name in files and name != ".DS_Store"):
                        entries.add(p)
    entries.update((EXP / "scripts").glob("*_v7_1.py"))
    entries.update(p for p in (EXP / "scripts").glob("*.py") if not p.stem.endswith("_v7_2"))
    entries.update((EXP / "configs").glob("*.json"))
    entries.add(prior.REPORT)
    # Historical manifest is path metadata. Only explicitly BFS model files
    # and shared phase-1 code/configuration are inspected before freeze.
    baseline = load(EXP / "logs" / V7 / "protected_before.json")
    for name, state in baseline.items():
        p = Path(name)
        if p.parts[0] == "results" and p.parts[1] in ("08", "09", "10", "12", "13", "14") and (
            "sha256" in state or "link" in state
        ) and any(part.startswith("BFS_") for part in p.parts) and not re.search(BLIND, name):
            entries.add(EXP / p)
    for day in DAYS:
        p = old.paths(day)
        for key in ("sam", "baseline"):
            fold = p[key]
            entries.add(fold / "quality.csv")
            entries.update((fold / "plant_masks").glob("*.png"))
            entries.update(f.resolve() for f in (fold / "images").iterdir() if f.is_file())
        entries.add(p["mvs"] / "dense.ply")
        fit = p["gauss"] / "fit2600"
        entries.add((fit / "checkpoint.pt").resolve())
        entries.update(f.resolve() for f in (fit / "modeling_renders").glob("*.npz"))
    return sorted(entries)


def inventory():
    def record(p):
        key = str(p.relative_to(EXP))
        if p.is_symlink():
            link = os.readlink(p)
            return key, dict(link=link, sha256=hashlib.sha256(link.encode()).hexdigest())
        return key, dict(sha256=digest(p))
    with ThreadPoolExecutor(6) as pool:
        return dict(pool.map(record, protected_entries()))


def protect(verify):
    LOG.mkdir(exist_ok=True, parents=True)
    target = LOG / "protected_before.json"
    actual = inventory()
    if not verify:
        baseline = load(EXP / "logs" / V71 / "protected_before.json")
        assert all(actual.get(k) == v for k, v in baseline.items()), "v7 historical digest mismatch"
        freeze = load(ROOT / "15" / V71 / "prediction_freeze.json")
        assert all(actual.get(k, {}).get("sha256") == v for k, v in freeze["files"].items()
                   if "link" not in actual.get(k, {})), "v7.1 frozen prediction mismatch"
        save(target, actual)
    else:
        before = load(target)
        diffs = dict(missing=sorted(before.keys() - actual.keys()), extra=sorted(actual.keys() - before.keys()),
                     modified=sorted(k for k in before.keys() & actual.keys() if before[k] != actual[k]))
        save(LOG / "protected_verification.json", dict(**diffs, entries=len(actual),
             file_sha256=sum("link" not in v for v in actual.values()),
             symlink_sha256=sum("link" in v for v in actual.values())))
        assert not any(diffs.values()), diffs
    print("protected", len(actual), flush=True)


def prepare(day):
    p = old.paths(day)
    scan = p["nodes"].name
    masks, nodes = out(8, scan), out(14, scan)
    with (LOG / f"prepare_{day}.log").open("a") as log:
        if not (masks / "quality.csv").is_file():
            run(log, "08_bfs_mask_refinement_v7_2.py", p["sam"], p["baseline"], p["poses"], p["cal"],
                p["mvs"] / "dense.ply", p["nodes"] / "b1_attachment/sections.csv", masks)
        if not (nodes / "ridges.npz").is_file():
            run(log, "14_bfs_rgb_skeleton_v7_2.py", masks, nodes / "ridges.npz", "--ridge-cache", python=SKEL)
        metric, gauss = out(12, scan), out(13, scan)
        with (masks / "quality.csv").open() as stream:
            added = sum(int(r["basal_added_px"]) for r in csv.DictReader(stream) if r["split"] == "modeling")
        if added and not (gauss / "b2/surface_summary.json").is_file():
            run(log, "13_bfs_surface_v7_2.py", p["metric"], p["gauss"] / "fit2600", masks,
                p["poses"], p["cal"], metric, gauss / "b2")
    print("ready", day, "modeling basal pixels", added, flush=True)


def candidate(day):
    p = paths(day)
    scan = p["nodes"].name
    with (LOG / f"candidates_{day}.log").open("a") as log:
        for branch, surface in (("b1", p["metric"] / "plant_surface_mm.ply"),
                                ("b2", p["gauss"] / "b2/gaussian_surface_mm.ply")):
            target = out(14, scan) / f"{branch}_attachment"
            if not (target / "summary.json").is_file():
                previous = old.paths(day)
                exposed = ()
                if p["metric"] == out(12, scan):
                    exposed = ("--exposed-axis-masks", previous["masks"], "--exposed-axis-seed",
                               previous["nodes"] / f"{branch}_attachment/sections.csv")
                run(log, "14_bfs_automatic_junctions_v7_2.py", surface, p["poses"], p["cal"], p["masks"],
                    p["nodes"] / "ridges.npz", target, *exposed)
    print("candidates", day, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("protect", "verify", "prepare", "extract"))
    parser.add_argument("days", nargs="*")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.action in ("protect", "verify"):
        protect(args.action == "verify")
        return
    assert (LOG / "protected_before.json").is_file()
    assert not (out(15) / "prediction_freeze.json").exists()
    dates = args.days or DAYS
    if not set(dates) <= set(DAYS):
        parser.error("Only the 11 registered BFS dates are allowed")
    failure = []
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(prepare if args.action == "prepare" else candidate, day): day for day in dates}
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as error:
                failure.append(jobs[job])
                print(jobs[job], repr(error), flush=True)
    if failure:
        raise SystemExit(f"Failed BFS dates: {failure}")


if __name__ == "__main__":
    main()
