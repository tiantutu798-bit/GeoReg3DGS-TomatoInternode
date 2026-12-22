"""Run the two pilot geometries, including a separately sandboxed whole-scan gap."""
import argparse
from datetime import date
import re
import subprocess
import sys

from ita_common import DATES, EXP, FREEZE, GATE, RESULTS, digest, frozen_hashes, load, save

BLOCKED_READ_ROOTS = (EXP / "reference", RESULTS / "11", EXP.parent / "TomatoPGT数据集",
                      EXP.parent / "TomatoWUR数据集", EXP.parent / "Pheno4D数据集")

SCRIPTS = {16: "16_ita_alignment_and_candidates.py", 17: "17_ita_baselines.py",
           18: "18_ita_joint_milp.py", 19: "19_ita_multiday_recovery.py"}


def sb_literal(s):
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def profile(whole=False, withheld_scan=None):
    protected = {EXP / "reference", EXP / "configs"} | {
        RESULTS / name for i in range(1, 16) for name in (str(i), f"{i:02d}")}
    stage2_scripts = sorted(load(FREEZE)["script_sha256"])
    writes = [f"(subpath {sb_literal(p)})" for p in sorted(protected)]
    writes.extend(f"(literal {sb_literal(EXP / name)})" for name in stage2_scripts)
    policies = ["(version 1)", "(allow default)", "(deny network*)",
                "(deny file-read* " + " ".join(f"(subpath {sb_literal(p)})" for p in BLOCKED_READ_ROOTS) + ")",
                "(deny file-write* " + " ".join(writes) + ")"]
    if whole:
        if not withheld_scan or not re.fullmatch(r"[A-Z]+_\d{4}-\d{2}-\d{2}", withheld_scan):
            raise ValueError("Invalid withheld scan identifier")
        policies.append(f'(deny file-read* (regex #"(^|/)[^/]*{withheld_scan}[^/]*(/|$)"))')
    return "\n".join(policies)


def execute(whole, *cmd, withheld_scan=None):
    subprocess.run(["/usr/bin/sandbox-exec", "-p", profile(whole, withheld_scan), sys.executable,
                    "-B", *map(str, cmd)], cwd=EXP, check=True)


def probe(whole, withheld_scan):
    roots = list(BLOCKED_READ_ROOTS)
    if whole:
        stage14 = load(FREEZE)["results_directories"]["stage14_v5"]
        roots.append(EXP / stage14 / withheld_scan / "b2_attachment")
    files = [next(p for p in root.rglob("*") if p.is_file() and not p.name.startswith(".")) for root in roots]
    # The files exist; the interpreter must receive a permission error on an actual open.
    execute(whole, "-c", """
import sys
from pathlib import Path
assert Path(sys.argv[1]).read_bytes()
for p in sys.argv[2:]:
    try:
        with open(p, 'rb') as f:
            f.read(1)
    except PermissionError:
        continue
    raise SystemExit(f'Expected EPERM but read succeeded: {p}')
""", FREEZE, *files, withheld_scan=withheld_scan)
    return [str(p.relative_to(EXP.parent)) for p in files]


def artifacts(batch):
    result = {}
    for stage in SCRIPTS:
        for name in (batch, batch + "_whole_gap"):
            root = RESULTS / str(stage) / name
            if root.exists():
                result.update({str(p.relative_to(RESULTS)).replace(f"/{name}/", "/<batch>_whole_gap/"
                               if name.endswith("_whole_gap") else "/<batch>/"): digest(p)
                               for p in root.rglob("*") if p.is_file() and p.name != "prediction_freeze.json"})
    return result


def stable(mapping):
    return {k: v for k, v in mapping.items()
            if not k.endswith(("/solver_audit.json", "/runtime.json"))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", default="20261202_ita_bfs_pilot_v5")
    p.add_argument("--compare-to")
    p.add_argument("--gap-dates", nargs=3, metavar="MM-DD", default=load(FREEZE)["base_config"]["values"]["recovery_dates"])
    args = p.parse_args()
    if not args.batch or "/" in args.batch or args.batch in (".", ".."):
        p.error("Invalid batch name")
    audit = RESULTS / "19" / args.batch / "prediction_freeze.json"
    hashes_before = frozen_hashes()
    assert load(GATE)["primary_measurement_geometry"]["branch"] == "B2"
    iso = [date.fromisoformat(f"2025-{day}") for day in args.gap_dates]
    if iso != sorted(set(iso)) or not set(args.gap_dates) <= set(DATES):
        p.error("Gap dates must be ascending dates in the frozen pilot series")
    withheld_scan = f"BFS_{iso[1]}"
    source_files = [*SCRIPTS.values(), "ita_common.py", "ita_anchors.py", "ita_registration.py",
                    "run_ita_pilot_predictions.py"]
    fingerprints = {name: digest(EXP / "scripts" / name) for name in source_files}
    probes = {mode: probe(whole, withheld_scan) for mode, whole in
              (("regular", False), ("whole_scan_gap", True))}
    for whole in (False, True):
        for backend in ("B2", "B1"):
            dates = [args.gap_dates[0], args.gap_dates[-1]] if whole else DATES
            batch = args.batch + "_whole_gap" if whole else args.batch
            cli = ["--batch", batch, "--backend", backend, "--dates", *dates]
            stages = (16, 17, 18, 19)
            for stage in stages:
                extra = ["--gap-dates", *args.gap_dates] if stage == 19 else []
                if stage == 19 and whole:
                    extra.append("--whole-scan-gap")
                print(f"{batch} {backend} stage {stage}", flush=True)
                execute(whole, EXP / "scripts" / SCRIPTS[stage], *cli, *extra, withheld_scan=withheld_scan)
    assert frozen_hashes() == hashes_before
    assert fingerprints == {name: digest(EXP / "scripts" / name) for name in source_files}
    actual = artifacts(args.batch)
    replay = None
    if args.compare_to:
        manifest = load(RESULTS / "19" / args.compare_to / "prediction_freeze.json")
        assert manifest["prediction_code_sha256"] == fingerprints
        baseline = manifest["prediction_sha256"]
        filtered = stable(actual)
        if filtered != stable(baseline):
            expected = stable(baseline)
            raise ValueError(f"Prediction replay differed: {[k for k in filtered if filtered[k] != expected.get(k)]}")
        replay = dict(original_batch=args.compare_to, byte_identical_prediction_files=len(filtered),
                      elapsed_time_audit_files_excluded=len(actual) - len(filtered))
    save(audit, dict(stage2_sha256_before_and_after=hashes_before, blocked_open_probes=probes,
                     prediction_sha256=actual, prediction_code_sha256=fingerprints,
                     withheld_scan=withheld_scan, replay=replay))


if __name__ == "__main__":
    main()
