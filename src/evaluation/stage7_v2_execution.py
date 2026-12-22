"""Stage 7 v2 custody, preregistration, execution and independent resource ledger."""
import argparse
import errno
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from time import monotonic

from stage7_execution import (
    AUTHORITY, CONFIG, PHENO, PROJECT, ROOT, WUR, fingerprint, metadata, now, put,
    read, rows, sha, swap_bytes, table, used_swap,
)

BATCH = "20261210_stage7_external_eval_stats_v2"
V1 = "20261210_stage7_external_eval_stats_v1"
LOG = ROOT / "logs" / BATCH
V1LOG = ROOT / "logs" / V1
BASE = LOG / "protected_baseline_stage7_v2.json"
PROTOCOL = CONFIG / "stage7_v2_protocol.json"
ADAPTER = CONFIG / "stage7_v2_e5cd_laser_adapter.json"
FROZEN = CONFIG / "stage5_pcc_preregistration_20261207_v4.json"
SAM = Path("<USER_HOME>/Documents/开发工具/SAM2.1前景提取/运行环境/bin/python")
ITEMS = (41, 42, 43, "43A", 44, 45, 46)
EXCLUDED = ("**/.DS_Store", "**/.~*", "**/~$*")
PINNED = {
    **AUTHORITY,
    "configs/stage7_protocol_v1.json": "ab6822200f1ed3add1f1eeb0dcf4d285ad1b2bbe7aab35e125887624cd2ec5cc",
    "configs/stage7_e5a_predictions_sealed_v1.json": "d358754b8a208ee3f8c0d0d9f2375d3537db2b4139ca2e582a40d809e3d091f5",
    "configs/stage7_e5b_predictions_sealed_v1.json": "9629aa0d3fbb4b49325d037ed9e313a883c092c69cb2a9785661a1a2061fb1e3",
    "configs/stage7_e5cd_predictions_sealed_v1.json": "5382532982bd27b5991918cac84e531ca05127224eadc13fa7d8485db190285b",
    "configs/stage7_e5cd_laser_adapter_v1.json": "ad7fbf6f21ec6d1fef0b08448e6fe0dff070fd3ae543f7e08488f1bd3d5bf309",
    f"logs/{V1}/continuation/final_sha256_stage7_continuation.json": "c10a7c61abdc27f613860cf0b02e86ce6b91461895582e54f9f30ea1df2e2071",
    f"logs/{V1}/continuation/protected_diff_stage7_continuation.json": "a3ab9e0c9ed346bc1dcfbf6368e3a09824f0ac78196740085b090596492e4346",
}


def out(item, batch=BATCH):
    return ROOT / "results" / str(item) / batch


def ref(item):
    return ROOT / "reference" / str(item) / V1


def output(key):
    return (
        key.startswith(f"实验/logs/{BATCH}/") or
        any(key.startswith(f"实验/results/{item}/{BATCH}/") for item in ITEMS) or
        re.fullmatch(r"实验/(scripts/stage7_v2_[^/]+\.py|configs/stage7_v2_[^/]+|reports/第七阶段_v2_[^/]*20261210\.md)", key)
        is not None
    )


def paths():
    for folder, dirs, names in os.walk(PROJECT, followlinks=False):
        parent = Path(folder)
        for name in names + [n for n in dirs if (parent / n).is_symlink()]:
            if name == ".DS_Store" or name.startswith((".~", "~$")):
                continue
            path = parent / name
            yield path.relative_to(PROJECT).as_posix(), path


def verify_upstream():
    checks = {}
    for key, expected in PINNED.items():
        path = ROOT / key
        actual = sha(path) if path.is_file() else None
        checks[key] = dict(expected=expected, actual=actual, match=actual == expected)
    if not all(record["match"] for record in checks.values()):
        put(LOG / "hard_stop_authority_sha256.json", dict(at=now(), checks=checks))
        raise RuntimeError("Pinned upstream SHA-256 disagreement")
    return checks


def baseline():
    started = now()
    upstream = verify_upstream()
    previous = read(V1LOG / "protected_baseline_stage7.json")["historical"]
    continued = read(V1LOG / "continuation/protected_diff_stage7_continuation.json")
    manifests = [(V1LOG / "final_sha256_stage7.json", "files", False),
                 (V1LOG / "continuation/final_sha256_stage7_continuation.json", "sha256_files", False)]
    manifests += [(CONFIG / f"stage7_{arm}_predictions_sealed_v1.json", "files", True)
                  for arm in ("e5a", "e5b", "e5cd")]
    historical, cache = {}, {}
    for key, path in sorted(paths()):
        if not output(key):
            historical[key] = fingerprint(path, cache)
    mismatch = [key for key, record in previous.items()
                if not Path(key).name.startswith((".~", "~$")) and Path(key).name != ".DS_Store"
                and historical.get(key) != record]
    manifest_checks = {}
    for path, field, locked in manifests:
        entries = read(path)[field]
        failed = []
        for old_key, expected in entries.items():
            key = old_key if old_key.startswith("实验/") else "实验/" + old_key
            actual = historical.get(key, {})
            if actual.get("sha256") != expected or (locked and actual.get("mode") != 0o444):
                failed.append(key)
        manifest_checks[path.relative_to(PROJECT).as_posix()] = dict(count=len(entries), failed=failed)
    if not continued["passed"] or mismatch or any(v["failed"] for v in manifest_checks.values()):
        put(LOG / "hard_stop_historical_custody.json", dict(at=now(), prior_mismatch=mismatch,
            continued_passed=continued["passed"], manifests=manifest_checks))
        raise RuntimeError("Protected historical baseline differs from the v1 custody records")
    inherited = [key for key, row in historical.items() if row["kind"] == "file" and not row["size"]]
    put(BASE, dict(batch=BATCH, started_at=started, completed_at=now(), exclusions=EXCLUDED,
                   upstream=upstream, original_v1_manifests=manifest_checks, historical=historical,
                   carried_empty_files=inherited,
                   empty_files_scope="new v2 files; historical zero-byte files remain individually protected"))
    print(f"Protected {len(historical)} entries ({len(inherited)} inherited zero-byte files); SHA-256 {sha(BASE)}",
          flush=True)


def locked(path):
    return path.is_file() and stat.S_IMODE(path.stat().st_mode) == 0o444


def verify_protocol():
    if not all(locked(p) for p in (BASE, PROTOCOL, ADAPTER)):
        raise RuntimeError("Protected baseline, protocol and laser adapter must be locked at 0444")
    verify_upstream()
    protocol = read(PROTOCOL)
    for path, field in [(BASE, "baseline_sha256"), (ADAPTER, "laser_adapter_sha256"), (FROZEN, "pcc_sha256")]:
        if sha(path) != protocol[field]:
            raise RuntimeError(f"Preregistered dependency changed: {path}")
    return protocol


def integrity():
    old = read(BASE)["historical"]
    current = dict(paths())
    cache, modified = {}, {}
    for key in sorted(old.keys() & current.keys()):
        actual = fingerprint(current[key], cache)
        if actual != old[key]:
            modified[key] = {k: [old[key].get(k), value] for k, value in actual.items() if old[key].get(k) != value}
    added = sorted(current.keys() - old.keys())
    empty = [key for key in added if current[key].is_file() and not current[key].stat().st_size]
    receipt = dict(missing=sorted(old.keys() - current.keys()), modified=modified,
                   unauthorized_added=[key for key in added if not output(key)], empty_files=empty)
    passed = not any(receipt.values())
    receipt.update(at=now(), passed=passed, historical_count=len(old), added_count=len(added),
                   inherited_empty_count=len(read(BASE)["carried_empty_files"]), baseline_sha256=sha(BASE))
    diff = LOG / "protected_diff_stage7_v2.json"
    put(diff, receipt)
    if passed:
        from stage7_v2_closeout import report
        report(receipt)
    final_paths = dict(paths())
    late = sorted(key for key in final_paths.keys() - current.keys() if not output(key))
    late_missing = sorted(current.keys() - final_paths.keys())
    late_changed = []
    if passed:
        for key, prior in old.items():
            if key in final_paths and any(prior[k] != value for k, value in metadata(final_paths[key]).items()):
                late_changed.append(key)
    if late or late_missing or late_changed:
        put(LOG / "hard_stop_late_path_changes.json", dict(at=now(), added=late, missing=late_missing, modified=late_changed))
        passed = False
    artifacts = {key: fingerprint(file, cache)["sha256"] for key, file in final_paths.items()
                 if key not in old and output(key)}
    trailing_empty = [key for key in artifacts if not final_paths[key].lstat().st_size]
    if trailing_empty:
        put(LOG / "hard_stop_late_empty_files.json", dict(at=now(), empty_files=trailing_empty))
        passed = False
    put(LOG / "final_sha256_stage7_v2.json", dict(batch=BATCH, at=now(), status="verified" if passed else "hard_stop",
                                               file_count=len(artifacts), files=artifacts))

    return passed


def manifest_path(arm):
    return CONFIG / f"stage7_v2_{arm}_predictions_sealed.json"


def seal(arm, files):
    verify_protocol()
    path = manifest_path(arm)
    digests = {}
    for file in sorted(files):
        if not output(file.relative_to(PROJECT).as_posix()) or not file.is_file() or not file.stat().st_size:
            raise RuntimeError(f"Invalid file for prediction sealing: {file}")
        file.chmod(0o444)
        digests[file.relative_to(ROOT).as_posix()] = sha(file)
    if not digests:
        raise RuntimeError("Cannot seal an empty prediction manifest")
    put(path, dict(batch=BATCH, sealed_at=now(), protocol_sha256=sha(PROTOCOL),
                   adapter_sha256=sha(ADAPTER) if arm == "e5cd" else None, files=digests))
    return path


def verify_seal(arm):
    path = manifest_path(arm)
    if not locked(path):
        raise RuntimeError(f"Prediction seal is absent or unlocked: {path}")
    manifest = read(path)
    if manifest["batch"] != BATCH or manifest["protocol_sha256"] != sha(PROTOCOL) or not manifest["files"]:
        raise RuntimeError(f"Invalid prediction manifest: {path}")
    if arm == "e5cd" and manifest["adapter_sha256"] != sha(ADAPTER):
        raise RuntimeError("Laser adapter seal does not match")
    for key, expected in manifest["files"].items():
        file = ROOT / key
        if not locked(file) or sha(file) != expected:
            raise RuntimeError(f"Prediction custody failed: {file}")
    return path, manifest


def atom(path, kind="subpath"):
    return f"({kind} {json.dumps(str(path.resolve()), ensure_ascii=False)})"


def profile(writable, blocked, readable):
    def exclusion(paths):
        return " ".join(f"(require-not {atom(path)})" for path in paths)

    return "\n".join((
        "(version 1)", "(allow default)", "(deny network*)",
        f'(deny file-write* (require-all {exclusion(writable)} (require-not (literal "/dev/null"))))',
        *(f"(deny file-read* (require-all {atom(path)} {exclusion(readable)}))" for path in blocked),
    ))


def probe_run(receipt, options, command):
    checks = {}
    for spec in options:
        path = Path(spec["path"])
        try:
            if spec["op"] == "list":
                os.listdir(path)
            else:
                fd = os.open(path, os.O_WRONLY if spec["op"] == "write" else os.O_RDONLY)
                os.close(fd)
        except OSError as exc:
            result = errno.errorcode.get(exc.errno, str(exc.errno))
        else:
            result = "accessible"
        checks[f"{spec['op']}:{path.relative_to(PROJECT)}"] = result
    put(receipt, dict(at=now(), checks=checks, passed=bool(checks) and all(v == "EPERM" for v in checks.values())))
    if not checks or any(v != "EPERM" for v in checks.values()):
        raise RuntimeError("Kernel probe did not return EPERM")
    os.execv(command[0], command)


def found_bytes():
    return sum(path.lstat().st_blocks * 512 for home in [LOG, *(out(i) for i in ITEMS)]
               for path in home.rglob("*") if path.is_file())


def measured(tag, script, arguments, *, writable, readable=(), extra_denied=(), scoring=False):
    verify_protocol()
    scratch = LOG / "workers" / tag
    scratch.mkdir(parents=True, exist_ok=False)
    for path in writable:
        if not output((path / "check").relative_to(PROJECT).as_posix()):
            raise RuntimeError(f"Invalid writable path: {path}")
        path.mkdir(parents=True, exist_ok=True)
    blocked = [ROOT / name for name in ("reference", "reports", "checkpoints")]
    # Octave resolves its cwd by walking ancestor directories. Block historical
    # sibling batches instead of the results/logs ancestors of the worker cwd.
    blocked.extend(p for p in (ROOT / "logs").iterdir() if p.name != BATCH)
    blocked.extend(p for item in (ROOT / "results").iterdir() if item.is_dir()
                   for p in item.iterdir() if p.name != BATCH)
    blocked.extend(out(item) / "unblinded" for item in (41, 42, 43))
    blocked.extend((WUR.parent, PHENO.parent, PROJECT / "TomatoPGT数据集"))
    # Only designated clean caches, resource scratch, or sealed score inputs may be read.
    probes = [dict(path=str(p), op="read") for p in (WUR, PHENO)]
    authority = CONFIG / "stage6_closeout_protocol_v3.json"
    probes += [dict(path=str(authority), op="write")]
    deny_ref = (ROOT / "reference/03", ROOT / "reference/04",
                ROOT / "reference/41", ROOT / "reference/42", ROOT / "reference/43")
    if not scoring:
        probes += [dict(path=str(p), op="list") for p in deny_ref]
    probes += [dict(path=str(p), op="list") for p in extra_denied]
    san = profile((scratch, *writable), blocked, (scratch, *readable, *writable))
    (scratch / "profile.sb").write_text(san, encoding="utf-8")
    source = ROOT / "scripts" / script
    put(scratch / "code_sha256.json", dict(path=str(source), sha256=sha(source)))
    receipt = scratch / "sandbox_probe.json"
    command = [str(SAM), "-B", str(source), *map(str, arguments)]
    wrapper = ["/usr/bin/time", "-l", "/usr/bin/sandbox-exec", "-f", str(scratch / "profile.sb"),
               sys.executable, "-B", __file__, "probe-run", str(receipt), json.dumps(probes), *command]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "TMPDIR": str(scratch), "MPLCONFIGDIR": str(scratch),
           "XDG_CACHE_HOME": str(scratch), "XDG_CONFIG_HOME": str(scratch)}
    guard = LOG / "serial_guard"
    with guard.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not guard.stat().st_size:
            lock.write("Serial stage-seven v2 workers\n")
            lock.flush()
        start, initial, before = now(), monotonic(), found_bytes()
        swaps = [(0., used_swap())]
        log = scratch / "worker.log"
        with log.open("x", encoding="utf-8") as stream:
            job = subprocess.Popen(wrapper, cwd=scratch, env=env, stdout=stream, stderr=subprocess.STDOUT)
            while True:
                try:
                    job.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    swaps.append((monotonic() - initial, used_swap()))
        elapsed = monotonic() - initial
        swaps.append((elapsed, used_swap()))
        contents = log.read_text(errors="replace")
        def metric(label):
            match = re.search(r"(?m)^\s*(\d+)\s+" + label, contents)
            return int(match[1]) if match else "not_logged"
        event = dict(batch=BATCH, stage=7, task=tag, started_at=start, elapsed_s=round(elapsed, 3),
                     exit_code=job.returncode, peak_rss_bytes=metric("maximum resident set size"),
                     peak_memory_footprint_bytes=metric("peak memory footprint"), swap_before=swaps[0][1],
                     swap_after=swaps[-1][1], swap_samples=len(swaps),
                     swap_peak_sample_bytes=max((n for _, s in swaps if (n := swap_bytes(s)) is not None),
                                                default="not_logged"),
                     disk_increment_bytes=found_bytes() - before, log=log.relative_to(ROOT).as_posix())
        put(scratch / "swap_samples.json", swaps)
        with (LOG / "runs.jsonl").open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(event, ensure_ascii=False) + "\n")
    if not receipt.is_file() or not read(receipt)["passed"]:
        put(LOG / f"hard_stop_{tag}_isolation.json", dict(at=now(), log=str(log), receipt=str(receipt)))
        raise RuntimeError(f"Isolation gate failed: {log}")
    if job.returncode:
        raise RuntimeError(f"Worker {tag} exited {job.returncode}: {log}")
    return event


def ordinal_tag(base):
    if not (LOG / "workers" / base).exists():
        return base
    for trial in range(2, 1000):
        tag = f"{base}_attempt{trial}"
        if not (LOG / "workers" / tag).exists():
            return tag
    raise RuntimeError(f"Too many recorded worker attempts: {base}")


def e5a():
    home = out(41)
    clean = out(41, V1) / "geometry_input"
    dest = home / "predictions"
    if not manifest_path("e5a").exists():
        measured(ordinal_tag("e5a_predict"), "stage7_v2_e5a.py", ("predict",), writable=(dest,), readable=(clean,))
        seal("e5a", [file for file in dest.rglob("*") if file.is_file()])
    verify_seal("e5a")
    scored = home / "unblinded"
    if not (scored / "unblind_completed.json").exists():
        if (scored / "unblind_started.json").exists():
            raise RuntimeError("E5a already entered its single unblinding transaction")
        measured(ordinal_tag("e5a_score"), "stage7_v2_e5a.py", ("score",), writable=(scored,),
                 readable=(dest, ref(41), out(41, V1) / "unblinded" / "e5a_wur_method_summary.csv"),
                 scoring=True)


def e5b():
    home = out(42)
    clean = out(42, V1) / "permuted_features"
    dest = home / "predictions"
    if not manifest_path("e5b").exists():
        measured(ordinal_tag("e5b_predict"), "stage7_v2_e5b.py", ("predict",), writable=(dest,), readable=(clean,))
        seal("e5b", [file for file in dest.rglob("*") if file.is_file()])
    verify_seal("e5b")
    scored = home / "unblinded"
    if not (scored / "unblind_completed.json").exists():
        if (scored / "unblind_started.json").exists():
            raise RuntimeError("E5b already entered its single unblinding transaction")
        measured(ordinal_tag("e5b_score"), "stage7_v2_e5b.py", ("score",), writable=(scored,),
                 readable=(dest, ref(42), out(42, V1) / "unblinded" / "e5b_pheno4d_leaf_main_summary.csv",
                           out(42, V1) / "predictions/controlled_stress/masked_leaf_roster.csv"), scoring=True)


def e5cd():
    if manifest_path("e5cd").exists():
        verify_seal("e5cd")
        return
    for cond in ("A", "B"):
        dest = out(43) / f"condition_{cond}_predictions"
        longitudinal = out("43A") / f"condition_{cond}_predictions"
        clean = (out(43, V1) / "condition_a_input",)
        if cond == "B":
            clean += (out(43, V1) / "condition_b_input",)
        if not (dest / "prediction_completed.json").exists():
            measured(ordinal_tag(f"e5cd_predict_{cond}"), "stage7_v2_e5cd.py", (cond,),
                     writable=(dest, longitudinal), readable=clean)
    seal("e5cd", [file for home in (out(43), out("43A")) for file in home.rglob("*") if file.is_file()])


def post_audit():
    verify_protocol()
    for arm in ("e5a", "e5b", "e5cd"):
        verify_seal(arm)
    source = ROOT / "scripts/stage7_v2_traceability.py"
    lockpath = LOG / "serial_guard"
    journal = LOG / "runs.jsonl"
    folder = LOG / "workers" / ordinal_tag("appendix_A_postscore_audit")
    folder.mkdir(parents=True)
    log = folder / "worker.log"
    with lockpath.open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        command = ["/usr/bin/time", "-l", str(SAM), "-B", str(source)]
        started_at, start, disk_before = now(), monotonic(), found_bytes()
        swap_before = used_swap()
        swaps = [(0., swap_before)]
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE":"1", "OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1",
               "VECLIB_MAXIMUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
        with log.open("x", encoding="utf-8") as stream:
            job = subprocess.Popen(command, cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT)
            while True:
                try:
                    job.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    swaps.append((monotonic()-start, used_swap()))
        elapsed = monotonic()-start
        swap_after = used_swap()
        swaps.append((elapsed, swap_after))
        content = log.read_text(errors="replace")
        def metric(label):
            m = re.search(r"(?m)^\s*(\d+)\s+" + label, content)
            return int(m[1]) if m else "not_logged"
        put(folder / "swap_samples.json", swaps)
        event = dict(batch=BATCH, stage=7, task="appendix_A_postscore_audit", started_at=started_at,
            elapsed_s=round(elapsed,3), exit_code=job.returncode, peak_rss_bytes=metric("maximum resident set size"),
            peak_memory_footprint_bytes=metric("peak memory footprint"), swap_before=swap_before, swap_after=swap_after,
            swap_peak_sample_bytes=max(swap_bytes(value) or 0 for _,value in swaps), swap_samples=len(swaps),
            disk_increment_bytes=found_bytes()-disk_before, log=log.relative_to(ROOT).as_posix())
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    if job.returncode:
        put(LOG/"hard_stop_traceability_v2.json", dict(at=now(), passed=False, log=str(log)))
        raise RuntimeError(f"Appendix A traceability post-score audit failed: {log}")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("baseline", "integrity", "e5a", "e5b", "e5cd", "post_audit", "probe-run"))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "baseline":
        baseline()
    elif args.action == "integrity":
        sys.exit(0 if integrity() else 1)
    elif args.action == "probe-run":
        destination, options, *command = args.arguments
        probe_run(Path(destination), json.loads(options), command)
    else:
        globals()[args.action]()


if __name__ == "__main__":
    main()
