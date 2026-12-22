"""Stage-seven authority, workspace integrity, kernel isolation and resource ledger."""
import argparse
import csv
from datetime import datetime
import errno
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from time import monotonic
from zipfile import ZipFile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
BATCH = "20261210_stage7_external_eval_stats_v1"
LOG = ROOT / "logs" / BATCH
CONFIG = ROOT / "configs"
BASE = LOG / "protected_baseline_stage7.json"
PROTOCOL = CONFIG / "stage7_protocol_v1.json"
ITEMS = ("41", "42", "43", "43A", "43B", "44", "45", "46")
STAGE6_LOG = ROOT / "logs/20261209_stage6_lopo_v3_closeout"
WUR = PROJECT / "TomatoWUR数据集/TomatoWUR.zip"
PHENO = PROJECT / "Pheno4D数据集/Pheno4D.zip"
WUR_REF = ROOT / "reference/03"
PHENO_REF = ROOT / "reference/04"
WUR_RUN = WUR_REF / "20261201_182015_0qfa87ff"
WUR_REVIEW = WUR_REF / "第一阶段补齐_20261201"
PHENO_RUN = PHENO_REF / "20261201_182016_hscrf6cf"
PHENO_REVIEW = PHENO_REF / "第一阶段补齐_20261201"
GEOMETRY = Path(os.environ.get("GEOMETRY_PYTHON", sys.executable))
TJR = Path(os.environ.get("MPSPLAT_PYTHON", sys.executable))
AUTHORITY = {
    "configs/stage4_bfs_tjr_v2_6_frozen.json": "6ecd98c153374b900ce810949217894cf6b1287bda5e32652caadc4b6a7661e9",
    "configs/stage5_bfs_pcc_v4_frozen.json": "987138f982038566bd95f7d6bd4e3e52f9795e2bf47688c951931b5910921be5",
    "configs/stage6_lopo_protocol_v3.json": "b4704de2df87f9037b0060162c03e830c609486fd49f1aad772b2fbf21f3c23c",
    "configs/stage6_shared_cache_manifest_v3.json": "3eda9a7540fa9daec4b62086b74d4156fc4192363349f8ec69005a0d3a1ffddf",
    "configs/stage6_test_predictions_sealed_v3.json": "1cc30760c4a04a3c32fec6c14495c72736a74c5d1076dbb3fb508d6dd9f11cc0",
    "configs/stage6_closeout_protocol_v3.json": "cbb735b05b1ecdefdbf4f78dc3c12579d6ec49ea9c4eb8c1faefc87fa691ec54",
    "configs/stage6_closeout_predictions_sealed_v3.json": "502f8c5d2c63ad7ef6109332f957ef455c1eef1f31e76d7e16d0587804c7ef97",
    "logs/20261209_stage6_lopo_v3_closeout/final_sha256_closeout.json":
        "1662ffb2ae8a77bb47f7ac76f9d81bad9d901fa62bef545fd369c83e2015f184",
}


def out(item):
    return ROOT / "results" / str(item) / BATCH


def ref(item):
    return ROOT / "reference" / str(item) / BATCH


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def put(path, value, sealed=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        if sealed:
            os.fchmod(stream.fileno(), 0o444)


def table(path, records, fields=(), sealed=False):
    records = list(records)
    columns = list(dict.fromkeys([*fields, *(k for row in records for k in row)]))
    if not columns:
        raise ValueError(f"No CSV schema for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        stream.flush()
        if sealed:
            os.fchmod(stream.fileno(), 0o444)


def is_output(path):
    key = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else ""
    return (key.startswith(f"logs/{BATCH}/")
            or any(key.startswith(f"results/{item}/{BATCH}/") for item in ITEMS)
            or any(key.startswith(f"reference/{item}/{BATCH}/") for item in ("41", "42", "43"))
            or re.fullmatch(r"(scripts/stage7_[^/]+\.py|configs/stage7_[^/]+|reports/第七阶段[^/]*20261210\.md)", key)
            is not None)


def metadata(path):
    info = path.lstat()
    return dict(device=info.st_dev, inode=info.st_ino, mode=stat.S_IMODE(info.st_mode), size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def paths():
    for directory, children, names in os.walk(PROJECT, followlinks=False):
        parent = Path(directory)
        for name in names + [name for name in children if (parent / name).is_symlink()]:
            if name != ".DS_Store":
                yield parent / name


def fingerprint(path, known_hashes):
    before = metadata(path)
    if path.is_symlink():
        target = os.readlink(path)
        before.update(kind="symlink", target=target, sha256=sha256(os.fsencode(target)).hexdigest())
    elif path.is_file():
        inode_key = (before["device"], before["inode"], before["size"], before["mtime_ns"], before["ctime_ns"])
        if inode_key not in known_hashes:
            known_hashes[inode_key] = sha(path)
        before.update(kind="file", sha256=known_hashes[inode_key])
    else:
        before.update(kind="special", sha256=None)
    if metadata(path) != {key: before[key] for key in metadata(path)}:
        raise RuntimeError(f"Historical file changed during scan: {path}")
    return before


def authority_check():
    checked = {}
    for name, expected in AUTHORITY.items():
        path = ROOT / name
        actual = sha(path) if path.is_file() else None
        checked[name] = dict(expected=expected, actual=actual, match=expected == actual)
    if not all(row["match"] for row in checked.values()):
        put(LOG / "hard_stop_authority_sha256.json", dict(at=now(), checks=checked))
        raise RuntimeError("A pinned authority SHA-256 did not match")
    return checked


def external_identity(legacy_rows):
    result = {}
    for archive in (WUR, PHENO):
        key = archive.relative_to(PROJECT).as_posix()
        older = legacy_rows[key]
        current = metadata(archive)
        if current != older:
            raise RuntimeError(f"External archive metadata differs from stage-six baseline: {key}")
        result[key] = dict(stage6_metadata_match=True, checksum_source="stage7_initial_sha256")
    with ZipFile(PHENO) as archive:
        inventory = rows(PHENO_RUN / "pheno4d_tomato_scans.csv")
        for row in inventory:
            item = archive.getinfo(row["member"])
            expected = row["zip_crc32"], int(row["uncompressed_bytes"])
            if (f"{item.CRC:08x}", item.file_size) != expected:
                raise RuntimeError(f"Pheno4D ZIP metadata mismatch: {row['member']}")
        result[PHENO.relative_to(PROJECT).as_posix()].update(
            tomato_member_crc32_and_size_matches=len(inventory), annotated_members=77)
    with ZipFile(WUR) as archive:
        inventory = rows(WUR_RUN / "wur_manifest.csv")
        for row in inventory:
            for field in ("point_cloud", "skeleton"):
                archive.getinfo(row[field])
        result[WUR.relative_to(PROJECT).as_posix()].update(stage1_paired_members_found=2*len(inventory))
    return result


def initialize():
    if BASE.exists():
        raise FileExistsError(BASE)
    started = now()
    LOG.mkdir(parents=True, exist_ok=True)
    checked = authority_check()
    old = read(STAGE6_LOG / "protected_baseline_closeout.json")
    external = external_identity(old["historical_files"])
    seen = {}
    historical = {}
    for path in sorted(paths()):
        if not is_output(path) or path.relative_to(PROJECT).as_posix() in old["historical_files"]:
            historical[path.relative_to(PROJECT).as_posix()] = fingerprint(path, seen)
    for key, value in external.items():
        value["sha256"] = historical[key]["sha256"]
    paths_needed = [
        WUR_REVIEW / "wur_endpoint_qualification.csv", WUR_REVIEW / "wur_camera_projection_check.csv",
        WUR_RUN / "wur_manual_length_branch_review.csv", WUR_RUN / "wur_manifest.csv",
        *[PHENO_RUN / n for n in ("pheno4d_tomato_scans.csv", "pheno4d_published_label_continuity.csv",
                                 "pheno4d_tomato_integrity.csv", "pheno4d_reference_protocol.md")],
        *[PHENO_REVIEW / n for n in ("叶身份异常二次核查.csv", "pheno4d_release_label_corrections_3d.csv")],
    ]
    references = {p.relative_to(PROJECT).as_posix(): historical[p.relative_to(PROJECT).as_posix()]["sha256"]
                  for p in paths_needed}
    put(BASE, dict(batch=BATCH, started_at=started, completed_at=now(), excluded_glob="**/.DS_Store",
                   authority=checked, external=external, references=references, historical=historical))
    print(f"Historical baseline sealed: {len(historical)} entries; {sha(BASE)}", flush=True)


def integrity():
    old = read(BASE)["historical"]
    current = {p.relative_to(PROJECT).as_posix(): p for p in paths()}
    found = {}
    cache = {}
    for name in sorted(old.keys() & current.keys()):
        actual = fingerprint(current[name], cache)
        if actual != old[name]:
            found[name] = {k: [old[name].get(k), actual.get(k)] for k in actual.keys() | old[name].keys()
                           if actual.get(k) != old[name].get(k)}
    added = sorted(current.keys()-old.keys())
    report = dict(missing=sorted(old.keys()-current.keys()), modified=found,
                  unauthorized_added=[n for n in added if not is_output(current[n])],
                  empty_files=[n for n in added if current[n].is_file() and current[n].stat().st_size == 0])
    report.update(batch=BATCH, finished_at=now(), passed=not any(report.values()),
                  historical_count=len(old), added_count=len(added), baseline_sha256=sha(BASE))
    put(LOG / "protected_diff_stage7.json", report)
    return report


def seal(name, files):
    path = CONFIG / f"stage7_{name}_predictions_sealed_v1.json"
    receipts = {}
    for entry in sorted(files):
        if not is_output(entry) or not entry.is_file():
            raise ValueError(f"Cannot seal prediction {entry}")
        entry.chmod(0o444)
        receipts[entry.relative_to(ROOT).as_posix()] = sha(entry)
    if not receipts:
        raise ValueError("An empty set of predictions cannot be sealed")
    put(path, dict(batch=BATCH, sealed_at=now(), protocol_sha256=sha(PROTOCOL), files=receipts))
    return path


def verify_seal(name):
    path = CONFIG / f"stage7_{name}_predictions_sealed_v1.json"
    if stat.S_IMODE(path.stat().st_mode) != 0o444:
        raise RuntimeError(f"Unsealed manifest: {path}")
    manifest = read(path)
    if sha(PROTOCOL) != manifest["protocol_sha256"] or not manifest["files"]:
        raise RuntimeError(f"Invalid manifest: {path}")
    for key, expected in manifest["files"].items():
        entry = ROOT / key
        if sha(entry) != expected or stat.S_IMODE(entry.stat().st_mode) != 0o444:
            raise RuntimeError(f"Modified or unlocked sealed prediction: {entry}")
    return path, manifest


def profile(readable, writable, restricted=None):
    def atom(path, kind="subpath"):
        return f"({kind} {json.dumps(str(path.resolve()), ensure_ascii=False)})"

    def exemptions(paths):
        return " ".join(f"(require-not {atom(path)})" for path in paths)

    metadata_paths = sorted({parent for p in writable for parent in p.resolve().parents if parent.is_relative_to(PROJECT)})
    read_policy = (f"(deny file-read* (require-all {atom(PROJECT)} {exemptions(readable)}))"
                   if restricted is None else f"(deny file-read* {' '.join(atom(p) for p in restricted)})")
    return "\n".join((
        "(version 1)", "(allow default)", "(deny network*)",
        f"(deny file-write* (require-all {exemptions(writable)} (require-not (literal \"/dev/null\"))))",
        read_policy,
        f"(allow file-read-metadata {' '.join(atom(p, 'literal') for p in metadata_paths)})",
    ))


def probe(receipt, denied, write_denied):
    checks = {}
    for path in denied + write_denied:
        is_write = path in write_denied
        key = ("write:" if is_write else "read:") + str(path.relative_to(PROJECT))
        try:
            if not is_write and path.is_dir():
                next(iter(os.listdir(path)), None)
            else:
                fd = os.open(path, os.O_WRONLY if is_write else os.O_RDONLY)
                os.close(fd)
        except OSError as exc:
            checks[key] = errno.errorcode.get(exc.errno, str(exc.errno))
        else:
            checks[key] = "accessible"
    passed = bool(checks) and all(v == "EPERM" for v in checks.values())
    put(receipt, dict(at=now(), passed=passed, checks=checks))
    if not passed:
        raise RuntimeError("A kernel access probe did not return EPERM")


def used_swap():
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True).strip()


def swap_bytes(value):
    match = re.search(r"used\s*=\s*([0-9.]+)([KMGT])", value)
    return round(float(match[1]) * 1024**("KMGT".index(match[2])+1)) if match else None


def disk_used():
    areas = [LOG, *(out(i) for i in ITEMS), *(ref(i) for i in ("41", "42", "43"))]
    return sum(p.lstat().st_blocks*512 for area in areas for p in area.rglob("*") if p.is_file())


def measured(tag, runtime, script, arguments=(), *, read_paths=(), write_paths=(), denied=(), restricted=None):
    if not re.fullmatch(r"[0-9a-zA-Z_-]+", tag):
        raise ValueError(tag)
    if not PROTOCOL.is_file() or stat.S_IMODE(PROTOCOL.stat().st_mode) != 0o444:
        raise RuntimeError("The preregistration must exist and be mode 0444")
    if any(not is_output(path / "preflight") for path in write_paths):
        raise ValueError("A worker cannot write outside the batch")
    scratch = LOG / "scratch" / tag
    scratch.mkdir(parents=True, exist_ok=True)
    for path in write_paths:
        path.mkdir(parents=True, exist_ok=True)
    receipt = scratch / "sandbox_probe.json"
    writable = (*write_paths, scratch)
    readable = (ROOT / "scripts", PROTOCOL, *read_paths, *writable)
    write_denied = (ROOT / "configs/stage6_closeout_protocol_v3.json",)
    options = json.dumps({"denied": list(map(str, denied)), "write_denied": list(map(str, write_denied))})
    command = [str(runtime), "-B", str(ROOT / "scripts" / script), *map(str, arguments)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1", TMPDIR=str(scratch),
               MPLCONFIGDIR=str(scratch), XDG_CACHE_HOME=str(scratch))
    guard = LOG / "serial_guard"
    guard.touch(exist_ok=True)
    log = LOG / f"{tag}.log"
    with guard.open("r+") as lock:
        lock.seek(0)
        lock.write("stage7 serial worker guard\n")
        lock.flush()
        fcntl.flock(lock, fcntl.LOCK_EX)
        started_at, started, disk_before = now(), monotonic(), disk_used()
        swaps = [(0.0, used_swap())]
        with log.open("x", encoding="utf-8") as stream:
            worker = subprocess.Popen(
                ["/usr/bin/time", "-l", "/usr/bin/sandbox-exec", "-p", profile(readable, writable, restricted),
                 sys.executable, "-B", __file__, "probe-run", str(receipt), options, *command],
                cwd=scratch, env=env, stdout=stream, stderr=subprocess.STDOUT)
            while True:
                try:
                    worker.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    swaps.append((monotonic()-started, used_swap()))
        swaps.append((monotonic()-started, used_swap()))
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size-8192))
            tail = stream.read().decode(errors="replace")

        def metric(label):
            match = re.search(r"(?m)^\s*(\d+)\s+" + label, tail)
            return int(match[1]) if match else "not_logged"

        event = dict(batch=BATCH, task=tag, started_at=started_at, elapsed_s=round(monotonic()-started, 3),
                     exit_code=worker.returncode, peak_rss_bytes=metric("maximum resident set size"),
                     peak_memory_footprint_bytes=metric("peak memory footprint"),
                     swap_before=swaps[0][1], swap_after=swaps[-1][1],
                     swap_peak_sample_bytes=max((x for _, value in swaps if (x := swap_bytes(value)) is not None),
                                                default="not_logged"),
                     swap_samples=len(swaps), disk_increment_bytes=disk_used()-disk_before,
                     command=command, log=log.relative_to(ROOT).as_posix())
        put(scratch / "swap_samples.json", swaps)
        with (LOG / "e9_events_stage7.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
    if not receipt.is_file() or not read(receipt)["passed"]:
        put(LOG / f"hard_stop_{tag}_isolation.json", dict(at=now(), log=str(log), receipt=str(receipt)))
        raise RuntimeError(f"Isolation gate failed: {log}")
    if worker.returncode:
        raise RuntimeError(f"{tag} exited {worker.returncode}: {log}")
    return event


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("initialize", "integrity", "probe-run"))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "initialize":
        initialize()
    elif args.action == "integrity":
        sys.exit(0 if integrity()["passed"] else 1)
    else:
        destination, options, *command = args.arguments
        probe(Path(destination), **{k: list(map(Path, v)) for k, v in json.loads(options).items()})
        os.execv(command[0], command)
