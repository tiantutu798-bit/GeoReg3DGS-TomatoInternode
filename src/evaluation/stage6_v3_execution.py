"""Shared paths, atomic seals, Seatbelt policies and resource logging for Stage 6."""
import sys
from datetime import datetime
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BATCH = "20261208_stage6_lopo_v3"
PARENT_BATCH = "20261207_stage6_lopo_v2"
PRIOR_BATCH = "20261207_stage6_lopo_cache_and_blind"
LOG = ROOT / "logs" / BATCH
CORPUS = ROOT.parent / "TomatoPGT数据集"
PLANTS = ("BFS", "BBH", "CH")
FOLDS = {"fold_1": ("BFS", "BBH", "CH"), "fold_2": ("CH", "BFS", "BBH"), "fold_3": ("BBH", "CH", "BFS")}
PRIOR = ROOT / "logs" / PRIOR_BATCH
BUNDLES = PRIOR / "sealed_reference_bundles"
PRINTED_BOARD = CORPUS / "Zenodo/sample_MetashapePRJ_Beef_Steak_5_8_2025/marker_points.csv"
TOOLS = Path(os.environ.get("TOOLS_ROOT", str(Path.cwd() / "tools")))
SAM = Path(os.environ.get("SAM2_PYTHON", sys.executable))
SFM = TOOLS / "environments/sfm-colmap/bin/python"
SKEL = Path(os.environ.get("GEOMETRY_PYTHON", sys.executable))
TJR = Path(os.environ.get("MPSPLAT_PYTHON", sys.executable))
PROTOCOL = ROOT / "configs/stage6_lopo_protocol_v3.json"
PARENT_LOG = ROOT / "logs" / PARENT_BATCH
PREDICTION_VIEWS = PARENT_LOG / "prediction_views.csv"


def stamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def digest(path):
    with (ROOT / path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def save(path, payload, seal=False):
    with path.open("x", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")
        if seal:
            file.flush()
            os.fchmod(file.fileno(), 0o444)


def matches(path):
    return "(subpath " + json.dumps(str(path), ensure_ascii=False) + ")"


def deny_paths(action, paths):
    return "(" + action + " " + " ".join(map(matches, paths)) + ")"


def policy(writes, *, scoring_bundles=(), predicting=False, corpus_paths=()):
    """Deny private reference access and confine project writes to new batches."""
    base = ["(version 1)", "(allow default)", "(deny network*)",
            deny_paths("deny file-read*", [ROOT / "reference", ROOT.parent / "Pheno4D数据集",
                                            ROOT.parent / "TomatoWUR数据集", ROOT / "results/11",
                                            ROOT / "results/20b"]),
            deny_paths("deny file-read*", [CORPUS / "Zenodo/Validation_per_scan.csv"])]
    # Data allowed for the prediction worker is explicitly limited to hashed RGB paths
    # or the public printed-board coordinate prior. Scoring workers use copies only.
    allowed_corpus = {*map(Path, corpus_paths)}
    if predicting:
        allowed_corpus.add(PRINTED_BOARD)
    approved = "".join(
        f"(require-not (literal {json.dumps(str(Path(p).resolve()), ensure_ascii=False)}))"
        for p in sorted(allowed_corpus)
    )
    base.append(f"(deny file-read-data (require-all {matches(CORPUS)}{approved}))")
    blocked = [BUNDLES / p for p in PLANTS if p not in scoring_bundles]
    base.append(deny_paths("deny file-read*", [BUNDLES] if predicting else blocked))
    if predicting:
        base.append(deny_paths("deny file-read*", [ROOT / "reports", ROOT / "results/20", ROOT / "results/21"]))
    base.append(deny_paths("deny file-write*", [BUNDLES]))
    project = ROOT.parent
    except_write = " ".join(f"(require-not {matches(p)})" for p in writes)
    base.append(f"(deny file-write* (require-all {matches(project)} {except_write}))")
    return "\n".join(base)


def env():
    return dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTORCH_ENABLE_MPS_FALLBACK="1")


def swap():
    return subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True).strip()


def timed(name, argv, directory=LOG, *, input_scope="", sandbox=None):
    """Run a single command and persist both stdout and macOS resource metrics."""
    command = list(map(str, argv))
    before = swap()
    when, begin = stamp(), monotonic()
    if sandbox:
        command = ["/usr/bin/sandbox-exec", "-p", sandbox, *command]
    dest = directory / (name + ".log")
    with dest.open("x", encoding="utf-8") as log:
        proc = subprocess.run(["/usr/bin/time", "-l", *command], cwd=ROOT, env=env(),
                              stdout=log, stderr=log)
    seconds = round(monotonic() - begin, 3)
    with dest.open("rb") as log:
        log.seek(max(0, dest.stat().st_size - 4096))
        tail = log.read().decode(errors="replace")
    match = re.search(r"(?m)^\s*(\d+)\s+maximum resident set size", tail)
    footprint = re.search(r"(?m)^\s*(\d+)\s+peak memory footprint", tail)
    row = dict(task=name, started_at=when, elapsed_s=seconds, input_scope=input_scope, exit_code=proc.returncode,
               human_minutes=0, log=str(dest.relative_to(ROOT)), swap_before=before, swap_after=swap(),
               peak_rss_bytes=int(match[1]) if match else None,
               peak_memory_footprint_bytes=int(footprint[1]) if footprint else None)
    with (LOG / "e9_events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return proc.returncode


def job(name, runtime, script, args, *, writes, corpus=()):
    """Run a prediction worker with fixed data permissions and resource logging."""
    flags = [] if runtime == "/bin/bash" else ["-B"]
    argv = [runtime, *flags, ROOT / "scripts" / script, *args]
    rc = timed(name, argv, input_scope=" ".join(map(str, args[:3])),
               sandbox=policy([*writes, LOG], predicting=True, corpus_paths=corpus))
    if rc:
        raise RuntimeError(f"{name} failed ({rc}); see corresponding E9 log")
