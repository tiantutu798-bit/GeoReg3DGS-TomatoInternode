"""Batch-local resource tracking and macOS kernel isolation."""
import argparse
import csv
from datetime import datetime
import errno
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from stat import S_IMODE
import subprocess
import sys
from time import monotonic
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent
BATCH="20261209_stage6_lopo_v3_closeout"
V3="20261208_stage6_lopo_v3"
LOG=ROOT/"logs"/BATCH
CORE=ROOT/"configs/stage6_closeout_protocol_v3.json"
SEALED=ROOT/"configs/stage6_closeout_predictions_sealed_v3.json"
CACHE=ROOT/"configs/stage6_shared_cache_manifest_v3.json"
BASE=LOG/"protected_baseline_closeout.json"
BUNDLES=ROOT/"logs/20261207_stage6_lopo_cache_and_blind/sealed_reference_bundles"
PLANTS=("CH","BBH","BFS")
FOLDS={p:f"fold_{i}" for i,p in enumerate(PLANTS,1)}
LABEL="78条身份裁决与公制资格_v3_4.csv"
CLOSED=ROOT/"reference/06/20261203_v3_4_final"/LABEL
RUNTIME = Path(os.environ.get("TOOLS_ROOT", str(Path.cwd() / "tools")))
SAM = Path(os.environ.get("SAM2_PYTHON", sys.executable))
SFM=RUNTIME/"environments/sfm-colmap/bin/python"
SKEL = Path(os.environ.get("GEOMETRY_PYTHON", sys.executable))
TJR = Path(os.environ.get("MPSPLAT_PYTHON", sys.executable))
CORPUS=PROJECT/"TomatoPGT数据集"
PRINTED=CORPUS/"Zenodo/sample_MetashapePRJ_Beef_Steak_5_8_2025/marker_points.csv"


def out(stage):
    return ROOT/"results"/str(stage)/BATCH


def timestamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def read(path):
    with (ROOT/path).open(encoding="utf-8") as stream:
        return json.load(stream)


def sha(path):
    with (ROOT/path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def save(path,value,sealed=True):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        stream.write("\n")
        stream.flush()
        if sealed:
            os.fchmod(stream.fileno(),0o444)


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def table(path,records,fields=()):
    columns=list(dict.fromkeys([*fields,*(k for row in records for k in row)]))
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def escaped(path,key="subpath"):
    return f"({key} {json.dumps(str(path),ensure_ascii=False)})"


def sandbox(destinations,*,reference=(),photos=()):
    writable=(LOG,*destinations)
    if any(not (p.resolve().is_relative_to(LOG) or any(p.resolve().is_relative_to(out(i))
               for i in (36,38,39,40))) for p in writable):
        raise RuntimeError("Worker write scope must be batch-local")
    exceptions=lambda paths,key: " ".join(f"(require-not {escaped(p,key)})" for p in paths)
    books, signed_bundles=reference,(BUNDLES if not reference else None)
    closed=[PROJECT/"Pheno4D数据集",PROJECT/"TomatoWUR数据集",ROOT/"results/11",ROOT/"results/20b"]
    if signed_bundles:
        closed.append(signed_bundles)
        closed.extend([ROOT/"results"/str(i)/V3/"unblinded" for i in (34,35,37)])
        closed.append(ROOT/"results/27/20261206_stage4_tjr_bfs_v2_6_g4c_fix/scoring")
        closed.append(ROOT/"results/27/20261206_stage4_tjr_bfs_v2_6_g4c_fix/DEV_ORACLE_DIAGNOSTIC_ONLY")
        closed.extend((ROOT/"logs/20261209_stage6_lopo_v4_diag",ROOT/"logs/20261209_stage6_lopo_v4_1_diag"))
    return "\n".join([
        "(version 1)","(allow default)","(deny network*)",
        f"(deny file-write* (require-all {escaped(PROJECT)} {exceptions(writable,'subpath')}))",
        f"(deny file-read* (require-all {escaped(ROOT/'reference')} {exceptions(books,'literal')}))",
        f"(deny file-read-data (require-all {escaped(CORPUS)} {exceptions(photos,'literal')}))",
        "(deny file-read* "+" ".join(escaped(p) for p in closed)+")",
    ])


def probe(path, allowed=()):
    closed=[ROOT/"reference", CLOSED]
    if not allowed:
        closed.extend(BUNDLES/p/LABEL for p in PLANTS)
    events={}
    for target in [*closed,*allowed]:
        p=subprocess.run(["/usr/bin/head","-c","1",str(target)],capture_output=True)
        events[str(target.relative_to(ROOT))]="OK" if p.returncode==0 else (
            "EPERM" if b"Operation not permitted" in p.stderr else f"exit_{p.returncode}")
    for target in (ROOT/"logs"/V3/"e9_events.jsonl",
                   ROOT/"logs/20261209_stage6_lopo_v4_diag/e9_runs_v4.csv",
                   ROOT/"logs/20261209_stage6_lopo_v4_1_diag/e9_runs_v4_1.csv"):
        key="write:"+str(target.relative_to(ROOT))
        try:
            fd=os.open(target,os.O_WRONLY)
        except OSError as error:
            events[key]="EPERM" if error.errno==errno.EPERM else f"errno_{error.errno}"
        else:
            os.close(fd)
            events[key]="write_open_allowed_without_mutation"
    allowed_paths={str(p.relative_to(ROOT)) for p in allowed}
    passed=all(v==("OK" if name in allowed_paths else "EPERM") for name,v in events.items())
    save(path,dict(batch=BATCH,at=timestamp(),passed=passed,checks=events))
    if not passed:
        raise RuntimeError(f"Kernel isolation failed: {path}")


def protected_authority():
    if S_IMODE(BASE.stat().st_mode)!=0o444:
        raise RuntimeError("The historical baseline is not sealed")
    data=read(BASE)
    reconciliation=read(LOG/"upstream_hash_reconciliation_closeout.json")
    if any(reconciliation["discrepancies"].values()):
        raise RuntimeError("A frozen input does not match its original manifest")
    for key,signature in data["authority_sha256"].items():
        if sha(key)!=signature:
            raise RuntimeError(f"Changed signed authority: {key}")
    return data


def disk_used():
    areas=[LOG,*(out(i) for i in (36,38,39,40))]
    return sum(p.lstat().st_blocks*512 for a in areas for p in a.rglob("*") if p.is_file())


def swap():
    return subprocess.check_output(["/usr/sbin/sysctl","-n","vm.swapusage"],text=True).strip()


def run(tag,runtime,script,*args,write=(),photos=(),reference=(),env=None,check=True):
    allowed=(*[BUNDLES/p/LABEL for p in PLANTS],*reference) if reference else ()
    receipt=LOG/f"{tag}_isolation.json"
    command=[str(runtime),*(["-B"] if Path(runtime).name!="bash" else []),str(ROOT/"scripts"/script),*map(str,args)]
    worker=[str(SAM),"-B",__file__,"probe-run",str(receipt),json.dumps(list(map(str,allowed))),*command]
    profile=sandbox(write,reference=reference,photos=photos)
    log=LOG/f"{tag}.log"
    before,swap_before,at,started=disk_used(),swap(),timestamp(),monotonic()
    child_env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED="0",OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",PYTORCH_ENABLE_MPS_FALLBACK="1")
    child_env.update(env or {})
    with log.open("x",encoding="utf-8") as stream:
        trial=subprocess.run(["/usr/bin/time","-l","/usr/bin/sandbox-exec","-p",profile,*worker],
                             cwd=ROOT,env=child_env,stdout=stream,stderr=subprocess.STDOUT)
    elapsed=round(monotonic()-started,3)
    with log.open("rb") as stream:
        stream.seek(max(0,log.stat().st_size-4096))
        tail=stream.read().decode(errors="replace")
    def metric(label):
        match=re.search(r"(?m)^\s*(\d+)\s+"+label,tail)
        return int(match[1]) if match else None
    event=dict(batch=BATCH,task=tag,started_at=at,elapsed_s=elapsed,exit_code=trial.returncode,
               peak_rss_bytes=metric("maximum resident set size"),peak_memory_footprint_bytes=metric("peak memory footprint"),
               swap_before=swap_before,swap_after=swap(),disk_increment_bytes=disk_used()-before,
               log=str(log.relative_to(ROOT)))
    with (LOG/"e9_events_closeout.jsonl").open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(event,ensure_ascii=False)+"\n")
    if not receipt.is_file() or not read(receipt)["passed"]:
        raise RuntimeError(f"Sandbox probe failed or did not execute: {log}")
    if check and trial.returncode:
        raise RuntimeError(f"{tag} exited {trial.returncode}: {log}")
    return trial.returncode,log


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("probe-run",))
    p.add_argument("receipt",type=Path)
    p.add_argument("allowed")
    p.add_argument("command",nargs=argparse.REMAINDER)
    arg=p.parse_args()
    probe(arg.receipt,tuple(map(Path,json.loads(arg.allowed))))
    os.execv(arg.command[0],arg.command)
