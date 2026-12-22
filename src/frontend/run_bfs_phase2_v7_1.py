"""Only run BFS stage 14 and 15, with v7 geometry mounted read-only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

import run_bfs_phase2_v7 as old

EXP, ROOT, SAM = old.EXP,old.ROOT,old.SAM
V7 = old.BATCH
BATCH = V7+"_1"
LOG = EXP/"logs"/BATCH
DAYS = tuple(old.DAY_INPUTS)[1:]
FORMAL = old.ASSESSMENT_DAYS
REPORT = EXP/"reports/第二阶段BFS_v7_1主茎轴与节位精化收口报告_20261203.md"


def out(stage,scan=""):
    return ROOT/f"{stage:02}"/BATCH/scan


def load(path):
    return json.loads(Path(path).read_text())


def save(path,value):
    with Path(path).open("x") as f:
        json.dump(value,f,ensure_ascii=False,indent=2)
        f.write("\n")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def profile(middle=None,scoring=False):
    value=old.profile(whole_middle=middle,scoring=scoring).replace(V7,BATCH)
    if scoring:
        data=EXP.parent/"TomatoPGT数据集"
        bfs=data/"Mendeley/TomatoPGT A 3D point cloud dataset of tomato plant/TomatoPGT_v1.0/BEEF_STEAK"
        value+=f'\n(deny file-read* (require-all {old.sub(data)} (require-not {old.sub(bfs)})))'
    return value


def run(log,script,*args,middle=None,scoring=False):
    command=[str(SAM),"-B",str(EXP/"scripts"/script),*map(str,args)]
    print(command,file=log,flush=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             VECLIB_MAXIMUM_THREADS="1")
    subprocess.run(["/usr/bin/sandbox-exec","-p",profile(middle,scoring),*command],cwd=EXP,env=env,
                   stdout=log,stderr=subprocess.STDOUT,check=True)


def reuse_inventory():
    folders=[ROOT/f"{s:02}"/V7 for s in (8,9,10,12,13,14,15)]
    for folder in folders:
        if not folder.is_dir():
            continue
        for current,dirs,files in os.walk(folder,followlinks=False):
            work=Path(current)
            for name in [*dirs,*files]:
                p=work/name
                if p.is_symlink() or (name not in dirs and name!=".DS_Store"):
                    yield p
    yield from sorted((EXP/"scripts").glob("*_v7.py"))
    for name in ("20_ita_scoring.py","20c_ita_scoring_v3_4.py","15_bfs_automatic_measurement.py",
                 "phase2_geometry.py","14_bfs_rgb_skeleton.py"):
        yield EXP/"scripts"/name
    yield EXP/"reports/第二阶段BFS全生育期几何与节位提取升级报告_20261203.md"
    # Do not open historical aggregate integrity manifests containing blind metadata.
    for name in ("pause_request.json","pause_completed_tasks.json","pause_remaining_queue.json",
                 "pause_completed_tasks.csv","stage15_evaluation.log","sandbox_probes.json","additional_sandbox_probes.json"):
        yield EXP/"logs"/V7/name


def inventory():
    result={}
    for p in reuse_inventory():
        key=str(p.relative_to(EXP))
        if p.is_symlink():
            target=os.readlink(p)
            result[key]=dict(link=target,sha256=hashlib.sha256(target.encode()).hexdigest())
        else:
            result[key]=dict(sha256=digest(p))
    return result


def protect():
    p=LOG/"protected_before.json"
    actual=inventory()
    if not p.exists():
        v7=load(ROOT/"15"/V7/"prediction_freeze.json")
        for path,value in v7["files"].items():
            assert digest(EXP/path)==value,path
        previous=load(EXP/"logs"/V7/"pause_completed_tasks.json")
        for path,value in previous["checkpoints"].items():
            assert digest(EXP/path)==value["sha256"],path
        save(p,actual)
    else:
        before=load(p)
        differences=dict(missing=sorted(before.keys()-actual.keys()),extra=sorted(actual.keys()-before.keys()),
                         modified=sorted(k for k in actual.keys()&before.keys() if actual[k]!=before[k]))
        assert not any(differences.values()),differences
        save(LOG/"protected_verification.json",dict(**differences,entries=len(actual),
             file_sha256=sum("link" not in x for x in actual.values()),
             symlink_sha256=sum("link" in x for x in actual.values()),
             scope="v7 stage data, its report and sources and frozen scoring dependencies; no blind paths enumerated"))
    print("protected",len(actual),flush=True)


def candidate(day):
    p=old.paths(day)
    scan=p["nodes"].name
    cache=p["nodes"]/"modeling_ridges.npz"
    with (LOG/f"candidates_{day}.log").open("a") as log:
        for b,surface in (("b1",p["metric"]/"plant_surface_mm.ply"),
                          ("b2",p["gauss"]/"b2/gaussian_surface_mm.ply")):
            target=out(14,scan)/f"{b}_attachment"
            if not (target/"summary.json").is_file():
                run(log,"14_bfs_automatic_junctions_v7_1.py",surface,p["poses"],p["cal"],p["masks"],cache,target)
    print("candidates",day,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("protect","extract"))
    cli.add_argument("days",nargs="*")
    args=cli.parse_args()
    LOG.mkdir(parents=True,exist_ok=True)
    if args.action=="protect":
        protect()
    else:
        assert (LOG/"protected_before.json").exists()
        assert not (out(15)/"prediction_freeze.json").exists(), "prediction already locked"
        dates=args.days or DAYS
        if not set(dates)<=set(DAYS):
            cli.error("Only the registered BFS evaluation and auxiliary dates are permitted")
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(candidate,dates))


if __name__=="__main__":
    main()
