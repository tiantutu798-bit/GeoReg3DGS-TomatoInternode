"""编排同预算训练，先验证无监督复用，再运行各组。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import torch

from stage4_tjr_isolation import profile
from stage4_tjr_preflight import ROOT
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_2a_inputs import MANIFEST
from stage4_tjr_v1_2a_protocol import LOG,acceptance,configure_isolation,load,stage
from stage4_tjr_v1_2a_train import ABLATIONS,target_path,select_plan

PREDICT=LOG/"prediction"
TRAINER=ROOT/"scripts/stage4_tjr_v1_2a_train.py"
RENDER=ROOT/"scripts/stage4_tjr_v1_2a_render.py"
EXTRACT=ROOT/"scripts/stage4_tjr_v1_2a_extract.py"
SAM = Path(os.environ.get("SAM2_PYTHON", sys.executable))
REUSE=stage(26)/"reuse_equivalence.json"


def execute(script,args,label,python=sys.executable,oracle=False):
    configure_isolation(oracle)
    folder=LOG/("oracle" if oracle else "prediction")
    folder.mkdir(parents=True,exist_ok=True)
    for s in (24,25,26,27):
        stage(s).mkdir(parents=True,exist_ok=True)
    (stage(27)/("DEV_ORACLE_DIAGNOSTIC_ONLY" if oracle else "prediction")).mkdir(parents=True,exist_ok=True)
    path=folder/f"{label}.log"
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    with path.open("x") as f:
        return subprocess.run(["/usr/bin/sandbox-exec","-p",profile(),str(python),"-B",str(script),*map(str,args)],
                              stdout=f,stderr=subprocess.STDOUT,env=env,cwd=ROOT,check=True)


def train(group,seed,day,oracle_plan=None):
    out=target_path(group,seed,day)
    if not (out/"checkpoint.pt").is_file():
        extras=["--oracle-plan",oracle_plan] if oracle_plan else []
        execute(TRAINER,[group,seed,day,*extras],f"train_{group}_{seed}_{day}",oracle=bool(oracle_plan))
    print("训练完毕",group,seed,day,flush=True)
    return out


def verify_reuse(seed,day):
    first=target_path("T0",seed,day)
    other=target_path("T3-reuse-check",seed,day)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(train,"T0",seed,day)
        b=pool.submit(train,"T3-reuse-check",seed,day)
        a.result()
        b.result()
    old,new=(torch.load(p/"checkpoint.pt",map_location="cpu",weights_only=True) for p in (first,other))
    diffs={k:max((old["params"][k]-new["params"][k]).abs().max().item(),0.) for k in old["params"]}
    unchanged=all(old["params"][k].numpy().tobytes()==new["params"][k].numpy().tobytes() for k in old["params"])
    write_json(REUSE,dict(state="reused_identical_T0_no_active_supervision" if unchanged else "not_exact",
                          date=day,seed=seed,steps=old["steps"],max_abs_difference=diffs,exact_params=unchanged))
    return unchanged


def schedule(spec,plan):
    days=spec["dates"]
    early=["05-27","05-29","06-20","07-29"]
    active=[d for d in days if plan["plans"]["792"][d]["T3"]]
    inactive=[d for d in days if d not in active]
    jobs=[]
    for g in ("T0","FULL"):
        jobs.extend((g,792,d) for d in early)
    for d in days:
        jobs.extend((g,792,d) for g in ("T0","T2","T3","T4"))
    for d in active:
        jobs.extend((g,792,d) for g in ("T3-replay",*ABLATIONS))
    for seed in spec["seeds"][1:]:
        for d in days:
            if d in inactive:
                jobs.append(("T0",seed,d))
            jobs.extend((g,seed,d) for g in ("T2","T3","T4"))
    return list(dict.fromkeys(jobs))


def run(parallel):
    spec=acceptance()
    manifest=load(MANIFEST)
    assert load(stage(25)/"gradient_evidence.json")["test_passed"]
    identical=load(REUSE)["exact_params"] if REUSE.is_file() else verify_reuse(792,"07-16")
    rows=[]
    actual=[]
    for g,seed,d in schedule(spec,manifest):
        items=select_plan(manifest,g,seed,d)
        reuse=identical and not items and g not in ("T0","FULL")
        base="T0" if reuse else g
        rows.append(dict(group=g,seed=seed,date=d,source_group=base,path=str(target_path(base,seed,d)),
                         status="reused_identical_T0_no_active_supervision" if reuse else "scheduled",
                         planned_supervision=len(items)))
        if not reuse:
            actual.append((g,seed,d))
    for g in ("T3-replay",*ABLATIONS):
        for d in spec["dates"]:
            if not manifest["plans"]["792"][d]["T3"] and identical:
                rows.append(dict(group=g,seed=792,date=d,source_group="T0",path=str(target_path("T0",792,d)),
                                 status="reused_identical_T0_no_active_supervision",planned_supervision=0))
            elif not manifest["plans"]["792"][d]["T3"]:
                actual.append((g,792,d))
                rows.append(dict(group=g,seed=792,date=d,source_group=g,path=str(target_path(g,792,d)),
                                 status="scheduled",planned_supervision=0))
    write_json(stage(26)/"run_plan.json",dict(entries=rows,parallel_workers=parallel))
    pending=[i for i in list(dict.fromkeys(actual)) if not (target_path(*i)/"checkpoint.pt").is_file()]
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        futures=[pool.submit(train,*args) for args in pending]
        for f in futures:
            f.result()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parallel",type=int,default=2)
    run(p.parse_args().parallel)
