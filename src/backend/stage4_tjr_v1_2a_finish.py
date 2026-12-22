"""续接已启动训练，完成隔离评分、消融诊断、资源实测与封板。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import stage4_tjr_isolation as isolation
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_2a_protocol import LOG,ROOT,acceptance,configure_isolation,load,stage
from stage4_tjr_v1_2a_run import SAM,TRAINER,execute,train
from stage4_tjr_v1_2a_train import ABLATIONS,target_path
from stage4_tjr_v1_2a_post import job

ASSOC=ROOT/"scripts/stage4_tjr_v1_2a_associate.py"
SCORER=ROOT/"scripts/stage4_tjr_v1_2a_score.py"
SEAL=ROOT/"scripts/stage4_tjr_v1_2a_report.py"
POST=stage(26)/"post_complete.json"
DIAG=stage(27)/"DEV_ORACLE_DIAGNOSTIC_ONLY"
SCORES=stage(27)/"scoring"
ORACLE=DIAG/"DEV_ORACLE_DIAGNOSTIC_ONLY_supervision.json"
PRED=stage(26)/"prediction"/"associations"
PLAN=stage(26)/"run_plan.json"


def scoring_allowed():
    library=subprocess.check_output([str(SAM),"-B","-c",
                      "from stage4_tjr_v1_2a_score import allow_reference; "
                      "print(*map(str,allow_reference()),sep=chr(10))"],
                      cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT/"scripts")),text=True)
    return [Path(s) for s in library.splitlines() if s]


def score_profile(allowed,destinations):
    ref=ROOT/"reference"
    scored=ROOT/"results/20"
    sub=isolation.sub
    blocked=" ".join(sub(p) for p in isolation.FORBIDDEN if p not in (ref,scored))
    writes=" ".join(f"(require-not {sub(p)})" for p in destinations)
    rules=["(version 1)","(allow default)","(deny network*)",
           f'(deny file-read* (require-all {sub(ROOT.parent)} (regex #"{isolation.BLIND_RULE}")))',
           f"(deny file-read* {blocked})",
           f"(deny file-write* (require-all {sub(ROOT.parent)} {writes}))"]
    for path in (ref,scored):
        exceptions=" ".join(f'(require-not (literal {json.dumps(str(p),ensure_ascii=False)}))'
                            for p in allowed if p.is_relative_to(path))
        rules.append(f"(deny file-read* (require-all {isolation.sub(path)} {exceptions}))")
    return "\n".join(rules)


def score_one(group,seed,oracle=False,make_plan=False):
    outputs=DIAG/"scoring" if oracle else SCORES/group/str(seed)
    output=outputs/"DEV_ORACLE_DIAGNOSTIC_ONLY" if oracle else outputs
    tag="DEV_ORACLE_DIAGNOSTIC_ONLY_" if oracle else ""
    expected=[f"{tag}{x}.csv" for x in ("junction_localization","oracle_reachability","score_metrics",
                                        "growth_rows","holdout","negative_controls")]
    if not make_plan and all((output/p).is_file() for p in [*expected,"scoring_reference_scope.json"]):
        return
    output.mkdir(parents=True,exist_ok=True)
    label="make_oracle_plan" if make_plan else f"score_{group}_{seed}"
    suffix=["--oracle"] if oracle else []
    if make_plan:
        suffix.append("--make-oracle-plan")
    allowed=scoring_allowed()
    assert all(p.is_file() for p in allowed)
    destinations=[output,DIAG] if oracle and make_plan else [output]
    profile=score_profile(allowed,destinations)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1")
    logs=LOG/("oracle" if oracle else "scoring")
    logs.mkdir(exist_ok=True,parents=True)
    log_path=logs/f"{label}.log"
    generation=0
    while log_path.exists():
        generation+=1
        log_path=logs/f"{label}_retry{generation}.log"
    with log_path.open("x") as f:
        subprocess.run(["/usr/bin/sandbox-exec","-p",profile,str(SAM),"-B",str(SCORER),
                        group,str(seed),str(output),*suffix],check=True,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env)


def associated(group,seed,oracle=False):
    root=(DIAG/"associations") if oracle else PRED
    out=root/group/str(seed)
    if not (out/"prediction_freeze.json").exists():
        execute(ASSOC,[group,seed,*(["--oracle"] if oracle else [])],f"association_{group}_{seed}",python=SAM,oracle=oracle)


def arm_pairs(spec):
    main=[(g,792) for g in ("T0","T1","T2","T3","T4",*ABLATIONS)]
    repeats=[(g,seed) for seed in spec["seeds"][1:] for g in ("T2","T3","T4")]
    return [*main,*repeats]


def predictions(spec):
    while not PLAN.is_file():
        time.sleep(10)
    plan=load(PLAN)["entries"]
    runs={}
    for g,seed in arm_pairs(spec):
        files=[Path(r["path"])/"extracted.json" for r in plan if (r["group"],r["seed"])==("T0" if g=="T1" else g,seed)]
        assert len(files)==11
        runs[g,seed]=files
    submitted={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        while len(submitted)<len(runs) or any(not f.done() for f in submitted.values()):
            for (g,seed),files in runs.items():
                if (g,seed) not in submitted and all(p.is_file() for p in files):
                    submitted[g,seed]=pool.submit(associated,g,seed)
            for future in submitted.values():
                if future.done():
                    future.result()
            time.sleep(10)
    while not POST.is_file():
        time.sleep(10)
    # 当前时点之后仅独立评分侧读取参考。
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(score_one,*arm) for arm in runs]:
            future.result()


def oracle(spec):
    DIAG.mkdir(parents=True,exist_ok=True)
    (LOG/"oracle").mkdir(parents=True,exist_ok=True)
    if not ORACLE.is_file():
        score_one("T3-Oracle-Diag",792,oracle=True,make_plan=True)
    inputs=load(ORACLE)
    entries=[]
    for day in spec["dates"]:
        group="T3-Oracle-Diag"
        if inputs[day]:
            path=train(group,792,day,oracle_plan=ORACLE)
            e=dict(group=group,source_group=group,seed=792,date=day,path=str(path),planned_supervision=len(inputs[day]))
            job(e,"render")
            job(e,"extract")
        else:
            path=target_path("T0",792,day)
            e=dict(group=group,source_group="T0",seed=792,date=day,path=str(path),planned_supervision=0,
                   status="reused_identical_T0_no_active_supervision")
        entries.append(e)
    write_json(DIAG/"run_plan.json",dict(entries=entries,purpose="DEV_ORACLE_DIAGNOSTIC_ONLY"))
    associated(group,792,True)
    score_one(group,792,True)


def verify_resources(spec):
    rows=[]
    for day in spec["engineering"]["whole_plant_dates"]:
        for group in ("T0","FULL"):
            record=load(target_path(group,792,day)/"summary.json")
            if record["steps"]!=spec["finetune_steps"]:
                raise ValueError(f"耗时对照预算不一致：{group} {day}")
            rows.append(dict(group=group,date=day,started_at=record["started_at"],seconds=record["wall_train_seconds"]))
    write_json(stage(26)/"paired_timing_complete.json",dict(dates=spec["engineering"]["whole_plant_dates"],
               mode="使用已完成的同预算配对，每个时段最多两个训练进程，部分时段重叠重渲染；保留实测净时，不重复训练",
               records=rows))


def main():
    spec=acceptance()
    predictions(spec)
    oracle(spec)
    verify_resources(spec)
    subprocess.run([sys.executable,"-B",str(SEAL)],check=True,cwd=ROOT)


if __name__=="__main__":
    main()
