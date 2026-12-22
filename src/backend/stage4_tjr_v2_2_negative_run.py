"""Train the independent negative-control ablation and rebuild its predictions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import time

import stage4_tjr_v2_1_train as training
from stage4_tjr_protocol import write_json
from stage4_tjr_v2_1_pilot_score import PREV_CONFIG,SAM
from stage4_tjr_v2_2_gate25 import ACTIVE_SHORT,GRADIENT,SHORT,bind_training
from stage4_tjr_v2_2_protocol import LOG,ROOT,SIGNATURE,SPEC,acceptance,configure_isolation,invoke,load,old_stage,stage

PARENT_INPUTS = training.MANIFEST
PLAN = stage(26)/"negative"/"plan.json"
INPUTS = LOG/"prediction"/"negative_inputs.json"
ARMS = ("T1","T3-no-xday","T3")


def target(group,seed,day,phase):
    return stage(26)/"negative"/group/str(seed)/f"BFS_2025-{day}"


def prepare():
    if not (load(GRADIENT)["test_passed"] and load(SHORT)["passed"] and load(ACTIVE_SHORT)["passed"]):
        raise ValueError("第25项硬门禁未通过")
    windows = acceptance()["prior_validation"]["negative_windows"]
    old = load(old_stage(26)/"pilot"/"run_plan.json")["entries"]
    days = sorted({day for w in windows for day in w})
    baseline = {row["date"]:row["path"] for row in old if row["group"]=="T0"}
    data = load(PARENT_INPUTS)
    data["files"] = sorted(set(data["files"]+[str(SPEC),str(SIGNATURE)]))
    write_json(INPUTS,data)
    records = [dict(date=day,group=g,seed=792,path=baseline[day] if g=="T1" else str(target(g,792,day,"pilot")))
               for day in days for g in ARMS]
    write_json(PLAN,dict(windows=windows,dates=days,entries=records,
                         baseline="T1 复用 v2.1 逐位相同定义的 T0 检查点及候选。两组结构对照均独立使用 v2.2。"))


def run_worker(group,day):
    bind_training()
    training.target = target
    training.MANIFEST = INPUTS
    training.worker(group,792,day,"pilot")


def render(day,path):
    import stage4_tjr_v2_1_pilot_score as post

    post.configure_isolation = configure_isolation
    post.MANIFEST = INPUTS
    post.render_models(day,path)


def extract(day,path):
    import cv2
    import stage4_tjr_v1_2a_extract as prior

    cv2.setNumThreads(2)
    prior.configure_isolation = lambda oracle: configure_isolation()
    prior.CONFIG = PREV_CONFIG
    prior.extract(day,path,False)


def action(row,mode,by_python=None):
    group,day = row["group"],row["date"]
    args = [group,day] if mode=="worker" else [day,row["path"]]
    result = invoke(__file__,mode,*args,python=by_python,capture_output=True)
    log = LOG/"prediction"/f"negative_{mode}_{group}_{day}.log"
    log.write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError(f"{mode} {group}/{day} 失败：{log}")
    print(mode,group,day,flush=True)


def records():
    return [r for r in load(PLAN)["entries"] if r["group"]!="T1"]


def run():
    if not PLAN.exists():
        prepare()
    def one(row):
        if not (Path(row["path"])/"summary.json").exists():
            action(row,"worker")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one,records()))


def post(producer=None):
    pending = records()
    while pending:
        for row in pending[:]:
            out = Path(row["path"])
            if not (out/"opened.json").is_file() or not (out/"summary.json").is_file():
                continue
            for mode,python,marker in (("render",None,"rendered.json"),("extract",SAM,"extracted.json")):
                if not (out/marker).exists():
                    action(row,mode,python)
            pending.remove(row)
        if pending and producer is not None:
            try:
                os.kill(producer,0)
            except ProcessLookupError:
                producer = None
            time.sleep(8)
        elif pending:
            raise RuntimeError("存在缺少训练检查点的负控记录")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    sub.add_parser("run")
    watcher = sub.add_parser("post")
    watcher.add_argument("--producer",type=int)
    worker = sub.add_parser("worker")
    worker.add_argument("group",choices=ARMS[1:])
    worker.add_argument("day")
    for name in ("render","extract"):
        call = sub.add_parser(name)
        call.add_argument("day")
        call.add_argument("path",type=Path)
    args = p.parse_args()
    if args.action=="worker":
        run_worker(args.group,args.day)
    elif args.action=="render":
        render(args.day,args.path)
    elif args.action=="extract":
        extract(args.day,args.path)
    elif args.action=="post":
        post(args.producer)
    else:
        run()
