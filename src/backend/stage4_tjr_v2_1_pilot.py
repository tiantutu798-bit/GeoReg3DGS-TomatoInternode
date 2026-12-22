"""Run only the preregistered development pilot after both engineering gates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stage4_tjr_protocol import write_json
from stage4_tjr_v2_1_train import SHORT, GRADIENT, target
from stage4_tjr_v2_1_protocol import LOG, ROOT, acceptance, invoke, load, stage

PLAN = stage(26)/"pilot"/"run_plan.json"
TRAINER = ROOT/"scripts"/"stage4_tjr_v2_1_train.py"


def train(record):
    group, seed, day = (record[k] for k in ("group","seed","date"))
    out = Path(record["path"])
    if (out/"checkpoint.pt").is_file() and (out/"summary.json").is_file():
        return
    path = LOG/"prediction"/f"pilot_{group}_{seed}_{day}.log"
    result = invoke(TRAINER,"worker",group,seed,day,"pilot",capture_output=True)
    path.write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError(f"{group} {day} 训练退出 {result.returncode}，见 {path}")
    print("小窗训练完成",group,day,flush=True)


def pilot_plan():
    if not all(load(p)[key] for p,key in ((GRADIENT,"test_passed"),(SHORT,"passed"))):
        raise ValueError("硬门禁未通过")
    cfg = acceptance()
    prior = load(stage(24)/"supervision_plans.json")
    positive = prior["positive_window"]
    if not positive:
        raise ValueError("没有可评的正窗，停止机制小窗")
    matched = [p for p in prior["partners"] if p["window"]==positive and p["evaluable"]]
    if not all(any(p["date"]==d for p in matched) for d in positive):
        raise ValueError("选定正窗无有效双端错配，不启动训练")
    neg = cfg["prior_validation"]["negative_windows"]
    windows = sorted([*neg,positive])
    days = sorted({d for w in windows for d in w})
    seed = cfg["execution"]["primary_seed"]
    entries = [dict(group=g,seed=seed,date=d,path=str(target(g,seed,d,"pilot")))
               for d in days for g in ("T0","T2","T3","T4")]
    return dict(entries=entries,dates=days,positive_window=positive,negative_windows=neg,predeclared_windows=windows)


def main(parallel):
    if not PLAN.exists():
        write_json(PLAN,pilot_plan())
    plan = load(PLAN)
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        for result in pool.map(train,plan["entries"]):
            pass
    print("小窗 T0/T2/T3/T4 各日期续训已完成，T1 复用 T0。",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parallel",type=int,default=2)
    main(p.parse_args().parallel)
