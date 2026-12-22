"""Run v2.3 finite differences, independent replays and the preregistered pilot."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch

import stage4_tjr_v2_1_train as legacy
import stage4_tjr_v2_2_gate25 as numerical
import stage4_tjr_v2_2_geometry as geometry
from stage4_tjr_isolation import audit
from stage4_tjr_protocol import write_json
from stage4_tjr_roi import sha_bytes
from stage4_tjr_v2_3_controls import ARMS,INPUTS
from stage4_tjr_v2_3_losses import window_terms,xday_loss
from stage4_tjr_v2_3_protocol import LOG,SIGNATURE,SPEC,acceptance,configure_isolation,invoke,load,stage

PLAN = stage(26)/"pilot"/"plan.json"
GRAD = stage(25)/"gradient"/"gradient_evidence.json"
REPLAY = stage(25)/"replay"/"independent_pairs.json"


class CompositeTrial(numerical.ProjectedTrial):
    def __init__(self,*args):
        super().__init__(*args)
        self.fixture = dict(terms=[
            dict(window="checked",prior=self.fixture,enabled=True,scale=.5),
            dict(window="common",prior=dict(z=self.fixture["z"]-1.2),enabled=True,scale=.5),
        ])


def numerical_gate():
    base = numerical.baseline
    base.SIGNATURE,base.SPEC = SIGNATURE,SPEC
    base.acceptance,base.configure_isolation,base.stage = acceptance,configure_isolation,stage
    base.MANIFEST,base.LossTrial,base.xday_loss = stage(25)/"gate_inputs.json",CompositeTrial,xday_loss
    return base


def geometry_gate():
    geometry.SPEC,geometry.SIGNATURE = SPEC,SIGNATURE
    geometry.acceptance,geometry.configure_isolation,geometry.stage = acceptance,configure_isolation,stage
    return geometry.main()


def target(arm,day,phase):
    return stage(25)/"replay"/day/phase if phase.startswith("short-") else stage(26)/"pilot"/arm/f"BFS_2025-{day}"


def worker(arm,day,phase):
    configure_isolation()
    inputs = load(INPUTS)
    out = target(arm,day,phase)
    out.mkdir(parents=True,exist_ok=False)
    permits = [*inputs["files"],INPUTS,GRAD]
    if phase=="pilot":
        permits.append(REPLAY)
    finish = audit(permits,out/"opened.json")
    counters = defaultdict(lambda:dict(configured=0,active=0,gradient_l2=[]))
    step = 0
    try:
        spec = acceptance()
        assert load(GRAD)["test_passed"] and (phase!="pilot" or load(REPLAY)["passed"])

        def measured(means,b,node,prior,sign,center_z,identity):
            nonlocal step
            step += 1
            if "terms" not in prior:
                return xday_loss(means,b,node,prior,sign,center_z,identity)
            values = window_terms(means,b,node,prior,sign,center_z,identity)
            for item in prior["terms"]:
                key = item["window"]
                row = counters[key]
                row["configured"] += int(item["enabled"])
                if not item["enabled"]:
                    row.setdefault("accounted_but_disabled",0)
                    row["accounted_but_disabled"] += 1
                if key not in values:
                    continue
                value = values[key]
                row["active"] += int(value.detach().item()>0.)
                if step==1 or step%100==0:
                    gradient = torch.autograd.grad(value,means,retain_graph=True)[0]
                    row["gradient_l2"].append(dict(step=step,norm=gradient.norm().item()))
            return sum(values.values()) if values else None

        legacy.xday_loss = measured
        if arm=="T3-off":
            inputs["plans"][day]["T3"] = inputs["plans"][day][arm]
        legacy.run(arm,spec["execution"]["primary_seed"],day,phase,inputs,spec,out)
        write_json(out/"window_activity.json",dict(windows=dict(sorted(counters.items())),
                   gradient_sampling="首次和每第100次被抽中的结构项，报告外层名义权重之前的分窗梯度"))
    finally:
        finish()


def replays():
    spec = acceptance()
    probe = spec["gates"]["G4-d"]["short_probe"]
    key = "→".join(spec["comparison"]["window"])
    target_day = spec["comparison"]["window"][0]
    rows = []
    for day in (probe["date"],target_day):
        directories = []
        for phase in ("short-a","short-b"):
            folder = target("T3",day,phase)
            if not (folder/"window_activity.json").is_file():
                r = invoke(__file__,"worker","T3",day,phase)
                if r.returncode:
                    return r.returncode
            directories.append(folder)
        a,b = [torch.load(p/"checkpoint.pt",map_location="cpu",weights_only=True)["params"] for p in directories]
        delta = {k:(a[k]-b[k]).abs().max().item() for k in legacy.PARAMS}
        summary = [load(p/"summary.json") for p in directories]
        activity = [load(p/"window_activity.json")["windows"].get(key,{}).get("active",0) for p in directories]
        passed = (max(delta.values())<probe["all_parameter_max_abs_exclusive"] and
                  summary[0]["schedule_sha256"]==summary[1]["schedule_sha256"] and
                  all(s["zero_outside_roi_drift"] and s["steps"]==probe["steps"] for s in summary) and
                  (day!=target_day or all(activity)))
        rows.append(dict(date=day,steps=probe["steps"],max_by_parameter=delta,target_active_steps=activity,
                         exact=all(sha_bytes(a[k])==sha_bytes(b[k]) for k in legacy.PARAMS),passed=passed))
        print(day,delta,activity,passed,flush=True)
    passed = all(r["passed"] for r in rows)
    write_json(REPLAY,dict(passed=passed,dates=rows))
    return 0 if passed else 2


def gate():
    if not load(stage(24)/"control_preflight.json")["passed"]:
        raise ValueError("分窗执行路径验收未通过")
    for action in ("geometry","gradient"):
        path = stage(24)/"axial_response.json" if action=="geometry" else GRAD
        if not path.exists():
            if action=="gradient":
                numerical_gate().prepare()
            r = invoke(__file__,action)
            if r.returncode:
                return r.returncode
    if not load(GRAD)["test_passed"] or not load(stage(24)/"axial_response.json")["passed"]:
        return 2
    return 0 if REPLAY.exists() and load(REPLAY)["passed"] else replays()


def run_pilot():
    if not all((load(GRAD)["test_passed"],load(REPLAY)["passed"])):
        raise ValueError("硬门禁未通过")
    spec = acceptance()
    window = spec["comparison"]["window"]
    if not PLAN.exists():
        plan = [dict(group=g,date=d,path=str(target(g,d,"pilot"))) for d in window for g in ARMS]
        write_json(PLAN,dict(window=window,entries=plan,steps=spec["finetune_steps"]))
    def execute(row):
        g,d = row["group"],row["date"]
        if (target(g,d,"pilot")/"window_activity.json").exists():
            return
        result = invoke(__file__,"worker",g,d,"pilot",capture_output=True)
        log = LOG/"prediction"/f"pilot_{g}_{d}.log"
        log.write_text(result.stdout+result.stderr)
        if result.returncode:
            raise RuntimeError(f"续训失败：{log}")
        print("续训完成",g,d,flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(execute,load(PLAN)["entries"]))
    return 0


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("geometry","gradient","gate","pilot","worker"))
    p.add_argument("args",nargs="*")
    a = p.parse_args()
    if a.action=="geometry":
        raise SystemExit(geometry_gate())
    if a.action=="gradient":
        raise SystemExit(numerical_gate().run("gradient"))
    if a.action=="gate":
        raise SystemExit(gate())
    if a.action=="pilot":
        raise SystemExit(run_pilot())
    worker(*a.args)
