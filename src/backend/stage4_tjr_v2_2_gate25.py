"""Run the inherited numerical gates against the v2.2 production loss."""

import argparse

import torch

import stage4_tjr_v2_1_gate25 as baseline
import stage4_tjr_v2_1_train as training
from stage4_tjr_v2_2_losses import axial_projection, xday_loss
from stage4_tjr_v2_2_protocol import SIGNATURE,SPEC,acceptance,configure_isolation,invoke,load,stage
from stage4_tjr_protocol import write_json
from stage4_tjr_roi import sha_bytes

MANIFEST = stage(25)/"gate_inputs.json"
GRADIENT = stage(25)/"gradient"/"gradient_evidence.json"
SHORT = stage(25)/"replay"/"short_replay.json"
ACTIVE_SHORT = stage(25)/"replay"/"axial_active_replay.json"
SHORT_INPUTS = stage(25)/"short_inputs.json"
PARENT_INPUTS = training.MANIFEST


class ProjectedTrial(baseline.LossTrial):
    def __init__(self,scan,spec,margin,memory):
        super().__init__(scan,spec,margin,memory)
        p = axial_projection(self.model.local["means"],self.branch)
        self.fixture["z"] = p[2].item()+float(self.center[2])+3.

    def verify_deadzone(self):
        means = self.model.local["means"]
        node = axial_projection(means,self.branch)
        fixture = dict(z=node[2].item()+float(self.center[2]))
        loss = xday_loss(means,self.branch,node,fixture,1,float(self.center[2]),self.spec["identity"])
        gradient = torch.autograd.grad(loss,means)[0]
        return dict(loss=loss.item(),gradient_max_abs=gradient.abs().max().item(),
                    passed=loss.item()==0. and gradient.abs().max().item()==0.)


def bind_gradient():
    baseline.SIGNATURE,baseline.SPEC = SIGNATURE,SPEC
    baseline.acceptance,baseline.configure_isolation,baseline.stage = acceptance,configure_isolation,stage
    baseline.MANIFEST,baseline.LossTrial,baseline.xday_loss = MANIFEST,ProjectedTrial,xday_loss


def bind_training():
    training.acceptance,training.configure_isolation,training.stage = acceptance,configure_isolation,stage
    training.GRADIENT,training.SHORT,training.xday_loss = GRADIENT,SHORT,xday_loss
    training.MANIFEST = SHORT_INPUTS

    def replay_invoker(script,*args):
        return invoke(__file__,*args)
    training.invoke = replay_invoker


def start_short():
    if not load(GRADIENT)["test_passed"]:
        raise ValueError("梯度门禁未通过")
    if not SHORT_INPUTS.exists():
        source = load(PARENT_INPUTS)
        source["files"] += [str(SPEC),str(SIGNATURE)]
        write_json(SHORT_INPUTS,source)
    setup = stage(25)/"replay"/"05-27"/"short-a"
    if setup.exists() and not (setup/"checkpoint.pt").exists():
        setup.rename(stage(25)/"replay"/"05-27"/"setup_attempt_blocked_by_whitelist")
    return training.short()


def active_replay():
    if not load(SHORT)["passed"]:
        raise ValueError("默认窗复现未通过")
    day = acceptance()["comparison"]["window"][0]
    roots = []
    for phase in ("short-a","short-b"):
        r = invoke(__file__,"worker","T3",792,day,phase)
        if r.returncode:
            return r.returncode
        roots.append(training.target("T3",792,day,phase))
    one,two = [torch.load(root/"checkpoint.pt",map_location="cpu",weights_only=True)["params"] for root in roots]
    delta = {k:(one[k]-two[k]).abs().max().item() for k in training.PARAMS}
    rows = [load(root/"axial_activity.json") for root in roots]
    schedule = [load(root/"summary.json")["schedule_sha256"] for root in roots]
    passed = (max(delta.values()) < acceptance()["gates"]["G4-d"]["short_probe"]["all_parameter_max_abs_exclusive"]
              and all(row["nonzero_axial_steps"]>0 for row in rows) and schedule[0]==schedule[1])
    write_json(ACTIVE_SHORT,dict(passed=passed,date=day,parameter_max_abs=delta,
               exact=all(sha_bytes(one[k])==sha_bytes(two[k]) for k in training.PARAMS),activity=rows))
    print("实际轴向活跃复现",day,delta,rows,passed,flush=True)
    return 0 if passed else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("start","gradient","short","active","worker"))
    p.add_argument("worker_args",nargs="*")
    args = p.parse_args()
    if not load(stage(24)/"axial_response.json")["passed"]:
        raise ValueError("轴向定向扰动未通过")
    if args.action=="gradient":
        bind_gradient()
        return baseline.run("gradient")
    bind_training()
    if args.action=="worker":
        group,seed,day,phase = args.worker_args
        if phase not in ("short-a","short-b"):
            raise ValueError("本入口仅用于第25项")
        activity = dict(configured_axial_steps=0,nonzero_axial_steps=0)
        def observed(means,branch,node,prior,sign,center_z,identity):
            value = xday_loss(means,branch,node,prior,sign,center_z,identity)
            if prior.get("z") is not None:
                with torch.no_grad():
                    height = sign*(axial_projection(means,branch)[2].item()+center_z)
                activity["configured_axial_steps"] += 1
                activity["nonzero_axial_steps"] += int(abs(height-prior["z"])>identity["z_deadzone_mm"])
            return value
        training.xday_loss = observed
        training.worker(group,int(seed),day,phase)
        write_json(training.target(group,int(seed),day,phase)/"axial_activity.json",activity)
        return 0
    if args.action=="short":
        return start_short()
    if args.action=="active":
        return active_replay()
    bind_gradient()
    baseline.prepare()
    result = invoke(__file__,"gradient")
    if result.returncode:
        return result.returncode
    return start_short()


if __name__=="__main__":
    raise SystemExit(main())
