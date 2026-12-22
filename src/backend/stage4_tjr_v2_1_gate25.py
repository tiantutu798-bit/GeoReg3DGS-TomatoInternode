"""Exercise production losses with MPS gradients and independent finite differences."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from stage4_tjr_isolation import audit
from stage4_tjr_losses import junction, junction_loss
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_1_gate25 import Memory, Trial
from stage4_tjr_v1_2_gate25 import PHASE_INPUTS as BASE_INPUTS, SoftTrial
from stage4_tjr_v1_2a_gate25 import cpu_branch
from stage4_tjr_v2_1_losses import horizontal_direction, serial_mv, xday_loss
from stage4_tjr_v2_1_protocol import SIGNATURE, SPEC, acceptance, configure_isolation, invoke, load, stage

MANIFEST = stage(25)/"gate_inputs.json"


class LossTrial(SoftTrial):
    def __init__(self, scan, spec, margin, memory):
        sorted_scan = dict(scan, selected=dict(scan["selected"],
                           observations=sorted(scan["selected"]["observations"],key=lambda r:r["image"])))
        super().__init__(sorted_scan, spec, margin, memory)
        assert all(o["w"]==o["h"]==32 for o in self.obs)
        for obs in self.obs:
            obs["pixel_uv"] = obs["pixel"].cpu().tolist()
        _, _, node = self.target(self.model)
        height = float(node[2].item()+self.center[2])
        p, q = horizontal_direction(self.model.local["means"],self.branch).detach().cpu().tolist()
        self.fixture = dict(z=height+3.,az=[(p-q)*.5**.5,(p+q)*.5**.5])

    def loss(self, name, model):
        if name == "mv":
            _, attach, _ = self.target(model)
            return serial_mv(attach,self.obs,model.full(),self.memory)
        if name == "xday":
            _, _, node = self.target(model)
            return xday_loss(model.local["means"], self.branch, node, self.fixture,
                             1, float(self.center[2]), self.spec["identity"])
        return super().loss(name,model)

    def differential(self, name):
        result = Trial.differential(self,name)
        cfg = self.spec["small_window"]
        gate = self.spec["gates"]["G4-b"]
        rule = gate["finite_difference"]
        eps = cfg["finite_difference_step_mm"]
        positive = cpu_branch(self.branch)
        baseline = self.model.local["means"].detach().cpu().double()
        negative = self.negative_anchors.cpu().double()
        perturb = np.random.default_rng(self.spec["seeds"][0]).normal(size=(cfg["directions"],len(self.active),3))

        def loss64(means):
            base, attach, node = junction(means,positive)
            if name == "junc":
                return junction_loss(base,attach)
            if name == "comp":
                return self.competition(base,attach,negative)
            return xday_loss(means,positive,node,self.fixture,1,float(self.center[2]),self.spec["identity"])

        for item, v in zip(result["directions"],perturb):
            fd = item["finite_difference"]
            if name != "mv":
                delta = torch.zeros_like(baseline)
                delta[self.active] = torch.from_numpy(v/np.linalg.norm(v))*eps
                fd = (loss64(baseline+delta).item()-loss64(baseline-delta).item())/(2*eps)
            ad = item["autograd"]
            scale = max(abs(ad),abs(fd))
            absolute = abs(ad-fd)
            limit = rule["atol"]+rule["rtol"]*scale
            item.update(reference_dtype=rule["reference"][name], fd_reference=fd, error_abs=absolute,
                        error_relative=absolute/scale if scale else None, tolerance=limit,
                        sign_matches=fd*ad>0, passed=fd*ad>0 and absolute<=limit)
        result["passed"] = (result["gradient_norm"]>=gate["gradient_norm_min"]
                            and not result["outside_gradient_indices"] and all(r["passed"] for r in result["directions"]))
        return result

    def verify_deadzone(self):
        means = self.model.local["means"]
        _, _, node = self.target(self.model)
        fixture = dict(z=float(node[2].item()+self.center[2]))
        value = xday_loss(means,self.branch,node,fixture,1,float(self.center[2]),self.spec["identity"])
        gradient = torch.autograd.grad(value,means)[0]
        return dict(loss=float(value.item()),gradient_max_abs=float(gradient.abs().max().item()),
                    passed=value.item()==0. and gradient.abs().max().item()==0.)


def prepare():
    spec = acceptance()
    baseline = load(BASE_INPUTS)
    scans = baseline["scans"]
    files = [SPEC,SIGNATURE, *[Path(row["checkpoint"]) for row in scans],
             *[Path(p) for row in scans for p in row["views"].values()]]
    if [row["date"] for row in scans] != spec["small_window"]["date_priority"][0]:
        raise ValueError("冻结默认窗与预注册不符")
    baseline["files"] = sorted(set(map(str,files)))
    write_json(MANIFEST,baseline)


def run(label):
    configure_isolation()
    manifest = load(MANIFEST)
    folder = stage(25)/label
    folder.mkdir(parents=True,exist_ok=False)
    finish = audit([*manifest["files"],MANIFEST],folder/"opened.json")
    memory = Memory()
    evidence = dict(test_passed=False, scans={})
    rows = []
    try:
        spec = acceptance()
        for scan in manifest["scans"]:
            trial = LossTrial(scan,spec,manifest["margin"],memory)
            base = trial.update()
            scan_report = dict(node=scan["selected"]["node"],roi_gaussians=len(trial.roi),
                               fixture=trial.fixture,deadzone=trial.verify_deadzone(),losses={})
            evidence["scans"][scan["date"]] = scan_report
            for name in spec["gates"]["G4-b"]["required_losses"]:
                diff = trial.differential(name)
                switch = trial.compare_updates(trial.update(name),base)
                anchors = trial.anchor_check(diff) if name=="comp" else dict(passed=True)
                passed = diff["passed"] and switch["passed"] and anchors["passed"]
                scan_report["losses"][name] = dict(differential=diff,switch=switch,anchor_gradient=anchors,passed=passed)
                rows.extend(dict(date=scan["date"],loss=name,**direction) for direction in diff["directions"])
                print(scan["date"],name,sum(d["passed"] for d in diff["directions"]),len(diff["directions"]),
                      switch["passed"],anchors["passed"],passed,flush=True)
                memory.swap_mark(f"{scan['date']}/{name}")
            del trial, base
            torch.mps.empty_cache()
        evidence["directions_passed"] = sum(d["passed"] for d in rows)
        evidence["directions_observed"] = len(rows)
        evidence["test_passed"] = (evidence["directions_passed"]==spec["gates"]["G4-b"]["required_directions"]
                                  and all(s["deadzone"]["passed"] and all(r["passed"] for r in s["losses"].values())
                                          for s in evidence["scans"].values()))
    except Exception as error:
        evidence["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        evidence["resource"] = memory.finish()
        write_json(folder/"gradient_evidence.json",evidence)
        if rows:
            with (folder/"direction_audit.csv").open("x",encoding="utf-8-sig",newline="") as file:
                out = csv.DictWriter(file,fieldnames=list(rows[0]))
                out.writeheader()
                out.writerows(rows)
        finish()
    return 0 if evidence["test_passed"] else 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","start","run"))
    p.add_argument("--label",default="gradient")
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "start":
        raise SystemExit(invoke(__file__,"run","--label",args.label).returncode)
    else:
        raise SystemExit(run(args.label))
