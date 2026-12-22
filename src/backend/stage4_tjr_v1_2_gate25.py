"""以封板的 v1.1 同一小窗验证更新后的竞争项和原交汇损失。"""

import argparse
from datetime import datetime
import subprocess
import sys

import numpy as np
import torch

from stage4_tjr_isolation import audit, invoke
from stage4_tjr_losses import junction
from stage4_tjr_protocol import TZ, write_json
from stage4_tjr_v1_1_gate25 import Trial, Memory, PHASE_INPUTS as PREVIOUS_INPUTS
from stage4_tjr_v1_1_protocol import DATE_PAIR, SPEC as PREVIOUS_SPEC, SIGNATURE as PREVIOUS_SIGNATURE
from stage4_tjr_v1_2_losses import competition_loss
from stage4_tjr_v1_2_protocol import LOG, SPEC, SIGNATURE, acceptance, configure_isolation, load, stage, verify_parent

PHASE_INPUTS = LOG / "gate25_inputs.json"


class SoftTrial(Trial):
    def __init__(self, scan, spec, margin, memory):
        super().__init__(scan,spec,margin,memory)
        with torch.no_grad():
            self.negative_anchors = torch.stack([junction(self.model.local["means"], n)[1] for n in self.negatives])
        positive = {idx for n in self.support_info[scan["selected"]["node"]].values() for idx in n["local_indices"]}
        all_indices = set(self.active.tolist())
        self.negative_only = self.roi[np.array(sorted(all_indices-positive), dtype=np.int64)]

    def competition(self, base, attach, negative):
        confidence = min(1.,max(self.margin,0.)) * self.scan["selected"]["candidate_quality"]
        return competition_loss(base,attach,negative,confidence,len(self.obs)/self.scan["total_views"],
                                self.spec["competition_margin_mm"],self.spec["competition_temperature_mm"])

    def loss(self, name, model):
        if name != "comp":
            return super().loss(name,model)
        base, attach, _ = self.target(model)
        return self.competition(base,attach,self.negative_anchors)

    def anchor_check(self, differential):
        base, attach, _ = self.target(self.model)
        negative = torch.stack([junction(self.model.local["means"], n)[1] for n in self.negatives])
        # 单独向可求导负锚点查询梯度，确认 detach 阻断的是该路径。
        variables = (base.detach().requires_grad_(), attach.detach().requires_grad_(),negative.detach().requires_grad_())
        gradients = torch.autograd.grad(self.competition(*variables),variables,allow_unused=True)
        polluted = sorted(set(differential["gradient"]["means"]["gaussian_indices"]) & set(self.negative_only.tolist()))
        return dict(negative_anchor_has_gradient=gradients[2] is not None, negative_only_active= polluted,
                    negative_only_indices=self.negative_only.tolist(),
                    positive_anchor_gradient_norm=gradients[1].norm().item(), base_gradient_norm=gradients[0].norm().item(),
                    passed=gradients[2] is None and not polluted)


def prepare():
    verify_parent()
    spec = acceptance()
    source = load(PREVIOUS_INPUTS)
    assert tuple(source["date_pair"])==DATE_PAIR and source["identity"]=="PN:2025-05-20:N04"
    assert source["margin"]>=spec["identity"]["confidence_min"]
    files = [str(SPEC),str(SIGNATURE), *[p for p in source["files"] if p not in (str(PREVIOUS_SPEC),str(PREVIOUS_SIGNATURE))]]
    source["files"] = sorted(set(files))
    write_json(PHASE_INPUTS,source)
    write_json(stage(25)/"window.json",dict(date_pair=source["date_pair"],selected=source["identity"], margin=source["margin"],
               scans=[dict(date=s["date"],node=s["selected"]["node"],neighbors=[r["node"] for r in s["hard_negatives"]],
                           visible_sectors=s["selected"]["visibility_sectors"], views=len(s["views"])) for s in source["scans"]]))


def run():
    inputs = load(PHASE_INPUTS)
    configure_isolation()
    finish = audit(inputs["files"],stage(25)/"opened_gate25.json")
    spec = acceptance()
    memory = Memory()
    report = dict(date_pair=inputs["date_pair"],identity=inputs["identity"],margin=inputs["margin"],
                  started_at=datetime.now(TZ).isoformat(), losses={}, test_passed=False,
                  operator="13_bfs_gaussians.render → gsplat.rasterization(render_mode=RGB+ED)")
    try:
        for data in inputs["scans"]:
            day = data["date"]
            trial = SoftTrial(data,spec,inputs["margin"],memory)
            control = trial.update()
            row = dict(node=data["selected"]["node"],hard_negatives=[x["node"] for x in data["hard_negatives"]],
                       roi_count=len(trial.roi),visible_view_count=len(trial.obs),mvs_depth_observations=trial.mvs_count,
                       branch_support=trial.support_info, active_direction_gaussian_indices=trial.roi[trial.active].tolist(),
                       initial_geometry=trial.geometry(trial.model),losses={})
            report["losses"][day] = row
            for name in spec["gates"]["G4-b"]["required_losses"]:
                diff = trial.differential(name)
                check = trial.anchor_check(diff) if name=="comp" else {"passed":True}
                test = trial.update(name)
                updates = trial.compare_updates(test,control)
                passed = diff["passed"] and updates["passed"] and check["passed"]
                row["losses"][name] = dict(differential=diff,switch=updates,anchor_gradient=check,passed=passed)
                print(day,name,diff["loss_value"],diff["gradient_norm"],diff["max_relative_error"],
                      diff["sign_fraction"],updates["depth_max_change_mm"],updates["reprojection_max_change_px"],passed,flush=True)
                memory.swap_mark(f"{day}/{name}")
            del trial,control,test
            torch.mps.empty_cache()
        report["test_passed"] = all(x["passed"] for d in report["losses"].values() for x in d["losses"].values())
    except Exception as exc:
        report["runtime_exception"] = dict(type=type(exc).__name__,message=str(exc))
        raise
    finally:
        report["resource"] = memory.finish()
        write_json(stage(25)/"gradient_evidence.json",report)
        finish()
    return 0 if report["test_passed"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","start","run"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "start":
        configure_isolation()
        try:
            invoke(sys.executable,__file__,"run")
        except subprocess.CalledProcessError as exc:
            return exc.returncode
    else:
        return run()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
