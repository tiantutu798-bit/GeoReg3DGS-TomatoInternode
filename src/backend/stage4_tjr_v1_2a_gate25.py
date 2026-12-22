"""以双精度几何参考验收真实 MPS 反传，原渲染参考保持单精度。"""

import argparse
import csv
from datetime import datetime
import subprocess
import sys

import numpy as np
import torch

from stage4_tjr_isolation import audit,invoke
from stage4_tjr_losses import junction,junction_loss
from stage4_tjr_protocol import TZ,write_json
from stage4_tjr_v1_2_gate25 import SoftTrial,Memory,PHASE_INPUTS as OLD_INPUTS
from stage4_tjr_v1_2_protocol import SPEC as OLD_CONFIG, SIGNATURE as OLD_SIGNATURE
from stage4_tjr_v1_2a_protocol import LOG,SIGNATURE,SPEC,acceptance,configure_isolation,load,stage

INPUTS=LOG/"prediction"/"gate25_inputs.json"


def cpu_branch(branch):
    result={}
    for k,v in branch.items():
        if isinstance(v,tuple):
            idx,w=v
            result[k]=(idx.cpu(),w.cpu().double())
        else:
            result[k]=v.cpu().double() if isinstance(v,torch.Tensor) else v
    return result


class ErratumTrial(SoftTrial):
    def differential(self,name):
        result=super().differential(name)
        cfg=self.spec["small_window"]
        criteria=self.spec["gates"]["G4-b"]
        rule=criteria["finite_difference"]
        epsilon=cfg["finite_difference_step_mm"]
        n=cfg["directions"]
        perturb=np.random.default_rng(self.spec["seeds"][0]).normal(size=(n,len(self.active),3))
        baseline=self.model.local["means"].detach().cpu().double()
        positive=cpu_branch(self.branch)
        negative=torch.stack([junction(baseline,cpu_branch(b))[1] for b in self.negatives]).detach()
        def eval64(x):
            base,attach,_=junction(x,positive)
            return junction_loss(base,attach) if name=="junc" else self.competition(base,attach,negative)

        for d,sample in zip(result["directions"],perturb):
            fd64=None
            if name in ("junc","comp"):
                offset=np.zeros_like(self.initial_means)
                offset[self.active]=sample/np.linalg.norm(sample)
                delta=epsilon*torch.from_numpy(offset).double()
                hi,lo=eval64(baseline+delta).item(),eval64(baseline-delta).item()
                fd64=(hi-lo)/(2*epsilon)
                d.update(positive_loss_fp64=hi,negative_loss_fp64=lo)
            fd=d["finite_difference"] if fd64 is None else fd64
            ad=d["autograd"]
            scale=max(abs(ad),abs(fd))
            error=abs(ad-fd)
            limit=rule["atol"]+rule["rtol"]*scale
            d.update(autograd_fp32=ad,float32_fd=d["finite_difference"],float64_fd=fd64,fd_ref=fd,
                     reference_dtype=rule["reference"][name],abs_error=error,rel_error=error/scale if scale else None,
                     error_limit=limit,passes_error_gate=error<=limit,sign_matches=ad*fd>0)
        result["sign_fraction"]=sum(d["sign_matches"] for d in result["directions"])/n
        result["max_relative_error"]=max(d["rel_error"] for d in result["directions"] if d["rel_error"] is not None)
        result["passed"]=(result["gradient_norm"]>=criteria["gradient_norm_min"]
                          and not result["outside_gradient_indices"]
                          and result["sign_fraction"]==criteria["sign_agreement"]
                          and all(d["passes_error_gate"] for d in result["directions"]))
        return result


def run():
    phases=load(INPUTS)
    configure_isolation()
    finish=audit(phases["files"],stage(25)/"opened_gate25.json")
    cfg=acceptance()
    memory=Memory()
    results={}
    evidence=dict(date_pair=phases["date_pair"],identity=phases["identity"],margin=phases["margin"],
                  started_at=datetime.now(TZ).isoformat(),losses=results,test_passed=False)
    summary=[]
    try:
        for scan in phases["scans"]:
            day=scan["date"]
            trial=ErratumTrial(scan,cfg,phases["margin"],memory)
            control=trial.update()
            results[day]=dict(node=scan["selected"]["node"],roi_count=len(trial.roi),losses={})
            for name in cfg["gates"]["G4-b"]["required_losses"]:
                diff=trial.differential(name)
                check=trial.anchor_check(diff) if name=="comp" else {"passed":True}
                updated=trial.update(name)
                compare=trial.compare_updates(updated,control)
                passed=diff["passed"] and check["passed"] and compare["passed"]
                results[day]["losses"][name]=dict(differential=diff,switch=compare,anchor_gradient=check,passed=passed)
                for d in diff["directions"]:
                    keys=("direction","autograd_fp32","float32_fd","float64_fd","fd_ref","reference_dtype",
                          "abs_error","rel_error","error_limit","passes_error_gate","sign_matches")
                    summary.append(dict(date=day,loss=name,**{k:d[k] for k in keys}))
                print(day,name,diff["gradient_norm"],diff["max_relative_error"],passed,flush=True)
                memory.swap_mark(f"{day}/{name}")
            del trial,control,updated
            torch.mps.empty_cache()
        evidence["test_passed"]=all(v["passed"] for row in results.values() for v in row["losses"].values())
    finally:
        evidence["resource"]=memory.finish()
        write_json(stage(25)/"gradient_evidence.json",evidence)
        if summary:
            with (stage(25)/"direction_audit.csv").open("x",newline="",encoding="utf-8-sig") as handle:
                writer=csv.DictWriter(handle,fieldnames=list(summary[0]))
                writer.writeheader()
                writer.writerows(summary)
        finish()
    return 0 if evidence["test_passed"] else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","start","run"))
    args=p.parse_args()
    if args.action=="prepare":
        acceptance()
        old=load(OLD_INPUTS)
        old["files"]=[str(SPEC),str(SIGNATURE),*[p for p in old["files"] if p not in (str(OLD_CONFIG),str(OLD_SIGNATURE))]]
        write_json(INPUTS,old)
        return 0
    if args.action=="run":
        return run()
    configure_isolation()
    try:
        invoke(sys.executable,__file__,"run")
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    return 0


if __name__=="__main__":
    raise SystemExit(main())
