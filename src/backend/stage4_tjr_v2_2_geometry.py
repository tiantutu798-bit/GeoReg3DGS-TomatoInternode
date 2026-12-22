"""Compare the analytic, autograd and centered finite axial response."""

import math
from pathlib import Path

import numpy as np
import torch

from stage4_tjr_isolation import audit
from stage4_tjr_losses import junction, weighted_mean
from stage4_tjr_preflight import digest
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_1_gate25 import branch
from stage4_tjr_v1_2a_gate25 import cpu_branch
from stage4_tjr_v1_2a_train import valid_axis
from stage4_tjr_v2_1_inputs import MANIFEST as OLD_INPUTS
from stage4_tjr_v2_2_losses import axial_projection, xday_loss
from stage4_tjr_v2_2_protocol import SIGNATURE,SPEC,acceptance,configure_isolation,load,old_stage,stage

PARTNERS = old_stage(24)/"supervision_plans.json"


def derivative(x, branch, perturb):
    low, high, near, far = [weighted_mean(x,*branch[k]) for k in ("stem_lower","stem_upper","petiole_near","petiole_far")]
    n_rate, f_rate = [weighted_mean(perturb,*branch[k]) for k in ("petiole_near","petiole_far")]
    axis = high-low
    axis = axis/axis.norm()
    heading = far-near
    direction = heading/heading.norm()
    change = f_rate-n_rate
    dbase = n_rate-branch["back_projection_mm"]*(change-torch.dot(change,direction)*direction)/heading.norm()
    return float((torch.dot(dbase,axis)*axis[2]).item())


def check(points, branch, sign, center_z, config, identity):
    x = points.detach().clone().requires_grad_()
    stems = set(branch["stem_lower"][0].tolist()+branch["stem_upper"][0].tolist())
    petiole = set(branch["petiole_near"][0].tolist()+branch["petiole_far"][0].tolist())
    exclusive = sorted(petiole-stems)
    step = config["finite_step_mm"]
    perturb = torch.zeros_like(x)
    perturb[exclusive,2] = float(sign)
    expected = sign*derivative(x.detach(),branch,perturb)
    p = axial_projection(x,branch)
    h = sign*(p[2]+center_z)
    old = junction(x,branch)[2]
    da = float((torch.autograd.grad(h,x,retain_graph=True)[0]*perturb).sum())
    dprev = float((torch.autograd.grad(sign*old[2],x,retain_graph=True)[0]*perturb).sum())
    fd = sign*float((axial_projection(x.detach()+step*perturb,branch)[2]
                    -axial_projection(x.detach()-step*perturb,branch)[2])/(2.*step))
    signs = []
    for offset in (-3.,0.,3.):
        loss = xday_loss(x,branch,old,dict(z=h.item()+offset),sign,center_z,identity)
        g = torch.autograd.grad(loss,x,retain_graph=True)[0]
        signs.append(dict(offset_mm=offset,loss=loss.item(),directional_value=(g*perturb).sum().item(),
                          max_abs_gradient=g.abs().max().item()))
    tol = config["float64_atol"]
    # Centered differences include a second-order truncation term for changing petiole direction.
    fd_tolerance = max(tol,step**2*max(1.,abs(expected)))
    passed = (expected>config["minimum_analytic_response"] and abs(da-expected)<=tol and
              abs(fd-expected)<=fd_tolerance and abs(dprev)<=tol and signs[0]["directional_value"]>0. and
              signs[1]["max_abs_gradient"]==0. and signs[1]["loss"]==0. and signs[2]["directional_value"]<0.)
    return dict(passed=passed,axial_height_mm=h.item(),old_response=dprev,
                autograd_response=da,analytic_response=expected,finite_difference=fd,
                exclusive_support=len(exclusive),loss_response=signs)


def synthetic(config,identity):
    for ang in config["synthetic_tilt_deg"]:
        t = math.radians(ang)
        x = torch.tensor([[-2*math.sin(t),0.,-2*math.cos(t)],[2*math.sin(t),0.,2*math.cos(t)],
                          [1.5,0.,.3],[3.5,0.,.7]],dtype=torch.float64)
        fixture = {k:(torch.tensor([i]),torch.ones(1,dtype=x.dtype))
                   for i,k in enumerate(("stem_lower","stem_upper","petiole_near","petiole_far"))}
        fixture.update(seed=torch.zeros(3,dtype=x.dtype),outward=torch.tensor([1.,0.,0.],dtype=x.dtype),
                       radius_mm=1.,back_projection_mm=1.5)
        yield dict(tilt_deg=ang,**check(x,fixture,1,0.,config,identity))


def main():
    configure_isolation()
    spec = acceptance()
    config = spec["engineering"]["axial_test"]
    days = config["positive_window"]
    plan = load(OLD_INPUTS)
    selected = {day:plan["scans"][day] for day in days}
    finish = audit([SPEC,SIGNATURE,OLD_INPUTS,PARTNERS,*[s["checkpoint"] for s in selected.values()]],
                   stage(24)/"opened_geometry.json")
    try:
        pairs = [r for r in load(PARTNERS)["partners"] if r["window"]==days and r["true"]["z"] is not None]
        real = []
        for day,scan in sorted(selected.items()):
            ckpt = Path(scan["checkpoint"])
            if digest(ckpt)!=scan["checkpoint_sha256"]:
                raise ValueError("共享检查点漂移")
            ck = torch.load(ckpt,map_location="cpu",weights_only=True)
            center = np.asarray(ck["center_mm"])
            means = ck["params"]["means"].numpy()[np.asarray(scan["roi_indices"])]
            x = torch.from_numpy(means).double()
            for pair in sorted((r for r in pairs if r["date"]==day),key=lambda r:r["node"]):
                b,_ = branch(valid_axis(scan["rows"][pair["node"]]),means,center)
                observed = check(x,cpu_branch(b),scan["height_sign"],float(center[2]),config,spec["identity"])
                real.append(dict(date=day,node=pair["node"],**observed))
        controls = list(synthetic(config,spec["identity"]))
        passed = bool(real) and all(r["passed"] for r in [*real,*controls])
        write_json(stage(24)/"axial_response.json",dict(passed=passed,synthetic=controls,real=real))
        print("轴向扰动",sum(r["passed"] for r in controls),len(controls),
              sum(r["passed"] for r in real),len(real),flush=True)
        return 0 if passed else 2
    finally:
        finish()


if __name__=="__main__":
    raise SystemExit(main())
