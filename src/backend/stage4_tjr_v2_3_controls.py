"""Build and test isolated target-window controls before reference scoring."""

from collections import defaultdict
from copy import deepcopy
from math import copysign
from pathlib import Path

import numpy as np
import torch

from stage4_tjr_isolation import audit
from stage4_tjr_losses import junction
from stage4_tjr_preflight import digest,project_path
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_1_gate25 import branch
from stage4_tjr_v1_2a_gate25 import cpu_branch
from stage4_tjr_v1_2a_train import valid_axis
from stage4_tjr_v2_0_alignment import map_height
from stage4_tjr_v2_1_inputs import MANIFEST as SOURCE
from stage4_tjr_v2_1_protocol import CANDIDATES,stage as prior_stage
from stage4_tjr_v2_2_losses import axial_projection
from stage4_tjr_v2_3_losses import window_terms,xday_loss
from stage4_tjr_v2_3_protocol import LOG,SIGNATURE,SPEC,acceptance,configure_isolation,load,stage

PARTNERS = prior_stage(24)/"supervision_plans.json"
PRIOR_EVIDENCE = prior_stage(24)/"prior_qualification.json"
INPUTS = LOG/"prediction"/"training_inputs.json"
ARMS = ("T3","T3-off","T4-dir")


def checked_checkpoint(scan):
    path = Path(scan["checkpoint"])
    if digest(path)!=scan["checkpoint_sha256"]:
        raise ValueError(f"共享检查点变化：{path}")
    ck = torch.load(path,map_location="cpu",weights_only=True)
    local = ck["params"]["means"].numpy()[np.asarray(scan["roi_indices"])]
    return local,np.asarray(ck["center_mm"])


def force(residual,identity):
    dead,beta = identity["z_deadzone_mm"],identity["z_huber_beta_mm"]
    return copysign(min(1.,max(0.,abs(residual)-dead)/beta),residual)


def real_controls(cfg,windows,links,graph,inputs,heights):
    rule = cfg["comparison"]["real_screen"]
    results = []
    for window,evidence in sorted(windows.items()):
        days = {}
        for day,partner_day in (window,window[::-1]):
            neighbors = graph[f"2025-{partner_day}"]["nodes"]
            by = {r["id"]:r for r in neighbors}
            ranks = defaultdict(list)
            for node in sorted(neighbors,key=lambda r:(r["axis_order"],r["branch_id"],r["height"],r["id"])):
                ranks[node["axis_order"],node["branch_id"]].append(node["id"])
            legal = {r["node"] for r in inputs["plans"][partner_day]["T2"]}
            checked = []
            pairs = {(r["node"],r["partner"]):r for r in links if r["date"]==day and tuple(r["window"])==window}
            for (node,real),item in sorted(pairs.items()):
                if real not in legal or item["true"]["z"] is None:
                    continue
                r = by[real]
                line = ranks[r["axis_order"],r["branch_id"]]
                i = line.index(real)
                h = heights[day,node]
                original = force(h-item["true"]["z"],cfg["identity"])
                for j in (i-1,i+1):
                    if not 0<=j<len(line):
                        continue
                    alt = line[j]
                    gap = abs(by[alt]["height"]-r["height"])
                    target = map_height(by[alt]["height"],evidence["fit"],inverse=day==window[0])
                    alternative = force(h-target,cfg["identity"])
                    reasons = []
                    if alt not in legal or gap<cfg["min_candidate_spacing_mm"]:
                        reasons.append("同日支持不足或近重复")
                    if not original or not alternative:
                        reasons.append("至少一组位于死区")
                    scale = max(abs(original),abs(alternative))
                    if scale and min(abs(original),abs(alternative))/scale<rule["min_effect_strength_ratio"]:
                        reasons.append("梯度范数比不足")
                    if not scale or abs(original-alternative)/scale<rule["min_relative_gradient_difference"]:
                        reasons.append("梯度差不足")
                    checked.append(dict(node=node,real=real,donor=alt,neighbor_gap_mm=gap,
                                        true_force=original,wrong_force=alternative,reasons=reasons))
            # Availability only: an empty side already rules out any paired assignment.
            days[day] = dict(candidates=len(pairs),options=[r for r in checked if not r["reasons"]],all=checked)
        results.append(dict(window=window,axis=evidence["use_axial"],azimuth=evidence["use_azimuth"],
                            comparable=evidence["use_axial"] and all(v["options"] for v in days.values()),days=days))
    return results


def build(inputs, links, window, heights):
    selected = set(window)
    key = "→".join(window)
    by_node = defaultdict(list)
    for r in links:
        if r["date"] in selected and any(v is not None for v in r["true"].values()):
            by_node[r["date"],r["node"]].append(r)
    for d in window:
        rows = deepcopy(inputs["plans"][d]["T3"])
        for arm in ARMS:
            built = []
            for item in deepcopy(rows):
                node = item["node"]
                available = sorted(by_node[d,node],key=lambda row:row["window"])
                terms = []
                for pair in available:
                    target = pair["true"].copy()
                    tag = "→".join(pair["window"])
                    enable = True
                    if tag==key:
                        if target["az"] is not None:
                            raise ValueError("预注册轴向正窗出现方位项")
                        enable = arm!="T3-off"
                        if arm=="T4-dir":
                            target["z"] = 2*heights[d,node]-target["z"]
                    terms.append(dict(window=tag,prior=target,enabled=enable,scale=1./len(available)))
                item["prior"] = dict(terms=terms)
                built.append(item)
            inputs["plans"][d][arm] = built


def verify_arms(inputs,window,identity,xyz_cache,branches):
    name = "→".join(window)
    results = []
    for day in window:
        x,center = xyz_cache[day]
        scan = inputs["scans"][day]
        sign = scan["height_sign"]
        for items in zip(*(inputs["plans"][day][arm] for arm in ARMS)):
            n = items[0]["node"]
            if any({k:v for k,v in item.items() if k!="prior"}!={k:v for k,v in items[0].items() if k!="prior"}
                   for item in items[1:]):
                raise ValueError("组别同候选和权重不一致")
            b = branches[day,n]
            _,_,node = junction(x,b)
            others = [[p for p in item["prior"]["terms"] if p["window"]!=name] for item in items]
            if others[0]!=others[1] or others[0]!=others[2]:
                raise ValueError("邻窗分量或固定分母改变")
            argv = (sign,float(center[2]),identity)
            terms = [window_terms(x,b,node,item["prior"],*argv) for item in items]
            for key in terms[1]:
                values = [v[key] for v in terms]
                grads = [torch.autograd.grad(v,x,retain_graph=True)[0] for v in values]
                assert all(torch.equal(values[0],v) and torch.equal(grads[0],g) for v,g in zip(values[1:],grads[1:]))
            assert name not in terms[1]
            if name not in terms[0]:
                continue
            g0,g1 = [torch.autograd.grad(t[name],x,retain_graph=True)[0] for t in (terms[0],terms[2])]
            active = g0.norm().item()>0
            error = (g0+g1).abs().max().item()
            assert active==(g1.norm().item()>0) and error<1e-12
            # Verify dispatch uses the same built terms as the production training call.
            for i,item in enumerate(items):
                res = xday_loss(x,b,node,item["prior"],*argv)
                assert (res is None and not terms[i]) or torch.equal(res,sum(terms[i].values()))
            results.append(dict(day=day,node=n,active=active,true_gradient_l2=g0.norm().item(),
                                mirrored_gradient_l2=g1.norm().item(),opposite_error=error))
    return results


def main():
    torch.set_num_threads(1)
    configure_isolation()
    inputs = load(SOURCE)
    spec = acceptance()
    qualified = {(r["date_from"],r["date_to"]):r for r in load(PRIOR_EVIDENCE)["windows"]
                 if r["use_axial"] or r["use_azimuth"]}
    actual_days = sorted({d for w in qualified for d in w})
    permit = [SOURCE,SPEC,SIGNATURE,PARTNERS,PRIOR_EVIDENCE,project_path(CANDIDATES),
              *[inputs["scans"][d]["checkpoint"] for d in actual_days]]
    end = audit(permit,stage(24)/"opened_controls.json")
    try:
        links = [p for p in load(PARTNERS)["partners"] if tuple(p["window"]) in qualified]
        graph = load(project_path(CANDIDATES))["scans"]
        heights,xyz_cache,branches = {},{},{}
        target = spec["comparison"]["window"]
        for day in actual_days:
            s = inputs["scans"][day]
            local,center = checked_checkpoint(s)
            x = torch.from_numpy(local).double().requires_grad_()
            nodes = sorted({r["node"] for r in links if r["date"]==day and r["true"]["z"] is not None}
                           | ({r["node"] for r in inputs["plans"][day]["T3"]} if day in target else set()))
            for n in nodes:
                b,_ = branch(valid_axis(s["rows"][n]),local,center)
                b = cpu_branch(b)
                heights[day,n] = (axial_projection(x,b)[2].item()+center[2])*s["height_sign"]
                if day in target:
                    branches[day,n] = b
            if day in target:
                xyz_cache[day] = (x,center)
        observations = real_controls(spec,qualified,links,graph,inputs,heights)
        build(inputs,links,target,heights)
        tests = verify_arms(inputs,target,spec["identity"],xyz_cache,branches)
        counts = {d:sum(r["day"]==d and r["active"] for r in tests) for d in target}
        assert all(counts.values())
        inputs["files"] = sorted(set(inputs["files"]+[str(SPEC),str(SIGNATURE)]))
        write_json(INPUTS,inputs)
        matches = [row["window"] for row in observations if row["comparable"] and row["window"] not in
                   [tuple(w) for w in spec["prior_validation"]["negative_windows"]]]
        write_json(stage(24)/"control_preflight.json",dict(passed=True,scope="预测侧，0 个训练步",
                   active_by_day=counts,separate_window_tests=tests,
                   real_eligible_windows=matches,real_controls=observations))
        print("目标窗梯度",counts,"真实错配双侧可评窗",matches,flush=True)
    finally:
        end()


if __name__=="__main__":
    main()
