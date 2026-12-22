"""Freeze shared BFS ROI and matched versus sham supervision plans."""

from collections import defaultdict
from collections.abc import Iterable
import csv
from pathlib import Path

import numpy as np
import torch

from stage4_tjr_isolation import audit
from stage4_tjr_preflight import ROOT, digest, project_path
from stage4_tjr_protocol import write_json
from stage4_tjr_roi import select_roi
from stage4_tjr_v1_1_protocol import V1_FREEZE, V1_INPUTS, V1_OBSERVATIONS
from stage4_tjr_v1_2a_inputs import allowed
from stage4_tjr_v1_2a_train import valid_axis
from stage4_tjr_v2_0_alignment import horizontal, map_height, read_csv, rotation, transform, window
from stage4_tjr_v2_1_protocol import CANDIDATES,MATCHES,LOG,SIGNATURE,SPEC,acceptance,configure_isolation,load,stage

MANIFEST = LOG/"prediction"/"training_inputs.json"
PRIORS = stage(24)/"prior_qualification.json"


def eligibility(node, by_node):
    if not allowed(node) or valid_axis(node) is None:
        return False
    return sum(valid_axis(by_node[item["node"]]) is not None for item in node["competition"])>=2


def vectors(selected, hemisphere):
    if not selected:
        return None
    average = np.asarray(selected,dtype=float).mean(0)
    norm = np.linalg.norm(average)
    if norm > 1e-10:
        return (average/norm).tolist()
    return list(hemisphere) if hemisphere is not None else None


def merge(priors):
    heights = [r["z"] for r in priors if r["z"] is not None]
    headings = [r["az"] for r in priors if r["az"] is not None]
    return dict(z=float(np.mean(heights)) if heights else None,az=vectors(headings,headings[0] if headings else None))


def pair_priors(evidence, by_day, local_day, partner_day, partner, single_sham=False):
    neighbor = by_day[partner_day][partner]
    inverse = local_day == evidence["date_from"]
    az = neighbor["azimuth"]
    h = neighbor["height"]
    if evidence["use_azimuth"] and az is not None:
        u = transform(evidence["rotation"],horizontal(az),inverse)
        if single_sham:
            u = transform(rotation(137.5),u)
    else:
        u = None
    z = map_height(h,evidence["fit"],inverse) if evidence["use_axial"] else None
    if z is not None and single_sham:
        alternative = min(((abs(node["height"]-h),name,node["height"])
                           for name,node in sorted(by_day[partner_day].items())
                           if abs(node["height"]-h)>1e-6 and node["axis_order"]==0 and node["allowed"]),
                          default=None)
        if alternative is None:
            return None
        z += map_height(alternative[2],evidence["fit"],inverse)-map_height(h,evidence["fit"],inverse)
    return dict(z=z,az=u)


def plan(spec, prior, graph, observations):
    partners = defaultdict(list)
    evidence = []
    for day, scan in sorted(graph["scans"].items()):
        for row in scan["nodes"]:
            row["allowed"] = eligibility(observations[day[5:]][row["id"]],observations[day[5:]])
    by_day = {day[5:]:{n["id"]:n for n in scan["nodes"]} for day,scan in sorted(graph["scans"].items())}
    pool = defaultdict(list)
    for link in sorted(read_csv(MATCHES),key=lambda e:(window(e),e["source_node"],e["target_node"])):
        if link["status"] == "matched" and float(link["margin"])>=spec["identity"]["matched_margin_min"]:
            pool[window(link)].append(link)
    for win in prior["windows"]:
        a,b = win["date_from"],win["date_to"]
        for day,neighbor,left,right in ((a,b,"source_node","target_node"),(b,a,"target_node","source_node")):
            cases = []
            for entry in pool[a,b]:
                node,p = entry[left],entry[right]
                if not by_day[day][node]["allowed"]:
                    continue
                raw = pair_priors(win,by_day,day,neighbor,p)
                cases.append((node,p,float(entry["margin"]),raw))
            bins = defaultdict(list)
            for i, (_,_,_,raw) in enumerate(cases):
                bins[tuple(raw[k] is not None for k in ("z","az"))].append(i)
            for mask, indices in sorted(bins.items()):
                for i,j in zip(indices,indices[1:]+indices[:1]):
                    node,p,margin,true = cases[i]
                    q = cases[j][1]
                    wrong = pair_priors(win,by_day,day,neighbor,q,single_sham=i==j) if any(mask) else true
                    evaluable = wrong is not None and wrong != true and any(mask)
                    # Paired mask: if a term cannot be perturbed, common eligibility excludes it in both arms.
                    true_used = true if evaluable else dict(z=None,az=None)
                    wrong_used = wrong if evaluable else dict(z=None,az=None)
                    weight = min(1.,max(.25,margin/.5))
                    pair = dict(window=[a,b],partner=p,sham_partner=q,margin=margin,weight=weight,
                                true=true_used,wrong=wrong_used,evaluable=evaluable)
                    partners[day,node].append(pair)
                    evidence.append(dict(date=day,node=node,**pair))
    plans = {}
    for day, by_node in sorted(observations.items()):
        arms = {key:[] for key in ("T2","T3","T4")}
        for node,row in sorted(by_node.items()):
            if not eligibility(row,by_node):
                continue
            arms["T2"].append(dict(node=node,weight=1.,priority=True,prior=dict(z=None,az=None)))
            matched = partners[day,node]
            if matched:
                weight = max(p["weight"] for p in matched)
                for arm, key in (("T3","true"),("T4","wrong")):
                    arms[arm].append(dict(node=node,weight=weight,priority=True,prior=merge([p[key] for p in matched])))
            elif row["candidate_quality"] >= spec["identity"]["fallback_quality_min"] and row["visibility_sectors"] >= spec["identity"]["fallback_sectors_min"]:
                item = dict(node=node,weight=.25*row["candidate_quality"],priority=False,prior=dict(z=None,az=None))
                arms["T3"].append(item)
                arms["T4"].append(item)
        plans[day] = arms
    return plans,evidence


def prepare():
    configure_isolation()
    scan_inputs = load(V1_INPUTS)["scans"]
    checkpoints = {r["date"]:r for r in load(V1_FREEZE)["checkpoints"]}
    files = [SPEC,SIGNATURE,V1_INPUTS,V1_FREEZE,V1_OBSERVATIONS,PRIORS,project_path(CANDIDATES),project_path(MATCHES)]
    for data in scan_inputs.values():
        files.extend([data["checkpoint"],data["initialization"],*data["views"]])
    finish = audit(files,stage(24)/"opened_training_plan.json")
    try:
        spec = acceptance()
        prior = load(PRIORS)
        if not prior["geometry_passed"]:
            raise ValueError("坐标核验未通过")
        graph = load(project_path(CANDIDATES))
        observations = {d:{r["node"]:r for r in rows} for d,rows in sorted(load(V1_OBSERVATIONS)["dates"].items())}
        plans, pairs = plan(spec,prior,graph,observations)
        scans, train_files, coverage = {}, [SPEC,SIGNATURE], []
        for day, arms in sorted(plans.items()):
            data = scan_inputs[day]
            path = project_path(data["checkpoint"]).resolve()
            if digest(path)!=checkpoints[day]["sha256"]:
                raise ValueError(f"共享检查点哈希变化：{day}")
            checkpoint = torch.load(path,map_location="cpu",weights_only=True)
            center = np.array(checkpoint["center_mm"])
            with np.load(project_path(data["initialization"])) as init:
                np.testing.assert_allclose(center,init["center_mm"],atol=1e-7,rtol=0)
            rows = observations[day]
            centers = [r["xyz_mm"] for _,r in sorted(rows.items()) if allowed(r)]
            roi = select_roi(checkpoint["params"]["means"].numpy(),np.asarray(centers).reshape(-1,3)-center,
                             spec["roi_radius_mm"])
            views = sorted(str(project_path(v).resolve()) for v in data["views"])
            train_files.extend([path,*views])
            scans[day] = dict(checkpoint=str(path),checkpoint_sha256=checkpoints[day]["sha256"],
                              height_sign=graph["scans"][f"2025-{day}"]["board_plant_side_z_sign"],
                              roi_indices=roi.tolist(),roi_centers=centers,views=views,rows=rows)
            true = arms["T3"]
            coverage.append(dict(date=day,allowed_count=len(centers),roi_gaussians=int(len(roi)),
                                 eligible_T2=len(arms["T2"]),
                                 matched_T3=sum(r["priority"] for r in true),
                                 fallback_T3=sum(not r["priority"] for r in true),
                                 active_axis=sum(r["prior"]["z"] is not None for r in true),
                                 active_azimuth=sum(r["prior"]["az"] is not None for r in true)))
        write_json(MANIFEST,dict(scans=scans,plans=plans,files=sorted(set(map(str,train_files)))))
        write_json(stage(24)/"supervision_plans.json",dict(coverage=coverage,partners=pairs,positive_window=prior["positive_window"]))
        with (stage(24)/"daily_supervision_coverage.csv").open("x",encoding="utf-8-sig",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(coverage[0]))
            writer.writeheader()
            writer.writerows(coverage)
        print("固定 ROI 与预测监督计划已生成",[(d["date"],d["active_axis"],d["active_azimuth"]) for d in coverage],flush=True)
    finally:
        finish()


if __name__ == "__main__":
    prepare()
