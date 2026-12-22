"""Apply a common observation-based candidate gate before the unchanged R4."""

import argparse
from copy import deepcopy
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np

from ita_common import csv_read,csv_write,windows,NODE_FIELDS,EDGE_FIELDS
from stage4_tjr_isolation import audit
from stage4_tjr_preflight import project_path
from stage4_tjr_protocol import write_json
from stage4_tjr_supervision import data_for_scan
from stage4_tjr_v1_1_protocol import V1_CONFIG,V1_INPUTS
from stage4_tjr_v2_1_pilot_score import PREV_CONFIG
from stage4_tjr_v2_1_protocol import CANDIDATES
from stage4_tjr_v2_2_negative_run import PLAN,ARMS
from stage4_tjr_v2_2_protocol import ROOT,SIGNATURE,SPEC,acceptance,configure_isolation,load,old_stage,stage

FRAMES = import_module("16_ita_alignment_and_candidates_v7_3")
SCORE = import_module("20_ita_scoring")
R4 = import_module("17_ita_baselines")
STAGES = ("extract_v7_4","extract_v7_5","extract_v7_6","b2_attachment")


def trace(point, paths):
    result = {}
    for step,file in paths.items():
        candidates = [(float(np.linalg.norm(np.subtract(point,[float(r[f"{k}_mm"]) for k in "xyz"]))),r["node"],r)
                      for r in csv_read(file)]
        if not candidates:
            result[step] = None
            continue
        distance,node,r = min(candidates,key=lambda row:(row[0],row[1]))
        result[step] = dict(node=node,distance_mm=distance,evidence=r["evidence_channel"],
                            route=r.get("prediction_route"),score=float(r["score"]))
    return result


def gate_scan(raw, base, observations, depth_spec, spec, files):
    baseline_nodes = base["nodes"]
    xyz = {r["id"]:r["xyz"] for r in raw["nodes"]}
    hits = SCORE.daily_assignment(xyz,baseline_nodes,spec["candidate_admission"]["correspondence_mm"])
    support = data_for_scan(observations,{}, {r["id"]:r for r in raw["nodes"]},{},depth_spec)
    thresholds = spec["independent_visible_views_min"]
    rows = {}
    for record in support:
        node = record["node"]
        raw_node = next(r for r in raw["nodes"] if r["id"]==node)
        sectors = record["visibility_sectors"]
        matched = hits.get(node)
        enough = raw_node["azimuth"] is not None and sectors>=thresholds
        rows[node] = dict(kept=bool(matched or enough),frozen_match=matched,views=record["visible_views"],
                          sectors=sectors,native_azimuth=raw_node["azimuth"],observations=record["observations"],
                          prediction_route=raw_node["prediction_route"],
                          trace=trace(xyz[node],files) if matched is None else {})
    filtered = deepcopy(raw)
    retain = {n for n,row in rows.items() if row["kept"]}
    parent = {n["id"]:n["parent_node"] for n in filtered["nodes"]}
    filtered["nodes"] = [n for n in filtered["nodes"] if n["id"] in retain]
    for n in filtered["nodes"]:
        p = n["parent_node"]
        while p and p not in retain:
            p = parent[p]
        n["parent_node"] = p
    filtered["edges"] = [e for e in filtered["edges"] if e["lower"] in retain and e["upper"] in retain]
    return filtered,rows


def associate(graph,alignments):
    nodes,edges,history = [],[],{}
    for frame in alignments:
        a,b = (graph["scans"][frame[k]] for k in ("date_from","date_to"))
        nr,er,_ = R4.baseline_pair(a,b,frame,"R4",(None,None),history)
        nodes.extend(nr)
        edges.extend(er)
        history = R4.unresolved_history(a,nr)
    return nodes,edges


def write_variant(out,variant,graph,alignments):
    node,edge = associate(graph,alignments)
    write_json(out/f"{variant}_graph.json",graph)
    csv_write(out/f"{variant}_nodes.csv",node,NODE_FIELDS)
    csv_write(out/f"{variant}_edges.csv",edge,EDGE_FIELDS)
    counts = {}
    for first,last in windows(graph):
        label = f"{first[5:]}→{last[5:]}"
        counts[label] = [sum((r["date_from"],r["date_to"])==(first,last) and r["status"]=="matched"
                             for r in item) for item in (node,edge)]
    return counts


def inputs(mode,group):
    plan_path = PLAN if mode=="current" else old_stage(26)/"pilot"/"run_plan.json"
    plan = load(plan_path)
    source_group = "T0" if mode=="archive" and group=="T1" else group
    run = {r["date"]:Path(r["path"]) for r in plan["entries"] if r["group"]==source_group}
    paths = [SPEC,SIGNATURE,V1_CONFIG,V1_INPUTS,PREV_CONFIG,project_path(CANDIDATES),plan_path]
    scoped = {}
    source = load(V1_INPUTS)["scans"]
    extraction = load(PREV_CONFIG)
    for day,folder in sorted(run.items()):
        desc = folder/"extracted.json"
        surface = ROOT/load(desc)["surface"]
        paths.extend(extraction[day]["files"])
        files = {step:folder/step/"nodes.csv" for step in STAGES}
        paths.extend([desc,surface,*files.values(),folder/"b2_attachment"/"sections.csv",folder/"b2_attachment"/"edges.csv"])
        scan = dict(source[day],nodes=str(files["b2_attachment"]),sections=str(folder/"b2_attachment"/"sections.csv"))
        paths.extend([scan[k] for k in ("poses","calibration","ridges","initialization")])
        paths.extend([*scan["masks"],*scan["renders"],*scan["views"]])
        cfg = extraction[day]
        graph = dict(B2=str(surface),B2_candidates=folder/"b2_attachment",poses=cfg["poses"],calibration=cfg["calibration"],
                     mask_images=str(Path(cfg["masks"])/"plant_masks"),masks=cfg["masks"])
        scoped[day] = dict(scan=scan,graph=graph,files=files)
    return paths,scoped


def run(mode,group):
    configure_isolation()
    cv2.setNumThreads(2)
    allow,scoped = inputs(mode,group)
    out = stage(26)/mode/"admission"/group
    out.mkdir(parents=True,exist_ok=False)
    finish = audit(allow,out/"opened_admission.json")
    try:
        frozen = load(project_path(CANDIDATES))["scans"]
        spec,early = acceptance(),load(V1_CONFIG)
        raw,admitted = {"scans":{}},{"scans":{}}
        dates = [f"2025-{d}" for d in sorted(scoped)]
        evidence = {}
        for arm in (raw,admitted):
            arm.update(plant="BFS",backend="B2",dates=dates)
        for day,record in sorted(scoped.items()):
            date = f"2025-{day}"
            original = FRAMES.scan_data(record["graph"],"B2")
            filtered,evidence[date] = gate_scan(original,frozen[date],record["scan"],early,spec,record["files"])
            raw["scans"][date] = original
            admitted["scans"][date] = filtered
        alignments = [FRAMES.alignment(raw["scans"][a],raw["scans"][b],a,b) for a,b in windows(raw)]
        results = {name:write_variant(out,name,graph,alignments) for name,graph in (("raw",raw),("admitted",admitted))}
        drops = {day:sorted(node for node,row in by_node.items() if not row["kept"]) for day,by_node in evidence.items()}
        write_json(out/"summary.json",dict(group=group,mode=mode,matched_counts=results,dropped=drops,evidence=evidence))
        print(mode,group,"关联",results,"拒绝",{d:len(r) for d,r in drops.items()},flush=True)
    finally:
        finish()


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("archive","current"))
    p.add_argument("group",choices=("T1","T3-no-xday","T3","T4"))
    a = p.parse_args()
    if a.mode=="archive" and a.group=="T3-no-xday" or a.mode=="current" and a.group not in ARMS:
        p.error("不存在该批次的组别")
    run(a.mode,a.group)
