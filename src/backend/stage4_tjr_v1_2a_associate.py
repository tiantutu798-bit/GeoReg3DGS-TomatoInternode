"""在预测沙盒内应用冻结 R1/R4 和 ITA v7.3 Full。"""

import argparse
from importlib import import_module
from pathlib import Path

from ita_common import csv_write,EDGE_FIELDS,NODE_FIELDS,windows
from stage4_tjr_isolation import audit
from stage4_tjr_preflight import ROOT,digest
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_2a_extract import CONFIG
from stage4_tjr_v1_2a_protocol import configure_isolation,load,stage

FRAMES=import_module("16_ita_alignment_and_candidates_v7_3")
BAS=import_module("17_ita_baselines")
SEQ=import_module("19_ita_multiday_recovery_v7_3")
PLAN=stage(26)/"run_plan.json"


def association_paths(group,seed,oracle=False):
    root=stage(27)/"DEV_ORACLE_DIAGNOSTIC_ONLY" if oracle else stage(26)/"prediction"
    return root/"associations"/group/str(seed)


def lookup(group,seed,oracle=False):
    data=load((stage(27)/"DEV_ORACLE_DIAGNOSTIC_ONLY"/"run_plan.json") if oracle else PLAN)["entries"]
    effective="T0" if group=="T1" else group
    records=[x for x in data if x["group"]==effective and x["seed"]==seed]
    assert len(records)==11
    return sorted(records,key=lambda x:x["date"])


def prepare(group,seed,oracle):
    records=lookup(group,seed,oracle)
    inputs=load(CONFIG)
    scope=[CONFIG]
    for r in records:
        folder=Path(r["path"])
        scope.append(folder/"extracted.json")
        scope.extend(Path(p) for p in inputs[r["date"]]["files"])
        next_paths=load(folder/"extracted.json")
        scope.extend([ROOT/next_paths["surface"],*[ROOT/next_paths["candidate_dir"]/f"{k}.csv" for k in ("nodes","edges","sections")]])
    return records,inputs,scope


def association(group,seed,oracle):
    configure_isolation(oracle)
    records,inputs,scope=prepare(group,seed,oracle)
    out=association_paths(group,seed,oracle)
    out.mkdir(parents=True,exist_ok=False)
    finish=audit([str(p) for p in scope],out/"opened_association.json")
    try:
        graph=dict(plant="BFS",backend="B2",scans={},dates=[])
        for row in records:
            day=row["date"]
            frozen=inputs[day]
            extracted=load(Path(row["path"])/"extracted.json")
            info=dict(B2=extracted["surface"],B2_candidates=extracted["candidate_dir"],
                      poses=frozen["poses"],calibration=frozen["calibration"],
                      mask_images=str(Path(frozen["masks"])/"plant_masks"),masks=frozen["masks"])
            date=f"2025-{day}"
            graph["dates"].append(date)
            graph["scans"][date]=FRAMES.scan_data(info,"B2")
        graph["alignments"]=[FRAMES.alignment(graph["scans"][a],graph["scans"][b],a,b) for a,b in windows(graph)]
        write_json(out/"candidates_frozen.json",graph)
        baseline="R1" if group=="T0" else "R4"
        nodes,edges,history=[],[],{}
        for frame in graph["alignments"]:
            a,b=[graph["scans"][frame[k]] for k in ("date_from","date_to")]
            nr,er,_=BAS.baseline_pair(a,b,frame,baseline,(None,None),history)
            nodes.extend(nr)
            edges.extend(er)
            if baseline=="R4":
                history=BAS.unresolved_history(a,nr)
        main=SEQ.sequence(graph,"ITA-Pairwise",(SEQ.by_window(nodes),SEQ.by_window(edges)))
        full=SEQ.sequence(graph,"ITA-Full")
        for method,node,edge,run in ((baseline,nodes,edges,main),("ITA-Full",full["nodes"],full["edges"],full)):
            csv_write(out/f"{method}_node_matches.csv",node,NODE_FIELDS)
            csv_write(out/f"{method}_edge_matches.csv",edge,EDGE_FIELDS)
            csv_write(out/f"{method}_tracks_nodes.csv",run["node_tracks"])
            csv_write(out/f"{method}_tracks_edges.csv",run["edge_tracks"])
        files=["candidates_frozen.json",*[f"{m}_{p}.csv" for m in (baseline,"ITA-Full")
                                         for p in ("node_matches","edge_matches","tracks_nodes","tracks_edges")]]
        write_json(out/"prediction_freeze.json",dict(group=group,seed=seed,baseline=baseline,
                   files={name:digest(out/name) for name in files},
                   extraction_files={str(p.relative_to(ROOT)):digest(p) for p in set(scope)
                                     if p.name in ("extracted.json","nodes.csv","edges.csv","sections.csv","gaussian_surface_mm.ply")}))
    finally:
        finish()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("group")
    p.add_argument("seed",type=int)
    p.add_argument("--oracle",action="store_true")
    a=p.parse_args()
    association(a.group,a.seed,a.oracle)
