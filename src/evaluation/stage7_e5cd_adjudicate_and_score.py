"""Adjudicate independent human observations, seal the reference, and score one time."""
import argparse
from collections import defaultdict
from datetime import datetime
from itertools import groupby
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from stage7_execution import (CONFIG, PHENO, PHENO_REF, PROTOCOL, WUR, WUR_REF, measured, now,
                              out, put, read, ref, rows, sha, table, verify_seal)

BOOK=ref(43)
C=out(43)
D=out("43A")
SEAL=CONFIG/"stage7_e5cd_predictions_sealed_v1.json"


def coords(r):
    point=np.array([float(r[f"{axis}_mm"]) for axis in "xyz"])
    if not np.isfinite(point).all():
        raise ValueError("Non-finite human coordinate")
    return point


def length(points):
    return float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())


def identifier(r):
    return r["plant_id"],r["date"],r["node_persistent_id"]


def index(observations):
    values={}
    for r in observations:
        key=identifier(r)
        if key in values or not key[-1] or not r["observer_id"] or not r["evidence_views"]:
            raise ValueError(f"Incomplete or duplicate annotation {key}")
        coords(r)
        values[key]=r
    return values


def line_index(observations):
    lines=defaultdict(dict)
    for r in observations:
        key=tuple(r[x] for x in ("plant_id","date","lower_persistent_id","upper_persistent_id"))
        order=int(r["waypoint_order"])
        if order in lines[key] or not all(key) or not r["observer_id"] or not r["evidence_views"]:
            raise ValueError(f"Incomplete or duplicate waypoint {key}/{order}")
        lines[key][order]=r
    return lines


def sd_repeat(differences):
    return float(np.sqrt(np.sum(np.square(differences))/(2.*len(differences)))) if differences else None


def adjudicate(nodes_a,nodes_b,waypoints_a,waypoints_b,rules):
    sides=[index(nodes) for nodes in (nodes_a,nodes_b)]
    consensus,edges,review,centers={},[],[],[]
    diffs={"node_xyz":[],"edge_chord":[],"centerline_arc":[]}
    for key in sorted(sides[0].keys()|sides[1].keys()):
        a,b=(side.get(key) for side in sides)
        if a is None or b is None:
            review.append(dict(key="|".join(key),reason="missing_in_one_round"))
            continue
        x,y=coords(a),coords(b)
        diff=float(np.linalg.norm(x-y))
        diffs["node_xyz"].append(diff)
        if (a["axis_order"]!="0" or b["axis_order"]!="0" or a["petiole_insertion_visible"]!="1"
                or b["petiole_insertion_visible"]!="1" or diff>rules["node_xyz_mm"]):
            review.append(dict(key="|".join(key),reason="node_visibility_axis_or_repeat_disagreement",repeat_mm=diff))
            continue
        consensus[key]=(x+y)/2.
    for key,point in sorted(consensus.items()):
        a,b=(side[key] for side in sides)
        nxt=a["next_node_persistent_id"]
        if a["edge_eligible"]!="1" or b["edge_eligible"]!="1" or not nxt or nxt!=b["next_node_persistent_id"]:
            continue
        next_key=(*key[:2],nxt)
        if next_key not in consensus:
            review.append(dict(key="|".join((*key,nxt)),reason="second_endpoint_not_adjudicated"))
            continue
        target=consensus[next_key]
        if target[2]<=point[2]:
            review.append(dict(key="|".join((*key,nxt)),reason="upper_endpoint_not_above_lower"))
            continue
        between=any(other[:2]==key[:2] and point[2]<xyz[2]<target[2] for other,xyz in consensus.items())
        if between:
            review.append(dict(key="|".join((*key,nxt)),reason="intervening_confirmed_node"))
            continue
        d1,d2=(float(np.linalg.norm(coords(side[next_key])-coords(side[key]))) for side in sides)
        diffs["edge_chord"].append(d1-d2)
        if abs(d1-d2)>rules["edge_repeat_mm"]:
            review.append(dict(key="|".join((*key,nxt)),reason="edge_chord_repeat_disagreement"))
            continue
        edges.append(dict(plant_id=key[0],date=key[1],lower_id=key[2],upper_id=nxt,
                          D_mm=float(np.linalg.norm(target-point)),observer_difference_mm=d1-d2))
    edge_ids={(r["plant_id"],r["date"],r["lower_id"],r["upper_id"]):r for r in edges}
    lines=[line_index(obs) for obs in (waypoints_a,waypoints_b)]
    for key,edge in sorted(edge_ids.items()):
        a,b=(line.get(key,{}) for line in lines)
        if len(a)<rules["minimum_waypoints"] or set(a)!=set(b):
            review.append(dict(key="|".join(key),reason="waypoint_count_or_index_disagreement"))
            continue
        ordered=sorted(a)
        if any(a[i]["complete_support"]!="1" or b[i]["complete_support"]!="1" for i in ordered):
            review.append(dict(key="|".join(key),reason="incomplete_surface_support"))
            continue
        x,y=(np.array([coords(side[i]) for i in ordered]) for side in (a,b))
        if np.linalg.norm(x-y,axis=1).max()>rules["waypoint_xyz_mm"]:
            review.append(dict(key="|".join(key),reason="waypoint_coordinate_disagreement"))
            continue
        center=(x+y)/2.
        tips=np.array([consensus[(*key[:2],k)] for k in key[2:]])
        chord=tips[1]-tips[0]
        u=(center-tips[0]) @ chord / np.dot(chord,chord)
        if (float(u[-1]-u[0])<rules["waypoint_span_fraction"] or np.any(np.diff(u)<-.025)
                or np.linalg.norm(center[[0,-1]]-tips,axis=1).max()>rules["waypoint_xyz_mm"]):
            review.append(dict(key="|".join(key),reason="waypoint_support_or_endpoint_inconsistency"))
            continue
        diffs["centerline_arc"].append(length(x)-length(y))
        arc=length(center)
        if arc+1e-8<np.linalg.norm(center[-1]-center[0]):
            raise RuntimeError("Numerically invalid centerline")
        s=length(np.vstack([tips[0],center[1:-1],tips[1]]))
        centers.append(dict(edge,S_mm=s,Q_mm=s-edge["D_mm"],repeat_arc_mm=diffs["centerline_arc"][-1],
                            geometry="human_waypoint_polyline_with_consensus_endpoints"))
    nodes=[dict(plant_id=k[0],date=k[1],node_id=k[2],x_mm=x[0],y_mm=x[1],z_mm=x[2])
           for k,x in sorted(consensus.items())]
    return nodes,edges,centers,review,{name:dict(n=len(values),SD_mm=sd_repeat(values)) for name,values in diffs.items()}


def match_distance(guess, actual, tolerance):
    if not len(guess) or not len(actual):
        return []
    distances=cdist([coords(r) for r in guess],[coords(r) for r in actual])
    n,m=distances.shape
    cost=np.full((n+m,n+m),100000.)
    cost[:n,:m]=np.where(distances<=tolerance,distances,100000.)
    cost[np.arange(n),m+np.arange(n)]=tolerance+1.
    cost[n+np.arange(m),np.arange(m)]=tolerance+1.
    cost[n:,m:]=0.
    return [(guess[i]["node_id"],actual[j]["node_id"],float(distances[i,j]))
            for i,j in zip(*linear_sum_assignment(cost)) if i<n and j<m and distances[i,j]<=tolerance]


def numbers(errors):
    if not errors:
        return dict(n=0,MAE_mm=None,RMSE_mm=None,signed_bias_mm=None)
    e=np.array(errors)
    return dict(n=len(e),MAE_mm=float(np.abs(e).mean()),RMSE_mm=float(np.sqrt(np.square(e).mean())),
                signed_bias_mm=float(e.mean()))


def unblind(reference):
    manifest, _=verify_seal("e5cd")
    metadata=read(reference/"manual_reference_sealed.json")
    if datetime.fromisoformat(metadata["sealed_at"])<=datetime.fromisoformat(read(manifest)["sealed_at"]):
        raise RuntimeError("Prediction seal must precede independent human reference seal")
    for filename, value in metadata["sha256"].items():
        if sha(reference/filename)!=value:
            raise RuntimeError(f"Changed manual consensus input: {filename}")
    put(C/"human_unblinded"/"unblind_started.json",dict(at=now(),prediction_sha=sha(manifest),
        reference_sha=sha(reference/"manual_reference_sealed.json")))
    rule=read(PROTOCOL)["E5cd"]["concordance"]
    truth=defaultdict(list)
    for r in rows(reference/"nodes_consensus.csv"):
        truth[r["plant_id"],r["date"]].append(r)
    lengths={tuple(r[k] for k in ("plant_id","date","lower_id","upper_id")):r
             for r in rows(reference/"arc_consensus.csv")}
    wc=read(PROTOCOL)["E5cd"]["windows"]
    summary,association,per_delta,delta_metrics=[],[],[],[]
    for condition in ("A","B"):
        folder=C/f"condition_{condition}_predictions"
        candidates=defaultdict(list)
        for r in rows(folder/"node_predictions.csv"):
            candidates[r["plant_id"],r["date"]].append(r)
        directory={}
        for p,d in sorted(truth.keys()|candidates.keys()):
            good=match_distance(candidates[p,d],truth[p,d],rule["node_xyz_mm"])
            directory[p,d]={i:j for i,j,_ in good}
            summary.append(dict(condition=condition,plant_id=p,date=d,n_reference=len(truth[p,d]),
                candidates=len(candidates[p,d]),matched=len(good),**numbers([x[2] for x in good])))
        for r in rows(folder/"association_predictions.csv"):
            p,a,b=(r[k] for k in ("plant_id","date_from","date_to"))
            x=directory.get((p,a),{}).get(r["source_perm_id"])
            y=directory.get((p,b),{}).get(r["target_perm_id"])
            association.append(dict(r,reference_source=x,reference_target=y,
                                    matched_correctly=int(x is not None and x==y)))
        growth=rows(folder/"longitudinal_growth_predictions.csv")
        for r in growth:
            if r["status"]!="full":
                continue
            p,a,b=(r[k] for k in ("plant_id","date_from","date_to"))
            s=tuple(directory.get((p,a),{}).get(r[f"source_{x}_id"]) for x in ("lower","upper"))
            t=tuple(directory.get((p,b),{}).get(r[f"target_{x}_id"]) for x in ("lower","upper"))
            x,y=lengths.get((p,a,*s)),lengths.get((p,b,*t))
            if s!=t or x is None or y is None:
                continue
            col="D_mm" if r["length_method"]=="Chord D" else "S_mm"
            val=float(y[col])-float(x[col])
            per_delta.append(dict(r,reference_target_kind=col,reference_delta_mm=val,
                                  signed_error_mm=float(r["delta_L_mm"])-val))
    group_key=lambda r:(r["condition"],r["association_method"],r["length_method"])
    for key,values in groupby(sorted(per_delta,key=group_key),key=group_key):
        delta_metrics.append(dict(zip(("condition","association_method","length_method"),key),
                                  **numbers([r["signed_error_mm"] for r in values])))
    table(C/"human_unblinded"/"node_summary.csv",summary,
          ("condition","plant_id","date","n_reference","candidates","matched"))
    table(C/"human_unblinded"/"association_detail.csv",association,
          ("condition","plant_id","date_from","date_to","method","matched_correctly"))
    table(D/"human_unblinded"/"longitudinal_error_rows.csv",per_delta,
          ("condition","plant_id","date_from","date_to","signed_error_mm"))
    table(D/"human_unblinded"/"longitudinal_error_summary.csv",delta_metrics,
          ("condition","association_method","length_method","n"))
    put(C/"human_unblinded"/"unblind_completed.json",dict(at=now(),state="scored_once",windows=len(wc)))


def selftest():
    rule=dict(node_xyz_mm=2.5,waypoint_xyz_mm=2.5,edge_repeat_mm=3.5,minimum_waypoints=4,waypoint_span_fraction=.85)
    nodes=[];ways=[]
    for observer,offset in (("one",0.),("two",.2)):
        def p(z):
            return dict(x_mm=offset,y_mm=0.,z_mm=z)
        base=dict(plant_id="SYNTHETIC",date="01-01",observer_id=observer,evidence_views="fixture")
        nodes.append([dict(base,node_persistent_id=k,axis_order="0",petiole_insertion_visible="1",
                           next_node_persistent_id=n,edge_eligible=e,**p(z))
                      for k,n,e,z in (("L","U","1",0.),("U","","0",10.))])
        ways.append([dict(base,lower_persistent_id="L",upper_persistent_id="U",waypoint_order=i,complete_support="1",**p(z))
                    for i,z in enumerate((0.,3.,7.,10.))])
    pts,edges,arc,review,repeat=adjudicate(nodes[0],nodes[1],ways[0],ways[1],rule)
    assert len(pts)==2 and len(edges)==len(arc)==1 and not review
    assert abs(arc[0]["S_mm"]-10.)<1e-10 and arc[0]["Q_mm"]==0.
    assert abs(repeat["node_xyz"]["SD_mm"]-.2/math.sqrt(2.))<1e-10
    assert len(match_distance(pts,pts,2.5))==2
    ways[1][1]["x_mm"]=9.
    assert not adjudicate(*nodes,*ways,rule)[2]
    return ["two_independent_rounds","adjacent_consensus","waypoint_arc","repeat_SD","invalid_waypoint_refusal","hungarian_gate"]


def production(source):
    if (SEAL.stat().st_mode&0o777)!=0o444:
        raise RuntimeError("The prediction manifest must be sealed mode 0444")
    prediction_signed_at=datetime.fromisoformat(read(SEAL)["sealed_at"]).timestamp()
    if any(p.stat().st_mtime<=prediction_signed_at for p in source):
        raise RuntimeError("Manual annotation artifacts must postdate prediction sealing")
    data=[rows(p) for p in source]
    if any(not item for item in data):
        raise ValueError("All four human annotation files are required")
    allowed={(r["plant_id"],r["date"]) for r in rows(BOOK/"scan_roster.csv")}
    if any({(r["plant_id"],r["date"]) for r in item}-allowed for item in data):
        raise ValueError("Annotations contain scans outside the preregistered window roster")
    nodes,edges,arc,rejected,repeat=adjudicate(*data,read(PROTOCOL)["E5cd"]["concordance"])
    if not nodes:
        raise ValueError("No human node observations passed consensus")
    folder=BOOK/"human_consensus"
    table(folder/"nodes_consensus.csv",nodes,sealed=True)
    table(folder/"chord_consensus.csv",edges,("plant_id","date","lower_id","upper_id","D_mm"),sealed=True)
    table(folder/"arc_consensus.csv",arc,("plant_id","date","lower_id","upper_id","D_mm","S_mm"),sealed=True)
    table(folder/"unresolved.csv",rejected,("key","reason"),sealed=True)
    put(folder/"repeatability.json",repeat)
    put(folder/"manual_reference_sealed.json",dict(sealed_at=now(),source_files={str(p):sha(p) for p in source},
        sha256={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()}))
    measured("e5cd_human_single_unblind",Path(sys.executable),Path(__file__).name,("--score-sealed",folder),
        read_paths=(SEAL,folder,C/"condition_A_predictions",C/"condition_B_predictions",
                    D/"condition_A_predictions",D/"condition_B_predictions"),
        write_paths=(C/"human_unblinded",D/"human_unblinded"),denied=(PHENO,PHENO_REF,WUR,WUR_REF))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--score-sealed",type=Path)
    for key in ("nodes-round-1","nodes-round-2","center-round-1","center-round-2"):
        p.add_argument("--"+key,type=Path)
    a=p.parse_args()
    if a.self_test:
        receipt=dict(at=now(),passed=True,fixture="synthetic_test_only",checks=selftest())
        path=BOOK/"unit_test_receipt.json"
        if not path.exists(): put(path,receipt)
        print(receipt)
    elif a.score_sealed:
        unblind(a.score_sealed)
    elif all((a.nodes_round_1,a.nodes_round_2,a.center_round_1,a.center_round_2)):
        production((a.nodes_round_1,a.nodes_round_2,a.center_round_1,a.center_round_2))
    else:
        p.error("Provide both independent node files and both independent waypoint files")
