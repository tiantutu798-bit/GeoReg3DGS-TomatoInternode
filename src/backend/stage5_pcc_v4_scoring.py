"""BFS scoring and segregated reference-endpoint geometry, with frozen registration."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from stage5_pcc_v4_prediction import csv_save,dump,load,process,rows_csv
from stage5_pcc_bfs_preflight import IDENTITY,ROOT,digest
from stage5_pcc_score_development import key
from stage5_pcc_v4_treeqsm_adapter import prediction_treeqsm

SCREEN=ROOT/"results/31/20261205_stage5_pcc_bfs_reference_screen"
PATHS=ROOT/"reference/05/第一阶段补齐_20261201/pgt_arc_path_qualification.csv"
LEDGER=ROOT/"reference/07/20261203_v3_4_3fold/eligible_pairs_detailed_v3_4.csv"
NODES=ROOT/"reference/06/20261202_v2_rooted_tree_3fold/BFS/nodes.csv"
SCOPE="REFERENCE_ENDPOINT_GEOMETRY_DIAGNOSTIC_ONLY"
LABEL="仅用于评分侧剥离上游端点归属瓶颈的几何上限诊断，严禁计入端到端预测主表"


def bfs_csv(file, plant_column, prefix):
    import csv
    with file.open("rb") as handle:
        header=next(handle).decode("utf-8-sig")
        # Inspect the plant identifier only, before parsing the allowable BFS records.
        rows=(line.decode("utf8") for line in handle
              if line.split(b",",plant_column+1)[plant_column].startswith(prefix))
        from itertools import chain
        return list(csv.DictReader(chain([header],rows)))


def reference_material(out):
    out.mkdir(parents=True,exist_ok=False)
    sources=load(SCREEN/"bfs_reference_screen.json")["files_sha256"]
    for source in (PATHS,LEDGER):
        if digest(source)!=sources[str(source.relative_to(ROOT))]:
            raise ValueError("Stage 1 reference screen digest mismatch")
    for src,n,plant,name in ((PATHS,0,b"BFS_","bfs_paths.csv"),(LEDGER,1,b"BFS,","bfs_pairs.csv")):
        # The digit/comma layout of these published ledgers makes the scan ID or
        # plant column the first/second unquoted field.
        rows=bfs_csv(src,n,plant.rstrip(b","))
        csv_save(out/name,rows)
    csv_save(out/"bfs_rooted_nodes.csv",rows_csv(NODES))
    dump(out/"provenance.json",dict(scope="BFS-only filtered projections",
         file_sha256={str(p.relative_to(ROOT)):digest(p) for p in (PATHS,LEDGER,NODES)},
         projection_sha256={p.name:digest(p) for p in out.glob("*.csv")}))


def score(preflight,predicted,config,out,materials):
    cfg=load(config)
    contract=load(ROOT/IDENTITY)
    if digest(ROOT/IDENTITY)!=cfg["input_sha256"]["实验/"+IDENTITY]:
        raise ValueError("Identity contract mismatch")
    pass_rows={key(r):r for r in rows_csv(SCREEN/"bfs_reference_screen_rows.csv")}
    ledgers={key(r):r for r in rows_csv(materials/"bfs_pairs.csv")}
    paths={(r["scan_id"],r["edge_id"]):r for r in rows_csv(materials/"bfs_paths.csv")}
    if pass_rows.keys()!=ledgers.keys() or len(ledgers)!=31:
        raise ValueError("BFS ledger mismatch")
    counts={"identity":len(ledgers),"chord":0,"path":0,"both":0}
    for the_key, row in ledgers.items():
        status=[paths.get((f"BFS_{row[f'date_{t}']}",row[f"{name}_edge_nodes"]),{})
                for t,name in (("from","source"),("to","target"))]
        path=all(s.get("arc_reference_status")=="passes_same_source_path_screen" for s in status)
        chord=row["metrology_chord_eligible"]=="1"
        assert path == (pass_rows[the_key]["path_pass_both_dates"]=="True")
        counts["chord"]+=chord; counts["path"]+=path; counts["both"]+=path and chord
    assert list(counts.values())==[31,25,9,8]
    digest_input={p.name:digest(p) for p in (predicted/"growth_differences.csv",predicted/"pilot_input_audit.json")}
    selected=load(predicted/"pilot_input_audit.json")["selected"]
    predictions={(r["branch"],r["date_from"],r["date_to"],r["source_edge"],r["target_edge"]):r["sample"] for r in selected}
    assert len(predictions)==55
    outcomes={(r["sample"],r["method"]):r for r in rows_csv(predicted/"growth_differences.csv")}
    methods=sorted({k[1] for k in outcomes})
    assert len(methods)==6 and len(outcomes)==55*6
    out.mkdir(parents=True,exist_ok=False)
    records,summary=[],{}
    for branch in ("B1","B2"):
        source=contract["downstream_handoff"][branch]["20"]["growth_rows.csv"]
        file=ROOT/source["path"]
        if digest(file) != source["sha256"]:
            raise ValueError("Frozen scorer mismatch")
        archived=rows_csv(file)
        for tau in (2.5,3.5):
            scoped={key(r):r for r in archived if r["method"]=="ITA-Full" and float(r["tau_node_mm"])==tau}
            assert scoped.keys()==pass_rows.keys()
            group=[]
            for ref_key, row in pass_rows.items():
                result=scoped[ref_key]
                direct=(result["correct_measurable"]=="True" and
                        result["selected_edge_type_from"]==result["selected_edge_type_to"]=="adjacent")
                candidate=predictions.get((branch,*ref_key[:2],result["expected_source"],result["predicted_target"]))
                screen=row["path_pass_both_dates"]=="True"
                group.append(dict(**row,branch=branch,tau_mm=tau,correct_direct=direct,
                     intersect=bool(screen and direct and candidate),sample=candidate,
                     failure=result["failure_code"] if not direct else "",
                     method_status={m:outcomes[candidate,m]["status"] for m in methods} if candidate else {},
                     delta_S_error_mm="N/A",delta_Q_error_mm="N/A"))
            records.extend(group)
            screen=[r for r in group if r["path_pass_both_dates"]=="True"]
            summary[f"{branch}_{tau}"]=dict(path=len(screen),upstream_correct_direct=sum(r["correct_direct"] for r in screen),
                intersect=sum(r["intersect"] for r in screen),failures=Counter(r["failure"] for r in screen),
                delta_S_error_mm="N/A",delta_Q_error_mm="N/A")
    # Main table saved and checksummed before opening the reference node projection.
    assert all(s["intersect"]==s["upstream_correct_direct"]==0 for s in summary.values())
    csv_save(out/"bfs_reference_and_failures.csv",records)
    dump(out/"bfs_scoring_summary.json",dict(scope="BFS end-to-end prediction",
         denominator=counts,scores=summary,geometry_reference_endpoints_used=False,prediction_sha256=digest_input))
    main_hash={p.name:digest(p) for p in out.glob("*.csv")}|{p.name:digest(p) for p in out.glob("*.json")}
    print("BFS end-to-end 0/9 in all four branch/tolerance combinations",flush=True)
    diagnose(preflight,config,out/SCOPE,materials,ledgers,paths,contract)
    if any(digest(out/name)!=sha for name,sha in main_hash.items()):
        raise RuntimeError("Scoring outputs mixed with the reference endpoint diagnostic")
    print("BFS scoring tables independently rehashed",flush=True)


def diagnose(preflight,config,out,materials,ledgers,paths,contract):
    nodes={(r["date"],r["node_id"]):np.array([float(r[k+"_mm"]) for k in "xyz"])
           for r in rows_csv(materials/"bfs_rooted_nodes.csv") if r["geometry_source"]=="published_graph"}
    selected, truth, registration_hashes=[],{},{}
    for branch in ("B1","B2"):
        info=contract["downstream_handoff"][branch]["20"]["registration.json"]
        assert digest(ROOT/info["path"])==info["sha256"]
        registration_hashes[info["path"]]=info["sha256"]
        registrations=load(ROOT/info["path"])
        for row in ledgers.values():
            if row["metrology_chord_eligible"]!=row["same_source_arc_path_both_dates"] or row["metrology_chord_eligible"]!="1":
                continue
            sample=f"{branch}:{row['date_from']}:{row['date_to']}:{row['persistent_internode_id']}"
            label={k:row[k] for k in ("date_from","date_to","persistent_internode_id","case_id","axis_order")}
            prediction=dict(**label,sample=sample,branch=branch,dt_days=row["days_between"])
            daily=[]
            for i,(d,edge) in enumerate((("from","source"),("to","target")),1):
                day, edge_id=row[f"date_{d}"],row[f"{edge}_edge_nodes"]
                arch=paths[f"BFS_{day}",edge_id]
                settings=registrations[day]
                ids=edge_id.split("-")
                pos=np.array([nodes[day,n] for n in ids])
                arc, length, archived=map(float,(arch["path_length_recomputed_mm"],arch["path_length_mm"],arch["computed_chord_mm"]))
                chord=float(np.linalg.norm(pos[1]-pos[0]))
                assert abs(arc-length)<=1e-5 and abs(chord-archived)<=1e-5 and arc>=chord-1e-6
                points=pos@np.array(settings["rotation"]).T+settings["translation_mm"]
                selected_nodes=settings["attribution_2_5_mm"]["selected"]
                assert all(np.linalg.norm(points[n]-selected_nodes[str(key)]["reference_board_xyz_mm"])<1e-5
                           for n,key in enumerate(ids))
                for tip, end in zip(("lower","upper"),points):
                    prediction[f"{tip}_t{i}_xyz_mm"]=json.dumps(end.tolist())
                daily.append(dict(S_mm=arc,D_mm=chord,Q_mm=arc-chord,edge_id=edge_id,date=day,
                    endpoints_board_mm=points.tolist(),registration_status=settings["status"],registration_usable=settings["usable"]))
            delta={k:daily[1][k]-daily[0][k] for k in ("S_mm","D_mm","Q_mm")}
            prediction.update(delta_D_mm=delta["D_mm"],delta_D_mm_per_day=delta["D_mm"]/int(prediction["dt_days"]))
            selected.append(prediction)
            truth[sample]=dict(**label,branch=branch,scope=SCOPE,warning=LABEL,daily=daily,delta=delta)
    assert len(selected)==16
    process(preflight,config,selected,[],out,scope=f"{SCOPE} | {LABEL}")
    prediction_treeqsm(out,load(config),6)
    results=[]
    for r in rows_csv(out/"growth_differences.csv"):
        ref=truth[r["sample"]]
        record=dict(scope=SCOPE,warning=LABEL,case_id=ref["case_id"],axis_order=ref["axis_order"],**r)
        for k in ("S_mm","D_mm","Q_mm"):
            record["reference_delta_"+k]=ref["delta"][k]
            if r["status"]=="full" and r.get("delta_"+k):
                record["signed_error_delta_"+k]=float(r["delta_"+k])-ref["delta"][k]
        results.append(record)
    csv_save(out/"reference_endpoint_geometry_diagnostic.csv",results)
    dump(out/"reference_endpoint_geometry_diagnostic.json",dict(scope=SCOPE,warning=LABEL,
        references=truth,reference_qualification_path=str(PATHS.relative_to(ROOT)),
        frozen_registration_sha256=registration_hashes,
        same_source_chord="D from published graph endpoints of the exact same screened path; not a cross-source chord",
        main_table_rows_contributed=0,rows=results))
    print("Diagnostic references:",len(selected)//2,"branch-method rows:",len(results),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("materials",type=Path)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--preflight",type=Path)
    p.add_argument("--predicted",type=Path)
    p.add_argument("--config",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.prepare:
        reference_material(a.materials)
    else:
        score(a.preflight,a.predicted,a.config,a.output,a.materials)
