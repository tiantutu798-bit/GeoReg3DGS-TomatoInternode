"""Score all three sealed test folds once, using the fixed denominator ledgers."""
import argparse
from collections import defaultdict
from datetime import datetime
from importlib import import_module
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from stage6_v2_isolated_scorer import ADJUDICATED,ORIGINAL,permission_probe,plant_scorer
from stage6_v3_e1 import RESULT as E1,csv_rows,write_csv
from stage6_v3_execution import BUNDLES,FOLDS,LOG,PLANTS,ROOT,SAM,deny_paths,digest,matches,policy,read,save,stamp,timed
from stage6_v3_fold_tuning import CACHE,plant_rows,reference_day
from stage6_v3_ita import METHODS
from stage6_v3_pcc_e7 import OUT as E7,measure
from stage6_v3_test_predictions import E2,TEST_SEAL,fold_lock,verify


DETAILS=ROOT/"reference/07/20261203_v3_4_3fold/eligible_pairs_detailed_v3_4.csv"
PATHS=ROOT/"reference/05/第一阶段补齐_20261201/pgt_arc_path_qualification.csv"
PATH_AUTHORITY=ROOT/"results/31/20261205_stage5_pcc_bfs_reference_screen/bfs_reference_screen.json"
FIXED={"BFS":(46,31,25),"BBH":(22,4,0),"CH":(59,43,27)}
FAILURE_FIELDS=("case_id","date_from","date_to","persistent_internode_id","axis_order")


def key(row):
    return row["case_id"],row["persistent_internode_id"]


def opened_reference_policy(writes):
    profile=policy(writes,scoring_bundles=PLANTS)
    closed=deny_paths("deny file-read*",[ROOT/"reference",ROOT.parent/"Pheno4D数据集",
                                         ROOT.parent/"TomatoWUR数据集",ROOT/"results/11",ROOT/"results/20b"])
    restricted="(deny file-read* (require-all "+matches(ROOT/"reference")+" "+" ".join(
        '(require-not (literal '+json.dumps(str(p),ensure_ascii=False)+'))' for p in (DETAILS,PATHS))+"))"
    others=deny_paths("deny file-read*",[ROOT.parent/"Pheno4D数据集",ROOT.parent/"TomatoWUR数据集",ROOT/"results/11",ROOT/"results/20b"])
    if profile.count(closed)!=1:
        raise RuntimeError("The reference allowlist cannot be narrowed")
    return profile.replace(closed,restricted+"\n"+others)


def abs_statistics(error):
    values=np.asarray(error,float)
    return dict(n=len(values),MAE_mm=float(np.abs(values).mean()) if len(values) else None,
                RMSE_mm=float(np.sqrt(np.square(values).mean())) if len(values) else None,
                bias_mm=float(values.mean()) if len(values) else None)


def candidate_rows(scorer, frozen, official, rows, pair_edges, tau):
    result=[]
    for r in rows:
        first,last=r["date_from"],r["date_to"]
        status="upstream_window_missing"
        item,target={},""
        if (first,last) in pair_edges:
            status="reference_endpoints_unlocalized"
            left,right=r["a_from"],r["b_from"]
            both=official[first]["maps"][tau]
            if left in both and right in both:
                item=scorer.v2.lookup(frozen["scans"][first],both,left,right)
                target=pair_edges[first,last].get(item.get("id"),"")
                status="candidate_matched" if target else "candidate_unmatched"
        result.append(dict(r,evaluation=status,predicted_source=item.get("id",""),predicted_target=target))
    return result


def materialize_official(scorer, plant, graph, nodes, edges):
    return {day:reference_day(scorer,plant,day,r,nodes[day],edges[day]) for day,r in graph["scans"].items()}


def score_e2(plant,fold,config,scorer,associations,out):
    out.mkdir(parents=True)
    reference=scorer.inputs(plant)[0]
    opportunities=csv_rows(BUNDLES/plant/"all_temporal_edge_candidates_v3_4.csv")
    identity=[r for r in reference if r["identity_eval_eligible"]=="1"]
    metric=[r for r in reference if r["metrology_chord_eligible"]=="1"]
    clean=[r for r in reference if r["metrology_non_bending_shrink_eligible"]=="1"]
    if (len(opportunities),len(identity),len(metric))!=FIXED[plant]:
        raise RuntimeError(f"Unexpected fixed E2 denominator for {plant}")
    fields={"identity":identity,"metric_chord":metric,"metric_excluding_verified_negative":clean}
    tau=config["tau"]
    regimes={"fold_derived":list(zip(tau["tau_node_mm"],tau["tau_delta_mm"])),"fixed_cross_fold":[(2.5,2.5),(3.5,3.5)]}
    scorer.TAUS=scorer.v2.TAUS=tuple(sorted({n for opts in regimes.values() for n,d in opts}))
    nodes,edges=scorer.load_plant(plant)
    detail,metrics,comparisons,bbh=[],[],[],[]
    official_by_backend={}
    full_by_backend={}
    solver=import_module("18_ita_joint_milp_v7_3")
    for backend,scope in associations.items():
        frozen=read(scope["candidates"])
        official=materialize_official(scorer,plant,frozen,nodes,edges)
        official_by_backend[backend]=(frozen,official)
        measures=defaultdict(dict)
        for method in METHODS:
            paths=scope["methods"][method]
            pairs=tuple(scorer.v2.seq.by_window(csv_rows(Path(paths[k]))) for k in ("nodes","edges"))
            tracks=(csv_rows(Path(paths["tracks"])) if "tracks" in paths else
                    scorer.v2.seq.sequence(frozen,"ITA-Pairwise",pairs)["node_tracks"])
            ids={(r["date"],r["node"]):r["persistent_node_id"] for r in tracks}
            with solver.v7_packing():
                growth,performance=scorer.score_method(frozen,official,plant,backend,method,pairs,ids)
            match_edges={w:scorer.v2.seq.ids(data,"edge") for w,data in pairs[1].items()}
            provided={(r["tau_node_mm"],key(r)):r for r in growth}
            if method=="ITA-Full":
                full_by_backend[backend]=provided
            for label,options in regimes.items():
                for tn,td in options:
                    unit=dict(plant=plant,fold=fold,geometry=backend,method=method,regime=label,tau_node_mm=tn,tau_delta_mm=td,
                              development_exposed=(plant=="BFS"))
                    ledger=candidate_rows(scorer,frozen,official,opportunities,match_edges,tn)
                    met=[dict(r,**unit,tier="candidate") for r in ledger]
                    detail.extend(met)
                    metrics.append(dict(**unit,tier="candidate",denominator=len(ledger),
                                        matched=sum(r["evaluation"]=="candidate_matched" for r in ledger)))
                    for tier,reference_rows in fields.items():
                        result=[]
                        for ref in reference_rows:
                            found=provided.get((tn,key(ref)))
                            if found is None:
                                found={**{k:ref.get(k,"") for k in FAILURE_FIELDS},
                                       "correct_measurable":False,"failure_code":"upstream_window_missing"}
                            result.append(dict(found,**unit,tier=tier,axis_order=int(ref.get("axis_order") or 0)))
                        detail.extend(result)
                        actual=[r for r in result if r["correct_measurable"] and r.get("delta_error_mm") is not None]
                        stats=abs_statistics([r["delta_error_mm"] for r in actual])
                        selected=next(r for r in performance if r["tau_node_mm"]==tn and r["scoring_tier"]=="v3_4_identity")
                        metrics.append(dict(**unit,tier=tier,denominator=len(result),correct_measurable=len(actual),
                            delta_within_tolerance=sum(abs(r["delta_error_mm"])<=td for r in actual) if result else None,
                            edge_f1=selected.get("edge_f1") if tier=="identity" else None,
                            node_f1=selected.get("node_f1") if tier=="identity" else None,**stats))
                        if tier=="metric_chord":
                            measures[label,tn,td][method]={key(r):r["delta_error_mm"] for r in actual}
                        if plant=="BBH" and tier=="identity":
                            for order in (0,1):
                                bbh.append(dict(**unit,axis_order=order,candidate_n=sum(int(r.get("axis_order") or 0)==order for r in ledger),
                                    identity_n=sum(int(r["axis_order"])==order for r in result),
                                    correct_measurable=sum(int(r["axis_order"])==order for r in actual),
                                    reference_metric_status="N/A"))
        for (label,tn,td),by_method in measures.items():
            for a,b in combinations(METHODS,2):
                common=sorted(by_method[a].keys() & by_method[b].keys())
                for method in (a,b):
                    comparisons.append(dict(plant=plant,fold=fold,geometry=backend,method_a=a,method_b=b,method=method,
                        regime=label,tau_node_mm=tn,tau_delta_mm=td,**abs_statistics([by_method[method][k] for k in common])))
    write_csv(out/"fixed_denominator_rows.csv",detail)
    write_csv(out/"four_tier_metrics.csv",metrics)
    write_csv(out/"paired_delta_L_common_correct.csv",comparisons)
    if plant=="BBH":
        write_csv(out/"BBH_axis_order_subtables.csv",bbh)
    return metrics,official_by_backend,full_by_backend


def official_cloud(record, official):
    from ita_registration import read_cloud,transform
    if record["graph"]:
        meta=read(record["graph"])["meta"]["transform"]
        source=transform(read_cloud(Path(record["ply"]),1000.)+np.array(meta["translate"])*1000.,
                         np.array(meta["rotate"]),np.zeros(3))
        source=source[source[:,2]>.5]
    else:
        source=np.loadtxt(record["annotations"],usecols=(0,1,2),ndmin=2)*1000.
        source=source[source[:,2]>1.8]
    info=official["info"]
    return transform(source,np.asarray(info["rotation"]),np.asarray(info["translation_mm"]))


def score_e1(plant,fold,scorer,registered,output):
    from ita_registration import read_cloud
    output.mkdir(parents=True)
    cache=plant_rows(read(CACHE),plant)
    loader=import_module("16_ita_alignment_and_candidates_v7_3")
    references=scorer.load_plant(plant)
    arms=read(E1/"predictions.json")["rows"]
    measurements,local=[],[]
    for date,row in sorted(cache.items()):
        available=[(b,row[b]) for b in ("B1","B2") if row.get(b)]
        available.extend((r["variant"],r["surface"]) for r in arms if r["scan"]==plant+"_"+date and r["variant"]!="B2")
        if not available:
            measurements.append(dict(plant=plant,fold=fold,date=date,status=row["status"],metric_usable=False))
            continue
        official=[]
        for backend,surface in available:
            base=backend if backend in ("B1","B2") else "B2"
            rec=dict(plant=plant,fold=fold,date=date,backend=backend,surface=surface)
            if not row.get(base+"_candidates"):
                measurements.append(dict(rec,status="no_candidate_graph",metric_usable=False))
                continue
            if date in registered[base][1]:
                label=registered[base][1][date]
                scan=registered[base][0]["scans"][date]
            else:
                scan=loader.scan_data(dict(row,mask_images=str(ROOT/row["masks"]/"plant_masks")),base)
                label=reference_day(scorer,plant,date,scan,*[item[date] for item in references])
            usable=label["info"]["usable"]
            rec.update(metric_usable=usable,status=label["info"]["status"])
            if not usable:
                measurements.append(rec)
                continue
            if base not in dict(official):
                official.append((base,official_cloud(scorer.INVENTORY[plant,date],label)))
            truth=dict(official)[base]
            xyz=read_cloud(ROOT/surface)
            xyz=xyz[xyz[:,2]*scan["board_plant_side_z_sign"]>1.8]
            if not len(xyz) or not len(truth):
                measurements.append(dict(rec,status="empty_qualified_surface",metric_usable=False))
                continue
            to_truth=cKDTree(truth).query(xyz)[0]
            to_pred=cKDTree(xyz).query(truth)[0]
            rec.update(pred_to_reference_median_mm=float(np.median(to_truth)),reference_to_pred_median_mm=float(np.median(to_pred)),
                       pred_to_reference_p95_mm=float(np.quantile(to_truth,.95)),reference_to_pred_p95_mm=float(np.quantile(to_pred,.95)))
            measurements.append(rec)
            if backend in ("B1","B2"):
                assignments=label["maps"][2.5]
                local.extend(dict(plant=plant,fold=fold,date=date,backend=base,kind="node",reference_node=k,
                    predicted_node=match[0],error_mm=match[1]) for k,match in assignments.items())
                for lo,hi in sorted(label["stem_edges"]):
                    edge=scorer.v2.lookup(scan,assignments,lo,hi)
                    if edge and lo in label["reference_nodes"] and hi in label["reference_nodes"]:
                        length=float(np.linalg.norm(np.subtract(label["reference_nodes"][hi],label["reference_nodes"][lo])))
                        local.append(dict(plant=plant,fold=fold,date=date,backend=base,kind="single_day_internode",
                             reference_edge=f"{lo}-{hi}",predicted_edge=edge["id"],reference_L_mm=length,
                             predicted_L_mm=edge["chord_mm"],error_mm=edge["chord_mm"]-length))
    write_csv(output/"reference_surface_error.csv",measurements)
    write_csv(output/"reference_nodes_and_daily_L.csv",local,("plant","fold","date","backend","kind","error_mm"))


def qualified_paths(plant, detailed, paths):
    result={}
    for row in detailed:
        if row["plant"]!=plant:
            continue
        pairs=[paths.get((plant+"_"+row[f"date_{side}"],row[f"{end}_edge_nodes"]),{})
               for side,end in (("from","source"),("to","target"))]
        qualified=all(r.get("arc_reference_status")=="passes_same_source_path_screen" for r in pairs)
        if qualified != (row["same_source_arc_path_both_dates"]=="1"):
            raise RuntimeError(f"Same-source path denominator mismatch: {plant}/{row['case_id']}")
        if not qualified:
            result[key(row)]=(row,None,False)
            continue
        lengths=[dict(S=float(r["path_length_recomputed_mm"]),D=float(r["computed_chord_mm"])) for r in pairs]
        delta={k:lengths[1][k]-lengths[0][k] for k in ("S","D")}
        delta["Q"]=delta["S"]-delta["D"]
        smooth=all(float(r["max_local_turn_deg"])<=15 and float(r["arc_chord_ratio"])<=1.15 for r in pairs)
        result[key(row)]=(row,delta,smooth)
    return result


def e7_diagnostic(folder, plant, paths, official):
    series=plant_rows(read(CACHE),plant)
    daily,graphs,selected,references={}, {}, [], {}
    for branch,(graph,registrations) in official.items():
        graphs[branch]=graph
        for date,scan in graph["scans"].items():
            item=series[date]
            root=ROOT/scan["input_directory"]
            daily[branch,date]=dict(surface=scan["surface"],poses=scan["poses"],calibration=scan["calibration"],
                sections=str(root/"sections.csv"),secondary=str(root/"secondary_axis.csv") if (root/"secondary_axis.csv").is_file() else None,
                mvs=item["mvs"],metric=item["metric"],renders=item["gaussian_renders"])
        for row,truth,smooth in paths.values():
            if truth is None or row["metrology_chord_eligible"]!="1":
                continue
            first,last=row["date_from"],row["date_to"]
            if not all(date in registrations and registrations[date]["info"]["usable"] for date in (first,last)):
                continue
            ends=[row[k] for k in ("source_edge_nodes","target_edge_nodes")]
            points=[]
            for date,edge in zip((first,last),ends):
                refs=registrations[date]["reference_nodes"]
                ids=edge.split("-")
                points.append([refs[x] for x in ids] if len(ids)==2 and all(x in refs for x in ids) else [])
            if any(not pair for pair in points):
                continue
            sample=f"{plant}:{branch}:{first}:{last}:{row['persistent_internode_id']}"
            distance=[float(np.linalg.norm(np.subtract(*pair))) for pair in points]
            delta=distance[1]-distance[0]
            dt=int(row["days_between"])
            spec=dict(sample=sample,branch=branch,date_from=first,date_to=last,dt_days=dt,
                persistent_internode_id=row["persistent_internode_id"],delta_D_mm=delta,delta_D_mm_per_day=delta/dt,
                axis_order_from=int(row.get("axis_order") or 0),axis_order_to=int(row.get("axis_order") or 0))
            for i,pair in enumerate(points,1):
                for end,endpoints in zip(("lower","upper"),pair):
                    spec[f"{end}_t{i}_xyz_mm"]=json.dumps(endpoints)
            selected.append(spec)
            references[sample]=truth
    if not selected:
        folder.mkdir(parents=True)
        save(folder/"status.json",dict(status="no_qualified_reference_endpoint_diagnostic",main_table_rows_contributed=0),seal=True)
        return
    results=measure(selected,daily,graphs,{},folder,"REFERENCE_ENDPOINT_GEOMETRY_DIAGNOSTIC_ONLY")
    rows=[]
    for row in results:
        r=dict(row,scope="REFERENCE_ENDPOINT_GEOMETRY_DIAGNOSTIC_ONLY")
        for metric,ref in references[row["sample"]].items():
            r[f"reference_delta_{metric}_mm"]=ref
            raw=row.get(f"delta_{metric}_mm")
            r[f"error_delta_{metric}_mm"]=float(raw)-ref if raw not in (None,"") and row["status"]=="full" else None
        rows.append(r)
    write_csv(folder/"diagnostic_errors.csv",rows)


def score_e7(plant,fold,config,actual,official,full,detailed,paths,output):
    output.mkdir(parents=True)
    candidates=read(actual/"pilot_input_audit.json")["selected"]
    samples={(r["branch"],r["date_from"],r["date_to"],r["source_edge"],r["target_edge"]):r["sample"] for r in candidates}
    predicted=defaultdict(dict)
    for row in csv_rows(actual/"growth_differences.csv"):
        predicted[row["sample"]][row["method"]]=row
    methods=("endpoints_chord","MST_sections","TreeQSM_2.4.1_local_stem_adapter","independent_spline","azimuth_balanced_only","PCC")
    eligible=qualified_paths(plant,detailed,paths)
    rows,denominators=[],[]
    for branch,match in full.items():
        for tn in sorted({2.5,3.5,*config["tau"]["tau_node_mm"]}):
            for layer in ("all_screened_paths","smooth_15deg_1_15"):
                counts=dict(identity_n=len(eligible),metric_chord_n=0,screened_path_n=0,
                            path_and_metric_n=0,correct_direct_n=0,matched_prediction_n=0)
                arm_status=defaultdict(list)
                for case,(ref,truth,smooth) in eligible.items():
                    counts["metric_chord_n"]+=ref["metrology_chord_eligible"]=="1"
                    if truth is None or (layer=="smooth_15deg_1_15" and not smooth):
                        continue
                    counts["screened_path_n"]+=1
                    metric=ref["metrology_chord_eligible"]=="1"
                    counts["path_and_metric_n"]+=metric
                    r=match.get((tn,case),{})
                    direct=(r.get("correct_measurable") and r.get("selected_edge_type_from")=="adjacent"
                            and r.get("selected_edge_type_to")=="adjacent")
                    counts["correct_direct_n"]+=bool(direct)
                    sample=samples.get((branch,ref["date_from"],ref["date_to"],r.get("expected_source"),r.get("predicted_target"))) if direct and metric else None
                    counts["matched_prediction_n"]+=bool(sample)
                    for method in methods:
                        p=predicted[sample].get(method,{}) if sample else {}
                        item=dict(plant=plant,fold=fold,branch=branch,tau_node_mm=tn,path_layer=layer,method=method,
                            case_id=case[0],persistent_internode_id=case[1],sample=sample or "",correct_direct=bool(direct),
                            chord_reference_eligible=metric,prediction_status=p.get("status","not_end_to_end_measurable"))
                        for k,v in truth.items():
                            raw=p.get(f"delta_{k}_mm")
                            item[f"reference_delta_{k}_mm"]=v
                            item[f"error_delta_{k}_mm"]=float(raw)-v if p.get("status")=="full" and raw not in (None,"") else None
                        rows.append(item)
                        arm_status[method].append(item)
                for method in methods:
                    stats={}
                    for metric in ("D","S","Q"):
                        values=[r[f"error_delta_{metric}_mm"] for r in arm_status[method] if r[f"error_delta_{metric}_mm"] is not None]
                        stats.update({f"delta_{metric}_{k}":v for k,v in abs_statistics(values).items()})
                    denominators.append(dict(plant=plant,fold=fold,branch=branch,tau_node_mm=tn,path_layer=layer,
                        method=method,**counts,**stats,scoring_status="scored" if stats["delta_D_n"] else "N/A"))
    main=output/"end_to_end_reference_rows.csv"
    summary=output/"path_stratified_denominators.csv"
    write_csv(main,rows,("plant","fold","branch","tau_node_mm","path_layer","method","case_id","prediction_status"))
    write_csv(summary,denominators)
    hashes={p:digest(p) for p in (main,summary)}
    e7_diagnostic(output/"REFERENCE_ENDPOINT_GEOMETRY_DIAGNOSTIC_ONLY",plant,eligible,official)
    if any(digest(p)!=h for p,h in hashes.items()):
        raise RuntimeError("The reference-endpoint diagnostic changed end-to-end scoring")


def macro_metrics(details):
    scopes=defaultdict(list)
    for row in details:
        if row["regime"]!="fixed_cross_fold":
            continue
        key=(row["geometry"],row["method"],row["tau_node_mm"],row["tau_delta_mm"],row["tier"])
        scopes[key].append(row)
    rows=[]
    for (geometry,method,tn,td,tier),group in sorted(scopes.items()):
        metrics={}
        for k in ("edge_f1","node_f1","MAE_mm","RMSE_mm","bias_mm"):
            values=[r[k] for r in group if r.get(k) is not None]
            metrics[f"macro_{k}"]=float(np.mean(values)) if values else None
            metrics[f"plants_with_{k}"]=len(values)
        rows.append(dict(geometry=geometry,method=method,tau_node_mm=tn,tau_delta_mm=td,tier=tier,
                         farms_weighting="equal per available plant; BFS development exposed",**metrics))
    return rows


def final_worker():
    test=verify()
    when=stamp()
    if datetime.fromisoformat(when)<=datetime.fromisoformat(test["sealed_at"]):
        raise RuntimeError("Prediction seal timestamp must precede final scoring")
    marker=LOG/"final_unblind_started.json"
    save(marker,dict(started_at=when,predictions_sha256=digest(TEST_SEAL),folds=list(FOLDS)),seal=True)
    probes=permission_probe([*(BUNDLES/p/ADJUDICATED for p in PLANTS),DETAILS,PATHS],[ORIGINAL])
    save(LOG/"final_unblind_isolation.json",probes,seal=True)
    reference_hashes=read(PATH_AUTHORITY)["files_sha256"]
    if any(digest(p)!=reference_hashes[str(p.relative_to(ROOT))] for p in (DETAILS,PATHS)):
        raise RuntimeError("Published path evidence differs from the frozen Stage 5 screen")
    detail=csv_rows(DETAILS)
    paths={(r["scan_id"],r["edge_id"]):r for r in csv_rows(PATHS)}
    expected_chains=[127,78,52,47]
    counts=[sum(n[0] for n in FIXED.values()),sum(r["identity_eval_eligible"]=="1" for r in detail),
            sum(r["metrology_chord_eligible"]=="1" for r in detail),
            sum(r["metrology_non_bending_shrink_eligible"]=="1" for r in detail)]
    if counts!=expected_chains:
        raise RuntimeError(f"Changed frozen denominator chain: {counts}")
    metrics=[]
    for fold,(_,_,plant) in FOLDS.items():
        print(fold,plant,"formal unified score",flush=True)
        scorer=plant_scorer(plant)
        config=fold_lock(fold)[1]
        associations=read(E2/fold/"associations.json")
        rows,official,full=score_e2(plant,fold,config,scorer,associations,E2/"unblinded"/fold)
        metrics.extend(rows)
        score_e1(plant,fold,scorer,official,E1/"unblinded"/fold)
        score_e7(plant,fold,config,E7/fold,official,full,detail,paths,E7/"unblinded"/fold)
    write_csv(E2/"unblinded/three_plant_macro_descriptive.csv",macro_metrics(metrics))
    save(LOG/"final_unblind_completed.json",dict(completed_at=stamp(),predictions_sha256=digest(TEST_SEAL),
         denominator_chain=counts,methods=list(METHODS),folds=list(FOLDS),
         path_evidence_sha256={str(p.relative_to(ROOT)):digest(p) for p in (DETAILS,PATHS)}),seal=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("final_unblind",),required=True)
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        final_worker()
        return
    verify()
    destination=[p/"unblinded" for p in (E1,E2,E7)]
    for folder in destination:
        folder.mkdir()
    rc=timed("final_unblind_all_three_folds",[SAM,"-B",__file__,*sys.argv[1:],"--worker"],
             sandbox=opened_reference_policy([*destination,LOG]),input_scope="All three previously sealed folds; one release")
    if rc:
        raise SystemExit(rc)


if __name__=="__main__":
    main()
