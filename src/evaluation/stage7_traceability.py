"""Walk representative paper results back to sealed predictions and raw observations."""
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from stage7_e5a_wur import skeleton, segment_path
from stage7_execution import BATCH,CONFIG,PHENO,PHENO_RUN,PROJECT,ROOT,WUR,now,out,put,read,ref,rows,sha
from stage7_unified_stats_and_tables import CLOSE,E2,PLANTS,S1,V3,key,rel,truth

DEST=out(46)
TABLE=out(45)
BUNDLES=ROOT/"logs/20261207_stage6_lopo_cache_and_blind/sealed_reference_bundles"
CACHE=CONFIG/"stage6_shared_cache_manifest_v3.json"
STAGE6_SEAL=CONFIG/"stage6_test_predictions_sealed_v3.json"
VIEWS=ROOT/"reference/07/20261202_v2_3fold/views_with_folds.csv"
ORIG=ROOT/"results/02/20261201_182014_ae571vez/scans.csv"
SCORER=ROOT/"scripts/stage6_v3_final_scoring.py"
PGT_REF=S1/"eligible_pairs_detailed_v3_4.csv"


def entry(path,expected=None,**extra):
    digest=sha(path)
    if expected is not None and digest!=expected:
        raise RuntimeError(f"Recorded source hash mismatch: {path}")
    return dict(path=str(path),sha256=digest,**extra)


def find(file,predicate):
    for i,r in enumerate(rows(file),2):
        if predicate(r):
            return r,entry(file,row=i)
    raise LookupError(f"No matching source row: {file}")


def are_same(actual, recorded, name):
    if actual!=recorded:
        raise RuntimeError(f"Exact replay mismatch for {name}: {actual!r} vs {recorded!r}")
    return dict(actual=actual,expected=recorded,absolute_delta=0)


def xyz_length(scan,node_edge):
    edges={x["id"]:x for x in scan["edges"]}
    e=edges[node_edge]
    nodes={x["id"]:x["xyz"] for x in scan["nodes"]}
    return float(np.linalg.norm(np.subtract(nodes[e["upper"]],nodes[e["lower"]])))


def pgt_case(code,fold,method,backend,predicate,results):
    plant=PLANTS[fold]
    basis=E2/"unblinded"/fold/"fixed_denominator_rows.csv"
    r, result_record=find(basis,lambda item:item["regime"]=="fixed_cross_fold" and item["tau_node_mm"]=="2.5"
                         and item["method"]==method and item["geometry"]==backend and predicate(item))
    raw=read(CACHE)["scans"]
    ref_observation, eligible_record=find(PGT_REF,lambda x:x["plant"]==plant and key(x)==key(r))
    table_file=TABLE/"table3_e2_cross_date_association.csv"
    t,cell=find(table_file,lambda x:x["plant"]==plant and x["geometry"]==backend and x["method"]==method
                and x["tolerance_mm"]=="2.5")
    check_fields={}
    metric=[x for x in rows(basis) if x["regime"]=="fixed_cross_fold" and x["tau_node_mm"]=="2.5"
            and x["method"]==method and x["geometry"]==backend and x["tier"]=="metric_chord"]
    errors=[float(x["delta_error_mm"]) for x in metric if truth(x["correct_measurable"])]
    for col,value in (("N",len(metric)),("M",len(errors)),("S",sum(abs(e)<=2.5 for e in errors))):
        check_fields[f"table3_{col}"]=are_same(value,int(t[col]),f"{code}/{col}")
    assoc=E2/fold/"associations.json"
    s=read(assoc)[backend]
    frozen=Path(s["candidates"])
    manifest=read(STAGE6_SEAL)["folds"][fold]["files"]
    graph=read(frozen)["scans"]
    prediction=s["methods"][method]
    predicted_edge=Path(prediction["edges"])
    reference_tracks=ROOT/"reference/06/20261203_v3_4_final/78条身份裁决与公制资格_v3_4.csv"
    links=[cell,entry(SCORER),entry(STAGE6_SEAL),entry(assoc),result_record,eligible_record,
           entry(reference_tracks),entry(BUNDLES/plant/"rooted"/plant/"nodes.csv"),
           entry(BUNDLES/plant/"rooted"/plant/"day_edges.csv"),entry(frozen,manifest[rel(frozen)]),
           entry(predicted_edge,manifest[rel(predicted_edge)])]
    if "tracks" in prediction:
        track=Path(prediction["tracks"])
        links.append(entry(track,manifest[rel(track)]))
    else:
        links.append(entry(Path(prediction["nodes"]),manifest[rel(Path(prediction["nodes"]))],
                           role="tracks materialized by frozen sequential linker"))
        links.append(entry(ROOT/"scripts/19_ita_multiday_recovery.py"))
    d0,d1=(r[c] for c in ("date_from","date_to"))
    if r["predicted_target"]:
        matches=[x for x in rows(predicted_edge) if x["date_from"][-5:]==d0[-5:] and x["date_to"][-5:]==d1[-5:]
                 and x["source_edge"]==r["expected_source"] and x["target_edge"]==r["predicted_target"]]
        if len(matches)!=1:
            raise RuntimeError(f"No unique frozen prediction for {code}")
        check_fields["selected_target_edge"]=are_same(matches[0]["target_edge"],r["predicted_target"],code)
    if r["correct_measurable"]=="True":
        a=xyz_length(graph[d0],r["expected_source"])
        b=xyz_length(graph[d1],r["expected_target"])
        target=float(ref_observation["chord_to_mm"])-float(ref_observation["chord_from_mm"])
        check_fields["reference_growth_mm"]=are_same(target,float(r["reference_delta_L_mm"]),code)
        check_fields["prediction_growth_mm"]=are_same(b-a,float(r["delta_L_mm"]),code)
        check_fields["error_mm"]=are_same(b-a-target,float(r["delta_error_mm"]),code)
    for day in (d0,d1):
        scan=f"{plant}_{day}"
        inv,_=find(ORIG,lambda item:item["scan_id"]==scan)
        cal,pose=(ROOT/raw[scan][k] for k in ("calibration","poses"))
        links.extend([entry(cal),entry(pose)])
        original_view,_=find(VIEWS,lambda rd:rd["scan_id"]==scan and rd["split"]=="modeling"
                              and Path(rd["rgb_path"]).name in {m["image"] for m in read(pose)["images"]})
        links.append(entry(PROJECT/original_view["rgb_path"],original_view["sha256"],role="registered modeling RGB"))
        for field in ("ply","annotations","graph"):
            if inv[field]:
                links.append(entry(PROJECT/inv[field],role="released "+field))
    if code in ("CH_candidate_background","BBH_laser_extent"):
        data=ROOT/"logs"/CLOSE/"v3_cross_plant_boundary_evidence.csv"
        date="2025-06-17" if plant=="BBH" else next((d for d in (d0,d1) if d.endswith("06-26")),d0)
        info,trace=find(data,lambda x:x["plant"]==plant and x["date"]==date and x["backend"]==backend)
        links.append(trace)
        if plant=="BBH":
            date="2025-06-17"
            record,_=find(ORIG,lambda rr:rr["scan_id"]==f"{plant}_{date}")
            extents=read(PROJECT/record["graph"])["meta"]["global_metrics"]["aabb_extent"]
            check_fields["official_laser_extent_mm"]=are_same(
                " × ".join(f"{1000*v:.1f}" for v in extents),info["official_laser_extent_mm"],code)
        else:
            check_fields["old_prompt_used_on_07_01"]=are_same(raw["CH_2025-07-01"]["old_prompt_used_by_geometry"],True,code)
            check_fields["archived_candidate_failure"]=are_same(r["failure_code"],"endpoint_unattributed",code)
    results.append(dict(case=code,plant=plant,dates=[d0,d1],method=method,geometry=backend,
        reference_id=r["persistent_internode_id"],case_id=r["case_id"],failure_code=r["failure_code"],
        verified_cells=check_fields,trace=links))


def wur_case(results):
    root=out(41)/"unblinded"
    index=root/"e5a_wur_curved_stem_evidence.csv"
    highest=max(rows(index),key=lambda r:float(r["path_minus_chord_mm"]))
    target=(highest["plant_id"],highest["node_id"])
    def matching(row):
        return (row["plant_id"],row["node_id"])==target
    row, detail=find(root/"e5a_wur_per_internode_rows.csv",matching)
    source, source_row=find(ref(41)/"wur_eligibility_and_manual_lengths.csv",matching)
    pred=out(41)/"predictions_verified/e5a_predictions.csv"
    pred_row,line=find(pred,lambda r:matching(r) and r["method"]=="Published_Skeleton_Path")
    cell,table_link=find(TABLE/"table5_e5_external_validation.csv",lambda r:r["value_name"]=="弧弦差中位数 (mm)")
    seal=CONFIG/"stage7_e5a_predictions_sealed_v1.json"
    check=read(seal)["files"]
    entry(pred,check[rel(pred)])
    with ZipFile(WUR) as z:
        nodes,manual=skeleton(z,source["skeleton_member"])
        manual_value,manual_line=manual[int(row["node_id"])]
        pathway=segment_path({str(k):v for k,v in nodes.items()},str(row["previous_attachment_node"]),str(row["node_id"]))
        D=float(np.linalg.norm(pathway[-1]-pathway[0]))
        S=float(np.linalg.norm(np.diff(pathway,axis=0),axis=1).sum())
        members=[dict(member=row[c+"_member"],crc32=f"{z.getinfo(row[c+'_member']).CRC:08x}",
                      crc_matches_phase7_ref=f"{z.getinfo(row[c+'_member']).CRC:08x}"==source[c+"_crc32"])
                 for c in ("skeleton","cloud")]
    checks=dict(manual_length_mm=are_same(manual_value,float(source["manual_length_mm"]),"WUR raw manual"),
        manual_source_line=are_same(manual_line,int(source["skeleton_csv_line"]),"WUR raw line"),
        path_minus_chord_mm=are_same(S-D,float(pred_row["Q_mm"]),"WUR chord and path"),
        plant_group_median=are_same(float(np.median([float(t["path_minus_chord_mm"]) for t in rows(index)])),
                                    float(cell["value"]),"WUR Table 5"))
    if not all(x["crc_matches_phase7_ref"] for x in members):
        raise RuntimeError("WUR record member CRC drift")
    results.append(dict(case="WUR_maximum_curvature",plant=row["plant_id"],node=row["node_id"],
        verified_cells=checks,trace=[table_link,entry(ROOT/"scripts/stage7_e5a_wur.py"),entry(seal),line,detail,source_row,
         dict(zip_path=str(WUR),members=members,manual_row=manual_line)]))


def pheno_cases(results):
    b=out(42)
    detail=b/"unblinded/e5b_pheno4d_per_pair_rows.csv"
    s=rows(detail)
    pred=b/"predictions/natural/natural_predictions.csv"
    seal=CONFIG/"stage7_e5b_predictions_sealed_v1.json"
    signed=read(seal)["files"]
    index=ref(42)/"perm_to_published_leaf_ids.csv"
    inventory=PHENO_RUN/"pheno4d_tomato_scans.csv"
    inverse={(r["plant_id"],r["date"],r["perm_leaf_id"]):r for r in rows(index)}
    file_rows={(r["plant_id"],r["month_day"]):r for r in rows(inventory)}
    for code, outcome in (("Pheno_leaf_correct", 1),("Pheno_leaf_wrong",0)):
        row,ref_line=find(detail,lambda r:r["method"]=="ITA-Leaf" and r["target_perm_id"] and int(r["correct"])==outcome)
        p,a,c=(row[k] for k in ("plant_id","date_from","date_to"))
        signature=tuple(row[k] for k in ("plant_id","date_from","date_to","method","source_perm_id","target_perm_id"))
        prediction, pred_line=find(pred,lambda r:tuple(r[k] for k in ("plant_id","date_from","date_to","method",
                                                                      "source_perm_id","target_perm_id"))==signature)
        entries=[inverse[p,a,prediction["source_perm_id"]],inverse[p,c,prediction["target_perm_id"]]]
        checks={"confirmed_published_ID_disposition":are_same(
            int(entries[0]["published_leaf_id"]==entries[1]["published_leaf_id"]),outcome,code)}
        subset=[r for r in s if r["plant_id"]==p and r["method"]==row["method"]]
        n=sum(int(x["fixed_common"]) for x in subset)
        predicted=sum(bool(x["target_perm_id"]) for x in subset)
        tp=sum(int(x["correct"]) for x in subset)
        table_row,cell=find(TABLE/"table5_e5_external_validation.csv",lambda r:
                           r["experiment"]=="E5b" and r["stratum"]==p and r["method"]==row["method"])
        checks["table5_plant_edge_F1"]=are_same(2*tp/(n+predicted),float(table_row["value"]),code)
        evidence=[]
        with ZipFile(PHENO) as archive:
            for d, mapping in zip((a,c),entries):
                record=file_rows[p,d]
                entry_crc=f"{archive.getinfo(record['member']).CRC:08x}"
                checks[f"{d}_CRC32"]=are_same(entry_crc,mapping["zip_crc32"],code)
                evidence.append(dict(member=record["member"],crc32=entry_crc,
                                     size=archive.getinfo(record["member"]).file_size,
                                     ephemeral_id=mapping["perm_leaf_id"],released_id=mapping["published_leaf_id"]))
        results.append(dict(case=code,plant=p,dates=[a,c],method=row["method"],verified_cells=checks,
            trace=[cell,entry(ROOT/"scripts/stage7_leaf_association.py"),entry(seal),entry(pred,signed[rel(pred)]),
                pred_line,ref_line,entry(index),entry(inventory),dict(zip_path=str(PHENO),members=evidence)]))


def main():
    cases=[]
    try:
        pgt_case("BFS_success","fold_3","ITA-Full","B1",lambda r:
                 r["tier"]=="metric_chord" and r["case_id"]=="CASE-01" and r["correct_measurable"]=="True",cases)
        pgt_case("BFS_cross_date_identity_error","fold_3","R0","B1",lambda r:
                 r["tier"]=="identity" and r["case_id"]=="CASE-01" and r["failure_code"]=="identity_mismatch_or_bridging",cases)
        pgt_case("CH_candidate_background","fold_1","ITA-Full","B2",lambda r:
                 r["tier"]=="identity" and r["case_id"]=="CASE-27" and r["failure_code"]=="endpoint_unattributed",cases)
        pgt_case("BBH_laser_extent","fold_2","ITA-Full","B2",lambda r:
                 r["tier"]=="identity" and r["case_id"]=="CASE-21" and r["failure_code"]=="pose_fail",cases)
        wur_case(cases)
        pheno_cases(cases)
    except (LookupError,OSError,ValueError,RuntimeError) as exc:
        put(DEST/"hard_stop_traceability.json",dict(at=now(),passed=False,error=repr(exc),finished_cases=cases))
        raise
    put(DEST/"end_to_end_traceability_audit.json",dict(at=now(),passed=True,cases=cases,complete_n=len(cases),
        numeric_difference=0,scope="Seven representative audit strata, checked numeric cells and every listed hop"))
    headings=["# 附录 A 反向追溯审计","","7 条代表案例逐跳通过。所核数值逐项精确复算，路径和哈希在 JSON 明细中。","",
              "| 案例 | 植株 | 检核项 | 溯源跳数 |","| --- | --- | --- | --- |"]
    for r in cases:
        headings.append(f"| {r['case']} | {r['plant']} | {', '.join(r['verified_cells'])} | {len(r['trace'])} |")
    (DEST/"end_to_end_traceability_audit.md").write_text("\n".join(headings)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
