"""Scoring-only evidence of screened published-path artifacts and matched errors."""
import csv
from itertools import chain,combinations
from statistics import mean,median
from math import sqrt, isclose

from stage5_pcc_bfs_preflight import ROOT,digest
from stage5_pcc_v4_archive import CONFIG,V2,V3,V4,checked_files,verified_copy
from stage5_pcc_v4_prediction import csv_save,dump,load,rows_csv

SCOPE="REFERENCE_ENDPOINT_GEOMETRY_DIAGNOSTIC_ONLY"
WARNING="评分侧参考端点条件诊断，严禁计入端到端预测主表"
QUAL=ROOT/"reference/05/第一阶段补齐_20261201/pgt_arc_path_qualification.csv"
OLD=ROOT/"results/31"/V2
OUT=ROOT/"results/31"/V4
OLD_V3=ROOT/"results/31"/V3
KEYS=("S_mm","D_mm","Q_mm")


def bfs_paths():
    with QUAL.open("rb") as f:
        header=next(f).decode("utf-8-sig")
        lines=(raw.decode("utf-8") for raw in f if raw.startswith(b"BFS_"))
        return {(r["scan_id"],r["edge_id"]):r for r in csv.DictReader(chain([header],lines))}


def error_metrics(errors):
    return dict(n=len(errors),MAE=mean(map(abs,errors)),RMSE=sqrt(mean(x*x for x in errors)),
                MedAE=median(map(abs,errors)),signed_bias=mean(errors)) if errors else dict(n=0)


def join_refs(rows, refs, qual, rule):
    joined={}
    for sample,source in refs.items():
        days=[]
        for before in source["daily"]:
            q=qual[f"BFS_{before['date']}",before["edge_id"]]
            assert q["arc_reference_status"]=="passes_same_source_path_screen"
            assert isclose(float(q["path_length_recomputed_mm"]),before["S_mm"],rel_tol=0,abs_tol=1e-5)
            angle=float(q["max_local_turn_deg"])
            ratio=float(q["arc_chord_ratio"])
            flags=[]
            if angle>rule["turn_deg_max"]:
                flags.append("turn_above_15_deg")
            if ratio>rule["arc_chord_ratio_max"]:
                flags.append("arc_chord_ratio_above_1.15")
            days.append(dict(**before,max_local_turn_deg=angle,arc_chord_ratio=ratio,artifact_flags=flags))
        passed=not any(day["artifact_flags"] for day in days)
        joined[sample]=dict(source,daily=days,smooth_same_source_path=passed)
    enriched=[]
    for old in rows:
        ref=joined[old["sample"]]
        row=dict(old,smooth_same_source_path=ref["smooth_same_source_path"],scope=SCOPE,warning=WARNING)
        for side,d in zip(("from","to"),ref["daily"]):
            for k in ("edge_id","max_local_turn_deg","arc_chord_ratio","artifact_flags"):
                row[f"{side}_{k}"]=d[k]
        enriched.append(row)
    return joined,enriched


def create_stats(joined,detail):
    methods=sorted({r["method"] for r in detail})
    by={(r["branch"],r["method"],r["sample"]):r for r in detail}
    stats,pairs,matched=[],[],[]
    for branch in ("B1","B2"):
        for stratum in ("all","smooth","flagged"):
            ids=sorted(key for key,v in joined.items() if v["branch"]==branch and
               (stratum=="all" or v["smooth_same_source_path"]==(stratum=="smooth")))
            for metric in KEYS:
                error="signed_error_delta_"+metric
                candidates={m:{sample:float(by[branch,m,sample][error]) for sample in ids if
                    by[branch,m,sample]["status"]=="full" and by[branch,m,sample].get(error) is not None and
                    by[branch,m,sample].get(error)!=""} for m in methods}
                for method,values in candidates.items():
                    stats.append(dict(scope=SCOPE,warning=WARNING,branch=branch,stratum=stratum,metric=metric,
                        method=method,denominator=len(ids),**error_metrics(list(values.values()))))
                for left,right in combinations(methods,2):
                    a,b=candidates[left],candidates[right]
                    same=sorted(a.keys()&b.keys())
                    av,bv=[a[k] for k in same],[b[k] for k in same]
                    rec=dict(scope=SCOPE,warning=WARNING,branch=branch,stratum=stratum,metric=metric,
                        method_a=left,method_b=right,denominator=len(ids),n_same=len(same),sample_ids=same)
                    for suffix,errors in (("a",av),("b",bv)):
                        rec.update({f"{key}_{suffix}":value for key,value in error_metrics(errors).items() if key!="n"})
                    if same:
                        rec["absolute_error_mean_a_minus_b"]=mean(abs(x)-abs(y) for x,y in zip(av,bv))
                    pairs.append(rec)
                    matched.extend(dict(scope=SCOPE,warning=WARNING,branch=branch,stratum=stratum,metric=metric,
                        method_a=left,method_b=right,sample=k,signed_error_a=a[k],signed_error_b=b[k]) for k in same)
    return stats,pairs,matched


def main():
    verified=checked_files(OLD)
    v3_records=checked_files(OLD_V3,V3)
    projected=ROOT/"logs"/V2/"bfs_score_inputs"
    projected_records=checked_files(projected)
    cfg=load(CONFIG)
    prov=load(ROOT/"logs"/V2/"bfs_score_inputs/provenance.json")
    path_sha=digest(QUAL)
    assert path_sha==prov["file_sha256"][QUAL.relative_to(ROOT).as_posix()]
    OUT.mkdir(exist_ok=False)
    old_payload=OUT/"source_scoring_v2"
    verified_copy(OLD,old_payload,verified)
    verified_copy(projected,old_payload/"bfs_only_reference_projection",projected_records)
    for name in ("bfs_scoring_summary.json","bfs_reference_and_failures.csv"):
        (OUT/name).write_bytes((old_payload/name).read_bytes())
    main_hash={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}
    report=load(OUT/"bfs_scoring_summary.json")
    assert report["denominator"]==dict(identity=31,chord=25,path=9,both=8)
    assert not report["geometry_reference_endpoints_used"] and all(
        r["intersect"]==0 and r["delta_S_error_mm"]==r["delta_Q_error_mm"]=="N/A"
        for r in report["scores"].values())
    out=OUT/SCOPE
    out.mkdir()
    old=load(old_payload/SCOPE/"reference_endpoint_geometry_diagnostic.json")
    rules=cfg["v3_amendment"]["scoring_only"]
    paths=bfs_paths()
    csv_save(out/"bfs_path_qualification_source.csv", list(paths.values()))
    refs,detail=join_refs(old["rows"],old["references"],paths,rules)
    assert len(refs)==16 and len(detail)==96
    by_reference=[]
    for sample,row in refs.items():
        rec=dict(scope=SCOPE,warning=WARNING,sample=sample,
                 **{k:row[k] for k in ("branch","case_id","persistent_internode_id","date_from","date_to","smooth_same_source_path")})
        for side,day in zip(("from","to"),row["daily"]):
            rec.update({side+"_"+key:day[key] for key in ("edge_id","S_mm","D_mm","Q_mm",
                      "max_local_turn_deg","arc_chord_ratio","artifact_flags")})
        rec.update({"reference_delta_"+key:val for key,val in row["delta"].items()})
        by_reference.append(rec)
    stats,pairs,paired_samples=create_stats(refs,detail)
    csv_save(out/"reference_path_artifacts_by_pair.csv",by_reference)
    csv_save(out/"reference_endpoint_geometry_diagnostic.csv",detail)
    csv_save(out/"reference_path_stratified_metrics.csv",stats)
    csv_save(out/"reference_path_paired_metrics.csv",pairs)
    csv_save(out/"reference_path_matched_errors.csv",paired_samples)
    dump(out/"reference_endpoint_geometry_diagnostic.json",dict(old,references=refs,rows=detail,warning=WARNING,
         qualification_csv_sha256=path_sha,stratum_rule=rules,statistics=stats,paired_statistics=pairs,
         v2_verified_files=len(verified)))
    comparable=("reference_endpoint_geometry_diagnostic.csv","reference_path_artifacts_by_pair.csv",
                "reference_path_stratified_metrics.csv","reference_path_paired_metrics.csv","reference_path_matched_errors.csv")
    assert all(digest(out/name)==v3_records[(OLD_V3/SCOPE/name).relative_to(ROOT).as_posix()] for name in comparable)
    if any(digest(OUT/key)!=val or val!=v3_records[(OLD_V3/key).relative_to(ROOT).as_posix()] for key,val in main_hash.items()):
        raise AssertionError("Main scorer changed during reference endpoint diagnostic")
    dump(OUT/"isolation_and_provenance.json",dict(main_files_identical_to_v2=True,main_table_sha256=main_hash,
        main_table_contributions_from_diagnostic=0,v2_read_only_sha256=verified,qualified_pair_count=len(refs)//2,
        v3_scoring_sha256=v3_records,regenerated_tables_identical_to_v3=list(comparable),
        bfs_only_projected_reference_sha256=projected_records,self_contained_scoring_payload=old_payload.name,
        path_sha256=path_sha,correct_direct_intersection="0/9"))
    print("Scoring isolated 0/9; diagnostic 8 references, 96 method rows",flush=True)


if __name__=="__main__":
    main()
