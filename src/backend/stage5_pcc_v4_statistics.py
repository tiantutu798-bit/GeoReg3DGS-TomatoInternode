"""Prediction-only sector and negative-chord statistics on hash-verified v2 results."""
from collections import Counter
from itertools import combinations
from statistics import mean, median

from stage5_pcc_bfs_preflight import ROOT,digest
from stage5_pcc_v4_archive import ARCHIVE,ARCHIVE_V2,V2,V3,V4,checked_files,verified_copy
from stage5_pcc_v4_prediction import csv_save,dump,load,rows_csv

OUT=ROOT/"results/28"/V4
PARENT_V3=ROOT/"results/28"/V3
PARENT=ROOT/"results/28"/V2
TREE="TreeQSM_2.4.1_local_stem_adapter"
METRICS=("D","S","Q")


def descriptive(data, metric):
    values=[r[f"delta_{metric}_mm"] for r in data]
    signs=Counter(0 if v==0 else 1 if v>0 else -1 for v in values)
    return dict(n=len(values),mean=mean(values),median=median(values),
           negative=signs[-1],zero=signs[0],positive=signs[1],
           positive_fraction=signs[1]/len(values)) if values else dict(n=0)


def azimuth(out, sections, outcomes):
    whole=[r for r in sections if r["method"]=="PCC"]
    cov=[]
    for branch in ("B1","B2"):
        fit=[r for r in outcomes if r["method"]=="PCC" and r["branch"]==branch]
        accepted=Counter(r["status"] for r in fit)
        for region in ("all_sections","stem_interior"):
            selected=[r for r in whole if r["branch"]==branch and
                               (region=="all_sections" or r["endpoint_transition"]=="False")]
            row=dict(branch=branch,region=region,total_stations=len(selected),n_pairs=len(fit),
                 n_supported_sections=sum(r["status"]=="supported" for r in selected),
                 full=accepted["full"],local_only=accepted["local_only"],rejected=accepted["rejected"])
            for name in ("shell_points","camera_confirmed_points","point_sectors","point_empty_deg"):
                data=[float(r[name]) for r in selected if r.get(name)]
                row.update({name+"_n":len(data),name+"_median":median(data) if data else None})
            cov.append(row)
    csv_save(out/"bfs_azimuth_coverage.csv",cov)
    return cov


def paired(out,outcomes):
    chord={r["sample"]:float(r["delta_D_mm"]) for r in outcomes
           if r["method"]=="endpoints_chord"}
    values=[]
    for r in outcomes:
        if chord[r["sample"]]>=0 or r["status"]!="full":
            continue
        d=float(r["delta_D_mm"])
        if abs(d-chord[r["sample"]])>1e-7:
            raise ValueError("Full-span endpoints differ in the negative chord matched set")
        v={key:r[key] for key in ("sample","branch","date_from","date_to","persistent_internode_id","method")}
        v["delta_D_mm"]=d
        for metric in ("S","Q"):
            key=f"delta_{metric}_mm"
            if r.get(key):
                v[key]=float(r[key])
        if all(f"delta_{m}_mm" in v for m in METRICS):
            assert abs(v["delta_Q_mm"]-v["delta_S_mm"]+d)<1e-7
            v["D_to_S_sign_flip"]=v["delta_S_mm"]>0
            v["D_to_Q_positive"]=v["delta_Q_mm"]>0
        values.append(v)
    csv_save(out/"bfs_negative_chord_same_sample.csv",values)
    summary=[]
    nbranch={b:sum(float(r["delta_D_mm"])<0 for r in outcomes if r["method"]=="endpoints_chord" and r["branch"]==b)
             for b in ("B1","B2")}
    for branch in nbranch:
        for method in sorted({r["method"] for r in outcomes}):
            selected=[v for v in values if v["branch"]==branch and v["method"]==method]
            result=dict(branch=branch,method=method,negative_chord_denominator=nbranch[branch],n=len(selected))
            for m in METRICS:
                stat=descriptive([r for r in selected if f"delta_{m}_mm" in r],m)
                result.update({f"delta_{m}_{k}":v for k,v in stat.items()})
            summary.append(result)
    csv_save(out/"bfs_negative_chord_paired_summary.csv",summary)
    shared=[]
    for branch in nbranch:
        for a,b in combinations(sorted({r["method"] for r in values if "delta_S_mm" in r}),2):
            first={r["sample"]:r for r in values if r["method"]==a and r["branch"]==branch}
            second={r["sample"]:r for r in values if r["method"]==b and r["branch"]==branch}
            ids=sorted(first.keys()&second.keys())
            for method,table in ((a,first),(b,second)):
                group=[table[key] for key in ids]
                row=dict(branch=branch,method_a=a,method_b=b,method=method,n=len(ids),sample_ids=ids)
                for m in METRICS:
                    row.update({f"delta_{m}_{k}":v for k,v in descriptive(group,m).items()})
                shared.append(row)
    csv_save(out/"bfs_negative_chord_between_methods.csv",shared)
    return summary


def main():
    verified=checked_files(PARENT)
    summary_v3=checked_files(PARENT_V3,V3)
    OUT.mkdir(exist_ok=False)
    archived=OUT/"source_prediction_v2"
    verified_copy(PARENT,archived,verified)
    source=archived/"full_BFS"
    y=rows_csv(source/"growth_differences.csv")
    assert len(y)==330
    assert Counter(r["branch"] for r in y if r["method"]=="endpoints_chord")=={"B1":27,"B2":28}
    stats=azimuth(OUT,rows_csv(source/"sections.csv"),y)
    comparison=paired(OUT,y)
    stable_tables=("bfs_azimuth_coverage.csv","bfs_negative_chord_same_sample.csv",
                   "bfs_negative_chord_paired_summary.csv","bfs_negative_chord_between_methods.csv")
    assert all(digest(OUT/name)==summary_v3[(PARENT_V3/name).relative_to(ROOT).as_posix()] for name in stable_tables)
    dump(OUT/"prediction_statistics.json",dict(scope="prediction_only",case_count=55,method_rows=330,
      v2_verified_files=len(verified),v2_reproduction=load(PARENT/"reproducibility.json"),v2_batch_manifest_sha256=digest(ARCHIVE_V2),
      v3_batch_manifest_sha256=digest(ARCHIVE),v3_summary_sha256=summary_v3,
      raw_payload_inside_batch=archived.name,regenerated_tables_identical_to_v3=list(stable_tables),
      v2_read_only_sha256=verified,azimuth=stats,negative_chord=comparison,
      interpretation="Each full-span method is compared with the same endpoints_chord case. Cross-method rows additionally use the exact pairwise overlap. The tables measure geometry only."))
    print("Prediction-only tables:",len(verified),"v2 files verified, 55 x 6 rows",flush=True)


if __name__=="__main__":
    main()
