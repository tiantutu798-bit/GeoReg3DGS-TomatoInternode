"""Propagate size perturbations and audit fixed-denominator losses without retraining."""
from collections import Counter,defaultdict
import math
from pathlib import Path
from statistics import mean,median

import numpy as np

from stage7_execution import CONFIG, PROTOCOL, ROOT, now, out, put, read, rows, sha, table
from stage7_unified_stats_and_tables import CLOSE,E1,E2,E7,PLANTS,S1,as_num,key,rel,truth

DEST=out(46)
DETAILED=S1/"eligible_pairs_detailed_v3_4.csv"
CACHE=CONFIG/"stage6_shared_cache_manifest_v3.json"
E2_REPLAY=DEST/"v3_e2_replay/growth_rows_all_node_gates.csv"


def scope():
    cfg=read(PROTOCOL)["stats"]
    return sorted(set(cfg["primary_tolerances_mm"]+cfg["sensitivity_mm"]))


def error_stats(values):
    return dict(n=len(values),MAE_mm=mean(map(abs,values)) if values else None,
                RMSE_mm=math.sqrt(mean(x*x for x in values)) if values else None,
                bias_mm=mean(values) if values else None)


def e2_results():
    output=[]
    targets=defaultdict(list)
    for r in rows(DETAILED):
        if r["identity_eval_eligible"]=="1":
            targets[r["plant"],"identity"].append(key(r))
        if r["metrology_chord_eligible"]=="1":
            targets[r["plant"],"metric_chord"].append(key(r))
    raw=defaultdict(dict)
    for r in rows(E2_REPLAY):
        raw[r["fold"],r["geometry"],r["method"],float(r["tau_node_mm"])][key(r)]=r
    settings=rows(DEST/"v3_e2_replay/precision_recall_identity.csv")
    for r in settings:
        fold,g,m,tau=(r[k] for k in ("fold","geometry","method","tau_node_mm"))
        tau=float(tau)
        p=r["plant"]
        for tier in ("identity","metric_chord"):
            ids=targets[p,tier]
            vals=[raw[fold,g,m,tau].get(k,{}) for k in ids]
            errors=[float(v["delta_error_mm"]) for v in vals if truth(v.get("correct_measurable")) and v.get("delta_error_mm")]
            successful=sum(abs(v)<=tau for v in errors)
            output.append(dict(experiment="E2",plant=p,geometry=g,method=m,tolerance=tau,gate_unit="mm",
                stratum=tier,N=len(ids),M=len(errors),S=successful,S_over_N=successful/len(ids) if ids else None,
                edge_f1=r["edge_f1"] if tier=="identity" else None,node_f1=r["node_f1"] if tier=="identity" else None,
                evaluation="prespecified_primary" if tau in (2.5,3.5) else "sensitivity_only",
                **error_stats(errors)))
    return output,raw


def e7_results(e2_growth):
    recs=[]
    for fold,p in PLANTS.items():
        fit=read(E7/fold/"pilot_input_audit.json")["selected"]
        selected={(r["branch"],r["date_from"],r["date_to"],r["source_edge"],r["target_edge"]):r["sample"] for r in fit}
        growth={(r["sample"],r["method"]):r for r in rows(E7/fold/"growth_differences.csv")}
        reference=rows(E7/"unblinded"/fold/"end_to_end_reference_rows.csv")
        anchors=defaultdict(dict)
        for r in reference:
            if r["tau_node_mm"]=="2.5":
                anchors[r["branch"],r["path_layer"],r["method"]][r["case_id"],r["persistent_internode_id"]]=r
        full_detail={ (r["case_id"],r["persistent_internode_id"]):r for r in rows(DETAILED) if r["plant"]==p}
        for (g,tier,method),cases in anchors.items():
            for tau in scope():
                correct_direct,matched,qualified,values,absent=0,0,0,[],0
                for case,r in cases.items():
                    ref=full_detail[case]
                    k=key(ref)
                    candidate=e2_growth[fold,g,"ITA-Full",tau].get(k,{})
                    direct=truth(candidate.get("correct_measurable")) and all(
                        candidate.get("selected_edge_type_"+s)=="adjacent" for s in ("from","to"))
                    correct_direct+=bool(direct)
                    if not truth(r["chord_reference_eligible"]):
                        continue
                    qualified+=1
                    if not direct:
                        continue
                    id=selected.get((g,ref["date_from"],ref["date_to"],candidate.get("expected_source"),candidate.get("predicted_target")))
                    matched+=bool(id)
                    absent+=id is None
                    prediction=growth.get((id,method),{})
                    x=as_num(prediction.get("delta_D_mm" if method=="endpoints_chord" else "delta_S_mm"))
                    if x is not None and prediction["status"]=="full":
                        target=float(r["reference_delta_D_mm"] if method=="endpoints_chord" else r["reference_delta_S_mm"])
                        values.append(x-target)
                s=sum(abs(v)<=tau for v in values)
                recs.append(dict(experiment="E7",plant=p,geometry=g,method=method,tolerance=tau,gate_unit="mm",
                    stratum=tier,N=qualified,M=len(values),S=s,S_over_N=s/qualified if qualified else None,
                    screened_path_N=len(cases),correct_adjacent_N=correct_direct,matched_prediction_N=matched,
                    missing_sealed_samples_beyond_qualification=absent,
                    evaluation="prespecified_primary" if tau in (2.5,3.5) else "sensitivity_only",
                    error_target="ΔD_ref" if method=="endpoints_chord" else "ΔS_ref",**error_stats(values)))
    return recs


def tolerance():
    e2,raw=e2_results()
    e7=e7_results(raw)
    e5b=[dict(r,experiment="E5b",plant=r["plant_id"],tolerance=float(r["gate_variant"].split("_")[-1][:-1]),
              gate_unit="multiplier",stratum="natural_visible",M=r["tp"],S=r["tp"],
              evaluation="prespecified_primary" if r["gate_variant"]=="gate_1.00x" else "sensitivity_only")
          for r in rows(out(42)/"unblinded/e5b_gate_sensitivity.csv")]
    table(DEST/"tolerance_sensitivity.csv",[*e2,*e7,*e5b])


def calib_audit():
    index={}
    for scan,meta in sorted(read(CACHE)["scans"].items()):
        p,d=scan.split("_",1)
        if not meta.get("calibration"):
            continue
        file=ROOT/meta["calibration"]
        cal=read(file)
        checks=cal.get("check_pairs",{})
        jack=cal.get("repeat_jackknife",[])
        e=[abs(checks[k]["error_mm"]) for k in ("D-E","B-E") if k in checks]
        r=[abs(item["relative_to_full_percent"]) for item in jack]
        e_check=max(e) if e else None
        e_rep=.35*max(r) if r else None
        u_scan=math.hypot(e_check,e_rep) if e_check is not None and e_rep is not None else None
        index[p,d]=dict(plant=p,date=d,calibration_file=rel(file),sha256=sha(file),status=cal["status"],
            e_check_mm=e_check,e_rep_mm=e_rep,u_scan_mm=u_scan,
            nominal_independent_check_length_mm=checks.get("D-E",{}).get("theoretical_mm"),
            scale_mm_per_sfm_unit=cal.get("scale_mm_per_sfm_unit"),u_scan_source="stage6_fold_selection")
    table(DEST/"calibration_input_42_dates.csv",index.values())
    return index


def scale():
    config=read(PROTOCOL)["stats"]
    calibrated=calib_audit()
    reference=defaultdict(list)
    for r in rows(DETAILED):
        if r["metrology_chord_eligible"]=="1":
            reference[r["plant"]].append(r)
    sets=defaultdict(list)
    targets={}
    for fold,p in PLANTS.items():
        u95=read(CONFIG/f"stage6_{fold.replace('_','')}_frozen_v3.json")["tau"]["u95_mm"]
        targets[p]=u95
        source=E2/"unblinded"/fold/"fixed_denominator_rows.csv"
        for r in rows(source):
            if r["regime"]=="fixed_cross_fold" and r["tier"]=="metric_chord":
                sets[p,r["geometry"],r["method"],float(r["tau_node_mm"])].append(r)
        for tau in (2.5,3.5):
            for r in reference[p]:
                a,b=(float(r[x]) for x in ("chord_from_mm","chord_to_mm"))
                record=dict(r,L_from_mm=a,L_to_mm=b,
                            reference_delta_L_mm=b-a,correct_measurable=True)
                sets[p,"reference_mechanism","observed reference endpoints perturbed",tau].append(record)
    datekeys=sorted(calibrated)
    draw={}
    for seed in config["scale_seeds"]:
        generator=np.random.default_rng(seed)
        draw[seed]=dict(zip(datekeys,generator.uniform(-1.,1.,len(datekeys))))
    spec=[]
    for shared in config["scale_shared_fractions"]:
        for sign in (1,-1):
            spec.append(("Shared_Scale_Component",sign*shared,0,None))
    for independent in config["scale_date_independent"]:
        for seed in config["scale_seeds"]:
            spec.append(("Per_Date_Independent_Component",0.,independent,seed))
            for shared in config["scale_shared_fractions"]:
                for sign in (1,-1):
                    spec.append(("Combined_Shared_Plus_Independent",sign*shared,independent,seed))
    def amplitude(p,d,option):
        if option!="u95_mm":
            return option
        check=calibrated.get((p,d),{}).get("nominal_independent_check_length_mm")
        return targets[p]/check if check else None
    result=[]
    for (p,geometry,method,tau),recs in sorted(sets.items()):
        scored=[r for r in recs if truth(r["correct_measurable"]) and r.get("L_from_mm") not in ("",None)]
        for kind,shared,independent,seed in spec:
            errors,drifts,formula=[],[],[]
            positives=negative_after=direct_flips=0
            for r in scored:
                prev,next_date=r["date_from"],r["date_to"]
                a,b=(float(r[x]) for x in ("L_from_mm","L_to_mm"))
                target=float(r["reference_delta_L_mm"])
                x,y=(amplitude(p,d,independent) for d in (prev,next_date))
                if x is None or y is None:
                    continue
                eps_0=x*draw[seed][p,prev] if seed else 0.
                eps_1=y*draw[seed][p,next_date] if seed else 0.
                delta=b*(1.+shared+eps_1)-a*(1.+shared+eps_0)
                if seed is None and not math.isclose(delta,(b-a)*(1.+shared),rel_tol=0.,abs_tol=1e-11):
                    raise RuntimeError("Shared scale propagation did not reproduce")
                errors.append(delta-target)
                drifts.append(delta-(b-a))
                formula.append(math.hypot(x*a,y*b)/math.sqrt(3.))
                positives+=target>0.
                negative_after+=target>0. and delta<0.
                direct_flips+=(b-a)*delta<0.
            success=sum(abs(e)<=tau for e in errors)
            result.append(dict(plant=p,geometry=geometry,method=method,tolerance_mm=tau,scenario=kind,
                shared_s=shared,independent_scale_bound=independent,seed=seed,N=len(recs),baseline_measurable=len(scored),
                S=success,S_over_N=success/len(recs) if recs else None,positive_reference_n=positives,
                false_negative_growth_n=negative_after,false_negative_growth_rate=negative_after/positives if positives else None,
                induced_sign_reversals=direct_flips,scale_drift_RMSE_mm=math.sqrt(mean(x*x for x in drifts)) if drifts else None,
                expected_independent_sd_mm=mean(formula) if formula else None,fold_u95_mm=targets[p],**error_stats(errors)))
    table(DEST/"scale_perturbation_sensitivity.csv",result)


def waterfall():
    g={(r["plant"],r["scan"].split("_",1)[1]):r for r in rows(E1/"G1_all_dates.csv")}
    candidates=rows(S1/"all_temporal_edge_candidates_v3_4.csv")
    definite=rows(DETAILED)
    arc=defaultdict(list)
    boundary_file=ROOT/"logs"/CLOSE/"v3_cross_plant_boundary_evidence.csv"
    boundary={(r["plant"],r["date"],r["backend"]):r for r in rows(boundary_file)}
    source=read(CACHE)["scans"]
    cases=[]
    for fold,p in PLANTS.items():
        scopes=[("candidate", [r for r in candidates if r["plant"]==p]),
                ("identity",[r for r in definite if r["plant"]==p and r["identity_eval_eligible"]=="1"]),
                ("metric_chord",[r for r in definite if r["plant"]==p and r["metrology_chord_eligible"]=="1"]),
                ("same_source_arc",[r for r in definite if r["plant"]==p and r["identity_eval_eligible"]=="1"
                                   and r["same_source_arc_path_both_dates"]=="1"])]
        for r in rows(E7/"unblinded"/fold/"end_to_end_reference_rows.csv"):
            if r["path_layer"]=="all_screened_paths" and r["tau_node_mm"]=="2.5" and r["method"]=="PCC":
                arc[p,r["branch"],r["case_id"],r["persistent_internode_id"]]=r
        fixed=rows(E2/"unblinded"/fold/"fixed_denominator_rows.csv")
        for geom in ("B1","B2"):
            cols=[r for r in fixed if r["geometry"]==geom and r["method"]=="ITA-Full"
                  and r["regime"]=="fixed_cross_fold" and r["tau_node_mm"]=="2.5"]
            frozen={(r["tier"],r["date_from"],r["date_to"],r["a_from"],r["b_from"]):r
                    for r in cols if r["tier"]=="candidate"}
            named={(r["tier"],*key(r)):r for r in cols if r["tier"]!="candidate"}
            for tier,selection in scopes:
                for r in selection:
                    start,end=(r[col] for col in ("date_from","date_to"))
                    checked=[g.get((p,d),{}) for d in (start,end)]
                    case=r.get("case_id","")
                    persistent=r.get("persistent_internode_id","")
                    if tier=="candidate":
                        scoring=frozen.get((tier,start,end,r["a_from"],r["b_from"]),{})
                    else:
                        scoring=named.get(("identity" if tier=="same_source_arc" else tier,*key(r)),{})
                    source_fail=scoring.get("failure_code","")
                    absent_candidate=not all(rec.get(geom) for rec in checked)
                    if any(int(rec.get("registered") or 0)==0 for rec in checked) or source_fail=="pose_fail":
                        failure="pose"
                    elif any(rec.get("calibration_status")!="independent_nominal_check_pass" for rec in checked) or source_fail=="scale_fail":
                        failure="metric_scale"
                    elif absent_candidate or source_fail in ("endpoint_unattributed","direct_edge_unavailable","oversegmented_unmerged",
                                                            "upstream_window_missing") or (
                            tier=="candidate" and scoring.get("evaluation") in ("reference_endpoints_unlocalized","upstream_window_missing")):
                        failure="surface_candidate"
                    elif source_fail=="identity_mismatch_or_bridging" or (
                            tier=="candidate" and scoring.get("evaluation")!="candidate_matched"):
                        failure="identity_adjacency"
                    elif tier=="candidate":
                        failure="success"
                    elif tier=="same_source_arc":
                        fit=arc.get((p,geom,case,persistent),{})
                        err=as_num(fit.get("error_delta_S_mm"))
                        failure=("identity_adjacency" if not truth(fit.get("correct_direct")) else "no_length"
                                 if err is None else "over_tolerance" if abs(err)>2.5 else "success")
                    elif scoring.get("delta_error_mm") in ("",None):
                        failure="no_length"
                    elif abs(float(scoring["delta_error_mm"]))>2.5:
                        failure="over_tolerance"
                    else:
                        failure="success"
                    links=[v for d in (start,end) if (v:=boundary.get((p,d,geom)))]
                    prompts=[d for d in (start,end) if source.get(f"{p}_{d}",{}).get("old_prompt_used_by_geometry")]
                    cases.append(dict(plant=p,geometry=geom,tier=tier,case_id=case,persistent_internode_id=persistent,
                        date_from=start,date_to=end,from_edge=r.get("source_edge_nodes") or f"{r.get('a_from')}-{r.get('b_from')}",
                        first_failure=failure,archived_stage6_failure=source_fail,source_evaluation=scoring.get("evaluation"),
                        diagnostic_evidence_dates=";".join(row["date"] for row in links),
                        capped_axis_max_mm=";".join(x["axis_max_mm"] for x in links),
                        early_background_fraction=";".join(x["below_4_mm_fraction"] for x in links),
                        official_laser_extent_mm=";".join(x["official_laser_extent_mm"] for x in links if x["official_laser_extent_mm"]),
                        migrated_prompt_dates=";".join(prompts)))
    grouped=defaultdict(Counter)
    for r in cases:
        for p in (r["plant"],"ALL"):
            grouped[p,r["geometry"],r["tier"]][r["first_failure"]]+=1
    expected={"candidate":127,"identity":78,"metric_chord":52,"same_source_arc":22}
    base_order=read(PROTOCOL)["stats"]["failure_priority"]
    report=[]
    for (p,geom,tier),counts in sorted(grouped.items()):
        n=sum(counts.values())
        if p=="ALL" and n!=expected[tier]:
            raise RuntimeError(f"Waterfall denominator mismatch {tier}: {n} vs {expected[tier]}")
        remaining=n
        for rank,code in enumerate([*base_order,"success"],1):
            count=counts[code]
            report.append(dict(plant=p,geometry=geom,tier=tier,priority=rank,first_failure=code,removed_or_success_n=count,
                stage_entering_n=remaining,fixed_N=n,share_of_fixed_n=count/n if n else None,
                share_of_entering_n=count/remaining if remaining else None,remaining_n=remaining-count,
                tolerance_mm=2.5,method="ITA-Full",boundary_source=rel(boundary_file),boundary_source_sha256=sha(boundary_file)))
            remaining-=count
    table(DEST/"failure_attribution_waterfall.csv",report)
    table(DEST/"failure_attribution_per_sample.csv",cases)


def main():
    tolerance()
    scale()
    waterfall()


if __name__=="__main__":
    main()
