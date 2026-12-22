"""Build the six paper tables and descriptive comparisons from frozen artifacts."""
from collections import Counter, defaultdict
from itertools import combinations
import math
from pathlib import Path
from statistics import mean, median

from stage7_execution import BATCH, CONFIG, PROTOCOL, ROOT, out, read, rows, sha, table

V3="20261208_stage6_lopo_v3"
CLOSE="20261209_stage6_lopo_v3_closeout"
E1=ROOT/"results/34"/V3
E2=ROOT/"results/35"/V3
E3=ROOT/"results/36"/CLOSE
E7=ROOT/"results/37"/V3
E8=ROOT/"results/40"/CLOSE
S1=ROOT/"reference/07/20261203_v3_4_3fold"
B0=ROOT/"results/11/20261202_bfs_followup"
E6=ROOT/"results/33A/20261207_stage5_pcc_formal_v4"
DEST=out(45)
PLANTS={"fold_1":"CH","fold_2":"BBH","fold_3":"BFS"}
REPLAY=out(46)/"v3_e2_replay"
PENDING_BOTH="prediction_sealed_pending_human_blind_annotation"

NAMES=[
 "table1_data_screening_and_coverage",
 "table2_e1_single_day_geometry",
 "table3_e2_cross_date_association",
 "table4_e3_differentiable_tjr",
 "table5_e5_external_validation",
 "table6_e7_e8_e9_pcc_ablation_efficiency",
]


def as_num(value):
    return float(value) if value not in (None,"","N/A","not_logged","NA") else None


def truth(value):
    return str(value).lower() in ("true","1")


def rel(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def data(path):
    fingerprint=sha(path)
    return [dict(row,source_file=rel(path),source_row=i,source_sha256=fingerprint)
            for i,row in enumerate(rows(path),2)]


def key(row):
    return tuple(row[k] for k in ("date_from","date_to","case_id","persistent_internode_id"))


def label(plant):
    return ("Development-Exposed" if plant=="BFS" else
            "BBH 仅 4 条已裁决身份，仅供描述" if plant=="BBH" else
            "跨株盲测" if plant=="CH" else "逐株等权描述")


def stats(errors):
    return dict(n=len(errors),mean_signed_error_mm=mean(errors) if errors else None,
                median_signed_error_mm=median(errors) if errors else None,
                mae_mm=mean(map(abs,errors)) if errors else None,
                rmse_mm=math.sqrt(mean(v*v for v in errors)) if errors else None)


def fmt(value):
    if value is None or value=="":
        return "—"
    if isinstance(value,float) and not math.isfinite(value):
        return "—"
    if isinstance(value,float):
        return f"{value:.3f}"
    s=str(value)
    if any(c in s for c in (".","e")):
        try:
            if math.isfinite(float(s)):
                return f"{float(s):.3f}"
        except ValueError:
            pass
    return s.replace("|","\\|").replace("\n"," ")


def emit(name,title,description,records,columns,by=None):
    table(DEST/(name+".csv"),records)
    text=[f"# {title}","",description,""]
    groups=defaultdict(list)
    for r in records:
        groups[r.get(by,"") if by else ""].append(r)
    for k,group in groups.items():
        labels=[nice for _,nice in columns]
        if k:
            text.extend([f"## {k}",""])
        text.extend(["| "+" | ".join(labels)+" |","| "+" | ".join(["---"]*len(labels))+" |"])
        text.extend("| "+" | ".join(fmt(r.get(k)) for k,_ in columns)+" |" for r in group)
        text.append("")
    (DEST/(name+".md")).write_text("\n".join(text),encoding="utf-8")


def screening():
    scan_src=ROOT/"results/02/20261201_182014_ae571vez/scans.csv"
    views_src=ROOT/"reference/07/20261202_v2_3fold/views_with_folds.csv"
    scans=rows(scan_src); views=rows(views_src)
    g=rows(E1/"G1_all_dates.csv")
    candidates=rows(S1/"all_temporal_edge_candidates_v3_4.csv")
    denom={r["plant"]:r for r in rows(S1/"审计/denominators_v3_4.csv")}
    outputs=[]
    for p in (*PLANTS.values(),"All three"):
        def match(r): return p=="All three" or r["plant"]==p
        rgb=[s for s in scans if match(s) and int(s["rgb_count"])]
        gr=[s for s in rgb if s["graph"]]
        scale=[s for s in gr if int(s["scale_rows"])>0]
        views_split=Counter(v["split"] for v in views if match(v))
        poses=[r for r in g if match(r) and truth(r["eligible_rgb_calendar_date"])]
        drows=[r for y,r in denom.items() if p=="All three" or p==y]
        outputs.append(dict(plant=p,rgb_dates=len(rgb),rgb_graph_dates=len(gr),rgb_graph_scale_dates=len(scale),
            raw_views=sum(views_split.values()),modeling_views=views_split["modeling"],holdout_views=views_split["holdout"],
            holdout_buffer_excluded=views_split["excluded_holdout_buffer"],
            unverified_pose_views=views_split["unassigned_pose_unverified"],
            temporal_candidates=sum(match(r) for r in candidates),
            identity=sum(int(r["identity"]) for r in drows),metrology=sum(int(r["metrology"]) for r in drows),
            excluding_verified_bend=sum(int(r["non_bending_shrink"]) for r in drows),
            same_source_arc=sum(int(r["arc"]) for r in drows),pose_dates=sum(int(r["registered"] or 0)>0 for r in poses),
            scale_dates=sum(r["calibration_status"]=="independent_nominal_check_pass" for r in poses),
            B1_dates=sum(bool(r["B1"]) for r in poses),B2_dates=sum(bool(r["B2"]) for r in poses),
            B2_independent_metric_pass=sum(truth(r["B2_metric_qualified"]) for r in poses),
            evidence=label(p),source_paths="; ".join(rel(s) for s in (scan_src,views_src,S1/"审计/denominators_v3_4.csv",E1/"G1_all_dates.csv"))))
    total=outputs[-1]
    fields=["rgb_dates","rgb_graph_dates","rgb_graph_scale_dates","raw_views","modeling_views","holdout_views",
            "holdout_buffer_excluded","unverified_pose_views","temporal_candidates","identity","metrology",
            "excluding_verified_bend","same_source_arc"]
    target=[42,40,39,2813,1923,336,528,26,127,78,52,47,22]
    if [total[key] for key in fields]!=target:
        raise RuntimeError("Pivotal Table 1 denominators did not reproduce")
    return outputs


def geometry():
    rendered=rows(E1/"appearance_depth_thin_stem.csv")
    daily=rows(E1/"G1_all_dates.csv")
    representative=read(E1/"representatives.json")["scans"]
    base=rows(B0/"B0_人工复核_五期.csv")
    pending=read(E1/"B0_pending_human/status.json")
    result=[]
    for fold,p in PLANTS.items():
        surf_src=E1/"unblinded"/fold/"reference_surface_error.csv"
        node_src=E1/"unblinded"/fold/"reference_nodes_and_daily_L.csv"
        surfaces=rows(surf_src); nodes=rows(node_src)
        for method in ("B0","B1","B2","2dgs","raw3dgs"):
            s=[r for r in surfaces if r["backend"]==method]
            n=[float(r["error_mm"]) for r in nodes if r["backend"]==method and r["kind"]=="node"]
            l=[float(r["error_mm"]) for r in nodes if r["backend"]==method and r["kind"]=="single_day_internode"]
            appearance=[r for r in rendered if r["scan"].startswith(p+"_") and r["variant"]==method]
            def middle(rows_in,col):
                values=[v for r in rows_in if (v:=as_num(r[col])) is not None]
                return median(values) if values else None
            result.append(dict(plant=p,method=method,evidence=label(p),surface_rows=len(s),
                comparable_surface_days=sum(as_num(r["pred_to_reference_median_mm"]) is not None for r in s),
                pred_to_reference_median_mm=middle(s,"pred_to_reference_median_mm"),
                reference_to_pred_median_mm=middle(s,"reference_to_pred_median_mm"),node_n=len(n),
                node_MAE_mm=mean(map(abs,n)) if n else None,day_L_n=len(l),day_L_MAE_mm=mean(map(abs,l)) if l else None,
                heldout_evaluated_dates=len(appearance),heldout_views=sum(int(r["holdout_views"] or 0) for r in appearance),
                median_PSNR_dB=middle(appearance,"foreground_psnr_db"),median_SSIM=middle(appearance,"foreground_ssim"),
                median_LPIPS=middle(appearance,"lpips_alex_v0_1"),
                planned_holdout_dates=len(representative[p]) if method in ("B2","2dgs","raw3dgs") else None,
                B0_human_review_dates=len(base) if p=="BFS" and method=="B0" else None,
                B0_days_mm=" / ".join(f"{float(r['B0_弦长_mm']):.3f}" for r in base) if p=="BFS" and method=="B0" else None,
                B0_pending_images_pooled=pending["images"] if p=="BBH" and method=="B0" else None,
                B0_manual_minutes="not_logged" if method=="B0" else None,
                B0_status=("复核已发生" if p=="BFS" else "BBH/CH 87 张共同待人工点选") if method=="B0" else None,
                independent_metric_dates=sum(truth(x["B2_metric_qualified"]) for x in daily if x["plant"]==p)
                if method in ("B1","B2") else None,
                source_paths="; ".join(map(rel,(surf_src,node_src,E1/"appearance_depth_thin_stem.csv",B0/"B0_人工复核_五期.csv")))))
    return result


def association():
    prec_src=REPLAY/"precision_recall_identity.csv"
    precisions={(r["plant"],r["geometry"],r["method"],r["tau_node_mm"]):r for r in data(prec_src)}
    assembled=[]
    for fold,p in PLANTS.items():
        folder=E2/"unblinded"/fold
        recorded=data(folder/"four_tier_metrics.csv")
        frame=[r for r in recorded if r["regime"]=="fixed_cross_fold"]
        detail=[r for r in rows(folder/"fixed_denominator_rows.csv") if r["regime"]=="fixed_cross_fold"]
        distinct=defaultdict(dict)
        for r in frame:
            distinct[r["geometry"],r["method"],r["tau_node_mm"]][r["tier"]]=r
        pairs=rows(folder/"paired_delta_L_common_correct.csv")
        for (g,m,tau),d in distinct.items():
            idrow=precisions[p,g,m,tau]
            c,h,metric,clean=(d[k] for k in ("candidate","identity","metric_chord","metric_excluding_verified_negative"))
            n,m_count,s=(int(metric[k] or 0) for k in ("denominator","correct_measurable","delta_within_tolerance"))
            measured=[r for r in detail if r["geometry"]==g and r["method"]==m and r["tau_node_mm"]==tau
                      and r["tier"]=="metric_chord" and r["delta_L_mm"]]
            counterpart="R4" if m=="ITA-Full" else "ITA-Full"
            overlap=next((r for r in pairs if r["method"]==m and r["geometry"]==g and r["regime"]=="fixed_cross_fold"
                          and r["tau_node_mm"]==tau and {r["method_a"],r["method_b"]}=={m,counterpart}),None)
            assembled.append(dict(plant=p,fold=fold,geometry=g,method=m,tolerance_mm=tau,evidence=label(p),
                candidates=int(c["denominator"]),candidate_matches=int(c["matched"]),identity_N=int(h["denominator"]),
                N=n,M=m_count,M_over_N=m_count/n if n else None,S=s,S_over_N=s/n if n else None,
                any_output_n=len(measured),any_output_coverage=len(measured)/n if n else None,
                edge_precision=idrow["edge_precision"],edge_recall=idrow["edge_recall"],
                edge_f1=h["edge_f1"],node_f1=h["node_f1"],id_switches=idrow["id_switches"],false_merges=idrow["false_merges"],
                no_verified_bend_N=clean["denominator"],MAE_mm=metric["MAE_mm"],RMSE_mm=metric["RMSE_mm"],
                signed_bias_mm=metric["bias_mm"],intersection_other_method=counterpart,intersection_n=overlap["n"] if overlap else "",
                intersection_MAE_mm=overlap["MAE_mm"] if overlap else "",intersection_RMSE_mm=overlap["RMSE_mm"] if overlap else "",
                intersection_bias_mm=overlap["bias_mm"] if overlap else "",
                source_file=metric["source_file"],source_row=metric["source_row"],source_sha256=metric["source_sha256"]))
    for (g,m,tau) in sorted({(r["geometry"],r["method"],r["tolerance_mm"]) for r in assembled}):
        group=[r for r in assembled if r["geometry"]==g and r["method"]==m and r["tolerance_mm"]==tau
               and r["plant"] in ("BBH","CH")]
        fields=("edge_precision","edge_recall","edge_f1","node_f1","M_over_N","S_over_N")
        vals={k:[v for r in group if (v:=as_num(r[k])) is not None] for k in fields}
        assembled.append(dict(plant="BBH/CH",fold="equal-weight descriptive",geometry=g,method=m,tolerance_mm=tau,
                               evidence="跨株双株等权，仅汇总有定义项",**{k:mean(v) if v else None for k,v in vals.items()},
                               **{f"plant_n_{k}":len(v) for k,v in vals.items()}))
    return assembled


def tjr():
    home=E3/"unblinded"
    native=data(home/"BFS_stage4_t_group_comparison.csv")
    aligned=data(home/"BFS_aligned_stage6_E3_metrics.csv")
    by=defaultdict(list)
    for r in aligned: by[r["group"],r["seed"]].append(r)
    records=[]
    for r in native:
        metrics=by[r["group"],r["seed"]]
        if not metrics:
            records.append(dict(r,panel="BFS v2.6 开发暴露",plant="BFS",evidence="Development-Exposed"))
        for m in metrics:
            records.append(dict(r,panel="BFS v2.6 开发暴露",plant="BFS",method=m["method"],
                tolerance_mm=m["tau_node_mm"],scope=m["scoring_tier"],fixed_N=m["N"],fixed_M=m["correct_measurable"],
                fixed_node_f1=m["node_f1"],fixed_edge_f1=m["edge_f1"],fixed_id_switches=m["id_switches"],
                fixed_universe_source=m["source_file"],state="G4-c 未通过",evidence="Development-Exposed"))
    for r in data(home/"E3_blocking_and_reuse.csv"):
        if r["plant"]!="BFS":
            path=E3/f"g4b_gate_{r['plant']}.json"
            records.append(dict(r,panel="留出株门禁",group="TJR",scope="blocked",state=r["status"],
                                gate_record=rel(path),gate_sha256=sha(path)))
    for r in data(E6/"tjr_formal_paired_effects.csv"):
        records.append(dict(r,panel="E6 合成渲染幅度",scope=r["condition"],group="TJR + PCC",
                            delta_S_change_mm=r["same_minus_initial_delta_S_mm"],state="合成机制"))
    return records


def external():
    a,b=out(41)/"unblinded",out(42)/"unblinded"
    x=data(a/"e5a_wur_method_summary.csv")
    evidence=read(a/"e5a_wur_curvature_summary.json")
    result=[dict(r,panel="TomatoWUR 静态骨架及点云",experiment="E5a",value_name="静态 MAE (mm)",
                 value=r["mae_mm"],plant_n=evidence["eligible_plants"],status="scored" if r["n"]!="0" else
                 "TreeQSM 工程故障，零可评分" if r["method"]=="PC_TreeQSM_Stem" else "整段支持不足") for r in x]
    result.extend([
      dict(panel="TomatoWUR 弯曲及 RGB",experiment="E5a",method="Published_Skeleton_Path minus Attachment_Chord_D",
           stratum="all_eligible",denominator=evidence["n"],n=evidence["above_5mm"],value_name="弧弦差中位数 (mm)",
           value=evidence["all_median_mm"],maximum_mm=evidence["maximum_mm"],status="弧弦差超过 5 mm"),
      dict(panel="TomatoWUR 弯曲及 RGB",experiment="E5a",method="端到端 RGB",stratum="独立公制定尺",
           n=0,denominator=47,status="unverified_no_withheld_metric_control")])
    for r in data(b/"e5b_pheno4d_leaf_main_summary.csv"):
        result.append(dict(r,panel="Pheno4D 给定叶实例",experiment="E5b",stratum=r["plant_id"],denominator=r["N"],
                           n=r["tp"],value_name="F1",value=r["F1"],status="given_per_date_leaf_instances_randomly_reindexed"))
    for item,name in (("E5c","激光主轴节位与节间"),("E5d","激光中心线变化")):
        for condition in read(PROTOCOL)["E5cd"]["conditions"]:
            result.append(dict(panel="Pheno4D 激光双盲参考",experiment=item,method=name,stratum=condition,
                               denominator=14,plant_n=7,status=PENDING_BOTH))
    result.append(dict(panel="盆栽纵向卡尺",experiment="E5e",method="独立 RGB 与物理卡尺",
                       denominator=0,n=0,status=read(out("43B")/"e5e_status.json")["status"]))
    return result


def pcc_and_efficiency():
    combined=[]
    for fold,p in PLANTS.items():
        home=E7/"unblinded"/fold
        for r in data(home/"path_stratified_denominators.csv"):
            combined.append(dict(r,panel="E7 端到端",key=label(p),group=r["method"],n=r["delta_S_n"],
                effect=r["delta_S_MAE_mm"],status=r["scoring_status"]))
        diagnostics=home/"REFERENCE_ENDPOINT_GEOMETRY_DIAGNOSTIC_ONLY/diagnostic_errors.csv"
        if diagnostics.exists():
            groups=defaultdict(list)
            for r in rows(diagnostics):
                if r["status"]=="full" and r.get("error_delta_S_mm"):
                    groups[r["branch"],r["method"]].append(float(r["error_delta_S_mm"]))
            for (geom,method),values in sorted(groups.items()):
                combined.append(dict(panel="E7 参考端点诊断",plant=p,group=method,branch=geom,
                                     effect=mean(map(abs,values)),n=len(values),source=rel(diagnostics)))
            neg=diagnostics.with_name("bfs_negative_chord_paired_summary.csv")
            if neg.exists():
                combined.extend(dict(r,panel="E7 弯曲诊断",plant=p,group="同样本弦长与弧长") for r in data(neg))
    for r in data(E8/"unblinded/module_combinations.csv"):
        combined.append(dict(r,panel="E8 正式 48 行组合",group=r["id"],key=r["evaluation_regime"],
                             n=r["delta_n"] or r["arc_n"],effect=r["delta_MAE_mm"] or r["arc_MAE_mm"],
                             status=r["blocking_reason"] or r["scorer_status"]))
    src=E8/"unblinded/REFERENCE_ENDPOINT_GEOMETRY_DIAGNOSTIC_ONLY/module_combinations_reference_endpoint_diagnostic.csv"
    for r in data(src):
        combined.append(dict(r,panel="E8 参考端点四格诊断",group=r["method"],status=r["blocking_reason"] or "DIAGNOSTIC_ONLY",
                             effect=r.get("MAE_mm"),n=r.get("n")))
    formal=read(E6/"formal_e6_acceptance.json")
    for r in data(E6/"tjr_formal_paired_effects.csv"):
        combined.append(dict(r,panel="E6 PCC 机制",group=r["condition"],key=r["seed"],
                             effect=r["same_minus_initial_delta_S_mm"],status=formal.get("status","formal sealed")))
    for r in data(out(44)/"e9_stage_summary.csv"):
        combined.append(dict(r,panel="E9 资源台账",group="阶段 "+r["stage"],effect=r["total_observed_command_seconds"],
                           n=r["rows_with_recorded_elapsed"],status="实测累计命令耗时 (s)"))
    return combined


def pairwise_errors():
    comparisons=[]
    for fold,p in PLANTS.items():
        pocket=defaultdict(dict)
        for r in rows(E2/"unblinded"/fold/"fixed_denominator_rows.csv"):
            if r["regime"]=="fixed_cross_fold" and r["tier"]=="metric_chord":
                g=pocket[r["geometry"],r["tau_node_mm"]]
                m=g.setdefault(r["method"],{})
                if truth(r["correct_measurable"]) and r["delta_error_mm"]:
                    m[key(r)]=float(r["delta_error_mm"])
        for (branch,tau),data_set in pocket.items():
            comparisons.extend(compare(data_set,"PGT E2",p,branch,tau))
        pocket=defaultdict(dict)
        for r in rows(E7/"unblinded"/fold/"end_to_end_reference_rows.csv"):
            if r["path_layer"]=="all_screened_paths":
                target=pocket[r["branch"],r["tau_node_mm"]]
                method=target.setdefault(r["method"],{})
                if r.get("error_delta_S_mm"):
                    method[r["case_id"],r["persistent_internode_id"]]=float(r["error_delta_S_mm"])
                elif r.get("error_delta_D_mm") and r["method"]=="endpoints_chord":
                    method[r["case_id"],r["persistent_internode_id"]]=(float(r["error_delta_D_mm"]) +
                        float(r["reference_delta_D_mm"])-float(r["reference_delta_S_mm"]))
        for (branch,tau),data_set in pocket.items():
            comparisons.extend(compare(data_set,"PGT E7 shared ΔS_ref",p,branch,tau))
    for r in rows(out(41)/"unblinded/e5a_wur_paired_comparisons.csv"):
        comparisons.append(dict(r,experiment="E5a",plant="13 eligible WUR plants",method_a=r["method"],method_b=r["comparator"]))
    hits=defaultdict(dict)
    summary=rows(out(42)/"unblinded/e5b_pheno4d_leaf_main_summary.csv")
    for r in rows(out(42)/"unblinded/e5b_pheno4d_per_pair_rows.csv"):
        pairs=hits[r["plant_id"]].setdefault(r["method"],set())
        if truth(r["correct"]):
            pairs.add((r["date_from"],r["date_to"],r["source_published_leaf_id"]))
    metric={(r["plant_id"],r["method"]):r for r in summary}
    for plant, methods in hits.items():
        for a,b in combinations(methods,2):
            comparisons.append(dict(experiment="E5b identity",plant=plant,method_a=a,method_b=b,
                common_n=len(methods[a]&methods[b]),
                paired_plant_F1_delta=float(metric[plant,a]["F1"])-float(metric[plant,b]["F1"]),
                interpretation="descriptive_only" if methods[a]&methods[b] else "insufficient_common_n"))
    table(DEST/"paired_common_correct_comparisons.csv",comparisons)


def compare(methods,experiment,plant,branch,tau):
    ret=[]
    for a,b in combinations(methods,2):
        common=sorted(methods[a].keys() & methods[b].keys())
        v=[(methods[a][key],methods[b][key]) for key in common]
        delta=[abs(x)-abs(y) for x,y in v]
        ret.append(dict(experiment=experiment,plant=plant,branch=branch,tolerance_mm=tau,
            method_a=a,method_b=b,common_n=len(v),mean_delta_abs_error_mm=mean(delta) if delta else None,
            median_delta_abs_error_mm=median(delta) if delta else None,
            bias_A_mm=mean(x for x,y in v) if v else None,bias_B_mm=mean(y for x,y in v) if v else None,
            mean_signed_delta_mm=mean(x-y for x,y in v) if v else None,
            interpretation="descriptive_only" if v else "insufficient_common_n"))
    return ret


def risk_curves():
    risk=[]
    levels=[0.,.1,.2,.35,.5,.65,.8,.9]
    pheno=defaultdict(list)
    for r in rows(out(42)/"unblinded/e5b_pheno4d_per_pair_rows.csv"):
        pheno[r["plant_id"],r["method"]].append(r)
    for (p,method),data_set in pheno.items():
        n=sum(truth(r["fixed_common"]) for r in data_set)
        for t in levels:
            kept=[r for r in data_set if r["confidence"] and float(r["confidence"])>=t]
            true=sum(truth(r["correct"]) for r in kept)
            risk.append(dict(experiment="E5b",plant=p,method=method,confidence_floor=t,fixed_N=n,
                retained_n=len(kept),correct_n=true,coverage=true/n if n else None,
                accepted_risk=1.-true/len(kept) if kept else None,confidence_source="sealed normalized assignment cost"))
    wur=defaultdict(list)
    for r in rows(out(41)/"unblinded/e5a_wur_per_method_long.csv"):
        wur[r["method"]].append(r)
    for method,data_set in wur.items():
        for t in levels:
            kept=[r for r in data_set if r["status"]=="full" and r["support_fraction"] and float(r["support_fraction"])>=t]
            risk.append(dict(experiment="E5a",plant="WUR",method=method,confidence_floor=t,fixed_N=len(data_set),
                retained_n=len(kept),coverage=len(kept)/len(data_set),
                mean_abs_error_mm=mean(abs(float(r["signed_error_mm"])) for r in kept) if kept else None,
                confidence_source="sealed fractional support; skeleton rows have deterministic support"))
    for fold,p in PLANTS.items():
        scope=read(E2/fold/"associations.json")
        groups=defaultdict(list)
        detail=rows(E2/"unblinded"/fold/"fixed_denominator_rows.csv")
        for r in detail:
            if r["regime"]=="fixed_cross_fold" and r["tau_node_mm"]=="2.5" and r["tier"]=="identity":
                groups[r["geometry"],r["method"]].append(r)
        for (backend,method),values in groups.items():
            edgepath=Path(scope[backend]["methods"][method]["edges"])
            choices={(r["date_from"][-5:],r["date_to"][-5:],r["source_edge"],r["target_edge"]):as_num(r["margin"])
                     for r in rows(edgepath) if r["target_edge"]}
            scored=[(r,choices.get((r["date_from"][-5:],r["date_to"][-5:],r["expected_source"],r["predicted_target"]))) for r in values]
            for t in levels:
                kept=[r for r,score in scored if score is not None and score>=t]
                correct=sum(truth(x["correct_measurable"]) for x in kept)
                risk.append(dict(experiment="E2",plant=p,geometry=backend,method=method,confidence_floor=t,
                    fixed_N=len(values),retained_n=len(kept),correct_n=correct,coverage=len(kept)/len(values) if values else None,
                    accepted_risk=1.-correct/len(kept) if kept else None,confidence_source="frozen edge match margin"))
    table(DEST/"risk_coverage_curves.csv",risk)


def detectability():
    result=[]
    for fold,p in PLANTS.items():
        u=float(read(CONFIG/f"stage6_{fold.replace('_','')}_frozen_v3.json")["tau"]["u95_mm"])
        e2=rows(E2/"unblinded"/fold/"fixed_denominator_rows.csv")
        e7=rows(E7/"unblinded"/fold/"end_to_end_reference_rows.csv")
        for scope,source,ref_key,err_key,filter_fn in (
            ("E2 ΔL",e2,"reference_delta_L_mm","delta_error_mm",lambda r:r["tier"]=="metric_chord"
                                                           and r["tau_node_mm"]=="2.5" and r["regime"]=="fixed_cross_fold"),
            ("E7 ΔS",e7,"reference_delta_S_mm","error_delta_S_mm",lambda r:r["path_layer"]=="all_screened_paths"
                                                                and r["tau_node_mm"]=="2.5")):
            cols=defaultdict(list)
            for r in source:
                if filter_fn(r) and r.get(ref_key):
                    cols[r["method"],r.get("geometry",r.get("branch"))].append(r)
            for (method,branch),group in cols.items():
                for boundary,value in (("fold_u95",u),("1_mm",1.),("2.5_mm",2.5)):
                    for title,take in (("at_or_below",lambda z:abs(z)<=value),("above",lambda z:abs(z)>value)):
                        eligible=[x for x in group if take(float(x[ref_key]))]
                        pairs=[(float(x[err_key]),float(x[ref_key])) for x in eligible if x.get(err_key)
                               and (scope.startswith("E7") or truth(x["correct_measurable"]))]
                        allowance=[err for err,_ in pairs]
                        signs=sum((ref+err>0)==(ref>0) for err,ref in pairs if ref!=0 and ref+err!=0)
                        usable=sum(ref!=0 and ref+err!=0 for err,ref in pairs)
                        result.append(dict(experiment=scope,plant=p,geometry=branch,method=method,cut=boundary,
                            threshold_mm=value,stratum=title,eligible_n=len(eligible),sign_evaluable=usable,
                            direction_agreement=signs/usable if usable else None,**stats(allowance)))
    table(DEST/"detectable_change_stratification.csv",result)


def main():
    t1=screening()
    emit(NAMES[0],"表 1 数据、纳排与覆盖","日期为 42 期有 RGB 的扫描。参考链依次为候选、身份、公制、排除已核弯曲负增长，另列同源弧长。",t1,
         [(k,n) for k,n in zip(("plant","rgb_dates","rgb_graph_dates","rgb_graph_scale_dates","raw_views","modeling_views",
            "holdout_views","holdout_buffer_excluded","unverified_pose_views","temporal_candidates","identity",
            "metrology","excluding_verified_bend","same_source_arc","pose_dates","scale_dates","B1_dates","B2_dates"),
           ("植株","RGB","RGB+图","RGB+图+标距","原图","建模","留出","缓冲","待定位","候选","身份","公制",
            "排除核实弯曲","同源弧长","位姿","定尺","B1","B2"))])
    cols2=("plant","method","comparable_surface_days","pred_to_reference_median_mm","reference_to_pred_median_mm",
           "node_n","node_MAE_mm","day_L_n","day_L_MAE_mm","median_PSNR_dB","median_SSIM","median_LPIPS","B0_status")
    emit(NAMES[1],"表 2 E1 单日几何","表面值为逐日双向中位误差的中位数。留出外观仅在已有影像指标的候选日汇总。",geometry(),
         list(zip(cols2,("植株","方法","表面日数","预测→参考 (mm)","参考→预测 (mm)","节点 n",
                         "节点 MAE (mm)","L n","L MAE (mm)","PSNR","SSIM","LPIPS","B0 人工"))))
    t3=association()
    cols3=("geometry","method","tolerance_mm","N","M","M_over_N","S","S_over_N","any_output_coverage",
           "edge_precision","edge_recall","edge_f1","node_f1","id_switches","false_merges","intersection_n",
           "MAE_mm","RMSE_mm","signed_bias_mm")
    emit(NAMES[2],"表 3 E2 跨日关联","BFS 为 Development-Exposed。BBH 仅 4 条已裁决身份。双株等权描述仅使用相应指标有定义的植株。",t3,
         list(zip(cols3,("底座","方法","容差","N","M","M/N","S","S/N","出数率","P","R","边 F1","节点 F1",
                        "切换","错并","共同 n","MAE","RMSE","偏差"))),"plant")
    bbh=data(E2/"unblinded/fold_2/BBH_axis_order_subtables.csv")
    emit("table3b_bbh_axis_order_breakdown","表 3b BBH 轴阶分表","只有 4 条经裁决身份，按轴阶保留原有分母。",bbh,
         [(k,k) for k in ("geometry","method","regime","tau_node_mm","axis_order","candidate_n","identity_n","correct_measurable")])
    emit(NAMES[3],"表 4 E3 TJR 对照","BFS 开发暴露，三种子证据沿用 v2.6 封板。CH 和 BBH 保留门禁实证。E6 合成幅度反映受控机制。",tjr(),
         [(k,k) for k in ("plant","group","seed","method","scope","tolerance_mm","fixed_N","fixed_M","fixed_edge_f1",
                          "localization_mae_mm","delta_S_change_mm","state")],"panel")
    emit(NAMES[4],"表 5 E5 外部验证","按输入模态报告。Pheno4D 叶关联只涵盖给定、逐日独立重编码的实例。人工参考建立后才评分 E5c/E5d。",external(),
         [(k,k) for k in ("experiment","method","stratum","denominator","n","value_name","value","status")],"panel")
    emit(NAMES[5],"表 6 E7、E8 与 E9","E7/E8 端到端和参考端点诊断各有计量范围。E9 为归档实测命令累计资源。",pcc_and_efficiency(),
         [(k,k) for k in ("plant","branch","group","tau_mm","tau_node_mm","key","n","effect","status")],"panel")
    pairwise_errors()
    risk_curves()
    detectability()


if __name__=="__main__":
    main()
