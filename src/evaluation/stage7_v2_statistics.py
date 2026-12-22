"""Build items 44–46 from locked outputs, preserving original summaries and evidence."""
from collections import defaultdict
from itertools import combinations
import json
import math
from statistics import mean
import re

from stage7_unified_stats_and_tables import fmt
from stage7_v2_execution import LOG, BATCH, V1, ROOT, now, out, put, read, rows, sha, swap_bytes, table

A = out(41) / "unblinded"
B = out(42) / "unblinded"
L = out(44)
T = out(45)
S = out(46)
PENDING = "prediction_sealed_pending_human_blind_annotation"
TABLE5 = "table5_e5_external_validation"
TABLE6 = "table6_e7_e8_e9_pcc_ablation_efficiency"


def numeric(value):
    if value in ("", None, "not_logged", "N/A", "NA"):
        return None
    return float(value)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def evidence(path):
    return dict(source_file=relative(path), source_sha256=sha(path))


def column_table(columns, records, *, formatting=fmt):
    heading = "| " + " | ".join(name for _,name in columns) + " |"
    ruler = "| " + " | ".join("---" for _ in columns) + " |"
    vals = ["| " + " | ".join(formatting(row.get(key)) for key,_ in columns) + " |" for row in records]
    return "\n".join([heading, ruler, *vals])


def write_md(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data.rstrip() + "\n")


def ledger():
    original = out(44, V1)
    source = LOG / "runs.jsonl"
    journal = [json.loads(line) for line in source.read_text().splitlines()]
    original_runs = rows(original / "runs.csv")
    added = [dict(event, module=event["task"].split("_")[0],
                  run_status="completed" if event["exit_code"] == 0 else "failed_or_diagnostic",
                  source=relative(source), source_row=idx, measurement_scope="macOS time -l; swap sampled every 2 s")
             for idx,event in enumerate(journal,1)]
    table(L / "runs_v2.csv", [*original_runs, *added])
    source_summary = rows(original / "e9_stage_summary.csv")
    old_stage7 = next(r for r in source_summary if r["stage"] == "7")
    def maximum(label):
        return max((x for r in journal if (x := numeric(r.get(label))) is not None), default=None)
    def merge(label):
        values = [v for v in (maximum(label), numeric(old_stage7[label])) if v is not None]
        return max(values) if values else "not_logged"
    total_seconds = sum(r["elapsed_s"] for r in journal)
    source_summary[-1] = dict(old_stage7,
        registered_logs_or_runs=int(old_stage7["registered_logs_or_runs"]) + len(journal),
        rows_with_recorded_elapsed=int(old_stage7["rows_with_recorded_elapsed"]) + len(journal),
        total_observed_command_seconds=float(old_stage7["total_observed_command_seconds"])+total_seconds,
        peak_rss_bytes=merge("peak_rss_bytes"), peak_memory_footprint_bytes=merge("peak_memory_footprint_bytes"),
        max_swap_peak_sample_bytes=max(numeric(old_stage7["max_swap_peak_sample_bytes"]) or 0,
                                       maximum("swap_peak_sample_bytes") or 0),
        max_recorded_swap_endpoint_bytes=max(int(old_stage7["max_recorded_swap_endpoint_bytes"]), *(
            swap_bytes(r[field]) or 0 for r in journal for field in ("swap_before","swap_after"))),
        disk_n_observed=int(old_stage7["disk_n_observed"])+len(journal),
        v2_observed_worker_seconds=total_seconds, v2_worker_n=len(journal),
        v2_nonzero_exit_n=sum(r["exit_code"] != 0 for r in journal),
        v2_peak_rss_bytes=maximum("peak_rss_bytes"), v2_peak_footprint_bytes=maximum("peak_memory_footprint_bytes"),
        v2_swap_peak_bytes=maximum("swap_peak_sample_bytes"),
        v2_recorded_worker_disk_increment_bytes=sum(r["disk_increment_bytes"] for r in journal))
    table(L / "e9_stage_summary_v2.csv", source_summary)
    ckpt = original / "checkpoint_resume_test"
    mps, wur = (read(ckpt / n) for n in ("mpsplat_resume_verification.json","pipeline_resume_verification.json"))
    if not (mps["passed"] and mps["max_abs_diff"] == 0. and wur["exact_sha256_match"] and wur["row_count"] == 329):
        raise RuntimeError("Inherited checkpoint verifications do not reproduce their recorded gate")
    receipt = dict(batch=BATCH, v2_workers=len(journal), v2_failed_attempts=sum(r["exit_code"] != 0 for r in journal),
        v2_compute_seconds=total_seconds, v2_peak_rss_bytes=maximum("peak_rss_bytes"),
        v2_peak_footprint_bytes=maximum("peak_memory_footprint_bytes"), v2_swap_peak_bytes=maximum("swap_peak_sample_bytes"),
        v2_worker_disk_increment_bytes=sum(r["disk_increment_bytes"] for r in journal),
        restart_mps_max_abs_diff=mps["max_abs_diff"], restart_wur_rows=wur["row_count"],
        restart_wur_sha256=wur["continuous_csv_sha256"], restart_path=str(ckpt),
        inherited_runs=len(original_runs), stage_count=len(source_summary),
        source_from_v1=relative(original / "runs.csv"))
    put(L / "efficiency_v2_receipt.json", receipt)
    return receipt


def e5cd_coverage():
    result = []
    for cond in ("A", "B"):
        for kind in ("single_date", "longitudinal"):
            combined = {}
            for tag,batch in (("v1", V1), ("v2", BATCH)):
                directory = f"condition_{cond}_predictions"
                if kind == "single_date":
                    file = out(43, batch) / directory / "edge_predictions.csv"
                    entries = rows(file)
                    group = lambda r: ("",r["method"])
                else:
                    home = 43 if tag == "v1" else "43A"
                    file = out(home, batch) / directory / "longitudinal_growth_predictions.csv"
                    entries = rows(file)
                    group = lambda r: (r["association_method"],r["length_method"])
                source = evidence(file)
                for r in entries:
                    assoc, geometry = group(r)
                    key = assoc, geometry
                    data = combined.setdefault(key, dict(panel="E5cd", condition=cond, evaluation=kind,
                        association_method=assoc, method=geometry, status=PENDING))
                    for col, value in [("denominator",1),("full",int(r["status"]=="full")),
                                       ("local_only",int(r["status"]=="local_only")),
                                       ("adjacent",int(r.get("adjacent_pair","") == "1" or
                                                       (tag=="v1" and bool(r.get("target_edge")))))]:
                        col = f"{tag}_{col}"
                        data[col] = data.get(col,0) + value
                    data.update({f"{tag}_{k}":v for k,v in source.items()})
            result.extend(combined.values())
    return result


def table5():
    p_a = A / "e5a_wur_v1_vs_v2_dual_column.csv"
    p_b = B / "e5b_v1_vs_v2_dual_column.csv"
    p_bend = A / "e5a_wur_curvature_summary.json"
    bend = read(p_bend)
    a = [dict(r, panel="E5a",status="scored",**evidence(p_a)) for r in rows(p_a)]
    b = [dict(r, panel="E5b", status="scored",**evidence(p_b)) for r in rows(p_b)]
    cd = e5cd_coverage()
    notes = [
        dict(panel="E5a RGB", method="RGB", v1_n=0, v2_n=0, v1_denominator=47, v2_denominator=47,
             status="unverified_no_withheld_metric_control", **evidence(p_bend)),
        dict(panel="E5a 弯曲", method="Published_Skeleton_Path",
             v1_n=bend["above_5mm"], v2_n=bend["above_5mm"], v1_denominator=bend["n"], v2_denominator=bend["n"],
             value_mm=bend["all_median_mm"], status="path_minus_chord_geometry_only",**evidence(p_bend)),
        dict(panel="E5e", method="external_physical", status="not_collected_external_physical"),
    ]
    table(T / f"{TABLE5}.csv", [*a, *b, *cd, *notes])
    a_cols = [("stratum","分层"),("method","方法"),("v1_n","v1 有效数"),("v1_denominator","v1 分母"),
              ("v1_mae_mm","v1 MAE (mm)"),("v1_rmse_mm","v1 RMSE"),("v1_signed_bias_mm","v1 偏差"),
              ("v2_n","v2 有效数"),("v2_denominator","v2 分母"),("v2_mae_mm","v2 MAE (mm)"),
              ("v2_rmse_mm","v2 RMSE"),("v2_signed_bias_mm","v2 偏差")]
    b_keys = ("N","F1","precision","recall","clean_N","clean_F1","clean_precision","clean_recall")
    b_cols = [("plant_id","植株"),("method","方法")] + [
        (f"{version}_{k}",f"{version} {k}") for version in ("v1","v2") for k in b_keys]
    cd_cols = [("condition","条件"),("evaluation","层级"),("association_method","关联方法"),("method","长度方法")]
    cd_cols += [(f"{version}_{k}", f"{version} {k}") for version in ("v1", "v2")
                for k in ("denominator","full","local_only")]
    write_md(T / f"{TABLE5}.md", "\n\n".join([
        "# 表 5 外部验证", "## E5a v1 幼苗绝对阈值与 v2 相对半径适配", column_table(a_cols,a),
        "## E5b v1 8 mm 与 v2 45 mm 无量纲关联", column_table(b_cols,b),
        "## E5c/E5d v1 strict 与 v2 单侧激光及双期共支持域",
        f"所有行均为 `{PENDING}`。单日期分母为候选节间，双期分母为源日候选节间。",
        column_table(cd_cols,cd),
        f"RGB 独立公制资格 0/47。骨架弧弦差大于 5 mm 的节间 46/47，中位弧弦差 {bend['all_median_mm']:.3f} mm。",
        "E5e 为 `not_collected_external_physical`。",
    ]))
    return a, b, cd


def table6():
    previous = out(45, V1) / f"{TABLE6}.csv"
    old = rows(previous)
    e7 = [r for r in old if r["panel"] == "E7 端到端"]
    def identity(r):
        return tuple(r[x] for x in ("plant","fold","branch","tau_node_mm","path_layer","method"))
    if len({identity(r) for r in e7}) != len(e7) or any(not r["path_layer"] for r in e7):
        raise RuntimeError("E7 path-layer keys are not unique")
    for r in e7:
        source = ROOT / r["source_file"]
        if sha(source) != r["source_sha256"]:
            raise RuntimeError(f"E7 table 6 source fingerprint changed: {source}")
        r0 = rows(source)[int(r["source_row"])-2]
        if identity(r0) != identity(r) or any(r[field] != r0[field] for field in (
            "delta_D_n","delta_D_MAE_mm","delta_S_n","delta_S_MAE_mm","delta_Q_n","delta_Q_MAE_mm")):
            raise RuntimeError(f"E7 table 6 source replay mismatch: {identity(r)}")
    e9 = L / "e9_stage_summary_v2.csv"
    output = [r for r in old if r["panel"] != "E9 资源台账"]
    output.extend(dict(r,panel="E9 资源台账",group="阶段 "+r["stage"],
                       effect=r["total_observed_command_seconds"],n=r["rows_with_recorded_elapsed"],
                       status="实测累计命令耗时 (s)", source_row=i, **evidence(e9))
                  for i,r in enumerate(rows(e9),2))
    table(T / f"{TABLE6}.csv", output)
    groups = defaultdict(list)
    for row in output:
        groups[row["panel"]].append(row)
    base_cols = [(key,key) for key in ("plant","branch","group","tau_mm","tau_node_mm","key","n","effect","status")]
    text = ["# 表 6 E7、E8 与 E9",
            "E7 的光路和评分层由 path_layer 标识。E9 累计实测命令耗时覆盖 v1 与 v2。"]
    for section, entries in groups.items():
        cols = base_cols
        if section == "E7 端到端":
            cols = [(key,key) for key in ("plant","fold","branch","path_layer","group","tau_node_mm",
                                                   "delta_D_n","delta_S_n","delta_Q_n","effect","status")]
        if section == "E7 端到端" and len({identity(r) for r in entries}) != len(entries):
            raise RuntimeError("Duplicate rendered E7 table6 row")
        text.extend([f"## {section}", column_table(cols,entries)])
    write_md(T / f"{TABLE6}.md", "\n\n".join(text))
    return dict(rows=len(output), path_layer_rows=len(e7), e7_rows_source_exact=len(e7))


def aggregate_stress():
    groups = defaultdict(lambda: defaultdict(list))
    for version,path in (("v1",out(42,V1)/"unblinded/e5b_pheno4d_occlusion_and_skip_recovery.csv"),
                         ("v2",B/"e5b_v2_occlusion_and_skip_recovery.csv")):
        for r in rows(path):
            groups[(r["method"],r["variant"])][version].append(r)
    output = []
    for (method, variant), parts in sorted(groups.items()):
        row = dict(method=method,variant=variant,scope="pooled descriptive stress; windows and seeds are not biological replicates")
        for version in ("v1","v2"):
            entries = parts[version]
            tp,n,pred = (sum(int(x[c]) for x in entries) for c in ("tp","N","predicted"))
            row.update({f"{version}_{k}":v for k,v in dict(tp=tp,N=n,predicted=pred,
                F1=2*tp/(n+pred) if n and n+pred else None, recall=tp/n if n else None,
                precision=tp/pred if pred else None).items()})
        output.append(row)
    table(T / "e5b_v1_vs_v2_stress.csv", output)
    return output


def comparisons():
    source = out(45,V1)
    old = [dict(r,revision="v1_or_frozen") for r in rows(source/"paired_common_correct_comparisons.csv")]
    for r in rows(A/"e5a_wur_v2_paired_comparisons.csv"):
        old.append(dict(r,experiment="E5a WUR",revision="v2"))
    for r in rows(B/"e5b_v2_paired_comparisons.csv"):
        old.append(dict(r,experiment="E5b Pheno4D",revision="v2"))
    # Retain the directly comparable success overlap as a separate paired identity measure.
    leaves = defaultdict(dict)
    for r in rows(B/"e5b_v2_per_pair_rows.csv"):
        if r["fixed_common"] == "1":
            leaves[(r["plant_id"],r["method"])][(r["date_from"],r["date_to"],r["source_perm_id"])] = int(r["correct"])
    for plant in sorted({k[0] for k in leaves}):
        names = [m for p,m in leaves if p==plant]
        for a,b in combinations(names,2):
            x,y = leaves[(plant,a)],leaves[(plant,b)]
            if x.keys()!=y.keys():
                raise RuntimeError("Methods use unequal fixed E5b cases")
            old.append(dict(experiment="E5b Pheno4D",revision="v2",plant=plant,method_a=a,method_b=b,
                common_n=sum(x[k] and y[k] for k in x), only_a_correct_n=sum(x[k] and not y[k] for k in x),
                only_b_correct_n=sum(y[k] and not x[k] for k in x), both_failed_n=sum(not x[k] and not y[k] for k in x),
                interpretation="matched identity correctness on fixed eligible leaf pairs"))
    table(T/"paired_common_correct_comparisons.csv",old)
    rates = [dict(r,revision="v1_or_frozen") for r in rows(source/"risk_coverage_curves.csv")]
    for arm,file in (("E5a",A/"e5a_wur_per_method_long.csv"),("E5b",B/"e5b_v2_per_pair_rows.csv")):
        data = defaultdict(list)
        for r in rows(file):
            data["WUR" if arm=="E5a" else r["plant_id"],r["method"]].append(r)
        for (plant,method), entries in sorted(data.items()):
            n = len(entries) if arm=="E5a" else sum(int(r["fixed_common"]) for r in entries)
            accepted = [r for r in entries if r["confidence"] and (
                r["status"]=="full" if arm=="E5a" else bool(r["target_perm_id"]))]
            values = sorted({0., *(float(r["confidence"]) for r in accepted)})
            for threshold in values:
                keep = [r for r in accepted if float(r["confidence"])>=threshold]
                right = sum(int(r["correct"]) for r in keep) if arm=="E5b" else None
                abs_err = [abs(float(r["signed_error_mm"])) for r in keep] if arm=="E5a" else []
                rates.append(dict(experiment=arm,revision="v2",plant=plant,method=method,
                    confidence_floor=threshold,fixed_N=n,retained_n=len(keep),correct_n=right,
                    coverage=len(keep)/n if n else None,correct_recall=right/n if right is not None and n else None,
                    accepted_risk=1.-right/len(keep) if arm=="E5b" and keep else None,
                    mean_abs_error_mm=mean(abs_err) if abs_err else None,
                    confidence_source="sealed fractional support" if arm=="E5a" else "1 - sealed normalized link cost",
                    coverage_definition="retained links / fixed eligible cases; can exceed one for R0 duplicate proposals"))
    table(T/"risk_coverage_curves.csv",rates)
    return len(old),len(rates)


def inherited_tables_and_sensitivity():
    for path in sorted(out(45,V1).iterdir()):
        if re.match(r"(table[1-4]|detectable_change)",path.name):
            target = T/path.name
            with target.open("xb") as stream:
                stream.write(path.read_bytes())
            if sha(target)!=sha(path):
                raise RuntimeError(f"Inherited paper table fingerprint changed: {target}")
    frozen = out(46,V1)
    inherited = ["scale_perturbation_sensitivity.csv","failure_attribution_waterfall.csv",
                 "failure_attribution_per_sample.csv","calibration_input_42_dates.csv"]
    for name in inherited:
        source = frozen/name
        target = S/name
        with target.open("xb") as stream:
            stream.write(source.read_bytes())
        if sha(source)!=sha(target):
            raise RuntimeError(f"Inherited sensitivity fingerprint changed: {name}")
    scale = len(rows(S/"scale_perturbation_sensitivity.csv"))
    waterfall = rows(S/"failure_attribution_waterfall.csv")
    fail = {r["first_failure"] for r in waterfall if int(r["priority"]) < 7}
    if scale!=6348 or fail != {"pose","metric_scale","surface_candidate","identity_adjacency","no_length","over_tolerance"}:
        raise RuntimeError("Frozen scale sensitivity or failure waterfall differs")
    file = B/"e5b_v2_gate_sensitivity.csv"
    gated = [dict(r,experiment="E5b Pheno4D v2",gate_unit="mm",tolerance=45.*float(r["gate_variant"][5:-1]),
                  evaluation="sensitivity_only",stratum="fixed_visible_common",**evidence(file)) for r in rows(file)]
    if len(gated)!=7*8*4 or {r["tolerance"] for r in gated}!={33.75,45.,56.25,67.5}:
        raise RuntimeError("E5b gate sensitivity is incomplete")
    previous = rows(frozen/"tolerance_sensitivity.csv")
    table(S/"tolerance_sensitivity.csv",[*previous,*gated])
    return dict(scale_rows=scale,waterfall_rows=len(waterfall),waterfall_failure_levels=len(fail),
                sensitivity_rows=len(previous)+len(gated), e5b_v2_sensitivity_rows=len(gated))
