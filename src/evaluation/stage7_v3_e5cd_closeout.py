"""Prediction-only audits, three-version structural reporting, and workspace custody."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from stage7_execution import fingerprint, metadata, now, put, read, rows, sha, table
from stage7_v3_e5cd_execution import (
    ADAPTER, BASE, BATCH, BOOK, LOG, PROJECT, PROTOCOL, ROOT, SEAL, V1, V2,
    assert_preunblind, is_output, out, paths, verify_upstream, verify_v3,
)

CENTERS=("Chord D","TreeQSM-Stem","PCC")
ARMS=("v1_strict","v2_laser_adapted","v3_root_fix")
BATCHES=(V1,V2,BATCH)
REPORT=ROOT/"reports/第七阶段_v3_E5cd预测器根因修复与三栏封存报告_20261212.md"


def audit_predictions():
    plan=read(PROTOCOL)
    scans={tuple(r) for r in plan["scans"]}
    windows={(r["plant_id"],r["date_from"],r["date_to"]) for r in plan["E5cd"]["windows"]}
    health=[]
    assays={}
    label=("S_mm","D_mm","Q_mm")
    for condition in ("A","B"):
        name=f"condition_{condition}_predictions"
        short,long=out(43)/name,out("43A")/name
        d=rows(short/"structure_health.csv")
        if {(r["plant_id"],r["date"]) for r in d}!=scans or len(d)!=len(scans):
            raise RuntimeError("Invalid roster of structural health rows")
        daily=rows(short/"edge_predictions.csv")
        growth=rows(long/"longitudinal_growth_predictions.csv")
        pairs=rows(long/"prediction_coverage_summary.csv")
        if {(r["plant_id"],r["date_from"],r["date_to"]) for r in pairs}!=windows:
            raise RuntimeError("Missing registered windows")
        methods=set(plan["E5cd"]["association_methods"])
        length_methods=plan["E5cd"]["centerline_methods"]
        key_pairs={(r["plant_id"],r["date_from"],r["date_to"],r["association_method"],r["length_method"]) for r in pairs}
        if key_pairs!={(*w,m,g) for w in windows for m in methods for g in length_methods} or len(pairs)!=len(key_pairs):
            raise RuntimeError("Window coverage ledger incomplete")
        call_files={p.name:read(p) for p in (long/"paired_fits").glob("*.json")}
        called=set()
        count=Counter()
        for r in growth:
            if r["length_method"]!="PCC":
                continue
            count[r["status"]]+=1
            if not r["fit_receipt"]:
                if r["adjacent_pair"]!="0" or r["status"]!="no_valid_adjacent_pair":
                    raise RuntimeError("PCC row lacks native call or rejection provenance")
                continue
            p=call_files[r["fit_receipt"]]
            called.add(r["fit_receipt"])
            value=p["outputs"]["PCC"]
            if (p["evaluator"]!="stage5_pcc_v4_centerline.evaluate_pair" or p["source_edge"]!=r["source_edge"]
                    or p["target_edge"]!=r["target_edge"] or value["status"]!=r["status"]):
                raise RuntimeError("PCC receipt does not agree with prediction row")
            if p["common_supported"]!=[a and b for a,b in zip(*p["daily_supported"])]:
                raise RuntimeError("Common PCC support mask disagrees with daily masks")
            if r["status"] in ("full","local_only"):
                for key in label:
                    if float(r["delta_"+key])!=value["delta"][key]:
                        raise RuntimeError("PCC row differs from evaluator output")
        if set(call_files)!=called:
            raise RuntimeError("Unaccounted native paired fit")
        assays[condition]=dict(native_calls=len(call_files),PCC_row_status=dict(count),
                              scans=len(scans),windows=len(windows),association_methods=sorted(methods))
        for row in d:
            plant,date=row["plant_id"],row["date"]
            for method in CENTERS:
                key=method.lower().replace(" ","_").replace("-","_")
                row[f"single_{key}_full"]=sum(r["status"]=="full" and r["method"]==method
                    and r["plant_id"]==plant and r["date"]==date for r in daily)
                for associate in sorted(methods):
                    selected=[r for r in pairs if r["plant_id"]==plant and r["date_from"]==date and
                              r["association_method"]==associate and r["length_method"]==method]
                    for status in ("full","local_only"):
                        row[f"outgoing_{associate}_{key}_{status}"]=sum(int(r[status]) for r in selected)
            health.append(row)
    table(out(43)/"prediction_structure_health_v3.csv",health)
    put(out("43A")/"e5cd_v3_paired_evaluator_audit.json",dict(passed=True,at=now(),conditions=assays))


def three_versions():
    structure=[]; coverage=[]
    scans=rows(out(43)/"prediction_structure_health_v3.csv")
    axes_path=LOG/"archived_axis_replay.csv"
    historical=rows(axes_path) if axes_path.is_file() else []
    for version,batch in zip(ARMS,BATCHES):
        for condition in ("A","B"):
            name=f"condition_{condition}_predictions"
            short,long=out(43,batch)/name,out("43A",batch)/name
            if not (long/"longitudinal_growth_predictions.csv").is_file():
                long=short
            nodes=rows(short/"node_predictions.csv")
            z=[float(r["z_mm"]) for r in nodes]
            vals=np.quantile(z,[0,.25,.5,.75,1]).tolist() if z else [None]*5
            report_rows=[r for r in (scans if version==ARMS[-1] else historical) if r["condition"]==condition]
            good=[r for r in report_rows if r["axis_z_min"] not in (None,"")]
            coverage_values=[float(r["axis_height_coverage"]) for r in good]
            structure.append(dict(version=version,condition=condition,scheduled_scans=21,nodes=len(nodes),
                days_with_nodes=len({(n["plant_id"],n["date"]) for n in nodes}),min_mm=vals[0],p25_mm=vals[1],
                median_mm=vals[2],p75_mm=vals[3],max_mm=vals[4],axis_traced_days=len(good) if report_rows else None,
                axis_bottom_min_mm=min((float(r["axis_z_min"]) for r in good),default=None),
                axis_top_max_mm=max((float(r["axis_z_max"]) for r in good),default=None),
                median_axis_height_coverage=float(np.median(coverage_values)) if coverage_values else None,
                axis_evidence="v3_structure_receipt" if version==ARMS[-1] else
                    ("archived_frontend_replay" if report_rows else "not_serialized_in_sealed_node_files")))
            daily=rows(short/"edge_predictions.csv")
            paired=rows(long/"longitudinal_growth_predictions.csv")
            for method in CENTERS:
                one=[r for r in daily if r["method"]==method]
                coverage.append(dict(version=version,condition=condition,scope="single_date",association="",
                    method=method,candidates=len(one),full=sum(r["status"]=="full" for r in one),local_only=0))
                for link in read(PROTOCOL)["E5cd"]["association_methods"]:
                    g=[r for r in paired if r["length_method"]==method and r["association_method"]==link]
                    coverage.append(dict(version=version,condition=condition,scope="paired",association=link,
                        method=method,candidates=len(g),full=sum(r["status"]=="full" for r in g),
                        local_only=sum(r["status"]=="local_only" for r in g)))
    table(LOG/"three_version_node_structure.csv",structure,sealed=True)
    table(LOG/"three_version_prediction_coverage.csv",coverage,sealed=True)
    return structure,coverage


def info(v):
    if isinstance(v,float):
        return f"{v:.2f}"
    return "—" if v is None else str(v)


def markdown_table(records, selection):
    names=list(selection)
    return "\n".join(["| "+" | ".join(names)+" |","| "+" | ".join("---" for _ in names)+" |",
                     *("| "+" | ".join(info(r[k]) for k in selection.values())+" |" for r in records)])


def finalize():
    assert_preunblind()
    verify_upstream()
    verify_v3()
    structure,coverage=three_versions()
    baseline=read(BASE)
    original=baseline["historical"]
    current=dict(paths())
    missing=sorted(original.keys()-current.keys())
    modified={}
    cached={}
    for key in sorted(original.keys()&current.keys()):
        actual=fingerprint(current[key],cached)
        if original[key]!=actual:
            modified[key]={f:[original[key].get(f),v] for f,v in actual.items() if original[key].get(f)!=v}
    added=current.keys()-original.keys()
    unauthorized=sorted(k for k in added if not is_output(k))
    empty=sorted(k for k in added if is_output(k) and current[k].is_file() and not current[k].stat().st_size)
    result=dict(at=now(),missing=missing,modified=modified,unauthorized_added=unauthorized,empty_files=empty,
                historical_count=len(original),inherited_empty_count=baseline["inherited_empty_count"],
                baseline_sha256=sha(BASE),passed=not (missing or modified or unauthorized or empty))
    put(LOG/"protected_diff_stage7_v3.json",result)
    if not result["passed"]:
        raise RuntimeError("Failed v3 historical protection and output integrity check")
    events=[json.loads(x) for x in (LOG/"runs.jsonl").read_text().splitlines()]
    production=[r for r in events if r["task"] in ("predict_A","predict_B") and not r["exit_code"]]
    checks=read(out(43)/"unit_test_receipt_v3.json")["checks"]
    live=read(out(43)/"unit_test_receipt_v3_formal_entry.json")
    entry="scripts/stage7_v3_e5cd_adjudicate_and_score.py"
    if not live["passed"] or live["program_sha256"][entry]!=sha(ROOT/entry):
        raise RuntimeError("Formal scorer changed after the supplemental synthetic tests")
    tests=", ".join(live["checks"])
    elapsed=(datetime.fromisoformat(result["at"])-datetime.fromisoformat(baseline["started_at"])).total_seconds()
    summary=[
        "# PGT-4D 第七阶段 v3 E5c/E5d 预测器修复与封存",
        "A、B 的正式盲测预测均已只读封存，等待独立人工四表。三栏裁决器通过合成夹具验证。",
        f"从保护基线至终检 {elapsed:.1f} 秒。受保护历史 {len(original):,} 个条目，缺失、变化、白名单外新增和 v3 新增空文件均为 0。七份指定契约及历史清单在启动时通过核验。",
        "## 隔离和资源",
        "A、B 逐组串行。预测分支均验证了原始 ZIP、参考目录、历史预测、AI 试标的禁止访问。A 逐项探测 B 语义目录与样本缓存。",
        markdown_table(production,{"任务":"task","秒数":"elapsed_s","RSS 字节":"peak_rss_bytes",
                                    "Footprint 字节":"peak_footprint_bytes","Swap 采样峰值字节":"swap_peak_bytes"}),
        "## 三版结构和覆盖",
        markdown_table(structure,{"版本":"version","条件":"condition","候选数":"nodes","有候选期数":"days_with_nodes",
            "Z min":"min_mm","Z p25":"p25_mm","Z 中位":"median_mm","Z p75":"p75_mm","Z max":"max_mm",
            "轴最低 Z":"axis_bottom_min_mm","轴最高 Z":"axis_top_max_mm","轴覆盖中位比例":"median_axis_height_coverage"}),
        "纵向覆盖表含 8 种关联方法。以下列出单日和 ITA-Full 的 Chord D、TreeQSM-Stem 与 PCC。",
        markdown_table([r for r in coverage if r["association"] in ("","ITA-Full")],{"版本":"version","条件":"condition",
            "范围":"scope","关联":"association","中心线":"method","候选":"candidates","全段":"full","局部":"local_only"}),
        "轴高度覆盖比例用稳健植株高度作分母。旧版轴由原前端只读重放，v3 轴来自结构回执。候选覆盖和高度分布用于结构诊断，人工四表回填后才计算正式误差。",
        "## 裁决与封存",
        f"预测前合成测试通过 {len(checks)} 项。封存后复验正式入口通过 {len(live['checks'])} 项，追加了"
        f"坐标超阈拒绝和标记写入前的 14 窗口资格核对。完整测试项目为 {tests}。",
        "初次试跑发现导入和夹具字段接线错误，修正后才启动预测。A/B 实际各执行一次。"
        "预测后的封存汇总遇到启动解释器缺少 NumPy，切换到既有科学计算环境，仅恢复汇总与封存。",
        f"v3 预测契约 SHA-256 `{sha(SEAL)}`。",
        "人工参考要用着生处主茎轴心坐标。每轮每表逐期保存观测或明确缺测，21 期和 14 个窗口的资格由裁决器列出。局部输出单列覆盖和预测值。",
        "在项目根目录提交完整四表后执行一次。以下四个文件名为提交时的约定。",
        """```zsh
"${SAM2_PYTHON:-python3}" -B 实验/scripts/stage7_v3_e5cd_adjudicate_and_score.py --nodes-round-1 '实验/reference/43/20261210_stage7_external_eval_stats_v1/human_annotations_completed/round_1_nodes_edges_completed.csv' --nodes-round-2 '实验/reference/43/20261210_stage7_external_eval_stats_v1/human_annotations_completed/round_2_nodes_edges_completed.csv' --center-round-1 '实验/reference/43/20261210_stage7_external_eval_stats_v1/human_annotations_completed/round_1_centerline_waypoints_completed.csv' --center-round-2 '实验/reference/43/20261210_stage7_external_eval_stats_v1/human_annotations_completed/round_2_centerline_waypoints_completed.csv'
```""",
    ]
    REPORT.write_text("\n\n".join(summary)+"\n",encoding="utf-8")
    final=dict(paths())
    late=[key for key in final.keys()-current.keys() if not is_output(key)]
    missing_after=sorted(current.keys()-final.keys())
    changed_after=[key for key,row in original.items() if key in final and
                   any(row[k]!=v for k,v in metadata(final[key]).items())]
    if late or missing_after or changed_after:
        put(LOG/"hard_stop_post_audit_changes.json",dict(at=now(),added=late,missing=missing_after,modified=changed_after))
        raise RuntimeError("Workspace drift after protection audit")
    manifest={key:sha(file) for key,file in sorted(final.items()) if key not in original and is_output(key)}
    put(LOG/"final_sha256_stage7_v3.json",dict(at=now(),batch=BATCH,file_count=len(manifest),files=manifest,
                                               protected_diff_sha256=sha(LOG/"protected_diff_stage7_v3.json")))
    print(f"Formal scoring not triggered; locked prediction {sha(SEAL)}; {len(original)} protected entries",flush=True)
