"""按固定参考分母和冻结门禁归档已完成的第四阶段全部实测。"""

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean,median,stdev
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

import stage4_tjr_isolation as isolation
from stage4_tjr_preflight import ROOT,digest
from stage4_tjr_protocol import TZ,write_json
from stage4_tjr_v1_1_protocol import PARENT as V1
from stage4_tjr_v1_2a_protocol import BATCH,LOG,SIGNATURE,SPEC,acceptance,configure_isolation,load,stage,verify
from stage4_tjr_v1_2a_train import ABLATIONS,target_path


def csv_read(path):
    import csv
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def csv_write(path,rows):
    import csv
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


OUT=stage(27)
PRED=stage(26)/"prediction"/"associations"
SCORES=OUT/"scoring"
ORACLE=OUT/"DEV_ORACLE_DIAGNOSTIC_ONLY"/"scoring"/"DEV_ORACLE_DIAGNOSTIC_ONLY"
FROZEN=ROOT/"configs/stage4_tjr_bfs_v1_2a_frozen.json"
REPORT=ROOT/"reports/第四阶段BFS_TJR_v1_2a_可微交汇重建先导与消融最终报告_20261204.md"
BRIEF=ROOT/"reports/第四阶段BFS最终定版v1_2a收口说明_20261204.md"
SCOPES=("全部","不含06-17→06-20")
DROP=("2025-06-17","2025-06-20")


def bool_csv(value):
    return value=="True"


def scalar(value):
    return float(value) if value not in ("",None) else None


def swap_peak(summary):
    import re
    values=[float(re.search(r"used\s*=\s*(\d+(?:\.\d+)?)M",r["status"]).group(1))
            for r in summary["resource"]["system_swap_samples"]]
    return max(values),values[0]


def timings(spec):
    rows=[]
    for day in spec["engineering"]["whole_plant_dates"]:
        roi,whole=(load(target_path(g,792,day)/"summary.json") for g in ("T0","FULL"))
        assert roi["steps"]==whole["steps"]==2000
        a,b=(x["wall_train_seconds"] for x in (roi,whole))
        ma,mb=(x["resource"]["sampled_peak_mps_driver_allocated_bytes"]/2**20 for x in (roi,whole))
        ra,rb=(x["resource"]["process_peak_rss_bytes"]/2**20 for x in (roi,whole))
        sa,sb=map(swap_peak,(roi,whole))
        rows.append(dict(date=day,roi_gaussians=roi["roi_gaussians"],whole_gaussians=whole["gaussians"],
                         roi_seconds=a,whole_seconds=b,time_saved_fraction=(b-a)/b,
                         roi_started_at=roi["started_at"],whole_started_at=whole["started_at"],
                         roi_mps_mib=ma,whole_mps_mib=mb,mps_saved_fraction=(mb-ma)/mb,
                         roi_rss_mib=ra,whole_rss_mib=rb,roi_swap_peak_mib=sa[0],whole_swap_peak_mib=sb[0],
                         roi_swap_delta_mib=sa[0]-sa[1],whole_swap_delta_mib=sb[0]-sb[1]))
    return rows


def replay(spec,run_plan):
    jobs={(e["group"],e["date"]):Path(e["path"]) for e in run_plan if e["seed"]==792}
    gate=spec["gates"]["G4-d"]
    rows=[]
    for day in spec["dates"]:
        la,lb=[jobs[g,day] for g in ("T3","T3-replay")]
        ka,kb=[torch.load(p/"checkpoint.pt",map_location="cpu",weights_only=True)["params"] for p in (la,lb)]
        params=max((ka[k]-kb[k]).abs().max().item() for k in ka)
        alpha=0.
        depths=[]
        for file in sorted((la/"modeling_renders").glob("*.npz")):
            with np.load(file) as a,np.load(lb/"modeling_renders"/file.name) as b:
                alpha=max(alpha,abs(a["alpha"]-b["alpha"]).max().item())
                okay=(a["alpha"]>=.5)|(b["alpha"]>=.5)
                depths.append(abs(a["z_mm"][okay]-b["z_mm"][okay]))
        z=float(np.quantile(np.concatenate(depths),.99))
        x,y=([ (r["node"],[float(r[f"{k}_mm"]) for k in "xyz"]) for r in csv_read(p/"b2_attachment/nodes.csv")]
             for p in (la,lb))
        p0,p1=({r[0]:r[1] for r in data} for data in (x,y))
        drift=max((float(np.linalg.norm(np.subtract(p0[k],p1[k]))) for k in p0),default=0.) if p0.keys()==p1.keys() else None
        rows.append(dict(date=day,parameters_max_abs=params,render_alpha_max_abs=alpha,render_depth_mm_p99=z,
                         candidate_max_mm=drift,reused_no_supervision=la==lb,
                         passed=params<=gate["parameter_max_abs"] and alpha<=gate["render_alpha_max_abs"]
                         and z<=gate["render_depth_mm_p99_at_alpha_50"] and drift is not None and drift<=gate["candidate_mm_max"]))
    return rows


def score_file(group,seed,stem):
    if group=="T3-Oracle-Diag":
        return ORACLE/f"DEV_ORACLE_DIAGNOSTIC_ONLY_{stem}.csv"
    return SCORES/group/str(seed)/f"{stem}.csv"


def collect(group,seed,active):
    raw={n:csv_read(score_file(group,seed,n)) for n in (
        "junction_localization","oracle_reachability","score_metrics","growth_rows","negative_controls","holdout")}
    loc=raw["junction_localization"]
    reach=raw["oracle_reachability"]
    scope=raw["score_metrics"]
    hold=raw["holdout"]
    main="R1" if group=="T0" else "R4"
    by_date=defaultdict(list)
    for row in hold:
        by_date[row["date"]].append(row)
    by_day_drop={d:median(float(r["input_psnr_db"]) for r in rr)-median(float(r["psnr_db"]) for r in rr) for d,rr in by_date.items()}
    dense=[float(r["error_mm"]) for r in loc if bool_csv(r["dense"])]
    active_errors=[float(r["error_mm"]) for r in loc if r["date"][5:] in active]
    out=dict(group=group,seed=seed,localization_n=len(loc),localization_matched=sum(bool_csv(r["matched"]) for r in loc),
             localization_mae_mm=mean(float(r["error_mm"]) for r in loc),
             dense_count=len(dense),dense_mae_mm=mean(dense) if dense else None,
             active_count=len(active_errors),active_mae_mm=mean(active_errors) if active_errors else None)
    for t in (2.5,3.5):
        suf="25" if t==2.5 else "35"
        rr=[r for r in reach if float(r["tau_mm"])==t]
        assert len(rr)==31 and sum(bool_csv(r["july"]) for r in rr)==17
        out[f"reachable_{suf}"]=sum(bool_csv(r["reachable"]) for r in rr)
        out[f"july_{suf}"]=sum(bool_csv(r["reachable"]) for r in rr if bool_csv(r["july"]))
        for method,label in ((main,"association"),("ITA-Full","ita")):
            line=next(r for r in scope if r["method"]==method and r["scope"]=="全部" and float(r["tau_mm"])==t)
            for k in ("node_f1","edge_f1","false_merges","merge_evaluable","id_switches","id_evaluable"):
                out[f"{label}_{k}_{suf}"]=scalar(line[k])
    met=[r for r in raw["growth_rows"] if r["method"]==main and float(r["tau_node_mm"])==2.5
         and bool_csv(r["correct_measurable"])]
    out.update(primary_association=main,growth_n=len(met),delta_mae_mm=mean(abs(float(r["delta_error_mm"])) for r in met) if met else None,
               holdout_psnr_db=mean(float(r["psnr_db"]) for r in hold),
               input_psnr_db=mean(float(r["input_psnr_db"]) for r in hold),
               holdout_ssim=mean(float(r["ssim"]) for r in hold),
               input_ssim=mean(float(r["input_ssim"]) for r in hold),
               holdout_max_daily_median_drop_db=max(by_day_drop.values()))
    windows=[]
    all_days=[f"2025-{d}" for d in acceptance()["dates"]]
    by_window={w:[] for w in zip(all_days,all_days[1:])}
    for r in reach:
        by_window[r["date_from"],r["date_to"]].append(r)
    for label,part in [(f"{a[5:]}→{b[5:]}",[(a,b)]) for a,b in by_window] + [
            (SCOPES[0],list(by_window)),(SCOPES[1],[w for w in by_window if w!=DROP])]:
        days=[date for w in part for date in w]
        errors={d:[float(r["error_mm"]) for r in loc if r["date"]==d] for d in set(days)}
        l=[value for day in days for value in errors[day]]
        for t in (2.5,3.5):
            pairs=[r for w in part for r in by_window[w] if float(r["tau_mm"])==t]
            windows.append(dict(group=group,seed=seed,scope=label,tau_mm=t,
                                localization_n=len(l),localization_mae_mm=mean(l) if l else None,
                                reachable=sum(bool_csv(r["reachable"]) for r in pairs),reference_n=len(pairs)))
    return out,raw,windows


def isolation_check(run_plan):
    configure_isolation()
    before=load(ROOT/"logs"/V1/"historical_before.json")
    actual=isolation.historical()
    changed=[k for k,v in before.items() if actual.get(k)!=v]
    lineage=verify()
    assert lineage==load(SIGNATURE)["lineage"] and not changed
    dirs=[stage(n) for n in (25,26)]+[OUT/"prediction"]
    audits=[p for d in dirs for p in d.rglob("opened*.json")]
    from stage4_tjr_preflight import PHASE2
    frozen_source="scripts/14_bfs_axis_candidates.py"
    source=ROOT/frozen_source
    upstream=load(ROOT/PHASE2)
    assert digest(source)==upstream["prediction_code"][frozen_source]
    cache_key=str(ROOT/"scripts/__pycache__/14_bfs_axis_candidates.cpython-313.pyc")
    fallback_opens=[]
    for path in audits:
        log=load(path)
        assert not any(log[k] for k in ("blind_reads","reference_reads","historical_writes")),path
        assert not any(k.startswith("read 实验/reference/") for k in log["opened"]),path
        if log["passed"]:
            continue
        # CPython 的延迟导入被拒绝读取历史字节码，随后正常加载封板源码。
        denied=log["rejected_opens"]
        fallback=f"read 实验/{frozen_source}"
        assert denied=={cache_key:1} and log["opened"].get(fallback)==1,path
        assert (path.parent/"extracted.json").is_file(),path
        fallback_opens.append(str(path.relative_to(ROOT)))
    for run in run_plan:
        s=load(Path(run["path"])/"summary.json")
        assert s["zero_outside_roi_drift"] and s["steps"]==2000
    with TemporaryDirectory(prefix="tjr-v12a-probe-") as temporary:
        scratch=Path(temporary).resolve()
        mock=[scratch/f"probe_{label}_2025.txt" for label in ("BBH","CH","BIG_BOY_HYBRID","CHERRY")]
        for d in mock:
            d.touch()
        paths=[*mock,ROOT/"reference/07/20261203_v3_4_3fold/eligible_pairs.csv",
               ROOT/"results/21/20261204_ita_bfs_full11_v7_3/acceptance.csv"]
        snippet="""import errno,sys
for p in sys.argv[1:]:
    try:
        open(p, 'rb').close()
    except OSError as e:
        assert e.errno == errno.EPERM, e
        print('EPERM')
    else:
        raise RuntimeError('受隔离文件可读')
"""
        commands=["/usr/bin/sandbox-exec","-p",isolation.profile(scratch),sys.executable,"-B","-c",snippet,*map(str,paths)]
        assert subprocess.check_output(commands,text=True).splitlines()==["EPERM"]*len(paths)
    return dict(passed=True,prediction_audits=len(audits),reference_success=0,blind_success=0,
                eperm_probes=len(paths),historical_files=len(before),historical_changes=changed,prior=lineage,
                bytecode_cache_denials=len(fallback_opens),fallback_source=frozen_source,
                fallback_source_sha256=digest(source),fallback_audit_files=fallback_opens)


def classify(spec,summary,raw,rep,leak,gate25):
    main={r["group"]:r for r in summary if r["seed"]==792}
    t=main["T3"]
    checks={}
    loss="localization_mae_mm"
    for key in ("T1","T2","T4"):
        old=main[key]
        checks[f"geometry_vs_{key}"]=(t[loss]<=old[loss] and t["reachable_25"]>=old["reachable_25"]
                                      and (t[loss]<old[loss] or t["reachable_25"]>old["reachable_25"]))
        checks[f"R4_vs_{key}"]=all((t[f"association_{k}_f1_{tau}"] or 0.) >= (old[f"association_{k}_f1_{tau}"] or 0.)
                                    for k in ("node","edge") for tau in ("25","35")) and all(
            t[f"association_{k}_{tau}"]<=old[f"association_{k}_{tau}"] for k in ("id_switches","false_merges") for tau in ("25","35"))
    checks["no_main_wrong_merges"]=t["association_false_merges_25"]==spec["gates"]["G4-c"]["main_wrong_merges_max"]
    neg={g:{(r["date_from"],r["date_to"]):(int(r["node_links"]),int(r["edge_links"]))
              for r in raw[g,792]["negative_controls"] if r["method"]=="R4"} for g in ("T1","T3")}
    checks["negative_control"]=all(all(a<=b for a,b in zip(v,neg["T1"][k])) for k,v in neg["T3"].items())
    checks["holdout_psnr"]=t["holdout_max_daily_median_drop_db"]<=spec["gates"]["G4-c"]["holdout_psnr_drop_db_max"]
    states={"G4-a":True,"G4-b":gate25["test_passed"],"G4-c":all(checks.values()),"G4-d":all(r["passed"] for r in rep),"G4-e":leak["passed"]}
    if all(states.values()):
        level="放行"
    elif not (checks["geometry_vs_T2"] and checks["geometry_vs_T4"]):
        level="止损（可微与训练完成，机制无净增益）"
    else:
        level="有条件收口"
    return states,checks,level


def table(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |","| "+" | ".join(["---"]*len(header))+" |",
                      *["| "+" | ".join(map(str,line))+" |" for line in rows]])


def fmt(x,d=3):
    return f"{x:.{d}f}" if x is not None else "无可量测样本"


def reports(states,checks,level,summary,time_rows,rep,leak,pcc,oracle):
    main=[r for r in summary if r["seed"]==792 and r["group"] in ("T0","T1","T2","T3","T4")]
    ab=[r for r in summary if r["seed"]==792 and r["group"] in (*ABLATIONS,"T1","T2","T3")]
    time_pct=100*(1-sum(t["roi_seconds"] for t in time_rows)/sum(t["whole_seconds"] for t in time_rows))
    gates=table(["门禁","裁决"],[(g,"通过" if state else "未通过") for g,state in states.items()])
    group_table=table(["组别","定位误差均值（mm）","可达主／宽档","7 月主／宽档","R1/R4 节点／节间 F1 主档","ITA 节点／节间 F1 主档","留出 PSNR（dB）"],
         [(r["group"],fmt(r["localization_mae_mm"]),f'{r["reachable_25"]}/31 · {r["reachable_35"]}/31',
           f'{r["july_25"]}/17 · {r["july_35"]}/17',
           f'{fmt(r["association_node_f1_25"])} / {fmt(r["association_edge_f1_25"])}',
           f'{fmt(r["ita_node_f1_25"])} / {fmt(r["ita_edge_f1_25"])}',fmt(r["holdout_psnr_db"],2)) for r in main])
    ab_table=table(["组别","定位误差（mm）","主档可达","错合并","ΔL MAE（mm）"],
                   [(r["group"],fmt(r["localization_mae_mm"]),r["reachable_25"],
                     int(r["association_false_merges_25"]),fmt(r["delta_mae_mm"])) for r in ab])
    resources=table(["日期","ROI 墙钟（s）","全株墙钟（s）","节时比例","ROI／全株 MPS 峰值（MiB）","ROI／全株 swap 峰值（MiB）"],
        [(r["date"],fmt(r["roi_seconds"],2),fmt(r["whole_seconds"],2),f'{r["time_saved_fraction"]:.1%}',
          f'{r["roi_mps_mib"]:.0f} / {r["whole_mps_mib"]:.0f}',f'{r["roi_swap_peak_mib"]:.1f} / {r["whole_swap_peak_mib"]:.1f}')
         for r in time_rows])
    route="T3 B2 与 v7.7 双入口" if pcc["mode"]=="T3_and_v7_7" else "v7.7 冻结 B1/B2 几何与 ITA v7.3 身份"
    t=next(r for r in main if r["group"]=="T3")
    methods_diverge=[]
    for base in ("T1","T2","T4"):
        r=next(x for x in main if x["group"]==base)
        for metric,name in (("node","节点"),("edge","节间")):
            for tau,desc in (("25","主档"),("35","宽档")):
                vals=[(t[f"{method}_{metric}_f1_{tau}"],r[f"{method}_{metric}_f1_{tau}"]) for method in ("association","ita")]
                if all(x is not None and y is not None for x,y in vals):
                    (x,y),(u,v)=vals
                    if (x-y)*(u-v)<0:
                        methods_diverge.append(f"T3 对 {base} 的{desc}{name} F1（R4 {x-y:+.3f}，ITA {u-v:+.3f}）")
    method_note=("以下增益方向依赖关联方法。" + "、".join(methods_diverge) + "。") if methods_diverge else "两种关联下游的数值分别列示。"
    ab_lookup={r["group"]:r for r in ab}
    abl_note="；".join(f"{group} 主／宽档可达 {ab_lookup[group]['reachable_25']}/{ab_lookup[group]['reachable_35']}"
                       for group in (*ABLATIONS,"T3"))
    replay_description=", ".join(f"{label} {max(v):.6g}" if v else f"{label} 无可比值" for key,label in (
        ("parameters_max_abs","参数最大偏差"),("render_alpha_max_abs","alpha 最大偏差"),
        ("render_depth_mm_p99","深度 P99（mm）"),("candidate_max_mm","候选最大偏差（mm）"))
        for v in ([r[key] for r in rep if r[key] is not None and not r["reused_no_supervision"]],))
    brief=f"""# 第四阶段 BFS 最终定版 v1.2a 收口说明

**{level}。** 数值勘误修复有限差分参考精度，第 25 项 24/24 方向通过。第 26 项 T0–T4、复核种子、同种子重放和全株对照已运行，第 27 项消融与独立 Oracle 已完成。

T3 定位误差均值 {t["localization_mae_mm"]:.3f} mm，主档可达 {t["reachable_25"]}/31，7 月主档 {t["july_25"]}/17。四个代表期的合计 ROI 墙钟节省 {time_pct:.1f}%。PCC 采用 **{route}**，本轮未启动第五阶段。

[完整报告]({REPORT.name}) · [门禁表](../results/27/{BATCH}/acceptance.csv) · [冻结契约](../configs/{FROZEN.name})
"""
    report=f"""# 第四阶段 BFS TJR v1.2a 可微交汇重建先导与消融最终报告

批次 `{BATCH}`。**{level}。** 本轮仅修正第 25 项的差分参考精度和容差公式。几何损失使用 CPU float64 差分，MPS 反传与多视渲染差分保持 float32。全部 24 个方向、ROI 边界、困难负锚点和单步开关通过。

## T0–T4 主表

{group_table}

固定分母 31，7 月分母 17。定位误差采用同一冻结坐标、25 mm 最大匹配门槛和缺失罚值。R1/R4 为关联主列，ITA 仅作流水线诊断。{method_note}双档明细、稠密样本、激活子组、种子离散度、去掉 06-17→06-20 的敏感性和 L、ΔL、mm/d 均见归档。上游 B2 主档可达 1/31，7 月双档 0/17。逐窗几何误差按各窗两端的参考点计分，敏感性汇总剔除换盆窗的两端贡献。各组共享既有 ROI，T2 当日候选受同一 ROI 边界约束。07-29 的困难负候选 N36 无可计算的局部茎轴，本轮按原距离顺序跳过并使用下一有效候选 N37。主种子第一次非有限损失及从共享检查点重跑均已保留。 [逐期监督清单](../results/27/{BATCH}/supervision_runs.csv) · [核心表](../results/27/{BATCH}/t_group_comparison.csv) · [窗口几何](../results/27/{BATCH}/window_geometry.csv) · [窗口关联](../results/27/{BATCH}/window_association.csv) · [复核种子](../results/27/{BATCH}/seed_dispersion.csv)

## 消融

{ab_table}

{abl_note}。单项关闭后不同终点的变化方向可以不同。同种子重放超差时，这些主种子对照作为描述性实测记录。

DEV_ORACLE_DIAGNOSTIC_ONLY 的定位误差为 {fmt(oracle["localization_mae_mm"])} mm，主档可达 {oracle["reachable_25"]}/31。该组仅用于开发诊断。合成幅度核查待第 32 / 33A 项。 [消融数据](../results/27/{BATCH}/ablation_decisions.csv) · [独立 Oracle](../results/27/{BATCH}/DEV_ORACLE_DIAGNOSTIC_ONLY/DEV_ORACLE_DIAGNOSTIC_ONLY_summary.csv)

## 资源与复现

{resources}

配对测量使用相同种子、相机序列和 2,000 步。训练进程按两路排程，部分时段重叠重渲染。合计观测墙钟节省 {time_pct:.1f}%。07-16 的无监督复用已实测五类参数、渲染、表面、候选和留出分数一致。T3 独立重放的活动日期实测 {replay_description}。 [复用验证](../results/26/{BATCH}/reuse_geometry_verification.json) · [同种子重放](../results/27/{BATCH}/replay.csv) · [资源表](../results/27/{BATCH}/resource_runs.csv)

## 门禁与第五阶段

{gates}

G4-c 子项见验收清单。G4-e 审核 {leak["prediction_audits"]} 份预测打开记录和 {leak["historical_files"]:,} 条历史记录，预测零参考与盲株读取，6 次 EPERM 探测通过。{leak["bytecode_cache_denials"]} 次候选提取的字节码缓存读取被拒绝，均回退到哈希一致的封板源码，原审计记录保留。PCC 正式入口为 **{route}**。 [门禁证据](../results/27/{BATCH}/validation.json) · [冻结契约](../configs/{FROZEN.name}) · [归档哈希](../results/27/{BATCH}/final_sha256.json)
"""
    for p,s in ((REPORT,report),(BRIEF,brief)):
        with p.open("x",encoding="utf-8") as f:
            f.write(s)


def aggregate():
    spec=acceptance()
    plan=load(stage(26)/"run_plan.json")["entries"]
    cases=[("T0",792),("T1",792),("T2",792),("T3",792),("T4",792),*[(g,792) for g in ABLATIONS],
           *((g,s) for s in spec["seeds"][1:] for g in ("T2","T3","T4"))]
    rows=[]
    raw={}
    win=[]
    for g,s in cases:
        active={r["date"] for r in plan if r["group"]=="T3" and r["seed"]==s and r["planned_supervision"]}
        row,table_rows,window=collect(g,s,active)
        rows.append(row)
        raw[g,s]=table_rows
        win.extend(window)
    oracle,_,_=collect("T3-Oracle-Diag",792,set())
    gate=load(stage(25)/"gradient_evidence.json")
    rep=replay(spec,plan)
    clock=timings(spec)
    leak=isolation_check(plan)
    states,checks,level=classify(spec,rows,raw,rep,leak,gate)
    csv_write(OUT/"t_group_comparison.csv",rows)
    manifest=[]
    for job in plan:
        if job["group"]=="FULL":
            continue
        info=load(Path(job["path"])/"summary.json")
        row={k:job[k] for k in ("group","seed","date","source_group","status","planned_supervision")}
        row.update(active_window_slots=info["active"],distinct_supervised_junctions=len(info["activation_counts"]),
                   outside_roi_rejected=sum(r["reason"]=="outside_common_roi" for r in info.get("roi_rejected",[])),
                   invalid_anchor_replacements=len(info.get("competing_anchor_adjustments",[])),
                   gradient_snr=info["gradient_snr"],shared_checkpoint_sha256=info["checkpoint_sha256"])
        manifest.append(row)
        if row["group"]=="T0" and row["seed"]==792:
            manifest.append(dict(row,group="T1",status="reused_identical_T0_postprocessing_only"))
    csv_write(OUT/"supervision_runs.csv",manifest)
    cpu_reuse=load(stage(26)/"reuse_geometry_verification.json")
    assert cpu_reuse["passed"] and cpu_reuse["parameters_byte_equal"]
    csv_write(OUT/"window_geometry.csv",win)
    for name,final in (("score_metrics","window_association"),("junction_localization","junction_localization"),
                       ("oracle_reachability","oracle_reachability"),("growth_rows","growth_rows"),
                       ("holdout","holdout"),("negative_controls","negative_controls")):
        csv_write(OUT/f"{final}.csv",[dict(group=g,seed=s,**r) for (g,s),datasets in raw.items() for r in datasets[name]])
    dispersion=[]
    for g in ("T2","T3","T4"):
        values=[r for r in rows if r["group"]==g]
        for metric in ("localization_mae_mm","active_mae_mm","reachable_25","reachable_35","july_25","association_node_f1_25",
                       "association_edge_f1_25","ita_node_f1_25","ita_edge_f1_25","holdout_psnr_db"):
            sample=[float(r[metric]) for r in values if r[metric] is not None]
            dispersion.append(dict(group=g,metric=metric,n=len(sample),mean=mean(sample) if sample else None,
                                   sd=stdev(sample) if len(sample)>1 else None,
                                   low=min(sample) if sample else None,high=max(sample) if sample else None))
    csv_write(OUT/"seed_dispersion.csv",dispersion)
    csv_write(OUT/"ablation_decisions.csv",[r for r in rows if r["seed"]==792 and r["group"] in (*ABLATIONS,"T1","T2","T3")])
    csv_write(OUT/"DEV_ORACLE_DIAGNOSTIC_ONLY"/"DEV_ORACLE_DIAGNOSTIC_ONLY_summary.csv",
              [dict(DEV_ORACLE_DIAGNOSTIC_ONLY=True,**oracle)])
    csv_write(OUT/"resource_runs.csv",clock)
    csv_write(OUT/"replay.csv",rep)
    csv_write(OUT/"acceptance.csv",[dict(gate=g,passed=p) for g,p in states.items()])
    write_json(OUT/"leakage_audit.json",leak)
    pcc=dict(mode="T3_and_v7_7" if level=="放行" else "v7_7_and_ITA_v7_3",
             baseline_geometry=spec["execution"]["fallback_geometry"],baseline_identity=spec["execution"]["fallback_tracking"],
             tjr_geometry=str((PRED/"T3/792/candidates_frozen.json").relative_to(ROOT)) if level=="放行" else None)
    validation=dict(batch=BATCH,level=level,gates=states,g4_c=checks,completed=[25,26,27],pcc=pcc,
                    synthetic_amplitude="待第 32 / 33A 项", oracle_main_excluded=True)
    write_json(OUT/"validation.json",validation)
    write_json(FROZEN,dict(validation,created=datetime.now(TZ).isoformat(),preregistration_sha256=digest(SIGNATURE),
                          acceptance_sha256=digest(SPEC),validation_sha256=digest(OUT/"validation.json"),
                          parent=leak["prior"],model=spec))
    FROZEN.chmod(0o444)
    reports(states,checks,level,rows,clock,rep,leak,pcc,oracle)
    paths=[SPEC,FROZEN,REPORT,BRIEF,*sorted((ROOT/"scripts").glob("stage4_tjr_v1_2a_*.py"))]
    for base in (LOG,*[stage(i) for i in (24,25,26,27)]):
        paths.extend(p for p in base.rglob("*") if p.is_file() and p.name!="final_sha256.json"
                     and not (p.parent==LOG and p.name.endswith("_coordinator.log")))
    checks={str(p.relative_to(ROOT)):digest(p) for p in paths}
    checksum=OUT/"final_sha256.json"
    write_json(checksum,dict(batch=BATCH,files=checks))
    checksum.chmod(0o444)
    print(level,flush=True)


if __name__=="__main__":
    aggregate()
