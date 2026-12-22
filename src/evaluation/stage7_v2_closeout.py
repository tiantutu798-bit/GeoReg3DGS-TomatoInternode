"""Close out the v2 revision and generate the user-facing reports."""
from collections import defaultdict
from datetime import datetime
import math
from pathlib import Path
from statistics import mean, median

from stage7_v2_execution import (
    ADAPTER, BASE, BATCH, CONFIG, LOG, PROTOCOL, PROJECT, ROOT, V1, manifest_path, now, out, put, read, ref, rows, sha,
    verify_protocol, verify_seal,
)
from stage7_v2_statistics import (
    A, B, L, S, T, PENDING, TABLE5, TABLE6, aggregate_stress, column_table, comparisons, evidence,
    inherited_tables_and_sensitivity, ledger, table5, table6, write_md,
)

TOTAL = ROOT/"reports/第七阶段_v2_第41-46项外部验证效率与统计最终收官总报告_20261210.md"
PAGE = ROOT/"reports/第七阶段_v2_第41-46项一页收口说明_20261210.md"
PREFIX = "prediction_sealed_pending_human_blind_annotation"


def link(path, label=None):
    return f"[{label or path.name}](<{path}>)"


def nvalue(x):
    return "—" if x in ("",None,"N/A") else f"{float(x):.3f}"


def pct(x):
    return "—" if x in ("",None,"N/A") else f"{100*float(x):.1f}%"


def clocktime(value):
    hours,rest = divmod(round(value),3600)
    minutes,seconds = divmod(rest,60)
    return (f"{hours} 小时 " if hours else "") + f"{minutes} 分 {seconds:02d} 秒"


def mib(bytes_count):
    return "—" if bytes_count is None else f"{bytes_count/2**20:.1f} MiB"


def data_view():
    a = rows(A/"e5a_wur_v1_vs_v2_dual_column.csv")
    b = rows(B/"e5b_v1_vs_v2_dual_column.csv")
    cd = [r for r in rows(T/f"{TABLE5}.csv") if r["panel"]=="E5cd"]
    stress = rows(T/"e5b_v1_vs_v2_stress.csv")
    return a,b,cd,stress


def audit_paired_predictions():
    v2_seal,_ = verify_seal("e5cd")
    results=[]
    for cond in ("A","B"):
        src = out("43A")/f"condition_{cond}_predictions"
        receipts = {}
        for path in sorted((src/"paired_fits").glob("*.json")):
            doc = read(path)
            if doc["evaluator"]!="stage5_pcc_v4_centerline.evaluate_pair":
                raise RuntimeError(f"Wrong dual-period evaluator: {path}")
            if doc["common_supported"] != [a and b for a,b in zip(*doc["daily_supported"])]:
                raise RuntimeError(f"Wrong dual-period station intersection: {path}")
            value = doc["outputs"]["PCC"]
            if value["status"]=="local_only":
                lo,hi = value["u_interval"]
                if not (0.<lo<hi<1.) or not all(w for u,w in zip(doc["common_u"],doc["common_supported"]) if lo<=u<=hi):
                    raise RuntimeError(f"PCC local interval is not a contiguous joint-support span: {path}")
            receipts[path.name]=doc
        exact=0
        for row in rows(src/"longitudinal_growth_predictions.csv"):
            receipt = row["fit_receipt"]
            if not receipt:
                if row["status"]!="no_valid_adjacent_pair":
                    raise RuntimeError("Growth row has no adjacent pair provenance")
                continue
            expected = receipts[receipt]["outputs"][row["length_method"]]
            if expected["status"] != row["status"]:
                raise RuntimeError("Paired prediction status differs from native evaluator")
            if row["status"] in ("full","local_only"):
                d = expected["delta"]
                for k in ("S_mm","D_mm","Q_mm"):
                    if d[k] != float(row[f"delta_{k}"]):
                        raise RuntimeError("Paired growth table is not an exact replay of native output")
                if abs(d["Q_mm"]-d["S_mm"]+d["D_mm"]) > 1e-8:
                    raise RuntimeError("Paired ΔQ=ΔS−ΔD numerical identity did not hold")
                exact+=1
        results.append(dict(condition=cond,native_paired_model_calls=len(receipts), exact_full_or_local_rows=exact))
    put(S/"e5cd_paired_evaluator_audit.json",dict(at=now(),passed=True,seal_sha256=sha(v2_seal),conditions=results))
    return results


def gate_review():
    a = read(A/"unblind_completed.json")
    b = read(B/"unblind_completed.json")
    for arm,result in (("e5a",a),("e5b",b)):
        sealed, manifest = verify_seal(arm)
        folder = A if arm=="e5a" else B
        started = read(folder/"unblind_started.json")
        times = [datetime.fromisoformat(t) for t in (manifest["sealed_at"],started["at"],result["at"])]
        if result["seal_sha256"] != sha(sealed) or started["seal_sha256"]!=sha(sealed) or times!=sorted(times):
            raise RuntimeError(f"Single unblinding chronology invalid: {arm}")
    evidence_bad = []
    for path in LOG.glob("workers/*/sandbox_probe.json"):
        rec = read(path)
        if not rec["passed"] or set(rec["checks"].values())!={"EPERM"}:
            evidence_bad.append(str(path))
    if evidence_bad or not read(out(43)/"unit_test_receipt_v2.json")["passed"]:
        raise RuntimeError(f"Sandbox or adjudication gate failed: {evidence_bad}")
    return True


def adjudication_help():
    script = ROOT/"scripts/stage7_v2_e5cd_adjudicate_and_score.py"
    source = ref(43)
    return (
        f"两位观察者或两轮独立遮蔽观察使用既有 21 期四向图与四张空白表。"
        f"分别填写副本并放回原人工盲标目录，每份文件保留观察者和视图证据。"
        f"四份完成人工表传给双栏裁决器的 `--nodes-round-1`、`--nodes-round-2`、"
        f"`--center-round-1`、`--center-round-2`。脚本先核验两版预测封存和人工文件时间，"
        f"再用同一份裁决真值一次写出两版结果。只有完整同源节间进入全段误差，局部输出另报。 "
        f"{link(source,'人工盲标资料包')} · {link(source/'README_Pheno4D_E5c_E5d_人工双盲标操作指南.md','盲标指南')} · "
        f"{link(script,'双栏裁决器')}"
    )


def claim_audit(a,b,cd):
    wur = {r["method"]:r for r in a if r["stratum"]=="all_eligible"}
    leaves = [r for r in b if r["plant_id"]=="seven_plant_equal_weight"]
    first = max(leaves,key=lambda r: float(r["v2_F1"]))
    ita = next(r for r in leaves if r["method"]=="ITA-Leaf")
    tree= wur["PC_TreeQSM_Stem"]
    prior = out(46,V1)/"evidence_scope_and_claim_audit.md"
    lines = [
        "# 第七阶段 v2 证据与论文主张审查",
        f"继承第 1–6 阶段冻结结论与边界。 {link(prior,'v1 主张审查')}",
        "## 绿灯",
        f"- WUR 47 条静态主轴节间中，46 条发布骨架弧弦差大于 5 mm。"
        f"可用这组计数说明弯茎时两种几何读数会分离。 {link(A/'e5a_wur_curvature_summary.json')}",
        f"- Pheno4D 的 7 株 77 期给定叶实例可用于独立单期重编码后的配对评估。"
        f"主分母 755，洁净分母 729。v2 最高七株等权 F1 为 {first['method']} 的 {nvalue(first['v2_F1'])}，"
        f"ITA-Leaf 为 {nvalue(ita['v2_F1'])}。 {link(B/'e5b_v1_vs_v2_dual_column.csv')}",
        "- E9 可报告各阶段现有计时范围及两个有限条件下的断点一致性试验。 "
        f"{link(L/'efficiency_v2_receipt.json')}",
        "## 黄灯",
        f"- TreeQSM v2 对 WUR 输出 {tree['v2_n']}/47，输出子集对已发布人工长度的 MAE 为 "
        f"{nvalue(tree['v2_mae_mm'])} mm。尺量的弦弧与叶柄／果序端点口径有限，且方法覆盖子集不同。"
        f"三种点云截面方法的有效分母见主表。 {link(A/'e5a_wur_v2_method_summary.csv')}",
        f"- E5b v2 为同基准的机制修订。有限株数和受控遮挡的比较采用描述性统计，"
        f"自然重现分母仍为 0。 {link(T/'e5b_v1_vs_v2_stress.csv')}",
        f"- E5c/E5d 只具备预测覆盖证据，双栏人工终点评分挂起。"
        f"E5e 继续标记 `not_collected_external_physical`。 {link(T/f'{TABLE5}.csv')}",
        "## 红灯",
        "- 避免宣称独立 RGB 纵向物理精度已验证、连续时刻可重建、BBH 已跨株泛化、"
        "E5c/E5d 已有真值误差或 E5e 已实采。日期、叶片、节间及屏蔽种子属于同株内观测。",
        "- 保留 E3 条件封板、E7 端到端覆盖与 E8 分层边界。因方法仅在共同子集可比，避免以选择性可用结果宣称普适优势。",
    ]
    write_md(S/"evidence_scope_and_claim_audit_v2.md","\n\n".join(lines))


def reproducibility(qa):
    files = [BASE,PROTOCOL,ADAPTER,*(manifest_path(arm) for arm in ("e5a","e5b","e5cd"))]
    files += sorted(p for item in (41,42,43,"43A",44,45,46) for p in out(item).rglob("*")
                    if p.is_file() and (p.suffix in (".csv",".md") or p.name.endswith("receipt_v2.json")))
    files += sorted((ROOT/"scripts").glob("stage7_v2_*.py"))
    entries = {p.relative_to(PROJECT).as_posix():sha(p) for p in files}
    payload = dict(batch=BATCH,at=now(),protocol_sha256=sha(PROTOCOL),entries=entries,qa=qa,
                   audit_log=str(LOG),human_annotation_dir=str(ref(43)),serial_heavy_workers=1)
    put(S/"reproducibility_master_index_v2.json",payload)
    write_md(S/"reproducibility_master_index_v2.md","\n\n".join([
        "# 第七阶段 v2 可复现主索引",
        "预登记、三个预测封存及第 41–46 项数据与代码指纹均已登记。重计算按单工序执行，参考权限在工作进程内实测。",
        "\n".join(f"- {link(p)} · `{sha(p)}`" for p in files[:6]),
        "\n".join(f"- {link(out(i),f'第 {i} 项结果')}" for i in (41,42,43,"43A",44,45,46)),
        f"{link(S/'reproducibility_master_index_v2.json','完整文件与 SHA-256 索引')} · {link(LOG,'执行日志及隔离探针')}",
    ]))


def qa_and_tables():
    verify_protocol()
    gate_review()
    try:
        cd_audit=audit_paired_predictions()
        eff=ledger()
        a,b,cd=table5()
        t6=table6()
        aggregate_stress()
        paired, curves=comparisons()
        sens=inherited_tables_and_sensitivity()
        appendix=read(S/"end_to_end_traceability_audit_v2.json")
        if not appendix["passed"] or appendix["numeric_difference"]!=0 or appendix["complete_n"]<9:
            raise RuntimeError("Appendix A audit failed")
    except (ValueError,KeyError,RuntimeError,OSError) as exc:
        put(LOG/"closeout_exception.json",dict(at=now(),message=repr(exc)))
        raise
    qa=dict(at=now(),passed=True,efficiency=eff,table6=t6,paired_rows=paired,risk_curve_rows=curves,
            sensitivity=sens,trace_cases=appendix["complete_n"],e5cd_pair_audit=cd_audit)
    claim_audit(a,b,cd)
    reproducibility(qa)
    put(S/"unified_closeout_qa_v2.json",qa)
    return qa


def compact_rates(r, version):
    if r[f"{version}_F1"] in ("", None, "N/A"):
        return "—"
    return " / ".join(nvalue(r[f"{version}_{field}"]) for field in ("F1","precision","recall"))


def coverage_text(r, ver):
    return f"{r[f'{ver}_full']}/{r[f'{ver}_denominator']} full，{r[f'{ver}_local_only']} local_only"


def report(integrity):
    if not integrity["passed"]:
        raise RuntimeError("Historical metadata or content integrity gate failed")
    qa=read(S/"unified_closeout_qa_v2.json")
    a,b,cd,stress=data_view()
    bend=read(A/"e5a_wur_curvature_summary.json")
    resources=qa["efficiency"]
    base=read(BASE)
    wall=(datetime.fromisoformat(integrity["at"])-datetime.fromisoformat(base["started_at"])).total_seconds()
    paired=[r for r in cd if r["method"]=="PCC" and r["association_method"]=="ITA-Full"]
    daily=[r for r in cd if r["method"]=="PCC" and r["evaluation"]=="single_date"]
    a_main=[r for r in a if r["stratum"]=="all_eligible"]
    a_small = [dict(method=r["method"],
        v1=f"{r['v1_n']}/{r['v1_denominator']} · {nvalue(r['v1_mae_mm'])}",
        v2=f"{r['v2_n']}/{r['v2_denominator']} · {nvalue(r['v2_mae_mm'])}") for r in a_main]
    b_main=[r for r in b if r["plant_id"]=="seven_plant_equal_weight"]
    b_small=[dict(method=r["method"], v1=compact_rates(r,"v1"), v2=compact_rates(r,"v2")) for r in b_main]
    cd_small=[dict(cond=r["condition"], scope="单日期" if r["evaluation"]=="single_date" else "跨期 ITA-Full",
                   v1=coverage_text(r,"v1"), v2=coverage_text(r,"v2")) for r in [*daily,*paired]]
    stats=qa["table6"]
    prototypes=qa["sensitivity"]
    versions=[("预登记",PROTOCOL),("单侧激光适配",ADAPTER),("E5a",manifest_path("e5a")),
              ("E5b",manifest_path("e5b")),("E5c/E5d",manifest_path("e5cd"))]
    contracts="\n".join(f"- {label} `{sha(p)}` {link(p)}" for label,p in versions)
    protect=(f"保护基线含 {integrity['historical_count']:,} 个条目，逐位核对 SHA-256 与 mtime_ns、ctime_ns。"
        f"缺失、修改、白名单外新增和 v2 新增空文件各为 0。已有 {integrity['inherited_empty_count']} 个"
        "零字节历史文件被原样纳入保护。")
    rollup=(f"批次从保护基线开始至保护终检用时 {clocktime(wall)}。"
        f"串行工作进程累计 {clocktime(resources['v2_compute_seconds'])}，"
        f"峰值 RSS {mib(resources['v2_peak_rss_bytes'])}，峰值 footprint {mib(resources['v2_peak_footprint_bytes'])}，"
        f"系统 Swap 采样峰值 {mib(resources['v2_swap_peak_bytes'])}，"
        f"工作进程记账磁盘增量 {mib(resources['v2_worker_disk_increment_bytes'])}。")
    c_a=[("method","方法"),("v1","v1 覆盖 · MAE (mm)"),("v2","v2 覆盖 · MAE (mm)")]
    c_b=[("method","方法"),("v1","v1 F1 / P / R"),("v2","v2 F1 / P / R")]
    b_all=[dict(plant=r["plant_id"],method=r["method"],v1=compact_rates(r,"v1"),v2=compact_rates(r,"v2"),
                clean_v1=nvalue(r["v1_clean_F1"]),clean_v2=nvalue(r["v2_clean_F1"]),
                N=r["v2_N"],clean=r["v2_clean_N"]) for r in b]
    st=[dict(method=r["method"],variant=r["variant"],v1=compact_rates(r,"v1"),v2=compact_rates(r,"v2"),
             n=r["v2_N"]) for r in stress]
    e9=rows(L/"e9_stage_summary_v2.csv")
    text=[
        "# PGT-4D 第七阶段 v2 最终收官总报告",
        f"批次 `{BATCH}`。2026 年 12 月 10 日。E5a、E5b 完成一次封存后评分。"
        f"E5c/E5d 处于 `{PREFIX}`，E5e 处于 `not_collected_external_physical`。",
        "## 修订理由与保护",
        "依据《TomatoPGT 论文实现详细方案》第 06、09 节立项。WUR 成熟茎原截面容差尺度与 Octave 工作目录分别修订。"
        "Pheno4D 在同一组给定叶实例上统一物理闸门与无量纲匹配，并对 ITA 增加偏序、共变边和前序轨迹。"
        "单侧激光以半周向阈值和冻结双期 PCC 求值器替代单日结果相减。"
        "WUR 在 r0 ≤ 2 mm 的幼苗分支保留冻结间隙以满足参数恒等，长度项仅作用于跨尺度分支。"
        "PCC 双期接口接收一份共用配置，配对尺度取较大的逐期半径及轴长，随后由原生函数求两期共同有效站位。"
        f" {link(PROTOCOL)}",
        protect+" "+link(LOG/"protected_diff_stage7_v2.json","保护终检"),
        "## 第 41 项 E5a TomatoWUR",
        column_table(c_a,a_small),
        f"47 条评分节间含 46 条弧弦差超过 5 mm 的弯茎与 1 条低弯／直茎。发布骨架弧弦差中位数 "
        f"{bend['all_median_mm']:.3f} mm，最大 {bend['maximum_mm']:.3f} mm。"
        f"独立 RGB 资格 0/47，七方法共同成功交集为 {bend['all_methods_common_n']}/47。"
        f"TreeQSM 通过隔离修复后，47 条主预测无进程级运行失败。"
        f"人工长度的弦弧与叶柄／果序约定未完全分辨，TreeQSM 成功子集需要与其他方法的相同样本作对照。 "
        f"{link(A/'e5a_wur_v2_paired_comparisons.csv','共同成功配对')}",
        "## 第 42 项 E5b Pheno4D 给定叶实例",
        "7 株共 77 期，70 个邻期窗口，主分母 755，洁净分母 729。"
        "每株分别计算 F1、P、R 再等权平均。自然重现 0 个，模拟遮挡和隔期恢复单列。",
        column_table(c_b,b_small),
        "### 逐株及等权双栏",
        column_table([("plant","植株"),("method","方法"),("N","主分母"),("clean","洁净分母"),
                      ("v1","v1 F1 / P / R"),("v2","v2 F1 / P / R"),("clean_v1","v1 洁净 F1"),
                      ("clean_v2","v2 洁净 F1")],b_all),
        "### 受控遮挡与跳日压力",
        "3 个遮挡种子跨 0%、15%、30%。表内按同一变体汇总计数后计算 F1 / P / R，按株和间隔天数的底表另存。"
        f"恢复变体的零有效分母显示为空。 {link(T/'e5b_v1_vs_v2_stress.csv')}",
        column_table([("method","方法"),("variant","变体"),("n","v2 固定分母"),("v1","v1 F1 / P / R"),("v2","v2 F1 / P / R")],st),
        "## 第 43／43A 项 E5c/E5d 激光几何",
        column_table([("cond","条件"),("scope","统计域"),("v1","v1 strict"),("v2","v2 laser-adapted")],cd_small),
        "单日期列用于比较截面可用率。双期 v1 列是旧版匹配后的两次单日差分，v2 列来自冻结 "
        "`evaluate_pair`，逐节间记录 full 或 local_only 以及 ΔS、ΔD、ΔQ。"
        f"Condition-A 使用无标签 XYZ，Condition-B 使用茎叶语义与重编码叶号。"
        f"这些是 21 期、14 个窗口的预测覆盖，等待独立人工真值。 {link(S/'e5cd_paired_evaluator_audit.json')}",
        adjudication_help(),
        "## E5e 外部人工实拍",
        "外部物理测量尚未采集，状态为 `not_collected_external_physical`。",
        "## 第 44 项 E9 效率与重启",
        rollup,
        f"继承两个受控重启验证。MPS 参数 max_abs_diff = 0.0。WUR 连续和续跑预测均为 329 行，"
        f"SHA-256 一致为 `{resources['restart_wur_sha256']}`。"
        f"本批次记账 {resources['v2_workers']} 次工作进程调用，其中 {resources['v2_failed_attempts']} 次为留痕首试。"
        "两次失败分别发生在 Octave 初次目录适配和 E5a 评分读取前的导入检查；后续运行通过，预测封存后仅启动了一次真实评分。",
        column_table([("stage","阶段"),("registered_logs_or_runs","登记任务"),("rows_with_recorded_elapsed","实测条目"),
                      ("total_observed_command_seconds","累计命令秒数"),("peak_rss_bytes","峰值 RSS (字节)"),
                      ("peak_memory_footprint_bytes","峰值 footprint (字节)")],e9),
        "## 第 45–46 项 表格、敏感性与证据审查",
        f"表 1–4 与封存版本逐字节一致。表 5 汇总三项双栏证据与未采集状态。"
        f"表 6 的 E7 端到端补入 `path_layer`，{stats['path_layer_rows']} 行组合键唯一，"
        f"所查数值与原始表完全一致。共同成功比较共 {qa['paired_rows']:,} 行，风险—覆盖率共 "
        f"{qa['risk_curve_rows']:,} 行。 {link(T)}",
        f"容差副表纳入 E5b 四档阈值 33.75 / 45 / 56.25 / 67.5 mm，新增 "
        f"{prototypes['e5b_v2_sensitivity_rows']} 行。保留 {prototypes['scale_rows']:,} 行尺度传播和 "
        f"{prototypes['waterfall_failure_levels']} 级失败归因。附录 A 共 {qa['trace_cases']} 条案例逐跳零偏差。 "
        f"{link(S/'end_to_end_traceability_audit_v2.md')}",
        "## 第八阶段论文主张边界",
        "绿灯可写外部弯茎弧弦差、给定叶实例的描述性配对比较和已测效率。黄灯限于 WUR 各自覆盖子集、"
        "Pheno4D 同数据集机制修订和 E5c/E5d 的预测覆盖。红灯包括已验证独立 RGB 实景纵向物理精度、"
        "未评分的 E5c/E5d 真值误差、未采集的 E5e 物理误差，以及把日期、节间或重复遮挡种子当成独立植株。 "
        f"{link(S/'evidence_scope_and_claim_audit_v2.md')}",
        "## 封存契约",
        contracts,
        f"{link(LOG/'final_sha256_stage7_v2.json','最终产物指纹')} · {link(S/'reproducibility_master_index_v2.md','可复现主索引')}",
    ]
    write_md(TOTAL,"\n\n".join(text))
    ita=next(r for r in b_main if r["method"]=="ITA-Leaf")
    top=max(b_main,key=lambda r:float(r["v2_F1"]))
    tree=next(r for r in a_main if r["method"]=="PC_TreeQSM_Stem")
    summary_rows=[
        dict(item="41 / E5a",status="一次揭盲完成",finding=f"47 条静态节间；46 条弧弦差 >5 mm；"
            f"TreeQSM 0→{tree['v2_n']}/47，MAE {nvalue(tree['v2_mae_mm'])} mm；独立 RGB 0/47"),
        dict(item="42 / E5b",status="一次揭盲完成",finding=f"755 主／729 洁净；ITA-Leaf F1 {nvalue(ita['v1_F1'])} → "
            f"{nvalue(ita['v2_F1'])}；v2 首位 {top['method']} {nvalue(top['v2_F1'])}"),
        dict(item="43–43A / E5c/E5d",status="预测封存，待双人人工盲标",finding="；".join(
            f"{r['condition']} 跨期 PCC {coverage_text(r,'v2')}" for r in paired)),
        dict(item="43B / E5e",status="未采集",finding="外部实拍物理数据待采集"),
        dict(item="44 / E9",status="实测台账已合并",finding="MPS max_abs_diff = 0；WUR 329 行续跑哈希一致"),
        dict(item="45 / 表 1–6",status="已核验",finding=f"表 1–4 字节一致；表 5 双栏；表 6 {stats['path_layer_rows']} 行可辨"),
        dict(item="46 / 统计与主张",status="已核验",finding=f"6,348 行尺度传播，6 级瀑布，{qa['trace_cases']} 条追溯零偏差"),
    ]
    write_md(PAGE,"\n\n".join([
        "# PGT-4D 第七阶段 v2 一页收口说明", rollup, protect,
        column_table([("item","项目"),("status","判定"),("finding","核心数字与挂起项")],summary_rows),
        "## 封存契约", contracts,
        f"{link(TOTAL,'最终总报告')} · {link(LOG/'protected_diff_stage7_v2.json','保护终检')} · {link(S/'reproducibility_master_index_v2.md','可复现索引')}",
    ]))


if __name__=="__main__":
    qa_and_tables()
