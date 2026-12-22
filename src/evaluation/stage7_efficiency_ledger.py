"""Consolidate explicitly observed resource counters without imputing missing measurements."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import median

from stage7_execution import BATCH, LOG, ROOT, now, out, put, read, rows, sha, swap_bytes, table

MISSING="not_logged"
RESULT=out(44)


def number(value):
    try:
        return float(value)
    except (TypeError,ValueError):
        return None


def max_measured(items):
    return max((v for v in items if v is not None),default=MISSING)


def normalized(stage, source, r, *, module=None):
    key=r.get("task",source.stem)
    rel=lambda p:str(p.relative_to(ROOT))
    elapsed=r.get("elapsed_s") or r.get("wall_train_seconds")
    status=r.get("status") or ("completed" if str(r.get("exit_code"))=="0" else
                              "failed_or_diagnostic" if r.get("exit_code") not in (None,"") else MISSING)
    group=module or (("TreeQSM" if "treeqsm" in key.lower() else "external_geometry") if stage==7 else
                  "association" if "ita" in key.lower() else
                  "sfm" if re.search(r"(_09$|sfm|colmap)",key,re.I) else
                  "calibration" if re.search(r"(_10$|scale|calibration)",key,re.I) else
                  "mvs" if re.search(r"(_12$|mvs)",key,re.I) else
                  "training" if "train" in key.lower() else "other")
    def val(name):
        return r[name] if r.get(name) not in ("",None) else MISSING
    return dict(stage=stage,module=group,batch=r.get("batch",source.parent.name),task=key,run_status=status,
        source=rel(source),source_row=r.get("source_row",MISSING),log=val("log"),
        started_at=val("started_at"),elapsed_s=elapsed if elapsed not in (None,"") else MISSING,
        peak_rss_bytes=val("peak_rss_bytes"),peak_memory_footprint_bytes=val("peak_memory_footprint_bytes"),
        peak_mps_mib=val("peak_mps_mib"),swap_before=val("swap_before"),swap_after=val("swap_after"),
        swap_peak_sample_bytes=val("swap_peak_sample_bytes"),disk_increment_bytes=val("disk_increment_bytes"),
        exit_code=val("exit_code"),human_minutes=val("human_minutes"),seed=val("seed"),steps=val("steps"),
        gpu_or_backend=val("gpu_or_backend"),data_input=val("input_scope"),environment_scope="Mac M5",
        command=val("command"))


def logfile(path):
    txt=path.read_text(errors="replace")
    elapsed=[]
    for line in txt.splitlines():
        m=re.fullmatch(r"real\s+(?:(\d+)m)?([0-9.]+)s",line)
        if m: elapsed.append(60*int(m[1] or 0)+float(m[2]))
        m=re.fullmatch(r"\s*([0-9.]+)\s+real\s+[0-9.]+\s+user\s+[0-9.]+\s+sys\s*",line)
        if m: elapsed.append(float(m[1]))
    def field(pattern):
        m=re.findall(pattern,txt,re.M)
        return m[-1] if m else None
    return dict(task=path.stem,log=str(path.relative_to(ROOT)),
        elapsed_s=elapsed[-1] if elapsed else None,started_at=field(r"^started_at=(.*)$"),
        exit_code=field(r"^exit_code=(\d+)$"),peak_rss_bytes=field(r"^\s*(\d+)\s+maximum resident set size\b"),
        peak_memory_footprint_bytes=field(r"^\s*(\d+)\s+peak memory footprint\b"))


def emitted_sources():
    logroot=ROOT/"logs"
    allrows=[]
    practical_families={1:("第一阶段","01"),2:("20261203_bfs_phase2","20261204_bfs_phase2","phase2_"),
                        3:("20261202_ita","20261204_ita","20261204_stage3"),
                        4:("20261204_stage4","20261205_stage4","20261206_stage4"),
                        5:("20261206_stage5","20261207_stage5")}
    for path in sorted(logroot.iterdir()):
        if not path.is_dir():
            continue
        stage=next((i for i,aliases in practical_families.items() if path.name.startswith(aliases)),None)
        if stage is None:
            continue
        for file in sorted(path.rglob("*.log")):
            if file.is_symlink() or file.stat().st_size>8_000_000 or file.stat().st_size==0:
                continue
            r=logfile(file)
            if stage<=3 or any(r[k] is not None for k in ("elapsed_s","exit_code","peak_rss_bytes")):
                allrows.append(normalized(stage,file,r))
    for p in sorted((ROOT/"results/26/20261206_stage4_tjr_bfs_v2_6_g4c_fix").rglob("summary.json")):
        if "prediction" not in p.parts:
            continue
        r=read(p)
        if not r.get("wall_train_seconds"):
            continue
        res=r.get("resource",{})
        allrows.append(normalized(4,p,dict(r,task="/".join((r["date"],r["group"],str(r["seed"]))),
            peak_mps_mib=res.get("mps_max_mib",res.get("peak_mps_mib")),
            gpu_or_backend="MPS",status="completed"),module="TJR"))
    resources=ROOT/"results/27/20261206_stage4_tjr_bfs_v2_6_g4c_fix/resource_runs.csv"
    budgets=[dict(r,date=r["date"],source=str(resources.relative_to(ROOT))) for r in rows(resources)]
    batches=("20261207_stage6_lopo_startup","20261207_stage6_lopo_cache_and_blind","20261207_stage6_lopo_v2",
             "20261208_stage6_lopo_v3","20261209_stage6_lopo_v3_closeout","20261209_stage6_lopo_v4_diag")
    for val in batches:
        parent=logroot/val
        clocks=sorted(parent.glob("e9_*runs*.csv"))
        for p in clocks:
            for idx,r in enumerate(rows(p),2):
                allrows.append(normalized(6,p,dict(r,batch=val,source_row=idx)))
    v41=logroot/"20261209_stage6_lopo_v4_1_diag/e9_events_v4_1.jsonl"
    if v41.exists():
        for idx,line in enumerate(v41.read_text().splitlines(),1):
            allrows.append(normalized(6,v41,dict(json.loads(line),source_row=idx)))
    local=LOG/"e9_events_stage7.jsonl"
    measured=[dict(json.loads(line),source_row=idx) for idx,line in enumerate(local.read_text().splitlines(),1)]
    baseline=LOG/"step0_scan.log"
    measured.insert(0,dict(logfile(baseline),exit_code=0,batch=BATCH,task="step0_historical_sha256_inventory",
                           peak_rss_bytes=logfile(baseline)["peak_rss_bytes"]))
    for r in measured:
        allrows.append(normalized(7,baseline if r["task"].startswith("step0") else local,r))
    table(LOG/"e9_runs_stage7.csv",measured)
    for r in rows(ROOT/"results/36/20261209_stage6_lopo_v3_closeout/unblinded/E3_blocking_and_reuse.csv"):
        if r["plant"]=="BFS":
            continue
        name=ROOT/"results/36/20261209_stage6_lopo_v3_closeout/unblinded/E3_blocking_and_reuse.csv"
        allrows.append(normalized(6,name,dict(task=r["plant"]+" E3 TJR",status="blocked",input_scope=r["status"]),module="TJR"))
    e5e=out("43B")/"e5e_status.json"
    allrows.append(normalized(7,e5e,dict(task="E5e independent potted RGB and caliper",status="not_run"),module="E5e"))
    return allrows,budgets


def main():
    runs,budget=emitted_sources()
    table(RESULT/"runs.csv",runs)
    groups=defaultdict(list)
    for r in runs:
        groups[r["stage"]].append(r)
    summary=[]
    for stage,recs in sorted(groups.items()):
        duration=[v for r in recs if (v:=number(r["elapsed_s"])) is not None]
        summary.append(dict(stage=stage,registered_logs_or_runs=len(recs),rows_with_recorded_elapsed=len(duration),
          total_observed_command_seconds=sum(duration) if duration else MISSING,
          peak_rss_bytes=max_measured(number(r["peak_rss_bytes"]) for r in recs),
          peak_memory_footprint_bytes=max_measured(number(r["peak_memory_footprint_bytes"]) for r in recs),
          max_swap_peak_sample_bytes=max_measured(number(r["swap_peak_sample_bytes"]) for r in recs),
          max_recorded_swap_endpoint_bytes=max_measured(swap_bytes(r[name]) for r in recs for name in ("swap_before","swap_after")),
          disk_n_observed=sum(number(r["disk_increment_bytes"]) is not None for r in recs),
          blocked=sum(r["run_status"]=="blocked" for r in recs),not_run=sum(r["run_status"]=="not_run" for r in recs)))
    table(RESULT/"e9_stage_summary.csv",summary)
    grouped=defaultdict(list)
    for r in runs:
        grouped[r["stage"],r["module"]].append(r)
    comparisons=[]
    for (stage,module),data in sorted(grouped.items()):
        seconds=[v for r in data if (v:=number(r["elapsed_s"])) is not None]
        comparisons.append(dict(stage=stage,module=module,n=len(data),elapsed_recorded_n=len(seconds),
            observed_median_seconds=median(seconds) if seconds else MISSING,
            observed_peak_rss_bytes=max_measured(number(r["peak_rss_bytes"]) for r in data),
            observed_peak_footprint_bytes=max_measured(number(r["peak_memory_footprint_bytes"]) for r in data)))
    comparisons.extend(dict(r,stage=4,module="TJR measured ROI vs whole-plant control") for r in budget)
    table(RESULT/"e9_module_budget_comparison.csv",comparisons)
    b0=ROOT/"results/11/20261202_bfs_followup/B0人工复核记录.json"
    pend=ROOT/"results/34/20261208_stage6_lopo_v3/B0_pending_human/status.json"
    humans=[
        dict(stage=1,item="两轮参考人工复标核验",status="occurred",work_units="155 nodes / 127 proposed edges",
             person_minutes=MISSING,source="reference/06/20261202_v2_人工复标核验/两轮人工复标核验说明_v2.md"),
        dict(stage=2,item="BFS B0 独立人工复核",status="occurred",work_units=len(read(b0)["dates"]),
             person_minutes=MISSING,source=str(b0.relative_to(ROOT))),
        dict(stage=6,item="BBH/CH B0 人工点选",status="pending",work_units=read(pend)["images"],
             person_minutes=MISSING,source=str(pend.relative_to(ROOT))),
        dict(stage=7,item="E5c/E5d 两轮激光盲标",status="pending",work_units=21,
             person_minutes=MISSING,source=str((ROOT/"reference/43"/BATCH/"scan_roster.csv").relative_to(ROOT))),
        dict(stage=7,item="E5e 独立实拍盆栽卡尺",status="not_run",work_units=0,person_minutes="not_run",
             source=str((out("43B")/"e5e_status.json").relative_to(ROOT))),
    ]
    table(RESULT/"e9_human_effort_and_pending.csv",humans)
    p=ROOT/"logs/20261209_stage6_lopo_v3_closeout/e9_stage6_grand_summary.csv"
    table(RESULT/"e9_stage6_frozen_aggregate_verified.csv",[dict(r,source_sha256=sha(p)) for r in rows(p)])
    print(f"Consolidated {len(runs):,} resource rows",flush=True)


if __name__=="__main__":
    main()
