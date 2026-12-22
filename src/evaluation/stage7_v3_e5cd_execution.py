"""Custody, preflight, and serial isolated execution for the E5cd v3 revision."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

from stage7_execution import AUTHORITY, CONFIG, PHENO, PROJECT, ROOT, fingerprint, now, put, read, rows, sha, swap_bytes, table, used_swap
from stage7_v2_execution import ADAPTER as V2_ADAPTER, FROZEN, PROTOCOL as V2_PROTOCOL, SAM, V1, locked, paths, profile
from stage7_execution import verify_seal as verify_v1
from stage7_v2_execution import verify_seal as verify_v2

BATCH = "20261212_stage7_e5cd_v3_root_fix"
V2 = "20261210_stage7_external_eval_stats_v2"
LOG = ROOT / "logs" / BATCH
BASE = LOG / "protected_baseline_stage7_v3.json"
PROTOCOL = CONFIG / "stage7_v3_e5cd_protocol.json"
ADAPTER = CONFIG / "stage7_v3_e5cd_laser_adapter.json"
SEAL = CONFIG / "stage7_v3_e5cd_predictions_sealed.json"
BOOK = ROOT / "reference" / "43" / V1
PILOT = ROOT / "results/43/20261211_e5cd_ai_annotation_pilot"
SOURCE = ROOT / "results/43" / V1
PROMPT = ROOT / "reports/第七阶段_v3_E5cd执行提示词修订版_20261212.md"
PINNED = {
    **AUTHORITY,
    "configs/stage7_v2_protocol.json": "3742ee21f1123f2eb6af350310215f3444e8da1702e965b29c40836cea146b73",
    "configs/stage7_v2_e5cd_laser_adapter.json": "64751419cfbc0d861291a37a0c0e3c9d7dea8be1c9eb2ea44e4aadfb032e7a4c",
    "configs/stage7_e5cd_predictions_sealed_v1.json": "5382532982bd27b5991918cac84e531ca05127224eadc13fa7d8485db190285b",
    "configs/stage7_v2_e5cd_predictions_sealed.json": "94ae0b5320074ee24692c20170408fff20378c5071eaff3929402a6b4f8e341d",
    f"logs/{V2}/final_sha256_stage7_v2.json": "1e4b60a1ed40e68d85f1a2a8c1e432755315247f270508c3d1f8849c11ffc7f9",
    f"logs/{V2}/protected_diff_stage7_v2.json": "5e3378e92a63376048402fb3288c821a36a7e63b3d2089da9986a92a35ad7e67",
    "results/43/20261211_e5cd_ai_annotation_pilot/pilot_sha256.json": "d8b261cdbb75bde61e120f53e54e76e16742babf18c26b979a2bcda0ec3b8e03",
}


def out(item, batch=BATCH):
    return ROOT / "results" / str(item) / batch


def is_output(key):
    return (key.startswith(f"实验/logs/{BATCH}/")
            or any(key.startswith(f"实验/results/{i}/{BATCH}/") for i in (43, "43A"))
            or re.fullmatch(r"实验/(scripts/stage7_v3_e5cd[^/]*\.py|configs/stage7_v3_e5cd[^/]*|reports/第七阶段_v3_E5cd[^/]*20261212\.md)", key)
            is not None)


def verify_upstream():
    result = {key: dict(expected=value, actual=sha(ROOT / key)) for key, value in PINNED.items()}
    bad = [key for key, row in result.items() if row["actual"] != row["expected"]]
    if bad:
        raise RuntimeError(f"Upstream contract mismatch: {bad}")
    return result


def assert_preunblind():
    roots = [out(item, version) / name for version in (V1, V2, BATCH)
             for item in (43, "43A") for name in ("human_unblinded", "formal_human")]
    guarded = [p for root in roots for p in root.glob("unblind_*.json")]
    if guarded:
        raise RuntimeError(f"Formal human reveal markers already exist: {guarded}")


def project_archive():
    records, cache = {}, {}
    for key, path in sorted(paths()):
        if not is_output(key):
            records[key] = fingerprint(path, cache)
    return records


def baseline():
    started = now()
    assert_preunblind()
    evidence = verify_upstream()
    historical = project_archive()
    inherited = read(ROOT / "logs" / V2 / "protected_baseline_stage7_v2.json")["historical"]
    prior = {"historical_v2_baseline": dict(n=len(inherited), bad=[k for k,v in inherited.items() if historical.get(k)!=v])}
    maps = [
        ("v1", PROJECT, ROOT/"logs"/V1/"final_sha256_stage7.json", "files", False),
        ("v1_continuation", PROJECT, ROOT/"logs"/V1/"continuation/final_sha256_stage7_continuation.json", "sha256_files", False),
        ("v2", PROJECT, ROOT/"logs"/V2/"final_sha256_stage7_v2.json", "files", False),
        ("ai_pilot", PILOT, PILOT/"pilot_sha256.json", "files", False),
        ("v1_predictions", ROOT, CONFIG/"stage7_e5cd_predictions_sealed_v1.json", "files", True),
        ("v2_predictions", ROOT, CONFIG/"stage7_v2_e5cd_predictions_sealed.json", "files", True),
    ]
    for key, base, manifest, field, must_lock in maps:
        desired = read(manifest)[field]
        bad = []
        for name, digest in desired.items():
            rel = (base/name).relative_to(PROJECT).as_posix()
            row = historical.get(rel,{})
            if row.get("sha256")!=digest or (must_lock and row.get("mode")!=0o444):
                bad.append(rel)
        prior[key] = dict(n=len(desired), bad=bad)
    if any(row["bad"] for row in prior.values()):
        put(LOG/"hard_stop_historical_custody.json",dict(at=now(),checks=prior))
        raise RuntimeError("Historical files disagree with one or more previous custody ledgers")
    put(BASE,dict(batch=BATCH,started_at=started,completed_at=now(),upstream=evidence,prior=prior,
                  inherited_empty_count=sum(r["kind"]=="file" and not r["size"] for r in historical.values()),
                  excluded=["**/.DS_Store","**/.~*","**/~$*"],historical=historical))
    print(f"Protected {len(historical)} paths. {sha(BASE)}",flush=True)




def register():
    assert_preunblind()
    verify_upstream()
    if not locked(BASE):
        raise RuntimeError("Baseline must be locked first")
    prior = read(V2_PROTOCOL)
    frozen = read(V2_ADAPTER)
    geometry = dict(floor_band=25.,floor_bin=1.,floor_fit_band=4.,floor_fit_voxel=1.,
                    floor_min_inliers=80,floor_min_xy_span=10.,floor_residual=1.,floor_fit_iterations=4,
                    floor_tilt_deg=10.,floor_clearance=5.,voxel=.60,base_height=15.,base_cell=2.,
                    base_trials=30,base_radius=3.8,base_min_levels=3,step=2.,core_radius=6.,slice_half=1.35,
                    min_slice_points=9,min_slice_fraction=.56,section_shift=2.4,center_penalty=2.,
                    radius_bounds=[.70,4.8],section_loss=.55,section_residual=1.2,min_trace_sectors=2,
                    max_bridge=14.,min_up=.25,turn_cos=.70,tangent_inertia=.50,smooth_sigma=.55,
                    upper_extent_quantile=.999,trace_steps_limit=300,branch_inner_floor=3.5,
                    branch_shell_offset=1.5,branch_outer_a_floor=16.,branch_outer_a_offset=14.,branch_outer_b=18.,
                    link_radius=2.5,branch_min_voxels=12,branch_radial_span=4.,root_band=3.,root_fit_radial_band=6.,
                    min_root_points=6,min_root_radial_fit=1.25,root_direction_consistency=.65,max_root_spread=10.,
                    max_root_extrapolation=12.,root_connection_probes=4,root_connection_radius=1.8,
                    root_connection_points=1,confidence_voxel_scale=70.,merge_arc=4.,surface_floor=5.,
                    surface_radius_multiplier=2.2,registration_voxel=3.)
    historical=read(BASE)["historical"]
    scans=sorted({(w["plant_id"],w[f"date_{key}"]) for w in prior["E5cd"]["windows"] for key in ("from","to")})
    input_paths = [SOURCE / folder / f"{plant}_{date}{ext}" for plant,date in scans
                   for folder,ext in (("condition_a_input",".npy"),("condition_b_input","_ids.npy"))]
    clean = {p.relative_to(ROOT).as_posix():historical[p.relative_to(PROJECT).as_posix()]["sha256"] for p in input_paths}
    put(ADAPTER,dict(batch=BATCH,registered_at=now(),geometry=geometry,frozen_centerline_adapter=frozen,
        node_schema=dict(position="arc-axis projection of proximal branch intersection",
            uncertainty="local nonconfirmation recorded as rejection",leaf_soft_link_enabled=False,
            bbox="detached lateral component AABB",confidence="component support times radial direction consistency",
            attach_height="normalized axis arclength",ordering="arc adjacency, frozen world-Z association ordering with diagnostics"),
        treeqsm_natural_model_rejection="completed Octave command with all five model hypotheses rejecting geometry"))
    put(PROTOCOL,dict(batch=BATCH,registered_at=now(),baseline_sha256=sha(BASE),adapter_sha256=sha(ADAPTER),
       revised_execution_sha256=sha(PROMPT),v2_protocol_sha256=sha(V2_PROTOCOL),pcc_sha256=sha(FROZEN),
       input_files=clean,scans=scans,E5b=prior["E5b"],E5cd=prior["E5cd"],
       scoring=dict(node_reference="stem-axis centre at observed petiole insertion level in native XYZ millimetres",
             per_round_scans=21,registered_windows=14,eligibility="human consensus and both dates observable",
             local_only="prediction values and coverage only; no homologous local reference fields",
             one_time="v1/v2/v3 shared formal gate and atomic final output"),
       test_before_prediction=True,historical_preservation=True))


def verified_protocol(check_baseline=True):
    if not all(locked(p) for p in (PROTOCOL,ADAPTER,FROZEN)):
        raise RuntimeError("Locked v3 preregistration dependencies missing")
    plan=read(PROTOCOL)
    actual=[sha(ADAPTER),sha(V2_PROTOCOL),sha(FROZEN)]
    if actual!=[plan["adapter_sha256"],plan["v2_protocol_sha256"],plan["pcc_sha256"]]:
        raise RuntimeError("Frozen v3 dependencies changed")
    if check_baseline and (not locked(BASE) or sha(BASE)!=plan["baseline_sha256"] or sha(PROMPT)!=plan["revised_execution_sha256"]):
        raise RuntimeError("V3 baseline or revised execution prompt changed")
    return plan


def program_files():
    files=list((ROOT/"scripts").glob("stage7_v3_e5cd*.py"))
    files += [ROOT/"scripts"/n for n in ("stage7_execution.py","stage7_v2_execution.py","stage7_v2_e5cd.py",
        "stage7_v2_geometry.py","stage7_v2_e5b.py","stage7_leaf_association.py","stage7_e5cd_predict.py",
        "stage7_v2_e5cd_adjudicate_and_score.py","stage7_e5cd_adjudicate_and_score.py",
        "stage5_pcc_v4_centerline.py","stage5_pcc_v4_treeqsm_adapter.py")]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files}


def verify_v3(check_baseline=True):
    verified_protocol(check_baseline)
    if not locked(SEAL):
        raise RuntimeError("Missing read-only v3 prediction contract")
    manifest=read(SEAL)
    if (manifest["batch"]!=BATCH or manifest["protocol_sha256"]!=sha(PROTOCOL) or
            manifest["adapter_sha256"]!=sha(ADAPTER) or not manifest["files"]):
        raise RuntimeError("v3 prediction contract disagrees with current preregistration")
    for name,digest in manifest["files"].items():
        p=ROOT/name
        if not locked(p) or sha(p)!=digest:
            raise RuntimeError(f"v3 sealed artifact mismatch: {name}")
    return SEAL,manifest


def disk_used():
    return sum(p.lstat().st_blocks*512 for d in (LOG,out(43),out("43A")) for p in d.rglob("*") if p.is_file())


def resource_metric(text, marker):
    m=re.search(r"(?m)^\s*(\d+)\s+"+marker,text)
    return int(m[1]) if m else None


def run_worker(tag, script, arguments, *, writable, readable, scoring=False):
    verified_protocol(check_baseline=not scoring)
    scratch=LOG/"workers"/tag
    scratch.mkdir(parents=True,exist_ok=False)
    allowed=[*writable,scratch]
    for path in writable:
        if not is_output((path/"probe").relative_to(PROJECT).as_posix()):
            raise RuntimeError(f"Invalid writable worker path: {path}")
        path.mkdir(parents=True,exist_ok=True)
    if scoring:
        allowed.append(LOG/"formal_human_unblind_started.json")
    blocked=[ROOT/name for name in ("reference","reports","checkpoints")]
    # Deny historical sibling batches without blocking cwd resolution by Octave.
    blocked.extend(p for p in (ROOT/"logs").iterdir() if p.name!=BATCH)
    blocked.extend(p for item in (ROOT/"results").iterdir() if item.is_dir()
                   for p in item.iterdir() if p.name!=BATCH)
    blocked.extend((PHENO.parent,PROJECT/"TomatoPGT数据集",PROJECT/"TomatoWUR数据集"))
    if not scoring:
        blocked.extend(out(i)/f"condition_{c}_predictions" for i in (43,"43A") for c in ("A","B"))
        blocked.extend(out(i)/"human_unblinded" for i in (43,"43A"))
    probes=[dict(path=str(PHENO),op="read"),dict(path=str(PILOT),op="list"),
            dict(path=str(CONFIG/"stage7_v2_e5cd_predictions_sealed.json"),op="write")]
    if not scoring:
        probes += [dict(path=str(ROOT/f"reference/{i}"),op="list") for i in ("04","42","43")]
        probes.append(dict(path=str(out(43,V2)/"condition_A_predictions"),op="list"))
    if tag=="predict_A":
        folder=SOURCE/"condition_b_input"
        one=next(folder.glob("*_ids.npy"))
        probes.extend([dict(path=str(folder),op="list"),dict(path=str(one),op="read")])
    sb=profile(allowed,blocked,(*readable,*allowed))
    (scratch/"profile.sb").write_text(sb,encoding="utf-8")
    worker=[str(SAM),"-B",str(ROOT/"scripts"/script),*map(str,arguments)]
    receipt=scratch/"sandbox_probe.json"
    command=["/usr/bin/time","-l","/usr/bin/sandbox-exec","-f",str(scratch/"profile.sb"),
             sys.executable,"-B",str(Path(__file__).resolve()),"probe-run",
             str(receipt),json.dumps(probes),*worker]
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","PYTHONHASHSEED":"0","OMP_NUM_THREADS":"1",
         "OPENBLAS_NUM_THREADS":"1","VECLIB_MAXIMUM_THREADS":"1","MKL_NUM_THREADS":"1","TMPDIR":str(scratch),
         "MPLCONFIGDIR":str(scratch),"XDG_CACHE_HOME":str(scratch),"XDG_CONFIG_HOME":str(scratch)}
    lockfile=LOG/"serial_guard"
    with lockfile.open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lockfile.stat().st_size:
            lock.write("Serial E5cd v3 workers\n")
            lock.flush()
        started,start,disk0=now(),monotonic(),disk_used()
        swaps=[(0.,used_swap())]
        log=scratch/"worker.log"
        with log.open("x",encoding="utf-8") as stream:
            job=subprocess.Popen(command,cwd=scratch,env=env,stdout=stream,stderr=subprocess.STDOUT)
            while True:
                try:
                    job.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    swaps.append((monotonic()-start,used_swap()))
        elapsed=monotonic()-start
        swaps.append((elapsed,used_swap()))
        content=log.read_text(errors="replace")
        put(scratch/"swap_samples.json",swaps)
        event=dict(task=tag,started_at=started,elapsed_s=round(elapsed,3),exit_code=job.returncode,
                   peak_rss_bytes=resource_metric(content,"maximum resident set size"),
                   peak_footprint_bytes=resource_metric(content,"peak memory footprint"),
                   swap_peak_bytes=max(swap_bytes(value) or 0 for _,value in swaps),
                   disk_increment_bytes=disk_used()-disk0,log=str(log))
        with (LOG/"runs.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(event,ensure_ascii=False)+"\n")
    if not receipt.is_file() or not read(receipt)["passed"]:
        put(LOG/f"hard_stop_{tag}_isolation.json",dict(at=now(),receipt=str(receipt),log=str(log)))
        raise RuntimeError(f"Kernel isolation failed: {log}")
    if job.returncode:
        raise RuntimeError(f"Worker failed: {log}")
    return event


def test():
    index=1
    while (LOG/"workers"/f"synthetic_{index}").exists():
        index+=1
    scratch=LOG/f"synthetic_{index}"
    scratch.mkdir(exist_ok=False)
    run_worker(f"synthetic_{index}","stage7_v3_e5cd_adjudicate_and_score.py",
               ("--self-test","--fixture-directory",scratch),
               writable=(scratch,out(43)),readable=(BASE,PROMPT))


def predictions():
    plan=verified_protocol()
    assert_preunblind()
    receipt=out(43)/"unit_test_receipt_v3.json"
    if not locked(receipt) or not read(receipt)["passed"] or read(receipt)["program_sha256"]!=program_files():
        raise RuntimeError("Current source has not passed the preregistered synthetic tests")
    for key,digest in plan["input_files"].items():
        if sha(ROOT/key)!=digest:
            raise RuntimeError(f"Prediction source changed: {key}")
    for condition in ("A","B"):
        selected=[ROOT/k for k in plan["input_files"] if condition=="B" or "condition_a_input" in k]
        writable=[out(i)/f"condition_{condition}_predictions" for i in (43,"43A")]
        completed=writable[0]/"prediction_completed.json"
        if completed.is_file():
            continue
        run_worker(f"predict_{condition}","stage7_v3_e5cd_predict.py",(condition,),
                   writable=writable,readable=selected)
    from stage7_v3_e5cd_closeout import audit_predictions
    audit_predictions()
    files={}
    for item in (43,"43A"):
        for p in sorted(out(item).rglob("*")):
            if p.is_file():
                if not p.stat().st_size:
                    raise RuntimeError(f"Empty v3 artifact: {p}")
                p.chmod(0o444)
                files[p.relative_to(ROOT).as_posix()]=sha(p)
    put(SEAL,dict(batch=BATCH,sealed_at=now(),protocol_sha256=sha(PROTOCOL),adapter_sha256=sha(ADAPTER),files=files,
                  program_sha256=program_files(),scope="prediction_sealed_pending_human_blind_annotation"))
    verify_v3()


def archived_axis():
    plan=verified_protocol()
    verify_v3()
    source=[ROOT/k for k in plan["input_files"]]
    source += [SOURCE/"condition_b_input"/f"{plant}_{day}_features.json" for plant,day in plan["scans"]]
    run_worker("archived_axis","stage7_v3_e5cd_archived_axis.py",(),
               writable=(LOG,),readable=source)


def probe(arguments):
    from stage7_v2_execution import probe_run
    destination, options, *command=arguments
    probe_run(Path(destination),json.loads(options),command)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("baseline","register","test","predictions","archived_axis","probe-run","finalize"))
    parser.add_argument("arguments",nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if args.action=="probe-run":
        probe(args.arguments)
    elif args.action=="finalize":
        from stage7_v3_e5cd_closeout import finalize
        finalize()
    else:
        globals()[args.action]()
