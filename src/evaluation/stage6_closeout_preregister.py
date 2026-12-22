"""Register the estimation, date windows and fixed comparator before computation."""
import hashlib
import math
from collections import defaultdict
from statistics import median

import numpy as np

from stage6_closeout_execution import BATCH, CACHE, CORE, FOLDS, LOG, ROOT, V3, protected_authority, read, rows, save, sha, timestamp

EXTRA={"BFS":"06-20","BBH":"06-10","CH":"06-26"}
PAIR={"BFS":("06-17","06-20"),"BBH":("06-10","06-12"),"CH":("06-24","06-26")}
MID={"BFS":"06-17","BBH":"06-12","CH":"06-24"}
SEEDS=(20260638,20260639)
OCCLUSION_SEEDS=(2026063901,2026063902,2026063903)


def budget():
    datasets={}
    for batch in ("20261207_stage6_lopo_v2",V3):
        source=ROOT/"logs"/batch/"e9_runs.csv"
        ledger=rows(source)
        phases=defaultdict(list)
        for r in ledger:
            name=r["task"]
            if r["exit_code"]!="0":
                continue
            if "_train" in name or "_13_train_" in name:
                phases["training_phases"].append(float(r["elapsed_s"]))
            elif name.endswith("_12") or name.endswith("_12_mvs"):
                phases["openmvs"].append(float(r["elapsed_s"]))
            elif name.endswith("_09"):
                phases["sfm"].append(float(r["elapsed_s"]))
            elif name.endswith("_10"):
                phases["scale"].append(float(r["elapsed_s"]))
            elif "_fuse" in name:
                phases["fusion"].append(float(r["elapsed_s"]))
        datasets[batch]=dict(path=str(source.relative_to(ROOT)),sha256=sha(source),phases={
            key:dict(n=len(vals),median_s=median(vals)) for key,vals in phases.items()})
    picks=lambda phase: [data["phases"][phase]["median_s"] for data in datasets.values() if phase in data["phases"]]
    estimate={p:median(picks(p)) for p in ("training_phases","openmvs","sfm","scale","fusion") if picks(p)}
    a=2*estimate["training_phases"]+sum(estimate.get(p,0.) for p in ("openmvs","fusion"))
    b=a+sum(estimate.get(p,0.) for p in ("sfm","scale"))
    return dict(basis=datasets,method="full-size medians as runtime proxies, two Gaussian training phases; omitted overhead not modeled",
                proxy_mode_A_s=a,proxy_mode_B_s=b,full_42_total_arms=168,
                full_42_proxy_hours=(a+b)*84/3600,limited_total_arms=60,
                limited_proxy_hours=(a+b)*30/3600,serial=True)


def choices(scan,record):
    poses=read(record["poses"])
    holdout=[r["image"] for r in poses["images"] if r["split"]=="holdout"]
    registration=(ROOT/record["poses"]).with_name("registration.csv")
    wanted=([r["image"] for r in rows(registration) if r["split"]=="holdout"]
            if registration.exists() else holdout)
    raw=[r for r in poses["images"] if r["split"]=="modeling"]
    centers=[]
    for row in raw:
        mat=np.asarray(row["world_to_camera"])
        centers.append(-(mat[:,:3].T@mat[:,3]))
    calibration=read(record["calibration"])
    centers=np.asarray(centers)@np.asarray(calibration["rotation"]).T
    xy=centers[:,:2]-np.median(centers[:,:2],axis=0)
    direction=np.arctan2(xy[:,1],xy[:,0])
    return dict(requested_v3_holdout=wanted,fixed_holdout=holdout,full_registered_modeling=[r["image"] for r in raw],
                v3_poses=record["poses"],v3_poses_sha256=sha(record["poses"]),v3_calibration_sha256=sha(record["calibration"]),
                azimuth_deg={r["image"]:float(np.degrees(direction[i])) for i,r in enumerate(raw)},
                seeds=list(SEEDS if scan.endswith(MID[scan.split("_")[0]]) else SEEDS[:1]))


def draw(scan, roster, seed, divisor):
    raw=roster["full_registered_modeling"]
    direction=np.array([roster["azimuth_deg"][name] for name in raw])
    order=np.argsort(direction,kind="stable")
    size=math.ceil(len(raw)/divisor)
    key=f"{scan}|{seed}|{divisor}".encode()
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],"big"))
    ordered=np.roll(order,int(rng.integers(len(order))))
    strata=np.array_split(ordered,size)
    picked=[int(rng.choice(section)) for section in strata]
    return [raw[i] for i in sorted(picked,key=lambda j:direction[j])]


def main():
    baseline=protected_authority()
    records=read(CACHE)["scans"]
    representative=read(ROOT/"results/34"/V3/"representatives.json")["scans"]
    reserve={p:[*dates,f"{p}_2025-{EXTRA[p]}"] for p,dates in representative.items()}
    subset={scan:choices(scan,records[scan]) for values in reserve.values() for scan in values}
    if len(subset)!=12 or sum(len(s["seeds"])*4 for s in subset.values())!=60:
        raise RuntimeError("The sparse-view roster is incomplete")
    b=budget()
    budget_file=LOG/"sparse_view_budget_estimate.json"
    save(budget_file,b)
    combos=[dict(id=f"M{i}",ITA=ita,TJR=tjr,PCC=pcc) for i,(ita,tjr,pcc) in enumerate(
        ((False,False,False),(True,False,False),(False,True,False),(False,False,True),
         (True,True,False),(True,False,True),(False,True,True),(True,True,True)))]
    save(CORE,dict(batch=BATCH,signed_at=timestamp(),status="preregistered",blind_authority=V3,
                   protected_baseline_sha256=sha(LOG/"protected_baseline_closeout.json"),
                   upstream_sha256=baseline["authority_sha256"],folds=FOLDS,
                   fold_lock_sha256={plant:sha(f"configs/stage6_fold{i}_frozen_v3.json") for i,plant in enumerate(FOLDS,1)},
                   E3=dict(seeds=[792,793,794],roi_mm=15.,steps=2000,negative_policy=[
                        "blocked_no_active_high_support_window","blocked_g4b"],BASE_T0="R1",T1_to_T4="R4"),
                   E4_sparse=dict(seed_main=SEEDS[0],seed_repeat=SEEDS[1],repeat_days=MID,adjacent_windows=PAIR,
                                  budget_sha256=sha(budget_file),representatives=representative,scans=subset,
                                  holdout_frozen_to_v3_registered_poses=True,
                                  covariance="stratified registered modeling azimuth, deterministic independently seeded circular start",
                                  phases=["full_v3_reuse","A_fixed_camera","B_sfm_and_independent_scale"],
                                  denominator_policy="each registered arm enters its intended bin regardless of natural failure"),
                   E4_occlusion=dict(seeds=OCCLUSION_SEEDS,levels=[0.,.15,.30],disturbance=["random","azimuth_sector"],
                                     visibility_field="modeling_mask_hits/modeling_views, fallback effective_modeling_views",
                                     tiers=[1/3,2/3],elapsed_day_bins=[[2,3],[4,6],[7,None]],
                                     windows="exactly one skipped middle scan in each maximal contiguous qualified scan sequence"),
                   E8=dict(backend="B2",base_method_without_ITA="R1",combinations=combos,
                           equal_target="delta_S_ref",tolerances_mm=[2.5,3.5])))
    print("Protocol signed",sha(CORE),"12 scans, 60 sparse arms",flush=True)


if __name__=="__main__":
    main()
