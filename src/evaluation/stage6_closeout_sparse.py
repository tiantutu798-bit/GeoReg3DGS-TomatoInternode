"""Serial, two-mode sparse-view reconstruction and retained failure denominators."""
from collections import Counter
from importlib import import_module
from itertools import count
from pathlib import Path
import argparse
import json
import re
from shutil import copyfile
import sys

from stage6_closeout_execution import (CACHE, CORE, LOG, PRINTED, ROOT, SAM, SFM, SKEL, TJR, V3,
    out, read, rows, run, save, sha, table)
from stage6_closeout_preregister import draw

ROSTER=LOG/"sparse_view_assignments.json"
DATASET=out(38)
DONOR=ROOT/"results/08/20261202_bfs_pilot/BFS_2025-05-08"
DONOR_IDS=ROOT/"logs/20261202_ita_bfs_full11_v6/donor_0508_rgb_labels.json"
PATTERNS={
    "failed_sfm": r"No registered model|no good initial image pair|no reconstruction|not enough (?:registered )?images",
    "failed_mvs": r"failed to densify|no points|not enough (?:points|views|images)|too few (?:points|views|images)|empty point.cloud|no valid depth|invalid number of views|failed to reconstruct",
    "failed_metric_surface": r"Only [0-9]+ plausible plant surface points|Modeling depth coverage below threshold",
    "failed_b2_training": r"Non.finite (?:pilot )?loss|non.finite parameters|Insufficient initial Gaussians|near.plane.*retention",
    "failed_b2_fusion": r"no (?:valid |supported )?(?:gaussians|surface points|vertices)|too few.*surface|No Gaussian samples had repeated multi-view depth support",
}


class NaturalFailure(Exception):
    def __init__(self,code,reason):
        self.code,self.reason=code,reason
        super().__init__(reason)


def run_step(arm,tag,runtime,script,*args,natural=None,nested=(),photos=(),partial_outputs=()):
    base_label=arm.name+"_"+tag
    events=LOG/"e9_events_closeout.jsonl"
    successful=set()
    if events.is_file() and (arm/"resume_fusion_input_receipt.json").is_file():
        prior=map(json.loads,events.read_text().splitlines())
        successful={event["task"] for event in prior if event["exit_code"]==0}
    for retry in count():
        if retry==0:
            label=base_label
        elif retry==1 and tag=="fuse":
            label=f"{base_label}_retry_fusion_inputs"
        else:
            label=f"{base_label}_retry_{retry:02d}"
        probe=LOG/f"{label}_isolation.json"
        if label in successful:
            if not probe.is_file() or not read(probe)["passed"]:
                raise RuntimeError(f"Missing isolation for reused sparse step {label}")
            return
        if not probe.exists() and not (LOG/f"{label}.log").exists():
            break
    for output in partial_outputs:
        if output.exists():
            archive=arm/f"{label.removeprefix(arm.name+'_')}_previous_outputs"
            archive.mkdir(exist_ok=True)
            target=archive/output.name
            if target.exists():
                raise FileExistsError(target)
            output.rename(target)
    code,log=run(label,runtime,script,*args,write=(arm,),check=False,photos=photos)
    if code:
        data=log.read_text(errors="replace")
        for path in nested:
            if path.is_file():
                data+="\n"+path.read_text(errors="replace")
        if natural and re.search(PATTERNS[natural],data,re.IGNORECASE):
            raise NaturalFailure(natural,str(log.relative_to(ROOT)))
        raise RuntimeError(f"Unexpected failure {label} code {code}: {log}")


def roster():
    spec=read(CORE)["E4_sparse"]
    entries={}
    for scan,scope in spec["scans"].items():
        entries[scan]=dict(full_registered_modeling=scope["full_registered_modeling"],holdout=scope["fixed_holdout"],draws={})
        for seed in scope["seeds"]:
            entries[scan]["draws"][str(seed)]={str(divisor):draw(scan,scope,seed,divisor) for divisor in (2,4)}
    save(ROSTER,dict(arms=entries,protocol_sha256=sha(CORE)))


def prepare(scan,seed,divisor,mode,arm):
    import pycolmap
    records=read(CACHE)["scans"][scan]
    scope=read(ROSTER)["arms"][scan]
    accepted=scope["draws"][str(seed)][str(divisor)]
    holdout=scope["holdout"]
    if set(accepted)&set(holdout):
        raise RuntimeError("Holdout frames overlap selected training views")
    keep=set(accepted+holdout)
    mask_src=ROOT/records["initial_masks"]
    target=arm/"mask_inputs"
    target.mkdir()
    for sub in ("images","plant_masks","sfm_masks"):
        (target/sub).mkdir()
    for name in sorted(keep):
        for sub,suffix in (("images",""),("plant_masks",".png"),("sfm_masks",".png")):
            p=(mask_src/sub/(name+suffix)).resolve(strict=True)
            (target/sub/(name+suffix)).symlink_to(p)
    table(target/"quality.csv",[r for r in rows(mask_src/"quality.csv") if r["image"] in keep])
    if mode=="A":
        source_pose=ROOT/records["poses"]
        original=read(source_pose)
        images=[r for r in original["images"] if r["image"] in keep]
        if {r["image"] for r in images}!=keep:
            raise RuntimeError("The fixed-pose source differs from the presigned roster")
        sfm=arm/"sfm"
        sfm.mkdir()
        map_path=source_pose.resolve().parent/"fixed_map"
        model=pycolmap.Reconstruction(str(map_path))
        for image in list(model.images.values()):
            if image.has_pose and image.name not in accepted:
                model.deregister_frame(image.frame_id)
        if {model.image(i).name for i in model.reg_image_ids()}!=set(accepted):
            raise RuntimeError("The fixed COLMAP map does not reproduce the selected viewpoints")
        target_map=sfm/"fixed_map"
        target_map.mkdir()
        model.write(str(target_map))
        save(sfm/"poses.json",dict(original,images=images),False)
        save(sfm/"fixed_pose_reuse_receipt.json",dict(source_sha256=sha(source_pose),
             source_calibration_sha256=sha(records["calibration"]),camera_unchanged=True,
             per_image_transform_unchanged=True,modeling=accepted,holdout=holdout))
    save(arm/"draw.json",dict(scan=scan,seed=seed,divisor=divisor,mode=mode,modeling=accepted,holdout=holdout,
                             source_pose_sha256=sha(records["poses"])))


def association_worker(folder):
    import stage6_v3_ita as ita
    from stage6_closeout_execution import save as current_save
    plan=read(folder/"window_inputs.json")
    path=folder/"scan_inputs.json"
    current_save(path,dict(plant=plan["plant"],year=2025,scan_inputs=plan["scans"]))
    ita.save=lambda target,obj,seal=False: current_save(target,obj,sealed=seal)
    ita.worker(path,folder/"association","B2",plan["profile"],True)


def link_fusion_inputs(training,evaluation):
    source=training/"holdout_metrics.csv"
    if source.exists():
        raise RuntimeError("Fusion input routing attempted to overwrite a per-arm file")
    if evaluation:
        copyfile(evaluation,source)
    else:
        table(source,[],fields=("image","status","foreground_psnr_db","foreground_ssim","lpips_alex_v0_1"))
    save(training.parent/"fusion_inputs_receipt.json",
         dict(output=str(source),sha256=sha(source),evaluation=str(evaluation or ""),had_localized_holdout=bool(evaluation)))


def link_previous_b2(arm,previous):
    """Expose the per-arm surface at the frozen basal worker's expected path."""
    expected=previous.resolve(strict=True)
    if not expected.is_file() or not expected.is_relative_to(arm.resolve()):
        raise RuntimeError(f"Invalid original B2 surface for {arm.name}: {previous}")
    alias=arm/"b2/gaussian_surface_mm.ply"
    alias.parent.mkdir(exist_ok=True)
    if not alias.is_symlink():
        alias.symlink_to(Path("..")/previous.relative_to(arm))
    if alias.resolve(strict=True)!=expected:
        raise RuntimeError(f"Conflicting original B2 input: {alias}")


def attempt(scan,seed,divisor,mode):
    key=f"{scan}_{seed}_quarter{divisor}_{mode}"
    locations=[DATASET/key,*sorted(DATASET.glob(key+"_attempt*"))]
    for current in locations:
        status_file=current/"outcome.json"
        if status_file.exists():
            return read(status_file)
    resume=locations[0]/"resume_fusion_input_receipt.json"
    arm=locations[0] if not locations[0].exists() or resume.exists() else DATASET/f"{key}_attempt{len(locations)+1:02}"
    status_file=arm/"outcome.json"
    arm.mkdir(exist_ok=resume.exists())
    if resume.exists() and any(sha(p)!=h for p,h in read(resume)["verified_current_artifacts"].items()):
        raise RuntimeError("A sparse recovery artifact changed")
    p=read(CACHE)["scans"][scan]
    plan=read(ROSTER)["arms"][scan]
    model=plan["draws"][str(seed)][str(divisor)]
    holdout=plan["holdout"]
    spec=dict(scan=scan,plant=scan.split("_")[0],seed=seed,divisor=divisor,mode=mode,
              modeling_n=len(model),holdout_n=len(holdout),registered_modeling=0,localized_holdout=0,
              independent_scale_pass=False,qualified=False,scale_rel_to_full=None)
    prior_scale=read(p["calibration"])["scale_mm_per_sfm_unit"]
    sfm=arm/"sfm"
    raw=arm/"mask_inputs"
    try:
        run_step(arm,"prepare",SFM,Path(__file__).name,"prepare",scan,seed,divisor,mode,arm)
        if mode=="B":
            run_step(arm,"sfm",SFM,"09_bfs_sfm.py",raw,sfm,"--threads",3,
                     natural="failed_sfm",nested=(sfm/"colmap.log",))
        poses=sfm/"poses.json"
        active=read(poses)["images"]
        training={r["image"] for r in active if r["split"]=="modeling"}
        held={r["image"] for r in active if r["split"]=="holdout"}
        spec.update(registered_modeling=len(training),localized_holdout=len(held),poses=str(poses))
        if not training<=set(model) or not held<=set(holdout):
            raise RuntimeError("COLMAP mixed modeling and holdout membership")
        if len(training)<3:
            raise NaturalFailure("failed_sfm","fewer than three registered modeling views")
        if mode=="B":
            scale=arm/"scale"
            run_step(arm,"scale",SAM,"stage6_v3_board_scale.py",raw,sfm,scale,
                     "--donor",DONOR,"--donor-labels",DONOR_IDS,photos=(PRINTED,))
            calibration=scale/"calibration.json"
        else:
            calibration=ROOT/p["calibration"]
        metric_cal=read(calibration)
        spec.update(calibration=str(calibration),calibration_status=metric_cal["status"])
        if metric_cal["status"]!="independent_nominal_check_pass":
            raise NaturalFailure("failed_scale",metric_cal["status"])
        spec.update(independent_scale_pass=True,
                    scale_rel_to_full=metric_cal["scale_mm_per_sfm_unit"]/prior_scale-1.)
        mvs=arm/"mvs"
        run_step(arm,"MVS",Path("/bin/bash"),"stage6_v2_mvs_uncropped.sh",raw,sfm,mvs,
                 natural="failed_mvs",nested=(mvs/"openmvs.log",))
        masks0=arm/"refined"
        run_step(arm,"mask_refine",SAM,"08_bfs_mask_refinement_v7.py",raw,raw,poses,calibration,mvs/"dense.ply",masks0)
        metric=arm/"metric"
        run_step(arm,"metric",SAM,"12_13_bfs_inputs_v7.py",masks0,sfm,calibration,mvs,metric,natural="failed_metric_surface")
        first,final=arm/"fit1600",arm/"fit2600"
        opts=("--variant","b2","--crop-to-foreground","--monitor-every",200)
        run_step(arm,"fit1600",TJR,"stage6_v3_gaussians.py",metric,first,"--steps",1600,*opts,natural="failed_b2_training")
        run_step(arm,"fit2600",TJR,"stage6_v3_gaussians.py",metric,final,"--steps",2600,*opts,
                 "--resume-from",first/"checkpoint.pt",natural="failed_b2_training")
        hold=arm/"holdout_inputs"
        run_step(arm,"holdout_prepare",SAM,"13_bfs_holdout.py","prepare",metric,masks0,poses,calibration,hold)
        holdout_scores=None
        if held:
            evaluation=arm/"holdout_evaluation"
            run_step(arm,"holdout_render",TJR,"stage6_v3_e1.py","render",final/"checkpoint.pt",hold,evaluation)
            run_step(arm,"holdout_LPIPS",SAM,"stage6_v3_e1.py","lpips",evaluation)
            holdout_scores=evaluation/"holdout_metrics.csv"
        run_step(arm,"fusion_input_route",SAM,Path(__file__).name,"link_fusion_inputs",final,holdout_scores or "")
        base=arm/"surface"
        if resume.exists() and base.exists() and not (base/"surface_summary.json").exists():
            base.rename(arm/"surface_first_missing_holdout_attempt")
        run_step(arm,"fuse",SAM,"13_bfs_surface_v7.py",metric,final,"--output-dir",base,
                 "--voxel-mm",.45,"--min-alpha",.50,natural="failed_b2_fusion")
        b1,b2=metric/"plant_surface_mm.ply",base/"gaussian_surface_mm.ply"
        crude=arm/"ridge_raw.npz"
        run_step(arm,"ridge_raw",SKEL,"14_bfs_rgb_skeleton.py",masks0,crude,"--ridge-cache")
        initial_axis=arm/"axis_v7"
        run_step(arm,"axis_v7",SAM,"14_bfs_automatic_junctions_v7.py",b1,poses,calibration,masks0,crude,initial_axis)
        masks=arm/"masks_v73"
        run_step(arm,"basal_mask",SAM,"08_bfs_mask_refinement_v7_3.py",raw,masks0,poses,calibration,
                 mvs/"dense.ply",initial_axis/"sections.csv",masks)
        ridge=arm/"ridges.npz"
        run_step(arm,"ridge",SKEL,"14_bfs_rgb_skeleton_v7_2.py",masks,ridge,"--ridge-cache")
        surface_summary=base/"surface_summary.json"
        if len(read(masks/"basal_corridor.json")["centerline_mm"])>=2:
            basal_b1,basal_b2=arm/"metric_v73",arm/"surface_v73"
            link_previous_b2(arm,b2)
            run_step(arm,"basal_fuse",SAM,"13_bfs_update_basal_v7_3.py",metric,final,masks,poses,calibration,
                     basal_b1,basal_b2,natural="failed_b2_fusion",partial_outputs=(basal_b1,basal_b2))
            b1,b2=basal_b1/"plant_surface_mm.ply",basal_b2/"gaussian_surface_mm.ply"
            surface_summary=basal_b2/"surface_summary.json"
        stages=dict()
        for name,ply in (("B1",b1),("B2",b2)):
            directory=arm/name
            v74,v75,v76,v77=[directory/n for n in ("v74","v75","v76","v77")]
            inputs=(ply,poses,calibration,masks,ridge)
            run_step(arm,name+"_v74",SAM,"14_bfs_automatic_junctions_v7_4.py",*inputs,v74)
            run_step(arm,name+"_v75",SAM,"14_bfs_automatic_junctions_v7_5.py",*inputs,v75,"--frozen-axis",v74/"sections.csv")
            run_step(arm,name+"_v76",SAM,"stage6_v3_junctions_v76_safe.py",*inputs,v74,v75,v76)
            run_step(arm,name+"_v77",SAM,"stage6_v3_junction_candidates.py",*inputs,v76,v77)
            stages.update({name:str(ply),name+"_candidates":str(v77),name+"_v76":str(v76)})
        surface=read(surface_summary)
        depth=surface["median_of_view_mvs_depth_error_mm"]
        qualified=(surface["fused_vertices"]>=50 and surface["occupied_azimuth_bins"]>=5
                   and depth is not None and depth<=1.75)
        spec.update(qualified=qualified,status="qualified_b2" if qualified else "failed_b2_metric_gate",
                    B2_qualified=qualified,**stages,mvs_depth_error_mm=depth,
                    fused_vertices=surface["fused_vertices"],azimuth_bins=surface["occupied_azimuth_bins"],
                    masks=str(masks),mask_images=str(masks/"plant_masks"),ridge_cache=str(ridge),
                    mvs=str(mvs),metric=str(metric),T0=str(final/"checkpoint.pt"),
                    holdout_metrics=str(holdout_scores) if holdout_scores else None)
    except NaturalFailure as failure:
        spec.update(status=failure.code,failure_reason=failure.reason)
    save(status_file,spec)
    print(scan,mode,divisor,seed,spec["status"],flush=True)
    return spec


def pair_predictions(results):
    settings=read(CORE)
    available={(r["scan"],r["seed"],r["divisor"],r["mode"]):r for r in results}
    groups=[]
    for plant,days in settings["E4_sparse"]["adjacent_windows"].items():
        for divisor in (2,4):
            for mode in ("A","B"):
                seed=settings["E4_sparse"]["seed_main"]
                matching={date:available[f"{plant}_2025-{date}",seed,divisor,mode] for date in days}
                status=dict(plant=plant,date_from=days[0],date_to=days[1],seed=seed,divisor=divisor,mode=mode)
                if not all(v["qualified"] for v in matching.values()):
                    groups.append(dict(status,executed=False,blocking_reasons=" ".join(
                        f"{day}:{v['status']}" for day,v in matching.items() if not v["qualified"])))
                    continue
                folder=DATASET/f"pair_{plant}_{divisor}_{mode}"
                folder.mkdir()
                fold={"CH":1,"BBH":2,"BFS":3}[plant]
                profile=read(f"configs/stage6_fold{fold}_frozen_v3.json")["selection"]["selected"]
                save(folder/"window_inputs.json",dict(plant=plant,profile=profile,scans=matching))
                run("E4_"+folder.name,SAM,Path(__file__).name,"associate",folder,write=(folder,))
                groups.append(dict(status,executed=True,path=str(folder)))
    table(DATASET/"sparse_paired_windows.csv",groups)


def main():
    DATASET.mkdir(parents=True,exist_ok=True)
    if not ROSTER.exists():
        run("E4_preregistered_draws",SAM,Path(__file__).name,"draws",write=(DATASET,))
    outcome=[]
    for scan,scope in read(ROSTER)["arms"].items():
        for seed,sets in scope["draws"].items():
            for divisor in sets:
                for mode in ("A","B"):
                    outcome.append(attempt(scan,int(seed),int(divisor),mode))
    assert len(outcome)==60 and len({(r["scan"],r["seed"],r["divisor"],r["mode"]) for r in outcome})==60
    table(DATASET/"sparse_view_prediction_ledger.csv",outcome)
    pair_predictions(outcome)
    save(DATASET/"sparse_completed.json",dict(status="complete",planned_arms=60,
         outcomes=dict(Counter(r["status"] for r in outcome)),rows_sha256=sha(DATASET/"sparse_view_prediction_ledger.csv")))


if __name__=="__main__":
    if sys.argv[1:]==["draws"]:
        roster()
    elif sys.argv[1]=="prepare":
        _,_,scan,seed,divisor,mode,folder=sys.argv
        prepare(scan,int(seed),int(divisor),mode,Path(folder))
    elif sys.argv[1]=="associate":
        association_worker(Path(sys.argv[2]))
    elif sys.argv[1]=="link_fusion_inputs":
        link_fusion_inputs(Path(sys.argv[2]),Path(sys.argv[3]) if sys.argv[3] else None)
    else:
        main()
