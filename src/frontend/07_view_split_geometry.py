"""Split PGT images by verified turntable angles, joining circular near duplicates."""

import argparse
import importlib
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_first_stage import PROJECT, csv_rows, write_csv


pose_model = importlib.import_module("06_bfs_rgb_pilot").model


def circular_distance(a,b):
    return np.abs((a-b+180)%360-180)


def estimate_geometry(folder, count, allow_rotation_phase=False):
    if not (folder/"images.txt").is_file():
        raise ValueError("no_registered_pose_model")
    _, poses=pose_model(folder)
    if len(poses)<max(16,.6*count):
        raise ValueError(f"insufficient_registered_views:{len(poses)}")
    items=sorted((int(Path(name).stem),r,t) for name,(r,t) in poses.items())
    rotations=np.asarray([r for _,r,_ in items])
    centers=np.asarray([-r.T @ t for _,r,t in items])
    # The turntable is stationary in translation and rotates about a single direction
    # expressed in the fixed physical camera coordinate system.
    relative=rotations @ rotations[0].T
    _,_,vh=np.linalg.svd((relative-np.eye(3)).reshape(-1,3),full_matrices=False)
    axis=vh[-1]
    trial=np.eye(3)[np.argmin(np.abs(axis))]
    v=np.cross(axis,trial)
    v/=np.linalg.norm(v)
    w=np.cross(axis,v)
    rotated=relative @ v
    theta=np.degrees(np.unwrap(np.arctan2(rotated @ w,rotated @ v)))
    if np.median(np.diff(theta))<0:
        theta=-theta
    rot_err=np.degrees(np.arccos(np.clip((relative @ axis) @ axis,-1,1)))
    world_v=rotations[0].T @ v
    world_w=rotations[0].T @ w
    x,y=centers @ world_v,centers @ world_w
    cx,cy,_=np.linalg.lstsq(np.column_stack((2*x,2*y,np.ones(len(x)))),x*x+y*y,rcond=None)[0]
    center_angles=np.degrees(np.unwrap(np.arctan2(y-cy,x-cx)))
    if np.median(np.diff(center_angles))<0:
        center_angles=-center_angles
    raw_diff=center_angles-theta
    # Median offset is independent of view-zero translation or the arbitrary SfM gauge.
    center_angles-=np.median(raw_diff)
    center_err=circular_distance(center_angles,theta)
    radii=np.hypot(x-cx,y-cy)
    radii_cv=float(np.std(radii)/max(np.mean(radii),1e-12))
    span=float(np.ptp(theta))
    backwards=int(np.sum(np.diff(theta)<-1.5))
    summary=dict(registered=len(poses),span_deg=round(span,3),axis_error_p95_deg=round(float(np.quantile(rot_err,.95)),3),
                 center_angle_error_p50_deg=round(float(np.median(center_err)),3),
                 center_angle_error_p95_deg=round(float(np.quantile(center_err,.95)),3),
                 camera_radius_cv=round(radii_cv,5),backwards_steps=backwards)
    # Acquisition can span more than one turn. The split uses angles modulo a full turn.
    if not (span>=275 and backwards<=max(1,.03*len(poses)) and
            summary["axis_error_p95_deg"]<=6 and summary["center_angle_error_p50_deg"]<=7 and radii_cv<=.16):
        raise ValueError(f"turntable_fit_failed:{summary}")
    valid=rot_err<=6
    if not allow_rotation_phase:
        valid&=center_err<=12
    result={n:(float(angle%360),float(e),float(c),float(center%360)) for (n,_,_),angle,e,c,center,ok
            in zip(items,theta,rot_err,center_err,center_angles,valid) if ok}
    if len(result)<.6*count:
        raise ValueError(f"insufficient_clean_turntable_poses:{len(result)}")
    return result,summary


def verify_rgb_phase(rows, order, observations):
    if len(observations)<.9*len(rows):
        raise ValueError("phase_check_insufficient_registered_angles")
    steps=[circular_distance(observations[n][0],observations[n+1][0]) for n in observations if n+1 in observations]
    repeat=[circular_distance(observations[n][0],observations[n+12][0]) for n in observations if n+12 in observations]
    if min(steps)<15 or max(steps)>45 or np.quantile(repeat,.9)>12:
        raise ValueError("phase_check_rotation_disagrees_with_12_capture_period")
    ffmpeg=PROJECT/"实验/env/colmap/bin/ffmpeg"
    frames=[]
    for row in sorted(rows,key=lambda r:order[r["view_id"]]):
        raw=subprocess.check_output([str(ffmpeg),"-v","error","-threads","1","-i",str(PROJECT/row["rgb_path"]),
                    "-vf","scale=192:128","-frames:v","1","-threads","1","-f","rawvideo","-pix_fmt","rgb24","pipe:1"])
        crop=np.frombuffer(raw,dtype=np.uint8).reshape(128,192,3)[15:126,50:143].astype(np.float32)/255
        frames.append(((crop-crop.mean(axis=(0,1)))/(crop.std(axis=(0,1))+.01)).ravel())
    stack=np.asarray(frames)
    def rms(offset):
        return np.sqrt(np.mean((stack[offset:]-stack[:-offset])**2,axis=1))
    repeat_rgb=rms(12)
    shorter,longer=rms(11),rms(13)
    adjacent_rgb=np.r_[shorter,longer]
    if np.median(repeat_rgb)>.5*np.median(adjacent_rgb):
        raise ValueError("phase_check_original_images_do_not_confirm_repeated_views")
    ratios=[np.median(repeat_rgb[i::12])/max(1e-8,np.median(np.r_[shorter[i::12],longer[i::12]]))
            for i in range(12)]
    if max(ratios)>.85:
        raise ValueError("phase_check_at_least_one_group_failed_rgb_confirmation")
    return dict(phase_period=12,phase_rotation_gap_p90_deg=round(float(np.quantile(repeat,.9)),4),
                phase_rgb_repeat_rms_median=round(float(np.median(repeat_rgb)),5),
                phase_rgb_neighbor_rms_median=round(float(np.median(adjacent_rgb)),5),
                phase_rgb_max_local_repeat_neighbor_ratio=round(float(max(ratios)),5))


def assign(observations, phase=False):
    ordered=sorted(observations)
    angles=np.array([observations[n][0] for n in ordered])
    centers=np.array([observations[n][3] for n in ordered])
    distances=circular_distance(angles[:,None],angles[None,:])
    if not phase:
        distances=np.minimum(distances,circular_distance(centers[:,None],centers[None,:]))
    groups={}
    pending=set(range(len(ordered)))
    while pending:
        start=min(pending)
        pending.remove(start)
        queue=[start]
        group=[start]
        for i in queue:
            candidates=set(np.flatnonzero(distances[i]<=2.0)) & pending
            if phase:
                candidates|={j for j in pending if (ordered[j]-ordered[i])%12==0}
            pending.difference_update(candidates)
            queue.extend(sorted(candidates))
            group.extend(candidates)
        gid=f"G{min(ordered[k] for k in group):03d}"
        groups.update({k:gid for k in group})
    sectors={s:[i for i,v in enumerate(angles) if int(v//45)==s] for s in range(8)}
    sector_bits=[sum(1<<i for i in candidates) for candidates in sectors.values()]
    all_bits=(1<<len(ordered))-1
    buffers=[sum(1<<j for j,d in enumerate(distances[i]) if d<8 or groups[i]==groups[j]) for i in range(len(ordered))]
    holdout_conflicts=[sum(1<<j for j,d in enumerate(distances[i]) if d<12 or groups[i]==groups[j])
                       for i in range(len(ordered))]
    min_modeling=max(15,.30*len(ordered))
    def score(state):
        picked,removed,cost=state
        retained=all_bits ^ removed
        modeling=retained.bit_count()
        return (modeling>=min_modeling, picked.bit_count(), sum(bool(retained & s) for s in sector_bits),
                modeling, -cost, -picked)
    states=[(0,0,0.)]
    for sector,candidates in sectors.items():
        updates=list(states)
        for picked,removed,cost in states:
            for i in candidates:
                if not (holdout_conflicts[i] & picked):
                    updates.append((picked | (1<<i), removed | buffers[i],
                                    cost+float(circular_distance(angles[i],sector*45+22.5))))
        states=sorted(updates,key=score,reverse=True)[:256]
    held={i for i in range(len(ordered)) if (states[0][0]>>i)&1}
    split={}
    for i,n in enumerate(ordered):
        near_holdout=any(distances[i,j]<8 or groups[i]==groups[j] for j in held)
        kind="holdout" if i in held else "excluded_holdout_buffer" if near_holdout else "modeling"
        split[n]=(int(angles[i]//45)+1,groups[i],kind)
    if any(distances[i,j]<8 or groups[i]==groups[j] for j in held for i,n in enumerate(ordered) if split[n][2]=="modeling"):
        raise ValueError("view separation invariant failed")
    counts=Counter(v[2] for v in split.values())
    if counts["holdout"]<6 or counts["modeling"]<min_modeling:
        raise ValueError(f"insufficient angular split coverage:{counts}")
    return split


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("probes",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    views=defaultdict(list)
    order={row["view_id"]:int(row["capture_order"]) for row in csv_rows(args.source/"view_capture_order.csv")}
    for row in csv_rows(args.source/"views.csv"):
        views[row["scan_id"]].append(row)
    output, audit = [], []
    for scan, rows in views.items():
        root=args.probes/scan
        failures=[]
        choices=[]
        for method,folder in (("sequential",root),("exhaustive",root/"exhaustive")):
            if method=="exhaustive" and not folder.is_dir():
                continue
            try:
                data,summary=estimate_geometry(folder,len(rows))
                split=assign(data)
                choices.append((len(data),method,data,summary,split))
            except (AssertionError,ValueError) as error:
                failures.append(f"{method}:{error}")
        if not choices and (root/"exhaustive"/"images.txt").is_file():
            try:
                data,summary=estimate_geometry(root/"exhaustive",len(rows),allow_rotation_phase=True)
                summary.update(verify_rgb_phase(rows,order,data))
                choices.append((len(data),"exhaustive_rgb_phase",data,summary,assign(data,phase=True)))
            except (AssertionError,ValueError) as error:
                failures.append(f"rgb_phase:{error}")
        log=dict(scan_id=scan,number_of_inputs=len(rows),modeling=0,holdout=0,holdout_buffer=0,unassigned=len(rows),
                 registered="",span_deg="",axis_error_p95_deg="",center_angle_error_p50_deg="",center_angle_error_p95_deg="",
                 camera_radius_cv="",backwards_steps="",first_last_angle_gap_deg="",pose_probe="",status="",
                 phase_period="",phase_rotation_gap_p90_deg="",phase_rgb_repeat_rms_median="",phase_rgb_neighbor_rms_median="",
                 phase_rgb_max_local_repeat_neighbor_ratio="")
        if choices:
            valid,method,data,summary,split=max(choices,key=lambda item:item[0])
            counts=Counter(kind for _,_,kind in split.values())
            end_gap=round(float(circular_distance(data[1][0],data[len(rows)][0])),4) if 1 in data and len(rows) in data else ""
            log.update(summary,pose_probe=method,first_last_angle_gap_deg=end_gap,modeling=counts["modeling"],
                       holdout=counts["holdout"],holdout_buffer=counts["excluded_holdout_buffer"],
                       unassigned=len(rows)-valid,status="geometry_split_ready")
        else:
            data,split={},{}
            log["status"]=" | ".join(failures)
        audit.append(log)
        for row in rows:
            n=order[row["view_id"]]
            azimuth,axis_error,center_error,center_azimuth=data.get(n,("","","",""))
            sector,near,kind=split.get(n,("","","unassigned_pose_unverified"))
            output.append(dict(row,azimuth_group=sector,near_duplicate_group=near,split=kind,capture_order=n,
                               relative_azimuth_deg=round(azimuth,6) if azimuth!="" else "",axis_error_deg=axis_error,
                               relative_center_azimuth_deg=round(center_azimuth,6) if center_azimuth!="" else "",
                               center_angle_error_deg=center_error,pose_probe=log["pose_probe"]))
        print(scan,log["status"],log["modeling"],log["holdout"],log["unassigned"],flush=True)
    write_csv(args.output/"views.csv",output[0].keys(),output)
    write_csv(args.output/"view_geometry_summary.csv",audit[0].keys(),audit)


if __name__=="__main__":
    main()
