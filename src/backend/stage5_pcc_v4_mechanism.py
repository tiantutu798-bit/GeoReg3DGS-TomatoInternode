"""Analytic development and independently specified coordinate E6 scenes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from stage5_pcc_v4_centerline import Axis, evaluate_pair, measure, roi_radius
from stage5_pcc_v4_prediction import csv_save, dump, load
from stage5_pcc_bfs_preflight import digest
from stage5_pcc_mechanism import generate, identity_controls, identity_route
from stage5_pcc_synthetic import Prototype, sections
from stage5_pcc_v4_treeqsm_adapter import METRICS, METHOD, pair_result, run_day, verify


def analytic_curve(u, length, bend, twist=0.):
    u = np.asarray(u)
    rate = np.hypot(bend, twist)
    if rate == 0:
        return np.c_[np.zeros((len(u), 2)), length*u]
    radius = length*bend/rate**2
    axial = length*twist/rate
    raw = np.c_[radius*(1.-np.cos(rate*u)), axial*u, radius*np.sin(rate*u)]
    rot = Rotation.from_rotvec([-np.arctan2(twist, bend), 0., 0.])
    return rot.apply(raw)


def analytic_truth(settings, interval):
    pos = analytic_curve(interval,*settings)
    arc = settings[0]*(interval[1]-interval[0])  # exact integral of constant speed
    chord = float(np.linalg.norm(pos[1]-pos[0]))
    return dict(S_mm=arc,D_mm=chord,Q_mm=arc-chord)


def new_tube(setting, shape, seed):
    length,bend,twist=setting
    rng=np.random.default_rng(seed)
    u0=np.linspace(0.,1.,181)
    if shape.get("nonuniform"):
        u0 = u0 ** shape["nonuniform"]
    if shape.get("stride"):
        u0 = u0[::shape["stride"]]
        u0[-1]=1.
    for lo,hi in shape.get("gaps",[]):
        u0=u0[(u0 < lo)|(u0 > hi)]
    u=np.repeat(u0,20)
    azimuth=rng.uniform(0.,2*np.pi,len(u))
    biased=rng.uniform(size=len(u)) < shape.get("azimuth_bias",0.)
    azimuth[biased]=rng.normal(.4,.38,biased.sum())
    center=analytic_curve(u,*setting)
    tangent=analytic_curve(u+1e-5,*setting)-analytic_curve(u-1e-5,*setting)
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    normal=np.cross(tangent,[0.,1.,0.])
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    second=np.cross(tangent,normal)
    radius=shape.get("radius_mm",1.32)+rng.normal(0.,shape.get("noise_mm",.027),len(u))
    ellipse=shape.get("ellipse",1.)
    points=center+normal*(radius*np.cos(azimuth))[:,None]+ellipse*second*(radius*np.sin(azimuth))[:,None]
    tips=analytic_curve([0.,1.],*setting)
    if "rotate" in shape:
        rot=Rotation.from_euler("xyz",shape["rotate"],degrees=True)
        points,tips=rot.apply(points)+shape["translate"],rot.apply(tips)+shape["translate"]
    return points,tips


def observed_input(points,tips,cfg):
    coarse=Prototype(stations=13,minimum_points=14,minimum_sectors=4)
    rows=sections(points,tips,coarse,balanced=True)
    guide=[row["center_mm"] for row in rows if row["supported"]]
    axis=Axis(np.vstack((tips[0],np.asarray(guide).reshape(-1,3),tips[1])))
    initial, where=axis.crop(points,float(roi_radius(1.7,cfg["support"])))
    distances=np.linalg.norm(points[initial]-axis.curve(where),axis=1)
    prior=float(np.quantile(distances,.70))
    chosen,u=axis.crop(points,float(roi_radius(prior,cfg["support"])))
    return axis,points[chosen],u,np.full(len(chosen),255,dtype=np.uint16),prior


def differences(method, result, settings):
    status=result["status"]
    full=[analytic_truth(spec,[0.,1.]) for spec in settings]
    delta={key:full[1][key]-full[0][key] for key in METRICS}
    row=dict(method=method,status=status,reason=result["reason"],arc_is_chord_proxy=method=="endpoints_chord",
             **{"true_delta_"+k:v for k,v in delta.items()})
    if status=="full" or status=="local_only":
        local=status=="local_only"
        prefix="local_" if local else ""
        interval=result["u_interval"]
        truth=[analytic_truth(spec,interval) for spec in settings]
        row.update(u0=interval[0],u1=interval[1])
        for key,val in result["delta"].items():
            true=truth[1][key]-truth[0][key]
            row.update({f"{prefix}delta_{key}":val,f"true_{prefix}delta_{key}":true,
                        f"signed_error_{prefix}delta_{key}":val-true})
            if local:
                row.update({f"true_local_{key}_day1":truth[0][key],f"true_local_{key}_day2":truth[1][key]})
        if "S_mm" in result["delta"]:
            true_S=truth[1]["S_mm"]-truth[0]["S_mm"]
            if abs(true_S)>1e-7:
                ratio=result["delta"]["S_mm"]/true_S
                row.update(relative_delta_S_amplitude_error=ratio-1.,amplitude_compression=1.-ratio)
    return row


def development_specs():
    base=(32.,.25)
    entries=[
      ("zero_change",base,{},""), ("extension",(37.,.25),{},""), ("pure_bending",(32.,.8),{},""),
      ("extension_and_bending",(36.,.8),{},""), ("rigid_motion",base,{"pose":True},""),
      ("nonuniform_azimuth",base,{"angular_bias":True},""),
      ("partial_occlusion",base,{"gap":(.36,.64)},""), ("severe_occlusion",base,{"gap":(.11,.89)},""),
      ("nonuniform_axial_sampling",base,{},"variable_axial_density"),
      ("eccentric_shape_and_noise",base,{},"elliptical_cross_sections"),
      ("asymmetric_support",base,{"gap":(.12,.45)},"coarse_pitch"),
      ("extension_with_coarser_sampling",(37.,.25),{},"coarse_pitch")]
    return [dict(scenario=name,settings=[base,after],options=options,extra=extra,
      day_seeds=[(7250 if i<8 else 28106-16)+2*i,(7251 if i<8 else 28107-16)+2*i],
      replicate_seed=None) for i,(name,after,options,extra) in enumerate(entries)]


def formals(contract):
    return [dict(scenario=spec["name"],settings=spec["settings"],shapes=spec["shapes"],
         replicate_seed=seed,day_seeds=[seed,later])
        for spec in contract["coordinate_scenarios"] for seed,later in zip(spec["seeds"],spec["day2_seeds"])]


def chord_pair(inputs):
    daily=[dict(D_mm=float(np.linalg.norm(values[1][1]-values[1][0])),endpoints_mm=values[1].tolist())
           for values in inputs]
    for row in daily:
        row.update(S_mm=row["D_mm"],Q_mm=0.,arc_is_chord_proxy=True)
    return dict(status="full",reason="",u_interval=[0.,1.],daily=daily,
                delta={key:daily[1][key]-daily[0][key] for key in METRICS})


def rigid_numerics(cfg):
    u=np.linspace(0.,1.,17)[1:-1]
    tips=np.array([[0.,0.,0.],[0.,0.,28.]])
    centers=np.c_[2*np.sin(np.pi*u),np.zeros(len(u)),28*u]
    rot=Rotation.from_euler("xyz",[29.,12.,27.],degrees=True)
    a=measure("PCC",u,centers,tips,4,1/16,cfg)
    b=measure("PCC",u,rot.apply(centers)+[17.,11.,-5.],rot.apply(tips)+[17.,11.,-5.],4,1/16,cfg)
    return abs(a["S_mm"]-b["S_mm"])


def formal_identity(seed,cfg):
    from stage5_pcc_mechanism import identity_route
    test=import_module("21_ita_synthetic_checks_v7_3")
    a,b,c="2025-02-02","2025-02-06","2025-02-11"
    rng=np.random.default_rng(seed)
    heights=np.array([7.,19.,34.,52.,66.])+rng.uniform(-.8,.8,5)
    angles=(np.array([18.,147.,284.,66.,200.])+rng.uniform(-7.,7.,5))%360
    first=test.build(heights.tolist(),angles.tolist())
    h=np.insert(heights,2,(heights[1]+heights[2])/2).tolist()
    az=np.insert(angles,2,(angles[1]+angles[2])/2).tolist()
    weak=test.build(h,az,weak=(2,))
    masked=test.seq.withhold_adjacent(first,"e2")
    recovered=test.build(heights[1:].tolist(),angles[1:].tolist(),shift=-15.5,yaw=32.,low=16.,top=72.)
    comparisons=[("correct_identity",b,"e2",{a:first,b:first},"e2",True),
      ("weak_neighbor",b,"e1",{a:first,b:weak},"bypass:n1:n3",False),
      ("omission",b,"e2",{a:first,b:masked,c:recovered},None,False),
      ("reappearance",c,"e2",{a:first,b:masked,c:recovered},"e1",False)]
    settings=((30.9,.34,.23),(32.8,.4,.2))
    points=[new_tube(x,{},seed+i+6000) for i,x in enumerate(settings)]
    results=[]
    for label,end,source,scans,target,want in comparisons:
        seq=test.seq.sequence(dict(dates=list(scans),scans=scans),"ITA-Full")
        route=identity_route(seq,scans,a,end,source)
        if label=="reappearance":
            recovered_ok=any(r["persistent_internode_id"]==f"PE:{a}:e2" and r["edge"]=="e1"
                and r["state"]=="recovered" for r in seq["edge_tracks"] if r["date"]==c)
            route["recovered"]=recovered_ok
            route["eligible"]=False
            route["route"]="gap_recovery_outside_adjacent_date_measurement"
        output=dict(status="rejected",reason=route["route"],daily=[],delta={})
        if route["eligible"]:
            _,out=evaluate_pair([observed_input(p,t,cfg)[:4] for p,t in points],cfg)
            output=out["PCC"]
        results.append(dict(case=label,seed=seed,expected_eligible=want,true_target=target,**route,
            measurement=output,wrong_identity_full=bool(output["status"]=="full" and (not want or route["selected"]!=target))))
    return results


def gate(row, limits, formal):
    if row["method"]!="PCC":
        return None
    scene=row["scenario"]
    if scene=="severe_occlusion":
        return row["status"]=="rejected" and row["reason"]=="insufficient_continuous_support"
    if scene=="partial_occlusion":
        return row["status"]=="local_only" and row["u1"]-row["u0"] >= .30 and all(
            f"signed_error_local_delta_{k}" in row for k in METRICS)
    if scene=="asymmetric_support":
        if row["status"]=="rejected":
            return row["reason"]=="insufficient_continuous_support"
        return row["status"]=="local_only" and all(f"signed_error_local_delta_{k}" in row for k in METRICS)
    if not formal and scene in ("nonuniform_axial_sampling","extension_with_coarser_sampling"):
        if row["status"]=="local_only":
            return all(f"signed_error_local_delta_{k}" in row for k in METRICS) and abs(
                row["signed_error_local_delta_S_mm"]) <= limits["stress_and_render_delta_S_mm"]
    if row["status"]!="full":
        return False
    stress=scene in ("nonuniform_azimuth","nonuniform_axial_sampling","eccentric_shape_and_noise","extension_with_coarser_sampling")
    if abs(row["signed_error_delta_S_mm"]) > limits["stress_and_render_delta_S_mm" if stress else "coordinate_delta_S_mm"]:
        return False
    if not stress and abs(row["signed_error_delta_Q_mm"]) > limits["coordinate_delta_Q_mm"]:
        return False
    if scene=="pure_bending" and row["true_delta_D_mm"] >= 0:
        return False
    return abs(row.get("relative_delta_S_amplitude_error",0.)) <= limits["relative_extension_error"]


def aggregate(rows):
    groups={}
    for row in rows:
        groups.setdefault((row["scenario"],row["method"]),[]).append(row)
    output=[]
    for (scene,method), group in groups.items():
        item=dict(scenario=scene,method=method,replicates=len(group),
            **{label:sum(r["status"]==label for r in group) for label in ("full","local_only","rejected")})
        for key in (*METRICS,"local_S_mm","local_D_mm","local_Q_mm"):
            named="signed_error_"+("local_delta_"+key[6:] if key.startswith("local_") else "delta_"+key)
            error=np.array([r[named] for r in group if named in r])
            if len(error):
                item.update({f"n_{key}":len(error),f"bias_{key}":float(error.mean()),
                  f"SD_{key}":float(error.std(ddof=1)) if len(error)>1 else None,
                  f"MAE_{key}":float(abs(error).mean()),f"RMSE_{key}":float(np.sqrt((error**2).mean()))})
        compression=[r["amplitude_compression"] for r in group if "amplitude_compression" in r]
        if compression:
            item.update(amplitude_compression_mean=float(np.mean(compression)),
                        amplitude_compression_sd=float(np.std(compression,ddof=1)) if len(compression)>1 else None)
        output.append(item)
    return output


def run(out,cfg,config_path,contract=None,workers=6,skip_tree=False):
    verify(cfg["treeqsm"])
    out.mkdir(parents=True,exist_ok=False)
    tqs=out/"treeqsm"
    tqs.mkdir()
    tasks=formals(contract) if contract else development_specs()
    rows,records,scans,curves,prepared=[],[],[],[],[]
    for task in tasks:
        setting=task["settings"]
        seeds=task["day_seeds"]
        if contract:
            raw=[new_tube(x,shape,seed) for x,shape,seed in zip(setting,task["shapes"],seeds)]
        else:
            raw=[generate(setting[0],seeds[0],{},"")[:2],generate(setting[1],seeds[1],task["options"],task["extra"])[:2]]
        inputs=[observed_input(pts,tips,cfg) for pts,tips in raw]
        label=dict(scenario=task["scenario"],replicate_seed=task["replicate_seed"],seed_day1=seeds[0],seed_day2=seeds[1])
        profiles, methods=evaluate_pair([x[:4] for x in inputs],cfg)
        methods["endpoints_chord"]=chord_pair(raw)
        for method, days in profiles.items():
            for day, (_,sections,step) in enumerate(days,1):
                scans.extend(dict(**label,method=method,day=day,normalized_spacing=step,**s) for s in sections)
        key=f"{task['scenario']}_{seeds[0]}"
        prepared.append((task,label,methods,key,inputs,raw))
    def tree_job(job):
        key,day,values,tips=job
        axis,pts,u,bits,r0=values
        return run_day(tqs/f"{key}_day{day}",f"{key}:d{day}",pts,tips,r0,u,axis.length,cfg["treeqsm"])
    jobs=[(key,day,values,raw[day-1][1]) for _,_,_,key,inputs,raw in prepared for day,values in enumerate(inputs,1)]
    if not skip_tree:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tree=list(pool.map(tree_job,jobs))
    limits=cfg["synthesis"]["formal_thresholds"]
    for i,(task,label,methods,_,_,_) in enumerate(prepared):
        if not skip_tree:
            methods[METHOD]=pair_result(tree[2*i:2*i+2])
        records.append(dict(**label,scenario_parameters=task,outputs=methods))
        for method,res in methods.items():
            row=dict(**label,**differences(method,res,task["settings"]))
            row["gate_pass"]=gate(row,limits,bool(contract))
            rows.append(row)
            curves.extend(dict(**label,method=method,day=day,u_interval=res["u_interval"],
                **{k:v for k,v in result.items() if k!="models"}) for day,result in enumerate(res["daily"],1))
    if contract:
        ids=[row for seed in contract["identity_seeds"] for row in formal_identity(seed,cfg)]
        identity_ok=all(r["eligible"]==r["expected_eligible"] and not r["wrong_identity_full"] and
            (r["measurement"]["status"]=="full" if r["expected_eligible"] else True) and
            (r.get("recovered") is True if r["case"]=="reappearance" else True) for r in ids)
    else:
        ids=identity_controls()
        identity_ok=all(r["eligible"]==r["expected_eligible"] and
            (r["selected"]==r["true_target"] if r["expected_eligible"] else True) and
            (r.get("recovered") is True if r["case"]=="reappearance" else True) for r in ids)
    rigid=rigid_numerics(cfg)
    controls=dict(rigid_integral_error_mm=rigid,rigid_integral_pass=rigid<=cfg["numerical_tolerance"]["rigid_mm"],
        identity_gate=identity_ok,scene_gates=all(r["gate_pass"] is not False for r in rows),
        official_tqsm_executed=not skip_tree and len(tree)==len(jobs) and
            all(len(row["models"])==cfg["treeqsm"]["model_count"] for row in tree),
        official_tree_runtime_errors=sum(m["status"]=="treeqsm_runtime_failure" for d in tree for m in d["models"]) if not skip_tree else None)
    csv_save(out/"mechanism_results.csv",rows)
    csv_save(out/"mechanism_summary.csv",aggregate(rows))
    csv_save(out/"sections.csv",scans)
    csv_save(out/"centerlines.csv",curves)
    csv_save(out/"identity_controls.csv",[{k:v for k,v in row.items() if k!="measurement"} for row in ids])
    dump(out/"mechanism_run.json",dict(formal_E6=bool(contract),source_sha256=digest(config_path),controls=controls,
                                      identities=ids,scenes=records))
    for row in rows:
        if row["method"]=="PCC":
            print(row["scenario"],row["replicate_seed"],row["status"],row.get("signed_error_delta_S_mm"),row["gate_pass"],flush=True)
    print(controls,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("configuration",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--contract",type=Path)
    p.add_argument("--skip-tree",action="store_true")
    a=p.parse_args()
    run(a.output,load(a.configuration),a.configuration,load(a.contract) if a.contract else None,skip_tree=a.skip_tree)
