"""Measure the six PCC arms on fixed multi-plant ITA prediction endpoints."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date as Date
import json
from pathlib import Path
import struct

import numpy as np
from plyfile import PlyData

from stage5_pcc_b2_projection_probe import project
from stage5_pcc_v4_centerline import Axis, camera_counts, evaluate_pair, roi_radius
from stage5_pcc_v4_prediction import collect, csv_save, dump, frozen_inputs, load, rows_csv
from stage5_pcc_v4_statistics import azimuth, paired
from stage5_pcc_v4_treeqsm_adapter import METHOD, prediction_treeqsm
from stage6_v3_execution import BATCH, FOLDS, LOG, ROOT, SAM, digest, job, read, save, stamp
from stage6_v3_fold_tuning import checked_cache, plant_rows


CONFIG = ROOT / "configs/stage5_pcc_preregistration_20261207_v4.json"
ARCHIVED_PREDICTION_CONFIG = ROOT / "configs/stage5_pcc_preregistration_20261206_v2.json"
PREFLIGHT = ROOT / "logs/20261206_stage5_pcc_formal_v1/preflight_replay"
ARCHIVE = ROOT / "results/28/20261207_stage5_pcc_formal_v4/source_prediction_v2/full_BFS"
OUT = ROOT / "results/37" / BATCH
REGRESSION = LOG / "pcc_bfs_55_regression_v3.json"


def b1_view_map(day, scan, hashes):
    pose_path, cal_path = (ROOT / scan[key] for key in ("poses", "calibration"))
    poses = {row["image"]: np.array(row["world_to_camera"])
             for row in load(pose_path)["images"] if row["split"] == "modeling"}
    cal = load(cal_path)
    rotation, shift = np.array(cal["rotation"]), np.array(cal["translation_mm"])
    scale = cal["scale_mm_per_sfm_unit"]
    positions = {}
    for file in sorted((ROOT / scan["mvs"]).glob("depth*.dmap")):
        with file.open("rb") as stream:
            if stream.read(2) != b"DR":
                raise ValueError(f"Invalid OpenMVS depth header {file}")
            stream.seek(28)
            size, = struct.unpack("<H", stream.read(2))
            image = Path(stream.read(size).decode()).name
            count, view_id = struct.unpack("<II", stream.read(8))
        if int(file.stem.removeprefix("depth")) != view_id or not count or view_id in positions:
            raise ValueError(f"Unexpected OpenMVS view ID {file}")
        if image not in poses:
            continue
        pose = poses[image]
        xyz = -pose[:, :3].T @ pose[:, 3]
        positions[view_id] = (image, scale * (rotation @ xyz) + shift)
        stat = file.stat()
        hashes[str(file.relative_to(ROOT))] = dict(header_id=view_id, image=image,
                                                  bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    return positions


def azimuth_bit(position):
    theta = np.arctan2(position[1], position[0]) % (2 * np.pi)
    return 1 << min(7, int(np.rad2deg(theta)/45.))


def b1_support(scan, vertex, day, crops, hashes):
    mapping = b1_view_map(day, scan, hashes)
    for sample, (axis, _, index, _) in crops.items():
        tips = axis.points[[0, -1]]
        by_view = {identifier: azimuth_bit(position-tips.mean(axis=0))
                   for identifier, (_, position) in mapping.items()}
        bits, unknown = np.zeros(len(index), dtype=np.uint16), set()
        for i, (ids, weights) in enumerate(zip(vertex["view_indices"][index], vertex["view_weights"][index])):
            if len(ids) != len(weights):
                raise ValueError("OpenMVS indices and weights differ in length")
            for key, weight in zip(ids, weights):
                if weight > 0:
                    bits[i] |= by_view.get(int(key), 0)
                    if key not in by_view:
                        unknown.add(int(key))
        yield sample, bits, dict(sample=sample, date=day, provenance="OpenMVS_positive_fusion_weight",
                                 mapped_modeling_views=len(mapping), unmapped_crop_view_ids=sorted(unknown))


def b2_support(daily, day, crops, hashes):
    cloud = daily["B2", day]
    summary_path = (ROOT / cloud["surface"]).with_name("surface_summary.json")
    metric = ROOT / cloud["metric"]
    initial = metric / "initialization.npz"
    metadata = load(summary_path)
    path = (ROOT / cloud["renders"]).resolve()
    path.relative_to(ROOT / "results/13")
    files = sorted(path.glob("*.npz"))
    if not files:
        raise ValueError(f"No frozen modeling render cache {day}")

    def hash_input(path):
        hashes[str(path.relative_to(ROOT))] = digest(path)

    for source in (summary_path, initial):
        hash_input(source)
    with np.load(initial) as data:
        origin = data["center_mm"]
    points = np.concatenate([values[1] for values in crops.values()]) - origin
    support = np.zeros((len(files), len(points)), dtype=bool)
    camera = np.empty((len(files), 3))
    for i, render in enumerate(files):
        training = metric / "training_views" / render.name
        for source in (training, render):
            hash_input(source)
        with np.load(training) as data:
            pose = data["view"]
        camera[i] = -pose[:3, :3].T @ pose[:3, 3] + origin
        support[i] = project(points, np.zeros(3), training, render, metadata["min_alpha"])[0]
    start = 0
    for sample, (axis, roi, _, _) in crops.items():
        size = len(roi)
        bits = np.zeros(size, dtype=np.uint16)
        for i, position in enumerate(camera):
            bits[support[i, start:start + size]] |= azimuth_bit(position - axis.points.mean(axis=0))
        start += size
        yield sample, bits, dict(sample=sample, date=day, provenance="frozen_B2_alpha_mask_depth_replay",
                                 mapped_modeling_views=len(files), unmapped_crop_view_ids=[])


def inputs(samples, daily, graphs, config, manifest):
    grouped=defaultdict(dict)
    for row in samples:
        for i,side in enumerate(("from","to"),1):
            order=int(row.get(f"axis_order_{side}",0))
            tips=np.array([json.loads(row[f"{end}_t{i}_xyz_mm"]) for end in ("lower","upper")])
            grouped[row["branch"],row[f"date_{side}"],order][row["sample"]]=tips
    measured,audit,hashes,rejected=defaultdict(dict),[],{},{}
    for (branch,day,order),rows in grouped.items():
        scan=daily[branch,day]
        graph=graphs[branch]["scans"][day]
        sign=graph["board_plant_side_z_sign"]
        source_sections=scan.get("secondary") if order else scan["sections"]
        if not source_sections:
            rejected.update({sample:"no_supported_secondary_axis" for sample in rows})
            continue
        for rel in (scan["surface"],scan["calibration"],scan["poses"],source_sections):
            path=ROOT/rel
            actual=digest(path)
            expected=manifest.get(str(path.relative_to(ROOT)),actual)
            if actual!=expected:
                raise ValueError(f"PCC frozen input digest mismatch: {rel}")
            hashes[str(path.relative_to(ROOT))]=actual
        vertex=PlyData.read(ROOT/scan["surface"])["vertex"].data
        points=np.column_stack([vertex[k] for k in "xyz"])
        with (ROOT/source_sections).open(newline="") as file:
            prior=np.array([[float(r[k]) for k in ("x","y","height_mm","radius_mm")]
                            for r in csv.DictReader(file) if r["radius_mm"] and float(r["radius_mm"])>0])
        if not len(prior) or not np.isfinite(prior).all():
            rejected.update({sample:"no_supported_radius_profile" for sample in rows})
            continue
        stem=prior[:,:3] if order else np.asarray(graph["stem"])
        try:
            base_axis=Axis(stem)
        except (ValueError,IndexError):
            rejected.update({sample:"invalid_axis" for sample in rows})
            continue
        knots,labels=np.unique(base_axis.locate(prior[:,:3])[0],return_inverse=True)
        radii=np.array([np.median(prior[labels==i,3]) for i in range(len(knots))])
        crops={}
        for sample,tips in rows.items():
            try:
                if not np.isin(sign,(-1,1)) or np.any(tips[:,2]*sign<=0.):
                    raise ValueError("board_side_invalid")
                axis=base_axis.internode(tips,(knots,radii))
                local=lambda station:roi_radius(axis.radius_prior(station),config["support"])
                index,u=axis.crop(points,float(local(np.linspace(0.,1.,33)).max()),local)
                crops[sample]=axis,points[index].astype(float),index,u
            except ValueError as error:
                rejected[sample]=str(error)
        if not crops:
            continue
        if branch=="B1" and not {"view_indices","view_weights"}.issubset(vertex.dtype.names):
            rejected.update({sample:"no_OpenMVS_vertex_view_provenance" for sample in crops})
            continue
        support=b1_support(scan,vertex,day,crops,hashes) if branch=="B1" else b2_support(daily,day,crops,hashes)
        for sample,bits,info in support:
            axis,roi,_,u=crops[sample]
            info.update(branch=branch,axis_order=order,pts=len(roi),
                        points_two_camera_sectors=int((camera_counts(bits)>=2).sum()),axis_length_mm=axis.length,
                        observed_z_sign=sign,radius_source=source_sections,local_r0_mm=axis.radius_prior([0.,.5,1.]).tolist(),
                        endpoint_to_initial_axis_mm=base_axis.locate(axis.points[[0,-1]])[1].tolist(),
                        left_1mm_points=int(np.sum(u*axis.length<=1.)),right_1mm_points=int(np.sum((1-u)*axis.length<=1.)))
            audit.append(info)
            measured[sample][day]=axis,roi,u,bits
    return measured,audit,hashes,rejected


def measure(selected, daily, graphs, manifest, out, scope):
    config=read(CONFIG)
    measured,audit,hashes,rejected=inputs(selected,daily,graphs,config,manifest)
    out.mkdir(parents=True)
    sections,centerlines,diffs,index=[],[],[],[]
    for i,row in enumerate(selected):
        tag={key:row[key] for key in ("sample","branch","date_from","date_to","persistent_internode_id")}
        dt=int(row["dt_days"])
        diffs.append(dict(**tag,method="endpoints_chord",status="full",dt_days=dt,delta_D_mm=float(row["delta_D_mm"]),
                          delta_D_mm_per_day=float(row["delta_D_mm_per_day"])))
        matrices=measured[row["sample"]]
        dates=[row["date_from"],row["date_to"]]
        if len(matrices)!=2:
            for method in ("independent_spline","azimuth_balanced_only","MST_sections","PCC"):
                diffs.append(dict(**tag,method=method,status="rejected",reason=rejected.get(row["sample"],"invalid_axis")))
            continue
        values=[matrices[day] for day in dates]
        for day,(axis,pts,u,bits) in zip(dates,values):
            name=f"sample_{i:03d}_{day}.npz"
            np.savez_compressed(out/name,surface_mm=pts,endpoints_mm=axis.points[[0,-1]],u=u,
                                camera_bits=bits,axis_points=axis.points,r0_mm=axis.radius_prior(.5))
            index.append(dict(**tag,date=day,file=name,sha256=digest(out/name)))
        profiles,methods=evaluate_pair(values,config)
        for method,data in profiles.items():
            for day,(_,profile,spacing) in zip(dates,data):
                sections.extend(dict(**tag,method=method,date=day,normalized_spacing=spacing,**rec) for rec in profile)
        for method,result in methods.items():
            status={k:v for k,v in result.items() if k not in ("daily","delta")}
            delta=result.get("delta",{})
            diffs.append(dict(**tag,method=method,dt_days=dt,**status,**{f"delta_{k}":v for k,v in delta.items()},
                              **{f"delta_{k}_per_day":v/dt for k,v in delta.items()}))
            centerlines.extend(dict(**tag,method=method,date=day,u_interval=status["u_interval"],**line)
                               for day,line in zip(dates,result["daily"]))
    tags=("sample","branch","date_from","date_to","persistent_internode_id","method")
    csv_save(out/"sections.csv",sections,(*tags,"date","status"))
    csv_save(out/"centerlines.csv",centerlines,(*tags,"date","S_mm","D_mm","Q_mm"))
    csv_save(out/"growth_differences.csv",diffs,(*tags,"status","delta_D_mm","delta_S_mm","delta_Q_mm"))
    dump(out/"pilot_input_audit.json",dict(scope=scope,selected=selected,input_sha256=hashes,
         preregistration_sha256=digest(CONFIG),surface_observations=audit,treeqsm_inputs=index))
    prediction_treeqsm(out,config,workers=1)
    diffs=rows_csv(out/"growth_differences.csv")
    expected={"endpoints_chord","independent_spline","azimuth_balanced_only","MST_sections","PCC",METHOD}
    if len(diffs)!=len(selected)*len(expected) or any(set(r["method"] for r in diffs if r["sample"]==key)!=expected
            for key in {r["sample"] for r in selected}):
        raise RuntimeError("Incomplete PCC method grid")
    azimuth(out,rows_csv(out/"sections.csv"),diffs)
    paired(out,diffs)
    return diffs


def regression(out):
    from run_bfs_phase2_v7 import paths as frozen_bfs_paths
    cfg=read(CONFIG)
    inherited=read(ARCHIVED_PREDICTION_CONFIG)
    if (digest(ARCHIVED_PREDICTION_CONFIG)!=read(ARCHIVE/"pilot_input_audit.json")["preregistration_sha256"] or
            any(cfg[k]!=inherited[k] for k in ("support","treeqsm","scale","numerical_tolerance","windows"))):
        raise RuntimeError("The v4 frozen PCC core differs from the archived BFS prediction settings")
    if digest(PREFLIGHT/"bfs_input_manifest.json")!=cfg["input_sha256"]["实验/logs/20261206_stage5_pcc_formal_v1/preflight_replay/bfs_input_manifest.json"]:
        raise RuntimeError("BFS regression input changed")
    daily,graphs,manifest,_=frozen_inputs(PREFLIGHT)
    for (branch,date),row in daily.items():
        row["mvs"]=str(frozen_bfs_paths(date[5:])["mvs"])
        row["metric"]=str((ROOT/daily["B1",date]["surface"]).parent)
        if branch=="B2":
            row["renders"]=str(Path(read((ROOT/row["surface"]).with_name("surface_summary.json"))["render_source"])/"modeling_renders")
    selected,_=collect(PREFLIGHT,cfg,expand=True)
    if len(selected)!=55:
        raise RuntimeError("The BFS regression no longer has 55 frozen prediction pairs")
    observed=measure(selected,daily,graphs,manifest["files_sha256"],out,"frozen BFS prediction-side regression")
    truth=rows_csv(ARCHIVE/"growth_differences.csv")
    expected={(r["sample"],r["method"]):r for r in truth}
    maxima={k:0. for k in ("delta_D_mm","delta_S_mm","delta_Q_mm")}
    mismatches=[]
    for row in observed:
        key=row["sample"],row["method"]
        old=expected[key]
        if row["status"]!=old["status"]:
            mismatches.append([*key,"status"])
        for k in maxima:
            a,b=row.get(k,""),old.get(k,"")
            if bool(a)!=bool(b):
                mismatches.append([*key,k])
            elif a:
                maxima[k]=max(maxima[k],abs(float(a)-float(b)))
    passed=len(expected)==len(observed)==330 and not mismatches and not any(maxima.values())
    saved=REGRESSION if passed else out/"verification_failed.json"
    save(saved,dict(at=stamp(),passed=passed,case_count=55,arm_rows=len(observed),errors_mm=maxima,
         mismatches=mismatches,archive_sha256=digest(ARCHIVE/"growth_differences.csv"),
         code_sha256=digest(__file__)),seal=True)
    if not passed:
        raise RuntimeError(f"E7 BFS regression failed: {maxima}, {len(mismatches)} mismatches")


def prediction_rows(plant, fold, detail):
    graph=read(detail["candidates"])
    links=rows_csv(Path(detail["methods"]["ITA-Full"]["edges"]))
    identities={(r["date"],r["edge"]):r["persistent_internode_id"] for r in rows_csv(Path(detail["ITA_Full_internodes"]))}
    result=[]
    for row in links:
        if not row["target_edge"]:
            continue
        a,b=row["date_from"],row["date_to"]
        source,target=row["source_edge"],row["target_edge"]
        sides=[next(e for e in graph["scans"][date]["edges"] if e["id"]==name) for date,name in ((a,source),(b,target))]
        if any(e["type"]!="adjacent" for e in sides):
            continue
        identity=identities.get((a,source))
        if not identity or identities.get((b,target))!=identity:
            raise ValueError("ITA-Full edge output and persistent identity disagree")
        branch=graph["backend"]
        delta=sides[1]["chord_mm"]-sides[0]["chord_mm"]
        step=(Date.fromisoformat(b)-Date.fromisoformat(a)).days
        values=dict(sample=f"{plant}:{branch}:{a}:{b}:{identity}",branch=branch,plant=plant,fold=fold,
                    date_from=a,date_to=b,persistent_internode_id=identity,source_edge=source,target_edge=target,
                    dt_days=step,delta_D_mm=delta,delta_D_mm_per_day=delta/step)
        for i,(date,edge,side) in enumerate(zip((a,b),sides,("from","to")),1):
            nodes={n["id"]:n for n in graph["scans"][date]["nodes"]}
            values[f"axis_order_{side}"]=nodes[edge["upper"]]["axis_order"]
            for end in ("lower","upper"):
                values[f"{end}_t{i}_xyz_mm"]=json.dumps(nodes[edge[end]]["xyz"])
        result.append(values)
    return result,graph


def plant_predictions(plant, fold, associations, target):
    cache=checked_cache()
    if not read(REGRESSION)["passed"]:
        raise RuntimeError("Generic PCC must reproduce old BFS predictions before testing")
    series=plant_rows(cache,plant)
    reference=read(associations)
    grouped,graphs,selected={}, {}, []
    for backend,item in reference.items():
        rows,graph=prediction_rows(plant,fold,item)
        selected.extend(rows)
        graphs[backend]=graph
        for date,info in graph["scans"].items():
            row=series[date]
            root=ROOT/info["input_directory"]
            secondary=root/"secondary_axis.csv"
            grouped[backend,date]=dict(surface=info["surface"],poses=info["poses"],calibration=info["calibration"],
                 sections=str(root/"sections.csv"),secondary=str(secondary) if secondary.is_file() else None,
                 mvs=row["mvs"],metric=row["metric"],renders=row["gaussian_renders"])
    rows=measure(selected,grouped,graphs,{},target,"ITA-Full predicted same endpoints; no reference read")
    save(target/"prediction_summary.json",dict(plant=plant,fold=fold,samples=len(selected),rows=len(rows),
         scopes=Counter(r["branch"] for r in selected),association_sha256=digest(associations)),seal=True)


def check():
    if REGRESSION.is_file():
        gate=read(REGRESSION)
        if not gate["passed"] or gate["code_sha256"]!=digest(__file__):
            raise RuntimeError("The PCC regression result does not bind to the active predictor")
        return
    for attempt in range(1,20):
        tag=f"_{attempt:02}"
        regression_folder=LOG/("pcc_bfs_55_regression"+tag)
        if not regression_folder.exists():
            break
    else:
        raise RuntimeError("No free PCC regression attempt path")
    job("E7_BFS_55_regression"+tag,SAM,Path(__file__).name,("regression",regression_folder),writes=[regression_folder,REGRESSION])


def run():
    check()
    OUT.mkdir(parents=True)
    for fold,(_,_,plant) in FOLDS.items():
        source=ROOT/"results/35"/BATCH/fold/"associations.json"
        target=OUT/fold
        job(f"E7_{fold}_{plant}",SAM,Path(__file__).name,("plant",plant,fold,source,target),writes=[target])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    sub.add_parser("run")
    sub.add_parser("check")
    reg=sub.add_parser("regression")
    reg.add_argument("out",type=Path)
    plant=sub.add_parser("plant")
    plant.add_argument("plant")
    plant.add_argument("fold",choices=FOLDS)
    plant.add_argument("associations",type=Path)
    plant.add_argument("target",type=Path)
    args=cli.parse_args()
    if args.action=="run":
        run()
    elif args.action=="check":
        check()
    elif args.action=="regression":
        regression(args.out)
    else:
        plant_predictions(args.plant,args.fold,args.associations,args.target)

