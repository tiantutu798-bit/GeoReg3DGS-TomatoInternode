"""Render, train with sealed TJR v2.6, re-render, and measure an independent two-by-four matrix."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

from stage5_pcc_v4_centerline import Axis, evaluate_pair, roi_radius
from stage5_pcc_v4_prediction import csv_save, dump, load
from stage4_tjr_v1_1_gate25 import branch
from stage4_tjr_v1_2a_train import valid_axis
from stage4_tjr_v2_2_losses import axial_projection
from stage4_tjr_v2_6_train import train
from stage4_tjr_losses import render, project
from stage5_pcc_tjr_render_probe import tensor
from stage5_pcc_bfs_preflight import ROOT, digest
from stage5_pcc_bfs_pilot import azimuth_bit
from stage5_pcc_b2_projection_probe import project as backproject_test

TRUTH = ("S_mm", "D_mm", "Q_mm")
AXIL_VISIBLE = frozenset((1, 4))
WIDTH = HEIGHT = 128
ARMS = ("Unrefined-Init", "T3-Same-Identity", "T3-Neighbor-Mismatch", "Direct-Mismatch-Endpoint")
TRAIN_CONFIG=ROOT/"configs/stage4_tjr_v2_6_acceptance.json"
SEAL=ROOT/"results/27/20261206_stage4_tjr_bfs_v2_6_g4c_fix/final_sha256.json"


def inputs_from_seal():
    contract = load(SEAL)["files"]
    required = ["configs/stage4_tjr_v2_6_acceptance.json", "scripts/stage4_tjr_v2_6_train.py"]
    for name in required:
        if digest(ROOT/name) != contract[name]:
            raise RuntimeError("Frozen TJR source/specification hash mismatch: "+name)
    return load(TRAIN_CONFIG), {name:contract[name] for name in required}


def plant(z, spec, seed):
    rng = np.random.default_rng(seed)
    radius, tip, slope = (spec[k] for k in ("radius_mm","petiole_tip_mm","petiole_slope"))
    if tip-radius < 3.8-1e-12 or not .33 <= slope <= .44:
        raise ValueError("Fixture has an invalid external petiole extent or slope")
    theta, height = np.meshgrid(np.linspace(0.,2*np.pi,20,endpoint=False)+spec["stem_phase_rad"],
                                np.linspace(0.,spec["plant_height_mm"],64))
    stem = np.stack((radius*np.cos(theta),radius*np.sin(theta),height),axis=-1).reshape(-1,3)
    clusters = [stem]
    phi, sx = np.meshgrid(np.linspace(0.,2*np.pi,8,endpoint=False),np.linspace(radius+.10,tip,28))
    for pos in (z-3.,z,z+3.):
        tube = np.stack((sx,.22*np.cos(phi),pos+slope*(sx-radius)+.22*np.sin(phi)),axis=-1).reshape(224,3)
        clusters.append(tube+rng.normal(0.,.5*spec["petiole_noise_mm"],tube.shape))
    return np.vstack(clusters).astype(np.float32)


def parameters(xyz, spec):
    stem_size=20*64
    rgb=np.empty_like(xyz)
    rgb[:stem_size]=[.18,.45,.20]
    rgb[stem_size:]=[.70,.80,.22]
    colors=np.log(rgb/(1.-rgb))
    size=len(xyz)
    scales=np.empty((size,3),dtype=np.float32)
    scales[:stem_size]=np.log(.42)
    scales[stem_size:]=np.log(.28)
    return dict(means=tensor(xyz),colors=tensor(colors),quats=tensor(np.tile([1.,0.,0.,0.],(size,1))),
                log_scales=tensor(scales),logits=tensor(np.full(size,.85)))


def true_axil(spec, z):
    return np.array([spec["radius_mm"],0.,z])


def observations(model, folder, prefix, spec, condition):
    matrices, paths = [], []
    aim = np.array([0.,0.,spec["camera_height_mm"]])
    intrinsic = np.array([[250.,0.,64.],[0.,250.,64.],[0.,0.,1.]])
    for i in sorted(AXIL_VISIBLE) if condition=="stem_two_view_safety" else range(6):
        theta = i * np.pi / 3 + spec["camera_phase_rad"]
        elev = .08 if i % 2 == 0 else -.08
        location = aim + 65*np.array([np.cos(theta),np.sin(theta),elev])
        forward = (aim-location)/np.linalg.norm(aim-location)
        right = np.cross(forward,[0.,0.,1.])
        right /= np.linalg.norm(right)
        camera = np.eye(4)
        camera[:3,:3]=[right,np.cross(forward,right),forward]
        camera[:3,3]=-camera[:3,:3]@location
        with torch.no_grad():
            rgbd, alpha, _ = render(model,tensor(camera),tensor(intrinsic),WIDTH,HEIGHT,"b2")
        value, opacity = rgbd.cpu().numpy(), alpha.cpu().numpy()
        mask = opacity > .30
        patch = np.zeros(mask.shape, dtype=bool)
        if condition=="axil_occluded" and i not in AXIL_VISIBLE:
            mark,_=project(tensor(true_axil(spec,spec["target_mm"])),tensor(camera),tensor(intrinsic))
            x,y=mark.cpu().numpy()
            gy,gx=np.ogrid[:HEIGHT,:WIDTH]
            # Simulate a finite leaf patch centered at the attachment. The
            # far stem remains visible in all six modeling cameras.
            patch=((gy-y)/3.8)**2+((gx-x)/4.7)**2<=1.
            assert patch[int(round(y)),int(round(x))]
            mask &= ~patch
            value[patch]=0.
            opacity[patch]=0.
        path=folder/f"{prefix}_view_{i}.npz"
        np.savez_compressed(path,rgb=np.rint(value[...,:3].clip(0.,1.)*255).astype(np.uint8),
            mask=mask,z_mm=np.where(mask,value[...,3],0.),intrinsics=intrinsic,view=camera,alpha=opacity,
            axil_occluder_mask=patch,camera_index=i)
        paths.append(path)
        matrices.append((i,camera,intrinsic))
    return paths,matrices


def observation_row(initial_z, true_z, spec, paths, matrices, competition, visible_indices):
    fixture_xyz = true_axil(spec,true_z)
    nodes=[]
    for path,(i,camera,intrinsic) in zip(paths,matrices):
        if i not in visible_indices:
            continue
        pixel,depth=project(tensor(fixture_xyz),tensor(camera),tensor(intrinsic))
        proj=camera[:3,:3]@fixture_xyz+camera[:3,3]
        expected=(intrinsic@proj)[:2]/proj[2]
        np.testing.assert_allclose(pixel.cpu().numpy(),expected,rtol=0,atol=2e-5)
        assert abs(float(depth.cpu())-proj[2])<2e-5
        nodes.append(dict(image=path.stem,camera_index=i,pixel=pixel.cpu().tolist(),mvs_depth_mm=float(depth.cpu())))
    return dict(xyz_mm=[0.,0.,initial_z],axis_xyz_mm=[[0.,0.,initial_z-3.],[0.,0.,initial_z+3.]],
                petiole_azimuth_deg=0.,stem_radius_mm=spec["radius_mm"],petiole_slope=spec["petiole_slope"],
                true_surface_xyz_mm=fixture_xyz.tolist(),observations=nodes,competition=[dict(node=n) for n in competition])


def extract_surface_junction(files, seed_z, r0, tip_mm):
    """Blind readout of the stem axis and a shared petiole inclination from rendered surfaces."""
    all_points, view_counts = [], []
    for file in files:
        with np.load(file) as image:
            depth, k, view = image["z_mm"], image["intrinsics"], image["view"]
            y,x=np.where((image["alpha"]>=.65)&image["mask"]&(depth>0))
            cam=(np.c_[x,y,np.ones(len(x))]@np.linalg.inv(k).T)*depth[y,x,None]
            xyz=(cam-view[:3,3])@view[:3,:3]
        all_points.append(xyz)
        view_counts.append(len(xyz))
    pts=np.concatenate(all_points)
    rho=np.hypot(pts[:,0],pts[:,1])
    angle=np.abs(np.arctan2(pts[:,1],pts[:,0]))
    shell=pts[(angle>.65)&(rho>=.65*r0)&(rho<=1.45*r0)]
    axis_points, shell_counts, stem_radii = [], [], []
    for low,high in ((-5.5,-1.5),(1.5,5.5)):
        sub=shell[(shell[:,2]>=seed_z+low)&(shell[:,2]<=seed_z+high)]
        if len(sub)<4:
            raise ValueError(f"Insufficient stem shell in {low,high}")
        def circle(c):
            return np.hypot(sub[:,0]-c[0],sub[:,1]-c[1])-c[2]
        fit=least_squares(circle,[0.,0.,r0],loss="soft_l1",f_scale=.10)
        if not fit.success:
            raise ValueError("Stem circle fit failed")
        axis_points.append([*fit.x[:2],float(sub[:,2].mean())])
        shell_counts.append(len(sub))
        stem_radii.append(float(fit.x[2]))
    lo,hi=np.array(axis_points)
    axis_c=(lo+hi)/2.
    axis_d=hi-lo
    axis_d/=np.linalg.norm(axis_d)
    cx,cy=axis_c[:2]
    u_all=pts[:,0]-cx-r0
    pet=pts[(u_all>=1.45)&(u_all<=tip_mm-r0-.15)&(abs(pts[:,1]-cy)<=.65)]
    up=pet[:,0]-cx-r0
    offsets=np.array([-3.,0.,3.])
    delta=abs(pet[:,2,None]-seed_z-offsets[None,:]-.38*up[:,None])
    closest=np.argmin(delta,axis=1)
    bins_u,bins_z,branch_ids=[],[],[]
    for m_idx in range(3):
        sub=pet[(closest==m_idx)&(delta[:,m_idx]<1.35)]
        um=sub[:,0]-cx-r0
        for lower in np.arange(1.45,tip_mm-r0-.25,.25):
            keep=(um>=lower)&(um<min(lower+.25,tip_mm-r0-.25))
            if keep.sum()<4:
                continue
            bins_u.append(float(np.median(um[keep])))
            bins_z.append(float(np.percentile(sub[keep,2],[20,80]).mean()))
            branch_ids.append(m_idx)
    u,z,bid=np.asarray(bins_u),np.asarray(bins_z),np.asarray(branch_ids,dtype=int)
    bin_counts=np.bincount(bid,minlength=3)
    if np.any(bin_counts<2) or np.linalg.matrix_rank(np.c_[np.eye(3)[bid],u])<4:
        raise ValueError("Insufficient binned support for the three-petiole regression")
    fit=least_squares(lambda p:p[bid]+p[3]*u-z,[seed_z-3.,seed_z,seed_z+3.,.38],
                      loss="soft_l1",f_scale=.06)
    if not fit.success:
        raise ValueError("Three-petiole shared regression failed")
    surface=np.array([cx+r0,cy,float(fit.x[1])])
    junction=axis_c+np.dot(surface-axis_c,axis_d)*axis_d
    audit=dict(total_points=len(pts),points_per_view=view_counts,stem_shell_points=shell_counts,
               stem_axis_points_mm=axis_points,stem_axis_direction=axis_d.tolist(),stem_radius_mm=stem_radii,
               petiole_binned_counts=bin_counts.tolist(),shared_slope=float(fit.x[3]),
               intercepts_mm=fit.x[:3].tolist(),binned_median_absolute_residual_mm=float(np.median(abs(fit.fun))),
               surface_intersection_mm=surface.tolist(),junction_mm=junction.tolist())
    return junction,audit


def input_from_render(files, tips, cfg, radius):
    axis = Axis(tips)
    axis.radius_prior = lambda u: np.zeros_like(u)+radius
    samples = []
    for path in files:
        with np.load(path) as data:
            depth,alpha,mask=data["z_mm"],data["alpha"],data["mask"]
            k,pose=data["intrinsics"],data["view"]
            y,x=np.where((alpha >= .50)&mask&(depth > 0.))
            cam=(np.c_[x,y,np.ones(len(x))]@np.linalg.inv(k).T)*depth[y,x,None]
            samples.append((cam-pose[:3,3])@pose[:3,:3])
    points = np.concatenate(samples)
    index, _ = axis.crop(points, float(roi_radius(radius,cfg["support"])))
    points = points[index]
    _, voxels = np.unique(np.floor(points/.25).astype(int),axis=0,return_index=True)
    points = points[np.sort(voxels)]
    bits=np.zeros(len(points),dtype=np.uint16)
    for path in files:
        with np.load(path) as data:
            pose=data["view"]
        hits,_=backproject_test(points,axis.points.mean(axis=0),path,path,.50)
        bits[hits] |= azimuth_bit(-pose[:3,:3].T@pose[:3,3]-axis.points.mean(axis=0))
    return axis,points,axis.locate(points)[0],bits


def run(spec, output, cfg, seed):
    target, base, radius = (spec[k] for k in ("target_mm","base_mm","radius_mm"))
    start = target + .48
    true_tips=np.array([[0.,0.,base],[0.,0.,target]])
    frozen, signed = inputs_from_seal()
    output.mkdir(parents=True,exist_ok=False)
    true_model=parameters(plant(target,spec,seed),spec)
    init_xyz=plant(start,spec,seed)
    init_model=parameters(init_xyz,spec)
    checkpoint=output/"synthetic_init.pt"
    torch.save(dict(params={k:v.cpu() for k,v in init_model.items()},steps=0,center_mm=[0.,0.,0.]),checkpoint)
    results=[]
    for condition in ("clear","axil_occluded"):
        here=output/condition
        here.mkdir()
        views, matrices = observations(true_model,here,"reference_day",spec,condition)
        first=input_from_render(views,true_tips,cfg,radius)
        model_views,_=observations(init_model,here,"unrefined_init",spec,condition)
        reference_junction,reference_fit=extract_surface_junction(views,start,radius,spec["petiole_tip_mm"])
        init_surface,init_fit=extract_surface_junction(model_views,start,radius,spec["petiole_tip_mm"])
        dump(here/"surface_extractor_controls.json",dict(
             reference_day=dict(**reference_fit,signed_z_bias_mm=float(reference_junction[2]-target)),
             unrefined_init=dict(**init_fit,signed_z_bias_mm=float(init_surface[2]-target)),
             declared_init_height_mm=start, true_target_for_scoring_only_mm=target))
        print(condition,"reference day blinded z bias",float(reference_junction[2]-target),flush=True)
        nodes={}
        target_views=range(6) if condition=="clear" else AXIL_VISIBLE
        for label, offset, competitors in (("target",0.,["near_lower","near_upper"]),
                ("near_lower",-3.,[]),("near_upper",3.,[])):
            visible=target_views if label=="target" else range(6)
            nodes[label]=observation_row(start+offset,target+offset,spec,views,matrices,competitors,visible)
        dump(here/"observation_geometry.json",dict(condition=condition,width=WIDTH,height=HEIGHT,
             camera_count=len(views),true_axil_camera_count=len(nodes["target"]["observations"]),
             masked_cameras=[i for i in range(6) if i not in target_views],nodes=nodes))
        roi=np.flatnonzero(np.linalg.norm(init_xyz-[0.,0.,start],axis=1) <= frozen["roi_radius_mm"]).tolist()
        fixture=dict(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),roi_indices=roi,
            roi_centers=[[0.,0.,start]],roi_nodes=["target"],views=list(map(str,views)),rows=nodes,height_sign=1)
        stored = torch.load(checkpoint,map_location="cpu",weights_only=True)
        initial = stored["params"]["means"].numpy()
        assert initial.dtype == np.float32 and np.array_equal(initial, init_xyz)
        roi_idx=np.asarray(roi,dtype=np.int64)
        neighborhood,probes=branch(valid_axis(nodes["target"]),initial[roi_idx],np.asarray(stored["center_mm"]))
        dump(here/"trainer_probe_index.json",dict(dtype=str(initial.dtype),roi_count=len(roi),
             roi_checkpoint_indices=roi,probes=probes))

        for arm in ARMS:
            partner=None
            probe=None
            extracted=None
            if arm.startswith("T3"):
                partner=target+(3. if arm=="T3-Neighbor-Mismatch" else 0.)
                arm_out=here/arm
                arm_out.mkdir()
                prior=dict(terms=[dict(enabled=True,window="synthetic_adjacent_date",scale=1.,
                                      prior=dict(z=partner,az=None))])
                item=dict(node="target",priority=True,weight=1.,prior=prior)
                day="06-20"
                train("T3",seed,day,dict(scans={day:deepcopy(fixture)},plans={day:{"T3":[item]}}),frozen,arm_out)
                state=torch.load(arm_out/"checkpoint.pt",map_location="cpu",weights_only=True)
                model={k:tensor(v.numpy()) for k,v in state["params"].items()}
                probe=axial_projection(tensor(state["params"]["means"].numpy()[roi_idx]),neighborhood).detach().cpu().numpy()
                model_files,_=observations(model,arm_out,"trained_render",spec,condition)
                junction,extracted=extract_surface_junction(model_files,start,radius,spec["petiole_tip_mm"])
            elif arm=="Unrefined-Init":
                junction=np.array([0.,0.,start])
                model_files=model_views
            else:
                partner=target+3.
                junction=np.array([0.,0.,partner])
                model_files=views
            tips=np.vstack((true_tips[0],junction))
            current=input_from_render(model_files,tips,cfg,radius)
            profile,res=evaluate_pair([first,current],cfg)
            pcc=res["PCC"]
            used="local_delta_" if pcc["status"]=="local_only" else "delta_"
            values={used+key:value for key,value in pcc.get("delta",{}).items()}
            result=dict(seed=seed,condition=condition,views=len(views),axil_views=len(nodes["target"]["observations"]),arm=arm,partner_mm=partner,
                endpoint_source="blind_render_surface" if extracted else "assigned_control_endpoint",
                probe_axial_projection_mm=probe.tolist() if probe is not None else None,
                predicted_junction_mm=junction.tolist(),reference_day_surface_z_bias_mm=float(reference_junction[2]-target),
                true_delta_S_mm=0.,true_delta_D_mm=0.,true_delta_Q_mm=0.,
                axial_junction_error_mm=float(junction[2]-target),
                junction_error_mm=float(np.linalg.norm(junction-true_tips[1])),
                delta_D_endpoint_mm=float(np.linalg.norm(tips[1]-tips[0])-(target-base)),
                status=pcc["status"],reason=pcc["reason"],u_interval=pcc.get("u_interval"),
                support_fraction=pcc["support_fraction"],reference_points=len(first[1]),target_points=len(current[1]),
                **values)
            results.append(result)
            dump(here/(arm+"_measurement.json"),dict(result=result,methods=res,profiles=profile_for_json(profile),blind_surface_fit=extracted,
                 reference_day_blind_surface_fit=reference_fit,initial_blind_surface_fit=init_fit,
                 render_sha256={str(p.relative_to(output)):digest(p) for p in model_files}))
            print(condition,arm,pcc["status"],values,flush=True)
    safety=output/"stem_two_view_safety"
    safety.mkdir()
    files,_=observations(true_model,safety,"reference_day",spec,"stem_two_view_safety")
    limited=input_from_render(files,true_tips,cfg,radius)
    profiles, measures=evaluate_pair([limited,limited],cfg)
    dump(safety/"result.json",dict(status=measures["PCC"]["status"],reason=measures["PCC"]["reason"],
         camera_count=len(files),profiles=profile_for_json(profiles)))
    csv_save(output/"tjr_matrix.csv",results)
    dump(output/"tjr_matrix.json",dict(seed=seed,parameters=spec,source_hashes=signed,
         stage4_seal_sha256=digest(SEAL),steps=frozen["finetune_steps"],rows=results))
    return results


def profile_for_json(profiles):
    return {method:[dict(sections=rows,spacing=step) for _,rows,step in days] for method,days in profiles.items()}


DEV_SPEC = dict(target_mm=14.,base_mm=4.,radius_mm=1.2,stem_phase_rad=0.,plant_height_mm=29.,
                petiole_tip_mm=5.2,petiole_slope=.4,petiole_noise_mm=.09,camera_height_mm=13.,camera_phase_rad=0.)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(DEV_SPEC,args.output.resolve(),load(args.config),326062)
