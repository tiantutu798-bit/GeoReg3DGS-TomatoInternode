"""Exercise the branch gate on a partially sampled Y tube and frozen BFS controls."""
import argparse
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import stage6_v3_junction_candidates as junction
from phase2_geometry import project
from stage6_v2_cache_and_replay import FROZEN
from stage6_v3_execution import LOG, ROOT, SAM, digest, job, read, save, stamp
from stage6_v3_junctions_v76_safe import EDGES


FROZEN76 = ROOT/"results/14/20261204_bfs_phase2_full11_v7_6_ridge_only"


def center(z):
    return 5.3 + .26*(z-17.5)


def tube(levels, angles, radius, lateral):
    return np.array([[lateral(z)+radius*np.cos(a),radius*np.sin(a),z] for z in levels for a in angles])


def positive(folder):
    folder.mkdir(parents=True)
    step=2.5
    levels=np.arange(5,60+step,step)
    missing=(22.5,25.0)
    branch_levels=[z for z in levels if 17.5<=z<=55 and z not in missing]
    main=tube(levels,np.linspace(0,2*np.pi,28,endpoint=False),1.65,lambda z:0)
    partial=tube(branch_levels,np.linspace(-1.54,1.54,20),1.55,center)
    # Project dense tube geometry into eight calibrated silhouettes. The point
    # cloud supplied to branch_trace retains only half the outer tube and has
    # two missing axial slices, as can occur under overlapping foliage.
    dense=np.vstack((tube(np.arange(4,61,.23),np.linspace(0,2*np.pi,40,endpoint=False),1.65,lambda z:0),
                     tube(np.arange(17,56,.23),np.linspace(0,2*np.pi,40,endpoint=False),1.55,center)))
    camera=dict(model="SIMPLE_RADIAL",params=[380.,160.,150.,0.])
    views=[]
    for i,a in enumerate(np.linspace(0,2*np.pi,8,endpoint=False)):
        eye=np.array([130*np.cos(a),130*np.sin(a),30.])
        rotation=np.array([[-np.sin(a),np.cos(a),0.],[0.,0.,-1.],[-np.cos(a),-np.sin(a),0.]])
        pose=np.column_stack((rotation,-rotation@eye))
        uv,_=project(dense,pose,camera)
        uv=np.rint(uv).astype(int)
        mask=np.zeros((300,320),np.uint8)
        mask[uv[:,1],uv[:,0]]=1
        mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
        views.append((str(i),pose,cv2.distanceTransform(mask,cv2.DIST_L2,5)))
        cv2.imwrite(str(folder/f"silhouette_{i}.png"),mask*255)
    cal=dict(rotation=np.eye(3).tolist(),translation_mm=[0,0,0],scale_mm_per_sfm_unit=1.,board_plant_side_z_sign=1)
    silhouettes=import_module("14_bfs_axis_candidates_v7").Silhouettes(views,camera,cal)
    sections=[dict(x=0.,y=0.,height_mm=float(z),radius_mm=1.65,blocked=False) for z in levels]
    xyz=np.vstack((main,partial))
    np.savez_compressed(folder/"synthetic_cloud.npz",xyz=xyz)
    branch=junction.branch_trace(xyz,sections,silhouettes)
    if not branch:
        return dict(passed=False, reason="half-sampled Y tube failed the branch gate",missing_slices=missing)
    main_nodes=[dict(node=f"N{i:02}",x_mm=0.,y_mm=0.,z_mm=z,height_mm=z,relative_height=z/60.,score=.8)
                for i,z in enumerate((10.,31.),1)]
    junction.v76.v75.output(folder/"edges.csv",[dict(edge="N01-N02",lower="N01",upper="N02",chord_mm=21.)],EDGES)
    point=branch[len(branch)//2]
    proposal=dict(x_mm=point["x"],y_mm=point["y"],z_mm=point["height_mm"],height_mm=point["height_mm"],
                  relative_height=point["height_mm"]/60.,score=.9,track_azimuth_deg=0.,fragment_views=5,
                  corner_checked_views=3)
    tree=junction.write_fork(SimpleNamespace(output=folder,profile="bfs_frozen"),sections,main_nodes,
                            branch,[proposal],[],silhouettes.sign)
    nodes=junction.v76.read(folder/"nodes.csv")
    side=[n for n in nodes if n["axis_order"]=="1"]
    gap_set=[b["height_mm"]-a["height_mm"] for a,b in zip(branch,branch[1:])]
    shared={n["parent_node"] for n in nodes if n["branch_id"]=="main"}
    passed=(len(side)==1 and side[0]["branch_id"]=="branch_1" and side[0]["parent_node"] in shared
            and any(7.4<=gap<=7.6 for gap in gap_set) and tree["secondary_sections"]>=8)
    return dict(passed=passed,tree=tree,secondary_node=side[0]["node"] if side else None,
                parent_node=side[0]["parent_node"] if side else None,silhouettes=len(views),
                missing_slices=missing,longest_bridge_mm=max(gap_set,default=0),
                secondary_arc_degrees=176.5,fixture_node="known synthetic neck supplied to production tree writer")


def run(tag):
    folder=LOG/f"bifurcation_controls_{tag}"
    folder.mkdir()
    pos=positive(folder/"positive")
    save(folder/"synthetic_validation.json",pos,seal=True)
    if not pos["passed"]:
        raise RuntimeError("The synthetic Y control failed")
    frozen=read(FROZEN)["scan_inputs"]
    comparisons={}
    for backend in ("B1","B2"):
        (folder/backend).mkdir()
        for day,row in sorted(frozen.items()):
            scan="BFS_2025-"+day
            output=folder/backend/scan
            base=FROZEN76/scan/(backend.lower()+"_attachment")
            common=[ROOT/row[k] for k in (backend,"poses","calibration","masks","ridge_cache")]
            job(f"bifurcation_{tag}_{backend}_{day}",SAM,"stage6_v3_junction_candidates.py",
                (*common,base,output),writes=[output])
            expected=ROOT/row[backend+"_candidates"]
            matching={name:digest(output/name)==digest(expected/name) for name in ("nodes.csv","edges.csv")}
            gate=read(output/"fork_gate.json")
            comparisons[f"{backend}/{scan}"]=dict(fork=gate,matching=matching,
                result_sha256={name:digest(output/name) for name in ("nodes.csv","edges.csv","fork_gate.json")})
    passed=len(comparisons)==22 and all(not r["fork"]["detected"] and all(r["matching"].values()) for r in comparisons.values())
    result=dict(passed=passed,at=stamp(),positive=pos,negative=comparisons,
                negative_false_triggers=sum(r["fork"]["detected"] for r in comparisons.values()),
                candidate_code_sha256=digest(junction.__file__))
    save((LOG if passed else folder)/"bifurcation_dual_control.json",result,seal=True)
    print("Synthetic passed; frozen BFS cases",len(comparisons),"pass",passed,flush=True)
    if not passed:
        raise SystemExit(1)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(cli.parse_args().tag)
