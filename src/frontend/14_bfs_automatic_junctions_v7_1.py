"""BFS junction candidates with model-view votes and near-stem 3D support."""
import argparse
import csv
from importlib import import_module
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from phase2_geometry import project

axis_module = import_module("14_bfs_axis_candidates_v7_1")
rgb_module = import_module("14_bfs_rgb_skeleton_v7_1")


def output(path, rows, fields):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stem_at(axis,height):
    return np.array([np.interp(height,axis[:,2],axis[:,i]) for i in (0,1)]+[height])


def fit_tracks(points, radial, delta, anchor, tangent, radius):
    """Require a continuous run from the first radial shell outwards."""
    result=[]
    base=radius+.35
    width=float(np.clip(.31*radius,.65,1.25))
    for degree in range(0,360,18):
        angle=np.deg2rad(degree)
        ray=np.array([np.cos(angle),np.sin(angle)])
        direction=delta@ray
        transverse=np.abs(delta@np.array([-ray[1],ray[0]]))
        lateral=(direction>.85*radial)&(transverse<=max(1.20,.48*radius))
        if np.sum(lateral&(radial<base+width))<2:
            continue
        for slope in np.linspace(-.90,2.25,13):
            use=lateral & (np.abs(points[:,2]-anchor[2]-slope*direction)<max(.93,.27*radius))
            shells=np.floor((radial[use]-base)/width).astype(int)
            sizes=np.bincount(np.maximum(shells,0),minlength=4)
            if sizes[0]<2 or (sizes[0]+sizes[1])<4 or min(sizes[1:4])==0 or use.sum()<8:
                continue
            cloud=points[use]
            middle=np.mean(cloud,axis=0)
            _,energy,axes=np.linalg.svd(cloud-middle,full_matrices=False)
            if energy[0]<1.85*energy[1]:
                continue
            dr=axes[0]
            dr=dr if dr[:2]@ray>0 else -dr
            if dr[:2]@ray<.25:
                continue
            a,b=np.linalg.lstsq(np.column_stack((tangent,-dr)),middle-anchor,rcond=None)[0]
            h=float(anchor[2]+a*tangent[2])
            distance=float(np.linalg.norm(anchor+a*tangent-middle-b*dr))
            if b>=0 or distance>1.8 or abs(h-anchor[2])>min(2.5,max(1.6,.70*radius)):
                continue
            score=.45*np.log1p(use.sum())+.45*np.log1p(sizes[0]+sizes[1])-.42*distance-.20*abs(h-anchor[2])
            result.append((score,h,int(sizes[0]+sizes[1]),int(use.sum()),distance,dr,int(np.count_nonzero(sizes))))
    return sorted(result,key=lambda r:r[0],reverse=True)[:14]


def matching_track(xyz,axis,radii,height,view_support,silhouettes,frames):
    radius=np.interp(height,axis[:,2],radii)
    anchor=stem_at(axis,height)
    below=stem_at(axis,max(axis[0,2],height-2.))
    above=stem_at(axis,min(axis[-1,2],height+2.))
    tangent=above-below
    tangent/=np.linalg.norm(tangent)
    points=xyz[np.abs(xyz[:,2]-height)<=np.clip(3.2*radius,5.,11.)]
    center=np.column_stack([np.interp(points[:,2],axis[:,2],axis[:,i]) for i in (0,1)])
    delta=points[:,:2]-center
    radii_pts=np.linalg.norm(delta,axis=1)
    within=(radii_pts>=radius+.35)&(radii_pts<=radius+max(5.,2.45*radius))
    options=fit_tracks(points[within],radii_pts[within],delta[within],anchor,tangent,radius)
    winners=[]
    pose_matrices=np.array([frames[v["image"]] for v in view_support])
    for strength,h,inside,total,distance,direction,shells in options:
        span=silhouettes.sfm(np.array([below,above,anchor,anchor+direction*3.]))
        camera_xyz=np.einsum("vij,pj->vpi",pose_matrices[:,:,:3],span)+pose_matrices[:,:,3][:,None,:]
        u=camera_xyz[:,:,:2]/camera_xyz[:,:,2:3]
        f,cx,cy,k=silhouettes.camera["params"]
        u=u*(1+k*np.sum(u*u,axis=2,keepdims=True))*f+[cx,cy]
        axis_2d=u[:,1]-u[:,0]
        axis_2d/=np.maximum(np.linalg.norm(axis_2d,axis=1),1.e-7)[:,None]
        line=u[:,3]-u[:,2]
        axial=np.sum(line*axis_2d,axis=1)
        lateral=axis_2d[:,0]*line[:,1]-axis_2d[:,1]*line[:,0]
        scores=[]
        for index,vote in enumerate(view_support):
            if abs(lateral[index])<.30*np.linalg.norm(line[index]) or np.sign(lateral[index])!=vote["side"]:
                continue
            difference=abs(np.arctan2(axial[index],abs(lateral[index]))-np.arctan(vote["slope"]))
            if difference<=np.deg2rad(32 if vote["direct"] else 43):
                scores.append(vote)
        sectors=len({v["sector"] for v in scores})
        if len(scores)>=2 and sectors>=2 and any(v["direct"] for v in scores):
            rank=strength+.30*np.log1p(len(scores))+.07*sectors
            azimuth=float(np.degrees(np.arctan2(direction[1],direction[0]))%360)
            slope=float(direction[2]/np.linalg.norm(direction[:2]))
            winners.append((rank,h,inside,total,distance,azimuth,slope,len(scores),sectors,shells))
    return max(winners,default=None)


def weighted_median(votes):
    values=np.array([r["height_mm"] for r in votes])
    weights=np.array([r["weight"] for r in votes])
    order=np.argsort(values)
    index=np.searchsorted(np.cumsum(weights[order]),weights.sum()*.5)
    return float(values[order[index]])


def detect(xyz,sections,silhouettes,ridges):
    axis=np.array([[r["x"],r["y"],r["height_mm"]] for r in sections])
    radius=np.array([r["radius_mm"] for r in sections])
    grid=np.arange(axis[0,2],axis[-1,2]+.01,.25)
    pos=np.array([stem_at(axis,h) for h in grid])
    rr=np.interp(grid,axis[:,2],radius)
    blocked=np.interp(grid,axis[:,2],[r["blocked"] for r in sections])>.5
    sfm=silhouettes.sfm(pos)
    scene=silhouettes.camera
    votes,profiles,frames=[],[],{}
    for name,pose,distance in silhouettes.views:
        frames[name]=pose
        uv,depth=project(sfm,pose,scene)
        pixels_per_mm=scene["params"][0]/(silhouettes.scale*depth)
        candidates=rgb_module.votes(distance,uv,grid,rr*pixels_per_mm,ridges[name],ridges[name+"__origin"])
        camera_mm=silhouettes.scale*((-pose[:,:3].T@pose[:,3])@silhouettes.rotation.T)+silhouettes.translation
        sector=int((np.degrees(np.arctan2(camera_mm[1]-axis[0,1],camera_mm[0]-axis[0,0]))%360)//30)
        profile=np.zeros(len(grid))
        kept=[]
        for h,slope,extent,direct,side,window in sorted(candidates,key=lambda q:(-q[3],-q[2])):
            if any(abs(h-old)<1.8 for old in kept):
                continue
            kept.append(h)
            weight=extent*(1. if direct else .47)
            np.maximum(profile,weight*np.exp(-.5*((grid-h)/(.66 if direct else .88))**2),out=profile)
            votes.append(dict(image=name,height_mm=h,slope=slope,lateral=extent,direct=direct,side=side,
                              fit_window=window,sector=sector,weight=weight))
        profiles.append(profile)
    density=gaussian_filter1d(np.mean(profiles,axis=0),1.05)
    peaks,stats=find_peaks(density,distance=7,prominence=.021,height=.063)
    result=[]
    for i,prominence in zip(peaks,stats["prominences"]):
        if blocked[i]:
            continue
        h=grid[i]
        near={}
        for vote in sorted(votes,key=lambda v:(not v["direct"],-v["weight"])):
            if abs(vote["height_mm"]-h)<=1.35:
                near.setdefault(vote["image"],vote)
        near=list(near.values())
        if len(near)<4 or len({v["sector"] for v in near})<3:
            continue
        strong=[v for v in near if v["direct"]]
        best=strong if len(strong)>=3 and len({v["sector"] for v in strong})>=2 else near
        middle=weighted_median(best)
        mad=np.median([abs(v["height_mm"]-middle) for v in best])
        best=[v for v in best if abs(v["height_mm"]-middle)<=max(.55,2.65*mad)]
        image_h=weighted_median(best)
        fit=matching_track(xyz,axis,radius,image_h,near,silhouettes,frames)
        if fit is None:
            continue
        strength,h3,near_pts,total_pts,dist,angle,slope,consistent,sectors,shells=fit
        blend=.15 if len(strong)<3 and dist<=.45 and abs(h3-image_h)<=1.20 else 0.
        height=float(image_h+blend*(h3-image_h))
        k=int(np.argmin(abs(grid-height)))
        if blocked[k]:
            continue
        p=stem_at(axis,height)
        mask_hits=int(np.sum(silhouettes.clearance(p[None,:])>.10))
        if mask_hits<max(4,.38*len(silhouettes.views)):
            continue
        result.append(dict(x_mm=p[0],y_mm=p[1],z_mm=height*silhouettes.sign,height_mm=height,
                           relative_height=height/axis[-1,2],score=float(density[i]),peak_prominence=float(prominence),
                           silhouette_views=len(near),silhouette_sectors=len({v["sector"] for v in near}),
                           direct_views=len(strong),near_stem_points=near_pts,track_points=total_pts,
                           track_line_distance_mm=dist,track_azimuth_deg=angle,track_slope=slope,
                           track_strength=strength,image_height_mm=image_h,track_height_mm=h3,
                           modeling_mask_hits=mask_hits,modeling_views=len(silhouettes.views),
                           local_stem_radius_mm=float(np.interp(height,axis[:,2],radius)),
                           track_2d_support_views=consistent,track_2d_support_sectors=sectors,track_shells=shells,
                           height_3d_weight=blend,same_level_candidates=1))
    nodes=[]
    for candidate in sorted(result,key=lambda r:r["score"]+.035*r["track_2d_support_sectors"],reverse=True):
        for previous in nodes:
            gap=abs(candidate["height_mm"]-previous["height_mm"])
            azimuth=abs((candidate["track_azimuth_deg"]-previous["track_azimuth_deg"]+180)%360-180)
            if gap<=1.5:
                previous["same_level_candidates"]+=1
                break
            r=min(candidate["local_stem_radius_mm"],previous["local_stem_radius_mm"])
            if gap<max(2.4,1.95*r) or (azimuth<=45 and gap<max(3.3,2.7*r)):
                break
        else:
            nodes.append(candidate)
    return sorted(nodes,key=lambda r:r["height_mm"]),votes,grid,density


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("surface","pose","cal","masks","ridges","output"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    scene = json.loads(args.pose.read_text())
    cal = json.loads(args.cal.read_text())
    cloud = PlyData.read(str(args.surface))["vertex"].data
    xyz = np.column_stack([cloud[k] for k in "xyz"]).astype(float)
    xyz[:,2] *= cal["board_plant_side_z_sign"]
    xyz = xyz[xyz[:,2]>1.8]
    xyz = xyz[np.unique(np.floor(xyz/.45).astype(np.int32),axis=0,return_index=True)[1]]
    views = []
    for frame in scene["images"]:
        if frame["split"] != "modeling":
            continue
        m = cv2.imread(str(args.masks/"plant_masks"/(frame["image"]+".png")),cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(frame["image"])
        distance = cv2.distanceTransform((m>0).astype(np.uint8),cv2.DIST_L2,5)
        views.append((frame["image"],np.array(frame["world_to_camera"]),distance))
    silhouettes = axis_module.Silhouettes(views,scene["camera"],cal)
    sections, status = axis_module.trace_axis(xyz,silhouettes)
    nodes,votes,grid,density = [],[],[],[]
    if len(sections)>=5:
        with np.load(args.ridges) as ridges:
            nodes,votes,grid,density = detect(xyz,sections,silhouettes,ridges)
    for i,node in enumerate(nodes,1):
        node["node"]=f"N{i:02}"
    edges = []
    for a,b in zip(nodes,nodes[1:]):
        length = np.linalg.norm([a[k]-b[k] for k in ("x_mm","y_mm","z_mm")])
        blocked = sum(s["blocked"] for s in sections if a["height_mm"]<s["height_mm"]<b["height_mm"])
        angle = abs((b["track_azimuth_deg"]-a["track_azimuth_deg"]+180)%360-180)
        edges.append(dict(edge=f'{a["node"]}-{b["node"]}',lower=a["node"],upper=b["node"],chord_mm=length,
                          relative_height=.5*(a["relative_height"]+b["relative_height"]),organ_angle_deg=angle,
                          confidence=min(a["score"],b["score"]),bridged_axis_sections=blocked))
    args.output.mkdir(parents=True)
    output(args.output/"sections.csv",sections,["x","y","height_mm","radius_mm","blocked","stem_points","silhouette_support"])
    fields = ["node","x_mm","y_mm","z_mm","height_mm","relative_height","score","peak_prominence","silhouette_views",
              "silhouette_sectors","direct_views","near_stem_points","track_points","track_line_distance_mm",
              "track_azimuth_deg","track_slope","track_strength","image_height_mm","track_height_mm","modeling_mask_hits",
              "modeling_views","local_stem_radius_mm","track_2d_support_views","track_2d_support_sectors","track_shells","height_3d_weight","same_level_candidates"]
    output(args.output/"nodes.csv",nodes,fields)
    output(args.output/"edges.csv",edges,["edge","lower","upper","chord_mm","relative_height","organ_angle_deg","confidence","bridged_axis_sections"])
    output(args.output/"silhouette_vote_profile.csv",[dict(height=h,score=s) for h,s in zip(grid,density)],["height","score"])
    output(args.output/"petiole_view_votes.csv",votes,["image","height_mm","slope","lateral","direct","side","fit_window","sector","weight"])
    summary = dict(axis_status=status,sections=len(sections),blocked_sections=sum(s["blocked"] for s in sections),
                   predicted_nodes=len(nodes),candidate_edges=len(edges),surface_source=str(args.surface),
                   section_span_mm=[sections[0]["height_mm"],sections[-1]["height_mm"]] if sections else [],
                   surface_span_mm=[float(xyz[:,2].min()),float(xyz[:,2].max())])
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)


if __name__ == "__main__":
    main()
