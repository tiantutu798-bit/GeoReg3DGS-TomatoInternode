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

axis_module = import_module("14_bfs_axis_candidates_v7_4")
rgb_module = import_module("14_bfs_rgb_skeleton_v7_5")


def output(path, rows, fields):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def stem_at(axis,height):
    return np.array([np.interp(height,axis[:,2],axis[:,i]) for i in (0,1)]+[height])


def fit_tracks(points, radial, delta, anchor, tangent, radius):
    """Fit a compact lateral continuation while allowing a missing shell."""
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
            occupied = np.flatnonzero(sizes)
            if (sizes[0] < 2 or sizes[0] + sizes[1] < 4 or use.sum() < 7
                    or len(occupied) < 2 or occupied[-1] < 2 or np.max(np.diff(occupied)) > 2
                    or np.ptp(radial[use]) < max(1.35, 1.65 * width)):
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


def direction_gap(candidate, previous):
    a, b = candidate["ray_azimuth_deg"], previous["ray_azimuth_deg"]
    if a is None or b is None:
        return None
    return abs((a - b + 180) % 360 - 180)


def suppress(candidates):
    nodes = []
    priorities = lambda r: (r["score"] + .014 * r["track_2d_support_sectors"]
                            + .007 * (r["evidence_channel"] == "strong_2d"))
    for candidate in sorted(candidates, key=priorities, reverse=True):
        for previous in nodes:
            gap = abs(candidate["height_mm"] - previous["height_mm"])
            if gap <= 1.3:
                previous["same_level_candidates"] += 1
                break
            radius = min(candidate["local_stem_radius_mm"], previous["local_stem_radius_mm"])
            delta = direction_gap(candidate, previous)
            limit = 3.3 if delta is not None and delta>45. else float(np.clip(1.85*radius,3.9,5.5))
            if gap < limit:
                break
        else:
            nodes.append(candidate)
    return sorted(nodes, key=lambda r: r["height_mm"])


def interpolation_states(axis, blocked_sections, points, silhouettes):
    """Classify supported centers, short visible interpolations, and blind gaps."""
    heights = axis[:, 2]
    levels = points[:, 2]
    blocked = np.interp(levels, heights, blocked_sections) > .5
    states = np.where(blocked, "hard_blocked", "supported").astype("<U18")
    short = np.zeros(len(points), dtype=bool)
    changes = np.flatnonzero(np.diff(np.r_[False, blocked_sections, False]))
    for start, stop in changes.reshape(-1, 2):
        if start == 0 or stop == len(axis):
            continue
        if heights[stop] - heights[start-1] <= 12.0 + 1e-9:
            short |= blocked & (levels > heights[start-1]) & (levels < heights[stop])
    if short.any():
        candidates = points[short]
        global_ok, high_ok, *_ = silhouettes.view_support(
            candidates, silhouettes.clearance(candidates), .10,
            max(4 / len(silhouettes.views), .38), steep_hits=6, steep_sectors=2)
        states[np.flatnonzero(short)[global_ok | high_ok]] = "short_interpolated"
    return states


def directional_consensus(axis, height, votes, silhouettes, frames, *, minimum):
    """Fit the outward 3D line whose projected image rays agree across sectors."""
    if len(votes) < minimum:
        return None
    at = stem_at(axis,height)
    before = stem_at(axis,max(axis[0,2],height-1.4))
    after = stem_at(axis,min(axis[-1,2],height+1.4))
    az = np.repeat(np.arange(0.,360.,10.),12)
    slopes = np.tile(np.linspace(-1.25,2.05,12),36)
    theta = np.deg2rad(az)
    dirs = np.column_stack((np.cos(theta),np.sin(theta),slopes))
    sample = silhouettes.sfm(np.vstack((before,after,at,at+3.*dirs)))
    poses = np.array([frames[v["image"]] for v in votes])
    camera = np.einsum("vij,nj->vni",poses[:,:,:3],sample)+poses[:,:,3][:,None,:]
    f,cx,cy,k = silhouettes.camera["params"]
    uv = camera[:,:,:2]/camera[:,:,2:3]
    uv = f*uv*(1+k*np.sum(uv*uv,axis=2,keepdims=True))+[cx,cy]
    stems = uv[:,1]-uv[:,0]
    stems /= np.maximum(1e-6,np.linalg.norm(stems,axis=1))[:,None]
    out = uv[:,3:]-uv[:,2:3]
    axial = np.sum(out*stems[:,None,:],axis=2)
    lateral = stems[:,0:1]*out[:,:,1]-stems[:,1:2]*out[:,:,0]
    expected = np.arctan([v["slope"] for v in votes])[:,None]
    error = abs(np.arctan2(axial,abs(lateral))-expected)
    angle_gate = np.deg2rad([25 if v["direct"] else 37 for v in votes])[:,None]
    support = ((np.sign(lateral)==np.array([v["side"] for v in votes])[:,None])
               & (abs(lateral)>=.28*np.linalg.norm(out,axis=2)) & (error<=angle_gate))
    weights = np.array([v["weight"] for v in votes])
    axial_error = np.abs(np.array([v["height_mm"] for v in votes])-height)
    affinity = (weights*np.exp(-.5*(axial_error/.85)**2))[:,None]
    scores = (support*affinity*(1.-.55*error/angle_gate)).sum(axis=0)
    for idx in np.argsort(-scores,kind="stable")[:20]:
        matching = [votes[j] for j in np.flatnonzero(support[:,idx])]
        unique = {}
        for v in sorted(matching,key=lambda v:(abs(v["height_mm"]-height),-v["weight"])):
            unique.setdefault(v["image"],v)
        selected = list(unique.values())
        sectors = len({v["sector"] for v in selected})
        if len(selected)>=minimum and sectors>=2:
            median_error = float(np.degrees(np.median(error[support[:,idx],idx])))
            return selected,float(az[idx]),float(slopes[idx]),median_error
    return None


def detect(xyz,sections,silhouettes,ridges):
    axis = np.array([[r["x"],r["y"],r["height_mm"]] for r in sections])
    radius = np.array([r["radius_mm"] for r in sections])
    grid = np.arange(axis[0,2],axis[-1,2]+.01,.20)
    pos = np.array([stem_at(axis,h) for h in grid])
    rr = np.interp(grid,axis[:,2],radius)
    blocked_sections = np.array([r["blocked"] for r in sections],bool)
    states = interpolation_states(axis,blocked_sections,pos,silhouettes)
    blocked = states=="hard_blocked"
    for row,state in zip(sections,interpolation_states(axis,blocked_sections,axis,silhouettes)):
        row["axis_state"]=state
    votes,frames,valid,profiles,half = [],{},[],[],[]
    sfm = silhouettes.sfm(pos)
    scene = silhouettes.camera
    for index,(name,pose,distance) in enumerate(silhouettes.views):
        frames[name]=pose
        uv,depth=project(sfm,pose,scene)
        px=scene["params"][0]/(silhouettes.scale*np.maximum(depth,1.e-6))
        width=rgb_module.backend.sample_distance(distance,uv)
        expected=np.clip(rr,.6,2.25)*px
        effective=(depth>0)&(width>=np.maximum(.65,.30*expected))&(width<=2.15*expected)
        valid.append(effective)
        camera_mm=silhouettes.camera_centers[index]
        sector=int(np.degrees(np.arctan2(camera_mm[1]-axis[0,1],camera_mm[0]-axis[0,0]))%360//30)
        profile=np.zeros((2,len(grid)))
        kept=[]
        candidates=rgb_module.petiole_votes(distance,uv,grid,px,rr,ridges[name],ridges[name+"__origin"])
        for h,slope,direct,corner,extent,side,evidence in sorted(candidates,
                key=lambda v:(not v[2],v[3] is None,-v[4])):
            i=int(np.argmin(abs(grid-h)))
            if blocked[i] or depth[i]<=0 or any(s==side and abs(h-v)<1.8 for v,s in kept):
                continue
            if not effective[i] and evidence not in ("overlap_ridge","exposed_corner"):
                continue
            kept.append((h,side))
            weight={"exposed_corner":1.,"proximal":.82,"overlap_ridge":.72,"fallback":.45}[evidence]
            weight*=1. if extent>=.55 else .65
            pulse=weight*np.exp(-.5*((grid-h)/(.50 if direct else .68))**2)
            channel=profile[int(side>0)]
            np.maximum(channel,pulse,out=channel)
            votes.append(dict(image=name,height_mm=h,slope=slope,lateral=extent,direct=direct,side=side,
                              upper_axil_height_mm=corner,fit_window=evidence,sector=sector,weight=weight,view=index))
        half.append(profile)
        profiles.append(profile.max(axis=0))
    valid,profiles,half=[np.asarray(a) for a in (valid,profiles,half)]
    steep=np.zeros(valid.shape,bool)
    np.put_along_axis(steep,silhouettes.steep(pos),True,axis=0)
    pot=silhouettes.pot_zone(pos)
    # Steep views can rescue the rim or a short visible gap wherever they have
    # adequate foreground support and ordinary views offer sparse stem widths.
    global_visible=valid.sum(axis=0)
    steep_visible=(valid&steep).sum(axis=0)
    high_region=pot | ((steep_visible>=3)&((global_visible<=2.1*steep_visible) |
                                             (states=="short_interpolated")))
    columns=np.array([r["stem_points"] for r in sections])
    height_cols=axis[:,2]

    def normalized(values,active,disabled,local_mask=None):
        active=active if local_mask is None else active&local_mask
        count=(active&valid).sum(axis=0)
        # Occluded channels with a corroborating ridge enter the numerator,
        # without allowing the ratio to imply more support than sampled views.
        support=(active&(values>.16)).sum(axis=0)
        signal=(values*active).sum(axis=0)/np.maximum(np.maximum(count,support),4)
        signal[disabled]=0.
        for segment in np.split(np.arange(len(signal)),np.flatnonzero(disabled[1:]!=disabled[:-1])+1):
            if len(segment) and not disabled[segment[0]]:
                signal[segment]=gaussian_filter1d(signal[segment],.75)
        return signal,count

    result=[]
    full=np.ones(valid.shape,bool)
    responses=[]
    for high_angle,active,disabled in ((False,full,blocked),(True,steep,blocked|~high_region)):
        signal,count=normalized(profiles,active,disabled)
        responses.append(signal)
        proposals={}
        def add_peaks(values,prom,level):
            peaks,stats=find_peaks(values,distance=5,prominence=prom,height=level)
            for i,strength in zip(peaks,stats["prominences"]):
                proposals[i]=max(proposals.get(i,0.),float(strength))
        add_peaks(signal,.019,.056)
        # Generate local maxima within side/sector groups before cross-view
        # ray clustering, so a dominant organ cannot hide an opposite neighbor.
        sector_rows=np.array([int(np.degrees(np.arctan2(c[1]-axis[0,1],c[0]-axis[0,0]))%360//90)
                              for c in silhouettes.camera_centers])
        for quadrant in range(4):
            mask=(sector_rows==quadrant)[:,None]
            for side in range(2):
                sub,_=normalized(half[:,side,:],active,disabled,mask)
                add_peaks(sub,.055,.14)
        for i,prominence in sorted(proposals.items()):
            if disabled[i]:
                continue
            h=grid[i]
            window=1.07
            near=[v for v in votes if active[v["view"],i] and abs(v["height_mm"]-h)<=window]
            minimum=max(3 if high_angle else 4,int(np.ceil(.18*count[i])))
            fitting=directional_consensus(axis,h,near,silhouettes,frames,minimum=minimum)
            if fitting is None:
                # Exposed corners and independent 3D tracks can validate a
                # mixed camera pose cluster that has weak 2D direction estimates.
                if high_angle:
                    continue
                unique={}
                for v in sorted(near,key=lambda v:(v["upper_axil_height_mm"] is None,
                                                   not v["direct"],abs(v["height_mm"]-h))):
                    unique.setdefault(v["image"],v)
                near=list(unique.values())
                if len(near)<minimum or sum(v["direct"] for v in near)<2:
                    continue
                ray_az=ray_slope=angular=None
            else:
                near,ray_az,ray_slope,angular=fitting
            middle=weighted_median(near)
            deviations=np.abs(np.array([v["height_mm"] for v in near])-middle)
            inliers=[v for v,d in zip(near,deviations) if d<=max(.43,2.25*np.median(deviations))]
            if len(inliers)<minimum:
                continue
            image_h=weighted_median(inliers)
            j=int(np.argmin(abs(grid-image_h)))
            if disabled[j]:
                continue
            direct=[v for v in inliers if v["direct"]]
            guarded=[v for v in direct if v["upper_axil_height_mm"] is not None]
            sectors=len({v["sector"] for v in inliers})
            direct_sectors=len({v["sector"] for v in direct})
            axial_residual=float(np.median([abs(v["height_mm"]-image_h) for v in inliers]))
            if sectors<(2 if high_angle else 3):
                continue
            p=stem_at(axis,image_h)
            clear=silhouettes.clearance(p[None,:])
            global_ok,high_ok,_,high_cover,high_clear,*_=silhouettes.view_support(
                p[None,:],clear,.10,max(4/len(frames),.38),steep_hits=6,steep_sectors=2)
            high_hits=int(np.sum(high_clear>.10))
            high_supported=bool(high_ok[0] or (high_hits>=4 and high_cover[0]>=.34 and sectors>=2))
            if ((high_angle and not high_supported) or
                (not high_angle and not (global_ok[0] or high_supported))):
                continue
            strong=(len(direct)>=max(2,int(np.ceil(.50*len(inliers)))) and direct_sectors>=2
                    and axial_residual<=.55 and angular is not None and angular<=(21. if high_angle else 18.)
                    and (len(guarded)>=2 or len(inliers)>=max(4,minimum+1) or
                         (high_angle and len(direct)>=3 and angular<=16.)))
            local_r=float(rr[j])
            reach=max(3.,2.4*local_r)
            below=(height_cols>=image_h-reach)&(height_cols<image_h)
            above=(height_cols<=image_h+reach)&(height_cols>image_h)
            end_zone=axis[-1,2]-image_h<max(5.*local_r,.14*np.ptp(height_cols))
            slender_tip=local_r<.67*np.median(radius[(height_cols<image_h)&(height_cols>=image_h-16.*local_r)]) if below.any() else False
            column=all(np.any(columns[side]>=6) for side in (below,above))
            fit=matching_track(xyz,axis,radius,image_h,inliers,silhouettes,frames)
            if fitting is None:
                if fit is None:
                    continue
                ray_az,ray_slope=fit[5:7]
            if (states[j]=="short_interpolated" or fit is None) and not strong:
                continue
            if end_zone and (slender_tip or not column) and (
                    fit is None or sectors<3 or len(direct)<3 or (angular is not None and angular>18.)):
                continue
            strength,h3,near_pts,total_pts,dist,angle,slope,consistent,support_sectors,shells=(
                fit if fit is not None else (0.,None,0,0,None,ray_az,ray_slope,len(inliers),sectors,0))
            evidence=("strong_high_angle_2d" if high_angle else "strong_2d") if strong else "2d_and_3d"
            result.append(dict(x_mm=p[0],y_mm=p[1],z_mm=image_h*silhouettes.sign,height_mm=image_h,
               relative_height=image_h/axis[-1,2],score=float(max(signal[i],.035*len(inliers))+.012*len(guarded)),
               peak_prominence=prominence,silhouette_views=len(inliers),silhouette_sectors=sectors,
               direct_views=len(direct),corner_checked_views=len(guarded),evidence_channel=evidence,axis_state=states[j],
               visibility_route="high_angle" if high_angle or not global_ok[0] else "global",
               near_stem_points=near_pts,track_points=total_pts,track_line_distance_mm=dist,
               track_azimuth_deg=angle,track_slope=slope,track_strength=strength,image_height_mm=image_h,
               track_height_mm=h3,modeling_mask_hits=int(np.sum(clear>.10)),modeling_views=len(frames),
               high_angle_mask_hits=int(np.sum(high_clear>.10)),high_angle_views=silhouettes.k,
               high_angle_support=float(high_cover[0]),local_stem_radius_mm=local_r,track_2d_support_views=consistent,
               track_2d_support_sectors=support_sectors,track_shells=shells,height_3d_weight=0.,
               same_level_candidates=1,effective_modeling_views=int(count[i]),ray_azimuth_deg=ray_az,
               ray_orientation_residual_deg=angular,ray_axial_residual_mm=axial_residual,
               overlap_ridge_views=sum(v["fit_window"]=="overlap_ridge" for v in inliers)))
    density,high_density=responses
    for v in votes:
        v.pop("view")
    return suppress(result),votes,grid,density,high_density,states

def preserve_guarded_necks(nodes, axis_path, sections):
    """Keep exposed, depth-corroborated v7.4 necks missed by the new clustering."""
    if not sections:
        return nodes
    top,base=sections[-1]["height_mm"],sections[0]["height_mm"]
    votes=[]
    with (axis_path.parent/"nodes.csv").open() as stream:
        for row in csv.DictReader(stream):
            if (row["axis_state"]!="supported" or int(row["corner_checked_views"])<3
                or int(row["track_2d_support_sectors"])<2 or int(row["track_shells"])<2):
                continue
            height=float(row["height_mm"])
            radius=float(row["local_stem_radius_mm"])
            if top-height<max(.19*(top-base),3.8*radius):
                continue
            if any(abs(height-n["height_mm"])<3.3 for n in nodes):
                continue
            raw={k:float(v) if v and k not in ("node","evidence_channel","axis_state","visibility_route") else
                 (None if v=="" else v) for k,v in row.items() if k!="node"}
            raw.update(evidence_channel="retained_guarded_2d_3d", effective_modeling_views=None,
                       ray_azimuth_deg=raw["track_azimuth_deg"],ray_orientation_residual_deg=None,
                       ray_axial_residual_mm=None,overlap_ridge_views=0)
            for k in ("corner_checked_views","direct_views","modeling_views","high_angle_views","track_shells",
                      "track_2d_support_views","track_2d_support_sectors","high_angle_mask_hits","modeling_mask_hits",
                      "near_stem_points","track_points","silhouette_views","silhouette_sectors","same_level_candidates"):
                raw[k]=int(raw[k])
            votes.append(raw)
    # Give current data precedence when compatible suppression regions overlap.
    for r in sorted(votes,key=lambda n:n["corner_checked_views"],reverse=True):
        for n in nodes:
            step=abs(r["height_mm"]-n["height_mm"])
            angle=direction_gap(r,n)
            limit=3.3 if angle is not None and angle>45. else float(np.clip(1.85*min(
                r["local_stem_radius_mm"],n["local_stem_radius_mm"]),3.9,5.5))
            if step<limit:
                break
        else:
            nodes.append(r)
    return sorted(nodes,key=lambda n:n["height_mm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("surface","pose","cal","masks","ridges","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--frozen-axis",type=Path,required=True)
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
        pose = np.array(frame["world_to_camera"])
        views.append((frame["image"], pose, distance))
    guide = json.loads((args.masks / "basal_corridor.json").read_text())["centerline_mm"]
    silhouettes = axis_module.Silhouettes(views,scene["camera"],cal,guide)
    with args.frozen_axis.open() as stream:
        sections = list(csv.DictReader(stream))
    for row in sections:
        for name in ("x","y","height_mm","radius_mm"):
            row[name] = float(row[name])
        row["stem_points"]=int(row["stem_points"])
        row["blocked"]=row["blocked"]=="True"
    status=json.loads((args.frozen_axis.parent/"summary.json").read_text())["axis_status"]
    nodes,votes,grid,density,high_density,states = [],[],[],[],[],[]
    if len(sections)>=5:
        with np.load(args.ridges) as ridges:
            nodes,votes,grid,density,high_density,states = detect(xyz,sections,silhouettes,ridges)
    nodes=preserve_guarded_necks(nodes,args.frozen_axis,sections)
    for section in sections:
        section.setdefault("axis_state", "hard_blocked" if section["blocked"] else "supported")
    for i,node in enumerate(nodes,1):
        node["node"]=f"N{i:02}"
    edges = []
    for a,b in zip(nodes,nodes[1:]):
        length = np.linalg.norm([a[k]-b[k] for k in ("x_mm","y_mm","z_mm")])
        blocked = sum(s["blocked"] for s in sections if a["height_mm"]<s["height_mm"]<b["height_mm"])
        angle = None
        if a["track_azimuth_deg"] is not None and b["track_azimuth_deg"] is not None:
            angle = abs((b["track_azimuth_deg"]-a["track_azimuth_deg"]+180)%360-180)
        edges.append(dict(edge=f'{a["node"]}-{b["node"]}',lower=a["node"],upper=b["node"],chord_mm=length,
                          relative_height=.5*(a["relative_height"]+b["relative_height"]),organ_angle_deg=angle,
                          confidence=min(a["score"],b["score"]),bridged_axis_sections=blocked))
    args.output.mkdir(parents=True)
    output(args.output/"sections.csv",sections,["x","y","height_mm","radius_mm","blocked","stem_points","silhouette_support","support_route","axis_state"])
    fields = ["node","x_mm","y_mm","z_mm","height_mm","relative_height","score","peak_prominence","silhouette_views",
              "silhouette_sectors","direct_views","corner_checked_views","evidence_channel","axis_state","visibility_route","near_stem_points","track_points","track_line_distance_mm",
              "track_azimuth_deg","track_slope","track_strength","image_height_mm","track_height_mm","modeling_mask_hits",
              "modeling_views","high_angle_mask_hits","high_angle_views","high_angle_support","local_stem_radius_mm","track_2d_support_views","track_2d_support_sectors",              "track_shells","height_3d_weight","same_level_candidates","effective_modeling_views","ray_azimuth_deg",
              "ray_orientation_residual_deg","ray_axial_residual_mm","overlap_ridge_views"]
    output(args.output/"nodes.csv",nodes,fields)
    output(args.output/"edges.csv",edges,["edge","lower","upper","chord_mm","relative_height","organ_angle_deg","confidence","bridged_axis_sections"])
    output(args.output/"silhouette_vote_profile.csv",[dict(height=h,score=s,high_angle_score=q,axis_state=state)
               for h,s,q,state in zip(grid,density,high_density,states)],["height","score","high_angle_score","axis_state"])
    output(args.output/"petiole_view_votes.csv",votes,["image","height_mm","slope","lateral","direct","side","upper_axil_height_mm","fit_window","sector","weight"])
    summary = dict(axis_status=status,sections=len(sections),blocked_sections=sum(s["blocked"] for s in sections),
                   predicted_nodes=len(nodes),candidate_edges=len(edges),surface_source=str(args.surface),
                   high_angle_sections=sum(s["support_route"]=="high_angle" for s in sections),
                   short_interpolated_sections=sum(s["axis_state"]=="short_interpolated" for s in sections),
                   hard_blocked_sections=sum(s["axis_state"]=="hard_blocked" for s in sections),
                   short_interpolated_nodes=sum(n["axis_state"]=="short_interpolated" for n in nodes),
                   strong_2d_nodes=sum(n["evidence_channel"]=="strong_2d" for n in nodes),
                   strong_high_angle_nodes=sum(n["evidence_channel"]=="strong_high_angle_2d" for n in nodes),
                   retained_guarded_necks=sum(n["evidence_channel"]=="retained_guarded_2d_3d" for n in nodes),
                   without_3d_shell_nodes=sum(not n["track_points"] for n in nodes),
                   overlapped_ridge_nodes=sum(n["overlap_ridge_views"]>0 for n in nodes),
                   strong_2d_without_track=sum(n["evidence_channel"]=="strong_2d" and not n["track_points"] for n in nodes),
                   section_span_mm=[sections[0]["height_mm"],sections[-1]["height_mm"]] if sections else [],
                   surface_span_mm=[float(xyz[:,2].min()),float(xyz[:,2].max())])
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)


if __name__ == "__main__":
    main()
