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
rgb_module = import_module("14_bfs_rgb_skeleton_v7_2")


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
    a, b = candidate["track_azimuth_deg"], previous["track_azimuth_deg"]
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
            limit = max(3.0, 1.85 * radius) if delta is not None and delta <= 38. else 2.4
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


def detect(xyz,sections,silhouettes,ridges):
    axis = np.array([[r["x"], r["y"], r["height_mm"]] for r in sections])
    radius = np.array([r["radius_mm"] for r in sections])
    grid = np.arange(axis[0, 2], axis[-1, 2] + .01, .20)
    pos = np.array([stem_at(axis, h) for h in grid])
    rr = np.interp(grid, axis[:, 2], radius)
    blocked_sections = np.asarray([r["blocked"] for r in sections], dtype=bool)
    states = interpolation_states(axis, blocked_sections, pos, silhouettes)
    blocked = states == "hard_blocked"
    for r, state in zip(sections, interpolation_states(axis, blocked_sections, axis, silhouettes)):
        r["axis_state"] = state
    sfm = silhouettes.sfm(pos)
    scene = silhouettes.camera
    votes, profiles, frames = [], [], {}
    for index, (name, pose, distance) in enumerate(silhouettes.views):
        frames[name] = pose
        uv, depth = project(sfm, pose, scene)
        pixels_per_mm = scene["params"][0] / (silhouettes.scale * depth)
        candidates = rgb_module.petiole_votes(distance, uv, grid, pixels_per_mm, rr,
                                              ridges[name], ridges[name+"__origin"])
        camera_mm = silhouettes.camera_centers[index]
        sector = int((np.degrees(np.arctan2(camera_mm[1]-axis[0,1],camera_mm[0]-axis[0,0]))%360)//30)
        profile = np.zeros(len(grid))
        kept = []
        for h, slope, direct, corner, extent, side in sorted(
                candidates, key=lambda q: (not q[2], q[3] is None, -q[4])):
            i = int(np.argmin(np.abs(grid-h)))
            if blocked[i] or any(abs(h-old) < 2.4 for old in kept):
                continue
            kept.append(h)
            weight = (1. if direct else .55) * (1. if extent >= .55 else .60)
            np.maximum(profile, weight*np.exp(-.5*((grid-h)/(.65 if direct else .85))**2), out=profile)
            votes.append(dict(image=name, height_mm=h, slope=slope, lateral=extent, direct=direct, side=side,
                              upper_axil_height_mm=corner, fit_window="proximal" if direct else "fallback",
                              sector=sector, weight=weight))
        profiles.append(profile)
    profiles = np.asarray(profiles)
    high_indices = silhouettes.steep(pos)
    pot = silhouettes.pot_zone(pos)

    def smooth(signal, disabled):
        signal = signal.copy()
        signal[disabled] = 0.
        jumps = np.flatnonzero(disabled[1:] != disabled[:-1]) + 1
        for segment in np.split(np.arange(len(signal)), jumps):
            if len(segment) and not disabled[segment[0]]:
                signal[segment] = gaussian_filter1d(signal[segment], 1.15)
        return signal

    density = smooth(profiles.mean(axis=0), blocked)
    high_density = smooth(np.take_along_axis(profiles, high_indices, axis=0).mean(axis=0), blocked | ~pot)
    result = []
    for high_angle, signal in ((False, density), (True, high_density)):
        peaks, stats = find_peaks(signal, distance=6, prominence=.021, height=.063)
        for i, prominence in zip(peaks, stats["prominences"]):
            if blocked[i] or (high_angle and not pot[i]):
                continue
            h = grid[i]
            valid_views = {silhouettes.views[j][0] for j in high_indices[:, i]} if high_angle else frames.keys()
            near = {}
            for vote in sorted(votes, key=lambda v: (not v["direct"], abs(v["height_mm"] - h), -v["weight"])):
                if vote["image"] in valid_views and abs(vote["height_mm"] - h) <= 1.10:
                    near.setdefault(vote["image"], vote)
            near = list(near.values())
            sectors = len({v["sector"] for v in near})
            if len(near) < 4 or sectors < (2 if high_angle else 3):
                continue
            direct = [v for v in near if v["direct"]]
            guarded = [v for v in direct if v["upper_axil_height_mm"] is not None]
            strong = (not high_angle and prominence >= .028 and signal[i] >= .082
                      and len(near) >= max(5, np.ceil(.22 * len(frames))) and sectors >= 3
                      and len(guarded) >= max(2, np.ceil(.25 * len(near)))
                      and len({v["sector"] for v in guarded}) >= 2)
            middle = weighted_median(near)
            mad = np.median([abs(v["height_mm"] - middle) for v in near])
            inliers = [v for v in near if abs(v["height_mm"] - middle) <= max(.55, 2.65*mad)]
            image_h = weighted_median(inliers)
            k = int(np.argmin(abs(grid - image_h)))
            if blocked[k]:
                continue
            if not strong and (states[i] == "short_interpolated" or states[k] == "short_interpolated"):
                continue
            p = stem_at(axis, image_h)
            clearance = silhouettes.clearance(p[None, :])
            global_ok, high_ok, _, high_cover, high_clear, _, _ = silhouettes.view_support(
                p[None, :], clearance, .10, max(4 / len(frames), .38), steep_hits=6, steep_sectors=2)
            if (high_angle and not high_ok[0]) or (not high_angle and not (global_ok[0] or high_ok[0])):
                continue
            fit = matching_track(xyz, axis, radius, image_h, near, silhouettes, frames)
            if fit is None and not strong:
                continue
            strength, h3, near_pts, total_pts, dist, angle, slope, consistent, support_sectors, shells = (
                fit if fit is not None else (0., None, 0, 0, None, None, None, 0, 0, 0))
            # 3D handles branch direction and confidence. The height remains
            # the robust 2D intersection in both channels.
            result.append(dict(x_mm=p[0], y_mm=p[1], z_mm=image_h*silhouettes.sign, height_mm=image_h,
                               relative_height=image_h/axis[-1,2], score=float(signal[i]),
                               peak_prominence=float(prominence), silhouette_views=len(near),
                               silhouette_sectors=sectors, direct_views=len(direct), corner_checked_views=len(guarded),
                               evidence_channel="strong_2d" if strong else "2d_and_3d",
                               axis_state=states[k],
                               visibility_route="high_angle" if high_angle or not global_ok[0] else "global",
                               near_stem_points=near_pts, track_points=total_pts, track_line_distance_mm=dist,
                               track_azimuth_deg=angle, track_slope=slope, track_strength=strength,
                               image_height_mm=image_h, track_height_mm=h3,
                               modeling_mask_hits=int(np.sum(clearance > .10)), modeling_views=len(frames),
                               high_angle_mask_hits=int(np.sum(high_clear > .10)),
                               high_angle_views=silhouettes.k, high_angle_support=float(high_cover[0]),
                               local_stem_radius_mm=float(np.interp(image_h, axis[:,2], radius)),
                               track_2d_support_views=consistent, track_2d_support_sectors=support_sectors,
                                                              track_shells=shells, height_3d_weight=0., same_level_candidates=1))
    return suppress(result), votes, grid, density, high_density, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("surface","pose","cal","masks","ridges","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--exposed-axis-seed", type=Path)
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
    seed = None
    if args.exposed_axis_seed is not None:
        with args.exposed_axis_seed.open() as stream:
            seed = np.array([[float(r[k]) for k in ("x","y","height_mm")]
                             for r in csv.DictReader(stream) if r["blocked"] == "False"])
    silhouettes = axis_module.Silhouettes(views,scene["camera"],cal,guide,seed)
    sections, status = axis_module.trace_axis(xyz,silhouettes)
    nodes,votes,grid,density,high_density,states = [],[],[],[],[],[]
    if len(sections)>=5:
        with np.load(args.ridges) as ridges:
            nodes,votes,grid,density,high_density,states = detect(xyz,sections,silhouettes,ridges)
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
              "modeling_views","high_angle_mask_hits","high_angle_views","high_angle_support","local_stem_radius_mm","track_2d_support_views","track_2d_support_sectors","track_shells","height_3d_weight","same_level_candidates"]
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
                   strong_2d_without_track=sum(n["evidence_channel"]=="strong_2d" and not n["track_points"] for n in nodes),
                   section_span_mm=[sections[0]["height_mm"],sections[-1]["height_mm"]] if sections else [],
                   surface_span_mm=[float(xyz[:,2].min()),float(xyz[:,2].max())])
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)


if __name__ == "__main__":
    main()
