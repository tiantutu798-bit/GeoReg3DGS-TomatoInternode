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

axis_module = import_module("14_bfs_axis_candidates_v7")
rgb_module = import_module("14_bfs_rgb_skeleton_v7")


def output(path, rows, fields):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def connected_petiole(xyz, axis, radius, height):
    """Fit a line through a supported near-stem shell and an exterior run."""
    r = np.interp(height,axis[:,2],radius)
    anchor = np.array([np.interp(height,axis[:,2],axis[:,i]) for i in (0,1)] + [height])
    xy = np.column_stack([np.interp(xyz[:,2],axis[:,2],axis[:,i]) for i in (0,1)])
    lateral = xyz[:,:2]-xy
    radial = np.linalg.norm(lateral,axis=1)
    far = r + max(5.,2.4*r)
    good = (radial>=r+.4)&(radial<=far)&(np.abs(xyz[:,2]-height)<max(13.,4.2*r))
    delta, radial, points = lateral[good],radial[good],xyz[good]
    if len(points)<12:
        return None
    near = radial <= r+2.2
    candidates = []
    lo,hi=np.searchsorted(axis[:,2],[height-2,height+2])
    lo,hi=max(0,lo-1),min(hi,len(axis)-1)
    stem_direction=axis[hi]-axis[lo]
    if not np.linalg.norm(stem_direction):
        return None
    stem_direction /= np.linalg.norm(stem_direction)
    dz = points[:,2]-height
    for angle in np.arange(0,360,15):
        az = np.radians(angle)
        forward = np.array([np.cos(az),np.sin(az)])
        across = np.array([-forward[1],forward[0]])
        along = delta@forward
        angle_hit = (along >= .83*radial)&(np.abs(delta@across)<=max(1.25,.55*r))
        if np.sum(near&angle_hit)<4:
            continue
        for slope in np.linspace(-.85,2.6,21):
            mask = angle_hit & (np.abs(dz-slope*along)<=max(1.25,.38*r))
            inner = int(np.sum(near&mask))
            if inner<4 or mask.sum()<11:
                continue
            span = np.ptp(along[mask])
            if span<max(3.7,1.1*r):
                continue
            bins = len(np.unique(np.floor((along[mask]-r)/max(.6,.25*r))))
            if bins<4:
                continue
            selected = points[mask]
            center = selected.mean(axis=0)
            _, singular, vectors = np.linalg.svd(selected-center, full_matrices=False)
            if singular[0]<1.9*singular[1]:
                continue
            direction = vectors[0]
            if direction[:2]@forward<0:
                direction = -direction
            if direction[:2]@forward<.28:
                continue
            matrix = np.column_stack((stem_direction,-direction))
            t,s = np.linalg.lstsq(matrix,center-anchor,rcond=None)[0]
            distance = np.linalg.norm(anchor+t*stem_direction-center-s*direction)
            h3 = height+t*stem_direction[2]
            if s>=0 or distance>1.8 or abs(h3-height)>min(3.8,max(2.2,.95*r)):
                continue
            strength = .65*np.log1p(inner)+.50*bins+.15*np.log1p(mask.sum())-.5*distance-.25*abs(h3-height)
            candidates.append((strength,float(h3),inner,int(mask.sum()),float(distance),float(angle),
                               float(direction[2]/np.linalg.norm(direction[:2]))))
    return max(candidates,default=None)


def detect(xyz, sections, silhouettes, ridges):
    axis = np.array([[r["x"],r["y"],r["height_mm"]] for r in sections])
    radii = np.array([r["radius_mm"] for r in sections])
    grid = np.arange(axis[0,2],axis[-1,2]+.01,.25)
    pos = np.column_stack([np.interp(grid,axis[:,2],axis[:,j]) for j in (0,1)]+[grid])
    rr = np.interp(grid,axis[:,2],radii)
    blocked = np.interp(grid,axis[:,2],[r["blocked"] for r in sections])>.5
    sfm = silhouettes.sfm(pos)
    scene = silhouettes.camera
    votes, profiles = [], []
    for name, pose, distance in silhouettes.views:
        uv, depth = project(sfm,pose,scene)
        pixels_per_mm = scene["params"][0]/(silhouettes.scale*depth)
        candidates = rgb_module.votes(distance,uv,grid,rr*pixels_per_mm,ridges[name],ridges[name+"__origin"])
        camera_mm = silhouettes.scale*((-pose[:,:3].T@pose[:,3])@silhouettes.rotation.T)+silhouettes.translation
        sector = int((np.degrees(np.arctan2(camera_mm[1]-axis[0,1],camera_mm[0]-axis[0,0]))%360)//30)
        profile = np.zeros(len(grid))
        kept = []
        for h,slope,extent,direct in sorted(candidates,key=lambda q:(-q[3],-q[2])):
            if any(abs(h-old) < 2.4 for old in kept):
                continue
            kept.append(h)
            weight = extent*(1. if direct else .45)
            np.maximum(profile,weight*np.exp(-.5*((grid-h)/(.68 if direct else 1.15))**2),out=profile)
            votes.append(dict(image=name,height_mm=h,slope=slope,lateral=extent,direct=direct,sector=sector,weight=weight))
        profiles.append(profile)
    density = gaussian_filter1d(np.mean(profiles,axis=0),1.)
    peaks, properties = find_peaks(density,distance=9,prominence=.007,height=.034)
    result = []
    for i,prominence in zip(peaks,properties["prominences"]):
        h = grid[i]
        near = [v for v in votes if abs(v["height_mm"]-h)<=1.25]
        view_count = len({v["image"] for v in near})
        sector_count = len({v["sector"] for v in near})
        if view_count<3 or sector_count<3 or (blocked[i] and (view_count<6 or sector_count<4)):
            continue
        fit = connected_petiole(xyz,axis,radii,h)
        if fit is None:
            continue
        strength,h3,near_pts,total_pts,distance,angle,slope = fit
        near.sort(key=lambda v:v["height_mm"])
        cumulative = np.cumsum([v["weight"] for v in near])
        image_h = near[np.searchsorted(cumulative,.5*cumulative[-1])]["height_mm"]
        direct = sum(v["direct"] for v in near)
        blend = .55 if direct>=3 else .70
        fused = np.clip((1-blend)*image_h+blend*h3,axis[0,2],axis[-1,2])
        point = np.array([np.interp(fused,axis[:,2],axis[:,j]) for j in (0,1)]+[fused])
        mask_hits = int(np.sum(silhouettes.clearance(point[None,:])>.10))
        if mask_hits < max(4,.35*len(silhouettes.views)):
            continue
        # Distinct angular support can compensate for a shallow profile peak.
        # A weak shoulder without that support is retained only in the vote log.
        if prominence < .025 and not (sector_count >= 6 and direct >= 4
                                      and view_count >= .28 * len(silhouettes.views)):
            continue
        result.append(dict(x_mm=point[0],y_mm=point[1],z_mm=fused*silhouettes.sign,height_mm=fused,
                           relative_height=fused/axis[-1,2], score=float(density[i]), peak_prominence=float(prominence),
                           silhouette_views=view_count,silhouette_sectors=sector_count,direct_views=direct,
                           near_stem_points=near_pts,track_points=total_pts,track_line_distance_mm=distance,
                           track_azimuth_deg=angle,track_slope=slope,track_strength=strength,
                           image_height_mm=image_h,track_height_mm=h3,
                           modeling_mask_hits=mask_hits,modeling_views=len(silhouettes.views),
                           local_stem_radius_mm=float(np.interp(fused,axis[:,2],radii))))
    # Width-scaled nonmaximum suppression restrains duplicate axial solutions
    # from the same azimuth without enforcing a date-specific spacing.
    def distinct(a,b):
        gap=abs(a["height_mm"]-b["height_mm"])
        thickness=min(a["local_stem_radius_mm"],b["local_stem_radius_mm"])
        azimuth=abs((a["track_azimuth_deg"]-b["track_azimuth_deg"]+180)%360-180)
        return gap>=max(2.4,1.1*thickness) and (azimuth>35 or gap>=max(3.3,2.*thickness))

    nodes = []
    for candidate in sorted(result,key=lambda r:r["score"]+.02*r["track_strength"],reverse=True):
        if all(distinct(candidate,n) for n in nodes):
            nodes.append(candidate)
    return sorted(nodes,key=lambda n:n["height_mm"]), votes, grid, density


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
              "modeling_views","local_stem_radius_mm"]
    output(args.output/"nodes.csv",nodes,fields)
    output(args.output/"edges.csv",edges,["edge","lower","upper","chord_mm","relative_height","organ_angle_deg","confidence","bridged_axis_sections"])
    output(args.output/"silhouette_vote_profile.csv",[dict(height=h,score=s) for h,s in zip(grid,density)],["height","score"])
    output(args.output/"petiole_view_votes.csv",votes,["image","height_mm","slope","lateral","direct","sector","weight"])
    summary = dict(axis_status=status,sections=len(sections),blocked_sections=sum(s["blocked"] for s in sections),
                   predicted_nodes=len(nodes),candidate_edges=len(edges),surface_source=str(args.surface),
                   section_span_mm=[sections[0]["height_mm"],sections[-1]["height_mm"]] if sections else [],
                   surface_span_mm=[float(xyz[:,2].min()),float(xyz[:,2].max())])
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)


if __name__ == "__main__":
    main()
