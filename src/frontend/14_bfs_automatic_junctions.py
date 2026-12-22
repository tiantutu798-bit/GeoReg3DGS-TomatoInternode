"""Find candidate petiole insertions from a fixed, metric plant surface."""
import argparse
import csv
from importlib import import_module
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from phase2_geometry import project

axis_backend = import_module("14_bfs_axis_candidates")
rgb_backend = import_module("14_bfs_rgb_skeleton")


def csv_out(path,rows,fields):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)


def branch_tracks(xyz, axis):
    """Vote for a 3D trace that leaves the stem and extends through radial shells."""
    dz=.6
    rin=np.array([2.1,3.1,4.1,5.1,6.1,7.1,8.1,9.1])
    zr=np.arange(axis[0,2]-.6,axis[-1,2]+1.8,dz)
    center=np.column_stack([np.interp(xyz[:,2],axis[:,2],axis[:,i]) for i in (0,1)])
    lateral=xyz[:,:2]-center
    radius=np.linalg.norm(lateral,axis=1)
    az=np.arctan2(lateral[:,1],lateral[:,0])
    hits=[]
    for deg in np.arange(0,360,15):
        d=np.radians(deg)
        ang=np.abs(np.angle(np.exp(1j*(az-d))))<np.radians(24)
        use=ang&(radius>=rin[0])&(radius<rin[-1]+1.)
        if use.sum()<25:
            continue
        raw=np.histogram2d(radius[use],xyz[use,2],bins=[np.r_[rin,rin[-1]+1],np.r_[zr,zr[-1]+dz]])[0]
        hist=gaussian_filter1d(raw,1.05,axis=1)
        hist/=np.maximum(2.0,np.percentile(hist,87,axis=1,keepdims=True))
        hist=np.sqrt(np.minimum(hist,3.5))
        scores=[]
        slopes=np.linspace(-.65,2.8,24)
        for slope in slopes:
            votes=np.array([np.interp(zr+slope*(r+.5),zr,h,left=0,right=0) for r,h in zip(rin,hist)])
            connected=(votes>=.45).sum(axis=0)
            inner=(votes[:3]>=.45).sum(axis=0)
            value=np.mean(votes,axis=0)+.085*connected
            scores.append(np.where((connected>=6)&(inner>=2),value,0))
        scores=np.asarray(scores)
        peak=scores.max(axis=0)
        for i in find_peaks(peak,distance=3,prominence=.30,height=1.28)[0]:
            if zr[i]<axis[0,2] or zr[i]>axis[-1,2]-1:
                continue
            hits.append(dict(height=float(zr[i]),azimuth=float(deg),slope=float(slopes[np.argmax(scores[:,i])]),
                             score=float(peak[i])))
    if not hits:
        return []
    # Merge nearby heights across projections of the same petiole. Require
    # multiple azimuths and represent opposite leaves at the same level once.
    clusters=[]
    for q in sorted(hits,key=lambda x:-x["score"]):
        near=next((g for g in clusters if abs(g[0]["height"]-q["height"])<=1.25),None)
        if near is None:
            clusters.append([q])
        else:
            near.append(q)
    result=[]
    for g in clusters:
        if len({q["azimuth"] for q in g})<2:
            continue
        h=float(np.average([q["height"] for q in g],weights=[q["score"]**3 for q in g]))
        result.append((h,g))
    return sorted(result)


def center_stem_sections(xyz, axis):
    """Reduce one-sided surface bias using angularly balanced section fits."""
    corrections=np.zeros_like(axis[:,:2])
    for i,(x,y,z) in enumerate(axis):
        origin=np.array([x,y])
        offsets=xyz[np.abs(xyz[:,2]-z)<.9,:2]-origin
        rr=np.linalg.norm(offsets,axis=1)
        offsets=offsets[rr<3.25]
        if len(offsets)<30:
            continue
        angle=np.arctan2(offsets[:,1],offsets[:,0])
        sectors=(np.floor((angle+np.pi)*4/np.pi).astype(int)%8)
        n=np.bincount(sectors,minlength=8)
        if (n>=3).sum()<5:
            continue
        weights=np.sqrt(len(offsets)/(n[sectors]*np.count_nonzero(n)))
        def objective(q):
            residual=np.linalg.norm(offsets-q[:2],axis=1)-q[2]
            return np.r_[weights*residual,4.*q[:2]]
        result=least_squares(objective,[0,0,1.6],bounds=([-1.,-1.,.4],[1.,1.,3.]),
                             loss="soft_l1",f_scale=.45)
        if np.median(np.abs(objective(result.x)[:-2]))<.65:
            corrections[i]=result.x[:2]
    aligned=axis.copy()
    aligned[:,:2]+=gaussian_filter1d(corrections,1.,axis=0)
    return aligned


def refine_screen_junctions(measured, uv, px_per_mm):
    """Intersect a visible 2-D petiole direction with the local projected stem."""
    shape=np.array([v[:2] for v in measured])
    distances,nearest=cKDTree(uv).query(shape)
    refined=[]
    for row,distance,ix in zip(measured,distances,nearest):
        point=np.asarray(row[:2])
        dirs=np.asarray(row[2])
        if len(dirs)!=3 or distance>px_per_mm[ix]*1.5:
            refined.append(point)
            continue
        tangent=uv[min(len(uv)-1,ix+4)]-uv[max(0,ix-4)]
        tangent/=max(1e-6,np.linalg.norm(tangent))
        rays=np.column_stack([np.cos(dirs),np.sin(dirs)])
        cosine=rays@tangent
        up,down=int(np.argmax(cosine)),int(np.argmin(cosine))
        if up==down or cosine[up]<.65 or cosine[down]>-.65:
            refined.append(point)
            continue
        direction=rays[3-up-down]
        cross=lambda x,y: x[0]*y[1]-x[1]*y[0]
        denom=cross(tangent,direction)
        if abs(denom)<.39:
            refined.append(point)
            continue
        center=uv[ix]+tangent*cross(point-uv[ix],direction)/denom
        if np.linalg.norm(center-point)<=px_per_mm[ix]*1.8:
            refined.append(center)
        else:
            refined.append(point)
    return refined


def silhouette_tracks(axis, poses, camera, rotation, translation, scale, sign, measurements, intersect):
    """Locate repeated silhouette branch junctions along the metric main axis."""
    grid=np.arange(axis[0,2],axis[-1,2]+.05,.20)
    xy=np.column_stack([np.interp(grid,axis[:,2],axis[:,i]) for i in (0,1)])
    xyz=np.column_stack([xy,grid*sign])
    sfm=(xyz-translation)@rotation/scale
    densities=[]
    hard=[]
    sector=[]
    for name,pose,_ in poses:
        coords=measurements.get(name,[])
        if not coords:
            continue
        uv,z=project(sfm,pose,camera)
        px_per_mm=camera["params"][0]/(z*scale)
        points=refine_screen_junctions(coords,uv,px_per_mm) if intersect else [row[:2] for row in coords]
        distance,_=cKDTree(points).query(uv)
        sigma=np.maximum(2,px_per_mm*.65)
        densities.append(np.exp(-.5*(distance/sigma)**2))
        hard.append(distance<1.2*sigma)
        center=-pose[:,:3].T@pose[:,3]
        center=scale*(center@rotation.T)+translation
        sector.append(int(((np.degrees(np.arctan2(center[1]-axis[0,1],center[0]-axis[0,0]))+360)%360)//30))
    if len(densities)<6:
        return [],[]
    density=np.array(densities)
    hard=np.array(hard)
    sector=np.array(sector)
    angular_support=sum(hard[sector==s].any(axis=0) for s in np.unique(sector))
    support=hard.sum(axis=0)
    smooth=gaussian_filter1d(density.mean(axis=0),1.20)
    peaks=find_peaks(smooth,distance=9,prominence=.028,height=.085)[0]
    results=[]
    for ix in peaks:
        if support[ix]<4 or angular_support[ix]<3:
            continue
        results.append((float(grid[ix]),float(smooth[ix]),int(support[ix]),int(angular_support[ix])))
    return results,list(zip(grid,smooth,support,angular_support))


def medial_petiole_tracks(axis, radii, views, camera, rotation, translation, scale, sign, shell_tracks, ridges):
    grid = np.arange(axis[0, 2], axis[-1, 2] + .05, .20)
    xy = np.column_stack([np.interp(grid, axis[:, 2], axis[:, i]) for i in (0, 1)])
    stem = np.column_stack([xy, grid * sign])
    sfm = (stem - translation) @ rotation / scale
    blocked = np.zeros(len(grid), bool)
    for a, b in zip(axis[:-1, 2], axis[1:, 2]):
        if b - a > 1.26:
            blocked |= (grid > a) & (grid < b)
    rows = []
    for name, pose, distance in views:
        uv, depth = project(sfm, pose, camera)
        px_per_mm = camera["params"][0] / (depth * scale)
        votes = rgb_backend.petiole_votes(distance, uv, grid, px_per_mm,
                                          np.interp(grid, axis[:, 2], radii),
                                          ridges[name], ridges[name+"__origin"])
        center = scale * ((-pose[:, :3].T @ pose[:, 3]) @ rotation.T) + translation
        angle = np.degrees(np.arctan2(center[1] - axis[0, 1], center[0] - axis[0, 0]))
        sector = int((angle % 360) // 30)
        for h, slope, direct, axil, lateral in votes:
            i = np.argmin(abs(grid - h))
            if blocked[i]:
                continue
            support = 0.
            tangent = uv[min(len(grid) - 1, i + 4)] - uv[max(0, i - 4)]
            span = np.linalg.norm(tangent)
            if span < 1e-6:
                continue
            tangent /= span
            for shell_height, tracks in shell_tracks:
                if abs(shell_height - h) > 1.8:
                    continue
                for track in tracks:
                    azimuth = np.radians(track["azimuth"])
                    step = np.array([np.cos(azimuth), np.sin(azimuth), track["slope"] * sign])
                    remote, _ = project(sfm[i] + (step @ rotation) / scale, pose, camera)
                    ray = remote - uv[i]
                    shell_lateral = abs(ray[0] * tangent[1] - ray[1] * tangent[0])
                    if shell_lateral > .35 * px_per_mm[i]:
                        projected_slope = ray @ tangent / shell_lateral
                        support = max(support, np.exp(-.5 * ((projected_slope - slope) / .75)**2)
                                      * np.exp(-.5 * ((shell_height - h) / 1.1)**2))
            rows.append(dict(image=name, height_mm=h, slope=slope, direct=direct,
                             upper_axil_height_mm=axil, sector=sector, lateral=lateral,
                             shell_support=support, weight=(1. if direct else .55) * (1 + .3 * support)))
    # Within one view, keep the strongest vote from a local group of fragments.
    by_image = {name: [] for name, _, _ in views}
    for row in sorted(rows, key=lambda q: (-q["weight"], -q["lateral"])):
        retained = by_image[row["image"]]
        if all(abs(row["height_mm"] - other["height_mm"]) >= 2.4 for other in retained):
            retained.append(row)
    rows = [row for retained in by_image.values() for row in retained]
    profiles = {name: np.zeros(len(grid)) for name, _, _ in views}
    for row in rows:
        sigma = .65 if row["direct"] else .85
        kernel = row["weight"] * np.exp(-.5 * ((grid - row["height_mm"]) / sigma)**2)
        profile = profiles[row["image"]]
        np.maximum(profile, kernel, out=profile)
    support = np.zeros(len(grid), dtype=int)
    angles = np.zeros(len(grid), dtype=int)
    for i, h in enumerate(grid):
        near = [q for q in rows if abs(q["height_mm"] - h) <= 1.1]
        support[i] = len({q["image"] for q in near})
        angles[i] = len({q["sector"] for q in near})
    density = np.mean(list(profiles.values()), axis=0)
    density[blocked] = 0.
    transitions = np.flatnonzero(blocked[1:] != blocked[:-1]) + 1
    for segment in np.split(np.arange(len(grid)), transitions):
        if len(segment) and not blocked[segment[0]]:
            density[segment] = gaussian_filter1d(density[segment], 1.15)
    peaks = find_peaks(density, distance=12, prominence=.030, height=.085)[0]
    results = []
    for i in peaks:
        if support[i] < 4 or angles[i] < 3:
            continue
        local = sorted((q for q in rows if abs(q["height_mm"] - grid[i]) <= 1.1),
                       key=lambda q: q["height_mm"])
        weight = np.cumsum([q["weight"] * (1. if q["lateral"] >= .55 else .60) for q in local])
        h = local[np.searchsorted(weight, weight[-1] / 2)]["height_mm"]
        results.append((float(h), float(density[i]), int(support[i]), int(angles[i])))
    return results, list(zip(grid, density, support, angles)), rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("surface","pose","calibration","masks","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--silhouette",type=Path)
    p.add_argument("--stem-radius-correction",action="store_true")
    p.add_argument("--petiole-intersection",action="store_true")
    p.add_argument("--center-sections",action="store_true")
    p.add_argument("--medial-petiole", type=Path, metavar="RIDGE_CACHE")
    a=p.parse_args()
    if a.medial_petiole and (a.silhouette or a.center_sections or a.stem_radius_correction or a.petiole_intersection):
        p.error("--medial-petiole uses its own model-view geometry")
    a.output.mkdir(parents=True,exist_ok=False)
    calibration=json.loads(a.calibration.read_text())
    sign=calibration["board_plant_side_z_sign"]
    data=PlyData.read(str(a.surface))["vertex"].data
    xyz=np.column_stack([data[k] for k in "xyz"]).astype(float)
    xyz[:,2]*=sign
    xyz=xyz[xyz[:,2]>1.8]
    _,voxel=np.unique(np.floor(xyz/.45).astype(np.int32),axis=0,return_index=True)
    xyz=xyz[voxel]
    slices,status=axis_backend.trace_directional(xyz)
    axes=np.array([[s["x"],s["y"],s["height_mm"]] for s in slices])
    if a.center_sections and len(axes)>=5:
        axes=center_stem_sections(xyz,axes)
        for row,point in zip(slices,axes):
            row.update(x=point[0],y=point[1])
    scene=json.loads(a.pose.read_text())
    s=calibration["scale_mm_per_sfm_unit"]
    rotation=np.array(calibration["rotation"])
    translation=np.array(calibration["translation_mm"])
    import cv2
    views=[]
    distances=[]
    for frame in scene["images"]:
        if frame["split"]!="modeling":
            continue
        plant=cv2.imread(str(a.masks/"plant_masks"/(frame["image"]+".png")),cv2.IMREAD_GRAYSCALE)
        if plant is None:
            raise FileNotFoundError(f"Missing modeling mask: {frame['image']}")
        pose = np.array(frame["world_to_camera"])
        views.append((frame["image"],pose,cv2.dilate(plant,np.ones((7,7),np.uint8))))
        if a.medial_petiole:
            distance = cv2.distanceTransform((plant > 0).astype(np.uint8), cv2.DIST_L2, 5)
            distances.append((frame["image"], pose, distance))
    if a.medial_petiole and len(axes) >= 5:
        axes = axis_backend.center_on_silhouettes(
            axes, [row["radius_mm"] for row in slices], distances, scene["camera"], rotation, translation, s, sign)
        for row, point in zip(slices, axes):
            row.update(x=point[0], y=point[1])
    csv_out(a.output/"sections.csv",slices,["x","y","height_mm","stem_points","lateral_points","radius_mm","lateral_index"])
    nodes=[]
    track_rows=[]
    overlays=[]
    detector=branch_tracks(xyz,axes) if len(axes)>=5 else []
    signs={}
    if (a.silhouette or a.medial_petiole) and len(axes)>=5:
        if a.medial_petiole:
            with np.load(a.medial_petiole) as ridges:
                recovered, profile, votes = medial_petiole_tracks(
                    axes, [row["radius_mm"] for row in slices], distances,
                    scene["camera"], rotation, translation, s, sign, detector, ridges)
            csv_out(a.output/"petiole_view_votes.csv", votes,
                    ["image","height_mm","slope","direct","upper_axil_height_mm","sector","lateral","shell_support","weight"])
        else:
            measurements={}
            with a.silhouette.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    measurements.setdefault(row["image"],[]).append(
                        (float(row["u_px"]),float(row["v_px"]),json.loads(row.get("directions_rad","[]"))))
            recovered,profile=silhouette_tracks(axes,views,scene["camera"],rotation,translation,s,sign,measurements,a.petiole_intersection)
        csv_out(a.output/"silhouette_vote_profile.csv",
                [dict(height=h,score=score,views=v,azimuth_sectors=q) for h,score,v,q in profile],
                ["height","score","views","azimuth_sectors"])
        old=detector
        detector=[]
        for height,score,images,coverage in recovered:
            nearest=min(old,key=lambda r:abs(r[0]-height),default=None)
            tracks=nearest[1] if nearest and abs(nearest[0]-height)<(1.8 if a.medial_petiole else 5) else []
            signs[height]=(score,images,coverage)
            detector.append((height,tracks))
    for peak_height,tracks in detector:
        # The image skeleton marks the center of the merged silhouette,
        # typically displaced up an ascending petiole from its stem insertion.
        h=peak_height
        if a.stem_radius_correction and a.silhouette:
            rad=np.interp(peak_height,axes[:,2],[row["radius_mm"] for row in slices])
            h=max(axes[0,2],peak_height-min(1.8,.68*rad))
        point=np.array([np.interp(h,axes[:,2],axes[:,i]) for i in (0,1)]+[h*sign])
        pos=(point-translation)@rotation/s
        count=0
        uv_rows=[]
        for name,pose,mask in views:
            uv,z=project(pos,pose,scene["camera"])
            u,v=np.rint(uv).astype(int)
            present=bool(z>0 and 0<=u<mask.shape[1] and 0<=v<mask.shape[0] and mask[v,u]>0)
            count+=present
            uv_rows.append((name,uv,present))
        if count<max(6,.32*len(views)):
            continue
        node=f"N{len(nodes)+1:02}"
        leader=max(tracks,key=lambda q:q["score"],default=None)
        silhouette_score,silhouette_hits,silhouette_sectors=signs.get(peak_height,(0,0,0))
        nodes.append(dict(node=node,x_mm=point[0],y_mm=point[1],z_mm=point[2],height_mm=h,
                          relative_height=h/axes[-1,2],azimuth=leader["azimuth"] if leader else "",
                          score=silhouette_score if (a.silhouette or a.medial_petiole) else leader["score"],
                          shell_tracks=len(tracks),modeling_mask_hits=count,modeling_views=len(views),
                          silhouette_views=silhouette_hits,silhouette_sectors=silhouette_sectors,
                          silhouette_peak_height_mm=peak_height))
        for q in tracks:
            track_rows.append(dict(node=node,**q))
        for name,uv,present in uv_rows:
            overlays.append(dict(node=node,image=name,u_px=uv[0],v_px=uv[1],foreground_support=present))
    edges=[]
    for first,last in zip(nodes,nodes[1:]):
        within=axes[(axes[:,2]>=first["height_mm"]-1.25)&(axes[:,2]<=last["height_mm"]+1.25),2]
        if len(within)<2 or np.diff(within).max()>1.26:
            continue
        fields=["x_mm","y_mm","z_mm"]
        chord=float(np.linalg.norm([first[k]-last[k] for k in fields]))
        angle=abs((last["azimuth"]-first["azimuth"]+180)%360-180) if first["azimuth"]!="" and last["azimuth"]!="" else ""
        edges.append(dict(edge=first["node"]+"-"+last["node"],lower=first["node"],upper=last["node"],
                          chord_mm=chord,relative_height=.5*(first["relative_height"]+last["relative_height"]),
                          organ_angle_deg=angle,confidence=min(first["score"],last["score"])))
    csv_out(a.output/"nodes.csv",nodes,["node","x_mm","y_mm","z_mm","height_mm","relative_height","azimuth","score","shell_tracks","modeling_mask_hits","modeling_views","silhouette_views","silhouette_sectors","silhouette_peak_height_mm"])
    csv_out(a.output/"edges.csv",edges,["edge","lower","upper","chord_mm","relative_height","organ_angle_deg","confidence"])
    csv_out(a.output/"shell_tracks.csv",track_rows,["node","height","azimuth","slope","score"])
    csv_out(a.output/"modeling_reprojection.csv",overlays,["node","image","u_px","v_px","foreground_support"])
    (a.output/"summary.json").write_text(json.dumps(dict(sections=len(axes),axis_status=status,predicted_nodes=len(nodes),
                                                        candidate_edges=len(edges),reference_data_in_prediction=False),indent=2)+"\n")
    print(a.output.name, len(axes), len(nodes), len(edges), flush=True)


if __name__=="__main__":
    main()
