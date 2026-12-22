"""Ground-referenced main-axis tracing and attached lateral roots in native millimetres."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from stage5_pcc_v4_centerline import Axis
from stage7_e5cd_predict import voxel


def ground(xyz, s):
    z = xyz[:,2]
    lower = float(z.min())
    bottom = z[z <= lower+s["floor_band"]]
    bins = np.floor((bottom-lower)/s["floor_bin"]).astype(int)
    peak = lower+(np.argmax(np.bincount(bins))+.5)*s["floor_bin"]
    fit = voxel(xyz[np.abs(z-peak)<=s["floor_fit_band"]], s["floor_fit_voxel"])
    origin = np.median(fit[:,:2],axis=0) if len(fit) else np.median(xyz[:,:2],axis=0)
    coeff = np.array([0.,0.,peak])
    status = "horizontal_low_support"
    if len(fit)>=s["floor_min_inliers"]:
        design = np.column_stack((fit[:,:2]-origin,np.ones(len(fit))))
        mask = np.ones(len(fit),dtype=bool)
        for _ in range(s["floor_fit_iterations"]):
            a = np.linalg.lstsq(design[mask],fit[mask,2],rcond=None)[0]
            mask = abs(design@a-fit[:,2])<=s["floor_residual"]
            if mask.sum()<s["floor_min_inliers"]:
                break
        if mask.sum()>=s["floor_min_inliers"] and np.ptp(fit[mask,:2],axis=0).min()>=s["floor_min_xy_span"]:
            if np.degrees(np.arctan(np.linalg.norm(a[:2])))<=s["floor_tilt_deg"]:
                coeff,status=a,"robust_plane"
            else:
                status="horizontal_tilt_guard"
    return coeff,origin,float(peak),status


def ground_z(points, coeff, origin):
    return (points[...,:2]-origin)@coeff[:2]+coeff[2]


def unit(a):
    return a/max(np.linalg.norm(a),1e-12)


def seed(points, h, minimum, s):
    base = points[(h>=minimum)&(h<=s["base_height"])]
    if len(base)<s["min_slice_points"]:
        return None
    cells = np.floor(base[:,:2]/s["base_cell"]).astype(int)
    unique, ids, counts = np.unique(cells,axis=0,return_inverse=True,return_counts=True)
    centers = (unique+.5)*s["base_cell"]
    xy_tree=cKDTree(base[:,:2])
    results=[]
    for i in np.argsort(-counts,kind="stable")[:s["base_trials"]]:
        p=base[xy_tree.query_ball_point(centers[i],s["base_radius"])]
        if len(p)<s["min_slice_points"]:
            continue
        levels=np.unique(np.floor(p[:,2]/s["step"]))
        if len(levels)<s["base_min_levels"]:
            continue
        low=float(np.quantile(p[:,2],.22))
        low_points=p[abs(p[:,2]-low)<=s["step"]]
        if len(low_points)>=s["min_slice_points"]:
            start=np.median(low_points,axis=0)
            results.append((len(levels),len(p),start))
    return max(results,key=lambda item:item[:2])[2] if results else None


def section(tree, points, center, tangent, s):
    ix=tree.query_ball_point(center, np.hypot(s["core_radius"],s["slice_half"]))
    normal=unit(np.cross(tangent,np.eye(3)[np.argmin(abs(tangent))]))
    basis=np.stack((normal,np.cross(tangent,normal)),axis=1)
    off=points[ix]-center
    radial=off[abs(off@tangent)<=s["slice_half"]]@basis
    radial=radial[np.linalg.norm(radial,axis=1)<=s["core_radius"]]
    if len(radial)<s["min_slice_points"]:
        return None
    # Radius and offset are constrained because only part of a laser section is visible.
    maxshift=s["section_shift"]
    def residual(val):
        return np.r_[np.linalg.norm(radial-val[:2],axis=1)-val[2], s["center_penalty"]*val[:2]]
    radius=np.clip(np.median(np.linalg.norm(radial,axis=1)),*s["radius_bounds"])
    estimate=least_squares(residual,[0.,0.,radius],
        bounds=([-maxshift,-maxshift,s["radius_bounds"][0]],[maxshift,maxshift,s["radius_bounds"][1]]),
        loss="soft_l1",f_scale=s["section_loss"],max_nfev=30).x
    off=radial-estimate[:2]
    fit=abs(np.linalg.norm(off,axis=1)-estimate[2])<=s["section_residual"]
    if fit.sum()<s["min_slice_points"] or fit.mean()<s["min_slice_fraction"]:
        return None
    angles=np.arctan2(off[fit,1],off[fit,0])
    sectors=len(np.unique(np.floor((angles+np.pi)*4/np.pi).astype(int)%8))
    if sectors<s["min_trace_sectors"] or np.linalg.norm(estimate[:2])>maxshift:
        return None
    return center+basis@estimate[:2],float(estimate[2])


@dataclass
class Trace:
    axis: object
    stations: np.ndarray
    s_mm: np.ndarray
    radii: np.ndarray
    measured: np.ndarray
    bridges: list
    terminal: str

    def radius(self, arc):
        return np.interp(arc,self.s_mm,self.radii)


def trace(points, heights, minimum, s):
    start=seed(points,heights,minimum,s)
    if start is None:
        return None
    tree=cKDTree(points)
    vertical=np.array([0.,0.,1.])
    first=section(tree,points,start,vertical,s)
    if first is None:
        return None
    records=[first[0]]
    radii=[first[1]]
    tangent=vertical
    bridges=[]
    seen=[True]
    at=records[0]
    stop="upper_extent"
    limit=float(np.quantile(points[:,2],s["upper_extent_quantile"]))+s["step"]
    max_gaps=int(s["max_bridge"]/s["step"])
    for _ in range(s["trace_steps_limit"]):
        found=False
        for k in range(1,max_gaps+1):
            guess=at+k*s["step"]*tangent
            if guess[2]>limit:
                break
            loc=section(tree,points,guess,tangent,s)
            if loc is None:
                continue
            direction=unit(loc[0]-at)
            if direction[2]<s["min_up"] or direction@tangent<s["turn_cos"]:
                continue
            if k>1:
                nxt=section(tree,points,loc[0]+s["step"]*direction,direction,s)
                if nxt is None or unit(nxt[0]-loc[0])@direction<s["turn_cos"]:
                    continue
                bridges.append(dict(z_from=float(at[2]),z_to=float(loc[0][2]),
                                    extrapolated_mm=float(k*s["step"])))
                for fraction in np.arange(1,k)/k:
                    records.append(at+(loc[0]-at)*fraction)
                    radii.append(radii[-1]+(loc[1]-radii[-1])*fraction)
                    seen.append(False)
            records.append(loc[0])
            radii.append(loc[1])
            seen.append(True)
            tangent=unit(s["tangent_inertia"]*tangent+(1-s["tangent_inertia"])*direction)
            at=loc[0]
            found=True
            break
        if not found:
            stop="upper_extent" if at[2]+s["step"]>=limit else "no_reacquired_core"
            break
    if len(records)<s["base_min_levels"]:
        return None
    nodes=np.asarray(records)
    smooth=gaussian_filter1d(nodes,s["smooth_sigma"],axis=0,mode="nearest")
    smooth[[0,-1]]=nodes[[0,-1]]
    lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(smooth,axis=0),axis=1))]
    stations=np.linspace(0,lengths[-1],max(2,int(np.ceil(lengths[-1]/s["step"]))+1))
    xyz=np.column_stack([np.interp(stations,lengths,smooth[:,k]) for k in range(3)])
    # Store the actual polyline arclength after resampling.
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    nearest=np.argmin(abs(stations[:,None]-lengths),axis=1)
    return Trace(Axis(xyz),xyz,arc,np.interp(stations,lengths,median_filter(radii,size=3,mode="nearest")),
                 np.asarray(seen)[nearest],bridges,stop)


def components(points, radius):
    tree=cKDTree(points)
    pairs=tree.query_pairs(radius,output_type="ndarray")
    graph=csr_matrix((np.ones(len(pairs),dtype=np.int8),(pairs[:,0],pairs[:,1])),
                     shape=(len(points),len(points)))
    count, ids=connected_components(graph,directed=False)
    order=np.argsort(ids,kind="stable")
    borders=np.r_[0,np.cumsum(np.bincount(ids,minlength=count))]
    return (order[a:b] for a,b in zip(borders,borders[1:]))


def branch_nodes(points, path, condition, s):
    axis=path.axis
    u,rad=axis.locate(points)
    arc=u*axis.length
    local_radius=path.radius(arc)
    inner=np.maximum(s["branch_inner_floor"],local_radius+s["branch_shell_offset"])
    outer=np.maximum(s["branch_outer_a_floor"],local_radius+s["branch_outer_a_offset"]) if condition=="A" else s["branch_outer_b"]
    t0,t1=(unit(t) for t in axis.curve.derivative()([0.,1.]))
    longitudinal=((u>0)|((points-axis.points[0])@t0>=-s["step"])) & ((u<1)|((points-axis.points[-1])@t1<=s["step"]))
    ix=np.flatnonzero((rad>=inner)&(rad<=outer)&longitudinal)
    # Reacquisition uses genuine inner-shell points and never generated bridge stations.
    cloud=cKDTree(points)
    accepted, reasons=[], {}
    def reject(reason):
        reasons[reason]=reasons.get(reason,0)+1
    for group in components(points[ix],s["link_radius"]) if len(ix) else ():
        group=ix[group]
        if len(group)<s["branch_min_voxels"] or np.ptp(rad[group])<s["branch_radial_span"]:
            reject("small_or_short")
            continue
        proximal=group[rad[group]<=rad[group].min()+s["root_fit_radial_band"]]
        root=group[rad[group]<=rad[group].min()+s["root_band"]]
        if len(proximal)<s["min_root_points"] or np.ptp(rad[proximal])<s["min_root_radial_fit"]:
            reject("insufficient_near_root_direction")
            continue
        outward=points[root]-axis.curve(u[root])
        normal=unit(np.median(outward,axis=0))
        directional=(outward@normal)/np.maximum(rad[root],1e-9)
        if np.median(directional)<s["root_direction_consistency"] or np.ptp(arc[root])>s["max_root_spread"]:
            reject("ambiguous_or_multiple_roots")
            continue
        slope,intercept=np.linalg.lstsq(np.column_stack([rad[proximal],np.ones(len(proximal))]),
                                       arc[proximal],rcond=None)[0]
        d0=float(np.median(rad[root]))
        s0=float(np.median(arc[root]))
        a=s0-slope*d0
        if abs(a-s0)>s["max_root_extrapolation"] or not 0<a<axis.length:
            reject("unbounded_root_intersection")
            continue
        attach=axis.curve(a/axis.length)
        nearest=int(np.argmin(abs(path.s_mm-a)))
        if not path.measured[nearest]:
            reject("root_on_bridged_station")
            continue
        surface=path.radius(a)
        checks=np.linspace(surface+.25,d0,s["root_connection_probes"])
        station=(a+slope*checks)/axis.length
        if np.any((station<0)|(station>1)):
            reject("root_outside_trace")
            continue
        points_on_ray=axis.curve(station)+checks[:,None]*normal
        counts=cloud.query_ball_point(points_on_ray,s["root_connection_radius"],return_length=True)
        if np.any(counts<s["root_connection_points"]):
            reject("no_surface_reconnection")
            continue
        xyz=points[group]
        confidence=min(1.,len(group)/s["confidence_voxel_scale"])*float(np.median(directional))
        accepted.append(dict(axis_point_mm=attach.tolist(),attachment_mm=attach.tolist(),arc_mm=float(a),
            direction=unit(np.mean(xyz,axis=0)-attach).tolist(),azimuth_rad=float(np.arctan2(normal[1],normal[0])),
            attach_height=float(a/axis.length),bbox_mm=[xyz.min(axis=0).tolist(),xyz.max(axis=0).tolist()],
            centroid_mm=np.mean(xyz,axis=0).tolist(),confidence=confidence,branch_count=1,
            root_radial_mm=d0,root_probe_counts=counts.tolist(),root_fit_intercept_mm=float(intercept)))
    merged=[]
    # Compare every member with the first root in its group to avoid chained mergers.
    for n in sorted(accepted,key=lambda row:row["arc_mm"]):
        if merged and n["arc_mm"]-merged[-1][0]["arc_mm"]<s["merge_arc"]:
            merged[-1].append(n)
        else:
            merged.append([n])
    nodes=[]
    for i, group in enumerate(merged,1):
        strongest=max(group,key=lambda row:row["confidence"])
        a=float(np.average([r["arc_mm"] for r in group],weights=[r["confidence"] for r in group]))
        p=axis.curve(a/axis.length).tolist()
        nodes.append(dict(strongest,id=i,arc_mm=a,branch_count=len(group),axis_point_mm=p,attachment_mm=p,
                          attach_height=a/axis.length,merged_branch_roots_mm=[r["arc_mm"] for r in group]))
    keep=(rad<=np.maximum(s["surface_floor"],s["surface_radius_multiplier"]*local_radius))&longitudinal
    return nodes, points[keep], reasons


def test_geometry(s):
    z=np.arange(5,68,.7)
    angles=np.linspace(0,2*np.pi,36,endpoint=False)
    zz,aa=np.meshgrid(z,angles,indexing="ij")
    tube=np.c_[.002*zz.ravel()**2+2.3*np.cos(aa.ravel()),2.3*np.sin(aa.ravel()),zz.ravel()]
    xx,yy=np.meshgrid(np.arange(-35,35,1.2),np.arange(-35,35,1.2))
    soil=np.c_[xx.ravel(),yy.ravel(),(.035*xx-.025*yy).ravel()]
    coef,origin,_,state=ground(np.vstack((soil,tube)),s)
    assert state=="robust_plane" and np.max(abs(ground_z(soil,coef,origin)-soil[:,2]))<.02
    raw=np.vstack((soil,tube))
    h=raw[:,2]-ground_z(raw,coef,origin)
    xyz=voxel(raw[h>s["floor_clearance"]],s["voxel"])
    t=trace(xyz,xyz[:,2]-ground_z(xyz,coef,origin),s["floor_clearance"],s)
    assert t is not None and t.stations[-1,2]>54 and all(t.measured)
    gap=xyz[(xyz[:,2]<30)|(xyz[:,2]>37)]
    g=trace(gap,gap[:,2]-ground_z(gap,coef,origin),s["floor_clearance"],s)
    assert g is not None and g.bridges and len(g.stations[~g.measured])>=2 and g.stations[-1,2]>51
    off=xyz[(xyz[:,2]<30)|(xyz[:,2]>51)]
    g=trace(off,off[:,2]-ground_z(off,coef,origin),s["floor_clearance"],s)
    assert g is not None and not g.bridges and g.stations[-1,2]<36

    straight=Axis([[0,0,5],[0,0,60]])
    arc=np.arange(0.,56.)
    path=Trace(straight,np.c_[np.zeros((56,2)),arc+5],arc,np.full(56,2.1),np.ones(56,bool),[],"fixture")
    blend=np.linspace(1.9,16,31)
    section_theta=np.linspace(0,2*np.pi,12,endpoint=False)
    rr,tt=np.meshgrid(blend,section_theta,indexing="ij")
    lateral=np.c_[rr.ravel(),.55*np.cos(tt.ravel()),(27+.75*rr+.55*np.sin(tt)).ravel()]
    detached=lateral[lateral[:,0]>7].copy()
    detached[:,2]+=12
    central=tube.copy()
    central[:,0]-=.002*central[:,2]**2
    nodes,_,reason=branch_nodes(np.vstack([central,lateral,detached]),path,"B",s)
    assert len(nodes)==1, (nodes,reason)
    assert abs(nodes[0]["axis_point_mm"][2]-27)<1.5, nodes
    return ["tilted_soil_mode", "curved_axis_trace", "short_bridge_marked", "long_gap_rejected",
            "oblique_root_backprojection", "detached_branch_rejected"]
