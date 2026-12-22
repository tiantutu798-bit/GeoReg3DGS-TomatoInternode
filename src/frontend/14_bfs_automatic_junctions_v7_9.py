"""Model-only factorial candidates for stem reconstruction and RGB petiole tracking."""
import argparse,json
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData

v76=import_module("14_bfs_automatic_junctions_v7_6")
old=v76.v75
rgb=import_module("14_bfs_rgb_tracks_v7_9")
shell=import_module("14_bfs_shell_first_v7_7")

def rows(path, data, fields):
    old.output(path,data,fields)


def emit(target,sections,nodes,stem,checks,tracks,petiole,surface):
    target.mkdir(parents=True)
    edges=[]
    nodes.sort(key=lambda n:n["height_mm"])
    for j,n in enumerate(nodes,1):
        n["node"]=f"N{j:02}"
    for a,b in zip(nodes,nodes[1:]):
        between=[s for s in sections if a["height_mm"]<s["height_mm"]<b["height_mm"]]
        if any(s["axis_state"]=="hard_blocked" for s in between):
            continue
        edges.append(dict(edge=f'{a["node"]}-{b["node"]}',lower=a["node"],upper=b["node"],
               chord_mm=np.linalg.norm([a[k]-b[k] for k in ("x_mm","y_mm","z_mm")]),
               confidence=min(a["score"],b["score"]),organ_angle_deg=v76.bearing(a,b),
               bridged_axis_sections=sum(s["blocked"] for s in between)))
    rows(target/"sections.csv",sections,v76.SECTIONS)
    rows(target/"nodes.csv",nodes,v76.CORE+v76.EXTRAS)
    rows(target/"edges.csv",edges,("edge","lower","upper","chord_mm","confidence","organ_angle_deg","bridged_axis_sections"))
    rows(target/"stem_fit.csv",stem,("height_mm","dx_mm","dy_mm","adopted","visible_views","fitting_median_px","validation_median_px"))
    rows(target/"stem_view_tracks.csv",checks,("image","sector","fold","height_mm","projected_u","projected_v","rgb_quality","visible"))
    rows(target/"petiole_fit.csv",tracks,("height_mm","seed_height_mm","direction_deg","fitting_sectors","verification_sectors",
                                           "fitting_views","verification_views","held_plane_residual_mm"))
    rows(target/"petiole_view_tracks.csv",[{**x,"uv":x["uv"].tolist()} for x in petiole],
         ("view","image","sector","height_mm","side","quality","uv","hits"))
    (target/"summary.json").write_text(json.dumps(dict(surface_source=str(surface),sections=len(sections),
         predicted_nodes=len(nodes),candidate_edges=len(edges),axis_slices_changed=sum(x["adopted"] for x in stem),
         rgb_proposals=len(tracks),rgb_selected=sum(n["prediction_route"]=="rgb_polyline" for n in nodes)),indent=2)+"\n")


def integrate(nodes, candidates,sections,sil):
    axis=np.array([[s[k] for k in ("x","y","height_mm")] for s in sections])
    kept=list(nodes)
    additions=0
    for c in sorted(candidates,key=lambda r:(-r["sectors"],-r["views"],r["error"],r["height"])):
        h=c["height"]
        j=int(np.argmin(abs(axis[:,2]-h)))
        state=sections[j]["axis_state"]
        if state=="hard_blocked" or (state=="short_interpolated" and c["sectors"]<4):
            continue
        xyz=old.stem_at(axis,h)
        d=dict(x_mm=xyz[0],y_mm=xyz[1],z_mm=xyz[2]*sil.sign,height_mm=h,
               relative_height=h/axis[-1,2],score=.10+.025*c["views"],peak_prominence=.035*c["sectors"],
               axis_state=state,visibility_route="global",evidence_channel="strong_2d",
               direct_views=c["views"],corner_checked_views=0,near_stem_points=0,track_points=0,
               silhouette_views=c["views"],silhouette_sectors=c["sectors"],track_2d_support_views=c["views"],
               track_2d_support_sectors=c["sectors"],track_shells=0,track_azimuth_deg=c["azimuth"],
               track_slope=c["slope"],image_height_mm=h,ray_azimuth_deg=c["azimuth"],ray_axial_residual_mm=c["error"],
               prediction_route="rgb_polyline",local_stem_radius_mm=sections[j]["radius_mm"],same_level_candidates=1)
        d=v76.node_fields(d,"rgb_polyline")
        near=[s for s in kept if abs(s["height_mm"]-h)<3.3]
        if near:
            if len(near)==1:
                x=near[0]
                bearing=v76.bearing(x,d)
                if (x["prediction_route"]!="rgb_polyline" and (x["corner_checked_views"] or 0)<2
                  and bearing is not None and bearing<=42. and c["views"]>=(x["silhouette_views"] or 0)+2
                  and c["sectors"]>=4 and c["error"]<=.8):
                    kept[kept.index(x)]=d
            continue
        if additions>=max(2,int(np.ceil(.24*len(nodes)))) or c["sectors"]<3:
            continue
        kept.append(d)
        additions+=1
    return kept


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("surface","poses","calibration","masks","cache","baseline","output"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    cv2.setNumThreads(1)
    scene=json.loads(a.poses.read_text()); cal=json.loads(a.calibration.read_text())
    cloud=PlyData.read(str(a.surface))["vertex"].data
    xyz=np.column_stack([cloud[k] for k in "xyz"]).astype(float)
    xyz[:,2]*=cal["board_plant_side_z_sign"]
    xyz=xyz[xyz[:,2]>1.8]
    xyz=xyz[np.unique(np.floor(xyz/.45).astype(np.int32),axis=0,return_index=True)[1]]
    photos={}
    views=[]
    for f in scene["images"]:
        if f["split"]!="modeling":
            continue
        name=f["image"]
        mask=cv2.imread(str(a.masks/"plant_masks"/(name+".png")),0)
        photo=cv2.imread(str(a.masks/"images"/name),1)
        if mask is None or photo is None or photo.shape[:2]!=mask.shape:
            raise ValueError(name)
        views.append((name,np.array(f["world_to_camera"]),cv2.distanceTransform((mask>0).astype(np.uint8),cv2.DIST_L2,5)))
        photos[name]=cv2.cvtColor(photo,cv2.COLOR_BGR2LAB)
    guide=json.loads((a.masks/"basal_corridor.json").read_text())["centerline_mm"]
    sil=old.axis_module.Silhouettes(views,scene["camera"],cal,guide)
    base=v76.read(a.baseline/"sections.csv")
    for r in base:
        for k in ("x","y","height_mm","radius_mm"):
            r[k]=float(r[k])
        r["stem_points"]=int(r["stem_points"])
        r["blocked"]=r["blocked"]=="True"
    refined,trace,obs=rgb.stem_trace(base,sil,photos)
    original=[v76.node_fields(r,"v7.5") for r in v76.read(a.baseline/"nodes.csv")]
    def track_new(sections):
        axis=np.array([[s[k] for k in ("x","y","height_mm")] for s in sections])
        shapes=shell.geometric_tracks(axis,np.array([s["radius_mm"] for s in sections]),xyz)
        with np.load(a.cache) as cached:
            return rgb.petiole_tracks(sections,sil,photos,shapes,cached)
    changed=any(r["adopted"] for r in trace)
    if changed:
        with np.load(a.cache) as ridges:
            nd,*_=old.detect(xyz,refined,sil,ridges)
        # Re-extract supported necks on the reconstructed carrier. Keep older
        # candidates where the local section has not moved.
        nodes=[]
        heights=[s["height_mm"] for s in base]
        displacements=[np.hypot(s["dx_mm"],s["dy_mm"]) for s in trace]
        for n in original:
            if np.interp(n["height_mm"],heights,displacements)<=.45:
                nodes.append(dict(n))
        for n in nd:
            if np.interp(n["height_mm"],heights,displacements)>.45 and all(
                    abs(n["height_mm"]-x["height_mm"])>=3.3 for x in nodes):
                nodes.append(v76.node_fields(n,"axis_reextraction"))
    else:
        nodes=[dict(n) for n in original]
    left,raw,proof=track_new(base)
    right,raw2,proof2=track_new(refined) if changed else (left,raw,proof)
    emit(a.output/"axis",refined,[dict(n) for n in nodes],trace,obs,[],[],a.surface)
    emit(a.output/"petiole",base,integrate([dict(n) for n in original],left,base,sil),[],[],proof,raw,a.surface)
    emit(a.output/"combined",refined,integrate([dict(n) for n in nodes],right,refined,sil),trace,obs,proof2,raw2,a.surface)


if __name__=="__main__":
    main()
