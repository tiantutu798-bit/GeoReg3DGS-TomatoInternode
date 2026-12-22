"""Estimate metric stem alignment and report which observation identifies yaw."""
import numpy as np

from ita_anchors_v7_2 import (attachment_features, axial_search, is_relative_weak,
                              salience, span_disagreement, supported_endpoint)
from ita_registration import rigid_fit


def circular_yaw(angles, minimum=2, coherence=.82):
    if len(angles) < minimum:
        return None, None
    phase=np.exp(1j*np.radians(angles)).mean()
    strength=float(abs(phase))
    return (float(np.degrees(np.angle(phase))) if strength>=coherence else None),strength


def board_fit(a,b,offset):
    src,dst=(np.asarray(scan["stem"]).reshape(-1,3) for scan in (a,b))
    if min(len(src),len(dst))<5:
        return None
    low=max(src[0,2]+offset,dst[0,2])
    high=min(src[-1,2]+offset,dst[-1,2])
    overlap=high-low
    if overlap<max(7.,.18*min(np.ptp(src[:,2]),np.ptp(dst[:,2]))):
        return None
    # Prefer the longer mature interval when it meets the same residual test.
    longest=min(72.,.58*overlap)
    for span in sorted({longest,min(longest,32.),min(longest,20.)},reverse=True):
        h=np.linspace(low,low+span,max(13,int(span/2.)))
        p,q=[np.column_stack([np.interp(h-dz,t[:,2],t[:,i]) for i in (0,1)])
             for t,dz in ((src,offset),(dst,0.))]
        pc,qc=p.mean(axis=0),q.mean(axis=0)
        displacement=float(np.linalg.norm(qc-pc))
        x,y=p-pc,q-qc
        rot,_=rigid_fit(x,y)
        prediction=x@rot.T
        rmse=lambda delta:float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
        best=rmse(prediction-y)
        opposite=rmse(prediction+y)
        energy=min(rmse(x),rmse(y))
        observable=(energy>=.65 and opposite-best>=.70 and opposite>=1.30*best
                    and np.linalg.det(rot)>0.)
        rotation=rot if observable else np.eye(2)
        residual=best if observable else rmse(x-y)
        consistent_displacement = displacement<=17. or (observable and span>=32. and best<=2.)
        if residual<=2.7 and consistent_displacement:
            return dict(rotation_xy=rotation.tolist(),translation_xy_mm=(qc-rotation@pc).tolist(),
                        source_centroid_xy_mm=pc.tolist(),target_centroid_xy_mm=qc.tolist(),
                        centroid_displacement_mm=displacement,stem_rmse_mm=residual,
                        opposite_rmse_mm=opposite,stem_horizontal_rms_mm=energy,
                        stem_yaw_deg=float(np.degrees(np.arctan2(rot[1,0],rot[0,0]))) if observable else None,
                        mature_stop_mm=float(h[-1]),sampled_span_mm=float(span),overlap_mm=float(overlap))
    return None


def lower_pairs(a,b,shift,fit):
    stop=fit["mature_stop_mm"]+2.
    left=[n for n in a["nodes"] if n["axis_order"]==0 and n["height"]+shift<=stop]
    right=[n for n in b["nodes"] if n["axis_order"]==0 and n["height"]<=stop]
    if not left or not right:
        return []
    differences=np.abs(np.subtract.outer([n["height"]+shift for n in left],[n["height"] for n in right]))
    pairs=[]
    for i,j in enumerate(differences.argmin(axis=1)):
        if differences[:,j].argmin()==i and differences[i,j]<=4.:
            pairs.append((left[i],right[j],float(differences[i,j])))
    return pairs


def board_alignment(a,b,elapsed):
    options=[]
    for shift in np.arange(-3.5,3.51,.5):
        fit=board_fit(a,b,shift)
        if fit is None:
            continue
        pairs=lower_pairs(a,b,shift,fit)
        errors=[err for x,y,err in pairs if min(salience(x),salience(y))>=.34]
        axis_error=float(np.median(errors)) if errors else 4.
        value=(fit["stem_rmse_mm"]+.36*axis_error+.075*abs(shift)
               +.012*(min(72.,.58*fit["overlap_mm"])-fit["sampled_span_mm"]))
        options.append((value,abs(shift),float(shift),fit,pairs,axis_error))
    if not options:
        return None,None
    _,_,shift,fit,pairs,axis_error=min(options,key=lambda r:r[:3])
    stem_yaw=fit["stem_yaw_deg"]
    anchors=[(x,y) for x,y,err in pairs if err<=2.7 and supported_endpoint(x) and supported_endpoint(y)]
    angles=[y["azimuth"]-x["azimuth"] for x,y in anchors if None not in (x["azimuth"],y["azimuth"])]
    node_yaw,coherence=circular_yaw(angles)
    yaw=stem_yaw if stem_yaw is not None else node_yaw
    yaw_source="stem" if stem_yaw is not None else "nodes" if node_yaw is not None else "unobserved"
    pivot=min(fit["mature_stop_mm"]-shift, float(.70*a["top"]))
    active=max(0.,a["top"]-pivot)
    extension=max(0.,b["top"]-a["top"]-shift)
    # Distribute observed extension through the upper stem, subject to a relative cap.
    slope=min(.35, max(.06*elapsed,.19),extension/active) if active>=7. else 0.
    return dict(fit,converged=True,reason="metric_centered_stem_with_"+yaw_source,
                anchor_pairs=[[x["id"],y["id"]] for x,y in anchors],
                supported_pairs=len(anchors),shift_mm=shift,slope=slope,pivot_height_mm=pivot,
                fit_scale_mm=None,objective_gap=None,yaw_deg=yaw,yaw_source=yaw_source,
                node_yaw_deg=node_yaw,node_yaw_coherence=coherence,lower_axial_residual_mm=axis_error,
                crown_extension_mm=extension),None


def persistent_alignment(a,b,frame,pairs):
    """Estimate a local gap map from tracks confirmed on both adjacent days."""
    left,right=({n["id"]:n for n in s["nodes"]} for s in (a,b))
    anchors=[(left[x],right[y]) for x,y in pairs
             if left[x]["axis_order"]==right[y]["axis_order"]==0]
    if len(anchors)<2:
        return None
    z,h=(np.array([p[i]["height"] for p in anchors]) for i in (0,1))
    if min(np.ptp(z),np.ptp(h))<4.:
        return None
    pivot=float(z.min())
    slope=float(np.clip(np.dot(z-z.mean(),h-h.mean())/np.sum((z-z.mean())**2)-1.,0.,.35))
    offset=float(np.median(h-z-slope*(z-pivot)))
    residual=float(np.sqrt(np.mean((h-z-offset-slope*(z-pivot))**2)))
    if residual>3.:
        return None
    yaw,coherence=circular_yaw([y["azimuth"]-x["azimuth"] for x,y in anchors
                                if None not in (x["azimuth"],y["azimuth"])])
    fit=dict(converged=True,reason="persistent_anchor_fit",shift_mm=offset,slope=slope,
             pivot_height_mm=pivot,fit_scale_mm=max(3.,residual+1.5),yaw_deg=yaw,
             yaw_source="persistent_nodes" if yaw is not None else "unobserved",
             node_yaw_coherence=coherence,anchor_pairs=[list(p) for p in pairs],
             supported_pairs=len(pairs),objective_gap=None,anchor_rmse_mm=residual)
    return dict(frame,ita_alignment=fit,ita_mode="persistent_anchor_alignment")
