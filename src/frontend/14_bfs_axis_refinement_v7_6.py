"""Conservative per-branch stem refinement from visible narrow cross-sections."""
from importlib import import_module

import numpy as np
from scipy.ndimage import gaussian_filter1d

from phase2_geometry import project

old=import_module("14_bfs_automatic_junctions_v7_5")
rgb=old.rgb_module.backend


def centered_strips(silhouettes, curve, radii, steps):
    """Collect all narrow foreground strips across the projected stem."""
    centers = [[] for _ in silhouettes.views]
    derivatives = []
    sfm = silhouettes.sfm(curve)
    offsets = np.eye(3)[:2]*.45
    variations = np.vstack([silhouettes.sfm(curve+x) for x in offsets])
    for index, (_,pose,distance) in enumerate(silhouettes.views):
        uv,depth=project(sfm,pose,silhouettes.camera)
        hypo,_=project(variations,pose,silhouettes.camera)
        tangent=np.gradient(uv,axis=0)
        tangent/=np.maximum(1.e-7,np.linalg.norm(tangent,axis=1))[:,None]
        norm=np.column_stack([-tangent[:,1],tangent[:,0]])
        pc = np.stack(np.split(hypo,2),axis=2)
        xy_derivative = np.einsum("pi,pij->pj",norm,(pc-uv[...,None])/.45)
        derivatives.append(xy_derivative)
        width_px_per_mm = np.linalg.norm(xy_derivative,axis=1)
        scan=uv[:,None,:]+(steps[None,:]*width_px_per_mm[:,None])[...,None]*norm[:,None,:]
        width=rgb.sample_distance(distance,scan)
        for i,(row,depth_i,mm_px) in enumerate(zip(width,depth,width_px_per_mm)):
            if depth_i <= 0. or mm_px<=.35:
                centers[index].append([])
                continue
            hits=row>=.55
            bands=np.flatnonzero(np.diff(np.r_[False,hits,False])).reshape(-1,2)
            options=[]
            for lo,hi in bands:
                if lo==0 or hi==len(steps):
                    continue
                thickness=(steps[1]-steps[0])*(hi-lo)*.5
                if not max(.58,.38*radii[i])<=thickness<=min(4.0,1.7*radii[i]+.55):
                    continue
                peak=float(row[lo:hi].max())/mm_px
                if peak<.35 or peak>1.4*thickness+.25:
                    continue
                q=(steps[lo]+steps[hi-1])/2.
                quality=min(1.,peak/max(.55,.55*thickness))*np.exp(-.32*abs(np.log(thickness/radii[i])))
                options.append((q,float(quality)))
            centers[index].append(options)
    return centers,np.asarray(derivatives)


def refine_axis(sections, silhouettes, xyz):
    """Allow a supported lateral shift only when it forms a continuous alternative path."""
    curve=np.array([[r[k] for k in ("x","y","height_mm")] for r in sections],float)
    if len(curve)<7:
        return sections,[]
    heights=curve[:,2]
    local_radius=np.clip(np.array([r["radius_mm"] for r in sections]),.9,4.)
    probe=np.arange(-10.,10.01,.4)
    raw,der= centered_strips(silhouettes,curve,local_radius,probe)
    shifts=np.arange(-9.,9.01,.75)
    candidates=np.stack(np.meshgrid(shifts,shifts),axis=-1).reshape(-1,2)
    candidates=candidates[np.linalg.norm(candidates,axis=1)<=9.01]
    dist=np.linalg.norm(candidates,axis=1)
    zero=int(np.argmin(dist))
    cy=silhouettes.camera_centers
    sector=np.floor(np.mod(np.arctan2(cy[:,1]-curve[0,1],cy[:,0]-curve[0,0]),2*np.pi)/(np.pi/4)).astype(int)
    options=[]
    audits=[]
    for i in range(len(curve)):
        gradient=der[:,i,:]
        image_shift=gradient@candidates.T
        image_shift/=np.maximum(np.linalg.norm(gradient,axis=1),1.e-6)[:,None]
        likelihood=np.zeros_like(image_shift)
        for v in range(len(cy)):
            if raw[v][i]:
                centers,quality=np.asarray(raw[v][i]).T
                residual=np.abs(image_shift[v,:,None]-centers[None,:])
                likelihood[v]=np.max(quality[None,:]*np.exp(-.5*(residual/.66)**2),axis=1)
        # Independent angular sectors dominate bursts of very similar poses.
        vote_count=(likelihood>=.51).sum(axis=0)
        sec_votes=np.stack([likelihood[sector==s].max(axis=0) for s in set(sector)])
        sector_count=(sec_votes>=.51).sum(axis=0)
        response=.65*sec_votes.sum(axis=0)+.35*np.sum(likelihood,axis=0)
        delta=response-response[zero]
        # Faster than a cloud refit, with direct support measured in this branch only.
        around=xyz[abs(xyz[:,2]-heights[i])<=1.8,:2]
        support=np.count_nonzero(np.linalg.norm(around[:,None,:]-curve[i,:2]-candidates[None,:,:],axis=2)
                                 <=1.6*local_radius[i],axis=0)
        cloud_term=.42*np.clip(np.log1p(support)-np.log1p(support[zero]),-2.8,2.8)
        value=delta+cloud_term-(.14+.035*np.log1p(support[zero]))*dist-.015*dist*dist
        plausible=(vote_count>=max(5,int(np.ceil(.22*len(cy))))) & (sector_count>=3) & (delta>=1.05)
        ids=[zero]
        for k in np.argsort(-value,kind="stable"):
            if plausible[k] and value[k]>.28 and all(np.linalg.norm(candidates[k]-candidates[j])>=.85 for j in ids):
                ids.append(int(k))
                if len(ids)>=12:
                    break
        options.append((candidates[ids],value[ids],vote_count[ids],sector_count[ids],delta[ids],support[ids]))
    values=options[0][1].copy()
    links=[None]
    for (before,*_), (current,score,*_) in zip(options,options[1:]):
        movement=np.linalg.norm(current[:,None,:]-before[None,:,:],axis=2)
        # Permit entering a repaired segment gradually rather than switching centerlines.
        pair=values[None,:]-.52*movement-.13*movement**2
        idx=np.argmax(pair,axis=1)
        values=score+pair[np.arange(len(current)),idx]
        links.append(idx)
    trail=[int(np.argmax(values))]
    for val in reversed(links[1:]):
        trail.append(int(val[trail[-1]]))
    trail=np.array(trail[::-1])
    offset=np.array([opt[0][k] for opt,k in zip(options,trail)])
    changed=np.linalg.norm(offset,axis=1)>.55
    runs=np.flatnonzero(np.diff(np.r_[False,changed,False])).reshape(-1,2)
    for lo,hi in runs:
        if hi-lo<4 or np.median([options[k][4][trail[k]] for k in range(lo,hi)])<1.35:
            offset[lo:hi]=0.
    moves=np.linalg.norm(offset,axis=1)
    smooth=np.column_stack([gaussian_filter1d(offset[:,i],.75) for i in range(2)])
    smooth[moves<=.55]=0.
    result=[]
    for i,row in enumerate(sections):
        xy=curve[i,:2]+smooth[i]
        changed=bool(moves[i]>.55)
        result.append(dict(row,x=float(xy[0]),y=float(xy[1])))
        audits.append(dict(height_mm=heights[i],dx_mm=smooth[i,0],dy_mm=smooth[i,1],
                           changed=changed,votes_original=int(options[i][2][0]),votes=int(options[i][2][trail[i]]),
                           sectors=int(options[i][3][trail[i]]),vote_gain=float(options[i][4][trail[i]]),
                           cloud_points_original=int(options[i][5][0]),cloud_points=int(options[i][5][trail[i]])))
    return result,audits
