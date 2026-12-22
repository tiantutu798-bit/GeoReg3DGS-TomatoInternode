"""在预测沙盒中运行同预算的第四阶段续训。"""

import argparse
import csv
from datetime import datetime
from importlib import import_module
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from gsplat import rasterization

from stage4_tjr_backend import to_mps
from stage4_tjr_isolation import audit
from stage4_tjr_losses import LocalParameters,image_loss,junction,junction_loss,multiview_loss,render
from stage4_tjr_preflight import digest
from stage4_tjr_protocol import TZ,write_json
from stage4_tjr_roi import sha_bytes
from stage4_tjr_v1_1_gate25 import Memory,branch
from stage4_tjr_v1_2_losses import competition_loss
from stage4_tjr_v1_2a_inputs import MANIFEST
from stage4_tjr_v1_2a_protocol import acceptance,configure_isolation,load,stage

ABLATIONS=("T3-no-comp","T3-no-mv","T3-single-branch")
GROUPS=("T0","T2","T3","T4","T3-replay","T3-reuse-check","FULL",*ABLATIONS,"T3-Oracle-Diag")


def target_path(group,seed,day,probe=False):
    if probe:
        return stage(26)/"speed_probe_fixed_three_views"/group/str(seed)/f"BFS_2025-{day}"
    if group=="T3-Oracle-Diag":
        return stage(27)/"DEV_ORACLE_DIAGNOSTIC_ONLY"/group/str(seed)/f"BFS_2025-{day}"
    if group in ABLATIONS:
        return stage(27)/"prediction"/group/str(seed)/f"BFS_2025-{day}"
    return stage(26)/"prediction"/group/str(seed)/f"BFS_2025-{day}"


def select_plan(manifest,group,seed,day,oracle_plan=None):
    if group=="T3-Oracle-Diag":
        return oracle_plan[day]
    group={"T3-replay":"T3","T3-reuse-check":"T3",**dict.fromkeys(ABLATIONS,"T3")}.get(group,group)
    return manifest["plans"][str(seed)][day].get(group,[])


def img_view(path,points,radius):
    with np.load(path) as a:
        mask,z,rgb,k,m=(a[n] for n in ("mask","z_mm","rgb","intrinsics","view"))
    shape=mask.shape
    if points is None:
        use=np.ones(shape,dtype=bool)
    else:
        q=points@m[:3,:3].T+m[:3,3]
        uv=q@k.T
        uv=uv[:,:2]/q[:,2,None]
        rs=radius*max(k[0,0],k[1,1])/np.maximum(q[:,2]-radius,1.)
        y,x=np.ogrid[:shape[0],:shape[1]]
        use=np.zeros(shape,dtype=bool)
        for (u,v),r in zip(uv,rs):
            use |= (x-u)**2+(y-v)**2 <= r*r
    yy,xx=np.nonzero(use)
    if not len(yy):
        raise ValueError(f"当日 ROI 无投影像素：{path}")
    t,l=int(yy.min()),int(xx.min())
    crop=np.s_[t:int(yy.max())+1,l:int(xx.max())+1]
    camera=k.copy()
    camera[:2,2]-=[l,t]
    return dict(name=Path(path).stem,view=to_mps(m),intrinsic=to_mps(camera),full_intrinsic=k,full_shape=shape,
                rgb=to_mps(rgb[crop])/255.,mask=to_mps(mask[crop]),mvs_depth=to_mps(z[crop]),
                roi_pixels=torch.as_tensor(use[crop],device="mps"),matrix=m)


def prepare_structure(row,negs,view_by_name,means,center):
    positive,_=branch(row,means,center)
    xyz=to_mps(means)
    anchors=torch.stack([junction(xyz,branch(n,means,center)[0])[1] for n in negs]).detach()
    observations=[]
    for o in row["observations"]:
        v=view_by_name[o["image"]]
        px=np.array(o["pixel"])
        h,w=v["full_shape"]
        top=int(np.clip(np.floor(px[1])-16,0,h-32))
        left=int(np.clip(np.floor(px[0])-16,0,w-32))
        k=v["full_intrinsic"].copy()
        k[:2,2]-=[left,top]
        with_depth=o["mvs_depth_mm"]
        observations.append(dict(camera=v["view"],intrinsics=to_mps(k),pixel=to_mps(px-[left,top]),
                                 mvs_depth_mm=None if with_depth is None else to_mps(with_depth)))
    cameras=torch.stack([o["camera"] for o in observations])
    intrinsics=torch.stack([o["intrinsics"] for o in observations])
    return dict(branch=positive,negative=anchors,observations=observations,cameras=cameras,intrinsics=intrinsics)


def structure_loss(group,model,full,item,info,selected,config,n_views):
    base,attach,node=junction(model.local["means"],info["branch"])
    if group=="T3-single-branch":
        fixed=info["branch"]["seed"]
        # 单分支只约束茎轴局部位置，竞争仍使用同一只读负锚点。
        attach,base=node,node
        junc=junction_loss(node,fixed)
    else:
        junc=junction_loss(base,attach)
    comp=None if group=="T3-no-comp" else competition_loss(base,attach,info["negative"],
            min(1.,item["margin"])*item["quality"],item.get("visible_count",len(info["observations"]))/n_views,
            config["competition_margin_mm"],config["competition_temperature_mm"])
    if group=="T3-no-mv":
        return junc,comp,None
    ids=torch.as_tensor(selected,device="mps",dtype=torch.int64)
    prediction,alpha,_=rasterization(full["means"],F.normalize(full["quats"],dim=1),
        full["log_scales"].clamp(-3.,2.2).exp(),full["logits"].sigmoid(),full["colors"].sigmoid(),
        info["cameras"].index_select(0,ids),info["intrinsics"].index_select(0,ids),32,32,
        near_plane=1.,far_plane=1000.,packed=False,render_mode="RGB+ED")
    observations=[dict(info["observations"][j],index=i) for i,j in enumerate(selected)]
    def get(o):
        return prediction[o["index"]],alpha[o["index"]],None
    mv=multiview_loss(attach,observations,get)
    return junc,comp,mv



def valid_axis(row):
    axis=np.asarray(row["axis_xyz_mm"],dtype=float)
    if len(axis)<2:
        return None
    ordered=axis[np.argsort(axis[:,2])]
    if not np.isfinite(ordered).all():
        return None
    if np.array_equal(ordered[0],ordered[-1]):
        unique=np.unique(ordered,axis=0)
        if len(unique)<2:
            return None
        return dict(row,axis_xyz_mm=unique.tolist())
    return row


def plan_structure(requested,data,radius):
    centers=np.asarray(data["roi_centers"])
    eligible,rejected,branches,adjustments=[],[],{},[]
    for item in requested:
        row=data["rows"][item["node"]]
        if np.min(np.linalg.norm(centers-np.asarray(row["xyz_mm"]),axis=1))>radius:
            rejected.append(dict(item,reason="outside_common_roi"))
            continue
        positive=valid_axis(row)
        if positive is None:
            rejected.append(dict(item,reason="degenerate_positive_stem_axis"))
            continue
        pairs=[]
        for candidate in row["competition"]:
            branch_row=valid_axis(data["rows"][candidate["node"]])
            if branch_row is not None:
                pairs.append(branch_row)
            if len(pairs)==2:
                break
        if len(pairs)<2:
            rejected.append(dict(item,reason="fewer_than_two_valid_negative_attachments"))
            continue
        initial=[c["node"] for c in row["competition"][:2]]
        actual=[c["node"] for c in pairs]
        if actual!=initial:
            adjustments.append(dict(node=row["node"],initial=initial,actual=actual,
                                    reason="degenerate_negative_stem_axis"))
        eligible.append(item)
        branches[row["node"]]=(positive,pairs)
    return eligible,rejected,branches,adjustments


def bench(group,seed,day,steps,probe,oracle_plan):
    configure_isolation(oracle=bool(oracle_plan))
    spec=acceptance()
    if not load(stage(25)/"gradient_evidence.json")["test_passed"]:
        raise ValueError("第25项硬门禁未通过")
    inputs=load(MANIFEST)
    plan=load(oracle_plan) if oracle_plan else None
    out=target_path(group,seed,day,probe)
    out.mkdir(parents=True,exist_ok=False)
    files=[*inputs["files"],str(MANIFEST)]
    if oracle_plan:
        files.extend([str(oracle_plan),str(stage(25)/"gradient_evidence.json")])
    finish=audit(files,out/"opened.json")
    try:
        run(group,seed,day,steps,probe,inputs,spec,plan,out)
    finally:
        finish()


def run(group,seed,day,steps,probe,inputs,spec,oracle,out):
    memory=Memory()
    data=inputs["scans"][day]
    ck=torch.load(data["checkpoint"],map_location="cpu",weights_only=True)
    if digest(Path(data["checkpoint"]))!=data["checkpoint_sha256"]:
        raise ValueError("共享检查点 SHA-256 变化")
    source=ck["params"]
    center=np.array(ck["center_mm"])
    full_plant=group=="FULL"
    roi=np.arange(len(source["means"])) if full_plant else np.array(data["roi_indices"],dtype=np.int64)
    outside=torch.from_numpy(np.setdiff1d(np.arange(len(source["means"])),roi))
    torch.manual_seed(seed)
    model=LocalParameters(source,roi,spec)
    points=None if full_plant else np.array(data["roi_centers"])-center
    views=[img_view(p,points,spec["roi_radius_mm"]) for p in data["views"]]
    view_map={v["name"]:v for v in views}
    requested=select_plan(inputs,group,seed,day,oracle)
    eligible,rejected,branches,adjustments=plan_structure(requested,data,spec["roi_radius_mm"])
    local_means=source["means"].numpy()[roi]
    prepared={n:prepare_structure(row,negative,view_map,local_means,center)
              for n,(row,negative) in branches.items()}
    stream=np.random.default_rng(seed)
    order=np.concatenate([stream.permutation(len(views)) for _ in range(1+steps//len(views))])
    draw=np.random.default_rng([seed,44]).random(steps)
    observation_draw=np.random.default_rng([seed,71]).random((steps,len(views)))
    patch_draws=3
    metrics=[]
    gradient_samples=[]
    active_counts={}
    run_started=datetime.now(TZ).isoformat()
    start=time.monotonic()
    for i,j in enumerate(order[:steps]):
        v=views[j]
        assembled=model.full()
        img,_=image_loss(assembled,*(v[k] for k in ("view","intrinsic","rgb","mask","mvs_depth","roi_pixels")),
                         model.indices,spec["weights"])
        total=img
        junc=comp=mv=None
        if eligible:
            item=eligible[int(draw[i]*len(eligible))]
            info=prepared[item["node"]]
            all_views=len(info["observations"])
            sample=np.argsort(observation_draw[i,:all_views],kind="stable")[:patch_draws]
            junc,comp,mv=structure_loss(group,model,assembled,item,info,sample,spec,len(views))
            for name,value in zip(("junc","comp","mv"),(junc,comp,mv)):
                if value is not None:
                    total=total+spec["weights"][name]*value
            active_counts[item["node"]]=active_counts.get(item["node"],0)+1
        model.optimizer.zero_grad(set_to_none=True)
        total.backward()
        norm=torch.nn.utils.clip_grad_norm_(list(model.local.values()),spec["gradient_clip"],error_if_nonfinite=False)
        model.optimizer.step()
        if i==0 or i%100==99 or i+1==steps:
            record=[float(x.detach().item()) if x is not None else 0. for x in (total,img,junc,comp,mv,norm)]
            if not np.isfinite(record).all():
                raise ValueError(f"损失或梯度非有限：{group} {day} {i+1}")
            metrics.append([i+1,v["name"],*record])
            gradient_samples.append(model.local["means"].grad.detach().cpu().numpy().copy())
            memory.poll_mps()
            memory.swap_mark(f"step {i+1}")
            if not probe and (i==0 or (i+1)%500==0):
                print(group,seed,day,f"{i+1}/{steps}",round(record[0],5),flush=True)
    torch.mps.synchronize()
    wall=time.monotonic()-start
    params={k:v.detach().cpu() for k,v in model.full().items()}
    zero_drift=all(sha_bytes(p[outside])==sha_bytes(source[k][outside]) for k,p in params.items())
    assert zero_drift
    a=np.stack(gradient_samples)
    snr=float(np.linalg.norm(a.mean(axis=0))/max(np.sqrt(np.mean(np.sum((a-a.mean(axis=0))**2,axis=(1,2)))),1.e-20))
    del a,gradient_samples
    cpu_peak=memory.finish()
    with (out/"modeling_monitor.csv").open("x",newline="",encoding="utf-8-sig") as handle:
        writer=csv.writer(handle)
        writer.writerow(["step","image","total","img","junc","comp","mv","gradient_norm"])
        writer.writerows(metrics)
    if not probe:
        torch.save(dict(params=params,steps=steps,shared_checkpoint_steps=ck["steps"],variant="b2",
                        center_mm=ck["center_mm"]),out/"checkpoint.pt")
    write_json(out/"summary.json",dict(group=group,seed=seed,date=day,steps=steps,active=len(eligible),activation_counts=active_counts,roi_rejected=rejected,competing_anchor_adjustments=adjustments,
                started_at=run_started,wall_train_seconds=wall,resource=cpu_peak,zero_outside_roi_drift=zero_drift,
                roi_gaussians=len(roi),gaussians=len(source["means"]),total_views=len(views),checkpoint_sha256=data["checkpoint_sha256"],
                gradient_snr=snr,mv_observation_budget=patch_draws,state="probe" if probe else "trained"))
    print(group,day,steps,round(wall,3),len(eligible),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("group",choices=GROUPS)
    p.add_argument("seed",type=int)
    p.add_argument("day")
    p.add_argument("--probe",action="store_true")
    p.add_argument("--oracle-plan",type=Path)
    args=p.parse_args()
    cfg=acceptance()
    if args.group=="T3-Oracle-Diag" and not args.oracle_plan:
        p.error("需要诊断专用清单")
    steps=cfg["engineering"]["speed_probe_steps"] if args.probe else cfg["finetune_steps"]
    bench(args.group,args.seed,args.day,steps,args.probe,args.oracle_plan)


if __name__=="__main__":
    main()
