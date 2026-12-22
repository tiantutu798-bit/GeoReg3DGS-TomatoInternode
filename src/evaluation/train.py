"""Train the three local Gaussian pilot variants on identical modeling cameras."""
import argparse
from hashlib import sha256
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from gsplat import rasterization, rasterization_2dgs
from torch.nn import functional as F


def safe_initialization(folder):
    with np.load(folder / "initialization.npz") as source:
        initial = dict(source)
    xyz = np.asarray(initial["means"], dtype=np.float64)
    near_foreground = np.zeros(len(xyz), dtype=bool)
    nearest_in_every_view = np.ones(len(xyz), dtype=bool)
    minimum_z = np.inf
    paths = sorted((folder / "training_views").glob("*.npz"))
    if not len(xyz) or not paths or not np.isfinite(xyz).all():
        raise ValueError("Missing or invalid metric initialization")
    for path in paths:
        with np.load(path) as view:
            matrix, intrinsic, mask = view["view"], view["intrinsics"], view["mask"]
        camera = xyz @ matrix[:3, :3].T + matrix[:3, 3]
        z = camera[:, 2]
        minimum_z = min(minimum_z, float(z.min()))
        nearest_in_every_view &= z <= 5.0
        indices = np.flatnonzero((z <= 2.5) & (np.abs(z) > 1e-9))
        projected = camera[indices] @ intrinsic.T / z[indices, None]
        u, v = projected[:, 0], projected[:, 1]
        h, w = mask.shape
        inside = (0 <= u) & (u < w) & (0 <= v) & (v < h)
        near_foreground[indices[inside]] |= mask[v[inside].astype(int), u[inside].astype(int)] > 0
    keep = ~(near_foreground | nearest_in_every_view)
    kept = float(keep.mean())
    evidence = dict(initial_count=len(xyz), retained=int(keep.sum()), retained_fraction=kept,
                    min_z_mm=minimum_z, near_foreground=int(near_foreground.sum()),
                    near_in_all_views=int(nearest_in_every_view.sum()), keep_sha256=sha256(keep.tobytes()).hexdigest())
    if kept <= .98:
        raise ValueError(f"Near-plane retention gate failed: {evidence}")
    for key in ("means", "colors", "quats"):
        initial[key] = initial[key][keep]
    return initial, evidence


def finite_tensors(tensors):
    return bool(torch.stack([torch.isfinite(tensor).all() for tensor in tensors]).all())


def guarded_step(optimizer, params):
    parameters = list(params.values())
    gradients = [p.grad for p in parameters if p.grad is not None]
    sanitized = not finite_tensors(gradients)
    if sanitized:
        for gradient in gradients:
            torch.nan_to_num_(gradient, nan=0.0, posinf=0.0, neginf=0.0)
    torch.nn.utils.clip_grad_norm_(parameters, 5.)
    with torch.no_grad():
        previous = [p.detach().clone() for p in parameters]
        state = {p: {key: value.clone() if isinstance(value, torch.Tensor) else value
                     for key, value in optimizer.state[p].items()} for p in optimizer.state}
    optimizer.step()
    moments = [value for entry in optimizer.state.values() for key, value in entry.items()
               if key != "step"]
    if finite_tensors(parameters + moments):
        return sanitized, False
    with torch.no_grad():
        for parameter, before in zip(parameters, previous):
            parameter.copy_(before)
        optimizer.state.clear()
        optimizer.state.update(state)
        for group in optimizer.param_groups:
            group["lr"] *= .5
    return sanitized, True


def gaussians(initial, device, variant):
    def parameter(value):
        return torch.nn.Parameter(torch.as_tensor(value, device=device, dtype=torch.float32))
    n = len(initial["means"])
    return {"means": parameter(initial["means"]),
            "colors": parameter(np.log(np.clip(initial["colors"], .01, .99)/np.clip(1-initial["colors"], .01, .99))),
            "quats": parameter(initial["quats"]),
            "log_scales": parameter(np.log(np.broadcast_to([.8,.8,.42], (n,3)).copy())),
            "logits": parameter(np.full(n, -.25))}


def render(params, camera, intrinsic, w, h, variant):
    colors = params["colors"].sigmoid()
    scales = params["log_scales"].clamp(min=-3.0, max=2.2).exp()
    fn = rasterization_2dgs if variant == "2dgs" else rasterization
    if variant == "2dgs":
        colors = colors.unsqueeze(0)
    rgbd, alpha, *_ = fn(params["means"], F.normalize(params["quats"], dim=1), scales,
                          params["logits"].sigmoid(), colors, camera[None], intrinsic[None], w, h,
                          near_plane=1., far_plane=1000., packed=False, render_mode="RGB+ED")
    return rgbd[0], alpha[0, ..., 0], scales


def crop_view(rgb, mask, depth, k, source_mask):
    y,x=np.nonzero(source_mask)
    if len(y)==0:
        return rgb,mask,depth,k
    pad=28
    h,w=source_mask.shape
    left,right=max(0,int(x.min())-pad),min(w,int(x.max())+pad+1)
    top,bottom=max(0,int(y.min())-pad),min(h,int(y.max())+pad+1)
    area=np.s_[top:bottom,left:right]
    intrinsic=k.clone()
    intrinsic[0,2]-=left
    intrinsic[1,2]-=top
    return rgb[area].contiguous(),mask[area].contiguous(),depth[area].contiguous(),intrinsic.contiguous()


def evaluate_modeling(params, views, variant):
    measures=[]
    with torch.no_grad():
        for _,rgb,mask,z,view,k in views:
            h,w=mask.shape
            pred,alpha,_=render(params,view,k,w,h,variant)
            fg=mask>0
            visible=alpha>.4
            iou=(visible&fg).sum()/(visible|fg).sum().clamp_min(1)
            mae=(abs(pred[...,:3]-rgb)*fg[...,None]).sum()/(3*fg.sum()).clamp_min(1)
            keep=(z>0)&visible
            err=(abs(pred[...,3]-z)*keep).sum()/keep.sum().clamp_min(1)
            cover=keep.sum()/(z>0).sum().clamp_min(1)
            measures.append([float(x.cpu()) for x in (iou,mae,err,cover)])
    return np.median(measures,axis=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--variant", required=True, choices=("b2", "raw3dgs", "2dgs"))
    p.add_argument("--crop-to-foreground", action="store_true")
    p.add_argument("--monitor-every", type=int, default=0)
    p.add_argument("--plateau-tolerance", type=float, default=.03)
    p.add_argument("--resume-from", type=Path)
    p.add_argument('--bits',required=True)
    args = p.parse_args()
    flags=args.bits
    torch.manual_seed(792)
    np.random.seed(792)
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required for this experiment")
    device = torch.device("mps")
    initial, near_plane = safe_initialization(args.input)
    print("near-plane initialization", near_plane, flush=True)
    params = gaussians(initial, device, args.variant)
    rates = {"means":.045, "colors":.028, "quats":.006, "log_scales":.008, "logits":.018}
    opt = torch.optim.Adam([{"params":[item],"lr":rates[key]} for key,item in params.items()])
    first_step=0
    if args.resume_from:
        saved=torch.load(args.resume_from,map_location="cpu",weights_only=True)
        if (saved["variant"]!=args.variant or not np.allclose(saved["center_mm"],initial["center_mm"],atol=1e-7)
                or saved.get("initial_keep_sha256") != near_plane["keep_sha256"]):
            raise ValueError("Checkpoint belongs to a different variant or metric initialization")
        with torch.no_grad():
            for name,param in params.items():
                param.copy_(saved["params"][name])
        opt.load_state_dict(saved["optimizer"])
        first_step=int(saved["steps"])
        if args.steps<=first_step:
            raise ValueError("Set the total steps above the checkpoint step")
        for group in opt.param_groups:
            group["lr"]*=.5
    cameras = []
    training = []
    for path in sorted((args.input / "training_views").glob("*.npz")):
        source = np.load(path)
        def tensor(key):
            return torch.as_tensor(source[key], device=device, dtype=torch.float32)
        rgb = tensor("rgb") / 255.
        mask = tensor("mask")
        z,view,k=tensor("z_mm"),tensor("view"),tensor("intrinsics")
        cameras.append((path.stem,rgb,mask,z,view,k))
        rgb,mask,z,k=crop_view(rgb,mask,z,k,source["mask"]) if args.crop_to_foreground else (rgb,mask,z,k)
        training.append((path.stem,rgb,mask,z,view,k))
    monitor_views=[training[i] for i in np.linspace(0,len(training)-1,min(8,len(training))).round().astype(int)]
    history=[]
    sanitized_grad_steps = 0
    rolled_back_steps = 0
    rng = np.random.default_rng(792)
    order = np.concatenate([rng.permutation(len(cameras)) for _ in range(1+args.steps//len(cameras))])
    with (args.output / "loss.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(("step","image","total","rgb","alpha","depth","scale","supported_pixels"))
        for i, ix in enumerate(order[first_step:args.steps],first_step+1):
            name,rgb,mask,z,view,k = training[ix]
            if args.monitor_every and i in (first_step+round((args.steps-first_step)*.55),
                                            first_step+round((args.steps-first_step)*.80)):
                for group in opt.param_groups:
                    group["lr"]*=.55
            h,w = mask.shape
            predicted, alpha, scales = render(params, view, k, w, h, args.variant)
            rgb_loss = ((predicted[...,:3]-rgb*mask[...,None]).abs().mean(2)*(1+7*mask)).sum() / (1+7*mask).sum()
            alpha_loss = (alpha-mask).abs().mean()
            depth_loss = torch.zeros((), device=device)
            scale_loss = torch.zeros((), device=device)
            if args.variant == "b2":
                keep = (z > 0) & (alpha.detach() > .20)
                depth_loss = (F.smooth_l1_loss(predicted[...,3], z, beta=2., reduction="none") * keep).sum()/keep.sum().clamp_min(1)
                scale_loss = (F.relu(scales.min(dim=1).values-.95).square().mean()
                            +.20*F.relu(scales.max(dim=1).values-3).square().mean())
            loss = rgb_loss
            if flags[0]=='1': loss=loss+.7*alpha_loss
            if flags[1]=='1': loss=loss+.035*depth_loss
            if flags[2]=='1': loss=loss+.018*scale_loss
            opt.zero_grad()
            loss.backward()
            sanitized, rolled_back = guarded_step(opt, params)
            sanitized_grad_steps += sanitized
            rolled_back_steps += rolled_back
            if i == first_step+1 or i % 25 == 0 or i == args.steps:
                values = [float(x.detach().cpu()) for x in (loss, rgb_loss, alpha_loss, depth_loss, scale_loss)]
                log.writerow([i,name,*values,int((z > 0).sum().item())])
                f.flush()
                if not np.isfinite(values).all():
                    raise ValueError("Non-finite pilot loss")
                print(args.variant, i, *[round(v,6) for v in values], flush=True)
            if args.monitor_every and (i%args.monitor_every==0 or i==args.steps):
                score=evaluate_modeling(params,monitor_views,args.variant)
                history.append([i,*map(float,score)])
                print("monitor",history[-1],flush=True)
    checkpoint = args.output / "checkpoint.pt"
    torch.save({"params": {k:v.detach().cpu() for k,v in params.items()},
                "optimizer":opt.state_dict(),"steps":args.steps,"variant":args.variant,
                "center_mm":initial["center_mm"].tolist(), "initial_keep_sha256":near_plane["keep_sha256"]}, checkpoint)
    exported = np.concatenate([v.detach().cpu().numpy().reshape(len(params["means"]),-1) for v in params.values()], axis=1)
    np.save(args.output / "gaussian_parameters.npy", exported)
    rendered = args.output / "modeling_renders"
    rendered.mkdir()
    with torch.no_grad():
        for name,rgb,mask,z,view,k in cameras:
            h,w = mask.shape
            pred, alpha,_ = render(params,view,k,w,h,args.variant)
            np.savez_compressed(rendered / f"{name}.npz", alpha=alpha.cpu().numpy(),
                                rgb=pred[...,:3].cpu().numpy().astype(np.float16), z_mm=pred[...,3].cpu().numpy())
    plateau=None
    if history:
        with (args.output/"modeling_monitor.csv").open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["step","median_view_iou","median_view_foreground_mae","median_view_depth_mae_mm","median_view_depth_coverage"])
            writer.writerows(history)
        tail=np.asarray(history[-3:])[:,1:]
        # Report stability at the fixed modeling views. A single convergent scalar
        # cannot validate the geometry of thin, partly occluded stems.
        change=np.abs(np.diff(tail,axis=0))/np.maximum(np.abs(tail[:-1]),1e-6)
        plateau=bool(len(tail)==3 and np.all(change <= args.plateau_tolerance))
    (args.output / "summary.json").write_text(json.dumps({
        "variant":args.variant,"steps":args.steps,"gaussians":len(params["means"]),
        "modeling_views":len(cameras),"wall_seconds":time.monotonic()-start,
        "device":"mps","parameter_order":list(params),
        "modeling_monitor_views":[r[0] for r in monitor_views] if history else [],
        "resumed_from_steps":first_step,
        "monitor_plateau":plateau,"monitor_plateau_tolerance":args.plateau_tolerance,
        "crop_to_foreground":args.crop_to_foreground,
        "near_plane_initialization":near_plane,
        "sanitized_grad_steps":sanitized_grad_steps,
        "rolled_back_steps":rolled_back_steps,
        "status":"fixed-budget fit; endpoint metrology is evaluated separately",
    },indent=2)+"\n")


if __name__ == "__main__":
    main()
