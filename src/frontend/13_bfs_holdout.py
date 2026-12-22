"""Prepare and render fixed-map holdout views without touching training inputs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def prepare(inputs, masks, poses, calibration, out):
    import cv2

    out.mkdir(parents=True, exist_ok=False)
    raw = json.loads(poses.read_text())
    cal = json.loads(calibration.read_text())
    scale = cal["scale_mm_per_sfm_unit"]
    t = np.array(cal["translation_mm"])
    r = np.array(cal["rotation"])
    ini = np.load(inputs / "initialization.npz")
    center = ini["center_mm"]
    with np.load(next((inputs / "training_views").glob("*.npz"))) as template:
        h, w = template["mask"].shape
        k = template["intrinsics"]
    yy,xx = np.indices((h,w), dtype=np.float32)
    u,v = (xx-k[0,2])/k[0,0], (yy-k[1,2])/k[1,1]
    f, x0, y0, radial = raw["camera"]["params"]
    factor = 1 + radial*(u*u+v*v)
    mx, my = (f*u*factor+x0).astype(np.float32),(f*v*factor+y0).astype(np.float32)
    for frame in raw["images"]:
        if frame["split"] != "holdout":
            continue
        name = frame["image"]
        cam = np.array(frame["world_to_camera"])
        camera = np.eye(4)
        camera[:3,:3] = cam[:,:3] @ r.T
        camera[:3,3] = camera[:3,:3] @ (center-t) + scale * cam[:,3]
        bgr = cv2.imread(str(masks/"images"/name))
        rgb = cv2.cvtColor(cv2.remap(bgr,mx,my,cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
        raw_mask = cv2.imread(str(masks/"plant_masks"/f"{name}.png"),cv2.IMREAD_GRAYSCALE)
        mask = cv2.remap(raw_mask,mx,my,cv2.INTER_NEAREST)>0
        np.savez_compressed(out/f"{name}.npz",rgb=rgb,mask=mask,view=camera,intrinsics=k)


def evaluate(checkpoint, data, output):
    import torch
    from torch.nn import functional as F
    from importlib import import_module

    train = import_module("13_bfs_gaussians")
    target = torch.load(checkpoint, map_location="cpu", weights_only=True)
    variant = target["variant"]
    params = {k:v.to("mps") for k,v in target["params"].items()}
    rows = []
    with torch.no_grad():
        for path in sorted(data.glob("*.npz")):
            with np.load(path) as a:
                truth = a["rgb"].astype(np.float32) / 255.
                mask = a["mask"]
                truth *= mask[...,None]
                pose = torch.as_tensor(a["view"],dtype=torch.float32,device="mps")
                k = torch.as_tensor(a["intrinsics"],dtype=torch.float32,device="mps")
                h,w = mask.shape
                pred,alpha,_ = train.render(params,pose,k,w,h,variant)
                rgb = pred[...,:3].contiguous().cpu()
                binary = alpha.cpu().numpy() >= .4
                error = ((rgb.numpy()[mask]-truth[mask])**2).mean()
                # Local SSIM over 11x11 windows, then average at foreground pixels.
                x = rgb.permute(2,0,1)[None]
                y = torch.from_numpy(truth).permute(2,0,1)[None]
                smooth = lambda a: F.avg_pool2d(a,11,stride=1,padding=5)
                mx,my = smooth(x),smooth(y)
                vx,vy = smooth(x*x) - mx*mx,smooth(y*y) - my*my
                cxy = smooth(x*y) - mx*my
                ssim = ((2*mx*my+.01**2)*(2*cxy+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
                rows.append(dict(image=path.stem, foreground_psnr_db=float(-10*np.log10(max(error,1e-10))),
                                 foreground_ssim=float(ssim[0].numpy()[:,mask].mean()),
                                 sam_mask_iou=float((binary&mask).sum() / max(1,(binary|mask).sum()))))
    with output.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(variant,len(rows),np.median([r["foreground_psnr_db"] for r in rows]),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    for action, fields in (("prepare",("inputs","masks","poses","calibration","output")),
                           ("evaluate",("checkpoint","data","output"))):
        run = sub.add_parser(action)
        for field in fields:
            run.add_argument(field,type=Path)
    a = p.parse_args()
    if a.action=="prepare":
        prepare(a.inputs,a.masks,a.poses,a.calibration,a.output)
    else:
        evaluate(a.checkpoint,a.data,a.output)


if __name__ == "__main__":
    main()
