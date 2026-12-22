"""Backproject predicted Gaussian depths and retain repeated multi-view support."""
import argparse
import csv
import json
from pathlib import Path
from shutil import copy2

import numpy as np
from plyfile import PlyData, PlyElement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output-dir", type=Path, help="write a new fusion batch")
    parser.add_argument("--voxel-mm", type=float, default=.85)
    parser.add_argument("--min-alpha", type=float, default=.40)
    args = parser.parse_args()
    if not np.isfinite(args.voxel_mm) or args.voxel_mm <= 0 or not 0 < args.min_alpha <= 1:
        parser.error("require a positive voxel size and alpha in (0, 1]")
    output = args.output_dir or args.run
    if args.output_dir:
        output.mkdir(parents=True, exist_ok=False)
    center = np.load(args.inputs / "initialization.npz")["center_mm"]
    views = []
    metrics = []
    for path in sorted((args.run / "modeling_renders").glob("*.npz")):
        with np.load(args.inputs / "training_views" / path.name) as source, np.load(path) as pred:
            mask = source["mask"]
            alpha,z = pred["alpha"],pred["z_mm"]
            rgb = pred["rgb"].astype(np.float32)
            view, k = source["view"], source["intrinsics"]
            okay = (alpha >= args.min_alpha) & np.isfinite(z) & (z > 0)
            actual = source["z_mm"]
            compare = (actual > 0) & okay
            errors = np.abs(z[compare]-actual[compare])
            mse = ((rgb[mask] - source["rgb"][mask]/255.)**2).mean()
            metrics.append({"image":path.stem, "sam_mask_iou":float((okay&mask).sum()/max(int((okay|mask).sum()),1)),
                            "modeling_fg_psnr_db":float(-10*np.log10(max(mse,1e-10))),
                            "valid_depth_pixels":int(compare.sum()), "median_mvs_depth_residual_mm":float(np.median(errors)) if len(errors) else "",
                            "p90_mvs_depth_residual_mm":float(np.percentile(errors,90)) if len(errors) else ""})
            use = okay & mask
            y,x = np.where(use)
            rays = np.stack([(x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],np.ones(len(y))], axis=1)
            xyz = (rays*z[use,None] - view[:3,3]) @ view[:3,:3]
            rgb8 = np.clip(rgb[use] / alpha[use,None] * 255, 0, 255).astype(np.uint8)
            views.append((view,k,okay,z,xyz,rgb8))
    if not views:
        raise ValueError("No completed modeling-view renders")
    points, colors = [], []
    total = 0
    centers = np.array([-v[0][:3,:3].T @ v[0][:3,3] for v in views])
    for i,(origin,_,_,_,sample,rgb) in enumerate(views):
        hits = np.zeros(len(sample), int)
        from_origin = sample - centers[i]
        for j,(pose,k,valid,depth,_,_) in enumerate(views):
            if i == j:
                continue
            other = sample - centers[j]
            cos = np.sum(from_origin*other,axis=1)/np.maximum(np.linalg.norm(from_origin,axis=1)*np.linalg.norm(other,axis=1),1e-9)
            coords = sample @ pose[:3,:3].T + pose[:3,3]
            proj = coords @ k.T
            uv = np.round(proj[:,:2] / np.maximum(proj[:,2:],.01)).astype(int)
            u,v = uv.T
            inside = (cos < .96) & (coords[:,2] > 0) & (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
            u,v = u[inside],v[inside]
            agreement = valid[v,u] & (np.abs(depth[v,u]-coords[inside,2]) < 1.75)
            hits[inside] += agreement
        total += len(sample)
        points.append(sample[hits >= 3])
        colors.append(rgb[hits >= 3])
    xyz = np.concatenate(points) + center
    color = np.concatenate(colors)
    candidate_count = len(xyz)
    if len(xyz):
        _, selected = np.unique(np.floor(xyz/args.voxel_mm).astype(int),axis=0,return_index=True)
        xyz,color = xyz[selected],color[selected]
        result = np.empty(len(xyz), dtype=[(a,"<f4") for a in "xyz"]+[(c,"u1") for c in ("red","green","blue")])
        for a,c in zip("xyz",xyz.T):
            result[a] = c
        for a,c in zip(("red","green","blue"),color.T):
            result[a] = c
        PlyData([PlyElement.describe(result,"vertex")], comments=["millimetres; camera Z backprojection and 3 other views"]).write(str(output/"gaussian_surface_mm.ply"))
    else:
        raise ValueError("No Gaussian samples had repeated multi-view depth support")
    if args.output_dir:
        for name in ("summary.json", "holdout_metrics.csv", "modeling_monitor.csv"):
            copy2(args.run/name, output/name)
    with (output/"render_metrics.csv").open("w",newline="") as f:
        out = csv.DictWriter(f,fieldnames=metrics[0])
        out.writeheader()
        out.writerows(metrics)
    residuals = [r["median_mvs_depth_residual_mm"] for r in metrics if r["median_mvs_depth_residual_mm"] != ""]
    (output/"surface_summary.json").write_text(json.dumps({
        "render_source": str(args.run), "voxel_mm": args.voxel_mm, "min_alpha": args.min_alpha,
        "views":len(views),"starting_render_samples":total,
        "supported_render_samples":candidate_count,"fused_vertices":len(xyz),
        "median_modeling_sam_mask_iou":float(np.median([r["sam_mask_iou"] for r in metrics])),
        "median_modeling_fg_psnr_db":float(np.median([r["modeling_fg_psnr_db"] for r in metrics])),
        "median_of_view_mvs_depth_error_mm":float(np.median(residuals)) if residuals else None,
        "validity":"within-modeling consistency diagnostics; local thin-stem metrology pending",
    },indent=2)+"\n")
    print(output, candidate_count, len(xyz), flush=True)


if __name__ == "__main__":
    main()
