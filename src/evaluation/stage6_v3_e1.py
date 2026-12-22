"""Build E1 holdout metrics, fixed-budget comparators and B0 review packages."""
import argparse
import csv
from importlib import import_module
import os
from pathlib import Path
import sys

import numpy as np

from stage6_v3_execution import BATCH,FOLDS,LOG,PLANTS,ROOT,SAM,TJR,digest,job,read,save
from stage6_v3_train_repairs import files_under


RESULT=ROOT/"results/34"/BATCH
RUNTIME=LOG/"runtime"


def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=()):
    columns=list(dict.fromkeys([*fields,*(k for r in rows for k in r)]))
    with path.open("x",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def holdout_render(checkpoint, inputs, folder):
    import torch
    from torch.nn import functional as F

    model=import_module("13_bfs_gaussians")
    data=torch.load(checkpoint,map_location="cpu",weights_only=True)
    params={k:v.to("mps") for k,v in data["params"].items()}
    variant=data["variant"]
    folder.mkdir(parents=True)
    prepared=[]
    with torch.inference_mode():
        for path in sorted(inputs.glob("*.npz")):
            with np.load(path) as src:
                truth=src["rgb"].astype(np.float32)/255.
                mask=src["mask"].astype(bool)
                pose=torch.as_tensor(src["view"],dtype=torch.float32,device="mps")
                intrinsics=torch.as_tensor(src["intrinsics"],dtype=torch.float32,device="mps")
            height,width=mask.shape
            if not mask.any():
                prepared.append(dict(image=path.stem,status="empty_holdout_mask"))
                continue
            rgbd,alpha,_=model.render(params,pose,intrinsics,width,height,variant)
            rgb=rgbd[...,:3].cpu()
            binary=alpha.cpu().numpy()>=.4
            truth *= mask[...,None]
            mse=float(np.mean(np.square(rgb.numpy()[mask]-truth[mask])))
            x=rgb.permute(2,0,1)[None]
            y=torch.from_numpy(truth).permute(2,0,1)[None]
            mx,my=(F.avg_pool2d(v,11,stride=1,padding=5) for v in (x,y))
            vx=F.avg_pool2d(x*x,11,stride=1,padding=5)-mx*mx
            vy=F.avg_pool2d(y*y,11,stride=1,padding=5)-my*my
            cross=F.avg_pool2d(x*y,11,stride=1,padding=5)-mx*my
            ssim=((2*mx*my+.01**2)*(2*cross+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
            prepared.append(dict(image=path.stem,status="rendered",foreground_psnr_db=-10*np.log10(max(mse,1e-10)),
                foreground_ssim=float(ssim[0].numpy()[:,mask].mean()),sam_mask_iou=float((binary&mask).sum()/max(1,(binary|mask).sum()))))
            yy,xx=np.nonzero(mask)
            region=np.s_[max(0,yy.min()-24):min(height,yy.max()+25),max(0,xx.min()-24):min(width,xx.max()+25)]
            a,b=x[...,region[0],region[1]].clamp(0,1),y[...,region[0],region[1]]
            h,w=a.shape[-2:]
            scale=min(1.,512/max(h,w))
            size=(max(64,round(h*scale)),max(64,round(w*scale)))
            a,b=(F.interpolate(v,size=size,mode="bilinear",align_corners=False,antialias=True) for v in (a,b))
            np.savez_compressed(folder/(path.stem+".npz"),predicted=a.numpy().astype(np.float16),reference=b.numpy().astype(np.float16))
    write_csv(folder/"per_view.csv",prepared,("image","status","foreground_psnr_db","foreground_ssim","sam_mask_iou"))


def holdout_lpips(folder):
    sys.path.insert(0,str(RUNTIME/"lpips"))
    os.environ["TORCH_HOME"]=str(RUNTIME/"torch")
    import lpips
    import torch

    torch.set_num_threads(2)
    estimator=lpips.LPIPS(net="alex",version="0.1",verbose=False).eval()
    metrics=csv_rows(folder/"per_view.csv")
    with torch.inference_mode():
        for row in metrics:
            if row["status"]!="rendered":
                row["lpips_alex_v0_1"]=""
                continue
            with np.load(folder/(row["image"]+".npz")) as data:
                pixels=[torch.from_numpy(data[key].astype(np.float32)) for key in ("predicted","reference")]
            row["lpips_alex_v0_1"]=float(estimator(*pixels,normalize=True).item())
    write_csv(folder/"holdout_metrics.csv",metrics,("image","status","lpips_alex_v0_1"))


def render_and_measure(label, checkpoint, inputs, target):
    receipt=target.with_name(target.name+"_verified.json")
    if receipt.is_file():
        return Path(exact_checkpoint(receipt)["path"])/"holdout_metrics.csv"
    target,attempt=free_attempt(target,label+"_holdout_render")
    job(label+"_holdout_render"+attempt,TJR,Path(__file__).name,("render",checkpoint,inputs,target),writes=[target])
    job(label+"_holdout_lpips"+attempt,SAM,Path(__file__).name,("lpips",target),writes=[target])
    save(receipt,dict(path=str(target),files=files_under(target)),seal=True)
    return target/"holdout_metrics.csv"


def exact_checkpoint(receipt):
    row=read(receipt)
    if any(digest(p)!=h for p,h in row["files"].items()):
        raise RuntimeError(f"An E1 checkpoint changed: {receipt.name}")
    return row


def free_attempt(target, task):
    for i in range(1,20):
        suffix="" if i==1 else f"_attempt{i}"
        path=target.with_name(target.name+suffix)
        if not path.exists() and not (LOG/(task+suffix+".log")).exists():
            return path,suffix
    raise RuntimeError(f"No remaining E1 attempt slot: {task}")


def train(variant, name, folder, metric, budget, source=None):
    receipt=folder/f"fit{budget}_verified.json"
    if receipt.is_file():
        return Path(exact_checkpoint(receipt)["path"])
    basename=name+f"_train{budget}"
    target,suffix=free_attempt(folder/f"fit{budget}",basename)
    flags=["--variant",variant,"--crop-to-foreground","--monitor-every","200"]
    if source is not None:
        flags.extend(("--resume-from",source/"checkpoint.pt"))
    job(basename+suffix,TJR,"stage6_v3_gaussians.py",(metric,target,"--steps",budget,*flags),writes=[folder])
    run=read(target/"summary.json")
    if run["steps"]!=budget or run["variant"]!=variant:
        raise RuntimeError(f"Incorrect E1 training budget in {target}")
    save(receipt,dict(path=str(target),files=files_under(target)),seal=True)
    return target


def coverage(surface, reference_sections, sign):
    from plyfile import PlyData
    from scipy.spatial import cKDTree

    v=PlyData.read(surface)["vertex"].data
    points=np.column_stack([v[k] for k in "xyz"])
    points[:,2]*=sign
    tree=cKDTree(points[:,2:3])
    counts=[]
    for row in csv_rows(reference_sections):
        if row["blocked"]!="False" or not row["radius_mm"]:
            continue
        center=np.array([float(row[k]) for k in ("x","y")]); z=float(row["height_mm"])
        radius=float(row["radius_mm"])
        slice_=points[tree.query_ball_point([z],.75),:2]-center
        radii=np.linalg.norm(slice_,axis=1)
        band=slice_[(.55*radius<=radii)&(radii<=1.45*radius)]
        azimuth=np.arctan2(band[:,1],band[:,0])
        counts.append(len(np.unique(np.floor((azimuth+np.pi)*4/np.pi).astype(int)%8)))
    return dict(thin_stem_sections_with_three_azimuth_bins=sum(c>=3 for c in counts),
                thin_stem_sections_available=len(counts),thin_stem_azimuth_bins_median=float(np.median(counts)) if counts else None)


def comparator(scan, row, marks, variant, inputs):
    folder=RESULT/"comparators"/scan/variant
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"comparator_verified.json"
    if receipt.is_file():
        return exact_checkpoint(receipt)["result"]
    metric=ROOT/row["metric"]
    name=scan+"_"+variant
    start=train(variant,name,folder,metric,1600)
    complete=train(variant,name,folder,metric,2600,start)
    heldout=render_and_measure(name,complete/"checkpoint.pt",inputs,folder/"holdout")
    b2,suffix=free_attempt(folder/"surface",name+"_fuse")
    job(name+"_fuse"+suffix,SAM,"13_bfs_surface_v7.py",(metric,complete,"--output-dir",b2,"--voxel-mm",".45","--min-alpha",".50"),writes=[folder])
    if Path(row.get("B2_summary","")).parent.name=="b2_v7_3":
        # Use the same basal support update as the selected B2 surface. The
        # frozen adapter expects the first fusion beside its render directory.
        stage,suffix=free_attempt(folder/"basal",name+"_basal")
        stage.mkdir()
        (stage/"fit2600").symlink_to(complete,target_is_directory=True)
        (stage/"b2").symlink_to(b2,target_is_directory=True)
        revised=stage/"surface"
        job(name+"_basal"+suffix,SAM,"13_bfs_update_basal_v7_3.py",(metric,stage/"fit2600",ROOT/row["masks"],
            ROOT/row["poses"],ROOT/row["calibration"],stage/"metric",revised),writes=[stage])
        b2=revised
    result=surface_row(scan,variant,row,b2/"gaussian_surface_mm.ply",b2/"surface_summary.json",heldout,marks)
    save(receipt,dict(result=result,files=files_under(b2)),seal=True)
    return result


def surface_row(scan, variant, row, surface, summary, holdout, sections):
    scores=csv_rows(holdout)
    use=[x for x in scores if x["status"]=="rendered"]
    meta=read(summary)
    sign=read(row["calibration"])["board_plant_side_z_sign"]
    return dict(scan=scan,variant=variant,surface=str(surface),surface_sha256=digest(surface),holdout=str(holdout),
                surface_summary=str(summary),holdout_views=len(use),
                **{key:float(np.median([float(r[key]) for r in use])) if use else None for key in
                   ("foreground_psnr_db","foreground_ssim","lpips_alex_v0_1")},
                mvs_depth_error_mm=meta["median_of_view_mvs_depth_error_mm"],fused_vertices=meta["fused_vertices"],
                **coverage(surface,sections,sign))


def b0_worker(sources, out):
    from PIL import Image,ImageOps
    for row in read(sources):
        with Image.open(row["source"]) as raw:
            rgb=ImageOps.exif_transpose(raw).convert("RGB")
            rgb.info.clear()
            rgb.save(out/row["image"],format="PNG",compress_level=2)


def b0():
    from stage6_v2_auto_mask_prompts import model_views
    groups=model_views()
    folder=RESULT/"B0_pending_human"
    if (folder/"status.json").is_file():
        return
    folder.mkdir()
    sources=[]
    for scan,frames in sorted(groups.items()):
        if scan.startswith("BFS_"):
            continue
        for target in [frames[i] for i in np.linspace(0,len(frames)-1,3).round().astype(int)]:
            sources.append(dict(scan=scan,image=f"P{len(sources)+1:03}.png",source=str(target)))
    plan=LOG/"B0_source_index.json"
    save(plan,sources,seal=True)
    job("E1_B0_anonymize",SAM,Path(__file__).name,("b0",plan,folder),writes=[folder],
        corpus=[Path(r["source"]) for r in sources])
    write_csv(folder/"annotation_template.csv",[dict(image=r["image"],point_id="",x_px="",y_px="",confidence="") for r in sources])
    save(folder/"status.json",dict(status="pending_human_point_selection",images=len(sources),
        estimated_person_minutes=[2*len(sources),4*len(sources)],assumption="2–4 person-minutes per image; no human annotations supplied"),seal=True)


def run():
    from stage6_v3_fold_tuning import checked_cache

    cache=checked_cache()
    if (RESULT/"predictions.json").is_file():
        raise RuntimeError("E1 prediction final table already exists")
    RESULT.mkdir(parents=True,exist_ok=True)
    b0()
    (RESULT/"holdout").mkdir(exist_ok=True)
    (RESULT/"comparators").mkdir(exist_ok=True)
    all_scans=cache["scans"]
    g1={r["scan"]:r for r in csv_rows(LOG/"shared_cache_g1_summary_v3.csv")}
    status,surfaces=[],[]
    representatives={}
    for plant in PLANTS:
        available=sorted(k for k,v in all_scans.items() if k.startswith(plant+"_") and v.get("B2_qualified"))
        if len(available)<3:
            raise RuntimeError(f"Three representative dates are required: {plant}")
        representatives[plant]=[available[i] for i in (0,len(available)//2,len(available)-1)]
    representative_path=RESULT/"representatives.json"
    if not representative_path.is_file():
        save(representative_path,dict(rule="first, later-middle for an even count, last qualified B2 date",scans=representatives),seal=True)
    elif read(representative_path)["scans"]!=representatives:
        raise RuntimeError("The representative date seal changed")
    for scan,row in sorted(all_scans.items()):
        plant=scan.split("_")[0]
        fold=next(k for k,v in FOLDS.items() if v[2]==plant)
        status.append(dict(**g1[scan],plant=plant,test_fold=fold,B1=row.get("B1"),B2=row.get("B2")))
        if not row.get("T0"):
            continue
        checkpoint=ROOT/row["T0"]
        inputs=checkpoint.parent.parent/"holdout_inputs"
        if scan in representatives[plant]:
            trained=read(checkpoint.parent/"summary.json")
            metric_views=sorted((ROOT/row["metric"]/"training_views").glob("*.npz"))
            if trained["steps"]!=2600 or trained["modeling_views"]!=len(metric_views):
                raise RuntimeError(f"The E1 comparison would change the B2 training budget or camera count: {scan}")
        target=RESULT/"holdout"/scan
        heldout=render_and_measure(scan,checkpoint,inputs,target)
        sections=ROOT/row["B2_candidates"]/"sections.csv"
        summary=ROOT/row["B2_summary"] if "B2_summary" in row else (ROOT/row["B2"]).parent/"surface_summary.json"
        surfaces.append(surface_row(scan,"B2",row,ROOT/row["B2"],summary,heldout,sections))
        if scan in representatives[plant]:
            for variant in ("2dgs","raw3dgs"):
                surfaces.append(comparator(scan,row,sections,variant,inputs))
    write_csv(RESULT/"G1_all_dates.csv",status)
    write_csv(RESULT/"appearance_depth_thin_stem.csv",surfaces)
    save(RESULT/"predictions.json",dict(status="completed",representatives=representatives,rows=surfaces),seal=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("run","render","lpips","b0"))
    cli.add_argument("paths",type=Path,nargs="*")
    a=cli.parse_args()
    {"run":run,"render":holdout_render,"lpips":holdout_lpips,"b0":b0_worker}[a.action](*a.paths)
