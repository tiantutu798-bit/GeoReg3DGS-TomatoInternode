"""Refine SAM foreground using modeling-view geometric support and local RGB."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData
from scipy.ndimage import label

from phase2_geometry import project


EXP = Path(__file__).resolve().parents[1]
R = EXP / "results"
PILOT = "20261202_bfs_pilot"
FOLLOW = "20261202_bfs_followup"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dilation(image, radius):
    return cv2.dilate(image, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2))


def projection(verts, view, camera):
    uv,z = project(verts,view,camera)
    # Avoid casting any nonfinite projection to integer.
    finite = (z>0)&np.isfinite(uv).all(axis=1)
    xy = np.rint(np.where(finite[:,None],uv,0)).astype(np.int32)
    u,v=xy.T
    good = finite&(u>=0)&(u<camera["width"])&(v>=0)&(v<camera["height"])
    return u,v,good


def rgb_refine(img, original, hit, geometry, box, policy):
    x0,y0,x1,y1=box
    left=max(0,x0-25)
    right=min(img.shape[1],x1+25)
    top=max(0,y0-25)
    bottom=min(img.shape[0],y1+35)
    crop=np.s_[top:bottom,left:right]
    bgr=img[crop]
    old=original[crop]
    cloud=hit[crop]
    dense=geometry[crop]
    core=dilation(cloud,policy["projection_radius_px"])
    halo=dilation(cloud,policy["possible_foreground_radius_px"])
    full_near=dilation(dense,4)
    lab=cv2.cvtColor(bgr,cv2.COLOR_BGR2LAB)
    light,green_red,blue_yellow=lab.astype(np.int16).transpose(2,0,1)
    pool=(halo==0)&(old==0)
    neutral_a,neutral_b=np.median(lab[pool],axis=0)[1:] if pool.sum()>=100 else np.median(lab.reshape(-1,3),axis=0)[1:]
    chroma=(blue_yellow>=neutral_b+policy["board_lab_b_margin"])|(green_red<=neutral_a-8)
    local_bright=dilation(lab[:,:,0],12).astype(np.int16)
    dark=(local_bright-light>=policy["local_lightness_drop"])
    foreground_color=chroma|dark
    # Point support from other modeling views gives a prior for thin stems.
    possible=((halo>0)&foreground_color)|((old>0)&chroma)
    fg=(core>0)&foreground_color&((old>0)|chroma|((local_bright-light)>30))
    uncertain=((halo>0)&chroma)|((old>0)&chroma&(full_near>0))
    labels=np.full(old.shape,cv2.GC_BGD,np.uint8)
    labels[possible]=cv2.GC_PR_BGD
    labels[uncertain]=cv2.GC_PR_FGD
    labels[fg]=cv2.GC_FGD
    if int(fg.sum())<30:
        return original.copy(),"retained_sam_insufficient_geometry",int(fg.sum())
    cv2.grabCut(bgr,labels,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),
                2,cv2.GC_INIT_WITH_MASK)
    candidate=((labels==cv2.GC_FGD)|(labels==cv2.GC_PR_FGD))&possible
    # Retain disconnected visible leaf parts when there is projected support.
    cc,num=label(dilation(candidate.astype(np.uint8),policy["component_join_radius_px"])>0)
    support=np.bincount(cc[fg],minlength=num+1)
    support[0]=0
    primary=int(np.argmax(support))
    result=np.zeros_like(original)
    result[crop]=(candidate&(cc==primary)).astype(np.uint8)*255
    if np.count_nonzero(result)<100:
        return original.copy(),"retained_sam_tiny_refined_mask",int(fg.sum())
    return result,"geometry_rgb_refined",int(fg.sum())


def run_date(date, args, config):
    scan="BFS_2025-"+date
    add=date in ("05-20","06-17","06-20")
    batch=FOLLOW if add else PILOT
    source=R/"08"/batch/scan
    scene=json.loads((R/"09"/batch/scan/"poses.json").read_text())
    calbatch=batch if add or date in ("05-08","05-29") else PILOT+"_retry1"
    cal=json.loads((R/"10"/calbatch/scan/"calibration.json").read_text())
    cloud_root=FOLLOW if add else PILOT+"_retry1"
    if date=="05-08":
        cloud_root=config["batch"]
    v=PlyData.read(str(R/"12"/cloud_root/scan/"dense.ply"))["vertex"].data
    xyz=np.column_stack([v[k] for k in "xyz"])
    policy=config["mask"]
    s=cal["scale_mm_per_sfm_unit"]
    rotation=np.array(cal["rotation"])
    t=np.array(cal["translation_mm"])
    mm=s*(xyz@rotation.T)+t
    sign=cal["board_plant_side_z_sign"]
    use=(sign*mm[:,2]>=policy["min_height_mm"])&(sign*mm[:,2]<=180)&(np.linalg.norm(mm[:,:2]-[32,53],axis=1)<100)
    xyz,mm=xyz[use],mm[use]
    _,ids=np.unique(np.floor(mm/policy["voxel_mm"]).astype(np.int32),axis=0,return_index=True)
    xyz=xyz[ids]
    camera=scene["camera"]
    poses={q["image"]:np.array(q["world_to_camera"]) for q in scene["images"]}
    model_ids={q["image"] for q in scene["images"] if q["split"]=="modeling"}
    old_mask={}
    projected={}
    votes={}
    cloud=np.zeros(len(xyz),np.int16)
    opportunities=np.zeros(len(xyz),np.int16)
    ledger=read_csv(source/"quality.csv")
    for row in ledger:
        name=row["image"]
        mask=cv2.imread(str(source/"plant_masks"/f"{name}.png"),cv2.IMREAD_GRAYSCALE)
        old_mask[name]=mask
        if name not in poses:
            continue
        projected[name]=projection(xyz,poses[name],camera)
        if name in model_ids:
            u,w,vis=projected[name]
            vote=np.zeros(len(xyz),bool)
            vote[vis]=dilation(mask,3)[w[vis],u[vis]]>0
            votes[name]=vote
            cloud+=vote
            opportunities+=vis
    output=args.output/scan
    output.mkdir(parents=True,exist_ok=False)
    (output/"images").symlink_to((source/"images").resolve(),target_is_directory=True)
    (output/"sfm_masks").symlink_to((source/"sfm_masks").resolve(),target_is_directory=True)
    images=output/"plant_masks"
    overlays=output/"overlays"
    images.mkdir()
    overlays.mkdir()
    summary=[]
    thumbnails=[]
    for row in ledger:
        if args.modeling_only and row["split"]!="modeling":
            continue
        name=row["image"]
        old=old_mask[name]
        img=cv2.imread(str(source/"images"/name))
        hit=np.zeros_like(old)
        geometry=np.zeros_like(old)
        if name in projected:
            u,w,vis=projected[name]
            others=cloud-votes.get(name,False)
            othern=opportunities-(vis if name in model_ids else False)
            keep=vis&(others>=policy["other_modeling_votes"])&(others>=policy["other_modeling_vote_rate"]*othern)
            wide=vis&(others>=2)
            hit[w[keep],u[keep]]=255
            geometry[w[wide],u[wide]]=255
            improved,status,seeds=rgb_refine(img,old,hit,geometry,json.loads(row["box_xyxy_resized"]),policy)
        else:
            improved,status,seeds=old,"retained_sam_unlocalized",0
        cv2.imwrite(str(images/f"{name}.png"),improved)
        rgbmask=(improved>0)
        retained=(old>0)
        before=img.copy()
        after=img.copy()
        before[retained]=(0.57*before[retained]+0.43*np.array([40,226,85])).astype(np.uint8)
        after[rgbmask]=(0.57*after[rgbmask]+0.43*np.array([40,226,85])).astype(np.uint8)
        tile=np.concatenate([img,before,after],axis=1)
        cv2.imwrite(str(overlays/f"{name}.jpg"),tile)
        thumb=Image.fromarray(cv2.cvtColor(tile,cv2.COLOR_BGR2RGB))
        thumb.thumbnail((780,180))
        thumbnails.append((name,row["split"],thumb))
        summary.append({**row,"base_plant_pixels":int(retained.sum()),"plant_pixels":int(rgbmask.sum()),
                        "removed_pixels":int((retained&~rgbmask).sum()),"added_pixels":int((rgbmask&~retained).sum()),
                        "geometry_rgb_seeds":seeds,"refinement_status":status})
    with (output/"quality.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    sheet=Image.new("RGB",(1560,((len(thumbnails)+1)//2)*193+30),"white")
    d=ImageDraw.Draw(sheet)
    d.text((10,10),"RGB         |         Stage 08 SAM prior         |         Geometric RGB refinement      (green overlay)",fill="#172e28")
    for i,(name,split,item) in enumerate(thumbnails):
        x=i%2*780
        y=i//2*193+31
        sheet.paste(item,(x,y))
        d.text((x+3,y+176),f"{name}  {split}",fill="#172e28")
    sheet.save(output/"contact_sheet.jpg",quality=91)
    print(scan,len(summary),sum(r["removed_pixels"] for r in summary),sum(r["added_pixels"] for r in summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--date",action="append",required=True)
    p.add_argument("--modeling-only",action="store_true")
    args=p.parse_args()
    config=json.loads((EXP/"configs/phase2_bfs_automatic.json").read_text())
    cv2.setNumThreads(2)
    cv2.setRNGSeed(390)
    for date in args.date:
        run_date(date,args,config)


if __name__=="__main__":
    main()
