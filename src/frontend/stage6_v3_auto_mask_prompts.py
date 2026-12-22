"""Update only anomalous lower-board prompts using modeling RGB."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from stage6_auto_mask_prompts import frozen_bfs
from stage6_v2_auto_mask_prompts import OCCUPANCY, contour_masks, feature_maps, model_views, motion_support, stats, thumbnail
from stage6_v3_execution import LOG, ROOT, SAM, digest, job, read, save, stamp
from stage6_v3_train_repairs import PARENT_CACHE


OLD = ROOT / "configs/stage6_mask_prompts_v2.json"
PROMPTS = ROOT / "configs/stage6_mask_prompts_v3.json"
WORK = LOG / "prompts"
REQUIRED = {"CH_2025-07-01", "CH_2025-07-21"}


def paper_in_pot(gray, color_ok):
    """Find the rotated light marker sheet inside the dark pot rim."""
    h,w=gray.shape
    y,x=np.ogrid[:h,:w]
    search=(y>=.54*h)&(x>=.13*w)&(x<=.87*w)
    dark=((gray<=65)&search).astype(np.uint8)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
    dark=cv2.morphologyEx(dark,cv2.MORPH_CLOSE,kernel)
    count,labels,spec,_=cv2.connectedComponentsWithStats(dark)
    components=[k for k in range(1,count) if .19*w<=spec[k,2]<=.60*w and spec[k,4]>=.025*h*w]
    if not components:
        return None
    idx=max(components,key=lambda k:spec[k,4])
    yy,xx=np.nonzero(labels==idx)
    pot=np.zeros_like(dark)
    cv2.fillConvexPoly(pot,cv2.convexHull(np.column_stack((xx,yy)).astype(np.int32)),1)
    white=((pot>0)&(gray>=84)&color_ok).astype(np.uint8)
    white=cv2.morphologyEx(white,cv2.MORPH_CLOSE,kernel)
    n,lab,parts,_=cv2.connectedComponentsWithStats(white)
    if n<2:
        return None
    k=1+int(np.argmax(parts[1:,4]))
    yy,xx=np.nonzero(lab==k)
    if len(xx)<.014*h*w:
        return None
    result=np.zeros_like(dark)
    cv2.fillConvexPoly(result,cv2.convexHull(np.column_stack((xx,yy)).astype(np.int32)),1)
    return result


def estimate(paths, previous, *, rim_anchored=False):
    images = [thumbnail(path) for path in paths]
    h,w = images[0].shape[:2]
    images = [cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA) if img.shape[:2]!=(h,w) else img for img in images]
    moving, static = motion_support(images)
    features = [feature_maps(img) for img in images]
    ink = np.mean([row[2] for row in features], axis=0).astype(np.float32)
    y, x = np.ogrid[:h,:w]
    lateral = (x >= .055*w) & (x <= .945*w) & (y >= .35*h)
    density = cv2.GaussianBlur(ink, (53,53), 0)
    floor = max(float(np.quantile(density[lateral],.48)), .000045)
    texture = cv2.morphologyEx(((density>=floor)&lateral).astype(np.uint8), cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)))
    band = cv2.dilate(texture,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(29,29))).astype(bool) & lateral
    if rim_anchored:
        detected=[m for gray,color,_,_ in features if (m:=paper_in_pot(gray,color)) is not None]
    else:
        detected=[m for gray,color,dots,_ in features if (m:=contour_masks(gray,color,dots,moving,band)) is not None]
    occupancy = np.sum(detected,axis=0)/len(images) if detected else np.zeros((h,w))
    consensus = ((occupancy >= OCCUPANCY) & lateral).astype(np.uint8)
    count, labels, parts, _ = cv2.connectedComponentsWithStats(consensus)
    used_motion_component = count>1 and int(max(parts[1:,4])) > .012*h*w
    if used_motion_component:
        label = 1+int(np.argmax(parts[1:,4]))
        yy,xx = np.nonzero(labels==label)
    elif not rim_anchored:
        roi = np.zeros((h,w), np.uint8)
        cv2.fillConvexPoly(roi, np.rint(np.array(previous["board_polygon"])*[w,h]).astype(np.int32), 1)
        yy,xx = np.nonzero((roi>0)&band)
        if len(xx)<.012*h*w:
            raise ValueError("No lower-frame fiducial region supports the previous outline")
    else:
        raise ValueError("The black rim did not support a stable printed-board footprint")
    low = xx[yy >= np.quantile(yy,.62)]
    lo,hi = np.quantile(low,[.04,.96])/w
    endpoints = np.array([[lo-.025,.979],[hi+.025,.979]])
    lower = np.column_stack((xx/w,yy/h)).astype(np.float32)
    hull = cv2.convexHull(lower)[:,0,:]
    middle = hull.mean(axis=0)
    hull = middle+1.06*(hull-middle)+np.sign(hull-middle)*[.012,.015]
    hull = np.clip(np.vstack([hull,endpoints]), [.035,.35], [.965,.989]).astype(np.float32)
    hull = cv2.approxPolyDP(cv2.convexHull(hull),.005,True)[:,0,:]
    qc = stats(hull,static,ink,occupancy,len(detected))
    qc.update(board_y_max=float(hull[:,1].max()), used_48_percent_component=bool(used_motion_component),
              auto_quality_passed=bool(.35-1e-7<=hull[:,1].min() and hull[:,1].max()>=.96 and
                                       .022<=qc["board_area_fraction"]<=.66 and qc["board_dark_pattern_density"]>.001))
    if rim_anchored:
        qc["auto_quality_passed"] = bool(qc["auto_quality_passed"] and qc["board_y_min"]>=.55 and
                                         qc["board_x_span"]<=.56 and qc["board_area_fraction"]<=.27)
        qc["black_pot_rim_anchor"]=True
    if not qc["auto_quality_passed"]:
        raise ValueError(f"Lower-board prompt QC failed: {qc}")
    return dict(previous, board_polygon=np.round(hull,6).tolist(), qc=qc,
                source="modeling_only_lower_board_motion_and_fiducials_v3")


def tile(scan, path, settings, changed):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((306,204))
    draw = ImageDraw.Draw(image)
    w,h = image.size
    vertices = [(int(x*w),int(y*h)) for x,y in settings["board_polygon"]]
    draw.line(vertices+[vertices[0]], fill="#ff5da7", width=2)
    x0,y0,x1,y1 = settings["plant_box"]
    draw.rectangle((x0*w,y0*h,x1*w,y1*h), outline="#8fe15d", width=2)
    canvas = Image.new("RGB",(320,232),"#24292f")
    canvas.paste(image,((320-w)//2,4))
    ImageDraw.Draw(canvas).text((8,211),scan+("  updated" if changed else ""),fill="white")
    canvas.save(WORK/f"{scan}.jpg",quality=91)


def worker(scan):
    cv2.setNumThreads(2)
    previous = read(OLD)["scans"][scan]
    cache = read(PARENT_CACHE)["scans"][scan]
    paths = model_views()[scan]
    shape = thumbnail(paths[len(paths)//2]).shape
    y = [xy[1] for xy in previous["board_polygon"]]
    changed = scan in REQUIRED or (shape[1]/shape[0] >= 1.2 and cache["status"]=="failed_scale" and
                                  (min(y)<.25 or max(y)<.94))
    settings = estimate(paths,previous,rim_anchored=scan=="CH_2025-07-21") if changed else previous
    save(WORK/f"{scan}.json",dict(settings=settings, changed=changed, prior_y=[min(y),max(y)],aspect=shape[1]/shape[0]))
    tile(scan, paths[len(paths)//2], settings, changed)


def run():
    inherited = frozen_bfs()
    prior = read(OLD)
    groups = model_views()
    new = sorted(set(groups)-set(inherited))
    assert len(new)==30 and set(prior["scans"])==set(groups)
    WORK.mkdir(exist_ok=True)
    for scan in new:
        if not all((WORK/(scan+suffix)).is_file() for suffix in (".json",".jpg")):
            jobs = groups[scan]
            primary_label=f"prompt_{scan}"
            labels=[primary_label,*[f"prompt_visual_recheck_{i:02}_{scan}" for i in range(1,10)]]
            label=next(name for name in labels if not (LOG/(name+".log")).exists())
            job(label,SAM,Path(__file__).name,("worker",scan),writes=[WORK],corpus=jobs)
    rows = {scan:read(WORK/f"{scan}.json") for scan in new}
    changes = sorted(k for k,v in rows.items() if v["changed"])
    if not REQUIRED.issubset(changes):
        raise ValueError("Required lower-board prompts were not updated")
    image = Image.new("RGB",(320*6,232*5),"#24292f")
    for i,scan in enumerate(new):
        with Image.open(WORK/f"{scan}.jpg") as patch:
            image.paste(patch,(320*(i%6),232*(i//6)))
    overview = LOG/"prompt_overlays_v3_overview.jpg"
    image.save(overview,quality=93)
    settings = {**prior["scans"], **{k:v["settings"] for k,v in rows.items()}}
    assert all(settings[k]==prior["scans"][k] for k in inherited)
    save(PROMPTS,dict(status="sealed",sealed_at=stamp(),manual_minutes=0,image_long_edge=prior["image_long_edge"],
                      parent_sha256=digest(OLD),views_sha256=prior["views_sha256"],
                      overview_sha256=digest(overview),changed_scans=changes,scans=settings),seal=True)
    print("Prompts updated:", ", ".join(changes), flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","worker"))
    parser.add_argument("scan",nargs="?")
    args=parser.parse_args()
    run() if args.action=="run" else worker(args.scan)
