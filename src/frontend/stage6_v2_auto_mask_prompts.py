"""Derive shared modeling-only board prompts from motion, fiducials, and 48% occupancy."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

import cv2
import numpy as np

from stage6_auto_mask_prompts import frozen_bfs, sheet, thumbnail
from stage6_v2_execution import CORPUS, LOG, PLANTS, PREDICTION_VIEWS, PRIOR, ROOT, SAM, digest, policy, read, save, stamp, timed

PROMPTS = ROOT / "configs/stage6_mask_prompts_v2.json"
OVERLAYS = LOG / "prompt_overlays_v2"
QC = LOG / "prompt_qc_v2.csv"
OCCUPANCY = .48


def model_views():
    groups = defaultdict(list)
    with PREDICTION_VIEWS.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["plant"] not in PLANTS or row["split"] != "modeling":
                continue
            source = (ROOT.parent / row["rgb_path"]).resolve(strict=True)
            if not source.is_relative_to(CORPUS) or source.suffix.lower() not in (".jpg", ".jpeg"):
                raise ValueError("Modeling view escaped the image corpus")
            groups[row["plant"] + "_" + row["date"]].append((int(row["capture_order"]), source))
    if len(groups) != 42:
        raise ValueError(f"Expected 42 modeling scans, found {len(groups)}")
    return {key:[p for _, p in sorted(values)] for key, values in groups.items()}


def feature_maps(image):
    """Separate dark printed blobs from the curtain, large shadows, and stands."""
    h, w = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    light, a, b = lab.transpose(2, 0, 1).astype(np.int16)
    gray = light.astype(np.uint8)
    near_light = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9)))
    contrast = near_light.astype(np.int16) - light
    smooth = cv2.medianBlur(gray, 9)
    color_ok = (a >= 109) & (a <= 136) & (b >= 115) & (b <= 149)
    mask = (contrast >= 15) & (smooth >= 78) & (smooth.astype(np.int16)-light >= 8) & color_ok
    mask[:round(.18*h)] = False
    mask[:, :round(.045*w)] = False
    mask[:, round(.955*w):] = False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    good = [i for i, (_, _, x, y, area) in enumerate(stats) if i and
            2 <= area <= 48 and max(x,y) <= 2.5*min(x,y)]
    dots = np.isin(labels, good)
    red,green,blue = image.astype(np.int16).transpose(2,0,1)
    border = lab[:, :round(.10*w)]
    plant = ((2*green-red-blue > 14) & (green > red+3) & (green > blue+8) &
             (b >= max(136, np.median(border[...,2])+5)) & (a <= min(121,np.median(border[...,1])-2)))
    return gray,color_ok,dots,plant


def motion_support(images):
    grey = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in images])
    # Camera framing is fixed in pixel coordinates. Remove frame-wide lighting
    # changes estimated in the outer strips before measuring local variation.
    strips = np.concatenate([grey[:, :, :20], grey[:, :, -20:]], axis=2)
    offset = np.median(strips, axis=(1,2))
    grey = grey.astype(np.float32) - offset[:,None,None]
    amplitude = np.percentile(grey, 90, axis=0) - np.percentile(grey, 10, axis=0)
    moving = amplitude >= 8.
    stable = amplitude < 7.
    return moving, stable


def contour_masks(gray, color_ok, texture, moving, band):
    h,w = gray.shape
    y,x = np.ogrid[:h,:w]
    # The narrow edge exclusion prevents the outer frame of the backdrop from
    # merging with the white disk. Bright pixels can bridge printed dot holes.
    support = color_ok & band & (y >= .21*h) & (x >= .025*w) & (x < .975*w)
    if not np.any(support):
        return None
    smoothed = cv2.GaussianBlur(gray, (7,7), 0)
    activity = cv2.GaussianBlur(moving.astype(np.float32),(31,31),0) >= .20
    edge = cv2.Canny(smoothed, 18, 65)
    best = None
    minimum = max(8,np.count_nonzero(texture)//16)
    for q in (.30,.46,.60,.74):
        cut = max(69., float(np.quantile(smoothed[support],q))-3.)
        binary = (support & (smoothed >= cut) & activity).astype(np.uint8)
        binary = cv2.morphologyEx(binary,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
        contours,_ = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            left,top,dx,dy = cv2.boundingRect(contour)
            if (len(contour) < 6 or dx < .13*w or dy < .07*h or dx > .94*w or dy > .71*h or
                    top+dy/2 < .48*h or not .23*w <= left+dx/2 <= .77*w):
                continue
            area = cv2.contourArea(contour)
            if area < .008*w*h:
                continue
            ellipse = cv2.fitEllipse(contour)
            (cx,cy),(axis1,axis2),_ = ellipse
            if min(axis1,axis2) <= 1 or not (.20*w < cx < .80*w and .44*h < cy < 1.07*h):
                continue
            fill = area/(np.pi*axis1*axis2/4)
            if not .44 <= fill <= 1.38:
                continue
            region = np.zeros((h,w), np.uint8)
            cv2.drawContours(region,[cv2.convexHull(contour)],-1,1,cv2.FILLED)
            selected = region.astype(bool)
            ink = np.count_nonzero(texture & selected)
            if ink < minimum:
                continue
            inner = cv2.erode(region,np.ones((7,7),np.uint8)).astype(bool)
            edge_rate = np.count_nonzero((edge > 0) & selected) / max(1,np.count_nonzero(selected))
            score = ink / area**.36 * min(fill,1.13) * (1.05-abs(cx/w-.49)) * (1+edge_rate)
            if np.count_nonzero(inner) and (best is None or score > best[0]):
                best = (score,region)
    return None if best is None else best[1]


def printed_floor(dots):
    """Locate the top of the lower, laterally distributed printed-dot band."""
    h,w = dots.shape
    lateral = .5 * (dots[:,round(.13*w):round(.34*w)].mean(axis=1)
                  + dots[:,round(.65*w):round(.86*w)].mean(axis=1))
    smooth = gaussian_filter1d(lateral, .015*h)
    start = round(.43*h)
    end = round(.93*h)
    peak = start + int(np.argmax(smooth[start:end]))
    threshold = .28*smooth[peak]
    top = peak
    while top>0 and smooth[top]>=threshold:
        top -= 1
    return np.clip(top/h-.017,.20,.72)


def polygon_from_board(board, h, w):
    contours,_ = cv2.findContours(board,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No stable board component reaches 48% modeling-view occupancy")
    contour = max(contours,key=cv2.contourArea)
    hull = cv2.convexHull(contour).astype(np.float32)[:,0,:] / [w,h]
    center = hull.mean(axis=0)
    hull = center + 1.06*(hull-center) + np.sign(hull-center)*[.012,.015]
    hull = np.clip(hull,.003,.997)
    return cv2.approxPolyDP(hull.astype(np.float32),.006,True)[:,0,:]


def stats(polygon, static, texture, occupancy, detections):
    h,w = static.shape
    region = np.zeros((h,w),np.uint8)
    cv2.fillConvexPoly(region,np.rint(np.array(polygon)*[w,h]).astype(np.int32),1)
    mask = region.astype(bool)
    pixels = np.count_nonzero(mask)
    if not pixels:
        raise ValueError("Empty board polygon")
    return dict(board_area_fraction=pixels/(h*w),board_y_min=float(np.min(np.asarray(polygon)[:,1])),
        board_x_span=float(np.ptp(np.asarray(polygon)[:,0])),static_background_fraction=float(np.mean(static[mask])),
        board_dark_pattern_density=float(np.mean(texture[mask])),
        occupancy_fraction_above_48=float(np.mean(occupancy[mask]>=OCCUPANCY)),
        median_occupancy_inside=float(np.median(occupancy[mask])),
        views_with_detected_board=int(detections))


def estimate(paths):
    images = [thumbnail(p) for p in paths]
    h,w = images[0].shape[:2]
    images = [cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA) if im.shape[:2]!=(h,w) else im for im in images]
    moving,static = motion_support(images)
    clues = [feature_maps(im) for im in images]
    dots = np.mean([f[2] for f in clues],axis=0).astype(np.float32)
    smudge = cv2.GaussianBlur(dots,(53,53),0)
    y,x = np.ogrid[:h,:w]
    floor = printed_floor(dots)
    center_band = (y >= max(.21,floor-.03)*h) & (x >= .07*w) & (x <= .93*w)
    eligible = smudge[center_band]
    # Texture band follows recurring small printed fiducials, while the
    # region segmentation still requires light plate pixels and motion.
    base = max(float(np.quantile(eligible,.55)), .000045)
    texture_band = (smudge >= base) & center_band
    texture_band = cv2.morphologyEx(texture_band.astype(np.uint8),cv2.MORPH_CLOSE,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)))
    texture_band = cv2.dilate(texture_band,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(29,29))).astype(bool)
    votes = np.zeros((h,w),np.uint16)
    detections = 0
    plant_points = []
    for gray,color_ok,texture,plant in clues:
        good = contour_masks(gray,color_ok,texture,moving,texture_band)
        if good is not None:
            votes += good
            detections += 1
        view = plant & ((x>=.08*w) & (x<=.92*w)) & (y>=.015*h)
        _, labels, parts, _ = cv2.connectedComponentsWithStats(view.astype(np.uint8))
        ids = [i for i,(_,_,dx,dy,n) in enumerate(parts) if i and n>=5 and (dx*dy>=7)]
        py,px = np.nonzero(np.isin(labels,ids))
        if len(px)>=5:
            plant_points.append([np.quantile(px,.006)/w,np.quantile(py,.006)/h,
                                np.quantile(px,.994)/w,np.quantile(py,.994)/h])
    occupancy = votes/len(images)
    board = ((occupancy>=OCCUPANCY) & (y>=floor*h)).astype(np.uint8)
    polygon = polygon_from_board(board,h,w)
    qc = stats(polygon,static,dots,occupancy,detections)
    qc["modeling_views"] = len(images)
    qc["printed_texture_floor"] = float(floor)
    if len(plant_points) < max(5,len(images)//2):
        raise ValueError("Not enough green-canopy evidence")
    b = np.asarray(plant_points)
    box = np.clip(np.r_[np.quantile(b[:,:2],.035,axis=0)-[.04,.047],
                        np.quantile(b[:,2:],.965,axis=0)+[.04,.045]],.003,.997)
    qc["auto_quality_passed"] = (.025 <= qc["board_area_fraction"] <= .66 and
        qc["board_y_min"]>=max(.17,floor-.08) and qc["board_x_span"]<=.94 and qc["static_background_fraction"]<=.45 and
        qc["board_dark_pattern_density"]>=.0015 and qc["occupancy_fraction_above_48"]>=.52)
    return dict(plant_box=box.tolist(),board_polygon=polygon.tolist(),
        source="modeling_only_motion_fiducials_and_occupancy",modeling_views=len(images),qc=qc)


def worker(scan, output):
    cv2.setNumThreads(2)
    paths = model_views()[scan]
    frozen = frozen_bfs()
    settings = (dict(frozen[scan], qc=dict(auto_quality_passed=True, source="inherited_BFS_prompt"),
                     modeling_views=len(paths)) if scan in frozen else estimate(paths))
    sheet(output/(scan+".jpg"),paths,settings)
    save(output/(scan+".json"),settings)
    print(scan, settings["qc"], flush=True)


def prepare(args):
    if not PREDICTION_VIEWS.is_file():
        frozen = PRIOR/"prediction_views.csv"
        if frozen.stat().st_mode & 0o777 != 0o444:
            raise ValueError("Previous modeling view inventory is not sealed")
        PREDICTION_VIEWS.write_bytes(frozen.read_bytes())
        PREDICTION_VIEWS.chmod(0o444)
    output = args.output or OVERLAYS
    output.mkdir(exist_ok=True)
    groups = model_views()
    failures=[]
    for scan, paths in sorted(groups.items()):
        if args.scans and scan not in args.scans:
            continue
        if all((output/(scan+suffix)).is_file() for suffix in (".json",".jpg")):
            continue
        rc = timed(f"{output.name}_{scan}", [SAM,"-B",__file__,"worker","--scans",scan,"--output",output],
                   sandbox=policy([output],predicting=True,corpus_paths=paths),
                   input_scope=f"{len(paths)} modeling thumbnails")
        if rc:
            failures.append(scan)
    print("Prompt worker failures:",failures,flush=True)
    return int(bool(failures))


def seal(output):
    settings = {scan:read(output/(scan+".json")) for scan in model_views()}
    columns=["scan","source","modeling_views","board_area_fraction","board_y_min","board_x_span",
             "static_background_fraction","board_dark_pattern_density","printed_texture_floor","occupancy_fraction_above_48",
             "median_occupancy_inside","views_with_detected_board","auto_quality_passed"]
    with QC.open("x",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        for scan, p in sorted(settings.items()):
            writer.writerow(dict(scan=scan,modeling_views=p["modeling_views"],source=p["source"],
                                 **{k:v for k,v in p["qc"].items() if k not in ("source","modeling_views")}))
    QC.chmod(0o444)
    if any(not p["qc"]["auto_quality_passed"] for p in settings.values()):
        raise RuntimeError("Prompt QC did not clear every automatic scan")
    overlays = {p.name:digest(p) for p in sorted(output.glob("*.jpg"))}
    if len(overlays)!=42:
        raise RuntimeError("Expected 42 prompt contact sheets")
    save(PROMPTS,dict(status="sealed",sealed_at=stamp(),image_long_edge=1600,manual_minutes=0,
                      views_sha256=digest(PREDICTION_VIEWS),qc_sha256=digest(QC),overlays_sha256=overlays,
                      minimum_occupancy=OCCUPANCY,scans=settings),seal=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","worker","seal"))
    cli.add_argument("--scans",nargs="+")
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    if args.action=="prepare":
        raise SystemExit(prepare(args))
    if args.action=="worker":
        worker(args.scans[0],args.output or OVERLAYS)
    else:
        seal(args.output or OVERLAYS)
