"""Find geometric junctions in modeling-view plant silhouettes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, label


def silhouette_skeleton(mask):
    from skimage.morphology import skeletonize

    yy,xx=np.nonzero(mask)
    if len(yy)==0:
        return np.empty((0, 0), bool), np.zeros(2, int)
    y0,y1=max(0,yy.min()-10), min(mask.shape[0],yy.max()+11)
    x0,x1=max(0,xx.min()-10), min(mask.shape[1],xx.max()+11)
    skel = skeletonize(mask[y0:y1,x0:x1])
    return skel, np.array([x0, y0])


def find_junctions(mask):
    skel, (x0, y0) = silhouette_skeleton(mask)
    return skeleton_junctions(skel, x0, y0)


def skeleton_junctions(skel, x0, y0):
    if not skel.size:
        return []
    neighbors = convolve(skel.astype(np.uint8),np.ones((3,3),np.uint8),mode="constant")-skel
    branch=skel&(neighbors>=3)
    groups,count=label(branch,structure=np.ones((3,3),int))
    points=[]
    for i in range(1,count+1):
        yy,xx=np.where(groups==i)
        v,u=float(yy.mean()),float(xx.mean())
        v0,v1=max(0,int(v)-14),min(skel.shape[0],int(v)+15)
        u0,u1=max(0,int(u)-14),min(skel.shape[1],int(u)+15)
        zy,zx=np.nonzero(skel[v0:v1,u0:u1])
        dx,dy=zx+u0-u,zy+v0-v
        rad=np.hypot(dx,dy)
        reach=(rad>=9)&(rad<=13)
        # A branch pixel must radiate in at least three well-separated directions.
        if reach.sum()<6:
            continue
        az=np.sort(np.arctan2(dy[reach],dx[reach]))
        gaps=np.diff(np.r_[az,az[0]+2*np.pi])
        breaks=np.flatnonzero(gaps>np.pi/5)
        rays=len(breaks)
        if rays>=3:
            first=(breaks[-1]+1)%len(az)
            ordered=np.roll(az,-first)
            angular_groups=np.split(ordered,np.where(np.diff(ordered)%(2*np.pi)>np.pi/5)[0]+1)
            directions=[float(np.angle(np.exp(1j*g).mean())) for g in angular_groups]
            points.append((u+x0,v+y0,rays,directions))
    return points


def sample_distance(distance, xy):
    import cv2

    xy = np.asarray(xy, dtype=np.float32)
    pixels = xy.reshape(-1, 1, 2)
    values = cv2.remap(distance, pixels[..., 0], pixels[..., 1],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return values.reshape(xy.shape[:-1])


def petiole_votes(distance, uv, heights, px_per_mm, radii, skeleton, origin):
    """Return insertion-height votes from the neck-exterior petiole ridge."""
    zy, zx = np.nonzero(skeleton)
    ridge = np.column_stack([zx, zy]) + origin
    votes = []
    for u, v, _, directions in skeleton_junctions(skeleton, *origin):
        if len(directions) < 3:
            continue
        seed = np.array([u, v])
        ix = int(np.argmin(np.linalg.norm(uv - seed, axis=1)))
        lo, hi = max(0, ix - 5), min(len(uv) - 1, ix + 5)
        span = np.linalg.norm(uv[hi] - uv[lo])
        if span < 1 or px_per_mm[ix] <= 0:
            continue
        tangent = (uv[hi] - uv[lo]) / span
        h_per_px = (heights[hi] - heights[lo]) / span
        across = np.array([-tangent[1], tangent[0]])
        # The point-cloud radius is only a prior. Estimate the stem width from
        # nearby projected sections, where the opposite margin is unobstructed.
        radius_px = np.clip(radii[ix], .6, 2.25) * px_per_mm[ix]
        center = uv[ix]
        near = np.arange(max(0, ix - 11), min(len(uv), ix + 12))
        widths = sample_distance(distance, uv[near])
        if np.any(widths >= .55 * radius_px):
            radius_px = np.clip(np.median(widths[widths >= .55 * radius_px]),
                                .65 * radius_px, 1.25 * radius_px)
        radius_px = max(2., radius_px)
        if np.linalg.norm(seed - center) > 1.15 * radius_px:
            continue
        rays = np.column_stack([np.cos(directions), np.sin(directions)])
        axial = rays @ tangent
        upper, lower = np.argmax(axial), np.argmin(axial)
        if axial[upper] < .62 or axial[lower] > -.62:
            continue
        others = np.delete(rays, [upper, lower], axis=0)
        outgoing = others[np.argmax(np.abs(others @ across))]
        side = np.sign(outgoing @ across)
        normal = across * side
        lateral = outgoing @ normal
        if lateral < .48:
            continue
        in_box = np.all(np.abs(ridge - seed) <= 7 * radius_px, axis=1)
        local = ridge[in_box]
        sx = (local - center) @ normal
        sy = (local - center) @ tangent
        seed_h = (seed - center) @ tangent
        slope0 = (outgoing @ tangent) / lateral
        seed_x = (seed - center) @ normal
        near_ray = np.abs(sy - seed_h - slope0 * (sx - seed_x)) <= .9 * radius_px
        strip = (sx >= 1.1 * radius_px) & (sx <= 2.3 * radius_px) & near_ray
        radii_px = sample_distance(distance, local[strip]) if strip.any() else np.empty(0)
        thin = (radii_px >= 1.) & (radii_px <= 1.15 * radius_px)
        x, y = sx[strip][thin], sy[strip][thin]
        direct = False
        if len(x) >= 5 and np.ptp(x) >= .52 * radius_px:
            slope, intercept = np.polyfit(x, y, 1)
            residual = np.abs(y - slope * x - intercept)
            keep = residual <= max(1.25, .25 * radius_px)
            if keep.sum() >= 5 and np.ptp(x[keep]) >= .52 * radius_px:
                slope, intercept = np.polyfit(x[keep], y[keep], 1)
                outward = np.array([1., slope])
                oriented = outward @ [lateral, outgoing @ tangent] > 0
                # Backtrack from the fitted neck-exterior ridge (x > 0).
                s_pet = -np.median(x[keep]) * np.linalg.norm(outward)
                if oriented and s_pet < 0 and abs(intercept - seed_h) <= 3.5 * radius_px:
                    insert = intercept
                    direct = True
        if not direct:
            axial_up = outgoing @ tangent
            # Horizontal and declining branches need no upward-neck correction.
            neck = radius_px * (axial_up + .40) if axial_up > .05 else 0.
            backtrack = min(neck / lateral, 1.35 * radius_px, 1.8 / h_per_px)
            insert = seed_h - backtrack
            slope = slope0
        # Locate the upper axil where the petiole's upper margin exits the
        # stem margin. Require a foreground-to-background crossing and an
        # adjacent stem wall before using its axial position as an upper bound.
        axil_x = 1.10 * radius_px
        levels = insert + slope * axil_x + np.linspace(-.3, 2.3, 27) * radius_px
        line = center + axil_x * normal + levels[:, None] * tangent
        inside = sample_distance(distance, line) > .4
        crossing = np.flatnonzero(inside[:-1] & ~inside[1:] & (levels[:-1] >= insert + slope * axil_x))
        axil_h = None
        if len(crossing):
            j = crossing[0]
            corner = (levels[j] + levels[j + 1]) / 2
            stem = center + .60 * radius_px * normal + corner * tangent
            if sample_distance(distance, stem) > .4:
                axil_h = heights[ix] + corner * h_per_px
                if insert > corner:
                    continue
        height = heights[ix] + insert * h_per_px
        if heights[0] < height < heights[-1]:
            votes.append((float(height), float(slope), direct, axil_h, float(lateral)))
    return votes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mask_source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--ridge-cache", action="store_true")
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.ridge_cache:
        with (a.mask_source/"quality.csv").open() as stream:
            ridges = {}
            for row in csv.DictReader(stream):
                if row["split"] != "modeling":
                    continue
                image = row["image"]
                with Image.open(a.mask_source/"plant_masks"/f"{image}.png") as source:
                    mask = np.asarray(source.convert("L")) > 0
                skeleton, origin = silhouette_skeleton(mask)
                ridges[image] = skeleton
                ridges[image+"__origin"] = origin
        with a.output.open("xb") as stream:
            np.savez_compressed(stream, **ridges)
        return
    with (a.mask_source/"quality.csv").open() as f, a.output.open("x",newline="") as out:
        rows=csv.DictReader(f)
        writer=csv.writer(out)
        writer.writerow(["image","u_px","v_px","branches","directions_rad"])
        for row in rows:
            if row["split"]!="modeling":
                continue
            image=row["image"]
            mask=np.asarray(Image.open(a.mask_source/"plant_masks"/f"{image}.png").convert("L"))>0
            for u,v,n,directions in find_junctions(mask):
                writer.writerow([image,u,v,n,json.dumps(directions)])


if __name__=="__main__":
    main()
