"""Trace a conservative shared B1/B2 main-axis candidate and report interruptions."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from phase2_geometry import project


def table(path, rows, fields):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def trace_directional(points):
    """Follow the recent stem direction before considering local slice support."""
    slice_step = 1.25
    search_radius = 3.6
    roots = points[(points[:, 2] > 2) & (points[:, 2] < 7), :2]
    if len(roots) < 15:
        return [], "missing_base_geometry"
    support = cKDTree(roots).query_ball_point(roots, 2.5, return_length=True)
    center = roots[np.argmax(support)]
    sections = []
    skipped = 0
    for height in np.arange(3.5, np.percentile(points[:, 2], 98), slice_step):
        xy = points[np.abs(points[:, 2] - height) < slice_step, :2]
        predicted = center.copy()
        if len(sections) >= 5:
            start = sections[-5]
            span = sections[-1]["height_mm"] - start["height_mm"]
            slope = (center - [start["x"], start["y"]]) / span
            slope *= min(1.0, 0.32 / max(np.linalg.norm(slope), 1e-9))
            predicted += slope * slice_step * (1 + skipped)
        local = xy[np.linalg.norm(xy - predicted, axis=1) < search_radius]
        if len(local) < 7:
            skipped += 1
            if skipped == 2:
                return sections, "broken_or_occluded_axis"
            continue
        if skipped and not sections:
            return sections, "missing_base_geometry"
        adjustment = np.median(local, axis=0) - predicted
        adjustment *= min(1.0, 0.55 / max(np.linalg.norm(adjustment), 1e-9))
        candidate = predicted + 0.7 * adjustment
        distances = np.linalg.norm(xy - candidate, axis=1)
        stem = distances < 3.8
        lateral = (distances >= 3.8) & (distances < 11.0)
        if stem.sum() < 7:
            skipped += 1
            if skipped == 2:
                return sections, "broken_or_occluded_axis"
            continue
        skipped = 0
        center = candidate
        sections.append(dict(x=center[0], y=center[1], height_mm=height,
                             stem_points=int(stem.sum()), lateral_points=int(lateral.sum()),
                             radius_mm=float(np.median(distances[stem])),
                             lateral_index=float(lateral.sum() / stem.sum())))
    return sections, "traced_to_upper_search_limit"


def center_on_silhouettes(axis, radii, views, camera, rotation, translation, scale, sign):
    """Fit a bounded lateral correction using metric silhouette clearance."""
    offsets = np.stack(np.meshgrid(np.arange(-1.6, 1.61, .4),
                                   np.arange(-1.6, 1.61, .4)), axis=-1).reshape(-1, 2)
    offsets = offsets[np.linalg.norm(offsets, axis=1) <= 1.61]
    proposals = np.repeat(axis[:, None, :], len(offsets), axis=1)
    proposals[..., :2] += offsets
    proposals[..., 2] *= sign
    sfm = (proposals - translation) @ rotation / scale
    shape = sfm.shape[:2]
    support = np.zeros(shape)
    original_clearance = []
    origin = np.argmin(np.sum(offsets ** 2, axis=1))
    focal = camera["params"][0]
    for _, pose, distance in views:
        uv, depth = project(sfm, pose, camera)
        pixels = uv.astype(np.float32)
        clearance = cv2.remap(distance, pixels[..., 0], pixels[..., 1],
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        clearance *= np.maximum(0, depth) * scale / focal
        original_clearance.append(clearance[:, origin])
        support += np.minimum(clearance, 1.9) - 2 * np.maximum(.25 - clearance, 0)
    support /= len(views)
    support -= .40 * np.sum(offsets ** 2, axis=1)
    median_clearance = np.median(original_clearance, axis=0)
    exposed = median_clearance < np.minimum(1.8 * np.asarray(radii), 3.2)
    corrections = offsets[np.argmax(support, axis=1)]
    corrections[~exposed] = 0.
    # Smooth within exposed runs, retaining canopy centers and axial breaks.
    boundaries = np.flatnonzero((np.diff(axis[:, 2]) > 1.26) | (exposed[:-1] != exposed[1:])) + 1
    for run in np.split(np.arange(len(axis)), boundaries):
        corrections[run] = gaussian_filter1d(corrections[run], 1., axis=0)
    centered = axis.copy()
    centered[:, :2] += corrections
    return centered


def trace(points):
    roots = points[(points[:,2] > 2)&(points[:,2] < 7)]
    if len(roots) < 15:
        return [], "missing_base_geometry"
    xy = roots[:,:2]
    root = xy[np.argmax(cKDTree(xy).query_ball_point(xy, 2.5, return_length=True))]
    sections = []
    missing = 0
    for height in np.arange(3.5, np.percentile(points[:,2], 98), 1.25):
        near_z = points[np.abs(points[:,2]-height) < 1.25,:2]
        around = near_z[np.linalg.norm(near_z-root, axis=1) < 5.]
        if len(around) < 7:
            missing += 1
            if missing >= 2:
                return sections,"broken_or_occluded_axis"
            continue
        missing = 0
        proposals = around[np.linalg.norm(around-root, axis=1)<3.2]
        if len(proposals):
            support = cKDTree(around).query_ball_point(proposals,2.8,return_length=True)
            start = proposals[np.argmax(support - 2*np.linalg.norm(proposals-root,axis=1))]
        else:
            start = root
        local = around[np.linalg.norm(around-start,axis=1)<3.6]
        if len(local) < 6:
            local = around
        xy = np.median(local,axis=0)
        radii = np.linalg.norm(around-xy,axis=1)
        distance = np.linalg.norm(near_z-xy,axis=1)
        local_count = (distance<3.8).sum()
        branch_count = ((distance>=3.8)&(distance<11.)).sum()
        sections.append(dict(x=xy[0],y=xy[1],height_mm=height,
                             stem_points=int(local_count), lateral_points=int(branch_count),
                             radius_mm=float(np.median(radii)), lateral_index=float(branch_count/max(local_count,1))))
        root = xy
    return sections, "traced_to_upper_search_limit"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("surface","masks","poses","calibration","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--directional", action="store_true", help="use the BFS continuity-constrained pilot")
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    packed = PlyData.read(str(a.surface))["vertex"].data
    xyz = np.column_stack([packed[k] for k in "xyz"])
    scale = json.loads(a.calibration.read_text())
    direction = scale["board_plant_side_z_sign"]
    xyz[:,2] *= direction
    xyz = xyz[xyz[:,2] > 1.8]
    xyz = xyz[np.unique(np.floor(xyz/.6).astype(int),axis=0,return_index=True)[1]]
    tracker = trace_directional if a.directional else trace
    sections,status = tracker(xyz)
    table(a.output/"sections.csv",sections,["x","y","height_mm","stem_points","lateral_points","radius_mm","lateral_index"])
    scene = json.loads(a.poses.read_text())
    poses = scene["images"]
    s, r, t = scale["scale_mm_per_sfm_unit"],np.array(scale["rotation"]),np.array(scale["translation_mm"])
    proposals = []
    reprojected = []
    if len(sections)>6:
        smooth = median_filter([v["lateral_index"] for v in sections],size=3)
        peaks,props = find_peaks(smooth,distance=4,prominence=.17,height=.28)
        for ix, i in enumerate(peaks,1):
            if i < 3 or i >= len(sections)-3 or sections[i]["lateral_points"] < 12:
                continue
            row = sections[i]
            point_mm = np.array([row["x"],row["y"],row["height_mm"]*direction])
            point_sfm = (point_mm-t) @ r / s
            model_hits, holdout_hits = 0, 0
            marker = f"N{ix:02d}"
            for view in poses:
                uv,z = project(point_sfm,np.array(view["world_to_camera"]),scene["camera"])
                u,v = np.round(uv).astype(int)
                mask = cv2.imread(str(a.masks / "plant_masks" / f"{view['image']}.png"),cv2.IMREAD_GRAYSCALE)
                h,w = mask.shape
                okay = False
                if z>0 and 3<=u<w-3 and 3<=v<h-3:
                    okay = bool(mask[v-3:v+4,u-3:u+4].any())
                model_hits += okay and view["split"]=="modeling"
                holdout_hits += okay and view["split"]=="holdout"
                reprojected.append(dict(node=marker,image=view["image"],split=view["split"],u_px=uv[0],v_px=uv[1],
                                        positive_depth=bool(z>0),foreground_neighborhood=okay))
            proposals.append(dict(node=marker,x_mm=point_mm[0],y_mm=point_mm[1],z_mm=point_mm[2],
                                  height_mm=row["height_mm"], lateral_index=row["lateral_index"], modeling_mask_hits=model_hits,
                                  holdout_mask_hits=holdout_hits,
                                  decision="unresolved_organ_attachment_and_adjacency"))
    table(a.output/"nodes.csv",proposals,["node","x_mm","y_mm","z_mm","height_mm","lateral_index","modeling_mask_hits","holdout_mask_hits","decision"])
    table(a.output/"reprojection.csv",reprojected,["node","image","split","u_px","v_px","positive_depth","foreground_neighborhood"])
    table(a.output/"edges.csv",[],["lower_node","upper_node","length_mm","status"])
    (a.output/"status.json").write_text(json.dumps({
        "source":str(a.surface),"axis_status":status,"sections":len(sections),"node_proposals":len(proposals),
        "tracker":tracker.__name__,
        "largest_slice_gap_mm":max((b["height_mm"] - a["height_mm"] for a,b in zip(sections,sections[1:])),default=None),
        "verified_edges":0,"edge_status":"requires multiview validation of actual organ attachment and adjacency",
    },indent=2)+"\n")
    print(a.output,len(sections),len(proposals),status,flush=True)


if __name__ == "__main__":
    main()
