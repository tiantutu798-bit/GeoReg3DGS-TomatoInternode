"""Recover only geometric green canopy and RGB-supported narrow basal stems."""
import argparse
import csv
from importlib import import_module
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData

from scipy.spatial import cKDTree

from phase2_geometry import project
from run_bfs_phase2_v7_3 import EXP

common = import_module("08_bfs_mask_refinement")


def vegetative(image):
    b, g, r = image.astype(np.int16).transpose(2, 0, 1)
    return (g >= 1.07 * r + 2) & (g >= 1.12 * b + 3) & (g > 28)


def basal_corridor(metric, axis_path):
    """Continue the exposed lower tube through compact dense-cloud slices."""
    rows = [r for r in common.read_csv(axis_path) if r["blocked"] == "False"]
    if not rows:
        return np.zeros(len(metric), bool), []
    start = float(rows[0]["height_mm"])
    if start < 20 or float(rows[-1]["height_mm"]) < 150:
        return np.zeros(len(metric), bool), []
    center = np.array([float(rows[0][key]) for key in ("x", "y")])
    selected = np.zeros(len(metric), bool)
    path = []
    misses = 0
    for h in np.arange(start + 1.5, 2., -2.):
        ids = np.flatnonzero((np.abs(metric[:, 2] - h) <= 1.55)
                             & (np.linalg.norm(metric[:, :2] - center, axis=1) <= 4.6))
        if len(ids) >= 6:
            xy = metric[ids, :2]
            tree = cKDTree(xy)
            count = tree.query_ball_point(xy, 1.8, return_length=True)
            seed = int(np.argmax(count - .8 * np.linalg.norm(xy - center, axis=1)))
            core = tree.query_ball_point(xy[seed], 2.25)
            candidate = np.median(xy[core], axis=0)
            radial = np.linalg.norm(xy - candidate, axis=1)
            good = (radial <= 2.9)
            if count[seed] >= 5 and np.linalg.norm(candidate - center) <= 2.5:
                selected[ids[good]] = True
                path.append([float(candidate[0]), float(candidate[1]), float(h)])
                center = candidate
                misses = 0
                continue
        misses += 1
        if misses == 4:
            break
    return selected, path


def visible_basal_color(image, support, ppm, policy):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light, a, b = lab.astype(np.int16).transpose(2, 0, 1)
    possible = common.dilation(support, max(1, min(3, round(.70 * ppm)))) > 0
    local = common.dilation(lab[:, :, 0], max(4, min(18, round(4. * ppm)))).astype(np.int16)
    board = (local >= 135) & (np.abs(a - 128) <= 8) & (np.abs(b - 128) <= 9) & (light >= local - 8)
    reference = lab[board]
    neutral_a, neutral_b = np.median(reference[:, 1:], axis=0) if len(reference) >= 100 else (128, 128)
    drop = local - light
    chroma = (b >= neutral_b + policy["board_lab_b_margin"]) | (a <= neutral_a - 5)
    # Shadowed brown-green stems retain a mild chroma bias. Neutral black
    # walls fail the color test, and the dense support bounds the width.
    shaded = ((b >= neutral_b + 2) | (a <= neutral_a - 2)) & (drop >= policy["local_lightness_drop"])
    return possible & (light >= 18) & ((chroma & (drop >= 8)) | shaded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sam", "baseline", "poses", "calibration", "dense", "axis", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    cv2.setNumThreads(2)
    scene = json.loads(a.poses.read_text())
    cal = json.loads(a.calibration.read_text())
    points = PlyData.read(str(a.dense))["vertex"].data
    xyz = np.column_stack([points[k] for k in "xyz"])
    metric = cal["scale_mm_per_sfm_unit"] * (xyz @ np.array(cal["rotation"]).T) + cal["translation_mm"]
    height = metric[:, 2] * cal["board_plant_side_z_sign"]
    keep = (height >= 1.2) & (height <= 550) & (np.linalg.norm(metric[:, :2] - [32, 53], axis=1) <= 220)
    ids = np.flatnonzero(keep)
    ids = ids[np.unique(np.floor(metric[ids]/.45).astype(np.int32), axis=0, return_index=True)[1]]
    xyz = xyz[ids]
    metric = metric[ids]
    metric[:, 2] *= cal["board_plant_side_z_sign"]
    basal, path = basal_corridor(metric, a.axis)
    policy = json.loads((EXP / "configs/phase2_bfs_automatic.json").read_text())["mask"]
    anchor = np.median(path, axis=0) if path else np.zeros(3)
    angles = {}
    for frame in scene["images"]:
        pose = np.array(frame["world_to_camera"])
        center = cal["scale_mm_per_sfm_unit"] * ((-pose[:, :3].T @ pose[:, 3]) @ np.array(cal["rotation"]).T) + cal["translation_mm"]
        center[2] *= cal["board_plant_side_z_sign"]
        offset = center - anchor
        angles[frame["image"]] = np.arctan2(offset[2], np.linalg.norm(offset[:2]))
    modeling = [f["image"] for f in scene["images"] if f["split"] == "modeling"]
    steep = sorted(modeling, key=angles.get, reverse=True)[:max(10, int(.30 * len(modeling)))]
    steep_set = set(steep)
    ledger = {r["image"]: r for r in common.read_csv(a.sam/"quality.csv")}
    a.output.mkdir(parents=True)
    (a.output/"plant_masks").mkdir()
    (a.output/"images").symlink_to((a.sam/"images").resolve(), target_is_directory=True)
    if (a.sam/"sfm_masks").exists():
        (a.output/"sfm_masks").symlink_to((a.sam/"sfm_masks").resolve(), target_is_directory=True)

    def pixels(name):
        rgb = cv2.imread(str(a.sam/"images"/name))
        old = cv2.imread(str(a.baseline/"plant_masks"/f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if rgb is None or old is None:
            raise FileNotFoundError(name)
        return rgb, old

    hits = np.zeros(len(xyz), np.int16)
    seen = np.zeros_like(hits)
    projected = {}
    model = {}
    basal_hits = np.zeros(len(xyz), np.int16)
    basal_model = {}
    for frame in scene["images"]:
        name = frame["image"]
        u, v, valid = common.projection(xyz, np.array(frame["world_to_camera"]), scene["camera"])
        projected[name] = (u, v, valid)
        if frame["split"] == "modeling":
            image, old = pixels(name)
            evidence = common.dilation((vegetative(image) | (old > 0)).astype(np.uint8), 3)
            vote = np.zeros(len(xyz), dtype=bool)
            vote[valid] = evidence[v[valid], u[valid]] > 0
            hits += vote
            seen += valid
            model[name] = vote
            if basal.any() and name in steep_set:
                use = basal & valid
                support = np.zeros_like(old)
                support[v[use], u[use]] = 255
                z = xyz[use] @ np.asarray(frame["world_to_camera"])[2, :3] + frame["world_to_camera"][2][3]
                ppm = scene["camera"]["params"][0] / (cal["scale_mm_per_sfm_unit"] * np.median(z)) if len(z) else 1.
                color = visible_basal_color(image, support, ppm, policy)
                hits_here = np.zeros(len(xyz), bool)
                hits_here[use] = (color | (old > 0))[v[use], u[use]]
                basal_model[name] = hits_here
                basal_hits += hits_here

    rows = []
    # Holdout silhouettes use the modeling-only geometric evidence above.
    for frame in scene["images"]:
        name, split = frame["image"], frame["split"]
        image, old = pixels(name)
        u, v, valid = projected[name]
        count = hits - model.get(name, False)
        eligible = valid & (count >= 4) & (count >= .20 * (seen - (valid if name in model else False)))
        support = np.zeros_like(old)
        support[v[eligible], u[eligible]] = 255
        near = common.dilation(support, 9) > 0
        x0, y0, x1, y1 = json.loads(ledger[name]["box_xyxy_resized"])
        roi = np.zeros_like(old, dtype=bool)
        roi[max(0,int(y0)):min(len(roi),int(y1)+1), max(0,int(x0)):min(roi.shape[1],int(x1)+1)] = True
        green = vegetative(image)
        additions = near & green & (old == 0)
        # Avoid changing established masks unless a coherent omitted patch exists.
        count_cc, labels, stats, _ = cv2.connectedComponentsWithStats(additions.astype(np.uint8), 8)
        accept = np.zeros(count_cc, bool)
        for component in range(1, count_cc):
            accept[component] = stats[component, cv2.CC_STAT_AREA] >= 180
        base = np.zeros_like(old, dtype=bool)
        if basal.any() and angles[name] >= angles[steep[-1]]:
            use = valid & basal & ((basal_hits - basal_model.get(name, False)) >= 3)
            if use.any():
                support = np.zeros_like(old)
                support[v[use], u[use]] = 255
                z = xyz[use] @ np.asarray(frame["world_to_camera"])[2, :3] + frame["world_to_camera"][2][3]
                ppm = scene["camera"]["params"][0] / (cal["scale_mm_per_sfm_unit"] * np.median(z))
                base = visible_basal_color(image, support, ppm, policy) & (old == 0)
        canopy = accept[labels]
        assert not np.any(canopy & ~green)
        mask = (old > 0) | canopy | base
        vv, uu = np.nonzero(mask)
        bounds = [int(uu.min()), int(vv.min()), int(uu.max()), int(vv.max())] if len(vv) else None
        cv2.imwrite(str(a.output/"plant_masks"/f"{name}.png"), mask.astype(np.uint8)*255)
        rows.append({**ledger[name], "split": split, "v7_bbox_xyxy": json.dumps(bounds),
                     "supported_green_outside_prompt_px": int((near & green & ~roi).sum()),
                     "added_outside_prompt_px": int((mask & (old == 0) & ~roi).sum()),
                     "canopy_added_px": int(canopy.sum()),
                     "canopy_inside_roi_px": int((canopy & roi).sum()),
                     "canopy_basal_overlap_px": int((canopy & base).sum()),
                     "canopy_basal_roi_overlap_px": int((canopy & base & roi).sum()),
                     "basal_added_px": int(base.sum()), "basal_inside_roi_px": int((base & roi).sum()),
                     "added_foreground_px": int((mask & (old == 0)).sum())})
    (a.output / "basal_corridor.json").write_text(json.dumps(dict(
        corridor_points=int(basal.sum()), centerline_mm=path, high_angle_modeling_views=steep if path else []), indent=2))
    with (a.output/"quality.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
