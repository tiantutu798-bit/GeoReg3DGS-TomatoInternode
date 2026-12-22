"""Recover color-supported silhouette outside the original SAM prompt."""
import argparse
import csv
from importlib import import_module
import json
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData

from phase2_geometry import project

common = import_module("08_bfs_mask_refinement")


def vegetative(image):
    b, g, r = image.astype(np.int16).transpose(2, 0, 1)
    return (g >= 1.07 * r + 2) & (g >= 1.12 * b + 3) & (g > 28)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sam", "baseline", "poses", "calibration", "dense", "output"):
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
    xyz = xyz[keep]
    xyz = xyz[np.unique(np.floor(metric[keep]/.45).astype(np.int32), axis=0, return_index=True)[1]]
    ledger = {r["image"]: r for r in common.read_csv(a.sam/"quality.csv")}
    a.output.mkdir(parents=True)
    (a.output/"plant_masks").mkdir()
    (a.output/"images").symlink_to((a.sam/"images").resolve(), target_is_directory=True)
    if (a.sam/"sfm_masks").exists():
        (a.output/"sfm_masks").symlink_to((a.sam/"sfm_masks").resolve(), target_is_directory=True)

    def pixels(name):
        rgb = cv2.imread(str(a.sam/"images"/name))
        initial = cv2.imread(str(a.sam/"plant_masks"/f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        old = cv2.imread(str(a.baseline/"plant_masks"/f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        if rgb is None or initial is None or old is None:
            raise FileNotFoundError(name)
        return rgb, initial, old

    hits = np.zeros(len(xyz), np.int16)
    seen = np.zeros_like(hits)
    projected = {}
    model = {}
    for frame in scene["images"]:
        name = frame["image"]
        u, v, valid = common.projection(xyz, np.array(frame["world_to_camera"]), scene["camera"])
        projected[name] = (u, v, valid)
        if frame["split"] == "modeling":
            image, sam, old = pixels(name)
            evidence = common.dilation((vegetative(image) | (old > 0) | (sam > 0)).astype(np.uint8), 3)
            vote = np.zeros(len(xyz), dtype=bool)
            vote[valid] = evidence[v[valid], u[valid]] > 0
            hits += vote
            seen += valid
            model[name] = vote

    rows = []
    # Holdout silhouettes use the modeling-only geometric evidence above.
    for frame in scene["images"]:
        name, split = frame["image"], frame["split"]
        image, sam, old = pixels(name)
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
        additions = near & (green | (sam > 0)) & (old == 0)
        # Avoid changing established masks unless a coherent omitted patch exists.
        count_cc, labels, stats, _ = cv2.connectedComponentsWithStats(additions.astype(np.uint8), 8)
        accept = np.zeros(count_cc, bool)
        for component in range(1, count_cc):
            accept[component] = stats[component, cv2.CC_STAT_AREA] >= 180
        mask = (old > 0) | accept[labels]
        vv, uu = np.nonzero(mask)
        bounds = [int(uu.min()), int(vv.min()), int(uu.max()), int(vv.max())] if len(vv) else None
        cv2.imwrite(str(a.output/"plant_masks"/f"{name}.png"), mask.astype(np.uint8)*255)
        rows.append({**ledger[name], "split": split, "v7_bbox_xyxy": json.dumps(bounds),
                     "supported_green_outside_prompt_px": int((near & green & ~roi).sum()),
                     "added_outside_prompt_px": int((mask & (old == 0) & ~roi).sum()),
                     "added_foreground_px": int((mask & (old == 0)).sum())})
    with (a.output/"quality.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
