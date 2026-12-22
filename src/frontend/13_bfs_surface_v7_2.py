"""Update B1 votes and backproject cached B2 depth using the revised masks."""
import argparse
import json
from importlib import import_module
from pathlib import Path
import sys

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from phase2_geometry import project

fusion = import_module("13_bfs_surface_v7")


def read_mask(root, image):
    mask = cv2.imread(str(root / "plant_masks" / f"{image}.png"), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(image)
    return mask


def refresh_b1(source, masks, frames, scene, cal, metric):
    doc = PlyData.read(str(source / "dense_mm.ply"))
    vertices = doc["vertex"].data
    xyz = np.column_stack([vertices[c] for c in "xyz"])
    sign = cal["board_plant_side_z_sign"]
    height = xyz[:, 2] * sign
    use = (height > 2) & (height <= 550) & (np.linalg.norm(xyz[:, :2] - [32, 64], axis=1) <= 220)
    ids = np.flatnonzero(use)
    sfm = (xyz[ids] - cal["translation_mm"]) @ np.asarray(cal["rotation"]) / cal["scale_mm_per_sfm_unit"]
    corridor = json.loads((masks / "basal_corridor.json").read_text())
    guide = np.asarray(corridor["centerline_mm"])
    basal = np.zeros(len(ids), dtype=bool)
    if len(guide):
        probe = xyz[ids].copy()
        probe[:, 2] *= sign
        distance, _ = cKDTree(guide).query(probe)
        basal = distance <= 4.
    totals = np.zeros(len(ids), np.int16)
    hits = np.zeros_like(totals)
    steep_hits = np.zeros_like(totals)
    steep = set(corridor["high_angle_modeling_views"])
    for image, pose in frames.items():
        distance = cv2.dilate(read_mask(masks, image), np.ones((7, 7), np.uint8))
        uv, z = project(sfm, pose, scene["camera"])
        u, v = np.rint(np.where(np.isfinite(uv), uv, -1)).astype(int).T
        visible = (z > 0) & (u >= 0) & (u < distance.shape[1]) & (v >= 0) & (v < distance.shape[0])
        good = np.flatnonzero(visible)
        foreground = distance[v[good], u[good]] > 0
        hits[good] += foreground
        totals += visible
        if image in steep:
            steep_hits[good] += foreground
    standard = (hits >= 4) & (hits >= .20 * totals)
    high_angle = basal & (steep_hits >= max(4, .40 * len(steep)))
    keep = ids[standard | high_angle]
    if len(keep) < 50:
        raise ValueError("Insufficient model-view foreground support")
    PlyData([PlyElement.describe(vertices[keep], "vertex")],
            comments=["millimetres; corrected BFS mask votes"]).write(metric / "plant_surface_mm.ply")
    return dict(dense_vertices=len(vertices), surface_vertices=len(keep),
                added_by_basal_vote=int((high_angle & ~standard).sum()),
                basal_corridor_vertices=int(np.count_nonzero((standard | high_angle) & basal)))


def prepare_views(source, renders, masks, scene, metric):
    # Keep the exact v7 render frame and camera matrices. The corrected
    # distorted silhouette is sampled onto each existing render pixel grid.
    init = source / "initialization.npz"
    (metric / init.name).symlink_to(init)
    dest = metric / "training_views"
    dest.mkdir()
    counts = []
    for path in sorted(renders.glob("*.npz")):
        image = path.stem
        with np.load(source / "training_views" / path.name) as prior:
            k = prior["intrinsics"]
            yy, xx = np.indices(prior["mask"].shape, dtype=np.float32)
            x, y = (xx - k[0, 2]) / k[0, 0], (yy - k[1, 2]) / k[1, 1]
            f, u, v, rd = scene["camera"]["params"]
            radial = 1 + rd * (x*x + y*y)
            mask = cv2.remap(read_mask(masks, image), (f*x*radial + u).astype(np.float32),
                             (f*y*radial + v).astype(np.float32), cv2.INTER_NEAREST) > 0
            counts.append(dict(image=image, mask_added_px=int((mask & ~prior["mask"]).sum()),
                               mask_removed_px=int((prior["mask"] & ~mask).sum())))
            np.savez_compressed(dest / path.name, view=prior["view"], intrinsics=k, rgb=prior["rgb"],
                                mask=mask, z_mm=prior["z_mm"])
    return counts


def preserve_exposed(fresh, previous, ceiling, sign):
    """Replace the basal part and retain the frozen surface above the pot."""
    target = PlyData.read(str(fresh))
    current = target["vertex"].data
    frozen = PlyData.read(str(previous))["vertex"].data
    combined = np.concatenate((current[current["z"] * sign <= ceiling],
                               frozen[frozen["z"] * sign > ceiling]))
    PlyData([PlyElement.describe(combined, "vertex")],
            comments=["millimetres; corrected basal fusion and read-only v7 exposed geometry"]).write(fresh)
    return dict(updated_basal=int(np.sum(current["z"] * sign <= ceiling)),
                reused_exposed=int(np.sum(frozen["z"] * sign > ceiling)), final_vertices=len(combined))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "run", "masks", "poses", "cal", "metric", "b2"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    cv2.setNumThreads(2)
    scene = json.loads(a.poses.read_text())
    cal = json.loads(a.cal.read_text())
    frames = {r["image"]: np.asarray(r["world_to_camera"]) for r in scene["images"] if r["split"] == "modeling"}
    a.metric.mkdir(parents=True)
    stats = refresh_b1(a.source, a.masks, frames, scene, cal, a.metric)
    renders = a.run / "modeling_renders"
    views = prepare_views(a.source, renders, a.masks, scene, a.metric)
    assert {r["image"] for r in views} == set(frames)
    (a.metric / "summary.json").write_text(json.dumps(dict(stats, render_view_mask_changes=views), indent=2)+"\n")
    a.b2.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = [__file__, str(a.metric), str(a.run), "--output-dir", str(a.b2),
                "--voxel-mm", ".45", "--min-alpha", ".50"]
    fusion.main()
    guide = json.loads((a.masks / "basal_corridor.json").read_text())["centerline_mm"]
    ceiling = max(p[2] for p in guide) + 3.
    sign = cal["board_plant_side_z_sign"]
    log = dict(seam_height_mm=ceiling,
               b1=preserve_exposed(a.metric / "plant_surface_mm.ply", a.source / "plant_surface_mm.ply", ceiling, sign),
               b2=preserve_exposed(a.b2 / "gaussian_surface_mm.ply",
                                   a.run.parent / "b2/gaussian_surface_mm.ply", ceiling, sign))
    (a.b2 / "basal_update.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    main()
