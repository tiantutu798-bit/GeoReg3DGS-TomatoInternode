"""Export B1 in millimetres and prepare same-view OpenMVS supervision for B2."""
import argparse
import json
from pathlib import Path
import struct

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from phase2_geometry import project


def dmap(path):
    # OpenMVS 2.4.0 DepthMap.cpp, ImportDepthDataRaw.
    with path.open("rb") as f:
        signature, flags, _, iw, ih, w, h, _, _ = struct.unpack("<2sBB4I2f", f.read(28))
        if signature != b"DR" or flags & 5 != 5 or not (0 < w <= iw and 0 < h <= ih):
            raise ValueError(f"Invalid depth or confidence map: {path}")
        count, = struct.unpack("<H", f.read(2))
        name = Path(f.read(count).decode()).name
        cameras, = struct.unpack("<I", f.read(4))
        f.seek(4 * cameras, 1)
        k, r, c = np.split(np.fromfile(f, "<f8", count=21), [9, 18])
        depth = np.fromfile(f, "<f4", count=w*h).reshape(h, w)
        if flags & 2:
            f.seek(12 * w * h, 1)
        conf = np.fromfile(f, "<f4", count=w*h).reshape(h, w)
    return name, k.reshape(3, 3), r.reshape(3, 3), c, depth, conf


def metric_ply(source, output, convert):
    doc = PlyData.read(str(source))
    vertices = doc["vertex"].data
    xyz = np.stack([vertices[axis] for axis in "xyz"], axis=1)
    mm, rotation = convert(xyz)
    for axis, coords in zip("xyz", mm.T):
        vertices[axis] = coords
    if set(("nx", "ny", "nz")) <= set(vertices.dtype.names):
        normals = np.stack([vertices["n"+axis] for axis in "xyz"], axis=1) @ rotation.T
        for axis, coords in zip("xyz", normals.T):
            vertices["n"+axis] = coords
    doc.comments.append("vertex units: millimetres; coordinate frame: coded calibration board")
    doc.write(str(output))
    return mm, vertices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("masks", "sfm", "calibration", "mvs", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    cal = json.loads(a.calibration.read_text())
    if cal["status"] != "independent_nominal_check_pass":
        raise ValueError("This metric pilot requires an independent scale check")
    a.output.mkdir(parents=True, exist_ok=False)
    scene = json.loads((a.sfm / "poses.json").read_text())
    s = cal["scale_mm_per_sfm_unit"]
    r = np.array(cal["rotation"])
    t = np.array(cal["translation_mm"])
    plant_side = cal["board_plant_side_z_sign"]
    convert = lambda xyz: (s * (xyz @ r.T) + t, r)
    xyz, vertices = metric_ply(a.mvs / "dense.ply", a.output / "dense_mm.ply", convert)
    metric_ply(a.mvs / "mesh.ply", a.output / "mesh_mm.ply", convert)
    source_camera = scene["camera"]
    world = {v["image"]: np.array(v["world_to_camera"]) for v in scene["images"] if v["split"] == "modeling"}
    selected = np.flatnonzero((plant_side * xyz[:, 2] > 2) & (plant_side * xyz[:, 2] <= 550)
                              & (np.linalg.norm(xyz[:, :2]-[32,64], axis=1) <= 220))
    probe = (xyz[selected] - t) @ r / s
    hits, totals = np.zeros(len(probe), int), np.zeros(len(probe), int)
    mask_set = {}
    for image, pose in world.items():
        mask = cv2.imread(str(a.masks / "plant_masks" / f"{image}.png"), cv2.IMREAD_GRAYSCALE)
        mask = cv2.dilate(mask, np.ones((7,7), np.uint8))
        mask_set[image] = mask
        uv, depth = project(probe, pose, source_camera)
        u, v = np.rint(np.where(np.isfinite(uv), uv, -1)).astype(int).T
        okay = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0]) & (depth > 0)
        totals += okay
        hits[okay] += mask[v[okay], u[okay]] > 0
    good = (hits >= 4) & (hits >= 0.20*totals)
    if good.sum() < 50:
        raise ValueError(f"Only {int(good.sum())} plausible plant surface points")
    kept = selected[good]
    PlyData([PlyElement.describe(vertices[kept], "vertex")], comments=["vertex units: millimetres; SAM overlap and above-board filter"]).write(str(a.output / "plant_surface_mm.ply"))
    voxels = np.floor(xyz[kept]/0.85).astype(int)
    _, unique = np.unique(voxels, axis=0, return_index=True)
    chosen = kept[unique]
    points = xyz[chosen]
    colors = np.stack([vertices[c][chosen] for c in ("red", "green", "blue")], axis=1) / 255
    center = np.median(points, axis=0)
    normals = np.stack([vertices["n"+c][chosen] for c in "xyz"], axis=1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    helper = np.broadcast_to([1.,0.,0.], normals.shape).copy()
    helper[np.abs(normals[:,0]) > 0.9] = [0.,1.,0.]
    a1 = np.cross(helper,normals)
    a1 /= np.maximum(np.linalg.norm(a1, axis=1, keepdims=True), 1e-9)
    a2 = np.cross(normals,a1)
    mats = np.stack([a1,a2,normals], axis=-1)
    mats[np.linalg.det(mats) < .5] = np.eye(3)
    quat = Rotation.from_matrix(mats).as_quat()[:,[3,0,1,2]]
    np.savez(a.output / "initialization.npz", means=points-center, center_mm=center, colors=colors, quats=quat)
    cloud_tree = cKDTree(xyz[kept])
    inputs = a.output / "training_views"
    preview = a.output / "depth_mask_review"
    inputs.mkdir()
    preview.mkdir()
    counts = []
    depth_maps = {}
    for path in sorted(a.mvs.glob("depth*.dmap")):
        image, *values = dmap(path)
        if image not in world or image in depth_maps:
            raise ValueError(f"Unexpected modeling depth map: {image}")
        depth_maps[image] = values
    if len(depth_maps) < 8 or len(depth_maps) * 2 < len(world):
        raise ValueError(f"Modeling depth coverage below threshold: {len(depth_maps)}/{len(world)}")
    k0, _, _, template_z, _ = next(iter(depth_maps.values()))
    for image in world:
        if image in depth_maps:
            k, rm, cm, z, confidence = depth_maps[image]
        else:
            pose = world[image]
            rm = pose[:, :3]
            cm = -rm.T @ pose[:, 3]
            k, z = k0, np.zeros_like(template_z)
            confidence = z
        cam = world[image]
        np.testing.assert_allclose(rm, cam[:,:3], atol=1e-5)
        np.testing.assert_allclose(-rm @ cm, cam[:,3], atol=1e-5)
        h, w = z.shape
        yy, xx = np.indices(z.shape, dtype=np.float32)
        u = (xx - k[0,2])/k[0,0]
        v = (yy - k[1,2])/k[1,1]
        f, sx, sy, rd = source_camera["params"]
        radial = 1 + rd * (u*u+v*v)
        mx, my = (f*u*radial+sx).astype(np.float32), (f*v*radial+sy).astype(np.float32)
        raw = cv2.imread(str(a.masks / "images" / image))
        rgb = cv2.cvtColor(cv2.remap(raw, mx, my, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        raw_mask = cv2.imread(str(a.masks / "plant_masks" / f"{image}.png"), cv2.IMREAD_GRAYSCALE)
        mask = cv2.remap(raw_mask, mx, my, cv2.INTER_NEAREST) > 0
        assert mask.shape == z.shape
        valid = (z > 0) & (confidence >= .25) & mask
        depth_xyz = (np.stack([u[valid],v[valid],np.ones(valid.sum())], axis=1) * z[valid,None]) @ rm + cm
        dist, _ = cloud_tree.query(convert(depth_xyz)[0])
        valid[valid] = dist <= 1.75
        metric_rotation = rm @ r.T
        view = np.eye(4)
        view[:3,:3] = metric_rotation
        view[:3,3] = metric_rotation @ (center-t) - s * (rm @ cm)
        np.savez_compressed(inputs / f"{image}.npz", rgb=rgb, mask=mask,
                            z_mm=np.where(valid, z*s, 0).astype(np.float32),
                            view=view, intrinsics=k)
        diagnostic = rgb.copy()
        diagnostic[valid] = (0.4*rgb[valid] + 0.6*np.array([20,230,65])).astype(np.uint8)
        cv2.imwrite(str(preview / image), cv2.cvtColor(diagnostic, cv2.COLOR_RGB2BGR))
        counts.append({"image":image,"mask_pixels":int(mask.sum()),"mvs_supported_pixels":int(valid.sum()), "has_dmap": image in depth_maps})
    # Original distorted masks and raw poses for later common RGB checks are retained in stages 08/09.
    info = {"unit":"mm","surface_filter":"above board and >=4 modeling mask votes and >=20% view overlap",
            "modeling_poses": len(world), "depth_maps": len(depth_maps), "surface_height_mm": [float(np.min(plant_side*xyz[kept,2])), float(np.max(plant_side*xyz[kept,2]))],
            "dense_vertices":len(xyz),"plant_surface_vertices":len(kept),"initial_gaussians":len(points),
            "mvs_confidence_min":.25,"fused_point_support_distance_mm":1.75,"views":counts}
    (a.output / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(a.masks.name, len(xyz), len(kept), len(points), len(counts), sum(r["mvs_supported_pixels"] for r in counts), flush=True)


if __name__ == "__main__":
    main()
