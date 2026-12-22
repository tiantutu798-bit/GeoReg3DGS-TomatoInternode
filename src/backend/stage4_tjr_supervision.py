"""生成 BFS 的当日监督清单和固定像素观测。"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from stage4_tjr_preflight import DAYS, PHASE2, ROOT, STAGE3, digest, load, project_path
from stage4_tjr_protocol import CONTRACT, LOG, protocol, stage_path, write_json
from stage4_tjr_isolation import audit

BATCH13 = Path("results/13/20261203_bfs_phase2_full11_v7")
METRIC = Path("results/12/20261203_bfs_phase2_full11_v7")
OLD_METRIC = Path("results/12/20261202_bfs_automatic_metric")
INPUTS = LOG / "training_inputs.json"


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare():
    second, third = load(PHASE2), load(STAGE3)
    hand = third["downstream_handoff"]["B2"]
    paths = {key: project_path(hand[stage][name]["path"]) for key, stage, name in (
        ("candidate_id_map", "16", "candidates_frozen.json"), ("tracks", "19", "tracks_nodes.csv"),
        ("matches", "19", "ITA-Full_node_matches.csv"))}
    files = [CONTRACT, LOG / "preregistration.json", *paths.values()]
    scans = {}
    for day in DAYS:
        item = second["scan_inputs"][day]
        tag = f"BFS_2025-{day}"
        node_dir = Path(item["B2_candidates"])
        run = BATCH13 / tag / "fit2600"
        checkpoint = project_path(run / "checkpoint.pt")
        root = project_path((OLD_METRIC if checkpoint.is_symlink() else METRIC) / tag)
        views = [project_path(path) for path in sorted((root / "training_views").glob("*.npz"))]
        masks = [project_path(Path(item["mask_images"]) / f"{p.stem}.png") for p in views]
        renders = [project_path(run / "modeling_renders" / p.name) for p in views]
        kit = {key: project_path(path) for key, path in dict(
            nodes=node_dir / "nodes.csv", sections=node_dir / "sections.csv", poses=item["poses"],
            calibration=item["calibration"], ridges=item["ridge_cache"], checkpoint=checkpoint,
            initialization=root / "initialization.npz").items()}
        files.extend([*kit.values(), *views, *masks, *renders])
        scans[day] = dict(**{k:str(v) for k,v in kit.items()}, views=list(map(str,views)),
                          masks=list(map(str,masks)), renders=list(map(str,renders)))
    for p in files:
        if not p.is_file():
            raise FileNotFoundError(p)
    write_json(INPUTS, dict(files=sorted(set(map(str,files))), identity={k:str(v) for k,v in paths.items()},
                           source_hashes={k:digest(v) for k,v in paths.items()}, scans=scans))


def xyz(row):
    return np.array([float(row[f"{axis}_mm"]) for axis in "xyz"])


def unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-9)


def data_for_scan(scan, stable, by_id, edges, spec):
    points = rows(scan["nodes"])
    sections = rows(scan["sections"])
    scene = json.loads(Path(scan["poses"]).read_text())
    cal = json.loads(Path(scan["calibration"]).read_text())
    sign = int(cal["board_plant_side_z_sign"])
    fx, cx, cy, radial = scene["camera"]["params"]
    with np.load(scan["initialization"]) as data:
        center = data["center_mm"]
    supports = {}
    frames = list(zip(scan["views"], scan["masks"], scan["renders"]))
    with np.load(scan["ridges"]) as ridge_archive:
        for view_file, mask_file, render_file in frames:
            name = Path(view_file).stem
            if name not in ridge_archive:
                continue
            image_ridges = ridge_archive[name]
            origin = ridge_archive[name + "__origin"]
            ridge_y, ridge_x = np.nonzero(image_ridges)
            ridges = np.column_stack((ridge_x, ridge_y)) + origin
            mask = cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(mask_file)
            with np.load(view_file) as data, np.load(render_file) as render:
                m, k, z = data["view"], data["intrinsics"], data["z_mm"]
                alpha, depth = render["alpha"], render["z_mm"]
            camera_center = -m[:3,:3].T @ m[:3,3]
            if not len(ridges):
                continue
            for node in points:
                location = xyz(node) - center
                axis = np.radians(float(node["track_azimuth_deg"] or node["ray_azimuth_deg"] or 0))
                slope = float(node["track_slope"] or 0) * sign
                direction = unit(np.array([np.cos(axis), np.sin(axis), slope]))
                radius = float(node["local_stem_radius_mm"] or 1.)
                offset = unit(np.array([np.cos(axis), np.sin(axis), 0.])) * radius
                root = location + offset
                camera = (np.stack((root, root + 3 * direction)) @ m[:3, :3].T + m[:3,3])
                if np.min(camera[:,2]) <= 1:
                    continue
                uv = camera[:,:2] / camera[:,2,None]
                pixel = (uv * (1 + radial * (uv**2).sum(axis=1,keepdims=True))) * fx + [cx,cy]
                u, v = np.rint(pixel[0]).astype(int)
                if not (0 <= u < mask.shape[1] and 0 <= v < mask.shape[0]) or not mask[v,u]:
                    continue
                proj = uv[0] * [k[0,0],k[1,1]] + [k[0,2], k[1,2]]
                u,v = np.rint(proj).astype(int)
                if not (1 <= u < z.shape[1]-1 and 1 <= v < z.shape[0]-1
                        and alpha[v,u] >= .20 and abs(depth[v,u]-camera[0,2]) <= max(3., 2*radius)):
                    continue
                # 在当日图像中沿叶柄外向投影查找两段均有支持的 ridge。
                px_per_mm = fx / camera[0,2]
                d2 = ((ridges[None,:,:] - pixel[:,None,:])**2).sum(axis=2)
                hits = d2.argmin(axis=1)
                if (not (d2[0,hits[0]] <= max(2., 1.0*px_per_mm)**2
                         and d2[1,hits[1]] <= max(2., .7*px_per_mm)**2)
                    or np.linalg.norm(pixel[1]-pixel[0]) < max(2.,px_per_mm)):
                    continue
                raw = ridges[hits[0]]
                if not (0<=raw[0]<mask.shape[1] and 0<=raw[1]<mask.shape[0] and mask[raw[1],raw[0]]):
                    continue
                warped = (raw - [cx,cy])/fx
                inverse = warped.copy()
                for _ in range(7):
                    inverse = warped / (1 + radial*(inverse**2).sum())
                observed = inverse * [k[0,0],k[1,1]] + [k[0,2], k[1,2]]
                ox,oy = np.rint(observed).astype(int)
                if not (1<=ox<z.shape[1]-1 and 1<=oy<z.shape[0]-1 and alpha[oy,ox]>=.20
                        and abs(depth[oy,ox] - camera[0,2]) <= max(3., 2*radius)):
                    continue
                target_depth = float(z[oy,ox])
                if not 1 < target_depth or abs(target_depth-camera[0,2]) > max(3.,2*radius):
                    target_depth = None
                ray = camera_center[:2] - location[:2]
                sector = int((np.degrees(np.arctan2(*ray[::-1]))%360)//36)
                supports.setdefault(node["node"], []).append(dict(image=name, pixel=observed.tolist(),
                                    raw_ridge=raw.tolist(), mvs_depth_mm=target_depth, sector=sector))
    stack = np.stack([xyz(n) for n in points])
    output = []
    for index, node in enumerate(points):
        name = node["node"]
        location = stack[index]
        np.testing.assert_allclose(location, by_id[name]["xyz"], atol=1e-7, rtol=0)
        distance = np.linalg.norm(stack-location, axis=1)
        neighbors = [dict(node=points[i]["node"], distance_mm=float(distance[i]), xyz_mm=stack[i].tolist())
                     for i in np.argsort(distance) if i != index and distance[i] <= spec["roi_radius_mm"]]
        nearest = neighbors[0]["distance_mm"] if neighbors else None
        views = supports.get(name, [])
        sectors = len({v["sector"] for v in views})
        identity = stable.get(name, "")
        margins = edges.get(name, [])
        quality = min(1., max(float(node["score"]), 0.))
        confidence = min(quality, max(margins, default=0.0), 1.)
        axis_data = [[float(s["x"]),float(s["y"]),sign*float(s["height_mm"])] for s in sections
                     if s["blocked"]=="False" and abs(float(s["height_mm"])-float(node["height_mm"])) <= 5.]
        reasons = []
        if not identity or not margins or max(margins) < spec["identity"]["link_margin_min"]:
            reasons.append("ITA_LINK_MISSING_OR_LOW_MARGIN")
        if confidence < spec["identity"]["confidence_min"]:
            reasons.append("LOW_ID_CONFIDENCE")
        if sectors < spec["independent_visible_views_min"]:
            reasons.append("INSUFFICIENT_RIDGE_DEPTH_VIEWS")
        if not neighbors or nearest < spec["min_candidate_spacing_mm"]:
            reasons.append("NO_DISTINGUISHABLE_COMPETITOR")
        if len(axis_data)<2:
            reasons.append("NO_LOCAL_STEM_AXIS")
        output.append(dict(node=name, persistent_id=identity, xyz_mm=location.tolist(), center_mm=center.tolist(),
                           competition=neighbors, nearest_mm=nearest, visibility_sectors=sectors,
                           visible_views=len(views), observations=views, detector_mask_views=int(node["modeling_mask_hits"] or 0),
                           detector_ridge_views=int(node["track_2d_support_views"] or 0),
                           axis_xyz_mm=axis_data, petiole_azimuth_deg=float(node["track_azimuth_deg"] or node["ray_azimuth_deg"] or 0),
                           petiole_slope=float(node["track_slope"] or 0)*sign,
                           stem_radius_mm=float(node["local_stem_radius_mm"] or 1.), candidate_quality=quality,
                           max_link_margin=max(margins,default=0.0), confidence=confidence, blocked=reasons))
    return output


def predict(dates, label):
    manifest = json.loads(INPUTS.read_text())
    scope = [*manifest["files"]]
    finish = audit(scope, stage_path(23) / f"opened_{label}.json")
    try:
        spec = protocol()
        links = rows(manifest["identity"]["matches"])
        tracks = rows(manifest["identity"]["tracks"])
        frozen = json.loads(Path(manifest["identity"]["candidate_id_map"]).read_text())
        all_days = {}
        for day in dates:
            full = f"2025-{day}"
            by_id = {r["id"]: r for r in frozen["scans"][full]["nodes"]}
            day_tracks = {r["node"]:r["persistent_node_id"] for r in tracks if r["date"]==full}
            margins = {}
            for r in links:
                if r["status"] != "matched":
                    continue
                for when, node in (("date_from","source_node"), ("date_to","target_node")):
                    if r[when] == full:
                        margins.setdefault(r[node], []).append(max(0.,float(r["margin"])))
            result = data_for_scan(manifest["scans"][day], day_tracks, by_id, margins, spec)
            all_days[day] = result
            print(day,len(result),sum(not r["blocked"] for r in result),flush=True)
        write_json(stage_path(23) / f"observations_{label}.json", dict(dates=all_days))
    finally:
        finish()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "predict"))
    p.add_argument("--label", default="full")
    p.add_argument("--dates", nargs="+", choices=DAYS, default=DAYS)
    args = p.parse_args()
    cv2.setNumThreads(2)
    if args.action == "prepare":
        prepare()
    else:
        predict(args.dates, args.label)


if __name__ == "__main__":
    main()
