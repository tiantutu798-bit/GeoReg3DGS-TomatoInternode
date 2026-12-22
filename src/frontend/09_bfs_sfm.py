"""Build a modeling-only COLMAP map and localize each held-out view by fixed-map PnP."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pycolmap as pc

EXP = Path(__file__).resolve().parents[1]
COLMAP = EXP / "env/colmap/bin/colmap"


def digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.bin"))}


def csv_write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def execute(mask_source, out, threads):
    out.mkdir(parents=True, exist_ok=False)
    with (mask_source / "quality.csv").open() as f:
        ledger = {r["image"]: r for r in csv.DictReader(f)}
    modeling = [n for n, r in ledger.items() if r["split"] == "modeling"]
    holdouts = [n for n, r in ledger.items() if r["split"] == "holdout"]
    (out / "modeling.txt").write_text("\n".join(modeling) + "\n")
    (out / "holdout.txt").write_text("\n".join(holdouts) + "\n")
    db = out / "modeling.db"
    sparse = out / "components"
    sparse.mkdir()
    fixed = out / "fixed_map"

    def run(command, *opts):
        with (out / "colmap.log").open("a") as log:
            cmd = [str(COLMAP), command, *map(str, opts)]
            print(" ".join(cmd), file=log, flush=True)
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)

    def features(database, image_list, *camera_opts):
        run("feature_extractor", "--database_path", database, "--image_path", mask_source / "images",
            "--image_list_path", out / image_list, "--ImageReader.mask_path", mask_source / "sfm_masks",
            *camera_opts, "--FeatureExtraction.use_gpu", 0, "--FeatureExtraction.num_threads", threads,
            "--FeatureExtraction.max_image_size", 1600, "--SiftExtraction.max_num_features", 5500)

    match_opts = ["--FeatureMatching.use_gpu", 0, "--FeatureMatching.num_threads", threads,
                  "--TwoViewGeometry.filter_stationary_matches", 1]
    features(db, "modeling.txt", "--ImageReader.single_camera", 1, "--ImageReader.camera_model", "SIMPLE_RADIAL")
    run("exhaustive_matcher", "--database_path", db, *match_opts)
    run("mapper", "--database_path", db, "--image_path", mask_source / "images", "--output_path", sparse,
        "--Mapper.num_threads", threads, "--Mapper.random_seed", 17, "--Mapper.ba_use_gpu", 0,
        "--Mapper.ba_global_max_num_iterations", 60, "--Mapper.ba_local_max_num_iterations", 25)
    models = [(p, pc.Reconstruction(str(p))) for p in sorted(sparse.iterdir()) if (p / "images.bin").is_file()]
    if not models:
        raise RuntimeError("No registered model")
    chosen, rec = max(models, key=lambda item: (item[1].num_reg_images(), item[1].num_points3D()))
    shutil.copytree(chosen, fixed)
    frozen = digest(fixed)
    registered = {image.name: image for image in rec.images.values() if image.has_pose}
    if not set(registered) <= set(modeling):
        raise RuntimeError("Non-modeling image found in SfM model")
    csv_write(out / "components.csv", [
        {"component": p.name, "selected": p == chosen, "images": m.num_reg_images(), "points": m.num_points3D(),
         "mean_reprojection_px": m.compute_mean_reprojection_error()} for p, m in models
    ])
    cams = {cam.camera_id: cam for cam in rec.cameras.values()}
    camera, = cams.values()
    localized_db = out / "localization.db"
    shutil.copy2(db, localized_db)
    features(localized_db, "holdout.txt", "--ImageReader.existing_camera_id", camera.camera_id)
    pairs = out / "localization_pairs.txt"
    def distance(a, b):
        return abs((float(ledger[a]["azimuth_deg"]) - float(ledger[b]["azimuth_deg"]) + 180) % 360 - 180)
    # Near views are selected solely by the existing Stage 07 azimuth ledger.
    neighbors = {q: sorted(registered, key=lambda t: distance(q, t))[:16] for q in holdouts}
    pairs.write_text("".join(f"{q} {t}\n" for q, ts in neighbors.items() for t in ts))
    run("matches_importer", "--database_path", localized_db, "--match_list_path", pairs, "--match_type", "pairs", *match_opts)
    database = pc.Database.open(str(localized_db))
    names = {image.name: image.image_id for image in database.read_all_images()}
    poses = []
    reports = []
    ransac = pc.AbsolutePoseEstimationOptions()
    ransac.ransac.max_error = 3.0
    ransac.ransac.min_inlier_ratio = 0.15
    refinement = pc.AbsolutePoseRefinementOptions()
    refinement.refine_focal_length = False
    refinement.refine_extra_params = False
    for name in modeling:
        image = registered.get(name)
        reports.append({"image": name, "split": "modeling", "status": "registered" if image else "unregistered",
                        "azimuth_deg": ledger[name]["azimuth_deg"], "correspondences": "",
                        "inliers": image.num_points3D if image else "", "positive_depth_inliers": "", "median_residual_px": ""})
        if image:
            poses.append({"image": name, "split": "modeling", "world_to_camera": image.cam_from_world().matrix().tolist()})
    for name, ns in neighbors.items():
        query = names[name]
        keypoints = database.read_keypoints(query)
        matches = {}
        for target in ns:
            image = registered[target]
            geometry = database.read_two_view_geometry(query, image.image_id)
            for i, j in geometry.inlier_matches:
                point = image.point2D(int(j))
                if point.has_point3D():
                    candidates = matches.setdefault(int(i), {})
                    candidates[point.point3D_id] = candidates.get(point.point3D_id, 0) + 1
        match_list = []
        duplicates = set()
        for i, points in sorted(matches.items(), key=lambda kv: -max(kv[1].values())):
            ordered = sorted(points, key=points.get, reverse=True)
            if ordered[0] in duplicates or (len(ordered) > 1 and points[ordered[0]] == points[ordered[1]]):
                continue
            duplicates.add(ordered[0])
            match_list.append((i, ordered[0]))
        uv = np.array([keypoints[i, :2] for i, _ in match_list])
        xyz = np.array([rec.point3D(j).xyz for _, j in match_list])
        solution = pc.estimate_and_refine_absolute_pose(uv, xyz, camera, ransac, refinement) if len(xyz) >= 30 else None
        count, positive, median = 0, 0, ""
        status = "pnp_failed"
        if solution is not None:
            pose = solution["cam_from_world"]
            mask = solution["inlier_mask"]
            coords = pose * xyz[mask]
            count = int(mask.sum())
            positive = int((coords[:, 2] > 0).sum())
            residuals = np.linalg.norm(camera.img_from_cam(coords) - uv[mask], axis=1)
            median = float(np.median(residuals))
            if count >= 30 and positive == count and median <= 2.5:
                status = "localized"
                poses.append({"image": name, "split": "holdout", "world_to_camera": pose.matrix().tolist()})
        reports.append({"image": name, "split": "holdout", "status": status, "azimuth_deg": ledger[name]["azimuth_deg"],
                        "correspondences": len(match_list), "inliers": count, "positive_depth_inliers": positive,
                        "median_residual_px": median})
    database.close()
    if digest(fixed) != frozen:
        raise RuntimeError("The sparse model changed during holdout PnP")
    csv_write(out / "registration.csv", reports)
    ca = {"model": camera.model_name, "width": camera.width, "height": camera.height, "params": camera.params.tolist()}
    (out / "poses.json").write_text(json.dumps({"camera": ca, "images": poses, "fixed_map_sha256": frozen}, indent=2) + "\n")
    print(out.name, len(registered), "/", len(modeling), "holdout", sum(r["status"] == "localized" for r in reports), "/", len(holdouts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("masks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    execute(args.masks.resolve(), args.output.resolve(), args.threads)


if __name__ == "__main__":
    main()
