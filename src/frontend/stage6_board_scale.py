"""Scale training-only marker triangulations against an immutable printed board design."""
import argparse
import json
from importlib import import_module
from pathlib import Path
import sys

import cv2
import numpy as np

from phase2_geometry import project, similarity, triangulate
from stage6_execution import read, save

legacy = import_module("10_bfs_scale")
normalized = import_module("10b_multiscale_board_scale")
IDS = legacy.IDS
SAMPLE = legacy.SAMPLE
rows, save_csv = legacy.rows, legacy.save_csv
board_features, dot_center, identify = legacy.board_features, legacy.dot_center, legacy.identify
CHECKS = {"B-D": 32.0, "D-E": 32.0, "B-E": 45.2548}


def qualification(fit, repeat, checks):
    """Require external marker IDs and stable scale across fitting view subsets."""
    if not fit or max(fit.values()) > 1.0 or len(repeat) < 2 or any(
            abs(q["relative_to_full_percent"]) > 1.0 for q in repeat):
        return "failed_fit_or_repeatability"
    if "D-E" not in checks:
        return "scale_only_no_independent_pair"
    if any(abs(checks[key]["error_mm"]) > 1.0 for key in ("D-E", "B-E") if key in checks):
        return "failed_independent_nominal_check"
    return "independent_nominal_check_pass"


def run_legacy(args):
    """Retain the frozen v5 matching, PnP-frame marker observations and fit ordering."""
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(3)
    upsample = 1 if args.native_donor_resolution else 1.5
    sift = cv2.SIFT_create(nfeatures=4800, contrastThreshold=0.018 if args.native_donor_resolution else 0.012)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=44))
    stock = read(args.donor_labels)
    donor_rows = [r for r in rows(args.donor / "quality.csv") if r["split"] == "modeling" and stock.get(r["image"])]
    donors = {}
    for index in np.linspace(0, len(donor_rows)-1, 14).round().astype(int):
        row = donor_rows[index]
        name = row["image"]
        _, keypoints, descriptors = board_features(sift, args.donor, name, upsample)
        anchors = {k: (np.array(point) * [float(row["resize_sx"]), float(row["resize_sy"])]).tolist()
                   for k, point in stock[name].items()}
        donors[name] = keypoints, descriptors, anchors
    for m, p, c in args.additional_donor:
        fitted = json.loads(c.read_text())
        if fitted["status"] != "independent_nominal_check_pass":
            raise ValueError("Additional donor must have a valid independent marker check")
        calibrated = json.loads(p.read_text())
        extra = [r for r in calibrated["images"] if r["split"] == "modeling"]
        for index in np.linspace(0, len(extra)-1, 18).round().astype(int):
            view = extra[index]
            name = view["image"]
            gray, keypoints, descriptors = board_features(sift, m, name, upsample)
            anchors = {}
            for letter, xyz in fitted["marker_xyz_sfm"].items():
                uv, z = project(xyz, np.array(view["world_to_camera"]), calibrated["camera"])
                center = dot_center(gray, uv) if z > 0 else None
                if center is not None:
                    anchors[letter] = center[1].tolist()
            if anchors:
                donors[name] = keypoints, descriptors, anchors
    cameras = json.loads((args.sfm / "poses.json").read_text())
    poses = {r["image"]: np.array(r["world_to_camera"]) for r in cameras["images"] if r["split"] == "modeling"}
    camera = cameras["camera"]
    observations = {key: [] for key in IDS}
    for row in rows(args.masks / "quality.csv"):
        name = row["image"]
        if name not in poses or (args.masks.resolve() == args.donor.resolve() and name in donors):
            continue
        features = board_features(sift, args.masks, name, upsample)
        found = identify(features[0], features, donors, matcher)
        for label, (xy, guess, templates, votes) in found.items():
            observations[label].append((name, float(row["azimuth_deg"]), xy, guess, templates, votes))
    xyz = {}
    evidence = []
    images = {}
    candidates = {}
    for key, obs in observations.items():
        result = triangulate([r[2] for r in obs], [poses[r[0]] for r in obs], camera, threshold=2.7, min_views=5)
        if result is None:
            continue
        x, keep, errors, projected, depth, angle = result
        xyz[key] = x
        candidates[key] = [r for r, inlier in zip(obs, keep) if inlier]
        for i, (name, azimuth, uv, guess, templates, votes) in enumerate(obs):
            evidence.append(dict(image=name, marker=key, target_id=IDS[key], usage="fit" if key in "ABC" else "reserved",
                azimuth_deg=azimuth, u=uv[0], v=uv[1], predicted_u=guess[0], predicted_v=guess[1],
                projected_u=projected[i,0], projected_v=projected[i,1], residual_px=errors[i],
                positive_depth=int(depth[i] > 0), inlier=int(keep[i]), donor_views=templates, donor_votes=votes))
            if keep[i]:
                if name not in images:
                    images[name] = cv2.imread(str(args.masks / "images" / name))
                pt = tuple(np.round(uv).astype(int))
                cv2.circle(images[name], pt, 8, (0, 222, 255), 2)
                cv2.putText(images[name], key + str(IDS[key]), (pt[0]+9,pt[1]-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 222, 255), 1)
        print(key, f"{int(keep.sum())}/{len(obs)}", f"median {np.median(errors[keep]):.3f} px", f"parallax {angle:.1f}", flush=True)
    save_csv(args.output / "marker_obs.csv", evidence)
    if images:
        board = args.output / "marker_overlays"
        board.mkdir()
        for name, im in images.items():
            cv2.imwrite(str(board / name), im)
    nominal = {}
    for r in rows(SAMPLE / "marker_points.csv"):
        if r["source"] == "reference":
            nominal[r["role"]] = np.array([float(r[k]) * 1000 for k in ("x_m","y_m","z_m")])
    date = args.masks.name.split("_", 1)[1]
    checks = CHECKS
    info = {"date": date, "marker_xyz_sfm": {k:v.tolist() for k,v in xyz.items()},
            "marker_detection_counts": {k:{"detected":len(v),"accepted":len(candidates.get(k,[]))} for k,v in observations.items()},
            "nominal_fit_source":"marker_points.csv: reference rows (A/B/C); geometry of identical printed target grid",
            "nominal_check_source":"fixed printed distances B-D, D-E, B-E",
            "pixel_observation_source":"RGB dot center, initialized by board-feature homography; excluded 05-08 donor pixels",
            "shared_print_scale_uncertainty_mm":None, "shared_print_scale_uncertainty_reason":"No measured print tolerance in supplied metadata.",
            "quality_threshold_deviation_mm":1.0, "fit_residual_threshold_mm":1.0,
            "status":"failed_missing_fit_markers"}
    if all(k in xyz for k in nominal):
        ordered = tuple("ABC")
        scale,r,t = similarity([xyz[k] for k in ordered], [nominal[k] for k in ordered])
        apply = lambda value: scale * (np.asarray(value) @ r.T) + t
        fit = {k:float(np.linalg.norm(apply(xyz[k])-nominal[k])) for k in ordered}
        verify = {}
        for key,theory in checks.items():
            a,b = key.split("-")
            if a in xyz and b in xyz:
                measured = float(np.linalg.norm(apply(xyz[a])-apply(xyz[b])))
                verify[key] = {"theoretical_mm":theory, "measured_mm":measured, "error_mm":measured-theory,
                               "independent_marker_ids":key=="D-E"}
        repeated = []
        for quadrant in range(4):
            test = {}
            for key, values in candidates.items():
                subset = [q for q in values if int(q[1]%360//90) != quadrant]
                recal = triangulate([q[2] for q in subset], [poses[q[0]] for q in subset], camera, 2.7, 5)
                if recal is not None:
                    test[key] = recal[0]
            if all(k in test for k in ordered):
                s, _, _ = similarity([test[k] for k in ordered], [nominal[k] for k in ordered])
                repeated.append({"omitted_azimuth_quadrant":quadrant,"scale":s,"relative_to_full_percent":100*(s/scale-1),
                                 "D-E_mm":float(s*np.linalg.norm(test["D"]-test["E"])) if "D" in test and "E" in test else None})
        first_pose = next(iter(poses.values()))
        camera_center = -first_pose[:,:3].T @ first_pose[:,3]
        status = qualification(fit, repeated, verify)
        info.update(status=status, scale_mm_per_sfm_unit=scale, rotation=r.tolist(), translation_mm=t.tolist(),
                    inverse_scale=1/scale, inverse_rotation=r.T.tolist(), inverse_translation=(-r.T@t/scale).tolist(),
                    fit_residual_mm=fit, check_pairs=verify, repeat_jackknife=repeated,
                    board_plant_side_z_sign=int(np.sign(apply(camera_center)[2])))
    return info


def run_normalized(args, output):
    argv = [__file__, str(args.masks), str(args.sfm), str(output),
            "--donor", str(args.donor), "--donor-labels", str(args.donor_labels)]
    for masks, _, cal in args.additional_donor:
        argv.extend(("--additional-donor", str(masks), str(cal.parent)))
    normalized.CHECKS = CHECKS
    old_argv, sys.argv = sys.argv, argv
    try:
        normalized.main()
    finally:
        sys.argv = old_argv
    info = read(output / "calibration.json")
    info["date"] = args.masks.name.split("_", 1)[1]
    info["nominal_check_source"] = "fixed printed distances B-D, D-E, B-E"
    if "fit_residual_mm" in info:
        info["status"] = qualification(info["fit_residual_mm"], info["repeat_jackknife"], info["check_pairs"])
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("masks", "sfm", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--donor", required=True, type=Path)
    parser.add_argument("--donor-labels", required=True, type=Path)
    parser.add_argument("--additional-donor", nargs=3, action="append", default=[], type=Path,
                        metavar=("MASKS", "POSES", "CALIBRATION"))
    parser.add_argument("--native-donor-resolution", action="store_true")
    parser.add_argument("--kernel", choices=("auto", "legacy", "normalized"), default="auto")
    a = parser.parse_args()
    a.output = a.output.resolve()
    result = None
    if a.kernel in ("auto", "normalized"):
        if a.kernel == "normalized":
            result = run_normalized(a, a.output)
            (a.output / "calibration.json").unlink()
        else:
            a.output.mkdir()
            first = a.output / "normalized"
            try:
                result = run_normalized(a, first)
                save(a.output / "normalized_gate.json", result)
            except (ValueError, cv2.error) as error:
                save(a.output / "normalized_gate.json", dict(status="normalized_kernel_failed", detail=str(error)))
            if result is None or result["status"] != "independent_nominal_check_pass":
                a.output = a.output / "legacy"
                result = run_legacy(a)
                save(a.output / "calibration.json", result)
                a.output = a.output.parent
    else:
        result = run_legacy(a)

    pairs = result.get("check_pairs", {})
    info = dict(result, qualification_variant="both_reserved_pairs" if {"B-E", "D-E"} <= pairs.keys()
                else "independent_D-E_only" if "D-E" in pairs else "missing_independent_D-E")
    save(a.output / "calibration.json", info)
    print(info["status"], info.get("scale_mm_per_sfm_unit"), flush=True)


if __name__ == "__main__":
    main()
