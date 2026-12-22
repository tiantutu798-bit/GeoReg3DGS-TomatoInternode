"""Independently detect coded-board dot centers, then fit A/B/C and reserve D–E."""
import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np

from phase2_geometry import project, similarity, triangulate

EXP = Path(__file__).resolve().parents[1]
DATA = EXP.parent / "TomatoPGT数据集/Zenodo"
SAMPLE = DATA / "sample_MetashapePRJ_Beef_Steak_5_8_2025"
IDS = {"A": 11, "B": 5, "C": 4, "D": 21, "E": 20}


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_csv(path, values):
    if not values:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def release_labels():
    """Read only published 2-D marker locations as a label lookup for donor views."""
    sample, = SAMPLE.glob("*.files")
    with ZipFile(sample / "0/chunk.zip") as z:
        chunk = ET.fromstring(z.read("doc.xml"))
    with ZipFile(sample / "0/0/frame.zip") as z:
        frame = ET.fromstring(z.read("doc.xml"))
    camera_names = {n.attrib["id"]: n.attrib["label"] + ".JPG" for n in chunk.findall("./cameras/camera")}
    targets = {}
    for letter, number in IDS.items():
        for loc in frame.findall(f".//marker[@marker_id='{number - 1}']/location"):
            if loc.attrib.get("pinned") == "true":
                targets.setdefault(camera_names[loc.attrib["camera_id"]], {})[letter] = [float(loc.attrib["x"]), float(loc.attrib["y"])]
    return targets


def board_features(sift, source, name, upsample):
    gray = cv2.imread(str(source / "images" / name), cv2.IMREAD_GRAYSCALE)
    co_motion = cv2.imread(str(source / "sfm_masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    plant = cv2.imread(str(source / "plant_masks" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    mask = cv2.bitwise_and(co_motion, cv2.bitwise_not(cv2.dilate(plant, np.ones((15, 15), np.uint8))))
    # Upsampling preserves the small printed marks at the later, wider framing.
    if upsample == 1:
        points, desc = sift.detectAndCompute(gray, mask)
    else:
        points, desc = sift.detectAndCompute(
            cv2.resize(gray, None, fx=upsample, fy=upsample),
            cv2.resize(mask, None, fx=upsample, fy=upsample, interpolation=cv2.INTER_NEAREST),
        )
    return gray, np.array([p.pt for p in points]) / upsample, desc


def dot_center(gray, proposal):
    """Find the isolated dark central blob close to a template prediction."""
    x, y = np.round(proposal).astype(int)
    h, w = gray.shape
    if not (13 <= x < w - 13 and 13 <= y < h - 13):
        return None
    crop = gray[y-12:y+13, x-12:x+13]
    best = None
    for level in (15, 23, 32):
        cutoff = float(np.median(crop)) - level
        binary = (crop < cutoff).astype("uint8")
        _, labels, stats, centers = cv2.connectedComponentsWithStats(binary)
        for idx, (left, top, width, height, area) in enumerate(stats[1:], 1):
            if not (2 <= area <= 175 and left > 0 and top > 0 and left+width < 25 and top+height < 25):
                continue
            c = centers[idx] + [x-12, y-12]
            dist = float(np.linalg.norm(c - proposal))
            if dist > 6 or max(width, height) > 4 * min(width, height):
                continue
            weights = np.maximum(cutoff - crop.astype(float), 0) * (labels == idx)
            yy, xx = np.indices(crop.shape)
            center = np.array([(xx * weights).sum(), (yy * weights).sum()]) / weights.sum() + [x-12, y-12]
            rank = dist + 0.8 * abs(width-height)/max(width,height)
            if best is None or rank < best[0]:
                best = rank, center, cutoff
    return best


def identify(grays, target_features, donors, matcher):
    _, dst, desc = target_features
    votes = {key: [] for key in IDS}
    for exemplar, (src, ref_desc, anchors) in donors.items():
        pairs = matcher.knnMatch(ref_desc, desc, k=2)
        matches = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < 0.73*n.distance]
        if len(matches) < 18:
            continue
        a = np.float32([src[m.queryIdx] for m in matches])
        b = np.float32([dst[m.trainIdx] for m in matches])
        homography, good = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 2.7)
        if homography is None or int(good.sum()) < 15:
            continue
        hull = cv2.convexHull(a[good.ravel() == 1])
        if cv2.contourArea(hull) < 6500:
            continue
        for letter, point in anchors.items():
            if cv2.pointPolygonTest(hull, tuple(point), True) < -42:
                continue
            xy = cv2.perspectiveTransform(np.float32([[point]]), homography)[0, 0]
            if np.isfinite(xy).all():
                votes[letter].append((xy, exemplar, int(good.sum())))
    found = {}
    for name, values in votes.items():
        if not values:
            continue
        xy = np.array([v[0] for v in values])
        d = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
        counts = (d < 5).sum(axis=1)
        top = max(range(len(values)), key=lambda i: (counts[i], values[i][2]))
        agreeing = d[top] < 5
        if counts[top] == 1 and values[top][2] < 32:
            continue
        proposal = np.median(xy[agreeing], axis=0)
        refined = dot_center(grays, proposal)
        if refined is not None:
            found[name] = refined[1], proposal, ";".join(v[1] for ok, v in zip(agreeing, values) if ok), int(counts[top])
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("masks", type=Path)
    parser.add_argument("sfm", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--additional-donor", nargs=3, type=Path, metavar=("MASKS", "SFM", "CALIBRATION"))
    parser.add_argument("--native-donor-resolution", action="store_true", help="match the first 05-08/05-29 pass")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(3)
    upsample = 1 if args.native_donor_resolution else 1.5
    sift = cv2.SIFT_create(nfeatures=4800, contrastThreshold=0.018 if args.native_donor_resolution else 0.012)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=44))
    stock = release_labels()
    donor_rows = [r for r in rows(args.donor / "quality.csv") if r["split"] == "modeling" and stock.get(r["image"])]
    donors = {}
    for index in np.linspace(0, len(donor_rows)-1, 14).round().astype(int):
        row = donor_rows[index]
        name = row["image"]
        _, keypoints, descriptors = board_features(sift, args.donor, name, upsample)
        anchors = {k: (np.array(point) * [float(row["resize_sx"]), float(row["resize_sy"])]).tolist()
                   for k, point in stock[name].items()}
        donors[name] = keypoints, descriptors, anchors
    if args.additional_donor:
        m, p, c = args.additional_donor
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
    date = args.masks.name.removeprefix("BFS_")
    checks = {r["pair_label"].split()[0]: float(r["D_theory_mm"]) for r in rows(DATA / "Validation_per_scan.csv")
              if r["plant_id"].startswith("BFS") and r["scan_date"] == date}
    info = {"date": date, "marker_xyz_sfm": {k:v.tolist() for k,v in xyz.items()},
            "marker_detection_counts": {k:{"detected":len(v),"accepted":len(candidates.get(k,[]))} for k,v in observations.items()},
            "nominal_fit_source":"marker_points.csv: reference rows (A/B/C); geometry of identical printed target grid",
            "nominal_check_source":"Validation_per_scan.csv: D_theory_mm only",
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
        independent = verify.get("D-E")
        status = "scale_only_no_independent_pair"
        if max(fit.values()) > 1 or len(repeated) < 2:
            status = "failed_fit_or_repeatability"
        elif independent:
            status = "independent_nominal_check_pass" if abs(independent["error_mm"]) <= 1 else "failed_independent_nominal_check"
        info.update(status=status, scale_mm_per_sfm_unit=scale, rotation=r.tolist(), translation_mm=t.tolist(),
                    inverse_scale=1/scale, inverse_rotation=r.T.tolist(), inverse_translation=(-r.T@t/scale).tolist(),
                    fit_residual_mm=fit, check_pairs=verify, repeat_jackknife=repeated,
                    board_plant_side_z_sign=int(np.sign(apply(camera_center)[2])))
    (args.output / "calibration.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info["status"], info.get("scale_mm_per_sfm_unit"), info.get("check_pairs"), flush=True)


if __name__ == "__main__":
    main()
