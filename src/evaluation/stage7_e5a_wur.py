"""Prepare, predict, and score isolated TomatoWUR static internodes."""
import argparse
from collections import defaultdict
import csv
from io import TextIOWrapper
from itertools import combinations
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from stage7_execution import ROOT, WUR, WUR_REVIEW, WUR_RUN, PROTOCOL, now, out, put, read, ref, rows, sha, table, verify_seal

BASELINE = out(41)
CLEAN = BASELINE / "geometry_input"
BOOK = ref(41)
RGB_STATUS = "unverified_no_withheld_metric_control"
CURVED = "main_stem_pair_but_curved_convention_limited"
CHORD = "main_stem_pair_chord_diagnostic_candidate"
SCORABLE = {CURVED, CHORD}


def skeleton(zipped, member):
    nodes, manual = {}, {}
    with zipped.open(member) as binary, TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if not any(row.values()):
                continue
            vid = int(float(row["vid"]))
            parent = int(float(row["parentid"])) if row["parentid"] else None
            nodes[vid] = dict(parent=parent, edge=row["edgetype"],
                              xyz_mm=[1000.*float(row[f"{axis}_skeleton"]) for axis in "xyz"])
            value = float(row["gt_int_length"] or "nan") * 1000.
            if math.isfinite(value) and value > 0:
                manual[vid] = (value, reader.line_num)
    return nodes, manual


def prepare():
    cfg = read(PROTOCOL)["E5a"]
    candidates = defaultdict(list)
    for r in rows(WUR_REVIEW / "wur_endpoint_qualification.csv"):
        candidates[r["plant_id"]].append(r)
    manual_branch = {(r["plant_id"], r["node_id"]): r for r in rows(WUR_RUN / "wur_manual_length_branch_review.csv")}
    raw_proj = rows(WUR_REVIEW / "wur_camera_projection_check.csv")
    camera_index = defaultdict(set)
    for r in raw_proj:
        camera_index[r["plant_id"]].add(int(r["camera"]))
    eligibility, manifest, rgb = [], [], []
    with ZipFile(WUR) as archive:
        cameras = [f"TomatoWUR/camera_poses/{i}.json" for i in range(15)]
        for item in cameras:
            data = archive.read(item)
            if b"translation in meters" not in data:
                raise RuntimeError(f"Unknown camera units: {item}")
        for plant_row in sorted(rows(WUR_RUN / "wur_manifest.csv"), key=lambda x: x["plant_id"]):
            plant, member, cloud = (plant_row[k] for k in ("plant_id", "skeleton", "point_cloud"))
            nodes, manual = skeleton(archive, member)
            if set(manual) != {int(r["node_id"]) for r in candidates[plant]}:
                raise RuntimeError(f"Manual-internode inventory drift for {plant}")
            if camera_index[plant] != set(range(15)) or plant_row["matched_camera_parameters"] != "15":
                raise RuntimeError(f"Incomplete published camera lineup for {plant}")
            if any(f"TomatoWUR/images/{plant}/{plant}_cam_{i:02}.png" not in archive.namelist() for i in range(15)):
                raise RuntimeError(f"Incomplete published RGB lineup for {plant}")
            selected = []
            for row in candidates[plant]:
                vid, decision = int(row["node_id"]), row["endpoint_review_decision"]
                value, line = manual[vid]
                previous = int(row["previous_attachment_node"]) if row["previous_attachment_node"] else None
                original = manual_branch[plant, row["node_id"]]
                if not math.isclose(value, float(row["manual_length_mm"]), abs_tol=1e-9) or not math.isclose(
                        value, float(original["manual_length_mm"]), abs_tol=1e-9):
                    raise RuntimeError(f"Manual value mismatch: {plant}/{vid}")
                if (decision in SCORABLE) != (previous is not None):
                    raise RuntimeError(f"Endpoint qualification mismatch: {plant}/{vid}")
                eligibility.append(dict(plant_id=plant, node_id=vid, previous_attachment_node=previous,
                                        parent_id=nodes[vid]["parent"], branch_order=int(row["branch_order"]),
                                        status=decision, eligible=int(decision in SCORABLE), manual_length_mm=value,
                                        first_stage_arc_chord_difference_mm=row["path_minus_chord_mm"],
                                        skeleton_member=member, skeleton_csv_line=line, cloud_member=cloud,
                                        skeleton_crc32=f"{archive.getinfo(member).CRC:08x}",
                                        cloud_crc32=f"{archive.getinfo(cloud).CRC:08x}",
                                        rgb_independent_metric_status=RGB_STATUS))
                if previous is not None:
                    selected.append([previous, vid])
            put(CLEAN / f"{plant}.json", dict(nodes=nodes, eligible_endpoint_pairs=selected))
            rgb.append(dict(plant_id=plant, matched_cameras=15, matched_rgb_views=15,
                            checked_endpoint_projection_rows=sum(x["plant_id"] == plant for x in raw_proj),
                            manual_candidates=len(manual), main_stem_denominator=len(selected),
                            rgb_independent_metric_status=RGB_STATUS, independent_rgb_scorable=0))
            # Retain XYZ only. Each temporary chunk is released before the next member.
            xyz = []
            with archive.open(cloud) as binary:
                header = binary.readline().decode("utf-8-sig").strip().split(",")
                usecols = [header.index(axis) for axis in "xyz"]
                while lines := binary.readlines(4*1024*1024):
                    block = np.loadtxt(lines, delimiter=",", usecols=usecols, dtype=np.float64, ndmin=2)
                    if not np.isfinite(block).all():
                        raise RuntimeError(f"Invalid WUR point-cloud coordinates: {cloud}")
                    xyz.append(block * 1000.)
            np.save(CLEAN / f"{plant}.npy", np.concatenate(xyz), allow_pickle=False)
            manifest.append(dict(plant_id=plant, input_points=sum(map(len, xyz)), eligible_intervals=len(selected)))
            del xyz
            print(f"{plant}: prepared {manifest[-1]['input_points']:,} points and {len(selected)} eligible intervals", flush=True)
    actual = (len(manifest), len(eligibility), sum(r["eligible"] for r in eligibility),
              sum(r["status"] == "off_zero_order_stem" for r in eligibility),
              sum(r["status"] == "no_confirmed_pair_of_attachment_nodes" for r in eligibility))
    expected = tuple(cfg[name] for name in ("inventory_plants", "inventory_rows", "enrolled",
                                            "off_zero_order_stem", "no_confirmed_pair_of_attachment_nodes"))
    if actual != expected:
        raise RuntimeError(f"Frozen WUR counts changed: observed {actual}, expected {expected}")
    table(CLEAN / "manifest.csv", manifest, sealed=True)
    table(BOOK / "wur_eligibility_and_manual_lengths.csv", eligibility, sealed=True)
    table(BOOK / "wur_rgb_metric_reference.csv", rgb, sealed=True)
    names = (WUR_REVIEW / "wur_endpoint_qualification.csv", WUR_REVIEW / "wur_camera_projection_check.csv",
             WUR_RUN / "wur_manual_length_branch_review.csv")
    put(BOOK / "input_reconciliation.json", dict(source_sha256={str(p.relative_to(ROOT)): sha(p) for p in names},
        counts=actual, scored_plants=sum(r["eligible_intervals"] > 0 for r in manifest),
        source_limit="leaf versus flower truss and arc versus chord conventions not resolved by WUR ruler documentation"))


def segment_path(nodes, a, b):
    path = [b]
    while path[-1] != a:
        parent = nodes[path[-1]]["parent"]
        if parent is None or str(parent) in path or nodes[path[-1]]["edge"] == "+":
            raise ValueError("Inconsistent main-axis skeleton")
        path.append(str(parent))
    return np.array([nodes[key]["xyz_mm"] for key in path[::-1]])


def measure_laser(path, cloud, config, tree_folder, key, *, mst=True, skip_failed_geometry_gate=False):
    from stage5_pcc_v4_centerline import (Axis, endpoint_band, interval_measure, native_spacing, roi_radius,
                                          section_profile, spans, station_grid)
    from stage5_pcc_v4_treeqsm_adapter import run_day

    axis = Axis(path)
    settings = config["support"]
    tips = axis.points[[0, -1]]
    # An initial broad crop provides geometry-only radial evidence. No camera origin
    # or per-point visibility is identified in this external input.
    candidates, u = axis.crop(cloud, settings["roi_floor_mm"]*4.)
    broad = np.asarray(cloud[candidates], dtype=float)
    radial = np.linalg.norm(broad - axis.curve(u), axis=1)
    r0 = float(np.quantile(radial, settings["synthetic_r0_quantile"])) if len(radial) else 0.
    accepted = radial <= roi_radius(r0, settings)
    points, u = broad[accepted], u[accepted]
    bits = np.full(len(points), 3, np.uint16)  # neutral placeholders for a geometry-only support check
    config = {**config, "support": {**settings, "minimum_camera_sectors": 0, "minimum_camera_point_fraction": 0.}}
    results = {}
    step = native_spacing(axis, points, u, bits, config) / axis.length
    band = endpoint_band(axis, points, bits, config["support"])
    grid = station_grid(step)
    actual_step = float(grid[0]) if len(grid) else 1.
    groups = [(False, ("independent_spline", "MST_sections") if mst else ("independent_spline",)),
              (True, ("azimuth_balanced_only", "PCC"))]
    for balanced, methods in groups:
        sections = section_profile(axis, points, u, bits, grid, config, balanced, band)
        valid = np.array([row["status"] == "supported" for row in sections], dtype=bool)
        support = spans(grid, valid, [axis.length], config, band)
        for method in methods:
            row = dict(status="rejected", reason="insufficient_continuous_support",
                       support_fraction=support["support_fraction"], max_gap_mm=support["max_gap_mm"])
            results[method] = row
            if support["full"]:
                try:
                    row.update(interval_measure(method, grid, sections, support["indices"], [0., 1.],
                                                tips, actual_step, config), status="full", reason="")
                except ValueError as error:
                    row["reason"] = str(error)
    tree_settings = config["treeqsm"]
    gap = float(np.diff(np.r_[0., np.sort(u), 1.]).max()) * axis.length
    if skip_failed_geometry_gate and len(points) >= tree_settings["min_input_points"] and gap > tree_settings["max_axial_gap_mm"]:
        results["TreeQSM"] = dict(status="insufficient_continuous_support", max_input_gap_mm=gap,
                                  fitter_status="skipped_frozen_axial_support_gate")
    else:
        results["TreeQSM"] = run_day(tree_folder / key, key, points, tips, r0, u, axis.length, tree_settings)
    return results


def predict(folder, end=None, resume=False):
    from stage5_pcc_v4_treeqsm_adapter import verify
    cfg = read(PROTOCOL)["E5a"]
    settings = read(ROOT / cfg["pcc_geometry_settings"])
    verify(settings["treeqsm"])
    manifest = rows(CLEAN / "manifest.csv")
    journal = folder / "plant_predictions"
    journal.mkdir(parents=True, exist_ok=True)
    initial = sorted(journal.glob("*.json"))
    completed = [p.stem for p in initial]
    required = [r["plant_id"] for r in manifest]
    if (completed and not resume) or completed != required[:len(completed)]:
        raise RuntimeError("Checkpoint is incompatible with the ordered plant roster")
    if resume and len(completed) != len(manifest)//2:
        raise RuntimeError("Missing the expected halfway checkpoint")
    tree_root = folder / "treeqsm_fits"
    tree_root.mkdir(exist_ok=True)
    for item in manifest[len(completed):end]:
        plant = item["plant_id"]
        data = read(CLEAN / f"{plant}.json")
        points = np.load(CLEAN / f"{plant}.npy", mmap_mode="r", allow_pickle=False)
        result = []
        for a, b in data["eligible_endpoint_pairs"]:
            path = segment_path(data["nodes"], str(a), str(b))
            node = data["nodes"][str(b)]
            parent = data["nodes"][str(node["parent"])]
            endpoint_chord = float(np.linalg.norm(path[-1]-path[0]))
            gross = {"WUR_Edge_Chord": math.dist(node["xyz_mm"], parent["xyz_mm"]),
                     "Attachment_Chord_D": endpoint_chord,
                     "Published_Skeleton_Path": float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())}
            for method, value in gross.items():
                result.append(dict(plant_id=plant, node_id=b, lower_node_id=a, method=method, status="full",
                                   length_mm=value, D_mm=endpoint_chord, Q_mm=value-endpoint_chord,
                                   support_fraction=1., reason="", geometry_input="published_skeleton"))
            fits = measure_laser(path, points, settings, tree_root, f"{plant}_{a}_{b}", mst=False)
            rename = {"independent_spline": "PC_Independent_Spline", "azimuth_balanced_only": "PC_Azimuth_Balanced",
                      "PCC": "PC_PCC_SingleDate", "TreeQSM": "PC_TreeQSM_Stem"}
            for stem, method in rename.items():
                row = fits[stem]
                result.append(dict(plant_id=plant, node_id=b, lower_node_id=a, method=method, status=row["status"],
                                   length_mm=row.get("S_mm"), D_mm=endpoint_chord, Q_mm=row.get("Q_mm"),
                                   support_fraction=row.get("support_fraction", row.get("official_surface_coverage")),
                                   reason=row.get("reason", row["status"] if row["status"] != "full" else ""),
                                   geometry_input="WUR_XYZ_geometry_no_camera_provenance"))
        put(journal / f"{plant}.json", result)
        del points
        print(f"{plant}: {len(result)} benchmark predictions", flush=True)
    if end is None:
        data = [r for plant in required for r in read(journal / f"{plant}.json")]
        if len(data) != len(cfg["methods"]) * cfg["enrolled"]:
            raise RuntimeError("Unexpected WUR prediction denominator")
        table(folder / "e5a_predictions.csv", data, sealed=True)


def metrics(values):
    if not values:
        return dict(n=0, mae_mm=None, rmse_mm=None, signed_bias_mm=None, median_ae_mm=None)
    arr = np.array(values)
    return dict(n=len(arr), mae_mm=float(np.abs(arr).mean()), rmse_mm=float(np.sqrt((arr**2).mean())),
                signed_bias_mm=float(arr.mean()), median_ae_mm=float(np.median(np.abs(arr))))


def score(prediction):
    cfg = read(PROTOCOL)["E5a"]
    seal_path, sealed = verify_seal("e5a")
    if prediction.relative_to(ROOT).as_posix() not in sealed["files"]:
        raise RuntimeError("Scorer input does not match sealed files")
    home = BASELINE / "unblinded"
    put(home / "unblind_started.json", dict(at=now(), seal_sha256=sha(seal_path)))
    book = rows(BOOK / "wur_eligibility_and_manual_lengths.csv")
    prediction_rows = rows(prediction)
    keyed = {(r["plant_id"], r["node_id"], r["method"]): r for r in prediction_rows}
    detailed, long, bend_evidence = [], [], []
    for r in book:
        plant, vid = r["plant_id"], r["node_id"]
        detail = dict(r)
        if r["eligible"] == "1":
            delta = {}
            for method in cfg["methods"]:
                p = keyed[plant, vid, method]
                value = float(p["length_mm"]) if p["status"] == "full" else None
                err = value - float(r["manual_length_mm"]) if value is not None else None
                record = dict(**p, manual_length_mm=float(r["manual_length_mm"]), signed_error_mm=err,
                              qualification=r["status"])
                long.append(record)
                detail.update({f"{method}_status": p["status"], f"{method}_mm": value, f"{method}_error_mm": err})
                delta[method] = err
            q = float(keyed[plant, vid, "Published_Skeleton_Path"]["Q_mm"])
            if not math.isclose(q, float(r["first_stage_arc_chord_difference_mm"]), abs_tol=5.1e-5):
                raise RuntimeError(f"Frozen WUR numerical replay failed: {plant}/{vid}")
            bend_evidence.append(dict(plant_id=plant, node_id=vid, endpoint_stratum=r["status"],
                path_minus_chord_mm=q, above_1mm=int(q > 1), above_2mm=int(q > 2), above_5mm=int(q > 5),
                chord_error_mm=delta["Attachment_Chord_D"], path_error_mm=delta["Published_Skeleton_Path"],
                pcc_error_mm=delta["PC_PCC_SingleDate"], treeqsm_error_mm=delta["PC_TreeQSM_Stem"],
                ruler_convention="arc_or_chord_unspecified_and_leaf_or_truss_not_distinguished"))
        detailed.append(detail)
    all_eligible = {(row["plant_id"], row["node_id"]) for row in bend_evidence}
    full = {m: {(r["plant_id"], r["node_id"]): r for r in long
                if r["method"] == m and r["status"] == "full"} for m in cfg["methods"]}
    common = set.intersection(*(set(r) for r in full.values()))
    curves = {(row["plant_id"], row["node_id"]) for row in bend_evidence if row["above_5mm"]}
    strata = {"all_eligible": all_eligible, "curved_above_5mm": curves,
              "straight_or_low_bend": all_eligible-curves, "common_all_methods": common}
    summaries, paired = [], []
    for method, records in full.items():
        for stratum, keys in strata.items():
            found = [records[k] for k in sorted(keys.intersection(records))]
            values = metrics([r["signed_error_mm"] for r in found])
            qs = [float(r["Q_mm"]) for r in found]
            summaries.append(dict(method=method, stratum=stratum, denominator=len(keys),
                coverage=values["n"]/len(keys) if keys else None, **values,
                Q_mean_mm=float(np.mean(qs)) if qs else None, Q_median_mm=float(np.median(qs)) if qs else None))
    for left, right in combinations(cfg["methods"], 2):
        for key, overlap in (("pairwise_available", set(full[left]) & set(full[right])),
                             ("all_methods_common", common)):
            a = np.array([full[left][k]["signed_error_mm"] for k in sorted(overlap)])
            b = np.array([full[right][k]["signed_error_mm"] for k in sorted(overlap)])
            paired.append(dict(method=left, comparator=right, scope=key, common_n=len(overlap),
                               plant_n=len({k[0] for k in overlap}),
                               mean_delta_abs_error_mm=float((abs(a)-abs(b)).mean()) if len(a) else None,
                               median_delta_abs_error_mm=float(np.median(abs(a)-abs(b))) if len(a) else None,
                               mean_signed_delta_mm=float((a-b).mean()) if len(a) else None,
                               interpretation="descriptive_only" if len(a) else "insufficient_common_n"))
    q = np.array([r["path_minus_chord_mm"] for r in bend_evidence])
    if len(curves) != cfg["curved"]:
        raise RuntimeError("Frozen WUR curvature count does not reproduce")
    table(home / "e5a_wur_per_internode_rows.csv", detailed)
    table(home / "e5a_wur_method_summary.csv", summaries)
    table(home / "e5a_wur_curved_stem_evidence.csv", bend_evidence)
    table(home / "e5a_wur_per_method_long.csv", long)
    table(home / "e5a_wur_paired_comparisons.csv", paired)
    table(BASELINE / "score_metadata" / "e5a_rgb_metric_eligibility.csv", rows(BOOK / "wur_rgb_metric_reference.csv"))
    put(home / "e5a_wur_curvature_summary.json", dict(n=len(q), above_5mm=len(curves),
        all_median_mm=float(np.median(q)), curved_only_median_mm=float(np.median(q[q > 5])),
        maximum_mm=float(q.max()), above_1mm=int((q > 1).sum()), above_2mm=int((q > 2).sum()),
        inventory_plants=14, eligible_plants=len({k[0] for k in all_eligible}), rgb_scoreable=0,
        rgb_fixed_denominator=47, all_methods_common_n=len(common)))
    put(home / "unblind_completed.json", dict(at=now(), seal_sha256=sha(seal_path), reference_sha256=sha(
        BOOK / "wur_eligibility_and_manual_lengths.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "predict", "score"))
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--end", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "predict":
        predict(args.path, args.end, args.resume)
    else:
        score(args.path)
