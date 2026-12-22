"""Run preregistered BFS development windows from frozen prediction inputs."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import struct

import numpy as np
from plyfile import PlyData

from run_bfs_phase2_v7 import paths
from stage5_pcc_b2_projection_probe import project
from stage5_pcc_bfs_preflight import ROOT, digest
from stage5_pcc_v4_centerline import Axis, camera_counts, evaluate_pair, roi_radius


def load(path):
    return json.loads(path.read_bytes())


def dump(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def rows_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_save(path, rows, fields=()):
    keys = dict.fromkeys([*fields, *(key for row in rows for key in row)])
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def b1_view_map(day, scan, hashes):
    pose_path, cal_path = (ROOT / scan[key] for key in ("poses", "calibration"))
    poses = {row["image"]: np.array(row["world_to_camera"])
             for row in load(pose_path)["images"] if row["split"] == "modeling"}
    cal = load(cal_path)
    rotation, shift = np.array(cal["rotation"]), np.array(cal["translation_mm"])
    scale = cal["scale_mm_per_sfm_unit"]
    positions = {}
    for file in sorted(paths(day[5:])["mvs"].glob("depth*.dmap")):
        with file.open("rb") as stream:
            if stream.read(2) != b"DR":
                raise ValueError(f"Invalid OpenMVS depth header {file}")
            stream.seek(28)
            size, = struct.unpack("<H", stream.read(2))
            image = Path(stream.read(size).decode()).name
            count, view_id = struct.unpack("<II", stream.read(8))
        if int(file.stem.removeprefix("depth")) != view_id or not count or view_id in positions:
            raise ValueError(f"Unexpected OpenMVS view ID {file}")
        if image not in poses:
            continue
        pose = poses[image]
        xyz = -pose[:, :3].T @ pose[:, 3]
        positions[view_id] = (image, scale * (rotation @ xyz) + shift)
        stat = file.stat()
        hashes[str(file.relative_to(ROOT))] = dict(header_id=view_id, image=image,
                                                  bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    return positions


def azimuth_bit(position):
    theta = np.arctan2(position[1], position[0]) % (2 * np.pi)
    return 1 << min(7, int(np.rad2deg(theta)/45.))


def b1_support(scan, vertex, day, crops, hashes):
    mapping = b1_view_map(day, scan, hashes)
    for sample, (axis, _, index, _) in crops.items():
        tips = axis.points[[0, -1]]
        by_view = {identifier: azimuth_bit(position-tips.mean(axis=0))
                   for identifier, (_, position) in mapping.items()}
        bits, unknown = np.zeros(len(index), dtype=np.uint16), set()
        for i, (ids, weights) in enumerate(zip(vertex["view_indices"][index], vertex["view_weights"][index])):
            if len(ids) != len(weights):
                raise ValueError("OpenMVS indices and weights differ in length")
            for key, weight in zip(ids, weights):
                if weight > 0:
                    bits[i] |= by_view.get(int(key), 0)
                    if key not in by_view:
                        unknown.add(int(key))
        yield sample, bits, dict(sample=sample, date=day, provenance="OpenMVS_positive_fusion_weight",
                                 mapped_modeling_views=len(mapping), unmapped_crop_view_ids=sorted(unknown))


def b2_support(daily, day, crops, hashes):
    cloud = daily["B2", day]
    summary_path = (ROOT / cloud["surface"]).with_name("surface_summary.json")
    metric = (ROOT / daily["B1", day]["surface"]).parent
    initial = metric / "initialization.npz"
    metadata = load(summary_path)
    path = Path(metadata["render_source"]).resolve() / "modeling_renders"
    path.relative_to(ROOT / "results/13")
    files = sorted(path.glob("*.npz"))
    if not files:
        raise ValueError(f"No frozen modeling render cache {day}")

    def hash_input(path):
        hashes[str(path.relative_to(ROOT))] = digest(path)

    for source in (summary_path, initial):
        hash_input(source)
    with np.load(initial) as data:
        origin = data["center_mm"]
    points = np.concatenate([values[1] for values in crops.values()]) - origin
    support = np.zeros((len(files), len(points)), dtype=bool)
    camera = np.empty((len(files), 3))
    for i, render in enumerate(files):
        training = metric / "training_views" / render.name
        for source in (training, render):
            hash_input(source)
        with np.load(training) as data:
            pose = data["view"]
        camera[i] = -pose[:3, :3].T @ pose[:3, 3] + origin
        support[i] = project(points, np.zeros(3), training, render, metadata["min_alpha"])[0]
    start = 0
    for sample, (axis, roi, _, _) in crops.items():
        size = len(roi)
        bits = np.zeros(size, dtype=np.uint16)
        for i, position in enumerate(camera):
            bits[support[i, start:start + size]] |= azimuth_bit(position - axis.points.mean(axis=0))
        start += size
        yield sample, bits, dict(sample=sample, date=day, provenance="frozen_B2_alpha_mask_depth_replay",
                                 mapped_modeling_views=len(files), unmapped_crop_view_ids=[])


def inputs(samples, daily, graphs, config, manifest):
    grouped = defaultdict(dict)
    for row in samples:
        for side in (1, 2):
            date = row["date_from" if side == 1 else "date_to"]
            tips = np.array([json.loads(row[f"{end}_t{side}_xyz_mm"]) for end in ("lower", "upper")])
            grouped[row["branch"], date][row["sample"]] = tips
    measured, audit, hashes, rejected = defaultdict(dict), [], {}, {}
    for (branch, day), rows in grouped.items():
        scan = daily[branch, day]
        branch_graph = graphs[branch]["scans"][day]
        for relative in (scan["surface"], scan["calibration"], scan["poses"], scan["sections"]):
            if relative not in hashes:
                actual = digest(ROOT / relative)
                if actual != manifest["files_sha256"][relative]:
                    raise ValueError(f"Input digest mismatch: {relative}")
                hashes[relative] = actual
        vertex = PlyData.read(ROOT / scan["surface"])["vertex"].data
        points = np.column_stack([vertex[name] for name in "xyz"])
        sign = branch_graph["board_plant_side_z_sign"]
        base_axis = Axis(branch_graph["stem"])
        with (ROOT / scan["sections"]).open(newline="") as f:
            prior = np.array([[float(r[k]) for k in ("x", "y", "height_mm", "radius_mm")]
                              for r in csv.DictReader(f) if r["radius_mm"] and float(r["radius_mm"]) > 0])
        if not len(prior) or not np.isfinite(prior).all():
            raise ValueError(f"Invalid frozen radius profile: {scan['sections']}")
        prior_u = base_axis.locate(prior[:, :3])[0]
        knots, labels = np.unique(prior_u, return_inverse=True)
        radii = np.array([np.median(prior[labels == i, 3]) for i in range(len(knots))])
        crops = {}
        for sample, tips in rows.items():
            try:
                if not np.isin(sign, (-1, 1)) or np.any(tips[:, 2] * sign <= 0.):
                    raise ValueError("board_side_invalid")
                axis = base_axis.internode(tips, (knots, radii))
                local = lambda station: roi_radius(axis.radius_prior(station), config["support"])
                index, u = axis.crop(points, float(local(np.linspace(0., 1., 33)).max()), local)
                crops[sample] = axis, points[index].astype(float), index, u
            except ValueError as error:
                rejected[sample] = str(error)
        if not crops:
            continue
        support = b1_support(scan, vertex, day, crops, hashes) if branch == "B1" else b2_support(daily, day, crops, hashes)
        for sample, bits, info in support:
            axis, roi, _, u = crops[sample]
            info.update(branch=branch, pts=len(roi), points_two_camera_sectors=int((camera_counts(bits) >= 2).sum()),
                        axis_length_mm=axis.length, observed_z_sign=sign,
                        radius_source=scan["sections"], local_r0_mm=axis.radius_prior([0., .5, 1.]).tolist(),
                        endpoint_to_initial_axis_mm=base_axis.locate(axis.points[[0,-1]])[1].tolist(),
                        left_1mm_points=int(np.sum(u*axis.length <= 1.)),
                        right_1mm_points=int(np.sum((1-u)*axis.length <= 1.)))
            audit.append(info)
            measured[sample][day] = axis, roi, u, bits
    return measured, audit, hashes, rejected


def collect(preflight, config, expand):
    with (preflight / "bfs_chord_baseline.csv").open(encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows, missing = [], []
    windows = sorted({(row["date_from"], row["date_to"]) for row in all_rows}) if expand else config["windows"]
    for pair in windows:
        for branch in ("B1", "B2"):
            options = sorted((row for row in all_rows if [row["date_from"], row["date_to"]] == list(pair)
                              and row["branch"] == branch and row["status"] == "chord_computed"),
                             key=lambda row: row["persistent_internode_id"])
            if not options:
                missing.append(dict(branch=branch, date_from=pair[0], date_to=pair[1], reason="no_adjacent_ITA_prediction"))
            rows.extend(options if expand else options[:1])
    for row in rows:
        row["sample"] = f"{row['branch']}:{row['date_from']}:{row['date_to']}:{row['persistent_internode_id']}"
    return rows, missing


def frozen_inputs(preflight):
    manifest = load(preflight / "bfs_input_manifest.json")
    contract = load(ROOT / manifest["identity_contract"])
    graphs = {branch: load(ROOT / contract["downstream_handoff"][branch]["16"]["candidates_frozen.json"]["path"])
              for branch in ("B1", "B2")}
    manifest_inputs = {}
    for branch in ("B1", "B2"):
        record = contract["downstream_handoff"][branch]["16"]["candidates_frozen.json"]
        if digest(ROOT / record["path"]) != record["sha256"]:
            raise ValueError("Frozen graph digest mismatch")
        manifest_inputs[record["path"]] = record["sha256"]
    daily = {(row["branch"], row["date"]): row for row in manifest["scans"]}
    return daily, graphs, manifest, manifest_inputs


def process(preflight, configuration, selected, missing, out, *, scope="BFS development prediction only"):
    config = load(configuration)
    if digest(preflight / "bfs_input_manifest.json") != config["input_sha256"][
            "实验/logs/20261206_stage5_pcc_formal_v1/preflight_replay/bfs_input_manifest.json"]:
        raise ValueError("Frozen input manifest changed")
    daily, graphs, manifest, manifest_inputs = frozen_inputs(preflight)
    measured, audit, hashes, rejected = inputs(selected, daily, graphs, config, manifest)
    out.mkdir(parents=True, exist_ok=False)
    sections, centerlines, diffs, index = [], [], [], []
    for i, row in enumerate(selected):
        tag = {key: row[key] for key in ("sample", "branch", "date_from", "date_to", "persistent_internode_id")}
        dt = int(row["dt_days"])
        diffs.append({**tag, "method": "endpoints_chord", "status": "full", "dt_days": dt,
                      "delta_D_mm": float(row["delta_D_mm"]),
                      "delta_D_mm_per_day": float(row["delta_D_mm_per_day"])})
        matrices = measured[row["sample"]]
        dates = [row["date_from"], row["date_to"]]
        if len(matrices) != 2:
            for method in ("independent_spline", "azimuth_balanced_only", "MST_sections", "PCC"):
                diffs.append({**tag, "method": method, "status": "rejected", "reason": rejected[row["sample"]]})
            continue
        values = [matrices[day] for day in dates]
        for day, (axis, pts, u, bits) in zip(dates, values):
            name = f"sample_{i:03d}_{day}.npz"
            np.savez_compressed(out / name, surface_mm=pts, endpoints_mm=axis.points[[0, -1]], u=u,
                                camera_bits=bits, axis_points=axis.points, r0_mm=axis.radius_prior(.5))
            index.append({**tag, "date": day, "file": name, "sha256": digest(out / name)})
        profiles, output = evaluate_pair(values, config)
        for method, data in profiles.items():
            for day, (_, profile, spacing) in zip(dates, data):
                sections.extend({**tag, "method": method, "date": day, "normalized_spacing": spacing, **rec}
                                for rec in profile)
        for method, result in output.items():
            status = {key: val for key, val in result.items() if key not in ("daily", "delta")}
            delta = result.get("delta", {})
            diffs.append({**tag, "method": method, "dt_days": dt, **status,
                          **{f"delta_{key}": val for key, val in delta.items()},
                          **{f"delta_{key}_per_day": val/dt for key, val in delta.items()}})
            centerlines.extend({**tag, "method": method, "date": day, "u_interval": status["u_interval"], **line}
                               for day, line in zip(dates, result["daily"]))
    csv_save(out / "sections.csv", sections)
    csv_save(out / "centerlines.csv", centerlines,
             ("sample", "branch", "date_from", "date_to", "persistent_internode_id", "method", "date",
              "u_interval", "S_mm", "D_mm", "Q_mm", "endpoints_mm", "control_points_mm", "knot_intervals",
              "quadrature_difference_mm", "endpoint_error_mm", "curvature_p50_per_mm"))
    csv_save(out / "growth_differences.csv", diffs)
    dump(out / "pilot_input_audit.json", dict(
        scope=scope, selected=selected, no_prediction=missing,
        input_sha256={**manifest_inputs, **hashes},
        preregistration_sha256=digest(configuration), input_preflight_sha256={
            filename: digest(preflight / filename)
            for filename in ("bfs_input_manifest.json", "bfs_chord_baseline.csv")
        }, surface_observations=audit, treeqsm_inputs=index))
    totals = Counter((r["method"], r["status"]) for r in diffs)
    print(dict(totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preflight", type=Path)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--expand", action="store_true")
    args = parser.parse_args()
    selected, missing = collect(args.preflight, load(args.configuration), args.expand)
    expected = {"B1": 27, "B2": 28} if args.expand else {"B1": 2, "B2": 3}
    if Counter(row["branch"] for row in selected) != expected:
        raise ValueError(f"Unexpected BFS pair counts; expected {expected}")
    process(args.preflight, args.configuration, selected, missing, args.output)
    with (args.preflight / "bfs_chord_baseline.csv").open() as f:
        excluded = [r for r in csv.DictReader(f) if r["status"] == "non_adjacent_edge"]
    if len(excluded) != 1:
        raise ValueError("The non-adjacent diagnostic denominator has changed")
    csv_save(args.output / "non_adjacent_edge_diagnostic.csv", excluded)


if __name__ == "__main__":
    main()
