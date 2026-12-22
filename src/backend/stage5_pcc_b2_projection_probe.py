"""Audit camera-depth support in a single frozen BFS prediction pair."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData

from stage5_pcc_bfs_preflight import ROOT, digest


def project(roi, origin, training, render, alpha):
    with np.load(training) as data, np.load(render) as prediction:
        view, intrinsics, mask = data["view"], data["intrinsics"], data["mask"]
        depth, opacity = prediction["z_mm"], prediction["alpha"]
        if mask.shape != depth.shape or mask.shape != opacity.shape:
            raise ValueError("Training and rendering pixel grids disagree")
        camera_xyz = roi @ view[:3, :3].T + view[:3, 3]
        ids = np.flatnonzero(camera_xyz[:, 2] > 0)
        pixel = camera_xyz[ids] @ intrinsics.T
        x, y = np.rint(pixel[:, :2] / pixel[:, 2:]).astype(int).T
        inside = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
        ids, x, y = ids[inside], x[inside], y[inside]
        observed = (mask[y, x] & (opacity[y, x] >= alpha) & (depth[y, x] > 0) &
                    (np.abs(depth[y, x] - camera_xyz[ids, 2]) < 1.75))
        accepted = np.zeros(len(roi), dtype=bool)
        accepted[ids[observed]] = True
        position = -view[:3, :3].T @ view[:3, 3] - origin
    angle = np.arctan2(position[1], position[0]) % (2 * np.pi)
    sector = int(np.floor(np.rad2deg(angle) / 45))
    return accepted, sector


def inspect_day(surface, metric_dir, tips):
    summary = surface.with_name("surface_summary.json")
    meta = json.loads(summary.read_text(encoding="utf-8"))
    render_dir = Path(meta["render_source"]).resolve() / "modeling_renders"
    render_dir.relative_to(ROOT / "results/13")
    renders = sorted(render_dir.glob("*.npz"))
    if len(renders) < 8:
        raise ValueError("Fewer than eight usable render cache filenames")
    renders = [renders[i] for i in np.linspace(0, len(renders) - 1, 8, dtype=int)]
    initial = metric_dir / "initialization.npz"
    with np.load(initial) as data:
        offset = data["center_mm"]
    vertex = PlyData.read(surface)["vertex"].data
    points = np.column_stack([vertex[key] for key in "xyz"])
    chord = tips[1] - tips[0]
    delta = points - tips[0]
    u = delta @ chord / (chord @ chord)
    radius = np.linalg.norm(delta - u[:, None] * chord, axis=1)
    near = (u >= 0) & (u <= 1) & (radius <= 3.)
    roi, stations = points[near] - offset, u[near]
    verified = {str(path.relative_to(ROOT)): digest(path) for path in (surface, summary, initial)}
    support, sectors, camera_rows = [], [], []
    for path in renders:
        training = metric_dir / "training_views" / path.name
        verified.update({str(item.relative_to(ROOT)): digest(item) for item in (path, training)})
        hits, sector = project(roi, tips.mean(axis=0) - offset, training, path, meta["min_alpha"])
        camera_rows.append(dict(cache_name=path.name, camera_azimuth_bin=sector, agreeing_roi_vertices=int(hits.sum())))
        support.append(hits)
        sectors.append(sector)
    support = np.asarray(support)
    distinct = np.zeros(len(roi), dtype=int)
    for sector in set(sectors):
        distinct += support[np.array(sectors) == sector].any(axis=0)
    counts = []
    for index in range(8):
        bin_ids = np.minimum((stations * 8).astype(int), 7) == index
        counts.append(dict(u_from=index/8, u_to=(index+1)/8, vertices=int(bin_ids.sum()),
                           vertices_two_camera_bins=int((bin_ids & (distinct >= 2)).sum())))
    return dict(near_chord_vertices=len(roi), vertices_with_view_count=dict(Counter(map(int, support.sum(axis=0)))),
                vertices_two_camera_bins=int((distinct >= 2).sum()), camera_checks=camera_rows,
                u_bins=counts, files_sha256=verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.input / "bfs_input_manifest.json").read_text(encoding="utf-8"))
    daily = {(row["branch"], row["date"]): row for row in manifest["scans"]}
    with (args.input / "bfs_chord_baseline.csv").open(encoding="utf-8", newline="") as stream:
        pair = next(row for row in csv.DictReader(stream)
                    if row["branch"] == "B2" and row["status"] == "chord_computed")
    dates = [pair["date_from"], pair["date_to"]]
    days = {}
    for index, day in enumerate(dates, 1):
        geometry = daily["B2", day]
        metric = (ROOT / daily["B1", day]["surface"]).parent
        tips = np.array([json.loads(pair[f"{label}_t{index}_xyz_mm"]) for label in ("lower", "upper")])
        days[day] = inspect_day(ROOT / geometry["surface"], metric, tips)
        expected = manifest["files_sha256"][geometry["surface"]]
        if days[day]["files_sha256"][geometry["surface"]] != expected:
            raise ValueError("B2 surface disagrees with preflight manifest")
    value = dict(status="prediction_input_projection_probe", measurement_emitted=False,
                 scope="earliest_eligible_B2_prediction_pair", approximate_crop_mm=3.,
                 render_depth_tolerance_mm=1.75, board_plane_camera_azimuth_bin_deg=45,
                 point_support_is_same_source=True, reference_inputs_opened=0,
                 cache_provenance="hashed_at_probe_time_not_stage2_contract", dates=days,
                 persistent_internode_id=pair["persistent_internode_id"])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    print({day: (result["near_chord_vertices"], result["vertices_two_camera_bins"])
           for day, result in days.items()})


if __name__ == "__main__":
    main()
