"""Geometry-only radius estimation and cross-modality configuration."""
import numpy as np

from stage5_pcc_v4_centerline import (
    Axis, endpoint_band, interval_measure, native_spacing, roi_radius, section_profile, spans, station_grid,
)
from stage5_pcc_v4_treeqsm_adapter import run_day


def laser_input(path, cloud, config, quantile):
    axis = Axis(path)
    settings = config["support"]
    candidates, u = axis.crop(cloud, settings["roi_floor_mm"] * 4.)
    broad = np.asarray(cloud[candidates], dtype=float)
    radial = np.linalg.norm(broad - axis.curve(u), axis=1)
    r0 = float(np.quantile(radial, quantile)) if len(radial) else 0.
    selected = radial <= roi_radius(r0, settings)
    points, u = broad[selected], u[selected]
    return (axis, points, u, np.zeros(len(points), dtype=np.uint16)), r0


def scaled(config, spec, r0, length, *, preserve_seedlings=False):
    kappa = max(1., r0 / spec["r_ref_mm"])
    support = {**config["support"], "minimum_camera_sectors": 0, "minimum_camera_point_fraction": 0.}
    if not preserve_seedlings or kappa > 1.:
        gap = max(spec["gap_base_mm"] * kappa, spec["gap_axis_fraction"] * length)
        support.update({key: value * kappa for key, value in spec["section_tolerance_per_kappa"].items()})
        support["max_gap_mm"] = gap
    for key in ("minimum_surface_sectors", "max_surface_empty_deg", "min_supported_fraction"):
        if key in spec:
            support[key] = spec[key]
    tree = {**config["treeqsm"], "max_axial_gap_mm": support["max_gap_mm"]}
    return {**config, "support": support, "treeqsm": tree}, kappa


def normalize_logs(folder):
    for log in folder.rglob("octave.log"):
        if not log.stat().st_size:
            log.write_text("Octave emitted no standard output or standard error. See selection.json.\n")


def measure(data, r0, config, folder, key, *, mst=False, skip_unsupported_tree=False):
    axis, points, u, bits = data
    settings = config["support"]
    tips = axis.points[[0, -1]]
    step = native_spacing(axis, points, u, bits, config) / axis.length
    band = endpoint_band(axis, points, bits, settings)
    grid = station_grid(step)
    actual_step = float(grid[0]) if len(grid) else 1.
    results = {}
    baseline_methods = ("independent_spline", "MST_sections") if mst else ("independent_spline",)
    for balanced, methods in ((False, baseline_methods), (True, ("azimuth_balanced_only", "PCC"))):
        sections = section_profile(axis, points, u, bits, grid, config, balanced, band)
        valid = np.array([row["status"] == "supported" for row in sections], dtype=bool)
        support = spans(grid, valid, [axis.length], config, band)
        for method in methods:
            result = dict(status="rejected", reason="insufficient_continuous_support",
                          support_fraction=support["support_fraction"], max_gap_mm=support["max_gap_mm"])
            if support["full"]:
                try:
                    result.update(interval_measure(method, grid, sections, support["indices"], [0., 1.],
                                                   tips, actual_step, config), status="full", reason="")
                except ValueError as error:
                    result["reason"] = str(error)
            results[method] = result
    gap = float(np.diff(np.r_[0., np.sort(u), 1.]).max()) * axis.length
    tree = (dict(status="insufficient_continuous_support", max_input_gap_mm=gap,
                 r0_mm=r0, fitter_status="skipped_frozen_axial_support_gate")
            if skip_unsupported_tree and gap > config["treeqsm"]["max_axial_gap_mm"]
            else run_day(folder, key, points, tips, r0, u, axis.length, config["treeqsm"]))
    if tree.get("exit_code", 0) != 0 or tree["status"] == "treeqsm_runtime_failure" or (
            tree.get("models") and all(record["status"] == "treeqsm_runtime_failure" for record in tree["models"])):
        raise RuntimeError(f"TreeQSM runtime failure: {folder}")
    results["TreeQSM"] = tree
    normalize_logs(folder)
    return results

