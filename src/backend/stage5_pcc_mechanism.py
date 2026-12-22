"""Run development-only PCC geometry and ITA-to-PCC identity controls."""

import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from stage5_pcc_bfs_pilot import csv_save, dump, load
from stage5_pcc_bfs_preflight import digest
from stage5_pcc_centerline import Axis, evaluate_pair, measure
from stage5_pcc_synthetic import Prototype, sections, tube


def observed_input(points, tips, config):
    coarse = Prototype(stations=13, minimum_points=14, minimum_sectors=4)
    rows = sections(points, tips, coarse, balanced=True)
    guide = [row["center_mm"] for row in rows if row["supported"]]
    axis = Axis(np.vstack((tips[0], np.asarray(guide).reshape(-1, 3), tips[1])))
    indices, u = axis.crop(points, config["support"]["roi_radius_mm"])
    # Coordinate-only fixtures supply perfect visibility, apart from removals in the generator.
    return axis, points[indices], u, np.full(len(indices), 255, dtype=np.uint16)


def generate(setting, seed, options, extra):
    points, tips, truth = tube(*setting, seed, **options)
    rng = np.random.default_rng(seed+901)
    if extra == "variable_axial_density":
        levels = np.arange(len(points)) // 18
        sparse = (levels >= 56) & (levels <= 115) & (levels % 7 != 0)
        points = points[~sparse]
    elif extra == "elliptical_cross_sections":
        points[:, 1] *= 1.45
        points += rng.normal(0., .048, points.shape)
    elif extra == "coarse_pitch":
        points = points[(np.arange(len(points)) // 18) % 4 == 0]
    return points, tips, truth


def identity_route(run, scans, source_date, target_date, source_id):
    selected = [r for r in run["edges"] if r["date_from"] == source_date and r["date_to"] == target_date
                and r["source_edge"] == source_id and r["status"] == "matched"]
    if len(selected) != 1:
        return dict(eligible=False, route="identity_missing", selected=None)
    chosen = selected[0]["target_edge"]
    ends = [next(row for row in scans[d]["edges"] if row["id"] == identifier)
            for d, identifier in ((source_date, source_id), (target_date, chosen))]
    if any(edge["type"] != "adjacent" for edge in ends):
        return dict(eligible=False, route="not_direct_neighbors", selected=chosen)
    return dict(eligible=True, route="persistent_direct_prediction", selected=chosen)


def identity_controls():
    test = import_module("21_ita_synthetic_checks_v7_3")
    first, middle, last = "2025-01-01", "2025-01-05", "2025-01-10"
    heights = [8., 20., 32., 49., 62.]
    angles = [25., 162., 295., 79., 210.]
    source = test.build(heights, angles)
    next_scan = test.build([8., 20., 26., 32., 49., 62.], [25.,162.,230.,295.,79.,210.], weak=(2,))
    near = dict(dates=[first, middle], scans={first: source, middle: next_scan})
    raw = test.seq.sequence(near, "ITA-Full")
    neighbor = identity_route(raw, near["scans"], first, middle, "e1")
    neighbor.update(case="weak_neighbor", true_target="bypass:n1:n3",
                    expected_eligible=False)

    masked = test.seq.withhold_adjacent(source, "e2")
    replant = test.build(heights[1:], angles[1:], shift=-16., yaw=34., low=17., top=69.)
    recovery = dict(dates=[first, middle, last], scans={first: source, middle: masked, last: replant})
    complete = test.seq.sequence(recovery, "ITA-Full")
    absent = identity_route(complete, recovery["scans"], first, middle, "e2")
    absent.update(case="omission", true_target=None, expected_eligible=False)
    expected_pid = f"PE:{first}:e2"
    recovered = any(row["persistent_internode_id"] == expected_pid and row["edge"] == "e1"
                    and row["state"] == "recovered" for row in complete["edge_tracks"] if row["date"] == last)
    direct = test.seq.sequence(dict(dates=[first, middle], scans={first:source, middle:source}), "ITA-Full")
    same = identity_route(direct, {first:source, middle:source}, first, middle, "e2")
    same.update(case="correct_identity", true_target="e2", expected_eligible=True)
    return [neighbor, absent, dict(case="reappearance", selected="e1" if recovered else None,
                                   true_target="e1", recovered=recovered, eligible=False,
                                   expected_eligible=False, route="gap_recovery_outside_adjacent_date_measurement"),
            same]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = load(args.configuration)
    base = (32., .25)
    tasks = [
        ("zero_change", (base, base), {}, "", (7250, 7251)),
        ("extension", (base, (37., .25)), {}, "", (7252, 7253)),
        ("pure_bending", (base, (32., .8)), {}, "", (7254, 7255)),
        ("extension_and_bending", (base, (36., .8)), {}, "", (7256, 7257)),
        ("rigid_motion", (base, base), {"pose": True}, "", (7258, 7259)),
        ("nonuniform_azimuth", (base, base), {"angular_bias": True}, "", (7260, 7261)),
        ("partial_occlusion", (base, base), {"gap": (.36, .64)}, "", (7262, 7263)),
        ("severe_occlusion", (base, base), {"gap": (.11, .89)}, "", (7264, 7265)),
        ("nonuniform_axial_sampling", (base, base), {}, "variable_axial_density", (28106, 28107)),
        ("eccentric_shape_and_noise", (base, base), {}, "elliptical_cross_sections", (28108, 28109)),
        ("asymmetric_support", (base, base), {"gap": (.12, .45)}, "coarse_pitch", (28110, 28111)),
        ("extension_with_coarser_sampling", (base, (37., .25)), {}, "coarse_pitch", (28112, 28113)),
    ]
    summaries, section_rows, curves, comparisons = {}, [], [], []
    for name, settings, options, extra, seeds in tasks:
        inputs = [generate(settings[0], seeds[0], {}, ""), generate(settings[1], seeds[1], options, extra)]
        profiles, methods = evaluate_pair([observed_input(p, tips, cfg) for p, tips, _ in inputs], cfg)
        truth = [{f"{key}_mm": val for key, val in item[2].items()} for item in inputs]
        delta = {key: truth[1][key]-truth[0][key] for key in truth[0]}
        summaries[name] = dict(seeds=seeds, family=extra, parameters=dict(settings=settings, day2=options),
                               known_daily_mm=truth, known_delta_mm=delta, methods=methods)
        for method, result in methods.items():
            status = result["status"]
            row = dict(scenario=name, method=method, status=status, reason=result["reason"],
                       true_delta_S_mm=delta["S_mm"], true_delta_D_mm=delta["D_mm"], true_delta_Q_mm=delta["Q_mm"])
            if status == "full":
                estimated = result["delta"]
                row.update({f"delta_{key}": value for key, value in estimated.items()})
                row.update({f"signed_error_delta_{key}": value-delta[key] for key, value in estimated.items()})
                if abs(delta["S_mm"]) > 1e-7:
                    row["relative_delta_S_amplitude_error"] = estimated["S_mm"]/delta["S_mm"]-1.
            comparisons.append(row)
            for day, (grid, profile, spacing) in enumerate(profiles[method], 1):
                section_rows.extend(dict(scenario=name, method=method, day=day, normalized_spacing=spacing, **s)
                                    for s in profile)
            for day, curve in enumerate(result["daily"], 1):
                curves.append(dict(scenario=name, method=method, day=day, u_interval=result["u_interval"], **curve))

    ids = identity_controls()
    u = np.linspace(0., 1., 17)[1:-1]
    tips = np.array([[0., 0., 0.], [0., 0., 28.]])
    centers = np.c_[2*np.sin(np.pi*u), np.zeros(len(u)), 28*u]
    rot = Rotation.from_euler("xyz", [29., 12., 27.], degrees=True)
    shift = [17., 11., -5.]
    a = measure("PCC", u, centers, tips, 4, 1/16, cfg)
    b = measure("PCC", u, rot.apply(centers)+shift, rot.apply(tips)+shift, 4, 1/16, cfg)
    numerical = abs(a["S_mm"]-b["S_mm"])
    bending = next(r for r in comparisons if r["scenario"] == "pure_bending" and r["method"] == "PCC")
    partial = summaries["partial_occlusion"]["methods"]["PCC"]
    severe = summaries["severe_occlusion"]["methods"]["PCC"]
    controls = dict(rigid_integral_difference_mm=numerical,
                    rigid_integral_pass=numerical <= cfg["numerical_tolerance"]["rigid_mm"],
                    pure_bending_pass=bending["true_delta_D_mm"] < 0 and bending["status"] == "full"
                    and abs(bending["signed_error_delta_S_mm"]) <= cfg["numerical_tolerance"]["synthesis_development_mm"],
                    partial_occlusion_pass=partial["status"] == "local_only",
                    severe_occlusion_pass=severe["status"] == "rejected")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    csv_save(out / "mechanism_results.csv", comparisons)
    csv_save(out / "sections.csv", section_rows)
    csv_save(out / "centerlines.csv", curves)
    dump(out / "mechanism_development.json", dict(scope="coordinate_development", formal_E6=False,
                                                preregistration_sha256=digest(args.configuration),
                                                controls=controls, identity_controls=ids, scenarios=summaries))
    print(controls)
    print([(row["scenario"], row["status"]) for row in comparisons if row["method"] == "PCC"])


if __name__ == "__main__":
    main()
