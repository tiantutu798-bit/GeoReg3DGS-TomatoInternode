"""Run a small, fixed-seed CPU check of PCC geometry and support logic."""

import argparse
from dataclasses import dataclass
from functools import cache
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Prototype:
    stations: int = 21
    sectors: int = 8
    minimum_sectors: int = 5
    minimum_points: int = 24
    minimum_local_sections: int = 5
    crop_radius_mm: float = 6.
    spline_pieces: int = 5
    smoothing: float = .04


def sections(points, endpoints, config, balanced):
    """Fit circles in planes normal to the endpoint chord of one date."""
    chord = endpoints[1] - endpoints[0]
    length = np.linalg.norm(chord)
    tangent = chord / length
    normal = np.cross(tangent, np.eye(3)[np.argmin(np.abs(tangent))])
    normal /= np.linalg.norm(normal)
    plane = np.stack([normal, np.cross(tangent, normal)], axis=1)
    displaced = points - endpoints[0]
    u = displaced @ tangent / length
    xy = displaced @ plane
    radial = np.linalg.norm(xy, axis=1)
    step = 1 / (config.stations + 1)
    result = []
    for station in np.arange(1, config.stations + 1) * step:
        picked = (np.abs(u - station) <= .58 * step) & (radial <= config.crop_radius_mm)
        ring = xy[picked]
        row = dict(u=float(station), count=int(len(ring)), sectors=0, supported=False,
                   center_mm=None, radius_mm=None, median_residual_mm=None)
        result.append(row)
        if len(ring) < config.minimum_points:
            continue

        fit = np.r_[ring.mean(axis=0), 1.]
        for _ in range(2):
            delta = ring - fit[:2]
            angle = np.arctan2(delta[:, 1], delta[:, 0]) % (2 * np.pi)
            bins = np.floor(angle / (2 * np.pi) * config.sectors).astype(int)
            counts = np.bincount(bins, minlength=config.sectors)
            weights = np.sqrt(counts[counts > 0].mean() / counts[bins]) if balanced else np.ones(len(ring))

            def residual(parameters):
                return np.linalg.norm(ring - parameters[:2], axis=1) - parameters[2]

            fit = least_squares(lambda x: weights * residual(x), fit, loss="soft_l1", f_scale=.10,
                                bounds=([-6., -6., .15], [6., 6., 4.]), max_nfev=50).x
        delta = ring - fit[:2]
        angles = np.sort(np.arctan2(delta[:, 1], delta[:, 0]) % (2 * np.pi))
        counts = np.histogram(angles, bins=config.sectors, range=(0, 2 * np.pi))[0]
        occupied = np.count_nonzero(counts)
        max_gap = np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()
        residual_mm = np.median(np.abs(residual(fit)))
        row.update(sectors=int(occupied), max_empty_angle_deg=float(np.rad2deg(max_gap)),
                   radius_mm=float(fit[2]), median_residual_mm=float(residual_mm))
        if occupied >= config.minimum_sectors and max_gap <= np.pi and residual_mm <= .25:
            row.update(supported=True, center_mm=(endpoints[0] + station * chord + plane @ fit[:2]).tolist())
    return result


def longest_run(supported):
    indices = np.flatnonzero(supported)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    return max(runs, key=len)


@cache
def spline_basis(pieces):
    knots = np.r_[np.zeros(3), np.linspace(0., 1., pieces + 1), np.ones(3)]
    count = len(knots) - 4
    return knots, BSpline(knots, np.eye(count), 3)


def curve_fit(u, centers, endpoints, config):
    """Fit endpoint-constrained cubic B-splines and integrate speed."""
    knots, basis = spline_basis(config.spline_pieces)
    coeff = np.empty((len(knots) - 4, 3))
    coeff[[0, -1]] = endpoints
    matrix = basis(u)
    smooth = np.diff(np.eye(len(coeff)), n=2, axis=0) * np.sqrt(config.smoothing)
    design = np.vstack((matrix, smooth))
    rhs = np.vstack((centers, np.zeros((len(smooth), 3)))) - design[:, [0, -1]] @ endpoints
    coeff[1:-1] = np.linalg.lstsq(design[:, 1:-1], rhs, rcond=None)[0]
    spline = BSpline(knots, coeff, 3)
    x, weight = np.polynomial.legendre.leggauss(12)
    edges = np.linspace(0., 1., config.spline_pieces + 1)
    mid, half = (edges[:-1] + edges[1:]) / 2, np.diff(edges) / 2
    speed = np.linalg.norm(spline.derivative()(mid[:, None] + half[:, None] * x), axis=2)
    return float((speed @ weight) @ half), coeff.tolist()


def mst_length(centers, endpoints):
    """Measure the endpoint path on the Euclidean MST of sectional centres."""
    points = np.vstack((endpoints, centers))
    tree = minimum_spanning_tree(cdist(points, points))
    return float(shortest_path(tree, directed=False, indices=0)[1])


def fit_pair(method, days, endpoints, config):
    support = [np.asarray([row["supported"] for row in day]) for day in days]
    shared = support[0] & support[1]
    if method == "PCC":
        support = [shared, shared]
    full = all(mask.all() for mask in support)
    if not full and (method != "PCC" or len(longest_run(shared)) < config.minimum_local_sections):
        return dict(status="rejected", reason="insufficient_continuous_support")
    lengths, controls = [], []
    for mask, day, tips in zip(support, days, endpoints):
        indices = longest_run(mask)
        u = np.array([day[index]["u"] for index in indices])
        centers = np.array([day[index]["center_mm"] for index in indices])
        if not full:
            tips = centers[[0, -1]]
            u = (u - u[0]) / (u[-1] - u[0])
        chord = float(np.linalg.norm(tips[1] - tips[0]))
        if method == "MST":
            arc = mst_length(centers, tips)
        else:
            arc, coeff = curve_fit(u, centers, tips, config)
            controls.append(coeff)
        if not np.isfinite(arc) or arc < chord - 1e-8:
            return dict(status="rejected", reason="invalid_curve_length")
        lengths.append(dict(S=arc, D=chord, Q=arc-chord, endpoints_mm=tips.tolist()))
    span = [0., 1.] if full else [days[0][i]["u"] for i in longest_run(shared)[[0, -1]]]
    return dict(status="full" if full else "local_only", u_range=span, days=lengths,
                delta={k: lengths[1][k] - lengths[0][k] for k in ("S", "D", "Q")},
                control_points_mm=controls)


def tube(length, bend, seed, angular_bias=False, gap=None, pose=False):
    """Generate noisy circular tube samples with analytic centreline length."""
    rng = np.random.default_rng(seed)
    u = np.repeat(np.linspace(0., 1., 161), 18)
    angles = rng.uniform(0., 2 * np.pi, len(u))
    if angular_bias:
        biased = rng.random(len(u)) < .65
        angles[biased] = rng.normal(.3, .24, biased.sum())

    def center(t):
        if bend == 0:
            return np.column_stack((np.zeros_like(t), np.zeros_like(t), length * t))
        return (length / bend) * np.column_stack((2 * np.sin(bend * t / 2) ** 2,
                                                  np.zeros_like(t), np.sin(bend * t)))

    # A shared axial tube with independent radial noise and azimuth samples at each date.
    radial = 1.15 + rng.normal(0, .025, len(u))
    points = center(u) + radial[:, None] * np.column_stack((
        np.cos(angles) * np.cos(bend * u), np.sin(angles), -np.cos(angles) * np.sin(bend * u),
    ))
    endpoints = center(np.array([0., 1.]))
    if gap is not None:
        points = points[(u < gap[0]) | (u > gap[1])]
    if pose:
        transform = Rotation.from_euler("xyz", [22, -31, 35], degrees=True)
        translation = np.array([18., -24., 7.])
        points, endpoints = transform.apply(points) + translation, transform.apply(endpoints) + translation
    chord = length if bend == 0 else 2 * length * np.sin(bend / 2) / bend
    return points, endpoints, dict(S=length, D=float(chord), Q=float(length-chord))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = monotonic()
    config = Prototype()
    base = (32., .25)
    settings = {
        "zero_change": (base, {}),
        "extension": ((37., .25), {}),
        "pure_bending": ((32., .8), {}),
        "extension_and_bending": ((36., .8), {}),
        "rigid_motion": (base, {"pose": True}),
        "nonuniform_sampling": (base, {"angular_bias": True}),
        "partial_occlusion": (base, {"gap": (.36, .64)}),
        "heavy_occlusion": (base, {"gap": (.11, .89)}),
    }
    archive, section_rows = {}, []
    for i, (name, (setting, options)) in enumerate(settings.items()):
        seeds = [7250 + 2 * i, 7251 + 2 * i]
        inputs = [tube(*base, seeds[0]), tube(*setting, seeds[1], **options)]
        tips = [item[1] for item in inputs]
        truth = [item[2] for item in inputs]
        unbalanced, balanced = [list(sections(item[0], item[1], config, mode) for item in inputs)
                                for mode in (False, True)]
        for label, dates in (("unbalanced", unbalanced), ("balanced", balanced)):
            for day, rows in enumerate(dates, 1):
                section_rows.extend({"scenario": name, "day": day, "fit": label, **row} for row in rows)
        result = {
            "chord": dict(status="full", delta={"D": float(np.linalg.norm(tips[1][1] - tips[1][0]) -
                                                            np.linalg.norm(tips[0][1] - tips[0][0]))}),
            "MST": fit_pair("MST", unbalanced, tips, config),
            "independent_spline": fit_pair("independent_spline", unbalanced, tips, config),
            "azimuth_balanced_only": fit_pair("azimuth_balanced_only", balanced, tips, config),
            "PCC": fit_pair("PCC", balanced, tips, config),
        }
        delta_truth = {key: truth[1][key] - truth[0][key] for key in truth[0]}
        for measurement in result.values():
            if measurement["status"] == "full":
                measurement["signed_delta_error_mm"] = {k: v - delta_truth[k]
                                                       for k, v in measurement["delta"].items()}
        archive[name] = dict(seeds=seeds, known_mm=truth, true_delta_mm=delta_truth, methods=result)
    checks = {}
    for name, scenario in archive.items():
        pcc = scenario["methods"]["PCC"]
        expected = {"partial_occlusion": "local_only", "heavy_occlusion": "rejected"}.get(name, "full")
        checks[name] = pcc["status"] == expected
        if expected == "full" and checks[name]:
            checks[name] = all(abs(e) < .20 for e in pcc["signed_delta_error_mm"].values())
        if expected == "local_only" and checks[name]:
            lo, hi = pcc["u_range"]
            checks[name] = 0 < lo < hi < 1 and "signed_delta_error_mm" not in pcc
    checks["pure_bending_chord_shrinks"] = archive["pure_bending"]["methods"]["chord"]["delta"]["D"] < -.5
    checks["occlusion_blocks_full_length"] = all(
        archive[name]["methods"]["PCC"]["status"] != "full"
        for name in ("partial_occlusion", "heavy_occlusion")
    )
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    result = dict(status="development_synthetic_only", unit="mm", rig="fixed_identity_analytic_tube",
                  formal_e6=False, treeqsm="not_run", checks=checks, parameters=vars(config),
                  scenarios=archive, elapsed_s=monotonic() - started)
    with (output / "synthetic_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with (output / "sections.csv").open("x", encoding="utf-8", newline="") as stream:
        keys = dict.fromkeys(key for row in section_rows for key in row)
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(section_rows)
    print(json.dumps(dict(checks=checks, elapsed_s=result["elapsed_s"])))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
