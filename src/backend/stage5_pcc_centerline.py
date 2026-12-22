"""Local-axis sections and endpoint-constrained PCC measurements in millimetres."""

from dataclasses import replace
from math import ceil, floor

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from stage5_pcc_synthetic import Prototype, curve_fit, spline_basis


class Axis:
    def __init__(self, points):
        points = np.asarray(points, dtype=float)
        nonzero = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]
        points = points[nonzero]
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        if len(distance) < 2 or not np.isfinite(distance).all():
            raise ValueError("invalid_axis")
        self.points = points
        self.length = float(distance[-1])
        self.curve = PchipInterpolator(distance / self.length, points, axis=0)
        self.grid = np.linspace(0., 1., max(3, ceil(self.length / .15) + 1))
        self.tree = cKDTree(self.curve(self.grid))

    def locate(self, points):
        indices = self.tree.query(points)[1]
        u = self.grid[indices]
        original = self.curve(u)
        tangent = self.curve.derivative()(u)
        norm = np.linalg.norm(tangent, axis=-1)
        forward = np.einsum("ij,ij->i", points - original, tangent)
        shift = np.divide(forward, norm**2, out=np.zeros_like(forward), where=norm > 1e-9)
        refined = np.clip(u + shift, 0., 1.)
        return refined, np.linalg.norm(points - self.curve(refined), axis=1)

    def internode(self, tips):
        u, offset = self.locate(tips)
        if max(offset) > 2.5 or abs(u[1] - u[0]) * self.length < .50:
            raise ValueError("invalid_axis")
        interior = self.grid[(self.grid > min(u)) & (self.grid < max(u))]
        # Preserve the frozen lower-to-upper endpoint order even on reflected boards.
        samples = np.linspace(u[0], u[1], max(3, ceil(len(interior)/5)+2))[1:-1]
        return Axis(np.vstack((tips[0], self.curve(samples), tips[1])))

    def crop(self, points, radius):
        lo = self.points.min(axis=0) - radius
        hi = self.points.max(axis=0) + radius
        index = np.flatnonzero(((points >= lo) & (points <= hi)).all(axis=1))
        u, radial = self.locate(points[index])
        t0, t1 = self.curve.derivative()([0., 1.])
        after = (points[index] - self.points[0]) @ t0 >= -.15 * np.linalg.norm(t0)
        before = (points[index] - self.points[-1]) @ t1 <= .15 * np.linalg.norm(t1)
        keep = (radial <= radius) & ((u > 0.) | after) & ((u < 1.) | before)
        return index[keep], u[keep]


def camera_counts(bits):
    bits = np.asarray(bits, dtype=np.uint16)
    return ((bits[:, None] >> np.arange(8, dtype=np.uint16)) & 1).sum(axis=1)


def native_spacing(axis, points, u, bits, config):
    observed = camera_counts(bits) >= config["support"]["minimum_camera_sectors"]
    good = points[observed]
    minimum = config["support"]["axial_probe_grid_mm"]
    if len(good) < 3:
        return minimum
    distance = cKDTree(good).query(good, k=2)[0][:, 1]
    estimates = [minimum, float(np.median(distance))]
    if "axial_occupancy_quantile" in config["scale"]:
        axial_bins = np.unique(np.floor(u[observed] * axis.length / minimum))
        gaps = np.diff(axial_bins) * minimum
        within_support = gaps[gaps <= config["support"]["max_gap_mm"]]
        if len(within_support):
            estimates.append(float(np.quantile(within_support, config["scale"]["axial_occupancy_quantile"])))
    return max(estimates)


def section_profile(axis, points, u, observed, grid, config, balanced):
    support = config["support"]
    result = []
    for station in grid:
        center = axis.curve(station)
        tangent = axis.curve.derivative()(station)
        tangent /= max(np.linalg.norm(tangent), 1e-12)
        normal = np.cross(tangent, np.eye(3)[np.argmin(np.abs(tangent))])
        normal /= max(np.linalg.norm(normal), 1e-12)
        coordinates = np.stack((normal, np.cross(tangent, normal)), axis=1)
        nearby = np.flatnonzero(abs(u - station) * axis.length <= 1.8 * support["axial_half_width_mm"])
        delta = points[nearby] - center
        selected = nearby[np.abs(delta @ tangent) <= support["axial_half_width_mm"]]
        ring = (points[selected] - center) @ coordinates
        camera_sites = observed[selected]
        camera_union = int(np.bitwise_or.reduce(camera_sites, initial=0)).bit_count()
        confirmed = camera_counts(camera_sites) >= support["minimum_camera_sectors"]
        row = dict(u=float(station), axis_mm=float(station * axis.length), n=len(ring),
                   camera_sectors=camera_union, camera_confirmed_points=int(confirmed.sum()),
                   camera_point_fraction=float(confirmed.mean()) if len(ring) else 0.,
                   status="insufficient_points", center_mm=None)
        result.append(row)
        if len(ring) < support["minimum_points"]:
            continue
        if camera_union < support["minimum_camera_sectors"] or confirmed.mean() < support["minimum_camera_point_fraction"]:
            row["status"] = "insufficient_camera_support"
            continue

        fit = np.r_[0., 0., np.clip(np.median(np.linalg.norm(ring, axis=1)), *support["radius_mm"])]

        def residual(value):
            return np.linalg.norm(ring - value[:2], axis=1) - value[2]

        def angles(value):
            offset = ring - value[:2]
            return np.arctan2(offset[:, 1], offset[:, 0]) % (2 * np.pi)

        bound = support["max_center_offset_mm"]
        low, high = support["radius_mm"]
        for _ in range(2):
            sector = np.minimum((angles(fit) * support["sectors"]/(2*np.pi)).astype(int), support["sectors"]-1)
            occupancy = np.bincount(sector, minlength=support["sectors"])
            weights = np.sqrt(occupancy[occupancy > 0].mean() / occupancy[sector]) if balanced else np.ones(len(ring))
            solution = least_squares(lambda value: weights * residual(value), fit,
                                     bounds=([-bound, -bound, low], [bound, bound, high]),
                                     loss="soft_l1", f_scale=support["max_fit_median_residual_mm"] / 2., max_nfev=50)
            fit = solution.x
        azimuths = np.sort(angles(fit))
        sectors = np.count_nonzero(np.histogram(azimuths, support["sectors"], (0., 2*np.pi))[0])
        gap_deg = float(np.rad2deg(np.diff(np.r_[azimuths, azimuths[0] + 2*np.pi]).max()))
        error = float(np.median(np.abs(residual(fit))))
        shift = float(np.linalg.norm(fit[:2]))
        row.update(point_sectors=int(sectors), point_empty_deg=gap_deg, median_residual_mm=error,
                   center_shift_mm=shift, radius_mm=float(fit[2]))
        if sectors < support["minimum_surface_sectors"] or gap_deg > support["max_surface_empty_deg"]:
            row["status"] = "insufficient_point_azimuth"
        elif error > support["max_fit_median_residual_mm"] or shift > bound or not solution.success:
            row["status"] = "unstable_section_center"
        else:
            row.update(status="supported", center_mm=(center + coordinates @ fit[:2]).tolist())
    return result


def station_grid(relative_step):
    return np.linspace(0., 1., max(2, floor(1. / relative_step) + 1))[1:-1]


def spans(grid, valid, lengths, config):
    indices = np.flatnonzero(valid)
    pieces = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    support = config["support"]
    gaps = np.diff(np.r_[0., grid[indices], 1.]) * max(lengths)
    fraction = len(indices) / max(1, len(grid))
    full = len(indices) >= support["minimum_local_stations"] and (
        fraction >= support["min_supported_fraction"] and gaps.max() <= support["max_gap_mm"]
    )
    ranges = [[float(grid[run[0]]), float(grid[run[-1]])] for run in pieces if len(run)]
    return dict(full=full, support_fraction=fraction, max_gap_mm=float(gaps.max()),
                indices=indices, runs=pieces, supported_intervals=ranges)


def mst(centers, endpoints, u, allowed_u):
    points = np.vstack((endpoints, centers))
    location = np.r_[0., 1., u]
    tree = minimum_spanning_tree(cdist(points, points))
    distances, previous = shortest_path(tree, indices=0, directed=False, return_predecessors=True)
    i, jumps = 1, []
    while i != 0 and previous[i] >= 0:
        j = previous[i]
        jumps.append(location[i] - location[j])
        i = j
    if not jumps or i != 0 or min(jumps) <= 0. or max(jumps) > allowed_u:
        raise ValueError("mst_axial_shortcut")
    return float(distances[1]), dict(max_u_jump=max(jumps))


def measure(method, u, centers, tips, n_spans, station_step, config):
    chord = float(np.linalg.norm(tips[1] - tips[0]))
    numerics = config["numerical_tolerance"]
    if method == "MST_sections":
        arc, extra = mst(centers, tips, u, numerics["maximum_mst_skipped_u_steps"] * station_step)
    else:
        opts = replace(Prototype(), spline_pieces=n_spans, smoothing=config["scale"]["smoothing"])
        arc, coeff = curve_fit(u, centers, tips, opts)
        knots, _ = spline_basis(n_spans)
        curve = BSpline(knots, coeff, 3)
        check_u = np.linspace(0., 1., 513)
        velocity = curve.derivative()(check_u)
        speed = np.linalg.norm(velocity, axis=1)
        error = abs(arc - simpson(speed, x=check_u))
        endpoint_error = np.linalg.norm(curve([0., 1.]) - tips, axis=1).max()
        if error > numerics["quadrature_mm"] or endpoint_error > numerics["identity_mm"]:
            raise ValueError("numerical_inconsistency")
        acceleration = curve.derivative(2)(check_u)
        curvature = np.linalg.norm(np.cross(velocity, acceleration), axis=1) / np.maximum(speed**3, 1e-12)
        extra = dict(control_points_mm=coeff, knot_intervals=n_spans, quadrature_difference_mm=error,
                     endpoint_error_mm=float(endpoint_error), curvature_p50_per_mm=float(np.median(curvature)))
    if not np.isfinite(arc) or arc < chord - numerics["identity_mm"]:
        raise ValueError("numerical_inconsistency")
    return dict(S_mm=arc, D_mm=chord, Q_mm=arc-chord, endpoints_mm=tips.tolist(), **extra)


def interval_measure(method, grid, sections, indices, span, tips, step, config):
    u = grid[indices]
    centers = np.array([sections[i]["center_mm"] for i in indices])
    span_length = span[1] - span[0]
    if span != [0., 1.]:
        tips = centers[[0, -1]]
        centers, u = centers[1:-1], u[1:-1]
    multiplier = config["scale"]["knot_spacing_station_multiplier"]
    n_spans = max(1, floor(span_length / (step * multiplier)))
    return measure(method, (u - span[0])/span_length, centers, tips, n_spans, step/span_length, config)


def evaluate_pair(inputs, config):
    profiles, outputs = {}, {}
    steps = [native_spacing(axis, points, u, bits, config) / axis.length for axis, points, u, bits in inputs]
    for method in ("independent_spline", "azimuth_balanced_only", "MST_sections", "PCC"):
        common = method == "PCC"
        chosen = [max(steps)] * 2 if common else steps
        balanced = method in ("azimuth_balanced_only", "PCC")
        profiles[method] = []
        for (axis, points, u, bits), step in zip(inputs, chosen):
            grid = station_grid(step)
            actual_step = float(grid[0]) if len(grid) else 1.
            section = section_profile(axis, points, u, bits, grid, config, balanced)
            profiles[method].append((grid, section, actual_step))
        lengths = [item[0].length for item in inputs]
        valid = [np.array([item["status"] == "supported" for item in profile], dtype=bool)
                 for _, profile, _ in profiles[method]]
        masks = [valid[0] & valid[1]] * 2 if common else valid
        totals = [spans(grid, mask, lengths if common else [length], config)
                  for (grid, _, _), mask, length in zip(profiles[method], masks, lengths)]
        output = dict(status="rejected", reason="insufficient_continuous_support", daily=[],
                      native_spacing_mm=[x*y for x,y in zip(steps, lengths)],
                      supported_intervals=[item["supported_intervals"] for item in totals],
                      max_gap_mm=[item["max_gap_mm"] for item in totals])
        outputs[method] = output
        indices = [item["indices"] for item in totals]
        interval = [0., 1.]
        status = "full"
        if not all(item["full"] for item in totals):
            if not common:
                continue
            run = max(totals[0]["runs"], key=len)
            if len(run) < config["support"]["minimum_local_stations"]:
                continue
            interval = profiles[method][0][0][run[[0, -1]]].tolist()
            if np.diff(interval)[0] * min(lengths) < config["support"]["minimum_local_span_mm"]:
                continue
            indices, status = [run, run], "local_only"
        try:
            daily = [interval_measure(method, grid, sections, ids, interval, values[0].points[[0, -1]],
                                      step, config)
                     for (grid, sections, step), ids, values in zip(profiles[method], indices, inputs)]
        except ValueError as error:
            output["reason"] = str(error)
            continue
        delta = {key: daily[1][key] - daily[0][key] for key in ("S_mm", "D_mm", "Q_mm")}
        if abs(delta["Q_mm"] - delta["S_mm"] + delta["D_mm"]) > config["numerical_tolerance"]["identity_mm"]:
            raise ValueError("numerical_inconsistency")
        output.update(status=status, reason="", u_interval=interval, daily=daily, delta=delta)
    return profiles, outputs
