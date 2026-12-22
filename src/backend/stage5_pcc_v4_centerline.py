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

    def internode(self, tips, radius_positions=None):
        u, offset = self.locate(tips)
        if max(offset) > 2.5 or abs(u[1] - u[0]) * self.length < .50:
            raise ValueError("invalid_axis")
        interior = self.grid[(self.grid > min(u)) & (self.grid < max(u))]
        # Preserve the frozen lower-to-upper endpoint order even on reflected boards.
        samples = np.linspace(u[0], u[1], max(3, ceil(len(interior)/5)+2))[1:-1]
        axis = Axis(np.vstack((tips[0], self.curve(samples), tips[1])))
        if radius_positions is not None:
            stations = np.linspace(0., 1., 33)
            positions = self.locate(axis.curve(stations))[0]
            app_u, app_radius = radius_positions
            axis.radius_prior = lambda query: np.interp(query, stations, np.interp(positions, app_u, app_radius))
        return axis

    def crop(self, points, radius, local_radius=None):
        lo = self.points.min(axis=0) - radius
        hi = self.points.max(axis=0) + radius
        index = np.flatnonzero(((points >= lo) & (points <= hi)).all(axis=1))
        u, radial = self.locate(points[index])
        t0, t1 = self.curve.derivative()([0., 1.])
        after = (points[index] - self.points[0]) @ t0 >= -.15 * np.linalg.norm(t0)
        before = (points[index] - self.points[-1]) @ t1 <= .15 * np.linalg.norm(t1)
        threshold = radius if local_radius is None else local_radius(u)
        keep = (radial <= threshold) & ((u > 0.) | after) & ((u < 1.) | before)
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


def roi_radius(r0, settings):
    return np.maximum(settings["roi_floor_mm"], settings["roi_r0_multiplier"] * r0)


def local_radius(axis, station, radius, settings):
    if hasattr(axis, "radius_prior"):
        return float(axis.radius_prior(station))
    return float(np.quantile(radius, settings["synthetic_r0_quantile"])) if len(radius) else None


def endpoint_band(axis, positions, bits, settings):
    radii = np.linalg.norm(positions - axis.curve(axis.locate(positions)[0]), axis=1)
    observed = camera_counts(bits) >= settings["minimum_camera_sectors"]
    r0 = [local_radius(axis, tip, radii[observed], settings) for tip in (0., 1.)]
    bands = [min(settings["endpoint_transition_max_mm"], settings["endpoint_transition_r0_multiplier"] * r)
             / axis.length if r is not None else 0. for r in r0]
    return bands[0], 1. - bands[1]


def section_profile(axis, points, u, observed, grid, config, balanced, band):
    settings = config["support"]
    profiles = []
    confirmed_points = camera_counts(observed) >= settings["minimum_camera_sectors"]
    for station, center, tangent in zip(grid, axis.curve(grid), axis.curve.derivative()(grid)):
        tangent /= max(np.linalg.norm(tangent), 1e-12)
        normal = np.cross(tangent, np.eye(3)[np.argmin(np.abs(tangent))])
        normal /= max(np.linalg.norm(normal), 1e-12)
        plane = np.stack((normal, np.cross(tangent, normal)), axis=1)
        nearby = np.flatnonzero(abs(u - station) * axis.length <= 1.8 * settings["axial_half_width_mm"])
        delta = points[nearby] - center
        selected = nearby[np.abs(delta @ tangent) <= settings["axial_half_width_mm"]]
        ring = (points[selected] - center) @ plane
        radius = np.linalg.norm(ring, axis=1)
        confirmed = confirmed_points[selected]
        r0 = local_radius(axis, station, radius[confirmed], settings)
        row = dict(u=float(station), axis_mm=float(station * axis.length), n=len(ring), r0_mm=r0,
                   endpoint_transition=not band[0] <= station <= band[1], status="insufficient_points", center_mm=None)
        profiles.append(row)
        if r0 is None or r0 <= 0. or len(ring) < settings["minimum_points"]:
            continue

        low, high = settings["shell_band_r0"]
        shell_mask = (low * r0 <= radius) & (radius <= high * r0)
        confirmed_shell = shell_mask & confirmed
        camera_content = int(np.bitwise_or.reduce(observed[selected][confirmed_shell], initial=0)).bit_count()
        fraction = confirmed_shell.sum() / max(1, shell_mask.sum())
        row.update(shell_points=int(shell_mask.sum()), camera_confirmed_points=int(confirmed_shell.sum()),
                   camera_sectors=camera_content, camera_point_fraction=float(fraction))
        if shell_mask.sum() < settings["minimum_points"]:
            continue
        if camera_content < settings["minimum_camera_sectors"] or fraction < settings["minimum_camera_point_fraction"]:
            row["status"] = "insufficient_camera_support"
            continue
        shell = ring[confirmed_shell]
        angles = np.arctan2(shell[:, 1], shell[:, 0]) % (2 * np.pi)
        bins = (angles * settings["sectors"] / (2 * np.pi)).astype(int) % settings["sectors"]
        groups = [np.flatnonzero(bins == sector) for sector in range(settings["sectors"])]
        groups = [ids for ids in groups if len(ids) >= settings["min_sector_shell_points"]]
        group_angles, group_radius, representatives = [], [], []
        for ids in groups:
            angle = float(np.angle(np.mean(np.exp(1j * angles[ids]))) % (2 * np.pi))
            r = float(np.median(np.linalg.norm(shell[ids], axis=1)))
            group_angles.append(angle)
            group_radius.append(r)
            representatives.append([r * np.cos(angle), r * np.sin(angle)])
        wrapped = np.sort(group_angles)
        gap_deg = float(np.degrees(np.diff(np.r_[wrapped, wrapped[0] + 2*np.pi]).max())) if len(groups) else 360.
        row.update(point_sectors=len(groups), point_empty_deg=gap_deg,
                   sector_shell_points=[len(ids) for ids in groups])
        if len(groups) < settings["minimum_surface_sectors"] or gap_deg > settings["max_surface_empty_deg"]:
            row["status"] = "insufficient_point_azimuth"
            continue

        scale = settings["fit_loss_soft_l1_mm"]
        excess = np.maximum(0., np.asarray(group_radius) - np.median(group_radius)) / scale
        influence = np.power(1. + excess**2, -.25)
        bound = settings["max_center_offset_mm"]
        low = settings["radius_min_mm"]
        high = max(settings["radius_upper_floor_mm"], settings["radius_upper_r0_multiplier"] * r0)
        initial = np.array([0., 0., np.clip(r0, low, high)])
        damping = np.array([settings["center_soft_prior_weight"]] * 2 + [settings["radius_soft_prior_weight"]])

        def fit_shell(draw, initial):
            group_sizes = np.array([len(ids) for ids in draw])
            weight = influence / np.sqrt(group_sizes) if balanced else np.ones(len(draw))
            sample, weights = shell[np.concatenate(draw)], np.repeat(weight, group_sizes)

            def residual(value):
                err = np.linalg.norm(sample - value[:2], axis=1) - value[2]
                return np.r_[weights * err, damping * (value - np.array([0., 0., r0]))]

            return least_squares(residual, initial, loss="soft_l1", f_scale=scale,
                                 bounds=([-bound, -bound, low], [bound, bound, high]), max_nfev=30)

        fit = fit_shell(groups, initial)
        x = fit.x
        offset = float(np.linalg.norm(x[:2]))
        sector_residual = float(np.median(np.abs(np.linalg.norm(np.asarray(representatives) - x[:2], axis=1) - x[2])))
        radial_full = np.linalg.norm(ring - x[:2], axis=1)
        radial_mad = float(np.median(np.abs(radial_full - np.median(radial_full))))
        row.update(volume_radial_MAD_mm=radial_mad, sector_residual_mm=sector_residual,
                   center_shift_mm=offset, radius_mm=float(x[2]))
        rng = np.random.default_rng(settings["bootstrap_seed"])
        draws = ([rng.choice(ids, size=(len(ids) + 1) // 2, replace=False) for ids in groups]
                 for _ in range(settings["bootstrap_half_samples"]))
        shifts = [float(np.linalg.norm(fit_shell(draw, x).x[:2] - x[:2])) for draw in draws]
        stability = float(np.quantile(shifts, settings["bootstrap_quantile"]))
        row["center_bootstrap_mm"] = stability
        if (not fit.success or sector_residual > settings["max_sector_residual_mm"] or offset > bound
                or stability > settings["max_center_bootstrap_mm"]):
            row["status"] = "unstable_section_center"
        else:
            row.update(status="supported", center_mm=(center + plane @ x[:2]).tolist())
    return profiles


def station_grid(relative_step):
    return np.linspace(0., 1., max(2, floor(1. / relative_step) + 1))[1:-1]


def spans(grid, valid, lengths, config, band):
    settings = config["support"]
    middle = (band[0] <= grid) & (grid <= band[1])
    interior = np.flatnonzero(valid & middle)
    indices = np.flatnonzero(valid)
    pieces = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    gaps = np.diff(np.r_[band[0], grid[interior], band[1]]) * max(lengths)
    fraction = len(interior) / max(1, middle.sum())
    full = len(indices) >= 2 and len(interior) >= min(settings["minimum_local_stations"], middle.sum()) and (
        fraction >= settings["min_supported_fraction"] and gaps.max() <= settings["max_gap_mm"]
    )
    ranges = [[float(grid[run[0]]), float(grid[run[-1]])] for run in pieces if len(run)]
    return dict(full=bool(full), support_fraction=float(fraction), max_gap_mm=float(gaps.max()),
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
    bands = [endpoint_band(axis, points, bits, config["support"]) for axis, points, _, bits in inputs]
    lengths = [item[0].length for item in inputs]
    cache = {}
    for method in ("independent_spline", "azimuth_balanced_only", "MST_sections", "PCC"):
        common = method == "PCC"
        chosen = [max(steps)] * 2 if common else steps
        balanced = method in ("azimuth_balanced_only", "PCC")
        profiles[method] = []
        for day, ((axis, points, u, bits), step) in enumerate(zip(inputs, chosen)):
            grid = station_grid(step)
            actual_step = float(grid[0]) if len(grid) else 1.
            key = day, actual_step, balanced
            if key not in cache:
                cache[key] = section_profile(axis, points, u, bits, grid, config, balanced, bands[day])
            section = cache[key]
            profiles[method].append((grid, section, actual_step))
        valid = [np.array([item["status"] == "supported" for item in profile], dtype=bool)
                 for _, profile, _ in profiles[method]]
        masks = [valid[0] & valid[1]] * 2 if common else valid
        domains = [(min(b[0] for b in bands), max(b[1] for b in bands))] * 2 if common else bands
        totals = [spans(grid, mask, lengths if common else [length], config, band)
                  for (grid, _, _), mask, length, band in zip(profiles[method], masks, lengths, domains)]
        output = dict(status="rejected", reason="insufficient_continuous_support", daily=[],
                      native_spacing_mm=[x*y for x,y in zip(steps, lengths)],
                      supported_intervals=[item["supported_intervals"] for item in totals],
                      max_gap_mm=[item["max_gap_mm"] for item in totals],
                      support_fraction=[item["support_fraction"] for item in totals],
                      assessed_u=domains)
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
            width = interval[1] - interval[0]
            if (width < config["support"]["min_local_u_fraction"]
                    or width * min(lengths) < config["support"]["minimum_local_span_mm"]):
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
