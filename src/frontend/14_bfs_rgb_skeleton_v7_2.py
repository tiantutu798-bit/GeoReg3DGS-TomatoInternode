"""Extract proximal neck votes with the v5 upper-axil constraint."""
from importlib import import_module

import numpy as np

backend = import_module("14_bfs_rgb_skeleton")


def petiole_votes(distance, uv, heights, px_per_mm, radii, skeleton, origin):
    """Return insertion-height votes from the neck-exterior petiole ridge."""
    zy, zx = np.nonzero(skeleton)
    ridge = np.column_stack([zx, zy]) + origin
    votes = []
    for u, v, _, directions in backend.skeleton_junctions(skeleton, *origin):
        if len(directions) < 3:
            continue
        seed = np.array([u, v])
        ix = int(np.argmin(np.linalg.norm(uv - seed, axis=1)))
        lo, hi = max(0, ix - 5), min(len(uv) - 1, ix + 5)
        span = np.linalg.norm(uv[hi] - uv[lo])
        if span < 1 or px_per_mm[ix] <= 0:
            continue
        tangent = (uv[hi] - uv[lo]) / span
        h_per_px = (heights[hi] - heights[lo]) / span
        across = np.array([-tangent[1], tangent[0]])
        # The point-cloud radius is only a prior. Estimate the stem width from
        # nearby projected sections, where the opposite margin is unobstructed.
        radius_px = np.clip(radii[ix], .6, 2.25) * px_per_mm[ix]
        center = uv[ix]
        near = np.arange(max(0, ix - 11), min(len(uv), ix + 12))
        widths = backend.sample_distance(distance, uv[near])
        if np.any(widths >= .55 * radius_px):
            radius_px = np.clip(np.median(widths[widths >= .55 * radius_px]),
                                .65 * radius_px, 1.25 * radius_px)
        radius_px = max(2., radius_px)
        if np.linalg.norm(seed - center) > 1.15 * radius_px:
            continue
        rays = np.column_stack([np.cos(directions), np.sin(directions)])
        axial = rays @ tangent
        upper, lower = np.argmax(axial), np.argmin(axial)
        if axial[upper] < .62 or axial[lower] > -.62:
            continue
        others = np.delete(rays, [upper, lower], axis=0)
        outgoing = others[np.argmax(np.abs(others @ across))]
        side = np.sign(outgoing @ across)
        normal = across * side
        lateral = outgoing @ normal
        if lateral < .48:
            continue
        in_box = np.all(np.abs(ridge - seed) <= 7 * radius_px, axis=1)
        local = ridge[in_box]
        sx = (local - center) @ normal
        sy = (local - center) @ tangent
        seed_h = (seed - center) @ tangent
        slope0 = (outgoing @ tangent) / lateral
        seed_x = (seed - center) @ normal
        near_ray = np.abs(sy - seed_h - slope0 * (sx - seed_x)) <= .9 * radius_px
        strip = (sx >= 1.1 * radius_px) & (sx <= 2.3 * radius_px) & near_ray
        radii_px = backend.sample_distance(distance, local[strip]) if strip.any() else np.empty(0)
        thin = (radii_px >= 1.) & (radii_px <= 1.15 * radius_px)
        x, y = sx[strip][thin], sy[strip][thin]
        direct = False
        if len(x) >= 5 and np.ptp(x) >= .52 * radius_px:
            slope, intercept = np.polyfit(x, y, 1)
            residual = np.abs(y - slope * x - intercept)
            keep = residual <= max(1.25, .25 * radius_px)
            if keep.sum() >= 5 and np.ptp(x[keep]) >= .52 * radius_px:
                slope, intercept = np.polyfit(x[keep], y[keep], 1)
                outward = np.array([1., slope])
                oriented = outward @ [lateral, outgoing @ tangent] > 0
                # Backtrack from the fitted neck-exterior ridge (x > 0).
                s_pet = -np.median(x[keep]) * np.linalg.norm(outward)
                if oriented and s_pet < 0 and abs(intercept - seed_h) <= 3.5 * radius_px:
                    insert = intercept
                    direct = True
        if not direct:
            axial_up = outgoing @ tangent
            # Horizontal and declining branches need no upward-neck correction.
            neck = radius_px * (axial_up + .40) if axial_up > .05 else 0.
            backtrack = min(neck / lateral, 1.35 * radius_px, 1.8 / h_per_px)
            insert = seed_h - backtrack
            slope = slope0
        # Locate the upper axil where the petiole's upper margin exits the
        # stem margin. Require a foreground-to-background crossing and an
        # adjacent stem wall before using its axial position as an upper bound.
        axil_x = 1.10 * radius_px
        levels = insert + slope * axil_x + np.linspace(-.3, 2.3, 27) * radius_px
        line = center + axil_x * normal + levels[:, None] * tangent
        inside = backend.sample_distance(distance, line) > .4
        crossing = np.flatnonzero(inside[:-1] & ~inside[1:] & (levels[:-1] >= insert + slope * axil_x))
        axil_h = None
        if len(crossing):
            j = crossing[0]
            corner = (levels[j] + levels[j + 1]) / 2
            stem = center + .60 * radius_px * normal + corner * tangent
            if backend.sample_distance(distance, stem) > .4:
                axil_h = heights[ix] + corner * h_per_px
                if insert > corner:
                    continue
        height = heights[ix] + insert * h_per_px
        if heights[0] < height < heights[-1]:
            votes.append((float(height), float(slope), direct, axil_h, float(lateral), float(side)))
    return votes



if __name__ == "__main__":
    backend.main()
