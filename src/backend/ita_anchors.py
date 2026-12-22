"""Attachment salience and relative-axis alignment from undivided anchor spans."""
from collections import defaultdict

import numpy as np


def is_anchor(node):
    return node.get("shell_support", 0) > 0 or node["confidence"] >= .40


def is_weak(node):
    return node.get("shell_support", 0) == 0 and node["confidence"] < .22


def supported_endpoint(node):
    # Permit a surface-supported endpoint with substantial multiview evidence.
    return is_anchor(node) or (node["confidence"] >= .30 and node["views"] >= 18)


def attachment_features(scan):
    """Describe every node by evidence and its two closest salient landmarks on the axis."""
    groups = defaultdict(list)
    for node in scan["nodes"]:
        groups[node["axis_order"], node["branch_id"]].append(node)
    features, axes = {}, {}
    for axis, members in groups.items():
        members.sort(key=lambda n: (n["height"], n["id"]))
        salient = [n for n in members if is_anchor(n)]
        view_scale = max(1., np.quantile([n["views"] for n in (salient or members)], .75))
        axes[axis] = salient
        for n in members:
            confidence = float(np.clip(n["confidence"], 0, 1))
            views = min(1., n["views"] / view_scale)
            shells = n.get("shell_support", 0)
            base = .45 + .22 * np.clip((confidence - .10) / .34, 0., 1.) + .07 * views
            support = max(1. - np.exp(-shells / 1.20), np.clip((confidence - .32) / .32, 0., 1.))
            strength = base + (1. - base) * support
            lo = next((m for m in reversed(salient) if m["height"] < n["height"]), None)
            hi = next((m for m in salient if m["height"] > n["height"]), None)
            spans = tuple(abs(n["height"] - x["height"]) if x else None for x in (lo, hi))
            features[n["id"]] = dict(salience=float(strength), spans=spans)
    return features, axes


def span_disagreement(pair_s, pair_t, buffer):
    terms = [abs(np.log((s + buffer) / (t + buffer))) for s, t in zip(pair_s, pair_t)
             if s is not None and t is not None]
    if all(x is not None for x in (*pair_s, *pair_t)):
        terms.append(.5 * abs(np.log((pair_s[0] + buffer) / (pair_s[1] + buffer)) -
                              np.log((pair_t[0] + buffer) / (pair_t[1] + buffer))))
    return min(1., float(np.mean(terms))) if terms else 0.


def salient_axis_alignment(a, b, frame, features_a, features_b, axes_a, axes_b):
    """Find a monotone landmark sequence with free ends and bounded axial extension.

    Only landmark pairs contribute to the offset fit. The transition compares the full
    inter-anchor span and chord even when intermediate candidates are absent or spurious.
    """
    src = axes_a.get((0, "main"), [])
    dst = axes_b.get((0, "main"), [])
    empty = dict(shift_mm=0., slope=0., pivot_height_mm=0., fit_scale_mm=None,
                 supported_pairs=0, objective_gap=None, ambiguous=True, converged=False,
                 salient_source=len(src), salient_target=len(dst), anchor_pairs=[])
    if min(len(src), len(dst)) < 2:
        return empty
    zs, zt = [np.array([n["height"] for n in nodes]) for nodes in (src, dst)]
    hs, ht = zs - a["top"], zt - b["top"]
    elapsed = frame["days"]
    typical = float(np.median(np.r_[np.diff(zs), np.diff(zt)]))
    # Basal/terminal anchors can disappear. The shift is reported at the median source anchor.
    pivot = float(np.median(zs))
    fit_scale = float(np.clip(2. + .27 * typical + .16 * elapsed, 3.5, 9.))
    noise = .40 * fit_scale
    x = zs - pivot
    delta = ht[None, :] - hs[:, None]
    ii, jj = np.indices(delta.shape)
    ii, jj = ii.ravel(), jj.ravel()
    h, xx = delta.ravel(), x[ii]
    weights = np.array([min(features_a[src[i]["id"]]["salience"], features_b[dst[j]["id"]]["salience"])
                        for i, j in zip(ii, jj)])
    shape = np.array([span_disagreement(features_a[src[i]["id"]]["spans"],
                                       features_b[dst[j]["id"]]["spans"], noise) for i, j in zip(ii, jj)])
    reward = .83 * weights**2 - .12 - .16 * shape
    slope_limit = min(.18, .017 * elapsed) if frame.get("gap_relocation") else 0.

    xyz_s, xyz_t = [np.array([n["xyz"] for n in nodes]) for nodes in (src, dst)]
    az_s, az_t = [np.array([n["azimuth"] if n["azimuth"] is not None else np.nan for n in nodes])
                  for nodes in (src, dst)]
    # Compare chords between actual anchors. These do not depend on the intervening raw edge count.
    previous = []
    for k, (i, j) in enumerate(zip(ii, jj)):
        ids = np.flatnonzero((ii[:k] < i) & (jj[:k] < j))
        u, v = ii[ids], jj[ids]
        span_s, span_t = zs[i] - zs[u], zt[j] - zt[v]
        chord_s = np.linalg.norm(xyz_s[i] - xyz_s[u], axis=1)
        chord_t = np.linalg.norm(xyz_t[j] - xyz_t[v], axis=1)
        turn = np.abs((az_s[i] - az_s[u] - az_t[j] + az_t[v] + 180.) % 360 - 180.) / 180.
        turn = np.where(np.isfinite(turn), turn, 0.)
        previous.append((ids, span_s, span_t, chord_s, chord_t, turn))

    def fit(shift, slope, transitions):
        residual = np.abs(h - shift - slope * xx)
        gain = reward - .46 * residual / fit_scale
        opt, back = gain.copy(), np.full(len(gain), -1, dtype=int)
        for k, (ids, penalty) in enumerate(transitions):
            if gain[k] <= 0 or not len(ids):
                continue
            values = opt[ids] - penalty
            idx = int(np.argmax(values))
            if values[idx] > 0.:
                opt[k] += values[idx]
                back[k] = ids[idx]
        k = int(np.argmax(opt))
        value = float(opt[k] - .20 * max(0., shift - noise) / fit_scale)
        path = []
        while k != -1:
            path.append(k)
            k = back[k]
        return value, float(shift), float(slope), list(reversed(path)), residual

    def transition_cost(slope):
        def penalty(q, r):
            return np.minimum(1.4, np.abs(np.log((r + noise) / ((1. + slope) * q + noise))))
        return [(ids, .19 * penalty(gs, gt) + .13 * penalty(cs, ct) + .22 * turns)
                for ids, gs, gt, cs, ct, turns in previous]

    fits = []
    for slope in np.unique(np.linspace(0., slope_limit, 4)):
        transitions = transition_cost(slope)
        shifts = h - slope * xx
        step = fit_scale / 4.
        centers = np.unique(np.r_[0., step * np.round(shifts / step)])
        votes = [np.maximum(0., reward - .46 * np.abs(shifts - c) / fit_scale).sum() for c in centers]
        for center in np.r_[centers[np.argsort(-np.asarray(votes), kind="stable")[:14]], 0.]:
            item = fit(center, slope, transitions)
            path = item[3]
            if len(path) >= 2:
                refined = float(np.median(shifts[path]))
                fits.append(fit(refined, slope, transitions))
    fits = [r for r in fits if len(r[3]) >= 2]
    if not fits:
        return empty
    value, shift, slope, path, residual = max(
        fits, key=lambda r: (r[0], len(r[3]), -abs(r[1]), -r[2]))
    competitor = max((r[0] for r in fits if abs(r[1] - shift) >= fit_scale or
                      len(set(r[3]) & set(path)) * 2 < min(len(r[3]), len(path))), default=0.)
    gap = value - competitor
    typical_error = float(np.median(residual[path]))
    converged = len(path) >= min(3, len(src), len(dst)) and typical_error <= fit_scale * .65
    return dict(empty, shift_mm=shift, slope=slope, pivot_height_mm=pivot, fit_scale_mm=fit_scale,
                supported_pairs=len(path), median_anchor_residual_mm=typical_error,
                objective_gap=float(gap), ambiguous=bool(not converged or gap < .14 * np.mean(weights[path])),
                converged=bool(converged),
                anchor_pairs=[[src[ii[k]]["id"], dst[jj[k]]["id"]] for k in path])
