"""Evidence-weighted mature attachments and metric, free-end axial registration."""
from collections import defaultdict

import numpy as np

from ita_anchors import span_disagreement
from ita_registration import rigid_fit


def salience(node):
    score = np.clip(node["confidence"], 0., 1.)
    if "peak_prominence" not in node:
        return float(.35 + .4*score + .25*min(1., node.get("shell_support", 0)))
    if node.get("prediction_route") == "shell_first":
        return float(.24 + .27*score + .19*np.clip(node.get("peak_prominence", 0.), 0., 1.)
                     + .17*min(1., max(node.get("corner_checked_views", 0),
                                      node.get("fragment_views", 0))/6)
                     + .13*min(1., node.get("track_2d_support_sectors", 0)/3))
    return float(.24 + .27*score + .19*np.clip(node["peak_prominence"], 0., 1.)
                 + .17*min(1., node["corner_checked_views"]/6)
                 + .13*min(1., node["track_2d_support_sectors"]/3))


def supported_endpoint(node):
    return salience(node) >= .46 and (node.get("shell_support", 0) > 0
           or node.get("corner_checked_views", 0) >= 3 or node["confidence"] >= .46
           or (node.get("prediction_route") == "shell_first" and node.get("fragment_views", 0) >= 3
               and node.get("effective_modeling_views", 0) >= 3))


def original_weak(inside, lo, hi):
    support = min(salience(lo), salience(hi))
    return (supported_endpoint(lo) and supported_endpoint(hi)
            and all(salience(n) <= .81*support and salience(n) <= support-.09 for n in inside))


def attachment_features(scan):
    groups = defaultdict(list)
    for node in scan["nodes"]:
        groups[node["axis_order"], node["branch_id"]].append(node)
    features, axes = {}, {}
    for key, group in groups.items():
        group.sort(key=lambda n: (n["height"], n["id"]))
        anchors = [n for n in group if supported_endpoint(n)]
        axes[key] = anchors
        for n in group:
            below = next((m for m in reversed(anchors) if m["height"] < n["height"]), None)
            above = next((m for m in anchors if m["height"] > n["height"]), None)
            spans = tuple(float(np.linalg.norm(np.subtract(n["xyz"], m["xyz"]))) if m else None
                          for m in (below, above))
            features[n["id"]] = dict(salience=salience(n), spans=spans)
    return features, axes


def board_fit(a, b, offset):
    src, dst = (np.asarray(s["stem"]).reshape(-1, 3) for s in (a, b))
    if min(len(src), len(dst)) < 5:
        return None
    low = max(src[0, 2]+offset, dst[0, 2])
    high = min(src[-1, 2]+offset, dst[-1, 2])
    if high-low < max(7., .18*min(np.ptp(src[:, 2]), np.ptp(dst[:, 2]))):
        return None
    h = np.linspace(low, low+min(32., .47*(high-low)), 13)
    p, q = [np.column_stack([np.interp(h-dz, stem[:, 2], stem[:, i]) for i in (0, 1)])
            for stem, dz in ((src, offset), (dst, 0.))]
    r, t = np.eye(2), np.median(q-p, axis=0)
    if min(np.ptp(p, axis=0).max(), np.ptp(q, axis=0).max()) >= 1.5:
        rot, move = rigid_fit(p, q)
        if np.trace(rot) >= 1.65 and np.linalg.norm(move) <= 16.:
            r, t = rot, move
    rmse = float(np.sqrt(np.mean(np.sum((p@r.T+t-q)**2, axis=1))))
    if rmse > 2.5 or np.linalg.norm(t) > 17.:
        return None
    return r, t, rmse, float(high-low), float(h[-1])


def axial_search(a, b, elapsed, board=False):
    (fa, aa), (fb, ab) = attachment_features(a), attachment_features(b)
    left, right = [g.get((0, "main"), []) for g in (aa, ab)]
    neutral = dict(converged=False, anchor_pairs=[], shift_mm=0., slope=0., pivot_height_mm=0.,
                   fit_scale_mm=None, supported_pairs=0, objective_gap=None, yaw_deg=None,
                   reason="insufficient_mature_anchors")
    if min(len(left), len(right)) < 2:
        return neutral
    p, q = [np.asarray([n["xyz"] for n in group]) for group in (left, right)]
    z, h = [np.asarray([n["height"] for n in group]) for group in (left, right)]
    az, bz = [np.asarray([n["azimuth"] if n["azimuth"] is not None else np.nan for n in group])
              for group in (left, right)]
    i, j = np.indices((len(left), len(right))).reshape(2, -1)
    delta = h[j]-z[i]
    pivot = float(z[0]+.40*(z[-1]-z[0]))
    tol = float(np.clip(2.1+.11*elapsed+.12*np.median(np.r_[np.diff(z), np.diff(h)]), 2.6, 7.5))
    sal = np.array([min(fa[left[u]["id"]]["salience"], fb[right[v]["id"]]["salience"])
                    for u, v in zip(i, j)])
    shape = np.array([span_disagreement(fa[left[u]["id"]]["spans"],
                                         fb[right[v]["id"]]["spans"], 2.) for u,v in zip(i,j)])
    relative_angles = (bz[j]-az[i]+180.)%360.-180.
    prev = []
    for k, (u, v) in enumerate(zip(i, j)):
        ids = np.flatnonzero((i[:k] < u) & (j[:k] < v))
        a_chord = np.linalg.norm(p[u]-p[i[ids]], axis=1)
        b_chord = np.linalg.norm(q[v]-q[j[ids]], axis=1)
        ratio = np.abs(np.log((b_chord+2.)/(a_chord+2.)))
        turn = np.nan_to_num(np.abs((relative_angles[k]-relative_angles[ids]+180.)%360.-180.)/180.)
        skips = (u-i[ids]-1)+(v-j[ids]-1)
        prev.append((ids, .57*ratio+.28*turn+.035*skips))
    solutions = {}
    slopes = (0., .05, .12, min(.32, .018*elapsed))
    for slope in sorted(set(min(v, .018*elapsed) for v in slopes)):
        residual_offset = delta-slope*np.maximum(0., z[i]-pivot)
        shifts = np.unique(np.round(residual_offset*2)/2)
        if board:
            shifts = np.unique(np.r_[0., shifts[np.abs(shifts) <= 4.], np.arange(-4., 4.1, .5)])
        for shift in shifts:
            fit = board_fit(a, b, shift) if board else None
            if board and fit is None:
                continue
            residual = np.abs(residual_offset-shift)
            gain = .95*sal-.10-.52*residual/tol-.13*shape
            if board:
                r, t, _, _, mature = fit
                xy = np.linalg.norm(p[i, :2]@r.T+t-q[j, :2], axis=1)
                gain -= .12*np.minimum(4., xy/5.)
                gain[(z[i]+shift > mature+max(5., tol)) | (xy > 13.)] = -np.inf
            opt, link = gain.copy(), np.full(len(gain), -1, int)
            for k in np.flatnonzero(gain > 0):
                ids, cost = prev[k]
                if len(ids):
                    values = opt[ids]-cost
                    best = int(np.argmax(values))
                    if values[best] > 0:
                        opt[k] += values[best]
                        link[k] = ids[best]
            end = int(np.argmax(opt))
            value = float(opt[end]-.30*slope-(.024*abs(shift) if board else 0.))
            path = []
            while end >= 0 and gain[end] > 0:
                path.append(end)
                end = link[end]
            path.reverse()
            if len(path) < 2 or np.ptp(z[i[path]]) < max(4., tol):
                continue
            key = tuple(path)
            trial = (value, float(shift), float(slope), residual[path], fit)
            if key not in solutions or trial[0] > solutions[key][0]:
                solutions[key] = trial
    if not solutions:
        return dict(neutral, reason="no_coherent_chain")
    path, (value, shift, slope, residual, fit) = max(solutions.items(), key=lambda rec: rec[1][0])
    competitors = [v[0] for other, v in solutions.items()
                   if abs(v[1]-shift) > max(2.5, .65*tol)
                   and len(set(path)&set(other)) < min(len(path), len(other))]
    margin = value-max(competitors, default=0.)
    angles = relative_angles[list(path)]
    angles = angles[np.isfinite(angles)]
    yaw = None
    if len(angles) >= 2:
        phasor = np.mean(np.exp(1j*np.deg2rad(angles)))
        if abs(phasor) >= .72:
            yaw = float(np.rad2deg(np.angle(phasor)))
    good = bool(margin >= (.075 if board else .13) and np.median(residual) <= .66*tol
                and (len(path) >= 3 or board or yaw is not None))
    result = dict(neutral, converged=good, reason="coherent_chain" if good else "competing_or_weak_chains",
                  anchor_pairs=[[left[i[k]]["id"], right[j[k]]["id"]] for k in path],
                  shift_mm=shift, slope=slope, pivot_height_mm=pivot, fit_scale_mm=tol,
                  supported_pairs=len(path), objective=value, objective_gap=margin, yaw_deg=yaw,
                  median_residual_mm=float(np.median(residual)))
    if fit is not None:
        r, t, rmse, overlap, mature = fit
        result.update(rotation_xy=r.tolist(), translation_xy_mm=t.tolist(), overlap_mm=overlap,
                      mature_stop_mm=mature, stem_rmse_mm=rmse,
                      yaw_deg=float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))))
        result["pivot_height_mm"] = max(pivot, mature-shift, float(z[i[path[-1]]]))
        extension = max(0., b["top"]-a["top"]-shift)
        result["slope"] = min(.32, .018*elapsed, extension/max(1., a["top"]-result["pivot_height_mm"]))
    return result


def is_relative_weak(inside, lo, hi):
    if not 1 <= len(inside) <= 2:
        return False
    if original_weak(inside,lo,hi):
        return True
    if not all(supported_endpoint(n) for n in (lo,hi)):
        return False
    # The additive salience floor compresses ratios between weak and strong nodes.
    # Two independent detector fields must agree when the original ratio rejects.
    thresholds = dict(peak_prominence=.62,corner_checked_views=.55,track_2d_support_sectors=.55)
    def weak(n):
        votes=0
        for feature,ratio in thresholds.items():
            support=min(lo.get(feature,0),hi.get(feature,0))
            if support>0 and n.get(feature,0)<=ratio*support:
                votes+=1
        return votes>=2 and salience(n)<=min(salience(lo),salience(hi))-.035
    return all(weak(n) for n in inside)

def board_alignment(a, b, elapsed):
    """Qualify the board from the basal stem, with optional lower-node refinement."""
    fits = {float(shift): fit for shift in np.arange(-4., 4.1, .5)
            if (fit := board_fit(a, b, shift)) is not None}
    if not fits:
        return None, None
    trial = axial_search(a, b, elapsed, board=True)
    if trial["converged"]:
        return trial, trial
    shift = 0. if 0. in fits else min(fits, key=lambda z: (fits[z][2], abs(z), z))
    r, t, rmse, overlap, mature = fits[shift]
    pivot = mature-shift
    extension = max(0., b["top"]-a["top"]-shift)
    fit = dict(converged=True, reason="physical_board_without_decisive_nodes",
               anchor_pairs=[], supported_pairs=0, shift_mm=shift,
               slope=min(.32, .018*elapsed, extension/max(1., a["top"]-pivot)),
               pivot_height_mm=pivot, fit_scale_mm=None, objective_gap=None,
               yaw_deg=float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))),
               rotation_xy=r.tolist(), translation_xy_mm=t.tolist(), overlap_mm=overlap,
               mature_stop_mm=mature, stem_rmse_mm=rmse)
    return fit, trial
