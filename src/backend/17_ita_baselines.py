"""Run R0–R4 plus rigid surface registration and nonrigid local CPD adaptations."""
import time

import numpy as np
from scipy.spatial.distance import cdist

from ita_common import (BASELINES, EDGE_FIELDS, EXP, NODE_FIELDS, ancestors, angle_dist,
                        assignment, binary_solve, candidate_data, compatible, csv_write,
                        folder, init, node_constraints, pair_rows, parser, save, validate_pairs)
from ita_registration import coherent_drift, local_cloud, read_cloud, register_rigid, transform

REJECT = 1.
SPATIAL_GATE_MM = 8.


def adjacent_lengths(scan):
    result = {}
    for e in scan["edges"]:
        if e["type"] == "adjacent":
            result.setdefault((e["upper"], "in"), []).append(e["chord_mm"])
            result.setdefault((e["lower"], "out"), []).append(e["chord_mm"])
    return result


def position_cost(a, b, frame):
    """Shared positional evidence before applying any method-specific association logic."""
    x, y = [np.array([n["xyz"] for n in scan["nodes"]]).reshape(-1, 3) for scan in (a, b)]
    elapsed = frame["days"]
    if frame["position_alignment_reliable"]:
        mapped = transform(x, frame["rotation"], frame["translation_mm"])
        horizontal = cdist(mapped[:, :2], y[:, :2])
        z = y[:, 2][None, :] - mapped[:, 2][:, None]
        base = a["stem"][0][2] if len(a["stem"]) else 0.
        fraction = np.clip((x[:, 2] - base) / max(1., a["top"] - base), 0., 1.)
        crown_gain = max(0., b["top"] - a["top"])
        expected = min(crown_gain, 2. * elapsed) * fraction**3
        cost = .3 * horizontal / 8 + .7 * np.abs(z - expected[:, None]) / (4.25 + .45 * elapsed)
    else:
        relative_delta = (y[:, 2] - b["top"])[None, :] - (x[:, 2] - a["top"])[:, None]
        cost = np.abs(relative_delta) / (7. + 1.25 * elapsed)
    return cost


def internal_cost(a, b, frame, level, history=None):
    src, dst = a["nodes"], b["nodes"]
    cost = position_cost(a, b, frame)
    if level < 3:
        return cost
    left, right = adjacent_lengths(a), adjacent_lengths(b)
    angle_rotation = 0.
    if frame["position_alignment_reliable"]:
        r = np.asarray(frame["rotation"])
        angle_rotation = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    for i, s in enumerate(src):
        for j, t in enumerate(dst):
            if s["axis_order"] != t["axis_order"]:
                cost[i, j] = np.inf
                continue
            local = []
            for direction in ("in", "out"):
                ls, lt = left.get((s["id"], direction)), right.get((t["id"], direction))
                if ls and lt:
                    local.append(abs(np.log(np.median(lt) / np.median(ls))))
            az = (angle_dist(s["azimuth"] + angle_rotation, t["azimuth"])
                  if frame["position_alignment_reliable"] and None not in (s["azimuth"], t["azimuth"])
                  else None)
            p, q = (left.get((s["id"], d)) for d in ("in", "out"))
            r, u = (right.get((t["id"], d)) for d in ("in", "out"))
            if p and q and r and u:
                local.append(abs(np.log((np.median(q) / np.median(p)) / (np.median(u) / np.median(r)))))
            cost[i, j] = .90 * cost[i, j] + .22 * min(1.5, np.mean(local) if local else .35)
            if az is not None:
                cost[i, j] += .13 * az
            if level >= 4:
                quality = min(s["confidence"], t["confidence"], 1.)
                coverage = min(s["views"], t["views"], 24) / 24
                cost[i, j] = cost[i, j] * (1.06 - .15 * quality - .11 * coverage) + .13 * (1 - quality)
                if history and s["id"] in history:
                    previous = history[s["id"]]
                    memberships = [abs(np.log(np.median(right[(t["id"], d)]) / length))
                                   for d, length in previous.items() if (t["id"], d) in right]
                    if memberships:
                        cost[i, j] += .15 * min(1.2, np.mean(memberships))
    return cost


def ordered(src, dst, cost, left, right):
    n, m = cost.shape
    chain = all(len(left[x]) == i for i, x in enumerate(src)) and all(
        len(right[y]) == j for j, y in enumerate(dst))
    if not chain:
        pairs = [(x, y) for i, x in enumerate(src) for j, y in enumerate(dst) if cost[i, j] < REJECT]
        if not pairs:
            return []
        weights = np.array([cost[src.index(x), dst.index(y)] - REJECT for x, y in pairs])
        choice, _ = binary_solve(weights, node_constraints(pairs, left, right))
        return [(src.index(x), dst.index(y)) for (x, y), active in zip(pairs, choice) if active]
    # Explicit source and target skip, each costing half the pair rejection cost.
    dp = np.add.outer(np.arange(n + 1), np.arange(m + 1)).astype(float) * (REJECT / 2)
    back = np.zeros((n + 1, m + 1), dtype=int)
    back[0, 1:] = 1
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            values = (dp[i - 1, j] + REJECT / 2, dp[i, j - 1] + REJECT / 2,
                      dp[i - 1, j - 1] + (cost[i - 1, j - 1] if cost[i - 1, j - 1] < REJECT else np.inf))
            back[i, j] = np.argmin(values)
            dp[i, j] = values[back[i, j]]
    matches = []
    while n or m:
        step = back[n, m]
        if step == 2:
            matches.append((n - 1, m - 1))
        n -= step != 1
        m -= step != 0
    return matches


def reject_crossings(raw, src, dst, cost, left, right):
    selected, reasons = {}, {}
    for i, j in sorted(raw, key=lambda pair: (cost[pair], pair)):
        if i in selected or j in selected.values():
            continue
        if all(compatible((src[i], dst[j]), (src[u], dst[v]), left, right)
               for u, v in selected.items()):
            selected[i] = j
            reasons.pop(i, None)
        else:
            reasons[i] = "rooted_order_conflict"
    return selected, reasons


def derived_edges(a, b, first, last, nodes):
    source = {r["source_node"]: r for r in nodes}
    pairs = {(e["lower"], e["upper"]): j for j, e in enumerate(b["edges"]) if e["type"] == "adjacent"}
    cost = np.full((len(a["edges"]), len(b["edges"])), np.inf)
    selected, reason, margin = {}, {}, {}
    for i, e in enumerate(a["edges"]):
        if e["type"] != "adjacent":
            reason[i] = "suspected_merged_internode"
            continue
        lo, hi = [source[e[key]] for key in ("lower", "upper")]
        if not lo["target_node"] or not hi["target_node"]:
            reason[i] = "endpoint_not_matched"
            continue
        j = pairs.get((lo["target_node"], hi["target_node"]))
        if j is None or b["edges"][j]["type"] != "adjacent":
            reason[i] = "target_not_adjacent"
            continue
        selected[i] = j
        cost[i, j] = (float(lo["score"]) + float(hi["score"])) / 2
        margin[i] = min(float(lo["margin"]), float(hi["margin"]))
    return pair_rows(first, last, [e["id"] for e in a["edges"]], [e["id"] for e in b["edges"]],
                     cost, selected, "edge", REJECT, reason, margin)


def baseline_pair(a, b, frame, method, clouds, history):
    src, dst = [[n["id"] for n in s["nodes"]] for s in (a, b)]
    left, right = ancestors(a), ancestors(b)
    audit = {}
    if method.startswith("R"):
        level = int(method[1])
        cost = internal_cost(a, b, frame, level, history)
    else:
        p, q = [np.asarray([n["xyz"] for n in s["nodes"]]).reshape(-1, 3) for s in (a, b)]
        init_r, init_t = np.asarray(frame["rotation"]), np.asarray(frame["translation_mm"]).copy()
        if not frame["position_alignment_reliable"]:
            init_t[2] = frame["top_change_mm"]
        if method == "GrowSplat-Reg":
            r, t, audit = register_rigid(*clouds, initial=(init_r, init_t))
            p = transform(p, r, t)
            audit.update(rotation=r.tolist(), translation_mm=t.tolist())
        elif len(p) and len(q):
            s = transform(local_cloud(clouds[0], p), init_r, init_t)
            t = local_cloud(clouds[1], q)
            p, audit = coherent_drift(s, t, transform(p, init_r, init_t))
        cost = cdist(p, q) / SPATIAL_GATE_MM
    if method in ("R0", "GrowSplat-Reg"):
        raw = [tuple(ij) for ij in np.argwhere(cost < REJECT)]
    elif method in ("R1", "TrackPlant3D-Adapt"):
        raw = assignment(cost, REJECT)
    else:
        raw = ordered(src, dst, cost, left, right)
    selected, reasons = reject_crossings(raw, src, dst, cost, left, right)
    first, last = frame["date_from"], frame["date_to"]
    nodes = pair_rows(first, last, src, dst, cost, selected, "node", REJECT, reasons)
    edges = derived_edges(a, b, first, last, nodes)
    validate_pairs(a, b, nodes, edges)
    return nodes, edges, audit


def unresolved_history(scan, nodes):
    lengths = adjacent_lengths(scan)
    return {r["target_node"]: {side: float(np.median(lengths[(r["source_node"], side)]))
                               for side in ("in", "out") if (r["source_node"], side) in lengths}
            for r in nodes if r["target_node"] and r["margin"] < .10}


def main():
    args = parser(__doc__).parse_args()
    init(args)
    frozen = candidate_data(args)
    scans = frozen["scans"]
    out = folder(args, 17, create=True)
    start = time.monotonic()
    cloud = {d: read_cloud(EXP / s["surface"]) for d, s in scans.items()}
    cloud_time = time.monotonic() - start
    runtime, audits = {}, {}
    for method in BASELINES:
        start = time.monotonic()
        node_rows, edge_rows, history, info = [], [], {}, []
        for frame in frozen["alignments"]:
            first, last = frame["date_from"], frame["date_to"]
            a, b = scans[first], scans[last]
            nodes, edges, audit = baseline_pair(a, b, frame, method, (cloud[first], cloud[last]), history)
            if method == "R4":
                history = unresolved_history(a, nodes)
            node_rows.extend(nodes)
            edge_rows.extend(edges)
            info.append(dict(date_from=first, date_to=last, **audit))
        csv_write(out / f"{method}_node_matches.csv", node_rows, NODE_FIELDS)
        csv_write(out / f"{method}_edge_matches.csv", edge_rows, EDGE_FIELDS)
        runtime[method] = time.monotonic() - start
        audits[method] = info
    save(out / "registration_audit.json", audits)
    save(out / "runtime.json", dict(methods=runtime, shared_cloud_io_seconds=cloud_time))


if __name__ == "__main__":
    main()
