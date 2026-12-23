"""Joint node–internode MILP with endpoint incidence and rooted partial order."""
from collections import defaultdict
from itertools import product
import time

import numpy as np

from ita_common import (EDGE_FIELDS, NODE_FIELDS, ancestors, angle_dist, binary_model, candidate_data,
                        csv_write, folder, init, interior_nodes, MATCHABLE_EDGE_TYPES, node_constraints,
                        packing_segments, pair_rows, parser, save,
                        validate_pairs)

# The numbered stage entry points share implementations without invoking their CLIs.
from importlib import import_module

from ita_anchors import attachment_features, salient_axis_alignment, span_disagreement, supported_endpoint

baselines = import_module("17_ita_baselines")


def attachment_cost(a, b, frame, fa, fb, axes_a, axes_b):
    source, target = a["nodes"], b["nodes"]
    strength_a, strength_b = [np.array([features[n["id"]]["salience"] for n in nodes])
                             for features, nodes in ((fa, source), (fb, target))]
    reject = np.minimum(strength_a[:, None], strength_b[None, :])
    rigid = frame["position_alignment_reliable"]
    relative = not rigid or frame.get("gap_relocation", False)
    offset = None
    if relative:
        offset = salient_axis_alignment(a, b, frame, fa, fb, axes_a, axes_b)
        za, zb = [np.array([n["height"] for n in nodes]) for nodes in (source, target)]
        expected = (za - a["top"] + offset["shift_mm"] +
                    offset["slope"] * (za - offset["pivot_height_mm"]))
        position = np.abs((zb - b["top"])[None, :] - expected[:, None])
        tolerance = (offset["fit_scale_mm"] or 4.5) * 1.4 + .55 * frame["days"]
        cost = .83 * position / tolerance
    else:
        cost = .94 * baselines.position_cost(a, b, frame)
    cost += .19 * np.abs(strength_a[:, None] - strength_b[None, :])
    votes = {tuple(pair) for pair in offset["anchor_pairs"]} if offset and offset["converged"] else set()
    r = np.asarray(frame["rotation"])
    yaw = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
    opposed = 0
    for i, node_a in enumerate(source):
        for j, node_b in enumerate(target):
            if node_a["axis_order"] != node_b["axis_order"]:
                cost[i, j] = np.inf
                continue
            span_a, span_b = fa[node_a["id"]]["spans"], fb[node_b["id"]]["spans"]
            cost[i, j] += (.19 if relative else .09) * span_disagreement(span_a, span_b, 2.)
            if (node_a["id"], node_b["id"]) in votes:
                cost[i, j] -= .07 * reject[i, j]
            if not rigid or None in (node_a["azimuth"], node_b["azimuth"]):
                continue
            turn = angle_dist(node_a["azimuth"] + yaw, node_b["azimuth"])
            if turn >= 5. / 6.:
                cost[i, j] = np.inf
                opposed += 1
            else:
                cost[i, j] += .14 * turn**2 + reject[i, j] * (max(0., turn - 7. / 12.) * 4.)**2
    return cost, reject, offset, opposed


def edge_score(source, target, left, right, fa, fb, relative):
    length_s, length_t = [edge["chord_mm"] for edge in (source, target)]
    change = max(0., abs(length_t - length_s) - 2.) / max(length_s, length_t, 5.)
    structure = []
    for endpoint, direction in (("lower", "in"), ("upper", "out")):
        if relative:
            index = ("in", "out").index(direction)
            sa, sb = fa[source[endpoint]]["spans"][index], fb[target[endpoint]]["spans"][index]
            a, b = [sa] if sa is not None else [], [sb] if sb is not None else []
        else:
            a = left.get((source[endpoint], direction))
            b = right.get((target[endpoint], direction))
        if a and b:
            structure.append(abs(np.log((np.median(a) + 2.) / (length_s + 2.)) -
                                 np.log((np.median(b) + 2.) / (length_t + 2.))))
    disagreement = min(1.5, np.mean(structure)) if structure else 0.
    quality = np.clip(min(source["confidence"], target["confidence"]), 0., 1.)
    support = min(f[edge[k]]["salience"] for edge, f in ((source, fa), (target, fb))
                  for k in ("lower", "upper"))
    reward = (.105 + .035 * quality) * (.5 + .5 * support)
    return float(.17 * change + .065 * disagreement - reward)


def composite_adjustment(s, t, ns, nt, cost_ratios):
    if s["type"] == t["type"] == "adjacent":
        return 0.
    if not all(supported_endpoint(nodes[e[key]]) for nodes, e in ((ns, s), (nt, t))
               for key in ("lower", "upper")):
        return np.inf
    error = max(0., abs(t["chord_mm"] - s["chord_mm"]) - 2.) / max(t["chord_mm"], s["chord_mm"], 5.)
    endpoint_cost = max(0., *cost_ratios)
    if error > .25 or endpoint_cost > .80:
        return np.inf
    confidence_sum = sum(nodes[v]["confidence"] for nodes, e in ((ns, s), (nt, t)) for v in interior_nodes(e))
    # Bounded corroboration from matching anchors and the whole chord, less an explicit suppression cost.
    return .095 * confidence_sum - .20 * (1. - error / .25) * (1. - endpoint_cost)


def available_edges(edges, confirmed, allowed=None):
    by_id = {e["id"]: e for e in edges}
    occupied = {arc: key for key in confirmed for arc in packing_segments(by_id[key])}
    return [i for i, e in enumerate(edges) if e["type"] in MATCHABLE_EDGE_TYPES
            and (allowed is None or e["id"] in allowed)
            and all(occupied.get(arc, e["id"]) == e["id"] for arc in packing_segments(e))]


def joint(a, b, frame, node_prior=None, edge_prior=None, forced=(), reject_ambiguity=False,
          confirmed_a=(), confirmed_b=(), allowed_source=None):
    started = time.monotonic()
    source, target = a["nodes"], b["nodes"]
    ea, eb = a["edges"], b["edges"]
    sn, tn = ([n["id"] for n in ns] for ns in (source, target))
    se, te = ([e["id"] for e in es] for es in (ea, eb))
    left, right = ancestors(a), ancestors(b)
    (fa, axes_a), (fb, axes_b) = attachment_features(a), attachment_features(b)
    cost, reject, offset, opposed = attachment_cost(a, b, frame, fa, fb, axes_a, axes_b)
    if node_prior:
        for i, j in product(range(len(sn)), range(len(tn))):
            # Priors only reweight candidates inside the original node gate.
            if cost[i, j] < reject[i, j]:
                cost[i, j] += node_prior(source[i], target[j])
    by_node = ({n["id"]: n for n in source}, {n["id"]: n for n in target})
    by_edge = ({e["id"]: e for e in ea}, {e["id"]: e for e in eb})
    suppressed_a, suppressed_b = ({node for key in ids for node in interior_nodes(edges[key])}
                                  for ids, edges in zip((confirmed_a, confirmed_b), by_edge))
    available = cost < reject
    available &= np.array([x not in suppressed_a for x in sn], dtype=bool)[:, None]
    available &= np.array([y not in suppressed_b for y in tn], dtype=bool)[None, :]
    idx_src, idx_dst = [{name: i for i, name in enumerate(ids)} for ids in (sn, tn)]
    valid_forced = [(x, y) for x, y in forced if x not in suppressed_a and y not in suppressed_b
                    and np.isfinite(cost[idx_src[x], idx_dst[y]])]
    for x, y in valid_forced:
        available[idx_src[x], idx_dst[y]] = True
    node_ids = list(zip(*np.where(available)))
    pairs = [(sn[i], tn[j]) for i, j in node_ids]
    node_index = {pair: i for i, pair in enumerate(pairs)}
    constraints = list(node_constraints(pairs, left, right))
    for pair in valid_forced:
        constraints.append(([(node_index[pair], -1)], -1))
    objective = [float(cost[i, j] - reject[i, j]) for i, j in node_ids]
    edge_cost = np.full((len(ea), len(eb)), np.inf)
    edge_vars, groups = [], defaultdict(list)
    incident = (defaultdict(list), defaultdict(list))
    for index, (src, dst) in enumerate(pairs):
        incident[0][src].append((index, 1))
        incident[1][dst].append((index, 1))
    length_a, length_b = [baselines.adjacent_lengths(scan) for scan in (a, b)]
    for i, j in product(available_edges(ea, confirmed_a, allowed_source), available_edges(eb, confirmed_b)):
        s, t = ea[i], eb[j]
        lo, hi = [node_index.get((s[k], t[k])) for k in ("lower", "upper")]
        if lo is None or hi is None:
            continue
        ratios = [cost[node_ids[k]] / reject[node_ids[k]] for k in (lo, hi)]
        adjustment = composite_adjustment(s, t, *by_node, ratios)
        if not np.isfinite(adjustment):
            continue
        value = edge_score(s, t, length_a, length_b, fa, fb, offset is not None) + adjustment
        if edge_prior:
            value += edge_prior(s, t)
        edge_cost[i, j] = value
        if value >= 0:
            continue
        idx = len(objective)
        objective.append(value)
        edge_vars.append((i, j, idx))
        for side, edge in enumerate((s, t)):
            for arc in packing_segments(edge):
                groups[side, arc].append((idx, 1))
            for node in interior_nodes(edge):
                if incident[side][node]:
                    constraints.append(([(idx, 1), *incident[side][node]], 1))
        for endpoint in (lo, hi):
            constraints.append(([(idx, 1), (endpoint, -1)], 0))
    constraints.extend((terms, 1) for terms in groups.values())
    solve = binary_model(np.asarray(objective), constraints)
    choice, audit = solve()
    margins = {}
    for index in np.flatnonzero(choice):
        _, counterfactual = solve(index)
        alternative = counterfactual["objective"]
        if alternative is None:
            margins[index] = None  # Removing a forced anchor is infeasible.
        else:
            gain = alternative - audit["objective"]
            if gain < -1e-7:
                raise RuntimeError("Counterfactual improved on the certified MILP optimum")
            margins[index] = max(0., gain)

    node_links, node_margins, node_reasons = {}, {}, {}
    edge_links, edge_margins = {}, {}
    edge_reasons = {i: "suspected_merged_internode" for i, e in enumerate(ea) if e["type"] == "suspected_bridging"}
    uncertain_frame = offset is not None and not offset["converged"]
    uncertainty_label = "gap" if reject_ambiguity else "axis"
    for index, (i, j) in enumerate(node_ids):
        if not choice[index]:
            continue
        margin = margins[index]
        node_margins[i] = margin
        if uncertain_frame and margin is not None and margin < .06 * (1. - .5 * reject[i, j]):
            node_reasons[i] = f"ambiguous_{uncertainty_label}_node"
        else:
            node_links[i] = j
    for i, j, index in edge_vars:
        if not choice[index]:
            continue
        margin = margins[index]
        edge_margins[i] = margin
        endpoints = all(node_links.get(idx_src[ea[i][key]]) == idx_dst[eb[j][key]]
                        for key in ("lower", "upper"))
        if not endpoints or (uncertain_frame and margin < .02):
            edge_reasons[i] = f"ambiguous_{uncertainty_label}_edge"
        else:
            edge_links[i] = j
    first, last = frame["date_from"], frame["date_to"]
    nodes = pair_rows(first, last, sn, tn, cost, node_links, "node", reject, node_reasons, node_margins)
    edges = pair_rows(first, last, se, te, edge_cost, edge_links, "edge", 0., edge_reasons, edge_margins)
    validate_pairs(a, b, nodes, edges)
    audit.update(date_from=first, date_to=last, elapsed_seconds=time.monotonic() - started,
                 duplicates=0, rooted_order_violations=0, dangling_edge_matches=0,
                 node_variables=len(node_ids), edge_variables=len(edge_vars),
                 margin_definition="leave_one_out_constrained_objective_increase",
                 margin_resolves=len(margins), margin_infeasible=sum(v is None for v in margins.values()),
                 axis_offset=offset, gap_relocation=bool(frame.get("gap_relocation")),
                 rigid_opposite_attachment_pairs_rejected=opposed,
                 node_reject_min=float(reject.min()) if reject.size else None,
                 node_reject_max=float(reject.max()) if reject.size else None,
                 forced_anchors_blocked=len(forced) - len(valid_forced),
                 selected_bypass_pairs=sum("weak_bypass" in (ea[i]["type"], eb[j]["type"])
                                           for i, j in edge_links.items()),
                 interval_constraints=len(groups),
                 ambiguous_matches_withheld=sum(r.startswith("ambiguous_") for r in
                                                (*node_reasons.values(), *edge_reasons.values())))
    return nodes, edges, audit


def main():
    args = parser(__doc__).parse_args()
    init(args)
    frozen = candidate_data(args)
    output = folder(args, 18, create=True)
    nodes, edges, runs = [], [], []
    for frame in frozen["alignments"]:
        a, b = [frozen["scans"][frame[key]] for key in ("date_from", "date_to")]
        n, e, audit = joint(a, b, frame)
        nodes.extend(n)
        edges.extend(e)
        runs.append(audit)
    csv_write(output / "ita_pairwise_milp_nodes.csv", nodes, NODE_FIELDS)
    csv_write(output / "ita_pairwise_milp_edges.csv", edges, EDGE_FIELDS)
    save(output / "solver_audit.json", runs)


if __name__ == "__main__":
    main()
