"""Persist rooted tracks, regularize them by history, and test withheld observations."""
from collections import defaultdict
from importlib import import_module
import time

import numpy as np

from ita_common import (BASELINES, EDGE_FIELDS, NODE_FIELDS, angle_dist, candidate_data, csv_read,
                        csv_write, days, folder, init, interior_nodes, MATCHABLE_EDGE_TYPES,
                        packing_segments, parser, save, validate_pairs, windows)

alignment = import_module("16_ita_alignment_and_candidates").alignment
joint = import_module("18_ita_joint_milp").joint
baselines = import_module("17_ita_baselines")
MIN_ANCHOR_MARGIN = .10


def by_window(rows):
    output = defaultdict(list)
    for r in rows:
        output[r["date_from"], r["date_to"]].append(r)
    return output


def ids(rows, kind):
    return {r[f"source_{kind}"]: r[f"target_{kind}"] for r in rows if r["status"] == "matched"}


def length_neighbors(scan):
    near = defaultdict(dict)
    edges = [e for e in scan["edges"] if e["type"] in MATCHABLE_EDGE_TYPES]
    for a in edges:
        for b in edges:
            if a["upper"] == b["lower"]:
                near[a["id"]][b["id"]] = "above"
                near[b["id"]][a["id"]] = "below"
    return near


def sequence(frozen, mode, pairwise=None, whole_scan_gap=False):
    scans, dates = frozen["scans"], frozen["dates"]
    node_map, edge_map = {}, {}
    node_history, edge_history = defaultdict(list), defaultdict(list)
    node_rows, edge_rows, node_tracks, edge_tracks = [], [], [], []
    audit, restored = [], []
    edge_by_day = {d: {e["id"]: e for e in scan["edges"]} for d, scan in scans.items()}
    track_records = {}

    def append_edge(day, previous, edge, node_ids, pid, state):
        endpoints = tuple(node_ids[edge[key]] for key in ("lower", "upper"))
        hist = edge_history[pid] if pid else []
        if hist and hist[-1][3] != endpoints:
            raise ValueError("Inconsistent persistent edge endpoints")
        first_left = hist[0][2] if hist else previous
        row = dict(date=day, edge=edge["id"], persistent_internode_id=pid,
                   persistent_lower_node_id=endpoints[0], persistent_upper_node_id=endpoints[1],
                   state=state, first_observed_from=first_left, first_observed_to=hist[0][0] if hist else day,
                   chord_mm=edge["chord_mm"])
        if pid:
            hist.append((day, edge, first_left, endpoints))
        edge_tracks.append(row)
        track_records[day, edge["id"]] = row

    def activate_outgoing(day, node_ids, edge_ids, links, confirmed):
        """Reconcile selected spans with provisional fragments. Earlier confirmed links stay fixed."""
        chosen = {}
        choices = edge_by_day[day]
        locked = {arc: key for key in confirmed for arc in packing_segments(choices[key])}
        for key, value in links.items():
            edge = choices[key]
            segments = set(packing_segments(edge))
            if any(locked.get(arc, key) != key for arc in segments):
                if mode != "ITA-Pairwise":
                    raise ValueError("Temporal solver conflicted with confirmed incoming segment")
                # Pairwise windows remain independent. The track log keeps the earlier topology.
                continue
            for old in list(edge_ids):
                if old == key or not segments.intersection(packing_segments(choices[old])):
                    continue
                pid = edge_ids.pop(old)
                hist = edge_history[pid]
                assert hist[-1][0] == day
                hist.pop()
                if not hist:
                    del edge_history[pid]
                row = track_records[day, old]
                row.update(state="suppressed_by_weak_bypass", persistent_internode_id="",
                           first_observed_from="", first_observed_to="")
            if key not in edge_ids:
                pid = f"PE:{day}:{key}"
                edge_ids[key] = pid
                prev = dates[dates.index(day) - 1] if day != dates[0] else None
                append_edge(day, prev, edge, node_ids, pid, "first_observed")
            chosen[key] = value
        return chosen

    def step(day, previous, node_links, edge_links, gap_nodes=(), gap_edges=()):
        next_nodes = {target: node_map[source] for source, target in node_links.items()}
        next_edges = {target: edge_map[source] for source, target in edge_links.items()}
        next_nodes.update(gap_nodes)
        next_edges.update(gap_edges)
        for n in scans[day]["nodes"]:
            name = n["id"]
            pid = next_nodes.setdefault(name, f"PN:{day}:{name}")
            hist = node_history[pid]
            state = ("first_observed" if not hist else "continued"
                     if hist[-1][0] == previous else "recovered")
            if state == "first_observed":
                first_left = previous
            else:
                first_left = hist[0][2]
            hist.append((day, n, first_left))
            node_tracks.append(dict(date=day, node=name, persistent_node_id=pid,
                                    state=state, first_observed_from=first_left,
                                    first_observed_to=hist[0][0]))
        dormant = defaultdict(list)
        used_edge_ids = set(next_edges.values())
        if mode == "ITA-Full" and previous:
            for pid, hist in edge_history.items():
                observed_at, _, _, endpoints = hist[-1]
                if 1 < dates.index(day) - dates.index(observed_at) <= 2 and pid not in used_edge_ids:
                    dormant[endpoints].append(pid)
        accepted = {arc for key in next_edges for arc in packing_segments(edge_by_day[day][key])}
        for e in scans[day]["edges"]:
            name = e["id"]
            if e["type"] not in MATCHABLE_EDGE_TYPES:
                append_edge(day, None, e, next_nodes, "", "suspected_merged_internode")
                continue
            if name not in next_edges and e["type"] == "weak_bypass":
                continue
            if name not in next_edges and accepted.intersection(packing_segments(e)):
                append_edge(day, None, e, next_nodes, "", "suppressed_by_weak_bypass")
                continue
            endpoints = (next_nodes[e["lower"]], next_nodes[e["upper"]])
            if name not in next_edges:
                available = [pid for pid in dormant.get(endpoints, ()) if pid not in used_edge_ids]
                if len(available) == 1:
                    recovered_id = available[0]
                    observed_at, old_edge, _, _ = edge_history[recovered_id][-1]
                    next_edges[name] = recovered_id
                    restored.append(dict(date_from=observed_at, date_to=day, source_edge=old_edge["id"],
                                         target_edge=name, persistent_internode_id=recovered_id,
                                         margin=None, state="recovered_by_persistent_endpoints"))
            pid = next_edges.setdefault(name, f"PE:{day}:{name}")
            used_edge_ids.add(pid)
            hist = edge_history[pid]
            state = ("first_observed" if not hist else "continued"
                     if hist[-1][0] == previous and not whole_scan_gap else "recovered")
            append_edge(day, previous, e, next_nodes, pid, state)
        # Missing and never observed are different states. Keep one row per active gap and ID.
        if mode == "ITA-Full":
            for pid, hist in edge_history.items():
                if pid not in next_edges.values() and 0 < dates.index(day) - dates.index(hist[-1][0]) <= 2:
                    edge_tracks.append(dict(date=day, edge="", persistent_internode_id=pid,
                                            persistent_lower_node_id=hist[-1][3][0],
                                            persistent_upper_node_id=hist[-1][3][1], state="missing",
                                            first_observed_from=hist[0][2], first_observed_to=hist[0][0],
                                            chord_mm=None))
        return next_nodes, next_edges

    node_map, edge_map = step(dates[0], None, {}, {})
    snapshots = {dates[0]: (node_map, edge_map)}
    confirmed = set()
    previous_margins = {}
    for first, last in windows(frozen):
        a, b = scans[first], scans[last]
        frame = alignment(a, b, first, last)
        direct_gap = mode == "ITA-Full" and whole_scan_gap
        if direct_gap:
            frame["gap_relocation"] = True
        if pairwise is None and not direct_gap:
            baseline_nodes, baseline_edges, base_audit = joint(a, b, frame)
        elif not direct_gap:
            baseline_nodes, baseline_edges = [list(rows[first, last]) for rows in pairwise]
            base_audit = None
        else:
            baseline_nodes, baseline_edges, base_audit = [], [], None
        anchors = {r["source_edge"]: r["target_edge"] for r in baseline_edges
                   if r["target_edge"] and float(r["margin"]) >= MIN_ANCHOR_MARGIN}
        left_near, right_near = length_neighbors(a), length_neighbors(b)

        def node_prior(s, t):
            observations = node_history[node_map[s["id"]]]
            angles = [n["azimuth"] for _, n, _ in observations if n["azimuth"] is not None]
            if len(observations) < 2 or len(angles) < 2 or t["azimuth"] is None or not frame["position_alignment_reliable"]:
                return 0.
            yaw = np.degrees(np.arctan2(frame["rotation"][1][0], frame["rotation"][0][0]))
            return .04 * float(np.median([angle_dist(x + yaw, t["azimuth"]) for x in angles]))

        def edge_prior(s, t):
            pid = edge_map.get(s["id"])
            hist = edge_history.get(pid, ())
            stable_bypass_reward = 0.
            persistent_penalty = sum(.36 * (1. + min(.5, previous_margins[v])) for v in interior_nodes(s)
                                     if v in previous_margins and previous_margins[v] >= MIN_ANCHOR_MARGIN)
            residual = 0.
            if len(hist) >= 2:
                lengths = [e["chord_mm"] for _, e, _, _ in hist]
                rates = [(v - u) / days(x[0], y[0]) for x, y, u, v in
                         zip(hist, hist[1:], lengths, lengths[1:])]
                trend = np.clip(np.median(rates), -.30, .65)
                expected = max(1., .6 * lengths[-1] + .4 * np.median(lengths) + trend * frame["days"])
                discrepancy = max(0., abs(t["chord_mm"] - expected) - 2.) / max(5., expected)
                residual = .055 * discrepancy
                if t["type"] == "weak_bypass":
                    stable_bypass_reward = .16 * max(0., 1. - discrepancy / .25)
            neighbor = sum(right_near[t["id"]].get(anchors.get(key)) == side
                           for key, side in left_near[s["id"]].items() if key in anchors)
            return min(.055, residual) - .025 * min(2, neighbor) - stable_bypass_reward + persistent_penalty

        if direct_gap:
            n, e, metrics = joint(a, b, frame, reject_ambiguity=True)
            audit.append(metrics)
        elif mode == "ITA-Pairwise" or first == dates[0]:
            n, e = baseline_nodes, baseline_edges
            if base_audit:
                audit.append(dict(base_audit, reused_for_no_history=True))
        else:
            n, e, metrics = joint(a, b, frame, node_prior, edge_prior, confirmed_a=sorted(confirmed))
            audit.append(metrics)
        node_links = ids(n, "node")
        edge_links = activate_outgoing(first, node_map, edge_map, ids(e, "edge"), confirmed)
        remain_nodes, remain_edges = {}, {}
        if mode == "ITA-Full" and dates.index(first) >= 1:
            old = dates[dates.index(first) - 1]
            old_nodes, old_edges = snapshots[old]
            old_scan = scans[old]
            live_nodes = {node_map[src]: dst for src, dst in node_links.items()}
            # Constrain surviving identities while recovering the dormant ones.
            fixed = [(src, live_nodes[pid]) for src, pid in old_nodes.items()
                     if pid in live_nodes]
            missing_edges = set(old_edges.values()) - set(edge_map.values())
            if missing_edges:
                bridge = dict(alignment(old_scan, b, old, last), gap_relocation=True)
                # A retrospectively composed anchor may fall outside a direct geometric gate.
                # It is a constraint only if the pilot already linked both of its endpoints in time.
                def gap_prior(s, t):
                    pid = old_edges[s["id"]]
                    typical = np.median([x[1]["chord_mm"] for x in edge_history[pid]])
                    delta = max(0., abs(t["chord_mm"] - typical) - 2.) / max(5., typical)
                    return .015 + .06 * min(delta, 1.)

                gn, ge, metrics = joint(old_scan, b, bridge, edge_prior=gap_prior, forced=fixed,
                                        reject_ambiguity=True, allowed_source=old_edges,
                                        confirmed_b=sorted(edge_links.values()))
                audit.append(dict(metrics, gap_extension=True))
                available_edges = {x["id"]: x for x in b["edges"] if x["type"] in MATCHABLE_EDGE_TYPES}
                available_nodes = {r["target_node"]: old_nodes[r["source_node"]]
                                   for r in gn if r["target_node"]}
                occupied = {dst: node_map[src] for src, dst in node_links.items()}
                claimed_edges = set(edge_links.values())
                for row in ge:
                    source, target = row["source_edge"], row["target_edge"]
                    pid = old_edges.get(source)
                    if pid not in missing_edges or target not in available_edges or target in claimed_edges:
                        continue
                    t = available_edges[target]
                    endpoints = {t[k]: available_nodes[t[k]] for k in ("lower", "upper")}
                    if occupied.keys() & set(interior_nodes(t)):
                        continue
                    if not any(k in occupied for k in endpoints) and (
                            not metrics["axis_offset"]["converged"] or row["margin"] <= 0.):
                        continue
                    if any(occupied.get(k, v) != v or any(other == v and nm != k
                           for nm, other in occupied.items()) for k, v in endpoints.items()):
                        continue
                    remain_nodes.update({k: v for k, v in endpoints.items() if k not in occupied})
                    occupied.update(endpoints)
                    remain_edges[target] = pid
                    restored.append(dict(date_from=old, date_to=last, source_edge=source,
                                         target_edge=target, persistent_internode_id=pid,
                                         margin=row["margin"], state="recovered_gap"))
        validate_pairs(a, b, n, e)
        node_rows.extend(n)
        edge_rows.extend(e)
        node_map, edge_map = step(last, first, node_links, edge_links, remain_nodes.items(), remain_edges.items())
        snapshots[last] = node_map, edge_map
        confirmed = set(edge_links.values()) | remain_edges.keys()
        confirmed.update(eid for eid in edge_map if track_records[last, eid]["state"] == "recovered")
        previous_margins = {r["target_node"]: float(r["margin"]) for r in n
                            if r["target_node"] and r["margin"] not in (None, "")}
    return dict(nodes=node_rows, edges=edge_rows, node_tracks=node_tracks, edge_tracks=edge_tracks,
                recoveries=restored, audits=audit)


def withhold_adjacent(scan, edge_id):
    """Replace the hidden edge by a non-matchable spanning candidate and expose adjacent shortcuts."""
    edges = scan["edges"]
    hidden = next(e for e in edges if e["id"] == edge_id and e["type"] in MATCHABLE_EDGE_TYPES)
    lower, upper = hidden["lower"], hidden["upper"]
    arcs = set(packing_segments(hidden))
    kept = [e for e in edges if not arcs.intersection(packing_segments(e))]
    retained = {n["id"]: n for n in scan["nodes"]}
    if lower not in retained or upper not in retained:
        return dict(scan, edges=kept)
    spans = {(lower, upper)}
    for e in kept:
        if e["type"] == "adjacent" and e["upper"] == lower:
            spans.add((e["lower"], upper))
        if e["type"] == "adjacent" and e["lower"] == upper:
            spans.add((lower, e["upper"]))
    occupied = {(e["lower"], e["upper"]) for e in kept}
    for lo, hi in sorted(spans - occupied):
        chord = float(np.linalg.norm(np.subtract(retained[lo]["xyz"], retained[hi]["xyz"])))
        kept.append(dict(hidden, id=f"withheld_bridge:{lo}:{hi}", lower=lo, upper=hi,
                         type="suspected_bridging", chord_mm=chord))
    return dict(scan, edges=kept)


def comparative_organ_trials(frozen, triple, baseline_nodes):
    first, middle, last = triple
    scans = {d: frozen["scans"][d] for d in triple}
    source_edges = [e["id"] for e in scans[first]["edges"] if e["type"] in MATCHABLE_EDGE_TYPES]
    result = []
    for held in [e["id"] for e in scans[middle]["edges"] if e["type"] in MATCHABLE_EDGE_TYPES]:
        reduced = withhold_adjacent(scans[middle], held)
        trial = dict(dates=triple, scans={**scans, middle: reduced})
        simple = tuple(defaultdict(list) for _ in range(2))
        for a, b in windows(trial):
            src, dst = trial["scans"][a], trial["scans"][b]
            paired = joint(src, dst, alignment(src, dst, a, b))
            for table, rows in zip(simple, paired):
                table[a, b] = rows
        for method in (*BASELINES, "ITA-Pairwise", "ITA-Temporal", "ITA-Full"):
            if method in BASELINES:
                tables = tuple(defaultdict(list) for _ in range(2))
                history = {}
                for a, b in windows(trial):
                    src, dst = trial["scans"][a], trial["scans"][b]
                    if method.startswith("R"):
                        n, e, _ = baselines.baseline_pair(src, dst, alignment(src, dst, a, b),
                                                          method, None, history)
                    else:
                        # Masking an edge leaves the same point clouds, nodes and CPD sites.
                        n = baseline_nodes[method][a, b]
                        e = baselines.derived_edges(src, dst, a, b, n)
                    if method == "R4":
                        history = baselines.unresolved_history(src, n)
                    tables[0][a, b], tables[1][a, b] = n, e
                run = sequence(trial, "ITA-Pairwise", tables)
            else:
                run = sequence(trial, method, simple)
            observations = {(r["persistent_internode_id"], r["date"]): r
                            for r in run["edge_tracks"] if r["persistent_internode_id"] and r["edge"]}
            for src in source_edges:
                pid = f"PE:{first}:{src}"
                mid, end = [observations.get((pid, d), {}) for d in (middle, last)]
                result.append(dict(method=method, date_from=first, withheld_date=middle, date_to=last,
                                   source_edge=src, withheld_edge=held, middle_assigned_edge=mid.get("edge", ""),
                                   final_edge=end.get("edge", ""), final_state=end.get("state", ""),
                                   persistent_internode_id=pid))
    return result


def organ_trials(frozen, triple):
    a, m, z = triple
    dates = [a, m, z]
    scans = {d: frozen["scans"][d] for d in dates}
    original = dict(dates=dates, scans=scans)
    control = sequence(original, "ITA-Full")
    observed = [r for r in control["edge_tracks"] if r["edge"] and r["persistent_internode_id"]
                and r["state"] != "suspected_merged_internode"]
    first = {r["persistent_internode_id"]: r["edge"] for r in observed if r["date"] == a}
    tests = [(r["edge"], r["persistent_internode_id"]) for r in observed
             if r["date"] == m and r["persistent_internode_id"] in first]
    result = []
    for edge, pid in tests:
        masked = dict(dates=dates, scans={**scans, m: withhold_adjacent(scans[m], edge)})
        run = sequence(masked, "ITA-Full")
        control_end = next((r["edge"] for r in control["edge_tracks"]
                            if r["date"] == z and r["persistent_internode_id"] == pid and r["edge"]), None)
        mid = next((r for r in run["edge_tracks"] if r["date"] == m and
                    r["persistent_internode_id"] == pid and r["edge"]), None)
        last = next((r for r in run["edge_tracks"] if r["date"] == z and
                     r["persistent_internode_id"] == pid and r["edge"]), None)
        bridges = [r["edge"] for r in run["edge_tracks"]
                   if r["date"] == m and r["state"] == "suspected_merged_internode"]
        result.append(dict(withheld_edge=edge, persistent_internode_id=pid,
                           middle_assigned_edge=mid["edge"] if mid else None,
                           final_edge=last["edge"] if last else None, unmasked_control_edge=control_end,
                           final_state=last["state"] if last else None, rejected_middle_bridges=bridges,
                           consistent_with_control=bool(control_end and not mid and last and
                                                        last["edge"] == control_end and last["state"] == "recovered"),
                           source_edge=first[pid]))
    return result


def main():
    p = parser(__doc__)
    p.add_argument("--gap-dates", nargs=3, metavar="MM-DD")
    p.add_argument("--whole-scan-gap", action="store_true")
    args = p.parse_args()
    init(args)
    frozen = candidate_data(args)
    out = folder(args, 19, create=True)
    runtime = {}
    paired = None
    for mode in ("ITA-Pairwise", "ITA-Temporal", "ITA-Full"):
        started = time.monotonic()
        if mode == "ITA-Pairwise":
            p18 = folder(args, 18)
            paired = tuple(by_window(csv_read(p18 / f"ita_pairwise_milp_{kind}.csv"))
                           for kind in ("nodes", "edges"))
        run = sequence(frozen, mode, paired, whole_scan_gap=args.whole_scan_gap)
        node_path, edge_path = (("tracks_nodes.csv", "tracks_internodes.csv") if mode == "ITA-Full"
                                else (f"{mode}_tracks_nodes.csv", f"{mode}_tracks_internodes.csv"))
        csv_write(out / f"{mode}_node_matches.csv", run["nodes"], NODE_FIELDS)
        csv_write(out / f"{mode}_edge_matches.csv", run["edges"], EDGE_FIELDS)
        csv_write(out / node_path, run["node_tracks"],
                  ["date", "node", "persistent_node_id", "state", "first_observed_from", "first_observed_to"])
        csv_write(out / edge_path, run["edge_tracks"], ["date", "edge", "persistent_internode_id",
                  "persistent_lower_node_id", "persistent_upper_node_id", "state",
                  "first_observed_from", "first_observed_to", "chord_mm"])
        runtime[mode] = time.monotonic() - started
        save(out / f"{mode}_state_audit.json", dict(recoveries=run["recoveries"],
             solver=[{k: v for k, v in row.items() if k != "elapsed_seconds"} for row in run["audits"]]))
    full_nodes, full_edges = run["node_tracks"], run["edge_tracks"]
    csv_write(out / "tracks.csv",
              [dict(kind="node", **r) for r in full_nodes] + [dict(kind="internode", **r) for r in full_edges])
    gap = dict(organ_level_gap=[], whole_scan_gap=None)
    if args.gap_dates:
        triple = [f"{args.year}-{d}" for d in args.gap_dates]
        if args.whole_scan_gap:
            if frozen["dates"] != [triple[0], triple[2]]:
                raise ValueError("Whole-scan run must contain only the two observed dates")
            gap["whole_scan_gap"] = dict(withheld_date=triple[1], observed_dates=frozen["dates"],
                                         inferred_edge_links=ids(run["edges"], "edge"),
                                         recovered_tracks=[r for r in run["edge_tracks"] if r["state"] == "recovered"],
                                         axis_relocation=run["audits"][0]["axis_offset"],
                                         scope="independent_frozen_input_without_middle_scan")
        else:
            started = time.monotonic()
            gap["organ_level_gap"] = organ_trials(frozen, triple)
            p17 = folder(args, 17)
            ext = {method: by_window(csv_read(p17 / f"{method}_node_matches.csv"))
                   for method in BASELINES if not method.startswith("R")}
            csv_write(out / "organ_level_method_trials.csv", comparative_organ_trials(frozen, triple, ext))
            runtime["organ_gap_suite_seconds"] = time.monotonic() - started
    save(out / "gap_recovery_trials.json", gap)
    save(out / "runtime.json", runtime)


if __name__ == "__main__":
    main()
