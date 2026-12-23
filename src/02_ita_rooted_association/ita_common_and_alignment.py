"""Shared IO, frozen inputs and tree constraints for the phase-three pilot."""
import argparse
import csv
from datetime import date
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix

EXP = Path(__file__).resolve().parents[1]
RESULTS = EXP / "results"
FREEZE = EXP / "configs/phase2_bfs_automatic_v5_frozen.json"
GATE = RESULTS / "15/20261202_bfs_automatic_v5/gates_final.json"
DATES = ["05-20", "05-27", "05-29", "06-12", "06-17", "06-20"]
BASELINES = ["R0", "R1", "R2", "R3", "R4", "GrowSplat-Reg", "TrackPlant3D-Adapt"]
ITA = ["ITA-Pairwise", "ITA-Temporal", "ITA-Full"]
METHODS = BASELINES + ITA
NODE_FIELDS = ["date_from", "date_to", "source_node", "target_node", "score", "margin",
               "status", "reason", "proposed_target"]
EDGE_FIELDS = ["date_from", "date_to", "source_edge", "target_edge", "score", "margin",
               "status", "reason", "proposed_target"]


def csv_read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def digest(path):
    return hashlib.file_digest(Path(path).open("rb"), "sha256").hexdigest()


def frozen_hashes():
    conf = load(FREEZE)
    checks = dict(conf["script_sha256"])
    for key in ("base_config", "fold_definition", "stage15_scored_gate"):
        checks[conf[key]["path"]] = conf[key]["sha256"]
    actual = {name: digest(EXP / name) for name in checks}
    if checks != actual:
        raise ValueError(f"Stage-two integrity mismatch: {sorted(k for k in checks if actual[k] != checks[k])}")
    return {**actual, str(FREEZE.relative_to(EXP)): digest(FREEZE),
            str(GATE.relative_to(EXP)): digest(GATE)}


def parser(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--batch", default="20261202_ita_bfs_pilot")
    p.add_argument("--plant", default="BFS")
    p.add_argument("--year", type=int, default=2025)
    p.add_argument("--dates", nargs="+", default=DATES, metavar="MM-DD")
    p.add_argument("--backend", choices=["B1", "B2"], required=True)
    p.add_argument("--scan-manifest", type=Path,
                   help="JSON with plant, year and scan_inputs keyed by MM-DD; paths relative to 实验")
    return p


def init(args):
    for name in (args.batch, args.plant):
        if not name or name in (".", "..") or "/" in name:
            raise ValueError("Expected a single directory component")
    dates = [date.fromisoformat(f"{args.year}-{day}") for day in args.dates]
    if not dates or sorted(set(dates)) != dates:
        raise ValueError("Dates must be unique and ascending")


def folder(args, stage, create=False, batch=None):
    path = RESULTS / str(stage) / (batch or args.batch) / args.backend
    if create:
        path.mkdir(parents=True, exist_ok=False)
    return path


def days(first, last):
    return (date.fromisoformat(last) - date.fromisoformat(first)).days


def windows(frozen):
    return list(zip(frozen["dates"], frozen["dates"][1:]))


def candidate_data(args, batch=None):
    value = load(folder(args, 16, batch=batch) / "candidates_frozen.json")
    expected = [f"{args.year}-{day}" for day in args.dates]
    if (value["plant"], value["backend"], value["dates"]) != (args.plant, args.backend, expected):
        raise ValueError("Frozen candidate scope differs from CLI")
    return value


def number(value):
    return float(value) if value not in ("", None) else None


def angle_dist(a, b):
    return abs((a - b + 180) % 360 - 180) / 180


def ancestors(scan):
    parents = {node["id"]: node["parent_node"] for node in scan["nodes"]}
    result = {}
    for node in parents:
        seen = set()
        parent = parents[node]
        while parent:
            if parent == node or parent in seen:
                raise ValueError("Cycle in rooted candidate graph")
            seen.add(parent)
            parent = parents[parent]
        result[node] = seen
    return result


def compatible(a, b, left, right):
    i, j = a
    k, l = b
    return (i != k and j != l and (i in left[k]) == (j in right[l])
            and (k in left[i]) == (l in right[j]))


def assignment(cost, reject):
    n, m = cost.shape
    matrix = np.concatenate([cost, np.full((n, n), reject)], axis=1)
    # An invalid real assignment costs more than always-available private or shared dummies.
    matrix[:, :m][cost >= reject] = np.inf
    return [(i, j) for i, j in zip(*linear_sum_assignment(matrix)) if j < m]


def binary_model(objective, constraints):
    """Prepare identical constraints for the optimum and each leave-one-out solve."""
    rows, cols, vals, rhs = [], [], [], []
    for terms, bound in constraints:
        for col, value in terms:
            rows.append(len(rhs))
            cols.append(col)
            vals.append(value)
        rhs.append(bound)
    matrix = coo_matrix((vals, (rows, cols)), shape=(len(rhs), len(objective))).tocsc()
    constraints = LinearConstraint(matrix, -np.inf, rhs)
    integral = np.ones(len(objective))

    def solve(forbidden=None):
        if not len(objective):
            return np.zeros(0, dtype=bool), {"status": 0, "message": "empty model",
                                             "mip_gap": 0, "objective": 0.}
        upper = np.ones(len(objective))
        if forbidden is not None:
            upper[forbidden] = 0
        result = milp(objective, integrality=integral, bounds=Bounds(0, upper),
                      constraints=constraints, options={"mip_rel_gap": 0.0, "time_limit": 120})
        if result.status == 2 and forbidden is not None:
            return None, {"status": 2, "objective": None}
        if result.status != 0:
            raise RuntimeError(f"MILP did not reach optimality: {result.message}")
        return result.x > .5, {"status": result.status, "message": result.message,
                               "mip_gap": result.mip_gap, "variables": len(objective),
                               "constraints": len(rhs), "objective": float(result.fun)}

    return solve


def binary_solve(objective, constraints):
    return binary_model(objective, constraints)()


def node_constraints(pairs, left, right):
    for endpoint in (0, 1):
        groups = {}
        for idx, pair in enumerate(pairs):
            groups.setdefault(pair[endpoint], []).append((idx, 1))
        for terms in groups.values():
            yield terms, 1
    for (idx, a), (other, b) in itertools.combinations(enumerate(pairs), 2):
        if a[0] != b[0] and a[1] != b[1] and not compatible(a, b, left, right):
            yield [(idx, 1), (other, 1)], 1


def pair_rows(first, last, src, dst, cost, selected, kind, reject, reasons=None, margins=None):
    reasons = reasons or {}
    margins = margins or {}
    rows = []
    fixed_gate = np.isscalar(reject)
    ranked_cost = cost if fixed_gate else cost - reject
    threshold = reject if fixed_gate else 0.
    for i, name in enumerate(src):
        rank = sorted((float(c), j) for j, c in enumerate(ranked_cost[i]) if np.isfinite(c))
        picked = selected.get(i)
        best = rank[0][1] if rank else None
        focus = picked if picked is not None else best
        score = float(cost[i, focus]) if focus is not None else None
        effective_cost = float(ranked_cost[i, focus]) if focus is not None else None
        alternatives = [c for c, j in rank if j != focus]
        margin = margins.get(i, min([threshold, *alternatives]) - effective_cost if score is not None else None)
        reason = reasons.get(i, "matched" if picked is not None else
                             "distance_or_cost_gate" if score is None or effective_cost >= threshold else
                             "one_to_one_or_topology")
        rows.append(dict(date_from=first, date_to=last, **{f"source_{kind}": name,
                         f"target_{kind}": dst[picked] if picked is not None else "",
                         "score": score, "margin": margin, "status": "matched" if picked is not None
                         else "rejected", "reason": reason,
                         "proposed_target": dst[focus] if focus is not None else ""}))
    return rows


MATCHABLE_EDGE_TYPES = frozenset({"adjacent", "weak_bypass"})


def interior_nodes(edge):
    return edge["interior_nodes"] if edge["type"] == "weak_bypass" else ()


def packing_segments(edge):
    nodes = (edge["lower"], *interior_nodes(edge), edge["upper"])
    return tuple(zip(nodes, nodes[1:]))


def packed_edges(scan, edges, matched_nodes):
    """Assert valid edge paths, non-overlap on elementary arcs, and interior suppression."""
    from ita_anchors import is_weak, supported_endpoint

    nodes = {n["id"]: n for n in scan["nodes"]}
    adjacency = {(e["lower"], e["upper"]) for e in scan["edges"] if e["type"] == "adjacent"}
    used = set()
    for e in edges:
        assert e["type"] in MATCHABLE_EDGE_TYPES
        segments = packing_segments(e)
        assert set(segments) <= adjacency
        if e["type"] == "weak_bypass":
            inside = interior_nodes(e)
            assert inside and all(is_weak(nodes[x]) and x not in matched_nodes for x in inside)
            assert all(supported_endpoint(nodes[x]) for x in (e["lower"], e["upper"]))
            assert len({(nodes[x]["axis_order"], nodes[x]["branch_id"])
                        for x in (e["lower"], *inside, e["upper"])}) == 1
            assert all(nodes[y]["parent_node"] == x and nodes[x]["height"] < nodes[y]["height"]
                       for x, y in segments)
        assert used.isdisjoint(segments), (e["id"], used.intersection(segments))
        used.update(segments)


def validate_pairs(a, b, nodes, edges):
    mapping = {r["source_node"]: r["target_node"] for r in nodes if r["status"] == "matched"}
    assert len(mapping) == sum(r["status"] == "matched" for r in nodes)
    assert len(mapping) == len(set(mapping.values()))
    assert set(mapping) <= {n["id"] for n in a["nodes"]}
    assert set(mapping.values()) <= {n["id"] for n in b["nodes"]}
    left, right = ancestors(a), ancestors(b)
    assert all(compatible(x, y, left, right) for x, y in itertools.combinations(mapping.items(), 2))
    src, dst = ({e["id"]: e for e in scan["edges"]} for scan in (a, b))
    pairs = [(src[r["source_edge"]], dst[r["target_edge"]])
             for r in edges if r["status"] == "matched"]
    for x, y in pairs:
        assert all(mapping.get(x[key]) == y[key] for key in ("lower", "upper"))
    packed_edges(a, [x for x, _ in pairs], mapping.keys())
    packed_edges(b, [y for _, y in pairs], set(mapping.values()))
