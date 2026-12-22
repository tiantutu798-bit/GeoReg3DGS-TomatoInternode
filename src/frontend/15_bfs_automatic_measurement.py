"""Run the BFS model-only candidate association, then score frozen predictions."""
import argparse
from collections import Counter
import csv
from datetime import date
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP / "results"
BATCH = "20261202_bfs_automatic_v5"
NEGATIVE_WINDOWS = (("05-27", "05-29"), ("05-29", "06-12"))
ASSOCIATION_FIELDS = (
    "date_from", "date_to", "source_edge", "target_edge", "coordinate_mode",
    "predicted_height_mm", "score", "margin", "status",
)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows, fields=None):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return json.loads(path.read_text())


def save(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def elapsed_days(first, last):
    return (date.fromisoformat("2025-" + last) - date.fromisoformat("2025-" + first)).days


def branch(day, backend, version):
    folder = ROOT / "14" / version / ("BFS_2025-" + day) / backend
    nodes = read(folder / "nodes.csv")
    sections = read(folder / "sections.csv")
    edges = read(folder / "edges.csv")
    by_node = {n["node"]: n for n in nodes}
    by_lower = {edge["lower"]: edge for edge in edges}
    by_upper = {edge["upper"]: edge for edge in edges}
    for edge in edges:
        edge["height"] = float(np.mean([float(by_node[edge[k]]["height_mm"]) for k in ("lower", "upper")]))
        for col in ("chord_mm", "confidence"):
            edge[col] = float(edge[col])
    for edge in edges:
        neighbors = (by_upper.get(edge["lower"]), by_lower.get(edge["upper"]))
        edge["neighbor_ratios"] = [
            neighbor["chord_mm"] / edge["chord_mm"] if neighbor else None for neighbor in neighbors
        ]
    return dict(nodes=nodes, edges=edges, top=float(sections[-1]["height_mm"]) if sections else None)


def automatic_association(one, two, first, last):
    before, after = one["edges"], two["edges"]
    old_top, new_top = one["top"], two["top"]
    elapsed = elapsed_days(first, last)
    difference = new_top - old_top if old_top is not None and new_top is not None else 0.
    apex_mode = old_top is not None and difference < -max(16., .20 * old_top)
    gate = (7. + .20 * elapsed) if apex_mode else (2.8 + .18 * elapsed)
    mode = "apex_relative" if apex_mode else "board_height"
    rows = []
    targets = {candidate["edge"]: candidate for candidate in after}
    for edge in before:
        # Allow axial extension above an existing organ under the changing-base
        # hypothesis. Use local chord ratios to discriminate neighboring edges.
        height = edge["height"] + (difference - 1.2 * elapsed if apex_mode else 0.)
        scores = []
        for candidate in after:
            ratio = candidate["chord_mm"] / edge["chord_mm"]
            h_error = abs(candidate["height"] - height)
            if h_error > gate or not .60 <= ratio <= 1.67:
                continue
            neighbor_changes = [
                abs(np.log(y / x)) for x, y in zip(edge["neighbor_ratios"], candidate["neighbor_ratios"])
                if x is not None and y is not None
            ]
            topology = .23 * np.median(neighbor_changes) if neighbor_changes else 0.
            score = h_error / gate + .55 * abs(np.log(ratio)) + topology
            if edge["organ_angle_deg"] and candidate["organ_angle_deg"]:
                score += .035 * abs(float(edge["organ_angle_deg"]) - float(candidate["organ_angle_deg"])) / 180
            if score <= 1.05:
                scores.append((float(score), candidate["edge"]))
        scores.sort()
        best = scores[0] if scores else (None, "")
        margin = scores[1][0] - best[0] if len(scores) > 1 else None
        status = "no_plausible_neighbor" if not scores else "ambiguous" if margin is not None and margin < .16 else "matched"
        rows.append(dict(date_from=first, date_to=last, source_edge=edge["edge"],
                         target_edge=best[1] if status == "matched" else "", coordinate_mode=mode,
                         predicted_height_mm=height, score=best[0], margin=margin, status=status))

    # Reject competing or crossing links, preferring a unique stronger link.
    # The axial ordering of surviving edges is therefore preserved.
    proposals = sorted((r for r in rows if r["target_edge"]), key=lambda r: r["score"])
    source_height = {edge["edge"]: edge["height"] for edge in before}
    for i, row in enumerate(proposals):
        if not row["target_edge"]:
            continue
        for other in proposals[i + 1:]:
            if not other["target_edge"]:
                continue
            delta_source = source_height[row["source_edge"]] - source_height[other["source_edge"]]
            delta_target = targets[row["target_edge"]]["height"] - targets[other["target_edge"]]["height"]
            if delta_source * delta_target <= 0:
                other.update(status="competing_or_crossing_link", target_edge="")
                if other["score"] - row["score"] < .16:
                    row.update(status="competing_or_crossing_link", target_edge="")
                    break
    return rows


def without_edge(scan, withheld):
    removed = next(e for e in scan["edges"] if e["edge"] == withheld)
    remaining = []
    for edge in scan["edges"]:
        if edge["edge"] == withheld:
            continue
        below, above = edge["neighbor_ratios"]
        if edge["lower"] == removed["upper"]:
            below = None
        if edge["upper"] == removed["lower"]:
            above = None
        remaining.append(dict(edge, neighbor_ratios=[below, above]))
    return dict(scan, edges=remaining)


def ordered_apex_association(one, two, first, last, limit=24):
    """Align the crown-down edge sequences, permitting skips at either end."""
    before, after = (sorted(scan["edges"], key=lambda e: -e["height"])[:limit] for scan in (one, two))
    costs = np.full((len(before), len(after)), np.inf)
    for i, source in enumerate(before):
        for j, target in enumerate(after):
            length = abs(np.log(target["chord_mm"] / source["chord_mm"]))
            if length > np.log(1.67):
                continue
            neighbors = [abs(np.log(y / x)) for x, y in zip(source["neighbor_ratios"], target["neighbor_ratios"])
                         if x is not None and y is not None]
            topology = np.mean(neighbors) if neighbors else 0.
            rank = min(abs(i - j) / 5., 1.)
            costs[i, j] = .55 * length + .25 * topology + .15 * rank

    def align(excluded=None):
        gap = .32
        n, m = costs.shape
        total = np.zeros((n + 1, m + 1))
        total[:, 0] = gap * np.arange(n + 1)
        total[0, :] = gap * np.arange(m + 1)
        step = np.zeros((n + 1, m + 1), dtype=int)
        step[:, 0] = 1
        step[0, :] = 2
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = costs[i - 1, j - 1] if (i - 1, j - 1) != excluded else np.inf
                options = (total[i - 1, j - 1] + cost, total[i - 1, j] + gap, total[i, j - 1] + gap)
                step[i, j] = np.argmin(options)
                total[i, j] = options[step[i, j]]
        pairs = {}
        i, j = n, m
        while i or j:
            move = step[i, j]
            if move == 0:
                pairs[i - 1] = j - 1
            i -= move != 2
            j -= move != 1
        return total[n, m], pairs

    best, pairs = align()
    rows = []
    for i, edge in enumerate(before):
        j = pairs.get(i)
        margin = align(excluded=(i, j))[0] - best if j is not None else None
        status = "sequence_skip" if j is None else "sequence_ambiguous" if margin < .10 else "matched"
        rows.append(dict(date_from=first, date_to=last, source_edge=edge["edge"],
                         target_edge=after[j]["edge"] if status == "matched" else "",
                         coordinate_mode="apex_ordered_sequence", predicted_height_mm=None,
                         score=float(costs[i, j]) if j is not None else None, margin=margin, status=status))
    return rows


def predict_whole_scan(output, get_scan, triple):
    first, middle, last = triple
    # The entire source state is checkpointed and restored. The middle date is
    # a scenario identifier and never sent to the scan loader.
    checkpoint = output / "whole_scan_gap_checkpoint.json"
    source = get_scan(first)
    save(checkpoint, dict(observed_date=first, withheld_scan=middle,
                          source=dict(edges=source["edges"], top=source["top"])))
    restored = load(checkpoint)
    final = get_scan(last)
    old_top, new_top = restored["source"]["top"], final["top"]
    apex_mode = (old_top is not None and new_top is not None
                 and new_top - old_top < -max(16., .20 * old_top))
    associate = ordered_apex_association if apex_mode else automatic_association
    prediction = associate(restored["source"], final, first, last)
    write(output / "whole_scan_gap_predictions.csv", prediction, ASSOCIATION_FIELDS)
    save(output / "whole_scan_gap_inputs.json",
         dict(observed_scans=[first, last], withheld_scan=middle, elapsed_days=elapsed_days(first, last),
              association_method=associate.__name__, source_top_mm=old_top, final_top_mm=new_top))


def predict(output, backend, batch, early, triple):
    whole = load(output / "whole_scan_gap_inputs.json")
    if whole["observed_scans"] != [triple[0], triple[2]] or whole["withheld_scan"] != triple[1]:
        raise ValueError("Whole-scan predictions must be generated separately before ordinary prediction")
    windows = [early, *zip(triple, triple[1:]), *NEGATIVE_WINDOWS]
    scans = {day: branch(day, backend, batch) for day in dict.fromkeys(day for pair in windows for day in pair)}
    matches = [row for first, last in windows
               for row in automatic_association(scans[first], scans[last], first, last)]
    write(output / "automatic_associations.csv", matches, ASSOCIATION_FIELDS)
    first, middle, last = triple
    source, midpoint, final = (scans[day] for day in triple)
    changed_base = source["top"] is None or midpoint["top"] is None or (
        midpoint["top"] - source["top"] < -max(16., .20 * source["top"])
    )
    anchor = first if changed_base else middle
    checkpoint = output / "organ_level_gap_checkpoint.json"
    save(checkpoint, dict(last_observed_edge_date=first, middle_geometry_date=anchor,
                          source=dict(edges=source["edges"], top=scans[anchor]["top"])))
    restored = load(checkpoint)
    resumed = {r["source_edge"]: r for r in automatic_association(
        restored["source"], final, restored["middle_geometry_date"], last)}
    organ = []
    for withheld in midpoint["edges"]:
        observed = without_edge(midpoint, withheld["edge"])
        for row in automatic_association(source, observed, first, middle):
            recovery = resumed[row["source_edge"]]
            organ.append(dict(source_edge=row["source_edge"], middle_withheld=withheld["edge"],
                              middle_association=row["target_edge"], middle_decision=row["status"],
                              direct_gap_candidate=recovery["target_edge"],
                              direct_gap_mode=recovery["coordinate_mode"],
                              direct_gap_decision=recovery["status"], middle_geometry_used=not changed_base))
    save(output / "organ_level_gap_predictions.json", organ)
    save(output / "prediction_manifest.json", dict(backend=backend, batch=batch, windows=windows,
                                                  triple=triple, whole_scan_predictions_before_middle_load=True))


def spatial_evaluation(day, data, accept):
    nodes, edges = data["nodes"], data["edges"]
    reference = ROOT / "11" / "20261202_bfs_followup" / ("BFS_2025-" + day) / "AI_B0_result"
    target = read(reference / "nodes.csv")
    truth = float(load(reference / "status.json")["chord_mm"])

    def xyz(rows):
        return np.asarray([[float(row[k]) for k in ("x_mm", "y_mm", "z_mm")] for row in rows]).reshape(-1, 3)

    errors = np.linalg.norm(xyz(target)[:, None, :] - xyz(nodes)[None, :, :], axis=2)
    ids, col = linear_sum_assignment(errors)
    mapped = {i: (nodes[c]["node"], float(errors[i, c])) for i, c in zip(ids, col)}
    a, da = mapped.get(0, ("", None))
    b, db = mapped.get(1, ("", None))
    edge = next((e for e in edges if e["lower"] == a and e["upper"] == b), None)
    accepted = edge is not None and max(da, db) <= accept["endpoint_distance_mm"]
    diff = edge["chord_mm"] - truth if edge else None
    return dict(date=day, lower_node=a, upper_node=b, lower_endpoint_error_mm=da, upper_endpoint_error_mm=db,
                reference_B0_chord_mm=truth, adjacent_candidate=bool(edge), automatically_covered=accepted,
                edge=edge["edge"] if accepted else "", auto_chord_mm=edge["chord_mm"] if edge else None,
                chord_error_mm=diff, chord_gate_pass=accepted and abs(diff) <= accept["chord_error_mm"],
                chord_relaxed_pass=accepted and abs(diff) <= 1.50)


def score_negative_windows(matches, windows, scored_windows):
    ledger = EXP / "reference" / "07" / "20261202_v2_3fold"
    eligible = Counter((q["date_from"], q["date_to"]) for q in read(ledger / "eligible_pairs_detailed_v2.csv")
                       if q["plant"] == "BFS" and q["score_eligible"] == "1")
    reviews = {(q["date_from"], q["date_to"]): q["status"]
               for q in read(ledger / "date_pair_candidates_v2.csv") if q["plant"] == "BFS"}
    rows = []
    for first, last in windows:
        count = sum(bool(q["target_edge"]) for q in matches if (q["date_from"], q["date_to"]) == (first, last))
        key = ("2025-" + first, "2025-" + last)
        denominator = eligible[key]
        status = reviews.get(key, "missing_review")
        scored = (first, last) in scored_windows
        rows.append(dict(date_from=first, date_to=last, reference_review_status=status,
                         zero_reference_eligible=denominator == 0 and status == "reviewed_zero_eligible_pairs",
                         predicted_pairs=count, eligible_reference_denominator=denominator, delta_L_scored=scored))
    return rows


def score_gaps(output, daily, triple):
    source, middle, final = (daily[day]["edge"] for day in triple)
    organ_predictions = load(output / "organ_level_gap_predictions.json")
    organ = next((q for q in organ_predictions if q["source_edge"] == source and q["middle_withheld"] == middle), None)
    whole = next((q for q in read(output / "whole_scan_gap_predictions.csv") if q["source_edge"] == source), None)
    inputs = load(output / "whole_scan_gap_inputs.json")
    record = dict(organ_level_gap=dict(source=source, middle_withheld=middle, expected_final=final, status="not_evaluable"),
                  whole_scan_gap=dict(source=source, expected_final=final, status="not_evaluable", **inputs))
    if organ:
        record["organ_level_gap"].update(organ)
        if final:
            accepted = not organ["middle_association"] and organ["direct_gap_candidate"] == final
            record["organ_level_gap"]["status"] = "pass" if accepted else "failed_end_to_end_recovery"
    if whole:
        record["whole_scan_gap"].update(direct_gap_candidate=whole["target_edge"],
                                        direct_gap_mode=whole["coordinate_mode"], direct_gap_decision=whole["status"])
        if final:
            record["whole_scan_gap"]["status"] = "pass" if whole["target_edge"] == final else "failed_end_to_end_recovery"
    save(output / "automatic_gap_evaluation.json", record)


def score(output, acceptance):
    manifest = load(output / "prediction_manifest.json")
    matches = read(output / "automatic_associations.csv")
    windows, triple = manifest["windows"], manifest["triple"]
    days = dict.fromkeys(day for pair in windows[:3] for day in pair)
    daily = {d: spatial_evaluation(d, branch(d, manifest["backend"], manifest["batch"]), acceptance) for d in days}
    write(output / "automatic_endpoint_evaluation.csv", list(daily.values()))
    results = []
    for first, last in windows[:3]:
        left, right = daily[first], daily[last]
        row = next((q for q in matches if (q["date_from"], q["date_to"], q["source_edge"]) ==
                    (first, last, left["edge"])), None)
        identity = bool(row and right["edge"] and row["target_edge"] == right["edge"])
        delta = right["auto_chord_mm"] - left["auto_chord_mm"] if identity else None
        truth = right["reference_B0_chord_mm"] - left["reference_B0_chord_mm"]
        results.append(dict(date_from=first, date_to=last, aligned_source=left["edge"], aligned_target=right["edge"],
                            predicted_target=row["target_edge"] if row else "", correct_identity=identity,
                            auto_delta_mm=delta, auto_rate_mm_d=delta / elapsed_days(first, last) if identity else None,
                            B0_reference_delta_mm=truth, delta_error_mm=delta - truth if identity else None,
                            both_chords_pass=identity and left["chord_gate_pass"] and right["chord_gate_pass"]))
    write(output / "automatic_window_evaluation.csv", results)
    scored_windows = {(r["date_from"], r["date_to"]) for r in results if r["auto_delta_mm"] is not None}
    write(output / "automatic_negative_control_evaluation.csv", score_negative_windows(matches, windows[3:], scored_windows))
    score_gaps(output, daily, triple)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("predict-whole-scan", "predict", "score"), required=True)
    parser.add_argument("--backend", choices=("b1", "b2"))
    parser.add_argument("--branch-batch", default=BATCH)
    parser.add_argument("--branch-suffix", default="attachment")
    args = parser.parse_args()
    config = load(EXP / "configs" / "phase2_bfs_automatic.json")
    if args.mode == "score":
        score(args.output, config["acceptance"])
    else:
        if not args.backend:
            parser.error("--backend is required in prediction mode")
        backend = args.backend + "_" + args.branch_suffix
        triple = tuple(config["recovery_dates"])
        if args.mode == "predict-whole-scan":
            args.output.mkdir(parents=True, exist_ok=True)
            predict_whole_scan(args.output, lambda day: branch(day, backend, args.branch_batch), triple)
        else:
            predict(args.output, backend, args.branch_batch, tuple(config["measurement_dates"]), triple)


if __name__ == "__main__":
    main()
