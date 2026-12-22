"""Score E5cd strict and laser-adapted predictions once against one human consensus."""
import argparse
from collections import defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path
import sys

from stage7_e5cd_adjudicate_and_score import adjudicate, match_distance, numbers, selftest as prior_selftest
from stage7_execution import verify_seal as verify_v1
from stage7_v2_execution import (
    PROTOCOL, V1, locked, measured, now, out, put, read, ref, rows, sha, table, verify_seal,
)

BOOK = ref(43)
HOME = out(43) / "human_unblinded"
DEST = out("43A") / "human_unblinded"
KEY = ("plant_id", "date", "lower_id", "upper_id")
TIME = ("plant_id", "date_from", "date_to")


def key(row, fields):
    return tuple(row[x] for x in fields)


def metric_reference(chord, arc, ident, metric):
    x = chord.get(ident) if metric == "D_mm" else arc.get(ident)
    return float(x[metric]) if x is not None else None


def compare_condition(version, condition, directories, chord, arc, tolerance):
    batch = V1 if version == "v1_strict" else out(43).name
    short = out(43, batch) / f"condition_{condition}_predictions"
    long = out("43A", batch) / f"condition_{condition}_predictions"
    daily_predictions = defaultdict(list)
    for row in rows(short / "node_predictions.csv"):
        daily_predictions[key(row, ("plant_id", "date"))].append(row)
    assigned = {}
    daily = []
    for ident in sorted(set(directories) | set(daily_predictions)):
        ref_nodes, candidates = directories[ident], daily_predictions[ident]
        good = match_distance(candidates, ref_nodes, tolerance)
        assigned[ident] = {i:j for i,j,_ in good}
        daily.append(dict(version=version, condition=condition, plant_id=ident[0], date=ident[1],
            reference_N=len(ref_nodes), candidates=len(candidates), matched=len(good), **numbers([x[2] for x in good])))
    association = []
    for row in rows(short / "association_predictions.csv"):
        p, a, b = key(row, TIME)
        left = assigned[p, a].get(row["source_perm_id"])
        right = assigned[p, b].get(row["target_perm_id"])
        association.append(dict(row, version=version, reference_source=left, reference_target=right,
                                matched_correctly=int(left is not None and left == right)))
    edges = {(r["edge_key"],r["method"]):r for r in rows(short / "edge_predictions.csv")}
    growth = []
    for row in rows(long / "longitudinal_growth_predictions.csv"):
        p, a, b = key(row, TIME)
        s = tuple(assigned[p, a].get(row[f"source_{x}_id"]) for x in ("lower", "upper"))
        t = tuple(assigned[p, b].get(row[f"target_{x}_id"]) for x in ("lower", "upper"))
        method = row["length_method"]
        values = {}
        if row["status"] == "full":
            if version == "v1_strict":
                r1, r2 = (edges[row[f"{x}_edge"], method] for x in ("source", "target"))
                values = {metric: float(r2[column])-float(r1[column]) for metric, column in
                          (("S_mm", "length_mm"), ("D_mm", "D_mm"), ("Q_mm", "Q_mm"))
                          if r1[column] and r2[column]}
            else:
                values = {metric: float(row["delta_" + metric]) for metric in ("S_mm", "D_mm", "Q_mm")
                          if row["delta_" + metric]}
        for metric in (("D_mm",) if method == "Chord D" else ("S_mm", "D_mm", "Q_mm")):
            values_a = metric_reference(chord, arc, (p, a, *s), metric)
            values_b = metric_reference(chord, arc, (p, b, *t), metric)
            reference = values_b - values_a if s == t and values_a is not None and values_b is not None else None
            value = values.get(metric)
            error = value - reference if reference is not None and value is not None else None
            scope = ("scored_full" if error is not None else
                     "local_only_requires_homologous_manual_subdomain" if row["status"] == "local_only" else
                     "unavailable_full_prediction_or_reference")
            growth.append(dict(row, version=version, metric=metric, human_comparison_status=scope,
                reference_delta_mm=reference if row["status"] == "full" else None,
                signed_error_mm=error, predicted_delta_mm=value))
    return daily, association, growth


def validate_inputs(source, sealed_at):
    allowed = {(r["plant_id"],r["date"]) for r in rows(BOOK / "scan_roster.csv")}
    prepared = []
    for path in source:
        if not path.is_relative_to(BOOK) or path.stat().st_mtime <= sealed_at:
            raise ValueError(f"Human annotation must reside in the annotation pack and postdate both seals: {path}")
        entries = [r for r in rows(path) if r["observer_id"].strip()]
        if not entries or any(key(r, ("plant_id", "date")) not in allowed for r in entries):
            raise ValueError(f"Human annotations are empty or contain unauthorized scans: {path}")
        prepared.append(entries)
    if len({sha(path) for path in source}) != 4:
        raise ValueError("Four independently supplied human annotation files are required")
    return prepared


def score(source):
    # Prove both stores were sealed before any human annotations are opened.
    seal_v1, _ = verify_v1("e5cd")
    seal_v2, _ = verify_seal("e5cd")
    timestamp = max(datetime.fromisoformat(read(path)["sealed_at"]).timestamp() for path in (seal_v1, seal_v2))
    if (HOME / "unblind_started.json").exists():
        raise FileExistsError("The single combined human unblinding has already started")
    rule = read(PROTOCOL)["E5cd"]["concordance"]
    human = validate_inputs(source, timestamp)
    nodes, edges, arcs, rejected, repeat = adjudicate(*human, rule)
    if not nodes:
        raise ValueError("No independent human node observations passed consensus")
    consensus = HOME / "reference_consensus"
    table(consensus / "nodes_consensus.csv", nodes, sealed=True)
    table(consensus / "chord_consensus.csv", edges, KEY + ("D_mm",), sealed=True)
    table(consensus / "arc_consensus.csv", arcs, KEY + ("D_mm","S_mm","Q_mm"), sealed=True)
    table(consensus / "review.csv", rejected, ("key","reason"), sealed=True)
    put(consensus / "repeatability.json", repeat)
    seal = consensus / "reference_sealed.json"
    put(seal, dict(at=now(), input_sha256={str(p):sha(p) for p in source},
                   consensus_sha256={p.name:sha(p) for p in consensus.iterdir()}))
    put(HOME / "unblind_started.json", dict(at=now(), seal_v1=sha(seal_v1), seal_v2=sha(seal_v2),
                                            reference_sha256=sha(seal)))
    directories = defaultdict(list)
    for node in nodes:
        directories[key(node, ("plant_id","date"))].append(node)
    chord, arc = ({key(r, KEY):r for r in items} for items in (edges, arcs))
    daily, associations, growth = [], [], []
    for cond in ("A", "B"):
        for version in ("v1_strict", "v2_laser_adapted"):
            d, a, g = compare_condition(version, cond, directories, chord, arc, rule["node_xyz_mm"])
            daily.extend(d)
            associations.extend(a)
            growth.extend(g)
    grouping = ("condition", "association_method", "length_method", "metric")
    labels = ("v1_strict", "v2_laser_adapted")
    status_summary = []
    for ident, grouped in groupby(sorted(growth, key=lambda r:key(r, grouping)), key=lambda r:key(r, grouping)):
        entries = list(grouped)
        summary = dict(zip(grouping, ident))
        for label in labels:
            chosen = [r for r in entries if r["version"] == label]
            errors = [r["signed_error_mm"] for r in chosen if r["signed_error_mm"] is not None]
            summary.update({f"{label}_{k}":v for k,v in numbers(errors).items()})
            summary[f"{label}_full"] = sum(r["status"] == "full" for r in chosen)
            summary[f"{label}_local_only"] = sum(r["status"] == "local_only" for r in chosen)
        status_summary.append(summary)
    table(HOME / "node_summary_both_versions.csv", daily, ("version","condition","plant_id","date"))
    table(HOME / "association_detail_both_versions.csv", associations, ("version","condition","plant_id"))
    table(DEST / "longitudinal_error_rows_both_versions.csv", growth, ("version","condition","metric"))
    table(DEST / "longitudinal_error_dual_column.csv", status_summary, grouping)
    put(HOME / "unblind_completed.json", dict(at=now(), status="scored_once_against_same_human_consensus",
                                              reference_sha256=sha(seal)))


def selftest():
    checks = prior_selftest()
    ident = "SYNTHETIC", "03-01", "L", "U"
    chord, arc = {ident: {"D_mm": 10.}}, {}
    assert metric_reference(chord, arc, ident, "D_mm") == 10.
    assert metric_reference(chord, arc, ident, "S_mm") is None
    arc[ident] = {"S_mm":12., "Q_mm":2.}
    assert metric_reference(chord, arc, ident, "Q_mm") == 2.
    assert numbers([-2., 2.]) == dict(n=2, MAE_mm=2., RMSE_mm=2., signed_bias_mm=0.)
    return [*checks, "chord_without_arc_reference", "full_S_D_Q_metric_domains", "signed_dual_column_metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--score-in-sandbox", action="store_true", help=argparse.SUPPRESS)
    for field in ("nodes-round-1", "nodes-round-2", "center-round-1", "center-round-2"):
        parser.add_argument(f"--{field}", type=Path)
    args = parser.parse_args()
    if args.self_test:
        result = dict(at=now(), passed=True, fixture="synthetic_test_only", checks=selftest())
        put(out(43) / "unit_test_receipt_v2.json", result)
        print(result)
        return
    source = [args.nodes_round_1, args.nodes_round_2, args.center_round_1, args.center_round_2]
    if not all(source):
        parser.error("Supply the four completed independent human annotation CSV paths")
    source = [p.resolve() for p in source]
    if args.score_in_sandbox:
        score(source)
        return
    from stage7_v2_execution import ordinal_tag
    manifest_v1, frozen_v1 = verify_v1("e5cd")
    _, frozen_v2 = verify_seal("e5cd")
    from stage7_v2_execution import ROOT
    sealed = [ROOT / k for record in (frozen_v1, frozen_v2) for k in record["files"]]
    # Whole sealed prediction folders are needed so both original custody manifests can be verified.
    folders = tuple(out(item, batch) / f"condition_{condition}_predictions"
                    for item in (43, "43A") for batch in (V1, out(43).name) for condition in ("A","B"))
    parents = tuple(sorted({p.parent for p in sealed if not any(p.is_relative_to(folder) for folder in folders)}))
    flags = ("--nodes-round-1", "--nodes-round-2", "--center-round-1", "--center-round-2")
    arguments = ("--score-in-sandbox", *(x for pair in zip(flags, source) for x in pair))
    measured(ordinal_tag("e5cd_future_human_dual_unblind"), Path(__file__).name, arguments,
             writable=(HOME, DEST), readable=(manifest_v1, *folders, *parents, *source, BOOK / "scan_roster.csv"),
             scoring=True)


if __name__ == "__main__":
    main()
