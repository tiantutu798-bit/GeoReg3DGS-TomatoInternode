"""Score eligibility on the BFS-only archived path ledger in a separate process."""

import argparse
from collections import Counter
import csv
from pathlib import Path

from stage5_pcc_bfs_pilot import csv_save, dump, load
from stage5_pcc_bfs_preflight import ROOT, digest


SCREEN = ROOT / "results/31/20261205_stage5_pcc_bfs_reference_screen"
COMPARISON = ROOT / "results/31/20261206_stage5_pcc_bfs_input_comparison"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["date_from"], row["date_to"], row["persistent_internode_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    identity_path = ROOT / "configs/stage3_bfs_ita_v7_3_frozen.json"
    contract = load(identity_path)
    if digest(identity_path) != "7f57d25bea98014fa53f2fa528b46a6ee8b4ffa0c42da68339557292e20b0c5d":
        raise ValueError("Frozen identity contract digest mismatch")
    ledger_file = SCREEN / "bfs_reference_screen_rows.csv"
    ledger = {key(row): row for row in rows(ledger_file)}
    earlier = load(SCREEN / "bfs_reference_screen.json")
    comparison = rows(COMPARISON / "pcc_input_comparison.csv")
    if len(ledger) != earlier["rows"] or len(comparison) != 364:
        raise ValueError("Frozen development ledger or comparison count mismatch")
    pilot_index = load(args.pilot / "pilot_input_audit.json")
    outcomes = rows(args.pilot / "growth_differences.csv") + [
        {**row, "method": "TreeQSM_2.4.1_local_stem_adapter"}
        for row in rows(args.pilot / "treeqsm/treeqsm_differences.csv")
    ]
    methods_by_sample = {}
    for outcome in outcomes:
        methods_by_sample.setdefault(outcome["sample"], {})[outcome["method"]] = outcome["status"]
    predictions = {(row["branch"], row["date_from"], row["date_to"], row["source_edge"], row["target_edge"]): row["sample"]
                   for row in pilot_index["selected"]}
    files = {str(path.relative_to(ROOT)): digest(path) for path in (
        identity_path, ledger_file, SCREEN / "bfs_reference_screen.json",
        COMPARISON / "pcc_input_comparison.csv", COMPARISON / "pcc_input_comparison.json",
        args.pilot / "pilot_input_audit.json", args.pilot / "growth_differences.csv",
        args.pilot / "treeqsm/treeqsm_differences.csv",
    )}
    records, summary = [], {}
    for branch in ("B1", "B2"):
        source = contract["downstream_handoff"][branch]["20"]["growth_rows.csv"]
        path = ROOT / source["path"]
        if digest(path) != source["sha256"]:
            raise ValueError("BFS scoring archive hash mismatch")
        files[source["path"]] = source["sha256"]
        archived = rows(path)
        for tolerance in (2.5, 3.5):
            scoped = {key(row): row for row in archived if row["method"] == "ITA-Full"
                      and float(row["tau_node_mm"]) == tolerance}
            if scoped.keys() != ledger.keys():
                raise ValueError("BFS archived scoring key mismatch")
            group = []
            for ref_key, row in ledger.items():
                score = scoped[ref_key]
                matched = score["correct_measurable"] == "True" and (
                    score["selected_edge_type_from"] == score["selected_edge_type_to"] == "adjacent")
                candidate = predictions.get((branch, *ref_key[:2], score["expected_source"], score["predicted_target"]))
                screen = row["path_pass_both_dates"] == "True"
                group.append({**row, "branch": branch, "tau_mm": tolerance, "upstream_correct_direct": matched,
                              "upstream_failure": score["failure_code"] if not matched else "",
                              "pilot_sample": candidate, "method_outputs": methods_by_sample.get(candidate, {}),
                              "scorable_arc": bool(screen and matched and candidate)})
            records.extend(group)
            archive = [row for row in group if row["path_pass_both_dates"] == "True"]
            summary[f"{branch}_{tolerance}"] = dict(
                path_screened=len(archive), upstream_correct_direct=sum(row["upstream_correct_direct"] for row in archive),
                pilot_arc_scores=sum(row["scorable_arc"] for row in archive),
                path_candidate_failure_counts=dict(Counter(row["upstream_failure"] for row in archive)),
                delta_S_MAE_mm=None, delta_S_RMSE_mm=None, delta_S_signed_bias_mm=None,
                delta_Q_MAE_mm=None, delta_Q_RMSE_mm=None, delta_Q_signed_bias_mm=None)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    csv_save(out / "bfs_reference_and_failures.csv", records)
    dump(out / "bfs_scoring_summary.json", dict(
        scope="BFS_development_scoring_only", identities=len(ledger),
        metric_chords=sum(row["metrology_chord_eligible"] == "True" for row in ledger.values()),
        same_source_paths=earlier["both_dates_same_source_path_screen"],
        both_path_and_metric=earlier["both_dates_path_and_chord_metrology"],
        cross_version_archive_rows=len(comparison), formal_reference_freeze=False, scores=summary, files_sha256=files))
    print({name: (rec["upstream_correct_direct"], rec["path_screened"]) for name, rec in summary.items()})


if __name__ == "__main__":
    main()
