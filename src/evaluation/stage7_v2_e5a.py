"""WUR v2 externally scaled prediction with isolated TreeQSM and one-time scoring."""
from itertools import combinations
import argparse
import math

import numpy as np

from stage5_pcc_v4_treeqsm_adapter import verify
from stage7_e5a_wur import metrics, segment_path
from stage7_v2_execution import (
    FROZEN, PROTOCOL, ROOT, V1, now, out, put, read, ref, rows, sha, table, verify_seal,
)
from stage7_v2_geometry import laser_input, measure, scaled

HOME = out(41)
CLEAN = out(41, V1) / "geometry_input"
PRED = HOME / "predictions"
WIN = HOME / "unblinded"
BOOK = ref(41)
SINGLE = {"independent_spline": "PC_Independent_Spline", "azimuth_balanced_only": "PC_Azimuth_Balanced",
          "PCC": "PC_PCC_SingleDate", "TreeQSM": "PC_TreeQSM_Stem"}


def predict():
    contract = read(PROTOCOL)["E5a"]
    config = read(FROZEN)
    verify(config["treeqsm"])
    manifest = rows(CLEAN / "manifest.csv")
    journal = PRED / "plant_predictions"
    for item in manifest:
        plant = item["plant_id"]
        journal_file = journal / f"{plant}.json"
        if journal_file.exists():
            continue
        data = read(CLEAN / f"{plant}.json")
        points = np.load(CLEAN / f"{plant}.npy", mmap_mode="r", allow_pickle=False)
        result = []
        for a, b in data["eligible_endpoint_pairs"]:
            path = segment_path(data["nodes"], str(a), str(b))
            inputs, r0 = laser_input(path, points, config, contract["r0_quantile"])
            length = inputs[0].length
            adapted, kappa = scaled(config, contract, r0, length, preserve_seedlings=True)
            node = data["nodes"][str(b)]
            parent = data["nodes"][str(node["parent"])]
            chord = math.dist(path[0], path[-1])
            key = f"{plant}_{a}_{b}"
            common = dict(plant_id=plant, node_id=b, lower_node_id=a, r0_mm=r0, kappa=kappa,
                          L_axis_mm=length, gap_threshold_mm=adapted["support"]["max_gap_mm"])
            gross = {"WUR_Edge_Chord": math.dist(node["xyz_mm"], parent["xyz_mm"]),
                     "Attachment_Chord_D": chord, "Published_Skeleton_Path": length}
            for method, value in gross.items():
                result.append(dict(**common, method=method, status="full", reason="", length_mm=value,
                    D_mm=chord, Q_mm=value-chord, support_fraction=1., confidence=1.,
                    geometry_input="published_skeleton"))
            folder = PRED / "treeqsm_fits" / key
            detail = PRED / "fit_receipts" / f"{key}.json"
            if detail.exists():
                fits = read(detail)["fits"]
            else:
                fits = measure(inputs, r0, adapted, folder, key)
                put(detail, dict(case=common, tips_mm=path[[0, -1]].tolist(), fits=fits))
            for stem, method in SINGLE.items():
                row = fits[stem]
                support = row.get("support_fraction", row.get("official_surface_coverage"))
                result.append(dict(**common, method=method, status=row["status"], length_mm=row.get("S_mm"),
                    D_mm=chord, Q_mm=row.get("Q_mm"), support_fraction=support, confidence=support,
                    reason=row.get("reason", "" if row["status"] == "full" else row["status"]),
                    geometry_input="WUR_XYZ_geometry_no_camera_provenance"))
        put(journal_file, result)
        print(f"{plant}: {len(result)} predictions", flush=True)
    entries = [r for p in manifest for r in read(journal / f"{p['plant_id']}.json")]
    if len(entries) != len(contract["methods"]) * contract["enrolled"]:
        raise RuntimeError("WUR denominator differs from prereregistration")
    table(PRED / "e5a_predictions.csv", entries, sealed=True)


def score(prediction):
    cfg = read(PROTOCOL)["E5a"]
    seal_path, sealed = verify_seal("e5a")
    if prediction.relative_to(ROOT).as_posix() not in sealed["files"]:
        raise RuntimeError("Scorer input does not match sealed files")
    home = WIN
    put(home / "unblind_started.json", dict(at=now(), seal_sha256=sha(seal_path)))
    book = rows(BOOK / "wur_eligibility_and_manual_lengths.csv")
    prediction_rows = rows(prediction)
    keyed = {(r["plant_id"], r["node_id"], r["method"]): r for r in prediction_rows}
    detailed, long, bend_evidence = [], [], []
    for r in book:
        plant, vid = r["plant_id"], r["node_id"]
        detail = dict(r)
        if r["eligible"] == "1":
            delta = {}
            for method in cfg["methods"]:
                p = keyed[plant, vid, method]
                value = float(p["length_mm"]) if p["status"] == "full" else None
                err = value - float(r["manual_length_mm"]) if value is not None else None
                record = dict(**p, manual_length_mm=float(r["manual_length_mm"]), signed_error_mm=err,
                              qualification=r["status"])
                long.append(record)
                detail.update({f"{method}_status": p["status"], f"{method}_mm": value, f"{method}_error_mm": err})
                delta[method] = err
            q = float(keyed[plant, vid, "Published_Skeleton_Path"]["Q_mm"])
            if not math.isclose(q, float(r["first_stage_arc_chord_difference_mm"]), abs_tol=5.1e-5):
                raise RuntimeError(f"Frozen WUR numerical replay failed: {plant}/{vid}")
            bend_evidence.append(dict(plant_id=plant, node_id=vid, endpoint_stratum=r["status"],
                path_minus_chord_mm=q, above_1mm=int(q > 1), above_2mm=int(q > 2), above_5mm=int(q > 5),
                chord_error_mm=delta["Attachment_Chord_D"], path_error_mm=delta["Published_Skeleton_Path"],
                pcc_error_mm=delta["PC_PCC_SingleDate"], treeqsm_error_mm=delta["PC_TreeQSM_Stem"],
                ruler_convention="arc_or_chord_unspecified_and_leaf_or_truss_not_distinguished"))
        detailed.append(detail)
    all_eligible = {(row["plant_id"], row["node_id"]) for row in bend_evidence}
    full = {m: {(r["plant_id"], r["node_id"]): r for r in long
                if r["method"] == m and r["status"] == "full"} for m in cfg["methods"]}
    common = set.intersection(*(set(r) for r in full.values()))
    curves = {(row["plant_id"], row["node_id"]) for row in bend_evidence if row["above_5mm"]}
    strata = {"all_eligible": all_eligible, "curved_above_5mm": curves,
              "straight_or_low_bend": all_eligible-curves, "common_all_methods": common}
    summaries, paired = [], []
    for method, records in full.items():
        for stratum, keys in strata.items():
            found = [records[k] for k in sorted(keys.intersection(records))]
            values = metrics([r["signed_error_mm"] for r in found])
            qs = [float(r["Q_mm"]) for r in found]
            summaries.append(dict(method=method, stratum=stratum, denominator=len(keys),
                coverage=values["n"]/len(keys) if keys else None, **values,
                Q_mean_mm=float(np.mean(qs)) if qs else None, Q_median_mm=float(np.median(qs)) if qs else None))
    for left, right in combinations(cfg["methods"], 2):
        for key, overlap in (("pairwise_available", set(full[left]) & set(full[right])),
                             ("all_methods_common", common)):
            a = np.array([full[left][k]["signed_error_mm"] for k in sorted(overlap)])
            b = np.array([full[right][k]["signed_error_mm"] for k in sorted(overlap)])
            paired.append(dict(method=left, comparator=right, scope=key, common_n=len(overlap),
                               plant_n=len({k[0] for k in overlap}),
                               mean_delta_abs_error_mm=float((abs(a)-abs(b)).mean()) if len(a) else None,
                               median_delta_abs_error_mm=float(np.median(abs(a)-abs(b))) if len(a) else None,
                               mean_signed_delta_mm=float((a-b).mean()) if len(a) else None,
                               interpretation="descriptive_only" if len(a) else "insufficient_common_n"))
    q = np.array([r["path_minus_chord_mm"] for r in bend_evidence])
    if len(curves) != cfg["curved"]:
        raise RuntimeError("Frozen WUR curvature count does not reproduce")
    table(home / "e5a_wur_v2_per_internode_rows.csv", detailed)
    table(home / "e5a_wur_v2_method_summary.csv", summaries)
    table(home / "e5a_wur_curved_stem_evidence.csv", bend_evidence)
    table(home / "e5a_wur_per_method_long.csv", long)
    table(home / "e5a_wur_v2_paired_comparisons.csv", paired)
    table(home / "e5a_rgb_metric_eligibility.csv", rows(BOOK / "wur_rgb_metric_reference.csv"))
    put(home / "e5a_wur_curvature_summary.json", dict(n=len(q), above_5mm=len(curves),
        all_median_mm=float(np.median(q)), curved_only_median_mm=float(np.median(q[q > 5])),
        maximum_mm=float(q.max()), above_1mm=int((q > 1).sum()), above_2mm=int((q > 2).sum()),
        inventory_plants=14, eligible_plants=len({k[0] for k in all_eligible}), rgb_scoreable=0,
        rgb_fixed_denominator=47, all_methods_common_n=len(common)))
    previous = {(r["method"], r["stratum"]): r for r in rows(
        out(41, V1) / "unblinded/e5a_wur_method_summary.csv")}
    fields = ("denominator", "n", "coverage", "mae_mm", "rmse_mm", "signed_bias_mm", "median_ae_mm")
    dual = []
    for record in summaries:
        old = previous[record["method"], record["stratum"]]
        dual.append(dict(method=record["method"], stratum=record["stratum"],
                        **{f"v1_{k}": old[k] for k in fields},
                        **{f"v2_{k}": record[k] for k in fields}))
    table(home / "e5a_wur_v1_vs_v2_dual_column.csv", dual)
    put(home / "unblind_completed.json", dict(at=now(), seal_sha256=sha(seal_path), reference_sha256=sha(
        BOOK / "wur_eligibility_and_manual_lengths.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    if parser.parse_args().action == "predict":
        predict()
    else:
        score(PRED / "e5a_predictions.csv")
