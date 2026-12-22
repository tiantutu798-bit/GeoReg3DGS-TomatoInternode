"""Single-sided laser candidates and native dual-date PCC on matched internodes."""
import argparse
from collections import defaultdict
import math

import numpy as np
from scipy.spatial import cKDTree

from stage5_pcc_v4_centerline import evaluate_pair
from stage5_pcc_v4_treeqsm_adapter import pair_result, verify
from stage7_e5cd_predict import axial_nodes, modal_axis, semantic_nodes, voxel
from stage7_leaf_association import days, fit_registration, make_cloud_cache
from stage7_v2_e5b import record_pair
from stage7_v2_execution import ADAPTER, FROZEN, PROTOCOL, V1, out, put, read, sha, table
from stage7_v2_geometry import laser_input, measure, scaled

SOURCE = out(43, V1)
METHODS = {"Chord D": None, "MST": "MST_sections", "TreeQSM-Stem": "TreeQSM",
           "Independent Spline": "independent_spline", "Azimuth-Balanced": "azimuth_balanced_only", "PCC": "PCC"}
PENDING = "prediction_sealed_pending_human_blind_annotation"
METRICS = ("S_mm", "D_mm", "Q_mm")


def single_graph(plant, day, condition, spec, base, dest):
    ordinal = f"{plant}_{day}"
    xyz = np.load(SOURCE / "condition_a_input" / f"{ordinal}.npy", mmap_mode="r", allow_pickle=False)
    if condition == "A":
        axis, domain = modal_axis(xyz, spec)
        nodes = axial_nodes(axis, domain, spec)
        cloud = domain
        stem = domain[cKDTree(axis).query(domain)[0] < spec["medians_mm"]["core_radius"]] if len(axis) else domain[:0]
    else:
        folder = SOURCE / "condition_b_input"
        meta = read(folder / f"{ordinal}_features.json")
        ids = np.load(folder / f"{ordinal}_ids.npy", mmap_mode="r", allow_pickle=False)
        axis = np.asarray(meta["stem_axis_mm"])
        nodes = semantic_nodes(meta, spec)
        cloud = voxel(xyz[ids > 0], 3.)
        stem = voxel(xyz[ids == 1], spec["voxel_axis_roi_mm"])
    if not len(cloud):
        raise RuntimeError(f"No processed geometry in {ordinal} condition {condition}")
    if not len(axis):
        axis = np.array([np.median(cloud, axis=0)])
    graph = dict(plant=plant, date=day, stem_axis_mm=axis, leaves=nodes, cloud=cloud,
                 edges={})
    records = []
    for a, b in zip(nodes, nodes[1:]):
        tips = np.array([a["axis_point_mm"], b["axis_point_mm"]])
        local = axis[(axis[:,2] > tips[0,2]) & (axis[:,2] < tips[1,2])]
        path = np.vstack((tips[0], local, tips[1]))
        chord = math.dist(*tips)
        identity = str(a["id"]), str(b["id"])
        key = f"{ordinal}_{identity[0]}_{identity[1]}"
        receipt = dest / "fit_receipts" / f"{key}.json"
        inputs, r0 = laser_input(path, stem, base, spec["r0_quantile"])
        adapted, kappa = scaled(base, spec, r0, inputs[0].length)
        fits = (read(receipt)["fits"] if receipt.exists() else
                measure(inputs, r0, adapted, dest / "treeqsm_fits" / key, key, mst=True, skip_unsupported_tree=True))
        chord_values = dict(status="full", S_mm=chord, D_mm=chord, Q_mm=0., endpoints_mm=tips.tolist())
        graph["edges"][identity] = dict(key=key, radius=r0, inputs=inputs,
                                        chord=chord_values, tree=fits["TreeQSM"])
        for name, core in METHODS.items():
            data = fits[core] if core else chord_values
            records.append(dict(plant_id=plant, date=day, condition=condition, edge_key=key,
                lower_id=identity[0], upper_id=identity[1], method=name, status=data["status"],
                D_mm=chord, length_mm=data.get("S_mm"), Q_mm=data.get("Q_mm"),
                support_fraction=data.get("support_fraction", data.get("official_surface_coverage")),
                reason=data.get("reason", "" if data["status"] == "full" else data["status"]),
                r0_mm=r0, kappa=kappa, L_axis_mm=inputs[0].length, gap_threshold_mm=adapted["support"]["max_gap_mm"]))
        if not receipt.exists():
            put(receipt, dict(key=key, r0_mm=r0, kappa=kappa, tips_mm=tips.tolist(), fits=fits))
    return graph, records


def co_support(source, target, base, spec, receipt):
    if receipt.exists():
        return read(receipt)["outputs"]
    r0 = max(source["radius"], target["radius"])
    length = max(source["inputs"][0].length, target["inputs"][0].length)
    config, kappa = scaled(base, spec, r0, length)
    profiles, output = evaluate_pair([source["inputs"], target["inputs"]], config)
    chord_days = [x["chord"] for x in (source, target)]
    chord = dict(status="full", u_interval=[0., 1.], daily=chord_days, reason="",
                 delta={metric: chord_days[1][metric]-chord_days[0][metric] for metric in METRICS})
    tree = pair_result([x["tree"] for x in (source, target)])
    cases = {name: output[core] for name, core in METHODS.items() if core in output}
    cases.update({"Chord D": chord, "TreeQSM-Stem": tree})
    pcc = profiles["PCC"]
    if len(pcc[0][0]) != len(pcc[1][0]) or not np.array_equal(pcc[0][0], pcc[1][0]):
        raise RuntimeError("Native PCC station grids are not common across the two dates")
    valid = [[row["status"] == "supported" for row in profile] for _, profile, _ in pcc]
    put(receipt, dict(evaluator="stage5_pcc_v4_centerline.evaluate_pair",
        source_edge=source["key"], target_edge=target["key"], r0_mm=r0, kappa=kappa, L_axis_mm=length,
        support=config["support"], common_u=pcc[0][0].tolist(), daily_supported=valid,
        common_supported=[a and b for a,b in zip(*valid)], outputs=cases))
    return cases


def prediction(condition):
    dest = out(43) / f"condition_{condition}_predictions"
    longitudinal = out("43A") / f"condition_{condition}_predictions"
    contract = read(PROTOCOL)
    spec, base = read(ADAPTER), read(FROZEN)
    verify(base["treeqsm"])
    seq = defaultdict(list)
    for r in contract["E5cd"]["windows"]:
        seq[r["plant_id"]].append(r)
    all_nodes, all_edges, matches, growth, daily_summary, pair_summary = [], [], [], [], [], []
    methods = contract["E5cd"]["association_methods"]
    for plant, windows in sorted(seq.items()):
        graphs = {}
        for day in sorted({r[c] for r in windows for c in ("date_from", "date_to")}):
            graph, records = single_graph(plant, day, condition, spec, base, dest)
            graphs[day] = graph
            all_edges.extend(records)
            for node in graph["leaves"]:
                x,y,z = node["axis_point_mm"]
                all_nodes.append(dict(plant_id=plant, date=day, condition=condition, node_id=node["id"],
                                      x_mm=x, y_mm=y, z_mm=z, confidence=node["confidence"]))
            for method in METHODS:
                group = [r for r in records if r["method"] == method]
                daily_summary.append(dict(condition=condition, plant_id=plant, date=day, method=method,
                    predicted_nodes=len(graph["leaves"]), candidate_internodes=len(group),
                    valid_full_lengths=sum(r["status"] == "full" for r in group), scope=PENDING))
            print(f"{condition} {plant} {day}: {len(graph['leaves'])} candidate nodes", flush=True)
        make_cloud_cache(graphs.values(), contract["E5b"])
        history = {}
        for window in windows:
            a, b = (graphs[window[k]] for k in ("date_from", "date_to"))
            registration = fit_registration(a, b, contract["E5b"])
            for method in methods:
                group = []
                vals, history[method] = record_pair(a, b, contract["E5b"], registration, method,
                                                    "laser_structure", history.get(method))
                matches.extend(dict(r, condition=condition) for r in vals)
                mapped = {str(x["source_perm_id"]):str(x["target_perm_id"])
                          for x in vals if x["target_perm_id"] is not None}
                for (lo, hi), source in a["edges"].items():
                    target = b["edges"].get((mapped.get(lo), mapped.get(hi)))
                    if target is None:
                        receipt = None
                        solve = {name: dict(status="no_valid_adjacent_pair", delta={}, reason="")
                                 for name in METHODS}
                    else:
                        receipt = longitudinal / "paired_fits" / f"{source['key']}__{target['key']}.json"
                        solve = co_support(source, target, base, spec, receipt)
                    for length_method, output in solve.items():
                        delta = output["delta"] if "delta" in output else {}
                        u = output.get("u_interval")
                        row = dict(condition=condition, plant_id=plant, date_from=a["date"], date_to=b["date"],
                            delta_t_days=days(a["date"], b["date"]), association_method=method,
                            length_method=length_method, source_lower_id=lo, source_upper_id=hi,
                            target_lower_id=mapped.get(lo), target_upper_id=mapped.get(hi), source_edge=source["key"],
                            target_edge=target["key"] if target else None, adjacent_pair=int(target is not None),
                            status=output["status"], reason=output["reason"], u_min=u[0] if u else None,
                            u_max=u[1] if u else None, delta_L_mm=delta.get("D_mm" if length_method == "Chord D" else "S_mm"),
                            delta_S_mm=delta.get("S_mm"), delta_D_mm=delta.get("D_mm"), delta_Q_mm=delta.get("Q_mm"),
                            fit_receipt=receipt.name if receipt else None)
                        group.append(row)
                growth.extend(group)
                for length_method in METHODS:
                    items = [r for r in group if r["length_method"] == length_method]
                    pair_summary.append(dict(condition=condition, plant_id=plant, date_from=a["date"], date_to=b["date"],
                        association_method=method, length_method=length_method, candidate_source_edges=len(items),
                        matched_adjacent_pairs=sum(r["adjacent_pair"] for r in items),
                        full=sum(r["status"] == "full" for r in items), local_only=sum(r["status"] == "local_only" for r in items),
                        scope=PENDING))
    table(dest / "node_predictions.csv", all_nodes, ("plant_id","date","condition","node_id"))
    table(dest / "edge_predictions.csv", all_edges, ("plant_id","date","condition","edge_key","method"))
    table(dest / "association_predictions.csv", matches, ("plant_id","date_from","date_to","condition","method"))
    table(dest / "prediction_coverage_summary.csv", daily_summary)
    table(longitudinal / "longitudinal_growth_predictions.csv", growth,
          ("plant_id","condition","status","delta_L_mm"))
    table(longitudinal / "prediction_coverage_summary.csv", pair_summary)
    put(dest / "prediction_completed.json", dict(condition=condition, status=PENDING, adapter_sha256=sha(ADAPTER),
        days=len(daily_summary)//len(METHODS), windows=sum(map(len, seq.values())), pair_evaluator="native evaluate_pair",
        no_manual_reference_access=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=("A", "B"))
    prediction(parser.parse_args().condition)
