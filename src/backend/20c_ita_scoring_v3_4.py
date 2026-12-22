"""Score frozen predictions against the v3.4 reference without modifying the prediction pipeline."""
import argparse
from collections import Counter, defaultdict
from importlib import import_module
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ita_common import EXP, METHODS, RESULTS, csv_read, csv_write, load, save, validate_pairs, windows
from ita_registration import read_cloud, register_rigid

v2 = import_module("20_ita_scoring")
refs = import_module("06_07_build_v3_4_final_ledgers")
OUT = refs.LEDGER / "审计/评分"
V6 = "20261202_ita_bfs_full11_v6"
INVENTORY = {(r["plant"], r["date"]): r for r in csv_read(EXP / "results/02/20261201_182014_ae571vez/scans.csv")}
TAUS = (2.5, 3.5)


def load_plant(plant):
    daily = defaultdict(dict)
    edges = defaultdict(dict)
    for r in csv_read(refs.led.ROOTED / plant / "nodes.csv"):
        daily[r["date"]][r["node_id"]] = [float(r[k + "_mm"]) for k in "xyz"]
    for r in csv_read(refs.led.ROOTED / plant / "day_edges.csv"):
        if r["contains_root"] == "0":
            edges[r["date"]][r["a"], r["b"]] = float(r["graph_chord_mm"])
    return daily, edges


def official_day(plant, date, scan, nodes, edges):
    record = INVENTORY[plant, date]
    project = EXP.parent
    if record["graph"]:
        return v2.official_day(scan, project / record["graph"], project / record["ply"])
    source_table = {r["date"]: r for r in csv_read(refs.led.ROOTED / plant / "scans.csv")}
    if source_table[date]["reason"] != "txt_semantic_fallback_no_json":
        raise ValueError(f"No qualified reference coordinate source for {plant} {date}")
    # The Stage 06 fallback centers and the TXT cloud are both in the raw
    # released TXT frame, metres converted to millimetres, with no ROOT transform.
    labeled = np.loadtxt(project / record["annotations"], usecols=(0, 1, 2, 6), ndmin=2)
    xyz = labeled[:, :3] * 1000
    foreground = xyz[:, 2] > 1.8
    source = xyz[foreground]
    stem = xyz[foreground & np.isin(labeled[:, 3], (2, 7))]
    target = read_cloud(EXP / scan["surface"])
    target = target[target[:, 2] > 1.8]
    origin = (np.eye(3), np.zeros(3))
    r, t, info = register_rigid(source, target, initial=origin, threshold=2.8)
    gate = (np.linalg.norm(t) <= 14 and
            np.degrees(Rotation.from_matrix(r).magnitude()) <= 30)
    rigid_ok = bool(gate and info["inlier_rmse_mm"] is not None and info["inlier_rmse_mm"] <= 1.65
                    and min(info["overlap_forward"], info["overlap_reverse"]) >= .58)
    trusted, fallback_ok = rigid_ok, False
    mode = "txt_rigid_registration_pass" if trusted else "txt_rigid_registration_unreliable"
    if not trusted and scan["pose_ok"] and scan["scale_ok"]:
        trial_r, trial_t, audit = v2.silhouette_registration(source, scan, r, t)
        info["multiview"] = audit
        fallback_ok = (audit["status"] == "multiview_fallback_pass" and gate)
        if fallback_ok:
            r, t = trial_r, trial_t
            trusted, mode = True, "txt_multiview_fallback_pass"
    # The annotation's stem and junction surface defines the source mask.
    # A local fit is evaluated independently of the peripheral canopy gate.
    refined_r, refined_t, refinement = v2.stem_surface_icp(stem, target, stem, r, t)
    quality = refinement.get("after", {})
    core_ok = (gate and quality.get("balanced_trimmed_rmse_mm", np.inf) <= 1.25
               and quality.get("forward_coverage", 0.) >= .65
               and quality.get("reverse_coverage", 0.) >= .48)
    if refinement["adopted"] and (trusted or core_ok):
        r, t = refined_r, refined_t
        trusted, mode = True, "txt_stem_surface_refined"
    elif not trusted and core_ok:
        before = refinement["before"]
        core_ok = (before["balanced_trimmed_rmse_mm"] <= 1.25
                   and before["forward_coverage"] >= .65 and before["reverse_coverage"] >= .48)
        if core_ok:
            trusted, mode = True, "txt_stem_surface_consistent"
    mapped = {k: (r @ np.asarray(xyz) + t).tolist() for k, xyz in nodes.items()}
    support = v2.multiview_pair_support(mapped, scan["nodes"], scan) if fallback_ok else None
    info.update(stem_semantic_labels=[2, 7], stem_annotation_points=len(stem),
                stem_surface_refinement=refinement, rigid_registration_reliable=rigid_ok)
    return dict(reference_nodes=mapped, stem_edges=set(edges),
                maps={tau: v2.daily_assignment(mapped, scan["nodes"], tau, support) if trusted else {}
                      for tau in v2.TAUS},
                info=dict(info, status=mode, usable=bool(trusted), rotation=r.tolist(), translation_mm=t.tolist(),
                          source="txt_semantic_fallback", annotation_file=record["annotations"],
                          source_frame="raw_txt_xyz_times_1000_mm"))


def inputs(plant):
    annotated = csv_read(refs.REF / "78条身份裁决与公制资格_v3_4.csv")
    truth = [r for r in annotated if r["plant"] == plant]
    keys = {(r["case_id"], r["persistent_internode_id"]): r for r in truth}
    node_review = defaultdict(dict)
    row_nodes = csv_read(refs.led.ROOTED / plant / "nodes.csv")
    rank = {(r["date"], r["rank"]): r["node_id"] for r in row_nodes}
    for r in csv_read(refs.led.V2CONF / "155条节点人工确认.csv"):
        if r["plant"] == plant and r["decision"] in ("same", "unmatched"):
            w = r["date_from"], r["date_to"]
            node_review[w][r["source_node_id"]] = (rank[w[1], r["target_node"][1:]]
                                                   if r["decision"] == "same" else None)
    negatives = [( (r["date_from"], r["date_to"]), (r["a_from"], r["b_from"]) )
                 for r in csv_read(refs.LEDGER / "all_temporal_edge_candidates_v3_4.csv")
                 if r["plant"] == plant and r["reason"] == "excluded_organ_shed_or_buried"]
    return truth, keys, node_review, negatives


def edge_reviews(truth, negatives):
    reviews = defaultdict(dict)
    for r in truth:
        reviews[r["date_from"], r["date_to"]][r["local_a_from"], r["local_b_from"]] = r["local_a_to"], r["local_b_to"]
    for w, edge in negatives:
        reviews[w].setdefault(edge, None)
    return reviews


def view_at_tau(official, tau):
    return {d: dict(rec, maps={2.5: rec["maps"][tau]}) for d, rec in official.items()}


def metrics(geometry, method, tau, truth, grow, counts, node_positive, tier):
    def prf(kind, denominator):
        tp, predictions = (counts.get(f"{kind}_{k}", 0) for k in ("tp", "scorable_predictions"))
        return {f"{kind}_{k}": v for k, v in dict(
            tp=tp, recall_n=denominator, precision_n=predictions,
            precision=tp / predictions if predictions else None, recall=tp / denominator if denominator else None,
            f1=2 * tp / (denominator + predictions) if denominator + predictions else None,
            target_unlocalized=counts.get(kind + "_unlocalized_target", 0),
            source_unreviewed=counts.get(kind + "_unreviewed_predictions", 0)).items()}
    return dict(geometry=geometry, method=method, tau_node_mm=tau, scoring_tier=tier, N=len(truth), scored_pairs=len(grow),
                **({k: sum(r[k] for r in grow) for k in ("correct_measurable", "delta_success_1mm", "delta_success_1_5mm")}
                   if tier != "v3_4_identity" else {}),
                **(prf("node", node_positive) if not tier.startswith("v3_4_metrology") else {}),
                **(prf("edge", len(truth)) if not tier.startswith("v3_4_metrology") else {}),
                **(dict(false_merges=counts["false_merges"], merge_evaluable=counts["merge_evaluable"],
                        id_switches=counts["identity_switches"], id_evaluable=counts["identity_switch_opportunities"])
                   if not tier.startswith("v3_4_metrology") else {}))


def score_method(frozen, official, plant, geometry, method, pairs, tracks, compare_full_scope=True):
    truth, keys, node_reviews, negatives = inputs(plant)
    scope = set(windows(frozen))
    if not compare_full_scope:
        truth = [r for r in truth if (r["date_from"], r["date_to"]) in scope]
    node_n = sum(v is not None for w in node_reviews for v in node_reviews[w].values()
                 if compare_full_scope or w in scope)
    node_links, edge_links = ({w: v2.seq.ids(records[w], kind) for w in scope}
                              for kind, records in zip(("node", "edge"), pairs))
    for a, b in scope:
        validate_pairs(frozen["scans"][a], frozen["scans"][b], pairs[0][a, b], pairs[1][a, b])
    active = [r for r in truth if (r["date_from"], r["date_to"]) in scope]
    grow = list(v2.main_rows(frozen["scans"], official, active, edge_links, method.startswith("ITA")))
    for row in grow:
        row.update({k: keys[row["case_id"], row["persistent_internode_id"]][k]
                    for k in ("identity_eval_eligible", "metrology_chord_eligible", "metrology_non_bending_shrink_eligible", "apparent_negative_chord_verified", "evaluation_blind_tier")})
    results = []
    for tau in TAUS:
        reference = view_at_tau(official, tau)
        available = [r for r in grow if r["tau_node_mm"] == tau]
        for tier, field in (("historical_full", "historical_full_eligible"),
                            ("v3_4_identity", "identity_eval_eligible"), ("v3_4_metrology", "metrology_chord_eligible"),
                            ("v3_4_metrology_non_bending_shrink","metrology_non_bending_shrink_eligible")):
            use = [r for r in truth if r[field] == "1"]
            use_rows = [r for r in available if field == "historical_full_eligible" or r[field] == "1"]
            counts = None if tier.startswith("v3_4_metrology") else v2.reviewed_metrics(
                frozen, reference, node_links, edge_links, node_reviews, edge_reviews(use, negatives), tracks)
            results.append(metrics(geometry, method, tau, use, use_rows, counts, node_n, tier))
    return grow, results


def frozen_score(output, backend, batch=V6, plant="BFS"):
    v2.verified_freeze(batch)
    args = SimpleNamespace(batch=batch, backend=backend)
    frozen = load(RESULTS / "16" / batch / backend / "candidates_frozen.json")
    if frozen["plant"] != plant or frozen["backend"] != backend:
        raise ValueError("Unexpected frozen scoring scope")
    nodes, edges = load_plant(plant)
    official = {d: official_day(plant, d, scan, nodes[d], edges[d]) for d, scan in frozen["scans"].items()}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "registration.json", {d: rec["info"] for d, rec in official.items()})
    history = { (r["method"], float(r["tau_node_mm"])): r for r in
                csv_read(RESULTS / "21" / batch / "metrics.csv") if r["geometry"] == backend} if batch == V6 and plant == "BFS" else {}
    all_rows, summaries = [], []
    for method in METHODS:
        pair = v2.get_matches(args, method)
        filename = "tracks_nodes.csv" if method == "ITA-Full" else f"{method}_tracks_nodes.csv"
        tr = (csv_read(RESULTS / "19" / batch / backend / filename) if method.startswith("ITA")
              else v2.seq.sequence(frozen, "ITA-Pairwise", pair)["node_tracks"])
        tracks = {(r["date"], r["node"]): r["persistent_node_id"] for r in tr}
        grow, summary = score_method(frozen, official, plant, backend, method, pair, tracks, compare_full_scope=batch == V6 or plant == "CH")
        if history:
            old_rows = csv_read(RESULTS / "20" / batch / backend / method / "growth_pairs.csv")
            key = lambda r: (r["case_id"], r["persistent_internode_id"], float(r["tau_node_mm"]))
            assert len(grow) == len(old_rows)
            for row, old in zip(sorted(grow, key=key), sorted(old_rows, key=key)):
                assert all(("" if row[k] is None else str(row[k])) == value for k, value in old.items()), (method, key(row))
            for row in summary:
                if row["scoring_tier"] == "historical_full":
                    old = history[method, row["tau_node_mm"]]
                    assert all(("" if row[k] is None else str(row[k])) == val for k, val in old.items()), (backend, row, old)
        all_rows.extend(dict(method=method, **r) for r in grow)
        summaries.extend(summary)
    csv_write(output / "growth_rows.csv", all_rows)
    scope = set(windows(frozen))
    csv_write(output / "pair_scope.csv", [
        {**{k: r[k] for k in ("case_id","date_from","date_to","persistent_internode_id",
            "identity_eval_eligible","metrology_chord_eligible","apparent_negative_chord_verified","evaluation_blind_tier")},
         "geometry_coverage": "scored_window" if (r["date_from"], r["date_to"]) in scope else "upstream_missing"}
        for r in inputs(plant)[0]])
    csv_write(output / "metrics.csv", summaries)
    save(output / "regression.json", dict(status="exact_match" if history else "scored", methods=len(METHODS),
         full_metrics_rows=len(history), unrounded_growth_rows=len(all_rows), covered_historical_pairs=summary[0]["N"],
         frozen_prediction_hash_verified=True))
    print(backend, len(all_rows), len(history), "exact match", flush=True)


def selfcheck(output):
    from plyfile import PlyData, PlyElement
    dates = ("2025-06-26", "2025-07-01", "2025-07-03", "2025-07-08", "2025-07-11", "2025-07-16")
    nodes, edges = load_plant("CH")
    truth, _, nreviews, _ = inputs("CH")
    output.mkdir(parents=True, exist_ok=False)
    scans = {}
    transforms = {}
    rng = np.random.default_rng(20261203)
    for d in dates:
        row = INVENTORY["CH", d]
        source = (read_cloud(EXP.parent / row["ply"], 1000.) if row["graph"]
                  else np.loadtxt(EXP.parent / row["annotations"], usecols=(0, 1, 2)) * 1000)
        pts = nodes[d]
        if row["graph"]:
            meta = load(EXP.parent / row["graph"])["meta"]["transform"]
            rot = np.array(meta["rotate"])
            trans = np.array(meta["translate"]) * 1000
            # Synthetic target in a known translated graph frame. The
            # translation preserves the voxel lattice used for registration.
            shift = np.rint(-trans/1.35)*1.35
            source = (source + trans) @ rot.T + shift
            pts = {k: (v + shift).tolist() for k, v in pts.items()}
        else:
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            rot = Rotation.from_rotvec(np.radians(rng.uniform(5,15))*axis).as_matrix()
            shift = rng.normal(size=3)
            shift *= rng.uniform(5,10)/np.linalg.norm(shift)
            transforms[d] = (rot, shift)
            source = source @ rot.T + shift
            pts = {k: (np.asarray(v) @ rot.T + shift).tolist() for k,v in pts.items()}
        points = np.empty(len(source), dtype=[(k, "f8") for k in "xyz"])
        for k, values in zip("xyz", source.T):
            points[k] = values
        p = output / f"{d}.ply"
        PlyData([PlyElement.describe(points, "vertex")]).write(str(p))
        parents = {b: a for a, b in edges[d]}
        scans[d] = dict(nodes=[dict(id=k, xyz=v, parent_node=parents.get(k, "")) for k, v in pts.items()],
            edges=[dict(id=f"{a}>{b}", lower=a, upper=b, chord_mm=chord, type="adjacent") for (a, b), chord in edges[d].items()],
            surface=str(p.relative_to(EXP)), poses="", masks="", scale_ok=True, pose_ok=True)
    frozen = dict(dates=dates, scans=scans)
    official = {d: official_day("CH", d, scan, nodes[d], edges[d]) for d, scan in scans.items()}
    for d, (r, t) in transforms.items():
        rec = official[d]
        assert rec["info"]["usable"], (d, rec["info"])
        expected = scans[d]["nodes"]
        max_error = max(np.linalg.norm(np.asarray(n["xyz"])-rec["reference_nodes"][n["id"]]) for n in expected)
        assert max_error <= 1.75, (d, max_error)
        rec["info"].update(known_rotation=r.tolist(),known_translation_mm=t.tolist(),
                           max_known_node_mapping_error_mm=float(max_error))
    save(output / "registration.json", {d: r["info"] for d, r in official.items()})
    by_window = defaultdict(dict)
    for r in truth:
        by_window[r["date_from"], r["date_to"]][r["local_a_from"], r["local_b_from"]] = r["local_a_to"], r["local_b_to"]
    node_pairs, edge_pairs, tracks = defaultdict(list), defaultdict(list), {}
    for w in windows(frozen):
        for a, b in nreviews[w].items():
            if b:
                node_pairs[w].append(dict(source_node=a, target_node=b, status="matched"))
        for (a, b), (m, n) in by_window[w].items():
            edge_pairs[w].append(dict(source_edge=f"{a}>{b}", target_edge=f"{m}>{n}", status="matched"))
    for d in dates:
        for candidate in scans[d]["nodes"]:
            tracks[d, candidate["id"]] = d + ":" + candidate["id"]
    grow, summary = score_method(frozen, official, "CH", "synthetic_reference_derived", "R0",
                                 (node_pairs, edge_pairs), tracks, compare_full_scope=False)
    fallback = [r for r in grow if any(not INVENTORY["CH", r[x]]["graph"] for x in ("date_from", "date_to"))]
    assert len(fallback) == 23 * len(v2.TAUS)
    csv_write(output / "growth_rows.csv", grow)
    test_counts = dict(Counter(r["failure_code"] for r in fallback))
    assert all(r["delta_success_1mm"] for r in fallback), test_counts
    csv_write(output / "metrics.csv", summary)
    save(output / "connection.json", dict(status="pass", synthetic=True, true_performance_test=False,
         fallback_cases=len(fallback)//len(v2.TAUS), failure_codes_all_node_gates=test_counts,
         settings={d: item["info"] for d, item in official.items()}))
    print("CH", len(fallback)//len(v2.TAUS), "fallback pairs passed", flush=True)


def real_txt_check(output):
    """Apply the existing real-MVS gates with frozen v3.3 registration."""
    nodes, _ = load_plant("CH")
    point_path = refs.review.OUT / "node_points_v3_4.csv"
    observed = csv_read(point_path)
    prior_path = refs.PRIOR / "审计/评分/acceptance_20261203/CH-real-MVS/real_txt_mvs_registration.json"
    accepted = load(prior_path)
    results = {}
    output.mkdir(parents=True, exist_ok=True)
    for date in ("2025-07-01", "2025-07-11"):
        archived = accepted[date]
        assert archived["acceptance_status"] == "passed"
        rotation, translation = np.asarray(archived["rotation"]), np.asarray(archived["translation_mm"])
        mapped = {name: rotation @ np.asarray(xyz) + translation for name, xyz in nodes[date].items()}
        distances = archived["reference_node_to_surface_distance_mm"]
        assert distances.keys() == mapped.keys()
        errors = {}
        for row in observed:
            name = row["node"]
            if row["scan_id"] != f"CH_{date}" or row["repeatable"] != "1" or name not in mapped:
                continue
            if name in errors:
                raise ValueError(f"Duplicate repeatable raw RGB point: {date} {name}")
            xyz = np.array([float(row[k+"_mm"]) for k in "xyz"])
            errors[name] = float(np.linalg.norm(xyz - mapped[name]))
        median_surface = float(np.median(list(distances.values()))) if distances else None
        median_rgb = float(np.median(list(errors.values()))) if errors else None
        max_rgb = max(errors.values(), default=None)
        gates = dict(board=bool(archived["independent_board_pass"]), registration=bool(archived["usable"]),
                     surface=median_surface is not None and median_surface<=1.5,
                     rgb=len(errors)>=2 and (median_rgb<=2.5 or max_rgb<=3.0))
        status = "passed" if all(gates.values()) else "acceptance_incomplete_or_failed"
        results[date] = dict(archived, acceptance_status=status, gates=gates,
                             registration_source=str(prior_path),
                             reference_node_to_surface_median_mm=median_surface,
                             independent_rgb_node_mapping_error_mm=errors,
                             independent_rgb_node_mapping_median_mm=median_rgb,
                             independent_rgb_node_mapping_max_mm=max_rgb)
        print(date, status, archived["status"], flush=True)
    save(output/"real_txt_mvs_registration.json", results)
    return all(r["acceptance_status"] == "passed" for r in results.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("B1", "B2", "CH-selfcheck", "CH-real-MVS"))
    parser.add_argument("--run", default="v3")
    parser.add_argument("--batch", default=V6)
    parser.add_argument("--plant", choices=refs.led.PLANTS, default="BFS")
    args = parser.parse_args()
    if not args.run.replace("_", "").isalnum():
        parser.error("--run must be a simple name")
    output = OUT / args.run / args.mode
    if args.mode == "CH-selfcheck":
        selfcheck(output)
    elif args.mode == "CH-real-MVS":
        if not real_txt_check(output):
            raise SystemExit(1)
    else:
        if not args.batch.replace("_", "").isalnum():
            parser.error("--batch must be a simple name")
        frozen_score(output, args.mode, args.batch, args.plant)


if __name__ == "__main__":
    main()
