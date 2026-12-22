"""Score immutable ITA predictions against the formal reference and five B0 diagnostics."""
from collections import Counter, defaultdict
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from ita_common import (EXP, METHODS, RESULTS, candidate_data, csv_read, csv_write, days, folder,
                        frozen_hashes, init, load, MATCHABLE_EDGE_TYPES, parser, save, validate_pairs, windows)
from ita_registration import read_cloud, register_rigid, rigid_fit, transform, voxel_sample
from phase2_geometry import project
from run_ita_pilot_predictions import artifacts

REVIEW = EXP / "reference/06/20261202_v2_人工复标核验"
LEDGER = EXP / "reference/07/20261202_v2_3fold"
TAUS = (1.75, 2.5, 3.5)
FAILURES = ("pose_fail", "scale_fail", "endpoint_unattributed", "oversegmented_unmerged",
            "direct_edge_unavailable",
            "identity_mismatch_or_bridging", "length_missing", "over_tolerance")
B0_WINDOWS = (("2025-05-20", "2025-05-27"), ("2025-06-12", "2025-06-17"), ("2025-06-17", "2025-06-20"))
seq = import_module("19_ita_multiday_recovery")


def verified_freeze(batch):
    freeze = load(RESULTS / "19" / batch / "prediction_freeze.json")
    if artifacts(batch) != freeze["prediction_sha256"]:
        raise ValueError("Prediction files have changed since the sandbox freeze")
    if frozen_hashes() != freeze["stage2_sha256_before_and_after"]:
        raise ValueError("Stage-two freeze differs from the prediction freeze")
    return freeze


def daily_assignment(ref, nodes, tau, reprojection=None):
    x = np.asarray(list(ref.values())).reshape(-1, 3)
    y = np.asarray([n["xyz"] for n in nodes]).reshape(-1, 3)
    distance = cdist(x, y)
    valid = distance <= tau
    if reprojection is not None and len(x) and len(y):
        valid &= reprojection >= 4
    n, m = distance.shape
    dummy = (n + 1) * (tau + 1)
    matrix = np.column_stack([np.where(valid, distance, np.inf), np.full((n, n), dummy)])
    rows, cols = linear_sum_assignment(matrix)
    ids = list(ref)
    return {ids[i]: (nodes[j]["id"], float(distance[i, j])) for i, j in zip(rows, cols) if j < m}


def reprojection_views(scan):
    if not scan["poses"] or not scan["masks"]:
        return [], None
    poses = load(EXP / scan["poses"])
    camera = poses["camera"]
    views = [v for v in poses["images"] if v.get("split") == "modeling"]
    selected = [views[i] for i in np.linspace(0, len(views) - 1, min(len(views), 10), dtype=int)]
    result = []
    for v in selected:
        mask_path = EXP / scan["masks"] / (v["image"] + ".png")
        if not mask_path.is_file():
            continue
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != (camera["height"], camera["width"]):
            continue
        outside = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
        result.append((np.asarray(v["world_to_camera"])[:3, :4], outside))
    return result, camera


def board_to_sfm(x, cal):
    return (x - np.asarray(cal["translation_mm"])) @ np.asarray(cal["rotation"]) / cal["scale_mm_per_sfm_unit"]


def projected_distances(xyz, views, camera, cal):
    p = board_to_sfm(xyz, cal)
    uv_depth = [project(p, matrix, camera) for matrix, _ in views]
    residual = [np.where(depth > 0, map_coordinates(mask, uv[:, ::-1].T, order=1,
                         mode="constant", cval=40, prefilter=False), 40)
                for (uv, depth), (_, mask) in zip(uv_depth, views)]
    return np.asarray(residual), uv_depth


def silhouette_registration(source, scan, rotation, translation):
    views, camera = reprojection_views(scan)
    if len(views) < 6:
        return rotation, translation, dict(status="no_usable_multiview_masks", views=len(views))
    cloud = voxel_sample(source, 1.6, 1150)
    cal = load(EXP / scan["calibration"])

    def evaluate(z):
        r = Rotation.from_rotvec(z[:3]).as_matrix() @ rotation
        t = translation + z[3:]
        return projected_distances(transform(cloud, r, t), views, camera, cal)[0]

    def residual(z):
        return np.r_[np.minimum(evaluate(z), 40).ravel(), z[:3] * 50, z[3:] * 2]

    bound = np.r_[np.full(3, .14), np.full(3, 6.)]
    fit = least_squares(residual, np.zeros(6), bounds=(-bound, bound), max_nfev=36,
                        diff_step=1e-4, loss="soft_l1", f_scale=3.)
    errors = evaluate(fit.x)
    support = float(np.median((errors <= 3.).mean(axis=1)))
    r = Rotation.from_rotvec(fit.x[:3]).as_matrix() @ rotation
    t = translation + fit.x[3:]
    return r, t, dict(status="multiview_fallback_pass" if support >= .80 else "multiview_fallback_fail",
                      views=len(views), median_view_foreground_support=support,
                      median_residual_px=float(np.median(errors)),
                      rotation_correction_deg=float(np.degrees(np.linalg.norm(fit.x[:3]))),
                      translation_correction_mm=float(np.linalg.norm(fit.x[3:])))


def multiview_pair_support(ref, nodes, scan):
    views, camera = reprojection_views(scan)
    cal = load(EXP / scan["calibration"])
    p = np.asarray(list(ref.values())).reshape(-1, 3)
    q = np.asarray([n["xyz"] for n in nodes]).reshape(-1, 3)
    residual, projections = projected_distances(p, views, camera, cal)
    target, candidate_projections = projected_distances(q, views, camera, cal)
    support = np.zeros((len(p), len(q)), dtype=int)
    for k, ((u, d), (v, _)) in enumerate(zip(projections, candidate_projections)):
        pixel_gate = 3.5 * camera["params"][0] / (d * cal["scale_mm_per_sfm_unit"])
        support += ((cdist(u, v) <= pixel_gate[:, None]) &
                    (residual[k, :, None] <= 3) & (target[k, None, :] <= 3))
    return support


def official_stem_axis(graph):
    """Use the released centreline only as a spatial mask for official surface samples."""
    paths = []
    for edge in graph["edges"]:
        if edge["type"] != "STEM":
            continue
        path = np.asarray(edge.get("path") or edge.get("anchors"), dtype=float) * 1000.
        if path.ndim != 2 or len(path) < 2:
            continue
        for a, b in zip(path, path[1:]):
            steps = max(2, int(np.ceil(np.linalg.norm(b - a) / .35)) + 1)
            paths.append(np.linspace(a, b, steps))
    return np.vstack(paths) if paths else np.empty((0, 3))


def stem_surface_icp(source, target, axis, rotation, translation):
    """Bounded, bidirectional trimmed ICP on the unlabeled near-stem surfaces."""
    threshold = 1.6
    limits = dict(official_tube_radius_mm=3.2, target_tube_radius_mm=5.0, inlier_threshold_mm=threshold,
                  max_center_shift_mm=3.5, max_rotation_deg=4., trim_fraction=.75)
    audit = dict(status="insufficient_surface_support", adopted=False, limits=limits)
    if not len(axis):
        return rotation, translation, audit
    p = source[cKDTree(axis).query(source)[0] <= limits["official_tube_radius_mm"]]
    board_axis = transform(axis, rotation, translation)
    q = target[cKDTree(board_axis).query(target)[0] <= limits["target_tube_radius_mm"]]
    p, q = [voxel_sample(x, .5, 3600) for x in (p, q)]
    audit.update(source_points=len(p), target_points=len(q))
    if min(len(p), len(q)) < 40:
        return rotation, translation, audit
    initial = transform(p, rotation, translation)
    center = initial.mean(axis=0)
    dst_tree = cKDTree(q)

    def residuals(mapped):
        f, f_ids = dst_tree.query(mapped)
        r, r_ids = cKDTree(mapped).query(q)
        return (f, f_ids), (r, r_ids)

    def quality(mapped):
        (f, _), (r, _) = residuals(mapped)
        metrics = {}
        for name, rr in (("forward", f), ("reverse", r)):
            subset = rr <= np.quantile(rr, limits["trim_fraction"])
            metrics[name + "_coverage"] = float((rr <= threshold).mean())
            metrics[name + "_trimmed_rmse_mm"] = float(np.sqrt(np.mean(rr[subset]**2)))
        metrics["balanced_trimmed_rmse_mm"] = .5 * (metrics["forward_trimmed_rmse_mm"] +
                                                     metrics["reverse_trimmed_rmse_mm"])
        return metrics

    def clamp(v, maximum):
        size = np.linalg.norm(v)
        return v * min(1., maximum / max(size, 1e-12))

    def paired(residual):
        r, idx = residual
        keep = np.flatnonzero(r <= min(np.quantile(r, limits["trim_fraction"]), threshold * 1.7))
        # Each direction supplies the same number of samples.
        return keep, idx

    u, shift = np.eye(3), np.zeros(3)
    previous = quality(initial)
    best_quality, best_u, best_shift = previous, u, shift
    for _ in range(32):
        moved = transform(initial - center, u, shift) + center
        (f, fids), (r, rids) = map(paired, residuals(moved))
        count = min(len(f), len(r))
        if count < 30:
            break
        f, r = [x[np.linspace(0, len(x) - 1, count, dtype=int)] for x in (f, r)]
        aa = np.vstack([initial[f], initial[rids[r]]]) - center
        bb = np.vstack([q[fids[f]], q[r]]) - center
        new_rot, new_shift = rigid_fit(aa, bb)
        omega = clamp(Rotation.from_matrix(new_rot).as_rotvec(), np.radians(limits["max_rotation_deg"]))
        new_rot = Rotation.from_rotvec(omega).as_matrix()
        new_shift = clamp(bb.mean(axis=0) - new_rot @ aa.mean(axis=0), limits["max_center_shift_mm"])
        result = quality(transform(initial - center, new_rot, new_shift) + center)
        if result["balanced_trimmed_rmse_mm"] < best_quality["balanced_trimmed_rmse_mm"]:
            best_quality, best_u, best_shift = result, new_rot, new_shift
        change = np.linalg.norm(new_rot - u) + np.linalg.norm(new_shift - shift)
        u, shift = new_rot, new_shift
        if change < 1e-4:
            break
    global_error = previous["balanced_trimmed_rmse_mm"]
    gain = global_error - best_quality["balanced_trimmed_rmse_mm"]
    use = (gain >= max(.035, .06 * global_error) and best_quality["balanced_trimmed_rmse_mm"] <= 1.25
           and best_quality["forward_coverage"] >= .65 and best_quality["reverse_coverage"] >= .48
           and min(best_quality[key] - previous[key] for key in
                   ("forward_coverage", "reverse_coverage")) >= -.06)
    refined_r = best_u @ rotation
    refined_t = best_u @ (translation - center) + center + best_shift
    audit.update(status="adopted" if use else "insufficient_improvement_or_coverage", adopted=bool(use),
                 before=previous, after=best_quality, improvement_mm=float(gain),
                 center_shift_mm=best_shift.tolist(), axial_shift_mm=float(best_shift[2]),
                 shift_norm_mm=float(np.linalg.norm(best_shift)),
                 rotation_difference_deg=float(np.degrees(Rotation.from_matrix(best_u).magnitude())),
                 rotation=refined_r.tolist(), translation_mm=refined_t.tolist(), scale=1.)
    # Also return the proposal when rejected so the audit can show its node assignments.
    return refined_r, refined_t, audit


def official_day(scan, graph_path, cloud_path):
    graph = load(graph_path)
    metadata = graph["meta"]["transform"]
    source_raw = read_cloud(cloud_path, 1000.)
    rotation = np.asarray(metadata["rotate"])
    translation = np.asarray(metadata["translate"]) * 1000
    if not np.isclose(metadata["scale_div"], 1.):
        raise ValueError("Expected metric official release, scale_div=1")
    # The R_PC PLY is published in the pre-ROOT frame. Apply the published rigid frame
    # conversion before estimating a second, unlabeled rigid transform into board mm.
    source = transform(source_raw + translation, rotation, np.zeros(3))
    expected_extent = np.asarray(graph["meta"]["global_metrics"]["aabb_extent"]) * 1000
    extent_error = float(np.max(np.abs(np.ptp(source, axis=0) - expected_extent)))
    if extent_error > 2:
        raise ValueError(f"Official PLY / graph frame mismatch ({extent_error:.3f} mm): {cloud_path}")
    target = read_cloud(EXP / scan["surface"])
    # Known metric board plane is excluded consistently with v5 candidate extraction.
    target = target[target[:, 2] > 1.8]
    source = source[source[:, 2] > .5]
    r0, t0 = rotation.T, -translation
    r, t, info = register_rigid(source, target, initial=(r0, t0), threshold=2.8)
    trusted = bool(info["inlier_rmse_mm"] is not None and info["inlier_rmse_mm"] <= 1.65
                   and min(info["overlap_forward"], info["overlap_reverse"]) >= .58
                   and np.linalg.norm(t - t0) <= 14
                   and np.degrees(Rotation.from_matrix(r @ r0.T).magnitude()) <= 30)
    info.update(rigid_registration_reliable=trusted, official_ply_graph_extent_error_mm=extent_error,
                graph_file=str(graph_path.relative_to(EXP.parent)),
                cloud_file=str(cloud_path.relative_to(EXP.parent)),
                rigid_rotation=r.tolist(), rigid_translation_mm=t.tolist(), multiview=None)
    mode = "rigid_registration_pass" if trusted else "rigid_registration_unreliable"
    initial_r, initial_t = r, t
    if not trusted and scan["pose_ok"] and scan["scale_ok"]:
        r, t, fallback = silhouette_registration(source, scan, r, t)
        info["multiview"] = fallback
        mode = fallback["status"]
        trusted = mode == "multiview_fallback_pass"
    base_r, base_t = r, t
    refined_r, refined_t, stem = stem_surface_icp(source, target, official_stem_axis(graph), base_r, base_t)
    if not trusted and stem["adopted"]:
        stem.update(adopted=False, status="unreliable_whole_plant_seed")
    if stem["adopted"]:
        r, t, mode = refined_r, refined_t, "stem_surface_refined"
    info.update(status=mode, usable=trusted, rotation=r.tolist(), translation_mm=t.tolist(),
                stem_surface_refinement=stem)
    stem_edges = {(str(e["source"]), str(e["target"])) for e in graph["edges"] if e["type"] == "STEM"}
    stem_nodes = set().union(*[set(x) for x in stem_edges])
    nodes = {str(node["id"]): (np.asarray(node["pos"]) * 1000).tolist()
             for node in graph["nodes"] if str(node["id"]) in stem_nodes and node["type"] != "ROOT"}
    def map_nodes(r, t):
        return {key: xyz.tolist() for key, xyz in zip(nodes, transform(list(nodes.values()), r, t))}

    mapped = map_nodes(r, t)
    support = multiview_pair_support(mapped, scan["nodes"], scan) if mode == "multiview_fallback_pass" else None
    maps = {tau: daily_assignment(mapped, scan["nodes"], tau, support) if trusted else {} for tau in TAUS}
    alternatives = {"whole_plant_rigid": map_nodes(initial_r, initial_t),
                    "whole_plant_seed_after_optional_multiview": map_nodes(base_r, base_t),
                    "stem_refinement_proposal": map_nodes(refined_r, refined_t), "selected": mapped}
    assignments = {key: daily_assignment(val, scan["nodes"], 2.5) if key != "selected" else maps[2.5]
                   for key, val in alternatives.items()}
    info["attribution_2_5_mm"] = {
        method: {node: dict(reference_board_xyz_mm=xyz, candidate=assigned.get(node, ("", None))[0],
                            residual_mm=assigned.get(node, ("", None))[1])
                 for node, xyz in alternatives[method].items()}
        for method, assigned in assignments.items()}
    return dict(maps=maps, stem_edges=stem_edges, info=info, reference_nodes=mapped)


def lookup(scan, match, low, high, composites=False, selected=None):
    if low not in match or high not in match:
        return {}
    kinds = MATCHABLE_EDGE_TYPES if composites else {"adjacent"}
    return next((e for e in scan["edges"] if (e["lower"], e["upper"]) == (match[low][0], match[high][0])
                 and e["type"] in kinds and (selected is None or e["id"] in selected)), {})


def xyz_chord(scan, edge):
    if not edge:
        return None
    points = {n["id"]: n["xyz"] for n in scan["nodes"]}
    length = float(np.linalg.norm(np.subtract(points[edge["upper"]], points[edge["lower"]])))
    if not np.isclose(length, edge["chord_mm"], atol=1e-8):
        raise ValueError("Original-board measurement disagrees with frozen edge chord")
    return length


def frozen_edge_status(scan, match, lower, upper, edge):
    if edge:
        return "adjacent_candidate"
    if not (lower in match and upper in match):
        return "frozen_candidate_endpoint_unassigned"
    lo, hi = match[lower][0], match[upper][0]
    incoming = {e["upper"]: e["lower"] for e in scan["edges"] if e["type"] == "adjacent"}
    current, distance = hi, 0
    while current in incoming and current != lo:
        current = incoming[current]
        distance += 1
    if current == lo and distance > 1:
        return "frozen_candidate_oversegmented_path"
    return "frozen_candidate_direct_edge_missing"


def main_rows(scans, official, truth, edge_links, composites):
    for r in truth:
        a, b = w = (r["date_from"], r["date_to"])
        for tau in TAUS:
            sa, sb = scans[a], scans[b]
            oa, ob = official[a], official[b]
            lo_s, hi_s, lo_t, hi_t = [r[key] for key in
                                       ("local_a_from", "local_b_from", "local_a_to", "local_b_to")]
            ma, mb = oa["maps"][tau], ob["maps"][tau]
            links = edge_links[w]
            x_selected = lookup(sa, ma, lo_s, hi_s, composites, set(links))
            y_selected = lookup(sb, mb, lo_t, hi_t, composites, set(links.values()))
            x_raw = lookup(sa, ma, lo_s, hi_s)
            y_raw = lookup(sb, mb, lo_t, hi_t)
            x = x_selected or x_raw or lookup(sa, ma, lo_s, hi_s, composites)
            y = y_selected or y_raw or lookup(sb, mb, lo_t, hi_t, composites)
            actual = links.get(x.get("id"), "")
            length_from, length_to = xyz_chord(sa, x), xyz_chord(sb, y)
            source_status = frozen_edge_status(sa, ma, lo_s, hi_s, x_raw)
            target_status = frozen_edge_status(sb, mb, lo_t, hi_t, y_raw)
            daily_error_s = length_from - float(r["chord_from_mm"]) if length_from is not None else None
            daily_error_t = length_to - float(r["chord_to_mm"]) if length_to is not None else None
            failure = ""
            measurable = False
            if not sa["pose_ok"] or not sb["pose_ok"]:
                failure = "pose_fail"
            elif not sa["scale_ok"] or not sb["scale_ok"]:
                failure = "scale_fail"
            elif not oa["info"]["usable"] or not ob["info"]["usable"]:
                failure = "pose_fail"
            elif not (lo_s in ma and hi_s in ma and lo_t in mb and hi_t in mb):
                failure = "endpoint_unattributed"
            elif (lo_s, hi_s) not in oa["stem_edges"] or (lo_t, hi_t) not in ob["stem_edges"]:
                failure = "identity_mismatch_or_bridging"
            elif ((not x_selected and source_status == "frozen_candidate_oversegmented_path") or
                  (not y_selected and target_status == "frozen_candidate_oversegmented_path")):
                failure = "oversegmented_unmerged"
            elif not (x and y):
                failure = "direct_edge_unavailable"
            elif not x_selected or not y_selected or actual != y["id"]:
                failure = "identity_mismatch_or_bridging"
            elif length_from is None or length_to is None:
                failure = "length_missing"
            if not failure:
                measurable = True
            delta = length_to - length_from if measurable else None
            target = float(r["chord_to_mm"]) - float(r["chord_from_mm"])
            error = delta - target if measurable else None
            if measurable and abs(error) > 1.:
                failure = "over_tolerance"
            detail = failure or "success"
            if failure == "endpoint_unattributed":
                detail = "phase2_frozen_endpoint_unattributed"
            if failure == "oversegmented_unmerged":
                detail = "frozen_fragmentation_unresolved_by_method"
            if failure == "identity_mismatch_or_bridging":
                detail = "phase3_cross_day_identity_failure"
            if failure == "over_tolerance":
                detail = ("phase2_single_day_chord_error_gt_1mm" if
                          any(abs(err) > 1. for err in (daily_error_s, daily_error_t))
                          else "phase2_accumulated_daily_chord_errors")
            yield dict(case_id=r["case_id"], date_from=a, date_to=b, tau_node_mm=tau,
                       persistent_internode_id=r["persistent_internode_id"],
                       reference_source_nodes=r["local_a_from"] + "-" + r["local_b_from"],
                       reference_target_nodes=r["local_a_to"] + "-" + r["local_b_to"],
                       expected_source=x.get("id", ""), expected_target=y.get("id", ""),
                       predicted_target=actual, correct_measurable=measurable,
                       selected_edge_type_from=x_selected.get("type", ""),
                       selected_edge_type_to=y_selected.get("type", ""),
                       L_from_mm=length_from if measurable else None,
                       L_to_mm=length_to if measurable else None, delta_L_mm=delta,
                       rate_mm_per_day=delta / days(a, b) if measurable else None,
                       fixed_identity_L_from_mm=length_from, fixed_identity_L_to_mm=length_to,
                       reference_delta_L_mm=target, delta_error_mm=error,
                       delta_success_1mm=measurable and abs(error) <= 1.,
                       delta_success_1_5mm=measurable and abs(error) <= 1.5,
                       candidate_status_from=source_status, candidate_status_to=target_status,
                       daily_chord_error_from_mm=daily_error_s, daily_chord_error_to_mm=daily_error_t,
                       failure_code=failure or "success", primary_failure_detail=detail)


def diagnostic(scans, edge_links, composites):
    daily = {}
    verified = {r["date"]: float(r["B0_弦长_mm"]) for r in csv_read(
        RESULTS / "11/20261202_bfs_followup/B0_人工复核_五期.csv") if r["复核状态"] == "人工复核通过"}
    for day in sorted({d for w in B0_WINDOWS for d in w} & set(scans)):
        b0 = RESULTS / "11" / "20261202_bfs_followup" / ("BFS_" + day) / "AI_B0_result"
        targets = csv_read(b0 / "nodes.csv")
        ref = {role: [float(row[k]) for k in ("x_mm", "y_mm", "z_mm")]
               for row in targets if (role := row["node"]) in ("lower", "upper")}
        assert len(ref) == 2 and np.isclose(verified[day], load(b0 / "status.json")["chord_mm"])
        match = daily_assignment(ref, scans[day]["nodes"], 1.75)
        e = lookup(scans[day], match, "lower", "upper", composites)
        daily[day] = dict(edge=e.get("id", ""), length=xyz_chord(scans[day], e),
                          B0=verified[day])
    rows = []
    for a, b in B0_WINDOWS:
        if a not in daily or b not in daily:
            continue
        x, y = daily[a], daily[b]
        predicted = edge_links[a, b].get(x["edge"], "")
        both = bool(x["edge"] and y["edge"])
        matched = both and predicted == y["edge"]
        fixed_delta = y["length"] - x["length"] if both else None
        b0_delta = y["B0"] - x["B0"]
        rows.append(dict(date_from=a, date_to=b, expected_source_edge=x["edge"],
                         expected_target_edge=y["edge"], predicted_target_edge=predicted,
                         B0_L_from_mm=x["B0"], B0_L_to_mm=y["B0"], B0_delta_mm=b0_delta,
                         fixed_identity_delta_mm=fixed_delta, automatic_identity_delta_mm=fixed_delta if matched else None,
                         fixed_identity_error_mm=fixed_delta - b0_delta if both else None,
                         automatic_identity_error_mm=fixed_delta - b0_delta if matched else None,
                         auto_identity_correct=matched, fixed_identity_measurable=both, tau_node_mm=1.75))
    return daily, rows


def merge_audit(frozen, official, edge_links, tau):
    """Score every matched edge whose endpoints can be attributed on either side."""
    scans = frozen["scans"]
    edges = {day: {e["id"]: e for e in scan["edges"]} for day, scan in scans.items()}
    inverse = {day: {v[0]: k for k, v in rec["maps"][tau].items()}
               for day, rec in official.items()}
    for a, b in windows(frozen):
        for x, y in edge_links[a, b].items():
            s, t = edges[a][x], edges[b][y]
            left = tuple(inverse[a].get(s[side]) for side in ("lower", "upper"))
            right = tuple(inverse[b].get(t[side]) for side in ("lower", "upper"))
            known_s, known_t = None not in left, None not in right
            bad_s = known_s and left not in official[a]["stem_edges"]
            bad_t = known_t and right not in official[b]["stem_edges"]
            yield dict(date_from=a, date_to=b, tau_node_mm=tau, source_edge=x, target_edge=y,
                       source_type=s["type"], target_type=t["type"],
                       reference_source_nodes=":".join(k or "?" for k in left),
                       reference_target_nodes=":".join(k or "?" for k in right),
                       source_false_merge=bad_s, target_false_merge=bad_t,
                       evaluable=known_s or known_t, false_merge=bad_s or bad_t)


def reviewed_metrics(frozen, official, node_links, edge_links, node_reviews, edge_reviews, tracks,
                     merges=None):
    total = Counter()
    if merges is None:
        merges = list(merge_audit(frozen, official, edge_links, 2.5))
    false = {(r["date_from"], r["date_to"], r["source_edge"], r["target_edge"]) for r in merges if r["false_merge"]}
    total["merge_evaluable"] = sum(r["evaluable"] for r in merges)
    total["false_merges"] = len(false)
    bypasses = [r for r in merges if "weak_bypass" in (r["source_type"], r["target_type"])]
    total["matched_bypass_pairs"] = len(bypasses)
    total["bypass_merge_evaluable"] = sum(r["evaluable"] for r in bypasses)
    total["bypass_false_merges"] = sum(r["false_merge"] for r in bypasses)
    for a, b in windows(frozen):
        ma, mb = [{v[0]: k for k, v in official[d]["maps"][2.5].items()} for d in (a, b)]
        direct, edges = frozen["scans"], [None, None]
        for i, day in enumerate((a, b)):
            edges[i] = {e["id"]: e for e in direct[day]["edges"]}
        w = (a, b)
        for kind, links, reviews in (("node", node_links[w], node_reviews[w]),
                                     ("edge", edge_links[w], edge_reviews[w])):
            expected = {k: v for k, v in reviews.items() if v is not None}
            total[kind + "_positive"] += len(expected)
            for x, y in links.items():
                if kind == "node":
                    left, right = ma.get(x), mb.get(y)
                else:
                    s, t = edges[0][x], edges[1][y]
                    left = (ma.get(s["lower"]), ma.get(s["upper"]))
                    right = (mb.get(t["lower"]), mb.get(t["upper"]))
                    if (a, b, x, y) in false:
                        total["edge_scorable_predictions"] += 1
                        total["edge_false_merge_fp"] += 1
                        continue
                if left not in reviews:
                    total[kind + "_unreviewed_predictions"] += 1
                    continue
                if right is None or (isinstance(right, tuple) and None in right):
                    total[kind + "_unlocalized_target"] += 1
                    continue
                total[kind + "_scorable_predictions"] += 1
                total[kind + "_tp"] += bool(left in expected and right == expected[left])
        by_day = [{key: candidate for key, (candidate, _) in official[d]["maps"][2.5].items()} for d in w]
        for left, right in node_reviews[w].items():
            if right is None or left not in by_day[0] or right not in by_day[1]:
                continue
            p, q = (tracks[a, by_day[0][left]], tracks[b, by_day[1][right]])
            total["identity_switch_opportunities"] += 1
            total["identity_switches"] += p != q
    return dict(total)


def get_matches(args, method, batch=None):
    path = folder(args, 19 if method.startswith("ITA") else 17, batch=batch)
    return tuple(seq.by_window(csv_read(path / f"{method}_{kind}_matches.csv"))
                 for kind in ("node", "edge"))


def main():
    p = parser(__doc__)
    p.add_argument("--official-plant-dir", type=Path)
    p.add_argument("--output-batch", help="Write a separate scoring batch for immutable historical predictions")
    args = p.parse_args()
    init(args)
    if args.output_batch and ("/" in args.output_batch or args.output_batch in (".", "..")):
        p.error("Invalid output batch name")
    verified_freeze(args.batch)
    frozen = candidate_data(args)
    scans = frozen["scans"]
    eligible = {(r["case_id"], r["persistent_internode_id"]): r for r in
                csv_read(LEDGER / "eligible_pairs_detailed_v2.csv")
                if r["plant"] == args.plant and r["score_eligible"] == "1"
                and (r["date_from"], r["date_to"]) in windows(frozen)}
    truth = []
    for r in csv_read(REVIEW / "78条正式参考裁决.csv"):
        key = r["case_id"], r["persistent_internode_id"]
        if key in eligible and r["decision"] == "confirmed":
            e = eligible[key]
            assert (r["date_from"], r["date_to"], r["plant"], r["adjacent_from"], r["adjacent_to"]) == (
                e["date_from"], e["date_to"], e["plant"], "1", "1")
            for side in ("from", "to"):
                assert "-".join([r[f"local_a_{side}"], r[f"local_b_{side}"]]) == e[
                    "source_edge_nodes" if side == "from" else "target_edge_nodes"]
                assert float(r[f"chord_{side}_mm"]) == float(e[f"chord_{side}_mm"])
            truth.append(r)
    if len(truth) != len(eligible):
        raise ValueError("Mismatched formal adjudication and eligible ledger")
    reviews = {(r["date_from"], r["date_to"]): r["status"] for r in
               csv_read(LEDGER / "date_pair_candidates_v2.csv") if r["plant"] == args.plant}
    denoms = Counter((r["date_from"], r["date_to"]) for r in truth)
    node_reviews, edge_reviews = defaultdict(dict), defaultdict(dict)
    rank_file = EXP / "reference/06/20261202_v2_rooted_tree_3fold" / args.plant / "nodes.csv"
    reference_rank = {(r["date"], r["rank"]): r["node_id"] for r in csv_read(rank_file)}
    for r in csv_read(REVIEW / "155条节点人工确认.csv"):
        if r["plant"] == args.plant and r["decision"] in ("same", "unmatched"):
            w = r["date_from"], r["date_to"]
            target_rank = r["target_node"][1:]
            node_reviews[w][r["source_node_id"]] = reference_rank[w[1], target_rank] if r["decision"] == "same" else None
    # Use published local node IDs from the formal adjudication, never the visual ranks.
    for r in truth:
        edge_reviews[r["date_from"], r["date_to"]][(r["local_a_from"], r["local_b_from"])] = (
            r["local_a_to"], r["local_b_to"])
    for r in csv_read(LEDGER / "all_temporal_edge_candidates_v2.csv"):
        if r["plant"] == args.plant and r["reason"] == "excluded_organ_shed_or_buried":
            edge_reviews[r["date_from"], r["date_to"]].setdefault((r["a_from"], r["b_from"]), None)
    base = args.official_plant_dir
    if base is None:
        if args.plant != "BFS":
            p.error("--official-plant-dir is required for additional plants")
        base = next(EXP.parent.glob("TomatoPGT数据集/Mendeley/*/TomatoPGT_v1.0/BEEF_STEAK"))
    official = {}
    out = folder(args, 20, create=True, batch=args.output_batch)
    for d, scan in scans.items():
        mmddyyyy = d[5:7] + d[8:10] + d[:4]
        graph = base / f"{args.plant}_Graphs/{args.plant}_{mmddyyyy}_annotated_ext_graph.json"
        cloud = base / f"{args.plant}_R_PC/{args.plant}_R_{mmddyyyy}.ply"
        official[d] = official_day(scan, graph, cloud)
        print(args.backend, d, official[d]["info"]["status"], flush=True)
    save(out / "reference_registration_audit.json", {d: s["info"] for d, s in official.items()})
    csv_write(out / "stem_attribution_comparison.csv", [
        dict(date=day, official_node=node, attribution_method=method, **entry)
        for day, rec in official.items() for method, rows in rec["info"]["attribution_2_5_mm"].items()
        for node, entry in rows.items()])
    csv_write(out / "daily_node_attribution.csv", [dict(date=d, tau_node_mm=tau,
              official_node=key, predicted_node=m.get(key, ("", None))[0],
              residual_mm=m.get(key, ("", None))[1], status=rec["info"]["status"],
              official_x_mm=pos[0], official_y_mm=pos[1], official_z_mm=pos[2])
              for d, rec in official.items() for tau, m in rec["maps"].items()
              for key, pos in rec["reference_nodes"].items()])
    whole_batch = args.batch + "_whole_gap"
    whole_scan_file = folder(args, 16, batch=whole_batch) / "candidates_frozen.json"
    whole = load(whole_scan_file) if whole_scan_file.exists() else None
    trial_path = folder(args, 19) / "organ_level_method_trials.csv"
    trial = {(r["method"], r["source_edge"], r["withheld_edge"]): r for r in csv_read(trial_path)
             if (r["date_from"], r["withheld_date"], r["date_to"]) ==
             ("2025-06-12", "2025-06-17", "2025-06-20")} if trial_path.exists() else {}
    for method in METHODS:
        composites = method.startswith("ITA")
        dest = out / method
        dest.mkdir()
        pair = get_matches(args, method)
        node_links, edge_links = ({w: seq.ids(rows[w], kind) for w in windows(frozen)}
                                  for kind, rows in zip(("node", "edge"), pair))
        for a, b in windows(frozen):
            validate_pairs(scans[a], scans[b], pair[0][a, b], pair[1][a, b])
        merged = [row for tau in TAUS for row in merge_audit(frozen, official, edge_links, tau)]
        if not composites:
            assert all(r["source_type"] == r["target_type"] == "adjacent" for r in merged)
        csv_write(dest / "false_merge_audit.csv", merged, list(merged[0]) if merged else
                  ["date_from", "date_to", "tau_node_mm", "source_edge", "target_edge", "false_merge"])
        grow = list(main_rows(scans, official, truth, edge_links, composites))
        csv_write(dest / "growth_pairs.csv", grow)
        breakdown = Counter((r["tau_node_mm"], r["failure_code"]) for r in grow)
        csv_write(dest / "failure_breakdown.csv", [dict(tau_node_mm=tau, code=code,
                  count=breakdown[tau, code], denominator=len(truth)) for tau in TAUS
                  for code in (*FAILURES, "success")])
        daily = [dict(date=d, edge=e["id"], lower=e["lower"], upper=e["upper"], edge_type=e["type"],
                      L_mm=xyz_chord(s, e) if e["type"] in MATCHABLE_EDGE_TYPES and s["scale_ok"] and s["pose_ok"] else None,
                      coordinate_frame="original_daily_board_mm") for d, s in scans.items() for e in s["edges"] if composites or e["type"] != "weak_bypass"]
        csv_write(dest / "traits_daily.csv", daily)
        csv_write(dest / "window_audit.csv", [dict(date_from=a, date_to=b, eligible_n=denoms[a, b],
                  review_status=reviews.get((a, b), "no_formal_window"), predicted_node_pairs=len(node_links[a, b]),
                  predicted_edge_pairs=len(edge_links[a, b]), delta_scored=bool(denoms[a, b]))
                  for a, b in windows(frozen)])
        b0, diag = diagnostic(scans, edge_links, composites) if (args.plant, args.year) == ("BFS", 2025) else ({}, [])
        csv_write(dest / "b0_diagnostic_windows.csv", diag, list(diag[0]) if diag else ["date_from", "date_to"])
        prediction_tracks = (folder(args, 19) / ("tracks_nodes.csv" if method == "ITA-Full"
                             else f"{method}_tracks_nodes.csv"))
        tr = csv_read(prediction_tracks) if method.startswith("ITA") else seq.sequence(
            frozen, "ITA-Pairwise", pair)["node_tracks"]
        tracks = {(r["date"], r["node"]): r["persistent_node_id"] for r in tr}
        metrics = reviewed_metrics(frozen, official, node_links, edge_links, node_reviews, edge_reviews, tracks,
                                   [row for row in merged if row["tau_node_mm"] == 2.5])
        # Distinct trials stay out of regular-window precision, but their positive links undergo the same audit.
        gap_safety = {}
        if whole:
            data = get_matches(args, method, batch=whole_batch)
            w_links = {w: seq.ids(data[1][w], "edge") for w in windows(whole)}
            for a, z in windows(whole):
                validate_pairs(whole["scans"][a], whole["scans"][z], data[0][a, z], data[1][a, z])
            whole_audit = list(merge_audit(whole, official, w_links, 2.5))
            gap_safety["whole_scan"] = dict(false_merges=sum(r["false_merge"] for r in whole_audit),
                                            evaluable=sum(r["evaluable"] for r in whole_audit),
                                            evaluated_links=len(whole_audit))
        if method == "ITA-Full":
            recovery_file = folder(args, 19) / f"{method}_state_audit.json"
            recoveries = load(recovery_file)["recoveries"]
            recovery_audit = []
            for rec in recoveries:
                w = (rec["date_from"], rec["date_to"])
                scoped = dict(dates=w, scans=scans)
                recovery_audit.extend(merge_audit(scoped, official,
                    {w: {rec["source_edge"]: rec["target_edge"]}}, 2.5))
            gap_safety["regular_reappearances"] = dict(false_merges=sum(r["false_merge"] for r in recovery_audit),
                                                        evaluable=sum(r["evaluable"] for r in recovery_audit),
                                                        evaluated_links=len(recovery_audit))
        gap = {}
        if b0 and all(d in b0 for d in ("2025-06-12", "2025-06-17", "2025-06-20")):
            a, m, z = "2025-06-12", "2025-06-17", "2025-06-20"
            x, y, t = (b0[d]["edge"] for d in (a, m, z))
            rec = trial.get((method, x, y))
            path = folder(args, 19 if method.startswith("ITA") else 17, batch=whole_batch) / f"{method}_edge_matches.csv"
            w = seq.ids(csv_read(path), "edge") if path.exists() else {}
            gap = dict(source=x, middle=y, expected_final=t, organ_trial=rec,
                       organ_status=("not_evaluable_geometry" if not (x and y and t) else
                                     "not_run" if rec is None else
                                     "pass" if rec["final_edge"] == t and not rec["middle_assigned_edge"]
                                     and rec["final_state"] == "recovered" else "failed"),
                       whole_target=w.get(x, ""),
                       whole_status=("not_evaluable_geometry" if not (x and t) else
                                     "not_run" if not path.exists() else
                                     "pass" if w.get(x) == t else "failed"))
        save(dest / "association_metrics.json", dict(metrics, b0_gap=gap, gap_safety=gap_safety))


if __name__ == "__main__":
    main()
