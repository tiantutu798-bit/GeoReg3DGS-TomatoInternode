"""Audit frozen prediction-only ITA alignment and identify missing yaw evidence."""

import argparse
from ast import literal_eval
from collections import Counter
import csv
from itertools import product
import math
from statistics import mean

from stage4_tjr_preflight import ROOT, STAGE3, digest, project_path
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_1_protocol import V1_OBSERVATIONS
from stage4_tjr_v1_2a_inputs import allowed
from stage4_tjr_v2_0_protocol import ALIGNMENTS, MATCHES, SIGNATURE, acceptance, load, stage


def read_csv(path):
    with project_path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def window(row):
    return row["date_from"][5:], row["date_to"][5:]


def rotation(angle):
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return ((cos, -sin), (sin, cos))


def transform(matrix, vector, inverse=False):
    axes = tuple(zip(*matrix)) if inverse else matrix
    return tuple(math.fsum(a * b for a, b in zip(row, vector)) for row in axes)


def horizontal(angle):
    return transform(rotation(angle), (1., 0.))


def dot(a, b):
    return math.fsum(i * j for i, j in zip(a, b))


def yaw_matrix(alignment):
    yaw = alignment.get("yaw_deg")
    matrix = alignment.get("rotation_xy")
    source = alignment.get("yaw_source", "unspecified")
    if matrix is not None:
        a, b = matrix
        if not (math.isclose(dot(a, a), 1., abs_tol=1e-8)
                and math.isclose(dot(b, b), 1., abs_tol=1e-8)
                and math.isclose(dot(a, b), 0., abs_tol=1e-8)
                and math.isclose(a[0]*b[1]-a[1]*b[0], 1., abs_tol=1e-8)):
            raise ValueError("冻结的 ITA 矩阵不属于二维正旋转")
        if yaw is not None and source == "stem":
            expected = rotation(yaw)
            if any(abs(u-v)>1e-8 for x, y in zip(matrix, expected) for u, v in zip(x, y)):
                raise ValueError("茎干 yaw 与冻结矩阵不一致")
    if yaw is not None:
        return rotation(yaw), f"yaw_deg:{source}"
    if matrix is not None:
        return matrix, f"rotation_xy:{source}"
    return rotation(0), "identity_no_observed_yaw"


def map_height(height, alignment, inverse=False):
    if not alignment["converged"]:
        return None
    pivot, shift, slope = (alignment[key] for key in ("pivot_height_mm", "shift_mm", "slope"))
    if inverse:
        height -= shift
        return height if height <= pivot else pivot + (height-pivot)/(1+slope)
    return height + shift + slope * max(0., height-pivot)


def orientation_error_degrees(cosine):
    return math.degrees(math.acos(min(1., max(-1., cosine))))


def one_sided_sign_permutation(values):
    observed = math.fsum(values)
    if len(values) == 0:
        return None
    return sum(math.fsum(s*v for s, v in zip(signs, values)) >= observed-1e-12
               for signs in product((-1, 1), repeat=len(values))) / (2**len(values))


def evaluate(cfg, observations, alignments, edges):
    days = cfg["dates"]
    ordered_windows = list(zip(days, days[1:]))
    if sorted(alignments) != ordered_windows:
        raise ValueError("日期与冻结 ITA 窗口不一致")
    accepted = Counter()
    eligible = Counter()
    support = Counter()
    matched_diagnostics = []
    eligible_nodes = {day: set() for day in days}
    for row in sorted(edges, key=lambda edge: (window(edge), edge["source_node"], edge["target_node"])):
        if row["status"] != "matched":
            continue
        a, b = window(row)
        accepted[a, b] += 1
        source = observations[a][row["source_node"]]
        target = observations[b][row["target_node"]]
        margin = float(row["margin"])
        admitted = margin >= cfg["identity"]["matched_margin_min"]
        if admitted:
            eligible[a, b] += 1
        if admitted and allowed(source) and allowed(target):
            support[a, b] += 1
        for day, node in ((a, source), (b, target)):
            if admitted and allowed(node):
                eligible_nodes[day].add(node["node"])
        matched_diagnostics.append(dict(date_from=a, date_to=b, source=row["source_node"], target=row["target_node"],
                                        margin=margin, above_floor=admitted, above_old_floor=margin>=.50,
                                        source_allowed=allowed(source), target_allowed=allowed(target)))
    rows, anchors = [], []
    for a, b in ordered_windows:
        alignment = alignments[a, b]
        matrix, matrix_source = yaw_matrix(alignment)
        example_heights = [alignment["pivot_height_mm"]+delta for delta in (-10., 0., 10.)]
        height_error = max(abs(map_height(map_height(h, alignment), alignment, True)-h) for h in example_heights) if alignment["converged"] else None
        selected = []
        missing = []
        for source, target in sorted(alignment["anchor_pairs"]):
            p = observations[a].get(source, {}).get("petiole_azimuth_deg")
            q = observations[b].get(target, {}).get("petiole_azimuth_deg")
            if p is None or q is None or not (math.isfinite(p) and math.isfinite(q)):
                missing.append([source, target])
                continue
            u, v = horizontal(p), horizontal(q)
            scores = dict(forward=dot(transform(matrix, u), v), unchanged=dot(u, v),
                          inverse=dot(transform(matrix, u, inverse=True), v))
            if abs(scores["forward"]-dot(u, transform(matrix, v, inverse=True))) > 1e-10:
                raise ValueError("正向与逆向回代计算不一致")
            selected.append(dict(date_from=a, date_to=b, source=source, target=target,
                                 source_azimuth_deg=p, target_azimuth_deg=q, **scores,
                                 angle_deg={key: orientation_error_degrees(value) for key, value in scores.items()}))
        anchors.extend(selected)
        scores = {key: mean(r[key] for r in selected) if selected else None for key in ("forward", "unchanged", "inverse")}
        rows.append(dict(date_from=a, date_to=b, frozen_anchors=len(alignment["anchor_pairs"]),
                         evaluated_anchors=len(selected), missing_anchors=missing, matrix=matrix, source=matrix_source,
                         yaw_deg=math.degrees(math.atan2(matrix[1][0], matrix[0][0])),
                         converged=alignment["converged"], max_axial_roundtrip_error_mm=height_error,
                         accepted_edges=accepted[a, b], edges_above_floor=eligible[a, b], both_endpoints_allowed=support[a, b],
                         **scores))
    analyzable = [row for row in rows if row["evaluated_anchors"]]
    comparisons = {}
    for alternative in ("unchanged", "inverse"):
        differences = [r["forward"]-r[alternative] for r in analyzable]
        comparisons[alternative] = dict(mean_gain=mean(differences) if differences else None,
                                       windows_improved=sum(x>1e-12 for x in differences),
                                       windows_tied=sum(abs(x)<=1e-12 for x in differences),
                                       windows_worse=sum(x< -1e-12 for x in differences),
                                       one_sided_p=one_sided_sign_permutation(differences))
    test_passed = (len(analyzable) == cfg["rotation_check"]["window_count"]
                   and all(row["mean_gain"] > 0 and row["one_sided_p"] <= cfg["rotation_check"]["alpha"]
                           for row in comparisons.values()))
    fallback_eligible = {
        day: sorted(row['node'] for row in observations[day].values()
                    if allowed(row) and row['node'] not in eligible_nodes[day]
                    and row['candidate_quality'] >= cfg['identity']['fallback_quality_min']
                    and row['visibility_sectors'] >= cfg['identity']['fallback_sectors_min'])
        for day in days
    }
    return dict(passed=test_passed, windows_evaluated=len(analyzable), windows_requested=len(rows),
                anchors_evaluated=len(anchors), comparisons=comparisons, windows=rows, anchors=anchors,
                all_matched_edges=sum(accepted.values()), above_margin_floor=sum(eligible.values()),
                legacy_above_margin_floor=sum(r["above_old_floor"] for r in matched_diagnostics),
                supported_local_nodes={day: len(eligible_nodes[day]) for day in days},
                eligible_fallback_nodes=fallback_eligible, matched_edges=matched_diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-fallback", action="store_true", help="Inspect the v1 TJR convention that filled missing azimuth with zero.")
    args = parser.parse_args()
    cfg = acceptance()
    for filename, expected in sorted(load(SIGNATURE)["lineage"]["prediction_inputs"].items()):
        if digest(project_path(filename)) != expected:
            raise ValueError(f"冻结预测输入 SHA-256 变化：{filename}")
    observations = {day: {row["node"]: row for row in rows}
                    for day, rows in sorted(load(V1_OBSERVATIONS)["dates"].items())}
    alignments = {window(row): literal_eval(row["ita_alignment"]) for row in read_csv(ALIGNMENTS)}
    candidate_path = project_path(project_path(ALIGNMENTS).parent / "candidates_frozen.json")
    source = "legacy_v1_tjr_observations"
    prefix = "rotation" if args.legacy_fallback else "rotation_native"
    if not args.legacy_fallback:
        candidate_hash = load(project_path(STAGE3))["files"][str(candidate_path.relative_to(ROOT))]
        if digest(candidate_path) != candidate_hash:
            raise ValueError("冻结 B2 候选 SHA-256 不一致")
        graph = load(candidate_path)
        if any(row["ita_alignment"] != alignments[window(row)] for row in graph["alignments"]):
            raise ValueError("冻结 B2 候选与 CSV 的 ITA 轴向/偏航变换不一致")
        for day, obs in sorted(observations.items()):
            scan = graph["scans"][f"2025-{day}"]
            for node in sorted(scan["nodes"], key=lambda item: item["id"]):
                row = obs[node["id"]]
                if any(abs(a-b) > 1e-6 for a, b in zip(row["xyz_mm"], node["xyz"])):
                    raise ValueError(f"B2 与冻结 TJR 候选不一致：{day} {node['id']}")
                row["petiole_azimuth_deg"] = node["azimuth"]
        source = str(candidate_path.relative_to(ROOT))
    result = evaluate(cfg, observations, alignments, read_csv(MATCHES))
    result["anchor_azimuth_source"] = source
    write_json(stage(24)/f"{prefix}_anchor_audit.json", result)
    output = stage(24)/f"{prefix}_windows.csv"
    if output.exists():
        raise FileExistsError(output)
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["windows"][0]))
        writer.writeheader()
        writer.writerows(result["windows"])
    for row in result["windows"]:
        print(row["date_from"], row["date_to"], "anchors", row["evaluated_anchors"], "yaw", round(row["yaw_deg"], 4),
              "cos", *(None if row[key] is None else round(row[key], 5) for key in ("forward", "unchanged", "inverse")), flush=True)
    print(result["comparisons"], "passed", result["passed"], flush=True)
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
