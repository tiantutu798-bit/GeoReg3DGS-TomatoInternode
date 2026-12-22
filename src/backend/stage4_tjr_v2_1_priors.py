"""Validate frozen transforms and qualify axis and azimuth priors per window."""

from ast import literal_eval
from collections import defaultdict
import csv
import math
from statistics import mean

import numpy as np

from stage4_tjr_isolation import audit
from stage4_tjr_preflight import digest, project_path
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_1_protocol import V1_OBSERVATIONS
from stage4_tjr_v1_2a_inputs import allowed
from stage4_tjr_v2_0_alignment import map_height, transform, yaw_matrix, window, read_csv, horizontal, dot
from stage4_tjr_v2_1_protocol import ALIGNMENTS, CANDIDATES, MATCHES, SIGNATURE, SPEC, acceptance, configure_isolation, load, stage


def verify_geometry(graph, alignments, observations):
    for key, scan in sorted(graph["scans"].items()):
        sign = scan["board_plant_side_z_sign"]
        if sign not in (-1, 1):
            raise ValueError(f"高度坐标符号异常：{key}")
        for node in sorted(scan["nodes"], key=lambda r: r["id"]):
            obs = observations[key[5:]][node["id"]]
            if (abs(sign * node["xyz"][2] - node["height"]) > 1e-5
                    or not np.allclose(node["xyz"], obs["xyz_mm"], atol=1e-7, rtol=0.)):
                raise ValueError(f"B2 与 TJR 坐标不一致：{key} {node['id']}")
    for w in sorted(alignments):
        transform_spec = alignments[w]["ita_alignment"]
        matrix, _ = yaw_matrix(transform_spec)
        for axis in ((1., 0.), (0., 1.)):
            if not np.allclose(transform(matrix, transform(matrix, axis), inverse=True), axis, atol=1e-8, rtol=0):
                raise ValueError(f"偏航坐标回代失败：{w}")
        if transform_spec["converged"]:
            for day in w:
                for row in graph["scans"][f"2025-{day}"]["nodes"]:
                    h = row["height"]
                    reverse = day == w[1]
                    result = map_height(map_height(h, transform_spec, reverse), transform_spec, not reverse)
                    if not math.isclose(result, h, abs_tol=1e-8, rel_tol=0.):
                        raise ValueError(f"轴向回代失败：{w} {row['id']}")


def qualify(a, b, meta, links, by_day, observations, minimum):
    fit = meta["ita_alignment"]
    rotation, rotation_source = yaw_matrix(fit)
    fitted_a, fitted_b = (set(values) for values in zip(*fit["anchor_pairs"])) if fit["anchor_pairs"] else (set(), set())
    mature_stop = fit.get("mature_stop_mm")
    excluded, tested, azimuth_pairs = [], [], []
    for link in links:
        x, y = link["source_node"], link["target_node"]
        left, right = by_day[a][x], by_day[b][y]
        h, target = left["height"], right["height"]
        if not allowed(observations[a][x]) or not allowed(observations[b][y]):
            excluded.append([x, y, "端点观测未过门槛"])
        elif left["axis_order"] or right["axis_order"]:
            excluded.append([x, y, "非主轴节点"])
        elif x in fitted_a or y in fitted_b:
            excluded.append([x, y, "冻结拟合锚点端点"])
        elif mature_stop is None or meta["ita_mode"] != "overlap_stem_board_rigid":
            excluded.append([x, y, "不能核对冻结拟合实际使用范围"])
        elif min(h + fit["shift_mm"], target) <= mature_stop + 2.0:
            excluded.append([x, y, "落在冻结茎段或下位配对范围内"])
        elif fit["converged"]:
            tested.append(dict(source=x, target=y, measured_source_mm=h, measured_target_mm=target,
                               no_mapping_abs_mm=abs(h-target), forward_abs_mm=abs(map_height(h,fit)-target),
                               reverse_abs_mm=abs(map_height(target,fit,True)-h)))
            if left["azimuth"] is not None and right["azimuth"] is not None and fit.get("yaw_deg") is not None:
                u, v = horizontal(left["azimuth"]), horizontal(right["azimuth"])
                azimuth_pairs.append(dict(source=x, target=y, frozen=dot(transform(rotation,u),v),
                                          identity=dot(u,v), inverse=dot(transform(rotation,u,True),v)))
    for rows_to_check in (tested, azimuth_pairs):
        if any(len({row[key] for row in rows_to_check}) != len(rows_to_check) for key in ("source","target")):
            raise ValueError(f"验证配对重复端点：{a} {b}")
    axial = {name: mean(r[name] for r in tested) if tested else None
             for name in ("no_mapping_abs_mm", "forward_abs_mm", "reverse_abs_mm")}
    azimuth = {name: mean(r[name] for r in azimuth_pairs) if azimuth_pairs else None
               for name in ("frozen", "identity", "inverse")}
    use_axial = len(tested) >= minimum and max(axial["forward_abs_mm"], axial["reverse_abs_mm"]) < axial["no_mapping_abs_mm"]
    use_azimuth = len(azimuth_pairs) >= minimum and azimuth["frozen"] > max(azimuth["identity"], azimuth["inverse"])
    return dict(date_from=a, date_to=b, use_axial=use_axial, use_azimuth=use_azimuth,
                n_axis=len(tested), n_azimuth=len(azimuth_pairs), axial=axial, azimuth=azimuth,
                matches_above_margin=len(links),
                both_endpoints_allowed=sum(allowed(observations[a][r["source_node"]]) and
                                           allowed(observations[b][r["target_node"]]) for r in links),
                axial_pairs=tested, azimuth_pairs=azimuth_pairs, excluded=excluded,
                rotation_source=rotation_source, rotation=rotation, fit=fit)


def main():
    configure_isolation()
    files = [SPEC, SIGNATURE, V1_OBSERVATIONS, *(project_path(s) for s in (MATCHES, ALIGNMENTS, CANDIDATES))]
    finish = audit(files, stage(24)/"opened_priors.json")
    try:
        spec = acceptance()
        for name, sha in sorted(load(SIGNATURE)["prediction_inputs"].items()):
            if digest(project_path(name)) != sha:
                raise ValueError(f"预注册输入变化：{name}")
        observations = {day:{row["node"]: row for row in rows}
                        for day, rows in sorted(load(V1_OBSERVATIONS)["dates"].items())}
        graph = load(project_path(CANDIDATES))
        alignments = {window(row):row for row in graph["alignments"]}
        for row in read_csv(ALIGNMENTS):
            if alignments[window(row)]["ita_alignment"] != literal_eval(row["ita_alignment"]):
                raise ValueError("封板候选与冻结 CSV 对齐参数不一致")
        verify_geometry(graph, alignments, observations)
        by_day = {day[5:]:{row["id"]:row for row in scan["nodes"]} for day,scan in sorted(graph["scans"].items())}
        pool = defaultdict(list)
        for row in sorted(read_csv(MATCHES), key=lambda r:(window(r),r["source_node"],r["target_node"])):
            if row["status"] == "matched" and float(row["margin"]) >= spec["identity"]["matched_margin_min"]:
                pool[window(row)].append(row)
        windows = [qualify(a,b,alignments[a,b],pool[a,b],by_day,observations,spec["prior_validation"]["min_disjoint_pairs"])
                   for a,b in sorted(alignments)]
        eligible_positive = [r for r in windows if (r["use_axial"] or r["use_azimuth"])
                             and r["both_endpoints_allowed"] and [r["date_from"],r["date_to"]]
                             not in spec["prior_validation"]["negative_windows"]]
        chosen = sorted(eligible_positive, key=lambda r:(-max(r["n_axis"],r["n_azimuth"]),r["date_from"]))
        positive = [chosen[0][key] for key in ("date_from","date_to")] if chosen else None
        write_json(stage(24)/"prior_qualification.json",dict(geometry_passed=True, positive_window=positive, windows=windows))
        fields = ("date_from","date_to","matches_above_margin","both_endpoints_allowed",
                  "n_axis","n_azimuth","use_axial","use_azimuth","axial","azimuth")
        with (stage(24)/"window_prior_coverage.csv").open("x", newline="",encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle,fieldnames=fields,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(windows)
        print("预注册小窗", positive, [(r["date_from"],r["date_to"],r["n_axis"],r["use_axial"],r["use_azimuth"]) for r in windows], flush=True)
    finally:
        finish()


if __name__ == "__main__":
    main()
