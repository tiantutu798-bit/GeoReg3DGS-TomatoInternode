"""Assign actual adjacent partners and construct matched training controls."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from stage4_tjr_losses import junction
from stage4_tjr_protocol import write_json
from stage4_tjr_v1_1_gate25 import branch
from stage4_tjr_v1_2a_gate25 import cpu_branch
from stage4_tjr_v1_2a_train import valid_axis
from stage4_tjr_v2_0_alignment import map_height
from stage4_tjr_v2_1_protocol import CANDIDATES
from stage4_tjr_v2_2_losses import axial_projection, xday_loss as axial_loss
from stage4_tjr_v2_3_controls import PARTNERS, PRIOR_EVIDENCE, checked_checkpoint, real_controls
from stage4_tjr_v2_3_losses import window_terms
from stage4_tjr_v2_4 import (
    CONTROL_INPUTS, FIXTURE_INPUTS, FIXTURE_SPEC, PARENT_INPUTS, SIGNATURE, SPEC, acceptance,
    configure_isolation, isolation,
    load, project_path, stage,
)

OUT = stage(24) / "real_control_preflight.json"


def one_to_one(pairs, options):
    """Maximize real replacements while preserving uniqueness with unchanged partners."""
    true_by_node = {pair["node"]: pair["partner"] for pair in pairs}
    candidate = {(r["node"], r["donor"]): r for r in options}
    sources = sorted(true_by_node)
    partners = sorted(set(true_by_node.values()) | {r["donor"] for r in options})
    if not sources:
        return []
    if len(set(true_by_node.values())) != len(sources):
        raise ValueError("冻结目标窗原始伙伴非一对一")
    weights = np.full((len(sources), len(partners)), np.inf)
    for i, node in enumerate(sources):
        for j, partner in enumerate(partners):
            if partner == true_by_node[node]:
                weights[i, j] = 0.
            elif (node, partner) in candidate:
                weights[i, j] = -1.
    rows, cols = linear_sum_assignment(weights)
    return [candidate[sources[i], partners[j]] for i, j in zip(rows, cols) if weights[i, j] < 0.]


def part_state(source, links, days):
    geometry = {}
    heights = {}
    for day in days:
        scan = source["scans"][day]
        local, center = checked_checkpoint(scan)
        means = torch.from_numpy(local).double().requires_grad_()
        used = {r["node"] for r in links if r["date"] == day and r["true"]["z"] is not None}
        branches = {}
        for node in sorted(used):
            fit, _ = branch(valid_axis(scan["rows"][node]), local, center)
            fit = cpu_branch(fit)
            branches[node] = fit
            projected = axial_projection(means, fit)
            heights[day, node] = scan["height_sign"] * (projected[2].item() + float(center[2]))
        geometry[day] = (means, branches, scan["height_sign"], float(center[2]))
    return geometry, heights


def gradient_evidence(geometry, node, first, second, spec):
    means, branches, sign, center = geometry
    fit = branches[node]
    proxy = means[0]
    grads = []
    for z in (first, second):
        value = axial_loss(means, fit, proxy, dict(z=z, az=None), sign, center, spec["identity"])
        grads.append(torch.autograd.grad(value, means)[0])
    norms = [g.norm().item() for g in grads]
    maximum = max(norms)
    relative = (grads[0] - grads[1]).norm().item() / maximum if maximum else 0.
    strength = min(norms) / maximum if maximum else 0.
    rule = spec["comparison"]["real_screen"]
    return dict(norms=norms, norm_ratio=strength, relative_difference=relative,
                passed=(min(norms) > 0 and strength >= rule["min_effect_strength_ratio"]
                        and relative >= rule["min_relative_gradient_difference"]))


def qualify(row, links, source, graph, fit, geometry, spec):
    days = row["window"]
    result = {}
    for day, partner_day in (days, days[::-1]):
        pool = {r["node"] for r in source["plans"][day]["T3"]}
        pairs = [r for r in links if r["date"] == day and r["window"] == days
                 and r["true"]["z"] is not None and r["node"] in pool]
        by_node = {r["node"]: r for r in pairs}
        heights = {r["id"]: r["height"] for r in graph[f"2025-{partner_day}"]["nodes"]}
        exact = []
        for candidate in row["days"][day]["options"]:
            node, donor = candidate["node"], candidate["donor"]
            if node not in by_node:
                continue
            target = map_height(heights[donor], fit, inverse=day == days[0])
            measured = gradient_evidence(geometry[day], node, by_node[node]["true"]["z"], target, spec)
            exact.append(candidate | dict(z=target, gradient=measured))
        result[day] = dict(active_T3_pairs=len(pairs), exact_options=exact,
                           assigned=one_to_one(pairs, [r for r in exact if r["gradient"]["passed"]]))
    return result


def build_inputs(source, links, picked, state, heights, spec, scope):
    days = picked["window"]
    key = "→".join(days)
    arms = ("T3", "T3-off", "T4-dir", "T4-real")
    grouped = defaultdict(list)
    for pair in links:
        if pair["date"] in days and any(v is not None for v in pair["true"].values()):
            grouped[pair["date"], pair["node"]].append(pair)
    records = deepcopy(source)
    gradients = []
    for day in days:
        donor = {r["node"]: r for r in picked["selected"][day]["assigned"]}
        plans = records["plans"][day]
        entries = plans["T3"]
        means, branches, sign, center = state[day]
        split_plans = {g: [] for g in arms}
        for item in entries:
            node = item["node"]
            pairs = sorted(grouped[day, node], key=lambda r: r["window"])
            if not pairs:
                for group in arms:
                    split_plans[group].append(item)
                continue
            for group in arms:
                terms = []
                for pair in pairs:
                    label = "→".join(pair["window"])
                    target = pair["true"].copy()
                    if label == key and target["z"] is not None:
                        if group == "T3-off":
                            target["z"] = None
                        elif group == "T4-dir":
                            target["z"] = 2 * heights[day, node] - target["z"]
                        elif group == "T4-real" and node in donor:
                            target["z"] = donor[node]["z"]
                    terms.append(dict(window=label, prior=target,
                                      enabled=any(v is not None for v in target.values()),
                                      scale=1. / len(pairs)))
                split_plans[group].append(item | {"prior": dict(terms=terms)})
            if node not in donor:
                continue
            variants = [split_plans[g][-1]["prior"] for g in arms]
            if any([v for v in p["terms"] if v["window"] != key]
                   != [v for v in variants[0]["terms"] if v["window"] != key] for p in variants):
                raise ValueError("其他窗口或固定分母发生变化")
            b = branches[node]
            _, _, j = junction(means, b)
            original, wrong = (window_terms(means, b, j, p, sign, center, spec["identity"])
                               for p in (variants[0], variants[3]))
            common_keys = original.keys() - {key}
            for label in common_keys:
                grads = [torch.autograd.grad(v[label], means, retain_graph=True)[0] for v in (original, wrong)]
                if not torch.equal(grads[0], grads[1]):
                    raise ValueError("非目标窗口的实际梯度发生变化")
            gradients.append(dict(day=day, node=node, target=key, **donor[node]["gradient"]))
        for arm, rows in split_plans.items():
            plans[arm] = rows
    records["files"] = sorted(set(records["files"] + [str(SPEC), str(SIGNATURE), str(OUT)]))
    records["v2_4_control"] = dict(window=days, scope=scope, selected=picked["selected"],
                                   gradient_checks=gradients)
    if scope == "negative_window_fixture":
        records["files"].append(str(FIXTURE_SPEC))
    return records


def main():
    torch.set_num_threads(1)
    configure_isolation()
    spec = acceptance()
    path = project_path(CANDIDATES)
    source = load(PARENT_INPUTS)
    windows = {(r["date_from"], r["date_to"]): r for r in load(PRIOR_EVIDENCE)["windows"]
               if r["use_axial"] or r["use_azimuth"]}
    days = sorted({day for win in windows for day in win})
    permitted = [PARENT_INPUTS, SPEC, SIGNATURE, PARTNERS, PRIOR_EVIDENCE, path, FIXTURE_SPEC,
                 *[source["scans"][d]["checkpoint"] for d in days]]
    finish = isolation.audit(permitted, stage(24) / "opened_real_controls.json")
    try:
        source = load(PARENT_INPUTS)
        windows = {(r["date_from"], r["date_to"]): r for r in load(PRIOR_EVIDENCE)["windows"]
                   if r["use_axial"] or r["use_azimuth"]}
        links = [p for p in load(PARTNERS)["partners"] if tuple(p["window"]) in windows]
        graph = load(path)["scans"]
        state, heights = part_state(source, links, days)
        evidence = real_controls(spec, windows, links, graph, source, heights)
        negatives = spec["prior_validation"]["negative_windows"]
        for row in evidence:
            row["window"] = list(row["window"])
            row["selected"] = qualify(row, links, source, graph, windows[tuple(row["window"])]["fit"],
                                      state, spec)
            row["one_to_one_available"] = row["axis"] and all(r["assigned"] for r in row["selected"].values())
            row["negative_window"] = row["window"] in negatives
        positives = sorted((r for r in evidence if r["one_to_one_available"] and not r["negative_window"]),
                           key=lambda r: (r["window"] != spec["comparison"]["window"], r["window"]))
        fixture_pick = load(FIXTURE_SPEC)["window"]
        fixture = next((r for r in evidence if r["window"] == fixture_pick and r["negative_window"]
                        and r["one_to_one_available"]), None)
        write_json(OUT, dict(passed=True, reference_read=False, eligible_positive_windows=[r["window"] for r in positives],
                             chosen_positive=positives[0]["window"] if positives else None,
                             fixture_available=fixture["window"] if fixture else None, windows=evidence))
        if positives:
            write_json(CONTROL_INPUTS, build_inputs(source, links, positives[0], state, heights, spec, "positive"))
        if fixture:
            write_json(FIXTURE_INPUTS, build_inputs(source, links, fixture, state, heights, spec, "negative_window_fixture"))
        print(f"预测侧可用正窗：{[r['window'] for r in positives]}；技术联调窗："
              f"{fixture['window'] if fixture else None}", flush=True)
    finally:
        finish()


if __name__ == "__main__":
    main()
