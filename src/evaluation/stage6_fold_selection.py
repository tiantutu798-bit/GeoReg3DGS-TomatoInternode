"""Derive fold calibration tolerances and rank preregistered dev/validation aggregates."""
from fractions import Fraction
import math
from statistics import quantiles

from stage6_execution import FOLDS, read
from stage6_selection import BFS_PROFILE, MIN_IDENTITY_N, MIN_METRIC_N, choose, f1

DENOM = {"BFS": (25,31), "BBH": (0,4), "CH": (27,43)}


def tolerance(fold, calibration_records):
    dev, val, test = FOLDS[fold]
    if test in calibration_records or set(calibration_records) != {dev, val}:
        raise ValueError("Repeatability may use calibration from development and validation only")
    scans = []
    for plant, paths in calibration_records.items():
        for path in paths:
            entry = read(path)
            if entry["status"] != "independent_nominal_check_pass":
                continue
            checks = entry["check_pairs"]
            quads = entry["repeat_jackknife"]
            if "D-E" not in checks or len(quads) < 2:
                raise ValueError("A qualified calibration is missing independent-repeatability evidence")
            e_check = max(abs(checks[k]["error_mm"]) for k in ("D-E", "B-E") if k in checks)
            e_rep = 35.0 * max(abs(q["relative_to_full_percent"]) / 100 for q in quads)
            u_scan = math.hypot(e_check, e_rep)
            scans.append(dict(path=str(path), plant=plant, e_check_mm=e_check, e_rep_mm=e_rep, u_scan_mm=u_scan))
    if not scans:
        raise ValueError("No independently calibrated scan in development and validation")
    values = sorted(row["u_scan_mm"] for row in scans)
    u95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
    strict_node = max(2.5, math.ceil(2 * 1.96 * u95) / 2)
    strict_delta = max(2.5, math.ceil(2 * math.sqrt(2) * 1.96 * u95) / 2)
    return dict(tau_node_mm=[strict_node, max(3.5, strict_node+1)],
                tau_delta_mm=[strict_delta, max(3.5, strict_delta+1)], u95_mm=u95, inputs=scans)


def choose_fold(fold, validation, development, profiles):
    dev, val, test = FOLDS[fold]
    # Reuse strict validation of aggregate schemas and denominators under both roles.
    qualified = choose(dict(val_plant=val, dev_plant=dev, test_plant=test), validation, profiles, DENOM[val])
    choose(dict(val_plant=dev, dev_plant=val, test_plant=test), development, profiles, DENOM[dev])
    if not qualified["selection_qualified"]:
        return qualified

    def metric(row, *, val_role):
        edge, node = f1(row["edge"]), f1(row["node"])
        if row["n_metric"] >= MIN_METRIC_N:
            primary = (Fraction(row["s_metric"], row["n_metric"]), edge)
        elif row["n_identity"] >= MIN_IDENTITY_N:
            primary = (edge,)
        else:
            return ()
        return (*primary, node) if val_role else primary

    def key(profile):
        return (metric(validation[profile], val_role=True), metric(development[profile], val_role=False),
                profile == BFS_PROFILE, -profiles[profile])

    selected = max(sorted(profiles), key=key)
    return dict(qualified, selected=selected)


if __name__ == "__main__":
    def counts(plant, s, tp):
        n, n_id = DENOM[plant]
        return dict(plant=plant, n_metric=n, s_metric=s, n_identity=n_id,
                    edge=dict(tp=tp, fp=0, fn=n_id-tp), node=dict(tp=tp, fp=0, fn=n_id-tp))

    profiles = {BFS_PROFILE:0, "other":1}
    val = {k:counts("BBH", 0, 2) for k in profiles}
    dev = {BFS_PROFILE:counts("BFS", 3, 3), "other":counts("BFS", 4, 3)}
    assert choose_fold("fold_1", val, dev, profiles)["selected"] == "other"
    val["other"] = counts("BBH", 0, 1)
    assert choose_fold("fold_1", val, dev, profiles)["selected"] == BFS_PROFILE
    print("Two deterministic dev/val tie-breaker checks passed.")
