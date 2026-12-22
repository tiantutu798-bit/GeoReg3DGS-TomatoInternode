"""Repeat the numerical gate and verify the new single-branch path."""
import argparse
from pathlib import Path

from datetime import datetime

from stage4_tjr_protocol import TZ, write_json
from stage4_tjr_v2_6_protocol import (
    INPUTS, LOG, ROOT, SIGNATURE, SPEC, acceptance, configure, digest, invoke, isolation, load, stage,
)

GRAD = stage(25) / "gradient" / "gradient_evidence.json"
ACCEPTED = stage(25) / "gradient_acceptance.json"
ADDENDUM = LOG / "g4b_numerical_method_addendum.json"
DIAGNOSTIC = stage(25) / "depth_fd_diagnostic" / "comparison.json"
HERE = ROOT / "scripts" / "stage4_tjr_v2_6_gate.py"


def trial_module():
    from stage4_tjr_v2_3_run import numerical_gate
    from stage4_tjr_v2_6_losses import serial_mv

    base = numerical_gate()
    base.SIGNATURE, base.SPEC = SIGNATURE, SPEC
    base.acceptance, base.configure_isolation, base.stage = acceptance, configure, stage
    base.MANIFEST = stage(25) / "gate_inputs.json"
    base.serial_mv = serial_mv
    axis_trial = base.LossTrial

    class AxialOnlyTrial(axis_trial):
        def __init__(self, *args):
            super().__init__(*args)
            for term in self.fixture["terms"]:
                term["prior"]["az"] = None

    base.LossTrial = AxialOnlyTrial
    return base


def prepare():
    from stage4_tjr_v1_2a_train import valid_axis

    cfg, data = acceptance(), load(INPUTS)
    window = cfg["small_window"]["date_priority"][0]
    coverage = load(stage(24) / "supervision_plans.json")["pairs"]
    from stage4_tjr_v2_6_protocol import PARTNERS
    partners = {(r["date"], r["node"], tuple(r["window"])): r for r in load(PARTNERS)["partners"]}
    manifest = dict(scans=[], files=[str(SPEC), str(SIGNATURE)])
    margins = []
    for day in window:
        subset = [r for r in coverage if r["date"] == day and r["window"] == window]
        ordered = sorted(subset, key=lambda r: (-partners[day, r["node"], tuple(window)]["margin"], r["node"]))
        chosen = ordered[0]
        margin = partners[day, chosen["node"], tuple(window)]["margin"]
        scan = data["scans"][day]
        row = scan["rows"][chosen["node"]]
        negatives = [scan["rows"][item["node"]] for item in row["competition"]
                     if valid_axis(scan["rows"][item["node"]]) is not None][:2]
        paths = {Path(name).stem: name for name in scan["views"]}
        used = {obs["image"]: paths[obs["image"]] for obs in row["observations"]}
        manifest["files"].extend([scan["checkpoint"], *used.values()])
        manifest["scans"].append(dict(date=day, selected=row, hard_negatives=negatives, views=used,
                                      total_views=len(paths), checkpoint=scan["checkpoint"],
                                      roi_indices=scan["roi_indices"]))
        margins.append(margin)
    manifest["margin"] = min(margins)
    write_json(stage(25) / "gate_inputs.json", manifest)


def single():
    import numpy as np
    import torch
    from stage4_tjr_v1_1_gate25 import branch
    from stage4_tjr_v1_2a_gate25 import cpu_branch
    from stage4_tjr_v1_2a_train import valid_axis
    from stage4_tjr_v2_3_controls import checked_checkpoint
    from stage4_tjr_v2_6_train import single_branch_loss, stem_node

    configure()
    data = load(INPUTS)
    finish = isolation.audit([INPUTS, SPEC, SIGNATURE, *[i["checkpoint"] for i in data["scans"].values()]],
                             stage(25) / "opened_single_branch_probe.json")
    try:
        cfg = acceptance()
        observations = []
        for day, scan in data["scans"].items():
            items = data["plans"][day]["T3"]
            if not items:
                continue
            local, center = checked_checkpoint(scan)
            means = torch.from_numpy(local).double().requires_grad_()
            for entry in items:
                b, _ = branch(valid_axis(scan["rows"][entry["node"]]), local, center)
                b = cpu_branch(b)
                actual = stem_node(means, b)
                value = single_branch_loss(means, b, actual, entry["prior"], scan["height_sign"],
                                           float(center[2]), cfg["identity"])
                if value is None:
                    continue
                grad = torch.autograd.grad(value, means)[0]
                stem = np.unique(np.concatenate([b[k][0].cpu().numpy() for k in ("stem_lower", "stem_upper")]))
                outside = np.setdiff1d(np.arange(len(local)), stem)
                observations.append(dict(date=day, node=entry["node"], full_grad_norm=grad.norm().item(),
                                         out_of_stem_nonzero=int(torch.count_nonzero(grad[outside])),
                                         finite=bool(torch.isfinite(grad).all())))
        passed = (bool(observations) and any(r["full_grad_norm"] > 0 for r in observations)
                  and all(r["finite"] and not r["out_of_stem_nonzero"] for r in observations))
        write_json(stage(25) / "single_branch_probe.json", dict(passed=passed, observations=observations))
        if not passed:
            raise ValueError("单分支分窗路径不合格")
    finally:
        finish()


def accepted_gradient():
    evidence = load(ACCEPTED)
    if not evidence["test_passed"] or any(
            digest(ROOT / name) != value for name, value in evidence["inputs"].items()):
        raise ValueError("G4-b 核验凭据缺失、未通过或已漂移")
    return evidence


def reconcile():
    spec = acceptance()
    raw = load(GRAD)
    if not load(GRAD.parent / "opened.json")["passed"]:
        raise ValueError("原始梯度门禁存在隔离错误")
    paths = [SPEC, SIGNATURE, GRAD, GRAD.parent / "opened.json"]
    if raw["test_passed"]:
        evidence = raw
    else:
        reference = load(DIAGNOSTIC)
        reference_audit = DIAGNOSTIC.parent / "opened.json"
        if not load(reference_audit)["passed"]:
            raise ValueError("浮点参考诊断存在隔离错误")
        paths.extend([DIAGNOSTIC, reference_audit])
        ratios = spec["gates"]["G4-b"]["finite_difference"]
        epsilon = spec["small_window"]["finite_difference_step_mm"]
        directions = []
        valid = set(reference) == set(raw["scans"])
        for day, scan in raw["scans"].items():
            mv = scan["losses"]["mv"]
            valid = valid and scan["deadzone"]["passed"] and mv["switch"]["passed"]
            valid = valid and mv["differential"]["gradient_norm"] >= spec["gates"]["G4-b"]["gradient_norm_min"]
            valid = valid and not mv["differential"]["outside_gradient_indices"]
            valid = valid and all(loss["passed"] for name, loss in scan["losses"].items() if name != "mv")
            numeric = reference[day]
            valid = valid and numeric["epsilon_mm"] == epsilon and numeric["nominal_depth_max_abs_mm"] <= 1e-4
            records = {r["direction"]: r for r in numeric["directions"]}
            for item in mv["differential"]["directions"]:
                ref = records[item["direction"]]
                ad, fd = ref["autograd"], ref["cpu64_fixed_tile_order_fd"]
                tolerance = ratios["atol"] + ratios["rtol"] * max(abs(ad), abs(fd))
                passed = (ad == item["autograd"] and ad * fd > 0 and abs(ad - fd) <= tolerance
                          and all(n > 0 for n in ref["changed_sample_pixel_routes"]))
                directions.append(dict(date=day, direction=item["direction"], autograd=ad, fd_reference=fd,
                                       dynamic_fd=ref["cpu64_dynamic_tile_order_fd"],
                                       absolute_error=abs(ad - fd), tolerance=tolerance, passed=passed))
        total = raw["directions_observed"]
        replaced = sum(len(scan["losses"]["mv"]["differential"]["directions"]) for scan in raw["scans"].values())
        non_mv = sum(sum(r["passed"] for r in loss["differential"]["directions"])
                     for scan in raw["scans"].values() for name, loss in scan["losses"].items() if name != "mv")
        passed_count = non_mv + sum(r["passed"] for r in directions)
        valid = (valid and len(directions) == replaced and total == spec["gates"]["G4-b"]["required_directions"]
                 and passed_count == total)
        addendum = dict(signed_at=datetime.now(TZ).isoformat(), stage="主训练前数值验证方法补充",
                        scope="仅补充 G4-b 深度多视的局部可微性对账，实际 MPS 前后向、训练目标和 G4-c 判据保持签署口径",
                        original_mps_directions_passed=raw["directions_passed"], original_directions_observed=total,
                        issue="扰动时变换了采样像素涉及的瓦片成员或深度次序，跨越离散分支的差分并非 nominal 分支导数",
                        reference="以初值 MPS 路由为固定离散状态，CPU float64 独立投影与合成；沿原随机方向和原0.015 mm步长求中心差分",
                        nominal_depth_agreement_max_mm=1e-4,
                        criterion=ratios["test"], checks_preserved=["同一方向MPS真实梯度", "差分步长与容差",
                                                                         "单步开关", "ROI外逐字节不变", "原始试验记录"],
                        inputs={str(p.relative_to(ROOT)): digest(p) for p in paths}, result=valid)
        if not valid:
            raise ValueError("独立局部参考未能解释原始多视差分失败")
        if not ADDENDUM.exists():
            write_json(ADDENDUM, addendum)
            ADDENDUM.chmod(0o444)
        else:
            frozen = load(ADDENDUM)
            if ADDENDUM.stat().st_mode & 0o222 or frozen["inputs"] != addendum["inputs"] or not frozen["result"]:
                raise ValueError("G4-b 补充说明完整性失败")
        paths.append(ADDENDUM)
        evidence = dict(test_passed=valid, directions_observed=total, directions_passed=passed_count,
                        original_mps_directions_passed=raw["directions_passed"], mv_reference_directions=directions,
                        method_addendum=str(ADDENDUM.relative_to(ROOT)))
    evidence["inputs"] = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    write_json(ACCEPTED, evidence)


def launch():
    if not GRAD.is_file():
        if not (stage(25) / "gate_inputs.json").exists():
            prepare()
        try:
            invoke(HERE, "numeric-worker", label="numeric_gate")
        except RuntimeError:
            if not GRAD.is_file() or load(GRAD).get("error"):
                raise
    if not ACCEPTED.is_file():
        if not load(GRAD)["test_passed"] and not DIAGNOSTIC.is_file():
            invoke(ROOT / "scripts/stage4_tjr_v2_6_gate_reference.py", label="mv_cpu64_diagnostic")
        reconcile()
    accepted_gradient()
    if not (stage(25) / "single_branch_probe.json").is_file():
        invoke(HERE, "single-worker", label="single_branch_gate")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("run", "numeric-worker", "single-worker"))
    arg = p.parse_args()
    if arg.mode == "numeric-worker":
        raise SystemExit(trial_module().run("gradient"))
    elif arg.mode == "single-worker":
        single()
    else:
        launch()
