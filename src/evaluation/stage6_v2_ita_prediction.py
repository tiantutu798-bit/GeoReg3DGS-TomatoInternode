"""Run frozen ITA kernels with explicit profile weights in a batch-private output tree."""
import argparse
from importlib import import_module, reload
from inspect import getsource
from pathlib import Path
import sys
from time import perf_counter

from stage6_v2_execution import LOG, read, save, stamp
from stage6_junction_candidates import PROFILES

MODULES = ("16_ita_alignment_and_candidates_v7_3", "17_ita_baselines",
           "18_ita_joint_milp_v7_3", "19_ita_multiday_recovery_v7_3")
BASELINE_WEIGHTS = dict(height=.65, salience=.17, horizontal=.19, az_quadratic=.13,
                        az_excess=.17, reject_bias=.24, reject_slope=.72, edge_change=.17)
ATTACHMENT_TERMS = (
    ("height", ".65", "*error"), ("salience", ".17", "*np.abs(left-right)"),
    ("horizontal", ".19", "*horizontal"), ("az_quadratic", ".13", "*turn**2"),
    ("az_excess", ".17", "*max(0., turn-.45)"),
)
REJECT_TERM = ".24 + .72*np.minimum(left, right)"
EDGE_TERM = ".17 * change"
WEIGHT_KEYS = {*BASELINE_WEIGHTS}


def patch_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected exactly one frozen ITA coefficient term: {before}")
    return source.replace(before, after)


def bind_weights(solver, weights):
    if not weights:
        return
    unknown = set(weights) - WEIGHT_KEYS
    if unknown:
        raise ValueError(f"Unknown ITA weights: {sorted(unknown)}")
    source = getsource(solver.attachment_cost)
    original = source
    for name, literal, suffix in ATTACHMENT_TERMS:
        if name in weights:
            source = patch_once(source, literal+suffix, repr(weights[name])+suffix)
    if {"reject_bias","reject_slope"} & weights.keys():
        bias = weights.get("reject_bias", BASELINE_WEIGHTS["reject_bias"])
        slope = weights.get("reject_slope", BASELINE_WEIGHTS["reject_slope"])
        source = patch_once(source, REJECT_TERM, f"{bias!r} + {slope!r}*np.minimum(left, right)")
    if source != original:
        exec(compile(source, solver.__file__, "exec"), solver.__dict__)
    if "edge_change" in weights:
        edge = patch_once(getsource(solver.edge_score), EDGE_TERM, f"{weights['edge_change']!r} * change")
        exec(compile(edge, solver.__file__, "exec"), solver.__dict__)


def bind(solver, profile):
    bind_weights(solver, {k:v for k,v in PROFILES[profile]["values"].items() if k in WEIGHT_KEYS})


def selfcheck():
    start = perf_counter()
    solver = import_module(MODULES[2])
    cases = {}
    for profile, spec in PROFILES.items():
        reload(solver)
        original = solver.attachment_cost
        original_edge = solver.edge_score
        bind(solver, profile)
        expected = {k:v for k,v in spec["values"].items() if k in WEIGHT_KEYS}
        if not expected:
            assert solver.attachment_cost is original and solver.edge_score is original_edge
        else:
            for name,value in expected.items():
                method = solver.edge_score if name=="edge_change" else solver.attachment_cost
                assert value in method.__code__.co_consts, (profile,name,value)
        cases[profile] = dict(passed=True, weights=expected,
            identity_preserving=solver.attachment_cost is original and solver.edge_score is original_edge)
    reload(solver)
    bind_weights(solver,dict(reject_bias=.215,reject_slope=.735))
    assert all(x in solver.attachment_cost.__code__.co_consts for x in (.215,.735))
    elapsed=round(perf_counter()-start,6)
    save(LOG/"ita_profile_binding_selfcheck_v2.json", dict(passed=all(r["passed"] for r in cases.values()),
         profiles=cases,elapsed_seconds=elapsed,both_rejection_terms_changed_in_combined_unit_case=True,
         tested_at=stamp()),seal=True)
    print(f"ITA profiles {len(cases)}/{len(cases)}, {elapsed:.3f} s; BFS binding changes=0",flush=True)


def main():
    if sys.argv[1:] == ["--selfcheck"]:
        selfcheck()
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--backend", choices=("B1", "B2"), required=True)
    p.add_argument("--profile", choices=tuple(PROFILES), default="bfs_frozen")
    p.add_argument("--gap-dates", nargs=3)
    a = p.parse_args()
    if not a.work.resolve().is_relative_to(LOG.resolve()):
        raise ValueError("Prediction scratch must be under the authorized run log")
    spec = read(a.manifest)
    common = import_module("ita_common")
    common.RESULTS = a.work
    stages = [import_module(name) for name in MODULES]
    bind(stages[2], a.profile)
    argv = [__file__, "--batch", "prediction", "--backend", a.backend,
            "--plant", spec["plant"], "--year", str(spec["year"]), "--dates",
            *sorted(spec["scan_inputs"]), "--scan-manifest", str(a.manifest)]
    for stage in stages:
        options = ["--gap-dates", *a.gap_dates] if stage is stages[-1] and a.gap_dates else []
        sys.argv = [*argv, *options]
        stage.main()


if __name__ == "__main__":
    main()
