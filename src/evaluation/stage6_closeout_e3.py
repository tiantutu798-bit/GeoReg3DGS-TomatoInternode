"""Evaluate the frozen TJR activation gates and bind archived BFS predictions."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys

from stage4_tjr_v2_1_priors import qualify
from stage4_tjr_v2_6_inputs import select_windows
from stage6_closeout_execution import CORE, ROOT, SAM, V3, out, read, rows, run, save, sha, table

ARCHIVE="20261206_stage4_tjr_bfs_v2_6_g4c_fix"


def bfs():
    binding=read(out(36)/"bfs_stage4_v3_input_reconciliation.json")
    if not binding["passed"] or not all(a["same_file_bytes"] for a in binding["associations"]):
        raise RuntimeError("BFS Stage 4 reuse is not byte-matched to v3")
    base=ROOT/"results/27"/ARCHIVE
    archive=read(base/"final_sha256.json")["files"]
    plan=ROOT/"results/26"/ARCHIVE/"run_plan.json"
    training=read(plan)
    chosen=[ROOT/"results"/str(n)/ARCHIVE for n in (24,25,26)]
    files={key:value for key,value in archive.items() if any((ROOT/key).is_relative_to(p) for p in chosen)}
    for name in ("holdout.csv","resource_runs.csv","supervision_runs.csv","replay.csv","g4_a_geometry.json"):
        key=str((base/name).relative_to(ROOT))
        files[key]=archive[key]
    if any(sha(key)!=h for key,h in files.items()):
        raise RuntimeError("A BFS archived prediction, resource metric or gradient gate drifted")
    save(out(36)/"BFS_archive_intake.json",dict(status="reused_sealed_stage4",plant="BFS",development_exposed=True,
          scope="prediction and training assets only",existing_archive=str(base.relative_to(ROOT)),
          acceptance_sha256=sha("configs/stage4_tjr_v2_6_acceptance.json"),seeds=[792,793,794],
          archived_prediction_files=files,run_plan_sha256=sha(plan),
          run_plan_rows=len(training["runs"]) if "runs" in training else len(training),
          inherited_early_dates=["05-08","05-15"]))
    print("BFS",len(files),"archived files match",flush=True)


def structural_window(plant,fold):
    cfg=read("configs/stage4_tjr_v2_6_acceptance.json")
    arm=read(ROOT/"results/35"/V3/f"{fold}/associations.json")["B2"]
    graph=read(arm["candidates"])
    minimum=cfg["identity"]["minimum_window_matches_above_margin"]
    threshold=cfg["identity"]["matched_margin_min"]
    tests=cfg["prior_validation"]["min_disjoint_pairs"]
    by_day={day:{r["id"]:r for r in scan["nodes"]} for day,scan in graph["scans"].items()}
    # Optimistic observation eligibility establishes a structural upper bound.
    bound={day:{n:dict(blocked=[],competition=[{},{}]) for n in found} for day,found in by_day.items()}
    accepted=defaultdict(list)
    for r in rows(Path(arm["methods"]["ITA-Full"]["nodes"])):
        if r["status"]=="matched" and r["target_node"] and float(r["margin"])>=threshold:
            accepted[r["date_from"],r["date_to"]].append(r)
    all_windows=[]
    actual_possible=[]
    for alignment in graph["alignments"]:
        a,b=[alignment[k] for k in ("date_from","date_to")]
        pair=(a,b)
        inputs=accepted[pair]
        structural=qualify(a,b,alignment,inputs,by_day,bound,tests)
        trials=[]
        candidates=structural["axial_pairs"]
        # The actual observation filter only removes pairs from this set.
        if len(inputs)>=minimum:
            for size in range(tests,len(candidates)+1):
                for subset in combinations(candidates,size):
                    means={k:sum(r[k] for r in subset)/size for k in
                           ("no_mapping_abs_mm","forward_abs_mm","reverse_abs_mm")}
                    passed=max(means["forward_abs_mm"],means["reverse_abs_mm"])<means["no_mapping_abs_mm"]
                    trials.append(dict(n=size,edges=[[r["source"],r["target"]] for r in subset],**means,passed=passed))
        possible=structural["fit"]["converged"] and any(item["passed"] for item in trials)
        if possible:
            actual_possible.append(pair)
        all_windows.append(dict(window=list(pair),upper_bound=structural,eligible_subset_checks=trials,
                                possible_under_any_observation_subset=possible,
                                margins=[float(r["margin"]) for r in inputs]))
    frozen=select_windows(dict(windows=[item["upper_bound"] for item in all_windows]),minimum)
    save(out(36)/f"window_qualification_{plant}.json",dict(plant=plant,
         status="requires_exact_observation_gate" if actual_possible else "blocked_no_active_high_support_window",
         upper_bound_assumed_all_endpoints_allowed=True,proven_zero_activation=not actual_possible,
         potential_windows=actual_possible,minimum_matches_above_margin=minimum,minimum_disjoint_pairs=tests,
         frozen_select_windows_on_upper_bound=list(frozen.values()),windows=all_windows))
    print(plant,"possible activation",actual_possible,
          "structurally supported pairs",[item["upper_bound"]["n_axis"] for item in all_windows],flush=True)
    if not actual_possible:
        save(out(36)/f"g4b_gate_{plant}.json",dict(plant=plant,status="blocked_no_active_high_support_window",
             executed=False,qualification_sha256=sha(out(36)/f"window_qualification_{plant}.json")))
    return bool(actual_possible)


def worker():
    bfs()
    supported=[plant for plant,fold in (("CH","fold_1"),("BBH","fold_2")) if structural_window(plant,fold)]
    if supported:
        print("Exact observation extraction needed for",supported,flush=True)
        return
    table(out(36)/"E3_prediction_status.csv",[
        dict(plant="BFS",status="reused_sealed_stage4",development_exposed=True,seeds="792,793,794"),
        *(dict(plant=p,status="blocked_no_active_high_support_window",development_exposed=False,seeds="792,793,794")
          for p in ("CH","BBH"))])


if __name__=="__main__":
    if sys.argv[1:]==["worker"]:
        worker()
    else:
        assert read(CORE)["status"]=="preregistered"
        run("E3_window_qualification",SAM,Path(__file__).name,"worker",write=(out(36),))
