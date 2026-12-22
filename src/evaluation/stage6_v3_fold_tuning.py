"""Select each frozen profile from development and validation aggregates only."""
import argparse
from importlib import import_module
from pathlib import Path
from stat import S_IMODE

from stage6_fold_selection import choose_fold,tolerance
from stage6_v2_isolated_scorer import ADJUDICATED,ORIGINAL,permission_probe,plant_scorer,qualified_aggregate
from stage6_v3_execution import BUNDLES,FOLDS,LOG,PROTOCOL,ROOT,SAM,deny_paths,digest,policy,read,save,stamp,timed
from stage6_v3_ita import predict
from stage6_v3_junction_candidates import PROFILES


CACHE=ROOT/"configs/stage6_shared_cache_manifest_v3.json"
WORK=LOG/"fold_selection"


def checked_cache():
    cache=read(CACHE)
    contract=read(PROTOCOL)
    if (cache["status"]!="sealed" or contract["status"]!="signed" or cache["rgb_scans"]!=42
            or any(S_IMODE(x.stat().st_mode)!=0o444 for x in (CACHE,PROTOCOL))
            or cache["protocol_sha256"]!=digest(PROTOCOL)
            or any(digest(p)!=h for p,h in contract["code_and_input_sha256"].items())):
        raise RuntimeError("A prerequisite cache or protocol seal failed validation")
    scans=cache["new_scan_manifest_sha256"]
    if len(scans)!=44 or any(digest(LOG/"scan_records"/f"{k}.json")!=h for k,h in scans.items()):
        raise RuntimeError("A sealed scan record changed")
    return cache


def plant_rows(cache, plant):
    return {scan.removeprefix(plant+"_"):row for scan,row in cache["scans"].items() if scan.startswith(plant+"_")}


def scope_policy(fold, *, predicting):
    dev,val,_=FOLDS[fold]
    other=[WORK/name for name in FOLDS if name!=fold]
    return policy([WORK/fold],scoring_bundles=() if predicting else (dev,val),predicting=predicting)+"\n"+deny_paths("deny file-read*",other)


def reference_day(scorer, plant, date, scan, nodes, edges):
    record=scorer.INVENTORY.get((plant,date))
    if record and (record.get("graph") or record.get("annotations")):
        try:
            return scorer.official_day(plant,date,scan,nodes,edges)
        except ValueError as error:
            if not str(error).startswith("No qualified reference coordinate source"):
                raise
    return dict(reference_nodes={},stem_edges=set(),maps={tau:{} for tau in scorer.TAUS},
                info=dict(usable=False,status="no_qualified_reference_coordinate_source"))


def profile_assignment(scorer, official, scan):
    info=official["info"]
    if not info["usable"]:
        return dict(official,maps={tau:{} for tau in scorer.TAUS})
    fallback=(info["status"]=="multiview_fallback_pass" or
              (info.get("source")=="txt_semantic_fallback" and (info.get("multiview") or {}).get("status")=="multiview_fallback_pass"))
    ref=official["reference_nodes"]
    support=scorer.v2.multiview_pair_support(ref,scan["nodes"],scan) if fallback else None
    return dict(official,maps={tau:scorer.v2.daily_assignment(ref,scan["nodes"],tau,support) for tau in scorer.TAUS})


def aggregate_worker(fold):
    checked_cache()
    dev,val,test=FOLDS[fold]
    directory=WORK/fold
    other=[WORK/f/"probe_source.txt" for f in FOLDS if f!=fold]
    probes=permission_probe([BUNDLES/p/ADJUDICATED for p in (dev,val)],
                            [ORIGINAL,BUNDLES/test/ADJUDICATED,*other])
    save(directory/"isolation_probe.json",probes,seal=True)
    spec=read(directory/"scoring_input.json")
    if set(spec["predictions"])!={dev,val} or spec["fold"]!=fold:
        raise ValueError("The selection plan contains out-of-fold inputs")
    tn,td=(spec["tau"][key][0] for key in ("tau_node_mm","tau_delta_mm"))
    solver=import_module("18_ita_joint_milp_v7_3")
    aggregates,audit={},{}
    for plant in (dev,val):
        scorer=plant_scorer(plant)
        scorer.TAUS=scorer.v2.TAUS=tuple(sorted({2.5,tn}))
        nodes,edges=scorer.load_plant(plant)
        result,cache={},{}
        shakes={}
        for profile,item in sorted(spec["predictions"][plant].items()):
            if any(digest(p)!=h for p,h in item["sha256"].items()):
                raise RuntimeError("Changed prediction before fold selection")
            frozen=read(item["candidates"])
            if frozen["plant"]!=plant or frozen["backend"]!="B2":
                raise RuntimeError("The prediction does not belong to the selection plant/backend")
            official={}
            for date,scan in frozen["scans"].items():
                if scan["surface"] not in shakes:
                    shakes[scan["surface"]]=digest(scan["surface"])
                key=(plant,date,shakes[scan["surface"]])
                if key not in cache:
                    cache[key]=reference_day(scorer,plant,date,scan,nodes[date],edges[date])
                official[date]=profile_assignment(scorer,cache[key],scan)
            pairs=tuple(scorer.v2.seq.by_window(scorer.csv_read(ROOT/item[k])) for k in ("node","edge"))
            tracks={(r["date"],r["node"]):r["persistent_node_id"] for r in scorer.csv_read(ROOT/item["tracks"])}
            with solver.v7_packing():
                growth,metrics=scorer.score_method(frozen,official,plant,"B2","ITA-Full",pairs,tracks)
            result[profile]=qualified_aggregate(scorer,metrics,growth,plant,tn,td)
        audit[plant]=[dict(date=date,surface_sha256=sha,rotation=r["info"].get("rotation"),
                       translation_mm=r["info"].get("translation_mm"),status=r["info"]["status"])
                      for (_,date,sha),r in sorted(cache.items())]
        aggregates[plant]=result
    save(directory/"official_registration_cache.json",audit,seal=True)
    save(directory/"val_dev_aggregate.json",aggregates,seal=True)


def run():
    cache=checked_cache()
    WORK.mkdir(exist_ok=True)
    for fold in FOLDS:
        directory=WORK/fold
        directory.mkdir(exist_ok=True)
        sentinel=directory/"probe_source.txt"
        if not sentinel.exists():
            sentinel.write_text("Fold sandbox isolation target.\n")
    for fold,(dev,val,test) in FOLDS.items():
        directory=WORK/fold
        allowed={plant:plant_rows(cache,plant) for plant in (dev,val)}
        tau=tolerance(fold,{plant:[r["calibration"] for r in rows.values() if r.get("calibration")]
                            for plant,rows in allowed.items()})
        predictions={plant:{profile:predict(plant,rows,directory/"prediction"/plant/profile,"B2",profile,
            f"{fold}_{plant}_{profile}_ITA",SAM,tuning=True,allowed_policy=scope_policy(fold,predicting=True))
                           for profile in PROFILES} for plant,rows in allowed.items()}
        plan=directory/"scoring_input.json"
        save(plan,dict(fold=fold,tau=tau,predictions=predictions),seal=True)
        rc=timed(fold+"_isolated_dev_val",[SAM,"-B",__file__,"aggregate",fold],sandbox=scope_policy(fold,predicting=False),
                 input_scope="Only the development and validation bundles for this fold")
        if rc:
            raise RuntimeError(f"{fold} isolated aggregation failed")
        logs=directory/"val_dev_aggregate.json"
        matrix=read(logs)
        choice=choose_fold(fold,matrix[val],matrix[dev],{k:v["changes"] for k,v in PROFILES.items()})
        if not choice["selection_qualified"]:
            raise RuntimeError(f"{fold} fixed denominator qualification failed")
        target=ROOT/"configs"/f"stage6_{fold.replace('_','')}_frozen_v3.json"
        save(target,dict(status="signed",at=stamp(),protocol_sha256=digest(PROTOCOL),cache_sha256=digest(CACHE),
                         fold=fold,development=dev,validation=val,test=test,
                         test_exposure="development exposed" if test=="BFS" else "blind",
                         tau=tau,selection=choice,score_input_sha256=digest(plan),score_aggregate_sha256=digest(logs),
                         probe_sha256=digest(directory/"isolation_probe.json")),seal=True)
        print(fold,choice,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("run","aggregate"))
    cli.add_argument("fold",nargs="?",choices=FOLDS)
    args=cli.parse_args()
    run() if args.action=="run" else aggregate_worker(args.fold)
