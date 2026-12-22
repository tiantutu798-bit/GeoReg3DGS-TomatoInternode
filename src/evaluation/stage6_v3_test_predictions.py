"""Generate fold-local association predictions and publish one all-method seal."""
import argparse
import os
from pathlib import Path
from stat import S_IMODE

from stage6_v3_e1 import RESULT as E1
from stage6_v3_execution import BATCH,FOLDS,LOG,PLANTS,PROTOCOL,ROOT,SAM,digest,read,save,stamp
from stage6_v3_fold_tuning import CACHE,checked_cache,plant_rows
from stage6_v3_ita import METHODS,predict
from stage6_v3_pcc_e7 import OUT as E7,REGRESSION


E2=ROOT/"results/35"/BATCH
TEST_SEAL=ROOT/"configs/stage6_test_predictions_sealed_v3.json"


def fold_lock(fold):
    path=ROOT/"configs"/f"stage6_{fold.replace('_','')}_frozen_v3.json"
    entry=read(path)
    if (S_IMODE(path.stat().st_mode)!=0o444 or entry["status"]!="signed" or entry["fold"]!=fold
            or entry["test"]!=FOLDS[fold][2] or entry["protocol_sha256"]!=digest(PROTOCOL)
            or entry["cache_sha256"]!=digest(CACHE) or not entry["selection"]["selection_qualified"]):
        raise RuntimeError(f"Unverified fold lock: {fold}")
    return path,entry


def associations():
    cache=checked_cache()
    locks={fold:fold_lock(fold)[1] for fold in FOLDS}
    E2.mkdir(parents=True)
    for fold,lock in locks.items():
        plant=lock["test"]
        profile=lock["selection"]["selected"]
        scope=plant_rows(cache,plant)
        out=E2/fold
        out.mkdir()
        arms={backend:predict(plant,scope,out/backend,backend,profile,f"test_{fold}_{plant}_{backend}",SAM)
              for backend in ("B1","B2")}
        save(out/"associations.json",arms,seal=True)
        print(fold,plant,profile,flush=True)


def inventory(paths):
    return {str(path.relative_to(ROOT)):digest(path) for path in sorted(set(paths))}


def seal():
    cache=checked_cache()
    e1=read(E1/"predictions.json")
    if e1["status"]!="completed" or set(e1["representatives"])!=set(PLANTS) or not read(REGRESSION)["passed"]:
        raise RuntimeError("E1 and the E7 BFS regression must be complete before sealing")
    for plant, dates in e1["representatives"].items():
        if len(dates)!=3 or any(set(r["variant"] for r in e1["rows"] if r["scan"]==date)!={"B2","2dgs","raw3dgs"}
                                 for date in dates):
            raise RuntimeError(f"Incomplete E1 comparator grid: {plant}")
    folios={}
    for fold in FOLDS:
        path,lock=fold_lock(fold)
        plant=lock["test"]
        e2_path=E2/fold/"associations.json"
        e2=read(e2_path)
        e7_path=E7/fold/"prediction_summary.json"
        e7=read(e7_path)
        if set(e2)!={"B1","B2"} or any(v["plant"]!=plant or set(v["methods"])!=set(METHODS) for v in e2.values()):
            raise RuntimeError(f"Missing E2 arm: {fold}")
        if e7["plant"]!=plant or e7["association_sha256"]!=digest(e2_path) or e7["rows"]!=6*e7["samples"]:
            raise RuntimeError(f"E7 evidence does not bind to the same sealed identities: {fold}")
        geometric=set()
        for row in plant_rows(cache,plant).values():
            geometric.update(ROOT/row[k] for k in ("B1","B2","calibration","poses") if row.get(k))
        test_dirs=(E2/fold,E7/fold)
        files=geometric | {path}
        files.update(p for base in test_dirs for p in base.rglob("*") if p.is_file())
        folios[fold]=dict(plant=plant,fold_config_sha256=digest(path),files=inventory(files),
                         association_manifest=str(e2_path),pcc_metadata=str(e7_path))
    common=inventory([p for p in E1.rglob("*") if p.is_file()]+[REGRESSION,CACHE,PROTOCOL])
    temp=LOG/"test_predictions_full_seal.json"
    save(temp,dict(status="sealed",sealed_at=stamp(),protocol_sha256=digest(PROTOCOL),cache_sha256=digest(CACHE),
                   folds=folios,e1_files=common,methods=list(METHODS),labels_opened_for_test=False),seal=True)
    # Form the complete read-only file in the run directory, then expose it
    # with one link operation. A preexisting contract is never superseded.
    os.link(temp,TEST_SEAL)
    print("All three test folds and E1/E2/E7 predictions sealed.",flush=True)


def verify():
    checked_cache()
    if S_IMODE(TEST_SEAL.stat().st_mode)!=0o444:
        raise RuntimeError("The atomic test seal is not read-only")
    test=read(TEST_SEAL)
    if (test["status"]!="sealed" or test["protocol_sha256"]!=digest(PROTOCOL) or set(test["folds"])!=set(FOLDS)
            or test["cache_sha256"]!=digest(CACHE) or set(test["methods"])!=set(METHODS) or not test["e1_files"]):
        raise RuntimeError("Incomplete atomic test seal")
    for fold,record in test["folds"].items():
        lock,_=fold_lock(fold)
        if record["plant"]!=FOLDS[fold][2] or record["fold_config_sha256"]!=digest(lock) or not record["files"]:
            raise RuntimeError(f"Test fold scope changed: {fold}")
    all_files={**test["e1_files"],**{p:h for f in test["folds"].values() for p,h in f["files"].items()}}
    if any(digest(path)!=sha for path,sha in all_files.items()):
        raise RuntimeError("A prediction file changed after test sealing")
    return test


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("associations","seal"))
    {"associations":associations,"seal":seal}[p.parse_args().action]()
