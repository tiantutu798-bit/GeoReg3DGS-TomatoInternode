"""Run plant-local v3.4 scoring in a worker with kernel-enforced label isolation."""
import argparse
from contextlib import nullcontext
import csv
from importlib import import_module
from pathlib import Path
from stat import S_IMODE
import subprocess
import sys
from types import SimpleNamespace

from stage6_v2_execution import BUNDLES, FOLDS, LOG, PLANTS, PRIOR, PROTOCOL, ROOT, SAM, digest, policy, read, save, timed

ADJUDICATED = "78条身份裁决与公制资格_v3_4.csv"
ORIGINAL = ROOT / "reference/06/20261203_v3_4_final" / ADJUDICATED
SHARED_CACHE = ROOT / "configs/stage6_shared_cache_manifest_v2.json"
BFS_V6 = "20261202_ita_bfs_full11_v6"
BFS_V73 = "20261204_ita_bfs_full11_v7_3"
TEST_SEAL = ROOT / "configs/stage6_test_predictions_sealed_v2.json"


def permission_probe(allow, block):
    probes = {}
    for p in [*allow, *block]:
        check = subprocess.run(["/usr/bin/head", "-c", "1", str(p)], capture_output=True)
        enabled = check.returncode == 0
        error = check.stderr.decode("utf-8", errors="replace")
        if enabled != (p in allow) or (not enabled and "Operation not permitted" not in error):
            raise RuntimeError(f"Sandbox isolation probe failed: {p}")
        probes[str(p.relative_to(ROOT))] = "one-byte read OK" if enabled else "EPERM"
    return probes


def scope(args):
    if args.phase == "regression":
        return ("BFS",)
    if not PROTOCOL.is_file() or S_IMODE(PROTOCOL.stat().st_mode) != 0o444 or read(PROTOCOL).get("status") != "signed":
        raise RuntimeError("Formal scoring protocol is unsigned")
    if (not SHARED_CACHE.is_file() or S_IMODE(SHARED_CACHE.stat().st_mode) != 0o444
            or read(SHARED_CACHE).get("protocol_sha256") != digest(PROTOCOL)):
        raise RuntimeError("Shared geometry must be sealed before scoring")
    roles = FOLDS[args.fold]
    if args.phase == "select":
        return roles[:2]
    if not TEST_SEAL.is_file() or S_IMODE(TEST_SEAL.stat().st_mode) != 0o444:
        raise RuntimeError("All three test predictions must be sealed before unblind")
    test = read(TEST_SEAL)
    if (test.get("protocol_sha256") != digest(PROTOCOL) or set(test.get("folds", {})) != set(FOLDS)):
        raise RuntimeError("Test prediction seal is incomplete or belongs to another protocol")
    for fold, record in test["folds"].items():
        if (record["plant"] != FOLDS[fold][2] or not record["files"]
                or any(digest(path) != sha for path, sha in record["files"].items())):
            raise RuntimeError("A sealed test artifact failed identity or checksum verification")
    return roles[2:]


def plant_scorer(plant):
    """Bind unchanged v3.4 scoring routines to one sealed data package."""
    ci = import_module("ita_common")
    bundle = BUNDLES / plant
    seal = read(PRIOR / "sealed_reference_bundles.json")
    manifest = bundle / "manifest.json"
    if S_IMODE(manifest.stat().st_mode) != 0o444 or digest(manifest) != seal["manifests"][plant]:
        raise RuntimeError("Scoring bundle manifest was modified")
    data = read(manifest)
    if data["plant"] != plant:
        raise RuntimeError("Bundle identity mismatch")
    for name, sha in data["files"].items():
        path = bundle / name
        if not path.resolve().is_relative_to(bundle) or S_IMODE(path.stat().st_mode) != 0o444 or digest(path) != sha:
            raise RuntimeError("A plant-local scoring input was modified")
    inventory = ci.csv_read(bundle / "scans.csv")
    original_csv = ci.csv_read

    def import_csv(path):
        if Path(path) == ROOT / "results/02/20261201_182014_ae571vez/scans.csv":
            return inventory
        return original_csv(path)

    ci.csv_read = import_csv
    try:
        score = import_module("20c_ita_scoring_v3_4")
    finally:
        ci.csv_read = original_csv
    score.csv_read = original_csv
    score.INVENTORY = {(r["plant"], r["date"]): r for r in inventory}
    score.refs = SimpleNamespace(LEDGER=bundle, REF=bundle,
                                 led=SimpleNamespace(ROOTED=bundle / "rooted", V2CONF=bundle))
    return score


def regression():
    score = plant_scorer("BFS")
    integration = import_module("run_ita_bfs_v7_3")
    solver = import_module("18_ita_joint_milp_v7_3")
    catalog = BUNDLES / "BFS"
    base = LOG / "bfs_score_regression"
    base.mkdir(exist_ok=True)
    counts = {}
    verify_geometry = score.v2.frozen_hashes
    for batch, gold in ((BFS_V6, "v6_accepted"), (BFS_V73, "v73_accepted")):
        packing = nullcontext
        score.v2.frozen_hashes = verify_geometry
        if batch == BFS_V73:
            integration.verify(batch)
            score.v2.frozen_hashes = integration.source_hashes
            packing = solver.v7_packing
        for branch in ("B1", "B2"):
            out = base / gold / branch
            with packing():
                score.frozen_score(out, branch, batch=batch, plant="BFS")
            for name in ("metrics.csv", "growth_rows.csv", "pair_scope.csv"):
                expected = catalog / gold / branch / name
                actual = out / name
                with actual.open(encoding="utf-8-sig", newline="") as f:
                    got = list(csv.reader(f))
                with expected.open(encoding="utf-8-sig", newline="") as f:
                    wanted = list(csv.reader(f))
                if got != wanted:
                    raise ValueError(f"BFS scoring regression mismatch: {gold}/{branch}/{name}")
                counts[f"{gold}/{branch}/{name}"] = len(got) - 1
    save(LOG / "bfs_score_regression.json", dict(status="exact_match", rows_compared=counts), seal=True)


def confusion(row, prefix):
    true = int(row[prefix + "_tp"])
    return dict(tp=true, fp=int(row[prefix + "_precision_n"]) - true,
                fn=int(row[prefix + "_recall_n"]) - true)


def qualified_aggregate(score, result, growth, plant, tau_node, tau_delta):
    identity = next(r for r in result if r["scoring_tier"] == "v3_4_identity" and r["tau_node_mm"] == tau_node)
    metric = next(r for r in result if r["scoring_tier"] == "v3_4_metrology" and r["tau_node_mm"] == tau_node)
    succeeded = sum(r["tau_node_mm"] == tau_node and r["metrology_chord_eligible"] == "1"
                    and r["correct_measurable"] and abs(r["delta_error_mm"]) <= tau_delta for r in growth)
    return dict(plant=plant, n_metric=metric["N"], s_metric=succeeded, n_identity=identity["N"],
                edge=confusion(identity, "edge"), node=confusion(identity, "node"))


def formal(args, plants):
    predictions = read(args.inputs)
    if set(predictions) != set(plants):
        raise ValueError("Exactly the permitted plants must be supplied")
    aggregate = {}
    for plant in plants:
        score = plant_scorer(plant)
        solver = import_module("18_ita_joint_milp_v7_3")
        entry = predictions[plant]
        if args.phase == "final_unblind":
            files = read(TEST_SEAL)["folds"][args.fold]["files"]
            requested = {entry["candidates"], *(path for row in entry["methods"].values() for path in row.values())}
            if not requested.issubset(files):
                raise ValueError("A requested test prediction is not in the seal")
        frozen = read(entry["candidates"])
        if frozen["plant"] != plant:
            raise ValueError("Candidate file plant does not match scoring role")
        score.TAUS = score.v2.TAUS = tuple(sorted(set(entry["tau_node_mm"] + [2.5, 3.5])))
        nodes, edges = score.load_plant(plant)
        official = {date: score.official_day(plant, date, scan, nodes[date], edges[date])
                    for date, scan in frozen["scans"].items()}
        aggregate[plant] = {}
        for method, paths in entry["methods"].items():
            pairs = tuple(score.v2.seq.by_window(score.csv_read(ROOT / paths[kind])) for kind in ("nodes", "edges"))
            if "tracks" in paths:
                history = score.csv_read(ROOT / paths["tracks"])
            else:
                history = score.v2.seq.sequence(frozen, "ITA-Pairwise", pairs)["node_tracks"]
            tracks = {(r["date"], r["node"]): r["persistent_node_id"] for r in history}
            with solver.v7_packing():
                growth, metrics = score.score_method(frozen, official, plant, frozen["backend"], method, pairs, tracks)
            if args.phase == "select":
                aggregate[plant][method] = qualified_aggregate(score, metrics, growth, plant,
                    entry["tau_node_mm"][0], entry["tau_delta_mm"][0])
            else:
                folder = args.output / plant / method
                folder.mkdir(parents=True)
                score.csv_write(folder / "metrics.csv", metrics)
                score.csv_write(folder / "growth_rows.csv", growth)
    if args.phase == "select":
        save(args.output, aggregate)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", choices=("regression", "select", "final_unblind"), required=True)
    cli.add_argument("--fold", choices=tuple(FOLDS))
    cli.add_argument("--inputs", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.phase != "regression" and not (args.fold and args.inputs and args.output):
        cli.error("Formal phase requires fold, inputs and output")
    plants = scope(args)
    if not args.worker:
        destinations = [LOG / "bfs_score_regression", LOG / "bfs_score_regression.json"] if args.phase == "regression" else [args.output.resolve()]
        destinations.append(LOG / f"isolation_{args.phase}_{args.fold or 'BFS'}.json")
        sandbox = policy(destinations, scoring_bundles=plants)
        raise SystemExit(timed(f"scorer_{args.phase}_{args.fold or 'BFS'}", [SAM, "-B", __file__, *sys.argv[1:], "--worker"],
                              sandbox=sandbox, input_scope=f"per-plant bundles: {','.join(plants)}"))
    probes = permission_probe([BUNDLES / p / ADJUDICATED for p in plants],
                              [ORIGINAL, *(BUNDLES / p / ADJUDICATED for p in PLANTS if p not in plants)])
    save(LOG / f"isolation_{args.phase}_{args.fold or 'BFS'}.json", probes, seal=True)
    if args.phase == "regression":
        regression()
    else:
        formal(args, plants)


if __name__ == "__main__":
    main()
