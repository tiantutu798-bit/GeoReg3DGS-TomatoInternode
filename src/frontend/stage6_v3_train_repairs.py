"""Run the three targeted stage-13 repairs from verified v2 metric inputs."""
from pathlib import Path
from stat import S_IMODE

from stage6_v3_execution import BATCH, LOG, PARENT_LOG, ROOT, SAM, TJR, digest, job, read, save, stamp


PARENT_CACHE = ROOT / "configs/stage6_shared_cache_manifest_v2.json"
PARENT_RECORDS = PARENT_LOG / "shared_cache_scan_records_final"
AFFECTED = ("BBH_2025-06-10", "BBH_2025-06-12", "CH_2025-06-10")


def scan_dir(scan, step):
    plant = scan.split("_")[0]
    return ROOT / "results" / f"{step:02}" / f"{BATCH}_stage6_cache_{plant}" / scan


def files_under(path):
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}


def checked_sources(scan, stages):
    previous = read(PARENT_CACHE)
    path = PARENT_RECORDS / f"{scan}.json"
    if S_IMODE(path.stat().st_mode) != 0o444 or digest(path) != previous["new_scan_manifest_sha256"][scan]:
        raise RuntimeError(f"Unverified v2 scan record: {scan}")
    record = read(path)
    prefixes = tuple(f"results/{step:02}/" for step in stages)
    files = {p: h for p, h in record["files"].items() if p.startswith(prefixes)}
    if not files or any(digest(p) != h for p, h in files.items()):
        raise RuntimeError(f"Changed v2 scan inputs: {scan}")
    return record, files


def stage13(scan, metric, masks, pose, calibration, folder, *, variant="b2", name_prefix=""):
    folder.mkdir(parents=True)
    train, final = folder / "fit1600", folder / "fit2600"
    label = name_prefix + scan
    common = ("--variant", variant, "--crop-to-foreground", "--monitor-every", "200")
    renderer = "stage6_v3_gaussians.py" if variant == "b2" else "13_bfs_gaussians.py"
    job(label+"_13_train_1600", TJR, renderer, (metric,train,"--steps","1600",*common), writes=[folder])
    job(label+"_13_train_2600", TJR, renderer, (metric,final,"--steps","2600",*common,
        "--resume-from",train/"checkpoint.pt"), writes=[folder])
    holdout = folder / "holdout_inputs"
    scores = final / "holdout_metrics.csv"
    job(label+"_13_holdout_prepare", SAM, "13_bfs_holdout.py",
        ("prepare",metric,masks,pose,calibration,holdout), writes=[folder])
    job(label+"_13_holdout_evaluate", TJR, "13_bfs_holdout.py",
        ("evaluate",final/"checkpoint.pt",holdout,scores), writes=[folder])
    fused = folder / "b2"
    job(label+"_13_fuse", SAM, "13_bfs_surface_v7.py", (metric,final,"--output-dir",fused,
        "--voxel-mm",".45","--min-alpha",".50"), writes=[folder])
    return dict(status="surfaces_produced", masks=str(masks), poses=str(pose), calibration=str(calibration),
                B1=str(metric/"plant_surface_mm.ply"), B2=str(fused/"gaussian_surface_mm.ply"),
                B1_summary=str(metric/"summary.json"), B2_summary=str(fused/"surface_summary.json"),
                holdout_metrics=str(scores), T0=str(final/"checkpoint.pt"), metric=str(metric),
                gaussian_renders=str(final/"modeling_renders"))


def run():
    destination = LOG / "stage13_repair_records"
    destination.mkdir(exist_ok=True)
    for scan in AFFECTED:
        record, files = checked_sources(scan, (8,9,10,12))
        r = record["result"]
        log = PARENT_LOG / (r["detail"].split()[0]+".log")
        if r["status"] != "failed_prediction_step" or "Non-finite pilot loss" not in log.read_text():
            raise RuntimeError(f"No matching frozen stage-13 failure: {scan}")
        output = destination / f"{scan}.json"
        if output.exists():
            if any(digest(p)!=h for p,h in read(output)["files"].items()):
                raise RuntimeError(f"Changed stage-13 checkpoint: {scan}")
            continue
        initial = Path(r["initial_masks"])
        metric = (ROOT / next(p for p in files if p.endswith("/metric/initialization.npz"))).parent
        folder = scan_dir(scan, 13)
        result = stage13(scan, metric, initial.parent.parent/"v7", Path(r["poses"]), Path(r["calibration"]), folder)
        result.update(initial_masks=str(initial), mvs=str(metric.parent/"mvs"))
        save(output, dict(result=result, files=files_under(folder), v2_source_sha256=digest(PARENT_RECORDS/output.name),
                          v2_input_sha256=files, recorded_at=stamp()), seal=True)
        print(scan, "stage 13 sealed", flush=True)


if __name__ == "__main__":
    run()
