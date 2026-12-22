"""Fixed-seed selection among five official TreeQSM 2.4.1 local stem fits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial import cKDTree

from stage5_pcc_v4_prediction import csv_save, dump, load
from stage5_pcc_bfs_preflight import digest

INSTALL = Path(os.environ.get("TREEQSM_INSTALL_DIR", str(Path.cwd() / "tools/treeqsm-octave")))
STATS = INSTALL / "addons-20261206-v2/statistics-release-1.7.7/inst"
REPO = INSTALL / "TreeQSM-2.4.1"
RUNTIME = INSTALL / "runtime"
METHOD = "TreeQSM_2.4.1_local_stem_adapter"
METRICS = ("S_mm", "D_mm", "Q_mm")


def verify(settings):
    git = ["git", "-C", str(REPO)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision != settings["commit"]:
        raise ValueError("Official TreeQSM revision mismatch")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "src"], check=True)
    if subprocess.check_output([*git, "ls-files", "--others", "--exclude-standard", "src"]):
        raise ValueError("Untracked code in upstream TreeQSM src")


def seeds(key, settings):
    return [1 + int.from_bytes(sha256(f"{settings['seed']}:{key}:{i}".encode()).digest()[:4], "big")
            % 2_147_483_646 for i in range(settings["model_count"])]


def read_chain(data, chord, max_gap, rotation, tips):
    ids = np.flatnonzero(data[:, 9] == 1)
    tree = data[ids]
    if not len(tree) or not np.isfinite(tree).all() or np.any(tree[:, 6] <= 0.):
        return dict(status="treeqsm_invalid_cylinder_chain")
    end = tree[:, :3] + tree[:, 3:6] * tree[:, 6:7]
    low, high = tree[:, 2]*1000., end[:, 2]*1000.
    coverage = dict(stem_cylinders=len(ids), cylinders=len(data), single_cylinder=len(ids) == 1)
    if (not np.array_equal(tree[1:, 8].astype(int), ids[:-1] + 1) or np.any(high < low - 1e-5)
            or max([low[0], *(low[1:] - high[:-1]), chord-high[-1]]) > max_gap):
        return dict(status="treeqsm_invalid_cylinder_chain", **coverage)
    # Cylinder midpoint offset preserves the one-cylinder axis geometry. Per-cylinder
    # end/start junctions keep the multi-cylinder chain's branching decisions.
    midpoint = (tree[:, :3] + end) * 500.
    joints = (end[:-1] + tree[1:, :3]) * 500.
    interior = np.empty((len(midpoint)+len(joints), 3))
    interior[::2], interior[1::2] = midpoint, joints
    interior = interior[(0. < interior[:, 2]) & (interior[:, 2] < chord)]
    if not len(interior) or np.any(np.diff(interior[:,2]) < -1e-8):
        return dict(status="treeqsm_invalid_cylinder_chain", **coverage)
    polyline = np.vstack(([0., 0., 0.], interior, [0., 0., chord]))
    arc = float(np.linalg.norm(np.diff(polyline, axis=0), axis=1).sum())
    area = tree[:, 6] * tree[:, 7]
    return dict(status="full", S_mm=arc, D_mm=chord, Q_mm=arc-chord,
                centerline_mm=(polyline @ rotation.T + tips[0]).tolist(), **coverage,
                untrimmed_stem_axis_sum_mm=float(tree[:,6].sum()*1000.),
                official_surface_coverage=float(np.average(tree[:, 10], weights=area)))


def run_day(folder, key, points, tips, r0, u, axis_length, settings):
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    direction = tips[1]-tips[0]
    chord = float(np.linalg.norm(direction))
    gap = float(np.diff(np.r_[0., np.sort(u), 1.]).max()) * axis_length
    base = dict(input_points=len(points), D_mm=chord, max_input_gap_mm=gap, r0_mm=r0)
    proposed = seeds(key, settings)
    if len(points) < settings["min_input_points"] or chord <= 0. or r0 <= 0.:
        result = dict(status="insufficient_points", **base, planned_seeds=proposed, models=[])
        dump(folder / "selection.json", result)
        return result
    z = direction / chord
    x = np.cross(z, np.eye(3)[np.argmin(np.abs(z))])
    x /= np.linalg.norm(x)
    rotation = np.stack((x, np.cross(z, x), z), axis=1)
    aligned = (points - tips[0]) @ rotation
    nn = float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))
    maximum = max(min(chord/7, .75*r0), min(chord/5, max(.25, nn)))
    patches = [settings["patch1_to_max"]*maximum, settings["patch2_min_to_max"]*maximum, maximum]
    patch_1, patch_min, patch_max = np.array(patches) / 1000.
    min_radius = settings["min_cylinder_radius_mm"] / 1000.
    ball = settings["ball_to_patch"]
    np.savetxt(folder/"points_m.txt", aligned / 1000., fmt="%.12g")
    (folder/"alphaShape.m").write_text(
        "function shape = alphaShape(varargin)\n  shape = struct('area', NaN, 'volume', NaN);\nend\n")
    (folder/"driver.m").write_text(f"""addpath(getenv('PCC_OCTAVE_STATISTICS'), '-end');
addpath(genpath(getenv('PCC_TREEQSM_SOURCE')));
P = dlmread('points_m.txt');
seeds = [{ ' '.join(map(str, proposed)) }];
for j = 1:length(seeds)
  try
    rng(seeds(j), 'twister');
    create_input;
    inputs.PatchDiam1 = {patch_1:.12g};
    inputs.PatchDiam2Min = {patch_min:.12g};
    inputs.PatchDiam2Max = {patch_max:.12g};
    inputs.BallRad1 = {ball:.12g} * inputs.PatchDiam1;
    inputs.BallRad2 = {ball:.12g} * inputs.PatchDiam2Max;
    inputs.MinCylRad = {min_radius:.12g};
    inputs.plot = 0;
    inputs.savemat = 0;
    inputs.savetxt = 0;
    inputs.Dist = 1;
    inputs.disp = 0;
    QSM = treeqsm(P, inputs);
    c = QSM(1).cylinder;
    score = QSM(1).pmdistance.TrunkMean;
    dlmwrite(sprintf('model_%d_cylinders_m.csv',j), [c.start, c.axis, c.length(:), c.radius(:), ...
      double(c.parent(:)), double(c.branch(:)), c.SurfCov(:)], 'precision', '%.17g');
    dlmwrite(sprintf('model_%d_official_distance_m.csv',j), score, 'precision', '%.17g');
  catch err
    fprintf(2, 'MODEL %d SEED %d %s %s\\n', j, seeds(j), err.identifier, err.message);
  end_try_catch
endfor
""", encoding="utf-8")
    env = dict(os.environ, OCTAVE_HOME=str(RUNTIME), OCTAVE_EXEC_HOME=str(RUNTIME),
               XDG_CONFIG_HOME=str(INSTALL/"config"), XDG_CACHE_HOME=str(INSTALL/"cache"),
               PCC_TREEQSM_SOURCE=str(REPO/"src"), PCC_OCTAVE_STATISTICS=str(STATS))
    with (folder/"octave.log").open("xb") as stream:
        try:
            proc = subprocess.run([str(RUNTIME/"bin/octave-cli"), "-f", "-q", "driver.m"], env=env,
                                  cwd=folder, stdout=stream, stderr=subprocess.STDOUT, timeout=150)
            exit_code = proc.returncode
        except subprocess.TimeoutExpired:
            exit_code = 124
    models = []
    for i, seed in enumerate(proposed, 1):
        name = folder / f"model_{i}_cylinders_m.csv"
        metrics = folder / f"model_{i}_official_distance_m.csv"
        model = dict(index=i, seed=seed, status="treeqsm_runtime_failure")
        if name.is_file() and metrics.is_file():
            data = np.atleast_2d(np.loadtxt(name, delimiter=","))
            dist = float(np.loadtxt(metrics)) * 1000.
            model.update(read_chain(data, chord, settings["max_axial_gap_mm"], rotation, tips))
            if np.isfinite(dist):
                model["official_trunk_distance_mm"] = dist
            elif model["status"] == "full":
                model["status"] = "treeqsm_runtime_failure"
        models.append(model)
    valid = [m for m in models if m["status"] == "full"]
    selected = min(valid, key=lambda m: (-m["official_surface_coverage"], m["official_trunk_distance_mm"], m["index"])) if valid else {}
    status = ("insufficient_continuous_support" if gap > settings["max_axial_gap_mm"] else
              ("full" if selected else
               ("treeqsm_invalid_cylinder_chain" if any(m["status"] == "treeqsm_invalid_cylinder_chain" for m in models)
                else "treeqsm_runtime_failure")))
    result = dict(**base, status=status, patch_diam_mm=patches, selected_model=selected.get("index"),
                  exit_code=exit_code, models=models)
    result.update({k: v for k,v in selected.items() if k not in ("index","status")})
    dump(folder/"selection.json",result)
    return result


def pair_result(days):
    full = len(days) == 2 and all(row["status"] == "full" for row in days)
    return dict(status="full" if full else "rejected", reason="" if full else
                "|".join(row["status"] for row in days if row["status"] != "full") or "invalid_axis",
                u_interval=[0.,1.] if full else None, daily=days if full else [],
                delta={k:days[1][k]-days[0][k] for k in METRICS} if full else {})


def prediction_treeqsm(pilot, config, workers):
    settings = config["treeqsm"]
    verify(settings)
    pilot = pilot.resolve()
    audit = load(pilot/"pilot_input_audit.json")
    out = pilot / "treeqsm"
    out.mkdir(exist_ok=False)

    def one(record):
        crop = pilot / record["file"]
        if digest(crop) != record["sha256"]:
            raise ValueError(f"Changed upstream crop: {crop}")
        with np.load(crop) as data:
            length = float(np.linalg.norm(np.diff(data["axis_points"],axis=0),axis=1).sum())
            result = run_day(out/crop.stem, record["sample"] + ":" + record["date"], data["surface_mm"],
                             data["endpoints_mm"], float(data["r0_mm"]), data["u"], length, settings)
        return {**record, "method": METHOD, **result}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, audit["treeqsm_inputs"]))
    csv_save(out/"treeqsm_daily.csv", [{k:v for k,v in r.items() if k != "models"} for r in rows])
    grouped = {}
    for row in rows:
        grouped.setdefault(row["sample"], []).append(row)
    pairs, curves = [], []
    for record in audit["selected"]:
        days = sorted(grouped.get(record["sample"], []), key=lambda r:r["date"])
        res = pair_result(days)
        identity = {key:record[key] for key in ("sample","branch","date_from","date_to","persistent_internode_id")}
        pairs.append(dict(**identity, method=METHOD, status=res["status"], reason=res["reason"],
                          dt_days=record["dt_days"], u_interval=res["u_interval"],
                          **{f"delta_{k}":v for k,v in res["delta"].items()},
                          **{f"delta_{k}_per_day":v/int(record["dt_days"]) for k,v in res["delta"].items()}))
        curves.extend(dict(**identity, method=METHOD, date=d["date"], u_interval=res["u_interval"],
                           **{k:d[k] for k in (*METRICS, "centerline_mm")}) for d in res["daily"])
    csv_save(out/"treeqsm_differences.csv", pairs)
    csv_save(out/"treeqsm_centerlines.csv", curves)
    dump(out/"treeqsm_run.json", dict(commit=settings["commit"], pairs=pairs,
         models_attempted=sum(len(row["models"]) for row in rows), daily_fit_count=len(rows),
         single_cylinder_count=sum(row.get("single_cylinder",False) for row in rows if row["status"]=="full")))
    from stage5_pcc_v4_prediction import rows_csv
    for name,data in (("growth_differences",pairs),("centerlines",curves)):
        target=pilot/f"{name}.csv"
        temporary=pilot/f"{name}.tmp"
        baseline=[r for r in rows_csv(target) if r["method"] != METHOD]
        csv_save(temporary, baseline + data)
        temporary.replace(target)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prediction_treeqsm(args.directory, load(args.config), args.workers)
