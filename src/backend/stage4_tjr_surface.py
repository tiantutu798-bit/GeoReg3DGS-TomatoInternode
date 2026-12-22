"""复用原 B2 表面融合及 07-29 分段规则，双向核对冻结表面。"""

import argparse
from importlib import import_module
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

import cv2
import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree

from stage4_tjr_preflight import DAYS, PHASE2, ROOT, load, project_path, digest
from stage4_tjr_protocol import protocol, stage_path, write_json

BASE = ROOT / "results/12/20261203_bfs_phase2_full11_v7"
SAM = Path(sys.executable)
FUSION = ROOT / "scripts/13_bfs_surface_v7.py"
BASAL_FUSION = ROOT / "scripts/13_bfs_surface_v7_3.py"


def fuse(script, metric, replay, output, *options):
    subprocess.run([str(SAM), "-B", str(script), str(metric), str(replay),
                    "--output-dir", str(output), "--voxel-mm", ".45",
                    "--min-alpha", ".50", *map(str, options)], check=True)


def coordinates(file):
    vertex = PlyData.read(file)["vertex"].data
    return np.column_stack([vertex[c] for c in "xyz"])


def distances(a, b):
    ds = cKDTree(b).query(a, workers=2)[0]
    q = np.percentile(ds, [50, 95, 99, 100])
    return dict(p50=float(q[0]), p95=float(q[1]), p99=float(q[2]), max=float(q[3]))


def run(day, config, gate):
    started = time.monotonic()
    tag = f"BFS_2025-{day}"
    scan = stage_path(22) / tag
    if not json.loads((scan / "render_replay.json").read_text())["passed"]:
        raise ValueError(f"重渲染未通过：{day}")
    surface = scan / "surface"
    replay = scan / "replay"
    if not (surface / "surface_summary.json").is_file():
        fuse(FUSION, project_path(BASE / tag), replay, surface)
    plane = surface / "gaussian_surface_mm.ply"
    info = config["scan_inputs"][day]
    if day == "07-29":
        helper = import_module("13_bfs_surface_v7_2")
        cal = load(info["calibration"])
        mask_guide = project_path(Path(info["masks"]) / "basal_corridor.json")
        revised = project_path(BASE.with_name(BASE.name + "_3") / tag)
        basal = scan / "surface_basal_replay"
        sign = cal["board_plant_side_z_sign"]
        fuse(BASAL_FUSION, revised, replay, basal, "--basal-corridor", mask_guide, "--plant-side-sign", sign)
        ceiling = max(p[2] for p in load(mask_guide)["centerline_mm"]) + 3.
        exposed = plane
        plane = basal / plane.name
        splice = helper.preserve_exposed(plane, exposed, ceiling, sign)
    else:
        splice = None
    frozen = project_path(info["B2"])
    a, b = coordinates(plane), coordinates(frozen)
    same = np.array_equal(a, b)
    ab = distances(a, b)
    ba = distances(b, a)
    ratio = min(len(a), len(b)) / max(len(a), len(b))
    passed = (max(ab["p99"], ba["p99"]) <= gate["surface_symmetric_p99_mm"]
              and max(ab["max"], ba["max"]) <= gate["surface_max_nn_mm"]
              and ratio >= gate["surface_min_vertex_ratio"])
    report = dict(date=day, regenerated=str(plane.relative_to(ROOT)), frozen=str(frozen.relative_to(ROOT)),
                  regenerated_sha256=digest(plane), frozen_sha256=digest(frozen),
                  regenerated_vertices=len(a), frozen_vertices=len(b), vertex_ratio=ratio,
                  ordered_xyz_exact=same, regenerated_to_frozen_mm=ab, frozen_to_regenerated_mm=ba,
                  basal_splice=splice, wall_seconds=time.monotonic()-started,
                  peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, passed=passed)
    write_json(scan / "surface_reconciliation.json", report)
    print(day, len(a), len(b), same, ab, ba, passed, flush=True)
    if not passed:
        raise ValueError(f"重建表面超出预注册容差：{day}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dates", nargs="+", choices=DAYS)
    args = p.parse_args()
    cv2.setNumThreads(2)
    for day in args.dates:
        run(day, load(PHASE2), protocol()["gates"]["G4-a"])


if __name__ == "__main__":
    main()
