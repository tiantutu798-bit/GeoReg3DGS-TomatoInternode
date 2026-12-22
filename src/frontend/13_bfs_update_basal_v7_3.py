"""Update B1 votes and backproject cached B2 depth using the revised masks."""
import argparse
import json
from importlib import import_module
from pathlib import Path
import sys

import cv2
import numpy as np

helpers = import_module("13_bfs_surface_v7_2")
fusion = import_module("13_bfs_surface_v7_3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "run", "masks", "poses", "cal", "metric", "b2"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    cv2.setNumThreads(2)
    scene = json.loads(a.poses.read_text())
    cal = json.loads(a.cal.read_text())
    frames = {r["image"]: np.asarray(r["world_to_camera"]) for r in scene["images"] if r["split"] == "modeling"}
    a.metric.mkdir(parents=True)
    stats = helpers.refresh_b1(a.source, a.masks, frames, scene, cal, a.metric)
    renders = a.run / "modeling_renders"
    views = helpers.prepare_views(a.source, renders, a.masks, scene, a.metric)
    assert {r["image"] for r in views} == set(frames)
    (a.metric / "summary.json").write_text(json.dumps(dict(stats, render_view_mask_changes=views), indent=2)+"\n")
    a.b2.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = [__file__, str(a.metric), str(a.run), "--output-dir", str(a.b2),
                "--voxel-mm", ".45", "--min-alpha", ".50",
                "--basal-corridor", str(a.masks / "basal_corridor.json"),
                "--plant-side-sign", str(int(cal["board_plant_side_z_sign"]))]
    fusion.main()
    guide = json.loads((a.masks / "basal_corridor.json").read_text())["centerline_mm"]
    ceiling = max(p[2] for p in guide) + 3.
    sign = cal["board_plant_side_z_sign"]
    log = dict(seam_height_mm=ceiling,
               b1=helpers.preserve_exposed(a.metric / "plant_surface_mm.ply", a.source / "plant_surface_mm.ply", ceiling, sign),
               b2=helpers.preserve_exposed(a.b2 / "gaussian_surface_mm.ply",
                                   a.run.parent / "b2/gaussian_surface_mm.ply", ceiling, sign))
    (a.b2 / "basal_update.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    main()
