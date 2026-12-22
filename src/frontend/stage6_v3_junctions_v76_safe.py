"""Preserve v7.6 and represent an unsupported axis as an empty graph."""
import argparse
from importlib import import_module
from pathlib import Path

from stage6_v3_execution import save


v76 = import_module("14_bfs_automatic_junctions_v7_6")
EDGES = ("edge", "lower", "upper", "chord_mm", "relative_height", "organ_angle_deg", "confidence",
         "bridged_axis_sections")
RIDGES = ("image", "height_mm", "slope", "lateral", "direct", "side", "upper_axil_height_mm", "fit_window",
          "sector", "weight", "height_scale_mm")


def solve(args):
    if v76.read(args.upstream / "sections.csv"):
        v76.solve(args)
        return
    args.output.mkdir(parents=True)
    for name, columns in (("sections", v76.SECTIONS), ("nodes", v76.CORE + v76.EXTRAS),
                          ("edges", EDGES), ("ridge_vote_evidence", RIDGES)):
        v76.v75.output(args.output / (name + ".csv"), [], columns)
    save(args.output / "summary.json", dict(axis_status="empty_frozen_centerline", surface_source=str(args.surface),
                                             sections=0, predicted_nodes=0, candidate_edges=0, max_axis_change_mm=0.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("surface", "pose", "calibration", "masks", "ridges", "upstream", "previous", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--refine-axis", action="store_true")
    v76.cv2.setNumThreads(2)
    v76.cv2.setRNGSeed(58051)
    solve(parser.parse_args())


if __name__ == "__main__":
    main()
