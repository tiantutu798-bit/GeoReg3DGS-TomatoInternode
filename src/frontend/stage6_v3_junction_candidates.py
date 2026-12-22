"""Replay v7.7 and add a secondary axis only with sustained geometric support."""
import argparse
from importlib import import_module
import math
from pathlib import Path
from shutil import copyfile
import sys

import cv2
import numpy as np
from plyfile import PlyData
from scipy.cluster.hierarchy import fclusterdata
from scipy.spatial import cKDTree

from stage6_v3_execution import read, save

v77 = import_module("14_bfs_automatic_junctions_v7_7")
v76, shell = v77.v76, v77.shell
PROFILES = {
    "bfs_frozen": dict(values={}, changes=0),
    "conservative": dict(values=dict(spare=.26, fragments=5, corners=3), changes=3),
    "recall": dict(values=dict(spare=.37, fragments=3, corners=2), changes=2),
    "position": dict(values=dict(height=.72, horizontal=.22, az_quadratic=.11, az_excess=.14), changes=4),
    "orientation": dict(values=dict(height=.58, horizontal=.16, az_quadratic=.15, az_excess=.20), changes=4),
    "reject_tighter": dict(values=dict(reject_bias=.20), changes=1),
    "reject_wider": dict(values=dict(reject_bias=.28), changes=1),
}


def assemble_profile(base, proposals, profile):
    if profile == "bfs_frozen" or profile not in ("conservative", "recall"):
        return v77_original(base, proposals)
    values = PROFILES[profile]["values"]
    proposals = [row for row in proposals if row["fragment_views"] >= values["fragments"]
                 or row["corner_checked_views"] >= values["corners"]]
    result = v77_original(base, proposals)
    spare = max(3, math.ceil(values["spare"] * len(base)))
    if profile == "conservative":
        new = {id(row) for row in result if all(abs(row["height_mm"] - b["height_mm"]) >= 3.3 for b in base)}
        keep = set(id(x) for x in sorted((r for r in result if id(r) in new), key=lambda r: -r["score"])[:spare])
        return [r for r in result if id(r) not in new or id(r) in keep]
    # Keep the existing replacement rule for closely spaced nodes, then admit
    # distinct extra tracks in confidence order subject to the wider budget.
    admitted = sum(all(abs(row["height_mm"] - b["height_mm"]) >= 3.3 for b in base) for row in result)
    for row in sorted(proposals, key=lambda r: -r["score"]):
        if admitted >= spare:
            break
        if all(abs(row["height_mm"] - b["height_mm"]) >= 5.0 for b in result):
            result.append(row)
            admitted += 1
    return sorted(result, key=lambda row: row["height_mm"])


v77_original = v77.assemble


def silhouette_setup(a, voxels=True):
    cal, scene = read(a.calibration), read(a.poses)
    points = PlyData.read(a.surface)["vertex"].data
    xyz = np.column_stack([points[k] for k in "xyz"]).astype(float)
    xyz[:, 2] *= cal["board_plant_side_z_sign"]
    xyz = xyz[xyz[:, 2] > 1.8]
    if voxels:
        xyz = xyz[np.unique(np.floor(xyz/.45).astype(np.int32), axis=0, return_index=True)[1]]
    views = []
    for row in scene["images"]:
        if row["split"] == "modeling":
            name = row["image"]
            mask = cv2.imread(str(a.masks / "plant_masks" / (name + ".png")), 0)
            if mask is None:
                raise FileNotFoundError(name)
            views.append((name, np.array(row["world_to_camera"]), cv2.distanceTransform(
                (mask > 0).astype(np.uint8), cv2.DIST_L2, 5)))
    guide = read(a.masks / "basal_corridor.json")["centerline_mm"]
    return xyz, v77.v75.axis_module.Silhouettes(views, scene["camera"], cal, guide)


def supported_sections(xyz, main):
    cloud = cKDTree(xyz[:, 2:3])
    levels = np.arange(main[0, 2]+5, main[-1, 2]-2, 2.5)
    centers = np.column_stack([np.interp(levels, main[:, 2], main[:, axis]) for axis in (0, 1)])
    for height, expected in zip(levels, centers):
        part = xyz[cloud.query_ball_point([height], 1.15), :2]
        delta = np.linalg.norm(part - expected, axis=1)
        nearby = part[delta < 33]
        groups = []
        if 10 <= len(nearby) <= 1800:
            labels = fclusterdata(nearby, t=1.05, criterion="distance", method="single")
            for label in np.unique(labels):
                pts = nearby[labels == label]
                if len(pts) < 10:
                    continue
                origin = np.mean(pts, axis=0)
                relative = pts - origin
                system = np.column_stack((2 * relative, np.ones(len(pts))))
                fit, _, rank, _ = np.linalg.lstsq(system, np.square(relative).sum(axis=1), rcond=None)
                if rank < 3:
                    continue
                center = origin + fit[:2]
                offsets = pts - center
                radii = np.linalg.norm(offsets, axis=1)
                radius = float(np.median(radii))
                if not .75 <= radius <= 4.5 or np.quantile(radii, .9) > 1.9*radius:
                    continue
                sectors = np.floor((np.arctan2(offsets[:, 1], offsets[:, 0])+np.pi)*4/np.pi).astype(int) % 8
                if len(np.unique(sectors)) < 4:
                    continue
                groups.append((center, radius))
        yield height, expected, groups


def branch_trace(xyz, sections, silhouettes):
    main = np.array([[float(row[key]) for key in ("x", "y", "height_mm")]
                     for row in sections if row["blocked"] in (False, "False")])
    if len(main) < 12 or np.ptp(main[:, 2]) < 30:
        return []
    chains = []
    best = []
    for z, expected, groups in supported_sections(xyz, main):
        chains = [chain for chain in chains if z-chain[-1][0] <= 7.6]
        # Both connected components must independently resemble a compact tube.
        candidates = [(x, r) for x, r in groups if np.linalg.norm(x-expected) < 3.0]
        central = min(candidates, key=lambda item: np.linalg.norm(item[0]-expected), default=None)
        paths = []
        if central is not None:
            first, main_radius = central
            for point, radius in groups:
                separation = np.linalg.norm(point-first)
                if not main_radius+radius+.65 <= separation <= 32:
                    continue
                if not .62 <= radius/main_radius <= 1.65:
                    continue
                both = np.array([[*first, z], [*point, z]])
                clearance = silhouettes.clearance(both)
                if np.any(np.sum(clearance > .15, axis=0) < 5):
                    continue
                viable = [chain for chain in chains
                          if np.linalg.norm(point-chain[-1][1]) <= 1.2*(z-chain[-1][0])
                          and separation >= chain[-1][3]-.37*(z-chain[-1][0])/2.5]
                entry = (z, point, radius, separation)
                path = max(viable, key=len, default=[]) + [entry]
                paths.append(path)
                growth = separation-path[0][3]
                if len(path) >= 8 and z-path[0][0] >= 22 and path[0][3] <= 18 and growth >= 3.0:
                    if len(path) > len(best):
                        best = path
        chains.extend(paths)
    return [dict(x=float(p[0]), y=float(p[1]), height_mm=float(z), radius_mm=r, blocked=False,
                 stem_points=0, silhouette_support=0, support_route="secondary_tube", axis_state="supported")
            for z, p, r, _ in best]


def fork(a, xyz, silhouettes):
    sections = v76.read(a.output / "sections.csv")
    nodes = v76.read(a.output / "nodes.csv")
    branch = branch_trace(xyz, sections, silhouettes)
    if not branch:
        return dict(detected=False, reason="no_sustained_supported_tube")
    with np.load(a.cache) as ridges:
        extra, evidence = shell.propose(branch, xyz, silhouettes, ridges, [])
    return write_fork(a, sections, nodes, branch, extra, evidence, silhouettes.sign)


def write_fork(a, sections, nodes, branch, extra, evidence, sign):
    fork_z = branch[0]["height_mm"]
    root = max((row for row in nodes if float(row["height_mm"]) < fork_z),
               key=lambda row: float(row["height_mm"]), default=None)
    v76.v75.output(a.output / "secondary_evidence.csv", evidence, (
        "height_mm", "azimuth_deg", "slope", "track_shells", "track_points", "axis_gap_mm", "point_scatter_mm",
        "projected_ridge_views", "sectors", "views", "guarded", "peak_score", "decision_score", "proposed"))
    edges = v76.read(a.output / "edges.csv")
    parents = {r["upper"]: r["lower"] for r in edges}
    for row in nodes:
        row.update(axis_order=0, branch_id="main", parent_node=parents.get(row["node"], ""))
    if root is None and nodes:
        # Add a shared geometric anchor when no anatomical node was detected below the split.
        at = branch[0]
        central = min(sections, key=lambda r: abs(float(r["height_mm"])-fork_z))
        root = {k:"" for k in nodes[0]}
        root.update(node="FORK", x_mm=float(central["x"]), y_mm=float(central["y"]),
                    z_mm=(fork_z-.01)*sign, height_mm=fork_z-.01,
                    relative_height=at["height_mm"]/float(sections[-1]["height_mm"]),
                    score=0.0, axis_order=0, branch_id="main", parent_node="")
        above = next((r for r in nodes if float(r["height_mm"]) >= fork_z), None)
        if above and not above["parent_node"]:
            above["parent_node"] = root["node"]
        nodes.insert(0, root)
    selected = assemble_profile([], extra, a.profile)
    if root is not None:
        previous = root
        for index, row in enumerate(selected, 1):
            row.update(node=f"S{index:02}", axis_order=1, branch_id="branch_1", parent_node=previous["node"])
            chord = np.linalg.norm([float(row[key]) - float(previous[key]) for key in ("x_mm", "y_mm", "z_mm")])
            edges.append(dict(edge=f'{previous["node"]}-{row["node"]}', lower=previous["node"], upper=row["node"],
                              chord_mm=float(chord), relative_height=row["relative_height"],
                              confidence=row["score"], organ_angle_deg="", bridged_axis_sections=0))
            nodes.append(row)
            previous = row
    if root is not None:
        v76.v75.output(a.output / "nodes_rooted.csv", nodes, (*v76.CORE, *v76.EXTRAS, "axis_order", "branch_id", "parent_node"))
        v76.v75.output(a.output / "edges_rooted.csv", edges, ("edge","lower","upper","chord_mm","relative_height",
                        "confidence","organ_angle_deg","bridged_axis_sections"))
        for key in ("nodes", "edges"):
            (a.output / (key + "_rooted.csv")).replace(a.output / (key + ".csv"))
    v76.v75.output(a.output / "secondary_axis.csv", branch, v76.SECTIONS)
    return dict(detected=True, z_fork=fork_z, secondary_sections=len(branch),
                secondary_nodes=len(selected) if root else 0, fork_anchor=root["node"] if root else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("surface", "poses", "calibration", "masks", "cache", "baseline", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--profile", choices=tuple(PROFILES), default="bfs_frozen")
    a = p.parse_args()
    if not v76.read(a.baseline / "sections.csv"):
        if any(v76.read(a.baseline / f"{key}.csv") for key in ("nodes", "edges")):
            raise ValueError("An empty axis cannot support a nonempty graph")
        a.output.mkdir(parents=True)
        for name in ("sections.csv", "nodes.csv", "edges.csv"):
            copyfile(a.baseline / name, a.output / name)
        save(a.output / "summary.json", dict(axis_status="empty_frozen_centerline", sections=0,
                                               predicted_nodes=0, candidate_edges=0))
        save(a.output / "fork_gate.json", dict(detected=False, reason="empty_primary_axis"))
        return
    original = sys.argv
    try:
        sys.argv = original[:1] + [str(getattr(a, key)) for key in
                    ("surface", "poses", "calibration", "masks", "cache", "baseline", "output")]
        v77.assemble = lambda base, proposals: assemble_profile(base, proposals, a.profile)
        v77.main()
    finally:
        v77.assemble, sys.argv = v77_original, original
    xyz, silhouettes = silhouette_setup(a)
    save(a.output / "fork_gate.json", fork(a, xyz, silhouettes))


if __name__ == "__main__":
    main()
