"""Freeze per-day rooted candidates and predict cross-day matching frames."""
import numpy as np

from ita_common import (EXP, FREEZE, GATE, ancestors, csv_read, csv_write, days, folder,
                        init, load, number, parser, save, windows)
from ita_anchors import is_weak, supported_endpoint
from ita_registration import rigid_fit, transform


def with_bypass_candidates(scan):
    """Augment intact same-branch parent chains without changing the detector's graph."""
    nodes = {n["id"]: n for n in scan["nodes"]}
    original = scan["edges"]
    adjacent = {(e["lower"], e["upper"]) for e in original if e["type"] == "adjacent"}
    replacements = {}
    for end, node in nodes.items():
        branch = (node["axis_order"], node["branch_id"])
        upper = end
        interior = []
        while (lower := nodes[upper]["parent_node"]) and (lower, upper) in adjacent:
            start = nodes[lower]
            if (start["axis_order"], start["branch_id"]) != branch or start["height"] >= nodes[upper]["height"]:
                break
            if interior:
                span = (lower, end)
                bypass = (supported_endpoint(start) and supported_endpoint(node)
                          and all(is_weak(nodes[x]) for x in interior))
                kind = "weak_bypass" if bypass else "suspected_bridging"
                edge_id = f"bypass:{lower}:{end}" if bypass else f"bridge:{lower}:{end}"
                replacements[span] = dict(id=edge_id, lower=lower, upper=end, type=kind,
                                           confidence=min(start["confidence"], node["confidence"]),
                                           interior_nodes=list(reversed(interior)), azimuth=None,
                                           chord_mm=float(np.linalg.norm(np.subtract(start["xyz"], node["xyz"]))))
            interior.append(lower)
            upper = lower
    retained = [e for e in original if e["type"] == "adjacent" or (e["lower"], e["upper"]) not in replacements]
    return dict(scan, edges=retained + list(replacements.values()))


def scan_data(paths, candidate_path, backend):
    def table(name):
        return csv_read(candidate_path / f"{name}.csv")

    sections = table("sections")
    shell = table("shell_tracks")
    nodes = []
    for row in table("nodes"):
        xyz = [float(row[f"{axis}_mm"]) for axis in "xyz"]
        angles = [x for x in shell if x.get("node") == row["node"]]
        azimuth = number(row.get("azimuth"))
        if azimuth is None and angles:
            azimuth = float(max(angles, key=lambda r: float(r["score"]))["azimuth"])
        nodes.append(dict(id=row["node"], xyz=xyz, height=float(row.get("height_mm") or xyz[2]),
                          parent_node=row.get("parent_node", ""), axis_order=int(row.get("axis_order") or 0),
                          branch_id=row.get("branch_id") or "main", azimuth=azimuth,
                          confidence=float(row.get("score") or 0),
                          views=int(row.get("silhouette_views") or row.get("modeling_views") or 0),
                          shell_support=len(angles)))
    by_id = {n["id"]: n for n in nodes}
    if len(by_id) != len(nodes):
        raise ValueError("Duplicate frozen input node ID")
    edges = []
    for row in table("edges"):
        low, high = by_id[row["lower"]], by_id[row["upper"]]
        chord = float(np.linalg.norm(np.subtract(low["xyz"], high["xyz"])))
        if abs(chord - float(row["chord_mm"])) > 1e-5:
            raise ValueError("Upstream chord differs from original board-mm coordinates")
        edges.append(dict(id=row["edge"], lower=low["id"], upper=high["id"], chord_mm=chord,
                          confidence=float(row["confidence"]), type=row.get("edge_type") or "adjacent",
                          azimuth=number(row.get("organ_angle_deg"))))
        if high["parent_node"] and high["parent_node"] != low["id"]:
            raise ValueError("Conflicting upstream parent anchors")
        high["parent_node"] = low["id"]
    # Preserve known fork anchors and infer order across same-branch detector breaks.
    groups = {}
    for n in nodes:
        groups.setdefault((n["axis_order"], n["branch_id"]), []).append(n)
    for axis in groups.values():
        axis.sort(key=lambda n: (n["height"], n["id"]))
        for low, high in zip(axis, axis[1:]):
            if not high["parent_node"]:
                high["parent_node"] = low["id"]

    known_spans = {(e["lower"], e["upper"]) for e in edges}
    for high in nodes:
        low = by_id.get(high["parent_node"])
        if low is None:
            continue
        grandparent = by_id.get(low["parent_node"])
        for start in (low, grandparent):
            if start is None or (start["id"], high["id"]) in known_spans:
                continue
            chord = float(np.linalg.norm(np.subtract(start["xyz"], high["xyz"])))
            if chord <= 24:
                edges.append(dict(id=f"bridge:{start['id']}:{high['id']}", lower=start["id"],
                                  upper=high["id"], chord_mm=chord,
                                  confidence=min(start["confidence"], high["confidence"]),
                                  type="suspected_bridging", azimuth=None))
    trunk = sorted([s for s in sections if int(s.get("axis_order") or 0) == 0
                    and (s.get("branch_id") or "main") == "main"],
                   key=lambda s: float(s["height_mm"]))
    stem = [[float(s["x"]), float(s["y"]), float(s["height_mm"])] for s in trunk]
    top = max([float(s["height_mm"]) for s in sections] + [n["height"] for n in nodes])
    cal = load(EXP / paths["calibration"])
    pose = load(EXP / paths["poses"]) if paths.get("poses") else {}
    scan = dict(nodes=nodes, edges=edges, top=top, stem=stem, surface=paths[backend],
                scale_ok=cal.get("status") == "independent_nominal_check_pass",
                pose_ok=bool(pose.get("images") or pose.get("views") or pose.get("poses"))
                if paths.get("poses") else None,
                calibration=paths["calibration"], poses=paths.get("poses"),
                masks=paths.get("masks"), input_directory=str(candidate_path.relative_to(EXP)))
    ancestors(scan)
    return with_bypass_candidates(scan)


def alignment(a, b, first, last):
    src, dst = np.asarray(a["stem"]), np.asarray(b["stem"])
    rotation, translation = np.eye(3), np.zeros(3)
    shift = b["top"] - a["top"]
    reason, residual = "stable_board_and_stem_base", None
    if not a["scale_ok"] or not b["scale_ok"]:
        reason = "metric_calibration_unreliable"
    elif shift < -max(16., .2 * a["top"]):
        reason = "apex_drop_or_basal_visibility_change"
    elif len(src) < 5 or len(dst) < 5 or abs(src[0, 2] - dst[0, 2]) > 4:
        reason = "base_visibility_or_support_change"
    else:
        start = max(src[0, 2], dst[0, 2])
        height = np.linspace(start, min(start + 7.5, src[-1, 2], dst[-1, 2]), 7)
        p, q = [np.column_stack([np.interp(height, cloud[:, 2], cloud[:, k]) for k in (0, 1)]
                               + [height]) for cloud in (src, dst)]
        # Board normal fixes roll/pitch. Near-collinear stem sections cannot identify yaw.
        if min(np.ptp(p[:, :2], axis=0).max(), np.ptp(q[:, :2], axis=0).max()) >= 1.5:
            yaw, xy = rigid_fit(p[:, :2], q[:, :2])
            if np.trace(yaw) >= 1.7:
                rotation[:2, :2], translation[:2] = yaw, xy
        if not np.any(translation):
            translation[:2] = np.median(q[:, :2] - p[:, :2], axis=0)
        residual = float(np.sqrt(np.mean(np.sum((transform(p, rotation, translation) - q)**2, axis=1))))
        if residual > 1.8 or np.linalg.norm(translation) > 12:
            reason = "basal_alignment_residual_or_shift"
    reliable = reason == "stable_board_and_stem_base"
    if not reliable:
        rotation, translation = np.eye(3), np.zeros(3)
    return dict(date_from=first, date_to=last, days=days(first, last),
                position_alignment_reliable=reliable,
                mode="board_base_rigid" if reliable else "apex_relative_topology",
                reason=reason, top_change_mm=shift, residual_mm=residual, scale=1.,
                rotation=rotation.tolist(), translation_mm=translation.tolist())


def main():
    args = parser(__doc__).parse_args()
    init(args)
    config = load(FREEZE)
    gate = load(GATE)
    if gate["freeze_manifest"] != str(FREEZE.relative_to(EXP)):
        raise ValueError("Final stage-two gate does not point to the required freeze")
    records = config["scan_inputs"]
    if args.scan_manifest:
        custom = load(args.scan_manifest)
        if (custom["plant"], custom["year"]) != (args.plant, args.year):
            raise ValueError("Manifest plant/year mismatch")
        additions = custom["scan_inputs"]
        if (args.plant, args.year) == ("BFS", 2025):
            if set(additions) & set(records):
                raise ValueError("A custom manifest may extend, but may not override, frozen BFS inputs")
            records = {**records, **additions}
        else:
            records = additions
    elif (args.plant, args.year) != ("BFS", 2025):
        raise ValueError("Supply a scan manifest for this plant/year")
    scans = {}
    for day in args.dates:
        paths = records[day]
        iso = f"{args.year}-{day}"
        candidate = paths.get(f"{args.backend}_candidates")
        if candidate is None:
            base = config["results_directories"]["stage14_v5"]
            candidate = f"{base}/{args.plant}_{iso}/{args.backend.lower()}_attachment"
        scans[iso] = scan_data(paths, EXP / candidate, args.backend)
    out = folder(args, 16, create=True)
    frozen = dict(plant=args.plant, backend=args.backend, dates=list(scans), scans=scans)
    pairs = [alignment(scans[a], scans[b], a, b) for a, b in windows(frozen)]
    frozen["alignments"] = pairs
    save(out / "candidates_frozen.json", frozen)
    csv_write(out / "cross_day_alignments.csv", pairs,
              ["date_from", "date_to", "days", "position_alignment_reliable", "mode", "reason",
               "top_change_mm", "residual_mm", "scale", "rotation", "translation_mm"])


if __name__ == "__main__":
    main()
