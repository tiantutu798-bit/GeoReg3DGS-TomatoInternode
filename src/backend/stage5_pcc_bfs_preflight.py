"""Verify frozen BFS inputs and export the prediction-only PCC chord baseline."""

import argparse
from collections import Counter
import csv
from datetime import date
from hashlib import file_digest
import json
from math import dist, isclose, isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = "configs/phase2_bfs_v7_7_frozen.json"
IDENTITY = "configs/stage3_bfs_ita_v7_3_frozen.json"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def read_rows(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def unique_index(rows, key):
    index = {key(row): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate input keys")
    return index


def surface_header(path):
    """Report vertex attributes without loading the point cloud."""
    with (ROOT / path).open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"Invalid PLY signature for {path}")
        vertex_count = None
        properties, comments = [], []
        reading_vertices = False
        while raw := stream.readline(4096):
            tokens = raw.decode("ascii").split()
            if tokens[:1] == ["element"]:
                reading_vertices = tokens[1] == "vertex"
                if reading_vertices:
                    vertex_count = int(tokens[2])
            elif tokens[:1] == ["property"] and reading_vertices:
                properties.append(tokens[-1])
            elif tokens[:1] == ["comment"]:
                comments.append(" ".join(tokens[1:]))
            elif tokens == ["end_header"]:
                break
        else:
            raise ValueError(f"Unterminated PLY header for {path}")
    if not vertex_count or not {"x", "y", "z"}.issubset(properties):
        raise ValueError(f"Missing PLY geometry for {path}")
    return dict(vertex_count=vertex_count, vertex_properties=properties, comments=comments)


def endpoints(scan, edge, nodes):
    points = [nodes[edge[k]]["xyz"] for k in ("lower", "upper")]
    if not scan["pose_ok"] or not scan["scale_ok"]:
        raise ValueError("Invalid frozen pose or scale")
    if any(len(point) != 3 or not all(map(isfinite, point)) for point in points):
        raise ValueError("Invalid XYZ in frozen endpoint")
    chord = dist(*points)
    if chord <= 0 or not isclose(chord, edge["chord_mm"], abs_tol=1e-8):
        raise ValueError("Frozen edge is inconsistent with millimetre endpoints")
    return points, chord


def branch_rows(geometry, identity, branch, verified):
    sources = identity["downstream_handoff"][branch]
    for stage, names in (("16", ("candidates_frozen.json",)), ("19", (
        "ITA-Full_edge_matches.csv", "ITA-Full_node_matches.csv", "tracks_internodes.csv",
    ))):
        for name in names:
            record = sources[stage][name]
            verified[record["path"]] = record["sha256"]
            if digest(ROOT / record["path"]) != record["sha256"]:
                raise ValueError(f"Identity hash mismatch for {record['path']}")

    graph = read_json(sources["16"]["candidates_frozen.json"]["path"])
    dates = [f"{geometry['year']}-{month_day}" for month_day in geometry["dates"]]
    if graph["plant"] != "BFS" or graph["backend"] != branch or graph["dates"] != dates:
        raise ValueError("Unexpected plant, geometry or dates in ITA graph")
    windows = list(zip(dates, dates[1:]))
    scans = graph["scans"]
    edges, nodes = {}, {}
    scan_files = []
    for current, month_day in zip(dates, geometry["dates"]):
        scan = scans[current]
        inputs = geometry["scan_inputs"][month_day]
        if any(scan[field] != inputs[source] for field, source in (
            ("surface", branch), ("calibration", "calibration"), ("poses", "poses"),
        )):
            raise ValueError(f"Geometry pointer mismatch on {branch} {current}")
        directory = inputs[f"{branch}_candidates"]
        files = {key: scan[key] for key in ("surface", "calibration", "poses")}
        files.update({name: f"{directory}/{name}.csv" for name in ("sections", "nodes", "edges")})
        for path in files.values():
            expected = geometry["files"][path]
            if path not in verified and digest(ROOT / path) != expected:
                raise ValueError(f"Geometry hash mismatch for {path}")
            verified[path] = expected
        scan_files.append({"branch": branch, "date": current, **files,
                           "surface_header": surface_header(scan["surface"])})
        edges[current] = unique_index(scan["edges"], lambda row: row["id"])
        nodes[current] = unique_index(scan["nodes"], lambda row: row["id"])

    def table(name):
        return read_rows(sources["19"][name]["path"])

    matches = table("ITA-Full_edge_matches.csv")
    node_matches = unique_index(
        [row for row in table("ITA-Full_node_matches.csv") if row["status"] == "matched"],
        lambda row: (row["date_from"], row["date_to"], row["source_node"]),
    )
    tracks = unique_index(
        [row for row in table("tracks_internodes.csv") if row["state"] in
         {"first_observed", "continued", "recovered"}],
        lambda row: (row["date"], row["edge"]),
    )
    unique_index(matches, lambda row: (row["date_from"], row["date_to"], row["source_edge"]))
    results = []
    for row in matches:
        t1, t2 = row["date_from"], row["date_to"]
        e1, e2 = row["source_edge"], row["target_edge"]
        output = dict(branch=branch, date_from=t1, date_to=t2, source_edge=e1,
                      target_edge=e2, ita_status=row["status"], reason=row["reason"])
        results.append(output)
        if row["status"] != "matched":
            output["status"] = "ita_rejected"
            continue
        left, right = edges[t1][e1], edges[t2][e2]
        track1, track2 = tracks[t1, e1], tracks[t2, e2]
        if (t1, t2) not in windows:
            output.update(status="outside_adjacent_window", reason="not_consecutive_frozen_observations")
            continue
        if left["type"] != "adjacent" or right["type"] != "adjacent":
            output.update(status="non_adjacent_edge", reason=f"{left['type']} -> {right['type']}")
            continue
        identity_keys = ("persistent_internode_id", "persistent_lower_node_id", "persistent_upper_node_id")
        if any(not track1[key] or track1[key] != track2[key] for key in identity_keys):
            raise ValueError(f"Inconsistent frozen identities for {branch} {t1} {e1}")
        for key in ("lower", "upper"):
            if node_matches[t1, t2, left[key]]["target_node"] != right[key]:
                raise ValueError(f"Inconsistent frozen endpoint matches for {branch} {t1} {e1}")
        pts1, d1 = endpoints(scans[t1], left, nodes[t1])
        pts2, d2 = endpoints(scans[t2], right, nodes[t2])
        dt = (date.fromisoformat(t2) - date.fromisoformat(t1)).days
        output.update(status="chord_computed", **{key: track1[key] for key in identity_keys},
                      lower_t1_xyz_mm=json.dumps(pts1[0]), upper_t1_xyz_mm=json.dumps(pts1[1]),
                      lower_t2_xyz_mm=json.dumps(pts2[0]), upper_t2_xyz_mm=json.dumps(pts2[1]),
                      D1_mm=d1, D2_mm=d2, delta_D_mm=d2 - d1, dt_days=dt, delta_D_mm_per_day=(d2 - d1)/dt)
    unique_index([row for row in results if row["status"] == "chord_computed"],
                 lambda row: (row["date_from"], row["date_to"], row["persistent_internode_id"]))
    return results, scan_files, windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    geometry, identity = read_json(GEOMETRY), read_json(IDENTITY)
    verified = {path: digest(ROOT / path) for path in (GEOMETRY, IDENTITY)}
    if identity["upstream_phase2_contract"] != GEOMETRY or (
        identity["upstream_phase2_contract_sha256"] != verified[GEOMETRY]
    ):
        raise ValueError("ITA v7.3 does not match the v7.7 geometry contract")
    manifest = dict(status="prediction_only_bfs_development_exposed", unit="mm",
                    reference_inputs_opened=0, stage4_inputs_opened=0,
                    geometry_contract=GEOMETRY, identity_contract=IDENTITY,
                    files_sha256=verified, scans=[], branches={})
    all_rows = []
    for branch in ("B1", "B2"):
        rows, scan_files, windows = branch_rows(geometry, identity, branch, verified)
        manifest["scans"].extend(scan_files)
        counts = Counter(row["status"] for row in rows)
        by_window = Counter((row["date_from"], row["date_to"]) for row in rows
                            if row["status"] == "chord_computed")
        manifest["branches"][branch] = dict(status_counts=dict(counts), by_window=[
            dict(date_from=t1, date_to=t2, chord_computed=by_window[t1, t2]) for t1, t2 in windows
        ])
        all_rows.extend(rows)

    output.mkdir(parents=True, exist_ok=False)
    with (output / "bfs_chord_baseline.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = dict.fromkeys(field for row in all_rows for field in row)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    with (output / "bfs_input_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print({branch: info["status_counts"] for branch, info in manifest["branches"].items()})
    print(f"{len(verified)} input SHA-256 entries")


if __name__ == "__main__":
    main()
