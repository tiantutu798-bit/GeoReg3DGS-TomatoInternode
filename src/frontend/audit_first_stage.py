"""Audit local releases without copying or modifying source data."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, datetime
from hashlib import file_digest
from io import TextIOWrapper
import json
import math
from pathlib import Path, PurePosixPath
import posixpath
import re
from statistics import median
import struct
import tempfile
import time
from zipfile import ZipFile


EXPERIMENT = Path(__file__).resolve().parents[1]
PROJECT = EXPERIMENT.parent
PGT = PROJECT / "TomatoPGT数据集"
PLANTS = {"BFS": "BEEF_STEAK", "BBH": "BIG_BOY_HYBRID", "CH": "Celebrity_Hybrid"}
DATE_NAME = re.compile(r"(?<!\d)(\d{8})(?!\d)")
RGB_NAME = re.compile(r"(?:BS|BH|CH)(\d{1,2})_(\d{1,2})_(\d{4})")
JPEGS = {".jpg", ".jpeg"}


def pgt_mendeley():
    roots = list(PGT.glob("Mendeley/*/TomatoPGT_v1.0"))
    if len(roots) != 1:
        raise ValueError(f"TomatoPGT_v1.0 目录数 {len(roots)}，应为 1")
    return roots[0]


def date_from_file(path):
    match = DATE_NAME.search(path.stem)
    if match is None:
        raise ValueError(f"文件名缺日期 {path}")
    return datetime.strptime(match.group(1), "%m%d%Y").date().isoformat()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def write_csv(path, columns, records):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def run_directory(parent, number):
    folder = parent / number
    folder.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=folder))


def jpeg_original_date(path):
    # DateTimeOriginal is tag 0x9003 in the TIFF EXIF IFD inside JPEG APP1.
    with path.open("rb") as handle:
        if handle.read(2) != b"\xff\xd8":
            raise ValueError(f"JPEG 文件头损坏 {path}")
        while handle.read(1) == b"\xff":
            marker = handle.read(1)
            while marker == b"\xff":
                marker = handle.read(1)
            if marker in (b"\xda", b"\xd9", b""):
                break
            length = int.from_bytes(handle.read(2), "big")
            if length < 2:
                raise ValueError(f"JPEG 文件段长度异常 {path}")
            if marker != b"\xe1":
                handle.seek(length - 2, 1)
                continue
            app1 = handle.read(length - 2)
            if not app1.startswith(b"Exif\x00\x00"):
                continue
            tiff = app1[6:]
            endian = {b"II": "<", b"MM": ">"}.get(tiff[:2])
            if endian is None:
                raise ValueError(f"EXIF 字节序异常 {path}")

            def read(fmt, offset):
                return struct.unpack_from(endian + fmt, tiff, offset)

            def tags(offset):
                count = read("H", offset)[0]
                return dict(
                    (tag, (kind, size, value))
                    for tag, kind, size, value in (
                        read("HHII", offset + 2 + 12 * i) for i in range(count)
                    )
                )

            exif = tags(read("I", 4)[0]).get(0x8769)
            if exif is None:
                continue
            original = tags(exif[2]).get(0x9003)
            if original is not None:
                kind, count, offset = original
                if kind == 2 and 19 <= count <= 64:
                    return datetime.strptime(
                        tiff[offset:offset + 19].decode("ascii"), "%Y:%m:%d %H:%M:%S"
                    ).isoformat()
    return ""


def index_pgt_sources(root):
    scans = defaultdict(dict)

    def put(key, field, value):
        if field in scans[key]:
            raise ValueError(f"重复来源 {key} {field}")
        scans[key][field] = value

    zenodo = PGT / "Zenodo"
    for plant, name in PLANTS.items():
        for suffix, field, ext in (
            ("R_PC", "ply", ".ply"),
            ("ANNOTATED_TXT", "annotations", ".txt"),
            ("Graphs", "graph", ".json"),
            ("Phenotypes", "traits", ".csv"),
        ):
            directory = root / name / f"{plant}_{suffix}"
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            for path in sorted(directory.glob(f"*{ext}")):
                put((plant, date_from_file(path)), field, path)
    rgb_roots = {
        "BFS": root / "RGB_IMAGE/Beef_Steak_RGB_IMG",
        "BBH": zenodo / "RGB_IMAGES/BBH_RGB_IMG",
        "CH": root / "RGB_IMAGE/Celebrity_Hybrid_RGB_IMG",
    }
    for plant, directory in rgb_roots.items():
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in sorted(directory.rglob("*")):
            match = RGB_NAME.fullmatch(path.name)
            if not path.is_dir() or match is None:
                continue
            month, day, year = map(int, match.groups())
            images = [p for p in sorted(path.iterdir()) if p.is_file() and p.suffix.lower() in JPEGS]
            if images:
                put((plant, date(year, month, day).isoformat()), "images", images)

    for row in csv_rows(zenodo / "Validation_per_scan.csv"):
        plant = re.match(r"^[A-Z]+", row["plant_id"])[0]
        key = plant, date.fromisoformat(row["scan_date"]).isoformat()
        scans[key]["scale_rows"] = scans[key].get("scale_rows", 0) + 1
    for row in csv_rows(zenodo / "TableS1_annotation_instances_by_class.csv"):
        plant = row["plant_id"].split("_")[0]
        put((plant, date_from_file(Path(row["plant_id"]))), "class_table", True)
    return scans


def display_path(path):
    return str(path.relative_to(PROJECT)) if path else ""


def pgt_inventory(out):
    root = pgt_mendeley()
    scans = index_pgt_sources(root)
    fields = ("ply", "annotations", "graph", "traits")
    index, evidence = [], []
    flagged = {
        ("CH", "2025-07-01"), ("CH", "2025-07-08"), ("CH", "2025-07-11"),
        ("CH", "2025-07-12"), ("BBH", "2025-06-26"),
    }
    for (plant, day), assets in sorted(scans.items()):
        images = assets.get("images", [])
        actual_dates = Counter()
        for image in images:
            stamp = jpeg_original_date(image)
            actual_dates[stamp[:10] or "无拍摄时间"] += 1
            if (plant, day) in flagged:
                with image.open("rb") as handle:
                    digest = file_digest(handle, "sha256").hexdigest()
                evidence.append({
                    "plant": plant, "listed_date": day, "kind": "rgb",
                    "path": display_path(image), "date_time_original": stamp, "sha256": digest,
                })
        if (plant, day) in flagged:
            for field in fields:
                path = assets.get(field)
                if path:
                    with path.open("rb") as handle:
                        digest = file_digest(handle, "sha256").hexdigest()
                    evidence.append({
                        "plant": plant, "listed_date": day, "kind": field,
                        "path": display_path(path), "date_time_original": "", "sha256": digest,
                    })
        index.append({
            "scan_id": f"{plant}_{day}", "plant": plant, "date": day,
            "rgb_count": len(images), "rgb_dir": display_path(images[0].parent if images else None),
            "exif_date_counts": json.dumps(dict(sorted(actual_dates.items())), ensure_ascii=False),
            **{field: display_path(assets.get(field)) for field in fields},
            "scale_rows": assets.get("scale_rows", 0), "class_table": int("class_table" in assets),
            "registration_note": "日期或源文件需独立复核" if (plant, day) in flagged else "",
        })
    write_csv(out / "scans.csv", index[0].keys(), index)
    write_csv(out / "date_evidence.csv", evidence[0].keys(), evidence)
    print(f"日期并集 {len(index)}，RGB 期数 {sum(bool(r['rgb_count']) for r in index)}，图 {sum(bool(r['graph']) for r in index)} 期")
    print(f"JPEG 文件 {sum(r['rgb_count'] for r in index)}，标距表 {sum(r['scale_rows'] for r in index)} 行")
    print(f"RGB–图同日交集 {sum(bool(r['rgb_count'] and r['graph']) for r in index)} 期")
    print(f"RGB–图–标距表同日交集 {sum(bool(r['rgb_count'] and r['graph'] and r['scale_rows']) for r in index)} 期")
    for r in index:
        exif_dates = json.loads(r["exif_date_counts"])
        if r["registration_note"] or (exif_dates and set(exif_dates) != {r["date"]}):
            print(f"{r['scan_id']} RGB {r['rgb_count']} 图 {int(bool(r['graph']))} 标距 {r['scale_rows']} 行 EXIF {r['exif_date_counts']}")


def wur_skeleton(data, member):
    rows, empty = [], 0
    with data.open(member) as binary, TextIOWrapper(binary, encoding="utf-8-sig", newline="") as text:
        for row in csv.DictReader(text):
            if not any(row.values()):
                empty += 1
                continue
            if not row["vid"]:
                raise ValueError(f"{member} 非空行缺少节点编号")
            rows.append(row)
    return rows, empty


def wur_inventory(out):
    archive = PROJECT / "TomatoWUR数据集/TomatoWUR.zip"
    branch = "TomatoWUR/ann_versions/0-paper-2Dto3D_improved"
    original_branch = "TomatoWUR/ann_versions/0-paper-2Dto3D"
    with ZipFile(archive) as data:
        names = set(data.namelist())
        points = {PurePosixPath(p).stem for p in names if re.fullmatch(r"TomatoWUR/point_clouds/[^/]+\.csv", p)}
        images = Counter(PurePosixPath(p).parent.name for p in names if p.startswith("TomatoWUR/images/") and p.endswith(".png"))
        cameras = {int(PurePosixPath(p).stem) for p in names if re.fullmatch(r"TomatoWUR/camera_poses/\d+\.json", p)}
        original_manifest = json.loads(data.read(f"{original_branch}/json/manual_measurements_only.json"))
        manifest = json.loads(data.read(f"{branch}/json/manual_measurements_only.json"))
        assert {row["file_name"] for row in manifest} == {row["file_name"] for row in original_manifest}
        audits, manual = [], []
        original_count = 0
        for row in manifest:
            plant = PurePosixPath(row["file_name"]).stem
            base = f"{branch}/json"
            targets = [row["file_name"], row["sem_seg_file_name"], row["skeleton_file_name"], *row["images"]]
            full = [posixpath.normpath(f"{base}/{p}") for p in targets]
            missing = [p for p in full if p not in names]
            if missing:
                raise ValueError(f"{plant} 清单资源缺失 {missing}")
            camera_ids = {int(re.search(r"_cam_(\d+)\.png$", p)[1]) for p in row["images"]}
            assert len(camera_ids) == len(row["images"])
            assert camera_ids <= cameras
            skeleton, empty = wur_skeleton(data, full[2])
            original_path = full[2].replace(branch + "/", original_branch + "/", 1)
            original, _ = wur_skeleton(data, original_path)
            coords = {
                int(float(r["vid"])): tuple(float(r[k]) for k in ("x_skeleton", "y_skeleton", "z_skeleton"))
                for r in skeleton
            }
            assert len(coords) == len(skeleton)
            original_count += sum(float(r["gt_int_length"] or "nan") > 0 for r in original)
            count = 0
            for r in skeleton:
                metres = float(r["gt_int_length"] or "nan")
                if not math.isfinite(metres) or metres <= 0:
                    continue
                count += 1
                node = int(float(r["vid"]))
                parent = int(float(r["parentid"])) if r["parentid"] else None
                manual.append({
                    "plant_id": plant, "node_id": node, "parent_id": parent,
                    "graph_edge_type": r["edgetype"], "published_length_m": metres,
                    "manual_length_mm": round(metres * 1000, 9),
                    "edge_chord_mm": round(math.dist(coords[node], coords[parent]) * 1000, 6) if parent in coords else "",
                    "skeleton_member": full[2], "scoring_eligibility": "pending_anatomical_review",
                })
            audits.append({
                "plant_id": plant, "point_cloud": full[0], "skeleton": full[2],
                "rgb_images": len(row["images"]), "matched_camera_parameters": len(camera_ids),
                "positive_manual_lengths": count, "blank_skeleton_records": empty,
            })
        assert {r["plant_id"] for r in audits} <= points == set(images)
        for camera in cameras:
            camera_data = json.loads(data.read(f"TomatoWUR/camera_poses/{camera}.json"))
            assert "translation in meters" in camera_data["info"]
            assert len(camera_data["extrinsics"]) == 4
        write_csv(out / "wur_manifest.csv", audits[0].keys(), sorted(audits, key=lambda r: r["plant_id"]))
        write_csv(out / "wur_manual_length_candidates.csv", manual[0].keys(), sorted(manual, key=lambda r: (r["plant_id"], r["node_id"])))
    print(f"RGB/点云共同样本 {len(points)} 株，RGB {sum(images.values())} 张，配套相机 {len(cameras)} 台")
    print(f"人工清单 {len(audits)} 株，原始与 improved 正值节长分别 {original_count}/{len(manual)} 条")
    print(f"improved 发布骨架边类型 {dict(Counter(r['graph_edge_type'] for r in manual))}")
    print(f"已剔除全空 CSV 记录 {sum(row['blank_skeleton_records'] for row in audits)} 条")
    print("采用 v3 改正版骨架登记候选。相机外参元数据标注为米，RGB 定尺和控制点重投影尚需验收。")
    print("人工读数换算为毫米。端点的解剖类型、沿弧/弦口径与正式评分资格须复核。")


def pheno_inventory(out):
    archive = PROJECT / "Pheno4D数据集/Pheno4D.zip"
    records = []
    with ZipFile(archive) as data:
        for entry in sorted(data.infolist(), key=lambda entry: entry.filename):
            match = re.fullmatch(r"Tomato(\d\d)/T\1_(\d{4})(_a)?\.txt", entry.filename)
            if match is None:
                continue
            plant, day, suffix = match.groups()
            parsed = datetime.strptime(f"2000{day}", "%Y%m%d")
            with data.open(entry) as handle:
                row = handle.readline().split()
            if len(row) != (4 if suffix else 3):
                raise ValueError(f"{entry.filename} 坐标或标签列数异常")
            if not all(math.isfinite(float(value)) for value in row[:3]):
                raise ValueError(f"{entry.filename} 首行坐标非有限")
            if suffix and int(row[3]) < 0:
                raise ValueError(f"{entry.filename} 标签编号异常")
            records.append({
                "plant_id": f"T{plant}", "month_day": parsed.strftime("%m-%d"),
                "member": entry.filename, "annotated": int(bool(suffix)), "first_row_columns": len(row),
                "zip_crc32": f"{entry.CRC:08x}", "uncompressed_bytes": entry.file_size,
                "member_modified_date": date(*entry.date_time[:3]).isoformat(),
                "listed_in_2026_correction": int((plant, day) in {("01", "0324"), ("01", "0325"), ("02", "0325")}),
            })
    keys = {(r["plant_id"], r["month_day"]) for r in records}
    assert len(keys) == len(records)
    write_csv(out / "pheno4d_tomato_scans.csv", records[0].keys(), records)
    plants = Counter(r["plant_id"] for r in records)
    annotations = Counter(r["plant_id"] for r in records if r["annotated"])
    print(f"番茄 {len(plants)} 株，观测日 {len({r['month_day'] for r in records})}，点云 {len(records)} 份，标注 {sum(annotations.values())} 份")
    for plant, count in sorted(plants.items()):
        print(f"{plant} {count} 期，{annotations[plant]} 期发布标注")
    print("逐文件读取了首行并核查列数。ZIP CRC 取自目录，整文件 CRC 与跨日叶身份须独立核验。")
    for record in records:
        if record["listed_in_2026_correction"]:
            print(f"发布方 2026-10 纠正项 {record['member']}，本包条目日期 {record['member_modified_date']}，CRC32 {record['zip_crc32']}")
    protocol = """# Pheno4D 评分参考准备

- 原始坐标文件按发布尺度使用。源论文、软件转换和定尺记录应随配置保存。
- 波恩大学 2026 年 10 月修正三期番茄标签。本包相应 ZIP 条目日期为 2026-10-26，符合该版归档时间。发布网页未提供校验值，冻结前记录本包条目 CRC 及版本来源，禁止仅按旧号映射再交换标签。
- 按植株登记发布叶 ID 为评分侧映射。预测侧对每个日期的叶实例使用独立的随机双射重编码，固定种子和输入样本，重复运行应生成相同编码。土壤、茎标签语义保留。
- E5b 评分端按两日共同可见叶实例构建分母，另登记遮挡与再次可见。发布持续 ID 和重编码逆映射保存于 reference，评分时读取。
- E5c/E5d 在预测揭盲前独立登记主轴、叶柄着生点、相邻节间、两日对应和中心线。记录重复标注、裁决、全段支持和纳排原因，锁定后计算哈希。
"""
    (out / "pheno4d_reference_protocol.md").write_text(protocol, encoding="utf-8")


def compare_ply_txt(source, annotation):
    import numpy as np

    type_codes = {"float": "<f4", "uchar": "u1"}
    coordinate_keys = ("x", "y", "z")
    color_keys = ("red", "green", "blue")
    with source.open("rb") as ply:
        if ply.readline().strip() != b"ply" or ply.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError(f"无法解析 PLY 格式 {source}")
        properties = []
        vertices = None
        for _ in range(128):
            line = ply.readline().decode("ascii").strip()
            if line == "end_header":
                break
            if line.startswith("element vertex "):
                vertices = int(line.split()[2])
            if line.startswith("property "):
                _, name, field = line.split()
                properties.append((field, type_codes[name]))
        else:
            raise ValueError(f"PLY 头部缺结束标志 {source}")
        if not vertices:
            raise ValueError(f"PLY 顶点数异常 {source}")
        datatype = np.dtype(properties)
        xyz_error, rgb_mismatches, xyz_mismatches, txt_rows = 0.0, 0, 0, 0
        with annotation.open("rb") as labels:
            while data := labels.read(4 * 2**20):
                if not data.endswith(b"\n"):
                    data += labels.readline()
                entries = np.fromstring(data, sep=" ").reshape(-1, 11)
                txt_rows += len(entries)
                truth = np.fromfile(ply, count=len(entries), dtype=datatype)
                if len(truth) != len(entries):
                    raise ValueError(f"TXT 行数超过 PLY {annotation}")
                xyz = np.column_stack([truth[key] for key in coordinate_keys])
                rgb = np.column_stack([truth[key] for key in color_keys])
                error = np.abs(xyz - entries[:, :3]).max(axis=1)
                if not np.isfinite(error).all():
                    raise ValueError(f"点坐标非有限 {source}")
                xyz_error = max(xyz_error, float(error.max()))
                xyz_mismatches += int(np.count_nonzero(error > 5.1e-6))
                rgb_mismatches += int(np.count_nonzero(np.any(rgb != entries[:, 3:6], axis=1)))
    return {
        "ply_vertices": vertices, "txt_rows": txt_rows,
        "equal_count": int(vertices == txt_rows),
        "coordinate_max_axis_error_mm": round(xyz_error * 1000, 8),
        "coordinate_rows_over_txt_rounding": xyz_mismatches,
        "rgb_mismatch_rows": rgb_mismatches,
        "alignment_status": (
            "ordered_xyz_rgb_match" if vertices == txt_rows and not (xyz_mismatches or rgb_mismatches)
            else "pointwise_difference"
        ),
    }


def reference_geometry(out):
    scans = index_pgt_sources(pgt_mendeley())
    lengths, cloud_pairs = [], []
    for (plant, day), assets in sorted(scans.items()):
        source = assets.get("ply")
        annotation = assets.get("annotations")
        if source and annotation:
            cloud_pairs.append({
                "scan_id": f"{plant}_{day}",
                **compare_ply_txt(source, annotation),
            })
        if "graph" not in assets or "traits" not in assets:
            continue
        graph = json.loads(assets["graph"].read_text(encoding="utf-8"))
        nodes = {n["id"]: n for n in graph["nodes"]}
        edges = {(e["source"], e["target"]): e for e in graph["edges"]}
        assert len(nodes) == len(graph["nodes"]) and len(edges) == len(graph["edges"])
        for trait in csv_rows(assets["traits"]):
            if trait["Organ"] != "Internode":
                continue
            a, b = map(int, trait["ID"].split("-"))
            left, right = nodes[a], nodes[b]
            path = edges[(a, b)].get("path") or []
            chord = math.dist(left["pos"], right["pos"]) * 1000
            steps = [math.dist(i, j) * 1000 for i, j in zip(path, path[1:])]
            endpoints_error = max(math.dist(left["pos"], path[0]), math.dist(right["pos"], path[-1])) * 1000 if steps else ""
            published = float(trait["Length (cm)"]) * 10
            lengths.append({
                "scan_id": f"{plant}_{day}", "edge_id": trait["ID"], "left_type": left["type"],
                "right_type": right["type"], "published_length_mm": round(published, 6),
                "computed_chord_mm": round(chord, 6), "signed_chord_error_mm": round(chord - published, 8),
                "path_length_mm": round(sum(steps), 6) if steps else "", "path_samples": len(path),
                "path_endpoint_error_mm": round(endpoints_error, 8) if steps else "",
                "median_step_mm": round(median(steps), 8) if steps else "",
                "max_step_mm": round(max(steps), 8) if steps else "",
                "root_edge": int("ROOT" in (left["type"], right["type"])),
                "scoring_status": "unfrozen_same_source_reference",
            })
    write_csv(out / "pgt_internode_reference_audit.csv", lengths[0].keys(), lengths)
    write_csv(out / "pgt_ply_txt_inventory.csv", cloud_pairs[0].keys(), cloud_pairs)
    max_error = max(abs(r["signed_chord_error_mm"]) for r in lengths)
    print(f"复算发布 Internode {len(lengths)} 条，最大绝对弦长差 {max_error:.6f} mm，含 ROOT 的边 {sum(r['root_edge'] for r in lengths)} 条")
    print(f"PLY–TXT 同日 {len(cloud_pairs)} 对，其中等行数 {sum(r['equal_count'] for r in cloud_pairs)} 对")
    print(f"同序 XYZ 在 TXT 舍入精度内且 RGB 完全一致 {sum(r['alignment_status'] == 'ordered_xyz_rgb_match' for r in cloud_pairs)} 对")
    print("路径弧长为所发布 JSON 折线长度，弧长参考资格仍需检查采样噪声、端点定义和可观测性。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    functions = {
        "pgt": ("02", "results", pgt_inventory),
        "wur": ("03", "reference", wur_inventory),
        "pheno4d": ("04", "reference", pheno_inventory),
        "pgt_reference": ("05", "reference", reference_geometry),
    }
    parser.add_argument("stage", choices=functions)
    args = parser.parse_args()
    number, folder, execute = functions[args.stage]
    out = run_directory(EXPERIMENT / folder, number)
    started = time.monotonic()
    print(f"实验 {number} 开始 {datetime.now().astimezone().isoformat(timespec='seconds')}", flush=True)
    execute(out)
    print(f"产物 {out}\n用时 {time.monotonic() - started:.2f} 秒")


if __name__ == "__main__":
    main()
