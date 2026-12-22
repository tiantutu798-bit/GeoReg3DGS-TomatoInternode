"""Freeze modeling-only scan prompts and contact sheets for shared geometry."""
import argparse
import ast
from collections import defaultdict
import csv

import cv2
import numpy as np
from PIL import Image, ImageDraw

from stage6_execution import CORPUS, LOG, PLANTS, PREDICTION_VIEWS, ROOT, SAM, digest, policy, read, save, stamp, timed

SOURCE = ROOT / "reference/07/20261202_v2_3fold/views_with_folds.csv"
FIELDS = ("plant", "date", "view_id", "rgb_path", "sha256", "split", "capture_order", "relative_azimuth_deg")
PROMPTS = ROOT / "configs/stage6_mask_prompts_v1.json"
OVERLAYS = LOG / "prompt_overlays"
DRAFT = LOG / "stage6_mask_prompts_preseal.json"


def copy_view_columns():
    with SOURCE.open(encoding="utf-8-sig", newline="") as src, PREDICTION_VIEWS.open("x", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, FIELDS)
        writer.writeheader()
        for row in csv.DictReader(src):
            writer.writerow({key: row[key] for key in FIELDS})
    PREDICTION_VIEWS.chmod(0o444)


def rgb_path(row):
    p = (ROOT.parent / row["rgb_path"]).resolve(strict=True)
    if p.suffix.lower() not in (".jpg", ".jpeg") or not p.is_relative_to(CORPUS):
        raise ValueError("Unexpected source for RGB prompt generation")
    return p


def model_views():
    scans = defaultdict(list)
    with PREDICTION_VIEWS.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["plant"] in PLANTS and row["split"] == "modeling":
                scans[row["plant"] + "_" + row["date"]].append(row)
    if len(scans) != 42:
        raise ValueError("The frozen views ledger does not cover 42 RGB scans")
    for rows in scans.values():
        rows.sort(key=lambda r: int(r["capture_order"]))
    return scans


def frozen_bfs():
    prompts = {}
    for path in ("configs/phase2_bfs_pilot.json", "configs/phase2_bfs_followup.json"):
        c = read(path)
        for day, box in c["plant_boxes"].items():
            prompts["BFS_" + day] = dict(plant_box=box, board_polygon=c["board_polygons"][day], source=path)
    source = ROOT / "scripts/run_bfs_full11_v5.py"
    tree = ast.parse(source.read_text())
    spec = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "INPUTS" for target in node.targets))
    for day, (box, polygon) in spec.items():
        prompts["BFS_2025-" + day] = dict(plant_box=box, board_polygon=polygon, source=str(source.relative_to(ROOT)))
    if len(prompts) != 12:
        raise ValueError(f"Expected 12 frozen BFS prompts, got {len(prompts)}")
    return prompts


def thumbnail(path):
    with Image.open(path) as raw:
        raw.draft("RGB", (540, 380))
        raw.thumbnail((520, 520))
        return np.asarray(raw.convert("RGB"))


def normalized_points(image):
    """Extract canopy and lower board evidence separately from the same image."""
    h, w = image.shape[:2]
    r, g, b = image.astype(np.int16).transpose(2, 0, 1)
    y, x = np.ogrid[:h, :w]
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.int16)
    lightness, green_chroma, yellow_chroma = lab.transpose(2, 0, 1)
    focus = (x >= .17*w) & (x < .83*w) & (y >= .025*h) & (y < .95*h)
    backdrop = lab[:, :max(2, round(.10*w))]
    yellow_floor = max(136, float(np.median(backdrop[..., 2])) + 5)
    green_ceiling = min(121, float(np.median(backdrop[..., 1])) - 2)
    canopy = ((2*g-r-b > 14) & (g > r + 3) & (g > b + 8) &
              (yellow_chroma >= yellow_floor) & (green_chroma <= green_ceiling) & focus).astype(np.uint8)
    canopy = cv2.morphologyEx(canopy, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, regions, _ = cv2.connectedComponentsWithStats(canopy)
    keep = np.flatnonzero(regions[:, cv2.CC_STAT_AREA] >= max(9, .00007*w*h))
    keep = keep[keep > 0]
    box = None
    if len(keep):
        gy, gx = np.nonzero(np.isin(labels, keep))
        box = np.array([np.quantile(gx, .005)/w, np.quantile(gy, .005)/h,
                        np.quantile(gx, .995)/w, np.quantile(gy, .995)/h])
    lower = (y > .24*h) & (y < .99*h) & (x > .015*w) & (x < .985*w)
    white = (np.abs(green_chroma-121) <= 11) & (np.abs(yellow_chroma-131) <= 11) & lower
    blurred = cv2.GaussianBlur(lightness.astype(np.uint8), (7, 7), 0)
    edge = cv2.Canny(blurred, 20, 65)
    edge_distance = cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3)
    candidates = []
    if np.any(white):
        for quantile in (.46, .59, .71, .81):
            binary = (white & (blurred >= np.quantile(blurred[white], quantile))).astype(np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if len(contour) < 6:
                    continue
                left, top, dx, dy = cv2.boundingRect(contour)
                area = cv2.contourArea(contour)
                if not (.15*w <= dx <= .98*w and .11*h <= dy <= .73*h and area >= .009*w*h):
                    continue
                midpoint = (left + dx / 2) / w
                if not (.21 <= midpoint <= .79 and top + dy/2 >= .48*h):
                    continue
                ellipse = cv2.fitEllipse(contour)
                ((cx, cy), (a, b), angle) = ellipse
                if not (a > 0 and b > 0 and .21*w <= cx <= .79*w and .46*h <= cy <= 1.04*h
                        and max(a, b) <= 1.38*w and .28 <= a/b <= 3.6):
                    continue
                fill = min(area / (np.pi*a*b/4), 1.0)
                if fill < .59:
                    continue
                contour_int = contour[:, 0, :]
                boundary = np.mean(edge_distance[contour_int[:, 1], contour_int[:, 0]] <= 4)
                prior = (1.0 - abs(midpoint-.5)) * np.sqrt(area / (w*h))
                fitness = prior * fill**2 * (.25 + boundary)
                candidates.append((fitness, contour))
    board = None
    if candidates:
        contour = max(candidates, key=lambda pair: pair[0])[1]
        board = cv2.convexHull(contour)[:, 0, :] / [w, h]
    return box, board


def estimate(images):
    boxes, hulls = [], []
    for image in images:
        box, hull = normalized_points(thumbnail(image))
        if box is not None:
            boxes.append(box)
        if hull is not None:
            hulls.append(hull)
    if min(len(boxes), len(hulls)) < max(5, int(len(images)*.4)):
        raise ValueError(f"Insufficient prompt evidence ({len(boxes)}, {len(hulls)}/{len(images)})")
    bounds = np.array(boxes)
    plant = np.clip(np.r_[np.quantile(bounds[:, :2], .05, axis=0) - [.035, .045],
                         np.quantile(bounds[:, 2:], .95, axis=0) + [.035, .050]], .003, .997)
    lowers = np.array([p.min(axis=0) for p in hulls])
    valid = np.all(lowers >= np.quantile(lowers, .02, axis=0), axis=1)
    pooled = np.vstack([h for h, eligible in zip(hulls, valid) if eligible])
    hull = cv2.convexHull(pooled.astype(np.float32))[:, 0, :]
    center = hull.mean(axis=0)
    hull = center + 1.12 * (hull - center)
    hull = np.clip(hull + np.sign(hull - center) * [.018, .022], .003, .997)
    polygon = cv2.approxPolyDP(hull.astype(np.float32), .007, True)[:, 0, :]
    return dict(plant_box=np.round(plant, 6).tolist(), board_polygon=np.round(polygon, 6).tolist(),
                source="modeling_only_automatic", modeling_views=len(images),
                canopy_views=len(boxes), board_views=len(hulls))


def sheet(path, views, settings):
    chosen = np.unique(np.linspace(0, len(views)-1, 12).round().astype(int))
    page = Image.new("RGB", (960, 512), "white")
    labels = ImageDraw.Draw(page)
    for i, index in enumerate(chosen):
        image = Image.fromarray(thumbnail(views[index]))
        image.thumbnail((238, 150))
        w, h = image.size
        draw = ImageDraw.Draw(image)
        x0, y0, x1, y1 = settings["plant_box"]
        draw.rectangle((x0*w, y0*h, x1*w, y1*h), outline="#72ff23", width=2)
        poly = [(x*w, y*h) for x, y in settings["board_polygon"]]
        draw.line([*poly, poly[0]], fill="#fd4ca4", width=2)
        x, y = (i % 4)*240, (i // 4)*170
        page.paste(image, (x, y))
        labels.text((x+3, y+h+2), views[index].name, fill="black")
    page.save(path, quality=89)


def worker(scan):
    cv2.setNumThreads(2)
    images = [rgb_path(row) for row in model_views()[scan]]
    prompts = frozen_bfs()
    settings = prompts[scan] if scan in prompts else estimate(images)
    sheet(OVERLAYS / (scan + ".jpg"), images, settings)
    save(OVERLAYS / (scan + ".json"), settings)
    print(scan, settings["source"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "worker", "seal"))
    cli.add_argument("--scan")
    args = cli.parse_args()
    if args.action == "worker":
        worker(args.scan)
    elif args.action == "prepare":
        if not PREDICTION_VIEWS.is_file():
            copy_view_columns()
        OVERLAYS.mkdir(exist_ok=True)
        for scan, rows in sorted(model_views().items()):
            if all((OVERLAYS / (scan + ext)).is_file() for ext in (".json", ".jpg")):
                continue
            sandbox = policy([OVERLAYS], predicting=True, corpus_paths=[rgb_path(row) for row in rows])
            rc = timed("prompt_refined_" + scan, [SAM, "-B", __file__, "worker", "--scan", scan],
                       input_scope=f"{len(rows)} modeling RGB views", sandbox=sandbox)
            if rc:
                raise SystemExit(rc)
        save(DRAFT, dict(status="ready_for_overlay_review", image_long_edge=1600, manual_minutes=0,
             views_sha256=digest(PREDICTION_VIEWS), source_views_sha256=digest(SOURCE),
             created_at=stamp(), scans={scan:read(OVERLAYS / (scan + ".json")) for scan in model_views()}))
    else:
        draft = read(DRAFT)
        if len(draft["scans"]) != 42 or len(list(OVERLAYS.glob("*.jpg"))) != 42:
            raise RuntimeError("A contact sheet or scan prompt is missing")
        save(PROMPTS, dict(draft, status="sealed", sealed_at=stamp(),
            overlays_sha256={path.name:digest(path) for path in sorted(OVERLAYS.glob("*.jpg"))}), seal=True)


if __name__ == "__main__":
    main()
