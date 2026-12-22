"""Create separate plant and co-moving SfM masks from the Stage 07 RGB split."""
import os
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

EXP = Path(__file__).resolve().parents[1]
SAM = Path(os.environ.get("SAM2_ROOT", str(Path.cwd() / "tools/sam2")))


def plant_mask(predictor, rgb, box):
    x0, y0, x1, y1 = box
    crop = rgb[y0:y1, x0:x1]
    red, green, blue = crop.astype(np.float32).transpose(2, 0, 1)
    excess = 2 * green - red - blue
    seeds = (green > red + 1) & (green > blue + 2) & (excess > 14)
    # Prompt foliage seeds separately from the bounding box. Rank by seed coverage
    # and compactness to reject candidates that take in the calibration board.
    points = []
    strength = cv2.GaussianBlur(np.where(seeds, excess, 0), (0, 0), 3)
    for _ in range(5):
        y, x = np.unravel_index(strength.argmax(), strength.shape)
        if strength[y, x] < 10:
            break
        points.append([x + x0, y + y0])
        cv2.circle(strength, (x, y), 35, 0, -1)
    predictor.set_image(rgb)
    candidates, scores, _ = predictor.predict(box=np.array(box), multimask_output=True)
    if points:
        extra, extra_scores, _ = predictor.predict(
            point_coords=np.array(points), point_labels=np.ones(len(points)),
            box=np.array(box), multimask_output=True,
        )
        candidates = np.concatenate((candidates, extra))
        scores = np.concatenate((scores, extra_scores))
    candidates = candidates > 0
    ranks = []
    for m, score in zip(candidates, scores):
        local = m[y0:y1, x0:x1]
        coverage = (local & seeds).sum() / max(seeds.sum(), 1)
        outside = 1 - local.sum() / max(m.sum(), 1)
        area = local.mean()
        ranks.append(float(score + 0.6 * coverage - 1.6 * area - outside))
    result = candidates[np.argmax(ranks)].copy()
    result[:y0] = result[y1:] = result[:, :x0] = result[:, x1:] = False
    return result, points, max(ranks)


def process(output, rows, config, predictor):
    images, masks, plants, overlays = [output / x for x in ("images", "sfm_masks", "plant_masks", "overlays")]
    for folder in (images, masks, plants, overlays):
        folder.mkdir(parents=True, exist_ok=True)
    records = []
    panels = []
    for row in rows:
        begin = time.monotonic()
        source = EXP.parent / row["rgb_path"]
        name = source.name
        with Image.open(source) as raw:
            original_w, original_h = raw.size
            orientation = raw.getexif().get(274, 1)
            if orientation != 1:
                raise ValueError(f"Unexpected source EXIF orientation for {source}: {orientation}")
            raw.thumbnail((config["image_long_edge"],) * 2, Image.Resampling.LANCZOS)
            rgb = np.array(raw.convert("RGB"))
        h, w = rgb.shape[:2]
        cv2.imwrite(str(images / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 96])
        board = np.zeros((h, w), np.uint8)
        polygon = np.array(config["board_polygons"][row["date"]]) * [w, h]
        cv2.fillPoly(board, [polygon.astype(np.int32)], 255)
        box = (np.array(config["plant_boxes"][row["date"]]) * [w, h, w, h]).astype(int)
        plant, points, rank = plant_mask(predictor, rgb, box)
        cv2.imwrite(str(plants / f"{name}.png"), plant.astype(np.uint8) * 255)
        coarse = cv2.dilate(plant.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
        cv2.imwrite(str(masks / f"{name}.png"), np.maximum(board, coarse))
        overlay = rgb.copy()
        cv2.polylines(overlay, [polygon.astype(np.int32)], True, (60, 160, 255), 3)
        overlay[plant] = (0.58 * rgb[plant] + 0.42 * np.array([40, 235, 75])).astype(np.uint8)
        cv2.imwrite(str(overlays / f"{name}.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        x0, y0, x1, y1 = box
        focus = gray[y0:y1, x0:x1]
        records.append({
            "view_id": row["view_id"], "source": row["rgb_path"], "image": name,
            "split": row["split"], "azimuth_deg": row["relative_azimuth_deg"],
            "original_width": original_w, "original_height": original_h, "width": w, "height": h,
            "resize_sx": w / original_w, "resize_sy": h / original_h, "crop_x": 0, "crop_y": 0,
            "focus_laplacian_variance": round(cv2.Laplacian(focus, cv2.CV_64F).var(), 5),
            "dark_fraction": round(float((focus < 12).mean()), 6),
            "clipped_fraction": round(float((focus > 248).mean()), 6),
            "plant_pixels": int(plant.sum()), "mask_flag": "inspect_empty_or_tiny" if plant.sum() < 150 else "candidate",
            "box_prompts": 1, "automatic_point_prompts": len(points), "manual_point_prompts": 0,
            "point_xy_resized": json.dumps(points, default=int),
            "box_xyxy_resized": json.dumps(box.tolist()), "selection_rank": round(rank, 6),
            "seconds": round(time.monotonic() - begin, 3),
            "occlusion_review": "visual_review_required",
        })
        tile = Image.fromarray(overlay)
        tile.thumbnail((242, 164))
        panels.append((tile, f"{name} {row['split']}"))
        print(output.name, name, row["split"], int(plant.sum()), records[-1]["seconds"], flush=True)
    with (output / "quality.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    sheet = Image.new("RGB", (5 * 250, ((len(panels) + 4) // 5) * 183), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (tile, label) in enumerate(panels):
        x, y = i % 5 * 250, i // 5 * 183
        sheet.paste(tile, (x, y))
        draw.text((x, y + 165), label, fill="black")
    sheet.save(output / "contact_sheet.jpg", quality=88)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--date", action="append")
    parser.add_argument("--config", type=Path, default=EXP / "configs/phase2_bfs_pilot.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    with (EXP / config["stage07"]).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cv2.setNumThreads(2)
    predictor = SAM2ImagePredictor(build_sam2(
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        str(SAM / "模型权重/sam2.1_hiera_small.pt"), device=device, apply_postprocessing=False,
    ))
    with torch.inference_mode():
        for date in args.date or config["dates"]:
            chosen = [r for r in rows if r["plant"] == "BFS" and r["date"] == date and r["split"] in {"modeling", "holdout"}]
            chosen.sort(key=lambda r: int(r["capture_order"]))
            process(args.output / f"BFS_{date}", chosen, config, predictor)


if __name__ == "__main__":
    main()
