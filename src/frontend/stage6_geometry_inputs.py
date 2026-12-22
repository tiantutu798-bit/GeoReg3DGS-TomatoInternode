"""Verify per-scan RGB inputs and dispatch the original mask and fixed-map SfM kernels."""
import argparse
import csv
from datetime import date
from importlib import import_module
import math
from pathlib import Path
from stat import S_IMODE

from stage6_preflight import BATCH, ROOT, VIEW_LEDGER, digest, read_json

PROTOCOL = ROOT / 'configs/stage6_lopo_protocol_v1.json'
RULES = ROOT / 'configs/stage6_mask_prompts_v1.json'
PLANTS = ('BFS', 'BBH', 'CH')
PREDICTION_ROLES = ('modeling', 'holdout')


def unit_sequence(coords, n):
    return (isinstance(coords, list) and len(coords) == n and
            all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in coords))


def validate_prompt(prompt):
    box, polygon = prompt['plant_box'], prompt['board_polygon']
    if not unit_sequence(box, 4) or box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError('Invalid normalized plant box')
    if len(polygon) < 3 or not all(unit_sequence(point, 2) for point in polygon):
        raise ValueError('Invalid normalized board polygon')


def modeling_and_holdout(rows, plant, day, dataset):
    selected = [row for row in rows if row['plant'] == plant and row['date'] == day
                and row['split'] in PREDICTION_ROLES]
    if not selected or {row['split'] for row in selected} != set(PREDICTION_ROLES):
        raise ValueError('The frozen modeling or holdout set is missing')
    names = set()
    dataset = dataset.resolve()
    for row in selected:
        source = (dataset.parent / row['rgb_path']).resolve(strict=True)
        if not source.is_relative_to(dataset) or source.suffix.lower() not in ('.jpg', '.jpeg'):
            raise ValueError('RGB input escaped the approved image corpus')
        if source.name in names or not source.is_file():
            raise ValueError('Missing RGB file or repeated image basename')
        names.add(source.name)
        azimuth = float(row['relative_azimuth_deg'])
        if not math.isfinite(azimuth):
            raise ValueError('Missing frozen azimuth')
    return sorted(selected, key=lambda row: int(row['capture_order']))


def checked_protocol(plant):
    if not PROTOCOL.is_file() or S_IMODE(PROTOCOL.stat().st_mode) != 0o444:
        raise RuntimeError('The formal stage-six protocol has not been signed')
    protocol = read_json(PROTOCOL)
    if protocol.get('status') != 'signed' or protocol.get('geometry_inputs') != {
        'view_sha256': digest(VIEW_LEDGER), 'prompt_config_sha256': digest(RULES),
        'entry_sha256': digest(Path(__file__)),
    }:
        raise RuntimeError('The signed geometry input or code hash does not match')
    if plant != 'BFS':
        replay_path = ROOT / protocol['bfs_regression_path']
        replay = read_json(replay_path)
        if (S_IMODE(replay_path.stat().st_mode) != 0o444 or replay.get('status') != 'passed' or
                replay.get('protocol_sha256') != digest(PROTOCOL) or replay.get('plant') != 'BFS'):
            raise RuntimeError('New-plant input remains closed pending the signed BFS regression gate')


def run(args):
    plant, day = args.plant, args.date.isoformat()
    checked_protocol(plant)
    scan = f'{plant}_{day}'
    run_name = f'{BATCH[:8]}_stage6_lopo_stage6_cache_{plant}'
    with (ROOT / VIEW_LEDGER).open(encoding='utf-8-sig', newline='') as stream:
        views = modeling_and_holdout(csv.DictReader(stream), plant, day, ROOT.parent / 'TomatoPGT数据集')
    masks = ROOT / 'results' / '08' / run_name / scan
    if args.action == 'masks':
        settings = read_json(RULES)
        prompt = settings['scans'][scan]
        validate_prompt(prompt)
        if masks.exists():
            raise FileExistsError(masks)
        kernel = import_module('08_bfs_masks')
        kernel.cv2.setNumThreads(2)
        device = 'mps' if kernel.torch.backends.mps.is_available() else 'cpu'
        predictor = kernel.SAM2ImagePredictor(kernel.build_sam2(
            'configs/sam2.1/sam2.1_hiera_s.yaml',
            str(kernel.SAM / '模型权重/sam2.1_hiera_small.pt'),
            device=device, apply_postprocessing=False,
        ))
        config = {'image_long_edge': settings['image_long_edge'],
                  'board_polygons': {day: prompt['board_polygon']}, 'plant_boxes': {day: prompt['plant_box']}}
        with kernel.torch.inference_mode():
            kernel.process(masks, views, config, predictor)
    else:
        with (masks / 'quality.csv').open(newline='', encoding='utf-8') as stream:
            produced = [(r['source'], r['split']) for r in csv.DictReader(stream)]
        expected = [(r['rgb_path'], r['split']) for r in views]
        if produced != expected:
            raise RuntimeError('Mask manifest differs from the frozen RGB split')
        kernel = import_module('09_bfs_sfm')
        kernel.execute(masks, ROOT / 'results' / '09' / run_name / scan, threads=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('masks', 'sfm'))
    parser.add_argument('plant', choices=PLANTS)
    parser.add_argument('date', type=date.fromisoformat)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
