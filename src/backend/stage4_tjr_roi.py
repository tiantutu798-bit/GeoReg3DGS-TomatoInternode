"""逐期检查共享 B2 检查点的 ROI 独立参数和 Adam 零外漂移。"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from stage4_tjr_backend import to_mps
from stage4_tjr_isolation import audit
from stage4_tjr_losses import LocalParameters, image_loss, project
from stage4_tjr_protocol import LOG, protocol, stage_path, write_json


def sha_bytes(value):
    import hashlib

    return hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()


def select_roi(means, points, radius):
    inside = np.zeros(len(means), dtype=bool)
    for point in points:
        inside |= ((means-point)**2).sum(axis=1) <= radius**2
    return np.flatnonzero(inside)


def image_region(camera, k, centers, radius, h, w):
    projected, depths = project(centers, camera, k)
    radii = radius * torch.max(k[0,0],k[1,1]) / (depths-radius).clamp_min(1.)
    x = torch.arange(w, device="mps")[None,:]
    y = torch.arange(h, device="mps")[:,None]
    area = torch.zeros((h,w), dtype=torch.bool, device="mps")
    for point, pixel_radius in zip(projected, radii):
        area |= ((x-point[0])**2 + (y-point[1])**2) <= pixel_radius.square()
    return area


def verify(day, rows, data, spec):
    started = time.monotonic()
    checkpoint = torch.load(Path(data["checkpoint"]).resolve(), map_location="cpu", weights_only=True)
    source = checkpoint["params"]
    center = np.array(checkpoint["center_mm"])
    links = [x for x in rows if x["persistent_id"] and x["max_link_margin"] >= spec["identity"]["link_margin_min"]]
    points = np.array([row["xyz_mm"] for row in links]) - center
    roi = select_roi(source["means"].numpy(), points, spec["roi_radius_mm"])
    outside = torch.from_numpy(np.setdiff1d(np.arange(len(source["means"])), roi))
    if not len(roi) or not len(outside):
        raise ValueError(f"日期缺少 ROI 内外对照：{day}")
    model = LocalParameters(source, roi, spec)
    before = {k:sha_bytes(v.index_select(0,outside)) for k,v in source.items()}
    momentum_nonzero = {}
    for key, adam in zip(source, checkpoint["optimizer"]["state"].values()):
        momentum_nonzero[key] = int(adam["exp_avg"].index_select(0,outside).count_nonzero())
    view_path = data["views"][0]
    with np.load(view_path) as table:
        rgb = to_mps(table["rgb"])/255.
        mask, depth, view, k = [to_mps(table[key]) for key in ("mask","z_mm","view","intrinsics")]
    h, w = mask.shape
    support = image_region(view, k, to_mps(points), spec["roi_radius_mm"], h, w)
    loss, parts = image_loss(model.full(), view, k, rgb, mask, depth, support, model.indices, spec["weights"])
    model.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(model.local.values()), spec["gradient_clip"], error_if_nonfinite=True)
    model.optimizer.step()
    torch.mps.synchronize()
    converted = model.full()
    hashes = {key:sha_bytes(value.detach().cpu().index_select(0,outside)) for key,value in converted.items()}
    changes = {key:int((value.detach().cpu() != source[key].index_select(0, model.indices.cpu())).count_nonzero())
               for key,value in model.local.items()}
    passed = hashes==before and sum(changes.values())>0 and sum(momentum_nonzero.values())>0
    return dict(date=day, image=Path(view_path).stem, total_gaussians=len(source["means"]), inside_roi=len(roi),
                outside_roi=len(outside), trainable_parameters=sum(t.numel() for t in model.local.values()),
                roi_indices=roi.tolist(), roi_prediction_nodes=[row["node"] for row in links],
                outside_before=before, outside_after=hashes, original_adam_outside_nonzero_momentum=momentum_nonzero,
                inside_nonzero_changes=changes, outside_byte_identical=hashes==before,
                image_loss=float(loss.detach().cpu()), image_loss_components={k:float(v.detach().cpu()) for k,v in parts.items()},
                active_pixels=int(support.sum().cpu()), elapsed_seconds=time.monotonic()-started, passed=passed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dates", nargs="+")
    p.add_argument("--label", required=True)
    args = p.parse_args()
    manifest = json.loads((LOG / "training_inputs.json").read_text())
    finish = audit(manifest["files"], stage_path(22) / f"opened_roi_{args.label}.json")
    try:
        spec = protocol()
        observations = json.loads((stage_path(23) / "observations_full.json").read_text())["dates"]
        all_days = []
        for day in args.dates:
            result = verify(day, observations[day], manifest["scans"][day], spec)
            all_days.append(result)
            print(day, result["inside_roi"], result["outside_roi"], result["passed"], flush=True)
            if not result["passed"]:
                raise RuntimeError(f"ROI冻结验收失败：{day}")
        write_json(stage_path(22) / f"roi_freeze_{args.label}.json", all_days)
    finally:
        finish()


if __name__ == "__main__":
    main()
