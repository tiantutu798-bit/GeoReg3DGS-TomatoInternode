"""重放 B2 共享检查点的 modeling 视图，保留渲染及逐期像素误差。"""

import argparse
from importlib import import_module
import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
import torch

from stage4_tjr_preflight import B2_RUN, DAYS, ROOT, digest, project_path
from stage4_tjr_protocol import LOG, protocol, stage_path, write_json

render = import_module("13_bfs_gaussians").render
BASE_METRIC = ROOT / "results/12/20261203_bfs_phase2_full11_v7"
EARLY_METRIC = ROOT / "results/12/20261202_bfs_automatic_metric"


def tag(day):
    return f"BFS_2025-{day}"


def source(day):
    run = project_path(B2_RUN / tag(day) / "fit2600")
    old = (run / "checkpoint.pt").is_symlink()
    return run, project_path((EARLY_METRIC if old else BASE_METRIC) / tag(day))


def to_mps(value):
    return torch.as_tensor(value, device="mps", dtype=torch.float32)


def statistics(chunks):
    values = np.concatenate(chunks)
    q = np.percentile(values, [50, 95, 99, 100])
    return dict(count=len(values), p50=float(q[0]), p95=float(q[1]), p99=float(q[2]), max=float(q[3]))


def replay(day, gate, expected_hash):
    started = time.monotonic()
    run, metric = source(day)
    path = project_path(run / "checkpoint.pt")
    if digest(path) != expected_hash:
        raise ValueError(f"共享检查点哈希变化：{day}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    with np.load(project_path(metric / "initialization.npz")) as initialization:
        np.testing.assert_allclose(initialization["center_mm"], checkpoint["center_mm"], atol=1e-7, rtol=0)
    params = {key: value.to("mps") for key, value in checkpoint["params"].items()}
    output = stage_path(22) / tag(day) / "replay"
    target = output / "modeling_renders"
    target.mkdir(parents=True, exist_ok=False)
    diffs = {key: [] for key in ("alpha", "depth_all", "depth_at_alpha_50", "depth_union_alpha_01")}
    renders = [project_path(p) for p in sorted((run / "modeling_renders").glob("*.npz"))]
    views = [project_path(p) for p in sorted((metric / "training_views").glob("*.npz"))]
    if not renders or [p.name for p in renders] != [p.name for p in views]:
        raise ValueError(f"原始 modeling 渲染与相机文件不对应：{day}")
    view_stats = []
    peak_mps_bytes = 0
    with torch.no_grad():
        for image, view_path in zip(renders, views):
            with np.load(image) as recorded, np.load(view_path) as data:
                h, w = data["mask"].shape
                pred, alpha, _ = render(params, to_mps(data["view"]), to_mps(data["intrinsics"]), w, h, "b2")
                z = pred[..., 3].cpu().numpy()
                a = alpha.cpu().numpy()
                if not np.isfinite(a).all() or not np.isfinite(z).all():
                    raise ValueError(f"重放出现非有限值：{day} {image.name}")
                ref_a = recorded["alpha"]
                difference = np.abs(z - recorded["z_mm"])
                pair = np.maximum(a, ref_a)
                alpha_error = np.abs(a - ref_a)
                diffs["alpha"].append(alpha_error.ravel())
                diffs["depth_all"].append(difference.ravel())
                diffs["depth_at_alpha_50"].append(difference[ref_a >= .5])
                diffs["depth_union_alpha_01"].append(difference[pair >= .01])
                view_stats.append(dict(image=image.name, height=h, width=w, max_alpha_error=float(alpha_error.max()),
                                       max_depth_error_mm=float(difference.max())))
                np.savez_compressed(target / image.name, alpha=a, z_mm=z, rgb=pred[..., :3].cpu().numpy().astype(np.float16))
                peak_mps_bytes = max(peak_mps_bytes, torch.mps.driver_allocated_memory())
    for name in ("summary.json", "holdout_metrics.csv", "modeling_monitor.csv"):
        (output / name).symlink_to(project_path(run / name).resolve())
    errors = {key: statistics(value) for key, value in diffs.items()}
    passed = (errors["alpha"]["max"] <= gate["max_alpha_error"]
              and errors["depth_at_alpha_50"]["max"] <= gate["max_depth_mm_at_alpha_50"]
              and errors["depth_union_alpha_01"]["max"] <= gate["max_depth_mm_union_alpha_01"])
    report = dict(date=day, metric_camera_source=str(metric.relative_to(ROOT)), checkpoint_sha256=expected_hash,
                  device="mps", render_operator="scripts/13_bfs_gaussians.py:render → gsplat.rasterization RGB+ED",
                  modeling_views=len(renders), errors=errors, by_view=view_stats, passed=passed,
                  resource=dict(wall_seconds=time.monotonic()-started, peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                sampled_peak_mps_driver_bytes=peak_mps_bytes,
                                swap_end=subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True).strip()))
    write_json(output.parent / "render_replay.json", report)
    print(day, len(renders), errors, passed, flush=True)
    if not passed:
        raise RuntimeError(f"重载误差超出预注册阈值：{day}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dates", nargs="*", choices=DAYS)
    args = parser.parse_args()
    gate = protocol()["gates"]["G4-a"]
    verified = json.loads((LOG / "preflight_recheck.json").read_text())
    if not verified["backend"]["mps_tensor_probe_passed"] or not torch.backends.mps.is_available():
        raise RuntimeError("MPS 未通过启动复核")
    expected = {row["date"]: row["sha256"] for row in verified["checkpoints"]}
    for day in args.dates:
        replay(day, gate, expected[day])


if __name__ == "__main__":
    main()
