"""Check the sealed v2.6 MPS render and axial losses on synthetic observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from stage4_tjr_losses import junction, project, render
from stage4_tjr_v1_1_gate25 import branch
from stage4_tjr_v2_3_losses import xday_loss
from stage4_tjr_v2_6_losses import serial_mv
from stage4_tjr_v2_2_losses import axial_projection
from stage5_pcc_bfs_preflight import ROOT, digest


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float32, device="mps")


def simulate(cameras, settings):
    # Four compact Gaussian groups align with the frozen TJR branch construction.
    rng = np.random.default_rng(32606)
    blobs = [[0, 0, 7], [0, 0, 11], [2.7, 0, 9.6], [4.7, 0, 10.4]]
    xyz = np.repeat(blobs, 16, axis=0) + rng.normal(0., .1, (64, 3))
    means = tensor(xyz).requires_grad_()
    params = dict(means=means, colors=tensor(np.zeros((64, 3))),
                  quats=tensor(np.tile([1., 0., 0., 0.], (64, 1))),
                  log_scales=tensor(np.full((64, 3), np.log(.42))),
                  logits=tensor(np.full(64, 1.)))
    points, _ = branch(dict(xyz_mm=[0.,0.,9.], axis_xyz_mm=[[0.,0.,5.],[0.,0.,13.]], petiole_azimuth_deg=0.,
                            stem_radius_mm=1.2, petiole_slope=.4), xyz, np.zeros(3))
    _, attachment, node = junction(means, points)
    calib = tensor([[36.,0.,16.],[0.,36.,16.],[0.,0.,1.]])
    obs = []
    metrics = []
    for camera in cameras:
        pixel, depth = project(attachment, camera, calib)
        picture, alpha, _ = render(params, camera, calib, 32, 32, "b2")
        u, v = np.rint(pixel.detach().cpu().numpy()).astype(int)
        metric = float(picture[v, u, 3].detach().cpu())
        metrics.append(dict(pred_depth_mm=metric, camera_attachment_depth_mm=float(depth.detach().cpu()),
                            alpha_at_pixel=float(alpha[v, u].detach().cpu()), pixel_uv=[int(u), int(v)]))
        obs.append(dict(camera=camera, intrinsics=calib, pixel_uv=pixel.detach().cpu().tolist(),
                        mvs_depth_mm=depth.detach()+.6))

    def gradient(loss):
        g = torch.autograd.grad(loss, means, retain_graph=True)[0]
        return dict(loss=float(loss.detach().cpu()), finite=bool(torch.isfinite(g).all().cpu()),
                    gradient_norm=float(g.norm().cpu()))

    rendered = gradient(serial_mv(attachment, obs, params))
    axis_mm = float(axial_projection(means, points)[2].detach().cpu())
    prior_results = {}
    for name, height in (("same_site", axis_mm), ("neighbor_plus_3mm", axis_mm+3.)):
        prior = dict(terms=[dict(enabled=True, scale=1., window="synthetic_pair", prior=dict(z=height, az=None))])
        prior_results[name] = gradient(xday_loss(means, points, node, prior, 1, 0., settings["identity"]))
    measurable = all(line["alpha_at_pixel"] > .20 and line["pred_depth_mm"] > 0. and
                     abs(line["pred_depth_mm"] - line["camera_attachment_depth_mm"]) <= 1.
                     for line in metrics)
    return dict(views=metrics, mps_depth_backprop=rendered, axial_perturbation=prior_results,
                metric_self_check_passed=measurable,
                gradient_self_check_passed=rendered["finite"] and rendered["gradient_norm"] > 1e-4
                and prior_results["neighbor_plus_3mm"]["finite"]
                and prior_results["neighbor_plus_3mm"]["gradient_norm"] > 1e-4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = ROOT / "configs/stage4_tjr_v2_6_acceptance.json"
    historic = ROOT / "results/27/20261206_stage4_tjr_bfs_v2_6_g4c_fix/final_sha256.json"
    files = json.loads(historic.read_bytes())["files"]
    selected = ["scripts/stage4_tjr_v2_6_losses.py", "scripts/stage4_tjr_v2_6_train.py",
                "scripts/stage4_tjr_v2_2_losses.py", "scripts/stage4_tjr_v2_3_losses.py",
                "scripts/stage4_tjr_losses.py", "scripts/13_bfs_gaussians.py"]
    proven = {name: digest(ROOT / name) for name in selected[:2]}
    dependencies = {name: digest(ROOT / name) for name in selected[2:]}
    if any(value != files.get(name) for name, value in proven.items()):
        raise ValueError("Frozen v2.6 render-code hashes disagree")
    settings = json.loads(spec.read_bytes())
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    torch.manual_seed(32606)
    first = torch.eye(4, dtype=torch.float32, device="mps")
    first[2, 3] = 36.
    angle = np.deg2rad(30.)
    second = tensor([[np.cos(angle), 0., np.sin(angle), -4.5], [0., 1., 0., 0.],
                     [-np.sin(angle), 0., np.cos(angle), 37.], [0., 0., 0., 1.]])
    value = simulate([first, second], settings)
    report = dict(scope="coordinate-to-MPS-two-camera-synthetic-technical-probe", training_runs=0,
                  seed=32606, settings_sha256=digest(spec), frozen_code_sha256=proven,
                  inherited_code_sha256_at_probe=dependencies,
                  torch_version=torch.__version__, **value)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(value))


if __name__ == "__main__":
    main()
