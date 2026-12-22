"""Propagate a controlled adjacent-node prior through frozen v2.6 training and PCC."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from stage4_tjr_losses import project, render
from stage4_tjr_v1_1_gate25 import branch
from stage4_tjr_v2_2_losses import axial_projection
from stage4_tjr_v2_6_train import train
from stage5_pcc_bfs_preflight import ROOT, digest
from stage5_pcc_tjr_render_probe import tensor


def camera_views():
    target = np.array([0., 0., 13.])
    for theta in np.linspace(0., 2*np.pi, 6, endpoint=False):
        ctr = target + 65*np.array([np.cos(theta), np.sin(theta), .12])
        forward = (target-ctr)/np.linalg.norm(target-ctr)
        right = np.cross(forward, [0.,0.,1.])
        right /= np.linalg.norm(right)
        matrix = np.eye(4)
        matrix[:3, :3] = [right, np.cross(forward, right), forward]
        matrix[:3, 3] = -matrix[:3, :3] @ ctr
        yield matrix


def plant(z_node, rng):
    theta, height = np.meshgrid(np.linspace(0., 2*np.pi, 16, endpoint=False), np.linspace(0., 29., 62))
    stem = np.stack((1.2*np.cos(theta), 1.2*np.sin(theta), height), axis=-1).reshape(-1, 3)
    clusters = [stem]
    for z in (z_node-3., z_node, z_node+3.):
        along = np.linspace(1.2, 5.2, 14)
        axis = np.c_[along, np.zeros_like(along), z+.40*(along-1.2)]
        clusters.append(np.repeat(axis, 4, axis=0) + rng.normal(0., .09, (56, 3)))
    return np.vstack(clusters)


def parameters(xyz):
    size = len(xyz)
    return dict(means=tensor(xyz), colors=tensor(np.tile([-.6, 1., -.6], (size, 1))),
                quats=tensor(np.tile([1., 0., 0., 0.], (size, 1))),
                log_scales=tensor(np.full((size, 3), np.log(.48))), logits=tensor(np.full(size, .7)))


def observations(params, folder, prefix):
    intrinsic = np.array([[125.,0.,32.],[0.,125.,32.],[0.,0.,1.]])
    paths = []
    marks = []
    for i, camera in enumerate(camera_views()):
        with torch.no_grad():
            rgbd, alpha, _ = render(params, tensor(camera), tensor(intrinsic), 64, 64, "b2")
        value, opaque = rgbd.cpu().numpy(), alpha.cpu().numpy()
        path = folder / f"{prefix}_view_{i}.npz"
        np.savez_compressed(path, rgb=np.rint(value[..., :3].clip(0., 1.)*255.).astype(np.uint8),
                           mask=(opaque > .30), z_mm=np.where(opaque>.3, value[...,3], 0.),
                           intrinsics=intrinsic, view=camera, alpha=opaque)
        paths.append(path)
        marks.append((camera, intrinsic))
    return paths, marks


def row(z, paths, matrices, competition):
    observations_list = []
    for path, (camera, intrinsic) in zip(paths, matrices):
        u, depth = project(tensor([1.2,0.,z]), tensor(camera), tensor(intrinsic))
        observations_list.append(dict(image=path.stem, pixel=u.cpu().tolist(), mvs_depth_mm=float(depth.cpu())))
    return dict(xyz_mm=[0.,0.,z], axis_xyz_mm=[[0.,0.,z-3.],[0.,0.,z+3.]], petiole_azimuth_deg=0.,
                stem_radius_mm=1.2, petiole_slope=.4, observations=observations_list,
                competition=[dict(node=name) for name in competition])


def save(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = ROOT / "configs/stage4_tjr_v2_6_acceptance.json"
    source_manifest = ROOT / "results/27/20261206_stage4_tjr_bfs_v2_6_g4c_fix/final_sha256.json"
    sealed = json.loads(source_manifest.read_bytes())["files"]
    code = "scripts/stage4_tjr_v2_6_train.py"
    if digest(ROOT / code) != sealed[code]:
        raise ValueError("v2.6 trainer hash mismatch")
    cfg = json.loads(config.read_bytes())
    seed = cfg["execution"]["primary_seed"]
    day = "06-20"
    expected = 14.
    initial = expected+.48
    truth_xyz = plant(expected, np.random.default_rng(326061))
    source_xyz = plant(initial, np.random.default_rng(326061))
    truth = parameters(truth_xyz)
    checkpoint = out / "synthetic_init.pt"
    shared = {key: value.cpu() for key, value in parameters(source_xyz).items()}
    torch.save(dict(params=shared, steps=0, center_mm=[0.,0.,0.]), checkpoint)
    path, matrices = observations(truth, out, "synthetic_target")
    rows = dict(target=row(initial, path, matrices, ["near_lower", "near_upper"]),
                near_lower=row(initial-3., path, matrices, []),
                near_upper=row(initial+3., path, matrices, []))
    indices = np.flatnonzero(np.linalg.norm(source_xyz-[0.,0.,initial], axis=1) <= cfg["roi_radius_mm"]).tolist()
    synthetic = dict(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint), roi_indices=indices,
                     roi_centers=[[0.,0.,initial]], roi_nodes=["target"], views=list(map(str,path)),
                     rows=rows, height_sign=1)
    results = []
    for arm, partner_z in (("same_identity", expected), ("same_branch_neighbor", expected+3.)):
        arm_out = out / arm
        arm_out.mkdir()
        prior = dict(terms=[dict(enabled=True, window="synthetic_adjacent_date", scale=1.,
                                 prior=dict(z=partner_z, az=None))])
        item = dict(node="target", priority=True, weight=1., prior=prior)
        train("T3", seed, day, dict(scans={day: synthetic}, plans={day: {"T3":[item]}}), cfg, arm_out)
        state = torch.load(arm_out / "checkpoint.pt", map_location="cpu", weights_only=True)
        model = {name: tensor(value.numpy()) for name, value in state["params"].items()}
        neighborhood, _ = branch(rows["target"], source_xyz, np.zeros(3))
        junction = axial_projection(model["means"], neighborhood).detach().cpu().numpy()
        paths, _ = observations(model, arm_out, "trained_render")
        results.append(dict(arm=arm, frozen_tjr_group="T3", partner_height_mm=partner_z,
                            junction_mm=junction.tolist(), axial_junction_error_mm=float(junction[2]-expected),
                            full_junction_error_mm=float(np.linalg.norm(junction-[0.,0.,expected])),
                            training_summary_sha256=digest(arm_out / "summary.json"),
                            render_sha256={p.name: digest(p) for p in paths}))
    save(out / "synthetic_tjr_development.json", dict(
        scope="controlled_adjacent_identity_prior_on_known_3d_gaussian_fixture",
        true_junction_mm=[0.,0.,expected], fixed_seed=seed, training_steps=cfg["finetune_steps"],
        spec_sha256=digest(config), frozen_trainer_sha256=sealed[code], trials=results))


if __name__ == "__main__":
    main()
