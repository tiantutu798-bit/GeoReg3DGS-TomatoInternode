"""Diagnose ED finite differences with CPU float64 and explicit tile/order handling."""
import math

import numpy as np
import torch
from gsplat import rasterization
from gsplat.cuda._torch_impl import _fully_fused_projection, _quat_scale_to_covar_preci
from torch.nn import functional as F

from stage4_tjr_protocol import write_json
from stage4_tjr_v1_1_gate25 import Memory
from stage4_tjr_v1_2a_gate25 import cpu_branch
from stage4_tjr_losses import junction, project
from stage4_tjr_v2_6_gate import trial_module
from stage4_tjr_v2_6_protocol import acceptance, configure, isolation, load, stage


def metadata(trial, observation):
    parameters = trial.model.full()
    camera, intrinsics = observation["camera"], observation["intrinsics"]
    prediction, _, meta = rasterization(
        parameters["means"], F.normalize(parameters["quats"], dim=1),
        parameters["log_scales"].clamp(-3., 2.2).exp(), parameters["logits"].sigmoid(),
        parameters["colors"].sigmoid(), camera[None], intrinsics[None], 32, 32,
        near_plane=1., far_plane=1000., packed=False, render_mode="RGB+ED")
    return prediction[0, ..., 3].cpu().double(), meta


def pixels(observation, meta):
    u, v = (min(max(float(value), 0.), 30.999) for value in observation["pixel_uv"])
    x0, y0 = math.floor(u), math.floor(v)
    du, dv = u - x0, v - y0
    ids = meta["flatten_ids"].cpu().long()
    bounds = [*meta["isect_offsets"].reshape(-1).cpu().tolist(), len(ids)]
    size, width = meta["tile_size"], meta["tile_width"]
    for x, y, weight in ((x0, y0, (1-du)*(1-dv)), (x0+1, y0, du*(1-dv)),
                         (x0, y0+1, (1-du)*dv), (x0+1, y0+1, du*dv)):
        tile = (y // size) * width + x // size
        yield x, y, weight, ids[bounds[tile]:bounds[tile+1]]


def cpu_expected(means, covariance, opacity, camera, intrinsic, samples):
    _, xy, z, conic, _ = _fully_fused_projection(
        means, covariance, camera[None], intrinsic[None], 32, 32, near_plane=1., far_plane=1000.)
    result = 0.
    for x, y, weight, ids in samples:
        dx, dy = (xy[0, ids] - xy.new_tensor([x+.5, y+.5])).unbind(-1)
        a, b, c = conic[0, ids].unbind(-1)
        sigma = .5 * (a * dx.square() + c * dy.square()) + b * dx * dy
        alpha = (opacity[ids] * (-sigma).exp()).clamp(max=.99)
        trans = torch.cat([alpha.new_ones(1), 1.-alpha]).cumprod(0)[:-1]
        contribution = alpha * trans
        result += weight * ((contribution * z[0, ids]).sum() / contribution.sum().clamp(min=1e-10)).item()
    return result


def compare(trial, spec):
    from stage4_tjr_v2_1_losses import depth_sample

    theta = trial.model.local["means"]
    initial = theta.detach().clone()
    energy = trial.loss("mv", trial.model)
    gradient = torch.autograd.grad(energy, theta)[0]
    full = trial.model.full()
    ids = trial.model.indices.cpu()
    whole = full["means"].detach().cpu().double()
    branch = cpu_branch(trial.branch)
    quats = F.normalize(full["quats"].detach().cpu().double(), dim=1)
    scales = full["log_scales"].detach().cpu().double().clamp(-3., 2.2).exp()
    cov, _ = _quat_scale_to_covar_preci(quats, scales, compute_covar=True, compute_preci=False)
    opacity = full["logits"].detach().cpu().double().sigmoid()
    observations = trial.obs

    with torch.no_grad():
        native = [metadata(trial, observation) for observation in observations]
    locked = [list(pixels(obs, meta)) for obs, (_, meta) in zip(observations, native)]
    cameras = [(o["camera"].cpu().double(), o["intrinsics"].cpu().double()) for o in observations]

    def reference(local, sample_lists):
        means = whole.clone()
        means[ids] = local
        _, attachment, _ = junction(local, branch)
        values, expected_depths = [], []
        for sample_list, (camera, intrinsic), observation in zip(sample_lists, cameras, observations):
            _, depth = project(attachment, camera, intrinsic)
            expected = cpu_expected(means, cov, opacity, camera, intrinsic, sample_list)
            expected_depths.append(expected)
            value = F.smooth_l1_loss(depth, depth.new_tensor(expected), beta=1.).item()
            if observation["mvs_depth_mm"] is not None:
                value = .5 * (value + F.smooth_l1_loss(
                    depth.new_tensor(expected), observation["mvs_depth_mm"].cpu().double(), beta=1.).item())
            values.append(value)
        return float(np.mean(values)), expected_depths

    initial_cpu = initial.cpu().double()
    nominal, expected = reference(initial_cpu, locked)
    max_depth = max(abs(float(depth_sample(depth, obs["pixel_uv"]))-one)
                    for obs, (depth, _), one in zip(observations, native, expected))
    epsilon = spec["small_window"]["finite_difference_step_mm"]
    rng = np.random.default_rng(spec["seeds"][0])
    result = []
    for index, direction in enumerate(rng.normal(size=(spec["small_window"]["directions"], len(trial.active), 3))):
        v = np.zeros_like(trial.initial_means)
        v[trial.active] = direction / np.linalg.norm(direction)
        cpu = torch.from_numpy(v).double()
        device = torch.from_numpy(v).to(theta.device)
        unchanged = []
        unlocked = []
        altered_pixels = []
        for sign in (1, -1):
            perturbed = initial_cpu + sign * epsilon * cpu
            unchanged.append(reference(perturbed, locked)[0])
            with torch.no_grad():
                theta.copy_(initial + sign * epsilon * device)
                alternative = [list(pixels(obs, metadata(trial, obs)[1])) for obs in observations]
                theta.copy_(initial)
            altered_pixels.append(sum(not torch.equal(a[3], b[3]) for cached, current in zip(locked, alternative)
                                      for a, b in zip(cached, current)))
            unlocked.append(reference(perturbed, alternative)[0])
        autodiff = (gradient * device).sum().item()
        result.append(dict(direction=index, autograd=autodiff,
                           cpu64_fixed_tile_order_fd=(unchanged[0]-unchanged[1])/(2*epsilon),
                           cpu64_dynamic_tile_order_fd=(unlocked[0]-unlocked[1])/(2*epsilon),
                           changed_sample_pixel_routes=altered_pixels))
    return dict(directions=result, epsilon_mm=epsilon, nominal_cpu64_loss=nominal,
                nominal_mps_loss=energy.item(), nominal_depth_max_abs_mm=max_depth)


def main():
    torch.set_num_threads(1)
    configure()
    path = stage(25) / "gate_inputs.json"
    inputs = load(path)
    evidence = stage(25) / "depth_fd_diagnostic"
    evidence.mkdir()
    done = isolation.audit([path, *inputs["files"]], evidence / "opened.json")
    try:
        spec = acceptance()
        factory = trial_module().LossTrial
        results = {}
        for scan in inputs["scans"]:
            trial = factory(scan, spec, inputs["margin"], Memory())
            results[scan["date"]] = compare(trial, spec)
            print(scan["date"], results[scan["date"]], flush=True)
        write_json(evidence / "comparison.json", results)
    finally:
        done()


if __name__ == "__main__":
    main()
