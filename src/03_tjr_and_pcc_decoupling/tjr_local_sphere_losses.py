"""Deterministic serial expected-depth regularization for the v2.6 arms."""
import torch
from torch.nn import functional as F

from stage4_tjr_losses import project, render
from stage4_tjr_v2_1_losses import depth_sample


def serial_mv(attachment, observations, params, memory=None):
    values = []
    for obs in observations:
        camera, intrinsics = obs["camera"], obs["intrinsics"]
        _, depth = project(attachment, camera, intrinsics)
        prediction, _, _ = render(params, camera, intrinsics, 32, 32, "b2")
        expected = depth_sample(prediction[..., 3], obs["pixel_uv"])
        discrepancy = F.smooth_l1_loss(depth, expected, beta=1.)
        if obs["mvs_depth_mm"] is not None:
            discrepancy = .5 * (discrepancy + F.smooth_l1_loss(expected, obs["mvs_depth_mm"], beta=1.))
        values.append(discrepancy)
    if memory is not None:
        memory.poll_mps()
    return torch.stack(values).mean()
