"""Deterministic single-camera supervision and separately gated cross-day losses."""

import math

import torch
from torch.nn import functional as F

from stage4_tjr_losses import project, render, weighted_mean


def depth_sample(depth, pixel_uv):
    u, v = (min(max(float(x), 0.), 30.999) for x in pixel_uv)
    u0, v0 = math.floor(u), math.floor(v)
    du, dv = u-u0, v-v0
    return ((1-du)*(1-dv)*depth[v0,u0] + du*(1-dv)*depth[v0,u0+1]
            + (1-du)*dv*depth[v0+1,u0] + du*dv*depth[v0+1,u0+1])


def serial_mv(attachment, observations, params, memory=None):
    values = []
    for obs in observations:
        camera, intrinsics, target = (obs[k] for k in ("camera","intrinsics","pixel"))
        uv, depth = project(attachment, camera, intrinsics)
        prediction, _, _ = render(params, camera, intrinsics, 32, 32, "b2")
        expected = depth_sample(prediction[...,3], obs["pixel_uv"])
        uv_mm = (uv-target)*depth/intrinsics[0,0]
        discrepancy = F.smooth_l1_loss(depth, expected, beta=1.)
        if obs["mvs_depth_mm"] is not None:
            discrepancy = .5*(discrepancy+F.smooth_l1_loss(expected,obs["mvs_depth_mm"],beta=1.))
        values.append(uv_mm.norm()+discrepancy)
    if memory is not None:
        memory.poll_mps()
    return torch.stack(values).mean()


def horizontal_direction(means, branch):
    a, b = (weighted_mean(means,*branch[key]) for key in ("petiole_near","petiole_far"))
    return F.normalize((b-a)[:2], dim=0)


def xday_loss(means, branch, node, prior, height_sign, center_z, identity):
    az, z = None, None
    if prior.get("az") is not None:
        az = 1. - torch.dot(horizontal_direction(means,branch), means.new_tensor(prior["az"]))
    if prior.get("z") is not None:
        height = height_sign*(node[2]+center_z)
        excess = F.relu((height-prior["z"]).abs()-identity["z_deadzone_mm"])
        z = identity["z_component_weight"]*F.smooth_l1_loss(
            excess,torch.zeros_like(excess),beta=identity["z_huber_beta_mm"])
    values = [value for value in (az,z) if value is not None]
    return sum(values) if values else None


def trust_loss(means, initial, support, radius):
    movement = torch.linalg.vector_norm(means-initial,dim=1)
    distance = torch.where(support,F.relu(movement-radius),movement)
    return distance.square().mean()
