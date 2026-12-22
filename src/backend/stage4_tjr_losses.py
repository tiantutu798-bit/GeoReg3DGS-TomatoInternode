"""TJR 的局部成像与交汇损失。"""

from importlib import import_module

import torch
from torch.nn import functional as F

render = import_module("13_bfs_gaussians").render


def project(point, camera, intrinsics):
    camera_point = point @ camera[:3, :3].T + camera[:3, 3]
    homogeneous = camera_point @ intrinsics.T
    return homogeneous[..., :2] / camera_point[..., 2:3].clamp_min(1.), camera_point[..., 2]


class LocalParameters:
    """分离 ROI 参数和新 Adam 状态，整株重渲染仍保留 ROI 外遮挡。"""

    def __init__(self, source, indices, config):
        self.base = {key: value.detach().to("mps") for key, value in source.items()}
        self.indices = torch.as_tensor(indices, dtype=torch.long, device="mps")
        self.local = {key: torch.nn.Parameter(value.index_select(0, self.indices))
                      for key, value in self.base.items()}
        self.optimizer = torch.optim.Adam([dict(params=[value], lr=config["learning_rates"][key])
                                           for key, value in self.local.items()])

    def full(self):
        return {key: value.index_copy(0, self.indices, self.local[key]) for key, value in self.base.items()}


def image_loss(params, view, intrinsic, rgb, mask, mvs_depth, roi_pixels, roi_indices, weights):
    h, w = mask.shape
    prediction, alpha, scales = render(params, view, intrinsic, w, h, "b2")
    support = roi_pixels.to(rgb.dtype)
    rgb_weight = support * (1 + 7 * mask)
    rgb_error = (prediction[..., :3] - rgb * mask[..., None]).abs().mean(-1)
    color = (rgb_error * rgb_weight).sum() / rgb_weight.sum().clamp_min(1)
    foreground = ((alpha-mask).abs()*support).sum() / support.sum().clamp_min(1)
    valid = (mvs_depth > 0) & (alpha.detach() > .20) & roi_pixels
    depth = (F.smooth_l1_loss(prediction[..., 3], mvs_depth, beta=2., reduction="none") * valid).sum()
    depth = depth / valid.sum().clamp_min(1)
    scales = scales.index_select(0, roi_indices)
    scale = (F.relu(scales.min(dim=1).values-.95).square().mean()
             + .20 * F.relu(scales.max(dim=1).values-3.).square().mean())
    loss = weights["img"] * color + weights["alpha"] * foreground + weights["mvs"] * depth + weights["scale"] * scale
    return loss, dict(rgb=color, alpha=foreground, mvs=depth, scale=scale)


def weighted_mean(points, indices, weight):
    points = points.index_select(0, indices)
    return (points * weight[:, None]).sum(0) / weight.sum().clamp_min(1e-8)


def junction(local_means, branch):
    """茎轴及叶柄方向可微，分支支持索引在共享检查点处确定。"""
    centroids = {key: weighted_mean(local_means, *branch[key])
                 for key in ("stem_lower", "stem_upper", "petiole_near", "petiole_far")}
    lower, upper = centroids["stem_lower"], centroids["stem_upper"]
    near, far = centroids["petiole_near"], centroids["petiole_far"]
    stem_axis = F.normalize(upper-lower, dim=0)
    petiole_direction = F.normalize(far-near, dim=0)
    center = (upper + lower) / 2
    base = near - branch["back_projection_mm"]*petiole_direction
    seed = branch["seed"]
    radial = branch["outward"] - torch.dot(branch["outward"], stem_axis)*stem_axis
    stem_foot = center + torch.dot(seed-center, stem_axis)*stem_axis
    attachment = stem_foot + branch["radius_mm"]*F.normalize(radial, dim=0)
    node = center + torch.dot(attachment-center, stem_axis)*stem_axis
    return base, attachment, node


def junction_loss(base, attachment):
    return (base-attachment).norm()


def competition_loss(base, attachment, negative_attachments, confidence, visible_fraction, margin):
    positive = (base-attachment).norm()
    negative = (base[None]-negative_attachments).norm(dim=1).min()
    return confidence * visible_fraction * F.relu(margin + positive - negative)


def multiview_loss(attachment, observations, predict):
    """同日 ridge 回投与 RGB+ED 期望深度均参与梯度。"""
    residuals = []
    for obs in observations:
        camera, intrinsics = obs["camera"], obs["intrinsics"]
        pixel, depth = project(attachment, camera, intrinsics)
        target = obs["pixel"]
        color_depth, _, _ = predict(obs)
        h, w = color_depth.shape[:2]
        grid = (target / target.new_tensor([w-1, h-1])*2 - 1).view(1, 1, 1, 2)
        model_depth = F.grid_sample(color_depth[...,3][None,None], grid, align_corners=True).reshape(())
        uv_mm = (pixel - target) * depth / intrinsics[0,0]
        depth_residual = F.smooth_l1_loss(depth, model_depth, beta=1.)
        if obs["mvs_depth_mm"] is not None:
            depth_residual = (depth_residual + F.smooth_l1_loss(model_depth, obs["mvs_depth_mm"], beta=1.)) / 2
        residuals.append(uv_mm.norm() + depth_residual)
    if not residuals:
        raise ValueError("多视损失没有有效的当日观测")
    return torch.stack(residuals).mean()
