"""Deterministic unit-scale registration and coherent point drift for the ITA pilot."""
from itertools import permutations, product

import numpy as np
from plyfile import PlyData
from scipy.linalg import solve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def read_cloud(path, multiplier=1.):
    vertices = PlyData.read(path)["vertex"]
    xyz = np.column_stack([vertices[k] for k in "xyz"]).astype(float) * multiplier
    return xyz[np.isfinite(xyz).all(axis=1)]


def voxel_sample(xyz, voxel, limit):
    grid = np.floor(xyz / voxel).astype(int)
    _, idx = np.unique(grid, axis=0, return_index=True)
    if len(idx) > limit:
        idx = idx[np.linspace(0, len(idx) - 1, limit, dtype=int)]
    return xyz[idx]


def rigid_fit(p, q):
    a, b = p.mean(axis=0), q.mean(axis=0)
    u, _, vt = np.linalg.svd((p - a).T @ (q - b))
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1] *= -1
    r = vt.T @ u.T
    return r, b - r @ a


def transform(xyz, rotation, translation):
    return np.asarray(xyz) @ np.asarray(rotation).T + np.asarray(translation)


def descriptors(xyz):
    tree = cKDTree(xyz)
    result = []
    for radius in (2.5, 5., 10.):
        for i, ids in enumerate(tree.query_ball_point(xyz, radius)):
            offsets = xyz[ids] - xyz[i]
            scat = np.cov(offsets.T, bias=True) if len(ids) >= 3 else np.zeros((3, 3))
            eigen = np.maximum(np.linalg.eigvalsh(scat), 0)
            rad = np.linalg.norm(offsets, axis=1)
            result.append(np.r_[eigen / max(eigen.sum(), .01),
                                .3 * np.mean(rad) / radius, .3 * np.linalg.norm(offsets.mean(axis=0)) / radius])
    return np.hstack(np.reshape(result, (3, len(xyz), 5)))


def distance_quality(p, q, r, t, dst_tree, threshold):
    mapped = transform(p, r, t)
    d = dst_tree.query(mapped)[0]
    reverse = cKDTree(mapped).query(q)[0]
    overlap = float(((d < threshold).mean() + (reverse < threshold).mean()) / 2)
    loss = float((np.minimum(d, threshold * 2).mean() +
                  np.minimum(reverse, threshold * 2).mean()) / 2)
    return loss - threshold * overlap, d, reverse


def register_rigid(src, dst, initial=None, iterations=1800, threshold=3.5):
    """Multiscale local covariance matches, three-point RANSAC and trimmed point ICP."""
    p, q = [voxel_sample(x, 1.35, 2600) for x in (src, dst)]
    if min(len(p), len(q)) < 6:
        raise ValueError("Insufficient surface points for registration")
    a, b = p.mean(0), q.mean(0)
    target_tree = cKDTree(q)
    fp, fq = descriptors(p), descriptors(q)
    feature_ids = cKDTree(fq).query(fp, k=4)[1]
    hypotheses = [(np.eye(3), b - a)]
    if initial is not None:
        hypotheses.insert(0, initial)
    sp, sq = [np.linalg.eigh(np.cov(x.T))[1] for x in (p, q)]
    for perm in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            r = (sq[:, perm] * signs) @ sp.T
            if np.linalg.det(r) > 0:
                hypotheses.append((r, b - r @ a))
    rng = np.random.default_rng(4513)
    # Cheap forward consensus screens hypotheses before symmetric refinement.
    sample = p[::max(1, len(p) // 360)]
    for _ in range(iterations):
        i = rng.choice(len(p), 3, replace=False)
        j = feature_ids[i, rng.integers(0, 4, 3)]
        dp, dq = cdist(p[i], p[i]), cdist(q[j], q[j])
        if dp.max() < 10 or np.max(np.abs(dp - dq)) > max(2., .13 * dp.max()):
            continue
        if np.linalg.norm(np.cross(p[i[1]] - p[i[0]], p[i[2]] - p[i[0]])) < 10:
            continue
        hypotheses.append(rigid_fit(p[i], q[j]))
    def forward(hypothesis):
        residual = target_tree.query(transform(sample, *hypothesis))[0]
        return float(np.minimum(residual, 2 * threshold).mean() - threshold * (residual < threshold).mean())

    seeds = sorted(hypotheses, key=forward)[:18]
    if initial is not None:
        seeds.append(initial)
    fits = []
    for r, t in seeds:
        for _ in range(32):
            mapped = transform(p, r, t)
            residual, ids = target_tree.query(mapped)
            keep = residual <= min(np.quantile(residual, .8), threshold * 2)
            if keep.sum() < 6:
                break
            rn, tn = rigid_fit(p[keep], q[ids[keep]])
            change = np.linalg.norm(tn - t) + np.linalg.norm(rn - r)
            r, t = rn, tn
            if change < 1e-4:
                break
        loss, d, reverse = distance_quality(p, q, r, t, target_tree, threshold)
        fits.append((loss, r, t, d, reverse))
    _, r, t, d, reverse = min(fits, key=lambda x: x[0])
    inliers = d < threshold
    return r, t, dict(scale=1., hypotheses=len(hypotheses), samples_source=len(p),
                      samples_target=len(q), median_forward_mm=float(np.median(d)),
                      median_reverse_mm=float(np.median(reverse)),
                      inlier_rmse_mm=float(np.sqrt(np.mean(d[inliers]**2))) if inliers.any() else None,
                      overlap_forward=float(inliers.mean()),
                      overlap_reverse=float((reverse < threshold).mean()),
                      inlier_threshold_mm=threshold, det_rotation=float(np.linalg.det(r)))


def local_cloud(xyz, nodes):
    tree = cKDTree(xyz)
    points = [node for node in nodes]
    for node in nodes:
        ids = tree.query_ball_point(node, 4.)
        if ids:
            points.extend(voxel_sample(xyz[ids], 1., 12))
    return np.asarray(points)


def coherent_drift(source, target, nodes, beta=12., regularization=4., outliers=.17):
    """Gaussian-kernel nonrigid CPD EM with explicit background/outlier mixture."""
    if min(len(source), len(target)) < 2:
        return nodes, {"iterations": 0, "status": "insufficient_local_support"}
    g = np.exp(-cdist(source, source, "sqeuclidean") / (2 * beta**2))
    kernel = np.exp(-cdist(nodes, source, "sqeuclidean") / (2 * beta**2))
    sigma = max(3., min(15., np.median(cKDTree(target).query(source)[0]) + 3))**2
    warped = source.copy()
    ns, nt, dim = len(source), len(target), source.shape[1]
    for step in range(55):
        d2 = cdist(warped, target, "sqeuclidean")
        p = np.exp(-d2 / (2 * sigma))
        c = (2 * np.pi * sigma)**(dim / 2) * outliers * ns / ((1 - outliers) * nt)
        p /= p.sum(axis=0) + c
        weight = p.sum(axis=1)
        w = solve(weight[:, None] * g + regularization * sigma * np.eye(ns),
                  p @ target - weight[:, None] * source)
        updated = source + g @ w
        next_sigma = max(.3, np.sum(p * cdist(updated, target, "sqeuclidean")) /
                         max(1e-12, dim * p.sum()))
        change = np.max(np.linalg.norm(updated - warped, axis=1))
        warped, sigma = updated, next_sigma
        if change < 1e-3:
            break
    return nodes + kernel @ w, dict(iterations=step + 1, sigma2_mm=sigma,
                                    mean_shift_mm=float(np.linalg.norm(kernel @ w, axis=1).mean()),
                                    status="converged" if change < 1e-3 else "iteration_limit")
