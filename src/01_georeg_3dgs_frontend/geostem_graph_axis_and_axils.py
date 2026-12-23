"""Camera and triangulation operations shared by the BFS pilot."""
import numpy as np
from scipy.optimize import least_squares


def project(xyz, p, camera):
    coords = np.asarray(xyz) @ p[:, :3].T + p[:, 3]
    depth = coords[..., 2]
    uv = coords[..., :2] / depth[..., None]
    f, u, v, k = camera["params"]
    uv *= (1 + k * np.sum(uv**2, axis=-1, keepdims=True))
    return f * uv + [u, v], depth


def rays(uv, matrices, camera):
    f, u, v, k = camera["params"]
    distorted = (np.array(uv) - [u, v]) / f
    xy = distorted.copy()
    for _ in range(12):
        xy = distorted / (1 + k * np.sum(xy**2, axis=1, keepdims=True))
    r = matrices[:, :, :3]
    rt = r.transpose(0, 2, 1)
    origins = -(rt @ matrices[:, :, 3:])[..., 0]
    directions = (rt @ np.column_stack([xy, np.ones(len(xy))])[..., None])[..., 0]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return origins, directions


def triangulate(uv, matrices, camera, threshold=2.5, min_views=3):
    uv = np.asarray(uv, float)
    matrices = np.asarray(matrices)
    if camera["model"] != "SIMPLE_RADIAL" or len(uv) < min_views:
        return None
    origin, direction = rays(uv, matrices, camera)
    normal = np.eye(3) - np.einsum("ij,ik->ijk", direction, direction)
    rhs = (normal @ origin[..., None])[..., 0]

    def residual(xyz):
        q = (matrices[:, :, :3] @ xyz) + matrices[:, :, 3]
        normalized = q[:, :2] / q[:, 2:]
        f, u, v, k = camera["params"]
        xy = f * normalized * (1 + k * np.sum(normalized**2, axis=1, keepdims=True)) + [u, v]
        return xy - uv, q[:, 2]

    i, j = np.triu_indices(len(uv), 1)
    angles = np.degrees(np.arccos(np.clip(direction @ direction.T, -1.0, 1.0)))
    good = (angles[i, j] > 8) & (angles[i, j] < 170)
    i, j = i[good], j[good]
    if not len(i):
        return None
    candidates = np.linalg.solve(normal[i] + normal[j], (rhs[i] + rhs[j])[..., None])[..., 0]
    best = None
    for x in candidates:
        delta, z = residual(x)
        error = np.linalg.norm(delta, axis=1)
        keep = (error <= threshold) & (z > 0)
        if keep.sum() >= min_views:
            rank = (int(keep.sum()), -float(np.median(error[keep])))
            if best is None or rank > best[0]:
                best = rank, x, keep
    if best is None:
        return None
    _, start, keep = best
    x = least_squares(lambda a: residual(a)[0][keep].ravel(), start, loss="soft_l1").x
    delta, z = residual(x)
    error = np.linalg.norm(delta, axis=1)
    keep = (error <= threshold) & (z > 0)
    if keep.sum() < min_views or angles[np.ix_(keep, keep)].max() < 15:
        return None
    return x, keep, error, uv + delta, z, float(angles[np.ix_(keep, keep)].max())


def similarity(src, dst):
    centered = np.asarray(src) - np.mean(src, axis=0)
    fixed = np.asarray(dst) - np.mean(dst, axis=0)
    u, s, vt = np.linalg.svd(centered.T @ fixed)
    sign = np.diag([1, 1, np.linalg.det(u @ vt)])
    r = (u @ sign @ vt).T
    scale = float((s * sign.diagonal()).sum() / (centered**2).sum())
    translation = np.mean(dst, axis=0) - scale * (r @ np.mean(src, axis=0))
    return scale, r, translation
