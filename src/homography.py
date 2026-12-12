"""Homography estimation from scratch: normalised DLT + RANSAC."""
from __future__ import annotations

import numpy as np


def _normalise(pts: np.ndarray):
    """Hartley normalisation: centroid at origin, mean distance sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.mean(np.linalg.norm(pts - c, axis=1))
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return (pts - c) * s, T


def dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Direct Linear Transform: H such that dst ~ H @ src (needs >= 4 points)."""
    s, Ts = _normalise(np.asarray(src, float))
    d, Td = _normalise(np.asarray(dst, float))
    n = len(s)
    A = np.zeros((2 * n, 9))
    x, y, u, v = s[:, 0], s[:, 1], d[:, 0], d[:, 1]
    A[0::2, 0], A[0::2, 1], A[0::2, 2] = -x, -y, -1
    A[0::2, 6], A[0::2, 7], A[0::2, 8] = u * x, u * y, u
    A[1::2, 3], A[1::2, 4], A[1::2, 5] = -x, -y, -1
    A[1::2, 6], A[1::2, 7], A[1::2, 8] = v * x, v * y, v
    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):   # degenerate samples: -> inf/nan, never an inlier
        return p[:, :2] / p[:, 2:3]


def reproj_error(H, src, dst) -> np.ndarray:
    err = np.linalg.norm(project(H, src) - dst, axis=1)
    return np.where(np.isfinite(err), err, np.inf)


def _non_degenerate(p: np.ndarray) -> bool:
    """No three of the 4 sample points may be (nearly) collinear."""
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a = (p[j] - p[i])
        b = (p[k] - p[i])
        if abs(a[0] * b[1] - a[1] * b[0]) < 2.0:
            return False
    return True


def ransac_homography(src, dst, thresh: float = 3.0, max_iters: int = 3000,
                      confidence: float = 0.995, seed: int = 0):
    """RANSAC with an adaptive iteration count, then refit on all inliers.

    Returns (H, inlier_mask) or (None, empty mask) if fewer than 4 points.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    if n < 4:
        return None, np.zeros(n, bool)
    rng = np.random.default_rng(seed)
    best_H, best_in, needed, it = None, np.zeros(n, bool), max_iters, 0
    while it < min(needed, max_iters):
        it += 1
        idx = rng.choice(n, 4, replace=False)
        if not (_non_degenerate(src[idx]) and _non_degenerate(dst[idx])):
            continue
        try:
            H = dlt(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        inl = reproj_error(H, src, dst) < thresh
        if inl.sum() > best_in.sum():
            best_H, best_in = H, inl
            w = inl.sum() / n
            needed = np.log(1 - confidence) / np.log(max(1e-12, 1 - w ** 4)) if w < 1 else 0
    if best_H is None or best_in.sum() < 4:
        return None, np.zeros(n, bool)
    for _ in range(3):  # least-squares refit on all inliers, re-evaluate
        H = dlt(src[best_in], dst[best_in])
        inl = reproj_error(H, src, dst) < thresh
        if inl.sum() < 4:
            break
        best_H, best_in = H, inl
    return best_H, best_in

