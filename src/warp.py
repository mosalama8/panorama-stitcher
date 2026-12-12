"""Inverse warping: for every pixel of the destination canvas, look up where it
comes from in the source image (H^-1) and sample it bilinearly. Inverse mapping
leaves no holes, unlike pushing source pixels forward."""
from __future__ import annotations

import cv2
import numpy as np


def warp_inverse(img: np.ndarray, H: np.ndarray, size: tuple):
    """Warp `img` (mapped by H: src -> canvas) into a canvas of size (W, H).

    Returns (warped uint8 image, valid-mask uint8 0/255).
    """
    cw, ch = size
    h, w = img.shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    p = np.hstack([corners, np.ones((4, 1))]) @ H.T
    if np.any(p[:, 2] <= 1e-9):
        return np.zeros((ch, cw, 3), np.uint8), np.zeros((ch, cw), np.uint8)
    p = p[:, :2] / p[:, 2:3]
    x0, y0 = max(0, int(np.floor(p[:, 0].min()))), max(0, int(np.floor(p[:, 1].min())))
    x1, y1 = min(cw, int(np.ceil(p[:, 0].max())) + 1), min(ch, int(np.ceil(p[:, 1].max())) + 1)
    out = np.zeros((ch, cw, 3), np.uint8)
    mask = np.zeros((ch, cw), np.uint8)
    if x1 <= x0 or y1 <= y0:
        return out, mask

    Hi = np.linalg.inv(H)
    xs, ys = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    den = Hi[2, 0] * xs + Hi[2, 1] * ys + Hi[2, 2]
    sx = (Hi[0, 0] * xs + Hi[0, 1] * ys + Hi[0, 2]) / den
    sy = (Hi[1, 0] * xs + Hi[1, 1] * ys + Hi[1, 2]) / den
    valid = (den > 0) & (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    warped = cv2.remap(img, sx.astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT)
    out[y0:y1, x0:x1] = warped
    m = valid.astype(np.uint8) * 255
    m = cv2.erode(m, np.ones((3, 3), np.uint8))   # drop interpolated fringe pixels
    mask[y0:y1, x0:x1] = m
    out[mask == 0] = 0
    return out, mask
