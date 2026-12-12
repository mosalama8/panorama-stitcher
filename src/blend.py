"""Exposure (gain) compensation, feather blending and multi-band blending."""
from __future__ import annotations

import cv2
import numpy as np


def gain_compensation(imgs, masks, sigma_n: float = 10.0, sigma_g: float = 0.1):
    """Brown & Lowe gain compensation: one gain per image, chosen so that
    overlapping regions have matching mean intensity (regularised towards 1)."""
    n = len(imgs)
    gray = [i.astype(np.float32).mean(axis=2) for i in imgs]
    rows, rhs = [], []
    count = np.zeros(n)
    for i in range(n):
        for j in range(i + 1, n):
            ov = (masks[i] > 0) & (masks[j] > 0)
            N = int(ov.sum())
            if N < 200:
                continue
            Ii, Ij = float(gray[i][ov].mean()), float(gray[j][ov].mean())
            r = np.zeros(n)
            r[i], r[j] = Ii / sigma_n, -Ij / sigma_n
            rows.append(r * np.sqrt(N)); rhs.append(0.0)
            count[i] += N; count[j] += N
    for i in range(n):  # regulariser: keep gains close to 1
        r = np.zeros(n)
        r[i] = 1.0 / sigma_g
        rows.append(r * np.sqrt(max(count[i], 1.0))); rhs.append(np.sqrt(max(count[i], 1.0)) / sigma_g)
    g = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    return np.clip(g, 0.5, 2.0)


def feather_blend(imgs, masks):
    """Weighted average; each image's weight is its distance to the nearest
    invalid pixel, so images fade out smoothly towards their borders."""
    acc = np.zeros(imgs[0].shape, np.float32)
    wsum = np.zeros(imgs[0].shape[:2], np.float32)
    for im, m in zip(imgs, masks):
        w = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
        acc += im.astype(np.float32) * w[..., None]
        wsum += w
    out = acc / np.maximum(wsum, 1e-6)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _fill_invalid(img: np.ndarray, mask: np.ndarray, factor: int = 4):
    """Extend the image into its invalid surroundings (normalised convolution,
    done at 1/factor resolution for speed) so zero pixels do not leak dark halos
    into the coarse pyramid levels."""
    h, w = mask.shape
    sw, sh = max(1, w // factor), max(1, h // factor)
    m_small = cv2.resize((mask > 0).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    i_small = cv2.resize(img.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    known = (m_small > 0.999).astype(np.float32)
    filled = i_small.copy()
    for sigma in (2, 6, 16):
        num = cv2.GaussianBlur(filled * known[..., None], (0, 0), sigma)
        den = cv2.GaussianBlur(known, (0, 0), sigma)
        fill = num / np.maximum(den, 1e-6)[..., None]
        newly = (known == 0) & (den > 1e-4)
        filled[newly] = fill[newly]
        known = np.maximum(known, (den > 1e-4).astype(np.float32))
    up = cv2.resize(filled, (w, h), interpolation=cv2.INTER_LINEAR)
    out = img.astype(np.float32).copy()
    out[mask == 0] = up[mask == 0]
    return out


def multiband_blend(imgs, masks, levels: int = 5):
    """Burt & Adelson multi-band blending: low frequencies are blended over a
    wide transition (hides exposure differences), high frequencies over a narrow
    one (keeps detail sharp, no ghosting). Seams run along the equidistance line."""
    h, w = masks[0].shape
    levels = int(max(1, min(levels, np.floor(np.log2(min(h, w))) - 3)))
    dists = [cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3) for m in masks]
    best = np.max(np.stack(dists), axis=0)
    weights = [((d >= best - 1e-6) & (m > 0)).astype(np.float32) for d, m in zip(dists, masks)]

    sizes = [(w, h)]
    for _ in range(levels):
        sizes.append(((sizes[-1][0] + 1) // 2, (sizes[-1][1] + 1) // 2))

    def gaussian_pyr(x):
        pyr = [x]
        for _ in range(levels):
            pyr.append(cv2.pyrDown(pyr[-1]))
        return pyr

    blended = None
    for im, m, wt in zip(imgs, masks, weights):
        filled = _fill_invalid(im, m)
        gp = gaussian_pyr(filled)
        lp = [gp[l] - cv2.pyrUp(gp[l + 1], dstsize=sizes[l]) for l in range(levels)] + [gp[-1]]
        wp = gaussian_pyr(wt)
        contrib = [lp[l] * wp[l][..., None] for l in range(levels + 1)]
        if blended is None:
            blended, wsum = contrib, wp
        else:
            blended = [b + c for b, c in zip(blended, contrib)]
            wsum = [a + b for a, b in zip(wsum, wp)]
    pyr = [b / np.maximum(s, 1e-6)[..., None] for b, s in zip(blended, wsum)]
    out = pyr[-1]
    for l in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=sizes[l]) + pyr[l]
    return np.clip(out, 0, 255).astype(np.uint8)


def largest_inner_rect(mask: np.ndarray, scale: int = 4):
    """Largest axis-aligned rectangle fully inside the valid region
    (histogram / stack algorithm on a downsampled mask). Returns (x0, y0, x1, y1)."""
    small = cv2.resize((mask > 0).astype(np.uint8), None, fx=1 / scale, fy=1 / scale,
                       interpolation=cv2.INTER_NEAREST)
    small = cv2.erode(small, np.ones((3, 3), np.uint8))
    H, W = small.shape
    heights = np.zeros(W, int)
    best, rect = 0, (0, 0, 1, 1)
    for y in range(H):
        heights = np.where(small[y] > 0, heights + 1, 0)
        stack = []
        for x in range(W + 1):
            cur = heights[x] if x < W else 0
            start = x
            while stack and stack[-1][1] >= cur:
                s, hh = stack.pop()
                area = hh * (x - s)
                if area > best:
                    best, rect = area, (s, y - hh + 1, x, y + 1)
                start = s
            stack.append((start, cur))
    x0, y0, x1, y1 = (v * scale for v in rect)
    return x0, y0, x1, y1
