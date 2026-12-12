"""N-image panorama stitching with automatic pairwise-order detection.

Pipeline
    features (SIFT/ORB) -> pairwise matching (ratio test) -> RANSAC homography
    -> image-connectivity graph (edge weight = inlier count)
    -> maximum spanning tree -> reference image = tree centre
    -> chain homographies to the reference -> canvas bounds
    -> inverse warping -> gain compensation -> feather / multi-band blending

Images may be given in ANY order: the order is recovered from the matches.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import List, Optional

import cv2
import numpy as np

from .blend import feather_blend, gain_compensation, largest_inner_rect, multiband_blend
from .features import detect, match
from .homography import ransac_homography
from .warp import warp_inverse


@dataclass
class StitchConfig:
    method: str = "sift"          # sift | orb
    ratio: float = 0.75           # Lowe ratio test
    ransac_thresh: float = 3.0    # px
    backend: str = "custom"       # custom (own DLT+RANSAC) | opencv (cv2.findHomography)
    min_inliers: int = 15
    min_inlier_ratio: float = 0.25
    min_spread: float = 0.05      # reject pairs whose inliers cover < 5% of an image (overlap too small to trust)
    warn_spread: float = 0.12     # warn (but accept) below this: alignment is less reliable
    blend: str = "multiband"      # multiband | feather
    gain: bool = True
    crop: bool = True
    max_dim: int = 1400           # resize inputs so the longest side is at most this
    max_canvas_px: int = 60_000_000
    seed: int = 0


@dataclass
class Panorama:
    image: np.ndarray
    mask: np.ndarray
    used: List[int]                # input indices that made it into the panorama
    dropped: List[int]             # input indices that could not be connected
    reference: int
    order: List[int]               # left-to-right-ish order (by canvas x of image centre)
    homographies: dict             # input index -> 3x3 matrix (image -> canvas)
    canvas_size: tuple
    pairs: dict = field(default_factory=dict)   # (i, j) -> {"matches", "inliers", "accepted"}
    gains: Optional[np.ndarray] = None
    seconds: float = 0.0
    warnings: List[str] = field(default_factory=list)


class StitchError(RuntimeError):
    pass


class Stitcher:
    def __init__(self, cfg: Optional[StitchConfig] = None):
        self.cfg = cfg or StitchConfig()

    # ----------------------------------------------------------------- #
    def prepare(self, images):
        out = []
        for im in images:
            s = self.cfg.max_dim / max(im.shape[:2])
            out.append(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im)
        return out

    def estimate_pair(self, fa, fb):
        """Homography mapping image a -> image b, with match statistics."""
        cfg = self.cfg
        ia, ib = match(fa[1], fb[1], cfg.method, cfg.ratio)
        stats = {"matches": int(len(ia)), "inliers": 0, "accepted": False, "spread": 0.0}
        if len(ia) < 8:
            return None, stats
        src, dst = fa[0][ia], fb[0][ib]
        if cfg.backend == "opencv":
            H, m = cv2.findHomography(src, dst, cv2.RANSAC, cfg.ransac_thresh)
            inl = None if m is None else m.ravel().astype(bool)
        else:
            H, inl = ransac_homography(src, dst, cfg.ransac_thresh, seed=cfg.seed)
        if H is None or inl is None:
            return None, stats
        stats["inliers"] = int(inl.sum())
        stats["spread"] = 0.0
        if stats["inliers"] >= 4:
            # how much of each image do the inliers cover? A homography fitted to
            # matches in one thin strip is badly constrained everywhere else.
            stats["spread"] = round(min(self._spread(src[inl], fa[2]), self._spread(dst[inl], fb[2])), 3)
        stats["accepted"] = bool(stats["inliers"] >= cfg.min_inliers and
                                 stats["inliers"] / len(ia) >= cfg.min_inlier_ratio and
                                 stats["spread"] >= cfg.min_spread)
        return (H if stats["accepted"] else None), stats

    @staticmethod
    def _spread(pts: np.ndarray, shape) -> float:
        """Convex-hull area of the inlier points as a fraction of the image area."""
        import cv2 as _cv2
        if len(pts) < 3:
            return 0.0
        hull = _cv2.convexHull(pts.astype(np.float32))
        return float(_cv2.contourArea(hull)) / float(shape[0] * shape[1])

    # ----------------------------------------------------------------- #
    @staticmethod
    def _max_spanning_tree(n, edges):
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        tree = []
        for w, i, j in sorted(edges, reverse=True):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
                tree.append((i, j, w))
        return tree

    @staticmethod
    def _components(n, edges):
        adj = {i: set() for i in range(n)}
        for _, i, j in edges:
            adj[i].add(j); adj[j].add(i)
        seen, comps = set(), []
        for s in range(n):
            if s in seen:
                continue
            comp, stack = [], [s]
            seen.add(s)
            while stack:
                u = stack.pop(); comp.append(u)
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v); stack.append(v)
            comps.append(comp)
        return comps

    # ----------------------------------------------------------------- #
    def stitch(self, images) -> Panorama:
        t0 = time.time()
        cfg = self.cfg
        n = len(images)
        if n < 2:
            raise StitchError("need at least 2 images")
        imgs = self.prepare(images)
        feats = [(*detect(im, cfg.method), im.shape[:2]) for im in imgs]

        H_pair, pairs, edges = {}, {}, []
        for i, j in combinations(range(n), 2):
            H, stats = self.estimate_pair(feats[i], feats[j])
            pairs[(i, j)] = stats
            if H is not None:
                H_pair[(i, j)] = H
                H_pair[(j, i)] = np.linalg.inv(H)
                edges.append((stats["inliers"], i, j))
        if not edges:
            raise StitchError("no image pair has enough matching features (need at least ~15-20% overlap and some texture)")

        comps = self._components(n, edges)
        comp = max(comps, key=lambda c: (len(c), sum(w for w, i, j in edges if i in c and j in c)))
        dropped = sorted(set(range(n)) - set(comp))
        comp_edges = [e for e in edges if e[1] in comp and e[2] in comp]
        tree = self._max_spanning_tree(n, comp_edges)

        adj = {i: [] for i in comp}
        for i, j, w in tree:
            adj[i].append(j); adj[j].append(i)

        def ecc(src):
            dist, q = {src: 0}, [src]
            for u in q:
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1; q.append(v)
            return max(dist.values())
        ref = min(comp, key=lambda i: (ecc(i), -sum(w for a, b, w in tree if i in (a, b))))

        # chain homographies to the reference along the tree
        H_to_ref = {ref: np.eye(3)}
        queue = [ref]
        for u in queue:
            for v in adj[u]:
                if v not in H_to_ref:
                    H_to_ref[v] = H_to_ref[u] @ H_pair[(v, u)]
                    queue.append(v)

        # canvas bounds
        allc = []
        for i in comp:
            h, w = imgs[i].shape[:2]
            c = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
            p = np.hstack([c, np.ones((4, 1))]) @ H_to_ref[i].T
            if np.any(p[:, 2] <= 1e-6):
                raise StitchError("an image maps behind the camera (view angle too wide for a planar panorama)")
            allc.append(p[:, :2] / p[:, 2:3])
        allc = np.vstack(allc)
        mn, mx = allc.min(axis=0), allc.max(axis=0)
        cw, ch = int(np.ceil(mx[0] - mn[0])), int(np.ceil(mx[1] - mn[1]))
        if cw * ch > cfg.max_canvas_px:
            raise StitchError(f"canvas would be {cw}x{ch} px: the images are too wide-angle for a planar "
                              f"panorama or a homography is wrong (try fewer images / a better overlap)")
        T = np.array([[1, 0, -mn[0]], [0, 1, -mn[1]], [0, 0, 1]], float)
        H_canvas = {i: T @ H_to_ref[i] for i in comp}

        warped, masks = [], []
        for i in comp:
            wi, mi = warp_inverse(imgs[i], H_canvas[i], (cw, ch))
            warped.append(wi); masks.append(mi)

        gains = None
        if cfg.gain and len(comp) > 1:
            gains = gain_compensation(warped, masks)
            warped = [np.clip(w.astype(np.float32) * g, 0, 255).astype(np.uint8) for w, g in zip(warped, gains)]
        pano = (multiband_blend if cfg.blend == "multiband" else feather_blend)(warped, masks)
        valid = np.max(np.stack(masks), axis=0)
        pano[valid == 0] = 0

        if cfg.crop:
            x0, y0, x1, y1 = largest_inner_rect(valid)
            if x1 - x0 > 50 and y1 - y0 > 50:
                pano, valid = pano[y0:y1, x0:x1], valid[y0:y1, x0:x1]

        centres = {i: (H_canvas[i] @ np.array([imgs[i].shape[1] / 2, imgs[i].shape[0] / 2, 1.0]))[0] for i in comp}
        order = sorted(comp, key=lambda i: centres[i])
        warns = [f"pair ({i}, {j}): matches cover only {pairs[(i, j)]['spread']:.0%} of the image - overlap is small, "
                 f"alignment may be less accurate" for i, j, _ in tree if pairs[(i, j)]["spread"] < cfg.warn_spread]
        return Panorama(pano, valid, sorted(comp), dropped, ref, order, H_canvas, (cw, ch), pairs,
                        gains, time.time() - t0, warns)
