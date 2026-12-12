"""Synthetic panorama test data with exact ground truth.

A large textured scene is 'photographed' by several virtual cameras. Each view
is the scene warped by a known homography M_i (scene -> view) with small
rotation, scale and perspective changes, per-view exposure, blur and noise.
A pure camera rotation induces exactly a homography, so this models a real
panning camera on a distant scene.
"""
from __future__ import annotations

import cv2
import numpy as np

VIEW_W, VIEW_H = 1000, 750


def make_scene(width: int = 4200, height: int = 1100, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scene = np.zeros((height, width, 3), np.float32)
    scene[:] = np.linspace(170, 215, width)[None, :, None] * np.array([1.0, 0.95, 0.85])
    for _ in range(900):  # coloured shapes of mixed sizes
        c = tuple(int(v) for v in rng.integers(20, 235, 3))
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        s = int(rng.integers(8, 90))
        kind = rng.integers(0, 3)
        sc = np.ascontiguousarray(scene.astype(np.uint8))
        if kind == 0:
            cv2.circle(sc, (x, y), s // 2 + 3, c, -1)
        elif kind == 1:
            cv2.rectangle(sc, (x, y), (x + s, y + int(s * rng.uniform(0.4, 1.6))), c, -1)
        else:
            pts = (np.array([[0, 0], [s, rng.integers(0, s)], [rng.integers(0, s), s]]) + [x, y]).astype(np.int32)
            cv2.fillPoly(sc, [pts], c)
        scene = sc.astype(np.float32)
    sc = np.ascontiguousarray(scene.astype(np.uint8))
    words = ["MSA", "CAIRO", "PANORAMA", "CV 381", "GIZA", "NILE", "CAMPUS", "EGYPT"]
    for _ in range(70):
        cv2.putText(sc, words[int(rng.integers(len(words)))], (int(rng.integers(0, width - 200)), int(rng.integers(40, height - 20))),
                    cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.6, 1.8), tuple(int(v) for v in rng.integers(0, 90, 3)),
                    int(rng.integers(1, 4)), cv2.LINE_AA)
    scene = sc.astype(np.float32)
    fine = cv2.GaussianBlur(rng.normal(0, 1, (height, width, 3)).astype(np.float32), (0, 0), 2.0) * 18
    return np.clip(scene + fine, 0, 255).astype(np.uint8)


def view_matrix(i: int, step: float, rng, y0: float = 175.0):
    """Homography scene -> view for camera i (small rotation/scale/perspective)."""
    cx, cy = VIEW_W / 2, VIEW_H / 2
    shift = np.array([[1, 0, -(i * step + cx)], [0, 1, -(y0 + rng.uniform(-25, 25) + cy)], [0, 0, 1]], float)
    a = np.deg2rad(rng.uniform(-3, 3))
    s = rng.uniform(0.97, 1.03)
    R = np.array([[s * np.cos(a), -s * np.sin(a), 0], [s * np.sin(a), s * np.cos(a), 0], [0, 0, 1]])
    P = np.array([[1, 0, 0], [0, 1, 0], [rng.uniform(-3e-5, 3e-5), rng.uniform(-3e-5, 3e-5), 1]])
    back = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], float)
    return back @ P @ R @ shift


def make_views(scene, n: int = 4, overlap: float = 0.4, seed: int = 0, shuffle: bool = False,
               exposure: float = 0.15, noise: float = 3.0):
    """Return (views, M_list, order) where views[k] was shot by camera order[k]."""
    rng = np.random.default_rng(seed)
    step = VIEW_W * (1 - overlap)
    Ms = [view_matrix(i, step, rng) for i in range(n)]
    views = []
    for M in Ms:
        v = cv2.warpPerspective(scene, M, (VIEW_W, VIEW_H), flags=cv2.INTER_LINEAR).astype(np.float32)
        v *= rng.uniform(1 - exposure, 1 + exposure)
        v = cv2.GaussianBlur(v, (0, 0), 0.8) + rng.normal(0, noise, v.shape)
        views.append(np.clip(v, 0, 255).astype(np.uint8))
    order = list(range(n))
    if shuffle:
        rng.shuffle(order)
    return [views[k] for k in order], [Ms[k] for k in order], order
