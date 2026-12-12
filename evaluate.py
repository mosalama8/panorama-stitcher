"""Evaluate the stitcher on synthetic panoramas with exact ground truth.

    python evaluate.py

Metrics
  alignment error : mean distance (px) between where each image's corners land
                    in the panorama and where they SHOULD land (ground truth)
  photometric MAE : mean abs. grey-level difference between the panorama and the
                    true scene, after matching the global brightness
  order recovered : whether the left-to-right order was recovered from shuffled input
"""
import time

import cv2
import numpy as np

from src import StitchConfig, Stitcher
from src.synthetic import VIEW_H, VIEW_W, make_scene, make_views
from src.warp import warp_inverse
from src.homography import project


def evaluate_case(scene, n, method, blend, gain, shuffle, backend="custom", seed=0, crop=False):
    views, Ms, order = make_views(scene, n=n, seed=seed, shuffle=shuffle)
    cfg = StitchConfig(method=method, blend=blend, gain=gain, backend=backend, crop=crop, max_dim=1200)
    t0 = time.time()
    pano = Stitcher(cfg).stitch(views)
    secs = time.time() - t0

    ref = pano.reference
    T = pano.homographies[ref]                     # reference image -> canvas
    corners = np.array([[0, 0], [VIEW_W, 0], [VIEW_W, VIEW_H], [0, VIEW_H]], float)
    errs = []
    for i in pano.used:
        gt = T @ Ms[ref] @ np.linalg.inv(Ms[i])    # view i -> canvas, from ground truth
        errs.append(np.linalg.norm(project(pano.homographies[i], corners) - project(gt, corners), axis=1).mean())

    gt_img, gt_mask = warp_inverse(scene, T @ Ms[ref], pano.canvas_size)
    valid = (pano.mask > 0) & (gt_mask > 0)
    a = cv2.cvtColor(pano.image, cv2.COLOR_BGR2GRAY).astype(np.float32)[valid]
    b = cv2.cvtColor(gt_img, cv2.COLOR_BGR2GRAY).astype(np.float32)[valid]
    mae = float(np.abs(a * (b.mean() / a.mean()) - b).mean())

    # order: camera indices sorted by canvas x should equal sorted(order)
    recovered = [order[k] for k in pano.order]
    ok = recovered == sorted(order) or recovered == sorted(order)[::-1]
    return float(np.mean(errs)), mae, ok, secs, len(pano.used) == n


def main():
    scene = make_scene()
    print(f"{'case':<44}{'align err':>10}{'photo MAE':>11}{'order':>7}{'time':>7}")
    cases = [
        ("3 images, sift, multiband",       dict(n=3, method="sift", blend="multiband", gain=True,  shuffle=False)),
        ("5 images, sift, multiband",       dict(n=5, method="sift", blend="multiband", gain=True,  shuffle=False)),
        ("5 images SHUFFLED, sift",         dict(n=5, method="sift", blend="multiband", gain=True,  shuffle=True)),
        ("5 images, sift, feather",         dict(n=5, method="sift", blend="feather",   gain=True,  shuffle=False)),
        ("5 images, sift, multiband, no gain", dict(n=5, method="sift", blend="multiband", gain=False, shuffle=False)),
        ("5 images, orb, multiband",        dict(n=5, method="orb",  blend="multiband", gain=True,  shuffle=False)),
        ("5 images, sift, OpenCV RANSAC",   dict(n=5, method="sift", blend="multiband", gain=True,  shuffle=False, backend="opencv")),
    ]
    for name, kw in cases:
        try:
            err, mae, ok, secs, complete = evaluate_case(scene, **kw)
            print(f"{name:<44}{err:>8.2f}px{mae:>11.2f}{('yes' if ok else 'NO'):>7}{secs:>6.1f}s{'' if complete else '  (incomplete!)'}")
        except Exception as e:  # report failures honestly
            print(f"{name:<44}FAILED: {e}")


if __name__ == "__main__":
    main()
