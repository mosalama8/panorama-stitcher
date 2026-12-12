"""Feature detection and matching (SIFT or ORB) with Lowe's ratio test."""
from __future__ import annotations

import cv2
import numpy as np


def detect(img: np.ndarray, method: str = "sift", n_features: int = 4000):
    """Return (points Nx2 float32, descriptors)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if method == "sift":
        det = cv2.SIFT_create(nfeatures=n_features)
    elif method == "orb":
        det = cv2.ORB_create(nfeatures=n_features, fastThreshold=10)
    else:
        raise ValueError("method must be 'sift' or 'orb'")
    kps, desc = det.detectAndCompute(gray, None)
    pts = np.float32([k.pt for k in kps]).reshape(-1, 2)
    return pts, desc


def match(desc_a, desc_b, method: str = "sift", ratio: float = 0.75):
    """kNN matching + ratio test. Returns index arrays (ia, ib) of good matches."""
    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    knn = cv2.BFMatcher(norm).knnMatch(desc_a, desc_b, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    return (np.array([m.queryIdx for m in good], int), np.array([m.trainIdx for m in good], int))
