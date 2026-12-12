import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import StitchConfig, StitchError, Stitcher  # noqa: E402
from src.blend import gain_compensation, largest_inner_rect  # noqa: E402
from src.homography import dlt, project, ransac_homography  # noqa: E402
from src.synthetic import VIEW_H, VIEW_W, make_scene, make_views  # noqa: E402
from src.warp import warp_inverse  # noqa: E402

TRUE_H = np.array([[1.02, 0.03, 40.0], [-0.02, 0.99, -15.0], [1e-5, 2e-5, 1.0]])


def test_dlt_recovers_exact_homography():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 800, (30, 2))
    H = dlt(src, project(TRUE_H, src))
    assert np.allclose(H, TRUE_H, atol=1e-6)


def test_ransac_survives_30_percent_outliers():
    rng = np.random.default_rng(2)
    src = rng.uniform(0, 800, (300, 2))
    dst = project(TRUE_H, src) + rng.normal(0, 0.3, (300, 2))
    bad = rng.choice(300, 90, replace=False)
    dst[bad] = rng.uniform(0, 800, (90, 2))
    H, inl = ransac_homography(src, dst)
    assert inl.sum() >= 195
    assert np.abs(project(H, src[~np.isin(np.arange(300), bad)]) - project(TRUE_H, src[~np.isin(np.arange(300), bad)])).max() < 1.5


def test_inverse_warp_translation_and_mask():
    img = np.full((50, 80, 3), 200, np.uint8)
    H = np.array([[1, 0, 30], [0, 1, 20], [0, 0, 1]], float)
    out, mask = warp_inverse(img, H, (150, 120))
    assert out[40, 60, 0] == 200 and mask[40, 60] == 255
    assert mask[5, 5] == 0 and mask[100, 140] == 0


def test_gain_compensation_equalises_overlap():
    a = np.full((100, 200, 3), 100, np.uint8)
    b = np.full((100, 200, 3), 140, np.uint8)
    ma = np.zeros((100, 200), np.uint8); mb = ma.copy()
    ma[:, :150] = 255; mb[:, 50:] = 255
    g = gain_compensation([a, b], [ma, mb])
    # the regulariser keeps gains near 1, so the 40-level mismatch shrinks a lot but not to exactly 0
    assert abs(g[0] * 100 - g[1] * 140) < 0.4 * 40


def test_largest_inner_rect_ignores_slanted_borders():
    m = np.zeros((200, 400), np.uint8)
    cv2.fillPoly(m, [np.array([[10, 20], [390, 0], [380, 190], [0, 199]])], 255)
    x0, y0, x1, y1 = largest_inner_rect(m, scale=2)
    assert (m[y0:y1, x0:x1] > 0).all()
    assert (x1 - x0) > 300


@pytest.fixture(scope="module")
def scene():
    return make_scene(width=2500, height=1100, seed=4)


def test_three_shuffled_images_are_aligned_and_ordered(scene):
    views, Ms, order = make_views(scene, n=3, seed=1, shuffle=True)
    pano = Stitcher(StitchConfig(max_dim=1200, crop=False)).stitch(views)
    assert pano.dropped == [] and len(pano.used) == 3
    assert [order[k] for k in pano.order] in ([0, 1, 2], [2, 1, 0])   # order recovered from matches alone
    ref = pano.reference
    T = pano.homographies[ref]
    corners = np.array([[0, 0], [VIEW_W, 0], [VIEW_W, VIEW_H], [0, VIEW_H]], float)
    for i in pano.used:
        gt = T @ Ms[ref] @ np.linalg.inv(Ms[i])
        err = np.linalg.norm(project(pano.homographies[i], corners) - project(gt, corners), axis=1).mean()
        assert err < 1.5


def test_unrelated_image_is_left_out_not_forced_in(scene):
    views, _, _ = make_views(scene, n=3, seed=2)
    stranger = make_views(make_scene(width=2500, height=1100, seed=99), n=1, seed=0)[0][0]
    pano = Stitcher(StitchConfig(max_dim=1200, crop=False)).stitch(views + [stranger])
    assert pano.dropped == [3] and len(pano.used) == 3


def test_no_overlap_raises_a_clear_error(scene):
    a = make_views(scene, n=1, seed=0)[0][0]
    b = make_views(make_scene(width=2500, height=1100, seed=77), n=1, seed=0)[0][0]
    with pytest.raises(StitchError):
        Stitcher(StitchConfig(max_dim=1200)).stitch([a, b])


def test_tiny_overlap_is_refused_instead_of_silently_misaligned():
    """At ~10% overlap the matches cover a thin strip; a homography fitted to it
    can be tens of pixels off. The stitcher must fail loudly, not return it."""
    big = make_scene(width=3200, height=1100, seed=5)
    views, _, _ = make_views(big, n=3, overlap=0.10, seed=0)
    with pytest.raises(StitchError):
        Stitcher(StitchConfig(max_dim=1200)).stitch(views)
