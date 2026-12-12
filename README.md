# Landmark & Campus Panorama Stitcher

Stitch a set of overlapping photos into one wide panorama. **The photos can be given in any order**: the left-to-right order is recovered from the image matches. The core geometry (homography estimation, RANSAC, inverse warping, gain compensation, blending) is implemented from scratch with NumPy, using OpenCV only for feature detection, matching and image I/O.

Built for *CSE381 Computer Vision, MSA University* (Project 3 of the capstone/portfolio catalog). Includes the **N-image stitching with automatic pairwise-order detection** stretch goal.

<!-- TODO: add your real result here, e.g.
![Campus panorama](results/demo_real_panorama.jpg)
and a row of the input photos. -->

## Pipeline

```
photos (any order)
  -> SIFT / ORB features -> pairwise matching (Lowe ratio test)
  -> RANSAC homography per pair (own DLT + RANSAC)
  -> accept a pair only if: enough inliers, high inlier ratio, inliers spread over the image
  -> graph of images (edge weight = inliers) -> maximum spanning tree
  -> reference image = centre of the tree; chain homographies to it
  -> canvas bounds -> inverse warping of every image
  -> gain (exposure) compensation -> feather or multi-band blending
  -> crop to the largest inner rectangle
```

| Stage | What it does |
|---|---|
| Features | SIFT (default) or ORB, kNN matching with Lowe's ratio test |
| `homography.py` | normalised DLT + RANSAC with adaptive iteration count, refit on all inliers (verified against `cv2.findHomography`) |
| Pair acceptance | at least 15 inliers, inlier ratio at least 25%, and inliers must cover at least 5% of each image |
| Ordering | maximum spanning tree over the match graph; reference image is the tree centre; images that cannot be connected are reported and left out |
| `warp.py` | **inverse** warping: each canvas pixel is looked up in the source image through H^-1, so there are no holes |
| Gain compensation | one gain per image (Brown & Lowe) so overlaps have matching brightness |
| Blending | feather (distance-weighted average) or multi-band (Laplacian pyramid, Burt & Adelson) |
| Crop | largest axis-aligned rectangle inside the valid region |

## Quick start

```bash
pip install -r requirements.txt

python main.py my_photos/                         # all images in a folder, any order
python main.py a.jpg b.jpg c.jpg -o pano.jpg      # explicit files
python main.py my_photos/ --method orb --blend feather --no-gain
python main.py my_photos/ --backend opencv        # cv2.findHomography instead of the custom RANSAC
```

The command prints a table of every image pair (matches, inliers, how widely the inliers spread), the recovered left-to-right order, the reference image, and a warning for any image that could not be connected.

## How to shoot photos that stitch well

1. **Stand still and rotate on the spot.** Walking sideways creates parallax that a single homography cannot model.
2. **Overlap each photo by about 40%.** The stitcher refuses pairs with too little overlap (see Evaluation).
3. Keep the phone level and at the same height; lock exposure and focus.
4. Pick a scene with texture (buildings, trees, signs). Plain sky, blank walls and water give no features.
5. Avoid moving people or cars in the overlap, which cause ghosting.
6. Keep the whole sweep within about 100 degrees; wider than that stretches the edges (planar projection).

## Evaluation

There are no ground-truth alignments for real photos, so the stitcher is measured on **synthetic panoramas** (`src/synthetic.py`): a large textured scene is "photographed" by virtual cameras with known homographies, small rotation, scale and perspective changes, different exposures, blur and noise. A camera rotating about its centre induces exactly a homography, so this models a panning camera on a distant scene.

```bash
python evaluate.py
```

*Alignment error* is the mean distance in pixels between where each image's corners land in the panorama and where they should land. *Photometric MAE* is the mean grey-level difference to the true scene after matching global brightness.

| Case (1000x750 inputs, 40% overlap) | Alignment error | Photometric MAE | Order recovered |
|---|---|---|---|
| 3 images, SIFT, multi-band | 0.18 px | 3.29 | yes |
| 5 images, SIFT, multi-band | 0.33 px | 3.80 | yes |
| 5 images **shuffled**, SIFT | 0.32 px | 3.81 | yes |
| 5 images, SIFT, feather | 0.33 px | 3.58 | yes |
| 5 images, SIFT, multi-band, **no gain compensation** | 0.33 px | **10.03** | yes |
| 5 images, **ORB**, multi-band | 0.90 px | 4.46 | yes |
| 5 images, SIFT, OpenCV's RANSAC | 0.34 px | 3.78 | yes |

What this shows, and what it does not:
- Gain compensation matters a lot: photometric error falls from 10.0 to 3.8.
- The custom RANSAC matches OpenCV's (0.33 px vs 0.34 px).
- SIFT is more accurate than ORB.
- **Multi-band was not better than feather on this data** (3.80 vs 3.58). Multi-band should help more with real exposure gradients and slight misalignment, but that is not demonstrated here.

### How much overlap is needed?

A 5-image sweep at different overlaps (one random seed, so treat it as indicative):

| Overlap | Result |
|---|---|
| 40% | 5/5 placed, 0.33 px |
| 25% | 5/5 placed, 2.1 px |
| 20% | 5/5 placed, 7.8 px, with a "small overlap" warning |
| 15% | only 3/5 placed |
| 10% | **refused with an error** |

At 10% overlap an earlier version silently produced a panorama that was about 54 px off. The cause was a true adjacent pair whose matches all sat in a thin strip, so the homography was badly constrained everywhere else. Checking the **inlier spread** (how much of the image the inliers cover) fixed this: pairs below 5% are rejected, and pairs below 12% produce a warning. I also tried falling back to an affine model for those pairs, but it made moderate overlaps worse, so I removed it.

## Real-photo results

<!-- TODO: add your own results.
  1. Shoot 4-6 overlapping photos (see the shooting guide above) and put them in data/photos/.
  2. python main.py data/photos -o results/demo_real_panorama.jpg
  3. Fill in the table and add the panorama image and the input strip. -->

| Set | Photos | All placed? | Pairs accepted | Notes (seams, ghosting, stretching) |
|---|---|---|---|---|
| _A_ | | | | |
| _B_ | | | | |

## Limitations

- **Planar panorama only.** A single homography per image cannot handle very wide sweeps; beyond about 100 degrees the edges stretch and the canvas can blow up. Cylindrical or spherical projection would fix this.
- **Assumes a pure rotation (or a flat scene).** Walking between shots causes parallax, which shows up as ghosting and bent straight lines.
- **No global refinement.** Homographies are chained along a spanning tree, so small errors can accumulate over many images (no bundle adjustment).
- **Needs texture and overlap.** Plain regions give no features; about 25% overlap or more is recommended, and below about 15% the stitcher may leave images out or refuse.
- **Moving objects** in the overlap are blended, not removed.
- **Validated on synthetic panoramas only** until real photos are added above.

## Future work

- Cylindrical projection (needs a focal-length estimate) for wide sweeps.
- Bundle adjustment to remove accumulated drift.
- Seam finding (graph cut) to route seams around moving objects.
- Per-channel gain and vignetting correction.

## Project structure

```
panorama-stitcher/
├── main.py              # CLI
├── evaluate.py          # accuracy vs ground truth on synthetic panoramas
├── src/
│   ├── features.py      # SIFT/ORB + ratio-test matching
│   ├── homography.py    # normalised DLT + RANSAC
│   ├── warp.py          # inverse warping
│   ├── blend.py         # gain compensation, feather, multi-band, inner-rectangle crop
│   ├── stitcher.py      # graph, ordering, canvas, orchestration
│   └── synthetic.py     # synthetic test data with ground truth
├── data/make_samples.py # optional: write shuffled synthetic sample photos
└── tests/               # pytest suite (9 tests)
```

## License

MIT
