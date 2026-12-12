"""Stitch overlapping photos into a panorama. Photo order does not matter.

  python main.py data/samples                       # all images in a folder
  python main.py a.jpg b.jpg c.jpg -o pano.jpg      # explicit files
  python main.py photos/ --method orb --blend feather --no-gain
  python main.py photos/ --backend opencv           # use cv2.findHomography instead of the custom RANSAC
"""
import argparse
from pathlib import Path

import cv2

from src import StitchConfig, StitchError, Stitcher

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse():
    p = argparse.ArgumentParser(description="Panorama stitcher (SIFT/ORB + RANSAC homography + multi-band blending)")
    p.add_argument("inputs", nargs="+", help="a folder of images, or image files")
    p.add_argument("-o", "--out", default="results/panorama.jpg")
    p.add_argument("--method", choices=["sift", "orb"], default="sift")
    p.add_argument("--blend", choices=["multiband", "feather"], default="multiband")
    p.add_argument("--backend", choices=["custom", "opencv"], default="custom",
                   help="custom = this repo's DLT+RANSAC; opencv = cv2.findHomography")
    p.add_argument("--no-gain", action="store_true", help="disable exposure (gain) compensation")
    p.add_argument("--no-crop", action="store_true", help="keep the black borders")
    p.add_argument("--max-dim", type=int, default=1400, help="resize inputs to at most this many px (default 1400)")
    p.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio-test threshold")
    p.add_argument("--min-inliers", type=int, default=15)
    p.add_argument("--ransac-thresh", type=float, default=3.0)
    return p.parse_args()


def collect(inputs):
    files = []
    for s in inputs:
        p = Path(s)
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS) if p.is_dir() else [p]
    return files


def main():
    a = parse()
    files = collect(a.inputs)
    images = [cv2.imread(str(f)) for f in files]
    bad = [f.name for f, im in zip(files, images) if im is None]
    if bad:
        raise SystemExit(f"Could not read: {bad}")
    print(f"{len(files)} images loaded")

    cfg = StitchConfig(method=a.method, blend=a.blend, backend=a.backend, gain=not a.no_gain,
                       crop=not a.no_crop, max_dim=a.max_dim, ratio=a.ratio,
                       min_inliers=a.min_inliers, ransac_thresh=a.ransac_thresh)
    try:
        pano = Stitcher(cfg).stitch(images)
    except StitchError as e:
        raise SystemExit(f"Stitching failed: {e}")

    print("\nPairwise matches (accepted pairs are used to build the panorama):")
    for (i, j), s in sorted(pano.pairs.items()):
        flag = "  <- accepted" if s["accepted"] else ""
        print(f"  {files[i].name:<22} {files[j].name:<22} matches {s['matches']:>5}  inliers {s['inliers']:>5}  spread {s['spread']:>5.0%}{flag}")
    print(f"\nRecovered left-to-right order: {[files[i].name for i in pano.order]}")
    print(f"Reference image (graph centre): {files[pano.reference].name}")
    if pano.dropped:
        print(f"WARNING: could not connect {[files[i].name for i in pano.dropped]} (not enough overlap/texture); left out")
    for w in pano.warnings:
        print("WARNING:", w)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), pano.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    h, w = pano.image.shape[:2]
    print(f"\nPanorama {w}x{h}px in {pano.seconds:.1f}s -> {out}")


if __name__ == "__main__":
    main()
