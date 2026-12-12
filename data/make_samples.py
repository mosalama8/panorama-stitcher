"""Write 5 SHUFFLED synthetic overlapping photos to data/samples (+ ground-truth order).
   python data/make_samples.py"""
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.synthetic import make_scene, make_views  # noqa: E402

out = Path(__file__).parent / "samples"
out.mkdir(exist_ok=True)
views, _, order = make_views(make_scene(), n=5, seed=3, shuffle=True)
for k, v in enumerate(views):
    cv2.imwrite(str(out / f"photo_{k + 1}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 92])
(out / "true_left_to_right.json").write_text(json.dumps({f"photo_{k + 1}.jpg": o for k, o in enumerate(order)}))
print("wrote 5 shuffled photos; true camera index of each:", order)
