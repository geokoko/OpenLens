"""Extract MediaPipe blendshapes for every FER2013 image.

Writes artifacts/blendshapes_<split>.npz with
  x:     float32 [N, 52]  (zeros where no face was found)
  found: bool    [N]
  y:     int64   [N]      (same order as ml.data.load_split)
"""

from __future__ import annotations

import time

import numpy as np

from ml.blendshapes import Preprocess, blendshapes, make_landmarker
from ml.data import ARTIFACTS, SPLITS, load_split

# Chosen on 600 validation images: best coverage (92.7%) of the variants tried.
PREPROCESS = Preprocess(size=192, pad=0.25)
MIN_DETECTION = 0.3


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    landmarker = make_landmarker(MIN_DETECTION)
    for split in SPLITS:
        images, labels = load_split(split)
        feats = np.zeros((len(images), 52), dtype=np.float32)
        found = np.zeros(len(images), dtype=bool)
        t0 = time.perf_counter()
        for i, img in enumerate(images):
            scores = blendshapes(landmarker, PREPROCESS.apply(img))
            if scores is not None:
                feats[i], found[i] = scores, True
        dt = time.perf_counter() - t0
        np.savez_compressed(ARTIFACTS / f"blendshapes_{split}.npz", x=feats, found=found, y=labels)
        print(f"{split}: {len(images)} images, coverage {found.mean():.1%}, {dt / len(images) * 1000:.1f} ms/img")
    landmarker.close()


if __name__ == "__main__":
    main()
