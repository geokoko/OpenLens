"""FER2013 loading and the label sets used throughout the project."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FER_DIR = ROOT / "datasets" / "FER2013"
ARTIFACTS = ROOT / "artifacts"

# Original FER2013 label order.
CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Coarse mood the wearer hears. Surprise is grouped with positive, as in most
# valence mappings of the basic-expression set; the paper states this choice.
MOODS = ["negative", "neutral", "positive"]
CLASS_TO_MOOD = np.array([0, 0, 0, 2, 0, 2, 1])

# Splits: FER2013 Training / PublicTest (validation, used for every tuning
# decision) / PrivateTest (held-out test, reported once).
SPLITS = ("train", "val", "test")


def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (images uint8 [N,48,48], labels int64 [N]) in a stable order."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    images, labels = [], []
    for idx, name in enumerate(CLASSES):
        files = sorted((FER_DIR / split / name).glob("*.png"))
        if not files:
            raise FileNotFoundError(f"no images in {FER_DIR / split / name}")
        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if img is None or img.shape != (48, 48):
                raise ValueError(f"bad image {f}")
            images.append(img)
            labels.append(idx)
    return np.stack(images), np.array(labels, dtype=np.int64)
