"""Facial blendshape extraction with MediaPipe Face Landmarker.

The same function runs on the workstation (dataset extraction) and on the
Pi Zero 2 W (on-device feature stage), so the preprocessing is identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

ASSETS = Path(__file__).resolve().parent.parent / "assets"
LANDMARKER_MODEL = ASSETS / "face_landmarker.task"
N_BLENDSHAPES = 52


@dataclass(frozen=True)
class Preprocess:
    """How a tight face crop is prepared before MediaPipe sees it."""

    size: int = 192  # side of the upscaled crop, in pixels
    pad: float = 0.0  # border added on each side, as a fraction of `size`

    def apply(self, gray: np.ndarray) -> np.ndarray:
        img = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        if self.pad > 0:
            p = int(round(self.size * self.pad))
            img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def make_landmarker(min_detection: float = 0.5, num_threads: int | None = None) -> vision.FaceLandmarker:
    del num_threads  # MediaPipe Tasks picks its own thread pool
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(LANDMARKER_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=min_detection,
        min_face_presence_confidence=min_detection,
        output_face_blendshapes=True,
    )
    return vision.FaceLandmarker.create_from_options(options)


def blendshapes(landmarker: vision.FaceLandmarker, rgb: np.ndarray) -> np.ndarray | None:
    """Return the 52 blendshape scores in [0, 1], or None when no face is found."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = landmarker.detect(image)
    if not result.face_blendshapes:
        return None
    scores = result.face_blendshapes[0]
    if len(scores) != N_BLENDSHAPES:
        raise ValueError(f"expected {N_BLENDSHAPES} blendshapes, got {len(scores)}")
    return np.array([c.score for c in scores], dtype=np.float32)


def blendshape_dict(landmarker: vision.FaceLandmarker, rgb: np.ndarray) -> dict[str, float] | None:
    """Named scores in MediaPipe's fixed order (the same order as `blendshapes`)."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = landmarker.detect(image)
    if not result.face_blendshapes:
        return None
    return {c.category_name: c.score for c in result.face_blendshapes[0]}
