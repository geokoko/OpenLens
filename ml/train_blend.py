"""Train the blendshape classifier (52 MediaPipe scores -> 7 expressions).

Inputs are quantised to one byte per blendshape (the on-device and on-wire
format), so the classifier sees exactly what the glasses produce. Images
where MediaPipe found no face are excluded from training; at evaluation
their probabilities are NaN and coverage is reported separately.

Model: gradient-boosted trees (scikit-learn HistGradientBoosting). Chosen on
the validation split over logistic regression (52.7%) and MLPs of 25k-1.1M
parameters (54-56%); trees reach 59-60% on covered validation images.
Prediction cost is linear in the number of trees (one laptop thread: 12, 24,
42 ms per face for 300, 600, 1000 rounds), so the smallest model within
--within of the best validation accuracy is kept.

Outputs in artifacts/: blend.joblib, blend_probs.npz, blend.json
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ml.data import ARTIFACTS, CLASSES


def quantise(x: np.ndarray) -> np.ndarray:
    """Blendshape scores in [0,1] -> uint8, the 52-byte wire/device format."""
    return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)


def load(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(ARTIFACTS / f"blendshapes_{split}.npz")
    return quantise(d["x"]), d["found"], d["y"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, nargs="+", default=[150, 300, 600, 1000])
    ap.add_argument("--within", type=float, default=0.005,
                    help="keep the smallest model within this validation accuracy of the best "
                         "(prediction cost grows linearly with the number of trees)")
    args = ap.parse_args()
    data = {s: load(s) for s in ("train", "val", "test")}
    xtr, ftr, ytr = data["train"]
    xv, fv, yv = data["val"]

    fitted = []
    for iters in args.iters:
        t0 = time.perf_counter()
        model = HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.05, early_stopping=False,
                                               random_state=0).fit(xtr[ftr], ytr[ftr])
        acc = model.score(xv[fv], yv[fv])
        print(f"iters {iters}: val acc (covered) {acc:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
        fitted.append((acc, iters, model))
    top = max(a for a, _, _ in fitted)
    acc, iters, model = min((f for f in fitted if f[0] >= top - args.within), key=lambda f: f[1])
    joblib.dump(model, ARTIFACTS / "blend.joblib")

    out: dict[str, np.ndarray] = {}
    summary: dict[str, object] = dict(model="HistGradientBoosting", iters=iters, val_acc_covered=acc)
    for split in ("val", "test"):
        x, f, y = data[split]
        probs = np.full((len(x), len(CLASSES)), np.nan, dtype=np.float32)
        probs[f] = model.predict_proba(x[f])
        out[split], out[f"{split}_y"], out[f"{split}_found"] = probs, y, f
        summary[f"{split}_coverage"] = float(f.mean())
        summary[f"{split}_acc_covered"] = float((probs[f].argmax(1) == y[f]).mean())
    np.savez_compressed(ARTIFACTS / "blend_probs.npz", **out)
    (ARTIFACTS / "blend.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
