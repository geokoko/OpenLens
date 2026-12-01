"""Export a video-trained classifier (ml/train_video.py) as the INT8 file the glasses run.

The seed is the one with the best validation score of its training run. The
INT8 recipe is chosen on FER2013 validation plus the video validation frames,
with 500 random training images for calibration. The photograph-only model in
artifacts/deploy/student_v2_int8.onnx is left as it is.

  python -m ml.export_video --video ravdess cremad
      -> artifacts/deploy/student_v2_video_int8.onnx and artifacts/video_model.json

Then, on the Pi: python -m ml.eval_video glasses ravdess 01 02 03 04 \
    --model artifacts/deploy/student_v2_video_int8.onnx --tag video
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import onnxruntime as ort
import torch

from ml.data import ARTIFACTS, load_split
from ml.eval_video import CONDITIONS, load_frames, metrics
from ml.export import DEPLOY, SEEDS, cnn_input, export, onnx_accuracy, quantise_int8
from ml.train_cnn import ARCHS, build
from ml.train_video import SPLITS, video_set


def onnx_probs(path, crops: np.ndarray, size: int) -> np.ndarray:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = cnn_input(crops, size)
    z = np.concatenate([sess.run(None, {"x": x[i:i + 256]})[0] for i in range(0, len(x), 256)])
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=[a for a in ARCHS if a.startswith("student")], default="student_v2")
    ap.add_argument("--video", nargs="+", choices=SPLITS, required=True)
    args = ap.parse_args()
    sets, size = sorted(set(args.video)), ARCHS[args.arch].input
    runs = {s: json.loads((ARTIFACTS / f"video_{args.arch}_{'+'.join(sets)}_s{s}.json").read_text()) for s in SEEDS}
    seed = max(runs, key=lambda s: max(h["mean"] for h in runs[s]["history"]))
    name = f"video_{args.arch}_{'+'.join(sets)}_s{seed}"

    model = build(args.arch).eval()
    model.load_state_dict(torch.load(ARTIFACTS / f"{name}.pt", map_location="cpu"))
    fp32, int8 = DEPLOY / f"{args.arch}_video_fp32.onnx", DEPLOY / f"{args.arch}_video_int8.onnx"
    export(model, torch.zeros(1, 1, size, size), fp32)

    x_train, _ = load_split("train")
    x_val, y_val = load_split("val")
    x_test, y_test = load_split("test")
    pool = np.concatenate([x_train] + [video_set(s)[0] for s in sets])
    calib = cnn_input(pool[np.random.default_rng(0).choice(len(pool), 500, replace=False)], size)
    vals = [load_frames(SPLITS[s]["val"], s) for s in sets]
    xv = np.concatenate([x_val] + [d["crops"][d["found"][:, 0], 0] for d in vals])
    yv = np.concatenate([y_val] + [d["y"][d["found"][:, 0]] for d in vals])
    report = dict(checkpoint=name, video=sets, input=size, int8=quantise_int8(fp32, int8, calib, cnn_input(xv, size), yv),
                  int8_bytes=int8.stat().st_size, fer_test={}, test={})
    for label, path in (("fp32", fp32), ("int8", int8)):
        report["fer_test"][label] = onnx_accuracy(path, cnn_input(x_test, size), y_test)
        report["test"][label] = {}
        for s in SPLITS:
            d = load_frames(SPLITS[s]["test"], s)
            report["test"][label][s] = {c: metrics(onnx_probs(path, d["crops"][:, i], size), d, d["found"][:, i])
                                        for i, c in enumerate(CONDITIONS)}
            n = report["test"][label][s]["near"]
            print(f"{label} {s} test: {n['acc7']:.1%} per frame, {n['acc7_clip']:.1%} per clip, moods {n['mood']:.1%}")
        print(f"{label} FER2013 test: {report['fer_test'][label]:.1%}")
    (ARTIFACTS / "video_model.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {int8} ({report['int8_bytes'] / 1024:.0f} KB, recipe {report['int8']['chosen']}) from {name}")


if __name__ == "__main__":
    main()
