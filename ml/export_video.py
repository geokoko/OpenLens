"""Export the video-trained models (ml/train_video.py) the way ml/export.py exports the photograph ones.

They go to artifacts/deploy_video/ under the same file names, so the glasses
and the companion can be pointed at either set; artifacts/deploy/ is left as
it is. For each architecture the seed is the one with the best validation
score of its training run. The on-glasses model is quantised to INT8 with
every layer quantised, so that it costs the Pi what the photograph model costs
(keeping the first and last layers in floating point took 22.5 ms per face
there instead of 16.4 ms, for 0.3 points on validation). The recipe is chosen
on FER2013 validation plus the video validation frames, with 500 random
training images for calibration.

  python -m ml.export_video --video ravdess cremad
      -> artifacts/deploy_video/student_v2_int8.onnx, teacher_fp32.onnx, and artifacts/video_models.json

Then:  python -m device.glasses --cnn-model artifacts/deploy_video/student_v2_int8.onnx ...
       python -m server.companion --deploy artifacts/deploy_video
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ml.data import ARTIFACTS, load_split
from ml.eval_video import CONDITIONS, load_frames, metrics
from ml.export import RECIPES, SEEDS, cnn_input, export, quantise_int8
from ml.train_cnn import ARCHS, build
from ml.train_video import SPLITS, video_set

DEPLOY_VIDEO = ARTIFACTS / "deploy_video"


def onnx_probs(path: Path, crops: np.ndarray, size: int, tta: bool = False) -> np.ndarray:
    """Class probabilities of 48x48 crops; tta adds the mirrored pass the companion uses."""
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = cnn_input(crops, size)
    z = np.concatenate([sess.run(None, {"x": x[i:i + 256]})[0] for i in range(0, len(x), 256)])
    if tta:
        flipped = np.ascontiguousarray(x[..., ::-1])
        z = (z + np.concatenate([sess.run(None, {"x": flipped[i:i + 256]})[0] for i in range(0, len(x), 256)])) / 2
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", nargs="+", choices=SPLITS, required=True)
    ap.add_argument("--archs", nargs="+", choices=ARCHS, default=["student_v2", "teacher"])
    args = ap.parse_args()
    sets = sorted(set(args.video))
    DEPLOY_VIDEO.mkdir(parents=True, exist_ok=True)
    x_train, _ = load_split("train")
    x_val, y_val = load_split("val")
    x_test, y_test = load_split("test")
    vals = [load_frames(SPLITS[s]["val"], s) for s in sets]
    xv = np.concatenate([x_val] + [d["crops"][d["found"][:, 0], 0] for d in vals])
    yv = np.concatenate([y_val] + [d["y"][d["found"][:, 0]] for d in vals])
    tests = {s: load_frames(SPLITS[s]["test"], s) for s in SPLITS}

    report: dict = {}
    for arch in args.archs:
        size, tta = ARCHS[arch].input, arch == "teacher"
        runs = {s: json.loads((ARTIFACTS / f"video_{arch}_{'+'.join(sets)}_s{s}.json").read_text()) for s in SEEDS}
        seed = max(runs, key=lambda s: max(h["mean"] for h in runs[s]["history"]))
        name = f"video_{arch}_{'+'.join(sets)}_s{seed}"
        model = build(arch).eval()
        model.load_state_dict(torch.load(ARTIFACTS / f"{name}.pt", map_location="cpu"))
        fp32 = DEPLOY_VIDEO / f"{arch}_fp32.onnx"
        export(model, torch.zeros(1, 1, size, size), fp32)
        entry: dict = dict(checkpoint=name, video=sets, input=size, files={"fp32": fp32.name})
        if arch.startswith("student"):
            pool = np.concatenate([x_train] + [video_set(s)[0] for s in sets])
            calib = cnn_input(pool[np.random.default_rng(0).choice(len(pool), 500, replace=False)], size)
            int8 = DEPLOY_VIDEO / f"{arch}_int8.onnx"
            full = {n: r for n, r in RECIPES.items() if not r.get("keep_ends")}
            entry["quantisation"] = quantise_int8(fp32, int8, calib, cnn_input(xv, size), yv, full)
            entry["files"]["int8"], entry["int8_bytes"] = int8.name, int8.stat().st_size
        for label, fname in entry["files"].items():
            path = DEPLOY_VIDEO / fname
            fer = float((onnx_probs(path, x_test, size, tta).argmax(1) == y_test).mean())
            entry[label] = dict(fer_test=fer, test={})
            line = f"{arch} {label}: FER2013 test {fer:.1%}"
            for s, d in tests.items():
                entry[label]["test"][s] = {c: metrics(onnx_probs(path, d["crops"][:, i], size, tta), d, d["found"][:, i])
                                           for i, c in enumerate(CONDITIONS)}
                n = entry[label]["test"][s]["near"]
                line += f" | {s} test: {n['acc7']:.1%} per frame, {n['acc7_clip']:.1%} per clip, moods {n['mood']:.1%}"
            print(line, flush=True)
        report[arch] = entry
    (ARTIFACTS / "video_models.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {DEPLOY_VIDEO} from {[e['checkpoint'] for e in report.values()]}")


if __name__ == "__main__":
    main()
