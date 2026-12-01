"""Pi stage timings for an on-glasses classifier that takes a larger face crop.

device/bench.py measures every stage for FER2013's 48x48 crop. A model trained
on another crop size changes three of them: the crop itself, its JPEG, and the
classifier. This measures those, one thread, on the same reference frame, and
writes them in bench.json's format so that ml/analyze_video.py can swap them in.

  python -m device.bench_crop --image clips/marta_frame.png --crop 96 --input 96 \
      --model artifacts/deploy_video_c96/student_v2_int8.onnx --out bench_pi_c96.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from device.bench import bench
from device.glasses import LORES_SIZE, MAIN_SIZE, CnnClassifier, Detector, face_crop


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--crop", type=int, required=True)
    ap.add_argument("--input", type=int, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    main_grey = cv2.cvtColor(cv2.resize(cv2.imread(args.image), MAIN_SIZE), cv2.COLOR_BGR2YUV_I420)[: MAIN_SIZE[1]]
    cv2.setNumThreads(1)
    found = Detector(1)(cv2.resize(main_grey, LORES_SIZE, interpolation=cv2.INTER_AREA))
    if found is None:
        raise SystemExit("no face in the reference frame")
    crop = face_crop(main_grey, found[0], size=args.crop)
    clf = CnnClassifier(1, args.model, args.input)
    report = dict(
        crop=args.crop, input=args.input, model=args.model.name,
        threads_1={
            "crop": bench(face_crop, main_grey, found[0], 0.2, args.crop, n=args.n),
            "jpeg_crop_q90": bench(cv2.imencode, ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90], n=args.n),
            "cnn_student_v2_int8": bench(clf, crop, n=args.n),
        },
        sizes_bytes={"crop_jpeg_q90": len(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]), "crop_raw": crop.nbytes},
    )
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: round(v["p50_ms"], 1) for k, v in report["threads_1"].items()} | report["sizes_bytes"]))


if __name__ == "__main__":
    main()
