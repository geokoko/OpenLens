"""Per-stage micro-benchmark on the Pi Zero 2 W.

Captures one frame with a face in view (or loads --image), then times each
pipeline stage in isolation with 1 and 4 threads, and records payload sizes.
The results feed the energy model (ml/energy.py).

  python -m device.bench --out bench_pi.json            # Pi Camera
  python -m device.bench --image face.jpg --out x.json  # any machine
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from device.glasses import (  # noqa: E402
    LORES_SIZE, MAIN_SIZE, SCAN_SIZE, BlendClassifier, Camera, CnnClassifier, Detector, face_crop,
)

DEPLOY = ROOT / "artifacts" / "deploy"


def head_step(found):
    """One CueTracker update per call, on a fresh 10 Hz clock (all three cues evaluated)."""
    from device.cues import CueTracker

    tracker, clock = CueTracker(), iter(range(10**9))
    return lambda: tracker.update(next(clock) / 10, found[0], found[2])


def bench(fn, *args, n: int, warmup: int = 3) -> dict:
    for _ in range(warmup):
        fn(*args)
    wall, cpu = [], []
    for _ in range(n):
        w0, c0 = time.perf_counter(), time.process_time()
        fn(*args)
        wall.append(time.perf_counter() - w0)
        cpu.append(time.process_time() - c0)
    a = np.array(wall) * 1000
    return dict(n=n, mean_ms=float(a.mean()), p50_ms=float(np.median(a)), p95_ms=float(np.percentile(a, 95)),
                cpu_ms=float(np.mean(cpu) * 1000))


def blend_error() -> str | None:
    """Why the blendshape route cannot run here, or None.

    MediaPipe's wheel aborts the whole process on a CPU without the AES
    instructions (such as the Pi Zero 2 W's), so it is tried in a child.
    """
    code = "from device.glasses import BlendClassifier; BlendClassifier(1)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if r.returncode == 0:
        return None
    lines = [x for x in r.stderr.splitlines() if x.strip()]
    fatal = next((x for x in lines if "FATAL" in x), lines[-1] if lines else "")
    return f"exit {r.returncode}: {fatal.strip()}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="use this image instead of the Pi Camera")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default="bench.json")
    args = ap.parse_args()

    report: dict = dict(machine=platform.machine(), python=platform.python_version(),
                        cpu=Path("/proc/cpuinfo").read_text().count("processor") if Path("/proc/cpuinfo").exists() else None)

    if args.image:
        bgr = cv2.resize(cv2.imread(args.image), MAIN_SIZE)
        main_yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        lores = cv2.resize(main_yuv[: MAIN_SIZE[1]], LORES_SIZE, interpolation=cv2.INTER_AREA)
    else:
        cam = Camera("picamera2")
        for fps in (2.0, 5.0, 15.0):
            cam.set_rate(fps)
            time.sleep(1.0)
            report[f"capture_{fps:g}fps"] = bench(cam.read, n=min(args.n, 20), warmup=2)
        cam.set_rate(5.0)
        time.sleep(1.0)
        print("Look at the camera: capturing the reference frame in 3 s...", flush=True)
        time.sleep(3)
        main_yuv, lores = cam.read()
        cam.close()
        cv2.imwrite("bench_frame.jpg", cv2.cvtColor(main_yuv, cv2.COLOR_YUV2BGR_I420))

    error = blend_error()
    if error:
        report["blend_error"] = error
        print("blendshape route skipped:", error, flush=True)

    main_grey = main_yuv[: MAIN_SIZE[1]]
    bgr = cv2.cvtColor(main_yuv, cv2.COLOR_YUV2BGR_I420)
    scan = cv2.resize(lores, SCAN_SIZE, interpolation=cv2.INTER_AREA)

    sizes = {}
    for q in (50, 80):
        sizes[f"frame_jpeg_q{q}"] = len(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])[1])
    sizes["frame_raw_yuv420"] = main_yuv.nbytes

    for threads in (1, 4):
        cv2.setNumThreads(threads)
        det = Detector(threads)
        found = det(lores)
        if found is None:
            raise SystemExit("no face in the reference frame; retry while facing the camera")
        crop = face_crop(main_grey, found[0])
        cv2.imwrite("bench_crop.png", crop)
        sizes["crop_jpeg_q90"] = len(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])[1])
        sizes["crop_raw"] = crop.nbytes
        sizes["blendshapes"] = 52
        sizes["label"] = 2
        stages = {
            "detect_scan_160x120": bench(det, scan, n=args.n),
            "detect_engaged_320x240": bench(det, lores, n=args.n),
            "detect_full_640x480": bench(det, main_grey, n=args.n),
            "crop": bench(face_crop, main_grey, found[0], n=args.n),
            "jpeg_frame_q80": bench(cv2.imencode, ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80], n=args.n),
            "jpeg_crop_q90": bench(cv2.imencode, ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90], n=args.n),
            "yuv_to_bgr": bench(cv2.cvtColor, main_yuv, cv2.COLOR_YUV2BGR_I420, n=args.n),
            "head_cues": bench(head_step(found), n=args.n),
        }
        for model in sorted(DEPLOY.glob("student*.onnx")):  # every exported student, FP32 and INT8
            clf = CnnClassifier(threads, model)
            stages[f"cnn_{model.stem}"] = bench(clf, crop, n=args.n)
            del clf
        if not error:
            blend = BlendClassifier(threads)
            feats = blend.features(crop)
            stages["blendshapes"] = bench(blend.features, crop, n=args.n)
            if feats is not None:
                stages["trees"] = bench(blend.classify, feats, n=args.n)
            report["blend_face_found"] = feats is not None
        # Capture is timed above at 5 fps on the Pi; with --image it costs nothing.
        # Without a camera (--image) capture is not measured and counts as free:
        # the camera's ISP writes frames to memory without the CPU.
        stages["capture"] = report.get("capture_5fps", dict(n=0, mean_ms=0.0, p50_ms=0.0, p95_ms=0.0, cpu_ms=0.0))
        report["capture_measured"] = "capture_5fps" in report
        report[f"threads_{threads}"] = stages
        # Free this round's models before the next (the Pi has 512 MB).
        det = blend = None  # noqa: F841
        gc.collect()
        print(threads, json.dumps({k: round(v["mean_ms"], 2) for k, v in stages.items()}), flush=True)

    report["sizes_bytes"] = sizes
    report["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("sizes", sizes, "peak RSS MB", round(report["peak_rss_mb"], 1))


if __name__ == "__main__":
    main()
