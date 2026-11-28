"""Record a labelled head-cue session with the workstation webcam.

A window shows the camera and a prompt ("NOD", "SHAKE", "TALK", ...). The
prompts come in a shuffled order and their times are the labels, so no
manual annotation is needed. Output, in datasets/gestures/<session>/:

  video.avi    640x480 MJPEG at the camera's rate (30 fps)
  frames.json  capture time of every frame (s from the start)
  labels.json  prompt segments [{label, start, end}] and session notes

The recordings show the person recording and stay on this machine
(datasets/ is not committed).

  python -m ml.record_gestures --session near1             # about 4 minutes
  python -m ml.record_gestures --session far1 --distance far --no-approach
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import date

import cv2
import numpy as np

from ml.data import ROOT

OUT = ROOT / "datasets" / "gestures"
PROMPTS = {  # label: (text on screen, seconds)
    "nod": ("NOD 'yes' (once or twice, naturally)", 4.0),
    "shake": ("SHAKE your head 'no' (naturally)", 4.0),
    "still": ("Look at the camera, stay relaxed", 4.0),
    "talk": ("TALK out loud while looking at the camera", 5.0),
    "away": ("TURN your head away (left or right) and hold", 4.0),
}
APPROACH = [("back", "STEP BACK about one metre", 4.0), ("hold", "Stay there, look at the camera", 2.0),
            ("closer", "COME BACK to your seat", 4.0), ("rest", "Settle, look at the camera", 2.0)]
REST = ("rest", "relax, look at the camera", 2.0)


def plan(reps: int, approach: int, seed: int) -> list[tuple[str, str, float]]:
    rng = random.Random(seed)
    order = [label for label in PROMPTS for _ in range(reps)]
    rng.shuffle(order)
    steps = [("rest", "Get ready: look at the camera", 4.0)]
    for label in order:
        steps += [(label, *PROMPTS[label]), REST]
    for _ in range(approach):
        steps += APPROACH
    return steps


def draw(frame: np.ndarray, text: str, left: float, progress: float) -> np.ndarray:
    view = cv2.flip(frame, 1)
    h, w = view.shape[:2]
    cv2.rectangle(view, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.putText(view, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(view, f"{left:3.1f}s", (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.rectangle(view, (0, h - 8), (int(w * progress), h), (0, 200, 0), -1)
    return view


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="folder name, e.g. near1")
    ap.add_argument("--source", default="0", help="camera index or a video file (dry run)")
    ap.add_argument("--reps", type=int, default=6, help="repetitions of each prompt")
    ap.add_argument("--approach", type=int, default=3, help="step-back/come-back rounds")
    ap.add_argument("--no-approach", action="store_true")
    ap.add_argument("--distance", default="near", help="note stored with the session (near: seated, far: ~1.5 m)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--speed", type=float, default=1.0, help="dry runs only: shorten every prompt")
    ap.add_argument("--headless", action="store_true", help="no window (dry runs)")
    args = ap.parse_args()

    out = OUT / args.session
    if out.exists():
        ap.error(f"{out} exists; choose another --session")
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1 << 30)
    steps = plan(args.reps, 0 if args.no_approach else args.approach, seed)

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if isinstance(src, int) else cv2.VideoCapture(src)
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {args.source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out.mkdir(parents=True)
    writer = cv2.VideoWriter(str(out / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 480))
    times: list[float] = []
    segments: list[dict] = []
    total = sum(s[2] for s in steps) / args.speed
    print(f"{len(steps)} prompts, about {total / 60:.1f} minutes. Press q to abort.")

    t0 = time.monotonic()
    aborted = False
    try:
        for label, text, seconds in steps:
            seconds /= args.speed
            start = time.monotonic() - t0
            while (now := time.monotonic() - t0) < start + seconds:
                ok, frame = cap.read()
                if not ok and not isinstance(src, int):  # dry run: loop the video file
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok:
                    print("camera stopped delivering frames; keeping what was recorded")
                    raise KeyboardInterrupt
                if frame.shape[:2] != (480, 640):
                    frame = cv2.resize(frame, (640, 480))
                times.append(time.monotonic() - t0)
                writer.write(frame)
                if not args.headless:
                    cv2.imshow("record", draw(frame, text, start + seconds - now, now / total))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        aborted = True
                        raise KeyboardInterrupt
            segments.append(dict(label=label, start=round(start, 3), end=round(time.monotonic() - t0, 3)))
    except KeyboardInterrupt:
        aborted = True
    finally:
        cap.release()
        writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    (out / "frames.json").write_text(json.dumps([round(t, 4) for t in times]))
    (out / "labels.json").write_text(json.dumps(dict(
        session=args.session, date=str(date.today()), distance=args.distance, seed=seed, fps=fps,
        complete=not aborted, segments=segments), indent=1))
    rate = len(times) / max(times[-1], 1e-9) if times else 0
    print(f"{'ABORTED, kept' if aborted else 'saved'} {len(times)} frames ({rate:.1f} fps) and "
          f"{len(segments)} segments to {out}")


if __name__ == "__main__":
    main()
