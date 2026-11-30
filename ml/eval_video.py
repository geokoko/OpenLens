"""Accuracy on labelled video: RAVDESS speech clips through the glasses' pipeline.

FER2013 is photographs. RAVDESS (Livingstone and Russo, 2018; CC BY-NC-SA 4.0,
https://zenodo.org/records/1188976) is video of actors saying a sentence with a
stated expression, so it gives the classifier labelled faces in motion that it
never saw. Nothing is tuned on it. The clips are not redistributed.

Three steps, so that the glasses' part can run on the Pi itself:

  python -m ml.eval_video prepare [01 02]  # desktop: clips -> 4 Hz 640x480 MJPEG + labels
  python -m ml.eval_video glasses 01 02    # Pi or desktop: detector, crop, INT8 classifier
  python -m ml.eval_video score            # desktop: larger model on the same crops, tables

Each frame is scored twice: as recorded (head and shoulders, "near") and
shrunk so that the face is as wide as the glasses see it at about one metre
("far", FAR_FACE_PX in the 640x480 image).
"""

from __future__ import annotations

import json
import platform
import re
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAV = ROOT / "datasets" / "ravdess"
ARTIFACTS = ROOT / "artifacts"
MAIN_SIZE, LORES_SIZE = (640, 480), (320, 240)
RATE = 4  # frames per second, as in ENGAGED
FAR_FACE_PX = 80  # face width in the main image at about 1 m (40 px is about 2 m)
NAME = re.compile(r"(0[12])-01-(0[1-8])-(0[12])-(0[12])-(0[12])-(\d\d)\.mp4")
# RAVDESS emotion code -> index in ml.data.CLASSES (angry, disgust, fear, happy, sad, surprise, neutral).
# 2 is "calm", which FER2013 does not have; it counts as neutral for the moods only.
EMOTION = {1: 6, 2: 6, 3: 3, 4: 4, 5: 0, 6: 2, 7: 1, 8: 5}
CALM = 2
CONDITIONS = ("near", "far")


def grey_main(bgr: np.ndarray) -> np.ndarray:
    """The grey main image exactly as device.glasses.Camera produces it from a replayed file."""
    return cv2.cvtColor(cv2.resize(bgr, MAIN_SIZE), cv2.COLOR_BGR2YUV_I420)[: MAIN_SIZE[1]]


def shrink(main: np.ndarray, factor: float) -> np.ndarray:
    """The same picture from further away: scaled down on a mid-grey 640x480 canvas."""
    w, h = round(MAIN_SIZE[0] * factor), round(MAIN_SIZE[1] * factor)
    out = np.full((MAIN_SIZE[1], MAIN_SIZE[0]), 128, np.uint8)
    y0, x0 = (MAIN_SIZE[1] - h) // 2, (MAIN_SIZE[0] - w) // 2
    out[y0:y0 + h, x0:x0 + w] = cv2.resize(main, (w, h), interpolation=cv2.INTER_AREA)
    return out


def prepare(only: list[str]) -> None:
    from device.glasses import Detector

    rows, widths = [], []
    det = Detector(4)
    for z in sorted((RAV / "zips").glob("Video_Speech_Actor_*.zip")):
        actor = z.stem[-2:]
        if only and actor not in only:
            continue
        with zipfile.ZipFile(z) as zf:
            pick: dict[str, str] = {}  # one file per trial; the video-only copy (02) when both exist
            for n in sorted(zf.namelist()):
                m = NAME.fullmatch(Path(n).name)
                if m and m.group(6) == actor:
                    pick[Path(n).name[3:]] = n
            writer = cv2.VideoWriter(str(RAV / f"actor{actor}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), RATE, MAIN_SIZE)
            writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
            tmp = RAV / "clip.mp4"
            for key, n in sorted(pick.items()):
                m = NAME.fullmatch("02-" + key)
                tmp.write_bytes(zf.read(n))
                cap = cv2.VideoCapture(str(tmp))
                fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
                i, nxt = 0, 0.0
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    if i >= nxt:
                        h, w = bgr.shape[:2]
                        cw = min(w, h * 4 // 3)  # centre crop to the camera's 4:3
                        x0 = (w - cw) // 2
                        frame = cv2.resize(bgr[:, x0:x0 + cw], MAIN_SIZE, interpolation=cv2.INTER_AREA)
                        writer.write(frame)
                        rows.append(dict(actor=actor, clip=key[:-4], emotion=int(m.group(2)), intensity=int(m.group(3))))
                        if len(rows) % 5 == 0:
                            d = det(cv2.resize(grey_main(frame), LORES_SIZE, interpolation=cv2.INTER_AREA))
                            if d is not None:
                                widths.append(float(d[0][2]))
                        nxt += fps / RATE
                    i += 1
                cap.release()
            tmp.unlink(missing_ok=True)
            writer.release()
        print(f"actor {actor}: {len(pick)} clips, {sum(r['actor'] == actor for r in rows)} frames", flush=True)
    median = float(np.median(widths))
    (RAV / "frames.json").write_text(json.dumps(dict(rate=RATE, median_face_px=median, far_face_px=FAR_FACE_PX,
                                                    shrink=FAR_FACE_PX / median, rows=rows)))
    print(f"{len(rows)} frames, median face width {median:.0f} px, shrink factor for 'far' {FAR_FACE_PX / median:.2f}")


def glasses(actors: list[str], threads: int) -> None:
    from device.glasses import CnnClassifier, Detector, face_crop

    meta = json.loads((RAV / "frames.json").read_text())
    det, clf = Detector(threads), CnnClassifier(threads)
    for actor in actors:
        n = sum(r["actor"] == actor for r in meta["rows"])
        found = np.zeros((n, 2), bool)
        probs = np.zeros((n, 2, 7), np.float32)
        crops = np.zeros((n, 2, 48, 48), np.uint8)
        width = np.zeros((n, 2), np.float32)
        cap = cv2.VideoCapture(str(RAV / f"actor{actor}.avi"))
        t0, i = time.time(), 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            main = grey_main(bgr)
            for c, img in enumerate((main, shrink(main, meta["shrink"]))):
                d = det(cv2.resize(img, LORES_SIZE, interpolation=cv2.INTER_AREA))
                if d is None:
                    continue
                crop = face_crop(img, d[0])
                found[i, c], crops[i, c], width[i, c], probs[i, c] = True, crop, d[0][2], clf(crop)
            i += 1
        cap.release()
        if i != n:
            raise RuntimeError(f"actor {actor}: read {i} frames, labels list {n}")
        np.savez_compressed(RAV / f"glasses_{actor}.npz", found=found, probs=probs, crops=crops, width=width,
                            seconds=time.time() - t0, machine=platform.machine())
        print(f"actor {actor}: {n} frames in {time.time() - t0:.0f} s on {platform.machine()}", flush=True)


def score() -> None:
    from ml.data import CLASS_TO_MOOD, CLASSES
    from server.companion import Models

    meta = json.loads((RAV / "frames.json").read_text())
    tau = json.loads((ARTIFACTS / "analysis.json").read_text())["cascade"]["student_v2_int8"]["tau_star"]
    actors = sorted({r["actor"] for r in meta["rows"]})
    parts = [np.load(RAV / f"glasses_{a}.npz") for a in actors]
    found = np.concatenate([p["found"] for p in parts])
    student = np.concatenate([p["probs"] for p in parts])
    crops = np.concatenate([p["crops"] for p in parts])
    width = np.concatenate([p["width"] for p in parts])
    rows = [r for a in actors for r in meta["rows"] if r["actor"] == a]
    y = np.array([EMOTION[r["emotion"]] for r in rows])
    calm = np.array([r["emotion"] == CALM for r in rows])
    strong = np.array([r["intensity"] == 2 for r in rows])
    actor = np.array([r["actor"] for r in rows])
    clip = np.array([r["actor"] + "/" + r["clip"] for r in rows])
    models = Models()
    out = dict(source="RAVDESS speech, video", actors=actors, clips=int(len(set(clip))), frames=int(len(rows)), rate=meta["rate"],
               tau=tau, machine=str(parts[0]["machine"]), glasses_seconds=float(sum(float(p["seconds"]) for p in parts)),
               shrink=meta["shrink"], conditions={})
    for c, name in enumerate(CONDITIONS):
        ok = found[:, c]
        teacher = np.zeros_like(student[:, c])
        for i in np.flatnonzero(ok):
            teacher[i] = models.teacher_probs(crops[i, c])
        esc = ok & (student[:, c].max(1) < tau)
        cascade = np.where(esc[:, None], teacher, student[:, c])
        res = dict(face_px=float(np.median(width[ok, c])), found=float(ok.mean()), escalated=float(esc[ok].mean()))
        for label, p in (("student", student[:, c]), ("teacher", teacher), ("cascade", cascade)):
            pred = p.argmax(1)
            seven = ok & ~calm  # the seven expressions FER2013 has
            mood_ok = CLASS_TO_MOOD[pred] == CLASS_TO_MOOD[y]
            clips7, clipsm = [], []
            for k in sorted(set(clip)):  # one answer per clip: mean probability over its frames with a face
                m = (clip == k) & ok
                if m.any():
                    mean = p[m].mean(0)
                    clipsm.append(CLASS_TO_MOOD[mean.argmax()] == CLASS_TO_MOOD[y[m][0]])
                    if not calm[m][0]:
                        clips7.append(mean.argmax() == y[m][0])
            res[label] = dict(
                acc7=float((pred == y)[seven].mean()), mood=float(mood_ok[ok].mean()),
                acc7_missed_wrong=float(((pred == y) & ok)[~calm].mean()), mood_missed_wrong=float((mood_ok & ok).mean()),
                acc7_clip=float(np.mean(clips7)), mood_clip=float(np.mean(clipsm)),
                acc7_normal=float((pred == y)[seven & ~strong].mean()), acc7_strong=float((pred == y)[seven & strong].mean()),
                acc7_by_actor={a: float((pred == y)[seven & (actor == a)].mean()) for a in actors},
                per_class={CLASSES[k]: float((pred == y)[seven & (y == k)].mean()) for k in range(7) if (seven & (y == k)).any()},
                predicted_share={CLASSES[k]: float((pred[ok] == k).mean()) for k in range(7)},
                neutral_called_negative=float((CLASS_TO_MOOD[pred] == 0)[ok & (y == 6)].mean()),
            )
        res["majority7"] = float(np.bincount(y[ok & ~calm]).max() / (ok & ~calm).sum())
        res["majority_mood"] = float(np.bincount(CLASS_TO_MOOD[y[ok]]).max() / ok.sum())
        out["conditions"][name] = res
        s, t, k = res["student"], res["teacher"], res["cascade"]
        print(f"{name}: face {res['face_px']:.0f} px, found {res['found']:.1%}, escalated {res['escalated']:.1%}")
        for label, r in (("glasses", s), ("larger", t), ("cascade", k)):
            print(f"  {label:8s} 7 classes {r['acc7']:.1%} per frame, {r['acc7_clip']:.1%} per clip | moods {r['mood']:.1%} per frame, "
                  f"{r['mood_clip']:.1%} per clip | neutral called negative {r['neutral_called_negative']:.1%}")
        print(f"  majority baseline: 7 classes {res['majority7']:.1%}, moods {res['majority_mood']:.1%}")
        print("  glasses per class:", {a: round(b, 2) for a, b in s["per_class"].items()})
        print("  glasses answers:  ", {a: round(b, 2) for a, b in s["predicted_share"].items()})
    (ARTIFACTS / "video_accuracy.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {ARTIFACTS / 'video_accuracy.json'}")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "prepare":
        prepare(sys.argv[2:])
    elif step == "glasses":
        glasses(sys.argv[2:-1] if sys.argv[-1].startswith("--threads=") else sys.argv[2:],
                int(sys.argv[-1].split("=")[1]) if sys.argv[-1].startswith("--threads=") else 4)
    elif step == "score":
        score()
    else:
        sys.exit(__doc__)
