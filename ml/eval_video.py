"""Accuracy on labelled video: acted speech clips through the glasses' pipeline.

FER2013 is photographs. Two open sets give the classifier labelled faces in
motion; neither is committed or redistributed here:

  ravdess  Livingstone and Russo, 2018, CC BY-NC-SA 4.0 (research use only):
           24 actors say a sentence with one of eight stated expressions.
  cremad   Cao et al., 2014, Open Database License: 91 actors, six expressions.

Three steps, so that the glasses' part can run on the Pi itself:

  python -m ml.fetch_ravdess 1-4                  # the clips, checksums verified
  python -m ml.eval_video prepare ravdess 01 02   # desktop: clips -> 4 Hz 640x480 MJPEG + labels, per actor
  python -m ml.eval_video glasses ravdess 01 02   # Pi or desktop: detector, crop, INT8 classifier
  python -m ml.eval_video score                   # desktop: larger model on the same crops, tables

`glasses --model FILE --tag NAME` runs another classifier file over the same
frames and keeps its results apart (glasses_NAME_<actor>.npz); `score --tag
NAME` then writes artifacts/video_accuracy_NAME.json.

`crops <dataset> <actors> --size 96` saves the same face crops at a higher
resolution (crops96_<actor>.npz), for models that take more than FER2013's
48x48 pixels; `load_frames(..., crop=96)` then returns those.

The paper's test set is RAVDESS actors 01 to 04 (TEST), run on the Pi; nothing
is tuned on it. ml/train_video.py trains on other actors.

Each frame is scored twice: as recorded (head and shoulders, "near") and
shrunk so that the face is as wide as the glasses see it at about one metre
("far", FAR_FACE_PX in the 640x480 image).
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import time
import zipfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ROOTS = {"ravdess": ROOT / "datasets" / "ravdess", "cremad": ROOT / "datasets" / "cremad"}
ARTIFACTS = ROOT / "artifacts"
MAIN_SIZE, LORES_SIZE = (640, 480), (320, 240)
RATE = 4  # frames per second, as in ENGAGED
FAR_FACE_PX = 80  # face width in the main image at about 1 m (40 px is about 2 m)
CONDITIONS = ("near", "far")
TEST = ("01", "02", "03", "04")  # RAVDESS actors

# Labels are indices in ml.data.CLASSES: angry, disgust, fear, happy, sad, surprise, neutral.
RAVDESS_NAME = re.compile(r"(0[12])-01-(0[1-8])-(0[12])-(0[12])-(0[12])-(\d\d)\.mp4")
RAVDESS_EMOTION = {1: 6, 2: 6, 3: 3, 4: 4, 5: 0, 6: 2, 7: 1, 8: 5}
RAVDESS_CALM = 2  # FER2013 has no "calm"; it counts as neutral for the moods only
CREMAD_NAME = re.compile(r"(\d{4})_([A-Z]{3})_(ANG|DIS|FEA|HAP|NEU|SAD)_(XX|LO|MD|HI)\.flv")
CREMAD_EMOTION = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "SAD": 4, "NEU": 6}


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


# ------------------------------------------------------------------ the two sets
def clips_ravdess(root: Path, actor: str) -> Iterator[tuple[str, Path, dict]]:
    """(clip id, video file, label) per trial; the video-only copy (02) when the zip has both."""
    with zipfile.ZipFile(root / "zips" / f"Video_Speech_Actor_{actor}.zip") as zf:
        pick: dict[str, str] = {}
        for n in sorted(zf.namelist()):
            m = RAVDESS_NAME.fullmatch(Path(n).name)
            if m and m.group(6) == actor:
                pick[Path(n).name[3:]] = n
        tmp = root / f"clip{actor}.mp4"
        try:
            for key, n in sorted(pick.items()):
                m = RAVDESS_NAME.fullmatch("02-" + key)
                tmp.write_bytes(zf.read(n))
                emotion = int(m.group(2))
                yield key[:-4], tmp, dict(y=RAVDESS_EMOTION[emotion], calm=emotion == RAVDESS_CALM, strong=m.group(3) == "02")
        finally:
            tmp.unlink(missing_ok=True)


def clips_cremad(root: Path, actor: str) -> Iterator[tuple[str, Path, dict]]:
    for f in sorted((root / "video").glob(f"{actor}_*.flv")):
        m = CREMAD_NAME.fullmatch(f.name)
        if m:
            yield f.stem, f, dict(y=CREMAD_EMOTION[m.group(3)], calm=False, strong=m.group(4) == "HI")


CLIPS = {"ravdess": clips_ravdess, "cremad": clips_cremad}


def rows_of(actor: str, root: Path) -> list[dict]:
    """One row per sampled frame: actor, clip, y (index in ml.data.CLASSES), calm, strong."""
    return json.loads((root / f"actor{actor}.json").read_text())


def results_file(root: Path, actor: str, tag: str = "") -> Path:
    return root / (f"glasses_{tag}_{actor}.npz" if tag else f"glasses_{actor}.npz")


def load_frames(actors, dataset: str = "ravdess", tag: str = "", crop: int = 48) -> dict:
    """Labels and the glasses' outputs for the given actors, concatenated in order."""
    root = ROOTS[dataset]
    rows = [r for a in actors for r in rows_of(a, root)]
    parts = [np.load(results_file(root, a, tag)) for a in actors]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("found", "probs", "crops", "width")}
    if crop != 48:  # the same faces at another resolution, with that run's own detections
        big = [np.load(root / f"crops{crop}_{a}.npz") for a in actors]
        out.update(crops=np.concatenate([b["crops"] for b in big]), found=np.concatenate([b["found"] for b in big]))
    out.update(
        y=np.array([r["y"] for r in rows]), calm=np.array([r["calm"] for r in rows]),
        strong=np.array([r["strong"] for r in rows]), actor=np.array([r["actor"] for r in rows]),
        clip=np.array([r["actor"] + "/" + r["clip"] for r in rows]),
        machine=str(parts[0]["machine"]), seconds=float(sum(float(p["seconds"]) for p in parts)))
    return out


def metrics(p: np.ndarray, d: dict, ok: np.ndarray) -> dict:
    """Accuracy of class probabilities p [N,7] on the frames where a face was found (ok)."""
    from ml.data import CLASS_TO_MOOD, CLASSES

    y, calm, clip, strong, actor = d["y"], d["calm"], d["clip"], d["strong"], d["actor"]
    pred = p.argmax(1)
    seven = ok & ~calm  # the expressions FER2013 has
    mood_ok = CLASS_TO_MOOD[pred] == CLASS_TO_MOOD[y]
    clips7, clipsm = [], []
    for k in sorted(set(clip)):  # one answer per clip: mean probability over its frames with a face
        m = (clip == k) & ok
        if m.any():
            mean = p[m].mean(0)
            clipsm.append(CLASS_TO_MOOD[mean.argmax()] == CLASS_TO_MOOD[y[m][0]])
            if not calm[m][0]:
                clips7.append(mean.argmax() == y[m][0])
    return dict(
        acc7=float((pred == y)[seven].mean()), mood=float(mood_ok[ok].mean()),
        acc7_missed_wrong=float(((pred == y) & ok)[~calm].mean()), mood_missed_wrong=float((mood_ok & ok).mean()),
        acc7_clip=float(np.mean(clips7)), mood_clip=float(np.mean(clipsm)),
        acc7_normal=float((pred == y)[seven & ~strong].mean()), acc7_strong=float((pred == y)[seven & strong].mean()),
        acc7_by_actor={str(a): float((pred == y)[seven & (actor == a)].mean()) for a in sorted(set(actor))},
        per_class={CLASSES[k]: float((pred == y)[seven & (y == k)].mean()) for k in range(7) if (seven & (y == k)).any()},
        predicted_share={CLASSES[k]: float((pred[ok] == k).mean()) for k in range(7)},
        neutral_called_negative=float((CLASS_TO_MOOD[pred] == 0)[ok & (y == 6)].mean()),
    )


# ------------------------------------------------------------------------ steps
def prepare(dataset: str, actors: list[str]) -> None:
    from device.glasses import Detector

    root = ROOTS[dataset]
    det, widths = Detector(4), []
    for actor in actors:
        if (root / f"actor{actor}.json").exists():
            print(f"actor {actor}: already prepared", flush=True)
            continue
        rows, clips = [], 0
        writer = cv2.VideoWriter(str(root / f"actor{actor}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), RATE, MAIN_SIZE)
        writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
        for clip, path, label in CLIPS[dataset](root, actor):
            clips += 1
            cap = cv2.VideoCapture(str(path))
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
                    rows.append(dict(actor=actor, clip=clip, **label))
                    if len(rows) % 5 == 0:
                        d = det(cv2.resize(grey_main(frame), LORES_SIZE, interpolation=cv2.INTER_AREA))
                        if d is not None:
                            widths.append(float(d[0][2]))
                    nxt += fps / RATE
                i += 1
            cap.release()
        writer.release()
        if not rows:
            (root / f"actor{actor}.avi").unlink(missing_ok=True)
            raise SystemExit(f"actor {actor}: no clips found under {root}")
        (root / f"actor{actor}.json").write_text(json.dumps(rows))
        print(f"actor {actor}: {clips} clips, {len(rows)} frames", flush=True)
    if not (root / "meta.json").exists():  # the "far" size is fixed once, from the first actors prepared
        median = float(np.median(widths))
        (root / "meta.json").write_text(json.dumps(dict(rate=RATE, median_face_px=median, far_face_px=FAR_FACE_PX,
                                                       shrink=FAR_FACE_PX / median, from_actors=actors)))


def glasses(dataset: str, actors: list[str], threads: int, model: Path | None = None, tag: str = "", crop: int = 48,
            size: int = 64) -> None:
    from device.glasses import CnnClassifier, Detector, face_crop

    if (model is None) != (tag == ""):
        raise SystemExit("--model and --tag go together: the default model's results carry no tag")
    root = ROOTS[dataset]
    meta = json.loads((root / "meta.json").read_text())
    det, clf = Detector(threads), CnnClassifier(threads, model, size) if model else CnnClassifier(threads)
    for actor in actors:
        n = len(rows_of(actor, root))
        found = np.zeros((n, 2), bool)
        probs = np.zeros((n, 2, 7), np.float32)
        crops = np.zeros((n, 2, crop, crop), np.uint8)
        width = np.zeros((n, 2), np.float32)
        cap = cv2.VideoCapture(str(root / f"actor{actor}.avi"))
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
                face = face_crop(img, d[0], size=crop)
                found[i, c], crops[i, c], width[i, c], probs[i, c] = True, face, d[0][2], clf(face)
            i += 1
        cap.release()
        if i != n:
            raise RuntimeError(f"actor {actor}: read {i} frames, labels list {n}")
        np.savez_compressed(results_file(root, actor, tag), found=found, probs=probs, crops=crops, width=width,
                            seconds=time.time() - t0, machine=platform.machine())
        print(f"actor {actor}: {n} frames in {time.time() - t0:.0f} s on {platform.machine()}", flush=True)


def crops(dataset: str, actors: list[str], size: int) -> None:
    """The glasses' detections again, keeping size x size crops (both face sizes)."""
    from device.glasses import Detector, face_crop

    root = ROOTS[dataset]
    meta = json.loads((root / "meta.json").read_text())
    det = Detector(4)
    for actor in actors:
        out = root / f"crops{size}_{actor}.npz"
        if out.exists():
            continue
        n = len(rows_of(actor, root))
        found, big = np.zeros((n, 2), bool), np.zeros((n, 2, size, size), np.uint8)
        cap = cv2.VideoCapture(str(root / f"actor{actor}.avi"))
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            main = grey_main(bgr)
            for c, img in enumerate((main, shrink(main, meta["shrink"]))):
                d = det(cv2.resize(img, LORES_SIZE, interpolation=cv2.INTER_AREA))
                if d is not None:
                    found[i, c], big[i, c] = True, face_crop(img, d[0], size=size)
            i += 1
        cap.release()
        if i != n:
            raise RuntimeError(f"actor {actor}: read {i} frames, labels list {n}")
        np.savez_compressed(out, found=found, crops=big)
        print(f"actor {actor}: {n} frames, {size}x{size} crops", flush=True)


def score(tag: str = "") -> None:
    from ml.data import CLASS_TO_MOOD
    from server.companion import Models

    meta = json.loads((ROOTS["ravdess"] / "meta.json").read_text())
    tau = json.loads((ARTIFACTS / "analysis.json").read_text())["cascade"]["student_v2_int8"]["tau_star"]
    d = load_frames(TEST, tag=tag)
    models = Models()
    out = dict(source="RAVDESS speech, video", actors=list(TEST), clips=int(len(set(d["clip"]))), frames=int(len(d["y"])),
               rate=meta["rate"], tau=tau, machine=d["machine"], glasses_seconds=d["seconds"], shrink=meta["shrink"],
               conditions={})
    for c, name in enumerate(CONDITIONS):
        ok, student = d["found"][:, c], d["probs"][:, c]
        teacher = np.zeros_like(student)
        for i in np.flatnonzero(ok):
            teacher[i] = models.teacher_probs(d["crops"][i, c])
        esc = ok & (student.max(1) < tau)
        cascade = np.where(esc[:, None], teacher, student)
        seven = ok & ~d["calm"]
        res = dict(face_px=float(np.median(d["width"][ok, c])), found=float(ok.mean()), escalated=float(esc[ok].mean()),
                   student=metrics(student, d, ok), teacher=metrics(teacher, d, ok), cascade=metrics(cascade, d, ok),
                   majority7=float(np.bincount(d["y"][seven]).max() / seven.sum()),
                   majority_mood=float(np.bincount(CLASS_TO_MOOD[d["y"][ok]]).max() / ok.sum()))
        out["conditions"][name] = res
        print(f"{name}: face {res['face_px']:.0f} px, found {res['found']:.1%}, escalated {res['escalated']:.1%}")
        for label in ("student", "teacher", "cascade"):
            r = res[label]
            print(f"  {label:8s} 7 classes {r['acc7']:.1%} per frame, {r['acc7_clip']:.1%} per clip | moods {r['mood']:.1%} per frame, "
                  f"{r['mood_clip']:.1%} per clip | neutral called negative {r['neutral_called_negative']:.1%}")
        print(f"  majority baseline: 7 classes {res['majority7']:.1%}, moods {res['majority_mood']:.1%}")
    path = ARTIFACTS / (f"video_accuracy_{tag}.json" if tag else "video_accuracy.json")
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for step in ("prepare", "glasses", "crops"):
        p = sub.add_parser(step)
        p.add_argument("dataset", choices=ROOTS)
        p.add_argument("actors", nargs="+")
        if step == "glasses":
            p.add_argument("--threads", type=int, default=4)
            p.add_argument("--model", type=Path, help="classifier file to run instead of the deployed one")
            p.add_argument("--tag", default="", help="name for that model's results")
            p.add_argument("--crop", type=int, default=48, help="side of the face crop that model takes")
            p.add_argument("--input", type=int, default=64, help="side of that model's input")
        if step == "crops":
            p.add_argument("--size", type=int, default=96)
    sub.add_parser("score").add_argument("--tag", default="")
    args = ap.parse_args()
    if args.step == "prepare":
        prepare(args.dataset, args.actors)
    elif args.step == "glasses":
        glasses(args.dataset, args.actors, args.threads, args.model, args.tag, args.crop, args.input)
    elif args.step == "crops":
        crops(args.dataset, args.actors, args.size)
    else:
        score(args.tag)


if __name__ == "__main__":
    main()
