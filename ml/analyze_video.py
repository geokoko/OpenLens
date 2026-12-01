"""The paper's four ways to divide the work, scored on labelled video with either set of models.

Model sets: "photo" (artifacts/deploy, trained on FER2013 only), "video"
(artifacts/deploy_video, from ml/train_video.py and ml/export_video.py) and,
when exported, "video96" (artifacts/deploy_video_c96: 96x96 face crops instead
of 48x48) and "video96more" (the same with 72 more CREMA-D actors to train on). For each, on FER2013 test and on the test actors of RAVDESS and
CREMA-D:

  glasses   the INT8 classifier on the glasses' own crop; nothing is sent
  cascade   the same, but a crop whose confidence is below tau goes to the larger model
  crop      every crop goes to the larger model
  stream    every frame goes as a colour JPEG; the companion finds the face itself

What is sent is what the programs send: crops as grey JPEG, quality 90; frames
as colour 640x480 JPEG, quality 80. The classifiers are called through the
deployed code (device.glasses.CnnClassifier, server.companion.Models).

Marginal power is ml/energy.py's model with the Pi's stage timings; a set with
another crop size needs its own (artifacts/bench_pi_c96.json, from
device/bench_crop.py), or its power is left out.

tau follows the paper's rule (the smallest escalation share whose validation
accuracy is within 2 points of the larger model alone). For the photo set it
is chosen on FER2013 validation, as in the paper; for the video set on the
validation actors of both video sets. Nothing is chosen on a test set.

  python -m ml.analyze_video     # writes artifacts/analysis_video.json
"""

from __future__ import annotations

import json

import cv2
import numpy as np

from device.glasses import LORES_SIZE, MAIN_SIZE, CnnClassifier, face_crop
from ml.analyze import TAUS, TOLERANCE
from ml.data import ARTIFACTS, CLASS_TO_MOOD, load_split
from ml.energy import CONSTANTS, configs, power
from ml.eval_video import ROOTS, load_frames, metrics
from ml.export_video import DEPLOY_VIDEO, deploy_dir
from ml.train_video import SPLITS
from server.companion import DEPLOY, Models

# name -> (model directory, side of the face crop, side of the on-glasses model's input)
SETS = {"photo": (DEPLOY, 48, 64), "video": (DEPLOY_VIDEO, 48, 64), "video96": (deploy_dir(96), 96, 96),
        "video96more": (deploy_dir(96, more=True), 96, 96)}
CROP_QUALITY, FRAME_QUALITY = 90, 80  # as in device/glasses.py


def jpeg(img: np.ndarray, quality: int, flags: int) -> np.ndarray:
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], flags)


def crops_probs(student: CnnClassifier, companion: Models, crops: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Glasses' probabilities on each crop, and the larger model's on the same crop after JPEG."""
    local, server = np.zeros((len(crops), 7)), np.zeros((len(crops), 7))
    for i in np.flatnonzero(ok):
        local[i] = student(crops[i])
        server[i] = companion.teacher_probs(jpeg(crops[i], CROP_QUALITY, cv2.IMREAD_GRAYSCALE))
    return local, server


def stream_probs(companion: Models, dataset: str, actors: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """What the companion answers when it gets every frame: its own detection, crop and larger model."""
    probs, found = [], []
    for a in actors:
        cap = cv2.VideoCapture(str(ROOTS[dataset] / f"actor{a}.avi"))
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            grey = cv2.cvtColor(jpeg(cv2.resize(bgr, MAIN_SIZE), FRAME_QUALITY, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
            d = companion.detector(cv2.resize(grey, LORES_SIZE, interpolation=cv2.INTER_AREA))
            found.append(d is not None)
            probs.append(companion.teacher_probs(face_crop(grey, d[0], size=companion.crop)) if d is not None else np.zeros(7))
        cap.release()
    return np.array(probs), np.array(found)


def cascade_rows(local: np.ndarray, server: np.ndarray, y: np.ndarray, ok: np.ndarray) -> list[dict]:
    conf = local.max(1)
    rows = []
    for tau in TAUS:
        esc = conf < tau
        p = np.where(esc[:, None], server, local)
        rows.append(dict(tau=float(tau), escalated=float(esc[ok].mean()), acc=float((p.argmax(1) == y)[ok].mean())))
    return rows


def summary(p: np.ndarray, d: dict, ok: np.ndarray) -> dict:
    m = metrics(p, d, ok)
    return dict(frame=m["acc7"], clip=m["acc7_clip"], mood=m["mood"], mood_clip=m["mood_clip"],
                macro_recall=float(np.mean(list(m["per_class"].values()))), neutral_called_negative=m["neutral_called_negative"],
                answered=float(ok.mean()), per_class=m["per_class"])


def main() -> None:
    base_bench = json.loads((ARTIFACTS / "bench_pi.json").read_text())
    k = {n: v for n, (v, _, _) in CONSTANTS.items()}
    by_name = {c.name: c for c in configs("student_v2_int8")}
    cfg = dict(glasses=by_name["on-device CNN"], cascade=by_name["cascade (CNN -> companion)"],
               crop=by_name["crop-and-send"], stream=by_name["stream (baseline)"])
    sent = dict(glasses=0.0, crop=1.0, stream=1.0)  # messages per tick; the cascade's is its escalation share
    out: dict = dict(splits=SPLITS, crop_quality=CROP_QUALITY, frame_quality=FRAME_QUALITY, sets={})
    for name, (deploy, crop, size) in SETS.items():
        if not (deploy / "student_v2_int8.onnx").exists():
            continue
        student, companion = CnnClassifier(4, deploy / "student_v2_int8.onnx", size), Models(deploy, crop)
        res: dict = dict(deploy=str(deploy.relative_to(ARTIFACTS.parent)), crop=crop, input=size, tests={})
        fer = {s: load_split(s) for s in ("val", "test")}
        if crop != 48:  # photographs enlarged as in training
            fer = {s: (np.stack([cv2.resize(im, (crop, crop), interpolation=cv2.INTER_CUBIC) for im in x]), y)
                   for s, (x, y) in fer.items()}
        # Stage timings and payload sizes on the Pi for this crop size; without them no power figure.
        override = ARTIFACTS / f"bench_pi_c{crop}.json"
        bench = base_bench if crop == 48 else None
        if bench is None and override.exists():
            o = json.loads(override.read_text())
            bench = dict(base_bench, threads_1=dict(base_bench["threads_1"], **o["threads_1"]),
                         sizes_bytes=dict(base_bench["sizes_bytes"], **o["sizes_bytes"]))

        # tau on validation, by the paper's rule.
        if name == "photo":
            ok = np.ones(len(fer["val"][1]), bool)
            local, server = crops_probs(student, companion, fer["val"][0], ok)
            yv, target_src = fer["val"][1], "FER2013 validation"
        else:
            parts = [load_frames(SPLITS[s]["val"], s, crop=crop) for s in SPLITS]
            crops = np.concatenate([d["crops"][:, 0] for d in parts])
            ok = np.concatenate([d["found"][:, 0] for d in parts])
            yv, target_src = np.concatenate([d["y"] for d in parts]), "validation actors of both video sets"
            local, server = crops_probs(student, companion, crops, ok)
        rows_val = cascade_rows(local, server, yv, ok)
        server_val = float((server.argmax(1) == yv)[ok].mean())
        good = [r for r in rows_val if r["acc"] >= server_val - TOLERANCE]
        tau = min(good, key=lambda r: r["escalated"])["tau"] if good else 1.0
        res.update(tau=tau, tau_chosen_on=target_src, val_larger_model=server_val, val_glasses=float((local.argmax(1) == yv)[ok].mean()),
                   val_rows=rows_val)
        print(f"== {name}: tau* = {tau} ({target_src}: glasses {res['val_glasses']:.1%}, larger model {server_val:.1%})", flush=True)

        # FER2013 test: photographs, so "stream" is the larger model on the uncompressed image.
        x, y = fer["test"]
        ok = np.ones(len(y), bool)
        local, server = crops_probs(student, companion, x, ok)
        esc = local.max(1) < tau
        raw = np.array([companion.teacher_probs(im) for im in x])
        res["tests"]["fer2013"] = dict(
            glasses=dict(frame=float((local.argmax(1) == y).mean()), mood=float((CLASS_TO_MOOD[local.argmax(1)] == CLASS_TO_MOOD[y]).mean())),
            cascade=dict(frame=float((np.where(esc[:, None], server, local).argmax(1) == y).mean()), escalated=float(esc.mean())),
            crop=dict(frame=float((server.argmax(1) == y).mean())), stream=dict(frame=float((raw.argmax(1) == y).mean())))
        t = res["tests"]["fer2013"]
        print(f"  fer2013 : glasses {t['glasses']['frame']:.1%} | cascade {t['cascade']['frame']:.1%} ({t['cascade']['escalated']:.1%} sent) | "
              f"crop {t['crop']['frame']:.1%} | stream {t['stream']['frame']:.1%}", flush=True)

        for s in SPLITS:
            d = load_frames(SPLITS[s]["test"], s, crop=crop)
            ok = d["found"][:, 0]
            local, server = crops_probs(student, companion, d["crops"][:, 0], ok)
            esc = ok & (local.max(1) < tau)
            sp, sfound = stream_probs(companion, s, SPLITS[s]["test"])
            share = float(esc[ok].mean())
            t = dict(glasses=summary(local, d, ok), cascade=summary(np.where(esc[:, None], server, local), d, ok),
                     crop=summary(server, d, ok), stream=summary(sp, d, sfound), escalated=share,
                     cascade_rows=cascade_rows(local, server, d["y"], ok & ~d["calm"]),
                     marginal_mw={part: power(c, bench, bench["sizes_bytes"], sent.get(part, share), k)["marginal_mw"] if bench
                                  else float("nan") for part, c in cfg.items()})
            res["tests"][s] = t
            line = f"  {s:8s}:"
            for part in ("glasses", "cascade", "crop", "stream"):
                r = t[part]
                line += (f" {part} {r['frame']:.1%} frame, {r['clip']:.1%} clip, moods {r['mood']:.1%}, macro {r['macro_recall']:.1%}, "
                         f"{t['marginal_mw'][part]:.0f} mW |")
            print(line + f" cascade sends {share:.1%}; stream finds the face in {t['stream']['answered']:.1%}", flush=True)
            best = max(t["cascade_rows"], key=lambda r: r["acc"])
            print(f"            best any threshold could do on this test set: {best['acc']:.1%} at tau {best['tau']} ({best['escalated']:.0%} sent)",
                  flush=True)
        out["sets"][name] = res
    (ARTIFACTS / "analysis_video.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {ARTIFACTS / 'analysis_video.json'}")


if __name__ == "__main__":
    main()
