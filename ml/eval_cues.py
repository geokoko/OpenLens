"""Evaluate the head cues (device/cues.py) on recorded sessions.

For every session in datasets/gestures/ (ml/record_gestures.py) YuNet runs
once on every frame, at the two input sizes the glasses could use:

  lores  320x240, the ENGAGED detector input (as on the glasses)
  main   640x480, about 4x the detector cost

Then, for each sampling rate, the frames are subsampled by their capture
times and the cue tracker runs on them. Thresholds are chosen per
(input size, rate) on the other sessions and scored on the held-out one
(leave one session out), so no score is tuned on its own data.

Scores
  gesture recall   prompted NOD/SHAKE segments with a cue of the right kind
  false gestures   gesture cues per minute in STILL, TALK and AWAY segments
  facing accuracy  facing state in the second half of STILL/TALK (facing)
                   and AWAY (turned away) segments
  approach recall  BACK -> "moving away", CLOSER -> "approaching"

  python -m ml.eval_cues            # writes artifacts/cues.json
"""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from device.cues import CueParams, CueTracker
from ml.data import ARTIFACTS, ROOT

SESSIONS = ROOT / "datasets" / "gestures"
YUNET = ROOT / "assets" / "face_detection_yunet_2023mar.onnx"
CACHE = ARTIFACTS / "cues"
SIZES = {"lores": (320, 240), "main": (640, 480)}
RATES = [4, 5, 6, 8, 10, 15, 30]
GRID = dict(nod_amp=[0.03, 0.04, 0.05, 0.06, 0.08, 0.10], shake_amp=[0.06, 0.08, 0.10, 0.13, 0.16, 0.20])
MAX_FALSE_PER_MIN = 1.0  # tuning constraint: at most one false gesture cue per minute
NEGATIVE = ("still", "talk", "away")
TOLERANCE_S = 0.7  # a cue may arrive this long after its prompt ends


def detect_video(video: Path, name: str) -> dict[str, dict[str, np.ndarray]]:
    """Largest face per frame, for both input sizes; cached as `name`."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"{name}.npz"
    if cache.exists() and cache.stat().st_mtime > video.stat().st_mtime:
        z = np.load(cache)
        return {s: dict(found=z[f"{s}_found"], box=z[f"{s}_box"], pts=z[f"{s}_pts"]) for s in SIZES}

    nets = {s: cv2.FaceDetectorYN.create(str(YUNET), "", size, score_threshold=0.6, nms_threshold=0.3, top_k=5)
            for s, size in SIZES.items()}
    out = {s: dict(found=[], box=[], pts=[]) for s in SIZES}
    cap = cv2.VideoCapture(str(video))
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        grey = cv2.cvtColor(cv2.resize(bgr, (640, 480)), cv2.COLOR_BGR2GRAY)  # the glasses see luma only
        for s, size in SIZES.items():
            img = grey if size == (640, 480) else cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
            _, faces = nets[s].detect(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
            scale = 640 / size[0]
            if faces is None or len(faces) == 0:
                out[s]["found"].append(False)
                out[s]["box"].append(np.zeros(4))
                out[s]["pts"].append(np.zeros(10))
            else:
                f = max(faces, key=lambda r: r[2] * r[3])
                out[s]["found"].append(True)
                out[s]["box"].append(f[:4] * scale)
                out[s]["pts"].append(f[4:14] * scale)
    cap.release()
    res = {s: {k: np.array(v) for k, v in d.items()} for s, d in out.items()}
    np.savez(cache, **{f"{s}_{k}": v for s, d in res.items() for k, v in d.items()})
    return res


def subsample(times: np.ndarray, rate: float) -> np.ndarray:
    """Indices of the first frame at or after each tick of a `rate` Hz clock."""
    ticks = np.arange(times[0], times[-1], 1 / rate)
    idx = np.unique(np.searchsorted(times, ticks))
    return idx[idx < len(times)]


def run_tracker(times, det, idx, params: CueParams):
    """Cue events and the facing state at every sampled frame."""
    tracker = CueTracker(params)
    events, facing = [], []
    for i in idx:
        if not det["found"][i]:
            facing.append((times[i], None))
            continue
        for cue in tracker.update(float(times[i]), det["box"][i], det["pts"][i]):
            events.append((float(times[i]), cue))
        facing.append((times[i], tracker.facing))
    return events, facing


def score(segments, events, facing) -> dict:
    gest = [(t, c) for t, c in events if c in ("nod", "shake")]
    hits = {"nod": [0, 0], "shake": [0, 0]}  # [found, prompted]
    approach = {"back": [0, 0], "closer": [0, 0]}
    false, neg_s = 0, 0.0
    face_ok, face_n = 0, 0
    for seg in segments:
        a, b, lab = seg["start"], seg["end"], seg["label"]
        inside = [c for t, c in gest if a <= t <= b + TOLERANCE_S]
        if lab in hits:
            hits[lab][1] += 1
            hits[lab][0] += lab in inside
        if lab in NEGATIVE:
            # Gesture cues that start inside the segment (not leftovers of the previous prompt).
            false += sum(1 for t, _ in gest if a + TOLERANCE_S <= t <= b)
            neg_s += max(0.0, b - a - TOLERANCE_S)
            want = lab != "away"
            states = [f for t, f in facing if (a + b) / 2 <= t <= b and f is not None]
            face_ok += sum(f == want for f in states)
            face_n += len(states)
        if lab in approach:
            want = "moving away" if lab == "back" else "approaching"
            approach[lab][1] += 1
            approach[lab][0] += any(c == want and a <= t <= b + 1.0 for t, c in events)
    return dict(hits=hits, false=false, neg_s=neg_s, face_ok=face_ok, face_n=face_n, approach=approach)


def merge(scores: list[dict]) -> dict:
    tot = lambda key, k, i: sum(s[key][k][i] for s in scores)  # noqa: E731
    nod = (tot("hits", "nod", 0), tot("hits", "nod", 1))
    shake = (tot("hits", "shake", 0), tot("hits", "shake", 1))
    app = (tot("approach", "back", 0) + tot("approach", "closer", 0),
           tot("approach", "back", 1) + tot("approach", "closer", 1))
    neg_s = sum(s["neg_s"] for s in scores)
    face_n = sum(s["face_n"] for s in scores)
    return dict(
        nod_recall=nod[0] / nod[1] if nod[1] else None, shake_recall=shake[0] / shake[1] if shake[1] else None,
        gesture_recall=(nod[0] + shake[0]) / (nod[1] + shake[1]) if nod[1] + shake[1] else None,
        prompted=nod[1] + shake[1],
        false_per_min=60 * sum(s["false"] for s in scores) / neg_s if neg_s else None,
        facing_acc=sum(s["face_ok"] for s in scores) / face_n if face_n else None,
        approach_recall=app[0] / app[1] if app[1] else None)


def tune(data, names, size, rate) -> CueParams:
    """Highest gesture recall with at most MAX_FALSE_PER_MIN false cues, on `names`."""
    best, best_key = CueParams(), None
    for nod_amp, shake_amp in itertools.product(GRID["nod_amp"], GRID["shake_amp"]):
        params = replace(CueParams(), nod_amp=nod_amp, shake_amp=shake_amp)
        m = merge([score(data[n]["segments"], *run_tracker(data[n]["times"], data[n]["det"][size],
                                                           subsample(data[n]["times"], rate), params))
                   for n in names])
        ok = m["false_per_min"] is not None and m["false_per_min"] <= MAX_FALSE_PER_MIN
        key = (ok, m["gesture_recall"] or 0.0, -(m["false_per_min"] or 0.0))
        if best_key is None or key > best_key:
            best, best_key = params, key
    return best


def main() -> None:
    names = sorted(p.name for p in SESSIONS.iterdir() if (p / "labels.json").exists()) if SESSIONS.exists() else []
    if not names:
        raise SystemExit(f"no sessions in {SESSIONS}; record some with python -m ml.record_gestures")
    data = {}
    for n in names:
        labels = json.loads((SESSIONS / n / "labels.json").read_text())
        times = np.array(json.loads((SESSIONS / n / "frames.json").read_text()))
        det = detect_video(SESSIONS / n / "video.avi", n)
        if len(det["lores"]["found"]) != len(times):
            raise ValueError(f"{n}: {len(times)} timestamps but {len(det['lores']['found'])} frames decoded")
        data[n] = dict(times=times, det=det, segments=labels["segments"], distance=labels.get("distance", "near"))
        print(f"{n}: {len(times)} frames, face found in {det['lores']['found'].mean():.0%} (lores) / "
              f"{det['main']['found'].mean():.0%} (main)")

    near = [n for n in names if data[n]["distance"] == "near"]
    rows = []
    for size, rate in itertools.product(SIZES, RATES):
        held = []
        for n in names:
            # Tune on the near sessions other than n (all near sessions when n is far).
            train = [m for m in near if m != n] or [m for m in names if m != n]
            if not train:  # a single session: tune and score on it, flagged below
                train = [n]
            params = tune(data, train, size, rate)
            s = score(data[n]["segments"], *run_tracker(data[n]["times"], data[n]["det"][size],
                                                        subsample(data[n]["times"], rate), params))
            held.append((n, s, params))
        for group in ("near", "far"):
            part = [s for n, s, _ in held if data[n]["distance"] == group]
            if part:
                rows.append(dict(size=size, rate=rate, distance=group, **merge(part),
                                 params=[dict(session=n, nod_amp=p.nod_amp, shake_amp=p.shake_amp)
                                         for n, _, p in held if data[n]["distance"] == group]))
        r = [x for x in rows if x["size"] == size and x["rate"] == rate]
        print(f"{size:5s} {rate:2d} Hz  " + "   ".join(
            f"{x['distance']}: gesture {x['gesture_recall'] or 0:.0%} (nod {x['nod_recall'] or 0:.0%}, "
            f"shake {x['shake_recall'] or 0:.0%}), false {x['false_per_min'] or 0:.2f}/min, "
            f"facing {x['facing_acc'] or 0:.0%}, approach {x['approach_recall'] if x['approach_recall'] is None else round(x['approach_recall'], 2)}"
            for x in r))

    (ARTIFACTS / "cues.json").write_text(json.dumps(dict(
        sessions={n: dict(distance=data[n]["distance"], frames=len(data[n]["times"]),
                          seconds=float(data[n]["times"][-1])) for n in names},
        held_out=len(names) > 1, max_false_per_min=MAX_FALSE_PER_MIN, rows=rows), indent=1))
    print(f"wrote {ARTIFACTS / 'cues.json'}" + ("" if len(names) > 1 else "  (ONE session: tuned and scored on itself)"))


if __name__ == "__main__":
    main()
