"""How many head cues survive a slower detector or a smaller image.

The openly licensed clips (ml/fetch_clips.py) have no gesture labels, so
this does NOT measure accuracy. It compares each detector setting with a
reference: the same cue tracker, with the same default thresholds, on every
frame (24-30 Hz) of the 640x480 image.

  kept   reference gesture cues also given, with the same kind (nod or
         shake), within MATCH_S by the slower or smaller setting
  extra  gesture cues per minute that the reference does not give

People in the clips talk all the time, so a reference cue can be a real nod
or just the head moving with speech; only labelled video can tell them apart
(ml/record_gestures.py and ml/eval_cues.py).

  python -m ml.eval_rates           # writes artifacts/cue_rates.json
"""

from __future__ import annotations

import json

import cv2
import numpy as np

from device.cues import CueParams
from ml.data import ARTIFACTS
from ml.eval_cues import SIZES, detect_video, run_tracker, subsample
from ml.fetch_clips import CLIPS_DIR

# Clips with at least 24 frames per second that decode completely (james is
# 6 fps, ioanna 15 fps, and kavyanjali stops decoding after about 435 frames).
NAMES = ["gereon", "jamal", "john", "kostas", "marta", "mirela", "niluh"]
RATES = [4, 5, 6, 8, 10, 15]
MATCH_S = 0.75


def gestures(times, det, idx) -> list[tuple[float, str]]:
    events, _ = run_tracker(times, det, idx, CueParams())
    return [(t, c) for t, c in events if c in ("nod", "shake")]


def match(ref: list[tuple[float, str]], got: list[tuple[float, str]]) -> int:
    """One-to-one matches of the same kind within MATCH_S, earliest first."""
    free, n = list(got), 0
    for t, kind in ref:
        near = [g for g in free if g[1] == kind and abs(g[0] - t) <= MATCH_S]
        if near:
            free.remove(min(near, key=lambda g: abs(g[0] - t)))
            n += 1
    return n


def main() -> None:
    clips = {}
    for name in NAMES:
        video = CLIPS_DIR / "video" / f"{name}.avi"
        fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
        det = detect_video(video, f"clip_{name}")
        n = len(det["main"]["found"])
        times = np.arange(n) / fps
        ref = gestures(times, det["main"], np.arange(n))
        clips[name] = dict(times=times, det=det, ref=ref)
        kinds = [c for _, c in ref]
        print(f"{name}: {n} frames at {fps:.1f} fps, reference {kinds.count('nod')} nods, "
              f"{kinds.count('shake')} shakes", flush=True)

    minutes = sum(len(c["times"]) * (c["times"][1] - c["times"][0]) for c in clips.values()) / 60
    n_ref = sum(len(c["ref"]) for c in clips.values())
    rows = []
    for size in SIZES:
        for rate in [*RATES, None]:  # None: every frame
            if size == "main" and rate is None:
                continue  # the reference itself
            kept = total = 0
            per_clip = {}
            for name, c in clips.items():
                idx = np.arange(len(c["times"])) if rate is None else subsample(c["times"], rate)
                got = gestures(c["times"], c["det"][size], idx)
                m = match(c["ref"], got)
                kept, total = kept + m, total + len(got)
                per_clip[name] = dict(kept=m, reference=len(c["ref"]), given=len(got))
            rows.append(dict(size=size, rate=rate, kept=kept / n_ref if n_ref else None,
                             extra_per_min=(total - kept) / minutes, given=total, clips=per_clip))
            print(f"{size:5s} {str(rate or 'all'):>3s} Hz: kept {kept}/{n_ref} = {kept / max(n_ref, 1):.0%}, "
                  f"extra {(total - kept) / minutes:.2f}/min")
    (ARTIFACTS / "cue_rates.json").write_text(json.dumps(dict(
        clips={n: dict(frames=len(c["times"]), nods=sum(k == "nod" for _, k in c["ref"]),
                       shakes=sum(k == "shake" for _, k in c["ref"])) for n, c in clips.items()},
        minutes=minutes, reference_cues=n_ref, match_s=MATCH_S, rows=rows), indent=1))
    print(f"{minutes:.1f} minutes; wrote {ARTIFACTS / 'cue_rates.json'}")


if __name__ == "__main__":
    main()
