"""Score the head cues on prompted sessions with the tracker's default settings (no tuning).

Unlike ml/eval_cues.py, nothing is fitted to the recordings, so one session
is enough for an honest score. Sessions come from ml/record_gestures.py; the
prompt times are the labels.

  python -m ml.validate_cues        # writes artifacts/cues_default.json
"""

from __future__ import annotations

import json

import numpy as np

from device.cues import CueParams
from ml.data import ARTIFACTS
from ml.eval_cues import RATES, SESSIONS, SIZES, detect_video, merge, run_tracker, score, subsample


def main() -> None:
    names = sorted(p.name for p in SESSIONS.iterdir() if (p / "labels.json").exists())
    data = {}
    for n in names:
        labels = json.loads((SESSIONS / n / "labels.json").read_text())
        times = np.array(json.loads((SESSIONS / n / "frames.json").read_text()))
        det = detect_video(SESSIONS / n / "video.avi", n)
        data[n] = dict(times=times, det=det, segments=labels["segments"], complete=labels.get("complete", True))
        print(f"{n}: {len(times)} frames, {times[-1]:.0f} s, face found {det['lores']['found'].mean():.0%} (320x240) / "
              f"{det['main']['found'].mean():.0%} (640x480)", flush=True)
    rows = []
    for size in SIZES:
        for rate in RATES:
            parts = [score(d["segments"], *run_tracker(d["times"], d["det"][size], subsample(d["times"], rate), CueParams()))
                     for d in data.values()]
            raw = dict(nods=[sum(p["hits"]["nod"][i] for p in parts) for i in (0, 1)],
                       shakes=[sum(p["hits"]["shake"][i] for p in parts) for i in (0, 1)],
                       false=sum(p["false"] for p in parts), negative_s=sum(p["neg_s"] for p in parts),
                       back=[sum(p["approach"]["back"][i] for p in parts) for i in (0, 1)],
                       closer=[sum(p["approach"]["closer"][i] for p in parts) for i in (0, 1)])
            rows.append(dict(size=size, rate=rate, **merge(parts), **raw))
            r = rows[-1]
            print(f"{size:5s} {rate:2d} Hz: nods {raw['nods'][0]}/{raw['nods'][1]}, shakes {raw['shakes'][0]}/{raw['shakes'][1]}, "
                  f"false {raw['false']} in {raw['negative_s']:.0f} s ({r['false_per_min']:.1f}/min), facing {r['facing_acc']:.0%}, "
                  f"approach {raw['back'][0] + raw['closer'][0]}/{raw['back'][1] + raw['closer'][1]}", flush=True)
    (ARTIFACTS / "cues_default.json").write_text(json.dumps(dict(
        sessions={n: dict(frames=len(d["times"]), seconds=float(d["times"][-1]), complete=d["complete"]) for n, d in data.items()},
        tuned=False, rows=rows), indent=1))
    print(f"wrote {ARTIFACTS / 'cues_default.json'}")


if __name__ == "__main__":
    main()
