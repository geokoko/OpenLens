"""Energy and battery model of each glasses configuration.

Inputs
  artifacts/bench_pi.json   per-stage CPU time on the Pi Zero 2 W (device/bench.py)
  artifacts/analysis.json   escalation share at the chosen tau (ml/analyze.py)
  artifacts/cues.json (optional)  head-cue accuracy per detector input and rate
                            (ml/eval_cues.py); adds a "cascade + head cues" row
  runs/*.json (optional)    full on-device runs (device/glasses.py), used to
                            check the per-stage model against measured CPU time

Model (no power meter, so every constant is borrowed and labelled):
  P_state  = ticks_per_s * (cpu_s_per_tick * P_CORE + msgs_per_tick * E_MSG)
  E_MSG    = P_WIFI_ACTIVE * (bytes * 8 / RATE + T_TAIL)
  P_total  = P_FLOOR + P_CAMERA + P_WIFI_IDLE (if the radio is on) + sum_state share * P_state

Each constant is varied by -50% and +50%; the paper claims only rankings
that survive every variation.

  python -m ml.energy [runs/*.json]
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from ml.data import ARTIFACTS

# name: (value, unit, source)
CONSTANTS = {
    "P_FLOOR": (0.60, "W", "Pi Zero 2 W idle, Raspberry Pi OS Lite, 120 mA at 5 V (CNX Software, Otii Arc, 2021)"),
    "P_CORE": (0.45, "W", "per busy A53 core: 1 core +100 mA, 4 cores +270-360 mA at 5 V (J. Geerling, 2021)"),
    "P_CAMERA": (0.70, "W", "camera streaming, +140 mA at 5 V on a Pi Zero (RasPi.TV, 2016); low confidence"),
    "P_WIFI_IDLE": (0.055, "W", "WiFi associated, idle, +11 mA at 5 V (CNX Software, 2021)"),
    "P_WIFI_ACTIVE": (0.94, "W", "WiFi transfer, +187 mA at 5 V under iperf (CNX Software, 2021)"),
    "RATE": (10e6, "bit/s", "effective uplink of the 2.4 GHz 1x1 radio; assumption"),
    "T_TAIL": (0.2, "s", "radio awake after each message before power save; assumption (brcmfmac PM)"),
}

SCENARIO = {"SCAN": 0.7, "ENGAGED": 0.3}  # share of wearing time; a person in view 30% of the day
SCAN_HZ, ENGAGED_HZ = 1.0, 4.0
BATTERY_WH = {"Ray-Ban Meta Gen 2 (210 mAh)": 0.78, "Envision Glasses (800 mAh)": 2.96}

# Per message: 5-byte header, 2-byte reply, and IPv4+TCP headers (with
# timestamps) on the request and the reply.
REPLY_BYTES, HEADER_BYTES, TCPIP_BYTES = 2, 5, 2 * 52


@dataclass(frozen=True)
class Config:
    name: str
    scan: tuple[str, ...]  # stages per SCAN tick
    engaged: tuple[str, ...]  # stages per ENGAGED tick
    payload: str | None  # key into bench sizes, sent per message
    msgs_per_engaged_tick: float | str  # a number, or "escalated" (share from the analysis)
    radio: bool
    always_engaged: bool = False  # the streaming baseline has no state machine
    extra: tuple[tuple[str, float], ...] = ()  # (stage, Hz) run in ENGAGED besides the classifier ticks


def configs(student: str) -> list[Config]:
    scan = ("capture", "detect_scan_160x120")
    engaged = ("capture", "detect_engaged_320x240", "crop")
    return [
        Config("stream (baseline)", (), ("capture", "yuv_to_bgr", "jpeg_frame_q80"), "frame_jpeg_q80", 1.0, True, True),
        Config("crop-and-send", scan, engaged + ("jpeg_crop_q90",), "crop_jpeg_q90", 1.0, True),
        Config("on-device CNN", scan, engaged + (f"cnn_{student}",), None, 0.0, False),
        Config("on-device blendshapes", scan, engaged + ("blendshapes", "trees"), None, 0.0, False),
        Config("cascade (CNN -> companion)", scan, engaged + (f"cnn_{student}", "jpeg_crop_q90"),
               "crop_jpeg_q90", "escalated", True),
    ]


def power(cfg: Config, bench: dict, sizes: dict, escalated: float, k: dict) -> dict:
    stages = bench["threads_1"]

    def cpu_s(names):
        missing = [n for n in names if n not in stages]
        if missing:
            raise KeyError(f"{cfg.name}: stages {missing} missing from bench_pi.json")
        return sum(stages[n]["cpu_ms"] for n in names) / 1000

    msgs = escalated if cfg.msgs_per_engaged_tick == "escalated" else float(cfg.msgs_per_engaged_tick)
    wire = (sizes[cfg.payload] + HEADER_BYTES + REPLY_BYTES + TCPIP_BYTES) if cfg.payload else 0
    e_msg = k["P_WIFI_ACTIVE"] * (wire * 8 / k["RATE"] + k["T_TAIL"]) if wire else 0.0

    p_engaged = ENGAGED_HZ * (cpu_s(cfg.engaged) * k["P_CORE"] + msgs * e_msg)
    p_engaged += sum(hz * cpu_s((stage,)) for stage, hz in cfg.extra) * k["P_CORE"]
    p_scan = 0.0 if cfg.always_engaged else SCAN_HZ * cpu_s(cfg.scan) * k["P_CORE"]
    share = {"SCAN": 0.0, "ENGAGED": 1.0} if cfg.always_engaged else SCENARIO
    marginal = share["SCAN"] * p_scan + share["ENGAGED"] * p_engaged
    radio = share["ENGAGED"] * ENGAGED_HZ * msgs * e_msg
    base = k["P_FLOOR"] + k["P_CAMERA"] + (k["P_WIFI_IDLE"] if cfg.radio else 0.0)
    return dict(config=cfg.name, radio_mw=1000 * radio, engaged_mw=1000 * p_engaged, scan_mw=1000 * p_scan, marginal_mw=1000 * marginal,
                total_w=base + marginal, bytes_per_engaged_min=60 * ENGAGED_HZ * msgs * wire,
                hours={b: wh / (base + marginal) for b, wh in BATTERY_WH.items()})


HEAD_RECALL_SLACK = 0.05  # accept this much less gesture recall for a cheaper detector setting
DETECT_STAGE = {"lores": "detect_engaged_320x240", "main": "detect_full_640x480"}


def head_choice(cues: dict, stages: dict) -> dict | None:
    """Cheapest (input, rate) whose held-out near-distance gesture recall is within
    HEAD_RECALL_SLACK of the best, among settings within the false-cue limit."""
    rows = [r for r in cues["rows"] if r["distance"] == "near" and r["gesture_recall"] is not None
            and r["false_per_min"] is not None and r["false_per_min"] <= cues["max_false_per_min"]]
    if not rows:
        return None
    best = max(r["gesture_recall"] for r in rows)
    ok = [r for r in rows if r["gesture_recall"] >= best - HEAD_RECALL_SLACK]
    pick = min(ok, key=lambda r: r["rate"] * stages[DETECT_STAGE[r["size"]]]["cpu_ms"])
    return dict(pick, best_recall=best)


def head_config(student: str, choice: dict) -> Config:
    """The cascade with the detector at the chosen pose rate and input in ENGAGED."""
    detect, rate = DETECT_STAGE[choice["size"]], float(choice["rate"])
    engaged = ("capture", detect, "crop", f"cnn_{student}", "jpeg_crop_q90", "head_cues")
    extra = max(0.0, rate - ENGAGED_HZ)  # detector-only ticks between classifications
    return Config(f"cascade + head cues ({choice['size']}, {rate:g} Hz)", ("capture", "detect_scan_160x120"),
                  engaged, "crop_jpeg_q90", "escalated", True,
                  extra=(("capture", extra), (detect, extra), ("head_cues", extra)))


def ranking(rows: list[dict]) -> list[str]:
    return [r["config"] for r in sorted(rows, key=lambda r: r["marginal_mw"])]


def main() -> None:
    bench = json.loads((ARTIFACTS / "bench_pi.json").read_text())
    analysis = json.loads((ARTIFACTS / "analysis.json").read_text())
    student = analysis["deployed_student"]
    escalated = analysis["cascade"][student]["at_tau_star"]["escalated"]
    sizes = bench["sizes_bytes"]
    base_k = {n: v for n, (v, _, _) in CONSTANTS.items()}
    cfgs = configs(student)
    head = None
    if (ARTIFACTS / "cues.json").exists():
        head = head_choice(json.loads((ARTIFACTS / "cues.json").read_text()), bench["threads_1"])
        if head is not None:
            cfgs.append(head_config(student, head))

    rows = [power(c, bench, sizes, escalated, base_k) for c in cfgs]
    base_rank = ranking(rows)
    sens = []
    for name in base_k:
        for f in (0.5, 1.5):
            k = dict(base_k, **{name: base_k[name] * f})
            r = ranking([power(c, bench, sizes, escalated, k) for c in cfgs])
            sens.append(dict(constant=name, factor=f, ranking=r, same=r == base_rank))

    print(f"{'config':30s} {'engaged mW':>10s} {'scan mW':>8s} {'marginal mW':>11s} {'total W':>8s} "
          f"{'KB/min engaged':>14s}  hours on " + " / ".join(BATTERY_WH))
    for r in rows:
        print(f"{r['config']:30s} {r['engaged_mw']:10.1f} {r['scan_mw']:8.1f} {r['marginal_mw']:11.1f} "
              f"{r['total_w']:8.2f} {r['bytes_per_engaged_min'] / 1024:14.1f}  "
              + " / ".join(f"{h:.2f}" for h in r["hours"].values()))
    flips = [s for s in sens if not s["same"]]
    print("\nranking by marginal power:", base_rank)
    print("unchanged under every ±50% variation" if not flips else
          "changes under: " + ", ".join(f"{s['constant']}x{s['factor']}" for s in flips))

    checks = []
    for path in map(Path, sys.argv[1:]):
        run = json.loads(path.read_text())
        checks.append(dict(run=path.stem, measured_cpu_load=run["cpu_s"] / run["total_s"], dwell=run["dwell_s"]))
    if checks:
        print("\nmeasured runs:", json.dumps(checks, indent=1))

    (ARTIFACTS / "energy.json").write_text(json.dumps(dict(
        constants={n: dict(value=v, unit=u, source=s) for n, (v, u, s) in CONSTANTS.items()},
        scenario=SCENARIO, rates_hz=dict(scan=SCAN_HZ, engaged=ENGAGED_HZ), student=student,
        escalated=escalated, rows=rows, sensitivity=sens, runs=checks, head=head), indent=1))


if __name__ == "__main__":
    main()
