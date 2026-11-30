"""Energy and battery model of each glasses configuration.

Inputs
  artifacts/bench_pi.json   per-stage CPU time on the Pi Zero 2 W (device/bench.py)
  artifacts/analysis.json   escalation share at the chosen tau (ml/analyze.py)
  artifacts/clip_runs/*.json (optional)  cascade runs on video clips; their
                            escalation share gives a second cascade power figure
  runs/*.json (optional)    full on-device runs (device/glasses.py), used to
                            check the per-stage model against measured CPU time

Model (no power meter, so every constant is borrowed and labelled):
  P_state  = ticks_per_s * cpu_s_per_tick * P_CORE + P_WIFI_ACTIVE * awake
  awake    = min(1, msgs_per_s * (bytes * 8 / RATE + T_TAIL))   share of time the radio is awake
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
BATTERY_WH = {"Ray-Ban Meta Gen 2 (210 mAh)": 0.78, "example 800 mAh cell": 2.96}

# Displays considered for the wearer's text output (not built). Power while on, in W.
DISPLAYS = {
    "oled": dict(name="0.96-inch 128x64 monochrome OLED", on_w=0.0173 * 3.7, price_usd=17.50,
                 source="Univision UG-2864HSWEG01 datasheet rev. B: 17.3 mA typical from a 3.5-4.2 V supply (taken as "
                        "3.7 V), half the pixels lit, internal DC/DC; price: Adafruit product 326, 2026-11-30"),
    "micro_oled": dict(name="0.39-inch 1024x768 colour micro-OLED, panel only", on_w=0.246, on_w_dim=0.206, price_usd=185.0,
                       source="Sony ECX334AF datasheet: 246 mW at 300 cd/m2, 206 mW at 200 cd/m2, all white; "
                              "price: one Tindie seller, panel only, 2026-11-30"),
}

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
    # Share of ENGAGED time the radio is awake; it cannot exceed all of it.
    awake = min(1.0, ENGAGED_HZ * msgs * (wire * 8 / k["RATE"] + k["T_TAIL"])) if wire else 0.0
    p_radio = k["P_WIFI_ACTIVE"] * awake

    p_engaged = ENGAGED_HZ * cpu_s(cfg.engaged) * k["P_CORE"] + p_radio
    p_scan = 0.0 if cfg.always_engaged else SCAN_HZ * cpu_s(cfg.scan) * k["P_CORE"]
    share = {"SCAN": 0.0, "ENGAGED": 1.0} if cfg.always_engaged else SCENARIO
    marginal = share["SCAN"] * p_scan + share["ENGAGED"] * p_engaged
    radio = share["ENGAGED"] * p_radio
    base = k["P_FLOOR"] + k["P_CAMERA"] + (k["P_WIFI_IDLE"] if cfg.radio else 0.0)
    return dict(config=cfg.name, radio_mw=1000 * radio, engaged_mw=1000 * p_engaged, scan_mw=1000 * p_scan, marginal_mw=1000 * marginal,
                total_w=base + marginal, bytes_per_engaged_min=60 * ENGAGED_HZ * msgs * wire,
                hours={b: wh / (base + marginal) for b, wh in BATTERY_WH.items()})


def clip_share() -> dict | None:
    """Faces classified and escalated over the video-clip runs."""
    runs = [json.loads(p.read_text()) for p in sorted((ARTIFACTS / "clip_runs").glob("*.json"))]
    if not runs:
        return None
    pairs = [(r["counts"].get("escalated", 0), r["counts"]["classified"]) for r in runs]
    shares = [e / c for e, c in pairs]
    return dict(clips=len(runs), classified=sum(c for _, c in pairs), escalated=sum(e for e, _ in pairs),
                share=sum(e for e, _ in pairs) / sum(c for _, c in pairs), low=min(shares), high=max(shares))


def ranking(rows: list[dict]) -> list[str]:
    return [r["config"] for r in sorted(rows, key=lambda r: r["marginal_mw"])]


def main() -> None:
    bench = json.loads((ARTIFACTS / "bench_pi.json").read_text())
    analysis = json.loads((ARTIFACTS / "analysis.json").read_text())
    student = analysis["deployed_student"]
    escalated = analysis["cascade"][student]["at_tau_star"]["escalated"]
    sizes = bench["sizes_bytes"]
    base_k = {n: v for n, (v, _, _) in CONSTANTS.items()}
    stages = bench["threads_1"]
    cfgs = [c for c in configs(student) if all(st in stages for st in (*c.scan, *c.engaged))]
    skipped = [c.name for c in configs(student) if c not in cfgs]
    if skipped:
        print(f"skipped (stages missing from bench_pi.json, {bench.get('blend_error', 'not measured')}): {skipped}")

    rows = [power(c, bench, sizes, escalated, base_k) for c in cfgs]
    base_rank = ranking(rows)
    clips = clip_share()
    cascade = next(c for c in cfgs if c.name.startswith("cascade (CNN"))
    on_clips = power(cascade, bench, sizes, clips["share"], base_k) if clips else None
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

    # Figures the paper quotes besides the table.
    by = {r["config"]: r for r in rows}
    stream, crop, cnn, cas = (by[n] for n in ("stream (baseline)", "crop-and-send", "on-device CNN",
                                               "cascade (CNN -> companion)"))
    tail_mw = 1000 * base_k["P_WIFI_ACTIVE"] * min(1.0, ENGAGED_HZ * base_k["T_TAIL"])
    derived = dict(
        engaged_ratio_stream_cascade=stream["engaged_mw"] / cas["engaged_mw"],
        total_saving_cascade_vs_stream=1 - cas["total_w"] / stream["total_w"],
        cascade_over_cnn_total_mw=1000 * (cas["total_w"] - cnn["total_w"]),
        stream_tail_share=tail_mw / stream["engaged_mw"],  # part of streaming's power that is the assumed radio tail
        # Share of time in conversation above which crop-and-send costs more than streaming.
        crop_stream_break_even=(stream["engaged_mw"] - crop["scan_mw"]) / (crop["engaged_mw"] - crop["scan_mw"]),
        # True if CNN < cascade < stream whatever the share of time in conversation.
        order_holds_any_share=cnn["engaged_mw"] < cas["engaged_mw"] < stream["engaged_mw"])
    # The display is on only in ENGAGED (during conversation).
    on = SCENARIO["ENGAGED"]
    oled_avg_w = on * DISPLAYS["oled"]["on_w"]
    wh = next(iter(BATTERY_WH.values()))
    display = dict(
        DISPLAYS, cnn_engaged_mw=cnn["engaged_mw"], oled_avg_mw=1000 * oled_avg_w,
        cascade_with_oled_marginal_mw=cas["marginal_mw"] + 1000 * oled_avg_w,
        cascade_with_oled_minutes_lost=60 * (wh / cas["total_w"] - wh / (cas["total_w"] + oled_avg_w)))
    print("display:", json.dumps({k: round(v, 2) for k, v in display.items() if isinstance(v, float)}))
    ratios = []
    for name in base_k:
        for f in (0.5, 1.5):
            k = dict(base_k, **{name: base_k[name] * f})
            ratios.append(power(cfgs[0], bench, sizes, escalated, k)["engaged_mw"]
                          / power(cascade, bench, sizes, escalated, k)["engaged_mw"])
    derived["engaged_ratio_range"] = [min(ratios), max(ratios)]
    print("derived:", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in derived.items() if not isinstance(v, list)}))

    checks = []
    for path in map(Path, sys.argv[1:]):
        run = json.loads(path.read_text())
        checks.append(dict(run=path.stem, measured_cpu_load=run["cpu_s"] / run["total_s"], dwell=run["dwell_s"]))
    if checks:
        print("\nmeasured runs:", json.dumps(checks, indent=1))

    (ARTIFACTS / "energy.json").write_text(json.dumps(dict(
        constants={n: dict(value=v, unit=u, source=s) for n, (v, u, s) in CONSTANTS.items()},
        scenario=SCENARIO, rates_hz=dict(scan=SCAN_HZ, engaged=ENGAGED_HZ), student=student,
        escalated=escalated, rows=rows, sensitivity=sens, runs=checks, clips=clips, cascade_on_clips=on_clips, skipped=skipped, derived=derived, display=display), indent=1))


if __name__ == "__main__":
    main()
