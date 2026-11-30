"""The full loop on a recorded conversation: glasses cues + speech -> assistant text.

One clip stands in for a conversation partner. Its video is the glasses'
camera: `device.glasses` replays it in real time and sends its cue events
here. Its own sound track is the microphone. This process is the phone: it
receives the cues, cuts the sound into utterances as it "hears" them,
captions each with Whisper, and asks the language model for reply
suggestions that use the cues of the last 10 s. The text that would go to
the display is logged with its size; it is not sent back to the glasses.

Then, offline on the same transcript:
  - suggestions again without the cues, for comparison;
  - the unprompted-help mode: after every utterance the model either stays
    silent (NONE) or gives one line of help.

  python -m assistant.loop --wav datasets/clips/audio/gereon.wav --port 7000
  python -m device.glasses --mode cascade --tau 0.42 --source datasets/clips/video/gereon.avi \
      --companion 127.0.0.1:7000 --seconds 145          # start when the first prints "ready"

Writes artifacts/loop.json.
"""

from __future__ import annotations

import argparse
import json
import queue
import statistics
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from assistant import tasks
from assistant.asr import SAMPLE_RATE, Recognizer, load_wav
from assistant.bench import LLMS, WHISPER, cpu_name, network_reachable
from assistant.live import start_companion
from assistant.llm import Server
from device.protocol import MSG_CROP, MSG_EVENT
from ml.data import ARTIFACTS
from server.companion import Models

BLOCK_S = 0.1
PAUSE_S = 0.5  # an utterance ends after this much quiet...
MIN_S, MAX_S = 1.5, 10.0  # ...if it is at least MIN_S long; it is cut at MAX_S anyway
FIRST_MESSAGE_S = 1.25  # the glasses' first message leaves about this long after the clip starts
CUE_WINDOW_S = 10.0


class PauseCutter:
    """Cuts speech at pauses. Quiet = below a quarter of the loudest recent block."""

    def __init__(self) -> None:
        self.recent: deque[float] = deque(maxlen=50)
        self.buf: list[np.ndarray] = []
        self.quiet = 0.0

    def push(self, block: np.ndarray) -> np.ndarray | None:
        rms = float(np.sqrt(np.mean(block**2)))
        self.recent.append(rms)
        loud = rms > max(0.005, 0.25 * max(self.recent))
        if not self.buf and not loud:
            return None
        self.buf.append(block)
        self.quiet = 0.0 if loud else self.quiet + BLOCK_S
        length = len(self.buf) * BLOCK_S
        if (self.quiet >= PAUSE_S and length >= MIN_S) or length >= MAX_S:
            audio, self.buf, self.quiet = np.concatenate(self.buf), [], 0.0
            return audio
        return None


def stats(xs: list[float]) -> dict:
    if not xs:
        return dict(n=0)
    return dict(n=len(xs), median=statistics.median(xs), p95=float(np.percentile(xs, 95)), max=max(xs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", type=Path, required=True, help="the clip's sound track (16-bit PCM WAV)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7000)
    ap.add_argument("--model", choices=sorted(LLMS), default="gemma-3-4b")
    ap.add_argument("--help-models", nargs="*", default=["gemma-3-4b", "gemma-3-1b"], choices=sorted(LLMS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--compare", type=int, default=6, help="utterances to repeat without cues")
    ap.add_argument("--phone", action="store_true", help="run the language model on the Android phone (assistant.phone)")
    ap.add_argument("--glasses", default="same machine (loopback)", help="where the glasses program runs (for the report)")
    ap.add_argument("--out", type=Path, default=ARTIFACTS / "loop.json")
    args = ap.parse_args()

    audio = load_wav(args.wav)
    clip_s = len(audio) / SAMPLE_RATE
    models = Models()
    received = dict(first=None, events=0, event_bytes=0, crops=0, crop_bytes=0)
    handle = models.handle

    def counted(kind: int, payload: bytes) -> bytes:
        received["first"] = received["first"] or time.time()
        if kind == MSG_EVENT:
            received["events"] += 1
            received["event_bytes"] += len(payload)
        elif kind == MSG_CROP:
            received["crops"] += 1
            received["crop_bytes"] += len(payload)
        return handle(kind, payload)

    models.handle = counted
    start_companion(models, args.host, args.port)
    asr = Recognizer(WHISPER, args.threads)
    if args.phone:
        from assistant.phone import PhoneLLM, info as phone_info
        phone = phone_info()
        open_llm = lambda name: PhoneLLM(name, args.threads)  # noqa: E731
    else:
        phone = None
        open_llm = lambda name: Server(LLMS[name][0], args.threads)  # noqa: E731
    llm = open_llm(args.model)
    asr.transcribe(audio[: 2 * SAMPLE_RATE], "en")  # warm-up
    tasks.suggest_replies(llm, "Hello.", [])
    print("ready: start the glasses on the same clip", flush=True)
    while received["first"] is None:
        time.sleep(0.01)
    t0 = received["first"] - FIRST_MESSAGE_S  # wall time at which the clip started

    pending: queue.Queue = queue.Queue()
    captioned: queue.Queue = queue.Queue()
    rows: list[dict] = []

    def caption() -> None:  # speech recognition: every utterance, in order
        while True:
            item = pending.get()
            if item is None:
                captioned.put(None)
                return
            utterance, heard_at, clip_end = item
            heard = asr.transcribe(utterance, "en")
            row = dict(clip_end_s=clip_end, audio_s=heard.audio_s, text=heard.text, asr_s=heard.wall_s,
                       caption_delay_s=time.time() - heard_at, cues=models.recent_cues(CUE_WINDOW_S), heard_at=heard_at)
            rows.append(row)
            print(f"[{clip_end:6.1f}s] caption +{row['caption_delay_s']:.1f}s: {heard.text}", flush=True)
            captioned.put(row)

    def suggest() -> None:  # language model: only the newest caption, older ones are skipped to keep up
        while True:
            row = captioned.get()
            while row is not None and not captioned.empty():
                row["suggest_skipped"] = True
                row = captioned.get()
            if row is None:
                return
            if not row["text"]:
                row["suggest_skipped"] = True
                continue
            reply = tasks.suggest_replies(llm, row["text"], row["cues"])
            row.update(suggest=reply.text, suggest_s=reply.total_s, suggest_delay_s=time.time() - row["heard_at"])
            print(f"          cues {row['cues'] or 'none'} -> +{row['suggest_delay_s']:.1f}s: "
                  + reply.text.replace("\n", " | "), flush=True)

    workers = [threading.Thread(target=caption), threading.Thread(target=suggest)]
    for w in workers:
        w.start()
    cutter = PauseCutter()
    block = int(SAMPLE_RATE * BLOCK_S)
    for i in range(len(audio) // block):
        end = (i + 1) * BLOCK_S
        wait = t0 + end - time.time()  # the phone hears block i only once it has been spoken
        if wait > 0:
            time.sleep(wait)
        utterance = cutter.push(audio[i * block:(i + 1) * block])
        if utterance is not None:
            pending.put((utterance, time.time(), end))
    pending.put(None)
    for w in workers:
        w.join()
    live_events = dict(received)
    spoken = [r for r in rows if r["text"]]
    unprompted: dict = {}

    def save() -> dict:
        texts = [r["text"] for r in spoken] + [r["suggest"] for r in rows if "suggest" in r]
        report = dict(
            clip=args.wav.stem, clip_s=clip_s, cpu=cpu_name(), threads=args.threads, model=args.model,
            network_reachable=network_reachable(), glasses_on=args.glasses,
            llm_on="phone" if args.phone else "this computer", phone=phone,
            cutter=dict(pause_s=PAUSE_S, min_s=MIN_S, max_s=MAX_S), cue_window_s=CUE_WINDOW_S,
            received=dict(events=live_events["events"], event_bytes=live_events["event_bytes"],
                          crops=live_events["crops"], crop_bytes=live_events["crop_bytes"]),
            utterances=len(rows), utterance_s=stats([r["audio_s"] for r in rows]),
            asr_s=stats([r["asr_s"] for r in rows]), caption_delay_s=stats([r["caption_delay_s"] for r in rows]),
            suggestions=sum("suggest" in r for r in rows), suggestions_skipped=sum(r.get("suggest_skipped", False) for r in rows),
            suggestions_with_cues=sum(bool(r["cues"]) for r in rows if "suggest" in r),
            suggest_s=stats([r["suggest_s"] for r in rows if "suggest" in r]),
            suggest_delay_s=stats([r["suggest_delay_s"] for r in rows if "suggest" in r]),
            display=dict(messages=len(texts), bytes=sum(len(t.encode()) for t in texts),
                         messages_per_min=60 * len(texts) / clip_s,
                         bytes_per_min=60 * sum(len(t.encode()) for t in texts) / clip_s),
            unprompted=unprompted, rows=rows)
        args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
        return report

    save()  # the live part is on disk even if the phone drops out of the follow-up passes

    # Offline, on the same transcript.
    for r in [r for r in spoken if "suggest" in r][: args.compare]:
        r["suggest_without_cues"] = tasks.suggest_replies(llm, r["text"], []).text
    llm.stop()
    for name in args.help_models:
        with open_llm(name) as m:
            tasks.offer_help(m, "Hello.", [])  # warm-up
            replies = [tasks.offer_help(m, r["text"], r["cues"]) for r in spoken]
        offered = [x for x in replies if not x.text.strip().upper().startswith("NONE")]
        unprompted[name] = dict(
            utterances=len(replies), offered=len(offered), call_s=stats([x.total_s for x in replies]),
            compute_s_per_min=60 * sum(x.total_s for x in replies) / clip_s,
            replies=[x.text for x in replies])
        save()
    report = save()
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "unprompted")}, indent=1))
    for name, u in unprompted.items():
        print(name, {k: v for k, v in u.items() if k != "replies"})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
