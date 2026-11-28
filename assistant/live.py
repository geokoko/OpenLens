"""Live demo of the phone side: companion server + private assistant, no network needed.

The process is the glasses' companion (it answers escalated crops and keeps
the cue events the glasses send) and the wearer's assistant:

  captions     the phone microphone is cut into utterances and transcribed
  suggestions  press Enter: three replies to the last utterance, using the
               cues the glasses gave in the last 10 s
  translate    type t + Enter: the last utterance in English

Audio is never written to disk: each utterance is transcribed from memory
and dropped. Run it, then point the glasses at it:

  .venv/bin/python -m assistant.live --port 7000
  .venv/bin/python -m device.glasses --mode cascade --tau 0.42 --companion <this-host>:7000
"""

from __future__ import annotations

import argparse
import asyncio
import queue
import sys
import threading

import numpy as np

from assistant import tasks
from assistant.asr import SAMPLE_RATE, Recognizer
from assistant.bench import LLMS, WHISPER
from assistant.llm import Server
from server.companion import Models, serve

BLOCK_S = 0.1
SILENCE_END_S = 0.8  # an utterance ends after this much quiet
MIN_UTTERANCE_S = 0.5
MAX_UTTERANCE_S = 15.0


class Segmenter:
    """Energy-based utterance cutter, calibrated on the first second of room noise."""

    def __init__(self) -> None:
        self.noise: list[float] = []
        self.threshold: float | None = None
        self.buf: list[np.ndarray] = []
        self.quiet = 0.0

    def push(self, block: np.ndarray) -> np.ndarray | None:
        rms = float(np.sqrt(np.mean(block**2)))
        if self.threshold is None:
            self.noise.append(rms)
            if len(self.noise) * BLOCK_S >= 1.0:
                self.threshold = max(0.01, 3 * float(np.median(self.noise)))
            return None
        loud = rms > self.threshold
        if not self.buf and not loud:
            return None
        self.buf.append(block)
        self.quiet = 0.0 if loud else self.quiet + BLOCK_S
        length = len(self.buf) * BLOCK_S
        if self.quiet >= SILENCE_END_S or length >= MAX_UTTERANCE_S:
            audio, self.buf, self.quiet = np.concatenate(self.buf), [], 0.0
            return audio if length >= MIN_UTTERANCE_S + SILENCE_END_S else None
        return None


def start_companion(models: Models, host: str, port: int) -> None:
    def run() -> None:
        async def main() -> None:
            server = await asyncio.start_server(lambda r, w: serve(models, r, w), host, port)
            async with server:
                await server.serve_forever()
        asyncio.run(main())
    threading.Thread(target=run, daemon=True).start()


def main() -> None:
    import sounddevice as sd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7000)
    ap.add_argument("--model", choices=sorted(LLMS), default="gemma-3-4b")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--language", default=None, help="speech language (default: detect)")
    args = ap.parse_args()

    models = Models()
    start_companion(models, args.host, args.port)
    asr = Recognizer(WHISPER, args.threads)
    gguf, _ = LLMS[args.model]
    llm = Server(gguf, args.threads)
    print(f"companion on {args.host}:{args.port}; assistant {args.model}. "
          "Enter = suggest replies, t = translate, q = quit.", flush=True)

    blocks: queue.Queue[np.ndarray] = queue.Queue()
    last = {"text": ""}

    def listen() -> None:
        seg = Segmenter()
        while True:
            utterance = seg.push(blocks.get())
            if utterance is not None:
                heard = asr.transcribe(utterance, args.language)
                del utterance  # audio is dropped once transcribed
                if heard.text:
                    last["text"] = heard.text
                    print(f"  [caption, {heard.language}, {heard.wall_s:.1f} s] {heard.text}", flush=True)

    threading.Thread(target=listen, daemon=True).start()
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=int(SAMPLE_RATE * BLOCK_S),
                            callback=lambda data, *_: blocks.put(data[:, 0].copy()))
    try:
        with stream:
            for line in sys.stdin:
                cmd = line.strip().lower()
                if cmd == "q":
                    break
                if not last["text"]:
                    print("  (nothing heard yet)", flush=True)
                    continue
                if cmd == "t":
                    reply = tasks.translate(llm, last["text"])
                else:
                    reply = tasks.suggest_replies(llm, last["text"], models.recent_cues())
                    print(f"  cues from the glasses: {models.recent_cues() or 'none'}")
                print(f"  [{reply.total_s:.1f} s]\n  " + reply.text.replace("\n", "\n  "), flush=True)
    finally:
        llm.stop()


if __name__ == "__main__":
    main()
