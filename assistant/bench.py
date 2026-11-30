"""Feasibility of the phone-side assistant: latency and memory of each task.

The workstation stands in for the phone, pinned to --threads CPU threads
(no GPU). Run it with networking switched off to show that nothing needs
the internet:

  unshare -rn sh -c 'ip link set lo up && .venv/bin/python -m assistant.bench'

Test speech is synthesised with espeak-ng (latency does not depend on the
voice); the image is a camera frame (--image). Writes
artifacts/assistant_bench.json.
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from assistant import tasks
from assistant.asr import Recognizer
from assistant.llm import Server
from ml.data import ARTIFACTS

MODELS = ARTIFACTS / "models"
LLMS = {  # name: (GGUF, vision projector or None)
    "gemma-3-1b": (MODELS / "llm/gemma-3-1b/gemma-3-1b-it-Q4_K_M.gguf", None),
    "gemma-3-4b": (MODELS / "llm/gemma-3-4b/gemma-3-4b-it-Q4_K_M.gguf",
                   MODELS / "llm/gemma-3-4b-mmproj/mmproj-model-f16.gguf"),
    "qwen2.5-1.5b": (MODELS / "llm/qwen2.5-1.5b/qwen2.5-1.5b-instruct-q4_k_m.gguf", None),  # Apache-2.0
}
WHISPER = MODELS / "asr/whisper-small"
SPEECH = {  # language: (espeak voice, sentence the conversation partner says)
    "en": ("en-us", "Hi, it's really good to see you again. Do you want to grab a coffee after the meeting?"),
    "el": ("el", "Καλημέρα, χαίρομαι πολύ που σε βλέπω. Θέλεις να πάμε για καφέ μετά τη συνάντηση;"),
}
CUES = ["smiling", "facing you", "nodded"]


def network_reachable() -> bool:
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=3).close()
        return True
    except OSError:
        return False


def synthesise(text: str, voice: str, out: Path) -> Path:
    subprocess.run(["espeak-ng", "-v", voice, "-s", "150", "-w", str(out), text], check=True)
    return out


def median_reply(fn, n: int) -> dict:
    fn()  # warm-up (model pages, prompt templates)
    runs = [fn() for _ in range(n)]
    return dict(first_token_s=statistics.median(r.first_token_s for r in runs),
                total_s=statistics.median(r.total_s for r in runs),
                decode_tok_s=statistics.median(r.decode_tok_s for r in runs),
                prompt_tokens=runs[0].prompt_tokens, output_tokens=statistics.median(r.output_tokens for r in runs),
                example=runs[0].text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=3, help="timed repetitions per task (after one warm-up)")
    ap.add_argument("--image", type=Path, required=True, help="JPEG camera frame for the scene question")
    ap.add_argument("--out", type=Path, default=ARTIFACTS / "assistant_bench.json")
    args = ap.parse_args()

    report: dict = dict(threads=args.threads, cpu=cpu_name(), network_reachable=network_reachable())
    print(f"network reachable: {report['network_reachable']}", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        rec = Recognizer(WHISPER, args.threads)
        report["asr"] = {"model": "whisper-small int8", "model_mb": dir_mb(WHISPER)}
        heard = {}
        for lang, (voice, sentence) in SPEECH.items():
            wav = synthesise(sentence, voice, Path(tmp) / f"{lang}.wav")
            rec(wav, lang)  # warm-up
            runs = [rec(wav, lang) for _ in range(args.n)]
            heard[lang] = runs[0].text
            report["asr"][lang] = dict(audio_s=runs[0].audio_s, wall_s=statistics.median(r.wall_s for r in runs),
                                       rtf=statistics.median(r.real_time_factor for r in runs),
                                       reference=sentence, transcript=runs[0].text)
            print(f"asr {lang}: {report['asr'][lang]['wall_s']:.2f} s for {runs[0].audio_s:.1f} s audio "
                  f"-> {runs[0].text!r}", flush=True)
        del rec

    image = args.image.read_bytes()
    report["llm"] = {}
    for name, (gguf, mmproj) in LLMS.items():
        with Server(gguf, args.threads, mmproj=mmproj) as llm:
            r = dict(model_mb=gguf.stat().st_size / 2**20 + (mmproj.stat().st_size / 2**20 if mmproj else 0))
            r["suggest"] = median_reply(lambda: tasks.suggest_replies(llm, heard["en"], CUES), args.n)
            # Translate the reference sentence: the synthetic Greek voice is too robotic for a
            # meaningful transcript, and this measures the translation step on its own.
            r["translate_el_en"] = median_reply(lambda: tasks.translate(llm, SPEECH["el"][1]), args.n)
            if mmproj is not None:
                r["describe"] = median_reply(lambda: tasks.describe_scene(llm, image), args.n)
            r["rss_mb"] = llm.rss_mb()
        report["llm"][name] = r
        for task in ("suggest", "translate_el_en", "describe"):
            if task in r:
                t = r[task]
                print(f"{name} {task}: first token {t['first_token_s']:.2f} s, total {t['total_s']:.2f} s, "
                      f"{t['decode_tok_s']:.1f} tok/s -> {t['example']!r}", flush=True)
        print(f"{name}: {r['model_mb']:.0f} MB on disk, {r['rss_mb']:.0f} MB resident", flush=True)

    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"wrote {args.out}")


def cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def dir_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.iterdir()) / 2**20


if __name__ == "__main__":
    sys.exit(main())
