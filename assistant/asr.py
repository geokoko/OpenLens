"""Speech recognition on the phone: Whisper (CTranslate2, INT8) on the CPU."""

from __future__ import annotations

import time
import wave
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from scipy.signal import resample_poly

SAMPLE_RATE = 16000


@dataclass
class Transcript:
    text: str
    language: str
    audio_s: float
    wall_s: float

    @property
    def real_time_factor(self) -> float:
        return self.wall_s / self.audio_s


def load_wav(path: Path) -> np.ndarray:
    """16-bit PCM WAV -> mono float32 at 16 kHz.

    faster-whisper's own decoder (PyAV) is not used: faster-whisper 1.2.1
    passes an argument that current PyAV releases no longer accept.
    """
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM, got {8 * w.getsampwidth()}-bit")
        rate, channels = w.getframerate(), w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    g = gcd(SAMPLE_RATE, rate)
    return resample_poly(pcm, SAMPLE_RATE // g, rate // g).astype(np.float32)


class Recognizer:
    def __init__(self, model_dir: Path, threads: int = 4):
        self.model = WhisperModel(str(model_dir), device="cpu", compute_type="int8", cpu_threads=threads)

    def __call__(self, audio_path: Path, language: str | None = None) -> Transcript:
        return self.transcribe(load_wav(audio_path), language)

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> Transcript:
        """`audio`: mono float32 at 16 kHz, e.g. straight from the microphone (never written to disk)."""
        t0 = time.perf_counter()
        segments, info = self.model.transcribe(audio, language=language, beam_size=1, vad_filter=False)
        text = " ".join(s.text.strip() for s in segments)  # the generator does the work
        return Transcript(text, info.language, len(audio) / SAMPLE_RATE, time.perf_counter() - t0)
