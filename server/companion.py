"""Companion (phone/laptop) server: answers frames, crops or blendshapes.

  MSG_FRAME  colour JPEG frame -> YuNet face detection + teacher CNN
  MSG_CROP   48x48 grey JPEG   -> teacher CNN (ResNet-18, flip TTA)
  MSG_BLEND  52 uint8 scores   -> blendshape boosted trees
  MSG_EVENT  a cue's text      -> kept in memory (last 20) as context for the assistant

Replies 2 bytes: class index and confidence*255 (255 class = no face; 0, 0
acknowledges an event). Nothing is stored: payloads are decoded, classified
and dropped; events live only in memory.

  python -m server.companion --port 7000
"""

from __future__ import annotations

import argparse
import asyncio
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
import onnxruntime as ort
from threadpoolctl import threadpool_limits

from device.glasses import GREY_MEAN, GREY_STD, Detector, face_crop, softmax
from device.protocol import HEADER, MSG_BLEND, MSG_CROP, MSG_EVENT, MSG_FRAME

DEPLOY = Path(__file__).resolve().parent.parent / "artifacts" / "deploy"
NO_FACE = bytes([255, 0])
ACK = bytes([0, 0])
MAX_EVENT_BYTES = 64


class Models:
    def __init__(self, deploy: Path = DEPLOY, crop: int = 48) -> None:
        providers = ["CPUExecutionProvider"]
        self.crop = crop  # side of the face crop the larger model was trained on
        self.teacher = ort.InferenceSession(str(deploy / "teacher_fp32.onnx"), providers=providers)
        self.blend = joblib.load(DEPLOY / "blend.joblib")
        self.detector = Detector(threads=4)
        self.events: deque[tuple[float, str]] = deque(maxlen=20)  # (time.time(), cue)

    def recent_cues(self, seconds: float = 10.0) -> list[str]:
        """Cues the glasses gave in the last `seconds`, oldest first, without repeats."""
        now, out = time.time(), []
        for t, cue in list(self.events):
            if now - t <= seconds and cue not in out:
                out.append(cue)
        return out

    def teacher_probs(self, crop48: np.ndarray) -> np.ndarray:
        x = cv2.resize(crop48, (112, 112), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x = ((x / 255 - GREY_MEAN) / GREY_STD)[None, None]
        batch = np.concatenate([x, x[..., ::-1]])  # same flip TTA as in training
        logits = self.teacher.run(None, {"x": np.ascontiguousarray(batch)})[0].mean(0)
        return softmax(logits)

    def handle(self, kind: int, payload: bytes) -> bytes:
        if kind == MSG_CROP:
            crop = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
            probs = self.teacher_probs(crop)
        elif kind == MSG_FRAME:
            bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            found = self.detector(cv2.resize(grey, (320, 240), interpolation=cv2.INTER_AREA))
            if found is None:
                return NO_FACE
            probs = self.teacher_probs(face_crop(grey, found[0], size=self.crop))
        elif kind == MSG_EVENT:
            if len(payload) > MAX_EVENT_BYTES:
                raise ValueError(f"event of {len(payload)} bytes")
            self.events.append((time.time(), payload.decode("utf-8", errors="replace")))
            return ACK
        elif kind == MSG_BLEND:
            with threadpool_limits(1):
                probs = self.blend.predict_proba(np.frombuffer(payload, np.uint8)[None])[0]
        else:
            raise ValueError(f"unknown message type {kind}")
        label = int(probs.argmax())
        return bytes([label, int(round(float(probs[label]) * 255))])


async def serve(models: Models, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    peer = writer.get_extra_info("peername")
    n, nbytes, t0 = 0, 0, time.perf_counter()
    try:
        while True:
            kind, length = HEADER.unpack(await reader.readexactly(HEADER.size))
            payload = await reader.readexactly(length)
            writer.write(models.handle(kind, payload))
            await writer.drain()
            n, nbytes = n + 1, nbytes + HEADER.size + length
    except asyncio.IncompleteReadError:
        pass
    finally:
        writer.close()
        dt = time.perf_counter() - t0
        print(f"{peer}: {n} messages, {nbytes} bytes in {dt:.1f}s ({nbytes / max(dt, 1e-9) / 1024:.1f} KiB/s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7000)
    ap.add_argument("--deploy", type=Path, default=DEPLOY,
                    help="directory with teacher_fp32.onnx (artifacts/deploy_video for the video-trained model)")
    ap.add_argument("--crop", type=int, default=48, help="side of the face crop the larger model was trained on")
    args = ap.parse_args()
    models = Models(args.deploy, args.crop)

    async def run() -> None:
        server = await asyncio.start_server(lambda r, w: serve(models, r, w), args.host, args.port)
        print(f"companion listening on {args.host}:{args.port}", flush=True)
        async with server:
            await server.serve_forever()

    asyncio.run(run())


if __name__ == "__main__":
    main()
