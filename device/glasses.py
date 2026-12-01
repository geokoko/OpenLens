"""On-glasses runtime for the Raspberry Pi Zero 2 W.

One loop, five pipeline modes (the configurations compared in the paper):

  stream   send every frame (colour JPEG) to the companion; no local work.
  crop     detect the face locally, send a 48x48 grey JPEG crop.
  cnn      detect + INT8 MobileNetV3 locally; nothing leaves the glasses.
  blend    detect + MediaPipe blendshapes + boosted trees locally; nothing leaves.
  cascade  detect + local model (cnn or blend); escalate the crop to the
           companion only when the local confidence is below --tau.

In every mode with a classifier, --tau-cue keeps the glasses silent when the
3-mood confidence is low (a wrong cue is worse than none for the wearer).

Every mode except `stream` runs the SCAN/ENGAGED state machine:
  SCAN     no face: detector on a 160x120 image about once per second,
           camera frame rate lowered.
  ENGAGED  face of at least --min-face px: detect + classify at --rate Hz.
  ESCALATE (cascade only) one crop round-trip to the companion.

Head cues (device/cues.py) come from the detector's five face points at no
extra model cost: approaching / moving away, facing you / turned away, nod
and shake. Nods are faster than the expression loop, so in ENGAGED the
detector can run at --pose-rate while the classifier stays at --rate.

The wearer gets a mood cue only when the smoothed mood changes. The run writes a
JSON report with per-stage wall/CPU time, state dwell times, bytes on the
wire and peak memory.
"""

from __future__ import annotations

import argparse
import json
import resource
import socket
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from device.cues import CueTracker  # noqa: E402
from device.protocol import MSG_CROP, MSG_EVENT, MSG_FRAME, recv_reply, send_msg  # noqa: E402

ASSETS = ROOT / "assets"
DEPLOY = ROOT / "artifacts" / "deploy"
CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
MOODS = ["negative", "neutral", "positive"]
CLASS_TO_MOOD = np.array([0, 0, 0, 2, 0, 2, 1])
GREY_MEAN, GREY_STD = 0.449, 0.226  # must match ml/train_cnn.py

MAIN_SIZE = (640, 480)
LORES_SIZE = (320, 240)
SCAN_SIZE = (160, 120)


# --------------------------------------------------------------------- camera
class Camera:
    """Returns (main_yuv420, lores_grey). Pi Camera via picamera2, else OpenCV.

    A video file is replayed in real time: each read returns the frame that
    matches the wall-clock time since the first read, skipping frames without
    decoding them. Replaying one recording gives every configuration the same
    input; decoding and colour conversion then cost CPU that the camera's ISP
    would otherwise do, and that cost is reported separately ("replay").
    """

    def __init__(self, source: str):
        self.picam = None
        self.replay = False
        if source == "picamera2":
            from picamera2 import Picamera2

            self.picam = Picamera2()
            cfg = self.picam.create_video_configuration(
                main={"size": MAIN_SIZE, "format": "YUV420"},
                lores={"size": LORES_SIZE, "format": "YUV420"},
                buffer_count=2,
            )
            self.picam.configure(cfg)
            self.picam.start()
        else:
            self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open video source {source!r}")
            self.replay = not source.isdigit()
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.t0: float | None = None
            self.pos = -1  # index of the last grabbed frame

    def set_rate(self, fps: float) -> None:
        if self.picam is not None:
            self.picam.set_controls({"FrameRate": fps})

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        if self.picam is not None:
            main, lores = self.picam.capture_arrays(["main", "lores"])[0]
            return main, lores[: LORES_SIZE[1], : LORES_SIZE[0]]
        if self.replay:
            now = time.perf_counter()
            self.t0 = now if self.t0 is None else self.t0
            target = max(int((now - self.t0) * self.fps), self.pos + 1)
            while self.pos < target:  # grab() demuxes only; retrieve() decodes the one frame used
                if not self.cap.grab():
                    raise EOFError("video source ended")
                self.pos += 1
            ok, bgr = self.cap.retrieve()
        else:
            ok, bgr = self.cap.read()
        if not ok:
            raise EOFError("video source ended")
        bgr = cv2.resize(bgr, MAIN_SIZE)
        main = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        grey = main[: MAIN_SIZE[1]]
        return main, cv2.resize(grey, LORES_SIZE, interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        if self.picam is not None:
            self.picam.stop()
        else:
            self.cap.release()


# ------------------------------------------------------------------- stages
class Detector:
    """YuNet on a grey image; returns the largest face (box, score, five points) in main-image pixels."""

    def __init__(self, threads: int):
        cv2.setNumThreads(threads)
        self.net = cv2.FaceDetectorYN.create(str(ASSETS / "face_detection_yunet_2023mar.onnx"), "", SCAN_SIZE,
                                             score_threshold=0.6, nms_threshold=0.3, top_k=5)

    def __call__(self, grey: np.ndarray) -> tuple[np.ndarray, float, np.ndarray] | None:
        h, w = grey.shape
        self.net.setInputSize((w, h))
        _, faces = self.net.detect(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))
        if faces is None or len(faces) == 0:
            return None
        best = max(faces, key=lambda f: f[2] * f[3])
        scale = MAIN_SIZE[0] / w
        return best[:4] * scale, float(best[14]), best[4:14] * scale


def face_crop(main_grey: np.ndarray, box: np.ndarray, margin: float = 0.2, size: int = 48) -> np.ndarray:
    """Square crop around the box with a margin, resized to size x size (FER2013's 48x48 by default)."""
    x, y, w, h = box
    side = max(w, h) * (1 + margin)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    H, W = main_grey.shape
    pad = max(0, -x0, -y0, x0 + s - W, y0 + s - H)
    if pad:
        main_grey = cv2.copyMakeBorder(main_grey, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0 = x0 + pad, y0 + pad
    return cv2.resize(main_grey[y0:y0 + s, x0:x0 + s], (size, size), interpolation=cv2.INTER_AREA)


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


class CnnClassifier:
    def __init__(self, threads: int, path: Path = DEPLOY / "student_v2_int8.onnx", size: int = 64):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.enable_cpu_mem_arena = False  # 512 MB of RAM: no pre-allocated arena
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.size = size

    def __call__(self, crop48: np.ndarray) -> np.ndarray:
        x = cv2.resize(crop48, (self.size, self.size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x = ((x / 255 - GREY_MEAN) / GREY_STD)[None, None]
        return softmax(self.sess.run(None, {"x": x})[0][0])


class BlendClassifier:
    """MediaPipe blendshapes (same preprocessing as training) + boosted trees."""

    def __init__(self, threads: int):
        import joblib

        from ml.blendshapes import Preprocess, make_landmarker

        del threads  # MediaPipe and the tree model are single-threaded per call

        self.pre = Preprocess(size=192, pad=0.25)
        self.landmarker = make_landmarker(0.3)
        self.trees = joblib.load(DEPLOY / "blend.joblib")
        self.last_features: np.ndarray | None = None

    def features(self, crop48: np.ndarray) -> np.ndarray | None:
        from ml.blendshapes import blendshape_dict

        scores = blendshape_dict(self.landmarker, self.pre.apply(crop48))
        if scores is None:
            self.last_features = None
            return None
        self.last_features = scores
        return np.clip(np.rint(np.fromiter(scores.values(), np.float32) * 255), 0, 255).astype(np.uint8)

    def expressions(self, threshold: float = 0.4) -> list[str]:
        """Readily visible expressions from the last blendshapes (no emotion inferred)."""
        if self.last_features is None:
            return []
        return [cue for cue, keys in CUES.items()
                if np.mean([self.last_features[k] for k in keys]) >= threshold]

    def classify(self, feats: np.ndarray) -> np.ndarray:
        # One thread: scikit-learn's default pool spends far more CPU than it
        # saves on a single sample.
        with threadpool_limits(1):
            return self.trees.predict_proba(feats[None])[0]


# Expression cues read directly from blendshape bytes (ARKit names).
CUES = {"smiling": ("mouthSmileLeft", "mouthSmileRight"), "brows raised": ("browInnerUp",),
        "frowning": ("browDownLeft", "browDownRight"), "mouth open": ("jawOpen",)}


# ------------------------------------------------------------------ metrics
@dataclass
class Metrics:
    wall: dict = field(default_factory=lambda: defaultdict(list))
    cpu: dict = field(default_factory=lambda: defaultdict(float))
    dwell: dict = field(default_factory=lambda: defaultdict(float))
    counts: dict = field(default_factory=lambda: defaultdict(int))
    payload_bytes: int = 0
    cues: list = field(default_factory=list)

    def timed(self, stage: str, fn, *args):
        w0, c0 = time.perf_counter(), time.process_time()
        out = fn(*args)
        self.wall[stage].append(time.perf_counter() - w0)
        self.cpu[stage] += time.process_time() - c0
        return out

    def summary(self) -> dict:
        stages = {}
        for k, v in self.wall.items():
            a = np.array(v) * 1000
            stages[k] = dict(n=len(a), mean_ms=float(a.mean()), p50_ms=float(np.median(a)),
                             p95_ms=float(np.percentile(a, 95)), cpu_s=self.cpu[k])
        return dict(stages=stages, dwell_s=dict(self.dwell), counts=dict(self.counts),
                    payload_bytes=self.payload_bytes, cues=self.cues)


def net_bytes() -> tuple[int, int]:
    """(rx, tx) bytes of all non-loopback interfaces, from /proc/net/dev."""
    rx = tx = 0
    try:
        for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
            name, data = line.split(":", 1)
            if name.strip() == "lo":
                continue
            f = data.split()
            rx, tx = rx + int(f[0]), tx + int(f[8])
    except OSError:
        pass
    return rx, tx


# --------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["stream", "crop", "cnn", "blend", "cascade"], required=True)
    ap.add_argument("--local", choices=["cnn", "blend"], default="cnn", help="local model in cascade mode")
    ap.add_argument("--tau", type=float, default=0.6,
                    help="cascade: escalate when the local 7-class confidence < tau (as in ml/analyze.py cascade)")
    ap.add_argument("--tau-cue", type=float, default=0.0,
                    help="stay silent when the 3-mood confidence < tau-cue (as in ml/analyze.py selective)")
    ap.add_argument("--cnn-model", default=str(DEPLOY / "student_v2_int8.onnx"), help="ONNX student for cnn mode")
    ap.add_argument("--crop", type=int, default=48, help="side of the face crop (classified locally and sent)")
    ap.add_argument("--cnn-input", type=int, default=64, help="side of the local CNN's input")
    ap.add_argument("--source", default="picamera2", help="picamera2, a camera index, or a video file")
    ap.add_argument("--companion", help="host:port of the companion server (stream/crop/cascade)")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--rate", type=float, default=4.0, help="ENGAGED classification rate (Hz)")
    ap.add_argument("--pose-rate", type=float, default=None,
                    help="ENGAGED detector rate for head cues (Hz, >= --rate; default --rate; 0 disables head cues)")
    ap.add_argument("--pose-input", choices=["lores", "main"], default="lores",
                    help="ENGAGED detector input: 320x240 lores or 640x480 main (finer points, ~4x cost)")
    ap.add_argument("--scan-period", type=float, default=1.0, help="SCAN detector period (s)")
    ap.add_argument("--min-face", type=int, default=40, help="smallest face width (main px) to engage")
    ap.add_argument("--lost-after", type=float, default=3.0, help="seconds without a face before SCAN")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument("--out", default="run.json")
    args = ap.parse_args()

    pose_rate = args.rate if args.pose_rate is None else args.pose_rate
    if pose_rate and pose_rate < args.rate:
        ap.error("--pose-rate must be 0 or at least --rate")
    # With --companion, every mode also forwards its cues as context for the
    # phone-side assistant (a few bytes per cue).
    needs_companion = args.mode in ("stream", "crop") or args.companion is not None
    if args.mode in ("stream", "crop") and not args.companion:
        ap.error(f"--mode {args.mode} needs --companion")
    sock = None
    if needs_companion:
        host, port = args.companion.rsplit(":", 1)
        sock = socket.create_connection((host, int(port)))
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    m = Metrics()
    cam = Camera(args.source)
    detector = Detector(args.threads) if args.mode != "stream" else None
    local = args.local if args.mode == "cascade" else args.mode
    if args.crop != 48 and (args.mode == "blend" or local == "blend"):
        ap.error("--crop applies to the CNN; the blendshape model takes 48x48 crops")
    cnn = CnnClassifier(args.threads, Path(args.cnn_model), args.cnn_input) if local == "cnn" else None
    blend = BlendClassifier(args.threads) if local == "blend" else None
    head = CueTracker() if pose_rate and args.mode != "stream" else None
    engaged_period = 1 / max(args.rate, pose_rate or 0)

    def cue_out(cue: dict) -> None:
        m.cues.append(cue)
        text = " ".join(str(v) for k, v in cue.items() if k not in ("t", "expressions"))
        print(f"[{cue['t']:7.2f}s] cue: {text} {cue.get('expressions', '')}", flush=True)
        if sock is not None:
            m.timed("event", send, MSG_EVENT, text.encode()[:64])
            m.counts["events_sent"] += 1

    def send(kind: int, payload: bytes) -> tuple[int, float]:
        m.payload_bytes += len(payload) + 5
        send_msg(sock, kind, payload)
        return recv_reply(sock)

    state, last_face, next_classify = "SCAN", 0.0, 0.0
    prev_state, prev_tick = None, None
    ema, mood, pending, pending_n = None, None, None, 0
    rx0, tx0 = net_bytes()
    c_start, t_start = time.process_time(), time.perf_counter()
    cam.set_rate(2.0 if args.mode != "stream" else args.rate)
    next_tick = t_start

    try:
        while time.perf_counter() - t_start < args.seconds:
            now = time.perf_counter()
            if now < next_tick:
                time.sleep(next_tick - now)
            tick = time.perf_counter()
            if prev_state is not None:
                m.dwell[prev_state] += tick - prev_tick
            prev_state, prev_tick = state, tick
            main_yuv, lores = m.timed("replay" if cam.replay else "capture", cam.read)
            main_grey = main_yuv[: MAIN_SIZE[1]]
            probs = None

            if args.mode == "stream":
                bgr = cv2.cvtColor(main_yuv, cv2.COLOR_YUV2BGR_I420)
                _, jpg = m.timed("jpeg_frame", cv2.imencode, ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
                m.timed("network", send, MSG_FRAME, jpg.tobytes())
                m.counts["frames_sent"] += 1
                period = 1 / args.rate
            else:
                if state == "SCAN":
                    grey_in = cv2.resize(lores, SCAN_SIZE, interpolation=cv2.INTER_AREA)
                else:
                    grey_in = main_grey if args.pose_input == "main" else lores
                found = m.timed(f"detect_{state.lower()}", detector, grey_in)
                if found is not None and found[0][2] >= args.min_face:
                    last_face = tick
                    if state == "SCAN":
                        state = "ENGAGED"
                        cam.set_rate(max(1 / engaged_period, 2.0))
                        m.counts["engage"] += 1
                    if head is not None:
                        for kind in m.timed("head_cues", head.update, tick - t_start, found[0], found[2]):
                            cue_out(dict(t=round(tick - t_start, 2), cue=kind))
                    # The classifier keeps its own schedule at --rate; the
                    # extra ticks only feed the head cues.
                    if tick < next_classify - engaged_period / 2:
                        next_tick = tick + engaged_period
                        continue
                    next_classify = max(next_classify + 1 / args.rate, tick + engaged_period / 2)
                    crop = m.timed("crop", face_crop, main_grey, found[0], 0.2, args.crop)
                    if cnn is not None:
                        probs = m.timed("cnn", cnn, crop)
                    elif blend is not None:  # `crop` mode has no local model
                        feats = m.timed("blendshapes", blend.features, crop)
                        if feats is not None:
                            probs = m.timed("trees", blend.classify, feats)
                    m.counts["classified"] += 1
                    if args.mode == "crop" or (
                        args.mode == "cascade" and sock is not None and (probs is None or probs.max() < args.tau)
                    ):
                        _, jpg = m.timed("jpeg_crop", cv2.imencode, ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        label, conf = m.timed("network", send, MSG_CROP, jpg.tobytes())
                        probs = np.full(len(CLASSES), (1 - conf) / (len(CLASSES) - 1))
                        probs[label] = conf
                        m.counts["escalated"] += 1
                elif state == "ENGAGED" and tick - last_face > args.lost_after:
                    state = "SCAN"
                    cam.set_rate(2.0)
                    ema, mood = None, None
                    if head is not None:
                        head.reset()
                    cue_out(dict(t=round(tick - t_start, 2), cue="left"))
                period = engaged_period if state == "ENGAGED" else args.scan_period

            # Stay silent when unsure; otherwise smooth the mood and cue only on
            # a change that holds for two ticks.
            if probs is not None:
                mood_p = np.bincount(CLASS_TO_MOOD, weights=probs, minlength=3)
                if mood_p.max() < args.tau_cue:
                    m.counts["abstained"] += 1
                    probs = None
            if probs is not None:
                ema = mood_p if ema is None else 0.5 * ema + 0.5 * mood_p
                cand = int(ema.argmax())
                pending_n = pending_n + 1 if cand == pending else 1
                pending = cand
                if pending_n >= 2 and cand != mood:
                    mood = cand
                    cue: dict[str, object] = dict(t=round(tick - t_start, 2), mood=MOODS[cand])
                    if blend is not None:
                        cue["expressions"] = blend.expressions()
                    cue_out(cue)

            next_tick = tick + period
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        cam.close()
        if sock is not None:
            sock.close()

    rx1, tx1 = net_bytes()
    total_s = time.perf_counter() - t_start
    report = dict(args=vars(args), total_s=total_s, cpu_s=time.process_time() - c_start,
                  wire_tx_bytes=tx1 - tx0, wire_rx_bytes=rx1 - rx0,
                  peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, **m.summary())
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("total_s", "cpu_s", "wire_tx_bytes", "payload_bytes", "peak_rss_mb")}))


if __name__ == "__main__":
    main()
