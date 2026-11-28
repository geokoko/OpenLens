"""Head and distance cues from the face detector's output, at no extra model cost.

YuNet already returns, for every face, its box and five points (eyes, nose
tip, mouth corners). From those alone the glasses derive three cues besides
the expression:

  approach  the person is getting closer / moving away (face width over time)
  facing    the person's head is turned towards the wearer, or away
  gesture   a nod (yes) or a head shake (no)

All windows are in seconds, so the same detectors run at any sampling rate;
ml/eval_cues.py measures how their accuracy depends on that rate.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pose:
    """Head-orientation proxies from YuNet's five points, roll removed.

    yaw    horizontal offset of the nose tip from the eye midpoint, in
           inter-ocular distances (0 when the face points at the camera)
    pitch  vertical position of the nose tip between the eye line (0) and
           the mouth line (1); it grows when the head tips down
    """

    yaw: float
    pitch: float


def pose_from_points(points: np.ndarray) -> Pose | None:
    """`points`: YuNet's 10 values (right eye, left eye, nose, right and left mouth corner)."""
    p = np.asarray(points, dtype=np.float64).reshape(5, 2)
    eye_r, eye_l, nose, mouth_r, mouth_l = p
    eyes = (eye_r + eye_l) / 2
    mouth = (mouth_r + mouth_l) / 2
    dx, dy = eye_l - eye_r
    iod = math.hypot(dx, dy)
    if iod < 1e-6:
        return None
    c, s = dx / iod, dy / iod  # rotate so that the eye line is horizontal

    def unroll(v: np.ndarray) -> tuple[float, float]:
        x, y = v - eyes
        return c * x + s * y, -s * x + c * y

    nx, ny = unroll(nose)
    _, my = unroll(mouth)
    if my < 1e-6:
        return None
    return Pose(yaw=nx / iod, pitch=ny / my)


def count_legs(values: np.ndarray, a: float) -> int:
    """Alternating moves of at least `a` in a sequence (a zig-zag with threshold a)."""
    if len(values) < 2:
        return 0
    pivot = extreme = float(values[0])
    direction, legs = 0, 0
    for v in values[1:]:
        v = float(v)
        if direction == 0:
            if abs(v - pivot) >= a:
                direction, extreme, legs = (1 if v > pivot else -1), v, 1
        elif direction * (v - extreme) > 0:
            extreme = v
        elif abs(extreme - v) >= a:
            direction, extreme, legs = -direction, v, legs + 1
    return legs


@dataclass(frozen=True)
class CueParams:
    # head gestures
    window_s: float = 1.5  # a nod or shake fits in this window
    nod_amp: float = 0.08  # pitch change per leg (fraction of eye-mouth distance)
    shake_amp: float = 0.15  # yaw change per leg (inter-ocular distances)
    min_legs: int = 2  # down-up for a nod, left-right for a shake
    refractory_s: float = 1.0
    smooth_s: float = 0.1  # low-pass time constant on the pose (detector jitter)
    # facing
    facing_yaw: float = 0.15  # |yaw| below this (about 25 degrees) counts as facing the wearer
    facing_hold_s: float = 0.5
    # approach
    approach_window_s: float = 1.0
    approach_rate: float = 0.25  # d(log face width)/dt, per second
    approach_min_change: float = 0.10  # at least 10% width change over the window


class CueTracker:
    """Feed one detection per sample; returns the cues that fire on it."""

    def __init__(self, params: CueParams = CueParams()):
        self.p = params
        self.reset()

    def reset(self) -> None:
        self.poses: deque[tuple[float, float, float]] = deque()  # (t, yaw, pitch)
        self.widths: deque[tuple[float, float]] = deque()  # (t, log width)
        self.last_gesture_t = -math.inf
        self.smoothed: tuple[float, float, float] | None = None  # (t, yaw, pitch)
        self.facing: bool | None = None
        self.facing_candidate: bool | None = None
        self.facing_since = 0.0
        self.motion: str | None = None  # "approaching", "moving away" or None

    def update(self, t: float, box: np.ndarray, points: np.ndarray) -> list[str]:
        cues: list[str] = []
        pose = pose_from_points(points)
        if pose is not None:
            cues += self._gesture(t, pose)
            cues += self._facing(t, pose)
        cues += self._approach(t, float(box[2]))
        return cues

    def _gesture(self, t: float, pose: Pose) -> list[str]:
        p = self.p
        # Exponential smoothing with a time constant, so that it filters the
        # same at every sampling rate (at 4 Hz it barely acts).
        if self.smoothed is None:
            yaw, pitch = pose.yaw, pose.pitch
        else:
            t0, y0, p0 = self.smoothed
            k = 1 - math.exp(-(t - t0) / p.smooth_s)
            yaw, pitch = y0 + k * (pose.yaw - y0), p0 + k * (pose.pitch - p0)
        self.smoothed = (t, yaw, pitch)
        self.poses.append((t, yaw, pitch))
        while self.poses and self.poses[0][0] < t - p.window_s:
            self.poses.popleft()
        if t - self.last_gesture_t < p.refractory_s or len(self.poses) < 3:
            return []
        arr = np.array(self.poses)
        yaw, pitch = arr[:, 1], arr[:, 2]
        # Each axis's movement in units of its own threshold, so that the
        # dominant axis decides between a nod and a shake.
        nod = count_legs(pitch, p.nod_amp) >= p.min_legs
        shake = count_legs(yaw, p.shake_amp) >= p.min_legs
        if nod and shake:
            nod = np.ptp(pitch) / p.nod_amp >= np.ptp(yaw) / p.shake_amp
            shake = not nod
        if not (nod or shake):
            return []
        self.last_gesture_t = t
        self.poses.clear()
        return ["nod" if nod else "shake"]

    def _facing(self, t: float, pose: Pose) -> list[str]:
        p = self.p
        # Hysteresis: turning away needs a clearer yaw than turning back.
        limit = p.facing_yaw * (1.3 if self.facing else 1.0)
        now = abs(pose.yaw) < limit
        if now != self.facing_candidate:
            self.facing_candidate, self.facing_since = now, t
        if now != self.facing and t - self.facing_since >= p.facing_hold_s:
            self.facing = now
            return ["facing you" if now else "turned away"]
        return []

    def _approach(self, t: float, width: float) -> list[str]:
        p = self.p
        if width <= 0:
            return []
        self.widths.append((t, math.log(width)))
        while self.widths and self.widths[0][0] < t - p.approach_window_s:
            self.widths.popleft()
        if len(self.widths) < 3 or self.widths[-1][0] - self.widths[0][0] < 0.6 * p.approach_window_s:
            return []
        ts, lw = np.array(self.widths).T
        slope = float(np.polyfit(ts - ts[0], lw, 1)[0])
        change = lw[-1] - lw[0]
        if slope > p.approach_rate and change > math.log1p(p.approach_min_change):
            state = "approaching"
        elif slope < -p.approach_rate and change < -math.log1p(p.approach_min_change):
            state = "moving away"
        elif abs(slope) < p.approach_rate / 2:
            state = None
        else:
            state = self.motion  # between the thresholds: keep the current state
        if state != self.motion:
            self.motion = state
            return [state] if state else []
        return []
