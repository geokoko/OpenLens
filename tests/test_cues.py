"""Synthetic checks of device/cues.py: a 3D five-point face, rotated and projected.

  .venv/bin/python -m tests.test_cues
"""

from __future__ import annotations

import math

import numpy as np

from device.cues import CueTracker, count_legs, pose_from_points

# Five points of an average face in cm (x right, y down, z towards the camera):
# right eye, left eye, nose tip, right and left mouth corner.
FACE = np.array([[-3.2, 0, 0], [3.2, 0, 0], [0, 4.0, 2.0], [-2.5, 7.0, 0.5], [2.5, 7.0, 0.5]])
FOCAL = 500.0  # pixels


def project(yaw_deg: float, pitch_deg: float, dist_cm: float, roll_deg: float = 0.0):
    y, p, r = map(math.radians, (yaw_deg, pitch_deg, roll_deg))
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    pts = FACE @ (rz @ rx @ ry).T
    z = dist_cm - pts[:, 2]
    uv = FOCAL * pts[:, :2] / z[:, None] + [320, 240]
    width = FOCAL * 15.0 / dist_cm  # a 15 cm wide face box
    box = np.array([uv[:, 0].mean() - width / 2, uv[:, 1].min() - width / 3, width, width * 1.2])
    return box, uv.reshape(-1)


def run(fn, seconds: float, rate: float, noise_px: float = 0.3, seed: int = 0) -> list[tuple[float, str]]:
    """fn(t) -> (yaw, pitch, dist); returns the cues fired, with their times."""
    rng = np.random.default_rng(seed)
    tracker, out = CueTracker(), []
    for i in range(int(seconds * rate)):
        t = i / rate
        box, pts = project(*fn(t))
        pts = pts + rng.normal(0, noise_px, pts.shape)
        box = box * (1 + rng.normal(0, 0.02))
        out += [(round(t, 2), c) for c in tracker.update(t, box, pts)]
    return out


def still(t):  # small natural sway
    return 3 * math.sin(2 * math.pi * 0.3 * t), 2 * math.sin(2 * math.pi * 0.2 * t), 80

def nod(t):  # one nod per 1.5 s: 15 degrees at 2 Hz for 0.5 s
    ph = t % 1.5
    return 0, (15 * math.sin(2 * math.pi * 2 * ph) if ph < 0.5 else 0), 80

def shake(t):
    ph = t % 2.0
    return (25 * math.sin(2 * math.pi * 2 * ph) if ph < 1.0 else 0), 0, 80


def gestures(cues):
    return [c for _, c in cues if c in ("nod", "shake")]


def main() -> None:
    assert count_legs(np.array([0, 1, 0, 1]), 0.5) == 3
    assert count_legs(np.array([0, 0.2, 0.1, 0.3]), 0.5) == 0

    # Pose proxies: zero when frontal, signed with the rotation, roll-invariant.
    f = pose_from_points(project(0, 0, 100)[1])
    assert abs(f.yaw) < 1e-9
    assert pose_from_points(project(20, 0, 100)[1]).yaw * pose_from_points(project(-20, 0, 100)[1]).yaw < 0
    assert pose_from_points(project(0, 15, 100)[1]).pitch != f.pitch
    rolled = pose_from_points(project(10, 0, 100, roll_deg=25)[1])
    assert abs(rolled.yaw - pose_from_points(project(10, 0, 100)[1]).yaw) < 1e-6

    for rate in (30, 15, 10):
        assert gestures(run(still, 20, rate)) == [], rate
        g = gestures(run(nod, 15, rate))
        assert len(g) >= 8 and set(g) == {"nod"}, (rate, g)
        g = gestures(run(shake, 16, rate))
        assert len(g) >= 7 and set(g) == {"shake"}, (rate, g)

    print("nods found at each rate (10 nods, 2 Hz):",
          {r: len(gestures(run(nod, 15, r))) for r in (30, 15, 10, 8, 6, 5, 4)})

    # Facing: away after turning 40 degrees, back after returning.
    cues = [c for _, c in run(lambda t: (0 if t < 2 or t > 5 else 40, 0, 120), 8, 10)]
    assert cues == ["facing you", "turned away", "facing you"], cues

    # Approach: walking from 3 m to 1 m at 1 m/s, then standing, then leaving.
    def walk(t):
        d = 300 - 100 * t if t < 2 else (100 if t < 5 else 100 + 100 * (t - 5))
        return 0, 0, d
    cues = [c for _, c in run(walk, 7, 4) if c in ("approaching", "moving away")]
    assert cues == ["approaching", "moving away"], cues
    print("all cue checks passed")


if __name__ == "__main__":
    main()
