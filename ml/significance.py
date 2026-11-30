"""Is the cascade's gain over the on-glasses model real? Paired tests on the test split.

For the deployed student, the teacher and the cascade at tau*, counts the
test faces on which one is right and the other wrong (exact McNemar test)
and bootstraps the accuracy gain, for the seven classes and for the three
moods the wearer hears.

  python -m ml.significance        # writes artifacts/significance.json
"""

from __future__ import annotations

import json
import math

import numpy as np

from ml.analyze import CLASS_TO_MOOD, DEPLOY, cnn_input, load_split, mood_probs, onnx_probs, softmax
from ml.data import ARTIFACTS


def mcnemar(first: np.ndarray, second: np.ndarray) -> dict:
    """Faces only `second` gets right, only `first` gets right, and the exact two-sided p-value."""
    gained, lost = int((~first & second).sum()), int((first & ~second).sum())
    n, k = gained + lost, min(gained, lost)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return dict(gained=gained, lost=lost, net=gained - lost, p=p)


def main() -> None:
    analysis = json.loads((ARTIFACTS / "analysis.json").read_text())
    models = json.loads((ARTIFACTS / "models.json").read_text())
    student_name = analysis["deployed_student"]
    tau = analysis["cascade"][student_name]["tau_star"]
    x, y = load_split("test")
    student = onnx_probs(DEPLOY / f"{student_name}.onnx", cnn_input(x, 64))
    teacher = softmax(np.load(ARTIFACTS / f"cnn_teacher_s{models['teacher']['seed']}_logits.npz")["test"])
    escalated = student.max(1) < tau
    cascade = np.where(escalated[:, None], teacher, student)

    right = {n: p.argmax(1) == y for n, p in (("student", student), ("teacher", teacher), ("cascade", cascade))}
    mood = {n: mood_probs(p).argmax(1) == CLASS_TO_MOOD[y] for n, p in (("student", student), ("cascade", cascade))}
    rng = np.random.default_rng(0)
    gain = right["cascade"].astype(float) - right["student"].astype(float)
    boot = [gain[rng.integers(0, len(y), len(y))].mean() for _ in range(10000)]
    out = dict(
        n=len(y), tau=tau, escalated=int(escalated.sum()),
        seven_class=dict(student_vs_cascade=mcnemar(right["student"], right["cascade"]),
                         cascade_vs_teacher=mcnemar(right["cascade"], right["teacher"]),
                         gain=float(gain.mean()), gain_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]),
        mood=dict(student_acc=float(mood["student"].mean()), cascade_acc=float(mood["cascade"].mean()),
                  student_vs_cascade=mcnemar(mood["student"], mood["cascade"])),
        on_escalated=dict(student_acc=float(right["student"][escalated].mean()),
                          teacher_acc=float(right["teacher"][escalated].mean())))
    (ARTIFACTS / "significance.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
