"""Accuracy, cascade and crop-compression analysis (workstation, FER2013).

Every operating point is chosen on the validation split and reported on the
test split. Writes artifacts/analysis.json (consumed by ml/figures.py).
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score

from ml.data import ARTIFACTS, CLASS_TO_MOOD, load_split
from ml.export import DEPLOY, SEEDS, cnn_input

TAUS = np.round(np.linspace(0.0, 1.0, 101), 2)
TOLERANCE = 0.02  # accuracy the cascade may lose against server-only


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def mood_probs(p: np.ndarray) -> np.ndarray:
    out = np.zeros((len(p), 3), dtype=np.float64)
    for c, m in enumerate(CLASS_TO_MOOD):
        out[:, m] += p[:, c]
    return out


def scores(p: np.ndarray, y: np.ndarray) -> dict:
    pred = p.argmax(1)
    mp, my = mood_probs(p).argmax(1), CLASS_TO_MOOD[y]
    return dict(acc=float((pred == y).mean()), macro_f1=float(f1_score(y, pred, average="macro")),
                mood_acc=float((mp == my).mean()), mood_macro_f1=float(f1_score(my, mp, average="macro")))


def onnx_probs(path, x: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return softmax(np.concatenate([sess.run(None, {"x": x[i:i + 256]})[0] for i in range(0, len(x), 256)]))


def cascade(local: np.ndarray, valid: np.ndarray, server: np.ndarray, y: np.ndarray) -> list[dict]:
    """Escalate to the server when the local confidence < tau (or no local result)."""
    conf = np.where(valid, np.nan_to_num(local).max(1), -1.0)
    rows = []
    for tau in TAUS:
        esc = conf < tau
        p = np.where(esc[:, None], server, np.nan_to_num(local))
        rows.append(dict(tau=float(tau), escalated=float(esc.mean()), **scores(p, y)))
    return rows


def selective(local: np.ndarray, valid: np.ndarray, y: np.ndarray) -> list[dict]:
    """Stay silent when unsure: coverage vs accuracy of the cues actually given (mood level)."""
    mp = mood_probs(np.nan_to_num(local))
    conf = np.where(valid, mp.max(1), -1.0)
    my = CLASS_TO_MOOD[y]
    rows = []
    for tau in TAUS:
        speak = conf >= tau
        if speak.sum() == 0:
            break
        rows.append(dict(tau=float(tau), coverage=float(speak.mean()),
                         mood_acc=float((mp[speak].argmax(1) == my[speak]).mean())))
    return rows


def pick_tau(rows_val: list[dict], target: float) -> float:
    ok = [r for r in rows_val if r["acc"] >= target]
    return min(ok, key=lambda r: r["escalated"])["tau"] if ok else 1.0


def at(rows: list[dict], tau: float) -> dict:
    return next(r for r in rows if r["tau"] == tau)


def main() -> None:
    models = json.loads((ARTIFACTS / "models.json").read_text())
    x_val, y_val = load_split("val")
    x_test, y_test = load_split("test")
    out: dict = dict(models=models, accuracy={})

    # 1. Accuracy of every model (mean/std over seeds for the CNNs).
    for arch in ("student", "student_v2", "teacher"):
        per_seed = []
        for s in SEEDS:
            d = np.load(ARTIFACTS / f"cnn_{arch}_s{s}_logits.npz")
            per_seed.append(scores(softmax(d["test"]), d["test_y"]))
        out["accuracy"][arch] = {k: dict(mean=float(np.mean([r[k] for r in per_seed])),
                                         std=float(np.std([r[k] for r in per_seed])))
                                 for k in per_seed[0]}
    # Every exported on-glasses CNN (FP32 and INT8), named by its ONNX file.
    students = {}
    for path in sorted(DEPLOY.glob("student*.onnx")):
        students[path.stem] = {s: onnx_probs(path, cnn_input(x, 64)) for s, x in (("val", x_val), ("test", x_test))}
        out["accuracy"][path.stem] = dict(val_acc=scores(students[path.stem]["val"], y_val)["acc"],
                                          **scores(students[path.stem]["test"], y_test))
    # Deployed on the glasses: the best validation accuracy among INT8 models
    # (FP32 rows stay in the tables as the reference cost of not quantising).
    int8 = [n for n in students if n.endswith("_int8")]
    out["deployed_student"] = max(int8, key=lambda n: out["accuracy"][n]["val_acc"])
    t_seed = models["teacher"]["seed"]
    td = np.load(ARTIFACTS / f"cnn_teacher_s{t_seed}_logits.npz")
    teacher = {"val": softmax(td["val"]), "test": softmax(td["test"])}
    out["accuracy"]["teacher_deployed"] = scores(teacher["test"], y_test)
    bd = np.load(ARTIFACTS / "blend_probs.npz")
    blend = {s: bd[s] for s in ("val", "test")}
    bfound = {s: bd[f"{s}_found"] for s in ("val", "test")}
    f = bfound["test"]
    out["accuracy"]["blend_covered"] = scores(blend["test"][f], y_test[f])
    out["accuracy"]["blend_coverage"] = float(f.mean())
    # Effective accuracy counts every image without a detected face as wrong.
    eff = out["accuracy"]["blend_covered"]
    out["accuracy"]["blend_effective"] = {k: eff[k] * float(f.mean()) for k in ("acc", "mood_acc")}

    # 2. Cascades: local model -> teacher on low confidence.
    ones = {s: np.ones(len(y), bool) for s, y in (("val", y_val), ("test", y_test))}
    target = out["accuracy"]["teacher_deployed"]["acc"]
    teacher_val_acc = scores(teacher["val"], y_val)["acc"]
    out["cascade"] = {}
    candidates = [(n, p, ones) for n, p in students.items()] + [("blend", blend, bfound)]
    for name, local, valid in candidates:
        rows_val = cascade(local["val"], valid["val"], teacher["val"], y_val)
        rows_test = cascade(local["test"], valid["test"], teacher["test"], y_test)
        tau = pick_tau(rows_val, teacher_val_acc - TOLERANCE)
        out["cascade"][name] = dict(tau_star=tau, val=rows_val, test=rows_test, at_tau_star=at(rows_test, tau))
        print(f"cascade {name}: tau*={tau} (val), test {at(rows_test, tau)}", flush=True)
        out["cascade"][name]["selective_test"] = selective(local["test"], valid["test"], y_test)
    out["cascade"]["teacher_test_acc"] = target

    # Surprise is grouped with positive; report the alternative grouping too.
    alt = np.array([0, 0, 0, 2, 0, 1, 1])
    dep = students[out["deployed_student"]]["test"]
    alt_pred = np.array([np.bincount(alt, weights=p, minlength=3).argmax() for p in dep])
    out["mood_surprise_as_neutral"] = dict(model=out["deployed_student"],
                                           mood_acc=float((alt_pred == alt[y_test]).mean()))

    # 3. Crop compression: teacher accuracy vs JPEG quality of the escalated crop.
    sess = ort.InferenceSession(str(DEPLOY / "teacher_fp32.onnx"), providers=["CPUExecutionProvider"])
    out["jpeg"] = []
    for q in (10, 30, 50, 70, 90, None):
        row: dict = dict(quality=q if q is not None else "raw")
        for split, x, y in (("val", x_val, y_val), ("test", x_test, y_test)):
            if q is None:
                xs, nbytes = x, np.full(len(x), 48 * 48)
            else:
                enc = [cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1] for img in x]
                xs = np.stack([cv2.imdecode(e, cv2.IMREAD_GRAYSCALE) for e in enc])
                nbytes = np.array([len(e) for e in enc])
            inp = cnn_input(xs, 112)
            logits = np.concatenate([
                (sess.run(None, {"x": inp[i:i + 256]})[0] + sess.run(None, {"x": inp[i:i + 256, ..., ::-1].copy()})[0]) / 2
                for i in range(0, len(inp), 256)])
            row[f"{split}_acc"] = float((logits.argmax(1) == y).mean())
            row[f"{split}_mean_bytes"] = float(nbytes.mean())
        out["jpeg"].append(row)
        print("jpeg", row, flush=True)

    (ARTIFACTS / "analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["accuracy"], indent=1))


if __name__ == "__main__":
    main()
