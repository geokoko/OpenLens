"""Export the selected models to ONNX, quantise the on-device CNN to INT8,
and record accuracy, size and compute for each deployed model.

Seed selection uses validation accuracy only. Writes artifacts/deploy/*.onnx
and artifacts/models.json.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib

import numpy as np
import onnxruntime as ort
import torch
import onnx
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.flop_counter import FlopCounterMode

from ml.data import ARTIFACTS, load_split
from ml.train_cnn import ARCHS, MEAN, STD, build

DEPLOY = ARTIFACTS / "deploy"
SEEDS = (0, 1, 2)


def best_seed(prefix: str, key: str = "best_val_acc") -> int:
    scores = {s: json.loads((ARTIFACTS / f"{prefix}_s{s}.json").read_text())[key] for s in SEEDS}
    return max(scores, key=lambda s: scores[s])


def macs(model: torch.nn.Module, x: torch.Tensor) -> int:
    with FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() // 2


def cnn_input(images: np.ndarray, size: int) -> np.ndarray:
    """Same preprocessing as ml.train_cnn.to_input, in NumPy (as on the Pi)."""
    x = torch.from_numpy(images).float().div(255).unsqueeze(1)
    x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return ((x - MEAN) / STD).numpy()


class Calib(CalibrationDataReader):
    def __init__(self, x: np.ndarray, name: str):
        self.it = iter({name: x[i:i + 1]} for i in range(len(x)))

    def get_next(self):
        return next(self.it, None)


def onnx_accuracy(path: Path, x: np.ndarray, y: np.ndarray) -> float:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    preds = np.concatenate([sess.run(None, {name: x[i:i + 256]})[0].argmax(1) for i in range(0, len(x), 256)])
    return float((preds == y).mean())


# Post-training INT8 recipes, compared on the validation split. Plain min/max
# calibration collapses MobileNetV3 (hard-swish and squeeze-excitation
# activations have outliers); percentile calibration and keeping the first
# convolution and the classifier in float recover most of the accuracy.
RECIPES = {
    "minmax": dict(calibrate_method=CalibrationMethod.MinMax),
    "entropy": dict(calibrate_method=CalibrationMethod.Entropy),
    "percentile": dict(calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.99}),
    "percentile_conv_keep_ends": dict(calibrate_method=CalibrationMethod.Percentile,
                                      extra_options={"CalibPercentile": 99.99}, op_types_to_quantize=["Conv"],
                                      keep_ends=True),
}


def quantise_int8(fp32: Path, out: Path, calib: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
                  recipes: dict | None = None) -> dict:
    """Try every recipe (all of RECIPES unless given), keep the best on validation at `out`; return all results."""
    recipes = RECIPES if recipes is None else recipes
    pre = out.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    nodes = onnx.load(str(pre)).graph.node
    ends = [next(n.name for n in nodes if n.op_type == "Conv")] + [n.name for n in nodes if n.op_type == "Gemm"]
    results, best = {}, None
    for name, recipe in recipes.items():
        kw = dict(recipe)
        if kw.pop("keep_ends", False):
            kw["nodes_to_exclude"] = ends
        cand = out.with_suffix(f".{name}.onnx")
        quantize_static(str(pre), str(cand), Calib(calib, "x"), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, **kw)
        results[name] = dict(val_acc=onnx_accuracy(cand, x_val, y_val), bytes=cand.stat().st_size)
        print(f"  int8 {name}: val {results[name]['val_acc']:.4f}", flush=True)
        if best is None or results[name]["val_acc"] > results[best]["val_acc"]:
            best = name
    for name in recipes:
        cand = out.with_suffix(f".{name}.onnx")
        if name == best:
            cand.replace(out)
        else:
            cand.unlink()
    pre.unlink()
    return dict(recipes=results, chosen=best)


def export(model: torch.nn.Module, example: torch.Tensor, path: Path) -> None:
    torch.onnx.export(model, (example,), str(path), input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)


def main() -> None:
    DEPLOY.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {}
    x_train, _ = load_split("train")
    x_val, y_val = load_split("val")
    x_test, y_test = load_split("test")

    archs = [a for a in ARCHS if (ARTIFACTS / f"cnn_{a}_s{SEEDS[-1]}.json").exists()]
    for arch in archs:
        seed = best_seed(f"cnn_{arch}")
        size = ARCHS[arch].input
        model = build(arch).eval()
        model.load_state_dict(torch.load(ARTIFACTS / f"cnn_{arch}_s{seed}.pt", map_location="cpu"))
        example = torch.zeros(1, 1, size, size)
        fp32 = DEPLOY / f"{arch}_fp32.onnx"
        export(model, example, fp32)
        entry = dict(seed=seed, input=size, params=sum(p.numel() for p in model.parameters()),
                     macs=macs(model, example), fp32_bytes=fp32.stat().st_size,
                     fp32_val_acc=onnx_accuracy(fp32, cnn_input(x_val, size), y_val),
                     fp32_test_acc=onnx_accuracy(fp32, cnn_input(x_test, size), y_test))
        if arch.startswith("student"):
            rng = np.random.default_rng(0)
            calib = cnn_input(x_train[rng.choice(len(x_train), 500, replace=False)], size)
            int8 = DEPLOY / f"{arch}_int8.onnx"
            entry["int8"] = quantise_int8(fp32, int8, calib, cnn_input(x_val, size), y_val)
            entry.update(int8_bytes=int8.stat().st_size,
                         int8_val_acc=onnx_accuracy(int8, cnn_input(x_val, size), y_val),
                         int8_test_acc=onnx_accuracy(int8, cnn_input(x_test, size), y_test))
        report[arch] = entry
        print(arch, entry, flush=True)

    blend = joblib.load(ARTIFACTS / "blend.joblib")
    shutil.copy(ARTIFACTS / "blend.joblib", DEPLOY / "blend.joblib")
    trees = [t for it in blend._predictors for t in it]
    depths = [int(t.nodes["depth"].max()) for t in trees]
    report["blend"] = dict(trees=len(trees),
                           nodes=int(sum(len(t.nodes) for t in trees)),
                           max_comparisons_per_sample=int(sum(depths)),
                           bytes=(DEPLOY / "blend.joblib").stat().st_size,
                           **json.loads((ARTIFACTS / "blend.json").read_text()))
    print("blend", report["blend"])
    (ARTIFACTS / "models.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
