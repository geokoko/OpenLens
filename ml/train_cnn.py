"""Train the pixel CNNs on FER2013.

  student:    MobileNetV3-Small, 64x64 grey input, runs on the glasses.
  student_v2: MobileNetV2, 64x64 grey input, INT8-friendly alternative.
  teacher: ResNet-18, 112x112 grey input, runs on the companion/server.

Augmentation runs on the GPU per batch. Model selection uses the validation
split (FER2013 PublicTest); the test split (PrivateTest) is only evaluated
with the selected weights. Outputs in artifacts/:
  cnn_<arch>_s<seed>.pt          state dict of the best epoch
  cnn_<arch>_s<seed>_logits.npz  val/test logits and labels
  cnn_<arch>_s<seed>.json        per-epoch history and final metrics
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from ml.data import ARTIFACTS, CLASSES, load_split

@dataclass(frozen=True)
class ArchConfig:
    input: int
    lr: float
    epochs: int


ARCHS = {
    "student": ArchConfig(input=64, lr=2e-3, epochs=60),
    # ReLU6, no squeeze-excitation: quantises to INT8 with little loss.
    "student_v2": ArchConfig(input=64, lr=2e-3, epochs=60),
    "teacher": ArchConfig(input=112, lr=1e-3, epochs=40),
}


def grey_first_conv(conv: nn.Conv2d) -> nn.Conv2d:
    """Fold an RGB conv into a 1-channel conv (equivalent to repeating grey 3x)."""
    new = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    conv.dilation, conv.groups, conv.bias is not None)
    with torch.no_grad():
        new.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def build(arch: str, num_classes: int = len(CLASSES)) -> nn.Module:
    if arch == "student":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        m.features[0][0] = grey_first_conv(m.features[0][0])
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif arch == "student_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        m.features[0][0] = grey_first_conv(m.features[0][0])
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "teacher":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.conv1 = grey_first_conv(m.conv1)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(arch)
    return m


# Grey normalisation equivalent to the ImageNet mean/std averaged over RGB.
MEAN, STD = 0.449, 0.226


def to_input(x_u8: torch.Tensor, size: int) -> torch.Tensor:
    """uint8 [B,48,48] -> normalised float [B,1,size,size] (no augmentation)."""
    x = x_u8.float().div_(255).unsqueeze(1)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return (x - MEAN) / STD


def augment(x_u8: torch.Tensor, size: int, gen: torch.Generator) -> torch.Tensor:
    """Random affine (scale/rotate/shift/flip), photometric jitter and erasing, on GPU."""
    b, dev = x_u8.shape[0], x_u8.device
    x = x_u8.float().div_(255).unsqueeze(1)

    def u(lo, hi):
        return torch.empty(b, device=dev).uniform_(lo, hi, generator=gen)

    angle = u(-15, 15) * math.pi / 180
    scale = u(0.85, 1.15)
    flip = torch.where(torch.rand(b, device=dev, generator=gen) < 0.5, -1.0, 1.0)
    tx, ty = u(-0.1, 0.1), u(-0.1, 0.1)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([
        torch.stack([cos * flip, -sin, tx], 1),
        torch.stack([sin * flip, cos, ty], 1),
    ], 1)
    grid = F.affine_grid(theta, (b, 1, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    brightness = u(-0.2, 0.2).view(b, 1, 1, 1)
    contrast = u(0.7, 1.3).view(b, 1, 1, 1)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean + brightness).clamp_(0, 1)

    # Random erasing of one rectangle in half of the images.
    erase = torch.rand(b, device=dev, generator=gen) < 0.5
    h = (u(0.1, 0.4) * size).long()
    w = (u(0.1, 0.4) * size).long()
    y0 = (u(0, 1) * (size - h)).long()
    x0 = (u(0, 1) * (size - w)).long()
    ar = torch.arange(size, device=dev)
    rows = (ar.view(1, -1) >= y0.view(-1, 1)) & (ar.view(1, -1) < (y0 + h).view(-1, 1))
    cols = (ar.view(1, -1) >= x0.view(-1, 1)) & (ar.view(1, -1) < (x0 + w).view(-1, 1))
    mask = (rows.unsqueeze(2) & cols.unsqueeze(1) & erase.view(-1, 1, 1)).unsqueeze(1)
    x = torch.where(mask, torch.rand_like(x), x)
    return (x - MEAN) / STD


@torch.no_grad()
def predict(model: nn.Module, x_u8: torch.Tensor, size: int, tta: bool, bs: int = 512) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(x_u8), bs):
        x = to_input(x_u8[i:i + bs], size)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).float()
            if tta:
                logits = (logits + model(torch.flip(x, dims=[3])).float()) / 2
        out.append(logits)
    return torch.cat(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=ARCHS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    cfg = ARCHS[args.arch]
    epochs = args.epochs or cfg.epochs
    size = cfg.input
    tta = args.arch == "teacher"  # the server can afford a flipped second pass

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    xs, ys = {}, {}
    for split in ("train", "val", "test"):
        x, y = load_split(split)
        xs[split] = torch.from_numpy(x).to(dev)
        ys[split] = torch.from_numpy(y).to(dev)

    model = build(args.arch).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.05)
    steps_per_epoch = math.ceil(len(xs["train"]) / args.batch)
    total = epochs * steps_per_epoch
    warmup = 2 * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    name = f"cnn_{args.arch}_s{args.seed}"
    ARTIFACTS.mkdir(exist_ok=True)
    best_acc, history = -1.0, []
    for epoch in range(epochs):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(len(xs["train"]), device=dev, generator=gen)
        loss_sum = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            x = augment(xs["train"][idx], size, gen).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(x).float(), ys["train"][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
        val_acc = (predict(model, xs["val"], size, tta).argmax(1) == ys["val"]).float().mean().item()
        history.append(dict(epoch=epoch + 1, loss=loss_sum / len(perm), val_acc=val_acc,
                            seconds=time.perf_counter() - t0))
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), ARTIFACTS / f"{name}.pt")
        print(f"{name} epoch {epoch + 1}/{epochs} loss {history[-1]['loss']:.4f} "
              f"val {val_acc:.4f} best {best_acc:.4f} ({history[-1]['seconds']:.1f}s)", flush=True)

    model.load_state_dict(torch.load(ARTIFACTS / f"{name}.pt", map_location=dev))
    val_logits = predict(model, xs["val"], size, tta).cpu().numpy()
    test_logits = predict(model, xs["test"], size, tta).cpu().numpy()
    np.savez_compressed(ARTIFACTS / f"{name}_logits.npz", val=val_logits, test=test_logits,
                        val_y=ys["val"].cpu().numpy(), test_y=ys["test"].cpu().numpy())
    test_acc = float((test_logits.argmax(1) == ys["test"].cpu().numpy()).mean())
    summary = dict(arch=args.arch, seed=args.seed, input=size, tta=tta, epochs=epochs,
                   best_val_acc=best_acc, test_acc=test_acc, history=history)
    (ARTIFACTS / f"{name}.json").write_text(json.dumps(summary, indent=1))
    print(f"{name}: best val {best_acc:.4f}, test {test_acc:.4f}")


if __name__ == "__main__":
    main()
