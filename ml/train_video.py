"""Fine-tune a FER2013 model on labelled video and test it on unseen actors.

FER2013 teaches posed photographs; RAVDESS and CREMA-D add faces that are
speaking. The video crops are the glasses' own (detector and face_crop, from
`ml.eval_video glasses`), at both face sizes. Actors are split, never frames:

            train                validation        test (used for no choice)
  ravdess   05-20                21-24             01-04
  cremad    1001-1056 (step 5)   1061 1066 1071    1076 1081 1086 1091

`--video` chooses which sets are trained on. A set that is not trained on is a
cross-dataset test: other people, another room and camera. Each run starts
from that seed's FER2013 weights and trains on FER2013's training split plus
the chosen video frames. The epoch kept is the one with the best mean of
FER2013 validation accuracy and the per-frame validation accuracy of the
video sets trained on. Outputs in artifacts/:

  video_<arch>_<sets>_s<seed>.pt     selected weights
  video_<arch>_<sets>_s<seed>.json   history, and test results before and after

`--crop 96` trains on the 96x96 face crops (`ml.eval_video crops`) instead of
FER2013's 48x48, with the photographs enlarged to match, and `--input` sets the
size the network sees; such runs carry a suffix like _c96i96 in their names.
`--more` adds the other 72 CREMA-D actors to its training set (suffix _more);
validation and test actors stay the same.

  python -m ml.train_video --video ravdess cremad --seed 0
  python -m ml.train_video --summary     # every finished run, mean and range over seeds -> artifacts/video_training.json
"""

from __future__ import annotations

import argparse
import json
import math
import time

import cv2
import numpy as np
import torch
import torch.nn as nn

from ml.data import ARTIFACTS, load_split
from ml.eval_video import CONDITIONS, TEST, load_frames, metrics
from ml.train_cnn import ARCHS, augment, build, predict

SPLITS = {
    "ravdess": dict(train=[f"{i:02d}" for i in range(5, 21)], val=["21", "22", "23", "24"], test=list(TEST)),
    "cremad": dict(train=[str(i) for i in range(1001, 1057, 5)], val=["1061", "1066", "1071"],
                   test=["1076", "1081", "1086", "1091"]),
}


# Training actors beyond the table above, used with --more: every CREMA-D actor in no other split.
MORE = {"cremad": [str(i) for i in range(1001, 1092) if str(i) not in sum(SPLITS["cremad"].values(), [])]}


def variant_of(arch: str, crop: int, size: int, more: bool) -> str:
    """Suffix that tells a run's files from the default run's."""
    return ("" if (crop, size) == (48, ARCHS[arch].input) else f"_c{crop}i{size}") + ("_more" if more else "")


def video_set(dataset: str, crop: int = 48, more: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Crops and labels of every training frame with a face, both sizes; calm counts as neutral."""
    d = load_frames(SPLITS[dataset]["train"] + (MORE.get(dataset, []) if more else []), dataset, crop=crop)
    xs = [d["crops"][d["found"][:, c], c] for c in range(len(CONDITIONS))]
    ys = [d["y"][d["found"][:, c]] for c in range(len(CONDITIONS))]
    return np.concatenate(xs), np.concatenate(ys)


def summarise(arch: str) -> None:
    """Rows: what was trained on. Columns: FER2013 test and each video test set (per frame, per clip, moods)."""
    runs: dict[str, list[dict]] = {}
    for path in sorted(ARTIFACTS.glob(f"video_{arch}_*_s*.json")):
        r = json.loads(path.read_text())
        if r["arch"] == arch:  # student_v2 files also match the pattern of student
            runs.setdefault("+".join(r["video"]) + r.get("variant", ""), []).append(r)
    if not runs:
        raise SystemExit(f"no finished runs for {arch}")

    def cell(values: list[float]) -> dict:
        return dict(mean=float(np.mean(values)), low=float(min(values)), high=float(max(values)), seeds=len(values))

    def row(results: list[dict]) -> dict:
        out = dict(fer_test=cell([r["fer_test"] for r in results]))
        for s in SPLITS:
            near = [r["test"][s]["near"] for r in results]
            out[s] = dict(frame=cell([n["acc7"] for n in near]), clip=cell([n["acc7_clip"] for n in near]),
                          mood=cell([n["mood"] for n in near]), far=cell([r["test"][s]["far"]["acc7"] for r in results]))
        return out

    first = next(iter(runs.values()))  # the starting weights are the same for every row
    table = {"photographs only": row([r["before"] for r in first])} | {k: row([r["after"] for r in v]) for k, v in runs.items()}
    (ARTIFACTS / "video_training.json").write_text(json.dumps(dict(arch=arch, splits=SPLITS, rows=table), indent=1))

    def show(c: dict) -> str:
        return f"{c['mean']:.1%} ({c['low']:.0%}-{c['high']:.0%})"

    for name, r in table.items():
        line = f"{name:20s} FER2013 {show(r['fer_test'])}"
        for s in SPLITS:
            line += f" | {s}: frame {show(r[s]['frame'])}, clip {show(r[s]['clip'])}, moods {show(r[s]['mood'])}"
        print(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--arch", choices=ARCHS, default="student_v2")
    ap.add_argument("--video", nargs="+", choices=SPLITS, default=["ravdess"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--crop", type=int, default=48, help="side of the face crops trained and tested on")
    ap.add_argument("--input", type=int, help="side of the network's input (default: the architecture's)")
    ap.add_argument("--more", action="store_true", help="also train on the CREMA-D actors in MORE")
    args = ap.parse_args()
    if args.summary:
        return summarise(args.arch)
    sets = sorted(set(args.video))
    size, tta = args.input or ARCHS[args.arch].input, args.arch == "teacher"
    variant = variant_of(args.arch, args.crop, size, args.more)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    fer = {s: load_split(s) for s in ("train", "val", "test")}
    if args.crop != 48:  # photographs enlarged to the crop size, so that one tensor holds both
        fer = {s: (np.stack([cv2.resize(im, (args.crop, args.crop), interpolation=cv2.INTER_CUBIC) for im in x]), y)
               for s, (x, y) in fer.items()}
    video_train = [video_set(s, args.crop, args.more) for s in sets]
    x_train = torch.from_numpy(np.concatenate([fer["train"][0]] + [x for x, _ in video_train])).to(dev)
    y_train = torch.from_numpy(np.concatenate([fer["train"][1]] + [y for _, y in video_train])).to(dev)
    fer_x = {s: torch.from_numpy(fer[s][0]).to(dev) for s in ("val", "test")}
    val = {s: load_frames(SPLITS[s]["val"], s, crop=args.crop) for s in sets}
    test = {s: load_frames(SPLITS[s]["test"], s, crop=args.crop) for s in SPLITS}

    def probs(model: nn.Module, crops: np.ndarray) -> np.ndarray:
        return torch.softmax(predict(model, torch.from_numpy(crops).to(dev), size, tta), 1).cpu().numpy()

    def fer_acc(model: nn.Module, split: str) -> float:
        return float((predict(model, fer_x[split], size, tta).argmax(1).cpu().numpy() == fer[split][1]).mean())

    def video(model: nn.Module, d: dict) -> dict:
        return {name: metrics(probs(model, d["crops"][:, c]), d, d["found"][:, c]) for c, name in enumerate(CONDITIONS)}

    def video_val(model: nn.Module) -> dict:
        return {s: video(model, val[s])["near"]["acc7"] for s in sets}

    def report(model: nn.Module) -> dict:
        return dict(fer_test=fer_acc(model, "test"), fer_val=fer_acc(model, "val"), video_val=video_val(model),
                    test={s: video(model, test[s]) for s in SPLITS})

    model = build(args.arch).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(ARTIFACTS / f"cnn_{args.arch}_s{args.seed}.pt", map_location=dev))
    before = report(model)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = math.ceil(len(x_train) / args.batch)
    total, warmup = args.epochs * steps, steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    name = f"video_{args.arch}_{'+'.join(sets)}{variant}_s{args.seed}"
    best, history = -1.0, []
    print(f"{name}: {len(fer['train'][1])} photographs + {sum(len(y) for _, y in video_train)} video frames; "
          f"before: FER val {before['fer_val']:.4f}, video val {before['video_val']}", flush=True)
    for epoch in range(args.epochs):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(len(x_train), device=dev, generator=gen)
        loss_sum = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            x = augment(x_train[idx], size, gen).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(x).float(), y_train[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
        fv, vv = fer_acc(model, "val"), video_val(model)
        mean = float(np.mean([fv, *vv.values()]))
        history.append(dict(epoch=epoch + 1, loss=loss_sum / len(perm), fer_val=fv, video_val=vv, mean=mean,
                            seconds=time.perf_counter() - t0))
        if mean > best:
            best = mean
            torch.save(model.state_dict(), ARTIFACTS / f"{name}.pt")
        print(f"{name} epoch {epoch + 1}/{args.epochs} loss {history[-1]['loss']:.4f} FER val {fv:.4f} video val "
              f"{ {s: round(v, 4) for s, v in vv.items()} } best mean {best:.4f} ({history[-1]['seconds']:.1f}s)", flush=True)

    model.load_state_dict(torch.load(ARTIFACTS / f"{name}.pt", map_location=dev))
    after = report(model)
    (ARTIFACTS / f"{name}.json").write_text(json.dumps(dict(
        arch=args.arch, seed=args.seed, epochs=args.epochs, lr=args.lr, video=sets, variant=variant, crop=args.crop,
        input=size, splits=SPLITS,
        video_frames=int(sum(len(y) for _, y in video_train)), history=history, before=before, after=after), indent=1))
    for label, r in (("before", before), ("after", after)):
        line = f"{name} {label}: FER2013 test {r['fer_test']:.1%}"
        for s in SPLITS:
            n = r["test"][s]["near"]
            line += (f" | {s} test ({'unseen actors' if s in sets else 'unseen set'}): {n['acc7']:.1%} per frame, "
                     f"{n['acc7_clip']:.1%} per clip, moods {n['mood']:.1%}, at 1 m size {r['test'][s]['far']['acc7']:.1%}")
        print(line, flush=True)


if __name__ == "__main__":
    main()
