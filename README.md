# Seeing a Smile at the Edge

Assistive smart glasses that tell their wearer, through a short sound or
vibration, what the face in front of them is doing: smiling, frowning,
surprised, and whether the overall mood is positive, neutral or negative.
Built for people who have difficulty perceiving facial cues in conversation
(low vision, autism, face blindness, some neurological conditions).

The engineering question is **where the computation should run**. The
glasses are a Raspberry Pi Zero 2 W with a Pi Camera Module; the companion is
the wearer's phone (a laptop in the experiments). Five partitions are
implemented and measured, and the proposed design is a cascade:

- **SCAN / ENGAGED state machine**: a tiny YuNet face detector runs once per
  second on a 160x120 image until someone is close enough to talk to; then
  detection and classification run at 4 Hz.
- **INT8 MobileNetV2 on the glasses** classifies the 48x48 face crop.
- **Confidence-gated escalation**: only uncertain faces (about 9%) are sent,
  as a ~1.2 KB greyscale JPEG crop, to a ResNet-18 on the companion; the
  reply is two bytes. Camera frames never leave the glasses.
- **Silence when unsure**: a cue is given only when the smoothed mood changes
  and the device is confident.
- **Head cues for free** (`device/cues.py`): the detector's five face points
  also give *approaching / moving away*, *facing you / turned away*, *nod* and
  *shake*. Nods are faster than the 4 Hz expression loop, so the detector can
  run faster than the classifier (`--pose-rate`).

Results on FER2013 (PrivateTest): companion ResNet-18 71.8%, INT8
MobileNetV2 on the glasses 69.3%, cascade 70.5% with 9% of faces escalated.
See `paper/` for the HiPEAC Student Challenge 2027 report.

## Layout

| Path | Contents |
|---|---|
| `ml/` | Workstation: dataset loading, training, INT8 export, analysis, energy model, figures, paper numbers |
| `device/` | Glasses runtime (`glasses.py`), per-stage benchmark (`bench.py`), wire protocol, Pi setup |
| `server/companion.py` | Companion server: answers frames, crops or blendshapes |
| `assets/` | YuNet face detector (OpenCV Zoo) and MediaPipe Face Landmarker models |
| `paper/` | IEEE-style report (`main.tex`); `numbers.tex` is generated |
| `datasets/FER2013/` | FER2013 as PNG folders (not committed; see its README) |
| `artifacts/` | Trained models, analysis and figures (generated, not committed) |

## Workstation pipeline

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python -m ml.prepare_fer2013               # FER2013 -> datasets/FER2013 (hash-checked)
.venv/bin/python -m ml.extract_blendshapes            # MediaPipe features for every image
for s in 0 1 2; do
  for a in student student_v2 teacher; do .venv/bin/python -m ml.train_cnn --arch $a --seed $s; done
done
.venv/bin/python -m ml.train_blend                    # boosted trees on blendshapes
.venv/bin/python -m ml.export                         # ONNX + INT8 recipes -> artifacts/deploy/
.venv/bin/python -m ml.analyze                        # accuracy, cascade, silence, JPEG sweeps
.venv/bin/python -m ml.figures
```

Head cues are evaluated on prompted webcam sessions (the prompt times are the
labels; recordings stay in `datasets/gestures/`, which is not committed):

```sh
.venv/bin/python -m tests.test_cues                         # synthetic checks of the cue logic
.venv/bin/python -m ml.record_gestures --session near1      # ~4 min, follow the prompts
.venv/bin/python -m ml.eval_cues                            # leave-one-session-out, per rate and input size
```

Every choice (seed, INT8 recipe, tree count, cascade threshold) is made on
the validation split (PublicTest); the test split (PrivateTest) is only
reported.

## On the Pi Zero 2 W

64-bit Raspberry Pi OS Lite, camera connected, same WiFi as the companion.

```sh
# from the workstation
rsync -a --exclude datasets --exclude .venv --exclude 'artifacts/cnn_*' --exclude 'artifacts/blendshapes_*' \
  ./ pi@glasses.local:glasses/
# on the Pi
cd glasses && bash device/setup_pi.sh
.venv/bin/python -m device.bench --out bench_pi.json            # per-stage timings and sizes
```

Full runs, with the companion started on the workstation
(`.venv/bin/python -m server.companion --port 7000`):

```sh
.venv/bin/python -m device.glasses --mode cascade --companion <workstation-ip>:7000 --seconds 120 --out runs/cascade.json
```

Modes: `stream` (baseline), `crop`, `cnn`, `blend`, `cascade`. Then, on the
workstation, with `bench_pi.json` copied to `artifacts/`:

```sh
.venv/bin/python -m ml.energy runs/*.json   # power, battery life, ±50% sensitivity
.venv/bin/python -m ml.paper_numbers        # paper/numbers.tex
cd paper && latexmk -pdf main.tex
```
