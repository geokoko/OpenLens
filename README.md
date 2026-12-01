# OpenLens

Private AI glasses. The glasses are a low-power sensor and cue device; the
wearer's phone is meant to be a private hub running open-weights models, with
no audio or video sent to external services. There is no phone app yet: the
assistant was tested on a desktop CPU with networking switched off.

The first application is assistive: the glasses tell their wearer, through a
short sound or vibration, what the face in front of them is doing (smiling,
frowning, surprised; positive, neutral or negative mood; approaching, facing
them, nodding or shaking their head), for people who have difficulty
perceiving facial cues in conversation (low vision, autism, face blindness,
some neurological conditions). A local assistant, run on the desktop for now,
captions speech, translates and suggests replies using the glasses' cues; it
can also describe an image (sending one from the glasses is not implemented).

The engineering question is **where the computation should run**. The
glasses are a Raspberry Pi Zero 2 W with a Pi Camera Module; the companion is
the wearer's phone (a desktop computer in the experiments). Five partitions are
implemented; four are measured on the Pi (MediaPipe's package needs AES
instructions the Pi Zero 2 W lacks). The proposed design is a cascade:

- **SCAN / ENGAGED state machine**: a tiny YuNet face detector runs once per
  second on a 160x120 image until someone is close enough to talk to; then
  detection and classification run at 4 Hz.
- **INT8 MobileNetV2 on the glasses** classifies the 48x48 face crop.
- **Confidence-gated escalation**: only uncertain faces (about 9%) are sent,
  as a ~1.2 KB greyscale JPEG crop, to a ResNet-18 on the companion; the
  reply is two bytes. Camera frames never leave the glasses.
- **Silence when unsure**: a cue is given only when the smoothed mood changes
  and the device is confident.
- **Head cues without another model** (`device/cues.py`): the detector's five face points
  also give *approaching / moving away*, *facing you / turned away*, *nod* and
  *shake*. Most gesture cues need a 640x480 detector input, which is too slow
  for this board (459 ms on one core), so gesture cues are not reliable yet.

Results on FER2013 (PrivateTest): companion ResNet-18 71.8%, INT8
MobileNetV2 on the glasses 69.3%, cascade 70.5% with 9% of faces escalated.
On nine real video clips the cascade escalates more: 20% of faces
(0.5% to 39% per clip). See `paper/` for the HiPEAC Student Challenge 2027 report.

## Layout

| Path | Contents |
|---|---|
| `ml/` | Workstation: dataset loading, training, INT8 export, analysis, energy model, figures, paper numbers |
| `device/` | Glasses runtime (`glasses.py`), per-stage benchmark (`bench.py`), wire protocol, Pi setup |
| `server/companion.py` | Companion server: answers frames, crops or blendshapes; keeps the glasses' cue events |
| `assistant/` | Phone-side assistant: Whisper captions, llama.cpp-served Gemma 3 (suggestions, translation, scene), benchmark, live demo |
| `assets/` | YuNet face detector (OpenCV Zoo) and MediaPipe Face Landmarker models |
| `hardware/` | OpenSCAD concept model of the glasses (`openlens.scad`) and its renders; not a manufacturable design |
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

Video clips stand in for the camera. They are Wikitongues clips from Wikimedia
Commons (CC BY / CC BY-SA; titles, licences and credits are in
`ml/fetch_clips.py`) and are not committed. They have no gesture labels, so
`ml.eval_rates` measures agreement with a full-rate reference, not accuracy:

```sh
.venv/bin/python -m ml.fetch_clips      # downloads slowly, SHA-1 checked; run again later if rate limited
.venv/bin/python -m ml.eval_rates       # head cues kept at lower detector rates and sizes
# cascade escalation on clips (companion running): repeat per clip, 55 s each
.venv/bin/python -m device.glasses --mode cascade --tau 0.42 --source datasets/clips/video/<id>.avi \
  --companion 127.0.0.1:7000 --seconds 55 --out artifacts/clip_runs/<id>.json
```

To measure head-cue accuracy, record prompted webcam sessions (the prompt
times are the labels; recordings stay in `datasets/gestures/`, not committed).
The paper scores one session with the default thresholds, tuning nothing:

```sh
.venv/bin/python -m tests.test_cues                         # synthetic checks of the cue logic
.venv/bin/python -m ml.record_gestures --session near1      # ~4 min, follow the prompts
.venv/bin/python -m ml.validate_cues                        # default thresholds, no tuning (the paper's figures)
.venv/bin/python -m ml.eval_cues                            # leave-one-session-out, per rate and input size
```

Expression accuracy on video uses two sets of acted speech clips, neither
committed: RAVDESS (Livingstone and Russo, 2018; CC BY-NC-SA 4.0, research use
only; 24 actors) and CREMA-D (Cao et al., 2014; Open Database License; 91
actors). The paper's video test set is RAVDESS actors 01 to 04, run on the Pi:

```sh
.venv/bin/python -m ml.fetch_ravdess 1-4                        # MD5 checked, about 560 MB per actor
.venv/bin/python -m ml.eval_video prepare ravdess 01 02 03 04   # 4 Hz, 640x480 frames and their labels
.venv/bin/python -m ml.eval_video glasses ravdess 01 02 03 04   # on the Pi: copy datasets/ravdess/actor*.avi, actor*.json and meta.json there first
.venv/bin/python -m ml.eval_video score                         # larger model and cascade on the same crops
```

A model trained on photographs alone does poorly there. `ml.train_video`
fine-tunes it on the video frames of other actors (the splits are in its
docstring; a set that is not trained on is a cross-dataset test).
`ml.export_video` writes the video-trained models to `artifacts/deploy_video/`
under the same file names as the photograph ones, and `ml.analyze_video`
repeats the paper's comparison of the four ways to divide the work on video,
for both sets of models:

```sh
.venv/bin/python -m ml.fetch_ravdess 5-24
.venv/bin/python -m ml.fetch_cremad 1001-1091:5                 # every fifth actor, SHA-256 checked
.venv/bin/python -m ml.eval_video prepare cremad 1001 1006 ...  # then `glasses cremad ...`, as above
for a in student_v2 teacher; do for s in 0 1 2; do
  .venv/bin/python -m ml.train_video --arch $a --video ravdess cremad --seed $s; done; done
.venv/bin/python -m ml.train_video --summary                    # mean and range over seeds
.venv/bin/python -m ml.export_video --video ravdess cremad      # artifacts/deploy_video/
.venv/bin/python -m ml.analyze_video                            # glasses, cascade, every crop, every frame
# the same two-minute runs as the paper's, with the video-trained models:
.venv/bin/python -m server.companion --deploy artifacts/deploy_video
.venv/bin/python -m device.glasses --mode cascade --tau 0.42 --cnn-model artifacts/deploy_video/student_v2_int8.onnx ...
```

Larger face crops and more actors (the paper's models take FER2013's 48x48):

```sh
.venv/bin/python -m ml.fetch_cremad 1001-1091                    # all 91 actors
.venv/bin/python -m ml.eval_video crops ravdess 01 02 ... --size 96   # the same faces at 96 pixels; also for cremad
.venv/bin/python -m ml.train_video --video ravdess cremad --crop 96 --input 96 --more --seed 0
.venv/bin/python -m ml.export_video --video ravdess cremad --crop 96 --inputs 96 112 --more   # artifacts/deploy_video_c96_more/
# on the Pi: the three stages that change with the crop size, for ml.analyze_video's power figures
.venv/bin/python -m device.bench_crop --image clips/marta_frame.png --crop 96 --input 96 \
  --model artifacts/deploy_video_c96_more/student_v2_int8.onnx --out bench_pi_c96.json
.venv/bin/python -m device.glasses --mode cnn --crop 96 --cnn-input 96 --cnn-model artifacts/deploy_video_c96_more/student_v2_int8.onnx ...
.venv/bin/python -m server.companion --deploy artifacts/deploy_video_c96_more --crop 96
```

A model trained on RAVDESS inherits its non-commercial licence.

Every choice (seed, INT8 recipe, tree count, cascade threshold) is made on
the validation split (PublicTest); the test split (PrivateTest) is only
reported.

## On the Pi Zero 2 W

64-bit Raspberry Pi OS Lite (Trixie), same WiFi as the companion. Without a
camera, copy a converted clip and one of its frames to the Pi; use
`--image <frame>` for the benchmark and `--source <clip>.avi` for the runs.

```sh
# from the workstation
rsync -a --exclude datasets --exclude .venv --exclude artifacts/models --exclude 'artifacts/cnn_*' --exclude 'artifacts/blendshapes_*' \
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

Modes: `stream` (baseline), `crop`, `cnn`, `blend`, `cascade`. With
`--companion`, every mode also forwards its cues (a few bytes each) as
context for the phone-side assistant. Then, on the
workstation, with `bench_pi.json` copied to `artifacts/` and the runs to `artifacts/pi_runs/`:

```sh
.venv/bin/python -m ml.energy artifacts/pi_runs/*.json   # power, battery life, ±50% sensitivity
.venv/bin/python -m ml.paper_numbers        # paper/numbers.tex
cd paper && latexmk -pdf main.tex
```

## Phone-side assistant

Runs on the companion with open weights and no network. Models (downloaded
once with `python -m assistant.fetch_models`, kept in `artifacts/models/`; the
four large files are checked against their published SHA-256, Whisper's three
small config and vocabulary files have none to check against): Whisper-small (CTranslate2
INT8) and Gemma 3 1B / 4B (GGUF, Q4_K_M, from `ggml-org`), served by
llama.cpp v1.0.0 built CPU-only (`LLAMA_CPP_BIN` points at its `build/bin`;
configure with `-DLLAMA_USE_PREBUILT_UI=OFF` so the build downloads nothing).

```sh
# latency and memory per task on 4 CPU threads, with networking switched off
unshare -rn sh -c 'ip link set lo up && .venv/bin/python -m assistant.bench --image frame.jpg'

# live demo: companion + captions from the microphone; Enter = reply suggestions, t = translate
.venv/bin/python -m assistant.live --port 7000
.venv/bin/python -m device.glasses --mode cascade --tau 0.42 --companion <host>:7000
```

The full loop on a recorded conversation (the clip's video is the glasses'
camera, its sound track the phone's microphone), followed by the
unprompted-help test on the same transcript:

```sh
ffmpeg -i datasets/clips/source/gereon/source.webm -vn -ac 1 -ar 16000 -c:a pcm_s16le datasets/clips/audio/gereon.wav
.venv/bin/python -m assistant.loop --wav datasets/clips/audio/gereon.wav --host <this-host> --port 7000
# when it prints "ready", on the glasses (or the same machine):
.venv/bin/python -m device.glasses --mode cascade --tau 0.42 --source clips/gereon.avi --companion <host>:7000 --seconds 145 --out runs/loop_glasses.json
```

Copy the glasses' run to `artifacts/loop_glasses.json`; `ml.paper_numbers` reads it with `artifacts/loop.json`.

## Licence

GPL-3.0 (see `LICENSE`). The two model files in `assets/` keep their own licences (see `assets/README.md`).
