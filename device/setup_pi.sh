#!/usr/bin/env bash
# One-time setup on the Pi Zero 2 W (64-bit Raspberry Pi OS Lite).
# Run from the project directory on the Pi:  bash device/setup_pi.sh
set -euo pipefail
[ "$(uname -m)" = "aarch64" ] || { echo "needs 64-bit Raspberry Pi OS (uname -m = aarch64)"; exit 1; }
sudo apt-get update
# picamera2 from apt (it is built against the system libcamera); libGL for the
# contrib OpenCV wheel; libEGL and libGLES for MediaPipe.
sudo apt-get install -y --no-install-recommends python3-picamera2 python3-venv python3-pip libgl1 libegl1 libgles2 libportaudio2
# 512 MB RAM: a swap file keeps pip and MediaPipe from running out of memory.
# A plain file, because Trixie replaced dphys-swapfile with rpi-swap (zram,
# which is itself RAM). It lasts until reboot; run this script again after one.
SWAP=/var/glasses.swap
if ! swapon --show=NAME --noheadings | grep -qx "$SWAP"; then
  sudo fallocate -l 1G "$SWAP"
  sudo chmod 600 "$SWAP"
  sudo mkswap "$SWAP" >/dev/null
  sudo swapon "$SWAP"
fi
# /tmp is in RAM on Trixie; unpack the wheels on the card instead.
export TMPDIR="$PWD/.pip-tmp"
mkdir -p "$TMPDIR"
trap 'rm -rf -- "$TMPDIR"' EXIT
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --no-cache-dir --upgrade pip
.venv/bin/pip install --no-cache-dir -r device/requirements-pi.txt
.venv/bin/python -c "import cv2, mediapipe, onnxruntime, sklearn, picamera2; print('ok', cv2.__version__, mediapipe.__version__, onnxruntime.__version__)"
