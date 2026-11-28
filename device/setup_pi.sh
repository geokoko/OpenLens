#!/usr/bin/env bash
# One-time setup on the Pi Zero 2 W (64-bit Raspberry Pi OS Lite).
# Run from the project directory on the Pi:  bash device/setup_pi.sh
set -euo pipefail
[ "$(uname -m)" = "aarch64" ] || { echo "needs 64-bit Raspberry Pi OS (uname -m = aarch64)"; exit 1; }
sudo apt-get update
# picamera2 from apt (it is built against the system libcamera); libGL for the
# contrib OpenCV wheel that MediaPipe depends on.
sudo apt-get install -y --no-install-recommends python3-picamera2 python3-venv python3-pip libgl1 libportaudio2
# 512 MB RAM: a swap file keeps pip and MediaPipe from running out of memory.
if [ "$(swapon --show=SIZE --noheadings --bytes | awk '{s+=$1} END {print s+0}')" -lt 1000000000 ]; then
  sudo dphys-swapfile swapoff || true
  sudo sed -i 's/^CONF_SWAPSIZE=.*/CONF_SWAPSIZE=1024/' /etc/dphys-swapfile
  sudo dphys-swapfile setup && sudo dphys-swapfile swapon
fi
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r device/requirements-pi.txt
.venv/bin/python -c "import cv2, mediapipe, onnxruntime, sklearn, picamera2; print('ok', cv2.__version__, mediapipe.__version__, onnxruntime.__version__)"
