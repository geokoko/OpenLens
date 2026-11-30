"""Download openly licensed talking-to-camera clips and convert them for replay.

The clips stand in for the camera: people speaking to a camera, published by
Wikitongues on Wikimedia Commons under CC BY or CC BY-SA. Every file is
checked against the SHA-1 that Commons publishes before it is decoded, then
re-encoded as silent 640x480 MJPEG (centre-cropped to 4:3, native frame
rate), so the Pi's replay cost is that of a simple intra-frame codec and not
of VP8/VP9.

  python -m ml.fetch_clips

Output: datasets/clips/source/<id>/ (as downloaded) and
datasets/clips/video/<id>.avi. Neither is committed.
"""

from __future__ import annotations

import hashlib
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ml.data import ROOT

CLIPS_DIR = ROOT / "datasets" / "clips"
BASE = "https://commons.wikimedia.org/wiki/Special:FilePath/"
AGENT = {"User-Agent": "fetch-clips/1.0"}
PAUSE_S = 20  # between downloads; Commons answers 429 to back-to-back requests
CLIPS = {  # id: (Commons file name, SHA-1, licence, author as credited on Commons)
    "gereon": ("WIKITONGUES- Gereon speaking English.webm",
        "aeee5e3274433556a42d0cdb811bd3e74b0aeb12", "CC BY-SA 4.0", "Bogreudell"),
    "ioanna": ("WIKITONGUES- Ioanna speaking Greek.webm",
        "bdc886ee82a67e2374d01261356fefafa31eb096", "CC BY 3.0", "Wikitongues"),
    "jamal": ("WIKITONGUES- Jamal speaking Uzbek.webm",
        "ec062049b82fe515348a3b27151590820e2dd59d", "CC BY-SA 4.0", "Wikitongues, Teddy Nee"),
    "james": ("WIKITONGUES- James speaking Filipino, English, and Spanish.webm",
        "e7588b002dcd2d63be423a20f670dba6ee4ff06b", "CC BY-SA 4.0", "Wikitongues, James Habitan"),
    "john": ("WIKITONGUES- John speaking English, Spanish, and Greek.webm",
        "dcf48e560ab87f9c99fddb9eb9623ccaf859976d", "CC BY-SA 4.0", "Wikitongues, John Kazaklis"),
    "kavyanjali": ("WIKITONGUES Kavyanjali speaking Hindi.ogg",
        "6fae3e20bb669945c0b372755cc06df2763e9956", "CC BY-SA 4.0", "Wikitongues"),
    "kostas": ("WIKITONGUES- Kostas speaking Greek.webm",
        "f9adc05b07a1c8fd9fcd065ad2def122c543c32f", "CC BY 3.0", "Wikitongues"),
    "marta": ("WIKITONGUES- Marta speaking Polish.webm",
        "d34858370c1ae0774c188bebced1152e02161155", "CC BY-SA 4.0", "Wikitongues, Marta Sawicka"),
    "mirela": ("WIKITONGUES- Mirela speaking Bosnian.webm",
        "9f6cd79b653f2179941bfd2e436df1e29752f4ac", "CC BY 3.0", "Wikitongues"),
    "niluh": ("WIKITONGUES - Ni Luh speaking Balinese.webm",
        "77659fba869b0b86ea2c9707cfac4d6f2a13e445", "CC BY-SA 4.0", "Wikitongues, Kunto Nurcahyoko"),
}


def download(req: urllib.request.Request) -> bytes:
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch(clip: str) -> Path:
    name, sha1, _, _ = CLIPS[clip]
    path = CLIPS_DIR / "source" / clip / f"source{Path(name).suffix}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(BASE + urllib.parse.quote(name.replace(" ", "_")), headers=AGENT)
        try:
            data = download(req)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            wait = e.headers.get("Retry-After", "")
            wait_s = int(wait) if wait.isdigit() else 60
            if wait_s > 300:
                raise
            print(f"{clip}: rate limited, waiting {wait_s} s", flush=True)
            time.sleep(wait_s)
            data = download(req)  # a second refusal stops the script; run it again later
        path.write_bytes(data)
        time.sleep(PAUSE_S)
    digest = hashlib.sha1(path.read_bytes()).hexdigest()
    if digest != sha1:
        path.unlink()
        raise ValueError(f"{name}: SHA-1 {digest} does not match {sha1}")
    return path


def convert(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.avi")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-protocol_whitelist", "file", "-i", str(src),
         "-map", "0:v:0", "-an", "-vf", "scale=640:480:force_original_aspect_ratio=increase,crop=640:480",
         "-c:v", "mjpeg", "-q:v", "3", "-pix_fmt", "yuvj420p", str(tmp)], check=True)
    tmp.rename(dst)


def main() -> None:
    for clip in CLIPS:
        src = fetch(clip)
        dst = CLIPS_DIR / "video" / f"{clip}.avi"
        if not dst.exists():
            convert(src, dst)
        print(f"{clip}: {dst.stat().st_size / 1e6:.0f} MB, {CLIPS[clip][2]}, {CLIPS[clip][3]}", flush=True)


if __name__ == "__main__":
    main()
