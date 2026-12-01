"""Download RAVDESS speech video, one zip per actor, from Zenodo (MD5 checked).

RAVDESS (Livingstone and Russo, 2018) is CC BY-NC-SA 4.0: research use only,
never committed or redistributed here. About 560 MB per actor.

  python -m ml.fetch_ravdess 1-24      # or: 5 6 7, or 5-12 21-24
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RECORD = "https://zenodo.org/api/records/1188976"
ZIPS = Path(__file__).resolve().parent.parent / "datasets" / "ravdess" / "zips"


def parse_actors(args: list[str]) -> list[str]:
    out: list[str] = []
    for a in args:
        lo, _, hi = a.partition("-")
        out += [f"{i:02d}" for i in range(int(lo), int(hi or lo) + 1)]
    return sorted(set(out))


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, url: str, checksum: str) -> str:
    out = ZIPS / name
    if out.exists() and md5(out) == checksum:
        return f"{name}: already here"
    part = out.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as r, part.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if md5(part) != checksum:
        part.unlink()
        raise RuntimeError(f"{name}: checksum mismatch")
    part.rename(out)
    return f"{name}: {out.stat().st_size / 1e6:.0f} MB"


def main() -> None:
    actors = parse_actors(sys.argv[1:])
    if not actors:
        sys.exit(__doc__)
    ZIPS.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD, timeout=60) as r:
        files = {f["key"]: f for f in json.load(r)["files"]}
    jobs = []
    for a in actors:
        f = files[f"Video_Speech_Actor_{a}.zip"]
        jobs.append((f["key"], f["links"]["self"], f["checksum"].removeprefix("md5:")))
    failed = 0
    with ThreadPoolExecutor(4) as pool:
        for fut in [pool.submit(fetch, *j) for j in jobs]:
            try:
                print(fut.result(), flush=True)
            except Exception as e:  # report every failure, then exit non-zero
                failed += 1
                print(f"FAILED {e}", flush=True)
    if failed:
        sys.exit(f"{failed} of {len(jobs)} downloads failed; run again to retry them")


if __name__ == "__main__":
    main()
