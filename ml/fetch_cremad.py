"""Download CREMA-D video for some actors from its GitHub repository (SHA-256 checked).

CREMA-D (Cao et al., 2014) is under the Open Database License; the clips are
never committed here. 91 actors (1001 to 1091), 82 clips each, about 22 MB per
actor. The human ratings and the licence are saved next to the clips.

  python -m ml.fetch_cremad 1001-1091:5      # every fifth actor; or: 1001 1002, or 1001-1010
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "CheyneyComputerScience/CREMA-D"
RAW = f"https://raw.githubusercontent.com/{REPO}/master/"
MEDIA = f"https://media.githubusercontent.com/media/{REPO}/master/"
ROOT = Path(__file__).resolve().parent.parent / "datasets" / "cremad"
EXTRA = ("LICENSE.txt", "VideoDemographics.csv", "processedResults/summaryTable.csv")


def parse_actors(args: list[str]) -> list[str]:
    out: list[str] = []
    for a in args:
        span, _, step = a.partition(":")
        lo, _, hi = span.partition("-")
        out += [str(i) for i in range(int(lo), int(hi or lo) + 1, int(step or 1))]
    return sorted(set(out))


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def fetch(path: str) -> None:
    """path is VideoFlash/<name>.flv; the repository holds a Git LFS pointer with the hash."""
    out = ROOT / "video" / Path(path).name
    pointer = dict(line.split(" ", 1) for line in get(RAW + path).decode().splitlines() if " " in line)
    want = pointer["oid"].removeprefix("sha256:")
    if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == want:
        return
    data = get(MEDIA + path)
    if hashlib.sha256(data).hexdigest() != want:
        raise RuntimeError(f"{path}: checksum mismatch")
    out.write_bytes(data)


def main() -> None:
    actors = set(parse_actors(sys.argv[1:]))
    if not actors:
        sys.exit(__doc__)
    (ROOT / "video").mkdir(parents=True, exist_ok=True)
    for name in EXTRA:
        (ROOT / Path(name).name).write_bytes(get(RAW + name))
    tree = json.loads(get(f"https://api.github.com/repos/{REPO}/git/trees/master?recursive=1"))["tree"]
    paths = sorted(e["path"] for e in tree
                   if e["path"].startswith("VideoFlash/") and e["path"].endswith(".flv") and Path(e["path"]).name[:4] in actors)
    failed = []
    with ThreadPoolExecutor(8) as pool:
        for path, fut in [(p, pool.submit(fetch, p)) for p in paths]:
            try:
                fut.result()
            except Exception as e:  # report every failure, then exit non-zero
                failed.append(f"{path}: {e}")
    print(f"{len(paths) - len(failed)} of {len(paths)} clips of {len(actors)} actors in {ROOT / 'video'}")
    if failed:
        print("\n".join(failed[:10]))
        sys.exit(f"{len(failed)} downloads failed; run again to retry them")


if __name__ == "__main__":
    main()
