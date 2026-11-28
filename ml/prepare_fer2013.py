"""Download FER2013 (Parquet, Hugging Face mirror) and write PNG folders.

Only data files are fetched, each checked against its published SHA-256;
every image is decoded and re-encoded as a fresh 48x48 PNG, so nothing but
pixels reaches datasets/FER2013/{train,val,test}/<class>/.

  python -m ml.prepare_fer2013

Mirror: huggingface.co/datasets/Aaryan333/fer2013_train_publicTest_privateTest
(row and class counts identical to the original FER2013 release).
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
from collections import Counter

import pyarrow.parquet as pq
from PIL import Image

from ml.data import CLASSES, FER_DIR

BASE = "https://huggingface.co/datasets/Aaryan333/fer2013_train_publicTest_privateTest/resolve/main/data/"
FILES = {  # file: (split, sha256); the hashes match the mirror's LFS object ids
    "train-00000-of-00001-5eab84e1c6a2fc27.parquet":
        ("train",
         "b1c4bee933d41947d7d67648a54f3877de9365703f40117e0d59495c8eb6647a"),
    "publicTest-00000-of-00001-f41bb7384b8aad6e.parquet":
        ("val",
         "e9efe94c45b5af29ec2825abb8f0bf3583450edb915b2c6ab6d5566afbffc5a1"),
    "privateTest-00000-of-00001-4b8a0715cf1b7560.parquet":
        ("test",
         "e0b74317d8d3defc79961a297a651e23ee8b0785669484a258e7a389be1fcea0"),
}
EXPECTED = {"train": 28709, "val": 3589, "test": 3589}


def main() -> None:
    raw = FER_DIR / "raw_parquet"
    raw.mkdir(parents=True, exist_ok=True)
    for name, (split, sha256) in FILES.items():
        path = raw / name
        if not path.exists():
            urllib.request.urlretrieve(BASE + name, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha256:
            path.unlink()
            raise ValueError(f"{name}: SHA-256 {digest} does not match {sha256}")

        table = pq.read_table(path).to_pydict()
        counts: Counter[str] = Counter()
        for i, (label, img) in enumerate(zip(table["label"], table["image"])):
            im = Image.open(io.BytesIO(img["bytes"]))
            im.load()
            if im.size != (48, 48):
                raise ValueError(f"{name} row {i}: unexpected size {im.size}")
            out = FER_DIR / split / CLASSES[label]
            out.mkdir(parents=True, exist_ok=True)
            im.convert("L").save(out / f"{i:05d}.png")
            counts[CLASSES[label]] += 1
        total = sum(counts.values())
        if total != EXPECTED[split]:
            raise ValueError(f"{split}: {total} images, expected {EXPECTED[split]}")
        print(f"{split}: {total} images {dict(counts)}")


if __name__ == "__main__":
    main()
