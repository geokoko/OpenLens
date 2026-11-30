"""Download the assistant's model files (data only) into artifacts/models/.

Files stored in Git LFS are checked against the SHA-256 Hugging Face
publishes; Whisper's three small text files have no published SHA-256.

  python -m assistant.fetch_models
"""

import hashlib
import json
import urllib.request

from ml.data import ARTIFACTS

root = ARTIFACTS / "models"
FILES = [
    ("ggml-org/gemma-3-4b-it-GGUF", "gemma-3-4b-it-Q4_K_M.gguf", "llm/gemma-3-4b"),
    ("ggml-org/gemma-3-4b-it-GGUF", "mmproj-model-f16.gguf", "llm/gemma-3-4b-mmproj"),
    ("ggml-org/gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q4_K_M.gguf", "llm/gemma-3-1b"),
    ("Systran/faster-whisper-small", "model.bin", "asr/whisper-small"),
    ("Systran/faster-whisper-small", "config.json", "asr/whisper-small"),
    ("Systran/faster-whisper-small", "tokenizer.json", "asr/whisper-small"),
    ("Systran/faster-whisper-small", "vocabulary.txt", "asr/whisper-small"),
]
for repo, name, sub in FILES:
    tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main"))
    meta = next(e for e in tree if e["path"] == name)
    want = (meta.get("lfs") or {}).get("oid")
    out = root / sub / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{name}", out)
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    got = h.hexdigest()
    if want and got != want:
        out.unlink()
        raise SystemExit(f"{name}: sha256 {got} != {want}")
    print(f"{sub}/{name} {out.stat().st_size/2**20:.0f} MB sha256 {got[:16]} {'verified' if want else '(no published SHA-256)'}")
