"""Local LLM for the phone side: a llama.cpp server on 127.0.0.1, nothing else.

`Server` starts `llama-server` with a GGUF model (and the vision projector
for image questions) pinned to a number of CPU threads, and `chat` streams one
answer from it, measuring time to first token and decode speed.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

LLAMA_BIN = Path(os.environ.get("LLAMA_CPP_BIN", Path.home() / ".local/src/llama.cpp-v1.0.0/build/bin"))


@dataclass
class Reply:
    text: str
    first_token_s: float  # request sent -> first generated token
    total_s: float
    prompt_tokens: int
    output_tokens: int

    @property
    def decode_tok_s(self) -> float:
        span = self.total_s - self.first_token_s
        return (self.output_tokens - 1) / span if self.output_tokens > 1 and span > 0 else 0.0


class Client:
    """Talks to a llama-server on a loopback port (ours, or a phone's forwarded with adb)."""

    def __init__(self, port: int):
        self.port = port

    def wait_ready(self, timeout: float = 180) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server on port {self.port} not ready after {timeout:.0f} s")

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def stop(self) -> None:
        pass

    def chat(self, system: str, user: str, image_jpeg: bytes | None = None, max_tokens: int = 96,
             temperature: float = 0.2) -> Reply:
        content: object = user
        if image_jpeg is not None:
            url = "data:image/jpeg;base64," + base64.b64encode(image_jpeg).decode()
            content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": user}]
        body = json.dumps(dict(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            max_tokens=max_tokens, temperature=temperature, stream=True, cache_prompt=False,
            stream_options={"include_usage": True})).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        first, parts, usage = None, [], {}
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        first = first if first is not None else time.perf_counter() - t0
                        parts.append(piece)
        total = time.perf_counter() - t0
        return Reply("".join(parts).strip(), first if first is not None else total, total,
                     int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", len(parts))))


class Server(Client):
    """llama-server bound to loopback only; stopped on exit."""

    def __init__(self, model: Path, threads: int = 4, port: int = 8091, mmproj: Path | None = None,
                 ctx: int = 4096):
        self.port, self.model = port, model
        cmd = [str(LLAMA_BIN / "llama-server"), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
               "-t", str(threads), "-tb", str(threads), "-c", str(ctx), "-ngl", "0", "--no-webui"]
        if mmproj is not None:
            cmd += ["--mmproj", str(mmproj), "--no-mmproj-offload"]
        self.log = open(Path(os.environ.get("TMPDIR", "/tmp")) / f"llama-server-{port}.log", "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        self._wait_ready()

    def _wait_ready(self, timeout: float = 180) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}; see {self.log.name}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"llama-server not ready after {timeout:.0f} s; see {self.log.name}")

    def rss_mb(self) -> float:
        """Resident memory of the server process (model + context), from /proc."""
        for line in Path(f"/proc/{self.proc.pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
        return float("nan")

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()
