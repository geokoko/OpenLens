"""Run the assistant's language model on an Android phone over adb.

The phone runs llama.cpp's official Android build from a temporary folder
(/data/local/tmp/openlens; no app is installed). `adb forward` carries the
requests over the USB cable, so the phone's CPU does all the language-model
computing while the test scripts stay on this computer.

  python -m assistant.phone info                  # model, chip, memory, battery temperature
  python -m assistant.phone push <engine-dir>     # engine and models -> phone
  python -m assistant.phone bench                 # task timings -> artifacts/phone_bench.json
  python -m assistant.phone clean                 # remove everything from the phone
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from assistant import tasks
from assistant.bench import CUES, LLMS, SPEECH, median_reply
from assistant.llm import Client
from ml.data import ARTIFACTS

REMOTE = "/data/local/tmp/openlens"
PHONE_PORT, LOCAL_PORT = 8091, 8191


def adb(*args: str, timeout: float = 1800) -> str:
    r = subprocess.run(["adb", *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)[:80]}: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def shell(cmd: str, timeout: float = 120) -> str:
    return adb("shell", cmd, timeout=timeout)


def battery() -> dict:
    out = shell("dumpsys battery")
    get = lambda k: int(next(line.split(":")[1] for line in out.splitlines() if line.strip().startswith(k)))  # noqa: E731
    return dict(level=get("level"), temperature_c=get("temperature") / 10)


def info() -> dict:
    prop = lambda k: shell(f"getprop {k}").strip()  # noqa: E731
    mem = {line.split(":")[0]: int(line.split()[1]) // 1024 for line in shell("cat /proc/meminfo").splitlines()[:3]}
    return dict(model=prop("ro.product.model"), chip=prop("ro.soc.model") or prop("ro.board.platform"),
                android=prop("ro.build.version.release"), cores=int(shell("nproc")),
                mem_total_mb=mem["MemTotal"], mem_available_mb=mem["MemAvailable"], battery=battery())


def push(engine: Path, names: list[str]) -> None:
    shell(f"mkdir -p {REMOTE}/models")
    adb("push", str(engine), f"{REMOTE}/engine")
    shell(f"chmod -R 755 {REMOTE}/engine")
    for name in names:
        gguf = LLMS[name][0]
        size = shell(f"stat -c %s {REMOTE}/models/{gguf.name} 2>/dev/null || echo 0").strip()
        if int(size) != gguf.stat().st_size:
            print(f"pushing {gguf.name} ({gguf.stat().st_size / 2**20:.0f} MB)", flush=True)
            adb("push", str(gguf), f"{REMOTE}/models/{gguf.name}")
    print(shell(f"ls -l {REMOTE}/models; df -h {REMOTE} | tail -1"))


class PhoneLLM(Client):
    """llama-server on the phone, reached through an adb-forwarded port."""

    def __init__(self, name: str, threads: int = 4):
        super().__init__(LOCAL_PORT)
        self.name = name
        shell("pkill llama-server; true")
        cmd = (f"cd {REMOTE}/engine && LD_LIBRARY_PATH=. exec ./llama-server -m {REMOTE}/models/{LLMS[name][0].name} "
               f"--host 127.0.0.1 --port {PHONE_PORT} -t {threads} -tb {threads} -c 4096 -ngl 0")
        self.log = open(ARTIFACTS / f"phone_server_{name}.log", "w")
        self.proc = subprocess.Popen(["adb", "shell", cmd], stdout=self.log, stderr=subprocess.STDOUT)
        adb("forward", f"tcp:{LOCAL_PORT}", f"tcp:{PHONE_PORT}")
        try:
            self.wait_ready(timeout=420)
        except TimeoutError:
            self.stop()
            raise

    def rss_mb(self) -> float:
        out = shell("cat /proc/$(pidof llama-server)/status | grep VmRSS")
        return int(out.split()[1]) / 1024

    def stop(self) -> None:
        subprocess.run(["adb", "shell", "pkill llama-server; true"], capture_output=True)  # the cable may have dropped
        self.proc.terminate()
        self.log.close()
        subprocess.run(["adb", "forward", "--remove", f"tcp:{LOCAL_PORT}"], capture_output=True)


def bench(names: list[str], threads: int, n: int) -> None:
    out = ARTIFACTS / "phone_bench.json"
    done = json.loads(out.read_text())["llm"] if out.exists() else {}  # keep models timed in earlier calls
    report: dict = dict(phone=info(), threads=threads, engine="llama.cpp official Android arm64 build", llm=done)
    print(report["phone"], flush=True)
    for name in names:
        before = battery()
        t0 = time.perf_counter()
        with PhoneLLM(name, threads) as llm:
            r = dict(load_s=time.perf_counter() - t0, model_mb=LLMS[name][0].stat().st_size / 2**20)
            r["suggest"] = median_reply(lambda: tasks.suggest_replies(llm, SPEECH["en"][1], CUES), n)
            r["translate_el_en"] = median_reply(lambda: tasks.translate(llm, SPEECH["el"][1]), n)
            r["rss_mb"] = llm.rss_mb()
        r["battery_before"], r["battery_after"] = before, battery()
        report["llm"][name] = r
        for task in ("suggest", "translate_el_en"):
            t = r[task]
            print(f"{name} {task}: first {t['first_token_s']:.1f} s, total {t['total_s']:.1f} s, "
                  f"{t['decode_tok_s']:.1f} tok/s -> {t['example']!r}", flush=True)
        print(f"{name}: {r['rss_mb']:.0f} MB resident, battery {before['temperature_c']} -> "
              f"{r['battery_after']['temperature_c']} C", flush=True)
        out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["info", "push", "bench", "clean"])
    ap.add_argument("engine", nargs="?", type=Path, help="unpacked llama.cpp Android build (for push)")
    ap.add_argument("--models", nargs="*", default=sorted(LLMS), choices=sorted(LLMS))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    if args.action == "info":
        print(json.dumps(info(), indent=1))
    elif args.action == "push":
        push(args.engine, args.models)
    elif args.action == "bench":
        bench(args.models, args.threads, args.n)
    else:
        print(shell(f"pkill llama-server; rm -r {REMOTE}; ls /data/local/tmp"))


if __name__ == "__main__":
    main()
