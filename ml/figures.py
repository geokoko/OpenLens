"""Paper figures from artifacts/analysis.json (ml/analyze.py) and, when it
exists, artifacts/cue_rates.json (ml/eval_rates.py).

  python -m ml.figures        # writes paper/figures/*.pdf
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 7, "legend.fontsize": 6})

from ml.data import ARTIFACTS, ROOT  # noqa: E402

OUT = ROOT / "paper" / "figures"
def labels(a: dict) -> dict[str, str]:
    dep = a["deployed_student"]
    return {dep: "INT8 CNN on glasses", "blend": "Blendshapes + trees"}


def cascade_figure(a: dict) -> None:
    """Accuracy against the share of faces whose crop leaves the glasses."""
    fig, ax = plt.subplots(figsize=(2.3, 2.1))
    for name, label in labels(a).items():
        c = a["cascade"][name]
        rows = sorted(c["test"], key=lambda r: r["escalated"])
        ax.plot([100 * r["escalated"] for r in rows], [100 * r["acc"] for r in rows], label=label)
        star = c["at_tau_star"]
        ax.plot(100 * star["escalated"], 100 * star["acc"], "o", color=ax.lines[-1].get_color())
        ax.annotate(f"τ*={c['tau_star']:.2f}", (100 * star["escalated"], 100 * star["acc"]),
                    textcoords="offset points", xytext=(5, -10), fontsize=7)
    ax.axhline(100 * a["cascade"]["teacher_test_acc"], ls="--", lw=0.8, color="grey", label="Companion only")
    ax.set_xlabel("Faces escalated (%)")
    ax.set_ylabel("7-class accuracy (%)")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cascade.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def selective_figure(a: dict) -> None:
    """Stay silent when unsure: accuracy of the cues given against how often a cue is given."""
    fig, ax = plt.subplots(figsize=(2.3, 2.1))
    for name, label in labels(a).items():
        # Below 2% coverage the accuracy rests on a handful of faces.
        rows = [r for r in a["cascade"][name]["selective_test"] if r["coverage"] >= 0.02]
        ax.plot([100 * r["coverage"] for r in rows], [100 * r["mood_acc"] for r in rows], label=label)
    ax.set_xlabel("Faces that produce a cue (%)")
    ax.set_ylabel("Mood accuracy of cues (%)")
    ax.invert_xaxis()
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "selective.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def jpeg_figure(a: dict) -> None:
    """Companion accuracy against the size of the escalated crop."""
    fig, ax = plt.subplots(figsize=(2.3, 2.1))
    rows = a["jpeg"]
    ax.plot([r["test_mean_bytes"] for r in rows], [100 * r["test_acc"] for r in rows], "o-")
    for r in rows:
        tag = "raw" if r["quality"] == "raw" else f"q{r['quality']}"
        ax.annotate(tag, (r["test_mean_bytes"], 100 * r["test_acc"]),
                    textcoords="offset points", xytext=(4, -9), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Mean crop size (bytes)")
    ax.set_ylabel("Companion test accuracy (%)")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "jpeg.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def rates_figure(c: dict) -> None:
    """Share of the full-rate reference gesture cues kept by each detector setting."""
    fig, ax = plt.subplots(figsize=(2.3, 1.7))
    for size, color, label in (("main", "C1", "640×480"), ("lores", "C0", "320×240")):
        rows = sorted((r for r in c["rows"] if r["size"] == size and r["rate"]), key=lambda r: r["rate"])
        ax.plot([r["rate"] for r in rows], [100 * r["kept"] for r in rows], color=color, marker="o", ms=2.5, label=label)
    ax.set_xscale("log")
    ax.set_xticks([4, 6, 10, 15], labels=["4", "6", "10", "15"])
    ax.minorticks_off()
    ax.set_xlabel("Detector rate in ENGAGED (Hz)")
    ax.set_ylabel("Reference cues kept (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "rates.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def pareto_figure(a: dict, bench: dict, jpeg90_acc: float) -> None:
    """Accuracy against modelled marginal power: the four partitions and the cascade over its threshold."""
    from ml import energy as E
    k = {n: v for n, (v, _, _) in E.CONSTANTS.items()}
    student = a["deployed_student"]
    cfg = {c.name: c for c in E.configs(student)}
    sizes = bench["sizes_bytes"]
    mw = lambda name, share=0.0: E.power(cfg[name], bench, sizes, share, k)["marginal_mw"]  # noqa: E731
    c = a["cascade"][student]
    rows = sorted(c["test"], key=lambda r: r["escalated"])
    fig, ax = plt.subplots(figsize=(2.3, 2.1))
    ax.plot([mw("cascade (CNN -> companion)", r["escalated"]) for r in rows], [100 * r["acc"] for r in rows],
            color="C0", lw=1, label="Cascade, all thresholds")
    star = c["at_tau_star"]
    points = [("On glasses", mw("on-device CNN"), 100 * a["accuracy"][student]["acc"], "s", "C2"),
              ("Cascade, τ*", mw("cascade (CNN -> companion)", star["escalated"]), 100 * star["acc"], "o", "C0"),
              ("Send every crop", mw("crop-and-send", 1.0), 100 * jpeg90_acc, "^", "C1"),
              ("Stream frames", mw("stream (baseline)", 1.0), 100 * a["accuracy"]["teacher_deployed"]["acc"], "D", "C3")]
    for label, x, y, marker, color in points:
        ax.plot(x, y, marker, color=color, ms=4, label=label)
    ax.set_xscale("log")
    ax.set_xticks([100, 200, 400, 800], labels=["100", "200", "400", "800"])
    ax.minorticks_off()
    ax.set_xlabel("Modelled marginal power (mW)")
    ax.set_ylabel("7-class accuracy (%)")
    ax.legend(fontsize=5.5, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "pareto.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def cue_cost_figure(c: dict, bench: dict) -> None:
    """Reference gesture cues kept against the detector's CPU cost on the Pi, per setting."""
    one = bench["threads_1"]
    cost = {"lores": one["detect_engaged_320x240"]["cpu_ms"] / 1000, "main": one["detect_full_640x480"]["cpu_ms"] / 1000}
    fig, ax = plt.subplots(figsize=(2.3, 1.7))
    for size, color, label in (("main", "C1", "640×480"), ("lores", "C0", "320×240")):
        rows = sorted((r for r in c["rows"] if r["size"] == size and r["rate"]), key=lambda r: r["rate"])
        xs, ys = [r["rate"] * cost[size] for r in rows], [sum(v["kept"] for v in r["clips"].values()) for r in rows]
        ax.plot(xs, ys, color=color, marker="o", ms=2.5, lw=0.8, label=label)
        for r, x, y in zip(rows, xs, ys):
            if r["rate"] in (4, 10, 15):
                ax.annotate(f"{r['rate']} Hz", (x, y), textcoords="offset points", xytext=(2, 3), fontsize=5)
    ax.axvline(1, ls="--", lw=0.8, color="grey")
    ax.axvline(4, ls="--", lw=0.8, color="grey")
    ax.text(1.05, 1, "1 core", fontsize=5, color="grey")
    ax.text(4.2, 1, "4 cores", fontsize=5, color="grey")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8], labels=["0.5", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("Detector CPU time per second of video (s)")
    ax.set_ylabel(f"Cues kept (of {c['reference_cues']})")
    ax.set_ylim(0, c["reference_cues"] + 3)
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", fontsize=5.5)
    fig.tight_layout()
    fig.savefig(OUT / "cue_cost.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    a = json.loads((ARTIFACTS / "analysis.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    cascade_figure(a)
    selective_figure(a)
    jpeg_figure(a)
    if (ARTIFACTS / "cue_rates.json").exists():
        rates_figure(json.loads((ARTIFACTS / "cue_rates.json").read_text()))
    if (ARTIFACTS / "bench_pi.json").exists():
        bench = json.loads((ARTIFACTS / "bench_pi.json").read_text())
        jpeg90 = next(r["test_acc"] for r in a["jpeg"] if str(r["quality"]) == "90")
        pareto_figure(a, bench, jpeg90)
        if (ARTIFACTS / "cue_rates.json").exists():
            cue_cost_figure(json.loads((ARTIFACTS / "cue_rates.json").read_text()), bench)
    print(f"wrote {sorted(p.name for p in OUT.glob('*.pdf'))} to {OUT}")


if __name__ == "__main__":
    main()
