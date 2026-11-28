"""Paper figures from artifacts/analysis.json (ml/analyze.py) and, when it
exists, artifacts/cues.json (ml/eval_cues.py).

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


def gestures_figure(c: dict) -> None:
    """Held-out nod/shake recall against the detector's sampling rate."""
    fig, ax = plt.subplots(figsize=(2.3, 2.1))
    styles = {("lores", "near"): ("C0", "-"), ("main", "near"): ("C1", "-"),
              ("lores", "far"): ("C0", ":"), ("main", "far"): ("C1", ":")}
    names = {"lores": "320×240", "main": "640×480"}
    for (size, dist), (color, ls) in styles.items():
        rows = sorted((r for r in c["rows"] if r["size"] == size and r["distance"] == dist
                       and r["gesture_recall"] is not None), key=lambda r: r["rate"])
        if rows:
            ax.plot([r["rate"] for r in rows], [100 * r["gesture_recall"] for r in rows], ls=ls, color=color,
                    marker="o", ms=2.5, label=f"{names[size]}, {dist}")
    ax.set_xscale("log")
    ax.set_xticks([4, 6, 10, 15, 30], labels=["4", "6", "10", "15", "30"])
    ax.minorticks_off()
    ax.set_xlabel("Detector rate in ENGAGED (Hz)")
    ax.set_ylabel("Nods + shakes detected (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "gestures.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    a = json.loads((ARTIFACTS / "analysis.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    cascade_figure(a)
    selective_figure(a)
    jpeg_figure(a)
    if (ARTIFACTS / "cues.json").exists():
        gestures_figure(json.loads((ARTIFACTS / "cues.json").read_text()))
    print(f"wrote {sorted(p.name for p in OUT.glob('*.pdf'))} to {OUT}")


if __name__ == "__main__":
    main()
