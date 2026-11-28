"""Write paper/numbers.tex: every number the paper quotes, from the artifacts.

Missing inputs (e.g. no Pi benchmark yet) produce "??" so the paper still
compiles and the gap is visible.

  python -m ml.paper_numbers
"""

from __future__ import annotations

import json
from pathlib import Path

from ml.data import ARTIFACTS, ROOT

PAPER = ROOT / "paper"
MISSING = r"\textbf{??}"


def load(name: str) -> dict | None:
    path = ARTIFACTS / name
    return json.loads(path.read_text()) if path.exists() else None


def pct(x: float | None, digits: int = 1) -> str:
    return MISSING if x is None else f"{100 * x:.{digits}f}"


def num(x: float | None, digits: int = 1) -> str:
    return MISSING if x is None else f"{x:.{digits}f}"


def main() -> None:
    m, a, b, e = load("models.json"), load("analysis.json"), load("bench_pi.json"), load("energy.json")
    n: dict[str, str] = {}
    acc = a["accuracy"] if a else {}

    def pm(arch: str, key: str = "acc") -> str:
        if arch not in acc:
            return MISSING
        return f"{100 * acc[arch][key]['mean']:.1f}$\\pm${100 * acc[arch][key]['std']:.1f}"

    def mean(arch: str, key: str) -> str:
        return pct(acc[arch][key]["mean"]) if arch in acc else MISSING

    for macro, arch in (("StudentVthree", "student"), ("StudentVtwo", "student_v2"), ("Teacher", "teacher")):
        n[f"{macro}AccPM"] = pm(arch)
        n[f"{macro}Fone"] = mean(arch, "macro_f1")
        n[f"{macro}Mood"] = mean(arch, "mood_acc")

    dep = a["deployed_student"] if a else None
    d = acc.get(dep, {}) if dep else {}
    n["DeployedAcc"], n["DeployedFone"], n["DeployedMood"] = pct(d.get("acc")), pct(d.get("macro_f1")), pct(d.get("mood_acc"))
    n["TeacherDeployedAcc"] = pct(acc.get("teacher_deployed", {}).get("acc"))
    bc = acc.get("blend_covered", {})
    n["BlendAccCovered"], n["BlendFoneCovered"], n["BlendMoodCovered"] = pct(bc.get("acc")), pct(bc.get("macro_f1")), pct(bc.get("mood_acc"))
    n["BlendCoveragePct"] = pct(acc.get("blend_coverage"))
    n["BlendEffectiveAcc"] = pct(acc.get("blend_effective", {}).get("acc"))

    c = a["cascade"][dep] if a else None
    star = c["at_tau_star"] if c else {}
    n["TauStar"] = num(c["tau_star"], 2) if c else MISSING
    n["CascadeAcc"], n["CascadeFone"], n["CascadeMood"] = pct(star.get("acc")), pct(star.get("macro_f1")), pct(star.get("mood_acc"))
    n["CascadeEscPct"] = pct(star.get("escalated"), 0)
    n["CascadeGain"] = num(100 * (star["acc"] - d["acc"]), 1) if star and d else MISSING
    if c:
        sel = c["selective_test"]
        n["SelAll"] = pct(sel[0]["mood_acc"])
        n["SelHalf"] = pct(min(sel, key=lambda r: abs(r["coverage"] - 0.5))["mood_acc"])
    else:
        n["SelAll"] = n["SelHalf"] = MISSING

    def mmacs(arch):
        return num(m[arch]["macs"] / 1e6, 1) if m and arch in m else MISSING
    n["StudentVthreeMMACs"], n["StudentVtwoMMACs"], n["TeacherMMACs"] = mmacs("student"), mmacs("student_v2"), mmacs("teacher")

    def recipe(arch, name):
        try:
            return pct(m[arch]["int8"]["recipes"][name]["val_acc"])
        except (TypeError, KeyError):
            return MISSING
    n["VthreeFPVal"] = pct(m["student"]["fp32_val_acc"]) if m else MISSING
    n["VthreeMinmaxVal"] = recipe("student", "minmax")
    n["VthreePercentileVal"] = recipe("student", "percentile")
    n["VthreeKeepVal"] = recipe("student", "percentile_conv_keep_ends")
    try:
        best3 = max(r["val_acc"] for r in m["student"]["int8"]["recipes"].values())
        n["VthreeIntLoss"] = num(100 * (m["student"]["fp32_val_acc"] - best3), 1)
        n["VtwoFPVal"] = pct(m["student_v2"]["fp32_val_acc"])
        n["VtwoIntVal"] = pct(m["student_v2"]["int8_val_acc"])
        n["DeployedKB"] = f"{m[dep.removesuffix('_int8')]['int8_bytes'] / 1024:.0f}"
        n["TeacherMB"] = f"{m['teacher']['fp32_bytes'] / 2**20:.0f}"
    except (TypeError, KeyError, AttributeError):
        for k in ("VthreeIntLoss", "VtwoFPVal", "VtwoIntVal", "DeployedKB", "TeacherMB"):
            n.setdefault(k, MISSING)

    jpeg = {str(r["quality"]): r for r in a["jpeg"]} if a else {}
    for q, name in (("raw", "JpegRaw"), ("90", "JpegNinety"), ("70", "JpegSeventy"), ("50", "JpegFifty")):
        n[name] = pct(jpeg[q]["test_acc"]) if q in jpeg else MISSING
    n["VthreeCascadeEscPct"] = pct(a["cascade"]["student_int8"]["at_tau_star"]["escalated"], 0) if a else MISSING
    jpeg90 = jpeg.get("90")
    n["CropBytes"] = f"{jpeg90['test_mean_bytes']:.0f}" if jpeg90 else MISSING

    # Pi measurements.
    st = b["threads_1"] if b else {}

    def p50(*names):
        return num(sum(st[k]["p50_ms"] for k in names), 1) if st and all(k in st for k in names) else MISSING

    def cpu(*names):
        return num(sum(st[k]["cpu_ms"] for k in names), 1) if st and all(k in st for k in names) else MISSING
    cnn = f"cnn_{dep}" if dep else "cnn"
    eng = ("capture", "detect_engaged_320x240", "crop")
    n["PiN"] = str(st["crop"]["n"]) if st else MISSING
    n["PiCnnMs"], n["PiBlendshapesMs"], n["PiTreesMs"] = p50(cnn), p50("blendshapes"), p50("trees")
    n["LatStream"], n["CpuStream"] = p50("capture", "yuv_to_bgr", "jpeg_frame_q80"), cpu("capture", "yuv_to_bgr", "jpeg_frame_q80")
    n["LatCrop"], n["CpuCrop"] = p50(*eng, "jpeg_crop_q90"), cpu(*eng, "jpeg_crop_q90")
    n["LatBlend"], n["CpuBlend"] = p50(*eng, "blendshapes", "trees"), cpu(*eng, "blendshapes", "trees")
    n["LatCnn"], n["CpuCnn"] = p50(*eng, cnn), cpu(*eng, cnn)
    n["CpuCascade"] = cpu(*eng, cnn, "jpeg_crop_q90")

    rows = {r["config"]: r for r in e["rows"]} if e else {}

    def row(name, key, digits=0, scale=1.0):
        return num(rows[name][key] * scale, digits) if name in rows else MISSING
    names = dict(Stream="stream (baseline)", Crop="crop-and-send", Blend="on-device blendshapes",
                 Cnn="on-device CNN", Cascade="cascade (CNN -> companion)")
    sizes = b["sizes_bytes"] if b else {}
    for short, name in names.items():
        n[f"Pow{short}"] = row(name, "marginal_mw")
        n[f"KB{short}"] = row(name, "bytes_per_engaged_min", 0, 1 / 1024)
    n["StreamKBmin"], n["CascadeKBmin"] = n["KBStream"], n["KBCascade"]
    n["BytesStream"] = str(sizes["frame_jpeg_q80"]) if sizes else MISSING
    n["BytesCrop"] = str(sizes["crop_jpeg_q90"]) if sizes else MISSING
    n["BytesCascade"] = f"{sizes['crop_jpeg_q90']} $\\times$ {n['CascadeEscPct']}\\%" if sizes else MISSING
    n["PowCascadeRadio"] = row(names["Cascade"], "radio_mw", 1)
    if e:
        hours = rows[names["Cnn"]]["hours"]
        n["HoursRayBanCnn"], n["HoursEnvisionCnn"] = (num(h, 1) for h in hours.values())
        flips = [s for s in e["sensitivity"] if not s["same"]]
        order = ", ".join(r["config"] for r in sorted(e["rows"], key=lambda r: r["marginal_mw"]))
        n["SensitivitySentence"] = (
            f"Ordered by marginal power the configurations rank {order}; this ranking is unchanged under every "
            f"$\\pm$50\\% variation of the seven constants."
            if not flips else
            f"Ordered by marginal power the configurations rank {order}; the ranking changes only when "
            + ", ".join(f"{s['constant'].replace('_', ' ')} is scaled by {s['factor']}" for s in flips) + ".")
    else:
        n["HoursRayBanCnn"] = n["HoursEnvisionCnn"] = n["SensitivitySentence"] = MISSING

    # Head cues (ml/eval_cues.py, choice and cost from ml/energy.py).
    c = load("cues.json")
    head = e.get("head") if e else None
    cue_rows = c["rows"] if c else []

    def cue(size, rate, dist, key, digits=0):
        r = next((r for r in cue_rows if r["size"] == size and r["rate"] == rate and r["distance"] == dist), None)
        return MISSING if r is None or r[key] is None else (pct(r[key], digits) if key != "false_per_min" else num(r[key], 1))
    sessions = c["sessions"] if c else {}
    n["CueSessions"] = str(len(sessions)) if c else MISSING
    n["CueMinutes"] = num(sum(v["seconds"] for v in sessions.values()) / 60, 0) if c else MISSING
    n["CuePrompted"] = str(sum(r["prompted"] for r in cue_rows if r["size"] == "lores" and r["rate"] == 30)) if c else MISSING
    n["CueMaxFalse"] = num(c["max_false_per_min"], 0) if c else MISSING
    n["CueRecallLoresFour"] = cue("lores", 4, "near", "gesture_recall")
    n["CueRecallLoresTen"] = cue("lores", 10, "near", "gesture_recall")
    n["CueRecallMainTen"] = cue("main", 10, "near", "gesture_recall")
    n["CueRecallLoresThirty"] = cue("lores", 30, "near", "gesture_recall")
    n["CueRecallFarLoresTen"] = cue("lores", 10, "far", "gesture_recall")
    n["CueRecallFarMainTen"] = cue("main", 10, "far", "gesture_recall")
    if head:
        names_size = {"lores": "$320\times240$", "main": "$640\times480$"}
        n["HeadInput"], n["HeadRate"] = names_size[head["size"]], f"{head['rate']:g}"
        n["HeadRecall"], n["HeadNod"], n["HeadShake"] = (pct(head[k], 0) for k in ("gesture_recall", "nod_recall", "shake_recall"))
        n["HeadFalse"] = num(head["false_per_min"], 1)
        n["HeadFacing"] = pct(head["facing_acc"], 0)
        n["HeadApproach"] = pct(head["approach_recall"], 0) if head["approach_recall"] is not None else MISSING
        hrow = next((r for r in e["rows"] if r["config"].startswith("cascade + head cues")), None)
        n["HeadPow"] = num(hrow["marginal_mw"] - rows[names["Cascade"]]["marginal_mw"], 1) if hrow else MISSING
    else:
        for k in ("HeadInput", "HeadRate", "HeadRecall", "HeadNod", "HeadShake", "HeadFalse", "HeadFacing",
                  "HeadApproach", "HeadPow"):
            n[k] = MISSING
    n["PiHeadCuesMs"] = p50("head_cues") if st else MISSING
    n["PiDetectLoresMs"], n["PiDetectMainMs"] = p50("detect_engaged_320x240"), p50("detect_full_640x480")

    # Phone-side assistant feasibility (assistant/bench.py).
    ab = load("assistant_bench.json")
    asr = ab["asr"] if ab else {}
    llms = ab["llm"] if ab else {}

    def lt(model, task, key, digits=1):
        try:
            return num(llms[model][task][key], digits)
        except KeyError:
            return MISSING
    n["AsstThreads"] = str(ab["threads"]) if ab else MISSING
    n["AsstOffline"] = ("with networking switched off" if not ab["network_reachable"] else
                        r"\textbf{(network was reachable)}") if ab else MISSING
    n["AsrMB"] = num(asr.get("model_mb"), 0) if asr else MISSING
    for lang, tag in (("en", "En"), ("el", "El")):
        n[f"Asr{tag}Audio"] = num(asr[lang]["audio_s"], 1) if lang in asr else MISSING
        n[f"Asr{tag}Wall"] = num(asr[lang]["wall_s"], 2) if lang in asr else MISSING
        n[f"Asr{tag}Rtf"] = num(asr[lang]["rtf"], 2) if lang in asr else MISSING
    for model, tag in (("gemma-3-1b", "One"), ("gemma-3-4b", "Four")):
        m_ = llms.get(model, {})
        n[f"Llm{tag}MB"] = num(m_.get("model_mb"), 0) if m_ else MISSING
        n[f"Llm{tag}Rss"] = num(m_.get("rss_mb"), 0) if m_ else MISSING
        for task, ttag in (("suggest", "Suggest"), ("translate_el_en", "Translate"), ("describe", "Describe")):
            n[f"Llm{tag}{ttag}First"] = lt(model, task, "first_token_s")
            n[f"Llm{tag}{ttag}Total"] = lt(model, task, "total_s")
            n[f"Llm{tag}{ttag}Tok"] = lt(model, task, "decode_tok_s", 0)

    lines = ["% Generated by python -m ml.paper_numbers; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(n.items())]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    missing = sorted(k for k, v in n.items() if MISSING in v)
    print(f"wrote {len(n)} macros; missing: {missing}")


if __name__ == "__main__":
    main()
