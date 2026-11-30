"""Write paper/numbers.tex: every number the paper quotes, from the artifacts.

Missing inputs (e.g. no Pi benchmark yet) produce "??" so the paper still
compiles and the gap is visible.

  python -m ml.paper_numbers
"""

from __future__ import annotations

import json
from pathlib import Path

from ml.data import ARTIFACTS, ROOT
from ml.energy import clip_share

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
    n["CascadeEscPct"] = pct(star.get("escalated"))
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
        order = ", ".join(r["config"].replace("cascade (CNN -> companion)", "cascade").replace(" (baseline)", "")
                          for r in sorted(e["rows"], key=lambda r: r["marginal_mw"]))
        n["SensitivitySentence"] = (
            f"From lowest to highest marginal power the configurations rank: {order}. This ranking is unchanged under every "
            f"$\\pm$50\\% variation of the seven constants."
            if not flips else
            f"Ordered by marginal power the configurations rank {order}; the ranking changes only when "
            + ", ".join(f"{s['constant'].replace('_', ' ')} is scaled by {s['factor']}" for s in flips) + ".")
    else:
        n["HoursRayBanCnn"] = n["HoursEnvisionCnn"] = n["SensitivitySentence"] = MISSING

    der = e.get("derived") if e else None
    n["PowCascadeEngaged"] = row(names["Cascade"], "engaged_mw")
    n["PowTotalStream"], n["PowTotalCascade"] = row(names["Stream"], "total_w", 2), row(names["Cascade"], "total_w", 2)
    n["PowRatioEngaged"] = num(der["engaged_ratio_stream_cascade"], 1) if der else MISSING
    n["PowTotalSavingPct"] = pct(der["total_saving_cascade_vs_stream"], 0) if der else MISSING
    n["PowRatioLow"], n["PowRatioHigh"] = (num(v, 1) for v in der["engaged_ratio_range"]) if der else (MISSING, MISSING)
    n["PowCascadeOverCnn"] = num(der["cascade_over_cnn_total_mw"], 0) if der else MISSING
    n["PowStreamTailPct"] = pct(der["stream_tail_share"], 0) if der else MISSING
    n["ScenarioBreakEvenPct"] = pct(der["crop_stream_break_even"], 0) if der else MISSING
    for short in ("Cnn", "Cascade"):
        hours = rows[names[short]]["hours"] if rows else None
        n[f"MinRayBan{short}"] = num(60 * next(iter(hours.values())), 0) if hours else MISSING
    if st and all(k in st for k in (*eng, cnn)):
        n["PiDetectSharePct"] = pct(st["detect_engaged_320x240"]["cpu_ms"] / sum(st[k]["cpu_ms"] for k in (*eng, cnn)), 0)
    else:
        n["PiDetectSharePct"] = MISSING

    # Displays considered for the text output (ml/energy.py).
    dsp = e.get("display") if e else None
    if dsp:
        n["DispOledMw"], n["DispOledPrice"] = num(1000 * dsp["oled"]["on_w"], 0), f"{dsp['oled']['price_usd']:.2f}"
        n["DispOledAvgMw"], n["PowCascadeDisp"] = num(dsp["oled_avg_mw"], 0), num(dsp["cascade_with_oled_marginal_mw"], 0)
        n["DispOledMinLost"] = num(dsp["cascade_with_oled_minutes_lost"], 1)
        n["DispMicroLowMw"], n["DispMicroMw"] = num(1000 * dsp["micro_oled"]["on_w_dim"], 0), num(1000 * dsp["micro_oled"]["on_w"], 0)
        n["DispMicroPrice"] = f"{dsp['micro_oled']['price_usd']:.0f}"
        n["PowCnnEngaged"] = num(dsp["cnn_engaged_mw"], 0)
    else:
        for k in ("DispOledMw", "DispOledPrice", "DispOledAvgMw", "PowCascadeDisp", "DispOledMinLost", "DispMicroLowMw",
                  "DispMicroMw", "DispMicroPrice", "PowCnnEngaged"):
            n[k] = MISSING

    # Paired tests of the cascade's gain (ml/significance.py).
    sg = load("significance.json")
    if sg:
        sc, mo = sg["seven_class"], sg["mood"]["student_vs_cascade"]
        n["SigGained"], n["SigLost"] = str(sc["student_vs_cascade"]["gained"]), str(sc["student_vs_cascade"]["lost"])
        n["SigCILow"], n["SigCIHigh"] = (pct(v) for v in sc["gain_ci95"])
        n["SigMoodP"] = num(mo["p"], 2)
        n["SigEscStudent"], n["SigEscTeacher"] = pct(sg["on_escalated"]["student_acc"], 0), pct(sg["on_escalated"]["teacher_acc"], 0)
    else:
        for k in ("SigGained", "SigLost", "SigCILow", "SigCIHigh", "SigMoodP", "SigEscStudent", "SigEscTeacher"):
            n[k] = MISSING

    # Head cues: agreement with a full-rate reference on unlabelled clips (ml/eval_rates.py).
    cr = load("cue_rates.json")
    n["RateClips"] = str(len(cr["clips"])) if cr else MISSING
    n["RateMinutes"] = num(cr["minutes"], 0) if cr else MISSING
    n["RateRef"] = str(cr["reference_cues"]) if cr else MISSING
    n["RateNods"] = str(sum(v["nods"] for v in cr["clips"].values())) if cr else MISSING
    n["RateShakes"] = str(sum(v["shakes"] for v in cr["clips"].values())) if cr else MISSING

    def kept(size, rate):
        r = next((r for r in cr["rows"] if r["size"] == size and r["rate"] == rate), None) if cr else None
        return MISSING if r is None else str(sum(v["kept"] for v in r["clips"].values()))
    n["RateMainFour"], n["RateMainTen"], n["RateMainFifteen"] = kept("main", 4), kept("main", 10), kept("main", 15)
    n["RateLoresAll"] = kept("lores", None)

    # Cascade runs on video clips (device/glasses.py, artifacts/clip_runs/).
    clips = clip_share()
    n["ClipRuns"] = str(clips["clips"]) if clips else MISSING
    n["ClipFaces"], n["ClipEscalated"] = (str(clips["classified"]), str(clips["escalated"])) if clips else (MISSING, MISSING)
    n["ClipEscPct"] = pct(clips["share"]) if clips else MISSING
    n["ClipEscLow"], n["ClipEscHigh"] = (pct(clips["low"]), pct(clips["high"], 0)) if clips else (MISSING, MISSING)
    on_clips = e.get("cascade_on_clips") if e else None
    n["PowCascadeClips"] = num(on_clips["marginal_mw"], 0) if on_clips else MISSING
    n["PiHeadCuesMs"] = p50("head_cues") if st else MISSING
    n["PiDetectLoresMs"], n["PiDetectMainMs"] = p50("detect_engaged_320x240"), p50("detect_full_640x480")
    four = b["threads_4"]["detect_full_640x480"]["p50_ms"] if b else None
    n["PiDetectMainFourMs"] = num(four, 0)
    n["PiDetectMainFourHz"] = num(1000 / four, 1) if four else MISSING
    n["PiPeakRssMB"] = num(b["peak_rss_mb"], 0) if b else MISSING
    if b and "blend_error" in b:  # this route cannot run on the board: no numbers, not missing ones
        for k in ("LatBlend", "CpuBlend", "PowBlend", "KBBlend"):
            n[k] = "n/a"
    for k in ("PiBlendshapesMs", "PiTreesMs"):
        n.pop(k, None)

    # Full 2-minute runs on the Pi (device/glasses.py, artifacts/pi_runs/). CPU
    # time excludes the video replay, which stands in for the camera; the
    # prediction is the per-stage benchmark times the number of faces or frames.
    pi = {m: load(f"pi_runs/{m}.json") for m in ("stream", "crop", "cnn", "cascade")}
    if st and all(pi.values()):
        per_item = {"stream": ("yuv_to_bgr", "jpeg_frame_q80"), "crop": (*eng, "jpeg_crop_q90"), "cnn": (*eng, cnn)}
        per_item["cascade"] = per_item["cnn"]
        ratio = {}
        for mode, r in pi.items():
            tag = mode.capitalize()
            measured = r["cpu_s"] - r["stages"]["replay"]["cpu_s"]
            items = r["counts"].get("classified", r["counts"].get("frames_sent"))
            predicted = items * sum(st[k]["cpu_ms"] for k in per_item[mode]) / 1000
            n[f"Run{tag}Cpu"], n[f"Run{tag}CpuModel"] = num(measured, 1), num(predicted, 1)
            ratio[mode] = measured / predicted
        n["RunModelErrPct"] = num(100 * max(abs(ratio[m] - 1) for m in ("crop", "cnn", "cascade")), 0)
        n["RunStreamCpuPct"] = num(100 / ratio["stream"], 0)
        c_run = pi["cascade"]
        n["RunStreamMB"] = num(pi["stream"]["payload_bytes"] / 1e6, 1)
        n["RunCascadeKB"] = num(c_run["payload_bytes"] / 1e3, 0)
        n["RunRatio"] = num(pi["stream"]["payload_bytes"] / c_run["payload_bytes"], 0)
        n["RunFaces"], n["RunEscalated"] = str(c_run["counts"]["classified"]), str(c_run["counts"]["escalated"])
        n["RunEscPct"] = pct(c_run["counts"]["escalated"] / c_run["counts"]["classified"])
        n["RunReplyMs"], n["RunReplyPninetyfive"] = (num(c_run["stages"]["network"][k], 0) for k in ("p50_ms", "p95_ms"))
        n["RunRss"] = num(c_run["peak_rss_mb"], 0)
    else:
        for k in ("RunModelErrPct", "RunStreamCpuPct", "RunStreamMB", "RunCascadeKB", "RunRatio", "RunFaces", "RunEscalated",
                  "RunEscPct", "RunReplyMs", "RunReplyPninetyfive", "RunRss", "RunCascadeCpu", "RunCascadeCpuModel"):
            n[k] = MISSING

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
    for model, tag in (("gemma-3-1b", "One"), ("gemma-3-4b", "Four"), ("qwen2.5-1.5b", "Qwen")):
        m_ = llms.get(model, {})
        n[f"Llm{tag}MB"] = num(m_.get("model_mb"), 0) if m_ else MISSING
        n[f"Llm{tag}Rss"] = num(m_.get("rss_mb"), 0) if m_ else MISSING
        for task, ttag in (("suggest", "Suggest"), ("translate_el_en", "Translate"), ("describe", "Describe")):
            n[f"Llm{tag}{ttag}First"] = lt(model, task, "first_token_s")
            n[f"Llm{tag}{ttag}Total"] = lt(model, task, "total_s")
            n[f"Llm{tag}{ttag}Tok"] = lt(model, task, "decode_tok_s", 0)

    # Full loop on a recorded conversation and unprompted help (assistant/loop.py).
    lp = load("loop.json")
    loop_keys = ("LoopClipS", "LoopUtterances", "LoopUtteranceS", "LoopCaptionMedian", "LoopCaptionPninetyfive",
                 "LoopSuggestN", "LoopSuggestSkipped", "LoopSuggestWithCues", "LoopSuggestMedian",
                 "LoopSuggestPninetyfive", "LoopCues", "LoopCrops", "LoopTextBytesMin", "LoopTextMsgsMin")
    if lp:
        n["LoopClipS"], n["LoopUtterances"] = num(lp["clip_s"], 0), str(lp["utterances"])
        n["LoopUtteranceS"] = num(lp["utterance_s"]["median"], 1)
        n["LoopCaptionMedian"], n["LoopCaptionPninetyfive"] = (num(lp["caption_delay_s"][k], 1) for k in ("median", "p95"))
        n["LoopSuggestN"], n["LoopSuggestSkipped"] = str(lp["suggestions"]), str(lp["suggestions_skipped"])
        n["LoopSuggestWithCues"] = str(lp["suggestions_with_cues"])
        n["LoopSuggestMedian"], n["LoopSuggestPninetyfive"] = (num(lp["suggest_delay_s"][k], 1) for k in ("median", "p95"))
        n["LoopCues"], n["LoopCrops"] = str(lp["received"]["events"]), str(lp["received"]["crops"])
        n["LoopTextBytesMin"], n["LoopTextMsgsMin"] = num(lp["display"]["bytes_per_min"], 0), num(lp["display"]["messages_per_min"], 0)
    else:
        for k in loop_keys:
            n[k] = MISSING
    # Share of the clip for which the glasses' current mood was "negative" (cue timeline of the glasses run).
    lg = load("loop_glasses.json")
    if lg:
        moods = [(c["t"], c["mood"]) for c in lg["cues"] if "mood" in c]
        spans = [(m, t1 - t0) for (t0, m), t1 in zip(moods, [t for t, _ in moods[1:]] + [lg["total_s"]])]
        n["LoopNegPct"] = pct(sum(d for m, d in spans if m == "negative") / sum(d for _, d in spans), 0)
        n["LoopEscPct"] = pct(lg["counts"]["escalated"] / lg["counts"]["classified"], 0)
    else:
        n["LoopNegPct"] = n["LoopEscPct"] = MISSING
    for model, tag in (("gemma-3-4b", "Four"), ("gemma-3-1b", "One")):
        u = lp["unprompted"].get(model) if lp else None
        n[f"Help{tag}Offered"] = str(u["offered"]) if u else MISSING
        n[f"Help{tag}Utterances"] = str(u["utterances"]) if u else MISSING
        n[f"Help{tag}CallS"] = num(u["call_s"]["median"], 1) if u else MISSING
        n[f"Help{tag}PerMin"] = num(u["compute_s_per_min"], 0) if u else MISSING

    # Language model on a phone (assistant/phone.py) and the live loop with the phone writing suggestions.
    ph, pl = load("phone_bench.json"), load("loop_phone_live.json")
    desk = ab["llm"] if ab else {}
    if ph and all(k in ph["llm"] and k in desk for k in ("gemma-3-1b", "qwen2.5-1.5b")):
        one, qw = ph["llm"]["gemma-3-1b"], ph["llm"]["qwen2.5-1.5b"]
        n["PhoneOneSuggest"], n["PhoneQwenSuggest"] = num(one["suggest"]["total_s"], 1), num(qw["suggest"]["total_s"], 1)
        n["DeskQwenSuggest"] = num(desk["qwen2.5-1.5b"]["suggest"]["total_s"], 1)
        ratios = [ph["llm"][k]["suggest"]["total_s"] / desk[k]["suggest"]["total_s"] for k in ("gemma-3-1b", "qwen2.5-1.5b")]
        n["PhoneRatio"] = num(sum(ratios) / len(ratios), 1)
    else:
        for k in ("PhoneOneSuggest", "PhoneQwenSuggest", "DeskQwenSuggest", "PhoneRatio"):
            n[k] = MISSING
    lpp = load("loop_phone.json")  # the complete run; the earlier one survives only as figures parsed from its log
    if lpp and lpp.get("suggestions"):
        n["LoopPhoneSuggestMedian"], n["LoopPhoneSuggestN"] = num(lpp["suggest_delay_s"]["median"], 1), str(lpp["suggestions"])
        n["LoopPhoneCaptionMedian"], n["LoopPhoneUtterances"] = num(lpp["caption_delay_s"]["median"], 1), str(lpp["utterances"])
    elif pl:
        n["LoopPhoneSuggestMedian"], n["LoopPhoneSuggestN"] = num(pl["suggest_delay_median_s"], 1), str(pl["suggestions"])
        n["LoopPhoneCaptionMedian"], n["LoopPhoneUtterances"] = num(pl["caption_delay_median_s"], 1), str(pl["captions"])
    else:
        for k in ("LoopPhoneSuggestMedian", "LoopPhoneSuggestN", "LoopPhoneCaptionMedian", "LoopPhoneUtterances"):
            n[k] = MISSING
    n["LoopAsrMedian"] = num(lp["asr_s"]["median"], 1) if lp else MISSING
    up = (lpp or {}).get("unprompted", {}).get("qwen2.5-1.5b")
    n["HelpPhoneOffered"] = str(up["offered"]) if up else MISSING
    n["HelpPhoneUtterances"] = str(up["utterances"]) if up else MISSING
    n["HelpPhonePerMin"] = num(up["compute_s_per_min"], 0) if up else MISSING
    n["LoopPhoneSkipped"] = str(lpp["suggestions_skipped"]) if lpp and lpp.get("suggestions") else MISSING

    # The language model on a phone (assistant/phone.py) and the loop repeated with it.
    pb = load("phone_bench.json")
    for model, tag in (("gemma-3-1b", "One"), ("qwen2.5-1.5b", "Qwen")):
        r = pb["llm"].get(model) if pb else None
        n[f"Phone{tag}Suggest"] = num(r["suggest"]["total_s"], 1) if r else MISSING
        n[f"Phone{tag}Translate"] = num(r["translate_el_en"]["total_s"], 1) if r else MISSING
        n[f"Phone{tag}Rss"] = num(r["rss_mb"], 0) if r else MISSING
    lq = load("loop_phone.json")
    n["LoopPhoneCaptionMedian"] = num(lq["caption_delay_s"]["median"], 1) if lq else MISSING
    n["LoopPhoneSuggestMedian"] = num(lq["suggest_delay_s"]["median"], 1) if lq else MISSING
    n["LoopPhoneSuggestN"] = str(lq["suggestions"]) if lq else MISSING
    n["LoopPhoneUtterances"] = str(lq["utterances"]) if lq else MISSING

    # Head cues scored on a prompted recording with default thresholds (ml/validate_cues.py).
    cv = load("cues_default.json")
    row4 = next((r for r in cv["rows"] if r["size"] == "lores" and r["rate"] == 4), None) if cv else None
    if row4:
        n["CueValSeconds"] = num(sum(v["seconds"] for v in cv["sessions"].values()), 0)
        n["CueValFacing"] = pct(row4["facing_acc"], 0)
        n["CueValApproach"] = str(row4["back"][0] + row4["closer"][0])
        n["CueValApproachN"] = str(row4["back"][1] + row4["closer"][1])
        n["CueValFalse"] = num(row4["false_per_min"], 1)
        n["CueValGestures"] = str(row4["nods"][0] + row4["shakes"][0])
        n["CueValBestAny"] = str(max(r["nods"][0] + r["shakes"][0] for r in cv["rows"]))
    else:
        for k in ("CueValSeconds", "CueValFacing", "CueValApproach", "CueValApproachN", "CueValFalse", "CueValGestures", "CueValBestAny"):
            n[k] = MISSING

    # Labelled video (RAVDESS) through the glasses' pipeline, ml/eval_video.py.
    va = load("video_accuracy.json")
    vid = ("VidActors", "VidClips", "VidFrames", "VidAcc", "VidMood", "VidAccClip", "VidTeacherAcc", "VidTeacherMood",
           "VidCascadeAcc", "VidCascadeMood", "VidEscPct", "VidFarAcc", "VidMajorityMood", "VidActorMin", "VidActorMax",
           "VidHappy", "VidNeutral", "VidFound")
    if va:
        near, far = va["conditions"]["near"], va["conditions"]["far"]
        st, te, ca = near["student"], near["teacher"], near["cascade"]
        n["VidActors"], n["VidClips"], n["VidFrames"] = str(len(va["actors"])), str(va["clips"]), str(va["frames"])
        n["VidAcc"], n["VidMood"], n["VidAccClip"] = pct(st["acc7"], 0), pct(st["mood"], 0), pct(st["acc7_clip"], 0)
        n["VidTeacherAcc"], n["VidTeacherMood"] = pct(te["acc7"], 0), pct(te["mood"], 0)
        n["VidCascadeAcc"], n["VidCascadeMood"] = pct(ca["acc7"], 0), pct(ca["mood"], 0)
        n["VidEscPct"], n["VidFarAcc"] = pct(near["escalated"], 0), pct(far["student"]["acc7"], 0)
        n["VidMajorityMood"], n["VidFound"] = pct(near["majority_mood"], 0), pct(min(near["found"], far["found"]), 0)
        n["VidActorMin"] = pct(min(st["acc7_by_actor"].values()), 0)
        n["VidActorMax"] = pct(max(st["acc7_by_actor"].values()), 0)
        n["VidHappy"], n["VidNeutral"] = pct(st["per_class"]["happy"], 0), pct(st["per_class"]["neutral"], 0)
    else:
        for k in vid:
            n[k] = MISSING

    # The deployed model run on the Pi itself over the whole test split.
    pa = load("pi_accuracy.json")
    n["PiAcc"] = pct(pa["pi_acc"]) if pa else MISSING
    n["PiAgreePct"] = pct(pa["agree"]) if pa else MISSING

    lines = ["% Generated by python -m ml.paper_numbers; do not edit."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(n.items())]
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    missing = sorted(k for k, v in n.items() if MISSING in v)
    print(f"wrote {len(n)} macros; missing: {missing}")


if __name__ == "__main__":
    main()
