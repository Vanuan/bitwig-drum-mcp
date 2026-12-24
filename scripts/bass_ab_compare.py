#!/usr/bin/env python3
"""Render a candidate bass track's test clip and compare it to 3 Bass.mp3.

Assumes the candidate track already has an Arrangement clip containing two
sustained notes (C2 then G1) and the project tempo is 72 BPM.

Workflow per candidate:
  1. render the Arrangement range 0..3.75 beats with render_audio_to_wav (soloes
     the target track, restores flags afterwards);
  2. anchor onsets on the 400 Hz HPF envelope (render latency is ~130 ms, so
     the forensics grid anchor cannot be used directly);
  3. analyse each note with bass_harmonic_forensics (attack 0-60 ms, sustain
     120-350 ms, sustain harmonic-sum f0, H1..H20 re H1, HNR, band %);
  4. compare against the 3 Bass.mp3 reference numbers in
     /tmp/drumsmcp-dsp/analysis/bass_harmonic_forensics_v2.json
     (bar 2 C2, bar 18 C2, G1 @ 26.0) and print a compact table + score.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/john/projects/music/bitwig/bitwig-core-mcp/src")

import bass_harmonic_forensics as bf  # noqa: E402

REF_JSON = "/tmp/drumsmcp-dsp/analysis/bass_harmonic_forensics_v2.json"
SR = bf.SR


def render(track_index: int, out_name: str, start_beats: float = 0.0,
           end_beats: float = 3.75, timeout_sec: float = 40.0) -> str:
    from bitwig_core_mcp.render_audio import render_audio_to_wav

    r = render_audio_to_wav(
        track_index=track_index,
        start_beats=start_beats,
        end_beats=end_beats,
        output_path=out_name,
        overwrite=True,
        timeout_sec=timeout_sec,
    )
    d = r.get("data", r)
    if not d.get("outputFile"):
        raise RuntimeError(f"render produced no outputFile: {r}")
    return d["outputFile"]


def hf_regions(x, env, thr_frac: float = 0.15, merge_sec: float = 0.30):
    """Regions where the HPF envelope exceeds thr_frac * global max."""
    thr = float(env.max()) * thr_frac
    idx = np.where(env > thr)[0]
    regs = []
    if idx.size == 0:
        return regs
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev > merge_sec * SR:
            regs.append((start, prev))
            start = i
        prev = i
    regs.append((start, prev))
    return regs


def detect_onsets(x, env, expected_beats, bpm):
    """Onset anchor per expected beat (seconds), tolerant to ~100-200 ms latency."""
    regs = hf_regions(x, env)
    out = []
    for beat in expected_beats:
        exp = beat * 60.0 / bpm
        best = None
        best_d = 1e9
        for a, b in regs:
            t = a / SR
            d = abs(t - exp)
            if d < best_d:
                best_d = d
                best = t
        if best is None or best_d > 0.45:
            raise RuntimeError(
                f"no HF onset region near beat {beat} ({exp:.3f}s); regions="
                + str([(round(a / SR, 3), round(b / SR, 3)) for a, b in regs])
            )
        out.append(best)
    return out


def analyze_render(wav_path, bpm, note_specs):
    """note_specs: list of (label, expected_beat, f_guess)."""
    x = bf.decode(wav_path)
    env = bf.hf_envelope(x)
    expected = [b for _, b, _ in note_specs]
    onsets = detect_onsets(x, env, expected, bpm)
    results = []
    for (label, beat, f_guess), t_on in zip(note_specs, onsets):
        # analyse_note anchors on find_onset within +-80/60 ms of the grid; pass
        # the measured onset time converted to beats so the window is centred on it.
        anchor_beat = t_on * bpm / 60.0
        r = bf.analyse_note(x, env, SR, label, anchor_beat, bpm, f_guess)
        if r is None:
            continue
        r["onset_sec"] = t_on
        r["expected_beat"] = beat
        r["latency_ms"] = 1000.0 * (t_on - beat * 60.0 / bpm)
        results.append(r)
    return results


def _harm(r, k, win):
    for row in r["table"]:
        if row["k"] == k:
            return row["db_att"] if win == "att" else row["db_sus"]
    return float("nan")


def _decay_h5_h12(r):
    vals = []
    for row in r["table"]:
        if 5 <= row["k"] <= 12:
            v = row["a_to_s"]
            if isinstance(v, (int, float)) and np.isfinite(v):
                vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def _band(r, win, key):
    return r[f"bands_{win}"].get(key, float("nan"))


def summarize(r):
    return {
        "label": r["label"],
        "f0": r["f0_sustain"],
        "h2_att": _harm(r, 2, "att"),
        "h2_sus": _harm(r, 2, "sus"),
        "h3_att": _harm(r, 3, "att"),
        "h3_sus": _harm(r, 3, "sus"),
        "h4_att": _harm(r, 4, "att"),
        "h4_sus": _harm(r, 4, "sus"),
        "decay_5_12": _decay_h5_h12(r),
        "att_400_1200": _band(r, "attack", "400-1200"),
        "att_1200_3500": _band(r, "attack", "1200-3500"),
        "sus_400_1200": _band(r, "sustain", "400-1200"),
        "sus_1200_3500": _band(r, "sustain", "1200-3500"),
        "hnr_att_500_1200": r["hnr_attack"].get("500-1200", {}).get("median", float("nan")),
        "hnr_att_1200_3500": r["hnr_attack"].get("1200-3500", {}).get("median", float("nan")),
        "hnr_sus_500_1200": r["hnr_sustain"].get("500-1200", {}).get("median", float("nan")),
        "hnr_sus_1200_3500": r["hnr_sustain"].get("1200-3500", {}).get("median", float("nan")),
    }


def load_ref():
    d = json.load(open(REF_JSON))
    out = {}
    for r in d:
        out[r["label"]] = r
    return out


def _mean(a, b):
    vals = [v for v in (a, b) if isinstance(v, (int, float)) and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def score_candidate(s_c2, s_g1, ref):
    """Mean absolute dB error on H2/H3/H4 (att+sus), H5-H12 decay, and attack
    transient presence vs. the reference. Lower is better."""
    rb2 = summarize(ref["bar2 C2"]) if False else None
    # Build reference summary from raw forensics dicts (they have the same schema)
    ref_b2 = _ref_summary(ref["bar2 C2"])
    ref_b18 = _ref_summary(ref["bar18 C2"])
    ref_g1 = _ref_summary(ref["G1@26.0"])

    errs = []
    for cand, refs in ((s_c2, [ref_b2, ref_b18]), (s_g1, [ref_g1])):
        for key in ("h2_att", "h2_sus", "h3_att", "h3_sus", "h4_att", "h4_sus", "decay_5_12"):
            targets = [r[key] for r in refs if isinstance(r.get(key), (int, float)) and np.isfinite(r[key])]
            if targets and isinstance(cand.get(key), (int, float)) and np.isfinite(cand[key]):
                errs.append(abs(cand[key] - float(np.mean(targets))))
    return float(np.mean(errs)) if errs else float("nan"), errs


def _ref_summary(r):
    return {
        "h2_att": _harm(r, 2, "att"),
        "h2_sus": _harm(r, 2, "sus"),
        "h3_att": _harm(r, 3, "att"),
        "h3_sus": _harm(r, 3, "sus"),
        "h4_att": _harm(r, 4, "att"),
        "h4_sus": _harm(r, 4, "sus"),
        "decay_5_12": _decay_h5_h12(r),
        "att_400_1200": _band(r, "attack", "400-1200"),
        "att_1200_3500": _band(r, "attack", "1200-3500"),
        "sus_400_1200": _band(r, "sustain", "400-1200"),
        "sus_1200_3500": _band(r, "sustain", "1200-3500"),
        "hnr_att_500_1200": r["hnr_attack"].get("500-1200", {}).get("median", float("nan")),
        "hnr_att_1200_3500": r["hnr_attack"].get("1200-3500", {}).get("median", float("nan")),
    }


def fmt(v, nd=1):
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:+.{nd}f}"
    return "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default="", help="use an existing render instead of rendering")
    ap.add_argument("--track-index", type=int, default=-1)
    ap.add_argument("--out-name", default="bass-ab-candidate.wav")
    ap.add_argument("--bpm", type=float, default=72.0)
    ap.add_argument("--c2-beat", type=float, default=0.25)
    ap.add_argument("--g1-beat", type=float, default=2.25)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    wav = args.wav
    if not wav:
        wav = render(args.track_index, args.out_name, 0.0, 3.75)
        print(f"rendered -> {wav}")

    specs = [
        ("C2", args.c2_beat, 65.3),
        ("G1", args.g1_beat, 49.2),
    ]
    results = analyze_render(wav, args.bpm, specs)
    ref = load_ref()

    rows = [summarize(r) for r in results]
    ref_rows = {k: _ref_summary(v) for k, v in ref.items()}

    print("\n=== Candidate summary ===")
    hdr = f"{'metric':22s} {'cand C2':>9s} {'cand G1':>9s} | {'ref b2 C2':>9s} {'ref b18 C2':>9s} {'ref G1':>9s}"
    print(hdr)
    print("-" * len(hdr))
    metrics = ["h2_att", "h2_sus", "h3_att", "h3_sus", "h4_att", "h4_sus", "decay_5_12",
               "att_400_1200", "att_1200_3500", "sus_400_1200", "sus_1200_3500",
               "hnr_att_500_1200", "hnr_att_1200_3500"]
    c2 = next((s for s, r in zip(rows, results) if r["label"] == "C2"), {})
    g1 = next((s for s, r in zip(rows, results) if r["label"] == "G1"), {})
    for m in metrics:
        print(f"{m:22s} {fmt(c2.get(m)):>9s} {fmt(g1.get(m)):>9s} | "
              f"{fmt(ref_rows['bar2 C2'].get(m)):>9s} {fmt(ref_rows['bar18 C2'].get(m)):>9s} "
              f"{fmt(ref_rows['G1@26.0'].get(m)):>9s}")
    sc, errs = score_candidate(c2, g1, ref)
    print(f"\nSCORE (mean |dB| error vs ref, lower=better): {sc:.2f} dB  (n={len(errs)})")
    print(f"onset latency: C2 {results[0]['latency_ms']:+.1f} ms, G1 {results[1]['latency_ms']:+.1f} ms")

    if args.json_out:
        json.dump({"wav": wav, "results": results, "summary": rows, "ref": ref_rows, "score": sc},
                  open(args.json_out, "w"), indent=1)
        print("wrote", args.json_out)


if __name__ == "__main__":
    main()
