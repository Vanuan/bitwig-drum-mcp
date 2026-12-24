#!/usr/bin/env python3
"""Render candidate + reference bass ranges and compare them with the forensics.

Renders (soloed) track 20 (`Bass AB Winner`) and track 5 (`3 Bass`) over two
ranges, then reports:
  * whole-range RMS (dB) and the bar2-vs-riff level delta for both;
  * per-note harmonic forensics (bass_harmonic_forensics) on the requested notes:
    attack/sustain H1..H12, bands, HNR, H5-H12 decay.

Notes are given as absolute beats; times inside a render are relative to
start_beats and the onset is detected on the 400 Hz HPF envelope (capture
latency is ~100-130 ms).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/john/projects/music/bitwig/bitwig-core-mcp/src")

import bass_harmonic_forensics as bf  # noqa: E402

SR = bf.SR
BPM = 72.0


def render(track_index: int, start: float, end: float, out_name: str) -> str:
    from bitwig_core_mcp.render_audio import render_audio_to_wav

    r = render_audio_to_wav(track_index=track_index, start_beats=start, end_beats=end,
                            output_path=out_name, overwrite=True, timeout_sec=60.0)
    d = r.get("data", r)
    return d["outputFile"]


def rms_db(path: str) -> float:
    x, sr = sf.read(path, always_2d=True)
    m = x.mean(axis=1)
    return float(20 * np.log10(np.sqrt(np.mean(m ** 2)) + 1e-12))


def detect_onset_wide(env, t_exp: float, before: float = 0.12, after: float = 0.45) -> float:
    a = max(0, int((t_exp - before) * SR))
    b = min(len(env), int((t_exp + after) * SR))
    seg = env[a:b]
    if seg.size == 0:
        return t_exp
    pk = float(seg.max())
    if pk <= 0:
        return t_exp
    idx = int(np.argmax(seg > 0.15 * pk))
    return (a + idx) / SR


def render_latency(env, first_note_beats: float, start_beats: float,
                   max_latency: float = 1.2) -> float:
    """Capture latency from the first note in the render (HPF envelope crossing)."""
    t0 = (first_note_beats - start_beats) * 60.0 / BPM
    a = max(0, int((t0 - 0.08) * SR))
    b = min(len(env), int((t0 + max_latency) * SR))
    seg = env[a:b]
    if seg.size == 0 or seg.max() <= 0:
        return 0.0
    idx = int(np.argmax(seg > 0.15 * float(seg.max())))
    return (a + idx) / SR - t0


def analyze_notes(wav: str, start_beats: float, notes, after: float = 1.0):
    """Onset = first HF-envelope crossing of 15% of the window max, searching
    from just before the expected note time (latency-independent)."""
    x = bf.decode(wav)
    env = bf.hf_envelope(x)
    out = []
    for label, beat, f_guess in notes:
        t_exp = (beat - start_beats) * 60.0 / BPM
        a = max(0, int((t_exp - 0.25) * SR))
        b = min(len(env), int((t_exp + after) * SR))
        seg = env[a:b]
        pk = float(seg.max()) if seg.size else 0.0
        if seg.size and pk > 0:
            t_on = (a + int(np.argmax(seg > 0.15 * pk))) / SR
        else:
            t_on = t_exp
        anchor_beat = t_on * BPM / 60.0
        r = bf.analyse_note(x, env, SR, label, anchor_beat, BPM, f_guess)
        if r is None:
            continue
        r["onset_sec_in_render"] = t_on
        r["expected_sec_in_render"] = t_exp
        r["latency_ms"] = 1000.0 * (t_on - t_exp)
        out.append(r)
    return out


def harm(r, k, win):
    for row in r["table"]:
        if row["k"] == k:
            return row["db_att"] if win == "att" else row["db_sus"]
    return float("nan")


def decay(r, k0=5, k1=12):
    vals = [row["a_to_s"] for row in r["table"] if k0 <= row["k"] <= k1]
    vals = [v for v in vals if isinstance(v, (int, float)) and np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def print_note(r, tag):
    print(f"  [{tag}] {r['label']}  f0={r['f0_sustain']:.2f} Hz  onset {r['onset_sec_in_render']:.3f}s (lat {r['latency_ms']:+.0f} ms)")
    print(f"       H2 a/s {harm(r,2,'att'):+5.1f}/{harm(r,2,'sus'):+5.1f}   H3 a/s {harm(r,3,'att'):+5.1f}/{harm(r,3,'sus'):+5.1f}   "
          f"H4 a/s {harm(r,4,'att'):+5.1f}/{harm(r,4,'sus'):+5.1f}   decay H5-12 {decay(r):+5.1f}")
    b = r["bands_attack"]; s = r["bands_sustain"]
    print(f"       att 400-1200 {b.get('400-1200',0):.2f}%  1200-3500 {b.get('1200-3500',0):.2f}% | "
          f"sus 400-1200 {s.get('400-1200',0):.2f}%  1200-3500 {s.get('1200-3500',0):.2f}% | "
          f"HNR att {r['hnr_attack'].get('500-1200',{}).get('median',float('nan')):.1f}/"
          f"{r['hnr_attack'].get('1200-3500',{}).get('median',float('nan')):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-track", type=int, default=20)
    ap.add_argument("--ref-track", type=int, default=5)
    ap.add_argument("--bar2", default="4:8")
    ap.add_argument("--riff", default="20:36")
    ap.add_argument("--bar2-note", default="C2:4.25:65.3")
    ap.add_argument("--riff-note", default="G1:26.0:49.2")
    ap.add_argument("--bar2-first", type=float, default=4.25, help="first note beat in the bar2 render")
    ap.add_argument("--riff-first", type=float, default=20.25, help="first note beat in the riff render")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--reuse-ref", action="store_true", help="render only the candidate; reuse cached ref WAVs")
    args = ap.parse_args()

    b0, b1 = [float(v) for v in args.bar2.split(":")]
    r0, r1 = [float(v) for v in args.riff.split(":")]
    base = "/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp"
    files = {
        "cand_bar2": "bass-ab-bar2.wav", "ref_bar2": "bass-ref-bar2.wav",
        "cand_riff": "bass-ab-riff.wav", "ref_riff": "bass-ref-riff.wav",
    }
    if not args.no_render:
        files["cand_bar2"] = render(args.cand_track, b0, b1, files["cand_bar2"]).split("/")[-1]
        if not args.reuse_ref:
            files["ref_bar2"] = render(args.ref_track, b0, b1, files["ref_bar2"]).split("/")[-1]
        files["cand_riff"] = render(args.cand_track, r0, r1, files["cand_riff"]).split("/")[-1]
        if not args.reuse_ref:
            files["ref_riff"] = render(args.ref_track, r0, r1, files["ref_riff"]).split("/")[-1]
    paths = {k: os.path.join(base, v) for k, v in files.items()}
    rms = {k: rms_db(p) for k, p in paths.items()}
    print("RMS (dB):")
    for k in ("cand_bar2", "ref_bar2", "cand_riff", "ref_riff"):
        print(f"  {k:10s} {rms[k]:7.2f} dB")
    print(f"  bar2-riff delta: cand {rms['cand_bar2']-rms['cand_riff']:+.2f} dB   ref {rms['ref_bar2']-rms['ref_riff']:+.2f} dB")
    print(f"  riff level diff (cand-ref): {rms['cand_riff']-rms['ref_riff']:+.2f} dB")

    def parse_note(s):
        label, beat, fg = s.split(":")
        return (label, float(beat), float(fg))

    for tag, wav, start, note in (
        ("CAND bar2", paths["cand_bar2"], b0, parse_note(args.bar2_note)),
        ("REF  bar2", paths["ref_bar2"], b0, parse_note(args.bar2_note)),
        ("CAND riff", paths["cand_riff"], r0, parse_note(args.riff_note)),
        ("REF  riff", paths["ref_riff"], r0, parse_note(args.riff_note)),
    ):
        try:
            res = analyze_notes(wav, start, [note])
            for r in res:
                print_note(r, tag)
        except Exception as e:
            print(f"  [{tag}] analyze failed: {type(e).__name__}: {e}")

    if args.json_out:
        json.dump({"rms": rms, "files": files}, open(args.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
