#!/usr/bin/env python3
"""Transcribe the bass stem (3 Bass.mp3) onto a 16th-note grid at 72 BPM.

The source is a low-register electric bass (E1/F1/G1/A1/C2/D2) whose 2nd
harmonic is often louder than the fundamental, so pitch detection uses a
harmonic-comb scorer plus an odd-harmonic octave check (a lower octave is
preferred when its 3rd harmonic is present). Note onsets come from librosa's
onset detector (the riff is re-plucked on almost every 16th) quantized to the
grid, and note length comes from the Hilbert amplitude envelope so held notes
stay long.

Usage:
    drum-mcp/.venv/bin/python drum-mcp/scripts/bass_transcribe.py \
        [--source "/home/john/Downloads/3 Bass.mp3"] \
        [--out /tmp/drumsmcp-dsp/bass_notes.json] \
        [--beat-offset 0.25] [--end-beat 208]
"""
from __future__ import annotations

import argparse
import json
import subprocess

import librosa
import numpy as np
from scipy.signal import butter, filtfilt, hilbert

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(midi: int) -> str:
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def midi_to_hz(midi: int) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def decode(path: str, sr: int = 48000) -> np.ndarray:
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(p.stdout, dtype=np.float32)


def comb_score(F: np.ndarray, freqs: np.ndarray, f0: float) -> float:
    weights = [1.0, 0.9, 0.8, 0.7, 0.6]
    score = 0.0
    for h, w in enumerate(weights, start=1):
        fq = f0 * h
        if fq > 650:
            break
        i0 = np.searchsorted(freqs, fq * 0.988)
        i1 = np.searchsorted(freqs, fq * 1.012)
        if i1 <= i0:
            i1 = i0 + 1
        score += w * (F[i0:i1].max() if i0 < len(F) else 0.0)
    return score


def peak_at(F: np.ndarray, freqs: np.ndarray, fq: float, tol: float = 0.012) -> float:
    i0 = np.searchsorted(freqs, fq * (1 - tol))
    i1 = np.searchsorted(freqs, fq * (1 + tol))
    if i1 <= i0:
        i1 = i0 + 1
    return float(F[i0:i1].max() if i0 < len(F) else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/home/john/Downloads/3 Bass.mp3")
    ap.add_argument("--out", default="/tmp/drumsmcp-dsp/bass_notes.json")
    ap.add_argument("--beat-offset", type=float, default=0.25)
    ap.add_argument("--end-beat", type=float, default=208.0)
    ap.add_argument("--bpm", type=float, default=72.0)
    ap.add_argument("--onset-delta", type=float, default=0.07)
    args = ap.parse_args()

    sr = 48000
    x = decode(args.source, sr)
    env = np.abs(hilbert(x))
    b, a = butter(2, 25 / (sr / 2))
    env = filtfilt(b, a, env)
    # filtfilt can undershoot slightly negative in silence; clamp so log10 stays finite.
    env = np.maximum(env, 0.0)

    cands = list(range(28, 50))  # E1..D3
    allowed = {0, 2, 4, 5, 7, 9}  # C D E F G A (observed scale degrees)

    def snap_pc(m: int) -> int:
        if m % 12 in allowed:
            return m
        best = None
        for c in range(m - 3, m + 4):
            if c % 12 in allowed:
                d = abs(c - m)
                if best is None or d < best[0]:
                    best = (d, c)
        return best[1]

    def pitch_at(t0: float) -> int:
        s = int((t0 + 0.02) * sr)
        e = int((t0 + 0.17) * sr)
        seg = x[s:e] * np.hanning(e - s)
        n = 1 << 18
        F = np.abs(np.fft.rfft(seg, n))
        f = np.fft.rfftfreq(n, 1 / sr)
        m = (f >= 30) & (f <= 650)
        fm, Fm = f[m], F[m]
        mid = max(cands, key=lambda mm: comb_score(Fm, fm, midi_to_hz(mm)))
        mx = Fm.max() + 1e-12
        low = mid - 12
        if low >= 28 and low in cands and peak_at(Fm, fm, midi_to_hz(low) * 3) >= 0.08 * mx:
            mid = low
        return mid

    def envdb(t0: float, dur: float) -> float:
        s = max(0, int(t0 * sr))
        e = min(len(env), int((t0 + dur) * sr))
        if e <= s:
            return -120.0
        mean = float(env[s:e].mean())
        if not np.isfinite(mean) or mean <= 0.0:
            return -120.0
        return 20 * np.log10(mean + 1e-12)

    step_beats = 0.25
    sec_per_beat = 60.0 / args.bpm

    # Per-16th frame level, attack strength (peak envelope rise vs pre-attack
    # minimum), and pitch. A new note is emitted on a pitch change or on a
    # strong attack; weak same-pitch swells keep the previous note held so the
    # part stays legato instead of machine-gunning every 16th.
    frames = []
    k = 0
    while True:
        beat = round(args.beat_offset + step_beats * k, 4)
        if beat >= args.end_beat:
            break
        t0 = beat * sec_per_beat
        if (t0 + 0.28) * sr > len(x):
            break
        lvl = envdb(t0 + 0.02, 0.16)
        pre = min(envdb(t0 - 0.10 + i * 0.01, 0.02) for i in range(0, 9))
        post = max(envdb(t0 + i * 0.01, 0.03) for i in range(0, 7))
        frames.append(
            {
                "beat": beat,
                "lvl": round(lvl, 2),
                "att": round(post - pre, 2),
                "mid": pitch_at(t0),
            }
        )
        k += 1

    out = []
    cur = None
    prev_hold_beat = None
    for fr in frames:
        beat = fr["beat"]
        # Close a note when a rest (inactive frame) breaks continuity
        if cur is not None and beat - cur["end"] > 1e-6:
            out.append(cur)
            cur = None
            prev_hold_beat = None
        if fr["lvl"] <= -33.0:
            continue
        key = snap_pc(fr["mid"])
        if cur is not None and key % 12 == cur["key"] % 12:
            # Same pitch class: fold to the held octave unless the bass
            # genuinely jumps an octave after a gap.
            if prev_hold_beat is not None and beat - prev_hold_beat <= 0.26:
                key = cur["key"]
        threshold = 2.0 if beat < 20.0 else 3.0
        new = cur is None or key != cur["key"] or fr["att"] >= threshold
        if new:
            if cur is not None:
                cur["end"] = beat
                out.append(cur)
            cur = {
                "key": key,
                "start": beat,
                "end": round(beat + step_beats, 4),
                "lvls": [fr["lvl"]],
            }
        else:
            cur["end"] = round(beat + step_beats, 4)
            cur["lvls"].append(fr["lvl"])
        prev_hold_beat = beat
    if cur is not None:
        out.append(cur)

    notes = []
    for n in out:
        lvl = float(np.mean(n["lvls"]))
        vel = max(0.18, min(0.95, (lvl + 36) / 20.5))
        dur = round(n["end"] - n["start"], 4)
        if dur <= 0:
            continue
        notes.append(
            {
                "key": n["key"],
                "startBeats": n["start"],
                "durationBeats": dur,
                "velocity": round(vel, 3),
                "note": note_name(n["key"]),
                "lvl": round(lvl, 1),
            }
        )

    # Drop ultra-quiet octave-up ghosts that continue the same pitch class right
    # after a decaying note (e.g. a faint H2 artifact in a release tail).
    filtered = []
    for n in notes:
        if filtered:
            prev = filtered[-1]
            same_pc = n["key"] % 12 == prev["key"] % 12
            octave_up = same_pc and n["key"] == prev["key"] + 12
            recent = n["startBeats"] - (prev["startBeats"] + prev["durationBeats"]) <= 0.75
            if octave_up and n["velocity"] <= 0.25 and recent:
                continue
        filtered.append(n)
    out = filtered

    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    counts = {}
    for n in out:
        counts[n["note"]] = counts.get(n["note"], 0) + 1
    print(f"Wrote {len(out)} notes to {args.out}")
    print("pitch counts:", counts)
    print("beat range:", out[0]["startBeats"], "->", out[-1]["startBeats"] + out[-1]["durationBeats"])
    w = [n for n in out if 20 <= n["startBeats"] < 36]
    print("notes in 20..36:", len(w))


if __name__ == "__main__":
    main()
