"""Pitch-track + transient texture check for the bass forensics pass (read-only).

Sliding Hann-windowed DTFT around the fundamental (fine_f0) to see whether the
attack pitch scoop is real, plus a short-time band-energy / spectral-flatness
probe to look for a pick/pluck broadband transient.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.signal import get_window

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bass_harmonic_forensics as bf


def track(x, i0, f_guess, sr=bf.SR):
    out = []
    for t_ms in range(-10, 311, 10):
        a = i0 + int(t_ms * 1e-3 * sr)
        b = a + int(0.060 * sr)
        if a < 0 or b > len(x):
            continue
        seg = x[a:b]
        f = bf.fine_f0(seg, f_guess, span=0.10, step_hz=0.05)
        out.append((t_ms, f))
    return out


def hf_measure(x, i0, sr=bf.SR):
    """Short-time 500-4000 Hz energy (dB re full-band env) and spectral flatness."""
    n = int(0.020 * sr)
    rows = []
    for t_ms in range(0, 200, 10):
        a = i0 + int(t_ms * 1e-3 * sr)
        seg = x[a:a + n]
        if len(seg) < n:
            break
        w = get_window("hann", n)
        S = np.abs(np.fft.rfft(seg * w))
        f = np.fft.rfftfreq(n, 1.0 / sr)
        band = (f >= 500) & (f <= 4000)
        pb = S[band]
        flat = float(np.exp(np.mean(np.log(pb + 1e-20))) / (np.mean(pb) + 1e-20))
        hf_db = 20 * np.log10(np.sqrt(np.mean(seg * seg)) + 1e-12)
        rows.append((t_ms, hf_db, flat))
    return rows


def main():
    x = bf.decode("/home/john/Downloads/3 Bass.mp3")
    env = bf.envelope(x)
    for label, beat, fg in (
        ("bar2 C2", 4.25, 65.3),
        ("bar18 C2", 68.25, 65.3),
        ("A1@24.5", 24.5, 55.0),
    ):
        t_grid = beat * 60.0 / 72.0
        i0 = bf.find_onset(x, env, t_grid)
        print(f"\n=== {label} onset {i0 / bf.SR:.3f}s ===")
        tr = track(x, i0, fg)
        print("pitch track (ms -> Hz):")
        for t_ms, f in tr:
            print(f"  {t_ms:4d} ms  {f:7.2f} Hz")
        print("windowed RMS dB / 500-4000Hz flatness:")
        for t_ms, db, flat in hf_measure(x, i0):
            print(f"  {t_ms:4d} ms  rms={db:6.1f} dB  flat={flat:.3f}")


if __name__ == "__main__":
    main()
