"""Read-only harmonic / inharmonicity forensics for a monophonic bass stem.

Decodes the stem via ffmpeg to 48 kHz mono float, isolates individual notes on
the 72 BPM grid and reports, for attack (0-60 ms) and sustain (120-350 ms):

  * f0 fit per window (zero-padded FFT + parabolic log-magnitude interpolation)
  * H1..H20: measured frequency, cents vs integer k*f0, level re H1 (dB),
    attack->sustain change (dB)
  * harmonic-to-noise ratio in 500-1200 Hz and 1200-3500 Hz (peak at k*f0 vs
    median floor between harmonics)
  * band energy % (<120, 120-400, 400-1200, 1200-3500 Hz)

Usage:
  python bass_harmonic_forensics.py --wav "3 Bass.mp3" --bpm 72 \
      --notes "bar2 C2:4.25" "bar18 C2:68.25" "A1@24.5:24.5" \
      --out /tmp/drumsmcp-dsp/analysis/bass_harmonic_forensics_v2.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import numpy as np
from scipy.signal import get_window, resample

SR = 48000
NFFT = 1 << 19  # 524288 -> ~0.09 Hz bin at 48k
H_MAX = 20


def decode(path: str) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR),
        "-f", "f32le", "-",
    ]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


def envelope(x: np.ndarray, sr: int = SR, smooth_ms: float = 4.0) -> np.ndarray:
    """Broadband amplitude envelope via analytic signal on a lightly HPF'd copy."""
    n = max(1, int(smooth_ms * 1e-3 * sr))
    k = np.hanning(n)
    k /= k.sum()
    from scipy.signal import hilbert
    env = np.abs(hilbert(x))
    return np.convolve(env, k, mode="same")


def hf_envelope(x: np.ndarray, sr: int = SR, smooth_ms: float = 3.0) -> np.ndarray:
    """High-passed (>400 Hz) envelope: tracks the pluck transient, immune to a
    previous low note's decaying fundamental."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, 400.0, btype="high", fs=sr, output="sos")
    hp = sosfiltfilt(sos, x)
    n = max(1, int(smooth_ms * 1e-3 * sr))
    k = np.hanning(n)
    k /= k.sum()
    e = np.abs(hp)
    return np.convolve(e, k, mode="same")


def find_onset(x: np.ndarray, env: np.ndarray, t_grid: float, sr: int = SR):
    """Onset from the high-passed envelope: first crossing of 15% of the local
    peak inside [grid-80 ms, grid+60 ms]."""
    lo = int(max(0, (t_grid - 0.080) * sr))
    hi = int(min(len(x), (t_grid + 0.060) * sr))
    seg = env[lo:hi]
    if seg.size == 0:
        return int(t_grid * sr)
    pk = float(seg.max())
    if pk <= 0:
        return int(t_grid * sr)
    idx = np.argmax(seg > 0.15 * pk)
    return lo + int(idx)


def spec(seg: np.ndarray, nfft: int = NFFT):
    w = seg - seg.mean()
    S = np.abs(np.fft.rfft(w * get_window("hann", len(w)), nfft))
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    return f, S


def interp_peak(f: np.ndarray, mag: np.ndarray, f_lo: float, f_hi: float):
    """Parabolic (log-magnitude) interpolation of the max peak in [f_lo, f_hi]."""
    i0 = max(0, np.searchsorted(f, f_lo) - 1)
    i1 = min(len(mag), np.searchsorted(f, f_hi) + 2)
    if i1 <= i0 + 2:
        return None, None
    sub = mag[i0:i1]
    k = int(np.argmax(sub))
    if k <= 0 or k >= len(sub) - 1:
        return float(f[i0 + k]), float(sub[k])
    lm = np.log(sub + 1e-20)
    a, b, c = lm[k - 1], lm[k], lm[k + 1]
    denom = a - 2 * b + c
    delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    df = f[1] - f[0]
    fpk = f[i0 + k] + delta * df
    mpk = float(np.exp(b - 0.25 * (a - c) * delta))
    return float(fpk), mpk


def _dtft_mag(seg: np.ndarray, freqs: np.ndarray, chunk: int = 512) -> np.ndarray:
    n = len(seg)
    w = get_window("hann", n)
    y = (seg - seg.mean()) * w
    t = np.arange(n) / SR
    out = np.empty(len(freqs), dtype=np.float64)
    for c0 in range(0, len(freqs), chunk):
        g = freqs[c0:c0 + chunk]
        E = np.exp(-2j * np.pi * np.outer(g, t))
        out[c0:c0 + chunk] = np.abs(E @ y)
    return out


def fine_f0_harmonic(seg: np.ndarray, f_guess: float, span: float = 0.06,
                     step_hz: float = 0.01, n_harm: int = 4) -> float:
    """Harmonic-sum f0: maximizes sum_k |X(k*f)| for k=1..n_harm.

    Robust when the 2nd harmonic is as loud as (or louder than) the fundamental,
    which is the common case in this bass stem."""
    lo = f_guess * (1.0 - span)
    hi = f_guess * (1.0 + span)
    grid = np.arange(lo, hi, step_hz)
    total = np.zeros(len(grid), dtype=np.float64)
    for k in range(1, n_harm + 1):
        total += _dtft_mag(seg, k * grid)
    return float(grid[int(np.argmax(total))])


def fine_f0(seg: np.ndarray, f_guess: float, span: float = 0.06,
            step_hz: float = 0.01) -> float:
    """Hann-windowed DTFT peak scan (Goertzel-style) around f_guess.

    Unbiased for short windows (no coarse-bin peak picking) provided the guess
    is within `span` of the true fundamental."""
    n = len(seg)
    w = get_window("hann", n)
    y = (seg - seg.mean()) * w
    t = np.arange(n) / SR
    lo = f_guess * (1.0 - span)
    hi = f_guess * (1.0 + span)
    grid = np.arange(lo, hi, step_hz)
    # chunk to keep memory bounded
    best_f, best_m = f_guess, -1.0
    for c0 in range(0, len(grid), 512):
        g = grid[c0:c0 + 512]
        E = np.exp(-2j * np.pi * np.outer(g, t))
        m = np.abs(E @ y)
        k = int(np.argmax(m))
        if m[k] > best_m:
            best_m = float(m[k])
            best_f = float(g[k])
    return best_f


def median_floor(f: np.ndarray, mag: np.ndarray, f_lo: float, f_hi: float,
                 harmonic_positions: list[float]):
    """Median magnitude between harmonic peaks (exclude +-2 Hz around each)."""
    i0 = int(np.searchsorted(f, f_lo))
    i1 = int(np.searchsorted(f, f_hi))
    mask = np.ones(i1 - i0, dtype=bool)
    for h in harmonic_positions:
        d0 = max(0, int(np.searchsorted(f, h - 2.0)) - i0)
        d1 = min(i1 - i0, int(np.searchsorted(f, h + 2.0)) - i0)
        mask[d0:d1] = False
    vals = mag[i0:i1][mask]
    if vals.size == 0:
        return float("nan")
    return float(np.median(vals))


def band_pct(f: np.ndarray, mag: np.ndarray, edges):
    p = mag ** 2
    tot = float(p[f <= 3500].sum()) + 1e-30
    out = {}
    for a, b in edges:
        m = (f >= a) & (f < b)
        out[f"{a}-{b}"] = 100.0 * float(p[m].sum()) / tot
    return out


def analyse_note(x, env, sr, label, beat, bpm, f_guess):
    t_grid = beat * 60.0 / bpm
    i0 = find_onset(x, env, t_grid, sr)
    n_att = int(0.060 * sr)
    n_sus0 = int(0.120 * sr)
    n_sus1 = int(0.350 * sr)
    att = x[i0:i0 + n_att]
    sus = x[i0 + n_sus0:i0 + n_sus1]
    if len(att) < 128 or len(sus) < 128:
        return None
    # Sustain window is long and clean: use it as the harmonic-grid reference.
    # The 60 ms attack window can mis-place the fundamental peak on a plucked
    # transient, so we report its standalone estimate separately.
    f0a_win = fine_f0_harmonic(att, f_guess)
    f0s = fine_f0_harmonic(sus, f_guess)
    f0a = f0s
    f, A = spec(att)
    _, S = spec(sus)

    def build(mag, f0):
        rows = {}
        for k in range(1, H_MAX + 1):
            fk = k * f0
            fp, mp = interp_peak(f, mag, fk * 0.985, fk * 1.015)
            if fp is None:
                continue
            # local noise floor: median between adjacent harmonics, peak excluded
            flo, fhi = fk - 0.4 * f0, fk + 0.4 * f0
            m = (f >= flo) & (f <= fhi) & (np.abs(f - fk) > 2.0)
            floor = float(np.median(mag[m])) if m.any() else 0.0
            snr = 20.0 * np.log10((mp + 1e-20) / (floor + 1e-20)) if mp else 0.0
            cents = 1200.0 * np.log2(fp / fk) if fp > 0 else float("nan")
            rows[k] = {"f": fp, "db": 20.0 * np.log10(mp + 1e-20), "cents": cents, "snr": snr}
        return rows

    ha = build(A, f0a)
    hs = build(S, f0s)
    ref_a = ha.get(1, {}).get("db", 0.0)
    ref_s = hs.get(1, {}).get("db", 0.0)

    table = []
    for k in range(1, H_MAX + 1):
        ra, rs = ha.get(k), hs.get(k)
        if not ra:
            continue
        la = ra["db"] - ref_a
        ls = rs["db"] - ref_s if rs else float("nan")
        table.append({
            "k": k,
            "f_att": ra["f"],
            "cents_att": ra["cents"],
            "db_att": la,
            "snr_att": ra["snr"],
            "f_sus": rs["f"] if rs else float("nan"),
            "cents_sus": rs["cents"] if rs else float("nan"),
            "db_sus": ls,
            "snr_sus": rs["snr"] if rs else float("nan"),
            "a_to_s": ls - la if rs else float("nan"),
        })

    def hnr(mag, f0):
        out = {}
        for lo, hi in ((500.0, 1200.0), (1200.0, 3500.0)):
            k0 = int(np.ceil(lo / f0))
            k1 = int(np.floor(hi / f0))
            pos = [k * f0 for k in range(k0, k1 + 1)]
            floor = median_floor(f, mag, lo, hi, pos)
            peaks = []
            for k, p in enumerate(pos, k0):
                fp, mp = interp_peak(f, mag, p * 0.990, p * 1.010)
                if fp is not None and mp:
                    peaks.append(20.0 * np.log10(mp + 1e-20))
            if not peaks:
                out[f"{int(lo)}-{int(hi)}"] = {"median": float("nan"), "n": 0, "n_gt10": 0, "floor_db": float("nan")}
                continue
            fl_db = 20.0 * np.log10(floor + 1e-20)
            dbs = np.array(peaks) - fl_db
            out[f"{int(lo)}-{int(hi)}"] = {
                "median": float(np.median(dbs)),
                "n": int(len(dbs)),
                "n_gt10": int((dbs > 10).sum()),
                "floor_db": float(fl_db),
            }
        return out

    edges = [(20, 120), (120, 400), (400, 1200), (1200, 3500)]
    return {
        "label": label,
        "beat": beat,
        "t_grid": t_grid,
        "onset_sec": i0 / sr,
        "onset_offset_ms": 1000.0 * (i0 / sr - t_grid),
        "f0_attack": f0a_win,
        "f0_sustain": f0s,
        "f0_grid": f0a,
        "f0_attack_window_cents": 1200.0 * np.log2(f0a_win / f0s),
        "f0_drift_cents": 1200.0 * np.log2(f0s / f0a),
        "table": table,
        "hnr_attack": hnr(A, f0a),
        "hnr_sustain": hnr(S, f0s),
        "bands_attack": band_pct(f, A, edges),
        "bands_sustain": band_pct(f, S, edges),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--bpm", type=float, default=72.0)
    ap.add_argument(
        "--notes", nargs="+", required=True,
        help="label:beat:f_guess  e.g. bar2-C2:4.25:65.3",
    )
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    x = decode(args.wav)
    env = hf_envelope(x)
    results = []
    for spec_s in args.notes:
        label, beat_s, f_s = spec_s.split(":")
        r = analyse_note(x, env, SR, label, float(beat_s), args.bpm, float(f_s))
        if r is not None:
            results.append(r)

    for r in results:
        print(f"\n=== {r['label']}  (beat {r['beat']}, grid {r['t_grid']:.3f} s, "
              f"onset {r['onset_sec']:.3f} s, offset {r['onset_offset_ms']:+.1f} ms) ===")
        print(f"f0 sustain(grid)={r['f0_sustain']:.2f} Hz  "
              f"attack-window={r['f0_attack']:.2f} Hz ({r['f0_attack_window_cents']:+.1f} cents)")
        print(f"{'k':>3s} {'f_att':>9s} {'centsA':>7s} {'dB_A':>7s} {'snrA':>6s} | "
              f"{'f_sus':>9s} {'centsS':>7s} {'dB_S':>7s} {'snrS':>6s} | {'A->S':>6s}")
        for row in r["table"]:
            print(f"{row['k']:3d} {row['f_att']:9.2f} {row['cents_att']:+7.1f} {row['db_att']:+7.1f} {row['snr_att']:6.1f} | "
                  f"{row['f_sus']:9.2f} {row['cents_sus']:+7.1f} {row['db_sus']:+7.1f} {row['snr_sus']:6.1f} | {row['a_to_s']:+6.1f}")
        for w in ("attack", "sustain"):
            print(f"HNR {w}: " + "  ".join(
                f"{band}: med={v['median']:.1f} dB (n={v['n']}, >10dB={v['n_gt10']}, floor={v['floor_db']:.1f})"
                for band, v in r[f"hnr_{w}"].items()))
            print(f"bands {w}: " + "  ".join(
                f"{k}={v:.2f}%" for k, v in r[f"bands_{w}"].items()))

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=1)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
