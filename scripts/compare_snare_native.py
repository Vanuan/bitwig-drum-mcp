#!/usr/bin/env python3
"""Compare a captured snare hit against the acoustic-snare reference.

Usage:
  compare_snare_native.py --capture /tmp/cap_pad57.npy [--ref acoustic-snare.wav]

Accepts a stereo float32 capture (.npy) or a WAV. Aligns the first hit's onset
to the reference onset and compares:
  - overall level / centroid / stereo / spectral band percentages
  - time-resolved RMS per band (tonal <400 Hz, mid, wires >3 kHz)
  - tonal spectral peaks
  - band envelopes and envelope correlation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


DEFAULT_REF = "/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp/acoustic-snare.wav"
BANDS = [(0, 150), (150, 400), (400, 1000), (1000, 3000), (3000, 8000), (8000, 24000)]
TIMES = [0, 20, 40, 60, 80, 100, 120, 160, 200]


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    p = Path(path)
    if p.suffix.lower() == ".npy":
        x = np.load(p)
        sr = 48000
        if x.ndim == 1:
            x = np.stack([x, x], axis=1)
        return x.astype(np.float64), sr
    x, sr = sf.read(str(p), always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    return x.astype(np.float64), int(sr)


def find_onset(x: np.ndarray, sr: int, thr_frac: float = 0.05) -> int:
    m = x.mean(axis=1)
    blk = max(1, int(sr * 0.001))
    env = np.array([np.abs(m[i:i + blk]).max() for i in range(0, len(m) - blk, blk)])
    if env.size == 0 or env.max() <= 0:
        return 0
    thr = env.max() * thr_frac
    for i, v in enumerate(env):
        if v > thr:
            return int(max(0, (i - 2) * blk))
    return 0


def band_rms(sig: np.ndarray, sr: int, lo: float, hi: float) -> float:
    n = len(sig)
    if n < 8:
        return 0.0
    f = np.fft.rfftfreq(n, 1.0 / sr)
    Y = np.fft.rfft(sig)
    Y[(f < lo) | (f >= hi)] = 0.0
    y = np.fft.irfft(Y, n)
    return float(np.sqrt(np.mean(y ** 2)))


def band_pct(m: np.ndarray, sr: int) -> dict[str, float]:
    n = len(m)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    Y = np.abs(np.fft.rfft(m * np.hanning(n))) ** 2
    tot = Y.sum() + 1e-18
    return {f"{lo}-{hi}": 100.0 * float(Y[(f >= lo) & (f < hi)].sum() / tot) for lo, hi in BANDS}


def stats(x: np.ndarray, sr: int, label: str, max_ms: float = 300.0) -> dict:
    n = min(len(x), int(sr * max_ms / 1000.0))
    y = x[:n]
    m = y.mean(axis=1)
    # Energy-based band percentages (avoids Hanning-on-tail artifacts).
    _rms = {f"{lo}-{hi}": band_rms(m, sr, lo, hi) for lo, hi in BANDS}
    _tot = sum(v * v for v in _rms.values()) + 1e-18
    bands = {k: 100.0 * (v * v) / _tot for k, v in _rms.items()}
    # Centroid from a 300 ms analysis window (signal energy lives in the first ~200 ms).
    mc = m[: int(sr * 0.30)]
    f = np.fft.rfftfreq(len(mc), 1.0 / sr)
    Y = np.abs(np.fft.rfft(mc * np.hanning(len(mc)))) ** 2
    tot = Y.sum() + 1e-18
    centroid = float((f * Y).sum() / tot)
    corr = float(np.corrcoef(y[:, 0], y[:, 1])[0, 1]) if y.shape[1] == 2 and y[:, 0].std() > 0 else float("nan")
    side = (y[:, 0] - y[:, 1]) / 2
    mid = (y[:, 0] + y[:, 1]) / 2
    sm = 20 * np.log10((np.sqrt((side ** 2).mean()) + 1e-12) / (np.sqrt((mid ** 2).mean()) + 1e-12))
    return {
        "label": label,
        "peak": float(np.abs(y).max()),
        "rms": float(np.sqrt((m ** 2).mean())),
        "centroid": centroid,
        "bands": bands,
        "corr": corr,
        "sideMid": float(sm),
        "mono": m,
        "stereo": y,
    }


def time_table(x: np.ndarray, sr: int, label: str) -> np.ndarray:
    m = x.mean(axis=1)
    rows = []
    for t0 in TIMES:
        a = int(sr * t0 / 1000.0)
        b = min(len(m), a + int(sr * 0.020))
        if b - a < 16:
            rows.append([0.0] * len(BANDS))
            continue
        seg = m[a:b]
        rows.append([band_rms(seg, sr, lo, hi) for lo, hi in BANDS])
    return np.array(rows)


def tonal_peaks(x: np.ndarray, sr: int, label: str) -> list[tuple[float, float]]:
    """Top tonal peaks with sub-bin frequency interpolation.

    A 0.12 s window without zero-padding gives 8.3 Hz bins; a 164 Hz shell tone
    would land between bins 19 and 20 and be reported as either 158 Hz or 167 Hz
    (nearly a semitone apart) purely from bin quantisation. Zero-pad to a long
    FFT and interpolate the log-magnitude peak so reported Hz are accurate to a
    fraction of a Hz.
    """
    from scipy.signal import find_peaks

    m = x.mean(axis=1)[: int(sr * 0.12)]
    n = len(m)
    nfft = 1 << 18
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    Y = np.abs(np.fft.rfft(m * np.hanning(n), nfft)) ** 2
    Ys = np.convolve(Y, np.ones(9) / 9, "same")
    pks, _ = find_peaks(Ys, prominence=Ys.max() * 0.01, distance=40)
    top = sorted(pks, key=lambda i: Ys[i], reverse=True)[:8]
    out = []
    for i in top:
        if 0 < i < len(Ys) - 1:
            a0, a1, a2 = (np.log(Ys[i - 1] + 1e-18), np.log(Ys[i] + 1e-18), np.log(Ys[i + 1] + 1e-18))
            denom = a0 - 2 * a1 + a2
            delta = 0.5 * (a0 - a2) / denom if abs(denom) > 1e-12 else 0.0
            freq = f[i] + float(np.clip(delta, -1.0, 1.0)) * (f[1] - f[0])
        else:
            freq = f[i]
        out.append((float(freq), float(10 * np.log10((Ys[i] + 1e-18) / Ys.max()))))
    return out


def env_match(ref_m: np.ndarray, cap_m: np.ndarray, sr: int, max_ms: float = 250.0) -> tuple[float, float]:
    from scipy.signal import hilbert

    n = int(sr * max_ms / 1000.0)
    a = np.abs(hilbert(ref_m[:n]))
    b = np.abs(hilbert(cap_m[:n]))
    if len(b) < n:
        b = np.pad(b, (0, n - len(b)))
    k = max(1, int(sr * 0.005))
    a = np.convolve(a, np.ones(k) / k, "same")
    b = np.convolve(b, np.ones(k) / k, "same")
    a /= a.max() + 1e-18
    b /= b.max() + 1e-18
    s = int(sr * 0.003)
    corr = float(np.corrcoef(a[s:], b[s:])[0, 1])
    mae = float(np.mean(np.abs(a[s:] - b[s:])))
    return corr, mae


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--onset-ms", type=float, default=None)
    ap.add_argument("--no-tail", action="store_true")
    args = ap.parse_args()

    ref, sr = load_audio(args.ref)
    cap, cap_sr = load_audio(args.capture)
    if sr != cap_sr:
        raise SystemExit(f"sample rate mismatch {sr} vs {cap_sr}")

    ref_on = find_onset(ref, sr)
    cap_on = int(cap_sr * args.onset_ms / 1000.0) if args.onset_ms is not None else find_onset(cap, cap_sr)
    ref_hit = ref[ref_on:]
    cap_hit = cap[cap_on:]

    R = stats(ref_hit, sr, "ref", max_ms=470.0 if not args.no_tail else 300.0)
    C = stats(cap_hit, sr, "cap", max_ms=470.0 if not args.no_tail else 300.0)
    print(f"ref onset {1000*ref_on/sr:.1f}ms | capture onset {1000*cap_on/cap_sr:.1f}ms")
    print(f"{'metric':12s} {'ref':>10s} {'capture':>10s}")
    for k in ("peak", "rms", "centroid", "corr", "sideMid"):
        print(f"{k:12s} {R[k]:10.4f} {C[k]:10.4f}")
    print("\nband energy %:")
    print(f"{'band':12s} {'ref':>7s} {'capture':>7s}")
    for k in R["bands"]:
        print(f"{k:12s} {R['bands'][k]:7.1f} {C['bands'][k]:7.1f}")

    tr = time_table(ref_hit, sr, "ref")
    tc = time_table(cap_hit, sr, "cap")
    print("\nband RMS over time (ref / capture):")
    hdr = "t_ms | " + " ".join(f"{lo}-{hi}".rjust(16) for lo, hi in BANDS)
    print(hdr)
    for i, t in enumerate(TIMES):
        cells = []
        for j in range(len(BANDS)):
            cells.append(f"{tr[i, j]:.4f}/{tc[i, j]:.4f}".rjust(16))
        print(f"{t:4d} | " + " ".join(cells))

    print("\ntop spectral peaks (Hz, dB rel to max):")
    print("  ref:", [(round(f, 1), round(d, 1)) for f, d in tonal_peaks(ref_hit, sr, "ref")[:6]])
    print("  cap:", [(round(f, 1), round(d, 1)) for f, d in tonal_peaks(cap_hit, sr, "cap")[:6]])

    corr, mae = env_match(R["mono"], C["mono"], sr)
    print(f"\nenvelope match (0..250ms): corr={corr:.4f}  MAE={mae:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
