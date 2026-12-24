#!/usr/bin/env python3
"""Compare a captured Bitwig drum hit against the reference kick sample.

Usage:
  compare_kick_native.py --capture /tmp/cap.npy [--ref acoustic-kick.wav]
  compare_kick_native.py --capture /tmp/cap.wav --onset-ms 406

Accepts a stereo float32 capture (.npy from pad capture) or a WAV.
Extracts the first audible hit, aligns its onset to the reference onset,
then reports envelope shape, pitch sweep, spectral bands, and a similarity score.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import hilbert


DEFAULT_REF = "/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp/acoustic-kick.wav"


def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    p = Path(path)
    if p.suffix.lower() == ".npy":
        x = np.load(p)
        sr = 48000
        if x.ndim > 1:
            x = x.mean(axis=1)
        return x.astype(np.float64), sr
    x, sr = sf.read(str(p), always_2d=True)
    return x.mean(axis=1).astype(np.float64), int(sr)


def find_onset(y: np.ndarray, sr: int, min_gap_ms: float = 400.0, thr_frac: float = 0.03) -> int:
    blk = max(1, int(sr * 0.001))
    env = np.array([np.abs(y[i:i + blk]).max() for i in range(0, len(y) - blk, blk)])
    if env.size == 0 or env.max() <= 0:
        return 0
    thr = env.max() * thr_frac
    above = env > thr
    # first index of a run lasting >= 3 ms
    run = 0
    for i in range(len(above)):
        run = run + 1 if above[i] else 0
        if run >= 3:
            start = i - 2
            return int(max(0, start * blk - int(sr * 0.002)))
    return 0


def smooth(x: np.ndarray, sr: int, ms: float = 5.0) -> np.ndarray:
    k = max(1, int(sr * ms / 1000.0))
    return np.convolve(x, np.ones(k) / k, mode="same")


def envelope(y: np.ndarray, sr: int) -> np.ndarray:
    return smooth(np.abs(hilbert(y)), sr)


def inst_freq(y: np.ndarray, sr: int) -> np.ndarray:
    a = hilbert(y)
    ph = np.unwrap(np.angle(a))
    f = np.diff(ph) * sr / (2.0 * np.pi)
    return smooth(f, sr, 5.0)


def band_pct(y: np.ndarray, sr: int) -> dict[str, float]:
    n = len(y)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    Y = np.abs(np.fft.rfft(y * np.hanning(n))) ** 2
    tot = Y.sum() + 1e-18
    bands = [(0, 60), (60, 110), (110, 250), (250, 800), (800, 2500), (2500, 8000), (8000, 24000)]
    out = {}
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        out[f"{lo}-{hi}"] = float(100.0 * Y[m].sum() / tot)
    out["centroid"] = float((f * Y).sum() / tot)
    return out


def summarize(y: np.ndarray, sr: int, label: str, length_ms: float = 260.0) -> dict:
    n = int(sr * length_ms / 1000.0)
    y = y[:n]
    env = envelope(y, sr)
    pk = env.max() + 1e-18
    envn = env / pk
    f = inst_freq(y, sr)

    def t_first_above(level: float) -> float:
        idx = np.where(envn >= level)[0]
        return float(1000.0 * idx[0] / sr) if idx.size else float("nan")

    def t_last_above(level: float) -> float:
        idx = np.where(envn >= level)[0]
        return float(1000.0 * idx[-1] / sr) if idx.size else float("nan")

    peak_t = float(1000.0 * np.argmax(envn) / sr)
    rms = float(np.sqrt(np.mean(y ** 2)))
    peak = float(np.abs(y).max())
    bands = band_pct(y, sr)
    # f0 at sample times
    f0_at = {}
    for t in (5, 10, 20, 30, 50, 80, 120):
        i = int(sr * t / 1000.0)
        j = min(len(f), i + int(sr * 0.005))
        if i < len(f):
            seg = f[max(0, i):j]
            seg = seg[np.isfinite(seg) & (seg > 10)]
            f0_at[t] = float(np.median(seg)) if seg.size else float("nan")
    return {
        "label": label,
        "peak": peak,
        "rms": rms,
        "crest_db": 20 * np.log10((peak + 1e-18) / (rms + 1e-18)),
        "peak_time_ms": peak_t,
        "rise10_ms": t_first_above(0.10),
        "rise50_ms": t_first_above(0.50),
        "rise90_ms": t_first_above(0.90),
        "t_6db_end_ms": t_last_above(0.501),
        "t_20db_end_ms": t_last_above(0.10),
        "env_norm": envn,
        "f0_at": f0_at,
        "bands": bands,
        "sr": sr,
    }


def env_diff(ref_env: np.ndarray, cap_env: np.ndarray, sr: int, length_ms: float = 260.0) -> dict:
    n = int(sr * length_ms / 1000.0)
    a = ref_env[:n]
    b = cap_env[:n]
    if len(a) < n:
        a = np.pad(a, (0, n - len(a)))
    if len(b) < n:
        b = np.pad(b, (0, n - len(b)))
    # skip the tiny sub-3ms click spike; compare from 4ms
    s = int(sr * 0.004)
    a2, b2 = a[s:], b[s:]
    corr = float(np.corrcoef(a2, b2)[0, 1]) if a2.std() > 0 and b2.std() > 0 else float("nan")
    mae = float(np.mean(np.abs(a2 - b2)))
    # peak-tracking times
    return {"corr": corr, "mae": mae}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--ref", default=DEFAULT_REF)
    ap.add_argument("--onset-ms", type=float, default=None, help="override capture onset (ms into capture)")
    args = ap.parse_args()

    ref, ref_sr = load_audio(args.ref)
    cap, cap_sr = load_audio(args.capture)
    if cap_sr != ref_sr:
        raise SystemExit(f"sample rate mismatch: ref {ref_sr}, capture {cap_sr}")

    ref_on = find_onset(ref, ref_sr)
    ref_hit = ref[ref_on:]
    if args.onset_ms is not None:
        cap_on = int(cap_sr * args.onset_ms / 1000.0)
    else:
        cap_on = find_onset(cap, cap_sr)
    cap_hit = cap[cap_on:]

    R = summarize(ref_hit, ref_sr, "ref")
    C = summarize(cap_hit, cap_sr, "capture")

    print(f"ref onset @ {1000*ref_on/ref_sr:.1f} ms, capture onset @ {1000*cap_on/cap_sr:.1f} ms")
    print()
    rows = [
        ("peak", f"{R['peak']:.4f}", f"{C['peak']:.4f}"),
        ("rms", f"{R['rms']:.4f}", f"{C['rms']:.4f}"),
        ("crest (dB)", f"{R['crest_db']:.2f}", f"{C['crest_db']:.2f}"),
        ("peak time (ms)", f"{R['peak_time_ms']:.1f}", f"{C['peak_time_ms']:.1f}"),
        ("rise -20dB (ms)", f"{R['rise10_ms']:.1f}", f"{C['rise10_ms']:.1f}"),
        ("rise -6dB (ms)", f"{R['rise50_ms']:.1f}", f"{C['rise50_ms']:.1f}"),
        ("rise -1dB (ms)", f"{R['rise90_ms']:.1f}", f"{C['rise90_ms']:.1f}"),
        ("end -6dB (ms)", f"{R['t_6db_end_ms']:.1f}", f"{C['t_6db_end_ms']:.1f}"),
        ("end -20dB (ms)", f"{R['t_20db_end_ms']:.1f}", f"{C['t_20db_end_ms']:.1f}"),
        ("centroid (Hz)", f"{R['bands']['centroid']:.0f}", f"{C['bands']['centroid']:.0f}"),
    ]
    print(f"{'metric':18s} {'ref':>10s} {'capture':>10s}")
    for a, r, c in rows:
        print(f"{a:18s} {r:>10s} {c:>10s}")

    print("\nspectral bands (% energy):")
    print(f"{'band':12s} {'ref':>7s} {'capture':>7s}")
    for k in ("0-60", "60-110", "110-250", "250-800", "800-2500", "2500-8000", "8000-24000"):
        print(f"{k:12s} {R['bands'][k]:7.1f} {C['bands'][k]:7.1f}")

    print("\ninstantaneous f0 (Hz) at t ms after onset:")
    print(f"{'t_ms':>5s} {'ref':>8s} {'capture':>8s}")
    for t in (5, 10, 20, 30, 50, 80, 120):
        print(f"{t:5d} {R['f0_at'][t]:8.1f} {C['f0_at'][t]:8.1f}")

    ed = env_diff(R["env_norm"], C["env_norm"], ref_sr)
    print(f"\nenvelope match (4..260 ms): corr={ed['corr']:.4f}  MAE={ed['mae']:.4f}")

    # compact envelope ASCII side by side (10ms steps)
    print("\nenvelope (10ms steps, ref | capture, normalized):")
    step = int(ref_sr * 0.010)
    for i in range(0, int(ref_sr * 0.160), step):
        a = R["env_norm"][i:i + step].mean()
        b = C["env_norm"][i:i + step].mean() if i + step <= len(C["env_norm"]) else 0.0
        t = 1000.0 * i / ref_sr
        print(f"  {t:3.0f}ms {a:4.2f} {'#' * int(a * 20):20s} | {b:4.2f} {'#' * int(b * 20)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
