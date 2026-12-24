#!/usr/bin/env python3
"""Read-only kick & snare forensics on 2 Drums.mp3 (native stereo, 48 kHz).

Measures, on clean isolated body hits:
  * Kick (0-180 ms): f0, sub/punch band energy, -20 dB decay, Mid/Side ratio.
  * Snare tail (40-450 ms): attack vs tail stereo imaging, tail harmonic /
    shell-ring peak, slapback-echo autocorrelation, tail decay/level/centroid.
Also measures our current acoustic-kick / acoustic-raw-kick and
acoustic-snare / acoustic-raw-snare for direct comparison.

Read-only: never mutates Bitwig, pads or clips.
Usage:
  .venv/bin/python scripts/kick_snare_forensics.py \
      --source "/home/john/Downloads/2 Drums.mp3" \
      --report /tmp/drumsmcp-dsp/analysis/kick-snare-forensics.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import synth_drum_match as sdm  # noqa: E402

SR = 48000
BODY_MIN_SEC = 17.0
BODY_MAX_SEC = 160.0

SAMPLES_DIR = "/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp"


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------


def _fft_power(seg: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(seg, dtype=np.float64) * np.hanning(len(seg))
    nfft = max(4096, 1 << int(np.ceil(np.log2(len(x)))))
    spec = np.fft.rfft(x, nfft)
    p = np.abs(spec) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    return p, f


def band_fractions_db(seg: np.ndarray, sr: int = SR) -> dict:
    """Power fraction (dB) in bands relative to total 20-16000 Hz."""
    p, f = _fft_power(seg, sr)
    total = float(p[(f >= 20.0) & (f <= 16000.0)].sum()) + 1e-18
    out = {}
    for name, lo, hi in (
        ("sub", 20.0, 60.0),
        ("low", 60.0, 110.0),
        ("punch", 110.0, 250.0),
        ("woody", 250.0, 800.0),
        ("mid", 800.0, 2500.0),
        ("high", 2500.0, 16000.0),
    ):
        v = float(p[(f >= lo) & (f < hi)].sum())
        out[name] = 10.0 * math.log10(max(v / total, 1e-12))
    return out


def rms_env(x: np.ndarray, win_sec: float = 0.005, hop_sec: float = 0.0025) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    w = max(1, int(round(win_sec * SR)))
    if len(x) < w:
        return np.zeros(1)
    cs = np.concatenate(([0.0], np.cumsum(x * x)))
    e = (cs[w:] - cs[:-w]) / w
    hop = max(1, int(round(hop_sec * SR)))
    return np.sqrt(np.maximum(e[::hop], 0.0))


def decay_time_db(
    env: np.ndarray,
    hop_sec: float,
    db: float = 20.0,
    floor: float | None = None,
) -> tuple[float, int]:
    """Seconds from envelope peak until it falls `db` below peak (floor-aware)."""
    if len(env) == 0:
        return 0.0, 0
    i0 = int(np.argmax(env))
    peak = float(env[i0]) + 1e-15
    thr = peak * (10.0 ** (-db / 20.0))
    if floor is not None:
        thr = max(thr, float(floor) * 1.5)
    after = np.where(env[i0:] <= thr)[0]
    if len(after):
        return float(after[0] * hop_sec), i0
    return float((len(env) - i0) * hop_sec), i0


def estimate_f0(x: np.ndarray, sr: int = SR, fmin: float = 30.0, fmax: float = 220.0) -> dict:
    """Autocorrelation f0 on a low-passed mono window, with FFT peak cross-check."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 512:
        return {"f0Hz": None, "f0Acf": None, "f0Fft": None}
    # zero-mean + low-pass via FFT
    x = x - x.mean()
    p, f = _fft_power(x, sr)
    mag = np.sqrt(p)
    mask = (f >= 20.0) & (f <= 400.0)
    # fft peak in fmin..fmax
    sel = (f >= fmin) & (f <= fmax)
    f0_fft = float(f[sel][np.argmax(mag[sel])]) if np.any(sel) else None

    # autocorrelation (time domain, lag scan)
    ac = np.correlate(x, x, mode="full")[len(x) - 1 :]
    ac = ac / (ac[0] + 1e-18)
    lag_min = int(sr / fmax)
    lag_max = min(len(ac) - 2, int(sr / fmin))
    if lag_max <= lag_min + 2:
        return {"f0Hz": f0_fft, "f0Acf": None, "f0Fft": f0_fft}
    seg = ac[lag_min:lag_max]
    # first strong peak (avoid octave-down errors): find all local maxima, pick
    # the first above 0.6 * global max
    loc = []
    for i in range(1, len(seg) - 1):
        if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1] and seg[i] > 0.2:
            loc.append(i)
    if not loc:
        return {"f0Hz": f0_fft, "f0Acf": None, "f0Fft": f0_fft}
    gmax = max(seg[i] for i in loc)
    picks = [i for i in loc if seg[i] >= 0.6 * gmax]
    i = picks[0] if picks else loc[int(np.argmax(seg))]
    # parabolic interpolation
    if 0 < i < len(seg) - 1:
        a, b, c = seg[i - 1], seg[i], seg[i + 1]
        denom = a - 2 * b + c
        delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
    else:
        delta = 0.0
    lag = (lag_min + i + delta) / sr
    f0_acf = 1.0 / lag if lag > 0 else None
    return {
        "f0Hz": round(float(f0_acf), 2) if f0_acf else (round(f0_fft, 2) if f0_fft else None),
        "f0Acf": round(float(f0_acf), 2) if f0_acf else None,
        "f0Fft": round(float(f0_fft), 2) if f0_fft else None,
    }


def stereo_stats(L: np.ndarray, R: np.ndarray) -> dict:
    L = np.asarray(L, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    if len(L) < 16:
        return {}
    M = 0.5 * (L + R)
    S = 0.5 * (L - R)
    em = float(np.mean(M * M)) + 1e-18
    es = float(np.mean(S * S)) + 1e-18
    el = float(np.mean(L * L)) + 1e-18
    er = float(np.mean(R * R)) + 1e-18
    denom = float(np.sqrt(np.sum(L * L) * np.sum(R * R))) + 1e-18
    corr = float(np.sum(L * R) / denom)
    return {
        "sideMidDb": round(10.0 * math.log10(es / em), 2),
        "corrLR": round(corr, 3),
        "balanceLRdb": round(10.0 * math.log10(el / er), 2),
    }


def band_stereo_stats(L: np.ndarray, R: np.ndarray, lo: float, hi: float) -> dict:
    out = {}
    for ch, y in (("L", L), ("R", R)):
        p, f = _fft_power(y)
        mask = (f >= lo) & (f < hi)
        spec = np.fft.rfft(np.asarray(y, dtype=np.float64) * np.hanning(len(y)))
        spec = np.where(mask[: len(spec)], spec, 0.0)
        b = np.fft.irfft(spec, n=len(y))
        out[ch] = b
    return stereo_stats(out["L"], out["R"])


def spectral_centroid(x: np.ndarray, sr: int = SR) -> float:
    p, f = _fft_power(x, sr)
    den = float(p.sum()) + 1e-18
    return float((p * f).sum() / den)


def spectral_rolloff(x: np.ndarray, frac: float = 0.85, sr: int = SR) -> float:
    p, f = _fft_power(x, sr)
    cs = np.cumsum(p)
    if cs[-1] <= 0:
        return 0.0
    idx = int(np.searchsorted(cs, cs[-1] * frac))
    return float(f[min(idx, len(f) - 1)])


def harmonic_peak(x: np.ndarray, sr: int = SR, lo: float = 150.0, hi: float = 600.0) -> dict:
    """Find a pitched peak in the tail spectrum and estimate its Q."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 1024:
        return {}
    w = x * np.hanning(len(x))
    nfft = 1 << int(np.ceil(np.log2(max(8192, len(w) * 4))))
    mag = np.abs(np.fft.rfft(w, nfft))
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    sel = (f >= lo) & (f <= hi)
    if not np.any(sel):
        return {}
    fs = f[sel]
    ms = mag[sel]
    i = int(np.argmax(ms))
    fpk = float(fs[i])
    pk = float(ms[i])
    # -3 dB bandwidth around peak (relative to peak magnitude)
    half = pk / math.sqrt(2.0)
    # search left/right
    li = i
    while li > 0 and ms[li] > half:
        li -= 1
    ri = i
    while ri < len(ms) - 1 and ms[ri] > half:
        ri += 1
    bw = max(float(fs[ri] - fs[li]), 1e-3)
    # prominence vs local surroundings (band excluding +-15% around peak)
    out_of_peak = (np.abs(fs - fpk) > 0.15 * fpk)
    floor = float(np.median(ms[out_of_peak])) + 1e-18
    prominence_db = 20.0 * math.log10(max(pk / floor, 1e-9))
    return {
        "peakHz": round(fpk, 1),
        "q": round(fpk / bw, 2),
        "bandwidthHz": round(bw, 1),
        "prominenceDb": round(prominence_db, 1),
    }


def slapback(env: np.ndarray, hop_sec: float, lo_ms: float = 50.0, hi_ms: float = 220.0) -> dict:
    """Autocorrelation of the tail envelope; look for discrete echo peaks."""
    if len(env) < 8:
        return {}
    e = np.asarray(env, dtype=np.float64)
    e = e - e.mean()
    den = float(np.dot(e, e)) + 1e-18
    ac = np.correlate(e, e, mode="full")[len(e) - 1 :] / den
    lags = np.arange(len(ac)) * hop_sec * 1000.0
    sel = (lags >= lo_ms) & (lags <= hi_ms)
    if not np.any(sel):
        return {}
    idxs = np.where(sel)[0]
    seg = ac[idxs]
    # local maxima within range
    peaks = []
    for j in range(1, len(seg) - 1):
        if seg[j] >= seg[j - 1] and seg[j] >= seg[j + 1]:
            peaks.append((float(lags[idxs[j]]), float(seg[j])))
    if not peaks:
        return {"bestLagMs": None, "bestCorr": None}
    peaks.sort(key=lambda t: -t[1])
    best = peaks[0]
    return {
        "bestLagMs": round(best[0], 1),
        "bestCorr": round(best[1], 3),
        "topPeaks": [[round(l, 1), round(c, 3)] for l, c in peaks[:4]],
    }


# ---------------------------------------------------------------------------
# Reference hit selection & analysis
# ---------------------------------------------------------------------------


def select_hits(hits: list, times: np.ndarray, cls: str, min_next_gap: float) -> list:
    out = []
    for i, h in enumerate(hits):
        t = float(h["sourceTimeSec"])
        if not (BODY_MIN_SEC <= t <= BODY_MAX_SEC):
            continue
        if cls == "kick":
            ok = h.get("hitClass") == "kick"
        else:
            ok = h.get("hitClass") == "snare" and h.get("sourceBand") != "high"
        if not ok:
            continue
        prev_gap = float(t - times[i - 1]) if i > 0 else 99.0
        next_gap = float(times[i + 1] - t) if i + 1 < len(times) else 99.0
        if prev_gap < 0.05 or next_gap < min_next_gap:
            continue
        out.append(
            {
                "index": i,
                "timeSec": round(t, 4),
                "prevGapSec": round(prev_gap, 3),
                "nextGapSec": round(next_gap, 3),
                "velocity": round(float(h.get("velocity", 0.0)), 3),
            }
        )
    return out


def analyze_kick_hit(L, R, sr, t, pre=0.06, win=0.18):
    mid = 0.5 * (L + R)
    peak_t = sdm._find_peak(mid, t, sr, 0.06)
    a = max(0, int(round((peak_t - 0.005) * sr)))
    b = min(len(mid), int(round((peak_t + win) * sr)))
    segM = mid[a:b]
    segL = L[a:b]
    segR = R[a:b]
    # noise floor from pre-roll
    pa = max(0, int(round((peak_t - pre) * sr)))
    pb = max(pa + 1, int(round((peak_t - 0.01) * sr)))
    preL = L[pa:pb] if pb > pa else np.zeros(64)
    preR = R[pa:pb] if pb > pa else np.zeros(64)
    preM = 0.5 * (preL + preR)
    floor_rms = float(np.sqrt(np.mean(preM * preM))) if len(preM) else 0.0

    bands = band_fractions_db(segM, sr)
    # f0 on the body 15-90 ms after peak
    fa = max(0, int(round((peak_t + 0.015) * sr)))
    fb = min(len(mid), int(round((peak_t + 0.09) * sr)))
    f0 = estimate_f0(mid[fa:fb], sr)
    env = rms_env(segM)
    hop = 0.0025
    dec_true, _ = decay_time_db(env, hop, 20.0, floor=None)
    dec_floor, _ = decay_time_db(env, hop, 20.0, floor=floor_rms)
    floor_rel_db = 20.0 * math.log10(max(floor_rms, 1e-12) / (float(env.max()) + 1e-12))
    st = stereo_stats(segL, segR)
    crest = float(np.max(np.abs(segM)) / (np.sqrt(np.mean(segM[: min(len(segM), int(0.05 * sr))] ** 2)) + 1e-12))
    low_punch_power = 10 ** (bands["low"] / 10.0) + 10 ** (bands["punch"] / 10.0)
    low_punch_db = 10.0 * math.log10(max(low_punch_power, 1e-12))
    return {
        "timeSec": round(float(t), 4),
        "peakTimeSec": round(float(peak_t), 4),
        "f0": f0,
        "bandsDb": {k: round(v, 2) for k, v in bands.items()},
        "subMinusLowDb": round(bands["sub"] - bands["low"], 2),
        "subMinusLowPunchDb": round(bands["sub"] - low_punch_db, 2),
        "decay20Sec": round(dec_true, 4),
        "decayToFloorSec": round(dec_floor, 4),
        "floorRelPeakDb": round(floor_rel_db, 2),
        "crest": round(crest, 3),
        "stereo": st,
        "floorRms": round(floor_rms, 6),
    }


def analyze_snare_hit(L, R, sr, t, pre=0.06):
    mid = 0.5 * (L + R)
    peak_t = sdm._find_peak(mid, t, sr, 0.06)
    def sl(off0, off1):
        a = max(0, int(round((peak_t + off0) * sr)))
        b = min(len(mid), int(round((peak_t + off1) * sr)))
        return a, b
    a0, a1 = sl(0.0, 0.035)      # attack
    t0, t1 = sl(0.050, 0.350)    # tail
    aL, aR = L[a0:a1], R[a0:a1]
    tL, tR = L[t0:t1], R[t0:t1]
    am = mid[a0:a1]
    tm = mid[t0:t1]
    rms_a = float(np.sqrt(np.mean(am * am))) + 1e-12
    rms_t = float(np.sqrt(np.mean(tm * tm))) + 1e-12
    attack_st = stereo_stats(aL, aR)
    tail_st = stereo_stats(tL, tR)
    band_img = {}
    for name, lo, hi in (
        ("lt150", 20.0, 150.0),
        ("150_800", 150.0, 800.0),
        ("800_4k", 800.0, 4000.0),
        ("gt4k", 4000.0, 16000.0),
    ):
        band_img[name] = {
            "attack": band_stereo_stats(aL, aR, lo, hi),
            "tail": band_stereo_stats(tL, tR, lo, hi),
        }
    hpk = harmonic_peak(tm, sr)
    env = rms_env(tm)
    slp = slapback(env, 0.0025)
    # tail decay measured from attack peak on a longer envelope
    wa = max(0, int(round((peak_t - 0.005) * sr)))
    wb = min(len(mid), int(round((peak_t + 0.45) * sr)))
    env_long = rms_env(mid[wa:wb])
    pa = max(0, int(round((peak_t - pre) * sr)))
    pb = max(pa + 1, int(round((peak_t - 0.01) * sr)))
    floor_rms = float(np.sqrt(np.mean(mid[pa:pb] ** 2))) if pb > pa else 0.0
    dec, _ = decay_time_db(env_long, 0.0025, 20.0, floor=floor_rms)
    # same decay for attack measure: subtract 5ms offset peak position
    return {
        "timeSec": round(float(t), 4),
        "peakTimeSec": round(float(peak_t), 4),
        "attackTailDb": round(20.0 * math.log10(rms_t / rms_a), 2),
        "tailDecay20Sec": round(dec, 4),
        "attackStereo": attack_st,
        "tailStereo": tail_st,
        "bandImaging": band_img,
        "tailHarmonicPeak": hpk,
        "slapback": slp,
        "tailCentroidHz": round(spectral_centroid(tm, sr), 1),
        "tailRolloff85Hz": round(spectral_rolloff(tm, 0.85, sr), 1),
        "floorRms": round(floor_rms, 6),
    }


def median_of(dicts: list, key_path: str):
    vals = []
    for d in dicts:
        v = d
        for k in key_path.split("."):
            if isinstance(v, dict):
                v = v.get(k)
            else:
                v = None
                break
        if isinstance(v, (int, float)):
            vals.append(float(v))
    if not vals:
        return None
    return round(float(np.median(vals)), 4)


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only kick & snare forensics on 2 Drums.mp3")
    ap.add_argument("--source", default="/home/john/Downloads/2 Drums.mp3")
    ap.add_argument(
        "--pattern",
        default="/tmp/drumsmcp-dsp/patterns/pat_20261223-041419_9f27cb2134/pattern.json",
    )
    ap.add_argument("--report", default="/tmp/drumsmcp-dsp/analysis/kick-snare-forensics.json")
    ap.add_argument("--samples-dir", default=SAMPLES_DIR)
    args = ap.parse_args()

    import librosa
    import soundfile as sf

    print(f"Loading {args.source} (native stereo, {SR} Hz) ...")
    y, sr = librosa.load(args.source, sr=SR, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    L, R = y[0].astype(np.float64), y[1].astype(np.float64)
    print(f" decoded {len(L)/sr:.3f}s stereo; L/R rms {np.sqrt(np.mean(L*L)):.4f}/{np.sqrt(np.mean(R*R)):.4f}")

    pattern = json.loads(Path(args.pattern).read_text())
    hits = sorted(pattern.get("hits", []), key=lambda h: float(h["sourceTimeSec"]))
    times = np.array([float(h["sourceTimeSec"]) for h in hits])

    kicks = select_hits(hits, times, "kick", min_next_gap=0.30)
    # Snares are normally followed by a hat 0.20 s later; the longest clean
    # tails are the 0.42-0.45 s gaps, which fit a 50-350 ms tail window.
    snares = select_hits(hits, times, "snare", min_next_gap=0.36)
    print(f"isolated body hits: kick n={len(kicks)}, snare n={len(snares)}")
    print("  kick times:", [k["timeSec"] for k in kicks][:16])
    print("  snare times:", [(s["timeSec"], s["nextGapSec"]) for s in snares][:16])

    kick_rows = [analyze_kick_hit(L, R, sr, h["timeSec"]) for h in kicks]
    snare_rows = [analyze_snare_hit(L, R, sr, h["timeSec"]) for h in snares]

    def summarize_kick(rows):
        agg = {
            "n": len(rows),
            "f0Hz": median_of(rows, "f0.f0Hz"),
            "f0Acf": median_of(rows, "f0.f0Acf"),
            "f0Fft": median_of(rows, "f0.f0Fft"),
            "bandsDb": {
                k: median_of(rows, f"bandsDb.{k}")
                for k in ("sub", "low", "punch", "woody", "mid", "high")
            },
            "subMinusLowPunchDb": median_of(rows, "subMinusLowPunchDb"),
            "subMinusLowDb": median_of(rows, "subMinusLowDb"),
            "decay20Sec": median_of(rows, "decay20Sec"),
            "decayToFloorSec": median_of(rows, "decayToFloorSec"),
            "floorRelPeakDb": median_of(rows, "floorRelPeakDb"),
            "crest": median_of(rows, "crest"),
            "sideMidDb": median_of(rows, "stereo.sideMidDb"),
            "corrLR": median_of(rows, "stereo.corrLR"),
            "balanceLRdb": median_of(rows, "stereo.balanceLRdb"),
        }
        return agg

    def summarize_snare(rows):
        agg = {
            "n": len(rows),
            "attackTailDb": median_of(rows, "attackTailDb"),
            "tailDecay20Sec": median_of(rows, "tailDecay20Sec"),
            "tailCentroidHz": median_of(rows, "tailCentroidHz"),
            "tailRolloff85Hz": median_of(rows, "tailRolloff85Hz"),
            "attackSideMidDb": median_of(rows, "attackStereo.sideMidDb"),
            "tailSideMidDb": median_of(rows, "tailStereo.sideMidDb"),
            "attackCorrLR": median_of(rows, "attackStereo.corrLR"),
            "tailCorrLR": median_of(rows, "tailStereo.corrLR"),
            "attackBalanceLRdb": median_of(rows, "attackStereo.balanceLRdb"),
            "tailBalanceLRdb": median_of(rows, "tailStereo.balanceLRdb"),
            "tailPeakHz": median_of(rows, "tailHarmonicPeak.peakHz"),
            "tailPeakQ": median_of(rows, "tailHarmonicPeak.q"),
            "tailPeakProminenceDb": median_of(rows, "tailHarmonicPeak.prominenceDb"),
            "slapLagMs": median_of(rows, "slapback.bestLagMs"),
            "slapCorr": median_of(rows, "slapback.bestCorr"),
        }
        band_names = ("lt150", "150_800", "800_4k", "gt4k")
        agg["bandImaging"] = {
            bn: {
                "attackSideMidDb": median_of(rows, f"bandImaging.{bn}.attack.sideMidDb"),
                "tailSideMidDb": median_of(rows, f"bandImaging.{bn}.tail.sideMidDb"),
                "attackCorrLR": median_of(rows, f"bandImaging.{bn}.attack.corrLR"),
                "tailCorrLR": median_of(rows, f"bandImaging.{bn}.tail.corrLR"),
            }
            for bn in band_names
        }
        return agg

    ref_kick = summarize_kick(kick_rows)
    ref_snare = summarize_snare(snare_rows)

    # --- our samples -------------------------------------------------------
    def load_mono(path):
        x, sr2 = sf.read(path, dtype="float64", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return x, sr2

    def measure_sample_kick(path):
        x, sr2 = load_mono(path)
        if sr2 != SR:
            g = int(np.gcd(sr2, SR))
            from scipy.signal import resample_poly
            x = resample_poly(x, SR // g, sr2 // g)
        Ls = x
        Rs = x
        # peak location for alignment
        mid = x
        peak_t = sdm._find_peak(mid, 0.0, SR, 0.06)
        win = 0.18
        a = max(0, int(round((peak_t - 0.005) * SR)))
        b = min(len(mid), int(round((peak_t + win) * SR)))
        seg = mid[a:b]
        bands = band_fractions_db(seg)
        fa = max(0, int(round((peak_t + 0.015) * SR)))
        fb = min(len(mid), int(round((peak_t + 0.09) * SR)))
        f0 = estimate_f0(mid[fa:fb], SR)
        env = rms_env(seg)
        dec, _ = decay_time_db(env, 0.0025, 20.0, floor=None)
        crest = float(np.max(np.abs(seg)) / (np.sqrt(np.mean(seg[: min(len(seg), int(0.05 * SR))] ** 2)) + 1e-12))
        return {
            "path": path,
            "f0": f0,
            "bandsDb": {k: round(v, 2) for k, v in bands.items()},
            "subMinusLowPunchDb": round(bands["sub"] - (bands["low"] + 10.0 * math.log10(max(10 ** (bands["punch"] / 10.0) + 10 ** (bands["low"] / 10.0), 1e-12))), 2),
            "decay20Sec": round(dec, 4),
            "crest": round(crest, 3),
            "stereo": stereo_stats(Ls, Rs),
        }

    def measure_sample_snare(path):
        x, sr2 = load_mono(path)
        if sr2 != SR:
            g = int(np.gcd(sr2, SR))
            from scipy.signal import resample_poly
            x = resample_poly(x, SR // g, sr2 // g)
        mid = x
        peak_t = sdm._find_peak(mid, 0.0, SR, 0.06)
        def sl(o0, o1):
            a = max(0, int(round((peak_t + o0) * SR)))
            b = min(len(mid), int(round((peak_t + o1) * SR)))
            return a, b
        a0, a1 = sl(0.0, 0.035)
        t0, t1 = sl(0.050, 0.350)
        am = mid[a0:a1]
        tm = mid[t0:t1]
        rms_a = float(np.sqrt(np.mean(am * am))) + 1e-12 if len(am) else 0.0
        rms_t = float(np.sqrt(np.mean(tm * tm))) + 1e-12 if len(tm) else 0.0
        wa, wb = sl(-0.005, 0.45)
        env_long = rms_env(mid[wa:wb])
        dec, _ = decay_time_db(env_long, 0.0025, 20.0, floor=None)
        hp = harmonic_peak(tm, SR)
        env_t = rms_env(tm) if len(tm) > 32 else np.zeros(1)
        slp = slapback(env_t, 0.0025)
        return {
            "path": path,
            "attackTailDb": round(20.0 * math.log10(rms_t / rms_a), 2) if rms_a > 0 else None,
            "tailDecay20Sec": round(dec, 4),
            "tailCentroidHz": round(spectral_centroid(tm, SR), 1) if len(tm) > 64 else 0.0,
            "tailRolloff85Hz": round(spectral_rolloff(tm, 0.85, SR), 1) if len(tm) > 64 else 0.0,
            "tailHarmonicPeak": hp,
            "slapback": slp,
            "stereo": stereo_stats(mid, mid),
        }

    samples = {}
    for nm in ("acoustic-kick.wav", "acoustic-raw-kick.wav", "synth-kick-v3.wav"):
        p = str(Path(args.samples_dir) / nm)
        if Path(p).is_file():
            samples[nm] = measure_sample_kick(p)
    for nm in ("acoustic-snare.wav", "acoustic-raw-snare.wav"):
        p = str(Path(args.samples_dir) / nm)
        if Path(p).is_file():
            samples[nm] = measure_sample_snare(p)

    # --- report ------------------------------------------------------------
    out = {
        "source": args.source,
        "sampleRate": SR,
        "kickHits": kicks,
        "snareHits": snares,
        "kickRef": ref_kick,
        "snareRef": ref_snare,
        "kickRefPerHit": kick_rows,
        "snareRefPerHit": snare_rows,
        "samples": samples,
    }
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(out, indent=2))

    # --- summary tables ----------------------------------------------------
    print("\n=== KICK reference (2 Drums.mp3, isolated body hits) ===")
    print(f" n={ref_kick['n']}  f0={ref_kick['f0Hz']} Hz (acf {ref_kick['f0Acf']} / fft {ref_kick['f0Fft']})")
    print(f" bands(dB rel): " + "  ".join(f"{k}={v}" for k, v in ref_kick["bandsDb"].items()))
    print(f" sub-vs-low+punch={ref_kick['subMinusLowPunchDb']} dB   -20dB decay={ref_kick['decay20Sec']} s (to local floor {ref_kick['decayToFloorSec']} s at {ref_kick['floorRelPeakDb']} dB rel peak)   crest={ref_kick['crest']}")
    print(f" stereo: side/mid={ref_kick['sideMidDb']} dB  corrLR={ref_kick['corrLR']}  L/R bal={ref_kick['balanceLRdb']} dB")

    print("\n--- kick samples vs reference ---")
    print(f"{'sample':28s} {'f0':>6s} {'sub':>6s} {'low':>6s} {'punch':>6s} {'sub-(low+pn)':>12s} {'dec20':>6s} {'crest':>5s}")
    print(f"{'REF 2 Drums (median)':28s} {str(ref_kick['f0Hz']):>6s} {ref_kick['bandsDb']['sub']:6.1f} {ref_kick['bandsDb']['low']:6.1f} {ref_kick['bandsDb']['punch']:6.1f} {ref_kick['subMinusLowPunchDb']:12.2f} {ref_kick['decay20Sec']:6.3f} {ref_kick['crest']:5.2f}")
    for nm, s in samples.items():
        if "kick" not in nm:
            continue
        print(f"{nm:28s} {str(s['f0']['f0Hz']):>6s} {s['bandsDb']['sub']:6.1f} {s['bandsDb']['low']:6.1f} {s['bandsDb']['punch']:6.1f} {s['subMinusLowPunchDb']:12.2f} {s['decay20Sec']:6.3f} {s['crest']:5.2f}")

    print("\n=== SNARE tail reference (2 Drums.mp3, isolated snares before gaps) ===")
    print(f" n={ref_snare['n']}  attack/tail level={ref_snare['attackTailDb']} dB  tail -20dB decay={ref_snare['tailDecay20Sec']} s")
    print(f" attack stereo: side/mid={ref_snare['attackSideMidDb']} dB corr={ref_snare['attackCorrLR']}  |  tail stereo: side/mid={ref_snare['tailSideMidDb']} dB corr={ref_snare['tailCorrLR']}")
    print(f" tail harmonic peak: {ref_snare['tailPeakHz']} Hz  Q={ref_snare['tailPeakQ']}  prominence={ref_snare['tailPeakProminenceDb']} dB")
    print(f" slapback: lag={ref_snare['slapLagMs']} ms  corr={ref_snare['slapCorr']}")
    print(f" tail centroid={ref_snare['tailCentroidHz']} Hz  rolloff85={ref_snare['tailRolloff85Hz']} Hz")
    print(" band imaging (attack -> tail):")
    for bn in ("lt150", "150_800", "800_4k", "gt4k"):
        b = ref_snare["bandImaging"][bn]
        fmt = lambda v: "   n/a" if v is None else f"{v:>7}"
        fmtc = lambda v: "   n/a" if v is None else f"{v:>6}"
        print(f"   {bn:8s} side/mid {fmt(b['attackSideMidDb'])} -> {fmt(b['tailSideMidDb'])} dB   corr {fmtc(b['attackCorrLR'])} -> {fmtc(b['tailCorrLR'])}")

    print("\n--- snare samples vs reference ---")
    for nm, s in samples.items():
        if "snare" not in nm:
            continue
        print(f" {nm}: attack/tail={s['attackTailDb']} dB  tailDecay={s['tailDecay20Sec']} s  centroid={s['tailCentroidHz']} Hz  harmonic={s['tailHarmonicPeak']}  slap={s['slapback']}")

    print(f"\nReport written to {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
