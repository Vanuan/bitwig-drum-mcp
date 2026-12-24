#!/usr/bin/env python3
"""Read-only native-stereo forensics for a bass phrase (no mono downmix).

Measures per-note Attack (0-200 ms) and Tail (400-1400 ms, clamped before the
next note) stereo behaviour:
  * L/R correlation and Side/Mid (dB) in <180, 180-1200, >1200 Hz bands
  * sustain decay curve / RT60 estimate from 0-1500 ms
  * stereophonic modulation spectrum (chorus/vibrato rate) and diffuse
    decorrelation indicators (tail band correlation)

Usage:
  drum-mcp/.venv/bin/python drum-mcp/scripts/bass_stereo_forensics.py \\
      --source "/home/john/Downloads/3 Bass.mp3" --bpm 72 \\
      --notes "F2:6.0" "A1:8.25" "G1:10.0" "E2:12.25" \\
      --json-out /tmp/drumsmcp-dsp/analysis/bass_stereo_forensics.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

SR = 48000
BANDS = [("<180", 180.0, None), ("180-1200", 180.0, 1200.0), (">1200", 1200.0, None)]


def decode_stereo(path: str, sr: int = SR) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"],
        check=True,
        capture_output=True,
    ).stdout
    x = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).astype(np.float64)
    if x.shape[0] == 0:
        raise RuntimeError("decoded empty audio")
    return x


def band_filter(x: np.ndarray, sr: int, lo: float | None, hi: float | None) -> np.ndarray:
    if lo is None and hi is not None:
        sos = butter(4, hi, btype="low", fs=sr, output="sos")
    elif lo is not None and hi is None:
        sos = butter(4, lo, btype="high", fs=sr, output="sos")
    else:
        sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x))))


def corr_lr(l: np.ndarray, r: np.ndarray) -> float:
    if l.size < 8:
        return float("nan")
    lc = l - l.mean()
    rc = r - r.mean()
    den = float(np.sqrt(np.sum(lc * lc) * np.sum(rc * rc)))
    if den <= 1e-20:
        return float("nan")
    return float(np.sum(lc * rc) / den)


def side_mid_db(l: np.ndarray, r: np.ndarray) -> float:
    mid = (l + r) * 0.5
    side = (l - r) * 0.5
    m = rms(mid)
    s = rms(side)
    if m <= 1e-20:
        return float("nan")
    return float(20.0 * np.log10((s + 1e-20) / (m + 1e-20)))


def detect_onset(mid: np.ndarray, sr: int, t_grid: float) -> float:
    """High-pass (>400 Hz) envelope first crossing of 15% local peak near grid."""
    sos = butter(4, 400.0, btype="high", fs=sr, output="sos")
    hp = sosfiltfilt(sos, mid)
    n = max(1, int(0.003 * sr))
    k = np.hanning(n)
    k /= k.sum()
    env = np.convolve(np.abs(hp), k, mode="same")
    lo = int(max(0, (t_grid - 0.080) * sr))
    hi = int(min(len(mid), (t_grid + 0.060) * sr))
    seg = env[lo:hi]
    if seg.size == 0 or seg.max() <= 0:
        return float(t_grid)
    idx = int(np.argmax(seg > 0.15 * seg.max()))
    return (lo + idx) / sr


def window_metrics(stereo: np.ndarray, sr: int, t0: float, t1: float) -> dict:
    i0 = max(0, int(t0 * sr))
    i1 = min(len(stereo), int(t1 * sr))
    seg = stereo[i0:i1]
    out = {"t0": t0, "t1": t1, "durationMs": 1000.0 * (t1 - t0)}
    if seg.shape[0] < 8:
        return out
    out["corr"] = corr_lr(seg[:, 0], seg[:, 1])
    out["sideMidDb"] = side_mid_db(seg[:, 0], seg[:, 1])
    out["sideMidDbBands"] = {}
    for name, lo, hi in BANDS:
        fb = band_filter(seg, sr, lo, hi)
        out["sideMidDbBands"][name] = {
            "corr": corr_lr(fb[:, 0], fb[:, 1]),
            "sideMidDb": side_mid_db(fb[:, 0], fb[:, 1]),
        }
    return out


def decay_analysis(stereo: np.ndarray, sr: int, onset: float, max_t: float) -> dict:
    """Energy decay curve (10 ms RMS frames) from onset to onset+max_t."""
    i0 = int(onset * sr)
    i1 = min(len(stereo), int((onset + max_t) * sr))
    seg = stereo[i0:i1]
    if seg.shape[0] < int(0.1 * sr):
        return {}
    frame = int(0.020 * sr)
    hop = int(0.010 * sr)
    mono_energy = np.sqrt(np.mean(seg * seg, axis=1))
    vals = []
    times = []
    peak = 0.0
    for s in range(0, len(mono_energy) - frame + 1, hop):
        r = float(np.sqrt(np.mean(np.square(mono_energy[s : s + frame]))))
        vals.append(r)
        times.append((s + frame * 0.5) / sr)
        peak = max(peak, r)
    vals_arr = np.array(vals)
    times_arr = np.array(times)
    if peak <= 0:
        return {}
    db = 20.0 * np.log10(np.maximum(vals_arr, 1e-20) / peak)
    # time to fall 5/10/20/30 dB after the peak
    peak_idx = int(np.argmax(vals_arr))
    drops = {}
    for nd in (5, 10, 20, 30):
        target = -float(nd)
        hit = None
        for j in range(peak_idx, len(db)):
            if db[j] <= target:
                hit = float(times_arr[j])
                break
        drops[f"T{nd}ms"] = None if hit is None else round(1000.0 * hit, 1)
    # linear fit of decay (dB/sec) over 0.15..max_t, excluding attack
    fit0 = 0.15
    fit1 = min(max_t, 1.45)
    mask = (times_arr >= fit0) & (times_arr <= fit1)
    slope = float("nan")
    r2 = float("nan")
    if mask.sum() >= 8:
        tt = times_arr[mask]
        yy = db[mask]
        slope, intercept = np.polyfit(tt, yy, 1)
        pred = slope * tt + intercept
        ss_res = float(np.sum((yy - pred) ** 2))
        ss_tot = float(np.sum((yy - yy.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rt60 = None
    if np.isfinite(slope) and slope < -0.1:
        rt60 = float(60.0 / abs(slope))
    # sampled decay curve relative to peak
    samples = []
    for t_req in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00, 1.25, 1.40, 1.50):
        if t_req > max_t:
            break
        idx = int(np.searchsorted(times_arr, t_req))
        if idx < len(db):
            samples.append({"t": t_req, "db": round(float(db[idx]), 2)})
    return {
        "peak": round(peak, 5),
        "tPeakMs": round(1000.0 * float(times_arr[peak_idx]), 1),
        "drops": drops,
        "fitSeconds": [fit0, fit1],
        "slopeDbPerSec": round(slope, 2) if np.isfinite(slope) else None,
        "fitR2": round(r2, 3) if np.isfinite(r2) else None,
        "rt60Sec": round(rt60, 2) if rt60 is not None else None,
        "curve": samples,
    }


def stereo_modulation_spectrum(stereo: np.ndarray, sr: int, t0: float, t1: float) -> dict:
    """Detect periodic width modulation (chorus) using 50 ms Side/Mid frames."""
    i0 = int(t0 * sr)
    i1 = min(len(stereo), int(t1 * sr))
    seg = stereo[i0:i1]
    if seg.shape[0] < int(0.4 * sr):
        return {}
    # high-pass above 180 Hz so low-end mono fundamental doesn't dominate
    fb = band_filter(seg, sr, 180.0, None)
    frame = int(0.050 * sr)
    hop = int(0.010 * sr)
    width = []
    times = []
    for s in range(0, len(fb) - frame + 1, hop):
        l = fb[s : s + frame, 0]
        r = fb[s : s + frame, 1]
        m = rms((l + r) * 0.5)
        sd = rms((l - r) * 0.5)
        if m > 1e-9:
            width.append(20.0 * np.log10((sd + 1e-12) / m))
            times.append((s + frame * 0.5) / sr)
    if len(width) < 12:
        return {}
    w = np.array(width)
    t = np.array(times)
    # detrend linear
    coef = np.polyfit(t, w, 1)
    wd = w - np.polyval(coef, t)
    wd = wd - wd.mean()
    # Hann window and zero-pad FFT
    n = len(wd)
    nfft = 1 << 14
    spec = np.abs(np.fft.rfft(wd * np.hanning(n), nfft))
    freqs = np.fft.rfftfreq(nfft, float(np.mean(np.diff(t))))
    band = (freqs >= 0.15) & (freqs <= 12.0)
    if not band.any():
        return {}
    fb_sel = freqs[band]
    fs_sel = spec[band]
    k = int(np.argmax(fs_sel))
    peak_f = float(fb_sel[k])
    peak_mag = float(fs_sel[k])
    med = float(np.median(fs_sel)) + 1e-20
    # local noise floor around peak
    local = (np.abs(fb_sel - peak_f) > 0.5) & (np.abs(fb_sel - peak_f) < 3.0)
    local_med = float(np.median(fs_sel[local])) if local.any() else med
    return {
        "rangeSec": [t0, t1],
        "freqResHz": round(1.0 / max(0.1, t1 - t0), 2),
        "peakHz": round(peak_f, 2),
        "prominence": round((peak_mag + 1e-20) / (local_med + 1e-20), 2),
        "widthStdDb": round(float(np.std(wd)), 2),
        "widthRangeDb": round(float(w.max() - w.min()), 2),
    }


def vibrato_analysis(mid: np.ndarray, sr: int, onset: float, t1: float, f_guess: float) -> dict:
    """Track f0 in the tail and look for periodic pitch modulation (Hz/cents)."""
    end = min(t1, onset + 1.5)
    i0 = int((onset + 0.12) * sr)
    i1 = int(end * sr)
    seg = mid[i0:i1]
    win = int(0.08 * sr)
    hop = int(0.015 * sr)
    if len(seg) < win + hop * 4:
        return {}
    vals = []
    times = []
    for s in range(0, len(seg) - win + 1, hop):
        w = seg[s : s + win]
        w = w - w.mean()
        tt = np.arange(len(w)) / sr
        # harmonic sum around f_guess (+-4%) with 0.05 Hz step
        grid = np.arange(f_guess * 0.96, f_guess * 1.04, 0.05)
        total = np.zeros(len(grid))
        for k in range(1, 5):
            E = np.exp(-2j * np.pi * np.outer(k * grid, tt))
            total += np.abs(E @ (w * np.hanning(len(w))))
        f = float(grid[int(np.argmax(total))])
        vals.append(1200.0 * np.log2(f / f_guess))
        times.append((s + win * 0.5) / sr)
    if len(vals) < 8:
        return {}
    cents = np.array(vals)
    t = np.array(times)
    # remove linear trend (note pitch settling)
    coef = np.polyfit(t, cents, 1)
    det = cents - np.polyval(coef, t)
    det = det - det.mean()
    nfft = 1 << 14
    spec = np.abs(np.fft.rfft(det * np.hanning(len(det)), nfft))
    freqs = np.fft.rfftfreq(nfft, float(np.mean(np.diff(t))))
    band = (freqs >= 0.5) & (freqs <= 10.0)
    if not band.any():
        return {}
    fs = freqs[band]
    sp = spec[band]
    k = int(np.argmax(sp))
    peak_f = float(fs[k])
    local = (np.abs(fs - peak_f) > 0.5) & (np.abs(fs - peak_f) < 4.0)
    local_med = float(np.median(sp[local])) if local.any() else float(np.median(sp))
    # cycle peak-to-peak depth from spectral peak or spread
    return {
        "peakHz": round(peak_f, 2),
        "prominence": round((float(sp[k]) + 1e-20) / (local_med + 1e-20), 2),
        "stdCents": round(float(np.std(det)), 2),
        "rangeCents": round(float(det.max() - det.min()), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="/home/john/Downloads/3 Bass.mp3")
    ap.add_argument("--bpm", type=float, default=72.0)
    ap.add_argument("--notes", nargs="+", default=["F2:6.0", "A1:8.25", "G1:10.0", "E2:12.25"])
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    stereo = decode_stereo(args.source)
    sr = SR
    mid = stereo.mean(axis=1)
    # note list with expected pitch frequencies (for vibrato tracking)
    pitch_hz = {
        "C2": 65.41, "E2": 82.41, "F2": 87.31, "G1": 49.0, "A1": 55.0,
        "E1": 41.2, "F1": 43.65, "D2": 73.42, "G2": 98.0,
    }
    parsed = []
    for item in args.notes:
        name, beat_s = item.split(":")
        beat = float(beat_s)
        parsed.append({"name": name, "beat": beat, "tGrid": beat * 60.0 / args.bpm})
    parsed.sort(key=lambda n: n["beat"])
    for n in parsed:
        n["onset"] = detect_onset(mid, sr, n["tGrid"])
        n["f0"] = pitch_hz.get(n["name"], 55.0)
    for i, n in enumerate(parsed):
        if i + 1 < len(parsed):
            n["nextOnset"] = parsed[i + 1]["onset"]
        else:
            n["nextOnset"] = n["onset"] + 2.0

    print(f"source: {args.source}  stereo: yes  sr: {sr}  dur: {len(stereo)/sr:.2f}s")
    results = []
    for n in parsed:
        onset = n["onset"]
        tail_end = min(onset + 1.40, n["nextOnset"] - 0.05)
        tail_metrics = window_metrics(stereo, sr, onset + 0.40, tail_end)
        attack_metrics = window_metrics(stereo, sr, onset, min(onset + 0.20, n["nextOnset"] - 0.01))
        dec = decay_analysis(stereo, sr, onset, min(1.5, n["nextOnset"] - onset - 0.03))
        mod = stereo_modulation_spectrum(stereo, sr, onset + 0.15, tail_end)
        vib = vibrato_analysis(mid, sr, onset, tail_end, n["f0"])
        res = {
            "note": n["name"],
            "beat": n["beat"],
            "onsetSec": round(onset, 4),
            "onsetOffsetMs": round(1000.0 * (onset - n["tGrid"]), 1),
            "attack": attack_metrics,
            "tail": tail_metrics,
            "decay": dec,
            "stereoModulation": mod,
            "vibrato": vib,
        }
        results.append(res)
        print(f"\n=== {n['name']} @ beat {n['beat']}  onset {onset:.3f}s ({res['onsetOffsetMs']:+.1f} ms) ===")
        print("  Attack:", end=" ")
        for name, lo, hi in BANDS:
            b = attack_metrics.get("sideMidDbBands", {}).get(name, {})
            print(f"{name}: r={b.get('corr', float('nan')):+.2f} S/M={b.get('sideMidDb', float('nan')):+.1f}dB",
                  end="  ")
        print()
        print("  Tail:  ", end=" ")
        for name, lo, hi in BANDS:
            b = tail_metrics.get("sideMidDbBands", {}).get(name, {})
            print(f"{name}: r={b.get('corr', float('nan')):+.2f} S/M={b.get('sideMidDb', float('nan')):+.1f}dB",
                  end="  ")
        print(f"\n  Decay: RT60={dec.get('rt60Sec')}s slope={dec.get('slopeDbPerSec')}dB/s R2={dec.get('fitR2')} drops={dec.get('drops')}")
        print("  Curve:", dec.get("curve"))
        print(f"  Stereo mod: {mod}")
        print(f"  Vibrato:   {vib}")

    # Aggregate across clean long notes (tail windows that do not contain a re-note)
    clean = [r for r in results if r["tail"].get("durationMs", 0) >= 900]
    print("\n=== Aggregate tail across clean long notes (n=%d) ===" % len(clean))
    agg = {}
    for name, lo, hi in BANDS:
        corrs = [r["tail"]["sideMidDbBands"][name]["corr"] for r in clean
                 if np.isfinite(r["tail"]["sideMidDbBands"][name]["corr"])]
        sms = [r["tail"]["sideMidDbBands"][name]["sideMidDb"] for r in clean
               if np.isfinite(r["tail"]["sideMidDbBands"][name]["sideMidDb"])]
        agg[name] = {
            "corrMean": round(float(np.mean(corrs)), 3) if corrs else None,
            "sideMidDbMean": round(float(np.mean(sms)), 2) if sms else None,
        }
        print(f"  {name}: corr mean={agg[name]['corrMean']}  S/M mean={agg[name]['sideMidDbMean']} dB")
    if args.json_out:
        out = {
            "source": args.source,
            "notes": results,
            "aggregateTail": agg,
        }
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.json_out, "w"), indent=1)
        print("wrote", args.json_out)


if __name__ == "__main__":
    main()
