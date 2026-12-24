#!/usr/bin/env python3
"""Synthesize the measured pitch-swept-sine kick for Pad 56.

The reference waveform (from the zoomed Bitwig screenshot analysis) is not an
acoustic drum head: it is a clean sine with an exponential pitch sweep
    f(t) = 44 + 176 * exp(-t / 25 ms)      (~220 Hz -> ~44 Hz)
and a sculpted amplitude envelope: quiet/soft 0-10 ms click, swell to peak at
~25-30 ms, ~60 ms plateau (~80-92 %), fast decay to zero by ~145 ms.

Zero-crossing targets measured from the image (0.56 ms/px):
  13 ms ~149 Hz, 29 ms ~99 Hz, 56 ms ~64 Hz, 83 ms ~52 Hz, 104-140 ms ~44-47 Hz
Amplitude-bin maxima (relative to 146 px peak):
  0-10 ms .73, 10-20 .86, 20-30 1.00, 30-40 .92, 40-50 .88, 50-60 .80,
  60-70 .83, 70-80 .78, 80-90 .81, 90-100 .70, 100-110 .61, 110-120 .51,
  120-130 .45, 130-140 .32, 140-150 .31 (fades to zero by ~145-150 ms).

Writes a 48 kHz mono PCM_24 sample (rms50 normalized to 0.19, edges at 0) and
an analysis report. Read-only wrt Bitwig by default.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import acoustic_drum_match as adm  # noqa: E402
import kick_snare_forensics as ksf  # noqa: E402

SR = 48000

# amplitude envelope control points (seconds, fraction of body peak) taken
# from the measured 10 ms-bin waveform maxima, smoothed around the plateau
ENV_POINTS = [
    (0.000, 0.00),
    (0.003, 0.30),
    (0.010, 0.72),
    (0.020, 0.86),
    (0.028, 1.00),
    (0.036, 0.92),
    (0.045, 0.89),
    (0.055, 0.82),
    (0.065, 0.83),
    (0.075, 0.79),
    (0.085, 0.81),
    (0.095, 0.70),
    (0.105, 0.61),
    (0.115, 0.51),
    (0.125, 0.44),
    (0.135, 0.31),
    (0.145, 0.14),
    (0.150, 0.05),
    (0.154, 0.00),
]

# measured pitch sweep
F_END = 44.0
F_START_DELTA = 176.0
PITCH_TAU = 0.025


def synth(
    duration_sec: float = 0.20,
    click_amp: float = 0.45,
    click_lp_hz: float = 6000.0,
    click_hp_hz: float = 250.0,
    click_tau: float = 0.004,
    seed: int = 11,
) -> np.ndarray:
    n = int(round(duration_sec * SR))
    t = np.arange(n) / SR

    # amplitude envelope
    ep = np.array(ENV_POINTS)
    env = PchipInterpolator(ep[:, 0], ep[:, 1], extrapolate=False)(t)
    env = np.nan_to_num(env, nan=0.0)
    env[t > ep[-1, 0]] = 0.0

    # instantaneous frequency and phase (sine starts at zero phase)
    freq = F_END + F_START_DELTA * np.exp(-t / PITCH_TAU)
    phase = 2.0 * math.pi * (F_END * t + F_START_DELTA * PITCH_TAU * (1.0 - np.exp(-t / PITCH_TAU)))
    body = env * np.sin(phase)

    # short, low-passed click/noise burst at 0-10 ms (softened, no bright snap)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    sos = butter(2, [click_hp_hz, click_lp_hz], btype="band", fs=SR, output="sos")
    noise = sosfilt(sos, noise)
    # normalize noise rms to 1 then envelope
    noise /= np.sqrt(np.mean(noise**2)) + 1e-18
    c_env = np.where(t <= 0.012, np.exp(-t / click_tau), 0.0)
    c_env *= 1.0 - np.exp(-t / 0.0005)  # tiny ramp to avoid sample-0 step
    click = click_amp * c_env * noise

    y = body + click
    # edge fades and zero ends
    fade = int(0.004 * SR)
    y[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade)))
    y[:1] = 0.0
    y = np.clip(y, -0.999, 0.999)
    return y


def image_stats(y: np.ndarray) -> dict:
    """Emulate the screenshot pixel analysis (0.56 ms/px, peak=146 px)."""
    peak = float(np.max(np.abs(y))) + 1e-12
    ms_per_px = 0.56
    # 10 ms-bin max amplitude relative to peak
    bins = []
    for t0 in range(0, 160, 10):
        a = int(t0 * 1e-3 * SR)
        b = int((t0 + 10) * 1e-3 * SR)
        seg = y[a:b]
        bins.append(round(float(np.max(np.abs(seg)) / peak) if len(seg) else 0.0, 2))
    # half-cycle frequencies from zero crossings
    zc = np.where(np.signbit(y[:-1]) != np.signbit(y[1:]))[0]
    freqs = []
    for i in range(1, len(zc)):
        half = (zc[i] - zc[i - 1]) / SR
        if half > 0.0015:
            tc = 0.5 * (zc[i] + zc[i - 1]) / SR
            freqs.append((round(tc * 1000, 1), round(1.0 / (2 * half), 1)))
    # overlap proxy: in 1-pixel columns, fraction where both pos and neg exceed 8% peak
    col = max(1, int(round(ms_per_px * 1e-3 * SR)))
    overlaps = []
    for t0 in range(0, 160, 10):
        a = int(t0 * 1e-3 * SR)
        b = int((t0 + 10) * 1e-3 * SR)
        seg = y[a:b]
        if len(seg) == 0:
            overlaps.append(0.0)
            continue
        # emulate pixel-column extrema: use sliding window min/max
        k = col
        mx = np.array([seg[i:i + k].max() for i in range(0, max(1, len(seg) - k + 1), k)])
        mn = np.array([seg[i:i + k].min() for i in range(0, max(1, len(seg) - k + 1), k)])
        thr = 0.08 * peak
        overlaps.append(round(float(np.mean((mx > thr) & (-mn > thr))), 2))
    return {"binMaxRel": bins, "halfCycleFreqs": freqs, "hfOverlap": overlaps}


def forensics_stats(y: np.ndarray) -> dict:
    m = adm._window(y, int(0.18 * SR))
    bands = ksf.band_fractions_db(m, SR)
    ratio = float(bands["sub"] - 10 * math.log10(10 ** (bands["low"] / 10) + 10 ** (bands["punch"] / 10)))
    env = ksf.rms_env(m, 0.005, 0.0025)
    dec = ksf.decay_time_db(env, 0.0025, 20.0, floor=None)[0]
    crest = float(np.max(np.abs(m)) / (np.sqrt(np.mean(m[: int(0.05 * SR)] ** 2)) + 1e-12))
    p, f = ksf._fft_power(m, SR)
    tot = float(p[(f >= 20) & (f <= 16000)].sum()) + 1e-18

    def frac(lo, hi):
        return round(10 * math.log10(max(float(p[(f >= lo) & (f < hi)].sum()) / tot, 1e-12)), 2)

    att = m[int(0.005 * SR): int(0.045 * SR)]
    p2, f2 = ksf._fft_power(att, SR)
    tot2 = float(p2[(f2 >= 20) & (f2 <= 16000)].sum()) + 1e-18
    click = round(10 * math.log10(max(float(p2[(f2 >= 2000) & (f2 < 5000)].sum()) / tot2, 1e-12)), 2)
    f0 = ksf.estimate_f0(m[int(0.015 * SR): int(0.09 * SR)], SR)["f0Hz"]
    return {
        "f0Acf": f0,
        "bandsDb": {k: round(v, 2) for k, v in bands.items()},
        "ratioDb": round(ratio, 2),
        "decay20Sec": round(float(dec), 4),
        "crest": round(crest, 3),
        "click2to5kDb": click,
        "sub20to45Db": frac(20, 45),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp")
    p.add_argument("--name", default="synth-kick-pitchsweep.wav")
    p.add_argument("--report", default="/tmp/drumsmcp-dsp/analysis/synth-kick-pitchsweep.json")
    p.add_argument("--duration-sec", type=float, default=0.20)
    p.add_argument("--click-amp", type=float, default=0.45)
    p.add_argument("--click-lp-hz", type=float, default=6000.0)
    p.add_argument("--click-hp-hz", type=float, default=250.0)
    p.add_argument("--click-tau", type=float, default=0.004)
    p.add_argument("--no-write", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    y = synth(
        duration_sec=args.duration_sec,
        click_amp=args.click_amp,
        click_lp_hz=args.click_lp_hz,
        click_hp_hz=args.click_hp_hz,
        click_tau=args.click_tau,
    )
    # finalize: rms50 -> 0.19, peak cap, edge fades (same convention as other pads)
    out, norm = adm._finalize_sample(y, args.duration_sec)
    img = image_stats(out)
    fstats = forensics_stats(out)
    ref = {
        "binMaxRel": [0.73, 0.86, 1.0, 0.92, 0.88, 0.80, 0.83, 0.78, 0.81, 0.70, 0.61, 0.51, 0.45, 0.32, 0.31, 0.29],
        "pitchFit": "f(t) = 43.7 + 175.5 * exp(-t / 24.9 ms)",
        "forensics": {
            "bandsDb": {"sub": -0.64, "low": -9.12, "punch": -29.18, "woody": -40.14},
            "ratioDb": 8.36,
            "decay20Sec": 0.11,
            "crest": 1.84,
            "click2to5kDb": -35.47,
            "sub20to45Db": -8.01,
        },
    }
    print("synth kick stats (finalized rms50=0.19):")
    print("  bin max rel (10ms bins, 0..160ms):", img["binMaxRel"])
    print("  ref bin max rel                   :", ref["binMaxRel"])
    print("  hf overlap proxy                  :", img["hfOverlap"])
    print("  half-cycle (t_ms, Hz) first 12    :", img["halfCycleFreqs"][:12])
    print("  forensics:", fstats)
    print("  norm:", norm)
    print("  sample peak", round(float(np.max(np.abs(out))), 4), "first/last", out[0], out[-1])

    if not args.no_write:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / args.name
        sf.write(str(p), out, SR, subtype="PCM_24")
        print(f"wrote {p}")
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps({"reference": ref, "imageStats": img, "forensics": fstats, "norm": norm}, indent=2))
    print(f"report written to {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
