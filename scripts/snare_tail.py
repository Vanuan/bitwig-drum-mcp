#!/usr/bin/env python3
"""Synthesize a stereo room/shell-ring tail onto the dry acoustic snare.

Keeps the dry snare's attack (0-40 ms) untouched and adds a dark, decorrelated
stereo tail built from:
  * a synthetic diffuse room IR (decorrelated L/R noise, exponential decay,
    dark low-pass roll-off) convolved with the dry snare,
  * a damped 153 Hz shell-ring resonator (quadrature L/R -> wide),
  * a weak ~81 ms slapback echo on the wet tail.

Targets measured from `2 Drums.mp3` (kick_snare_forensics.py):
  attack/tail -14.45 dB, tail side/mid -3.53 dB, tail corr 0.39,
  tail centroid 1457.6 Hz, rolloff85 3016 Hz,
  harmonic peak 153.1 Hz Q~26 prominence ~34 dB,
  tail bands <150 -7.4 / 150-800 -2.4 / 800-4k -10.4 / >4k -8.9 dB,
  weak slapback ~81 ms corr ~0.18.

Read-only wrt Bitwig; only writes the sample file when --write is passed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import kick_snare_forensics as ksf  # noqa: E402

SR = 48000
SAMPLES_DIR = "/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp"
DRY_PATH = f"{SAMPLES_DIR}/acoustic-snare-dry.wav"
OUT_PATH = f"{SAMPLES_DIR}/acoustic-snare.wav"
REPORT = "/tmp/drumsmcp-dsp/analysis/snare-tail.json"

REF = {
    "attackTailDb": -14.45,
    "tailDecay20Sec": 0.0375,
    "tailCentroidHz": 1457.6,
    "tailRolloff85Hz": 3016.1,
    "tailSideMidDb": -3.53,
    "tailCorrLR": 0.3875,
    "tailPeakHz": 153.1,
    "tailPeakQ": 26.06,
    "tailPeakProminenceDb": 33.85,
    "slapbackLagMs": 81.25,
    "slapbackCorr": 0.1805,
    "tailBandsDb": {"lt150": -7.4, "150_800": -2.4, "800_4k": -10.4, "gt4k": -8.9},
}

TAIL_BANDS = (
    ("lt150", 20.0, 150.0),
    ("150_800", 150.0, 800.0),
    ("800_4k", 800.0, 4000.0),
    ("gt4k", 4000.0, 16000.0),
)


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


def _broad_eq(y: np.ndarray, anchors: list[tuple[float, float]]) -> np.ndarray:
    """Apply a smooth broad tone curve (log-frequency interpolation) via FFT."""
    if not anchors:
        return y
    n = len(y)
    nfft = 1 << int(np.ceil(np.log2(max(2 * n, 4096))))
    spec = np.fft.rfft(y, nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    lf = np.log10(np.maximum(f, 10.0))
    xs = np.log10(np.array([a[0] for a in anchors], dtype=np.float64))
    ys = np.array([a[1] for a in anchors], dtype=np.float64)
    gain_db = np.interp(lf, xs, ys)
    spec *= 10.0 ** (gain_db / 20.0)
    return np.fft.irfft(spec, nfft)[:n]


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _lowpass(y: np.ndarray, fc: float, order: int = 2) -> np.ndarray:
    sos = butter(order, fc, btype="low", fs=SR, output="sos")
    return sosfilt(sos, y)


def _highpass(y: np.ndarray, fc: float, order: int = 2) -> np.ndarray:
    sos = butter(order, fc, btype="high", fs=SR, output="sos")
    return sosfilt(sos, y)


def _bandpass(y: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    sos = butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return sosfilt(sos, y)


def build_tail(
    dry: np.ndarray,
    peak_i: int,
    total_n: int,
    *,
    seed: int = 7,
    room_tau: float = 0.115,
    room_fc: float = 2500.0,
    room_hp: float | None = 70.0,
    room_onset: float = 0.012,
    corr_common: float = 0.80,
    pre: float = 0.006,
    ring_f: float = 153.1,
    ring_tau: float = 0.075,
    ring_amp: float = 0.16,
    ring_width: float = 1.0,
    slap_ms: float = 81.0,
    slap_gain: float = 0.32,
    low_band_amp: float = 0.10,
    low_band_lo: float = 70.0,
    low_band_hi: float = 150.0,
    low_band_tau: float = 0.10,
    low_band_corr: float = 0.9,
    fade_in_start_ms: float = 30.0,
    fade_in_end_ms: float = 62.0,
    length_ms: float | None = None,
    eq_anchors: list[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (L, R) wet tail (unscaled) and parameter info."""
    rng = np.random.default_rng(seed)
    if length_ms is not None:
        total_n = int(round(length_ms * 1e-3 * SR))

    # --- diffuse room IR (stereo decorrelated with shared component) ---
    ir_n = int(0.55 * SR)
    t = np.arange(ir_n) / SR
    env = np.exp(-t / room_tau) * (1.0 - np.exp(-t / room_onset))
    common = _lowpass(rng.standard_normal(ir_n), room_fc, 2)
    iL = _lowpass(rng.standard_normal(ir_n), room_fc, 2)
    iR = _lowpass(rng.standard_normal(ir_n), room_fc, 2)
    if room_hp:
        common = _highpass(common, room_hp, 2)
        iL = _highpass(iL, room_hp, 2)
        iR = _highpass(iR, room_hp, 2)
    irL = (corr_common * common + iL) * env
    irR = (corr_common * common + iR) * env
    if pre > 0:
        d = int(round(pre * SR))
        irL = np.concatenate((np.zeros(d), irL))[:ir_n]
        irR = np.concatenate((np.zeros(d), irR))[:ir_n]
    wL = fftconvolve(dry, irL, mode="full")[:total_n]
    wR = fftconvolve(dry, irR, mode="full")[:total_n]
    # normalize diffuse wet to unit RMS over the 50-350 ms tail window so
    # ring_amp / low_band_amp are interpretable relative RMS gains
    r0 = peak_i + int(0.05 * SR)
    r1 = min(total_n, peak_i + int(0.35 * SR))
    pw = float(np.sqrt(0.5 * (np.mean(wL[r0:r1] ** 2) + np.mean(wR[r0:r1] ** 2)))) + 1e-18
    wL /= pw
    wR /= pw
    if eq_anchors:
        wL = _broad_eq(wL, eq_anchors)
        wR = _broad_eq(wR, eq_anchors)
    # --- weak slapback echo on the wet tail ---
    if slap_gain > 0 and slap_ms > 0:
        d = int(round(slap_ms * 1e-3 * SR))
        eL = wL.copy()
        eR = wR.copy()
        eL[d:] += slap_gain * wL[:-d]
        eR[d:] += slap_gain * wR[:-d]
        # second, weaker repeat
        d2 = 2 * d
        if d2 < total_n:
            eL[d2:] += 0.35 * slap_gain * wL[:-d2]
            eR[d2:] += 0.35 * slap_gain * wR[:-d2]
        wL, wR = eL, eR

    # --- damped 153 Hz shell-ring resonator (quadrature -> wide) ---
    ringL = np.zeros(total_n)
    ringR = np.zeros(total_n)
    tr = np.arange(total_n - peak_i) / SR
    amp = np.exp(-tr / ring_tau) * (1.0 - np.exp(-tr / 0.004))
    ph = 2.0 * math.pi * ring_f * tr
    # quadrature pair; ring_width blends towards mono
    c = np.cos(ph)
    s = np.sin(ph)
    ringL[peak_i:] = amp * (ring_width * c + (1.0 - ring_width) * np.cos(0.0))
    ringR[peak_i:] = amp * (ring_width * s + (1.0 - ring_width) * np.cos(0.0))
    # normalize ring to unit rms over 50-350ms window
    r0 = peak_i + int(0.05 * SR)
    r1 = min(total_n, peak_i + int(0.35 * SR))
    rr = np.sqrt(0.5 * (np.mean((ringL[r0:r1]) ** 2) + np.mean((ringR[r0:r1]) ** 2))) + 1e-18
    ringL *= ring_amp / rr
    ringR *= ring_amp / rr
    # map ring amplitude relative to wet rms; keep explicit gain applied later
    wL += ringL * 1.0
    wR += ringR * 1.0

    # --- correlated low-frequency room thud component ---
    if low_band_amp > 0:
        n = total_n
        tl = np.arange(n) / SR
        envl = np.exp(-tl / low_band_tau)
        lc = _bandpass(rng.standard_normal(n), low_band_lo, low_band_hi, 2)
        lL = _bandpass(rng.standard_normal(n), low_band_lo, low_band_hi, 2)
        lR = _bandpass(rng.standard_normal(n), low_band_lo, low_band_hi, 2)
        lL = (low_band_corr * lc + lL) * envl
        lR = (low_band_corr * lc + lR) * envl
        # start at peak
        g = np.zeros(n)
        g[peak_i:] = 1.0
        lL *= g
        lR *= g
        lr = np.sqrt(0.5 * (np.mean((lL[r0:r1]) ** 2) + np.mean((lR[r0:r1]) ** 2))) + 1e-18
        lL *= low_band_amp / lr
        lR *= low_band_amp / lr
        wL += lL
        wR += lR

    # --- fade the wet tail in after the attack ---
    g = np.ones(total_n)
    a = peak_i + int(fade_in_start_ms * 1e-3 * SR)
    b = peak_i + int(fade_in_end_ms * 1e-3 * SR)
    g[:a] = 0.0
    if b > a:
        g[a:b] = _smoothstep(np.linspace(0.0, 1.0, b - a, endpoint=False))
    wL *= g
    wR *= g

    info = {
        "seed": seed,
        "room_tau": room_tau,
        "room_fc": room_fc,
        "room_hp": room_hp,
        "corr_common": corr_common,
        "ring_f": ring_f,
        "ring_tau": ring_tau,
        "ring_amp": ring_amp,
        "ring_width": ring_width,
        "slap_ms": slap_ms,
        "slap_gain": slap_gain,
        "low_band_amp": low_band_amp,
    }
    return wL, wR, info


def solve_tail_scale_window(
    dry_st: np.ndarray,
    wetM: np.ndarray,
    peak_i: int,
    w0_sec: float,
    w1_sec: float,
    target_rel_db: float,
) -> tuple[float, float]:
    """Scale wet mid so its combined window RMS hits `target_rel_db` vs attack."""
    a1 = peak_i + int(0.035 * SR)
    rms_a = float(np.sqrt(np.mean(dry_st[peak_i:a1] ** 2))) + 1e-18
    target = rms_a * (10.0 ** (target_rel_db / 20.0))
    t0 = peak_i + int(w0_sec * SR)
    t1 = min(len(dry_st), peak_i + int(w1_sec * SR))
    d_tail = dry_st[t0:t1]
    a = float(np.mean(wetM[t0:t1] ** 2))
    b = float(2.0 * np.mean(d_tail * wetM[t0:t1]))
    c = float(np.mean(d_tail**2)) - target**2
    disc = b * b - 4.0 * a * c
    if disc < 0:
        return 0.0, rms_a
    s = (-b + math.sqrt(disc)) / (2.0 * a)
    return max(s, 0.0), rms_a


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def _tail_band_balance(mid_tail: np.ndarray) -> dict:
    p, f = ksf._fft_power(mid_tail, SR)
    total = float(p[(f >= 20.0) & (f <= 16000.0)].sum()) + 1e-18
    out = {}
    for name, lo, hi in TAIL_BANDS:
        v = float(p[(f >= lo) & (f < hi)].sum())
        out[name] = round(10.0 * math.log10(max(v / total, 1e-12)), 2)
    return out


def measure(L: np.ndarray, R: np.ndarray, peak_i: int) -> dict:
    a0, a1 = peak_i, peak_i + int(0.035 * SR)
    t0, t1 = peak_i + int(0.050 * SR), min(len(L), peak_i + int(0.350 * SR))
    mid = 0.5 * (L + R)
    am = mid[a0:a1]
    tm = mid[t0:t1]
    rms_a = float(np.sqrt(np.mean(am**2))) + 1e-18
    rms_t = float(np.sqrt(np.mean(tm**2))) + 1e-18
    att_st = ksf.stereo_stats(L[a0:a1], R[a0:a1])
    tail_st = ksf.stereo_stats(L[t0:t1], R[t0:t1])
    band_img = {}
    for name, lo, hi in (
        ("lt150", 20.0, 150.0),
        ("150_800", 150.0, 800.0),
        ("800_4k", 800.0, 4000.0),
        ("gt4k", 4000.0, 16000.0),
    ):
        band_img[name] = {
            "attack": ksf.band_stereo_stats(L[a0:a1], R[a0:a1], lo, hi),
            "tail": ksf.band_stereo_stats(L[t0:t1], R[t0:t1], lo, hi),
        }
    hpk = ksf.harmonic_peak(tm, SR)
    env = ksf.rms_env(tm)
    slp = ksf.slapback(env, 0.0025)
    # long envelope decay from peak
    wa = max(0, peak_i - int(0.005 * SR))
    wb = min(len(mid), peak_i + int(0.45 * SR))
    env_long = ksf.rms_env(mid[wa:wb])
    floor_i0 = max(0, peak_i - int(0.06 * SR))
    floor_i1 = max(floor_i0 + 1, peak_i - int(0.01 * SR))
    floor_rms = float(np.sqrt(np.mean(mid[floor_i0:floor_i1] ** 2))) if floor_i1 > floor_i0 else 0.0
    dec, _ = ksf.decay_time_db(env_long, 0.0025, 20.0, floor=floor_rms)
    # envelope printout relative to tail window max, 20 ms steps up to 400ms
    env_ms = []
    for ms in range(0, 401, 20):
        idx = int(round((ms * 1e-3) / 0.0025))
        env_ms.append(round(float(env[min(idx, len(env) - 1)]), 5))
    return {
        "attackRms": round(rms_a, 6),
        "attackTailDb": round(20.0 * math.log10(rms_t / rms_a), 2),
        "tailDecay20Sec": round(dec, 4),
        "attackStereo": att_st,
        "tailStereo": tail_st,
        "bandImaging": band_img,
        "tailHarmonicPeak": hpk,
        "slapback": slp,
        "tailCentroidHz": round(ksf.spectral_centroid(tm, SR), 1),
        "tailRolloff85Hz": round(ksf.spectral_rolloff(tm, 0.85, SR), 1),
        "tailBandsDb": _tail_band_balance(tm),
        "relBandsDb": {
            "50_120": round(20.0 * math.log10((float(np.sqrt(np.mean(mid[peak_i + int(0.05 * SR):peak_i + int(0.12 * SR)] ** 2))) + 1e-18) / rms_a), 2),
            "120_200": round(20.0 * math.log10((float(np.sqrt(np.mean(mid[peak_i + int(0.12 * SR):peak_i + int(0.20 * SR)] ** 2))) + 1e-18) / rms_a), 2),
            "200_280": round(20.0 * math.log10((float(np.sqrt(np.mean(mid[peak_i + int(0.20 * SR):min(len(mid), peak_i + int(0.28 * SR))] ** 2))) + 1e-18) / rms_a), 2),
        },
        "tailEnv20ms": env_ms,
        "peak": round(float(np.abs(np.stack([L, R])).max()), 4),
        "rms50": round(float(np.sqrt(np.mean(mid[: int(0.05 * SR)] ** 2))), 4),
    }


def _find_peak_i(mid: np.ndarray) -> int:
    # peak within first 25 ms
    n = int(0.025 * SR)
    return int(np.argmax(np.abs(mid[:n])))


def build(args) -> tuple[np.ndarray, np.ndarray, dict]:
    dry, sr = sf.read(args.dry, always_2d=False)
    assert sr == SR, f"expected {SR} Hz, got {sr}"
    dry = np.asarray(dry, dtype=np.float64)
    if dry.ndim == 2:
        dry = dry.mean(axis=1)
    peak_i = _find_peak_i(dry)
    total_n = int(round(args.length_ms * 1e-3 * SR))
    wetL, wetR, info = build_tail(
        dry,
        peak_i,
        total_n,
        seed=args.seed,
        room_tau=args.room_tau,
        room_fc=args.room_fc,
        room_hp=args.room_hp,
        corr_common=args.corr_common,
        ring_f=args.ring_f,
        ring_tau=args.ring_tau,
        ring_amp=args.ring_amp,
        ring_width=args.ring_width,
        slap_ms=args.slap_ms,
        slap_gain=args.slap_gain,
        low_band_amp=args.low_band_amp,
        low_band_lo=args.low_band_lo,
        low_band_hi=args.low_band_hi,
        low_band_tau=args.low_band_tau,
        low_band_corr=args.low_band_corr,
        fade_in_start_ms=args.fade_in_start_ms,
        fade_in_end_ms=args.fade_in_end_ms,
        eq_anchors=args.eq_anchors,
    )
    dry_pad = np.zeros(total_n)
    m = min(len(dry), total_n)
    dry_pad[:m] = dry[:m]
    # split the stereo wet tail into Mid/Side so we can control both the
    # overall tail level and the exact L/R decorrelation independently
    wetM = 0.5 * (wetL + wetR)
    wetS = 0.5 * (wetL - wetR)
    s, rms_a = solve_tail_scale_window(
        dry_pad, wetM, peak_i, args.target_rel_w0, args.target_rel_w1, args.target_rel_db
    )
    # Calibrate stereo width on the late-room window (where the dry snare is
    # negligible), so the tail matches the wide stereo room of the reference
    # without inflating side energy when the added tail level is low.
    l0 = peak_i + int(0.14 * SR)
    l1 = min(total_n, peak_i + int(0.30 * SR))
    tail_m = dry_pad[l0:l1] + s * wetM[l0:l1]
    m2 = float(np.mean(tail_m**2)) + 1e-18
    s2 = float(np.mean(wetS[l0:l1] ** 2)) + 1e-18
    ratio = 10.0 ** (args.target_late_side_mid_db / 10.0)
    gS = math.sqrt(m2 * ratio / s2)
    mid_total = dry_pad + s * wetM
    L = mid_total + gS * wetS
    R = mid_total - gS * wetS
    # edge fade to zero (last 35 ms)
    fade_n = int(0.035 * SR)
    if fade_n > 1:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n)))
        L[-fade_n:] *= ramp
        R[-fade_n:] *= ramp
    # ensure first sample exactly 0
    L[:1] *= 0.0
    R[:1] *= 0.0
    info.update(
        {
            "peak_i": peak_i,
            "peakTimeSec": round(peak_i / SR, 4),
            "tailScale": round(float(s), 5),
            "sideScale": round(float(gS), 5),
            "attackRms": round(rms_a, 6),
            "dryRms50": round(float(np.sqrt(np.mean(dry_pad[: int(0.05 * SR)] ** 2))), 4),
            "dryPeak": round(float(np.abs(dry).max()), 4),
        }
    )
    return L, R, info


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dry", default=DRY_PATH)
    p.add_argument("--out", default=OUT_PATH)
    p.add_argument("--report", default=REPORT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--length-ms", type=float, default=470.0)
    p.add_argument("--target-attack-tail-db", type=float, default=REF["attackTailDb"])
    p.add_argument("--target-rel-w0", type=float, default=0.20)
    p.add_argument("--target-rel-w1", type=float, default=0.28)
    p.add_argument("--target-rel-db", type=float, default=-38.0)
    p.add_argument("--target-tail-side-mid-db", type=float, default=REF["tailSideMidDb"])
    p.add_argument("--target-late-side-mid-db", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--room-tau", type=float, default=0.20)
    p.add_argument("--room-fc", type=float, default=11000.0)
    p.add_argument("--room-hp", type=float, default=70.0)
    p.add_argument("--corr-common", type=float, default=0.37)
    p.add_argument("--ring-f", type=float, default=153.1)
    p.add_argument("--ring-tau", type=float, default=0.12)
    p.add_argument("--ring-amp", type=float, default=1.2)
    p.add_argument("--ring-width", type=float, default=1.0)
    p.add_argument("--slap-ms", type=float, default=81.0)
    p.add_argument("--slap-gain", type=float, default=0.2)
    p.add_argument("--low-band-amp", type=float, default=0.0)
    p.add_argument("--low-band-lo", type=float, default=70.0)
    p.add_argument("--low-band-hi", type=float, default=150.0)
    p.add_argument("--low-band-tau", type=float, default=0.10)
    p.add_argument("--low-band-corr", type=float, default=0.9)
    p.add_argument("--fade-in-start-ms", type=float, default=100.0)
    p.add_argument("--fade-in-end-ms", type=float, default=150.0)
    p.add_argument(
        "--eq-anchors",
        type=str,
        default="20:-1.0,150:-1.2,500:-0.6,1500:3.5,3000:2.8,6000:1.6,12000:0.9",
        help="comma list of freq:gain_db broad EQ anchors on the wet tail",
    )
    return p.parse_args()


def _parse_eq(s: str) -> list[tuple[float, float]]:
    out = []
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        f, g = item.split(":")
        out.append((float(f), float(g)))
    return out


def main() -> int:
    args = _parse_args()
    args.eq_anchors = _parse_eq(args.eq_anchors) if args.eq_anchors else None
    L, R, info = build(args)
    peak_i = info["peak_i"]
    m = measure(L, R, peak_i)
    report = {"reference": REF, "synthesis": info, "measured": m}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1))

    rows = [
        ("attack/tail dB", REF["attackTailDb"], m["attackTailDb"]),
        ("tail side/mid dB", REF["tailSideMidDb"], m["tailStereo"].get("sideMidDb")),
        ("tail corr LR", REF["tailCorrLR"], m["tailStereo"].get("corrLR")),
        ("attack side/mid dB", -22.06, m["attackStereo"].get("sideMidDb")),
        ("attack corr LR", 0.9885, m["attackStereo"].get("corrLR")),
        ("tail centroid Hz", REF["tailCentroidHz"], m["tailCentroidHz"]),
        ("tail rolloff85 Hz", REF["tailRolloff85Hz"], m["tailRolloff85Hz"]),
        ("tail peak Hz", REF["tailPeakHz"], m["tailHarmonicPeak"].get("peakHz")),
        ("tail peak Q", REF["tailPeakQ"], m["tailHarmonicPeak"].get("q")),
        ("tail peak prominence", REF["tailPeakProminenceDb"], m["tailHarmonicPeak"].get("prominenceDb")),
        ("slapback lag ms", REF["slapbackLagMs"], m["slapback"].get("bestLagMs")),
        ("slapback corr", REF["slapbackCorr"], m["slapback"].get("bestCorr")),
        ("tail <150 dB", REF["tailBandsDb"]["lt150"], m["tailBandsDb"]["lt150"]),
        ("tail 150-800 dB", REF["tailBandsDb"]["150_800"], m["tailBandsDb"]["150_800"]),
        ("tail 800-4k dB", REF["tailBandsDb"]["800_4k"], m["tailBandsDb"]["800_4k"]),
        ("tail >4k dB", REF["tailBandsDb"]["gt4k"], m["tailBandsDb"]["gt4k"]),
    ]
    print(f"{'metric':<26}{'ref':>10}{'ours':>10}")
    for name, r, o in rows:
        print(f"{name:<26}{str(r):>10}{str(o):>10}")
    print("\ntail band imaging (side/mid dB, corr):")
    for k in ("lt150", "150_800", "800_4k", "gt4k"):
        b = m["bandImaging"][k]
        refb = {
            "lt150": (-4.755, 0.5175),
            "150_800": (0.27, -0.0325),
            "800_4k": (-0.395, 0.046),
            "gt4k": (-1.6, 0.182),
        }[k]
        print(
            f"  {k:<8} ref {refb[0]:+6.2f}/{refb[1]:+5.3f}   "
            f"ours {b['tail'].get('sideMidDb'):+6.2f}/{b['tail'].get('corrLR'):+5.3f}"
        )
    print(f"\npeak {m['peak']}  rms50 {m['rms50']}  attackRms {m['attackRms']}  tailScale {info['tailScale']}")
    print("relBandsDb (50-120/120-200/200-280):", m["relBandsDb"])

    if args.write:
        out = np.stack([L, R], axis=1)
        sf.write(args.out, out, SR, subtype="PCM_24")
        i = sf.info(args.out)
        print(f"wrote {args.out}: {i.channels}ch {i.samplerate} Hz {i.duration:.3f}s {i.subtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
