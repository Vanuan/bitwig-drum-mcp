#!/usr/bin/env python3
"""Fit parametric synthesized drum one-shots to isolated source hits.

This does NOT slice the source stem. Each output sample is synthesized from a
parametric model (pitch-swept sine, modal sine banks, shaped noise, exponential
envelopes, saturation) whose parameters are optimized so its spectral profile,
envelope and decay match a clean isolated hit from the reference drum stem.

Models per class:
  kick         pitch-swept sine + band-noise click + tanh drive
  snare        two-mode body + band-noise crack + broadband click
  snare_ghost  same snare model, independently fitted to a high-band hit
  hh_closed    three-band shaped noise + fast exponential decay
  hh_open      three-band shaped noise + slow exponential decay
  perc         two-mode low body + band-noise click

Usage (from drum-mcp):
  .venv/bin/python scripts/synth_drum_match.py \
      --source "/home/john/Downloads/2 Drums.mp3" \
      --out-dir "/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp" \
      --report /tmp/drumsmcp-dsp/analysis/synth-fit-report.json

Note: the reference source is an MP3 whose header duration is corrupt
(1050.03 s reported, 185.78 s decoded). Hit times below are decoded-source
seconds taken from the 550-hit pattern extraction.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SR = 48000
N_FFT = 2048
HOP = 512

# Clean isolated reference hits (decoded source seconds). Chosen from the
# 550-hit pattern by SNR / isolation and by having features near the class
# medians. "fit_sec" is the window used for spectral shape; "dur" is the full
# generated one-shot length.
BODY_MIN_SEC = 17.0
BODY_MAX_SEC = 160.0

# Multi-hit fitting: each class is fitted against the median spectrum/envelope/
# crest of several clean, body-of-song hits (not one isolated hit). `fit_sec` is
# the per-hit analysis window, `min_gap` the minimum gap to the next event so the
# window stays clean, and `ref_count` the target number of hits.
CLASSES = {
    "kick": {
        "fit_sec": 0.30,
        "dur": 0.65,
        "model": "kick",
        "seed": 11,
        "pre_delay_sec": 0.0,
        "ref_count": 6,
        "min_gap": 0.40,
        "snr_min": 15.0,
    },
    "snare": {
        "fit_sec": 0.18,
        "dur": 0.40,
        "model": "snare",
        "seed": 22,
        "pre_delay_sec": 0.0,
        "ref_count": 6,
        "min_gap": 0.26,
        "snr_min": 15.0,
    },
    "snare_ghost": {
        "fit_sec": 0.13,
        "dur": 0.28,
        "model": "snare",
        "seed": 33,
        "pre_delay_sec": 0.0,
        "ref_count": 6,
        "min_gap": 0.19,
        "snr_min": 5.0,
    },
    "hh_closed": {
        "fit_sec": 0.09,
        "dur": 0.18,
        "model": "hat",
        "seed": 44,
        "pre_delay_sec": 0.0,
        "ref_count": 6,
        "min_gap": 0.16,
        "snr_min": 8.0,
        "max_low_frac": 0.05,
    },
    # Open hats are almost always followed by a closed hat a 16th later, which
    # chokes them; only hits with a long following gap give a clean decay. The
    # 0.55 s window needs >= 0.60 s of clean tail, so the fit uses the single
    # isolated open hat (5.8 s gap at 41.668 s) and rejects bleed-contaminated
    # candidates via max_low_frac.
    "hh_open": {
        "fit_sec": 0.55,
        "dur": 0.85,
        "model": "hat",
        "seed": 55,
        "pre_delay_sec": 0.0,
        "ref_count": 3,
        "min_gap": 0.60,
        "snr_min": 0.0,
        "max_low_frac": 0.05,
    },
    # perc has only two detections in the whole stem; use both.
    "perc": {
        "fit_sec": 0.12,
        "dur": 0.32,
        "model": "perc",
        "seed": 66,
        "pre_delay_sec": 0.0,
        "ref_count": 2,
        "min_gap": 0.15,
        "snr_min": -5.0,
    },
}

BOUNDS = {
    "kick": [
        ("fs", 70.0, 260.0),
        ("fe", 34.0, 95.0),
        ("t_pitch", 0.004, 0.09),
        ("t_amp", 0.02, 0.30),
        ("attack", 0.0002, 0.012),
        ("harm", 0.0, 0.6),
        ("click_amp", 0.0, 1.5),
        ("click_lo", 400.0, 6000.0),
        ("click_hi", 3000.0, 15000.0),
        ("click_tau", 0.0006, 0.030),
    ],
    "snare": [
        ("f_body", 120.0, 260.0),
        ("r2", 1.3, 2.8),
        ("tau_body", 0.025, 0.20),
        ("body_amp", 0.2, 2.5),
        ("body_attack", 0.0004, 0.012),
        ("noise_amp", 0.02, 2.5),
        ("noise_lo", 500.0, 4000.0),
        ("noise_hi", 3000.0, 15000.0),
        ("tau_noise", 0.01, 0.16),
        ("noise_attack", 0.0004, 0.03),
        ("click_amp", 0.0, 1.5),
        ("click_tau", 0.0005, 0.012),
    ],
    "hat": [
        ("g_mid", 0.0, 2.0),
        ("g_high", 0.0, 2.5),
        ("g_air", 0.0, 2.5),
        ("tau", 0.008, 0.55),
        ("attack", 0.0002, 0.01),
        ("edge", 3.0, 14.0),
    ],
    "perc": [
        ("f1", 80.0, 300.0),
        ("r2", 1.2, 2.6),
        ("tau", 0.015, 0.20),
        ("amp2", 0.0, 1.0),
        ("noise_amp", 0.0, 1.2),
        ("noise_lo", 300.0, 4000.0),
        ("noise_hi", 3000.0, 14000.0),
        ("noise_tau", 0.001, 0.04),
        ("attack", 0.0002, 0.01),
    ],
}

# Bounds for the hat model vary between closed and open.
HAT_BOUNDS = {
    "hh_closed": [
        ("g_mid", 0.0, 2.0),
        ("g_high", 0.0, 2.5),
        ("g_air", 0.0, 2.5),
        ("tau", 0.004, 0.06),
        ("attack", 0.0002, 0.006),
        ("edge", 6.0, 14.0),
    ],
    "hh_open": [
        ("g_mid", 0.0, 2.0),
        ("g_high", 0.0, 2.5),
        ("g_air", 0.0, 2.5),
        ("tau", 0.05, 0.40),
        ("attack", 0.0002, 0.012),
        ("edge", 6.0, 14.0),
    ],
}

MEL_BASIS = None
MEL_FREQS = None
HAT_MEL_MIN_HZ = 1000.0
# Source pattern velocity = sqrt(rms50 / v_ref) (p90 rms50 over the stem).
# Normalizing every generated sample's first-50 ms RMS to v_ref keeps class
# levels consistent with the source when Bitwig scales velocity quadratically.
TARGET_RMS50 = 0.19
FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)


def _mel_basis():
    global MEL_BASIS, MEL_FREQS
    if MEL_BASIS is None:
        import librosa

        MEL_BASIS = librosa.filters.mel(
            sr=SR, n_fft=N_FFT, n_mels=32, fmin=40.0, fmax=16000.0
        )
        MEL_FREQS = librosa.mel_frequencies(n_mels=32, fmin=40.0, fmax=16000.0)
    return MEL_BASIS


def _mel_err(syn_mel: np.ndarray, ref_mel: np.ndarray, is_hat: bool) -> float:
    if is_hat:
        # Below 1 kHz the reference hat window contains bleed from other
        # instruments in the stem; a synthesized hat must not reproduce it.
        sel = MEL_FREQS >= HAT_MEL_MIN_HZ
        return float(np.mean(np.abs(syn_mel[sel] - ref_mel[sel])))
    return float(
        np.mean(
            np.abs(
                np.maximum(syn_mel, MEL_FLOOR_DB) - np.maximum(ref_mel, MEL_FLOOR_DB)
            )
        )
    )


def _band_mask(freqs: np.ndarray, lo: float, hi: float, edge: float) -> np.ndarray:
    fl = np.maximum(freqs, 1e-3)
    up = 1.0 / (1.0 + (lo / fl) ** edge)
    down = 1.0 / (1.0 + (fl / hi) ** edge)
    return up * down


def _band_noise(n: int, sr: int, lo: float, hi: float, rng, edge: float = 8.0) -> np.ndarray:
    w = rng.standard_normal(n)
    W = np.fft.rfft(w)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = _band_mask(freqs, lo, hi, edge)
    y = np.fft.irfft(W * mask, n=n)
    rms = float(np.sqrt(np.mean(y * y))) + 1e-12
    return y / rms


def _env_attack(t: np.ndarray, attack: float) -> np.ndarray:
    return 1.0 - np.exp(-t / max(attack, 1e-6))


# ---------------------------------------------------------------------------
# Parametric models
# ---------------------------------------------------------------------------


def synth_kick(p: dict, dur: float, sr: int, seed: int) -> np.ndarray:
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    f = p["fe"] + (p["fs"] - p["fe"]) * np.exp(-t / p["t_pitch"])
    phase = 2.0 * math.pi * np.cumsum(f) / sr
    # Mild second-harmonic enrichment instead of tanh saturation: tanh clipped
    # the transient and flattened the kick's crest factor below a sine wave.
    body = (
        np.sin(phase) + p.get("harm", 0.0) * np.sin(2.0 * phase + 0.35)
    ) * _env_attack(t, p["attack"]) * np.exp(-t / p["t_amp"])
    body = body / (np.max(np.abs(body)) + 1e-12)
    click = _band_noise(n, sr, p["click_lo"], p["click_hi"], rng, edge=6.0)
    click = click * np.exp(-t / p["click_tau"]) * p["click_amp"]
    return body + click


def synth_snare(p: dict, dur: float, sr: int, seed: int) -> np.ndarray:
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    a1 = _env_attack(t, p["body_attack"]) * np.exp(-t / p["tau_body"])
    body = (
        np.sin(2.0 * math.pi * p["f_body"] * t)
        + 0.55 * np.sin(2.0 * math.pi * p["f_body"] * p["r2"] * t + 0.4)
    ) * a1
    body = body / (np.max(np.abs(body)) + 1e-12)
    crack = _band_noise(n, sr, p["noise_lo"], p["noise_hi"], rng, edge=6.0)
    crack = crack * _env_attack(t, p["noise_attack"]) * np.exp(-t / p["tau_noise"])
    click = _band_noise(n, sr, 1200.0, 15000.0, rng, edge=5.0)
    click = click * np.exp(-t / p["click_tau"])
    x = p["body_amp"] * body + p["noise_amp"] * crack + p["click_amp"] * click
    return x


def synth_hat(p: dict, dur: float, sr: int, seed: int) -> np.ndarray:
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    edge = p.get("edge", 8.0)
    mid = _band_noise(n, sr, 1200.0, 5000.0, rng, edge=edge)
    high = _band_noise(n, sr, 5000.0, 9000.0, rng, edge=edge)
    air = _band_noise(n, sr, 9000.0, 15500.0, rng, edge=edge)
    x = p["g_mid"] * mid + p["g_high"] * high + p["g_air"] * air
    x = x * _env_attack(t, p["attack"]) * np.exp(-t / p["tau"])
    return x


def synth_perc(p: dict, dur: float, sr: int, seed: int) -> np.ndarray:
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    env = _env_attack(t, p["attack"]) * np.exp(-t / p["tau"])
    body = (np.sin(2.0 * math.pi * p["f1"] * t) + p["amp2"] * np.sin(
        2.0 * math.pi * p["f1"] * p["r2"] * t + 0.5
    )) * env
    body = body / (np.max(np.abs(body)) + 1e-12)
    noise = _band_noise(n, sr, p["noise_lo"], p["noise_hi"], rng, edge=6.0)
    noise = noise * np.exp(-t / p["noise_tau"])
    x = body + p["noise_amp"] * noise
    return x


SYNTHS = {
    "kick": synth_kick,
    "snare": synth_snare,
    "hat": synth_hat,
    "perc": synth_perc,
}


def render_synth(model: str, params: dict, dur: float, seed: int) -> np.ndarray:
    return SYNTHS[model](params, dur, SR, seed)


# ---------------------------------------------------------------------------
# Metrics (fast + report-grade)
# ---------------------------------------------------------------------------


def _stft_power(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if len(y) < N_FFT:
        y = np.pad(y, (0, N_FFT - len(y)))
    pad = N_FFT // 2
    yp = np.pad(y, (pad, pad), mode="reflect")
    n_frames = 1 + (len(yp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    win = np.hanning(N_FFT)
    frames = yp[idx] * win[None, :]
    spec = np.fft.rfft(frames, axis=1)
    return np.abs(spec) ** 2, np.abs(spec)


def _spectral_all(y: np.ndarray) -> tuple[np.ndarray, dict, float]:
    """One STFT pass -> (32-mel dB profile, 6-band dB profile, centroid)."""
    power, mag = _stft_power(y)
    mean_power = power.mean(axis=0)
    mel = _mel_basis() @ mean_power
    mel_db = 10.0 * np.log10(mel + 1e-12)
    mel_db = np.clip(mel_db - np.max(mel_db), -80.0, 0.0)
    freqs = FREQS
    total = float(mean_power[(freqs >= 20.0) & (freqs <= 16000.0)].sum()) + 1e-12
    bands = [
        ("sub", 20, 60),
        ("low", 60, 150),
        ("lowMid", 150, 400),
        ("mid", 400, 2000),
        ("high", 2000, 6000),
        ("air", 6000, 16000),
    ]
    band_db = {}
    for name, lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        frac = float(mean_power[mask].sum()) / total
        band_db[name] = 10.0 * math.log10(max(frac, 1e-9))
    den = mag.sum(axis=1) + 1e-12
    # Per-frame mean centroid is dominated by near-silent tail frames (whose
    # spectrum is just noise floor / MP3 residue). Use the global magnitude
    # spectrum instead: the same definition, but energy-weighted over the hit.
    mean_mag = mag.mean(axis=0)
    centroid = float((mean_mag * freqs).sum() / (mean_mag.sum() + 1e-12))
    return mel_db, band_db, centroid


def _mel_db(y: np.ndarray) -> np.ndarray:
    return _spectral_all(y)[0]


def _band_db(y: np.ndarray) -> dict:
    return _spectral_all(y)[1]


def _centroid_hz(y: np.ndarray) -> float:
    return _spectral_all(y)[2]


def _zcr(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    if len(y) < 2:
        return 0.0
    return float(np.mean(np.abs(np.diff(np.signbit(y).astype(np.int8))) > 0))


def _rms_env(y: np.ndarray, win_sec: float = 0.005) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    w = max(1, int(round(win_sec * SR)))
    if len(y) < w:
        return np.zeros(1)
    # O(n) moving RMS via cumulative sums (np.convolve with a 240-sample
    # kernel per objective call was the dominant cost of the fit).
    cs = np.concatenate(([0.0], np.cumsum(y * y)))
    energy = (cs[w:] - cs[:-w]) / w
    hop = max(1, w // 2)
    return np.sqrt(np.maximum(energy[::hop], 0.0))


def _decay_sec(env: np.ndarray, hop_sec: float, db_drop: float = 20.0) -> float:
    if len(env) == 0:
        return 0.0
    peak_i = int(np.argmax(env))
    peak_v = float(env[peak_i]) + 1e-12
    thresh = peak_v * (10.0 ** (-db_drop / 20.0))
    after = np.where(env[peak_i:] < thresh)[0]
    if len(after):
        return float(after[0] * hop_sec)
    return float((len(env) - peak_i) * hop_sec)


def _env_corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n < 2:
        return 0.0
    a = a[:n]
    b = b[:n]
    # align at envelope peak
    ia = int(np.argmax(a))
    ib = int(np.argmax(b))
    lag = ib - ia
    if lag > 0:
        a = a[lag:]
        b = b[: len(a)]
    elif lag < 0:
        b = b[-lag:]
        a = a[: len(b)]
    n = min(len(a), len(b))
    if n < 2:
        return 0.0
    a = a[:n]
    b = b[:n]
    db_a = 20.0 * np.log10(a / (a.max() + 1e-12) + 1e-6)
    db_b = 20.0 * np.log10(b / (b.max() + 1e-12) + 1e-6)
    db_a = np.clip(db_a, -45.0, 0.0)
    db_b = np.clip(db_b, -45.0, 0.0)
    if db_a.std() < 1e-9 or db_b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(db_a, db_b)[0, 1])


def _wave_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 480) -> float:
    n = min(len(a), len(b))
    if n < 64:
        return 0.0
    a = a[:n]
    b = b[:n]
    a = a - a.mean()
    b = b - b.mean()
    best = -1.0
    for lag in range(-max_lag, max_lag + 1, 8):
        if lag >= 0:
            x, y = a[lag:], b[: n - lag]
        else:
            x, y = a[: n + lag], b[-lag:]
        if len(x) < 64:
            continue
        d = float(np.linalg.norm(x) * np.linalg.norm(y)) + 1e-12
        c = abs(float(np.dot(x, y)) / d)
        if c > best:
            best = c
    return best


# ---------------------------------------------------------------------------
# Reference extraction & fitting
# ---------------------------------------------------------------------------


def _find_peak(y: np.ndarray, t: float, sr: int, search_sec: float = 0.06) -> float:
    a = int(max(0, (t - 0.005) * sr))
    b = int(min(len(y), (t + search_sec) * sr))
    seg = y[a:b].astype(np.float64)
    hop = max(1, int(0.001 * sr))
    env = np.sqrt(np.convolve(seg * seg, np.ones(hop) / hop, mode="same")[::hop])
    return float(a + int(np.argmax(env)) * hop) / sr


def _class_bounds(cls: str) -> list:
    cfg = CLASSES[cls]
    if cfg["model"] == "hat":
        return HAT_BOUNDS[cls]
    return BOUNDS[cfg["model"]]


def _parse_params(cls: str, x: np.ndarray) -> dict:
    bounds = _class_bounds(cls)
    return {name: float(v) for (name, _lo, _hi), v in zip(bounds, x)}


def _rms(y: np.ndarray, t0: float, t1: float, sr: int) -> float:
    a = max(0, int(round(t0 * sr)))
    b = max(a, int(round(t1 * sr)))
    seg = y[a:b]
    return float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0


def _hit_matches(h: dict, cls: str) -> bool:
    if cls == "snare_ghost":
        return h.get("hitClass") == "snare" and h.get("sourceBand") == "high"
    if cls == "snare":
        return h.get("hitClass") == "snare" and h.get("sourceBand") != "high"
    return h.get("hitClass") == cls


def _hit_feature_vector(h: dict) -> np.ndarray:
    f = h.get("features") or {}
    return np.array(
        [
            math.log(max(float(f.get("centroidHz", 1.0)), 1.0)),
            math.log(max(float(f.get("decaySec", 1e-3)), 1e-3)),
            float(f.get("lowFrac", 0.0)),
            float(f.get("lowMidFrac", 0.0)),
            float(f.get("midFrac", 0.0)),
            float(f.get("highFrac", 0.0)),
        ],
        dtype=np.float64,
    )


def _crest_ratio_source(y: np.ndarray, t: float, sr: int) -> float:
    r50 = _rms(y, t, t + 0.05, sr)
    a = max(0, int(round((t - 0.01) * sr)))
    b = min(len(y), int(round((t + 0.08) * sr)))
    peak = float(np.max(np.abs(y[a:b]))) if b > a else 0.0
    return peak / (r50 + 1e-12)


def _crest_ratio_synth(y: np.ndarray) -> float:
    n50 = max(1, int(round(0.05 * SR)))
    r50 = float(np.sqrt(np.mean(y[:n50] ** 2))) + 1e-12
    b = min(len(y), int(round(0.08 * SR)))
    peak = float(np.max(np.abs(y[:b]))) if b > 0 else 0.0
    return peak / r50


def _low_frac(y: np.ndarray, t: float, sr: int, fit_sec: float) -> float:
    """Fraction of segment power below 1 kHz (bleed / body contamination)."""
    peak_t = _find_peak(y, t, sr)
    start = int(max(0, round((peak_t - 0.008) * sr)))
    end = start + int(round(fit_sec * sr))
    seg = y[start:end].astype(np.float64)
    if len(seg) < 256:
        return 1.0
    power, _mag = _stft_power(seg)
    mean_power = power.mean(axis=0)
    total = float(mean_power[(FREQS >= 20.0) & (FREQS < 16000.0)].sum()) + 1e-12
    low = float(mean_power[(FREQS >= 20.0) & (FREQS < 1000.0)].sum())
    return low / total


def _select_reference_hits(
    pattern_hits: list,
    y: np.ndarray,
    sr: int,
    cls: str,
    cfg: dict,
) -> list:
    """Pick clean, representative hits from the body of the song."""
    all_hits = sorted(pattern_hits, key=lambda h: float(h["sourceTimeSec"]))
    times = np.array([float(h["sourceTimeSec"]) for h in all_hits], dtype=float)
    cands = [
        h
        for h in all_hits
        if _hit_matches(h, cls)
        and BODY_MIN_SEC <= float(h["sourceTimeSec"]) <= BODY_MAX_SEC
    ]
    if not cands:
        raise ValueError(f"no body candidates for class {cls!r}")
    feats = np.stack([_hit_feature_vector(h) for h in cands])
    med = np.median(feats, axis=0)
    scale = np.maximum(feats.std(axis=0), 1e-3)
    rows = []
    for h in cands:
        t = float(h["sourceTimeSec"])
        nxt = times[times > t + 1e-3]
        gap = float(nxt[0] - t) if len(nxt) else 99.0
        pre = _rms(y, t - 0.04, t - 0.015, sr)
        hit = _rms(y, t, t + 0.05, sr)
        snr = 20.0 * math.log10((hit + 1e-12) / (pre + 1e-12))
        d = float(np.mean(np.abs((_hit_feature_vector(h) - med) / scale)))
        lowfrac = None
        if cfg.get("max_low_frac") is not None:
            lowfrac = _low_frac(y, t, sr, float(cfg["fit_sec"]))
        rows.append({"hit": h, "gap": gap, "snr": snr, "d": d, "lowfrac": lowfrac})
    min_gap = float(cfg.get("min_gap", 0.2))
    snr_min = float(cfg.get("snr_min", -99.0))
    max_low = cfg.get("max_low_frac")

    def _purity_ok(r: dict) -> bool:
        return max_low is None or r["lowfrac"] <= max_low

    passing = [
        r
        for r in rows
        if r["gap"] >= min_gap and r["snr"] >= snr_min and _purity_ok(r)
    ]
    if not passing:
        passing = [r for r in rows if r["gap"] >= min_gap and _purity_ok(r)]
    if not passing:
        passing = [r for r in rows if r["gap"] >= min_gap]
    if not passing:
        passing = rows
    passing.sort(
        key=lambda r: r["d"]
        - 0.15 * min(r["gap"], 0.8) / 0.8
        - 0.005 * min(r["snr"], 40.0)
    )
    return passing[: int(cfg.get("ref_count", 6))]


def _target_from_segments(segments: list, crests: list) -> dict:
    """Build a median target profile across several reference hits."""
    hop_sec = (max(1, int(round(0.005 * SR))) // 2) / SR
    mels = []
    band_rows = []
    cents = []
    zcrs = []
    envs = []
    decays = []
    band_keys = None
    for seg in segments:
        mel, band, centroid = _spectral_all(seg)
        if band_keys is None:
            band_keys = list(band.keys())
        env = _rms_env(seg)
        mels.append(mel)
        band_rows.append([band[k] for k in band_keys])
        cents.append(centroid)
        zcrs.append(_zcr(seg))
        envs.append(env)
        decays.append(_decay_sec(env, hop_sec, 20.0))
    n_env = min(len(e) for e in envs)
    envs = [e[:n_env] for e in envs]
    band_arr = np.stack(band_rows)
    return {
        "melDb": np.median(np.stack(mels), axis=0),
        "bandDb": {
            k: float(np.median(band_arr[:, i])) for i, k in enumerate(band_keys or [])
        },
        "centroid": float(np.median(cents)),
        "zcr": float(np.median(zcrs)),
        "env": np.median(np.stack(envs), axis=0),
        "hopSec": hop_sec,
        "decay": float(np.median(decays)),
        "crest": float(np.median(crests)),
        "peak": float(np.median([float(np.max(np.abs(s))) for s in segments])),
        "rms": float(np.median([float(np.sqrt(np.mean(s * s))) for s in segments])),
        "nHits": len(segments),
    }


MEL_FLOOR_DB = -60.0
BAND_FLOOR_DB = -45.0
HAT_MEL_FLOOR_DB = -45.0
HAT_BAND_FLOOR_DB = -25.0


def _floors(is_hat: bool) -> tuple[float, float]:
    return (HAT_MEL_FLOOR_DB, HAT_BAND_FLOOR_DB) if is_hat else (MEL_FLOOR_DB, BAND_FLOOR_DB)


def _make_objective(cls: str, model: str, seed: int, target: dict):
    fit_sec = CLASSES[cls]["fit_sec"]
    n_fit = int(round(fit_sec * SR))
    # Generate only the evaluation window during optimization: the objective
    # truncates to n_fit anyway, and shorter buffers cut FFT cost nearly 2x.
    dur_fit = fit_sec
    is_hat = model == "hat"
    mel_floor, band_floor = _floors(is_hat)
    ref_band = np.maximum(
        np.array(list(target["bandDb"].values()), dtype=np.float64), band_floor
    )
    ref_mel = target["melDb"]
    ref_cent = max(target["centroid"], 1.0)
    ref_decay = max(target["decay"], 0.004)
    ref_zcr = max(target["zcr"], 0.02)
    ref_crest = max(target["crest"], 0.5)
    hop_sec = target["hopSec"]

    def objective(x):
        p = _parse_params(cls, x)
        try:
            y = render_synth(model, p, dur_fit, seed)
        except Exception:
            return 50.0
        if not np.all(np.isfinite(y)):
            return 50.0
        y = y[:n_fit]
        if len(y) < n_fit:
            y = np.pad(y, (0, n_fit - len(y)))
        if float(np.max(np.abs(y))) < 1e-9:
            return 50.0
        mel, band_dict, cent = _spectral_all(y)
        l_mel = _mel_err(mel, ref_mel, is_hat)
        band = np.maximum(
            np.array(list(band_dict.values()), dtype=np.float64), band_floor
        )
        l_band = float(np.sqrt(np.mean((band - ref_band) ** 2)))
        env = _rms_env(y)
        decay = _decay_sec(env, hop_sec, 20.0)
        l_decay = abs(math.log((decay + 0.002) / (ref_decay + 0.002)))
        corr = _env_corr(target["env"], env)
        l_env = max(0.0, 1.0 - corr)
        l_cent = 0.0 if is_hat else abs(math.log((cent + 10.0) / (ref_cent + 10.0)))
        zcr = _zcr(y)
        l_zcr = abs(math.log((zcr + 0.02) / (ref_zcr + 0.02)))
        crest = _crest_ratio_synth(y)
        l_crest = abs(math.log((crest + 0.05) / (ref_crest + 0.05)))
        return (
            0.40 * (l_mel / 8.0)
            + 0.17 * (l_band / 6.0)
            + 0.14 * l_decay
            + 0.14 * l_env
            + 0.05 * l_cent
            + 0.03 * l_zcr
            + 0.07 * l_crest
        )

    return objective


def fit_class(
    y: np.ndarray,
    sr: int,
    cls: str,
    pattern_hits: list,
    maxiter: int = 90,
    popsize: int = 12,
    target_rms50: float = TARGET_RMS50,
) -> dict:
    from scipy.optimize import differential_evolution

    cfg = CLASSES[cls]
    model = cfg["model"]
    n_fit = int(round(cfg["fit_sec"] * SR))
    selected = _select_reference_hits(pattern_hits, y, sr, cls, cfg)
    segments = []
    crests = []
    ref_peaks = []
    ref_rms50 = []
    hit_info = []
    for r in selected:
        h = r["hit"]
        t = float(h["sourceTimeSec"])
        peak_t = _find_peak(y, t, sr)
        # Align the median window on the hit peak but keep ~8 ms of pre-peak
        # attack so the rising edge is part of the fitted spectral/envelope
        # target instead of being truncated at the peak.
        start = int(max(0, round((peak_t - 0.008) * sr)))
        end = start + n_fit
        if end > len(y):
            seg = y[start:].astype(np.float64)
            seg = np.pad(seg, (0, n_fit - len(seg)))
        else:
            seg = y[start:end].astype(np.float64)
        segments.append(seg)
        cr = _crest_ratio_source(y, t, sr)
        crests.append(cr)
        a = max(0, int(round((t - 0.01) * sr)))
        b = min(len(y), int(round((t + 0.08) * sr)))
        ref_peaks.append(float(np.max(np.abs(y[a:b]))) if b > a else 0.0)
        ref_rms50.append(_rms(y, t, t + 0.05, sr))
        hit_info.append(
            {
                "timeSec": round(t, 4),
                "beats": round(float(h.get("beats", 0.0)), 4),
                "velocity": round(float(h.get("velocity", 0.0)), 3),
                "peakTimeSec": round(peak_t, 4),
                "crest": round(cr, 3),
                "gapSec": round(float(r["gap"]), 3),
                "snrDb": round(float(r["snr"]), 1),
            }
        )
    target = _target_from_segments(segments, crests)

    bounds = _class_bounds(cls)
    bounds_tuples = [(lo, hi) for _n, lo, hi in bounds]
    obj = _make_objective(cls, model, cfg["seed"], target)

    res = differential_evolution(
        obj,
        bounds_tuples,
        seed=cfg["seed"],
        maxiter=maxiter,
        popsize=popsize,
        tol=0.002,
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=True,
        init="sobol",
        workers=1,
    )
    best = _parse_params(cls, res.x)
    core = render_synth(model, best, cfg["dur"], cfg["seed"])
    # Gentle end fade to guarantee no truncation click.
    fade = min(len(core) // 8, int(0.01 * SR))
    if fade > 1:
        core[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade)))
    pre_delay = max(0.0, float(cfg.get("pre_delay_sec", 0.0)))
    pre = int(round(pre_delay * SR))
    y_syn = np.concatenate([np.zeros(pre), core]) if pre > 0 else core.copy()
    # Scale the generated hit so its first-50 ms RMS (from note trigger) equals
    # the source pattern's velocity reference v_ref (0.19).
    n50 = max(1, int(0.05 * SR))
    rms50_raw = float(np.sqrt(np.mean(y_syn[:n50] ** 2))) + 1e-12
    scale = target_rms50 / rms50_raw
    y_syn = y_syn * scale
    core = core * scale
    peak_max = float(np.max(np.abs(y_syn)))
    if peak_max > 0.999:
        y_syn = y_syn * (0.999 / peak_max)
        core = core * (0.999 / peak_max)
    y_syn = np.clip(y_syn, -0.999, 0.999)

    y_fit = core[:n_fit]
    reported = _fit_metrics(target, y_fit, segments, is_hat=model == "hat")
    return {
        "class": cls,
        "model": model,
        "refCount": len(segments),
        "refTimesSec": [info["timeSec"] for info in hit_info],
        "refHits": hit_info,
        "params": best,
        "fitLoss": round(float(res.fun), 4),
        "fitEval": int(getattr(res, "nfev", 0)),
        "preDelaySec": pre_delay,
        "samplePeak": round(float(np.max(np.abs(y_syn))), 5),
        "sampleRms50": round(float(np.sqrt(np.mean(y_syn[:n50] ** 2))), 5),
        "sampleCrest": round(float(np.max(np.abs(y_syn)) / (np.sqrt(np.mean(y_syn[:n50] ** 2)) + 1e-12)), 3),
        "refPeak": round(float(np.median(ref_peaks)), 5),
        "refRms50": round(float(np.median(ref_rms50)), 5),
        "refCrest": round(float(np.median(crests)), 3),
        "sampleRmsDb": round(20.0 * math.log10(float(np.sqrt(np.mean(y_syn * y_syn))) + 1e-12), 2),
        "sampleDurationSec": round(len(y_syn) / SR, 4),
        "metrics": reported,
        "sample": y_syn,
    }


def _fit_metrics(target: dict, syn: np.ndarray, ref_segments: list, is_hat: bool = False) -> dict:
    syn_mel, syn_band, syn_cent = _spectral_all(syn)
    ref_band = target["bandDb"]
    mel_floor, band_floor = _floors(is_hat)
    hop_sec = target["hopSec"]
    env_r = target["env"]
    env_s = _rms_env(syn)
    band_err = [
        max(syn_band[k], band_floor) - max(ref_band[k], band_floor)
        for k in ref_band
    ]
    mel_err = _mel_err(syn_mel, target["melDb"], is_hat)
    wave_corrs = [_wave_corr(seg, syn) for seg in ref_segments]
    return {
        "bandRefDb": {k: round(v, 2) for k, v in ref_band.items()},
        "bandSynthDb": {k: round(v, 2) for k, v in syn_band.items()},
        "bandDiffDb": {k: round(syn_band[k] - ref_band[k], 2) for k in ref_band},
        "bandRmsErrorDb": round(float(np.sqrt(np.mean(np.square(band_err)))), 2),
        "bandFloorDb": band_floor,
        "melMeanAbsErrorDb": round(mel_err, 2),
        "melFloorDb": mel_floor,
        "melMinHz": HAT_MEL_MIN_HZ if is_hat else 0.0,
        "centroidHzRef": round(float(target["centroid"]), 1),
        "centroidHzSynth": round(float(syn_cent), 1),
        "zcrRef": round(float(target["zcr"]), 4),
        "zcrSynth": round(_zcr(syn), 4),
        "decaySecRef": round(float(target["decay"]), 4),
        "decaySecSynth": round(_decay_sec(env_s, hop_sec, 20.0), 4),
        "envelopeCorrelation": round(_env_corr(env_r, env_s), 3),
        "waveformCorrelation": round(float(np.median(wave_corrs)), 3),
        "crestRef": round(float(target["crest"]), 3),
        "crestSynth": round(_crest_ratio_synth(syn), 3),
        "refHits": int(target.get("nHits", len(ref_segments))),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Fit parametric synth drum one-shots to source hits")
    ap.add_argument("--source", default="/home/john/Downloads/2 Drums.mp3")
    ap.add_argument(
        "--pattern",
        default="/tmp/drumsmcp-dsp/patterns/pat_20261223-041419_9f27cb2134/pattern.json",
        help="extracted pattern JSON used to select clean body hits per class",
    )
    ap.add_argument("--out-dir", default="/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp")
    ap.add_argument("--report", default="/tmp/drumsmcp-dsp/analysis/synth-fit-report.json")
    ap.add_argument("--classes", default="", help="comma-separated subset of classes")
    ap.add_argument("--maxiter", type=int, default=90)
    ap.add_argument("--popsize", type=int, default=12)
    ap.add_argument("--no-write", action="store_true", help="fit and report only; do not write WAVs")
    args = ap.parse_args()

    import librosa
    import soundfile as sf

    y, sr = librosa.load(args.source, sr=SR, mono=True)
    print(f"Loaded {args.source}: {len(y)/sr:.3f}s @ {sr} Hz (decoded)")
    pattern = json.loads(Path(args.pattern).read_text())
    pattern_hits = pattern.get("hits", [])
    print(
        f"Pattern {args.pattern}: {len(pattern_hits)} hits; body range "
        f"{BODY_MIN_SEC:.0f}-{BODY_MAX_SEC:.0f}s"
    )

    selected = [c.strip() for c in args.classes.split(",") if c.strip()] or list(CLASSES)
    out_dir = Path(args.out_dir)
    if not args.no_write:
        out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "source": args.source,
        "pattern": args.pattern,
        "bodyRangeSec": [BODY_MIN_SEC, BODY_MAX_SEC],
        "sourceDecodedDurationSec": round(len(y) / sr, 3),
        "sampleRate": SR,
        "classes": {},
    }
    for cls in selected:
        if cls not in CLASSES:
            print(f"skip unknown class {cls}")
            continue
        print(f"\n=== fitting {cls} (model={CLASSES[cls]['model']}, multi-hit median) ===")
        res = fit_class(
            y, sr, cls, pattern_hits, maxiter=args.maxiter, popsize=args.popsize
        )
        sample = res.pop("sample")
        m = res["metrics"]
        print(f" ref hits ({res['refCount']}): {res['refTimesSec']}")
        print(
            f" loss={res['fitLoss']} evals={res['fitEval']} "
            f"bandRms={m['bandRmsErrorDb']}dB melMAE={m['melMeanAbsErrorDb']}dB "
            f"centroid {m['centroidHzRef']}->{m['centroidHzSynth']}Hz "
            f"decay {m['decaySecRef']}->{m['decaySecSynth']}s "
            f"crest {m['crestRef']}->{m['crestSynth']} "
            f"envCorr={m['envelopeCorrelation']} waveCorr={m['waveformCorrelation']}"
        )
        print(" bandDiff:", m["bandDiffDb"])
        print(" params:", {k: round(v, 4) for k, v in res["params"].items()})
        wav_path = out_dir / f"synth-{cls}.wav"
        if not args.no_write:
            sf.write(str(wav_path), sample, SR, subtype="PCM_24")
            res["wavPath"] = str(wav_path)
            print(f" wrote {wav_path} ({len(sample)/SR:.3f}s, peak {np.max(np.abs(sample)):.3f})")
        report["classes"][cls] = res

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
