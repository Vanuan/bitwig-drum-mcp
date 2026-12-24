#!/usr/bin/env python3
"""Retrieve and lightly shape dry acoustic drum one-shots from local libraries.

Unlike ``synth_drum_match.py`` (parametric synthesis), this script finds real
acoustic drum hits in the installed sample libraries (Bitwig packages and local
user folders), scores each candidate against the same clean multi-hit median
targets extracted from ``2 Drums.mp3``, then applies a *light* natural acoustic
shaping search (small varispeed pitch shift, smooth exponential tail damping,
gentle low-pass/high-shelf/sub-high-pass) to the top finalists.

Outputs (project samples dir):
  acoustic-{kick,snare,snare_ghost,hh_closed,hh_open,perc}.wav  (48k mono PCM24)
  acoustic-raw-{class}.wav                                     (unshaped #1, for A/B)

Report JSON: /tmp/drumsmcp-dsp/analysis/acoustic-match-report.json
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import synth_drum_match as sdm  # noqa: E402

SR = sdm.SR
TARGET_RMS50 = sdm.TARGET_RMS50
PEAK_MAX = 0.85

CLASS_NAMES = ["kick", "snare", "snare_ghost", "hh_closed", "hh_open", "perc"]

SCAN_ROOTS = [
    "~/.BitwigStudio/installed-packages",
    "~/Bitwig Studio/Library",
    "/opt/bitwig-studio/resources",
    "~/Music",
    "~/Samples",
    "~/Downloads",
]
EXCLUDE_SUBSTRINGS = ["samples/drumsmcp", "projects/new 5", "/projects/"]
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".aif", ".aiff")
EXCLUDE_NAME_TOKENS = ("loop", "phrase", "flam", "doublehit", "ridecrash", "ridcrsh")

# Electronic / drum-machine folders we down-rank or exclude. Tier 1 = dry
# acoustic/vintage kits, tier 2 = neutral/other sampled drum machines, tier 3 =
# clearly electronic 808/909/EDM folders.
TIER3_TOKENS = (
    "classic drum machines",
    "artificial percussion",
    "overclock",
    "magnetic drums",
    "808",
    "909",
    "707",
    "606",
    "505",
    "edm",
    "analog",
    "berlin",
    "tokyo",
    "kansas",
    "california",
    "yfm",
    "asm",
)
TIER1_TOKENS = (
    "acoustic",
    "brushed",
    "brush",
    "jazz",
    "vintage",
    "dry",
    "muted",
    "tight",
    "dead",
    "funk",
    "soul",
    "studio",
    "real",
)

# Allow tier 3 (pure electronic) only when tier 1+2 candidates for a class are
# scarce. All six classes have plenty of acoustic/neutral candidates, so this
# normally excludes tier 3 entirely.
MIN_ACOUSTIC_BEFORE_TIER3 = 40

# Event window lengths used by synth_drum_match targets per class.
FIT_SEC = {cls: float(sdm.CLASSES[cls]["fit_sec"]) for cls in CLASS_NAMES}
DUR_SEC = {cls: float(sdm.CLASSES[cls]["dur"]) for cls in CLASS_NAMES}

PITCH_CHOICES = {
    "kick": [-3, -2, -1, 0, 1, 2, 3],
    "snare": [-3, -2, -1, 0, 1, 2, 3],
    "snare_ghost": [-3, -2, -1, 0, 1, 2, 3],
    "hh_closed": [-2, -1, 0, 1, 2],
    "hh_open": [-2, -1, 0, 1, 2],
    "perc": [-3, -2, -1, 0, 1, 2, 3],
}
LPF_CHOICES = [None, 4000.0, 6000.0, 8000.0, 12000.0]
SHELF_CHOICES_DB = [0.0, -4.0, -2.0, 2.0]  # high-shelf gain above ~4 kHz
SHELF_FC_HZ = 4000.0
HPF_CHOICES = {
    "kick": [None],
    "snare": [None, 60.0, 100.0],
    "snare_ghost": [None, 60.0, 100.0],
    "hh_closed": [None],
    "hh_open": [None],
    "perc": [None, 60.0, 100.0],
}


@dataclass
class Candidate:
    path: str
    rel: str
    pack: str
    name: str
    dur: float
    tier: int


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------


def _tier_of(rel: str) -> int:
    s = rel.lower()
    if any(t in s for t in TIER3_TOKENS):
        return 3
    if "acoustic drums and percussion" in s:
        return 1
    # Word-boundary match so e.g. "Discofunk" does not count as a "funk" kit.
    for tok in TIER1_TOKENS:
        if re.search(rf"(?<![a-z]){re.escape(tok)}(?![a-z])", s):
            return 1
    return 2


def _classify(rel: str) -> str | None:
    """Bucket by folder/filename cues; None if not a drum one-shot."""
    s = rel.lower()
    n = os.path.basename(s)
    if any(tok in n for tok in EXCLUDE_NAME_TOKENS):
        return None
    if n.startswith("."):
        return None
    if "vocal drum" in s:
        return None

    # Hi-hats first (names contain 'hat'/'hh').
    if re.search(r"hi.?hat|\bhh\b", s):
        if re.search(r"\bopen\b|\bop\b|h-op", n):
            return "hh_open"
        return "hh_closed"

    # Kicks
    if re.search(r"\bkick\b|\bbd\b|bass drum", s) and "tom" not in s:
        if "snare" in s or "rim" in s:
            return None
        return "kick"

    # Ghost snare pool: snares, rims, brushed/jazz snares, explicit ghost hits.
    if re.search(r"\bsnare\b|\bsn\b|\bsd\b|clapsnr", s):
        return "snare" if "ghost" not in s else "snare_ghost"
    if re.search(r"\brim\b|rimshot|rimclick", s):
        return "snare_ghost"
    if re.search(r"\bclap\b", s):
        return "snare"

    # Percussion (low percussion drums, toms, woodblocks/cowbells).
    if any(
        k in s
        for k in (
            "/percussion/",
            "/toms/",
            "\btom\b",
            "perc",
            "conga",
            "tumba",
            "bongo",
            "djembe",
            "quinto",
            "timbale",
            "woodblock",
            "cowbell",
        )
    ):
        if any(
            k in s
            for k in (
                "shakers",
                "tambourines",
                "rattles",
                "guiro",
                "crashbox",
                "vocal drum",
                "gongs",
                "thunder",
                "tamtam",
                "flexatone",
            )
        ):
            return None
        return "perc"
    return None


def scan_inventory(roots: list[str] | None = None) -> dict[str, list[Candidate]]:
    roots = roots or SCAN_ROOTS
    buckets: dict[str, list[Candidate]] = {c: [] for c in CLASS_NAMES}
    seen_paths: set[str] = set()
    for root_raw in roots:
        root = os.path.expanduser(root_raw)
        if not os.path.isdir(root):
            continue
        for dp, dn, fn in os.walk(root):
            low_dp = dp.lower().replace("\\", "/")
            if any(x in low_dp for x in EXCLUDE_SUBSTRINGS):
                dn[:] = []
                continue
            # Don't descend into project recordings/samples dirs generally.
            if "/recordings" in low_dp or "/projects/" in low_dp:
                dn[:] = []
                continue
            for f in fn:
                if not f.lower().endswith(AUDIO_EXTS):
                    continue
                p = os.path.realpath(os.path.join(dp, f))
                if p in seen_paths:
                    continue
                rel = os.path.relpath(p, root)
                cls = _classify(rel)
                if not cls:
                    continue
                try:
                    info = sf.info(p)
                    if info.samplerate <= 0 or info.frames <= 0:
                        continue
                    dur = info.frames / info.samplerate
                except Exception:
                    continue
                if not (0.04 <= dur <= 2.5):
                    continue
                seen_paths.add(p)
                parts = rel.split(os.sep)
                pack = "/".join(parts[:-1][-3:]) if len(parts) > 1 else rel
                buckets[cls].append(
                    Candidate(
                        path=p,
                        rel=rel,
                        pack=pack,
                        name=f,
                        dur=float(dur),
                        tier=_tier_of(rel),
                    )
                )
    for cls in buckets:
        buckets[cls].sort(key=lambda c: c.path)
    return buckets


def filter_by_tier(cands: list[Candidate]) -> tuple[list[Candidate], bool]:
    """Drop tier 3 unless tier 1+2 are scarce."""
    t12 = [c for c in cands if c.tier <= 2]
    if len(t12) >= MIN_ACOUSTIC_BEFORE_TIER3:
        return t12, True
    return cands, False


def inventory_report(buckets: dict[str, list[Candidate]]) -> dict:
    report = {}
    for cls in CLASS_NAMES:
        cands = buckets[cls]
        kept, excluded_tier3 = filter_by_tier(cands)
        by_pack = collections.Counter(c.pack for c in kept)
        tier_counts = collections.Counter(c.tier for c in kept)
        report[cls] = {
            "total": len(cands),
            "scored": len(kept),
            "tier3Excluded": excluded_tier3,
            "tiers": {str(k): int(v) for k, v in sorted(tier_counts.items())},
            "packs": [
                {"pack": k, "count": int(v)} for k, v in by_pack.most_common(12)
            ],
        }
    return report


# ---------------------------------------------------------------------------
# Reference targets (reuse synth_drum_match selection)
# ---------------------------------------------------------------------------


def _woody_db(seg: np.ndarray) -> float:
    """200-1500 Hz 'woody shell' band fraction in dB."""
    power, _mag = sdm._stft_power(seg)
    mp = power.mean(axis=0)
    f = sdm.FREQS
    total = float(mp[(f >= 20.0) & (f <= 16000.0)].sum()) + 1e-12
    band = float(mp[(f >= 200.0) & (f < 1500.0)].sum())
    return 10.0 * math.log10(max(band / total, 1e-9))


def build_target(y: np.ndarray, cls: str, pattern_hits: list) -> dict:
    """Mirror synth_drum_match.fit_class target construction + woody band."""
    cfg = sdm.CLASSES[cls]
    n_fit = int(round(cfg["fit_sec"] * SR))
    selected = sdm._select_reference_hits(pattern_hits, y, SR, cls, cfg)
    segments: list[np.ndarray] = []
    crests: list[float] = []
    hit_times: list[float] = []
    for r in selected:
        h = r["hit"]
        t = float(h["sourceTimeSec"])
        peak_t = sdm._find_peak(y, t, SR)
        start = int(max(0, round((peak_t - 0.008) * SR)))
        end = start + n_fit
        if end > len(y):
            seg = y[start:].astype(np.float64)
            seg = np.pad(seg, (0, n_fit - len(seg)))
        else:
            seg = y[start:end].astype(np.float64)
        segments.append(seg)
        crests.append(sdm._crest_ratio_source(y, t, SR))
        hit_times.append(round(t, 4))
    target = sdm._target_from_segments(segments, crests)
    target["woodyDb"] = float(np.median([_woody_db(s) for s in segments]))
    target["refTimesSec"] = hit_times
    return target


# ---------------------------------------------------------------------------
# Candidate features & scoring
# ---------------------------------------------------------------------------


def _features(seg: np.ndarray, is_hat: bool) -> dict:
    mel, band, cent = sdm._spectral_all(seg)
    env = sdm._rms_env(seg)
    hop_sec = (max(1, int(round(0.005 * SR))) // 2) / SR
    return {
        "mel": mel,
        "band": band,
        "centroid": float(cent),
        "zcr": sdm._zcr(seg),
        "decay": sdm._decay_sec(env, hop_sec, 20.0),
        "crest": sdm._crest_ratio_synth(seg),
        "env": env,
        "woody": _woody_db(seg),
    }


def _decay_only(seg: np.ndarray) -> float:
    env = sdm._rms_env(seg)
    hop_sec = (max(1, int(round(0.005 * SR))) // 2) / SR
    return sdm._decay_sec(env, hop_sec, 20.0)


KICK_MEL_MAX_HZ = 2500.0
KICK_CORE_BANDS = ("sub", "low", "lowMid", "mid")


def score_features(
    feat: dict, target: dict, is_hat: bool, tier: int = 1, cls: str | None = None
) -> dict:
    mel_floor, band_floor = sdm._floors(is_hat)
    if cls == "kick":
        # The reference kick (6 body hits of 2 Drums.mp3) carries a broadband
        # stem/MP3 noise floor: its "air" band is actually *higher* than its
        # 2-6 kHz band (-27.8 vs -34.6 dB), which no real kick has. Scoring a
        # dry acoustic sample against that noise penalises it for being clean.
        # Restrict mel/band matching to the audible kick core.
        sel = sdm.MEL_FREQS < KICK_MEL_MAX_HZ
        mel_err = float(
            np.mean(
                np.abs(
                    np.maximum(feat["mel"][sel], mel_floor)
                    - np.maximum(target["melDb"][sel], mel_floor)
                )
            )
        )
        l_mel = mel_err / 8.0
        ref_band = np.maximum(
            np.array([target["bandDb"][k] for k in KICK_CORE_BANDS], dtype=np.float64),
            band_floor,
        )
        cand_band = np.maximum(
            np.array([feat["band"][k] for k in KICK_CORE_BANDS], dtype=np.float64),
            band_floor,
        )
        band_err = float(np.sqrt(np.mean((cand_band - ref_band) ** 2)))
        l_band = band_err / 6.0
    else:
        mel_err = sdm._mel_err(feat["mel"], target["melDb"], is_hat)
        l_mel = mel_err / 8.0
        ref_band = np.maximum(
            np.array(list(target["bandDb"].values()), dtype=np.float64), band_floor
        )
        cand_band = np.maximum(
            np.array([feat["band"][k] for k in target["bandDb"]], dtype=np.float64),
            band_floor,
        )
        band_err = float(np.sqrt(np.mean((cand_band - ref_band) ** 2)))
        l_band = band_err / 6.0
    if is_hat:
        l_woody = 0.0
    else:
        l_woody = abs(feat["woody"] - target["woodyDb"]) / 6.0
    l_cent = abs(math.log((feat["centroid"] + 10.0) / (target["centroid"] + 10.0)))
    l_crest = abs(
        math.log((feat["crest"] + 0.05) / (max(target["crest"], 0.5) + 0.05))
    )
    d_ratio = (feat["decay"] + 0.002) / (max(target["decay"], 0.004) + 0.002)
    # Decay proximity: a sample at least as long as the target can be damped
    # down cleanly; a shorter one cannot be stretched and is penalized harder.
    if d_ratio >= 1.0:
        l_decay = 0.4 * math.log(d_ratio)
    else:
        l_decay = 3.0 * -math.log(d_ratio)
    l_env = max(0.0, 1.0 - sdm._env_corr(target["env"], feat["env"]))
    tier_pen = {1: 0.0, 2: 0.06, 3: 0.15}.get(tier, 0.0)
    if is_hat:
        total = (
            0.36 * l_mel
            + 0.22 * l_band
            + 0.12 * l_cent
            + 0.11 * l_crest
            + 0.10 * l_decay
            + 0.09 * l_env
            + tier_pen
        )
    elif cls == "kick":
        total = (
            0.30 * l_mel
            + 0.25 * l_band
            + 0.20 * l_woody
            + 0.05 * l_cent
            + 0.08 * l_crest
            + 0.06 * l_decay
            + 0.06 * l_env
            + tier_pen
        )
    else:
        total = (
            0.27 * l_mel
            + 0.19 * l_band
            + 0.17 * l_woody
            + 0.09 * l_cent
            + 0.09 * l_crest
            + 0.11 * l_decay
            + 0.08 * l_env
            + tier_pen
        )
    return {
        "total": float(total),
        "melErrDb": float(mel_err),
        "bandRmsErrDb": float(band_err),
        "woodyErrDb": float(abs(feat["woody"] - target["woodyDb"])),
        "centroidDiff": float(l_cent),
        "crestDiff": float(l_crest),
        "decayDiff": float(l_decay),
        "envCorr": float(1.0 - l_env),
        "tierPenalty": float(tier_pen),
    }


def _clip_penalty(base: np.ndarray) -> tuple[float, dict]:
    """Detect hard-limited / flat-topped samples and penalise them.

    A clean drum one-shot has a sharp peak and a low fraction of samples
    sitting at its ceiling. Heavily limited/overdriven samples (e.g. the
    Bitwig 'Kick Hard ...' series) have a large near-top fraction and a
    crest factor near 1.1-1.3; they sound distorted/rattly.
    """
    peak = float(np.max(np.abs(base))) + 1e-12
    n50 = max(1, int(0.05 * SR))
    rms50 = float(np.sqrt(np.mean(base[:n50] ** 2))) + 1e-12
    crest = peak / rms50
    near_top = float(np.mean(np.abs(base) > 0.98 * peak))
    pen = 0.0
    if near_top > 0.01:
        pen += 0.6 + 4.0 * near_top
    if crest < 1.45:
        pen += 0.5
    return pen, {"nearTopFrac": round(near_top, 4), "rawCrest": round(crest, 3)}


def _load_mono_48k(path: str) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = np.asarray(y, dtype=np.float64)
    if sr != SR:
        g = int(np.gcd(int(sr), SR))
        y = resample_poly(y, SR // g, int(sr) // g)
    return y


def _align_base(y: np.ndarray) -> np.ndarray:
    """Crop so the attack peak sits 8 ms into the buffer (target alignment)."""
    search = min(0.5, len(y) / SR)
    peak_t = sdm._find_peak(y, 0.0, SR, search)
    start = int(max(0, round((peak_t - 0.008) * SR)))
    return y[start:]


def _window(seg_source: np.ndarray, n: int) -> np.ndarray:
    seg = np.asarray(seg_source[:n], dtype=np.float64)
    if len(seg) < n:
        seg = np.pad(seg, (0, n - len(seg)))
    return seg


# ---------------------------------------------------------------------------
# Shaping primitives (natural acoustic controls only)
# ---------------------------------------------------------------------------


def _varispeed(y: np.ndarray, semitones: float) -> np.ndarray:
    if abs(semitones) < 1e-9:
        return y
    r = 2.0 ** (semitones / 12.0)
    fr = Fraction(1.0 / r).limit_denominator(400)
    return resample_poly(y, fr.numerator, fr.denominator)


def _realign_peak(base: np.ndarray) -> np.ndarray:
    peak_t = sdm._find_peak(base, 0.0, SR, min(0.5, len(base) / SR))
    delta = int(round((peak_t - 0.008) * SR))
    if delta > 0:
        return base[delta:]
    if delta < 0:
        return np.concatenate([np.zeros(-delta), base])
    return base


def _damp_envelope(n: int, tau_sec: float, hold_sec: float = 0.016, ramp_sec: float = 0.012) -> np.ndarray:
    t = np.arange(n) / SR
    x = np.maximum(0.0, t - hold_sec)
    ramp = max(ramp_sec, 1e-4)
    h = np.where(x <= ramp, x * x / (2.0 * ramp), x - ramp / 2.0)
    return np.exp(-h / max(tau_sec, 1e-4))


def _damped_until_decay(
    base: np.ndarray, n_fit: int, target_decay: float
) -> tuple[np.ndarray, float, float]:
    """Return (damped, tau_sec, achieved_decay) matching target 20 dB decay."""
    d0 = _decay_only(_window(base, n_fit))
    if d0 <= target_decay * 1.03:
        return base, 0.0, d0
    lo, hi = math.log(0.002), math.log(5.0)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        env = _damp_envelope(len(base), math.exp(mid))
        d = _decay_only(_window(base * env, n_fit))
        if d > target_decay:
            hi = mid
        else:
            lo = mid
    tau = math.exp(0.5 * (lo + hi))
    env = _damp_envelope(len(base), tau)
    damped = base * env
    return damped, tau, _decay_only(_window(damped, n_fit))


def _sos_filter(y: np.ndarray, sos) -> np.ndarray:
    """Filter without a zero-state startup click.

    One-shots are cropped at peak-8 ms, so y[0] is generally not zero. A
    plain causal sosfilt() reacts to that step with a broadband impulse
    (which both clicks on playback and falsely brightens the spectrum).
    Ramp from zero over 5 ms before filtering and pad the tail.
    """
    pre = min(max(1, int(0.005 * SR)), max(1, len(y)))
    post = min(max(1, int(0.05 * SR)), max(1, len(y)))
    ramp = np.linspace(0.0, float(y[0]), pre, endpoint=False) if len(y) else np.zeros(0)
    ext = np.concatenate([ramp, y, np.zeros(post)])
    out = sosfilt(sos, ext)[pre:pre + len(y)]
    return out


def _apply_lpf(y: np.ndarray, fc: float | None) -> np.ndarray:
    if fc is None:
        return y
    sos = butter(2, fc, btype="low", fs=SR, output="sos")
    return _sos_filter(y, sos)


def _apply_hpf(y: np.ndarray, fc: float | None) -> np.ndarray:
    if fc is None:
        return y
    sos = butter(2, fc, btype="high", fs=SR, output="sos")
    return _sos_filter(y, sos)


def _apply_shelf(y: np.ndarray, gain_db: float, fc: float = SHELF_FC_HZ) -> np.ndarray:
    if abs(gain_db) < 1e-9:
        return y
    from scipy.fft import irfft, next_fast_len, rfft, rfftfreq

    n = len(y)
    pad = 2048
    nfft = next_fast_len(n + 2 * pad)
    Y = rfft(np.concatenate([np.zeros(pad), y, np.zeros(pad)]), nfft)
    freqs = rfftfreq(nfft, 1.0 / SR)
    lf = np.log2(np.maximum(freqs, 1.0) / fc)
    w = 0.5 * (1.0 + np.tanh(lf / 0.7))  # smooth high-shelf transition
    gain = 10.0 ** (gain_db * w / 20.0)
    return irfft(Y * gain, nfft)[pad:pad + n]


def _shape_pipeline(
    base: np.ndarray,
    semitones: float,
    lpf: float | None,
    shelf_db: float,
    hpf: float | None,
    n_fit: int,
    target_decay: float,
) -> tuple[np.ndarray, dict]:
    y = _varispeed(base, semitones)
    y = _realign_peak(y)
    y = _apply_hpf(y, hpf)
    y = _apply_lpf(y, lpf)
    y = _apply_shelf(y, shelf_db)
    y, tau, decay = _damped_until_decay(y, n_fit, target_decay)
    return y, {
        "pitchSemitones": semitones,
        "lpfHz": lpf,
        "shelfDb": shelf_db,
        "hpfHz": hpf,
        "dampTauSec": round(float(tau), 5),
        "shapedDecaySec": round(float(decay), 4),
    }


def _finalize_sample(y: np.ndarray, max_dur: float) -> tuple[np.ndarray, dict]:
    """Trim to class duration, fade out, normalize rms50->0.19, cap peak<0.85."""
    n_max = int(round(max_dur * SR))
    out = y[:n_max].copy()
    if len(out) < n_max:
        out = np.pad(out, (0, n_max - len(out)))
    fade = min(len(out) // 8, int(0.01 * SR))
    if fade > 1:
        out[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade)))
    fade_in = min(len(out) // 8, int(0.0015 * SR))
    if fade_in > 1:
        out[:fade_in] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in)))
    n50 = max(1, int(0.05 * SR))
    rms50 = float(np.sqrt(np.mean(out[:n50] ** 2))) + 1e-12
    scale = TARGET_RMS50 / rms50
    out = out * scale
    peak = float(np.max(np.abs(out)))
    peak_capped = False
    if peak > PEAK_MAX:
        out *= PEAK_MAX / peak
        peak_capped = True
        peak = PEAK_MAX
    out = np.clip(out, -0.999, 0.999)
    return out, {
        "rms50": round(float(np.sqrt(np.mean(out[:n50] ** 2))), 5),
        "peak": round(peak, 5),
        "peakCapped": peak_capped,
        "durationSec": round(len(out) / SR, 4),
    }


# ---------------------------------------------------------------------------
# Main per-class match
# ---------------------------------------------------------------------------


def match_class(
    cls: str,
    cands: list[Candidate],
    target: dict,
    top_finalists: int = 15,
    shaping: bool = True,
) -> dict:
    is_hat = cls in ("hh_closed", "hh_open")
    n_fit = int(round(FIT_SEC[cls] * SR))
    target_decay = float(target["decay"])

    raw_rows = []
    for c in cands:
        try:
            y = _load_mono_48k(c.path)
        except Exception:
            continue
        if len(y) < 256:
            continue
        base = _align_base(y)
        if len(base) < 64:
            continue
        seg = _window(base, n_fit)
        if float(np.max(np.abs(seg))) < 1e-6:
            continue
        feat = _features(seg, is_hat)
        sc = score_features(feat, target, is_hat, c.tier, cls=cls)
        clip_pen, clip_info = _clip_penalty(base)
        sc["clipPenalty"] = clip_pen
        sc["total"] = sc["total"] + clip_pen
        raw_rows.append(
            {
                "candidate": c,
                "base": base,
                "feat": feat,
                "score": sc,
                "nearTopFrac": clip_info["nearTopFrac"],
                "rawCrest": clip_info["rawCrest"],
            }
        )
    if not raw_rows:
        raise RuntimeError(f"no usable candidates for {cls}")

    raw_rows.sort(key=lambda r: r["score"]["total"])
    finalists = raw_rows[: max(1, top_finalists)]

    shaped_rows = []
    for row in finalists:
        c: Candidate = row["candidate"]
        base = row["base"]
        raw_feat = row["feat"]
        raw_sc = row["score"]
        clip_pen = float(raw_sc.get("clipPenalty", 0.0))
        best = None
        if not shaping:
            best = {
                "shaped": base,
                "params": {
                    "pitchSemitones": 0,
                    "lpfHz": None,
                    "shelfDb": 0.0,
                    "hpfHz": None,
                    "dampTauSec": 0.0,
                    "shapedDecaySec": round(float(raw_feat["decay"]), 4),
                },
                "score": raw_sc,
                "feat": raw_feat,
            }
        else:
            # Stage 1: pitch + tail damping (no tone shaping yet).
            stage1 = []
            for st in PITCH_CHOICES[cls]:
                y1, params = _shape_pipeline(base, st, None, 0.0, None, n_fit, target_decay)
                seg = _window(y1, n_fit)
                if float(np.max(np.abs(seg))) < 1e-6:
                    continue
                feat = _features(seg, is_hat)
                sc = score_features(feat, target, is_hat, c.tier, cls=cls)
                sc["clipPenalty"] = clip_pen
                sc["total"] = sc["total"] + clip_pen
                stage1.append({"y": y1, "params": params, "score": sc, "feat": feat})
            stage1.sort(key=lambda r: r["score"]["total"])
            # Stage 2: gentle tone shaping around the best pitch/damping.
            for cand1 in stage1[:3]:
                y1 = cand1["y"]
                p1 = cand1["params"]
                for lpf in LPF_CHOICES:
                    for shelf in SHELF_CHOICES_DB:
                        for hpf in HPF_CHOICES[cls]:
                            y2 = _apply_hpf(y1, hpf)
                            y2 = _apply_lpf(y2, lpf)
                            y2 = _apply_shelf(y2, shelf)
                            seg = _window(y2, n_fit)
                            if float(np.max(np.abs(seg))) < 1e-6:
                                continue
                            feat = _features(seg, is_hat)
                            sc = score_features(feat, target, is_hat, c.tier, cls=cls)
                            sc["clipPenalty"] = clip_pen
                            sc["total"] = sc["total"] + clip_pen
                            params = dict(p1)
                            params.update(
                                {
                                    "lpfHz": lpf,
                                    "shelfDb": shelf,
                                    "hpfHz": hpf,
                                }
                            )
                            cand = {
                                "shaped": y2,
                                "params": params,
                                "score": sc,
                                "feat": feat,
                            }
                            if best is None or cand["score"]["total"] < best["score"]["total"]:
                                best = cand
            if best is None:
                best = {
                    "shaped": base,
                    "params": {
                        "pitchSemitones": 0,
                        "lpfHz": None,
                        "shelfDb": 0.0,
                        "hpfHz": None,
                        "dampTauSec": 0.0,
                        "shapedDecaySec": round(float(raw_feat["decay"]), 4),
                    },
                    "score": raw_sc,
                    "feat": raw_feat,
                }

        shaped_rows.append(
            {
                "candidate": c,
                "rawScore": raw_sc,
                "rawDecay": float(raw_feat["decay"]),
                "rawFeat": raw_feat,
                "nearTopFrac": row["nearTopFrac"],
                "rawCrest": row["rawCrest"],
                "best": best,
            }
        )

    shaped_rows.sort(key=lambda r: r["best"]["score"]["total"])
    return {
        "class": cls,
        "target": {
            "decaySec": round(target_decay, 4),
            "centroidHz": round(float(target["centroid"]), 1),
            "crest": round(float(target["crest"]), 3),
            "woodyDb": round(float(target["woodyDb"]), 2),
            "bandDb": {k: round(float(v), 2) for k, v in target["bandDb"].items()},
            "refTimesSec": target.get("refTimesSec", []),
            "melFloorDb": sdm._floors(is_hat)[0],
            "bandFloorDb": sdm._floors(is_hat)[1],
            "melMinHz": sdm.HAT_MEL_MIN_HZ if is_hat else 0.0,
        },
        "candidateCount": len(raw_rows),
        "finalists": shaped_rows,
        "rawRows": raw_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Retrieve + lightly shape dry acoustic drum one-shots")
    ap.add_argument("--source", default="/home/john/Downloads/2 Drums.mp3")
    ap.add_argument(
        "--pattern",
        default="/tmp/drumsmcp-dsp/patterns/pat_20261223-041419_9f27cb2134/pattern.json",
    )
    ap.add_argument(
        "--out-dir", default="/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp"
    )
    ap.add_argument(
        "--report", default="/tmp/drumsmcp-dsp/analysis/acoustic-match-report.json"
    )
    ap.add_argument("--classes", default="", help="comma-separated subset")
    ap.add_argument(
        "--pool-substr",
        default="",
        help="restrict candidates to paths containing this substring (case-insensitive)",
    )
    ap.add_argument("--top", type=int, default=15, help="finalists to shape per class")
    ap.add_argument("--no-shaping", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--inventory-only", action="store_true")
    args = ap.parse_args()

    selected = [c.strip() for c in args.classes.split(",") if c.strip()] or CLASS_NAMES

    print("Scanning local sample libraries ...")
    buckets = scan_inventory()
    inv = inventory_report(buckets)
    print("\n=== Step 1: candidate inventory (one-shots 0.04-2.5 s, cues-bucketed) ===")
    for cls in CLASS_NAMES:
        r = inv[cls]
        print(
            f" {cls:12s} total={r['total']:4d} scored={r['scored']:4d} "
            f"tier3Excluded={r['tier3Excluded']} tiers={r['tiers']}"
        )
        for pk in r["packs"][:6]:
            print(f"      {pk['count']:4d}  {pk['pack']}")
    if args.inventory_only:
        print("\nInventory only.")
        return 0

    import librosa

    print(f"\nLoading reference source {args.source} (mono 48k) ...")
    y_ref, sr_ref = librosa.load(args.source, sr=SR, mono=True)
    print(f" decoded {len(y_ref)/sr_ref:.3f}s @ {sr_ref} Hz")
    pattern = json.loads(Path(args.pattern).read_text())
    pattern_hits = pattern.get("hits", [])
    print(f" pattern {args.pattern}: {len(pattern_hits)} hits")

    out_dir = Path(args.out_dir)
    if not args.no_write:
        out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "source": args.source,
        "pattern": args.pattern,
        "sampleRate": SR,
        "targetRms50": TARGET_RMS50,
        "peakMax": PEAK_MAX,
        "inventory": inv,
        "classes": {},
    }

    for cls in selected:
        if cls not in CLASS_NAMES:
            print(f"skip unknown class {cls}")
            continue
        cands, _excluded = filter_by_tier(buckets[cls])
        if args.pool_substr:
            cands = [c for c in cands if args.pool_substr.lower() in c.rel.lower()]
            if not cands:
                print(f"skip {cls}: no candidates match --pool-substr {args.pool_substr!r}")
                continue
        print(f"\n=== {cls}: building multi-hit median target ===")
        target = build_target(y_ref, cls, pattern_hits)
        print(
            f" ref hits: {target['refTimesSec']} decay={target['decay']:.4f}s "
            f"centroid={target['centroid']:.0f}Hz crest={target['crest']:.2f} "
            f"woody={target['woodyDb']:.2f}dB"
        )
        print(f" scoring {len(cands)} candidates, shaping top {args.top} ...")
        res = match_class(
            cls, cands, target, top_finalists=args.top, shaping=not args.no_shaping
        )
        finalists = res["finalists"]

        print(f"\n Top 3 matches for {cls}:")
        print(
            f" {'#':>2s} {'pack/filename':70s} {'rawDec':>7s} {'pitch':>5s} "
            f"{'bandErr':>7s} {'melMAE':>6s} {'crest':>5s} {'nearTop':>7s} {'rawScore':>8s} {'score':>7s}"
        )
        for i, row in enumerate(finalists[:3]):
            c: Candidate = row["candidate"]
            b = row["best"]
            p = b["params"]
            sc = b["score"]
            label = f"{c.pack}/{c.name}"[-70:]
            print(
                f" {i+1:2d} {label:70s} {row['rawDecay']:7.4f} "
                f"{p['pitchSemitones']:+5.0f} {sc['bandRmsErrDb']:7.2f} "
                f"{sc['melErrDb']:6.2f} {b['feat']['crest']:5.2f} "
                f"{row['nearTopFrac']:7.4f} {row['rawScore']['total']:8.4f} {sc['total']:7.4f}"
            )
            print(
                f"      lpf={p['lpfHz']} shelf={p['shelfDb']:+.0f}dB hpf={p['hpfHz']} "
                f"dampTau={p['dampTauSec']:.4f}s shapedDecay={p['shapedDecaySec']:.4f}s "
                f"(ref {target['decay']:.4f}s) woodyErr={sc['woodyErrDb']:.2f}dB "
                f"centroid={b['feat']['centroid']:.0f}Hz(Ref {target['centroid']:.0f})"
            )

        # Write #1 shaped + raw pick.
        top = finalists[0]
        c: Candidate = top["candidate"]
        shaped_out, shaped_norm = _finalize_sample(top["best"]["shaped"], DUR_SEC[cls])
        raw_out, raw_norm = _finalize_sample(
            _align_base(_load_mono_48k(c.path)), DUR_SEC[cls]
        )
        wav_path = out_dir / f"acoustic-{cls}.wav"
        raw_wav_path = out_dir / f"acoustic-raw-{cls}.wav"
        if not args.no_write:
            sf.write(str(wav_path), shaped_out, SR, subtype="PCM_24")
            sf.write(str(raw_wav_path), raw_out, SR, subtype="PCM_24")
            print(f" wrote {wav_path} ({shaped_norm['durationSec']}s rms50={shaped_norm['rms50']} peak={shaped_norm['peak']})")
            print(f" wrote {raw_wav_path} (raw A/B)")

        class_report = {
            "class": cls,
            "candidateCount": res["candidateCount"],
            "target": res["target"],
            "top3": [
                {
                    "rank": i + 1,
                    "pack": r["candidate"].pack,
                    "name": r["candidate"].name,
                    "path": r["candidate"].path,
                    "tier": r["candidate"].tier,
                    "rawDecaySec": round(float(r["rawDecay"]), 4),
                    "nearTopFrac": r["nearTopFrac"],
                    "rawCrest": r["rawCrest"],
                    "rawScore": {k: round(v, 4) for k, v in r["rawScore"].items()},
                    "shaping": r["best"]["params"],
                    "score": {k: round(v, 4) for k, v in r["best"]["score"].items()},
                    "features": {
                        "centroidHz": round(float(r["best"]["feat"]["centroid"]), 1),
                        "crest": round(float(r["best"]["feat"]["crest"]), 3),
                        "decaySec": round(float(r["best"]["feat"]["decay"]), 4),
                        "woodyDb": round(float(r["best"]["feat"]["woody"]), 2),
                        "bandDb": {
                            k: round(float(v), 2)
                            for k, v in r["best"]["feat"]["band"].items()
                        },
                    },
                }
                for i, r in enumerate(finalists[:3])
            ],
            "shapedWav": str(wav_path),
            "rawWav": str(raw_wav_path),
            "shapedNorm": shaped_norm,
            "rawNorm": raw_norm,
        }
        report["classes"][cls] = class_report

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
