"""Universal drum-sound waveform analysis and matching synthesis.

Given a drum/percussion one-shot (audio file, numpy array, or waveform
screenshot) extract the descriptors that matter for sound matching:

  * onset, sample-peak position, amplitude envelope bins (default 10 ms)
  * duration, -20 dB decay, crest factor
  * band energy profile (sub/low/punch/woody/mid/high + broad bands)
  * soft-attack / click metrics (2-5 kHz in the first 40 ms, deep sub <45 Hz)
  * stereo width / correlation
  * pitch trajectory from half-cycles + exponential sweep fit
    f(t) = f_end + df * exp(-t / tau)

When the sound is a pitched sweep (e.g. 808/synth kicks), a synthesis recipe
is emitted and ``synthesize_beat_wave`` can rebuild it with every parameter
exposed for tweaking (pitch endpoints/tau, envelope points/bins, click burst,
duration, normalization, edge fades). Non-pitched sounds still return the
full profile (envelope, bands, click, stereo) for sample retrieval/matching.

No Bitwig dependency here; the MCP server wraps these functions.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit
from scipy.signal import butter, hilbert, resample_poly, sosfilt

SR = 48000
DEFAULT_BIN_MS = 10.0


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def load_audio_wave(
    path: str | Path,
    *,
    sr: int = SR,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None, int, float]:
    """Return (mono, stereo_or_None, sr, applied_start_sec)."""
    import librosa

    y, sr0 = librosa.load(
        str(path),
        sr=None,
        mono=False,
        offset=float(start_sec or 0.0),
        duration=duration_sec,
    )
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        stereo = None
        mono = y
    else:
        stereo = y  # shape (2, n)
        mono = y.mean(axis=0)
    if int(sr0) != int(sr):
        g = int(math.gcd(int(sr0), int(sr)))
        mono = resample_poly(mono, int(sr) // g, int(sr0) // g)
        if stereo is not None:
            stereo = np.stack(
                [resample_poly(ch, int(sr) // g, int(sr0) // g) for ch in stereo]
            )
    return mono, stereo, int(sr), float(start_sec or 0.0)


def detect_onset(y: np.ndarray, sr: int, threshold_frac: float = 0.02) -> int:
    """First 2 ms RMS frame above threshold_frac of the max RMS."""
    if len(y) == 0:
        return 0
    w = max(1, int(0.002 * sr))
    e = np.convolve(y * y, np.ones(w) / w, mode="same")
    pk = float(e.max()) if len(e) else 0.0
    if pk <= 0:
        return 0
    idx = np.where(e > pk * threshold_frac)[0]
    return int(idx[0]) if len(idx) else 0


# ---------------------------------------------------------------------------
# Spectral / stereo metrics
# ---------------------------------------------------------------------------


def _fft_power(seg: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(seg, dtype=np.float64)
    if len(x) < 4:
        x = np.pad(x, (0, 4 - len(x)))
    x = x * np.hanning(len(x))
    nfft = max(4096, 1 << int(np.ceil(np.log2(len(x)))))
    spec = np.fft.rfft(x, nfft)
    p = np.abs(spec) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    return p, f


def _band_fractions_db(seg: np.ndarray, sr: int) -> dict:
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
        out[name] = round(
            10.0 * math.log10(max(float(p[(f >= lo) & (f < hi)].sum()) / total, 1e-12)), 2
        )
    return out


def _broad_bands_db(seg: np.ndarray, sr: int) -> dict:
    p, f = _fft_power(seg, sr)
    total = float(p[(f >= 20.0) & (f <= 16000.0)].sum()) + 1e-18
    out = {}
    for name, lo, hi in (
        ("lt150", 20.0, 150.0),
        ("150_800", 150.0, 800.0),
        ("800_4k", 800.0, 4000.0),
        ("gt4k", 4000.0, 16000.0),
    ):
        out[name] = round(
            10.0 * math.log10(max(float(p[(f >= lo) & (f < hi)].sum()) / total, 1e-12)), 2
        )
    return out


def _band_frac_db(seg: np.ndarray, sr: int, lo: float, hi: float) -> float:
    if len(seg) < 4:
        return -120.0
    p, f = _fft_power(seg, sr)
    total = float(p[(f >= 20.0) & (f <= 16000.0)].sum()) + 1e-18
    return round(
        10.0 * math.log10(max(float(p[(f >= lo) & (f < hi)].sum()) / total, 1e-12)), 2
    )


def _stereo_stats(L: np.ndarray, R: np.ndarray) -> dict:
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
    return {
        "sideMidDb": round(10.0 * math.log10(es / em), 2),
        "corrLR": round(float(np.sum(L * R) / denom), 3),
        "balanceLRdb": round(10.0 * math.log10(el / er), 2),
    }


# ---------------------------------------------------------------------------
# Pitch trajectory
# ---------------------------------------------------------------------------


def _fit_sweep_points(ts, fs, method: str, max_points: int = 64) -> dict:
    """Fit f(t) = f_end + df * exp(-t / tau) to frequency points."""
    ts = np.asarray(ts, dtype=np.float64)
    fs = np.asarray(fs, dtype=np.float64)
    if len(ts) < 4:
        return {
            "available": False,
            "reason": "too_few_points",
            "freqPoints": [[round(float(t) * 1000, 2), round(float(f), 2)] for t, f in zip(ts, fs)][:max_points],
            "halfCycleFreqs": [[round(float(t) * 1000, 2), round(float(f), 2)] for t, f in zip(ts, fs)][:max_points],
        }

    def model(t, f_end, df, tau):
        return f_end + df * np.exp(-t / tau)

    p0 = [max(20.0, float(fs.min())), max(1.0, float(fs.max() - fs.min())), 0.025]
    bounds = ([5.0, 0.0, 0.001], [2000.0, 8000.0, 0.5])
    popt = None
    for kwargs in ({"loss": "soft_l1", "f_scale": 5.0}, {}):
        try:
            popt, _ = curve_fit(model, ts, fs, p0=p0, bounds=bounds, maxfev=20000, **kwargs)
            break
        except Exception:
            popt = None
    if popt is None:
        return {
            "available": False,
            "reason": "fit_failed",
            "freqPoints": [[round(float(t) * 1000, 2), round(float(f), 2)] for t, f in zip(ts, fs)][:max_points],
            "halfCycleFreqs": [[round(float(t) * 1000, 2), round(float(f), 2)] for t, f in zip(ts, fs)][:max_points],
        }
    f_end, df, tau = [float(v) for v in popt]
    pred = model(ts, *popt)
    ss_res = float(np.sum((fs - pred) ** 2))
    ss_tot = float(np.sum((fs - fs.mean()) ** 2)) + 1e-18
    r2 = 1.0 - ss_res / ss_tot
    f_start = f_end + df
    pts = [[round(float(t) * 1000, 2), round(float(f), 2)] for t, f in zip(ts, fs)][:max_points]
    return {
        "available": True,
        "method": method,
        "freqPoints": pts,
        "halfCycleFreqs": pts,
        "fit": {
            "f_start_hz": round(f_start, 2),
            "f_end_hz": round(f_end, 2),
            "df_hz": round(df, 2),
            "tau_ms": round(tau * 1000.0, 2),
            "r2": round(r2, 4),
            "nPoints": len(ts),
        },
        "sweep": bool(r2 >= 0.8 and df > 0.15 * max(f_end, 1.0)),
        "f0MedianHz": round(float(np.median(fs)), 2),
        "f0MinHz": round(float(fs.min()), 2),
        "f0MaxHz": round(float(fs.max()), 2),
    }


def _pitch_sweep_from_signal(
    s: np.ndarray,
    sr: int,
    max_points: int = 64,
    bin_ms: float = 5.0,
    max_time_sec: float = 0.45,
) -> dict:
    """Estimate the pitch trajectory of a drum hit and fit an exponential sweep.

    Uses the instantaneous frequency of the Hilbert analytic signal after a
    25..600 Hz band-pass (robust against broadband click noise), with a
    band-passed zero-crossing fallback for very short signals.
    """
    if len(s) < int(0.02 * sr):
        return {"available": False, "reason": "too_short"}
    x = np.asarray(s, dtype=np.float64)
    t_end = min(len(x) / sr, max_time_sec)
    lo = 25.0
    hi = min(600.0, sr * 0.45)
    try:
        sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
        b = sosfilt(sos, x)
    except Exception:
        b = x
    # Primary method: Hilbert instantaneous frequency (robust to click noise).
    try:
        analytic = hilbert(b)
        env = np.abs(analytic)
        emax = float(env.max()) if len(env) else 0.0
        if emax > 0:
            phase = np.unwrap(np.angle(analytic))
            inst = np.diff(phase) / (2.0 * math.pi) * sr
            t = (np.arange(len(inst)) + 0.5) / sr
            valid = (
                (env[:-1] > 0.08 * emax)
                & (t <= t_end)
                & (inst >= lo * 0.7)
                & (inst <= hi * 1.6)
            )
            bin_sec = max(0.001, float(bin_ms) / 1000.0)
            ts, fs = [], []
            n_bins = int(math.ceil(t_end / bin_sec))
            for k in range(n_bins):
                t0 = k * bin_sec
                t1 = t0 + bin_sec
                m = valid & (t >= t0) & (t < t1)
                if int(np.count_nonzero(m)) >= 8:
                    ts.append(t0 + 0.5 * bin_sec)
                    fs.append(float(np.median(inst[m])))
            if len(ts) >= 4:
                out = _fit_sweep_points(ts, fs, "hilbert_bandpass", max_points=max_points)
                out["passBandHz"] = [round(lo, 1), round(hi, 1)]
                if out.get("available") and len(hs := out.get("freqPoints", [])) >= 4:
                    # low-amplitude/tail noise can produce flat, weak traces; trust the fit
                    return out
    except Exception:
        pass

    # Fallback: zero crossings of the band-passed signal.
    zc = np.where(np.signbit(b[:-1]) != np.signbit(b[1:]))[0]
    pts = []
    for i in range(1, len(zc)):
        half = (zc[i] - zc[i - 1]) / sr
        if 0.0008 <= half <= 0.08:
            t = 0.5 * (zc[i] + zc[i - 1]) / sr
            if t <= t_end:
                pts.append((float(t), float(1.0 / (2.0 * half))))
    pts = pts[: max_points]
    if len(pts) < 4:
        return {"available": False, "reason": "too_few_points", "halfCycleFreqs": pts}
    ts = np.array([p[0] for p in pts])
    fs = np.array([p[1] for p in pts])
    out = _fit_sweep_points(ts, fs, "bandpass_zero_crossing", max_points=max_points)
    out["passBandHz"] = [round(lo, 1), round(hi, 1)]
    return out


# ---------------------------------------------------------------------------
# Envelope-derived recipe
# ---------------------------------------------------------------------------


def _recipe_from_analysis(
    *,
    envelope_bins: list[float],
    bin_ms: float,
    pitch: dict,
    duration_sec: float,
    click2to5k_db: float,
    rms50: float,
) -> dict:
    env = [round(float(v), 4) for v in envelope_bins]
    first = env[0] if env else 0.0
    click_amp = round(min(0.8, max(0.0, first * 0.6)), 3)
    base = {
        "recipeVersion": 1,
        "envelope_bins": env,
        "bin_ms": round(float(bin_ms), 3),
        "duration_sec": round(float(duration_sec), 4),
        "click_amp": click_amp,
        "click_hp_hz": 250.0,
        "click_lp_hz": 6000.0,
        "click_tau_ms": 4.0,
        "click_start_ms": 0.5,
        "click2to5kDb": click2to5k_db,
        "rms50": round(float(rms50), 5),
    }
    fit = pitch.get("fit") if isinstance(pitch, dict) else None
    if fit and pitch.get("sweep"):
        return {
            "kind": "pitch_sweep_sine",
            "description": "Pitch-swept sine with measured envelope + softened click",
            "f_start_hz": fit["f_start_hz"],
            "f_end_hz": fit["f_end_hz"],
            "pitch_tau_ms": fit["tau_ms"],
            "pitch_fit_r2": fit["r2"],
            **base,
        }
    return {
        "kind": "sample_profile",
        "description": (
            "Non pitch-swept drum; use envelope/bands/click profile for sample search or "
            "layered synthesis. pitch sweep synthesis is not applicable."
        ),
        "pitch": pitch,
        **base,
    }


# ---------------------------------------------------------------------------
# Audio analysis
# ---------------------------------------------------------------------------


def analyze_audio_wave(
    path: str | Path,
    *,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    onset_sec: float | None = None,
    bin_ms: float = DEFAULT_BIN_MS,
    max_bins: int = 200,
    max_file_sec: float = 2.0,
) -> dict:
    mono, stereo, sr, applied_start = load_audio_wave(
        path, start_sec=start_sec, duration_sec=duration_sec
    )
    if len(mono) == 0:
        raise ValueError("audio is empty")
    if onset_sec is not None and onset_sec > 0:
        onset = min(len(mono) - 1, int(round(float(onset_sec) * sr)))
    else:
        onset = detect_onset(mono, sr)
    s = mono[onset:]
    if len(s) > int(max_file_sec * sr):
        s = s[: int(max_file_sec * sr)]
    stereo_seg = None
    if stereo is not None and stereo.shape[1] > onset:
        stereo_seg = stereo[:, onset : onset + len(s)]

    absmax = float(np.max(np.abs(s))) + 1e-12
    n_bin = max(1, int(round(bin_ms * 1e-3 * sr)))
    n_bins = min(int(math.ceil(len(s) / n_bin)), int(max_bins))
    bins = []
    for i in range(n_bins):
        seg = s[i * n_bin : (i + 1) * n_bin]
        if len(seg) == 0:
            break
        bins.append(float(np.max(np.abs(seg))) / absmax)
    peak_idx = int(np.argmax(np.abs(s)))
    peak_sec = peak_idx / sr
    peak_ms = peak_sec * 1000.0
    last_active = 0
    for i, v in enumerate(bins):
        if v > 0.01:
            last_active = i
    duration_est_sec = min(len(s) / sr, (last_active + 1) * bin_ms / 1000.0)
    # -20 dB decay time from envelope bins (first bin <= 0.1 after peak bin)
    peak_bin = int(min(len(bins) - 1, peak_idx / n_bin)) if bins else 0
    decay20_ms = None
    for i in range(peak_bin + 1, len(bins)):
        if bins[i] <= 0.1:
            decay20_ms = round((i * bin_ms) - peak_ms, 2)
            break
    n50 = min(len(s), int(0.05 * sr))
    rms50 = float(np.sqrt(np.mean(s[:n50] ** 2))) + 1e-12
    crest = absmax / rms50
    seg180 = s[: int(0.18 * sr)]
    att = s[int(0.005 * sr) : int(0.045 * sr)]
    mono_for_stereo = stereo_seg
    stereo_summary = {}
    if mono_for_stereo is not None:
        Lr = mono_for_stereo[0]
        Rr = mono_for_stereo[1]
        t0 = min(len(Lr), int(0.05 * sr))
        t1 = min(len(Lr), int(0.28 * sr))
        if t1 > t0:
            stereo_summary["tail"] = _stereo_stats(Lr[t0:t1], Rr[t0:t1])
        stereo_summary["attack"] = _stereo_stats(
            Lr[: min(len(Lr), int(0.035 * sr))], Rr[: min(len(Rr), int(0.035 * sr))]
        )

    pitch = _pitch_sweep_from_signal(s, sr)
    p_seg, f_seg = _fft_power(seg180, sr)
    centroid = float((p_seg * f_seg).sum() / (1e-18 + p_seg.sum()))
    result = {
        "sourceType": "audio",
        "path": str(Path(path).resolve()),
        "sampleRate": sr,
        "startSec": applied_start,
        "onsetSec": round(applied_start + onset / sr, 5),
        "analysisSec": round(len(s) / sr, 4),
        "peakMs": round(peak_ms, 2),
        "durationEstSec": round(duration_est_sec, 4),
        "decay20Ms": decay20_ms,
        "crest": round(crest, 3),
        "rms50": round(rms50, 5),
        "peak": round(absmax, 5),
        "binMs": bin_ms,
        "envelopeRel": [round(v, 4) for v in bins],
        "bandsDb": _band_fractions_db(seg180, sr),
        "broadBandsDb": _broad_bands_db(seg180, sr),
        "click2to5kDb": _band_frac_db(att, sr, 2000.0, 5000.0),
        "sub20to45Db": _band_frac_db(seg180, sr, 20.0, 45.0),
        "centroidHz": round(centroid, 1),
        "stereo": stereo_summary,
        "pitch": pitch,
    }
    result["recipe"] = _recipe_from_analysis(
        envelope_bins=bins,
        bin_ms=bin_ms,
        pitch=pitch,
        duration_sec=duration_est_sec,
        click2to5k_db=result["click2to5kDb"],
        rms50=rms50,
    )
    return result


# ---------------------------------------------------------------------------
# Waveform image analysis (PNG/JPEG via ffmpeg)
# ---------------------------------------------------------------------------


def _read_image_gray(path: str | Path) -> np.ndarray:
    """Decode an image to a 2D uint8 grayscale array using ffmpeg/ffprobe."""
    p = str(path)
    try:
        dims = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0",
                p,
            ],
            timeout=20,
        ).decode().strip()
        w, h = [int(x) for x in dims.split(",")[:2]]
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            timeout=30,
        )
        arr = np.frombuffer(raw, dtype=np.uint8)
        if arr.size < w * h:
            raise ValueError("decoded image smaller than expected")
        return arr[: w * h].reshape(h, w)
    except FileNotFoundError as e:
        raise RuntimeError("ffmpeg/ffprobe are required for image analysis") from e


def analyze_waveform_image(
    path: str | Path,
    *,
    ms_per_px: float | None = None,
    bpm: float | None = None,
    grid_beats: float = 0.0625,
    dark_threshold: int = 120,
    bin_ms: float = DEFAULT_BIN_MS,
    lobe_threshold_frac: float = 0.17,
    max_bins: int = 200,
) -> dict:
    """Analyze a rendered waveform screenshot (like the 808 kick analysis)."""
    img = _read_image_gray(path)
    h, w = img.shape
    top_rows = min(30, max(4, h // 10))
    col_means = img[:top_rows, :].mean(axis=0)
    bg_med = float(np.median(col_means))
    grid_cols = np.where(col_means < bg_med - 4)[0]
    lines = []
    if len(grid_cols):
        cur = [int(grid_cols[0])]
        for c in grid_cols[1:]:
            c = int(c)
            if c == cur[-1] + 1:
                cur.append(c)
            else:
                lines.append(float(np.mean(cur)))
                cur = [c]
        lines.append(float(np.mean(cur)))
    spacing = [round(float(lines[i] - lines[i - 1]), 2) for i in range(1, len(lines))]
    grid_px = float(np.median(spacing)) if spacing else None
    if ms_per_px is None:
        if grid_px and bpm and grid_beats:
            ms_per_px = (float(grid_beats) * 60000.0 / float(bpm)) / grid_px
        else:
            raise ValueError(
                "ms_per_px is required (or provide bpm + grid_beats and a visible grid)"
            )
    ms_per_px = float(ms_per_px)

    mask = img < int(dark_threshold)
    row_counts = mask.sum(axis=1)
    center_y = int(np.argmax(row_counts))
    pos_h = np.zeros(w, dtype=np.float64)
    neg_h = np.zeros(w, dtype=np.float64)
    for x in range(w):
        up = np.where(mask[:center_y, x])[0]
        dn = np.where(mask[center_y + 1 :, x])[0]
        if len(up):
            pos_h[x] = center_y - up[0]
        if len(dn):
            neg_h[x] = dn[-1] + 1
    amp = np.maximum(pos_h, neg_h)
    max_amp = float(amp.max()) + 1e-12
    active = np.where(amp > 0.02 * max_amp)[0]
    x0 = int(active[0]) if len(active) else 0
    x1 = int(active[-1]) if len(active) else w - 1
    # normalize active region to ms
    def x_to_ms(x):
        return (x - x0) * ms_per_px

    total_ms = max(1.0, x_to_ms(x1))
    n_bins = min(int(math.ceil(total_ms / bin_ms)), int(max_bins))
    bins = []
    hf_overlap = []
    for i in range(n_bins):
        t_lo = i * bin_ms
        t_hi = (i + 1) * bin_ms
        xa = x0 + int(round(t_lo / ms_per_px))
        xb = x0 + int(round(t_hi / ms_per_px))
        xa = max(0, min(w - 1, xa))
        xb = max(xa + 1, min(w, xb))
        seg = amp[xa:xb]
        bins.append(float(seg.max() / max_amp) if len(seg) else 0.0)
        po = pos_h[xa:xb] > 0.08 * max_amp
        ne = neg_h[xa:xb] > 0.08 * max_amp
        hf_overlap.append(float(np.mean(po & ne)) if len(po) else 0.0)
    peak_idx = int(np.argmax(amp))
    peak_ms = x_to_ms(peak_idx)
    last_active = 0
    for i, v in enumerate(bins):
        if v > 0.01:
            last_active = i
    duration_est_sec = min(total_ms, (last_active + 1) * bin_ms) / 1000.0
    peak_bin = int(min(len(bins) - 1, peak_ms / bin_ms)) if bins else 0
    decay20_ms = None
    for i in range(peak_bin + 1, len(bins)):
        if bins[i] <= 0.1:
            decay20_ms = round(i * bin_ms - peak_ms, 2)
            break

    # half-cycle frequencies from the pos/neg sign sequence
    sign = np.where(pos_h >= neg_h, 1, -1)
    zcs = []
    for x in range(max(1, x0), min(w, x1 + 1)):
        if sign[x] != sign[x - 1]:
            zcs.append(x)
    hc = []
    for i in range(1, len(zcs)):
        half_px = zcs[i] - zcs[i - 1]
        if half_px >= 2:
            t_ms = (0.5 * (zcs[i] + zcs[i - 1]) - x0) * ms_per_px
            half_ms = half_px * ms_per_px
            if half_ms > 0.8 and t_ms <= 450:
                hc.append([round(float(t_ms), 2), round(float(1000.0 / (2.0 * half_ms)), 2)])
    # fit sweep from image half cycles
    pitch = {"available": False, "halfCycleFreqs": hc[:32]}
    if len(hc) >= 4:
        ts = np.array([p[0] / 1000.0 for p in hc[:32]])
        fs = np.array([p[1] for p in hc[:32]])

        def model(t, f_end, df, tau):
            return f_end + df * np.exp(-t / tau)

        try:
            popt, _ = curve_fit(
                model,
                ts,
                fs,
                p0=[max(20.0, float(fs.min())), float(fs.max() - fs.min()), 0.025],
                bounds=([5.0, 0.0, 0.001], [2000.0, 8000.0, 0.5]),
                maxfev=20000,
            )
            f_end, df, tau = [float(v) for v in popt]
            pred = model(ts, *popt)
            r2 = 1.0 - float(np.sum((fs - pred) ** 2)) / (
                float(np.sum((fs - fs.mean()) ** 2)) + 1e-18
            )
            pitch = {
                "available": True,
                "method": "image_half_cycles",
                "halfCycleFreqs": hc[:32],
                "fit": {
                    "f_start_hz": round(f_end + df, 2),
                    "f_end_hz": round(f_end, 2),
                    "df_hz": round(df, 2),
                    "tau_ms": round(tau * 1000.0, 2),
                    "r2": round(r2, 4),
                    "nPoints": len(hc[:32]),
                },
                "sweep": bool(r2 >= 0.8 and df > 0.15 * max(f_end, 1.0)),
                "f0MedianHz": round(float(np.median(fs)), 2),
            }
        except Exception:
            pass

    result = {
        "sourceType": "image",
        "path": str(Path(path).resolve()),
        "imageSize": {"width": w, "height": h},
        "gridLinesX": [round(x, 2) for x in lines],
        "gridSpacingPx": spacing,
        "gridSpacingPxMedian": grid_px,
        "gridBeats": grid_beats,
        "bpm": bpm,
        "msPerPx": round(ms_per_px, 5),
        "centerY": center_y,
        "waveRegionX": [x0, x1],
        "peakMs": round(peak_ms, 2),
        "durationEstSec": round(duration_est_sec, 4),
        "decay20Ms": decay20_ms,
        "binMs": bin_ms,
        "envelopeRel": [round(v, 4) for v in bins],
        "hfOverlap": [round(v, 3) for v in hf_overlap],
        "pitch": pitch,
    }
    result["recipe"] = _recipe_from_analysis(
        envelope_bins=bins,
        bin_ms=bin_ms,
        pitch=pitch,
        duration_sec=duration_est_sec,
        click2to5k_db=round(10.0 * math.log10(max(float(hf_overlap[0]) if hf_overlap else 0.0, 1e-6)), 2),
        rms50=0.19,
    )
    return result


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


def _envelope_from_bins(
    bins: list[float], bin_ms: float, total_sec: float
) -> PchipInterpolator:
    pts = [(0.0, 0.0)]
    for i, v in enumerate(bins):
        t = ((i + 0.5) * bin_ms) / 1000.0
        if t >= total_sec:
            break
        pts.append((t, float(max(0.0, v))))
    if len(pts) < 2:
        pts = [(0.0, 0.0), (total_sec, 0.0)]
    else:
        last_v = pts[-1][1]
        if pts[-1][0] < total_sec:
            pts.append((min(total_sec, pts[-1][0] + bin_ms / 1000.0), max(0.0, last_v * 0.25)))
        if pts[-1][0] < total_sec:
            pts.append((total_sec, 0.0))
    # collapse duplicate times
    uniq = []
    for t, v in pts:
        if uniq and abs(t - uniq[-1][0]) < 1e-6:
            uniq[-1] = (t, v)
        else:
            uniq.append((t, v))
    ts = np.array([p[0] for p in uniq], dtype=np.float64)
    vs = np.array([p[1] for p in uniq], dtype=np.float64)
    return PchipInterpolator(ts, vs, extrapolate=False)


def synthesize_beat_wave(
    recipe: dict | None = None,
    *,
    f_start_hz: float | None = None,
    f_end_hz: float | None = None,
    pitch_tau_ms: float | None = None,
    pitch_points: list[list[float]] | None = None,
    duration_sec: float | None = None,
    envelope_points: list[list[float]] | None = None,
    envelope_bins: list[float] | None = None,
    envelope_bin_ms: float | None = None,
    click_amp: float | None = None,
    click_hp_hz: float | None = None,
    click_lp_hz: float | None = None,
    click_tau_ms: float | None = None,
    click_start_ms: float | None = None,
    seed: int = 11,
    rms50: float | None = None,
    peak_max: float = 0.85,
    fade_out_ms: float | None = None,
    edge_fade_ms: float = 4.0,
) -> tuple[np.ndarray, dict]:
    """Synthesize a pitch-swept drum waveform with all tweak parameters exposed.

    Envelope can be given as explicit ``envelope_points`` ``[[t_sec, amp], ...]``
    or from ``envelope_bins`` + ``envelope_bin_ms`` (or from ``recipe``).
    Pitch can be the exponential sweep (``f_start_hz``/``f_end_hz``/``pitch_tau_ms``)
    or explicit ``pitch_points`` ``[[t_sec, hz], ...]`` (PCHIP interpolation).
    Raises ValueError for recipe kinds other than ``pitch_sweep_sine``.
    """
    r = dict(recipe or {})
    if r.get("kind") not in (None, "", "pitch_sweep_sine"):
        raise ValueError(
            f"recipe kind '{r.get('kind')}' is not synthesizable as a pitch sweep; "
            "use the profile for sample matching or set kind='pitch_sweep_sine'"
        )
    f_start = float(f_start_hz if f_start_hz is not None else r.get("f_start_hz", 220.0))
    f_end = float(f_end_hz if f_end_hz is not None else r.get("f_end_hz", 44.0))
    tau_ms = float(pitch_tau_ms if pitch_tau_ms is not None else r.get("pitch_tau_ms", 25.0))
    dur = float(duration_sec if duration_sec is not None else r.get("duration_sec", 0.16))
    dur = max(0.01, min(2.5, dur))
    bins = envelope_bins if envelope_bins is not None else r.get("envelope_bins")
    bin_ms = float(
        envelope_bin_ms if envelope_bin_ms is not None else r.get("bin_ms", DEFAULT_BIN_MS)
    )
    c_amp = float(click_amp if click_amp is not None else r.get("click_amp", 0.0))
    c_hp = float(click_hp_hz if click_hp_hz is not None else r.get("click_hp_hz", 250.0))
    c_lp = float(click_lp_hz if click_lp_hz is not None else r.get("click_lp_hz", 6000.0))
    c_tau = float(click_tau_ms if click_tau_ms is not None else r.get("click_tau_ms", 4.0)) / 1000.0
    c_start = float(click_start_ms if click_start_ms is not None else r.get("click_start_ms", 0.5)) / 1000.0
    rms_target = float(rms50 if rms50 is not None else r.get("rms50", 0.19))
    rms_target = max(1e-4, min(0.9, rms_target))

    n = int(round(dur * SR))
    t = np.arange(n) / SR

    if envelope_points is not None:
        pts = sorted([(float(p[0]), float(p[1])) for p in envelope_points])
        ts = np.array([p[0] for p in pts])
        vs = np.array([p[1] for p in pts])
        env_interp = PchipInterpolator(ts, vs, extrapolate=False)
        env = env_interp(t)
    elif bins:
        env_interp = _envelope_from_bins([float(v) for v in bins], bin_ms, dur)
        env = env_interp(t)
    else:
        # simple measured-default fallback
        pts = [
            (0.0, 0.0),
            (0.010, 0.72),
            (0.020, 0.86),
            (0.028, 1.0),
            (0.045, 0.89),
            (0.075, 0.79),
            (0.095, 0.70),
            (0.115, 0.51),
            (0.135, 0.31),
            (min(dur, 0.154), 0.0),
        ]
        ts = np.array([p[0] for p in pts])
        vs = np.array([p[1] for p in pts])
        env = PchipInterpolator(ts, vs, extrapolate=False)(t)
    env = np.nan_to_num(env, nan=0.0)
    env = np.maximum(0.0, env)
    # ensure silent ending
    if fade_out_ms and fade_out_ms > 0:
        fade_n = min(n, int(round(fade_out_ms * 1e-3 * SR)))
    else:
        # fade the last 10% or 4 ms, whichever is larger
        fade_n = min(n, max(int(0.004 * SR), int(0.08 * n)))
    if fade_n > 1:
        env[-fade_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n)))

    df = max(0.0, f_start - f_end)
    tau = max(1e-4, tau_ms / 1000.0)
    if pitch_points is not None and len(pitch_points) >= 2:
        pp = sorted([(float(p[0]), float(p[1])) for p in pitch_points])
        pts_t = np.array([p[0] for p in pp], dtype=np.float64)
        pts_f = np.array([max(1.0, p[1]) for p in pp], dtype=np.float64)
        fp = PchipInterpolator(pts_t, pts_f, extrapolate=False)
        freq = fp(np.clip(t, pts_t[0], pts_t[-1]))
        # integrate phase numerically for arbitrary pitch trajectories
        phase = 2.0 * math.pi * np.concatenate([[0.0], np.cumsum(freq[:-1]) / SR])
        pitch_mode = "pitch_points"
    else:
        freq = f_end + df * np.exp(-t / tau)
        phase = 2.0 * math.pi * (f_end * t + df * tau * (1.0 - np.exp(-t / tau)))
        pitch_mode = "exponential"
    body = env * np.sin(phase)

    if c_amp > 0 and c_lp > c_hp:
        rng = np.random.default_rng(int(seed))
        noise = rng.standard_normal(n)
        sos = butter(2, [max(20.0, c_hp), min(SR * 0.49, c_lp)], btype="band", fs=SR, output="sos")
        noise = sosfilt(sos, noise)
        noise /= np.sqrt(np.mean(noise**2)) + 1e-18
        tr = t - c_start
        c_env = np.where(tr >= 0, np.exp(-np.maximum(tr, 0.0) / max(1e-4, c_tau)), 0.0)
        c_env *= 1.0 - np.exp(-np.maximum(tr, 0.0) / 0.0005)
        body = body + c_amp * c_env * noise

    # edge fade-in to zero (first sample exact zero) and end fade already applied
    if edge_fade_ms and edge_fade_ms > 0:
        fi = min(n // 4, int(round(edge_fade_ms * 1e-3 * SR)))
        if fi > 1:
            body[:fi] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fi)))
    body[:1] = 0.0
    body[-1:] = 0.0

    # normalize rms50 and cap peak
    n50 = min(n, int(0.05 * SR))
    r50 = float(np.sqrt(np.mean(body[:n50] ** 2))) + 1e-12
    body = body * (rms_target / r50)
    peak = float(np.max(np.abs(body)))
    peak_capped = False
    if peak > peak_max:
        body *= peak_max / peak
        peak_capped = True
        peak = peak_max
    body = np.clip(body, -0.999, 0.999)
    info = {
        "kind": "pitch_sweep_sine",
        "pitchMode": pitch_mode,
        "f_start_hz": round(f_start, 2),
        "f_end_hz": round(f_end, 2),
        "pitch_tau_ms": round(tau_ms, 3),
        "pitch_points": [
            [round(float(a), 5), round(float(b), 2)] for a, b in pitch_points
        ] if pitch_points is not None else None,
        "duration_sec": round(dur, 4),
        "envelope_points": [[round(float(a), 4), round(float(b), 4)] for a, b in zip(ts, vs)]
        if envelope_points is not None
        else ([round(float(v), 4) for v in bins] if bins else None),
        "envelope_bin_ms": round(bin_ms, 3) if bins else None,
        "click_amp": round(c_amp, 3),
        "click_hp_hz": round(c_hp, 2),
        "click_lp_hz": round(c_lp, 2),
        "click_tau_ms": round(c_tau * 1000.0, 3),
        "click_start_ms": round(c_start * 1000.0, 3),
        "seed": int(seed),
        "rms50Target": round(rms_target, 5),
        "rms50": round(float(np.sqrt(np.mean(body[:n50] ** 2))), 5),
        "peak": round(float(np.max(np.abs(body))), 5),
        "peakCapped": peak_capped,
        "firstSample": float(body[0]),
        "lastSample": float(body[-1]),
        "sampleRate": SR,
    }
    return body, info


def write_wave(path: str | Path, audio: np.ndarray, sr: int = SR) -> Path:
    import soundfile as sf

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(p), np.asarray(audio, dtype=np.float64), int(sr), subtype="PCM_24")
    return p


def analyze_any_wave(
    *,
    wav_path: str | Path | None = None,
    image_path: str | Path | None = None,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    onset_sec: float | None = None,
    bin_ms: float = DEFAULT_BIN_MS,
    ms_per_px: float | None = None,
    bpm: float | None = None,
    grid_beats: float = 0.0625,
    dark_threshold: int = 120,
) -> dict:
    if wav_path:
        return analyze_audio_wave(
            wav_path,
            start_sec=start_sec,
            duration_sec=duration_sec,
            onset_sec=onset_sec,
            bin_ms=bin_ms,
        )
    if image_path:
        return analyze_waveform_image(
            image_path,
            ms_per_px=ms_per_px,
            bpm=bpm,
            grid_beats=grid_beats,
            dark_threshold=dark_threshold,
            bin_ms=bin_ms,
        )
    raise ValueError("Provide wav_path or image_path")
