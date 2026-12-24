"""WAV -> drum pattern extraction and push to Bitwig via the DrumsMCP bridge."""

from __future__ import annotations

import math
from pathlib import Path

from bitwig_core_mcp.paths import atomic_write_json

import bitwig
from analysis import separate_stems, track_beats
from common import (
    WORK_DIR,
    BridgeError,
    bridge_request,
    bridge_track,
    clamp,
    ensure_dir,
    make_id,
    project_tempo,
    read_json,
    resolve_audio_path,
    round2,
    slice_audio,
    round4,
    to_db,
    write_json,
)


# Co-onset kick/snare arbitration: a kick that fires within ±20 ms of a snare
# is only kept when its 30-100 Hz sub energy clears a fraction of the clip's
# 75th-percentile solo-kick sub energy (real kick underneath vs. snare body
# tripping the kick detector).
CO_ONSET_WINDOW_SEC = 0.02
KICK_SUB_FLOOR_RATIO = 0.5
# High-band snare candidates that are both low-confidence and low-velocity are
# hi-hat bleed rather than backbeat snares.
GHOST_SNARE_CONF_MAX = 0.70
GHOST_SNARE_VEL_MAX = 0.40
# Long files have loud peaks in some sections and quiet ghost hits/rolls in
# others. Normalising onset flux by the whole-file maximum hides those quiet
# hits, so normalise against a local running maximum instead (with a floor so
# near-silent sections are not amplified into noise).
LOCAL_NORM_WINDOW_SEC = 2.0
LOCAL_NORM_FLOOR_FRAC = 0.20


def _refine_onset(y, sr: int, t: float) -> float:
    """Spectral-flux peaks can lead the transient by ~10 ms; snap to the steepest
    local amplitude rise within ±40 ms."""
    import numpy as np

    rad = int(0.04 * sr)
    center = int(round(t * sr))
    start = max(0, center - rad)
    end = min(len(y), center + rad)
    seg = np.abs(y[start:end]).astype(np.float64)
    if len(seg) < 16:
        return t
    win = max(1, int(0.002 * sr))
    env = np.convolve(seg, np.ones(win) / win, mode="same")
    step = max(1, int(0.003 * sr))
    diff = env[step:] - env[:-step]
    if len(diff) == 0:
        return t
    i = int(np.argmax(diff))
    return clamp((start + i + step / 2.0) / sr, 0.0, len(y) / sr)


def _hit_features(y, sr: int, t: float, spectral_sec: float) -> dict | None:
    import numpy as np

    idx = int(round(t * sr))
    start = max(0, idx - int(0.004 * sr))
    spec_end = min(len(y), idx + max(64, int(spectral_sec * sr)))
    seg = y[start:spec_end].astype(np.float64).copy()
    if len(seg) < 64:
        seg = np.pad(seg, (0, 64 - len(seg)))

    # Taper the tail so an abruptly short synthetic/edited hit doesn't leak energy
    # across the whole spectrum; keep the analysis window shorter than one 16th note.
    n = len(seg)
    fade = int(n * 0.25)
    if fade > 1:
        seg[-fade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade)))
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    power = spec**2

    def band(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs < hi)
        return float(power[mask].sum())

    total = sum(band(lo, hi) for lo, hi in ((20, 150), (150, 400), (400, 2000), (2000, 6000), (6000, 16000))) + 1e-12
    low = band(20, 150) / total
    lowmid = band(150, 400) / total
    mid = band(400, 2000) / total
    high = band(2000, 6000) / total
    air = band(6000, 16000) / total
    # Snare body (150-300 Hz) and crack (1.5-6 kHz) are more discriminative than
    # the broad low-mid/high buckets: closed hats have almost no sub-300 Hz body.
    body = band(150, 300) / total
    crack = band(1500, 6000) / total
    below300 = band(20, 300) / total
    # Sub-kick fundamental takes the place of the broad 20-150 Hz bucket for
    # kick detection: snares carry body at 150-250 Hz but no 30-100 Hz punch.
    sub_power = band(30, 100)
    sub = sub_power / total
    centroid = float((freqs * spec).sum() / (spec.sum() + 1e-12))
    eps = 1e-12
    flatness = float(np.exp(np.mean(np.log(spec + eps))) / (np.mean(spec) + eps))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(seg).astype(np.int8))) > 0))

    # Decay measured on a longer window (~0.30 s) at ~1.5 ms frames: time to -20 dB.
    d_start = max(0, idx - int(0.004 * sr))
    d_end = min(len(y), idx + int(0.30 * sr))
    dseg = y[d_start:d_end].astype(np.float64)
    hop = max(16, int(0.0015 * sr))
    usable = (len(dseg) // hop) * hop
    if usable >= hop:
        env = np.sqrt(np.mean(dseg[:usable].reshape(-1, hop) ** 2, axis=1)) + 1e-12
        peak_i = int(np.argmax(env))
        threshold = env[peak_i] * (10.0 ** (-20.0 / 20.0))
        after = np.where(env[peak_i:] < threshold)[0]
        decay_s = float(after[0] * hop / sr) if len(after) else float((len(env) - peak_i) * hop / sr)
    else:
        decay_s = 0.05

    r_end = min(len(y), idx + int(0.06 * sr))
    rseg = y[idx:r_end].astype(np.float64)
    if len(rseg) == 0:
        rseg = seg
    rms50 = float(np.sqrt(np.mean(rseg**2))) + 1e-12
    peak_amp = float(np.max(np.abs(seg))) if len(seg) else 0.0

    return {
        "low": low,
        "lowmid": lowmid,
        "mid": mid,
        "high": high,
        "air": air,
        "body": body,
        "crack": crack,
        "below300": below300,
        "sub": sub,
        "subPower": sub_power,
        "centroid": centroid,
        "flatness": flatness,
        "zcr": zcr,
        "decaySec": decay_s,
        "peakAmp": peak_amp,
        "rms50": rms50,
    }


def _detect_band_onsets(y, sr: int, sensitivity: float) -> list[tuple[str, float, float]]:
    """Detect onsets independently in low / mid / high bands so simultaneous
    kick+snare / kick+hat hits are not merged into a single onset."""
    import librosa
    import numpy as np
    from scipy.ndimage import maximum_filter1d

    hop = 256
    n_fft = 2048
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, center=True))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    sens = clamp(float(sensitivity), 0.0, 1.0)
    delta = clamp(0.14 - 0.10 * sens, 0.03, 0.20)
    # onset_detect returns the first frame crossing its threshold, which can be
    # several frames before the spectral-flux peak. Threshold on the local peak
    # so strong hits whose onset frame lands on the rising edge are not dropped.
    min_ratio = clamp(0.26 - 0.16 * sens, 0.08, 0.32)
    wait = max(1, int(0.05 * sr / hop))
    peak_ahead = max(2, int(0.02 * sr / hop))
    local_win = max(1, int(LOCAL_NORM_WINDOW_SEC * sr / hop))
    band_defs = {"low": (30, 130), "mid": (250, 4000), "high": (5000, 16000)}
    out: list[tuple[str, float, float]] = []
    for band, (lo, hi) in band_defs.items():
        mask = (freqs >= lo) & (freqs < hi)
        if not np.any(mask):
            continue
        sb = S[mask].sum(axis=0)
        flux = np.maximum(0.0, np.diff(sb, prepend=sb[0]))
        fmax = float(flux.max())
        if fmax <= 1e-9:
            continue
        scale = np.maximum(
            maximum_filter1d(flux, size=local_win, mode="nearest"),
            fmax * LOCAL_NORM_FLOOR_FRAC,
        )
        fn = flux / np.maximum(scale, 1e-9)
        frames = librosa.onset.onset_detect(
            onset_envelope=fn,
            sr=sr,
            hop_length=hop,
            units="frames",
            backtrack=False,
            delta=delta,
            wait=wait,
        )
        for fr in frames:
            lo_idx = max(0, fr - 1)
            hi_idx = min(len(fn), fr + peak_ahead + 1)
            ratio = float(fn[lo_idx:hi_idx].max())
            if ratio < min_ratio:
                continue
            t = float(librosa.frames_to_time(fr, sr=sr, hop_length=hop))
            out.append((band, t, ratio))
    return out


def _classify_for_band(band: str, f: dict) -> tuple[str, float] | None:
    low, lowmid, mid, high, air = f["low"], f["lowmid"], f["mid"], f["high"], f["air"]
    body = float(f.get("body", 0.0) or 0.0)
    crack = float(f.get("crack", high) or 0.0)
    below300 = float(f.get("below300", low + lowmid) or 0.0)
    sub = float(f.get("sub", low) or 0.0)
    hf = high + air
    centroid = f["centroid"]
    decay = f["decaySec"]

    if band == "low":
        # A body-heavy snare can trigger the low-band onset but its low-mid body
        # (150-300 Hz) dominates the kick fundamental; keep it out of kick/tom.
        body_dominant = (
            body >= 0.30
            and lowmid >= 0.45
            and lowmid > low * 1.35
            and centroid >= 800.0
        )
        if body_dominant:
            if decay > 0.12 and centroid < 1200.0:
                return "tom", round2(clamp(0.45 + lowmid * 0.5, 0.3, 0.9))
            return "snare", round2(
                clamp(0.45 + lowmid * 0.45 + crack * 0.5 + below300 * 0.15, 0.35, 0.95)
            )
        if sub < 0.12:
            return None
        if lowmid > low * 0.85 and centroid > 250.0 and decay > 0.08:
            return "tom", round2(clamp(0.45 + (lowmid - low) * 0.7, 0.3, 0.9))
        return "kick", round2(clamp(0.45 + low * 0.5, 0.3, 0.95))

    if band == "mid":
        if lowmid + mid < 0.08 and body < 0.05:
            return None
        if hf > 0.7 and low < 0.2 and (lowmid + mid) < 0.25 and body < 0.15:
            return None
        if lowmid > 0.45 and centroid < 900.0 and decay > 0.10 and mid < 0.2:
            return "tom", round2(clamp(0.45 + lowmid * 0.5, 0.3, 0.9))
        if body >= 0.20 and lowmid >= 0.25:
            return "snare", round2(
                clamp(0.45 + body * 0.35 + lowmid * 0.25 + crack * 0.30 + hf * 0.10, 0.35, 0.95)
            )
        if decay < 0.05 and centroid > 3000.0:
            return "perc", round2(clamp(0.45 + (mid + high) * 0.6, 0.3, 0.9))
        # A snare needs meaningful 150-300 Hz body; without it this is more
        # likely hat/perc leakage than a snare crack.
        if body >= 0.12:
            return "snare", round2(clamp(0.45 + (lowmid + mid + high) * 0.5, 0.3, 0.95))
        return None

    if band == "high":
        if hf < 0.15:
            return None
        # Airy, noisy high-frequency hits can carry low-mid/body bleed from a
        # neighbouring snare tail; centroid/ZCR/air separate them from a snare.
        noisy_hat = air >= 0.30 and centroid >= 7500.0 and f["zcr"] >= 0.22 and body < 0.55
        if noisy_hat:
            if decay > 0.5:
                return "cymbal", round2(clamp(0.5 + hf * 0.4, 0.35, 0.95))
            if decay > 0.12:
                return "hh_open", round2(clamp(0.5 + hf * 0.4, 0.35, 0.95))
            return "hh_closed", round2(clamp(0.5 + hf * 0.4, 0.35, 0.95))
        # Closed/open hats carry almost nothing below 300 Hz; a high-band hit with
        # real snare body (150-300 Hz) is a snare/crack, not a hat or generic perc.
        if body >= 0.20 and below300 >= 0.25 and (lowmid + mid) >= 0.15:
            if decay > 0.12 and centroid < 1200.0:
                return "tom", round2(clamp(0.45 + lowmid * 0.5, 0.3, 0.9))
            return "snare", round2(
                clamp(
                    0.45
                    + body * 0.35
                    + below300 * 0.30
                    + crack * 0.20
                    + hf * 0.15,
                    0.35,
                    0.95,
                )
            )
        if (lowmid + mid) > 0.2 and air < 0.5:
            if decay < 0.06 and centroid > 3500.0:
                return "perc", round2(clamp(0.4 + hf * 0.4, 0.25, 0.85))
            if body >= 0.12 and below300 >= 0.20:
                return "snare", round2(clamp(0.4 + (lowmid + mid) * 0.5, 0.25, 0.9))
            return None
        if decay > 0.5:
            return "cymbal", round2(clamp(0.5 + hf * 0.4, 0.35, 0.95))
        if decay > 0.12:
            return "hh_open", round2(clamp(0.5 + hf * 0.4, 0.35, 0.95))
        return "hh_closed", round2(clamp(0.5 + hf * 0.4, 0.35, 0.95))
    return None


def _arbitrate_co_onsets(hits: list[dict]) -> tuple[list[dict], int]:
    """Drop duplicate kick labels that only ride a snare transient.

    The low and mid onset detectors can fire on the same body-heavy snare.
    Keep both labels only when the 30-100 Hz sub energy shows a real kick
    underneath; otherwise the snare wins.
    """
    import numpy as np

    kicks = [h for h in hits if h["class"] == "kick"]
    snares = [h for h in hits if h["class"] == "snare"]
    if not kicks or not snares:
        return hits, 0

    def _sub_power(h: dict) -> float:
        f = h["f"]
        if f.get("subPower") is not None:
            return float(f["subPower"])
        return float(f.get("sub", f.get("low", 0.0)) or 0.0)

    solo_subs = [
        _sub_power(k)
        for k in kicks
        if not any(abs(k["time"] - s["time"]) <= CO_ONSET_WINDOW_SEC for s in snares)
    ]
    kick_floor = (
        float(np.percentile(solo_subs, 75)) * KICK_SUB_FLOOR_RATIO if solo_subs else 0.25
    )

    drop = {
        id(k)
        for k in kicks
        if any(abs(k["time"] - s["time"]) <= CO_ONSET_WINDOW_SEC for s in snares)
        and _sub_power(k) < kick_floor
    }
    if not drop:
        return hits, 0
    return [h for h in hits if id(h) not in drop], len(drop)


def extract_drum_pattern(
    wav_path: str | None = None,
    is_full_mix: bool = False,
    target_bpm: float | None = None,
    sensitivity: float = 0.5,
    include_hits: bool = False,
    anchor: str = "file_start",
    start_sec: float | None = None,
    end_sec: float | None = None,
    file_ref: str | None = None,
    ghost_conf_max: float = GHOST_SNARE_CONF_MAX,
    ghost_vel_max: float = GHOST_SNARE_VEL_MAX,
) -> dict:
    import librosa
    import numpy as np

    if anchor not in ("file_start", "first_downbeat"):
        raise ValueError("anchor must be 'file_start' or 'first_downbeat'")
    ref = file_ref or wav_path
    if not ref:
        raise ValueError("Provide wav_path or file_ref")
    path = resolve_audio_path(ref)
    # Crop [start_sec, end_sec] before Demucs/analysis so long songs can be
    # processed by section; times are reported relative to the slice start.
    effective_path, slice_start, slice_end = slice_audio(path, start_sec, end_sec)
    source_path = effective_path
    drums_stem_path = None
    stems_info = None
    if is_full_mix:
        stems_info = separate_stems(effective_path)
        drums_stem_path = stems_info["stems"]["drums"]["file"]
        source_path = Path(drums_stem_path)

    y, sr = librosa.load(str(source_path), sr=44100, mono=True)
    duration = len(y) / sr
    if duration < 0.2:
        raise ValueError("Audio is too short for drum extraction.")

    beats_info = track_beats(y, sr, source_path, prefer_beat_this=True)
    if target_bpm is not None and target_bpm > 0:
        bpm = float(target_bpm)
        bpm_source = "target_bpm"
    else:
        bpm = float(beats_info["bpm"])
        bpm_source = beats_info["method"]
    if not (bpm > 0):
        raise ValueError("Could not determine BPM; pass target_bpm.")
    beat_period = 60.0 / bpm

    if anchor == "first_downbeat":
        downbeats = beats_info.get("downbeats") or []
        beat_list = beats_info.get("beats") or []
        if downbeats:
            beat_origin_sec = float(downbeats[0])
        elif beat_list:
            beat_origin_sec = float(beat_list[0])
        else:
            beat_origin_sec = 0.0
        beat_origin_sec = clamp(beat_origin_sec, 0.0, max(0.0, duration - 1e-6))
    else:
        beat_origin_sec = 0.0

    sens = clamp(float(sensitivity), 0.0, 1.0)
    spectral_sec = clamp(0.8 * (beat_period / 4.0), 0.06, 0.12)
    candidates = _detect_band_onsets(y, sr, sens)

    raw = []
    for band, t_flux, ratio in candidates:
        # Keep the spectral-flux onset time for event timing: _refine_onset snaps
        # to the steepest amplitude rise, which can land 10-30 ms late on
        # low-frequency kicks and collapses closely spaced roll hits. Features
        # are still measured at the refined transient peak for classification.
        t_feat = _refine_onset(y, sr, t_flux)
        t = t_flux
        if t >= duration - 0.002:
            continue
        f = _hit_features(y, sr, t_feat, spectral_sec)
        if f is None:
            continue
        classified = _classify_for_band(band, f)
        if classified is None:
            continue
        cls, conf = classified
        conf = round2(clamp(conf * (0.75 + 0.25 * min(1.0, ratio / 0.5)), 0.05, 0.99))
        raw.append(
            {
                "time": t,
                "class": cls,
                "conf": conf,
                "band": band,
                "fluxRatio": round2(ratio),
                "f": f,
            }
        )

    if not raw:
        raise ValueError(
            "No onsets detected. Try a louder/drum-only file, increase sensitivity, or set is_full_mix=true."
        )

    # Merge duplicate detections of the same class within 45 ms (e.g. snare leaking
    # into both the mid and high band).
    raw.sort(key=lambda h: (h["class"], h["time"]))
    merged = []
    for h in raw:
        if merged and h["class"] == merged[-1]["class"] and h["time"] - merged[-1]["time"] <= 0.045:
            if h["conf"] > merged[-1]["conf"]:
                merged[-1] = h
        else:
            merged.append(h)
    merged.sort(key=lambda h: (h["time"], h["class"]))
    merged, co_onset_kicks_dropped = _arbitrate_co_onsets(merged)

    rms_values = np.array([h["f"]["rms50"] for h in merged], dtype=float)
    v_ref = float(max(np.percentile(rms_values, 90), 1e-9))

    # On files with a long lead-in/bleed, beat_this can report downbeats long
    # before the drums enter. Anchor first_downbeat to the downbeat nearest the
    # first strong hit instead of blindly taking downbeats[0].
    if anchor == "first_downbeat":
        candidates = beats_info.get("downbeats") or beats_info.get("beats") or []
        if candidates:
            first_strong = None
            for h in merged:
                v = clamp(math.sqrt(float(h["f"]["rms50"]) / v_ref), 0.15, 1.0)
                if v >= 0.5:
                    first_strong = h["time"]
                    break
            if first_strong is not None:
                beat_origin_sec = min(
                    (float(x) for x in candidates), key=lambda x: abs(x - first_strong)
                )
            else:
                beat_origin_sec = float(candidates[0])
            beat_origin_sec = clamp(beat_origin_sec, 0.0, max(0.0, duration - 1e-6))

    hits = []
    pre_origin_dropped = 0
    ghost_snares_dropped = 0
    for h in merged:
        t = h["time"]
        # Allow a small tolerance (~35 ms) so a hit essentially on the downbeat
        # is snapped to beat 0 instead of being dropped by tiny tracker jitter.
        if t < beat_origin_sec - 0.035:
            pre_origin_dropped += 1
            continue
        f = h["f"]
        velocity = clamp(math.sqrt(float(f["rms50"]) / v_ref), 0.15, 1.0)
        if (
            h["class"] == "snare"
            and h["band"] == "high"
            and h["conf"] < ghost_conf_max
            and velocity < ghost_vel_max
        ):
            ghost_snares_dropped += 1
            continue
        t_rel = max(0.0, t - beat_origin_sec)
        beat_pos = t_rel * bpm / 60.0
        step16 = int(round(beat_pos / 0.25))
        grid_offset_beats = beat_pos - step16 * 0.25
        duration_beats = clamp(f["decaySec"] * bpm / 60.0, 0.05, 2.0)
        hits.append(
            {
                "index": len(hits),
                "timeSec": round4(t),
                "sourceTimeSec": round4(slice_start + t),
                "beats": round4(beat_pos),
                "step16": step16,
                "quantized16Beats": round4(step16 * 0.25),
                "gridOffsetMs": round2(grid_offset_beats * beat_period * 1000.0),
                "velocity": round4(velocity),
                "durationBeats": round4(duration_beats),
                "decaySec": round4(f["decaySec"]),
                "hitClass": h["class"],
                "confidence": h["conf"],
                "sourceBand": h["band"],
                "features": {
                    "centroidHz": round2(f["centroid"]),
                    "lowFrac": round4(f["low"]),
                    "lowMidFrac": round4(f["lowmid"]),
                    "midFrac": round4(f["mid"]),
                    "highFrac": round4(f["high"] + f["air"]),
                    "bodyFrac": round4(f["body"]),
                    "crackFrac": round4(f["crack"]),
                    "below300Frac": round4(f["below300"]),
                    "subFrac": round4(f["sub"]),
                    "flatness": round4(f["flatness"]),
                    "zcr": round4(f["zcr"]),
                    "decaySec": round4(f["decaySec"]),
                },
            }
        )

    if not hits:
        raise ValueError(
            "All detected hits were before the first downbeat; use anchor='file_start' or a longer slice."
        )

    counts: dict[str, int] = {}
    for h in hits:
        counts[h["hitClass"]] = counts.get(h["hitClass"], 0) + 1

    # Swing estimate: median delay of hits nearest odd 16ths, as % of a 16th step.
    odd_offsets = [
        h["beats"] - h["quantized16Beats"]
        for h in hits
        if h["step16"] % 2 == 1 and abs(h["beats"] - h["quantized16Beats"]) <= 0.12
    ]
    swing_percent = 0.0
    if len(odd_offsets) >= 4:
        swing_percent = round2(max(0.0, float(np.median(odd_offsets)) / 0.25 * 100.0))
    residuals = [abs(h["gridOffsetMs"]) for h in hits]
    grid_residual_ms = round2(float(np.median(residuals))) if residuals else 0.0

    pattern_id = make_id("pat", effective_path)
    pattern = {
        "schemaVersion": 1,
        "patternId": pattern_id,
        "sourcePath": str(path),
        "analyzedAudioPath": str(source_path),
        "slice": {
            "startSec": round4(slice_start),
            "endSec": round4(slice_end),
            "durationSec": round2(slice_end - slice_start),
            "cropped": effective_path != path,
        },
        "isFullMix": bool(is_full_mix),
        "drumsStemPath": drums_stem_path,
        "bpm": round2(bpm),
        "detectedBpm": beats_info["bpm"],
        "bpmSource": bpm_source,
        "anchor": anchor,
        "beatOriginSec": round4(beat_origin_sec),
        "preOriginHitsDropped": pre_origin_dropped,
        "coOnsetKicksDropped": co_onset_kicks_dropped,
        "ghostSnaresDropped": ghost_snares_dropped,
        "beatPeriodSec": round4(beat_period),
        "durationSec": round2(duration),
        "stepBeats": 0.25,
        "sensitivity": sens,
        "swingPercent": swing_percent,
        "gridResidualMs": grid_residual_ms,
        "hitCount": len(hits),
        "classCounts": counts,
        "averageConfidence": round2(float(np.mean([h["confidence"] for h in hits]))),
        "lowConfidenceCount": sum(1 for h in hits if h["confidence"] < 0.55),
        "hits": hits,
    }
    pattern_path = ensure_dir(WORK_DIR / "patterns" / pattern_id) / "pattern.json"
    write_json(pattern_path, pattern)

    summary = {
        "patternId": pattern_id,
        "source": str(path),
        "analyzedAudio": str(source_path),
        "slice": pattern["slice"],
        "drumsStemPath": drums_stem_path,
        "bpm": pattern["bpm"],
        "bpmSource": bpm_source,
        "anchor": anchor,
        "beatOriginSec": pattern["beatOriginSec"],
        "preOriginHitsDropped": pre_origin_dropped,
        "coOnsetKicksDropped": co_onset_kicks_dropped,
        "ghostSnaresDropped": ghost_snares_dropped,
        "detectedBpm": pattern["detectedBpm"],
        "durationSec": pattern["durationSec"],
        "hitCount": pattern["hitCount"],
        "classCounts": counts,
        "averageConfidence": pattern["averageConfidence"],
        "lowConfidenceCount": pattern["lowConfidenceCount"],
        "swingPercent": swing_percent,
        "gridResidualMs": grid_residual_ms,
        "firstHits": [
            {
                "timeSec": h["timeSec"],
                "sourceTimeSec": h["sourceTimeSec"],
                "beats": h["beats"],
                "step16": h["step16"],
                "class": h["hitClass"],
                "confidence": h["confidence"],
                "velocity": h["velocity"],
            }
            for h in hits[:12]
        ],
        "patternFile": str(pattern_path),
        "next": "Use push_drum_pattern_to_bitwig(pattern_id, slot, ...) to write a .bwmcp and import it; override pad_map entries if the kit names differ.",
    }
    if include_hits:
        summary["hits"] = hits
    return summary


# ---------------------------------------------------------------------------
# Push to Bitwig
# ---------------------------------------------------------------------------

def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _pad_list(pads: list[dict]) -> str:
    return ", ".join("{} {}".format(p["key"], p["name"]) for p in pads)


def _resolve_pad(pads: list[dict], ref) -> dict:
    if isinstance(ref, (int, float)) or (isinstance(ref, str) and ref.strip().isdigit()):
        key = int(ref)
        for p in pads:
            if p["key"] == key:
                return p
        raise ValueError(f"No pad at key {key}. Pads: {_pad_list(pads)}")
    wanted = str(ref).strip().lower()
    hits = [p for p in pads if p["name"].lower() == wanted]
    if not hits:
        nw = _norm(wanted)
        hits = [p for p in pads if _norm(p["name"]) == nw]
    if not hits:
        hits = [p for p in pads if wanted in p["name"].lower()]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise ValueError(f"Pad '{ref}' is ambiguous: {_pad_list(hits)}")
    raise ValueError(f"No pad named '{ref}'. Pads: {_pad_list(pads)}")


def _default_pad_for(cls: str, pads: list[dict]) -> dict | None:
    def first(pred) -> dict | None:
        for p in pads:
            if pred(p["name"].lower()):
                return p
        return None

    if cls == "kick":
        return first(lambda n: "kick" in n)
    if cls == "snare":
        return first(lambda n: "snare" in n and "rim" not in n) or first(lambda n: "snare" in n)
    if cls == "hh_closed":
        return (
            first(lambda n: ("closed" in n) and ("hh" in n or "hat" in n))
            or first(lambda n: n.strip() in ("ch", "chh") or "closed" in n)
            or first(lambda n: "hh" in n or "hat" in n)
        )
    if cls == "hh_open":
        return (
            first(lambda n: ("open" in n) and ("hh" in n or "hat" in n))
            or first(lambda n: n.strip() in ("oh", "ohh") or "open" in n)
            or first(lambda n: "hh" in n or "hat" in n)
        )
    if cls == "tom":
        return first(lambda n: "tom" in n)
    if cls == "cymbal":
        return first(lambda n: "ride" in n) or first(lambda n: "crash" in n) or first(lambda n: "cymbal" in n)
    if cls == "perc":
        return first(lambda n: "rim" in n) or first(lambda n: "perc" in n) or first(lambda n: "clap" in n)
    return None


def push_drum_pattern_to_bitwig(
    pattern_id: str,
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    pad_map: dict | None = None,
    quantize_ratio: float = 1.0,
    step_beats: float = 0.25,
    length_beats: float | None = None,
    name: str | None = None,
    overwrite: bool = False,
    min_confidence: float = 0.0,
    time_offset_sec: float = 0.0,
    velocity_exponent: float = 1.0,
) -> dict:
    if not pattern_id or "/" in pattern_id or ".." in pattern_id:
        raise ValueError("Invalid pattern_id")
    pattern_path = WORK_DIR / "patterns" / pattern_id / "pattern.json"
    if not pattern_path.is_file():
        raise FileNotFoundError(f"Pattern '{pattern_id}' not found at {pattern_path}")
    pattern = read_json(pattern_path)

    track = bridge_track({"track_name": track_name, "track_index": track_index})
    if not track.get("hasDrumPads"):
        raise ValueError(f"Track '{track['name']}' has no Drum Machine device.")
    kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
    pads = kit.get("pads", [])
    if not pads:
        raise ValueError("No populated pads found on the Drum Machine.")

    mapping: dict[str, dict] = {}
    overrides = pad_map or {}

    def hit_class(h: dict) -> str:
        cls = h["hitClass"]
        if (
            cls == "snare"
            and h.get("sourceBand") == "high"
            and overrides.get("snare_ghost") not in (None, "")
        ):
            return "snare_ghost"
        return cls

    classes_present = sorted({hit_class(h) for h in pattern.get("hits", [])})
    mapping_notes = []
    for cls in classes_present:
        if cls in overrides and overrides[cls] not in (None, ""):
            mapping[cls] = _resolve_pad(pads, overrides[cls])
        else:
            pad = _default_pad_for(cls, pads)
            if pad is not None:
                mapping[cls] = pad
            else:
                mapping_notes.append(f"no pad found for class '{cls}' (skipped)")

    q = clamp(float(quantize_ratio), 0.0, 1.0)
    max_hits = pattern.get("hits", [])
    filtered = [
        h
        for h in max_hits
        if hit_class(h) in mapping and float(h.get("confidence", 0.0)) >= min_confidence
    ]
    if not filtered:
        raise ValueError(
            "No hits matched the pad mapping and min_confidence filter. "
            f"Classes present: {classes_present}; mapped: {sorted(mapping)}; mapping notes: {mapping_notes}"
        )

    offset_beats = float(time_offset_sec) * float(pattern.get("bpm", 0.0) or 0.0) / 60.0
    vel_exp = clamp(float(velocity_exponent), 0.25, 4.0)
    events = []
    for h in filtered:
        raw = float(h["beats"]) + offset_beats
        snapped = round(raw / step_beats) * step_beats
        start = raw + (snapped - raw) * q
        start = max(0.0, start)
        cls = hit_class(h)
        vel = clamp(float(h["velocity"]), 0.05, 1.0)
        if vel_exp != 1.0:
            vel = clamp(vel ** vel_exp, 0.005, 1.0)
        events.append(
            {
                "key": int(mapping[cls]["key"]),
                "startBeats": start,
                "velocity": vel,
                "class": cls,
            }
        )

    dropped_by_length = 0
    folded_to_loop_start = 0
    if length_beats is not None:
        loop_beats = float(length_beats)
    else:
        max_start = max(e["startBeats"] for e in events)
        loop_beats = max(4.0, math.ceil(max_start / 4.0) * 4.0)

    # A hit quantized onto the loop end is the next loop's beat 0; Bitwig drops
    # events whose start equals the clip duration, so fold it to beat 0 in both
    # the explicit-length and auto-length paths.
    boundary_tol = max(1e-6, float(step_beats) * 0.5)
    kept = []
    for e in events:
        start = float(e["startBeats"])
        if start < loop_beats - 1e-9:
            kept.append(e)
        elif start - loop_beats <= boundary_tol:
            folded = dict(e)
            folded["startBeats"] = 0.0
            kept.append(folded)
            folded_to_loop_start += 1
        else:
            dropped_by_length += 1
    events = kept

    if not events:
        raise ValueError(
            f"All hits fell outside length_beats={loop_beats}; increase length_beats or use fold."
        )

    events.sort(key=lambda e: (e["startBeats"], e["key"]))
    # Collapse events that land on the same key/beat after quantization (or
    # boundary folding), keeping the strongest hit for each slot.
    deduped: list[dict] = []
    for e in events:
        if (
            deduped
            and abs(float(deduped[-1]["startBeats"]) - float(e["startBeats"])) < 1e-9
            and int(deduped[-1]["key"]) == int(e["key"])
        ):
            if float(e["velocity"]) > float(deduped[-1]["velocity"]):
                deduped[-1] = e
        else:
            deduped.append(e)
    events = deduped
    notes = [
        {
            "key": e["key"],
            "startBeats": round(float(e["startBeats"]), 6),
            "durationBeats": round(float(step_beats), 6),
            "velocity": round(float(e["velocity"]), 6),
            "releaseVelocity": 0.0,
            "channel": 0,
        }
        for e in events
    ]

    clip_name = name or "WAV Matched Groove"
    probe = bridge_request(
        "GET",
        "/v1/clip/grid",
        query={
            "trackIndex": track["index"],
            "slot": slot,
            "stepSize": step_beats,
            "steps": 1,
            "keyMin": 0,
            "keyMax": 0,
        },
        timeout=20,
    )
    if probe.get("exists") and not overwrite:
        raise BridgeError(
            f"Slot {slot} on '{track['name']}' already contains a clip"
            + (f" '{probe.get('name')}'" if probe.get("name") else "")
            + "; set overwrite=true to replace it."
        )
    if probe.get("exists") and probe.get("name") == clip_name:
        # The bridge detects replacements by observable metadata change.
        import datetime

        clip_name = f"{clip_name} ({datetime.datetime.now().strftime('%H:%M:%S')})"

    spec = {
        "schemaVersion": 1,
        "type": "notes",
        "name": clip_name,
        "timeSignature": "4/4",
        "durationBeats": loop_beats,
        "loopStartBeats": 0.0,
        "loopDurationBeats": loop_beats,
        "loopEnabled": True,
        "notes": notes,
    }
    out_path = WORK_DIR / "patterns" / pattern_id / "to_bitwig.bwmcp"
    atomic_write_json(out_path, spec, overwrite=True)
    res = bridge_request(
        "POST",
        "/v1/clip/import",
        body={
            "trackIndex": track["index"],
            "slot": int(slot),
            "path": str(out_path),
            "overwrite": bool(overwrite),
        },
        timeout=35,
    )
    try:
        actual_name = res.get("name", clip_name)
        actual_loop = float(res.get("loopLength", loop_beats) or loop_beats)
        bitwig.record_clip_source(track["index"], int(slot), str(out_path), actual_name, actual_loop)
        rb = bitwig.read_clip_notes(
            slot, track_index=track["index"], use_canonical=False
        )
        bitwig.save_pattern_store(
            track["index"],
            int(slot),
            clip_name=actual_name,
            loop_length=actual_loop,
            notes=notes,
            grid_notes=rb["notes"],
        )
    except Exception:
        bitwig.clear_pattern_store(track["index"], int(slot))
    mapping_used = {
        cls: {"key": pad["key"], "name": pad["name"]} for cls, pad in mapping.items()
    }
    pattern_bpm = pattern.get("bpm")
    try:
        live_bpm = project_tempo()
    except Exception:
        live_bpm = None
    tempo_mismatch = bool(
        pattern_bpm is not None
        and live_bpm is not None
        and abs(float(pattern_bpm) - float(live_bpm)) > 2.0
    )
    tempo_warning = (
        f"Pattern BPM {round2(float(pattern_bpm))} differs from live project tempo "
        f"{round2(float(live_bpm))}; the clip will play on the project tempo grid."
        if tempo_mismatch
        else None
    )
    out = {
        "ok": True,
        "patternId": pattern_id,
        "track": {"index": track["index"], "name": track["name"]},
        "slot": slot,
        "clipName": res.get("name", clip_name),
        "loopBeats": res.get("loopLength", loop_beats),
        "settled": res.get("settled"),
        "notesWritten": len(notes),
        "hitsFiltered": len(max_hits) - len(filtered),
        "hitsDroppedByLength": dropped_by_length,
        "hitsFoldedToLoopStart": folded_to_loop_start,
        "quantizeRatio": q,
        "velocityExponent": vel_exp,
        "patternBpm": round2(float(pattern_bpm)) if pattern_bpm is not None else None,
        "projectBpm": round2(float(live_bpm)) if live_bpm is not None else None,
        "tempoMismatch": tempo_mismatch,
        "mappingUsed": mapping_used,
        "mappingNotes": mapping_notes,
        "file": str(out_path),
        "bitwigUndo": "The insertion/replacement is undoable in Bitwig (Ctrl+Z or transport undo).",
    }
    if tempo_warning:
        out["tempoWarning"] = tempo_warning
    return out
