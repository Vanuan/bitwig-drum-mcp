"""Audio analysis: spectral profile, key/tempo, stems, transcription, comparisons."""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

from common import (
    WORK_DIR,
    clamp,
    ensure_dir,
    make_id,
    project_tempo,
    read_json,
    resolve_audio_path,
    round2,
    round4,
    short_hash,
    slice_audio,
    to_db,
    write_json,
)


def basic_info(path: Path) -> dict:
    import librosa
    import numpy as np
    import soundfile as sf

    with sf.SoundFile(path) as f:
        sr_file = f.samplerate
        channels = f.channels
        frames = f.frames
        subtype = f.subtype
        duration = frames / sr_file if sr_file else 0.0

    y, sr = librosa.load(str(path), sr=None, mono=True)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    rms = float(np.sqrt(np.mean(y * y))) if len(y) else 0.0
    return {
        "path": str(path),
        "fileSr": int(sr_file),
        "channels": int(channels),
        "subtype": subtype,
        "durationSec": round2(duration),
        "analysisSr": int(sr),
        "peakDb": round2(to_db(peak)),
        "rmsDb": round2(to_db(rms)),
    }


def spectral_profile(y, sr: int) -> dict:
    import librosa
    import numpy as np

    n_fft = 2048
    hop = 512
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    power = S**2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    mean_power = power.mean(axis=1)
    total = float(mean_power[(freqs >= 20) & (freqs <= min(16000, sr / 2))].sum()) + 1e-12

    bands = [
        ("sub", 20, 60),
        ("low", 60, 150),
        ("lowMid", 150, 400),
        ("mid", 400, 2000),
        ("high", 2000, 6000),
        ("air", 6000, 16000),
    ]
    band_fracs = {}
    band_rel_db = {}
    for name, lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        frac = float(mean_power[mask].sum() / total)
        band_fracs[name] = round4(frac)
        band_rel_db[name] = round2(10.0 * math.log10(max(frac, 1e-9)))

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=hop)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=hop, roll_percent=0.85)
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop)
    onsets = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, units="time", backtrack=False)
    dur = len(y) / sr if sr else 0.0

    return {
        "bandFractions": band_fracs,
        "bandDbRelative": band_rel_db,
        "centroidHz": round2(float(np.mean(centroid))),
        "rolloff85Hz": round2(float(np.mean(rolloff))),
        "flatness": round4(float(np.mean(flatness))),
        "zcr": round4(float(np.mean(zcr))),
        "onsetCount": int(len(onsets)),
        "onsetDensityPerSec": round2(len(onsets) / dur) if dur > 0 else 0.0,
    }


_KRUMHANSL_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KRUMHANSL_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
_NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def estimate_key(y, sr: int) -> dict:
    import librosa
    import numpy as np

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=2048)
    vec = chroma.mean(axis=1)
    if float(vec.sum()) <= 1e-9:
        return {"key": None, "confidence": 0.0}
    vec = vec / np.linalg.norm(vec)
    results = []
    for tonic in range(12):
        for mode, profile in (("major", _KRUMHANSL_MAJOR), ("minor", _KRUMHANSL_MINOR)):
            p = np.roll(np.array(profile, dtype=float), tonic)
            p = p / np.linalg.norm(p)
            score = float(np.dot(vec, p))
            results.append((score, tonic, mode))
    results.sort(reverse=True)
    best = results[0]
    second = results[1]
    confidence = clamp((best[0] - second[0]) * 4.0 + 0.5, 0.0, 1.0)
    return {
        "key": f"{_NOTE_NAMES[best[1]]} {best[2]}",
        "correlation": round4(best[0]),
        "confidence": round2(confidence),
        "runnerUp": f"{_NOTE_NAMES[second[1]]} {second[2]}",
    }


def estimate_tempo(y, sr: int) -> dict:
    import librosa
    import numpy as np

    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
    if float(np.max(oenv)) <= 1e-9:
        return {"bpm": 0.0, "method": "librosa.feature.tempo", "confidence": 0.0}
    tempo = librosa.feature.tempo(onset_envelope=oenv, sr=sr, hop_length=512)
    bpm = float(np.atleast_1d(tempo)[0])
    # A simple confidence proxy: how much autocorrelation peaks above neighbours.
    ac = librosa.autocorrelate(oenv, max_size=len(oenv))
    conf = 0.0
    if len(ac) > 10 and float(np.max(ac)) > 0:
        conf = clamp(float(np.max(ac[1:]) / ac[0]) if ac[0] else 0.0, 0.0, 1.0)
    return {"bpm": round2(bpm), "method": "librosa.feature.tempo", "confidence": round2(conf)}


def harmonic_percussive_profile(y, sr: int) -> dict:
    """Estimate whether audio is predominantly percussive or harmonic (first 60 s max)."""
    import librosa
    import numpy as np

    if len(y) == 0:
        return {
            "percussiveFraction": 0.0,
            "harmonicFraction": 0.0,
            "isPercussive": False,
            "method": "librosa.effects.hpss",
        }
    yy = y[: sr * 60] if len(y) > sr * 60 else y
    yh, yp = librosa.effects.hpss(yy)
    h = float(np.mean(yh * yh))
    p = float(np.mean(yp * yp))
    total = h + p + 1e-12
    pfrac = p / total
    return {
        "percussiveFraction": round4(pfrac),
        "harmonicFraction": round4(h / total),
        "isPercussive": bool(pfrac >= 0.65),
        "method": "librosa.effects.hpss (first 60 s max)",
    }


def guard_key(key: dict, texture: dict) -> dict:
    """Suppress a misleading key estimate on predominantly percussive audio."""
    if texture.get("isPercussive") and key.get("key"):
        return {
            "key": None,
            "confidence": 0.0,
            "isPercussive": True,
            "suppressed": True,
            "rawKey": key.get("key"),
            "rawConfidence": key.get("confidence"),
            "note": "Key suppressed: audio is predominantly percussive (harmonic/percussive analysis).",
        }
    out = dict(key)
    out["isPercussive"] = bool(texture.get("isPercussive", False))
    return out


def tempo_advisory(tempo: dict, texture: dict) -> dict:
    """Mark tempo estimates on predominantly harmonic material as advisory."""
    conf = float(tempo.get("confidence", 0.0) or 0.0)
    harmonic_only = (
        float(texture.get("harmonicFraction", 0.0) or 0.0) >= 0.75
        and float(texture.get("percussiveFraction", 1.0) or 0.0) <= 0.25
    )
    out = dict(tempo)
    out["confidence"] = round2(conf)
    out["advisory"] = bool(conf < 0.35 or harmonic_only)
    if out["advisory"]:
        out["note"] = (
            "Tempo is advisory: estimated from harmonic/onset envelope on material with "
            "little percussive content; prefer the live Bitwig project tempo for alignment."
        )
    return out


def _bpm_from_beats(beats) -> float:
    """Estimate tempo from beat timestamps without frame-quantization bias.

    beat_this emits beat times on a 20 ms frame grid, so the median single-beat
    gap snaps to the nearest frame (e.g. 72.0 BPM -> 0.84 s -> 71.43 BPM).
    Reconstruct nominal beat positions from the intervals (half-beat insertions
    count as half steps, skipped beats as multiple steps) and fit time against
    position with least squares so quantization noise cancels across the
    sequence.
    """
    import numpy as np

    b = np.asarray(beats, dtype=float)
    diffs = np.diff(b)
    valid = diffs > 0.05
    if not np.any(valid):
        return 120.0
    clean = np.concatenate(([b[0]], b[1:][valid]))
    diffs = np.diff(clean)
    if len(diffs) < 4:
        med = float(np.median(diffs))
        return 60.0 / med if med > 0 else 120.0
    med = float(np.median(diffs))
    # Express intervals as half-beat steps: normal = 2 units, inserted half-beat
    # = 1 unit, skipped beat = 4+ units.
    steps = np.maximum(1.0, np.round(2.0 * diffs / med))
    pos = np.concatenate(([0.0], np.cumsum(steps) * 0.5))
    period = float(np.polyfit(pos, clean, 1)[0])
    return 60.0 / period if period > 0 else 120.0


def track_beats(y, sr: int, audio_path: Path | None = None, prefer_beat_this: bool = True) -> dict:
    """Return beats/downbeats with beat_this (if possible) and librosa fallback."""
    import librosa
    import numpy as np

    beats = None
    downbeats = None
    method = "librosa"
    if prefer_beat_this and audio_path is not None:
        try:
            from beat_this.inference import File2Beats

            f2b = File2Beats(device="cpu", dbn=False)
            b, db = f2b(str(audio_path))
            beats = np.asarray(b, dtype=float)
            downbeats = np.asarray(db, dtype=float)
            method = "beat_this"
        except Exception:
            beats = None

    if beats is None or len(beats) < 2:
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=512, units="time")
        beats = np.asarray(beat_frames, dtype=float)
        if len(beats) == 0:
            bpm0 = float(np.atleast_1d(tempo)[0])
            dur = len(y) / sr
            beats = np.arange(0.0, dur, 60.0 / max(bpm0, 1.0))
        downbeats = np.array([], dtype=float)
        method = "librosa"

    bpm = _bpm_from_beats(beats)
    return {
        "method": method,
        "bpm": round(float(bpm), 1),
        "beats": [round4(x) for x in beats],
        "downbeats": [round4(x) for x in (downbeats if downbeats is not None else [])],
    }


def transcribe_audio(path: Path) -> dict:
    """Polyphonic transcription with Spotify Basic Pitch (ONNX backend)."""
    import numpy as np
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    cache_dir = ensure_dir(WORK_DIR / "midi")
    key = short_hash(path)
    midi_path = cache_dir / f"{key}.mid"
    events_path = cache_dir / f"{key}-events.json"
    summary_path = cache_dir / f"{key}-summary.json"
    if midi_path.is_file() and summary_path.is_file():
        cached = read_json(summary_path)
        cached["cached"] = True
        return cached

    _, midi_data, note_events = predict(
        audio_path=str(path),
        model_or_model_path=ICASSP_2022_MODEL_PATH,
    )
    midi_data.write(str(midi_path))

    events = []
    for ev in note_events:
        start, end, pitch, amp = ev[0], ev[1], ev[2], ev[3]
        events.append(
            {
                "startSec": round4(float(start)),
                "endSec": round4(float(end)),
                "pitch": int(pitch),
                "velocity": round4(float(amp)),
            }
        )
    write_json(events_path, events)

    pitches = [e["pitch"] for e in events]
    amps = [e["velocity"] for e in events]
    pcs = [int(p) % 12 for p in pitches]
    pc_hist = {}
    for pc in pcs:
        pc_hist[_NOTE_NAMES[pc]] = pc_hist.get(_NOTE_NAMES[pc], 0) + 1
    top_pcs = sorted(pc_hist.items(), key=lambda kv: -kv[1])[:6]
    summary = {
        "noteCount": len(events),
        "pitchRange": [int(min(pitches)), int(max(pitches))] if pitches else None,
        "topPitchClasses": [{"name": k, "count": v} for k, v in top_pcs],
        "meanVelocity": round4(float(np.mean(amps))) if amps else 0.0,
        "durationSec": round2(max((e["endSec"] for e in events), default=0.0)),
        "midiPath": str(midi_path),
        "eventsPath": str(events_path),
        "cached": False,
    }
    write_json(summary_path, summary)
    return summary


def separate_stems(
    path: Path,
    model: str = "htdemucs",
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> dict:
    """Separate into drums/bass/other/vocals with Demucs (CPU), optionally on a crop.
    Cached by (effective/sliced) file hash; cache pruned to the newest 10 runs."""
    import numpy as np
    import soundfile as sf

    effective_path, slice_start, slice_end = slice_audio(path, start_sec, end_sec)
    key = short_hash(effective_path)
    out_dir = ensure_dir(WORK_DIR / "stems" / key)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        cached = read_json(manifest_path)
        if all(Path(s["file"]).is_file() for s in cached.get("stems", {}).values()):
            cached["cached"] = True
            return cached

    from demucs.api import Separator

    sep = Separator(model=model, device="cpu", progress=False)
    origin, stems = sep.separate_audio_file(effective_path)
    origin_np = origin.detach().cpu().numpy()
    origin_rms = float(np.sqrt(np.mean(origin_np**2))) + 1e-12

    stem_info = {}
    energies = {}
    for name, tensor in stems.items():
        arr = tensor.detach().cpu().numpy()  # (channels, samples)
        stem_file = out_dir / f"{name}.wav"
        sf.write(str(stem_file), arr.T, sep.samplerate, subtype="FLOAT")
        rms = float(np.sqrt(np.mean(arr**2))) + 1e-12
        energies[name] = rms
        stem_info[name] = {
            "file": str(stem_file),
            "rmsDb": round2(to_db(rms)),
            "rmsRelativeToMixDb": round2(to_db(rms / origin_rms)),
        }

    total_energy = sum(v * v for v in energies.values()) + 1e-18
    for name, rms in energies.items():
        stem_info[name]["energyShare"] = round4((rms * rms) / total_energy)

    manifest = {
        "source": str(path),
        "analyzedAudio": str(effective_path),
        "slice": {
            "startSec": round4(slice_start),
            "endSec": round4(slice_end),
            "durationSec": round2(slice_end - slice_start),
            "cropped": effective_path != path,
        },
        "model": model,
        "sampleRate": int(sep.samplerate),
        "durationSec": round2(arr_shape_duration(origin_np, sep.samplerate)),
        "stems": stem_info,
        "cached": False,
    }
    write_json(manifest_path, manifest)
    _prune_stems_cache(keep_current=out_dir)
    return manifest


def _prune_stems_cache(keep_current: Path | None = None) -> None:
    """Keep only the most recent N stem runs under WORK_DIR/stems."""
    root = WORK_DIR / "stems"
    if not root.is_dir():
        return
    try:
        keep = max(1, int(os.environ.get("DRUMSMCP_STEM_CACHE_KEEP", "10")))
    except ValueError:
        keep = 10
    dirs = [d for d in root.iterdir() if d.is_dir()]
    dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    kept = dirs[:keep]
    if keep_current is not None and keep_current not in kept:
        kept = [keep_current] + kept[: keep - 1]
    kept_set = {d.resolve() for d in kept}
    for d in dirs:
        if d.resolve() not in kept_set:
            shutil.rmtree(d, ignore_errors=True)


def arr_shape_duration(arr, sr: int) -> float:
    try:
        return float(arr.shape[-1]) / sr
    except Exception:
        return 0.0


def instrument_hints(
    spectral: dict,
    stems: dict | None = None,
) -> dict:
    """Honest, lightweight heuristics; not a trained instrument classifier."""
    hints = []
    if stems:
        stems_info = stems.get("stems", {})
        for name, label in (
            ("vocals", "vocals/voice"),
            ("drums", "drums/percussion"),
            ("bass", "bass"),
            ("other", "harmonic/other instruments"),
        ):
            info = stems_info.get(name)
            if not info:
                continue
            share = info.get("energyShare", 0.0)
            if share >= 0.05:
                hints.append(
                    {
                        "label": label,
                        "confidence": round2(clamp(share * 2.0, 0.0, 0.99)),
                        "basis": f"stem energy share {share:.2f}",
                    }
                )
        base = "heuristic from Demucs stem energy shares; not a trained instrument tagger"
    else:
        bf = spectral.get("bandFractions", {})
        centroid = spectral.get("centroidHz", 0)
        density = spectral.get("onsetDensityPerSec", 0)
        if bf.get("sub", 0) + bf.get("low", 0) > 0.55:
            hints.append({"label": "bass-heavy / low-frequency content", "confidence": 0.6, "basis": "low band energy > 55%"})
        if density > 4 and (bf.get("high", 0) + bf.get("air", 0)) > 0.25:
            hints.append({"label": "percussive / transient-rich", "confidence": 0.6, "basis": "high onset density + HF energy"})
        if centroid < 1800 and density < 2.5:
            hints.append({"label": "sustained harmonic / pad / strings-like", "confidence": 0.45, "basis": "low centroid + sparse onsets"})
        if centroid > 3500 and density < 2.5:
            hints.append({"label": "bright sustained / cymbal or synth-like", "confidence": 0.4, "basis": "high centroid + sparse onsets"})
        if not hints:
            hints.append({"label": "mixed content", "confidence": 0.3, "basis": "no strong heuristic signal"})
        base = "coarse spectral heuristics only (run_stems=true for stem-based hints)"
    return {"method": base, "hints": hints}


def analyze_audio(
    wav_path: str | None = None,
    run_stems: bool = False,
    transcribe_midi: bool = True,
    precise_beats: bool = False,
    start_sec: float | None = None,
    end_sec: float | None = None,
    file_ref: str | None = None,
) -> dict:
    import librosa

    ref = file_ref or wav_path
    if not ref:
        raise ValueError("Provide wav_path or file_ref")
    path = resolve_audio_path(ref)
    effective_path, slice_start, slice_end = slice_audio(path, start_sec, end_sec)
    y, sr = librosa.load(str(effective_path), sr=22050, mono=True)
    info = basic_info(effective_path)
    spectral = spectral_profile(y, sr)
    texture = harmonic_percussive_profile(y, sr)
    key = guard_key(estimate_key(y, sr), texture)
    tempo = tempo_advisory(estimate_tempo(y, sr), texture)
    beats = (
        track_beats(y, sr, effective_path, prefer_beat_this=precise_beats)
        if precise_beats
        else None
    )

    stems = separate_stems(effective_path) if run_stems else None
    transcription = None
    transcribe_error = None
    if transcribe_midi:
        try:
            transcription = transcribe_audio(effective_path)
        except Exception as e:  # keep analysis useful even if basic-pitch fails
            transcribe_error = f"{type(e).__name__}: {e}"

    hints = instrument_hints(spectral, stems)
    slice_info = {
        "startSec": round4(slice_start),
        "endSec": round4(slice_end),
        "durationSec": round2(slice_end - slice_start),
        "cropped": effective_path != path,
    }
    analysis_id = make_id("an", effective_path)
    result = {
        "analysisId": analysis_id,
        "file": str(path),
        "analyzedFile": str(effective_path),
        "slice": slice_info,
        "basic": info,
        "spectral": spectral,
        "harmonicPercussive": texture,
        "key": key,
        "tempo": tempo,
        "beats": {
            "method": beats["method"],
            "bpm": beats["bpm"],
            "beatCount": len(beats["beats"]),
            "downbeatCount": len(beats["downbeats"]),
            "firstBeatsSec": beats["beats"][:8],
            "firstDownbeatsSec": beats["downbeats"][:8],
        }
        if beats
        else None,
        "stems": stems,
        "transcription": transcription,
        "transcriptionError": transcribe_error,
        "instrumentHints": hints,
    }
    out_path = ensure_dir(WORK_DIR / "analysis") / f"{analysis_id}.json"
    write_json(out_path, result)
    return {
        "analysisId": analysis_id,
        "file": str(path),
        "analyzedFile": str(effective_path),
        "slice": slice_info,
        "cachedArtifact": str(out_path),
        "basic": info,
        "harmonicPercussive": texture,
        "key": key,
        "tempo": tempo,
        "beats": result["beats"],
        "spectral": spectral,
        "stems": {
            "model": stems["model"],
            "sampleRate": stems["sampleRate"],
            "stems": {
                k: {
                    "file": v["file"],
                    "rmsDb": v["rmsDb"],
                    "energyShare": v["energyShare"],
                }
                for k, v in stems["stems"].items()
            },
        }
        if stems
        else None,
        "transcription": transcription,
        "transcriptionError": transcribe_error,
        "instrumentHints": hints,
        "summary": _analysis_sentence(info, key, tempo, spectral, hints),
    }


def _analysis_sentence(info, key, tempo, spectral, hints) -> str:
    parts = [
        f"{info['durationSec']}s, {info['channels']}ch @ {info['fileSr']}Hz, RMS {info['rmsDb']} dBFS",
        f"~{tempo['bpm']} BPM",
    ]
    if key.get("key"):
        parts.append(f"key {key['key']} (confidence {key['confidence']})")
    if hints.get("hints"):
        parts.append("likely " + ", ".join(h["label"] for h in hints["hints"][:3]))
    parts.append(f"centroid {spectral['centroidHz']} Hz")
    parts.append(f"onsets {spectral['onsetCount']}")
    return "; ".join(parts)


def _onset_env(path: Path, sr: int = 22050):
    import librosa

    y, _ = librosa.load(str(path), sr=sr, mono=True)
    hop = 512
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    return y, sr, env, hop


def _xcorr_offset_ms(env_a, env_b, hop: int, sr: int, max_lag_sec: float = 2.0) -> dict:
    """Offset of b relative to a: positive means b is late by that many ms."""
    import numpy as np
    from scipy.signal import correlate, correlation_lags

    a = env_a - float(np.mean(env_a))
    b = env_b - float(np.mean(env_b))
    if float(np.linalg.norm(a)) <= 1e-9 or float(np.linalg.norm(b)) <= 1e-9:
        return {"offsetMs": 0.0, "correlation": 0.0, "searchMs": max_lag_sec * 1000}
    corr = correlate(b, a, mode="full", method="fft")
    lags = correlation_lags(len(b), len(a), mode="full")
    max_lag = int(max_lag_sec * sr / hop)
    mask = np.abs(lags) <= max_lag
    corr_m = corr[mask]
    lags_m = lags[mask]
    idx = int(np.argmax(corr_m))
    lag_frames = int(lags_m[idx])
    norm = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return {
        "offsetMs": round2(lag_frames * hop * 1000.0 / sr),
        "correlation": round4(clamp(float(corr_m[idx]) / norm, -1.0, 1.0)),
        "searchMs": max_lag_sec * 1000,
    }


def compare_tracks(
    ref_wav: str | None = None,
    target_wav: str | None = None,
    ref_file_ref: str | None = None,
    target_file_ref: str | None = None,
) -> dict:
    import librosa
    import numpy as np

    ref = ref_file_ref or ref_wav
    target = target_file_ref or target_wav
    if not ref or not target:
        raise ValueError("Provide ref_wav/target_wav or ref_file_ref/target_file_ref")
    ref_path = resolve_audio_path(ref)
    target_path = resolve_audio_path(target)
    ry, sr = librosa.load(str(ref_path), sr=22050, mono=True)
    ty, _ = librosa.load(str(target_path), sr=sr, mono=True)

    ref_spec = spectral_profile(ry, sr)
    tgt_spec = spectral_profile(ty, sr)
    ref_tex = harmonic_percussive_profile(ry, sr)
    tgt_tex = harmonic_percussive_profile(ty, sr)
    ref_key = guard_key(estimate_key(ry, sr), ref_tex)
    tgt_key = guard_key(estimate_key(ty, sr), tgt_tex)
    ref_tempo = tempo_advisory(estimate_tempo(ry, sr), ref_tex)
    tgt_tempo = tempo_advisory(estimate_tempo(ty, sr), tgt_tex)
    try:
        live_bpm = project_tempo()
    except Exception:
        live_bpm = None

    _, _, ref_env, hop = _onset_env(ref_path, sr)
    _, _, tgt_env, _ = _onset_env(target_path, sr)
    offset = _xcorr_offset_ms(ref_env, tgt_env, hop, sr)

    band_diffs = {}
    masking = []
    for name in ref_spec["bandFractions"]:
        rel_ref = ref_spec["bandDbRelative"][name]
        rel_tgt = tgt_spec["bandDbRelative"][name]
        diff = round2(rel_tgt - rel_ref)
        band_diffs[name] = {
            "refRelDb": rel_ref,
            "targetRelDb": rel_tgt,
            "targetMinusRefDb": diff,
        }
        if rel_ref > -14 and rel_tgt > -14 and abs(diff) <= 6:
            masking.append(name)

    bpm_ref = ref_tempo["bpm"]
    bpm_tgt = tgt_tempo["bpm"]
    tempo_diff = round2(bpm_tgt - bpm_ref)
    tempo_ratio = round4(bpm_tgt / bpm_ref) if bpm_ref else None

    same_key = bool(
        ref_key.get("key")
        and tgt_key.get("key")
        and ref_key.get("key") == tgt_key.get("key")
    )
    if ref_key.get("suppressed") or tgt_key.get("suppressed"):
        key_note = "Key comparison skipped: at least one source is predominantly percussive."
    elif not same_key:
        key_note = "Keys differ; check transposition or arrangement clash."
    else:
        key_note = "Same estimated key."
    low_tempo_confidence = bool(
        ref_tempo.get("advisory") or tgt_tempo.get("advisory")
    )
    tempo_note = (
        "Tempo estimates are advisory for harmonic/no-percussion material; prefer live project BPM for alignment."
        if low_tempo_confidence
        else None
    )
    report = {
        "ref": {
            "file": str(ref_path),
            "durationSec": round2(len(ry) / sr),
            "harmonicPercussive": ref_tex,
            "key": ref_key,
            "tempo": ref_tempo,
        },
        "target": {
            "file": str(target_path),
            "durationSec": round2(len(ty) / sr),
            "harmonicPercussive": tgt_tex,
            "key": tgt_key,
            "tempo": tgt_tempo,
        },
        "tempo": {
            "refBpm": bpm_ref,
            "targetBpm": bpm_tgt,
            "differenceBpm": tempo_diff,
            "ratio": tempo_ratio,
            "matched": bool(tempo_ratio and 0.98 <= tempo_ratio <= 1.02),
            "refConfidence": ref_tempo.get("confidence"),
            "targetConfidence": tgt_tempo.get("confidence"),
            "lowConfidence": low_tempo_confidence,
            "projectBpm": live_bpm,
            "note": tempo_note,
        },
        "key": {
            "ref": ref_key.get("key"),
            "target": tgt_key.get("key"),
            "same": same_key,
            "notes": key_note,
        },
        "grooveOffset": {
            "targetRelativeToRefMs": offset["offsetMs"],
            "correlation": offset["correlation"],
            "note": "Positive means target onsets arrive later than ref.",
        },
        "spectral": {
            "bandsDbTargetMinusRef": band_diffs,
            "refCentroidHz": ref_spec["centroidHz"],
            "targetCentroidHz": tgt_spec["centroidHz"],
            "maskingHotspots": masking,
            "note": "Masking hotspots are bands where both tracks have substantial energy and are within 6 dB of each other.",
        },
    }
    return report
