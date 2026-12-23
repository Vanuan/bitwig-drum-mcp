"""Fingerprint-based sample search over Bitwig/project audio libraries.

Fingerprints combine a log-mel spectral shape, MFCC timbre, a fixed-horizon
amplitude envelope, and duration/decay statistics. They are cached on disk
keyed by path + mtime + size so repeated searches are fast.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import dct

from bitwig_core_mcp.paths import (
    asset_roots,
    atomic_write_json,
    cache_dir,
    installed_package_roots,
)
from common import (
    BridgeError,
    ensure_dir,
    managed_samples_dir,
    project_root,
    project_samples_dir,
    resolve_audio_path,
    round2,
    round4,
    slice_audio,
)

FINGERPRINT_VERSION = 2
ENV_HORIZON_SEC = 0.5
ENV_POINTS = 32
N_MELS = 32
N_MFCC = 13
MAX_ANALYZE_SEC = 2.0
MAX_QUERY_SEC = 12.0
DEFAULT_MAX_DURATION_SEC = 4.0
AUDIO_EXTENSIONS = (".wav", ".flac", ".aiff", ".aif", ".ogg", ".mp3", ".m4a")

_INDEX_PATH = cache_dir() / f"sample_index_v{FINGERPRINT_VERSION}.json"
_LOCK = threading.Lock()
_INDEX: dict | None = None
_MEL_CACHE: dict[tuple, np.ndarray] = {}


def _mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int = N_MELS,
    fmin: float = 30.0,
    fmax: float = 16000.0,
) -> np.ndarray:
    key = (int(sr), int(n_fft), int(n_mels), round(float(fmin)), round(float(fmax)))
    cached = _MEL_CACHE.get(key)
    if cached is not None:
        return cached
    fmax = min(float(fmax), float(sr) / 2.0)

    def hz2mel(f: float) -> float:
        return 2595.0 * math.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = float(hz[i]), float(hz[i + 1]), float(hz[i + 2])
        if center <= left or right <= center:
            continue
        up = (freqs - left) / (center - left)
        down = (right - freqs) / (right - center)
        fb[i] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    _MEL_CACHE[key] = fb
    return fb


def _read_mono(path: Path, max_sec: float | None = None) -> tuple[np.ndarray, int, float]:
    with sf.SoundFile(str(path)) as f:
        sr = int(f.samplerate)
        total = int(f.frames)
        duration = float(total) / sr if sr > 0 else 0.0
        n = total
        if max_sec is not None and sr > 0:
            n = min(total, max(1, int(sr * float(max_sec))))
        data = f.read(n, dtype="float32", always_2d=True)
    if data.size == 0:
        return np.zeros(0, dtype=np.float32), sr, duration
    y = data.mean(axis=1).astype(np.float32)
    return y, sr, duration


def _trim_silence(y: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    if len(y) == 0:
        return y, 0.0
    peak = float(np.max(np.abs(y)))
    if peak < 1e-7:
        return y, 0.0
    hop = max(1, int(sr * 0.002))
    if len(y) <= hop:
        return y, 0.0
    cs = np.concatenate(([0.0], np.cumsum(y.astype(np.float64) ** 2)))
    starts = np.arange(0, len(y) - hop + 1, hop)
    rms = np.sqrt(np.maximum(0.0, (cs[starts + hop] - cs[starts]) / hop))
    mx = float(rms.max()) if rms.size else 0.0
    if mx <= 1e-9:
        return y, 0.0
    threshold = mx * (10.0 ** (-50.0 / 20.0))
    idx = np.where(rms > threshold)[0]
    if idx.size == 0:
        return y, 0.0
    start = max(0, int(starts[idx[0]] - hop))
    end = min(len(y), int(starts[idx[-1]] + 2 * hop))
    if end - start < hop:
        end = min(len(y), start + hop)
    return y[start:end], start / float(sr)


def _extract_features(y: np.ndarray, sr: int) -> dict | None:
    if sr <= 0 or len(y) < 16:
        return None
    y_trim, trim_start = _trim_silence(y, sr)
    n = len(y_trim)
    if n < 16:
        return None
    dur = float(n) / float(sr)

    hop = max(1, int(sr * 0.005))
    cs = np.concatenate(([0.0], np.cumsum(y_trim.astype(np.float64) ** 2)))
    starts = np.arange(0, max(1, n - hop + 1), hop)
    ends = np.minimum(starts + hop, n)
    rms = np.sqrt(
        np.maximum(0.0, (cs[ends] - cs[starts]) / np.maximum(1, ends - starts))
    ) + 1e-12
    peak_i = int(np.argmax(rms))
    max_rms = float(rms[peak_i]) + 1e-12
    env_db = np.maximum(20.0 * np.log10(rms / max_rms + 1e-12), -60.0)
    attack = float(peak_i * hop) / float(sr)

    def decay(db: float) -> float:
        below = np.where(env_db[peak_i:] <= -db)[0]
        if below.size:
            return float(below[0] * hop) / float(sr)
        return float((len(env_db) - peak_i) * hop) / float(sr)

    decay20 = decay(20.0)
    decay40 = decay(40.0)

    env_shape = []
    for t in np.linspace(0.0, ENV_HORIZON_SEC, ENV_POINTS):
        pos = float(t) * sr
        if pos >= n:
            env_shape.append(0.0)
        else:
            j = int(round(pos / hop))
            j = max(0, min(j, len(env_db) - 1))
            env_shape.append(float((env_db[j] + 60.0) / 60.0))

    a = y_trim[: max(1, int(sr * min(MAX_ANALYZE_SEC, dur)))]
    n_fft = 1024 if sr <= 24000 else 2048
    if len(a) < n_fft:
        a = np.pad(a, (0, n_fft - len(a)))
    win = np.hanning(n_fft).astype(np.float32)
    hop_fft = max(1, n_fft // 4)
    nframes = 1 + (len(a) - n_fft) // hop_fft
    maxframes = max(1, min(nframes, int(1.0 * sr / hop_fft) + 1))
    frame_starts = np.arange(maxframes) * hop_fft
    frames = np.stack([a[s : s + n_fft] * win for s in frame_starts])
    spec = np.mean(np.abs(np.fft.rfft(frames, axis=1)) ** 2, axis=0) + 1e-12
    fb = _mel_filterbank(sr, n_fft)
    mel = fb @ spec
    mel_db = 10.0 * np.log10(mel + 1e-12)
    mel_centered = mel_db - float(mel_db.mean())
    mfcc = dct(mel_db, type=2, norm="ortho")[:N_MFCC]
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    centroid = float((freqs * spec).sum() / (spec.sum() + 1e-12))
    cum = np.cumsum(spec)
    roll_idx = int(np.searchsorted(cum, 0.85 * cum[-1]))
    rolloff = float(freqs[min(len(freqs) - 1, roll_idx)])
    flatness = float(
        np.exp(np.mean(np.log(spec + 1e-12))) / (float(np.mean(spec)) + 1e-12)
    )
    zseg = y_trim[: min(n, int(sr * 0.25))]
    if len(zseg) > 1:
        signs = np.signbit(zseg).astype(np.int8)
        zcr = float(np.mean(np.abs(np.diff(signs)) > 0))
    else:
        zcr = 0.0

    return {
        "trimStartSec": round4(trim_start),
        "trimmedDurationSec": round4(dur),
        "attackSec": round4(attack),
        "decay20Sec": round4(decay20),
        "decay40Sec": round4(decay40),
        "centroidHz": round2(centroid),
        "rolloff85Hz": round2(rolloff),
        "flatness": round4(flatness),
        "zcr": round4(zcr),
        "peak": round4(float(np.max(np.abs(y_trim)))),
        "envelope": [round(float(x), 4) for x in env_shape],
        "melDb": [round(float(x), 3) for x in mel_centered],
        "mfcc": [round(float(x), 3) for x in mfcc],
    }


def _cosine(a, b) -> float:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(aa))
    nb = float(np.linalg.norm(bb))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(aa, bb) / (na * nb))


def _similarity(q: dict, c: dict) -> tuple[float, dict]:
    mel = max(0.0, _cosine(q["melDb"], c["melDb"]))
    mfcc = max(0.0, _cosine(q["mfcc"], c["mfcc"]))
    env = max(0.0, _cosine(q["envelope"], c["envelope"]))
    dur = math.exp(
        -abs(
            math.log(
                max(float(q["trimmedDurationSec"]), 0.004)
                / max(float(c["trimmedDurationSec"]), 0.004)
            )
        )
    )
    dec = math.exp(
        -abs(
            math.log(
                (float(q["decay20Sec"]) + 0.004)
                / (float(c["decay20Sec"]) + 0.004)
            )
        )
    )
    score = 0.30 * mel + 0.20 * mfcc + 0.30 * env + 0.10 * dur + 0.10 * dec
    return score, {
        "mel": round4(mel),
        "mfcc": round4(mfcc),
        "envelope": round4(env),
        "duration": round4(dur),
        "decay": round4(dec),
    }


def _load_index() -> dict:
    global _INDEX
    if _INDEX is not None:
        return _INDEX
    data = None
    if _INDEX_PATH.is_file():
        try:
            data = json.loads(_INDEX_PATH.read_text(encoding="utf-8"))
        except Exception:
            data = None
    if (
        not isinstance(data, dict)
        or data.get("version") != FINGERPRINT_VERSION
        or not isinstance(data.get("entries"), dict)
    ):
        data = {"version": FINGERPRINT_VERSION, "entries": {}}
    _INDEX = data
    return _INDEX


def _save_index(index: dict) -> None:
    try:
        ensure_dir(_INDEX_PATH.parent)
        atomic_write_json(_INDEX_PATH, index, overwrite=True, indent=None)
    except Exception:
        pass


def _scope_roots(scopes: list[str]) -> list[Path]:
    roots: list[Path] = []

    def add(p: Path | None) -> None:
        if p is None:
            return
        try:
            r = p.expanduser().resolve()
        except OSError:
            r = p.expanduser()
        if r.is_dir():
            roots.append(r)

    for scope in scopes:
        if scope == "installed":
            for p in installed_package_roots():
                add(p)
        elif scope == "assets":
            for p in asset_roots():
                add(p)
        elif scope == "project":
            add(project_root())
        elif scope == "samples":
            add(project_samples_dir())
            add(managed_samples_dir())
        elif scope == "all":
            for p in installed_package_roots():
                add(p)
            for p in asset_roots():
                add(p)
            add(project_root())
            add(project_samples_dir())
            add(managed_samples_dir())
    seen: set[str] = set()
    deduped: list[Path] = []
    for r in roots:
        key = str(r)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    return deduped


def _iter_audio_files(roots: list[Path], extensions: tuple[str, ...]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        try:
            iterator = root.rglob("*")
            for cand in iterator:
                try:
                    if not cand.is_file():
                        continue
                    if cand.suffix.lower() not in extensions:
                        continue
                    target = cand.resolve()
                except OSError:
                    continue
                key = str(target)
                if key in seen:
                    continue
                seen.add(key)
                out.append(target)
        except OSError:
            continue
    out.sort(key=lambda p: str(p))
    return out


def _get_entry(
    path: Path,
    index: dict,
    *,
    rebuild: bool,
    max_sec: float,
) -> tuple[dict | None, bool]:
    st = path.stat()
    key = str(path)
    if not rebuild:
        cached = index["entries"].get(key)
        if (
            isinstance(cached, dict)
            and cached.get("mtimeNs") == st.st_mtime_ns
            and cached.get("size") == st.st_size
        ):
            return cached, False
    try:
        y, sr, file_dur = _read_mono(path, max_sec)
    except Exception:
        return None, False
    feats = _extract_features(y, sr)
    if feats is None:
        return None, False
    entry = {
        "mtimeNs": st.st_mtime_ns,
        "size": st.st_size,
        "fileDurationSec": round4(file_dur),
        **feats,
    }
    index["entries"][key] = entry
    return entry, True


def search_samples(
    wav_path: str | None = None,
    file_ref: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    scopes: list[str] | None = None,
    name_contains: str | None = None,
    path_contains: str | None = None,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    min_duration_sec: float = 0.02,
    limit: int = 10,
    min_score: float = 0.0,
    rebuild: bool = False,
    max_files: int | None = None,
) -> dict:
    ref = file_ref or wav_path
    if not ref:
        raise BridgeError("Provide wav_path or file_ref.", 400, "bad_request")
    if not isinstance(limit, int) or not (1 <= limit <= 50):
        raise BridgeError("limit must be an integer between 1 and 50.", 400, "bad_request")
    if (
        not isinstance(max_duration_sec, (int, float))
        or not math.isfinite(float(max_duration_sec))
        or float(max_duration_sec) <= 0
    ):
        raise BridgeError("max_duration_sec must be a positive number.", 400, "bad_request")
    if (
        not isinstance(min_duration_sec, (int, float))
        or not math.isfinite(float(min_duration_sec))
        or float(min_duration_sec) < 0
    ):
        raise BridgeError("min_duration_sec must be a non-negative number.", 400, "bad_request")
    if max_duration_sec < min_duration_sec:
        raise BridgeError(
            "max_duration_sec must be >= min_duration_sec", 400, "bad_request"
        )

    valid_scopes = {"installed", "assets", "project", "samples", "all"}
    if scopes is None:
        scopes = ["installed", "project"]
    if not isinstance(scopes, list) or not scopes:
        raise BridgeError(
            "scopes must be a non-empty list of installed/assets/project/samples/all",
            400,
            "bad_request",
        )
    normalized_scopes: list[str] = []
    for scope in scopes:
        s = str(scope).strip().lower()
        if s not in valid_scopes:
            raise BridgeError(
                f"Unknown scope '{scope}'. Use installed, assets, project, samples, or all.",
                400,
                "bad_request",
            )
        if s not in normalized_scopes:
            normalized_scopes.append(s)

    query_source = resolve_audio_path(ref)
    effective, slice_start, slice_end = slice_audio(query_source, start_sec, end_sec)
    qy, qsr, q_file_duration = _read_mono(effective, MAX_QUERY_SEC)
    q_features = _extract_features(qy, qsr)
    if q_features is None:
        raise BridgeError(
            f"Could not fingerprint query audio: {effective}",
            400,
            "bad_request",
        )
    query_truncated = float(len(qy)) / float(qsr) < (slice_end - slice_start) - 1e-6 if qsr else False

    roots = _scope_roots(normalized_scopes)
    if not roots:
        raise BridgeError(
            "No sample roots found for the requested scopes.",
            409,
            "precondition_failed",
        )
    extensions = AUDIO_EXTENSIONS
    name_needle = name_contains.lower() if name_contains else None
    path_needle = path_contains.lower() if path_contains else None

    t0 = time.monotonic()
    index = _load_index()
    candidates = _iter_audio_files(roots, extensions)
    if max_files is not None:
        if not isinstance(max_files, int) or max_files <= 0:
            raise BridgeError("max_files must be a positive integer.", 400, "bad_request")
        candidates = candidates[:max_files]

    scored: list[tuple[float, Path, dict, dict]] = []
    scanned = 0
    skipped_duration = 0
    skipped_errors = 0
    new_entries = 0
    for path in candidates:
        pstr = str(path).lower()
        if name_needle and name_needle not in path.name.lower():
            continue
        if path_needle and path_needle not in pstr:
            continue
        scanned += 1
        try:
            cached = index["entries"].get(str(path))
            st = path.stat()
            valid_cache = (
                not rebuild
                and isinstance(cached, dict)
                and cached.get("mtimeNs") == st.st_mtime_ns
                and cached.get("size") == st.st_size
                and "fileDurationSec" in cached
            )
            if valid_cache:
                dur = float(cached.get("fileDurationSec") or 0.0)
            else:
                try:
                    info = sf.info(str(path))
                    dur = float(info.duration)
                except Exception:
                    skipped_errors += 1
                    continue
            if dur > float(max_duration_sec) or dur < float(min_duration_sec):
                skipped_duration += 1
                continue
            entry, is_new = _get_entry(
                path, index, rebuild=rebuild, max_sec=float(max_duration_sec)
            )
            if entry is None:
                skipped_errors += 1
                continue
            if is_new:
                new_entries += 1
                if new_entries % 500 == 0:
                    _save_index(index)
            score, breakdown = _similarity(q_features, entry)
            if score >= float(min_score):
                scored.append((score, path, entry, breakdown))
        except Exception:
            skipped_errors += 1
            continue

    if new_entries:
        _save_index(index)
    scored.sort(key=lambda item: (-item[0], str(item[1])))
    matches = []
    seen_keys: set[tuple] = set()
    for score, path, entry, breakdown in scored:
        key = (path.name.lower(), entry.get("size"), entry.get("trimmedDurationSec"))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        matches.append(
            {
                "score": round4(score),
                "scores": breakdown,
                "path": str(path),
                "name": path.name,
                "folder": str(path.parent),
                "durationSec": entry.get("fileDurationSec"),
                "trimmedDurationSec": entry.get("trimmedDurationSec"),
                "attackSec": entry.get("attackSec"),
                "decay20Sec": entry.get("decay20Sec"),
                "centroidHz": entry.get("centroidHz"),
            }
        )
        if len(matches) >= limit:
            break

    return {
        "query": {
            "source": str(query_source),
            "analyzedFile": str(effective),
            "slice": {
                "startSec": round4(slice_start),
                "endSec": round4(slice_end),
                "durationSec": round2(slice_end - slice_start),
                "truncated": bool(query_truncated),
            },
            "fileDurationSec": round4(q_file_duration),
            "trimmedDurationSec": q_features["trimmedDurationSec"],
            "trimStartSec": q_features["trimStartSec"],
            "attackSec": q_features["attackSec"],
            "decay20Sec": q_features["decay20Sec"],
            "centroidHz": q_features["centroidHz"],
        },
        "scopes": normalized_scopes,
        "roots": [str(r) for r in roots],
        "candidates": {
            "scanned": scanned,
            "skippedDuration": skipped_duration,
            "skippedErrors": skipped_errors,
            "indexed": len(index["entries"]),
            "newlyIndexed": new_entries,
        },
        "maxDurationSec": float(max_duration_sec),
        "minDurationSec": float(min_duration_sec),
        "cachePath": str(_INDEX_PATH),
        "elapsedSec": round2(time.monotonic() - t0),
        "matches": matches,
    }
