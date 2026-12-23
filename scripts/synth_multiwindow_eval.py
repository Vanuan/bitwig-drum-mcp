#!/usr/bin/env python3
"""Multi-window render→match evaluation for the synth-drum kit.

Renders several representative Arrangement windows (sparse verse, dense
section, fill, outro) from track 0, aligns each against the matching source
slice, and reports both the standard `match_audio` loss and an "active-frame"
log-mel error. The active-frame mel only scores frames within 30 dB of the
reference's loudest frame, so quiet stem-separation bleed / reverb tail in the
reference can't reward washing out the dry synth kit.

Usage (from drum-mcp):
  .venv/bin/python scripts/synth_multiwindow_eval.py \
      --source "/home/john/Downloads/2 Drums.mp3" \
      --track-index 0 --latency-comp-ms 139

Add `--keep-renders` to leave the rendered WAVs under samples/drumsmcp/mw-*.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import analysis  # noqa: E402
import common  # noqa: E402
from bitwig_core_mcp import render_audio_to_wav  # noqa: E402

# 4-bar windows chosen for clean start boundaries (preceded by a gap in the hit
# pattern) and distinct musical content. Beats are project beats at 72 BPM;
# source second = beat * 60 / bpm (the reference stems are aligned at 72 BPM).
WINDOWS = [
    ("verse_9-12", 36.0, 52.0),    # sparse verse, includes bar 12 break (~0.43 s clean start)
    ("dense_22-25", 88.0, 104.0),  # dense 15-16 hit/bar bars + kick-only breakdown bar 25
    ("fill_36-39", 144.0, 160.0),  # groove into the 9-kick/3-snare fill at bar 39
    ("outro_48-51", 192.0, 208.0), # final outro groove
]

SR = 22050
MEL_KW = dict(
    sr=SR,
    n_fft=2048,
    hop_length=512,
    n_mels=64,
    fmin=30.0,
    fmax=min(11000.0, SR / 2.0),
    power=2.0,
)
ACTIVE_WINDOW_DB = 30.0


def _active_mel_error(ref_al: np.ndarray, tgt_al: np.ndarray) -> dict:
    import librosa

    n = min(len(ref_al), len(tgt_al))
    ref_al = ref_al[:n].astype(np.float64)
    tgt_al = tgt_al[:n].astype(np.float64)
    # Scale target RMS to reference RMS (same as match_audio's level match).
    rr = float(np.sqrt(np.mean(ref_al**2))) + 1e-12
    rt = float(np.sqrt(np.mean(tgt_al**2))) + 1e-12
    tgt_s = tgt_al * (rr / rt)
    mel_r = librosa.feature.melspectrogram(y=ref_al, **MEL_KW)
    mel_t = librosa.feature.melspectrogram(y=tgt_s, **MEL_KW)
    db_r = librosa.power_to_db(mel_r, ref=np.max, amin=1e-10, top_db=80.0)
    db_t = librosa.power_to_db(mel_t, ref=np.max, amin=1e-10, top_db=80.0)
    frame_p = mel_r.sum(axis=0)
    frame_db = 10.0 * np.log10(frame_p + 1e-12)
    diff = np.abs(db_r - db_t)

    def mask_err(mask: np.ndarray) -> float:
        return round(float(diff[:, mask].mean()), 2) if np.any(mask) else float("nan")

    active30 = frame_db >= (frame_db.max() - 30.0)
    active12 = frame_db >= (frame_db.max() - 12.0)
    # Hit-transient mask: frames in the first 80 ms after each detected
    # reference onset. This focuses on the actual hits rather than bleed/tails.
    onsets = librosa.onset.onset_detect(
        y=ref_al.astype(np.float32), sr=SR, hop_length=MEL_KW["hop_length"],
        units="time", backtrack=False,
    )
    hop_sec = MEL_KW["hop_length"] / SR
    hit_mask = np.zeros_like(frame_db, dtype=bool)
    for t0 in onsets:
        i0 = int(round(t0 / hop_sec))
        i1 = int(round((t0 + 0.08) / hop_sec))
        hit_mask[max(0, i0): min(len(frame_db), i1)] = True
    return {
        "activeMelMeanAbsDb": mask_err(active30),
        "active10DbMelMeanAbsDb": mask_err(frame_db >= (frame_db.max() - 10.0)),
        "active12DbMelMeanAbsDb": mask_err(active12),
        "hitMelMeanAbsDb": mask_err(hit_mask),
        "hitFrameFraction": round(float(hit_mask.mean()), 3),
        "activeFrameFraction": round(float(active30.mean()), 3),
        "onsetCount": int(len(onsets)),
        "activeBandsMinHz": 30.0,
        "activeWindowDb": ACTIVE_WINDOW_DB,
    }


def _align(ref_path: Path, tgt_path: Path, offset_ms: float):
    import librosa

    sr = 22050
    ry, _ = librosa.load(str(ref_path), sr=sr, mono=True)
    ty, _ = librosa.load(str(tgt_path), sr=sr, mono=True)
    off = int(round(offset_ms / 1000.0 * sr))
    if off > 0:
        ty = ty[off:]
    elif off < 0:
        ty = np.concatenate([np.zeros(-off), ty])
    n = min(len(ry), len(ty))
    return ry[:n], ty[:n]


def _ref_slice(source: str, start_beat: float, bpm: float, dur_beat: float, dest: Path) -> Path:
    if dest.exists():
        return dest
    start_sec = start_beat * 60.0 / bpm
    dur_sec = dur_beat * 60.0 / bpm
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start_sec:.6f}", "-t", f"{dur_sec:.6f}",
            "-i", source, str(dest),
        ],
        check=True,
    )
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-window synth drum match evaluation")
    ap.add_argument("--source", default="/home/john/Downloads/2 Drums.mp3")
    ap.add_argument("--track-index", type=int, default=0)
    ap.add_argument("--latency-comp-ms", type=float, default=139.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--keep-renders", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    session = common.bridge_request("GET", "/v1/session", timeout=10)
    bpm = float((session.get("transport") or {}).get("tempo") or 72.0)
    project_root = common.project_root()
    if project_root is None:
        raise SystemExit("Could not resolve the open project root")
    samples_dir = project_root / "samples" / "drumsmcp"
    samples_dir.mkdir(parents=True, exist_ok=True)
    work = common.WORK_DIR / "analysis"
    work.mkdir(parents=True, exist_ok=True)

    results = []
    print(f"Multi-window eval (label={args.label or '-'}) bpm={bpm:g} track={args.track_index} source={args.source}")
    header = (
        f"{'window':14s} {'loss':>6s} {'band':>5s} {'logMel':>6s} {'actMel':>6s} {'hitMel':>6s} "
        f"{'onsets':>6s} {'env':>5s} {'level':>5s} {'crestΔ':>6s} {'F1':>5s} {'envC':>5s} {'rmsΔ':>5s}"
    )
    print(header)
    for name, start, end in WINDOWS:
        dur_beat = end - start
        ref_path = _ref_slice(args.source, start, bpm, dur_beat, work / f"mw-ref-{name}.wav")
        out_path = samples_dir / f"mw-{name}-render.wav"
        r = None
        data = None
        for attempt in range(5):
            r = render_audio_to_wav(
                track_index=args.track_index,
                start_beats=start,
                end_beats=end,
                output_path=str(out_path),
                overwrite=True,
                timeout_sec=max(30.0, dur_beat * 60.0 / bpm * 1.5 + 15.0),
                latency_comp_ms=args.latency_comp_ms,
            )
            data = r.get("data", r)
            pk = float(data.get("peak") or 0.0)
            rm = float(data.get("rms") or 0.0)
            warns = data.get("warnings") or []
            # Clean renders of this kit peak around 0.10-0.19 and rms 0.02-0.026.
            # Other apps playing to the same monitor sink inflate these sharply.
            contaminated = pk > 0.30 or rm > 0.035 or "captured_silence" in warns
            if not contaminated:
                break
            print(f"  [{name}] capture looked contaminated (peak={pk:.3f} rms={rm:.4f}); retrying {attempt + 1}/5")
            import time
            time.sleep(1.5)
        if data is None:
            raise RuntimeError(f"render failed for {name}")
        m = analysis.match_audio(ref_wav=str(ref_path), target_wav=str(out_path))
        ry, ty = _align(ref_path, out_path, float(m["alignment"]["offsetMs"]))
        act = _active_mel_error(ry, ty)
        comp = m["lossComponents"]
        lvl = m["level"]
        rms_diff = float(lvl.get("targetMinusRefRmsDb") or 0.0)
        crest_delta = float(lvl.get("crestTargetDb") or 0.0) - float(lvl.get("crestRefDb") or 0.0)
        row = {
            "window": name,
            "startBeat": start,
            "endBeat": end,
            "loss": round(float(m["loss"]), 4),
            "components": {k: round(float(v), 4) for k, v in comp.items()},
            "activeMel": act,
            "onsetF1": round(float(m["onsets"]["f1"]), 3),
            "onsetPrecision": round(float(m["onsets"]["precision"]), 3),
            "onsetRecall": round(float(m["onsets"]["recall"]), 3),
            "envelopeCorr": round(float(m["envelope"]["rmsEnvelopeCorrelation"]), 3),
            "rmsDbDiff": round(rms_diff, 2),
            "peakDbDiff": round(float(lvl.get("targetMinusRefPeakDb") or 0.0), 2),
            "crestDeltaDb": round(crest_delta, 2),
            "offsetMs": round(float(m["alignment"]["offsetMs"]), 2),
            "bandDiffs": {
                k: v["targetMinusRefDb"] for k, v in m["spectral"]["bandsDbTargetMinusRef"].items()
            },
            "peak": data.get("peak"),
            "rms": data.get("rms"),
            "warnings": data.get("warnings", []),
        }
        results.append(row)
        print(
            f"{name:14s} {row['loss']:6.4f} {comp['band']:5.3f} {comp['logMel']:6.3f} "
            f"{act['activeMelMeanAbsDb']:6.2f} {act['hitMelMeanAbsDb']:6.2f} {comp['onsets']:6.3f} "
            f"{comp['envelope']:5.3f} {comp['level']:5.3f} {crest_delta:+6.2f} {row['onsetF1']:5.3f} "
            f"{row['envelopeCorr']:5.3f} {rms_diff:+5.2f}"
        )
        if not args.keep_renders:
            try:
                out_path.unlink()
            except OSError:
                pass

    agg = {
        "label": args.label,
        "windows": len(results),
        "meanLoss": round(float(np.mean([r["loss"] for r in results])), 4),
        "meanBand": round(float(np.mean([r["components"]["band"] for r in results])), 4),
        "meanLogMel": round(float(np.mean([r["components"]["logMel"] for r in results])), 4),
        "meanActiveMelDb": round(float(np.mean([r["activeMel"]["activeMelMeanAbsDb"] for r in results])), 2),
        "meanHitMelDb": round(float(np.mean([r["activeMel"]["hitMelMeanAbsDb"] for r in results])), 2),
        "meanActive12MelDb": round(float(np.mean([r["activeMel"]["active12DbMelMeanAbsDb"] for r in results])), 2),
        "meanOnsetF1": round(float(np.mean([r["onsetF1"] for r in results])), 3),
        "meanEnvelopeCorr": round(float(np.mean([r["envelopeCorr"] for r in results])), 3),
        "meanAbsRmsDbDiff": round(float(np.mean([abs(r["rmsDbDiff"]) for r in results])), 2),
        "meanCrestDeltaDb": round(float(np.mean([r["crestDeltaDb"] for r in results])), 2),
        "lossStd": round(float(np.std([r["loss"] for r in results])), 4),
    }
    print("\nAGGREGATE:", json.dumps(agg))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"aggregate": agg, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
