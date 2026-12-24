#!/usr/bin/env python3
"""Command-line front end for beat_wave.py (universal drum-sound analysis/synthesis).

Examples
--------
Analyze an audio one-shot:
  .venv/bin/python scripts/beat_wave_cli.py analyze --wav kick.wav --out kick.json

Analyze a slice of a mix (start/duration in seconds):
  .venv/bin/python scripts/beat_wave_cli.py analyze --wav "2 Drums.mp3" \
      --start-sec 16.86 --duration-sec 0.4 --out src-kick.json

Analyze a Bitwig waveform screenshot (grid visible; 1/64 beat grid @72 BPM):
  .venv/bin/python scripts/beat_wave_cli.py analyze --image shot.png \
      --bpm 72 --grid-beats 0.0625 --out shot.json

Rebuild a pitch-swept sound from a saved analysis recipe (all params tweakable):
  .venv/bin/python scripts/beat_wave_cli.py synth --recipe shot.json \
      --out rebuilt.wav

Synthesize directly with explicit parameters (no recipe):
  .venv/bin/python scripts/beat_wave_cli.py synth \
      --f-start-hz 220 --f-end-hz 44 --pitch-tau-ms 25 \
      --envelope-bins 0.73,0.86,1.0,0.92,0.88,0.80,0.83,0.78,0.81,0.70,0.61,0.51,0.45,0.32,0.31,0.29 \
      --duration-sec 0.16 --click-amp 0.45 --click-hp-hz 250 --click-lp-hz 6000 \
      --click-tau-ms 4 --rms50 0.19 --out out.wav
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import beat_wave as bw  # noqa: E402


def _floats_csv(s: str) -> list[float]:
    return [float(x) for x in s.replace(" ", "").split(",") if x != ""]


def _points(s: str) -> list[list[float]]:
    pts = []
    for pair in s.split(";"):
        pair = pair.strip()
        if not pair:
            continue
        a, b = pair.split(",")
        pts.append([float(a), float(b)])
    return pts


def _load_recipe(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("recipe"), dict):
        return data["recipe"]
    return data


def cmd_analyze(args: argparse.Namespace) -> int:
    if args.image:
        res = bw.analyze_waveform_image(
            args.image,
            ms_per_px=args.ms_per_px,
            bpm=args.bpm,
            grid_beats=args.grid_beats,
            dark_threshold=args.dark_threshold,
            bin_ms=args.bin_ms,
            max_bins=args.max_bins,
        )
    elif args.wav:
        res = bw.analyze_audio_wave(
            args.wav,
            start_sec=args.start_sec,
            duration_sec=args.duration_sec,
            onset_sec=args.onset_sec,
            bin_ms=args.bin_ms,
            max_bins=args.max_bins,
            max_file_sec=args.max_file_sec,
        )
    else:
        raise SystemExit("analyze needs --wav or --image")
    text = json.dumps(res, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"analysis written to {out}")
    if args.recipe_out:
        rp = Path(args.recipe_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(res.get("recipe", {}), indent=2) + "\n", encoding="utf-8")
        print(f"recipe written to {rp}")
    if not args.quiet:
        summary = {
            "sourceType": res.get("sourceType"),
            "path": res.get("path"),
            "onsetSec": res.get("onsetSec"),
            "peakMs": res.get("peakMs"),
            "durationEstSec": res.get("durationEstSec"),
            "decay20Ms": res.get("decay20Ms"),
            "crest": res.get("crest"),
            "rms50": res.get("rms50"),
            "envelopeRel": res.get("envelopeRel"),
            "bandsDb": res.get("bandsDb"),
            "pitch": (res.get("pitch") or {}).get("fit"),
            "pitchSweep": (res.get("pitch") or {}).get("sweep"),
            "pitchMethod": (res.get("pitch") or {}).get("method"),
            "recipeKind": (res.get("recipe") or {}).get("kind"),
            "recipe": res.get("recipe"),
        }
        print(json.dumps(summary, indent=2))
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    recipe = None
    if args.recipe:
        recipe = _load_recipe(args.recipe)
    elif args.from_wav:
        recipe = bw.analyze_audio_wave(
            args.from_wav,
            start_sec=args.start_sec,
            duration_sec=args.slice_duration_sec,
            onset_sec=args.onset_sec,
            bin_ms=args.bin_ms,
        ).get("recipe")
    audio, info = bw.synthesize_beat_wave(
        recipe=recipe,
        f_start_hz=args.f_start_hz,
        f_end_hz=args.f_end_hz,
        pitch_tau_ms=args.pitch_tau_ms,
        pitch_points=_points(args.pitch_points) if args.pitch_points else None,
        duration_sec=args.duration_sec,
        envelope_points=_points(args.envelope_points) if args.envelope_points else None,
        envelope_bins=_floats_csv(args.envelope_bins) if args.envelope_bins else None,
        envelope_bin_ms=args.envelope_bin_ms,
        click_amp=args.click_amp,
        click_hp_hz=args.click_hp_hz,
        click_lp_hz=args.click_lp_hz,
        click_tau_ms=args.click_tau_ms,
        click_start_ms=args.click_start_ms,
        seed=args.seed,
        rms50=args.rms50,
        peak_max=args.peak_max,
        fade_out_ms=args.fade_out_ms,
        edge_fade_ms=args.edge_fade_ms,
    )
    out = Path(args.out) if args.out else Path("beat-wave.wav")
    p = bw.write_wave(out, audio)
    report = {
        "file": str(p),
        "info": info,
        "analysis": bw.analyze_audio_wave(p, duration_sec=info.get("duration_sec")),
    }
    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"report written to {rp}")
    if not args.quiet:
        print(
            json.dumps(
                {
                    "file": report["file"],
                    "info": info,
                    "reanalyzedEnvelope": report["analysis"].get("envelopeRel"),
                    "reanalyzedPitchFit": (report["analysis"].get("pitch") or {}).get("fit"),
                    "reanalyzedCrest": report["analysis"].get("crest"),
                },
                indent=2,
            )
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="analyze a drum one-shot audio file or waveform screenshot")
    a.add_argument("--wav", help="audio file path")
    a.add_argument("--image", help="waveform screenshot path")
    a.add_argument("--start-sec", type=float, default=None)
    a.add_argument("--duration-sec", type=float, default=None)
    a.add_argument("--onset-sec", type=float, default=None)
    a.add_argument("--bin-ms", type=float, default=10.0)
    a.add_argument("--max-bins", type=int, default=200)
    a.add_argument("--max-file-sec", type=float, default=2.0)
    a.add_argument("--ms-per-px", type=float, default=None)
    a.add_argument("--bpm", type=float, default=None)
    a.add_argument("--grid-beats", type=float, default=0.0625)
    a.add_argument("--dark-threshold", type=int, default=120)
    a.add_argument("--out", help="write full analysis JSON here")
    a.add_argument("--recipe-out", help="write just the synthesis recipe JSON here")
    a.add_argument("--quiet", action="store_true")
    a.set_defaults(func=cmd_analyze)

    s = sub.add_parser("synth", help="synthesize a pitch-swept waveform from a recipe or explicit params")
    s.add_argument("--recipe", help="analysis JSON (or recipe JSON) path")
    s.add_argument("--from-wav", help="analyze this audio file and synthesize from its recipe")
    s.add_argument("--start-sec", type=float, default=None)
    s.add_argument("--slice-duration-sec", type=float, default=None, dest="slice_duration_sec")
    s.add_argument("--onset-sec", type=float, default=None)
    s.add_argument("--bin-ms", type=float, default=10.0)
    s.add_argument("--duration-sec", type=float, default=None)
    s.add_argument("--f-start-hz", type=float, default=None)
    s.add_argument("--f-end-hz", type=float, default=None)
    s.add_argument("--pitch-tau-ms", type=float, default=None)
    s.add_argument("--pitch-points", help='"t_sec,hz;t_sec,hz;..."')
    s.add_argument("--envelope-bins", help="comma-separated relative amplitude bins")
    s.add_argument("--envelope-bin-ms", type=float, default=None)
    s.add_argument("--envelope-points", help='"t_sec,amp;t_sec,amp;..."')
    s.add_argument("--click-amp", type=float, default=None)
    s.add_argument("--click-hp-hz", type=float, default=None)
    s.add_argument("--click-lp-hz", type=float, default=None)
    s.add_argument("--click-tau-ms", type=float, default=None)
    s.add_argument("--click-start-ms", type=float, default=None)
    s.add_argument("--seed", type=int, default=11)
    s.add_argument("--rms50", type=float, default=None)
    s.add_argument("--peak-max", type=float, default=0.85)
    s.add_argument("--fade-out-ms", type=float, default=None)
    s.add_argument("--edge-fade-ms", type=float, default=4.0)
    s.add_argument("--out", default="beat-wave.wav")
    s.add_argument("--report", help="write synthesis + re-analysis JSON here")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_synth)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
