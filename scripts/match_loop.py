#!/usr/bin/env python3
"""Render -> match -> parameter-sweep loop for matching a Bitwig Drum Machine to a reference.

Safety default: the script restores every device parameter it touched when finished.
Pass ``--apply-best`` to leave the best-found values in the live project.

Example (2-bar drum match, sweep LoPass / Reverb / Output):

    cd drum-mcp
    .venv/bin/python scripts/match_loop.py \
        --ref "/home/john/Downloads/2 Drums.mp3" \
        --ref-start-sec 16.875 --ref-end-sec 23.5417 \
        --track-index 0 \
        --start-beats 20.25 --end-beats 28.25 \
        --latency-comp-ms 139 \
        --param "LoPass=0.8,0.9,1.0" \
        --param "Reverb=0.0,0.1,0.2" \
        --param "Output=0.8,0.9,1.0"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import analysis  # noqa: E402
import common  # noqa: E402
from bitwig_core_mcp import core as core_client  # noqa: E402
from bitwig_core_mcp.render_audio import render_audio_to_wav  # noqa: E402


def _parse_param(spec: str) -> tuple[str, list[float]]:
    if "=" not in spec:
        raise ValueError(f"param spec must be NAME=v1,v2,...: {spec!r}")
    name, raw = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"empty parameter name in {spec!r}")
    values = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        v = float(part)
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"parameter values must be normalized 0..1: {spec!r}")
        values.append(v)
    if not values:
        raise ValueError(f"no values in {spec!r}")
    return name, values


def _device_params(track_index: int, device_index: int) -> dict[str, dict]:
    listed = core_client.list_devices(track_index=track_index, include_parameters=True)
    devices = listed.get("data", {}).get("devices", [])
    device = next((d for d in devices if d.get("index") == device_index), None)
    if device is None:
        raise RuntimeError(f"No device at index {device_index} on track {track_index}")
    return {p["name"]: p for p in device.get("parameters", [])}


def _set_param(track_index: int, device_index: int, name: str, value: float) -> None:
    core_client.set_device_param(
        value=float(value),
        track_index=track_index,
        device_index=device_index,
        param_name=name,
    )


def _summarize(report: dict) -> dict:
    return {
        "loss": report.get("loss"),
        "components": report.get("lossComponents"),
        "alignment": {
            "offsetMs": report.get("alignment", {}).get("offsetMs"),
            "correlation": report.get("alignment", {}).get("correlation"),
        },
        "level": {
            "rmsDbDelta": report.get("level", {}).get("targetMinusRefRmsDb"),
            "peakDbDelta": report.get("level", {}).get("targetMinusRefPeakDb"),
        },
        "bandsDbTargetMinusRef": {
            k: v.get("targetMinusRefDb")
            for k, v in report.get("spectral", {}).get("bandsDbTargetMinusRef", {}).items()
        },
        "logMelMeanAbsDb": report.get("spectral", {}).get("logMelMeanAbsDb"),
        "onsetF1": report.get("onsets", {}).get("f1"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="Reference audio file (wav/mp3) path or file_ref")
    ap.add_argument("--ref-start-sec", type=float, default=None)
    ap.add_argument("--ref-end-sec", type=float, default=None)
    ap.add_argument("--track-index", type=int, default=None)
    ap.add_argument("--track-name", default=None)
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--start-beats", type=float, required=True)
    ap.add_argument("--end-beats", type=float, required=True)
    ap.add_argument("--latency-comp-ms", type=float, default=139.0)
    ap.add_argument("--timeout-sec", type=float, default=None)
    ap.add_argument("--param", action="append", default=[], help="NAME=v1,v2,... (repeatable)")
    ap.add_argument("--apply-best", action="store_true", help="Leave best parameters applied")
    ap.add_argument("--report", default=None, help="Write JSON report to this path")
    args = ap.parse_args(argv)

    if args.track_index is None and args.track_name is None:
        raise SystemExit("Provide --track-index or --track-name")
    if not args.param:
        raise SystemExit("Provide at least one --param NAME=v1,v2,...")

    plan = [_parse_param(s) for s in args.param]
    ref_raw = Path(args.ref).expanduser()
    ref_path = ref_raw.resolve() if ref_raw.is_file() else common.resolve_audio_path(args.ref)
    ref_slice, ref_start, ref_end = common.slice_audio(
        ref_path, args.ref_start_sec, args.ref_end_sec
    )

    params = _device_params(args.track_index, args.device_index)
    missing = [name for name, _ in plan if name not in params]
    if missing:
        raise SystemExit(
            f"Unknown device parameter(s): {missing}. Available: {sorted(params)}"
        )

    originals = {name: float(params[name]["value"]) for name, _ in plan}
    out_name = f"match-loop-{int(time.time())}.wav"
    evaluations: list[dict] = []

    def evaluate(label: str, param_name: str | None = None, value: float | None = None) -> dict:
        result = render_audio_to_wav(
            track_index=args.track_index,
            start_beats=args.start_beats,
            end_beats=args.end_beats,
            output_path=out_name,
            overwrite=True,
            timeout_sec=args.timeout_sec,
            latency_comp_ms=args.latency_comp_ms,
        )
        out_file = result.get("data", {}).get("outputFile")
        if not out_file:
            raise RuntimeError(f"render produced no outputFile: {result}")
        try:
            report = analysis.match_audio(ref_wav=str(ref_slice), target_wav=out_file)
        finally:
            try:
                Path(out_file).unlink()
            except OSError:
                pass
        entry = {
            "label": label,
            "param": param_name,
            "value": value,
            "summary": _summarize(report),
        }
        evaluations.append(entry)
        return report

    baseline = evaluate("baseline")
    best_by_param: dict[str, dict] = {}
    try:
        for plan_idx, (name, candidates) in enumerate(plan):
            current = originals[name]
            # Start from the currently active value (best of prior parameter sweeps).
            try:
                current = float(_device_params(args.track_index, args.device_index)[name]["value"])
            except Exception:
                pass
            tested = [current]
            best_value = current
            best_loss = float(baseline.get("loss", 1e9))
            # Baseline report corresponds to the current state for the first param only;
            # for later params evaluate the current value explicitly.
            if plan_idx > 0:
                rep = evaluate(f"{name}@{current:.4g}", name, current)
                best_loss = float(rep.get("loss", 1e9))
            for value in candidates:
                if any(abs(value - t) < 1e-9 for t in tested):
                    continue
                tested.append(value)
                _set_param(args.track_index, args.device_index, name, value)
                rep = evaluate(f"{name}@{value:.4g}", name, value)
                loss = float(rep.get("loss", 1e9))
                if loss < best_loss:
                    best_loss = loss
                    best_value = value
            # Apply the best value for this parameter before moving to the next one.
            _set_param(args.track_index, args.device_index, name, best_value)
            best_by_param[name] = {"value": best_value, "loss": best_loss, "candidates": tested}
            baseline = {"loss": best_loss}  # carry best forward for the next param's baseline
        final_report = evaluate("best")
    finally:
        if not args.apply_best:
            for name, value in originals.items():
                try:
                    _set_param(args.track_index, args.device_index, name, value)
                except Exception as exc:  # pragma: no cover - best-effort restore
                    print(f"WARNING: failed to restore {name}={value}: {exc}", file=sys.stderr)
        # Cleanup any temp render left over.
        # (Output file lives under managed samples; evaluate() removes it.)

    result = {
        "ok": True,
        "ref": {"path": str(ref_path), "slice": [ref_start, ref_end]},
        "range": {"startBeats": args.start_beats, "endBeats": args.end_beats},
        "appliedBest": bool(args.apply_best),
        "originals": originals,
        "best": best_by_param,
        "final": _summarize(final_report),
        "evaluations": evaluations,
    }
    text = json.dumps(result, indent=2)
    if args.report:
        Path(args.report).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
