"""Regression tests for grid separators, 4-bar length, and boundary reporting."""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import bitwig  # noqa: E402
import pattern_edit  # noqa: E402
from bitwig_core_mcp.bridge import BridgeError  # noqa: E402

FAILURES: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"PASS {label}" + (f" :: {detail}" if detail else ""))
    else:
        FAILURES.append(label)
        print(f"FAIL {label} :: {detail}")


def hit_steps(hits: list[dict]) -> list[float]:
    return [float(h["step"]) for h in hits]


def main() -> int:
    pads = [{"key": 38, "name": "Hat"}, {"key": 36, "name": "Kick"}]

    # 1. Separators must not consume step indices or inflate step count.
    sep_hits, sep_steps = bitwig.parse_grid(
        {"Hat": "x...x...|x...x..."}, pads, 0.25
    )
    plain_hits, plain_steps = bitwig.parse_grid(
        {"Hat": "x...x...x...x..."}, pads, 0.25
    )
    check(
        "parse_grid ignores | without advancing steps",
        sep_steps == plain_steps == 16
        and hit_steps(sep_hits) == hit_steps(plain_hits) == [0.0, 4.0, 8.0, 12.0]
        and sep_hits == plain_hits,
        f"sep_steps={sep_steps} plain_steps={plain_steps} "
        f"sep_hits={hit_steps(sep_hits)} plain_hits={hit_steps(plain_hits)}",
    )

    ws_hits, ws_steps = bitwig.parse_grid(
        {"Hat": "x . . . x . . . | x . . . x . . ."}, pads, 0.25
    )
    check(
        "parse_grid ignores spaces and tabs without advancing steps",
        ws_steps == 16 and hit_steps(ws_hits) == [0.0, 4.0, 8.0, 12.0],
        f"steps={ws_steps} hits={hit_steps(ws_hits)}",
    )

    # 2. Unknown characters fail loudly with bad_grid.
    try:
        bitwig.parse_grid({"Hat": "x..q"}, pads, 0.25)
    except BridgeError as e:
        check(
            "unknown grid character raises bad_grid",
            e.code == "bad_grid" and e.status == 400,
            f"code={e.code} status={e.status} msg={e}",
        )
    else:
        check("unknown grid character raises bad_grid", False, "no error raised")

    # 3. Four bars with barlines: 32 eighth steps -> 16.0 beats, 16 hits.
    bar_grid = "x.x.x.x. | x.x.x.x. | x.x.x.x. | x.x.x.x."
    four_hits, four_steps = bitwig.parse_grid({"Hat": bar_grid}, pads, 0.5)
    check(
        "4-bar barred grid parses to 32 steps and 16 aligned hits",
        four_steps == 32
        and len(four_hits) == 16
        and hit_steps(four_hits) == [float(i * 2) for i in range(16)],
        f"steps={four_steps} hits={hit_steps(four_hits)}",
    )

    # Exercise the full write path with a fake bridge and verify the generated .bwmcp.
    state = {"spec": None}

    def fake_bridge(method, path, query=None, body=None, timeout=None):
        if method == "GET" and path == "/v1/kit":
            return {"pads": pads}
        if method == "POST" and path == "/v1/clip/import":
            spec = json.loads(Path(body["path"]).read_text(encoding="utf-8"))
            state["spec"] = spec
            loop = float(spec.get("loopDurationBeats", spec.get("durationBeats", 4.0)))
            return {
                "ok": True,
                "name": spec["name"],
                "loopLength": loop,
                "playStop": loop,
                "settled": True,
                "exists": True,
                "existedBefore": False,
            }
        if method == "POST" and path == "/v1/clip/properties":
            return {
                "ok": True,
                "name": body.get("name", ""),
                "shuffle": False,
                "verified": True,
                "warnings": [],
            }
        raise AssertionError(f"unexpected bridge request: {method} {path}")

    saved = {
        "bridge_request": bitwig.bridge_request,
        "resolve_track": bitwig.resolve_track,
        "_probe_clip": bitwig._probe_clip,
        "safe_snapshot": bitwig.safe_snapshot,
        "record_clip_source": bitwig.record_clip_source,
        "save_pattern_store": bitwig.save_pattern_store,
        "clear_pattern_store": bitwig.clear_pattern_store,
        "read_clip_notes": bitwig.read_clip_notes,
        "_ensure_dirs": bitwig._ensure_dirs,
        "GENERATED_DIR": bitwig.GENERATED_DIR,
    }
    with tempfile.TemporaryDirectory(prefix="bitwig-grid-test-") as td:
        tmp = Path(td)
        try:
            bitwig.bridge_request = fake_bridge  # type: ignore[assignment]
            bitwig.resolve_track = lambda *a, **k: (  # type: ignore[assignment]
                {"index": 0, "name": "Drums", "hasDrumPads": True},
                {"transport": {"tempo": 120.0, "timeSignature": "4/4"}},
            )
            bitwig._probe_clip = lambda *a, **k: {"exists": False}  # type: ignore[assignment]
            bitwig.safe_snapshot = lambda *a, **k: None  # type: ignore[assignment]
            bitwig.record_clip_source = lambda *a, **k: None  # type: ignore[assignment]
            bitwig.save_pattern_store = lambda *a, **k: None  # type: ignore[assignment]
            bitwig.clear_pattern_store = lambda *a, **k: None  # type: ignore[assignment]
            bitwig.read_clip_notes = lambda *a, **k: {"notes": []}  # type: ignore[assignment]
            bitwig._ensure_dirs = lambda: None  # type: ignore[assignment]
            bitwig.GENERATED_DIR = tmp  # type: ignore[assignment]
            res = bitwig.write_drum_pattern(
                0,
                track_index=0,
                overwrite=True,
                name="Four Bar Separator Grid",
                step_beats=0.5,
                grid={"Hat": bar_grid},
                sync="import",
            )
        finally:
            for name, value in saved.items():
                setattr(bitwig, name, value)

        spec = state["spec"] or {}
        starts = [round(float(n["startBeats"]), 6) for n in spec.get("notes", [])]
        check(
            "4-bar barred grid writes exact 16.0-beat clip with zero dropped/shifted notes",
            res.get("notesWritten") == 16
            and res.get("loopBeats") == 16.0
            and spec.get("durationBeats") == 16.0
            and spec.get("loopDurationBeats") == 16.0
            and starts == [float(i) for i in range(16)],
            f"notesWritten={res.get('notesWritten')} loopBeats={res.get('loopBeats')} "
            f"specDuration={spec.get('durationBeats')} starts={starts}",
        )

    # 4. adjust_drum_pattern reports notes dropped past loop end (and clamped to 0).
    saved_pe = {
        "resolve_track": bitwig.resolve_track,
        "read_clip_notes": bitwig.read_clip_notes,
        "kit_pads": pattern_edit._kit_pads,
    }
    try:
        bitwig.resolve_track = lambda *a, **k: (  # type: ignore[assignment]
            {"index": 0, "name": "Drums"},
            {"transport": {"tempo": 120.0}},
        )
        bitwig.read_clip_notes = lambda *a, **k: {  # type: ignore[assignment]
            "notes": [
                {
                    "key": 36,
                    "startBeats": 3.95,
                    "durationBeats": 0.25,
                    "velocity": 0.8,
                }
            ],
            "clip": {"name": "Boundary Test", "loopLength": 4.0},
            "source": "grid",
            "gridNoteCount": 1,
        }
        pattern_edit._kit_pads = lambda track: []  # type: ignore[assignment]
        dropped = pattern_edit.adjust_drum_pattern(
            0, track_index=0, timing_offset_beats=0.1, dry_run=True
        )
        check(
            "adjust_drum_pattern clearly reports dropped past-loop note",
            dropped.get("droppedByLength") == 1
            and dropped.get("dropped") == 1
            and any(
                "dropped" in w and "loop length 4.0" in w
                for w in (dropped.get("warnings") or [])
            ),
            f"droppedByLength={dropped.get('droppedByLength')} warnings={dropped.get('warnings')}",
        )

        bitwig.read_clip_notes = lambda *a, **k: {  # type: ignore[assignment]
            "notes": [
                {
                    "key": 36,
                    "startBeats": 0.05,
                    "durationBeats": 0.25,
                    "velocity": 0.8,
                }
            ],
            "clip": {"name": "Boundary Test", "loopLength": 4.0},
            "source": "grid",
            "gridNoteCount": 1,
        }
        clamped = pattern_edit.adjust_drum_pattern(
            0, track_index=0, timing_offset_beats=-0.1, dry_run=True
        )
        check(
            "adjust_drum_pattern reports notes clamped to beat 0",
            clamped.get("clampedToZero") == 1
            and any("clamped" in w for w in (clamped.get("warnings") or [])),
            f"clampedToZero={clamped.get('clampedToZero')} warnings={clamped.get('warnings')}",
        )
    finally:
        bitwig.resolve_track = saved_pe["resolve_track"]  # type: ignore[assignment]
        bitwig.read_clip_notes = saved_pe["read_clip_notes"]  # type: ignore[assignment]
        pattern_edit._kit_pads = saved_pe["kit_pads"]  # type: ignore[assignment]

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
