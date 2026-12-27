"""Unit tests for write_drum_pattern coverage, warnings, and repeat_grid tiling."""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import bitwig  # noqa: E402
from bitwig_core_mcp.bridge import BridgeError  # noqa: E402

FAILURES: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"PASS {label}" + (f" :: {detail}" if detail else ""))
    else:
        FAILURES.append(label)
        print(f"FAIL {label} :: {detail}")


def near(a: float, b: float, eps: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= eps


def main() -> int:
    pads = [
        {"key": 36, "name": "Kick Legend 808 04 accent"},
        {"key": 37, "name": "Snare Legend 808 07 accent"},
        {"key": 38, "name": "Hi-Hat Legend 808 01 Closed accent"},
    ]
    labels = {int(p["key"]): str(p["name"]) for p in pads}
    state: dict = {"spec": None}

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

    with tempfile.TemporaryDirectory(prefix="bitwig-write-coverage-test-") as td:
        tmp = Path(td)
        try:
            bitwig.bridge_request = fake_bridge  # type: ignore[assignment]
            bitwig.resolve_track = lambda *a, **k: (  # type: ignore[assignment]
                {"index": 0, "name": "Drums", "hasDrumPads": True},
                {"transport": {"tempo": 94.0, "timeSignature": "4/4"}},
            )
            bitwig._probe_clip = lambda *a, **k: {"exists": False}  # type: ignore[assignment]
            bitwig.safe_snapshot = lambda *a, **k: None  # type: ignore[assignment]
            bitwig.record_clip_source = lambda *a, **k: None  # type: ignore[assignment]
            bitwig.save_pattern_store = lambda *a, **k: None  # type: ignore[assignment]
            bitwig.clear_pattern_store = lambda *a, **k: None  # type: ignore[assignment]
            bitwig.read_clip_notes = lambda *a, **k: {"notes": []}  # type: ignore[assignment]
            bitwig._ensure_dirs = lambda: None  # type: ignore[assignment]
            bitwig.GENERATED_DIR = tmp  # type: ignore[assignment]

            # 1. An 8-beat grid written into a 16-beat loop must warn and report counts.
            short_grid = {
                "Kick Legend 808 04 accent": "".join(
                    "x" if i % 8 == 0 else "." for i in range(32)
                ),
                "Snare Legend 808 07 accent": "".join(
                    "x" if i % 8 == 4 else "." for i in range(32)
                ),
                "Hi-Hat Legend 808 01 Closed accent": "x." * 16,
            }
            res_short = bitwig.write_drum_pattern(
                0,
                track_index=0,
                overwrite=True,
                name="Short Eight",
                step_beats=0.25,
                length_beats=16.0,
                grid=short_grid,
                sync="import",
            )
            expected_warning = (
                "grid_shorter_than_length: grid covers 8.0 beats of the 16.0-beat loop "
                "(beats 8.0..16.0 are empty)"
            )
            check(
                "short grid returns perPadCounts, patternSpanBeats, and exact warning",
                res_short.get("notesWritten") == 24
                and res_short.get("loopBeats") == 16.0
                and res_short.get("perPadCounts")
                == {
                    "Kick Legend 808 04 accent": 4,
                    "Snare Legend 808 07 accent": 4,
                    "Hi-Hat Legend 808 01 Closed accent": 16,
                }
                and res_short.get("patternSpanBeats") == 8.0
                and res_short.get("warnings") == [expected_warning],
                f"notes={res_short.get('notesWritten')} counts={res_short.get('perPadCounts')} "
                f"span={res_short.get('patternSpanBeats')} warnings={res_short.get('warnings')}",
            )

            # 2. Tile a 1-bar grid to 4 bars before swing and per-pad snare offset.
            one_bar_grid = {
                "Kick Legend 808 04 accent": "x.......x.......",
                "Snare Legend 808 07 accent": "....x.......x...",
                "Hi-Hat Legend 808 01 Closed accent": "x." * 8,
            }
            res_tiled = bitwig.write_drum_pattern(
                0,
                track_index=0,
                overwrite=True,
                name="Tiled Four Bars",
                step_beats=0.25,
                length_beats=16.0,
                repeat_grid=True,
                grid=one_bar_grid,
                swing_percent=56.0,
                swing_grid_beats=0.5,
                per_pad={"Snare Legend 808 07 accent": {"timing_offset_ms": 14}},
                sync="import",
            )
            check(
                "repeat_grid returns 4-bar counts/span with no short-grid warning",
                res_tiled.get("notesWritten") == 48
                and res_tiled.get("loopBeats") == 16.0
                and res_tiled.get("perPadCounts")
                == {
                    "Kick Legend 808 04 accent": 8,
                    "Snare Legend 808 07 accent": 8,
                    "Hi-Hat Legend 808 01 Closed accent": 32,
                }
                and res_tiled.get("patternSpanBeats") == 16.0
                and res_tiled.get("warnings") == [],
                f"notes={res_tiled.get('notesWritten')} counts={res_tiled.get('perPadCounts')} "
                f"span={res_tiled.get('patternSpanBeats')} warnings={res_tiled.get('warnings')}",
            )

            spec_notes = (state["spec"] or {}).get("notes", [])
            starts_by_key: dict[int, list[float]] = {}
            for note in spec_notes:
                starts_by_key.setdefault(int(note["key"]), []).append(float(note["startBeats"]))
            for key in starts_by_key:
                starts_by_key[key].sort()

            hat_starts = starts_by_key.get(38, [])
            expected_hat_local = [0.0, 0.56, 1.0, 1.56, 2.0, 2.56, 3.0, 3.56]
            expected_hat_starts = [
                bar * 4.0 + local for bar in range(4) for local in expected_hat_local
            ]
            check(
                "all 4 bars have identical 56%-swung 8th-note hats",
                len(hat_starts) == 32
                and all(near(a, b, 1e-6) for a, b in zip(hat_starts, expected_hat_starts)),
                f"hats={hat_starts}",
            )

            snare_starts = starts_by_key.get(37, [])
            snare_offset = 14.0 * 94.0 / 60000.0
            expected_snare_local = [1.0 + snare_offset, 3.0 + snare_offset]
            expected_snare_starts = [
                bar * 4.0 + local for bar in range(4) for local in expected_snare_local
            ]
            check(
                "all 4 bars have identical +14 ms late snares",
                len(snare_starts) == 8
                and all(
                    near(a, b, 1e-5) for a, b in zip(snare_starts, expected_snare_starts)
                ),
                f"snares={snare_starts} expected_offset={snare_offset}",
            )

            kick_starts = starts_by_key.get(36, [])
            check(
                "all 4 bars retain the 1-bar kick pattern",
                len(kick_starts) == 8
                and all(
                    near(a, b, 1e-6)
                    for a, b in zip(kick_starts, [float(bar * 4 + beat) for bar in range(4) for beat in (0.0, 2.0)])
                ),
                f"kicks={kick_starts}",
            )

            # 3. Non-multiple tiling fails closed instead of silently dropping bars.
            try:
                bitwig.write_drum_pattern(
                    0,
                    track_index=0,
                    overwrite=True,
                    name="Bad Tile",
                    step_beats=0.25,
                    length_beats=10.0,
                    repeat_grid=True,
                    grid=one_bar_grid,
                    sync="import",
                )
            except BridgeError as e:
                check(
                    "repeat_grid rejects lengths that are not exact grid multiples",
                    e.status == 400 and "exact multiple" in str(e),
                    f"{e.code}: {e}",
                )
            else:
                check(
                    "repeat_grid rejects lengths that are not exact grid multiples",
                    False,
                    "expected BridgeError",
                )
        finally:
            for name, value in saved.items():
                setattr(bitwig, name, value)

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
