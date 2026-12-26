"""Unit tests for write_drum_pattern swing and per-pad timing helpers.

These tests exercise the pure timing helpers directly (no Bitwig connection):

  - 8th-note 56% swing places offbeats at 0.56 of the 1-beat pair:
    0.0, 0.56, 1.0, 1.56 (never 0.06).
  - 16th-note triplet swing (66.7%) places odd 16ths at 0.3335 of the 0.5-beat pair.
  - 50% swing is straight.
  - Legacy swing fraction semantics remain backwards compatible.
  - per-pad timing_offset_ms maps resolve by pad key/name and apply in beats
    according to the live tempo.
  - Invalid swing/per-pad parameters fail closed with BridgeError.
"""

import sys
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


def positions(steps: list[float], step_beats: float, cfg: dict, offsets=None, tempo=94.0, key=36):
    return [
        bitwig.compute_hit_start_beats(
            {"step": step, "key": key}, step_beats, cfg, offsets or {}, tempo
        )
        for step in steps
    ]


def expect_error(label: str, fn) -> None:
    try:
        fn()
    except BridgeError as e:
        check(label, e.status in (400, 404), f"{e.code}: {e}")
    except Exception as e:  # noqa: BLE001
        check(label, False, f"wrong exception {type(e).__name__}: {e}")
    else:
        check(label, False, "expected BridgeError, got success")


def main() -> int:
    # 8th-note 56% swing, 16th step grid (hats on every 8th = steps 0,2,4,6).
    cfg8 = bitwig.resolve_swing_config(swing=0.0, swing_percent=56.0, swing_grid_beats=0.5, step_beats=0.25)
    pos8 = positions([0, 2, 4, 6], 0.25, cfg8)
    check(
        "8ths with 56% swing => 0.0, 0.56, 1.0, 1.56",
        all(near(a, b) for a, b in zip(pos8, [0.0, 0.56, 1.0, 1.56])),
        str(pos8),
    )
    check(
        "56% 8th swing never yields 0.06 flams",
        all(not near(p, 0.06) and not near(p, 1.06) for p in pos8),
        str(pos8),
    )
    # Same result when the grid step itself is 0.5 beat.
    pos8b = positions([0, 1, 2, 3], 0.5, cfg8)
    check(
        "8ths with 56% swing on 0.5-beat step grid",
        all(near(a, b) for a, b in zip(pos8b, [0.0, 0.56, 1.0, 1.56])),
        str(pos8b),
    )

    # 16th-note triplet swing (66.7%), 16th grid steps (0.25 beats).
    cfg16 = bitwig.resolve_swing_config(swing=0.0, swing_percent=66.7, swing_grid_beats=0.25, step_beats=0.25)
    pos16 = positions([0, 1, 2, 3], 0.25, cfg16)
    check(
        "16ths with 66.7% swing => 0.0, 0.3335, 0.5, 0.8335",
        all(near(a, b) for a, b in zip(pos16, [0.0, 0.3335, 0.5, 0.8335])),
        str(pos16),
    )

    # 50% is straight and not micro-timed.
    cfg50 = bitwig.resolve_swing_config(swing=0.0, swing_percent=50.0, swing_grid_beats=0.5, step_beats=0.25)
    pos50 = positions([0, 2, 4, 6], 0.25, cfg50)
    check(
        "50% swing is straight and inactive",
        (not cfg50["active"]) and all(near(a, b) for a, b in zip(pos50, [0.0, 0.5, 1.0, 1.5])),
        f"active={cfg50['active']} pos={pos50}",
    )

    # Legacy swing fraction remains backwards compatible:
    # odd 16ths delayed by swing * step_beats (0.2 * 0.25 = 0.05 beats).
    cfg_legacy = bitwig.resolve_swing_config(swing=0.2, swing_percent=None, swing_grid_beats=None, step_beats=0.25)
    pos_legacy = positions([0, 1, 2, 3], 0.25, cfg_legacy)
    check(
        "legacy swing=0.2 => odd 16ths +0.05 beats",
        all(near(a, b) for a, b in zip(pos_legacy, [0.0, 0.30, 0.5, 0.80])),
        str(pos_legacy),
    )

    # Per-pad timing offsets, by kit name and by key, combined with swing.
    pads = [
        {"key": 36, "name": "606 Kick"},
        {"key": 37, "name": "606 Snare"},
    ]
    offsets = bitwig.resolve_per_pad_timing_offsets(
        {"606 Snare": 14, "36": {"timing_offset_ms": 2.5}}, pads
    )
    check(
        "per-pad offsets resolve by name and key",
        offsets == {37: 14.0, 36: 2.5},
        str(offsets),
    )
    snare_start = bitwig.compute_hit_start_beats(
        {"step": 2, "key": 37}, 0.25, cfg8, offsets, 94.0
    )
    expected_snare = 0.56 + 14.0 * 94.0 / 60000.0
    check(
        "per-pad +14 ms applies on top of 56% swing at 94 BPM",
        near(snare_start, expected_snare, 1e-9),
        f"{snare_start} vs {expected_snare}",
    )

    # Fail closed on invalid input.
    expect_error(
        "swing_percent below 50 rejected",
        lambda: bitwig.resolve_swing_config(0.0, 49.0, 0.5, 0.25),
    )
    expect_error(
        "swing_percent above 75 rejected",
        lambda: bitwig.resolve_swing_config(0.0, 76.0, 0.5, 0.25),
    )
    expect_error(
        "swing and swing_percent together rejected",
        lambda: bitwig.resolve_swing_config(0.2, 56.0, 0.5, 0.25),
    )
    expect_error(
        "non-positive swing_grid_beats rejected",
        lambda: bitwig.resolve_swing_config(0.0, 56.0, 0.0, 0.25),
    )
    expect_error(
        "unknown per-pad field rejected",
        lambda: bitwig.resolve_per_pad_timing_offsets({"606 Snare": {"bogus": 1}}, pads),
    )
    expect_error(
        "conflicting per-pad offsets rejected",
        lambda: bitwig.resolve_per_pad_timing_offsets({"606 Snare": 14, "37": 5}, pads),
    )
    expect_error(
        "unknown pad in per_pad rejected",
        lambda: bitwig.resolve_per_pad_timing_offsets({"Not A Pad": 14}, pads),
    )

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
