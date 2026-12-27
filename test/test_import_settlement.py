"""Regression tests for .bwmcp import naming and clip-shuffle settlement.

No Bitwig connection is required: a small fake bridge records /v1/clip/import
and /v1/clip/properties traffic and keeps fake live clip state.

Covers:
  - Overwriting a clip named "Sparse Swing 94" with the same requested name
    yields exact ``clipName == "Sparse Swing 94"`` (never a timestamp suffix).
  - Micro-timed .bwmcp writes default clip shuffle to false and verify it via
    the bridge's properties read-back.
  - Fractional hits count as explicit micro-timing and disable shuffle.
  - An explicit ``shuffle=True`` overrides the micro-timing default.
"""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import bitwig  # noqa: E402

FAILURES: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"PASS {label}" + (f" :: {detail}" if detail else ""))
    else:
        FAILURES.append(label)
        print(f"FAIL {label} :: {detail}")


def same_name_overwrite() -> tuple[dict, object]:
    state = {
        "name": "Sparse Swing 94",
        "shuffle": True,
        "loopLength": 4.0,
        "playStop": 4.0,
        "imports": [],
        "properties": [],
    }

    def fake_bridge(method, path, *, query=None, body=None, timeout=None):
        if method == "GET" and path == "/v1/kit":
            return {
                "pads": [
                    {"key": 36, "name": "Kick"},
                    {"key": 37, "name": "Snare"},
                    {"key": 38, "name": "Hat"},
                ]
            }
        if method == "POST" and path == "/v1/clip/import":
            spec = json.loads(Path(body["path"]).read_text(encoding="utf-8"))
            state["imports"].append({"body": body, "spec": spec})
            state["name"] = str(spec.get("name", state["name"]))
            state["loopLength"] = float(
                spec.get("loopDurationBeats", spec.get("durationBeats", state["loopLength"]))
            )
            state["playStop"] = state["loopLength"]
            return {
                "ok": True,
                "name": state["name"],
                "loopLength": state["loopLength"],
                "playStop": state["playStop"],
                "settled": True,
                "exists": True,
                "existedBefore": True,
            }
        if method == "POST" and path == "/v1/clip/properties":
            state["properties"].append(dict(body or {}))
            if "name" in body:
                state["name"] = str(body["name"])
            if "shuffle" in body:
                state["shuffle"] = bool(body["shuffle"])
            return {
                "ok": True,
                "trackIndex": int(body["trackIndex"]),
                "trackName": "Drums",
                "slot": int(body["slot"]),
                "exists": True,
                "name": state["name"],
                "loopStart": 0.0,
                "loopLength": state["loopLength"],
                "playStart": 0.0,
                "playStop": state["playStop"],
                "loopEnabled": True,
                "shuffle": state["shuffle"],
                "accent": 0.5,
                "verified": True,
                "warnings": [],
            }
        raise AssertionError(f"unexpected bridge request: {method} {path} body={body}")

    return state, fake_bridge


def install_fakes(state: dict, fake_bridge, tmp: Path) -> tuple[dict, dict]:
    track = {"index": 0, "name": "Drums", "hasDrumPads": True}
    session = {"transport": {"tempo": 94.0, "timeSignature": "4/4"}}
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
    bitwig.bridge_request = fake_bridge  # type: ignore[assignment]
    bitwig.resolve_track = lambda *a, **k: (track, session)  # type: ignore[assignment]
    bitwig._probe_clip = lambda *a, **k: {  # type: ignore[assignment]
        "exists": True,
        "name": state["name"],
        "loopLength": state["loopLength"],
        "playStop": state["playStop"],
    }
    bitwig.safe_snapshot = lambda *a, **k: {"id": "snap-test"}  # type: ignore[assignment]
    bitwig.record_clip_source = lambda *a, **k: None  # type: ignore[assignment]
    bitwig.save_pattern_store = lambda *a, **k: None  # type: ignore[assignment]
    bitwig.clear_pattern_store = lambda *a, **k: None  # type: ignore[assignment]
    bitwig.read_clip_notes = lambda *a, **k: {  # type: ignore[assignment]
        "notes": [
            {
                "key": 36,
                "startBeats": 0.0,
                "durationBeats": 0.25,
                "velocity": 1.0,
                "velocity127": 127,
            }
        ]
    }
    bitwig._ensure_dirs = lambda: None  # type: ignore[assignment]
    bitwig.GENERATED_DIR = tmp  # type: ignore[assignment]
    return saved, track


def restore_fakes(saved: dict) -> None:
    for name, value in saved.items():
        setattr(bitwig, name, value)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="bitwig-import-settlement-") as td:
        tmp = Path(td)

        # 1. Same-name overwrite preserves the exact requested name.
        state, fake_bridge = same_name_overwrite()
        saved, _ = install_fakes(state, fake_bridge, tmp)
        try:
            res = bitwig.write_drum_pattern(
                0,
                track_index=0,
                overwrite=True,
                name="Sparse Swing 94",
                grid={"Kick": "x..."},
                length_beats=4.0,
                sync="import",
            )
            prop_bodies = state["properties"]
            check(
                "same-name overwrite returns exact clipName",
                res.get("clipName") == "Sparse Swing 94",
                f"clipName={res.get('clipName')!r}",
            )
            check(
                "same-name overwrite final live name is exact",
                state["name"] == "Sparse Swing 94",
                f"live name={state['name']!r}",
            )
            check(
                "timestamped import name is restored via /v1/clip/properties",
                bool(state["imports"])
                and state["imports"][0]["spec"].get("name") != "Sparse Swing 94"
                and any(p.get("name") == "Sparse Swing 94" for p in prop_bodies),
                f"importName={state['imports'][0]['spec'].get('name') if state['imports'] else None!r}; "
                f"properties={prop_bodies}",
            )
            check(
                "name-only import does not force shuffle",
                state["shuffle"] is True
                and all("shuffle" not in p for p in prop_bodies),
                f"shuffle={state['shuffle']} properties={prop_bodies}",
            )
        finally:
            restore_fakes(saved)

        # 2. Explicit micro-timing disables shuffle and verifies read-back.
        state, fake_bridge = same_name_overwrite()
        saved, _ = install_fakes(state, fake_bridge, tmp)
        try:
            res = bitwig.write_drum_pattern(
                0,
                track_index=0,
                overwrite=True,
                name="Sparse Swing 94",
                step_beats=0.5,
                grid={"Hat": "x.x.x.x.x.x.x.x."},
                length_beats=4.0,
                swing_percent=56.0,
                swing_grid_beats=0.5,
                sync="import",
            )
            prop_bodies = state["properties"]
            check(
                "micro-timed import disables clip shuffle",
                state["shuffle"] is False
                and res.get("shuffle") is False
                and any(p.get("shuffle") is False for p in prop_bodies),
                f"live shuffle={state['shuffle']} result shuffle={res.get('shuffle')!r} "
                f"properties={prop_bodies}",
            )
            check(
                "micro-timed import returns verified shuffle read-back",
                res.get("clipPropertiesVerified") is True and not res.get("warnings"),
                f"verified={res.get('clipPropertiesVerified')!r} warnings={res.get('warnings')!r}",
            )
            check(
                "micro-timed overwrite still returns exact clipName",
                res.get("clipName") == "Sparse Swing 94"
                and state["name"] == "Sparse Swing 94",
                f"result={res.get('clipName')!r} live={state['name']!r}",
            )
        finally:
            restore_fakes(saved)

        # 3. Fractional hits are explicit micro-timing too.
        state, fake_bridge = same_name_overwrite()
        state["name"] = "Fractional Hat"
        saved, _ = install_fakes(state, fake_bridge, tmp)
        try:
            res = bitwig.write_drum_pattern(
                0,
                track_index=0,
                overwrite=True,
                name="Fractional Hat",
                hits=[{"pad": "Hat", "step": 0.5}],
                step_beats=0.25,
                length_beats=4.0,
                sync="import",
            )
            check(
                "fractional hits default shuffle=false and verify",
                state["shuffle"] is False
                and res.get("shuffle") is False
                and res.get("clipPropertiesVerified") is True
                and res.get("clipName") == "Fractional Hat",
                f"shuffle={state['shuffle']} result={res.get('shuffle')!r} "
                f"verified={res.get('clipPropertiesVerified')!r} name={res.get('clipName')!r}",
            )
        finally:
            restore_fakes(saved)

        # 4. import_notes_clip (used by adjust/edit) also restores the exact name.
        state, fake_bridge = same_name_overwrite()
        saved, track = install_fakes(state, fake_bridge, tmp)
        try:
            res = bitwig.import_notes_clip(
                track,
                0,
                [
                    {
                        "key": 36,
                        "startBeats": 0.0,
                        "durationBeats": 0.25,
                        "velocity": 1.0,
                    }
                ],
                name="Sparse Swing 94",
                length_beats=4.0,
                overwrite=True,
                verify=True,
                session={"transport": {"timeSignature": "4/4"}},
            )
            check(
                "import_notes_clip same-name overwrite restores exact clipName",
                res.get("clipName") == "Sparse Swing 94"
                and state["name"] == "Sparse Swing 94"
                and res.get("verified") is True,
                f"clipName={res.get('clipName')!r} live={state['name']!r} "
                f"verified={res.get('verified')!r} warnings={res.get('warnings')!r}",
            )
        finally:
            restore_fakes(saved)

        # 5. Explicit shuffle=True overrides the micro-timing default.
        state, fake_bridge = same_name_overwrite()
        saved, _ = install_fakes(state, fake_bridge, tmp)
        try:
            res = bitwig.write_drum_pattern(
                0,
                track_index=0,
                overwrite=True,
                name="Sparse Swing 94",
                step_beats=0.5,
                grid={"Hat": "x.x.x.x.x.x.x.x."},
                length_beats=4.0,
                swing_percent=56.0,
                swing_grid_beats=0.5,
                sync="import",
                shuffle=True,
            )
            check(
                "explicit shuffle=true is applied and verified",
                state["shuffle"] is True
                and res.get("shuffle") is True
                and res.get("clipPropertiesVerified") is True,
                f"shuffle={state['shuffle']} result={res.get('shuffle')!r} "
                f"verified={res.get('clipPropertiesVerified')!r}",
            )
        finally:
            restore_fakes(saved)

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
