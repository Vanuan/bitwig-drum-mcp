"""Unit tests for one-shot audio filtering and same-call pad labeling.

No Bitwig connection is required:
  - ``list_audio_files`` runs against a temporary assets tree with real WAV
    headers so duration filtering and loop/one-shot sorting are exercised.
  - ``load_sample_to_pad`` runs against a fake bridge that records the sample
    load and subsequent padLabel update.
"""

import asyncio
import json
import os
import sys
import tempfile
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import bitwig  # noqa: E402
import server  # noqa: E402
from bitwig_core_mcp import paths as p  # noqa: E402
from bitwig_core_mcp.paths import PathResolutionError, PathResolver  # noqa: E402

FAILURES: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"PASS {label}" + (f" :: {detail}" if detail else ""))
    else:
        FAILURES.append(label)
        print(f"FAIL {label} :: {detail}")


def write_wav(path: Path, seconds: float, sample_rate: int = 8000) -> None:
    frames = max(1, int(round(seconds * sample_rate)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x00\x00" * frames)


def resolver() -> PathResolver:
    r = PathResolver()
    r._binding_for_paths = lambda: None  # type: ignore[method-assign]
    return r


def main() -> int:
    orig_asset_roots = p.asset_roots
    orig_pkg_roots = p.installed_package_roots
    try:
        with tempfile.TemporaryDirectory(prefix="bitwig-oneshot-test-") as td:
            tmp = Path(td)
            assets = tmp / "Assets"
            loops = assets / "Loops"
            ones = assets / "One Shots"
            loops.mkdir(parents=True)
            ones.mkdir(parents=True)

            write_wav(loops / "Hat 120 BPM.wav", 5.0)
            write_wav(loops / "Kick 90 BPM.wav", 4.0)
            write_wav(ones / "Hat Closed.wav", 0.25)
            write_wav(ones / "Kick.wav", 0.5)
            write_wav(ones / "Long Tail.wav", 6.0)
            write_wav(ones / "Snare 120 BPM.wav", 0.4)  # BPM loop name

            now = time.time()
            for f in loops.iterdir():
                os.utime(f, (now, now))
            for f in ones.iterdir():
                os.utime(f, (now - 100, now - 100))

            p.asset_roots = lambda: [assets]  # type: ignore[assignment]
            p.installed_package_roots = lambda: []  # type: ignore[assignment]

            # Default listing: one-shots sorted ahead of loops even though loops are newer.
            default = resolver().list_audio_files(
                scope="assets", include_metadata=True, sort="mtime_desc", limit=100
            )
            names = [f["name"] for f in default["files"]]
            flags = [bool(f.get("isLoop")) for f in default["files"]]
            first_loop_idx = flags.index(True) if True in flags else len(flags)
            check(
                "assets listing marks/classifies loops and sorts one-shots first",
                default.get("oneShotsOnly") is False
                and default.get("maxDurationSec") is None
                and len(names) == 6
                and flags[:first_loop_idx]
                and not any(flags[:first_loop_idx])
                and all(flags[first_loop_idx:]),
                f"names={names} flags={flags}",
            )
            check(
                "BPM-named files are classified as loops",
                any(f["name"] == "Snare 120 BPM.wav" and f.get("isLoop") is True for f in default["files"])
                and any(f["name"] == "Hat 120 BPM.wav" and f.get("isLoop") is True for f in default["files"]),
                str([(f["name"], f.get("isLoop")) for f in default["files"]]),
            )

            # one_shots_only excludes loop paths/names and defaults to <= 4s.
            filtered = resolver().list_audio_files(
                scope="assets", include_metadata=True, one_shots_only=True, limit=100
            )
            filtered_names = [f["name"] for f in filtered["files"]]
            check(
                "one_shots_only excludes loops and long files",
                filtered.get("oneShotsOnly") is True
                and filtered.get("maxDurationSec") == 4.0
                and filtered_names == ["Hat Closed.wav", "Kick.wav"]
                and all(f.get("isLoop") is False for f in filtered["files"]),
                f"names={filtered_names} max={filtered.get('maxDurationSec')}",
            )

            tight = resolver().list_audio_files(
                scope="assets",
                include_metadata=True,
                one_shots_only=True,
                max_duration_sec=0.3,
                limit=100,
            )
            check(
                "max_duration_sec tightens one-shot duration filter",
                tight.get("maxDurationSec") == 0.3
                and [f["name"] for f in tight["files"]] == ["Hat Closed.wav"],
                str([f["name"] for f in tight["files"]]),
            )

            long_ones = resolver().list_audio_files(
                scope="assets",
                include_metadata=True,
                one_shots_only=True,
                max_duration_sec=10.0,
                limit=100,
            )
            check(
                "max_duration_sec can admit longer non-loop one-shots",
                {f["name"] for f in long_ones["files"]}
                == {"Hat Closed.wav", "Kick.wav", "Long Tail.wav"},
                str(sorted(f["name"] for f in long_ones["files"])),
            )

            # include_metadata=false must still honor filtering without exposing metadata.
            no_meta = resolver().list_audio_files(
                scope="assets", include_metadata=False, one_shots_only=True, max_duration_sec=1.0, limit=100
            )
            check(
                "one-shot filter works with include_metadata=false",
                [f["name"] for f in no_meta["files"]] == ["Hat Closed.wav", "Kick.wav"]
                and all(f.get("metadata") is None for f in no_meta["files"]),
                str([(f["name"], f.get("metadata")) for f in no_meta["files"]]),
            )

            try:
                resolver().list_audio_files(scope="assets", max_duration_sec=0)
            except PathResolutionError as e:
                check("non-positive max_duration_sec rejected", e.code == "bad_request", str(e))
            else:
                check("non-positive max_duration_sec rejected", False, "no error")

            # ---- load_sample_to_pad(pad_label=...) ------------------------
            sample = ones / "Kick.wav"
            state = {"pad_name": "Kick", "requests": []}

            def fake_bridge(method, path, query=None, body=None, timeout=None):
                state["requests"].append((method, path, query, body))
                if method == "GET" and path == "/v1/kit":
                    return {"pads": []}
                if method == "POST" and path == "/v1/track/drum-pad/sample":
                    return {
                        "ok": True,
                        "padKey": 36,
                        "bankStart": 36,
                        "bankEnd": 51,
                        "padScrollPosition": 36,
                        "padFocused": True,
                        "padCreated": True,
                        "padExistedBefore": False,
                        "padExistsAfter": True,
                        "nameBefore": "",
                        "nameAfter": "MD Kick 03",
                        "sampleNameBefore": "",
                        "sampleNameAfter": "Kick.wav",
                        "samplePath": str(sample),
                        "pad": {"key": 36, "name": "MD Kick 03"},
                        "verified": True,
                        "overwrite": False,
                        "warnings": [],
                        "undoLabel": "Load Sample to Drum Pad",
                    }
                if method == "POST" and path == "/v1/params":
                    state["pad_name"] = str(body.get("padLabel", ""))
                    return {
                        "ok": True,
                        "pad": {"key": int(body["padKey"]), "name": state["pad_name"]},
                    }
                raise AssertionError(f"unexpected bridge request: {method} {path}")

            saved = {
                "bridge_request": bitwig.bridge_request,
                "resolve_track": bitwig.resolve_track,
                "resolve_audio_path": bitwig.resolve_audio_path,
            }
            try:
                bitwig.bridge_request = fake_bridge  # type: ignore[assignment]
                bitwig.resolve_track = lambda *a, **k: (  # type: ignore[assignment]
                    {"index": 0, "name": "Drums", "type": "Instrument", "hasDrumPads": True},
                    {"transport": {}},
                )
                bitwig.resolve_audio_path = lambda path: Path(path).resolve()  # type: ignore[assignment]
                res = bitwig.load_sample_to_pad(
                    sample_path=str(sample), track_index=0, pad_label="Kick"
                )
            finally:
                for name, value in saved.items():
                    setattr(bitwig, name, value)

            data = res.get("data") or {}
            params_calls = [b for m, pth, q, b in state["requests"] if m == "POST" and pth == "/v1/params"]
            check(
                "load_sample_to_pad applies pad_label in the same call",
                res.get("verification") == "verified"
                and data.get("padLabel") == "Kick"
                and data.get("padLabelRequested") == "Kick"
                and data.get("padLabelVerified") is True
                and data.get("newPadName") == "Kick"
                and state["pad_name"] == "Kick",
                f"verification={res.get('verification')!r} data="
                f"{ {k: data.get(k) for k in ('padLabel', 'padLabelRequested', 'padLabelVerified', 'newPadName')} }",
            )
            check(
                "pad_label rename uses /v1/params with verified pad key",
                len(params_calls) == 1
                and params_calls[0].get("padKey") == 36
                and params_calls[0].get("padLabel") == "Kick",
                str(params_calls),
            )
    finally:
        p.asset_roots = orig_asset_roots  # type: ignore[assignment]
        p.installed_package_roots = orig_pkg_roots  # type: ignore[assignment]

    # ---- MCP tool schemas expose the new options -------------------------
    async def schemas():
        return {t.name: t for t in await server.mcp.list_tools()}

    tools = asyncio.run(schemas())
    list_props = (tools["list_audio_files"].inputSchema or {}).get("properties", {})
    load_props = (tools["load_sample_to_pad"].inputSchema or {}).get("properties", {})
    assign_desc = (tools["assign_drum_machine"].description or "")
    check(
        "list_audio_files schema exposes one_shots_only and max_duration_sec",
        "one_shots_only" in list_props and "max_duration_sec" in list_props,
        str(sorted(list_props)),
    )
    check(
        "load_sample_to_pad schema exposes pad_label",
        "pad_label" in load_props,
        str(sorted(load_props)),
    )
    check(
        "assign_drum_machine description guides preset vs custom one-shot kit",
        "preset" in assign_desc
        and "one_shots_only" in assign_desc
        and "pad_label" in assign_desc
        and "init" in assign_desc,
        assign_desc[:500],
    )

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
