"""Bitwig-facing tools for the single Python MCP server.

Wraps the frozen DrumsMCP bridge v1 API over httpx, adding kit-aware pad resolution,
ASCII pattern I/O, .bwmcp generation for micro-timed patterns, and MCP-side snapshots
(step-grid writes are not in Bitwig's Undo stack).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from bitwig_core_mcp import core as bitwig_core
from bitwig_core_mcp.bridge import BridgeError, bridge_health as _core_bridge_health, bridge_request
from bitwig_core_mcp.paths import atomic_write_json

from common import resolve_audio_path

DEFAULT_TRACK = os.environ.get("DRUMSMCP_DEFAULT_TRACK")
STATE_DIR = Path(
    os.environ.get("DRUMSMCP_STATE_DIR", str(Path(__file__).resolve().parent / "state"))
).expanduser()
SNAPSHOT_DIR = STATE_DIR / "snapshots"
GENERATED_DIR = STATE_DIR / "generated"
SOURCES_FILE = STATE_DIR / "clip-sources.json"

SNAPSHOT_STEP_SIZE = 0.0625  # 1/64 beat; 1024 steps cover 16 bars at 4/4
MAX_SNAPSHOT_STEPS = 1024


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]
    return s or "clip"


def _ensure_dirs() -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)


def _read_sources() -> dict:
    try:
        return json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_sources(sources: dict) -> None:
    _ensure_dirs()
    SOURCES_FILE.write_text(json.dumps(sources, indent=2), encoding="utf-8")


def _source_key(track_index: int, slot: int) -> str:
    return f"{track_index}:{slot}"


def record_clip_source(track_index: int, slot: int, file: str, name: str, loop_length=None) -> None:
    sources = _read_sources()
    sources[_source_key(track_index, slot)] = {
        "file": str(file),
        "name": name or "",
        "loopLength": loop_length,
        "importedAt": _now_iso(),
    }
    _write_sources(sources)


def clear_clip_source(track_index: int, slot: int) -> None:
    sources = _read_sources()
    if _source_key(track_index, slot) in sources:
        del sources[_source_key(track_index, slot)]
        _write_sources(sources)


def _lookup_clip_source(track_index: int, slot: int, clip_name: str) -> str | None:
    rec = _read_sources().get(_source_key(track_index, slot))
    if not rec:
        return None
    # Only trust the source file when the live clip still has the registered name
    # (e.g. after an Undo replaced an imported clip with an older unnamed grid clip).
    if not clip_name or not rec.get("name") or rec.get("name") != clip_name:
        return None
    path = Path(rec.get("file", ""))
    return str(path) if path.is_file() else None


# ---------------------------------------------------------------------------
# Track / pad resolution
# ---------------------------------------------------------------------------

def resolve_track(
    track_name: str | None = None,
    track_index: int | None = None,
    require_drum_pads: bool = False,
) -> tuple[dict, dict]:
    return bitwig_core.resolve_track(
        track_name,
        track_index,
        require_drum_pads=require_drum_pads,
        default_track=DEFAULT_TRACK,
    )


def _normalize_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _pad_list(pads: list[dict]) -> str:
    return ", ".join(f"{p['key']} {p['name']}" for p in pads)


def resolve_pad(pads: list[dict], ref) -> dict:
    if isinstance(ref, (int, float)) or (isinstance(ref, str) and ref.strip().isdigit()):
        key = int(ref)
        for p in pads:
            if p.get("key") == key:
                return p
        raise BridgeError(f"No pad at key {key}. Available pads: {_pad_list(pads)}", 404, "pad_not_found")
    wanted = str(ref).strip()
    lower = wanted.lower()
    hits = [p for p in pads if p["name"].lower() == lower]
    if not hits:
        norm = _normalize_name(wanted)
        hits = [p for p in pads if _normalize_name(p["name"]) == norm]
    if not hits:
        hits = [p for p in pads if lower in p["name"].lower()]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise BridgeError(
            f'Pad name "{wanted}" is ambiguous: {_pad_list(hits)}', 400, "ambiguous_pad"
        )
    raise BridgeError(
        f'No pad named "{wanted}". Available pads: {_pad_list(pads)}', 404, "pad_not_found"
    )


# ---------------------------------------------------------------------------
# Read-only formatting
# ---------------------------------------------------------------------------




def format_kit(kit: dict) -> str:
    dev = kit.get("device", {})
    lines = [
        f"Track [{kit.get('trackIndex')}] \"{kit.get('trackName')}\" — device \"{dev.get('name')}\" "
        f"preset \"{dev.get('preset')}\"" + ("" if dev.get("hasDrumPads") else " (NO DRUM PADS)"),
        "",
        "Pads (key == MIDI note; kit layout differs from General MIDI — use these names or keys):",
    ]
    pads = kit.get("pads", [])
    name_w = max([6] + [len(p["name"]) for p in pads])
    lines.append(f"  {'key':<4} {'name':<{name_w}} mute  solo  volume / displayed        pan / displayed")
    for p in pads:
        lines.append(
            f"  {p['key']:<4} {p['name']:<{name_w}} "
            f"{str(bool(p.get('mute'))).lower():<5} {str(bool(p.get('solo'))).lower():<5} "
            f"{float(p.get('volume', 0)):.3f} {str(p.get('volumeDisplayed', '')):<10} "
            f"{float(p.get('pan', 0)):.3f} {p.get('panDisplayed', '')}"
        )
    rc = kit.get("remoteControls", {})
    lines.append("")
    lines.append(
        f"Remote controls: page \"{rc.get('pageName')}\" "
        f"(index {rc.get('pageIndex')} of {max(0, int(rc.get('pageCount', 1)) - 1)}, {rc.get('pageCount')} page(s))"
    )
    for prm in rc.get("parameters", []):
        displayed = f" ({prm.get('displayed')})" if prm.get("displayed") else ""
        lines.append(f"  [{prm['index']}] {prm['name']}: {float(prm.get('value', 0)):.3f}{displayed}")
    return "\n".join(lines)


_canonical_ok = bitwig_core.canonical_ok


def bridge_health() -> dict:
    return _core_bridge_health()


def server_status() -> dict:
    """Canonical structured health/status wrapper for bitwig-mcp-core/v0."""
    return bitwig_core.server_status()


def get_session() -> str:
    return bitwig_core.get_session()


def get_project() -> dict:
    """Current opened Bitwig project and resolved project paths."""
    return bitwig_core.get_project()


def list_tracks() -> dict:
    """Canonical structured track list for bitwig-mcp-core/v0."""
    return bitwig_core.list_tracks()


def list_scenes() -> dict:
    """Canonical structured scene list for bitwig-mcp-core/v0."""
    return bitwig_core.list_scenes()


def launch_clip(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
) -> dict:
    """Canonical structured clip-launch wrapper for bitwig-mcp-core/v0."""
    return bitwig_core.launch_clip(
        slot, track_name, track_index, default_track=DEFAULT_TRACK
    )


def launch_scene(
    scene_index: int | None = None,
    scene_name: str | None = None,
) -> dict:
    return bitwig_core.launch_scene(scene_index=scene_index, scene_name=scene_name)


def read_clip(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    include_notes: bool = True,
    key_min: int | None = None,
    key_max: int | None = None,
    step_size: float = 0.0625,
) -> dict:
    return bitwig_core.read_clip(
        slot,
        track_name=track_name,
        track_index=track_index,
        include_notes=include_notes,
        key_min=key_min,
        key_max=key_max,
        step_size=step_size,
        default_track=DEFAULT_TRACK,
    )


def write_clip(
    slot: int,
    notes: list[dict],
    track_name: str | None = None,
    track_index: int | None = None,
    overwrite: bool = False,
    mode: str = "replace",
    name: str | None = None,
    length_beats: float | None = None,
) -> dict:
    return bitwig_core.write_clip(
        slot,
        notes,
        track_name=track_name,
        track_index=track_index,
        overwrite=overwrite,
        mode=mode,
        name=name,
        length_beats=length_beats,
        default_track=DEFAULT_TRACK,
    )


def list_devices(
    track_name: str | None = None,
    track_index: int | None = None,
    include_parameters: bool = False,
) -> dict:
    return bitwig_core.list_devices(
        track_name=track_name,
        track_index=track_index,
        include_parameters=include_parameters,
        default_track=DEFAULT_TRACK,
    )


def set_device_param(
    value: float,
    track_name: str | None = None,
    track_index: int | None = None,
    device_index: int | None = None,
    device_name: str | None = None,
    param_index: int | None = None,
    param_name: str | None = None,
    page_index: int | None = None,
    expected_current: float | None = None,
) -> dict:
    return bitwig_core.set_device_param(
        value,
        track_name=track_name,
        track_index=track_index,
        device_index=device_index,
        device_name=device_name,
        param_index=param_index,
        param_name=param_name,
        page_index=page_index,
        expected_current=expected_current,
        default_track=DEFAULT_TRACK,
    )


def assign_drum_machine(
    track_name: str | None = None,
    track_index: int | None = None,
    position: str = "end",
    device_index: int | None = None,
    device_name: str | None = None,
) -> dict:
    """Insert a Drum Machine device on an instrument track at the requested chain position."""
    pos = (position or "end").strip().lower()
    if pos not in ("start", "end", "before", "after", "replace"):
        raise BridgeError(
            "position must be start, end, before, after, or replace.", 400, "bad_request"
        )
    if device_index is not None:
        if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
            raise BridgeError("device_index must be a non-negative integer.", 400, "bad_request")
    if device_name is not None and not isinstance(device_name, str):
        raise BridgeError("device_name must be a string.", 400, "bad_request")
    if pos in ("before", "after", "replace") and device_index is None and not (
        device_name is not None and device_name.strip()
    ):
        raise BridgeError(
            "device_index or device_name is required when position is before, after, or replace.",
            400,
            "bad_request",
        )
    track, _ = resolve_track(track_name, track_index)
    body: dict = {"trackIndex": track["index"], "position": pos}
    if device_index is not None:
        body["deviceIndex"] = int(device_index)
    if device_name is not None and device_name.strip():
        body["deviceName"] = device_name.strip()
    res = bridge_request("POST", "/v1/track/drum-machine", body=body, timeout=30)
    track_out = res.get("track") or {
        "index": track["index"],
        "name": track["name"],
        "type": track.get("type", ""),
        "hasDrumPads": bool(res.get("device", {}).get("hasDrumPads", True)),
    }
    device = res.get("device") or {
        "index": res.get("deviceIndex"),
        "name": "Drum Machine",
        "preset": "",
        "hasDrumPads": True,
        "position": None,
    }
    return bitwig_core.canonical_ok(
        {
            "track": track_out,
            "device": device,
            "position": res.get("position", pos),
            "undoLabel": res.get("undoLabel"),
        },
        verification="verified" if device.get("index") is not None else "acknowledged",
    )


def load_sample_to_pad(
    sample_path: str,
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    overwrite: bool = False,
    expected_name: str | None = None,
) -> dict:
    """Load an audio file onto a Drum Machine pad via DrumPad.insertionPoint().insertFile()."""
    if sample_path is None or not str(sample_path).strip():
        raise BridgeError("sample_path is required.", 400, "bad_request")
    if pad_key is not None:
        if (
            isinstance(pad_key, bool)
            or not isinstance(pad_key, int)
            or pad_key < 0
            or pad_key > 127
        ):
            raise BridgeError("pad_key must be an integer 0..127.", 400, "bad_request")
    if pad_name is not None and not isinstance(pad_name, str):
        raise BridgeError("pad_name must be a string.", 400, "bad_request")
    if not isinstance(overwrite, bool):
        raise BridgeError("overwrite must be a boolean.", 400, "bad_request")
    if expected_name is not None and not isinstance(expected_name, str):
        raise BridgeError("expected_name must be a string.", 400, "bad_request")

    resolved_sample = resolve_audio_path(sample_path)
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
    kit_pads = kit.get("pads") or []
    used_keys = {int(p["key"]) for p in kit_pads if "key" in p}

    if pad_key is None:
        if pad_name is not None and pad_name.strip():
            resolved_key = int(resolve_pad(kit_pads, pad_name)["key"])
        else:
            free_keys = [
                k
                for k in list(range(36, 128)) + list(range(0, 36))
                if k not in used_keys
            ]
            if not free_keys:
                raise BridgeError(
                    "No free Drum Machine pad keys available.", 409, "no_free_pad"
                )
            resolved_key = free_keys[0]
    else:
        resolved_key = int(pad_key)

    body: dict = {
        "trackIndex": track["index"],
        "padKey": resolved_key,
        "samplePath": str(resolved_sample),
        "overwrite": bool(overwrite),
    }
    if expected_name is not None:
        body["expectedName"] = expected_name
    res = bridge_request("POST", "/v1/track/drum-pad/sample", body=body, timeout=30)
    verified = bool(res.get("verified", False))
    return bitwig_core.canonical_ok(
        {
            "track": {
                "index": track["index"],
                "name": track["name"],
                "type": track.get("type", ""),
            },
            "padKey": res.get("padKey", resolved_key),
            "pad": res.get("pad"),
            "samplePath": res.get("samplePath", str(resolved_sample)),
            "oldPadName": res.get("nameBefore"),
            "newPadName": res.get("nameAfter"),
            "sampleNameBefore": res.get("sampleNameBefore"),
            "sampleNameAfter": res.get("sampleNameAfter"),
            "padCreated": (not bool(res.get("padExistedBefore"))) and bool(res.get("padExistsAfter")),
            "overwrite": res.get("overwrite", overwrite),
            "devicesBefore": res.get("devicesBefore"),
            "devicesAfter": res.get("devicesAfter"),
            "warnings": res.get("warnings") or [],
            "undoLabel": res.get("undoLabel"),
        },
        verification="verified" if verified else "acknowledged",
    )


def inspect_drum_kit(track_name: str | None = None, track_index: int | None = None) -> str:
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
    return format_kit(kit)


# ---------------------------------------------------------------------------
# Parameter control
# ---------------------------------------------------------------------------

def set_drum_params(
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    mute: bool | None = None,
    solo: bool | None = None,
    volume: float | None = None,
    pan: float | None = None,
    pad_label: str | None = None,
    clear_pad_mutes: bool = False,
    clear_pad_solos: bool = False,
    param_index: int | None = None,
    param_name: str | None = None,
    value: float | None = None,
    page_index: int | None = None,
) -> str:
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    body: dict = {"trackIndex": track["index"]}

    if volume is not None and not (0 <= volume <= 1):
        raise BridgeError("volume must be normalized 0..1.", 400, "bad_request")
    if pan is not None and not (-1 <= pan <= 1):
        raise BridgeError("pan must be -1..1.", 400, "bad_request")
    if value is not None and not (0 <= value <= 1):
        raise BridgeError("value must be normalized 0..1.", 400, "bad_request")
    if pad_label is not None and (not isinstance(pad_label, str) or not pad_label.strip()):
        raise BridgeError("pad_label must be a non-empty string.", 400, "bad_request")
    if not isinstance(clear_pad_mutes, bool) or not isinstance(clear_pad_solos, bool):
        raise BridgeError("clear_pad_mutes and clear_pad_solos must be booleans.", 400, "bad_request")

    pad_touched = any(x is not None for x in (mute, solo, volume, pan, pad_label))
    if pad_touched:
        key = pad_key
        if key is None and pad_name is not None:
            kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
            key = resolve_pad(kit.get("pads", []), pad_name)["key"]
        if key is None:
            raise BridgeError(
                "pad_key or pad_name is required when changing mute/solo/volume/pan.",
                400,
                "bad_request",
            )
        body["padKey"] = int(key)
        if mute is not None:
            body["mute"] = bool(mute)
        if solo is not None:
            body["solo"] = bool(solo)
        if volume is not None:
            body["volume"] = float(volume)
        if pan is not None:
            body["pan"] = float(pan)
        if pad_label is not None:
            body["padLabel"] = pad_label

    if clear_pad_mutes:
        body["clearPadMutes"] = True
    if clear_pad_solos:
        body["clearPadSolos"] = True

    p_index = param_index
    if p_index is None and param_name is not None:
        kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
        rc = kit.get("remoteControls", {})
        if page_index is None or page_index == rc.get("pageIndex"):
            params = rc.get("parameters", [])
            lower = param_name.lower()
            hits = [p for p in params if p["name"].lower() == lower]
            if not hits:
                hits = [p for p in params if lower in p["name"].lower()]
            if len(hits) == 1:
                p_index = hits[0]["index"]
            elif not hits:
                raise BridgeError(
                    f'No remote control named "{param_name}" on page "{rc.get("pageName")}". '
                    "Available: " + ", ".join(f"{p['index']}:{p['name']}" for p in params),
                    404,
                    "param_not_found",
                )
            else:
                raise BridgeError(
                    f'Remote control "{param_name}" is ambiguous: '
                    + ", ".join(f"{p['index']}:{p['name']}" for p in hits),
                    400,
                    "ambiguous_param",
                )
        else:
            body["paramName"] = param_name
    if p_index is not None:
        body["paramIndex"] = int(p_index)
    if page_index is not None:
        body["pageIndex"] = int(page_index)
    remote_touched = p_index is not None or "paramName" in body
    if remote_touched and value is not None:
        body["value"] = float(value)

    if not pad_touched and not remote_touched and not clear_pad_mutes and not clear_pad_solos:
        raise BridgeError(
            "Nothing to change: provide pad mute/solo/volume/pan/pad_label, clear_pad_mutes/clear_pad_solos, and/or param_index/param_name (optionally value).",
            400,
            "bad_request",
        )

    res = bridge_request("POST", "/v1/params", body=body, timeout=20)
    lines = [f'Updated "{track["name"]}".']
    pad = res.get("pad")
    if pad:
        lines.append(
            f"Pad {pad['key']} \"{pad['name']}\": mute={str(bool(pad.get('mute'))).lower()} "
            f"solo={str(bool(pad.get('solo'))).lower()} volume={float(pad.get('volume', 0)):.3f} "
            f"{pad.get('volumeDisplayed', '')} pan={float(pad.get('pan', 0)):.3f} {pad.get('panDisplayed', '')}"
        )
    cleared = res.get("cleared") or {}
    if cleared.get("mutes") or cleared.get("solos"):
        parts = []
        if cleared.get("mutes"):
            parts.append("mutes")
        if cleared.get("solos"):
            parts.append("solos")
        lines.append("Cleared pad " + " and ".join(parts) + ".")
    remote = res.get("remote")
    if remote:
        prm = remote.get("param", remote)
        lines.append(
            f"Remote \"{remote.get('pageName')}\" [{prm.get('index')}] {prm.get('name')}: "
            f"{float(prm.get('value', 0)):.3f} {prm.get('displayed', '')}".rstrip()
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Grid I/O + ASCII helpers
# ---------------------------------------------------------------------------

def velocity_from_char(ch: str) -> float | None:
    if ch in ".-_ ":
        return None
    if ch == "X":
        return 1.0
    if ch == "x":
        return 0.8
    if ch == "o":
        return 0.6
    if ch == "g":
        return 0.3
    if "1" <= ch <= "9":
        return int(ch) / 9.0
    raise BridgeError(
        f'Unknown grid character "{ch}". Use \'.\' \'-\' rest, \'X\' accent, \'x\' hit, \'o\' medium, \'g\' ghost, or digits 1-9.',
        400,
        "bad_grid_char",
    )


def char_from_velocity(v: float) -> str:
    if v >= 0.9:
        return "X"
    if v >= 0.65:
        return "x"
    if v >= 0.4:
        return "o"
    return "g"


def parse_grid(grid: dict[str, str], pads: list[dict], step_beats: float) -> tuple[list[dict], int]:
    hits: list[dict] = []
    grid_steps = 0
    for pad_ref, row in grid.items():
        if not isinstance(row, str):
            raise BridgeError(f'grid["{pad_ref}"] must be a string of step characters.', 400, "bad_grid")
        pad = resolve_pad(pads, pad_ref)
        grid_steps = max(grid_steps, len(row))
        for i, ch in enumerate(row):
            if ch in " |":
                continue
            vel = velocity_from_char(ch)
            if vel is None:
                continue
            hits.append(
                {
                    "key": pad["key"],
                    "step": float(i),
                    "velocity": vel,
                    "durationBeats": step_beats,
                }
            )
    return hits, grid_steps


def parse_hits(hit_inputs: list[dict], pads: list[dict], step_beats: float) -> list[dict]:
    hits: list[dict] = []
    for i, h in enumerate(hit_inputs):
        if h.get("key") is not None:
            key = resolve_pad(pads, h["key"])["key"]
        elif h.get("pad") is not None or h.get("pad_name") is not None or h.get("padName") is not None:
            key = resolve_pad(pads, h.get("pad") or h.get("pad_name") or h.get("padName"))["key"]
        else:
            raise BridgeError(f"hits[{i}]: provide pad/pad_name or key.", 400, "bad_hit")

        if h.get("step") is not None:
            step = float(h["step"])
        elif h.get("start_beats") is not None or h.get("startBeats") is not None or h.get("beat") is not None:
            b = h.get("start_beats", h.get("startBeats", h.get("beat")))
            step = float(b) / step_beats
        else:
            raise BridgeError(f"hits[{i}]: provide step or beat/start_beats.", 400, "bad_hit")
        if not (step >= 0):
            raise BridgeError(f"hits[{i}]: step must be >= 0.", 400, "bad_hit")

        velocity = h.get("velocity", 0.8)
        velocity = float(velocity)
        if velocity > 1 and velocity <= 127:
            velocity = velocity / 127.0
        if not (velocity > 0):
            raise BridgeError(f"hits[{i}]: velocity must be > 0.", 400, "bad_hit")
        velocity = min(1.0, velocity)
        chance = h.get("chance")
        if chance is not None and not (0 <= float(chance) <= 1):
            raise BridgeError(f"hits[{i}]: chance must be 0..1.", 400, "bad_hit")
        duration = h.get("duration_beats", h.get("durationBeats", h.get("duration")))
        hits.append(
            {
                "key": int(key),
                "step": step,
                "velocity": velocity,
                "durationBeats": float(duration) if duration is not None else step_beats,
                "chance": float(chance) if chance is not None else None,
                "muted": bool(h.get("muted", False)),
            }
        )
    return hits


def _render_ascii_grid(info: dict, labels: dict[int, str], step_size: float, steps: int) -> str:
    if not info.get("exists"):
        return "(clip is empty)"
    notes = info.get("notes", [])
    if not notes:
        return "(clip has no notes)"
    max_x = max(n["x"] for n in notes)
    total_steps = max(1, steps or max_x + 1)
    by_key: dict[int, list[dict]] = {}
    for n in notes:
        by_key.setdefault(n["y"], []).append(n)
    keys = sorted(by_key)
    names = [labels.get(k, f"Key {k}") for k in keys]
    label_w = max([6] + [len(x) for x in names])
    ruler1 = " " * (label_w + 2) + "".join(
        str((i // 10) % 10) if i % 10 == 0 else " " for i in range(total_steps)
    )
    ruler2 = " " * (label_w + 2) + "".join(str(i % 10) for i in range(total_steps))
    rows = []
    for key, name in zip(keys, names):
        chars = ["."] * total_steps
        for n in by_key[key]:
            if n["x"] < total_steps:
                chars[n["x"]] = char_from_velocity(float(n["velocity"]))
        rows.append(f"{name:<{label_w}}  {''.join(chars)}")
    clip_name = f'"{info.get("name")}"' if info.get("name") else "(unnamed)"
    header = [
        f'Track: {info.get("trackName")} | slot: {info.get("slot")} | clip: {clip_name} | '
        f'loop {info.get("loopLength", "?")} beats | step {step_size} beats',
        ruler1,
        ruler2,
        *rows,
    ]
    return "\n".join(header)


def _probe_clip(track_index: int, slot: int, step_size: float = 0.25) -> dict:
    return bridge_request(
        "GET",
        "/v1/clip/grid",
        query={
            "trackIndex": track_index,
            "slot": slot,
            "stepSize": step_size,
            "steps": 1,
            "keyMin": 0,
            "keyMax": 0,
        },
        timeout=20,
    )


def read_drum_pattern(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    step_size: float = 0.25,
    steps: int | None = None,
    key_min: int | None = None,
    key_max: int | None = None,
    include_notes: bool = False,
) -> str:
    track, _ = resolve_track(track_name, track_index)
    kit = None
    labels: dict[int, str] = {}
    if track.get("hasDrumPads"):
        try:
            kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
            pads = kit.get("pads", [])
            labels = {p["key"]: p["name"] for p in pads}
            if pads:
                if key_min is None:
                    key_min = min(p["key"] for p in pads)
                if key_max is None:
                    key_max = max(p["key"] for p in pads)
        except Exception:
            pass
    key_min = 0 if key_min is None else key_min
    key_max = 127 if key_max is None else key_max
    query = {
        "trackIndex": track["index"],
        "slot": slot,
        "stepSize": step_size,
        "keyMin": key_min,
        "keyMax": key_max,
    }
    if steps is not None:
        query["steps"] = steps
    info = bridge_request("GET", "/v1/clip/grid", query=query, timeout=25)
    if not info.get("exists"):
        return f'Clip slot {slot} on "{track["name"]}" is empty.'
    default_steps = math.ceil(info.get("loopLength", 4) / step_size) if step_size > 0 else 16
    ascii_grid = _render_ascii_grid(info, labels, step_size, steps or default_steps)
    lines = [
        ascii_grid,
        "",
        f"Notes: {info.get('noteCount', len(info.get('notes', [])))} | "
        f"loopStart={info.get('loopStart')} loopLength={info.get('loopLength')} "
        f"playStart={info.get('playStart')} playStop={info.get('playStop')} "
        f"loopEnabled={info.get('loopEnabled')}",
    ]
    if include_notes:
        lines += ["", json.dumps(info.get("notes", []))]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------

def _capture_snapshot(track: dict, slot: int) -> dict | None:
    if not track.get("hasDrumPads"):
        return None
    kit_keys: list[int] = []
    try:
        kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
        kit_keys = [p["key"] for p in kit.get("pads", [])]
    except Exception:
        pass
    key_min = min(kit_keys) if kit_keys else 0
    key_max = max(kit_keys) if kit_keys else 127
    probe = bridge_request(
        "GET",
        "/v1/clip/grid",
        query={
            "trackIndex": track["index"],
            "slot": slot,
            "stepSize": SNAPSHOT_STEP_SIZE,
            "steps": 1,
            "keyMin": 0,
            "keyMax": 0,
        },
        timeout=20,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-") + f"{int(time.time() * 1000) % 1000:03d}Z"
    rand = f"{random.randrange(36**4):04x}"
    snap_id = f"{stamp}-{_slug(track['name'])[:24] or 'track'}-slot{slot}-{rand}"
    created = _now_iso()
    if not probe.get("exists"):
        snap = {
            "schemaVersion": 1,
            "id": snap_id,
            "createdAt": created,
            "trackIndex": track["index"],
            "trackName": track["name"],
            "slot": slot,
            "existed": False,
            "stepSize": SNAPSHOT_STEP_SIZE,
            "keyMin": key_min,
            "keyMax": key_max,
            "loopLengthBeats": 0,
            "clip": None,
            "notes": [],
        }
        _save_snapshot(snap)
        return _snapshot_meta(snap)

    loop_length = float(probe.get("loopLength", 4) or 4)
    scan_steps = min(MAX_SNAPSHOT_STEPS, max(1, math.ceil(loop_length / SNAPSHOT_STEP_SIZE)))
    full = bridge_request(
        "GET",
        "/v1/clip/grid",
        query={
            "trackIndex": track["index"],
            "slot": slot,
            "stepSize": SNAPSHOT_STEP_SIZE,
            "steps": scan_steps,
            "keyMin": key_min,
            "keyMax": key_max,
        },
        timeout=30,
    )
    clip_name = full.get("name") or ""
    snap = {
        "schemaVersion": 1,
        "id": snap_id,
        "createdAt": created,
        "trackIndex": track["index"],
        "trackName": track["name"],
        "slot": slot,
        "existed": True,
        "stepSize": SNAPSHOT_STEP_SIZE,
        "keyMin": key_min,
        "keyMax": key_max,
        "loopLengthBeats": math.ceil(float(full.get("loopLength", loop_length) or loop_length)),
        "clip": {
            "name": clip_name,
            "loopStart": full.get("loopStart"),
            "loopLength": full.get("loopLength"),
            "playStart": full.get("playStart"),
            "playStop": full.get("playStop"),
            "loopEnabled": full.get("loopEnabled"),
        },
        "notes": full.get("notes", []),
        "sourceFile": _lookup_clip_source(track["index"], slot, clip_name),
    }
    _save_snapshot(snap)
    return _snapshot_meta(snap)


def _snapshot_meta(snap: dict) -> dict:
    return {
        "id": snap["id"],
        "createdAt": snap["createdAt"],
        "trackIndex": snap["trackIndex"],
        "trackName": snap["trackName"],
        "slot": snap["slot"],
        "existed": snap["existed"],
        "noteCount": len(snap.get("notes", [])),
        "clipName": (snap.get("clip") or {}).get("name") or "",
        "sourceFile": snap.get("sourceFile"),
    }


def _save_snapshot(snap: dict) -> None:
    _ensure_dirs()
    (SNAPSHOT_DIR / f"{snap['id']}.json").write_text(json.dumps(snap, indent=2), encoding="utf-8")


def safe_snapshot(track: dict, slot: int) -> dict | None:
    try:
        return _capture_snapshot(track, slot)
    except Exception:
        return None


def load_snapshot(snapshot_id: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", snapshot_id or ""):
        raise BridgeError("Invalid snapshot id.", 400, "bad_snapshot_id")
    path = SNAPSHOT_DIR / f"{snapshot_id}.json"
    if not path.is_file():
        raise BridgeError(f'Snapshot "{snapshot_id}" not found.', 404, "snapshot_not_found")
    return json.loads(path.read_text(encoding="utf-8"))


def list_snapshots(track_name: str | None = None, slot: int | None = None, limit: int = 10) -> list[dict]:
    _ensure_dirs()
    out = []
    for p in SNAPSHOT_DIR.glob("*.json"):
        try:
            snap = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if slot is not None and snap.get("slot") != slot:
            continue
        if track_name is not None and str(snap.get("trackName", "")).lower() != track_name.lower():
            continue
        out.append(_snapshot_meta(snap))
    out.sort(key=lambda s: s["createdAt"], reverse=True)
    return out[:limit]


def _restore_clip_container(track_index: int, slot: int, clip: dict | None) -> dict | None:
    """Apply stored clip-container fields through the public-API endpoint."""
    if not clip:
        return None
    body: dict = {"trackIndex": track_index, "slot": slot}
    for key in ("loopStart", "loopLength", "playStart", "playStop", "loopEnabled", "name"):
        value = clip.get(key)
        if value is not None:
            body[key] = value
    if len(body) == 2:
        return None
    try:
        return bridge_request("POST", "/v1/clip/properties", body=body, timeout=20)
    except Exception as e:
        return {"ok": False, "message": str(e)}


def restore_snapshot(snapshot_id: str) -> str:
    snap = load_snapshot(snapshot_id)
    track, _ = resolve_track(track_index=snap["trackIndex"])
    slot = snap["slot"]
    if not snap.get("existed"):
        res = _delete_clip_raw(track, slot)
        return (
            f'Restored snapshot {snap["id"]}: slot {slot} on "{track["name"]}" was empty before, '
            f"so the clip was deleted (deleted={str(bool(res.get('deleted'))).lower()})."
        )
    source = snap.get("sourceFile")
    if source and Path(source).is_file():
        try:
            res = bridge_request(
                "POST",
                "/v1/clip/import",
                body={
                    "trackIndex": snap["trackIndex"],
                    "slot": slot,
                    "path": source,
                    "overwrite": True,
                },
                timeout=35,
            )
            record_clip_source(
                snap["trackIndex"],
                slot,
                source,
                res.get("name") or (snap.get("clip") or {}).get("name") or "",
                res.get("loopLength"),
            )
            container = _restore_clip_container(snap["trackIndex"], slot, snap.get("clip"))
            extra = ""
            if container and container.get("ok"):
                extra = (
                    f' Container restored (loopStart={container.get("loopStart")}, '
                    f'loopLength={container.get("loopLength")}, '
                    f'playStart={container.get("playStart")}, '
                    f'playStop={container.get("playStop")}, '
                    f'loopEnabled={container.get("loopEnabled")}, '
                    f'name="{container.get("name", "")}").'
                )
            elif container and not container.get("ok"):
                extra = f' Container restore failed: {container.get("message")}'
            return (
                f'Restored snapshot {snap["id"]} by re-importing {source} into "{track["name"]}" '
                f'slot {slot} (clip "{res.get("name", "")}", loopLength={res.get("loopLength")}).'
                + extra
            )
        except Exception:
            pass

    notes = []
    for n in snap.get("notes", []):
        note = {
            "x": n["x"],
            "y": n["y"],
            "velocity": n["velocity"],
            "duration": n["duration"],
        }
        if n.get("chance") is not None:
            note["chance"] = n["chance"]
        if n.get("repeat") is not None:
            note["repeatCount"] = n["repeat"]
        rec = n.get("recurrence")
        if rec:
            note["recurrenceLength"] = rec["length"]
            note["recurrenceMask"] = rec["mask"]
        if n.get("occurrence") is not None:
            note["occurrence"] = n["occurrence"]
        if n.get("muted"):
            note["muted"] = True
        notes.append(note)
    res = bridge_request(
        "POST",
        "/v1/clip/grid",
        body={
            "trackIndex": snap["trackIndex"],
            "slot": slot,
            "overwrite": True,
            "mode": "replace",
            "stepSize": snap["stepSize"],
            "lengthBeats": max(1, math.ceil(snap.get("loopLengthBeats", 4))),
            "notes": notes,
        },
        timeout=25,
    )
    clear_clip_source(snap["trackIndex"], slot)
    container = _restore_clip_container(snap["trackIndex"], slot, snap.get("clip"))
    loop = (res.get("clip") or {}).get("loopLength", snap.get("loopLengthBeats"))
    extra = ""
    if container and container.get("ok"):
        loop = container.get("loopLength", loop)
        extra = (
            f' Container restored (name="{container.get("name", "")}", '
            f'loopStart={container.get("loopStart")}, playStart={container.get("playStart")}, '
            f'playStop={container.get("playStop")}, loopEnabled={container.get("loopEnabled")}).'
        )
    elif container and not container.get("ok"):
        extra = f' Container restore failed: {container.get("message")}'
    return (
        f'Restored snapshot {snap["id"]} into "{track["name"]}" slot {slot} via step grid '
        f"({len(notes)} notes at {snap['stepSize']} beats/step, loop {loop} beats)."
        + extra
    )


# ---------------------------------------------------------------------------
# Writes / imports / deletes / transport
# ---------------------------------------------------------------------------

def _unique_clip_name(base: str, existing_name: str | None) -> str:
    if not existing_name or base != existing_name:
        return base
    return f"{base} ({datetime.now().strftime('%H:%M:%S')})"


def _safe_abs_file(path: str) -> str:
    return str(resolve_audio_path(path))


def import_clip(
    slot: int,
    path: str,
    track_name: str | None = None,
    track_index: int | None = None,
    overwrite: bool = False,
) -> dict:
    track, _ = resolve_track(track_name, track_index)
    probe = _probe_clip(track["index"], slot)
    if probe.get("exists") and not overwrite:
        name = f' "{probe.get("name")}"' if probe.get("name") else ""
        raise BridgeError(
            f'Slot {slot} on "{track["name"]}" already contains a clip{name}; '
            "set overwrite=true to replace it (a snapshot is saved first).",
            409,
            "slot_occupied",
        )
    snapshot = safe_snapshot(track, slot) if overwrite and probe.get("exists") else None
    abs_path = _safe_abs_file(path)
    res = bridge_request(
        "POST",
        "/v1/clip/import",
        body={
            "trackIndex": track["index"],
            "slot": slot,
            "path": abs_path,
            "overwrite": bool(overwrite),
        },
        timeout=35,
    )
    record_clip_source(
        track["index"], slot, abs_path, res.get("name") or "", res.get("loopLength")
    )
    return {
        "ok": True,
        "track": {"index": track["index"], "name": track["name"]},
        "slot": slot,
        "file": abs_path,
        "name": res.get("name", ""),
        "exists": res.get("exists"),
        "loopLength": res.get("loopLength"),
        "playStop": res.get("playStop"),
        "settled": res.get("settled"),
        "snapshotId": snapshot["id"] if snapshot else None,
    }


def _delete_clip_raw(track: dict, slot: int) -> dict:
    return bridge_request(
        "DELETE",
        "/v1/clip",
        query={"trackIndex": track["index"], "slot": slot},
        timeout=15,
    )


def delete_clip(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
) -> dict:
    track, _ = resolve_track(track_name, track_index)
    snapshot = safe_snapshot(track, slot)
    res = _delete_clip_raw(track, slot)
    clear_clip_source(track["index"], slot)
    return {
        "ok": True,
        "track": {"index": track["index"], "name": track["name"]},
        "slot": slot,
        "existedBefore": res.get("existedBefore"),
        "deleted": res.get("deleted"),
        "snapshotId": snapshot["id"] if snapshot else None,
    }


transport = bitwig_core.transport


def _print_preflight(session: dict, target_index: int, stop_other_launcher_tracks: bool) -> tuple[dict, list[str]]:
    """Guard against collateral Arranger recording on other tracks."""
    stopped_tracks: list[str] = []
    armed_other = [
        t for t in session.get("tracks", [])
        if t.get("armed") and t.get("index") != target_index
    ]
    if armed_other:
        names = ", ".join(f"[{t['index']}] {t['name']}" for t in armed_other)
        raise BridgeError(
            f"Refusing to print: other record-armed track(s): {names}. Disarm them in Bitwig first.",
            409,
            "other_tracks_armed",
        )

    def other_launcher_clips(sess: dict) -> list[dict]:
        return [
            s for s in sess.get("occupiedSlots", [])
            if s.get("trackIndex") != target_index and (s.get("playing") or s.get("queued"))
        ]

    others = other_launcher_clips(session)
    if others:
        if not stop_other_launcher_tracks:
            names = ", ".join(
                f"[{s['trackIndex']}] {s['trackName']} slot {s['slot']}" for s in others
            )
            raise BridgeError(
                f"Refusing to print: other Launcher clips are playing/queued: {names}. "
                "Stop them in Bitwig or pass stop_other_launcher_tracks=true.",
                409,
                "other_launcher_playing",
            )
        for idx in sorted({int(s["trackIndex"]) for s in others}):
            transport("returnToArrangement", track_index=idx)
            stopped_tracks.append(f"[{idx}]")
        session = bridge_request("GET", "/v1/session", timeout=10)
        remaining = other_launcher_clips(session)
        if remaining:
            names = ", ".join(
                f"[{s['trackIndex']}] {s['trackName']} slot {s['slot']}" for s in remaining
            )
            raise BridgeError(
                f"Refusing to print: other Launcher clips still active after stopping: {names}.",
                409,
                "other_launcher_playing",
            )
    return session, stopped_tracks


def print_slot_to_arrangement(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    start_beats: float = 0.0,
    end_beats: float | None = None,
    timeout_sec: float | None = None,
    poll_interval_sec: float = 0.1,
    stop_margin_beats: float = 0.03,
    stop_lead_sec: float = 0.2,
    stop_other_launcher_tracks: bool = False,
    mode: str = "auto",
    replace_overlapping: bool = False,
    name: str | None = None,
) -> dict:
    """Print a Launcher clip onto its track's Arrangement.

    mode='offline' writes a notes clip directly through Bitwig's 5.2 document/project API:
    no transport playback, no Arranger Record; notes are copied/repeated across
    start_beats..end_beats and the write runs in one Bitwig Undo transaction. It supports
    notes clips only (Bitwig 5.2 SHA-gated reflection).

    mode='realtime' preserves the original Arranger Record path: preflight -> stop ->
    setPosition -> arrangerRecord(true) -> launchClip -> play if needed -> poll tightly
    to end_beats - effective margin -> stop -> arrangerRecord(false) ->
    returnToArrangement(track). Cleanup always runs.

    mode='auto' (default) tries offline first and falls back to realtime only when the
    slot is not a notes clip or the 5.2 reflection gate is unavailable. Overlap errors
    are returned rather than silently falling back. Pass replace_overlapping=True to let
    offline print clear Arrangement clips overlapping the target range.

    The realtime effective stop margin is max(stop_margin_beats, stop_lead_sec * tempo / 60):
    stop_lead_sec compensates for Bitwig control-surface/HTTP stop latency so a looping
    clip does not wrap one extra hit past the bar line."""
    if mode not in ("auto", "offline", "realtime"):
        raise BridgeError("mode must be auto, offline, or realtime", 400, "bad_request")
    if not math.isfinite(float(start_beats)) or float(start_beats) < 0:
        raise BridgeError("start_beats must be >= 0", 400, "bad_request")
    if slot is None or int(slot) < 0:
        raise BridgeError("slot >= 0 is required", 400, "bad_request")
    if not math.isfinite(float(stop_margin_beats)) or float(stop_margin_beats) < 0:
        raise BridgeError("stop_margin_beats must be >= 0", 400, "bad_request")
    if not math.isfinite(float(stop_lead_sec)) or float(stop_lead_sec) < 0:
        raise BridgeError("stop_lead_sec must be >= 0", 400, "bad_request")
    track, session = resolve_track(track_name, track_index)
    probe = _probe_clip(track["index"], int(slot))
    if not probe.get("exists"):
        raise BridgeError(
            f'Slot {slot} on "{track["name"]}" has no clip to print.', 404, "no_clip"
        )
    loop_len = float(probe.get("loopLength") or 4.0)
    start = float(start_beats)
    end = float(end_beats) if end_beats is not None else start + loop_len
    if not (end > start):
        raise BridgeError("end_beats must be greater than start_beats", 400, "bad_request")
    tempo = float(session.get("transport", {}).get("tempo", 120.0) or 120.0)

    offline_attempt_error: BridgeError | None = None
    if mode in ("auto", "offline"):
        body = {
            "trackIndex": track["index"],
            "slot": int(slot),
            "startBeats": start,
            "endBeats": end,
            "apply": True,
            "replaceOverlapping": bool(replace_overlapping),
        }
        if name:
            body["name"] = name
        try:
            res = bridge_request(
                "POST", "/v1/5.2/arranger/clip/print", body=body, timeout=60.0
            )
        except BridgeError as e:
            if mode == "offline" or e.code not in ("not_notes_clip", "reflection_unavailable"):
                raise
            offline_attempt_error = e
        else:
            res["ok"] = bool(res.get("ok", True))
            res["mode"] = "offline"
            res["track"] = {"index": track["index"], "name": track["name"]}
            res["slot"] = int(slot)
            res["startBeats"] = start
            res["endBeats"] = end
            res["durationBeats"] = round(end - start, 4)
            res["tempo"] = tempo
            return res

    session, stopped_other_tracks = _print_preflight(
        session, track["index"], bool(stop_other_launcher_tracks)
    )
    lead_beats = float(stop_lead_sec) * tempo / 60.0
    effective_margin = max(float(stop_margin_beats), lead_beats)
    stop_at = end - effective_margin
    if stop_at <= start:
        raise BridgeError(
            f"stop margin ({effective_margin:.4f} beats: max(stop_margin_beats={stop_margin_beats}, "
            f"stop_lead_sec={stop_lead_sec} at {tempo:.2f} BPM)) leaves no capture range in ({start}, {end})",
            400,
            "bad_request",
        )
    duration_sec = (end - start) * 60.0 / tempo
    if timeout_sec is None:
        timeout_sec = max(10.0, duration_sec * 1.5 + 5.0)
    if not (timeout_sec > 0):
        raise BridgeError("timeout_sec must be > 0", 400, "bad_request")

    actions: list[str] = []
    cleanup_errors: list[str] = []
    timed_out = False
    last_pos = 0.0
    play_error: str | None = None
    try:
        transport("stop")
        actions.append("stop")
        transport("setPosition", beats=start)
        actions.append(f"setPosition({start})")
        transport("arrangerRecord", enabled=True)
        actions.append("arrangerRecord(true)")
        launch_res = transport("launchClip", track_index=track["index"], slot=int(slot))
        actions.append(f"launchClip(track {track['index']}, slot {slot})")
        # In Bitwig 5.2 launching a launcher clip from stopped transport starts
        # playback itself; only issue play() if the transport is still stopped.
        if not bool((launch_res.get("transport") or {}).get("playing")):
            transport("play")
            actions.append("play")
        else:
            actions.append("play(skipped)")
        deadline = time.monotonic() + float(timeout_sec)
        while True:
            tr = bridge_request("GET", "/v1/health", timeout=5).get("transport", {})
            last_pos = float(tr.get("positionBeats", 0.0) or 0.0)
            if last_pos >= stop_at - 1e-6:
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break
            remaining_sec = max(0.0, (stop_at - last_pos) * 60.0 / tempo)
            if remaining_sec <= 0.25:
                sleep_s = clamp(remaining_sec * 0.4, 0.003, 0.01)
            else:
                sleep_s = min(max(0.01, float(poll_interval_sec)), max(0.01, remaining_sec * 0.25))
            if remaining_sec > 0.003:
                time.sleep(sleep_s)
    except Exception as e:
        play_error = f"{type(e).__name__}: {e}"
    finally:
        for act, kw in (
            ("stop", {}),
            ("arrangerRecord", {"enabled": False}),
            ("returnToArrangement", {"track_index": track["index"]}),
        ):
            try:
                transport(act, **kw)
                actions.append(act + ("(false)" if act == "arrangerRecord" else ""))
            except Exception as e:
                cleanup_errors.append(f"{act}: {type(e).__name__}: {e}")
    try:
        final_transport = bridge_request("GET", "/v1/health", timeout=5).get("transport", {})
    except Exception:
        final_transport = {}
    ok = play_error is None and not timed_out and not cleanup_errors
    result = {
        "ok": ok,
        "mode": "realtime",
        "track": {"index": track["index"], "name": track["name"]},
        "slot": int(slot),
        "startBeats": start,
        "endBeats": end,
        "stopMarginBeats": float(stop_margin_beats),
        "stopLeadSec": float(stop_lead_sec),
        "stopLeadBeats": round(lead_beats, 4),
        "stopEffectiveMarginBeats": round(effective_margin, 4),
        "stopTargetBeats": round(stop_at, 4),
        "durationBeats": round(end - start, 4),
        "tempo": tempo,
        "expectedDurationSec": round(duration_sec, 2),
        "preflight": {
            "stoppedOtherLauncherTracks": stopped_other_tracks,
            "targetArmed": any(
                t.get("index") == track["index"] and t.get("armed")
                for t in session.get("tracks", [])
            ),
        },
        "actions": actions,
        "timedOut": timed_out,
        "lastPositionBeats": round(last_pos, 4),
        "cleanupErrors": cleanup_errors,
        "finalTransport": final_transport,
    }
    if offline_attempt_error is not None:
        result["offlineFallback"] = {
            "code": offline_attempt_error.code,
            "message": str(offline_attempt_error),
        }
    if play_error:
        result["error"] = play_error
    elif timed_out:
        result["error"] = "timed_out"
        result["message"] = f"Playhead did not reach {end} beats within {timeout_sec:.1f}s (last {last_pos:.3f})."
    return result


def write_drum_pattern(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    overwrite: bool = False,
    mode: str = "replace",
    step_beats: float = 0.25,
    length_beats: float | None = None,
    grid: dict[str, str] | None = None,
    hits: list[dict] | None = None,
    name: str | None = None,
    swing: float = 0.0,
    humanize: float = 0.0,
    timing_jitter_ms: float | None = None,
    velocity_jitter: float | None = None,
    seed: int | None = None,
    sync: str = "auto",
) -> dict:
    if not grid and not hits:
        raise BridgeError("Provide grid (pad name -> step string) or a non-empty hits array.", 400, "bad_request")
    track, session = resolve_track(track_name, track_index, require_drum_pads=True)
    kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
    pads = kit.get("pads", [])

    all_hits: list[dict] = []
    grid_steps = 0
    if grid:
        parsed, grid_steps = parse_grid(grid, pads, step_beats)
        all_hits.extend(parsed)
    if hits:
        all_hits.extend(parse_hits(hits, pads, step_beats))
    if not all_hits:
        raise BridgeError(
            "The pattern contains no hits. Use delete_clip to remove a clip or include at least one hit.",
            400,
            "empty_pattern",
        )

    mode_l = (mode or "replace").lower()
    if mode_l not in ("replace", "merge"):
        raise BridgeError('mode must be "replace" or "merge"', 400, "bad_request")
    if not (step_beats > 0):
        raise BridgeError("step_beats must be > 0", 400, "bad_request")

    swing_f = float(swing or 0.0)
    human = float(humanize or 0.0)
    timing_ms = timing_jitter_ms if timing_jitter_ms is not None else (human * 10.0 if human > 0 else 0.0)
    vel_jitter = velocity_jitter if velocity_jitter is not None else (human * 0.12 if human > 0 else 0.0)
    has_micro = swing_f > 0 or timing_ms > 0 or vel_jitter > 0

    sync_m = (sync or "auto").lower()
    if sync_m not in ("auto", "grid", "import"):
        raise BridgeError('sync must be "auto", "grid" or "import"', 400, "bad_request")
    use_import = sync_m == "import" or (sync_m == "auto" and (bool(name) or has_micro))
    if use_import and mode_l == "merge":
        raise BridgeError(
            'mode:"merge" is only supported with grid sync. Use mode:"replace" or omit name/swing/humanize.',
            400,
            "bad_request",
        )
    if not use_import:
        for h in all_hits:
            if abs(h["step"] - round(h["step"])) > 1e-6:
                raise BridgeError(
                    "Hits contain fractional step positions (micro-timing). Use sync:'import' "
                    "(or add swing/humanize) so the pattern is written via .bwmcp with off-grid timing.",
                    400,
                    "fractional_step",
                )

    if length_beats is not None:
        length = float(length_beats)
    elif grid_steps > 0:
        length = max(step_beats, grid_steps * step_beats)
    else:
        max_end = max(h["step"] * step_beats + h.get("durationBeats", step_beats) for h in all_hits)
        length = max(4.0, math.ceil(max_end))
    if length <= 0:
        raise BridgeError("length_beats must be > 0", 400, "bad_request")

    probe = _probe_clip(track["index"], slot, step_beats)
    if probe.get("exists") and not overwrite:
        nm = f' "{probe.get("name")}"' if probe.get("name") else ""
        raise BridgeError(
            f'Slot {slot} on "{track["name"]}" already contains a clip{nm}; set overwrite=true to replace it (a snapshot is saved first).',
            409,
            "slot_occupied",
        )
    snapshot = safe_snapshot(track, slot)
    snap_id = snapshot["id"] if snapshot else None

    if not use_import:
        notes = []
        for h in all_hits:
            note = {
                "x": int(round(h["step"])),
                "y": int(h["key"]),
                "velocity": float(h["velocity"]),
                "duration": float(h.get("durationBeats") or step_beats),
            }
            if h.get("chance") is not None:
                note["chance"] = float(h["chance"])
            if h.get("muted"):
                note["muted"] = True
            notes.append(note)
        res = bridge_request(
            "POST",
            "/v1/clip/grid",
            body={
                "trackIndex": track["index"],
                "slot": slot,
                "overwrite": bool(overwrite),
                "mode": mode_l,
                "stepSize": step_beats,
                "lengthBeats": max(1, math.ceil(length)),
                "notes": notes,
            },
            timeout=25,
        )
        clear_clip_source(track["index"], slot)
        return {
            "ok": True,
            "sync": "grid",
            "track": {"index": track["index"], "name": track["name"]},
            "slot": slot,
            "mode": mode_l,
            "stepBeats": step_beats,
            "notesWritten": len(notes),
            "writeVerified": res.get("writeVerified"),
            "clip": res.get("clip"),
            "snapshotId": snap_id,
            "note": "Grid writes are NOT in Bitwig's Undo stack; use restore_snapshot(snapshot_id) to revert.",
        }

    # Import path: .bwmcp notes preserves micro-timing and is undoable in Bitwig.
    tempo = float(session.get("transport", {}).get("tempo", 120.0) or 120.0)
    ms_to_beats = lambda ms: (ms * tempo) / 60000.0
    rng = random.Random(seed) if seed is not None else random.Random()
    jitter_beats = ms_to_beats(timing_ms)

    notes = []
    for h in all_hits:
        start = h["step"] * step_beats
        nearest = round(h["step"])
        if swing_f > 0 and abs(h["step"] - nearest) < 1e-6 and nearest % 2 == 1:
            start += swing_f * step_beats
        if jitter_beats > 0:
            start += rng.uniform(-1.0, 1.0) * jitter_beats
        start = max(0.0, start)
        vel = float(h["velocity"])
        if vel_jitter > 0:
            vel = clamp(vel + rng.uniform(-1.0, 1.0) * vel_jitter, 0.05, 1.0)
        note = {
            "key": int(h["key"]),
            "startBeats": round(start, 6),
            "durationBeats": float(h.get("durationBeats") or step_beats),
            "velocity": round(vel, 6),
            "releaseVelocity": 0.0,
            "channel": 0,
        }
        if h.get("chance") is not None:
            note["chance"] = float(h["chance"])
        if h.get("muted"):
            note["muted"] = True
        notes.append(note)
    notes.sort(key=lambda n: (n["startBeats"], n["key"]))

    base_name = name or f"Drum Pattern t{track['index']}s{slot}"
    clip_name = _unique_clip_name(base_name, probe.get("name") if probe.get("exists") else None)
    spec = {
        "schemaVersion": 1,
        "type": "notes",
        "name": clip_name,
        "timeSignature": session.get("transport", {}).get("timeSignature") or "4/4",
        "durationBeats": round(float(length), 6),
        "loopStartBeats": 0.0,
        "loopDurationBeats": round(float(length), 6),
        "loopEnabled": True,
        "notes": notes,
    }
    _ensure_dirs()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-") + f"{int(time.time() * 1000) % 1000:03d}Z"
    out_path = GENERATED_DIR / f"{stamp}-{_slug(clip_name)}-{random.randrange(36**4):04x}.bwmcp"
    atomic_write_json(out_path, spec, overwrite=True)
    res = bridge_request(
        "POST",
        "/v1/clip/import",
        body={
            "trackIndex": track["index"],
            "slot": slot,
            "path": str(out_path),
            "overwrite": bool(overwrite),
        },
        timeout=35,
    )
    record_clip_source(track["index"], slot, str(out_path), clip_name, length)
    timing_bits = []
    if swing_f > 0:
        timing_bits.append(f"swing {swing_f * 100:.0f}% of step")
    if timing_ms > 0:
        timing_bits.append(f"timing ±{timing_ms:.1f} ms")
    if vel_jitter > 0:
        timing_bits.append(f"velocity ±{vel_jitter:.2f}")
    if seed is not None:
        timing_bits.append(f"seed {seed}")
    return {
        "ok": True,
        "sync": "import",
        "track": {"index": track["index"], "name": track["name"]},
        "slot": slot,
        "clipName": res.get("name", clip_name),
        "loopBeats": res.get("loopLength", length),
        "settled": res.get("settled"),
        "notesWritten": len(notes),
        "microTiming": timing_bits,
        "file": str(out_path),
        "snapshotId": snap_id,
        "note": 'Bitwig Undo can revert this insertion (transport action "undo"); restore_snapshot(snapshot_id) also restores the prior clip.',
    }
