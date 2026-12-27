"""Bitwig-facing tools for the single Python MCP server.

Wraps the frozen DrumsMCP bridge v1 API over httpx, adding kit-aware pad resolution,
ASCII pattern I/O, .bwmcp generation for micro-timed patterns, and MCP-side snapshots
(step-grid writes are not in Bitwig's Undo stack).
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from bitwig_core_mcp import core as bitwig_core
from bitwig_core_mcp.bridge import BridgeError, bridge_health as _core_bridge_health, bridge_request
from bitwig_core_mcp.paths import atomic_write_json, installed_package_roots

from common import resolve_audio_path

DEFAULT_TRACK = os.environ.get("DRUMSMCP_DEFAULT_TRACK")
STATE_DIR = Path(
    os.environ.get("DRUMSMCP_STATE_DIR", str(Path(__file__).resolve().parent / "state"))
).expanduser()
SNAPSHOT_DIR = STATE_DIR / "snapshots"
GENERATED_DIR = STATE_DIR / "generated"
PATTERNS_DIR = STATE_DIR / "patterns"
SOURCES_FILE = STATE_DIR / "clip-sources.json"

SNAPSHOT_STEP_SIZE = 0.0625  # 1/64 beat; 8192 steps cover 512 beats at 4/4
MAX_SNAPSHOT_STEPS = 8192
GRID_CANONICAL_STEP = 0.0625
MAX_GRID_STEPS = 8192

DRUM_MACHINE_DEVICE_ID = "8ea97e45-0255-40fd-bc7e-94419741e9d1"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _format_beats(value: float) -> str:
    text = f"{float(value):.6f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]
    return s or "clip"


def _ensure_dirs() -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    PATTERNS_DIR.mkdir(parents=True, exist_ok=True)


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


_FOCUS_FIELDS = (
    "focusLauncher",
    "clipLauncherVisible",
    "timelineVisible",
    "trackSelectedInEditor",
    "trackSelectedInMixer",
    "slotSelected",
    "slotIsSelected",
    "slotShownInEditor",
    "detailEditorVisible",
    "focusedTrack",
    "focusedSlot",
    "playbackRoute",
    "isPlaying",
    "isPlaybackQueued",
    "focusWarnings",
)


def _focus_fields(res: dict) -> dict:
    return {k: res[k] for k in _FOCUS_FIELDS if k in res}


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
    bank_start = kit.get("padBankStart")
    bank_end = kit.get("padBankEnd")
    scroll = kit.get("padScrollPosition")
    if bank_start is not None and bank_end is not None:
        ui_note = ""
        if kit.get("uiPadWidgetFound"):
            ui_note = (
                f"; UI pad-grid bank focused at scroll {kit.get('uiPadScrollAfter')} "
                f"(bankFocused={str(bool(kit.get('uiPadBankFocused'))).lower()})"
            )
        lines.insert(
            2,
            f"  (Drum Machine pad view: keys {bank_start}..{bank_end}; scrollPosition {scroll}; "
            f"absolute MIDI keys are independent of the visible bank{ui_note})",
        )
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


MCP_SERVER_VERSION = "1.0.0"
_MCP_SERVER_RUNTIME: dict | None = None


def _iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat().replace("+00:00", "Z")


def _epoch_from_iso_utc(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def mcp_module_hash(module_files: dict[str, str | os.PathLike]) -> str:
    """Short deterministic hash of the loaded local module sources."""
    digest = hashlib.sha256()
    for name in sorted(module_files):
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(Path(module_files[name]).read_bytes())
        except OSError:
            digest.update(b"<missing>")
        digest.update(b"\0")
    return digest.hexdigest()[:12]


def register_mcp_server_runtime(
    *,
    pid: int,
    started_at: str,
    started_at_epoch: float,
    module_files: dict[str, str | os.PathLike],
    module_mtimes: dict[str, float] | None = None,
    server_version: str = MCP_SERVER_VERSION,
    module_hash: str | None = None,
) -> dict:
    """Record this long-lived MCP process identity and loaded module fingerprints."""
    files = {str(name): str(Path(path).resolve()) for name, path in module_files.items()}
    if module_mtimes is None:
        module_mtimes = {}
        for name, path in files.items():
            try:
                module_mtimes[name] = Path(path).stat().st_mtime
            except OSError:
                pass
    runtime = {
        "pid": int(pid),
        "startedAt": str(started_at),
        "startedAtEpoch": float(started_at_epoch),
        "serverVersion": str(server_version),
        "moduleHash": module_hash or mcp_module_hash(files),
        "moduleFiles": files,
        "moduleMtimes": {str(k): float(v) for k, v in module_mtimes.items()},
    }
    global _MCP_SERVER_RUNTIME
    _MCP_SERVER_RUNTIME = runtime
    return dict(runtime)


def compute_mcp_server_health(runtime: dict | None = None) -> dict:
    """Report process identity and whether code changed on disk after startup."""
    rt = _MCP_SERVER_RUNTIME if runtime is None else runtime
    if not rt:
        return {
            "pid": os.getpid(),
            "startedAt": None,
            "serverVersion": MCP_SERVER_VERSION,
            "moduleHash": None,
            "loadedModules": {},
            "staleCode": False,
            "staleFiles": [],
            "staleFilePaths": [],
            "warning": "",
        }
    started_epoch = rt.get("startedAtEpoch")
    if started_epoch is None:
        started_epoch = _epoch_from_iso_utc(rt.get("startedAt"))
    started_epoch = float(started_epoch or 0.0)
    files = rt.get("moduleFiles") or {}
    recorded = rt.get("moduleMtimes") or {}
    loaded: dict[str, dict] = {}
    stale_files: list[str] = []
    stale_paths: list[str] = []
    for name in sorted(files):
        path = Path(files[name])
        rec_mtime = float(recorded.get(name, 0.0) or 0.0)
        try:
            cur_mtime = path.stat().st_mtime
        except OSError:
            cur_mtime = None
        loaded[name] = {
            "path": str(path),
            "mtimeAtStartup": _iso_utc(rec_mtime) if rec_mtime else None,
            "mtimeAtStartupEpoch": rec_mtime or None,
            "mtimeNow": _iso_utc(cur_mtime) if cur_mtime is not None else None,
            "mtimeNowEpoch": cur_mtime,
        }
        if cur_mtime is not None and cur_mtime > started_epoch:
            stale_files.append(name)
            stale_paths.append(str(path))
    stale = bool(stale_files)
    warning = ""
    if stale:
        warning = (
            f"drum-mcp code changed on disk after this MCP server started at {rt.get('startedAt')}: "
            f"{', '.join(stale_files)}. Restart the drum-mcp MCP context server in Zed "
            f"(reload/disable-enable the server or restart Zed) to load the updated tool schema "
            f"and implementation."
        )
    return {
        "pid": int(rt.get("pid", os.getpid())),
        "startedAt": rt.get("startedAt"),
        "serverVersion": rt.get("serverVersion", MCP_SERVER_VERSION),
        "moduleHash": rt.get("moduleHash"),
        "loadedModules": loaded,
        "staleCode": stale,
        "staleFiles": stale_files,
        "staleFilePaths": stale_paths,
        "warning": warning,
    }


def bridge_health() -> dict:
    health = _core_bridge_health()
    if isinstance(health, dict):
        health = dict(health)
        health["mcpServer"] = compute_mcp_server_health()
    return health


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
    focus_launcher: bool = True,
) -> dict:
    """Canonical structured clip-launch wrapper for bitwig-mcp-core/v0."""
    return bitwig_core.launch_clip(
        slot,
        track_name,
        track_index,
        default_track=DEFAULT_TRACK,
        focus_launcher=focus_launcher,
    )


def launch_scene(
    scene_index: int | None = None,
    scene_name: str | None = None,
    focus_launcher: bool = True,
) -> dict:
    return bitwig_core.launch_scene(
        scene_index=scene_index, scene_name=scene_name, focus_launcher=focus_launcher
    )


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
    focus_launcher: bool = True,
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
        focus_launcher=focus_launcher,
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


# ---------------------------------------------------------------------------
# Factory Drum Machine kit preset discovery / resolution
# ---------------------------------------------------------------------------

def _preset_header_is_drum_machine(path: Path) -> bool:
    """True when an uncompressed .bwpreset header declares the Drum Machine device."""
    try:
        with path.open("rb") as fh:
            head = fh.read(65536)
    except OSError:
        return False
    if not head.startswith(b"BtWg"):
        return False
    marker = b"device_id"
    idx = head.find(marker)
    if idx < 0:
        return False
    uuid_pos = head.find(DRUM_MACHINE_DEVICE_ID.encode("ascii"), idx)
    return 0 <= uuid_pos - idx < 256


def _kit_name_from_path(path: Path) -> str:
    name = path.name
    if name.lower().endswith(".bwpreset"):
        name = name[: -len(".bwpreset")]
    return name.strip()


def _is_classic_drum_pack(path: Path) -> bool:
    return any("classic drum machines" in part.lower() for part in path.parts)


def _discover_drum_kits() -> list[dict]:
    candidates: list[dict] = []
    for root_rank, root in enumerate(installed_package_roots()):
        if not root.is_dir():
            continue
        try:
            presets = sorted(root.rglob("*.bwpreset"))
        except OSError:
            continue
        for path in presets:
            validated = _preset_header_is_drum_machine(path)
            # Newer package presets may be compressed and cannot be header-validated;
            # only accept those inside the factory Classic Drum Machines pack.
            if not validated and not _is_classic_drum_pack(path):
                continue
            try:
                rel = path.relative_to(root)
            except ValueError:
                rel = path
            name = _kit_name_from_path(path)
            if not name:
                continue
            candidates.append(
                {
                    "name": name,
                    "path": str(path),
                    "pack": "Classic Drum Machines" if _is_classic_drum_pack(path) else (path.parent.name or ""),
                    "validated": validated,
                    "source": str(rel.parent),
                    "_rank": root_rank,
                }
            )
    # Prefer header-validated (uncompressed) presets, then newer package roots.
    candidates.sort(key=lambda k: (0 if k["validated"] else 1, k["_rank"], k["path"]))
    seen: set[str] = set()
    kits: list[dict] = []
    for item in candidates:
        norm = _normalize_name(item["name"])
        if not norm or norm in seen:
            continue
        seen.add(norm)
        kits.append({k: v for k, v in item.items() if not k.startswith("_")})
    kits.sort(key=lambda k: k["name"].lower())
    return kits


def list_drum_kits(query: str | None = None) -> dict:
    """List factory Drum Machine kit presets (.bwpreset) installed in Bitwig packages."""
    if query is not None and not isinstance(query, str):
        raise BridgeError("query must be a string.", 400, "bad_request")
    kits = _discover_drum_kits()
    q = (query or "").strip().lower()
    if q:
        qn = _normalize_name(q)
        kits = [
            k
            for k in kits
            if q in k["name"].lower()
            or q in k["path"].lower()
            or (qn and qn in _normalize_name(k["name"]))
        ]
    return bitwig_core.canonical_ok(
        {
            "query": query,
            "count": len(kits),
            "kits": kits,
        }
    )


def resolve_drum_kit(preset_name: str) -> dict:
    """Resolve one Drum Machine kit preset by exact name, path, or unique prefix/substring."""
    if not isinstance(preset_name, str) or not preset_name.strip():
        raise BridgeError("preset_name is required.", 400, "bad_request")
    raw = preset_name.strip()
    direct = Path(raw).expanduser()
    if direct.is_file():
        if direct.name.lower().endswith(".bwpreset") and (
            _preset_header_is_drum_machine(direct) or _is_classic_drum_pack(direct)
        ):
            return {
                "name": _kit_name_from_path(direct),
                "path": str(direct.resolve()),
                "pack": direct.parent.name,
                "validated": _preset_header_is_drum_machine(direct),
            }
        raise BridgeError(
            f"'{raw}' is not a Drum Machine kit preset (.bwpreset).",
            404,
            "preset_not_found",
        )

    kits = _discover_drum_kits()
    wanted = raw.lower()
    wanted_norm = _normalize_name(raw)
    hits = [
        k
        for k in kits
        if k["name"].lower() == wanted or Path(k["path"]).name.lower() == wanted
    ]
    if not hits and wanted_norm:
        hits = [k for k in kits if _normalize_name(k["name"]).startswith(wanted_norm)]
    if not hits and wanted_norm:
        hits = [k for k in kits if wanted_norm in _normalize_name(k["name"])]
    if not hits:
        available = ", ".join(k["name"] for k in kits[:12])
        raise BridgeError(
            f"Drum Machine kit preset '{raw}' was not found. Use list_drum_kits to list kits"
            + (f". Available: {available}" if available else "."),
            404,
            "preset_not_found",
        )
    if len(hits) > 1:
        candidates = "; ".join(f"{k['name']} ({k['path']})" for k in hits)
        raise BridgeError(
            f"Drum Machine kit preset '{raw}' is ambiguous ({len(hits)} matches): {candidates}",
            409,
            "ambiguous_preset",
        )
    return hits[0]


def assign_drum_machine(
    track_name: str | None = None,
    track_index: int | None = None,
    position: str = "end",
    device_index: int | None = None,
    device_name: str | None = None,
    preset: str | None = None,
    kit_name: str | None = None,
) -> dict:
    """Insert a Drum Machine device on an instrument track at the requested chain position.

    When preset/kit_name is supplied, loads that factory Drum Machine kit .bwpreset
    directly (with populated pads returned) instead of inserting an empty init rack.
    """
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
    preset_ref: dict | None = None
    preset_arg = preset if preset is not None else kit_name
    if preset is not None and kit_name is not None:
        if not (isinstance(preset, str) and isinstance(kit_name, str)) or preset.strip().lower() != kit_name.strip().lower():
            raise BridgeError("Pass either preset or kit_name, not both.", 400, "bad_request")
    if preset_arg is not None:
        if not isinstance(preset_arg, str) or not preset_arg.strip():
            raise BridgeError(
                "preset must be a non-empty kit name or .bwpreset path.", 400, "bad_request"
            )
        preset_ref = resolve_drum_kit(preset_arg)
    track, _ = resolve_track(track_name, track_index)
    body: dict = {"trackIndex": track["index"], "position": pos}
    if device_index is not None:
        body["deviceIndex"] = int(device_index)
    if device_name is not None and device_name.strip():
        body["deviceName"] = device_name.strip()
    if preset_ref is not None:
        body["presetPath"] = preset_ref["path"]
    res = bridge_request("POST", "/v1/track/drum-machine", body=body, timeout=50)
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
    data: dict = {
        "track": track_out,
        "device": device,
        "deviceIndex": res.get("deviceIndex", device.get("index")),
        "position": res.get("position", pos),
        "undoLabel": res.get("undoLabel"),
    }
    bridge_verified: bool | None = None
    if preset_ref is not None:
        pads = res.get("pads") or []
        bridge_verified = bool(res.get("verified", False))
        data.update(
            {
                "preset": {
                    "name": res.get("presetName") or preset_ref.get("name"),
                    "path": res.get("presetPath") or preset_ref.get("path"),
                    "pack": preset_ref.get("pack", ""),
                },
                "pads": pads,
                "padMap": {str(p.get("key")): p.get("name", "") for p in pads},
                "padCount": res.get("padCount", len(pads)),
                "padScrollPosition": res.get("padScrollPosition"),
                "bankStart": res.get("bankStart"),
                "bankEnd": res.get("bankEnd"),
                "padBankSize": res.get("padBankSize"),
                "settled": res.get("settled"),
                "uiPadWidgetFound": res.get("uiPadWidgetFound"),
                "uiPadBankFocused": res.get("uiPadBankFocused"),
                "uiPadScrollBefore": res.get("uiPadScrollBefore"),
                "uiPadScrollAfter": res.get("uiPadScrollAfter"),
                "uiFocusError": res.get("uiFocusError"),
                "devicePanelVisible": res.get("devicePanelVisible"),
                "devicePanelKnown": res.get("devicePanelKnown"),
                "panelUiError": res.get("panelUiError"),
                "warnings": res.get("warnings") or [],
            }
        )
    verified = device.get("index") is not None and (
        bridge_verified if preset_ref is not None else True
    )
    return bitwig_core.canonical_ok(
        data,
        verification="verified" if verified else "acknowledged",
    )


def load_drum_kit_preset(
    track_name: str | None = None,
    track_index: int | None = None,
    preset_name: str | None = None,
    kit_name: str | None = None,
    position: str | None = None,
    device_index: int | None = None,
    device_name: str | None = None,
) -> dict:
    """Load a factory Drum Machine kit preset, replacing an existing Drum Machine by default."""
    if preset_name is not None and kit_name is not None:
        if not (isinstance(preset_name, str) and isinstance(kit_name, str)) or preset_name.strip().lower() != kit_name.strip().lower():
            raise BridgeError("Pass either preset_name or kit_name, not both.", 400, "bad_request")
    ref = preset_name if preset_name is not None else kit_name
    if ref is None or not isinstance(ref, str) or not ref.strip():
        raise BridgeError(
            "preset_name is required; use list_drum_kits to discover factory kits.",
            400,
            "bad_request",
        )
    kit = resolve_drum_kit(ref)
    track, _ = resolve_track(track_name, track_index)

    pos = position.strip().lower() if isinstance(position, str) and position.strip() else None
    if pos is not None and pos not in ("start", "end", "before", "after", "replace"):
        raise BridgeError(
            "position must be start, end, before, after, or replace.", 400, "bad_request"
        )
    dev_idx = device_index
    dev_name = device_name
    if pos is None or (pos == "replace" and dev_idx is None and not (
        isinstance(dev_name, str) and dev_name.strip()
    )):
        try:
            dev_res = bitwig_core.list_devices(track_index=track["index"])
            devices = (dev_res.get("data") or {}).get("devices") or []
        except Exception:  # noqa: BLE001
            devices = []
        drums = [d for d in devices if d.get("hasDrumPads")]
        if pos is None:
            if drums:
                pos = "replace"
                dev_idx = int(drums[0]["index"])
                dev_name = None
            else:
                pos = "end"
        elif pos == "replace":
            if not drums:
                raise BridgeError(
                    f"No existing Drum Machine to replace on track '{track['name']}'; omit position to append.",
                    409,
                    "precondition_failed",
                )
            dev_idx = int(drums[0]["index"])
            dev_name = None
    result = assign_drum_machine(
        track_name=track["name"],
        track_index=track["index"],
        position=pos or "end",
        device_index=dev_idx,
        device_name=dev_name,
        preset=kit["path"],
    )
    data = result.get("data") or {}
    data["kit"] = {"name": kit["name"], "path": kit["path"], "pack": kit.get("pack", "")}
    return result


def load_sample_to_pad(
    sample_path: str,
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    overwrite: bool = False,
    expected_name: str | None = None,
    pad_label: str | None = None,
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
    requested_pad_label: str | None = None
    if pad_label is not None:
        if not isinstance(pad_label, str) or not pad_label.strip():
            raise BridgeError("pad_label must be a non-empty string.", 400, "bad_request")
        requested_pad_label = pad_label.strip()

    resolved_sample = resolve_audio_path(sample_path)
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
    kit_pads = kit.get("pads") or []
    used_keys = {int(p["key"]) for p in kit_pads if "key" in p}

    if pad_key is None:
        if pad_name is not None and pad_name.strip():
            resolved_key = int(resolve_pad(kit_pads, pad_name)["key"])
        else:
            # Default to the C1 bank (36..51) first, then the remaining C1-and-up banks
            # (52..127), and finally keys below C1 (0..35).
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
    res = bridge_request("POST", "/v1/track/drum-pad/sample", body=body, timeout=45)
    verified = bool(res.get("verified", False))
    pad_created = res.get("padCreated")
    if pad_created is None:
        pad_created = (not bool(res.get("padExistedBefore"))) and bool(res.get("padExistsAfter"))
    load_pad_key = int(res.get("padKey", resolved_key))
    final_pad = res.get("pad") or {}
    final_pad_name = res.get("nameAfter")
    pad_label_verified: bool | None = None
    warnings = list(res.get("warnings") or [])
    if requested_pad_label is not None:
        rename_res = bridge_request(
            "POST",
            "/v1/params",
            body={
                "trackIndex": track["index"],
                "padKey": load_pad_key,
                "padLabel": requested_pad_label,
            },
            timeout=20,
        )
        renamed_pad = rename_res.get("pad") or {}
        if renamed_pad:
            final_pad = renamed_pad
        final_pad_name = renamed_pad.get("name") or final_pad_name
        pad_label_verified = final_pad_name == requested_pad_label
        if not pad_label_verified:
            warnings.append(
                f"pad_label_not_confirmed: requested '{requested_pad_label}', actual '{final_pad_name}'"
            )
            verified = False
    return bitwig_core.canonical_ok(
        {
            "track": {
                "index": track["index"],
                "name": track["name"],
                "type": track.get("type", ""),
            },
            "padKey": load_pad_key,
            "bankStart": res.get("bankStart"),
            "bankEnd": res.get("bankEnd"),
            "padScrollPosition": res.get("padScrollPosition"),
            "padFocused": res.get("padFocused"),
            "deviceFocused": res.get("deviceFocused"),
            "uiPadWidgetFound": res.get("uiPadWidgetFound"),
            "uiPadBankFocused": res.get("uiPadBankFocused"),
            "uiPadScrollBefore": res.get("uiPadScrollBefore"),
            "uiPadScrollAfter": res.get("uiPadScrollAfter"),
            "devicePanelVisible": res.get("devicePanelVisible"),
            "devicePanelKnown": res.get("devicePanelKnown"),
            "panelUiError": res.get("panelUiError"),
            "pad": final_pad or res.get("pad"),
            "samplePath": res.get("samplePath", str(resolved_sample)),
            "oldPadName": res.get("nameBefore"),
            "newPadName": final_pad_name,
            "padLabel": final_pad_name if requested_pad_label is not None else None,
            "padLabelRequested": requested_pad_label,
            "padLabelVerified": pad_label_verified,
            "sampleNameBefore": res.get("sampleNameBefore"),
            "sampleNameAfter": res.get("sampleNameAfter"),
            "padCreated": bool(pad_created),
            "overwrite": res.get("overwrite", overwrite),
            "devicesBefore": res.get("devicesBefore"),
            "devicesAfter": res.get("devicesAfter"),
            "warnings": warnings,
            "undoLabel": res.get("undoLabel"),
        },
        verification="verified" if verified else "acknowledged",
    )


def inspect_drum_kit(track_name: str | None = None, track_index: int | None = None) -> str:
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
    return format_kit(kit)


def focus_drum_kit(
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
) -> dict:
    """Bring the played/selected Drum Machine pad bank into the Bitwig window."""
    if pad_key is not None:
        if isinstance(pad_key, bool) or not isinstance(pad_key, int) or not (0 <= pad_key <= 127):
            raise BridgeError("pad_key must be an integer 0..127.", 400, "bad_request")
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    body: dict = {"trackIndex": track["index"]}
    if pad_key is not None:
        body["padKey"] = int(pad_key)
    res = bridge_request("POST", "/v1/kit/focus", body=body, timeout=25)
    return bitwig_core.canonical_ok(
        {
            "track": {"index": track["index"], "name": track["name"]},
            "padKey": res.get("padKey"),
            "bankStart": res.get("bankStart"),
            "bankEnd": res.get("bankEnd"),
            "padScrollPosition": res.get("padScrollPosition"),
            "trackSelectedInEditor": res.get("trackSelectedInEditor"),
            "deviceSelectedInEditor": res.get("deviceSelectedInEditor"),
            "padSelectedInEditor": res.get("padSelectedInEditor"),
            "uiPadWidgetFound": res.get("uiPadWidgetFound"),
            "uiPadBankFocused": res.get("uiPadBankFocused"),
            "uiPadScrollBefore": res.get("uiPadScrollBefore"),
            "uiPadScrollAfter": res.get("uiPadScrollAfter"),
            "uiPadVisibleColumns": res.get("uiPadVisibleColumns"),
            "uiPadVisibleRows": res.get("uiPadVisibleRows"),
            "uiFocusError": res.get("uiFocusError") or "",
            "devicePanelVisible": res.get("devicePanelVisible"),
            "devicePanelKnown": res.get("devicePanelKnown"),
            "panelUiError": res.get("panelUiError") or "",
        },
        verification="verified" if res.get("verified") else "acknowledged",
    )


def scroll_drum_pad_bank(
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    bank_start: int | None = None,
) -> dict:
    """Scroll the visible 16-pad Drum Machine bank to a pad/bank and focus the UI."""
    if pad_key is not None:
        if isinstance(pad_key, bool) or not isinstance(pad_key, int) or not (0 <= pad_key <= 127):
            raise BridgeError("pad_key must be an integer 0..127.", 400, "bad_request")
    if bank_start is not None:
        if isinstance(bank_start, bool) or not isinstance(bank_start, int) or not (0 <= bank_start <= 112):
            raise BridgeError("bank_start must be an integer 0..112.", 400, "bad_request")
    if pad_key is None and bank_start is None:
        raise BridgeError("pad_key or bank_start is required.", 400, "bad_request")
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    body: dict = {"trackIndex": track["index"]}
    if pad_key is not None:
        body["padKey"] = int(pad_key)
    if bank_start is not None:
        body["bankStart"] = int(bank_start)
    res = bridge_request("POST", "/v1/track/drum-pad/scroll", body=body, timeout=25)
    return bitwig_core.canonical_ok(
        {
            "track": {"index": track["index"], "name": track["name"]},
            "padScrollPosition": res.get("padScrollPosition"),
            "bankStart": res.get("bankStart"),
            "bankEnd": res.get("bankEnd"),
            "padBankSize": res.get("padBankSize"),
            "settled": bool(res.get("settled")),
            "pads": res.get("pads") or [],
            "uiPadWidgetFound": res.get("uiPadWidgetFound"),
            "uiPadBankFocused": res.get("uiPadBankFocused"),
            "uiPadScrollBefore": res.get("uiPadScrollBefore"),
            "uiPadScrollAfter": res.get("uiPadScrollAfter"),
            "uiPadVisibleColumns": res.get("uiPadVisibleColumns"),
            "uiPadVisibleRows": res.get("uiPadVisibleRows"),
            "uiFocusError": res.get("uiFocusError") or "",
            "devicePanelVisible": res.get("devicePanelVisible"),
            "devicePanelKnown": res.get("devicePanelKnown"),
            "panelUiError": res.get("panelUiError") or "",
        },
        verification="verified" if res.get("settled") else "acknowledged",
    )


def get_pad_triggers(pad_key: int | None = None, clear: bool = False) -> dict:
    """Read (and optionally clear) the Drum Machine note-on trigger latch."""
    if pad_key is not None:
        if isinstance(pad_key, bool) or not isinstance(pad_key, int) or not (0 <= pad_key <= 127):
            raise BridgeError("pad_key must be an integer 0..127.", 400, "bad_request")
    if not isinstance(clear, bool):
        raise BridgeError("clear must be a boolean.", 400, "bad_request")
    query: dict = {}
    if pad_key is not None:
        query["padKey"] = int(pad_key)
    if clear:
        query["clear"] = "true"
    res = bridge_request("GET", "/v1/track/drum-pad/triggers", query=query, timeout=10)
    return bitwig_core.canonical_ok(
        {
            "triggered": bool(res.get("triggered")),
            "padKey": res.get("padKey"),
            "count": int(res.get("count", 0) or 0),
            "lastVelocity": res.get("lastVelocity"),
            "lastAgeMs": res.get("lastAgeMs"),
            "clear": bool(res.get("clear", clear)),
            "triggers": res.get("triggers") or [],
        }
    )


def _panel_details(res: dict) -> dict:
    details = {}
    for key, val in (res.get("panels") or {}).items():
        v = val or {}
        details[key] = {
            "visible": v.get("visible"),
            "known": bool(v.get("known")),
            "name": v.get("name") or "",
            "className": v.get("className") or "",
            "error": v.get("error") or "",
        }
    return details


def get_view_context() -> dict:
    """Read whether the Clip Launcher and Arranger timeline views are visible."""
    res = bridge_request("GET", "/v1/view/context", timeout=10)
    return bitwig_core.canonical_ok(
        {
            "context": res.get("context"),
            "clipLauncherVisible": res.get("clipLauncherVisible"),
            "timelineVisible": res.get("timelineVisible"),
            "panelLayout": res.get("panelLayout"),
            "displayProfile": res.get("displayProfile"),
        },
        verification="verified" if res.get("ok") else "acknowledged",
    )


def set_view_context(
    context: str | None = None,
    clip_launcher: bool | None = None,
    timeline: bool | None = None,
    layout: str | None = None,
    track_name: str | None = None,
    track_index: int | None = None,
    slot: int | None = None,
) -> dict:
    """Switch Bitwig cleanly between the Clip Launcher and Arranger views."""
    body: dict = {}
    if context is not None:
        if not isinstance(context, str):
            raise BridgeError("context must be a string.", 400, "bad_request")
        cv = context.strip().lower()
        if cv in ("clip_launcher", "clip", "launcher", "clips", "clip_launcher_view"):
            cv = "clip_launcher"
        elif cv in ("arranger", "arrange", "timeline"):
            cv = "arranger"
        elif cv in ("both", "split"):
            cv = "both"
        else:
            raise BridgeError(
                "context must be clip_launcher, arranger, or both.", 400, "bad_request"
            )
        body["context"] = cv
    if clip_launcher is not None:
        if not isinstance(clip_launcher, bool):
            raise BridgeError("clip_launcher must be a boolean.", 400, "bad_request")
        body["clipLauncherVisible"] = clip_launcher
    if timeline is not None:
        if not isinstance(timeline, bool):
            raise BridgeError("timeline must be a boolean.", 400, "bad_request")
        body["timelineVisible"] = timeline
    if layout is not None:
        if not isinstance(layout, str):
            raise BridgeError("layout must be a string.", 400, "bad_request")
        lv = layout.strip().lower()
        if lv not in ("arrange", "mix", "edit"):
            raise BridgeError("layout must be arrange, mix, or edit.", 400, "bad_request")
        body["layout"] = lv
    if track_name is not None or track_index is not None:
        track, _ = resolve_track(track_name, track_index)
        body["trackIndex"] = track["index"]
    if slot is not None:
        if isinstance(slot, bool) or not isinstance(slot, int) or slot < 0:
            raise BridgeError("slot must be a non-negative integer.", 400, "bad_request")
        if "trackIndex" not in body:
            raise BridgeError(
                "track_name or track_index is required with slot.", 400, "bad_request"
            )
        body["slot"] = int(slot)
    if not body:
        raise BridgeError(
            "context, clip_launcher, timeline, layout, or track/slot focus is required.",
            400,
            "bad_request",
        )
    res = bridge_request("POST", "/v1/view/context", body=body, timeout=15)
    return bitwig_core.canonical_ok(
        {
            "context": res.get("context"),
            "requestedContext": body.get("context"),
            "requestedClipLauncherVisible": res.get("requestedClipLauncherVisible"),
            "requestedTimelineVisible": res.get("requestedTimelineVisible"),
            "clipLauncherVisibleBefore": res.get("clipLauncherVisibleBefore"),
            "timelineVisibleBefore": res.get("timelineVisibleBefore"),
            "clipLauncherVisible": res.get("clipLauncherVisible"),
            "timelineVisible": res.get("timelineVisible"),
            "panelLayoutBefore": res.get("panelLayoutBefore"),
            "panelLayoutAfter": res.get("panelLayoutAfter"),
            "displayProfile": res.get("displayProfile"),
            "trackSelectedInEditor": res.get("trackSelectedInEditor"),
            "trackSelectedInMixer": res.get("trackSelectedInMixer"),
            "slotSelected": res.get("slotSelected"),
            "slotShownInEditor": res.get("slotShownInEditor"),
            "track": res.get("track"),
            "slot": res.get("slot"),
        },
        verification="verified" if res.get("verified") else "acknowledged",
    )


def get_panels() -> dict:
    """Read Bitwig panel layout preset and panel visibility toggles."""
    res = bridge_request("GET", "/v1/panels", timeout=15)
    panels = {k: (v or {}).get("visible") for k, v in (res.get("panels") or {}).items()}
    verified = bool(res.get("ok")) and not (res.get("uiPanelsError") or "")
    return bitwig_core.canonical_ok(
        {
            "panelLayout": res.get("panelLayoutAfter"),
            "displayProfile": res.get("displayProfile"),
            "panels": panels,
            "details": _panel_details(res),
            "uiPanelsWidgetFound": bool(res.get("uiPanelsWidgetFound")),
            "uiPanelsError": res.get("uiPanelsError") or "",
        },
        verification="verified" if verified else "acknowledged",
    )


def set_panels(
    layout: str | None = None,
    devices: bool | None = None,
    inspector: bool | None = None,
    mixer: bool | None = None,
    detail_editor: bool | None = None,
    automation_editor: bool | None = None,
    browser: bool | None = None,
    mappings: bool | None = None,
    onscreen_keyboard: bool | None = None,
    project: bool | None = None,
    output_monitoring: bool | None = None,
    clip_launcher: bool | None = None,
    arranger: bool | None = None,
) -> dict:
    """Set Bitwig panel layout preset and/or explicit panel visibility toggles."""
    body: dict = {}
    if layout is not None:
        lv = str(layout).strip().lower()
        if lv not in ("arrange", "mix", "edit"):
            raise BridgeError("layout must be arrange, mix, or edit.", 400, "bad_request")
        body["layout"] = lv
    flags = {
        "devices": devices,
        "inspector": inspector,
        "mixer": mixer,
        "detailEditor": detail_editor,
        "automationEditor": automation_editor,
        "browser": browser,
        "mappings": mappings,
        "onscreenKeyboard": onscreen_keyboard,
        "project": project,
        "outputMonitoring": output_monitoring,
        "clipLauncher": clip_launcher,
        "arranger": arranger,
    }
    for key, val in flags.items():
        if val is None:
            continue
        if not isinstance(val, bool):
            raise BridgeError(f"{key} must be a boolean.", 400, "bad_request")
        body[key] = val
    if not body:
        raise BridgeError("layout or at least one panel boolean is required.", 400, "bad_request")
    res = bridge_request("POST", "/v1/panels", body=body, timeout=20)
    panels = {k: (v or {}).get("visible") for k, v in (res.get("panels") or {}).items()}
    return bitwig_core.canonical_ok(
        {
            "requestedLayout": res.get("requestedLayout"),
            "panelLayoutBefore": res.get("panelLayoutBefore"),
            "panelLayoutAfter": res.get("panelLayoutAfter"),
            "displayProfile": res.get("displayProfile"),
            "requestedPanels": res.get("requestedPanels") or {},
            "panelsBefore": res.get("panelsBefore") or {},
            "panels": panels,
            "details": _panel_details(res),
            "warnings": res.get("warnings") or [],
        },
        verification="verified" if res.get("verified") else "acknowledged",
    )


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
# Per-pad Sampler parameters + clip groove/container properties
# ---------------------------------------------------------------------------


def _resolve_pad_key(track: dict, pad_key: int | None = None, pad_name: str | None = None) -> int:
    if pad_key is not None:
        if isinstance(pad_key, bool) or not isinstance(pad_key, int) or not (0 <= pad_key <= 127):
            raise BridgeError("pad_key must be an integer 0..127.", 400, "bad_request")
        return int(pad_key)
    if pad_name is None or not str(pad_name).strip():
        raise BridgeError("pad_key or pad_name is required.", 400, "bad_request")
    kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
    return int(resolve_pad(kit.get("pads", []), pad_name)["key"])


def inspect_pad_params(
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    page_index: int | None = None,
    device_index: int = 0,
) -> dict:
    """List a Drum Machine pad's device remote-control pages/parameters."""
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    key = _resolve_pad_key(track, pad_key, pad_name)
    all_res = bridge_request(
        "GET",
        "/v1/pad/params",
        query={"trackIndex": track["index"], "padKey": key},
        timeout=30,
    )
    devices_summary = [
        {
            "index": int(d.get("index", -1)),
            "name": d.get("name", ""),
            "sampleName": d.get("sampleName", ""),
            "hasRemoteControls": bool(d.get("remoteControls")),
        }
        for d in (all_res.get("devices") or [])
    ]
    if not any(int(d["index"]) == int(device_index) for d in devices_summary):
        avail = ", ".join(f"{d['index']}:{d['name']}" for d in devices_summary) or "none"
        raise BridgeError(
            f"Pad {key} on \"{track['name']}\" has no device at index {device_index}. "
            f"Available pad devices: {avail}.",
            404,
            "pad_device_not_supported",
        )
    base_query = {"trackIndex": track["index"], "padKey": key, "deviceIndex": int(device_index)}
    first = bridge_request("GET", "/v1/pad/params", query=base_query, timeout=30)
    devices = first.get("devices") or []
    dev = next((d for d in devices if int(d.get("index", -1)) == int(device_index)), None)
    if dev is None:
        raise BridgeError(
            f"Pad {key} on \"{track['name']}\" has no device at index {device_index}.",
            404,
            "pad_device_not_supported",
        )
    rc = dev.get("remoteControls") or {}
    if not rc:
        raise BridgeError(
            f"Pad {key} device {device_index} ({dev.get('name', '?')}) exposes no remote-control pages "
            "through the bridge (only the first pad device is exposed).",
            404,
            "pad_device_not_supported",
        )
    page_names = [str(x) for x in (rc.get("pageNames") or [])]
    page_count = max(1, int(rc.get("pageCount") or 1))
    original_page = int(rc.get("selectedPageIndex")) if rc.get("selectedPageIndex") is not None else 0
    pages_to_read = [int(page_index)] if page_index is not None else list(range(page_count))
    for p in pages_to_read:
        if p < 0 or p >= page_count:
            raise BridgeError(f"page_index must be 0..{page_count - 1}.", 400, "bad_request")
    pages: list[dict] = []
    try:
        for p in pages_to_read:
            if p == original_page:
                res = first
            else:
                res = bridge_request(
                    "GET",
                    "/v1/pad/params",
                    query={**base_query, "pageIndex": p},
                    timeout=30,
                )
            dev_p = next((d for d in (res.get("devices") or []) if int(d.get("index", -1)) == int(device_index)), dev)
            rc_p = dev_p.get("remoteControls") or {}
            sel = rc_p.get("selectedPageIndex")
            pname = ""
            if page_names and sel is not None and 0 <= int(sel) < len(page_names):
                pname = page_names[int(sel)]
            pages.append(
                {
                    "pageIndex": int(sel) if sel is not None else p,
                    "pageName": pname,
                    "parameters": rc_p.get("parameters") or [],
                }
            )
    finally:
        if pages_to_read and original_page not in pages_to_read:
            try:
                bridge_request(
                    "GET",
                    "/v1/pad/params",
                    query={**base_query, "pageIndex": original_page},
                    timeout=30,
                )
            except Exception:
                pass
    return {
        "ok": True,
        "track": {"index": track["index"], "name": track["name"]},
        "padKey": key,
        "pad": first.get("pad"),
        "deviceIndex": int(device_index),
        "deviceName": dev.get("name"),
        "sampleName": dev.get("sampleName"),
        "devices": devices_summary,
        "pageNames": page_names,
        "pageCount": page_count,
        "selectedPageIndex": original_page,
        "pages": pages,
    }


def set_pad_param(
    value: float,
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    device_index: int = 0,
    page_index: int | None = None,
    param_index: int | None = None,
    param_name: str | None = None,
    expected_current: float | None = None,
) -> dict:
    """Set a normalized parameter on a pad's Sampler device remote-control page."""
    if param_index is None and not param_name:
        raise BridgeError("param_index or param_name is required.", 400, "bad_request")
    if param_index is not None and not (0 <= int(param_index) <= 63):
        raise BridgeError("param_index must be 0..63.", 400, "bad_request")
    if value is None or not (0.0 <= float(value) <= 1.0):
        raise BridgeError("value must be normalized 0..1.", 400, "bad_request")
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    key = _resolve_pad_key(track, pad_key, pad_name)
    body: dict = {
        "trackIndex": track["index"],
        "padKey": key,
        "deviceIndex": int(device_index),
        "value": float(value),
    }
    if page_index is not None:
        body["pageIndex"] = int(page_index)
    if param_index is not None:
        body["paramIndex"] = int(param_index)
    else:
        body["paramName"] = str(param_name)
    if expected_current is not None:
        body["expectedCurrent"] = float(expected_current)
    return bridge_request("POST", "/v1/pad/params", body=body, timeout=30)


def list_native_devices(query: str | None = None, limit: int = 500) -> dict:
    """List installed Bitwig native devices and their insertion UUIDs."""
    import native_devices

    return native_devices.list_native_devices(query=query, limit=limit)


def insert_pad_device(
    device: str,
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    clear_pad: bool = False,
    expected_name: str | None = None,
) -> dict:
    """Insert a native Bitwig device (by name or UUID) onto a Drum Machine pad.

    With pad_key/pad_name omitted, picks the first free pad key (prefers 36..127).
    Bitwig's DrumPad insertion point replaces the pad's current device; set
    clear_pad=true to remove existing pad devices first.
    """
    import native_devices

    try:
        info = native_devices.resolve_native_device(device)
    except ValueError as e:
        raise BridgeError(str(e), 404, "device_not_found")
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    if pad_key is None and not pad_name:
        try:
            kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
            used = {int(p["key"]) for p in kit.get("pads", []) if "key" in p}
        except Exception:
            used = set()
        free = [k for k in list(range(36, 128)) + list(range(0, 36)) if k not in used]
        if not free:
            raise BridgeError("No free Drum Machine pad keys available.", 409, "no_free_pad")
        pad_key = free[0]
    key = _resolve_pad_key(track, pad_key, pad_name)
    body: dict = {
        "trackIndex": track["index"],
        "padKey": key,
        "deviceUuid": info["uuid"],
        "clearPad": bool(clear_pad),
    }
    if expected_name is not None:
        body["expectedName"] = expected_name
    res = bridge_request("POST", "/v1/track/drum-pad/device", body=body, timeout=30)
    out = dict(res) if isinstance(res, dict) else {"ok": True, "result": res}
    out["device"] = info
    return out


def delete_pad_device(
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    device_index: int = 0,
) -> dict:
    """Delete a device from a Drum Machine pad's device chain."""
    track, _ = resolve_track(track_name, track_index, require_drum_pads=True)
    key = _resolve_pad_key(track, pad_key, pad_name)
    body = {
        "trackIndex": track["index"],
        "padKey": key,
        "delete": True,
        "deviceIndex": int(device_index),
    }
    return bridge_request("POST", "/v1/track/drum-pad/device", body=body, timeout=30)


def clip_properties(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    loop_enabled: bool | None = None,
    loop_start_beats: float | None = None,
    loop_length_beats: float | None = None,
    play_start_beats: float | None = None,
    play_stop_beats: float | None = None,
    name: str | None = None,
    shuffle: bool | None = None,
    accent: float | None = None,
) -> dict:
    """Read (no fields) or update Clip Launcher clip loop/name/shuffle/accent."""
    track, _ = resolve_track(track_name, track_index)
    body: dict = {"trackIndex": track["index"], "slot": int(slot)}
    mapping = {
        "loopEnabled": loop_enabled,
        "loopStart": loop_start_beats,
        "loopLength": loop_length_beats,
        "playStart": play_start_beats,
        "playStop": play_stop_beats,
        "name": name,
        "shuffle": shuffle,
        "accent": accent,
    }
    for k, v in mapping.items():
        if v is not None:
            body[k] = v
    if accent is not None and not (0.0 <= float(accent) <= 1.0):
        raise BridgeError("accent must be 0..1.", 400, "bad_request")
    if len(body) == 2:
        return bridge_request(
            "GET",
            "/v1/clip/properties",
            query={"trackIndex": track["index"], "slot": int(slot)},
            timeout=20,
        )
    res = bridge_request("POST", "/v1/clip/properties", body=body, timeout=25)
    if isinstance(res, dict) and res.get("ok"):
        _update_pattern_store_meta(
            track["index"],
            int(slot),
            clip_name=res.get("name") if name is not None else None,
            loop_length=float(res["loopLength"]) if loop_length_beats is not None and res.get("loopLength") is not None else None,
        )
    return res

def velocity_from_char(ch: str) -> float | None:
    if ch in ".-_":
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
        f'Unknown grid character "{ch}". Use \'.\'/\'-\'/\'_\' rest, \'X\' accent, \'x\' hit, '
        f"'o' medium, 'g' ghost, or digits 1-9; '|' and whitespace are ignored separators.",
        400,
        "bad_grid",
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
    """Parse pad -> step-string rows into hits plus the step count.

    ``|`` and all whitespace are visual separators: they are ignored before
    measuring ``grid_steps`` and never advance the step index. Unknown characters
    raise a ``bad_grid`` error.
    """
    hits: list[dict] = []
    grid_steps = 0
    for pad_ref, row in grid.items():
        if not isinstance(row, str):
            raise BridgeError(f'grid["{pad_ref}"] must be a string of step characters.', 400, "bad_grid")
        pad = resolve_pad(pads, pad_ref)
        step_idx = 0
        for ch in row:
            if ch == "|" or ch.isspace():
                continue
            vel = velocity_from_char(ch)
            if vel is not None:
                hits.append(
                    {
                        "key": pad["key"],
                        "step": float(step_idx),
                        "velocity": vel,
                        "durationBeats": step_beats,
                    }
                )
            step_idx += 1
        grid_steps = max(grid_steps, step_idx)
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


def resolve_swing_config(
    swing: float = 0.0,
    swing_percent: float | None = None,
    swing_grid_beats: float | None = None,
    step_beats: float = 0.25,
) -> dict:
    """Normalize swing parameters into one unambiguous configuration.

    ``swing_percent`` is musical swing in 50..75: 50 is straight, 56 places the
    offbeat at 56% of the pair (e.g. 0.56 beats for 8th-note pairs), 66.7 is
    triplet. ``swing`` is the legacy fraction of ``swing_grid_beats`` added to
    odd subdivisions (kept for backwards compatibility).
    """
    swing_f = float(swing or 0.0)
    if not math.isfinite(swing_f):
        raise BridgeError(
            "swing must be a finite number (legacy fraction of the swing grid step).",
            400,
            "bad_request",
        )
    if swing_percent is not None:
        if isinstance(swing_percent, bool):
            raise BridgeError(
                "swing_percent must be a number in 50..75 (50 = straight, 56 = 56% swing, 66.7 = triplet).",
                400,
                "bad_request",
            )
        sp = float(swing_percent)
        if not math.isfinite(sp) or sp < 50.0 or sp > 75.0:
            raise BridgeError(
                "swing_percent must be in 50..75 (50 = straight, 56 = 56% swing, 66.7 = triplet).",
                400,
                "bad_request",
            )
        if swing_f > 0:
            raise BridgeError(
                "Pass either swing_percent (musical 50..75%) or legacy swing (fraction of grid step), not both.",
                400,
                "bad_request",
            )
        swg = float(swing_grid_beats) if swing_grid_beats is not None else 0.5
        if not math.isfinite(swg) or swg <= 0:
            raise BridgeError(
                "swing_grid_beats must be > 0 (0.5 for 8th-note swing, 0.25 for 16th-note swing).",
                400,
                "bad_request",
            )
        return {
            "mode": "percent",
            "percent": sp,
            "fraction": sp / 100.0,
            "gridBeats": swg,
            "pairBeats": swg * 2.0,
            "legacy": 0.0,
            "active": sp > 50.0,
        }
    swg = float(swing_grid_beats) if swing_grid_beats is not None else float(step_beats)
    if not math.isfinite(swg) or swg <= 0:
        raise BridgeError(
            "swing_grid_beats must be > 0 (0.5 for 8th-note swing, 0.25 for 16th-note swing).",
            400,
            "bad_request",
        )
    return {
        "mode": "legacy" if swing_f > 0 else "none",
        "percent": None,
        "fraction": None,
        "gridBeats": swg,
        "pairBeats": swg * 2.0,
        "legacy": swing_f,
        "active": swing_f > 0,
    }


def apply_pattern_swing(start_beats: float, swing_config: dict) -> float:
    """Apply a resolved swing configuration to an absolute start position in beats."""
    start = float(start_beats)
    if not swing_config or not swing_config.get("active"):
        return start
    grid = float(swing_config.get("gridBeats") or 0.0)
    if grid <= 0:
        return start
    idx = int(round(start / grid))
    if abs(start - idx * grid) > 1e-6 or idx % 2 == 0:
        return start
    if swing_config.get("mode") == "percent":
        pair = float(swing_config.get("pairBeats") or grid * 2.0)
        pair_start = math.floor(start / pair + 1e-9) * pair
        return pair_start + float(swing_config.get("fraction", 0.5)) * pair
    return start + float(swing_config.get("legacy", 0.0)) * grid


def resolve_per_pad_timing_offsets(
    per_pad: dict | None, pads: list[dict]
) -> dict[int, float]:
    """Resolve a per-pad timing-offset map to absolute MIDI key -> milliseconds.

    Keys may be pad keys or kit pad names (``resolve_pad`` rules). Values may be
    a number in milliseconds or an object with ``timing_offset_ms``.
    """
    offsets: dict[int, float] = {}
    if not per_pad:
        return offsets
    if not isinstance(per_pad, dict):
        raise BridgeError(
            "per_pad must be an object mapping pad key or kit pad name to timing_offset_ms.",
            400,
            "bad_request",
        )
    for ref, val in per_pad.items():
        pad = resolve_pad(pads, ref)
        key = int(pad["key"])
        if isinstance(val, bool):
            raise BridgeError(
                f"per_pad['{ref}'] must be a number (ms) or {{'timing_offset_ms': number}}.",
                400,
                "bad_request",
            )
        if isinstance(val, (int, float)):
            ms = float(val)
        elif isinstance(val, dict):
            allowed = {"timing_offset_ms", "timingOffsetMs"}
            unknown = sorted(set(val) - allowed)
            if unknown:
                raise BridgeError(
                    f"per_pad['{ref}']: unknown field(s) {unknown}. Allowed: timing_offset_ms.",
                    400,
                    "bad_request",
                )
            raw = val.get("timing_offset_ms", val.get("timingOffsetMs", 0.0))
            if raw is None:
                raw = 0.0
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise BridgeError(
                    f"per_pad['{ref}'].timing_offset_ms must be a number (ms).",
                    400,
                    "bad_request",
                )
            ms = float(raw)
        else:
            raise BridgeError(
                f"per_pad['{ref}'] must be a number (ms) or {{'timing_offset_ms': number}}.",
                400,
                "bad_request",
            )
        if not math.isfinite(ms):
            raise BridgeError(
                f"per_pad['{ref}'] timing offset must be a finite number of milliseconds.",
                400,
                "bad_request",
            )
        if key in offsets and abs(offsets[key] - ms) > 1e-9:
            raise BridgeError(
                f"per_pad defines conflicting timing offsets for pad key {key}.",
                400,
                "bad_request",
            )
        offsets[key] = ms
    return offsets


def compute_hit_start_beats(
    hit: dict,
    step_beats: float,
    swing_config: dict,
    per_pad_offsets: dict[int, float],
    tempo: float,
) -> float:
    """Compute a hit's absolute start in beats before humanize jitter."""
    start = float(hit["step"]) * float(step_beats)
    start = apply_pattern_swing(start, swing_config)
    ms = float((per_pad_offsets or {}).get(int(hit["key"]), 0.0))
    if ms:
        start += ms * float(tempo) / 60000.0
    return max(0.0, start)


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
# Full-resolution note read + canonical micro-timing store
# ---------------------------------------------------------------------------


def _kit_key_bounds(track: dict) -> tuple[int, int]:
    try:
        kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
        keys = sorted(int(p["key"]) for p in kit.get("pads", []) if "key" in p)
        if keys:
            return keys[0], keys[-1]
    except Exception:
        pass
    return 0, 127


def _pattern_store_path(track_index: int, slot: int) -> Path:
    return PATTERNS_DIR / f"{int(track_index)}-{int(slot)}.json"


def load_pattern_store(track_index: int, slot: int) -> dict | None:
    try:
        return json.loads(_pattern_store_path(track_index, slot).read_text(encoding="utf-8"))
    except Exception:
        return None


def grid_signature(notes: list[dict], step: float = GRID_CANONICAL_STEP) -> str:
    sig = []
    for n in notes:
        x = int(round(float(n.get("startBeats", 0.0)) / step))
        vid = int(round(float(n.get("velocity", 0.0) or 0.0) * 127.0))
        dur = round(float(n.get("durationBeats", 0.0) or 0.0), 4)
        sig.append((x, int(n.get("key", 0)), vid, dur))
    sig.sort()
    return hashlib.sha1(json.dumps(sig, separators=(",", ":")).encode("utf-8")).hexdigest()


def save_pattern_store(
    track_index: int,
    slot: int,
    *,
    clip_name: str,
    loop_length: float,
    notes: list[dict],
    grid_notes: list[dict],
    grid_step: float = GRID_CANONICAL_STEP,
) -> None:
    _ensure_dirs()
    payload = {
        "schemaVersion": 1,
        "trackIndex": int(track_index),
        "slot": int(slot),
        "clipName": clip_name or "",
        "loopLength": float(loop_length or 0.0),
        "gridStep": float(grid_step),
        "gridSignature": grid_signature(grid_notes, grid_step),
        "noteCount": len(notes),
        "notes": notes,
        "savedAt": _now_iso(),
    }
    atomic_write_json(_pattern_store_path(track_index, slot), payload, overwrite=True)


def clear_pattern_store(track_index: int, slot: int) -> None:
    p = _pattern_store_path(track_index, slot)
    if p.exists():
        try:
            p.unlink()
        except Exception:
            pass


def _update_pattern_store_meta(
    track_index: int,
    slot: int,
    *,
    clip_name: str | None = None,
    loop_length: float | None = None,
) -> None:
    store = load_pattern_store(track_index, slot)
    if not store:
        return
    if clip_name is not None:
        store["clipName"] = clip_name
    if loop_length is not None:
        store["loopLength"] = float(loop_length)
    try:
        _ensure_dirs()
        atomic_write_json(_pattern_store_path(track_index, slot), store, overwrite=True)
    except Exception:
        pass


def read_clip_notes(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    key_min: int | None = None,
    key_max: int | None = None,
    step_size: float = GRID_CANONICAL_STEP,
    use_canonical: bool = True,
) -> dict:
    """Read all notes in a Clip Launcher slot (full loop, fine step grid).

    When the canonical micro-timing sidecar matches the live grid fingerprint, its
    exact start/velocity/duration values are returned (preserving sub-step timing
    written via .bwmcp). Otherwise the grid read is authoritative and a warning is
    included.
    """
    track, _ = resolve_track(track_name, track_index)
    if not (step_size > 0):
        raise BridgeError("step_size must be > 0.", 400, "bad_request")
    kmin_fallback, kmax_fallback = _kit_key_bounds(track)
    if key_min is None:
        key_min = kmin_fallback
    if key_max is None:
        key_max = kmax_fallback
    if key_min < 0 or key_max > 127 or key_max < key_min:
        raise BridgeError("key range must be 0..127 with key_max >= key_min.", 400, "bad_request")
    probe = _probe_clip(track["index"], slot, step_size)
    if not probe.get("exists"):
        raise BridgeError(f'Slot {slot} on "{track["name"]}" has no clip.', 404, "no_clip")
    loop_length = float(probe.get("loopLength", 4.0) or 4.0)
    steps = max(1, int(math.ceil(loop_length / step_size)))
    if steps > MAX_GRID_STEPS:
        raise BridgeError(
            f"Clip loop length {loop_length} at step_size {step_size} needs {steps} steps "
            f"(max {MAX_GRID_STEPS}); use a larger step_size.",
            400,
            "too_many_steps",
        )
    info = bridge_request(
        "GET",
        "/v1/clip/grid",
        query={
            "trackIndex": track["index"],
            "slot": int(slot),
            "stepSize": float(step_size),
            "steps": int(steps),
            "keyMin": int(key_min),
            "keyMax": int(key_max),
        },
        timeout=120,
    )
    grid_notes: list[dict] = []
    for n in info.get("notes", []):
        x = int(n.get("x", 0))
        y = int(n.get("y", 0))
        vel = float(n.get("velocity", 0.8) or 0.0)
        if vel > 1.0:
            vel = vel / 127.0
        vel = max(0.0, min(1.0, vel))
        dur = float(n.get("duration", 0.0) or 0.0)
        if dur <= 0:
            dur = step_size
        grid_notes.append(
            {
                "key": y,
                "startBeats": round(x * step_size, 6),
                "durationBeats": round(dur, 6),
                "velocity": round(vel, 6),
                "velocity127": int(max(1, min(127, round(vel * 127.0)))),
                "chance": n.get("chance"),
                "muted": bool(n.get("muted")),
                "channel": int(n.get("channel", 0) or 0),
            }
        )
    grid_notes.sort(key=lambda n: (n["startBeats"], n["key"]))
    clip = {
        "name": info.get("name") or "",
        "loopStart": info.get("loopStart"),
        "loopLength": info.get("loopLength", loop_length),
        "playStart": info.get("playStart"),
        "playStop": info.get("playStop"),
        "loopEnabled": info.get("loopEnabled"),
    }
    notes = grid_notes
    source = "grid"
    warning = None
    if use_canonical and abs(float(step_size) - GRID_CANONICAL_STEP) < 1e-9:
        store = load_pattern_store(track["index"], slot)
        if store:
            same_clip = ((store.get("clipName") or "") == (clip["name"] or "")) and abs(
                float(store.get("loopLength", 0.0) or 0.0) - loop_length
            ) < 1e-6
            if same_clip and store.get("gridSignature") == grid_signature(grid_notes, step_size):
                stored_notes = store.get("notes") or []
                if stored_notes:
                    enriched = []
                    for n in stored_notes:
                        vel = float(n.get("velocity", 0.8) or 0.0)
                        if vel > 1.0:
                            vel = vel / 127.0
                        vel = max(0.0, min(1.0, vel))
                        enriched.append(
                            {
                                "key": int(n.get("key", 0)),
                                "startBeats": round(float(n.get("startBeats", 0.0)), 6),
                                "durationBeats": round(float(n.get("durationBeats", 0.25) or 0.25), 6),
                                "velocity": round(vel, 6),
                                "velocity127": int(max(1, min(127, round(vel * 127.0)))),
                                "chance": n.get("chance"),
                                "muted": bool(n.get("muted")),
                                "channel": int(n.get("channel", 0) or 0),
                            }
                        )
                    enriched.sort(key=lambda n: (n["startBeats"], n["key"]))
                    notes = enriched
                    source = "canonical"
            else:
                warning = (
                    "canonical notes sidecar does not match the live clip; returning grid notes "
                    "(micro-timing finer than step_size may be unavailable)"
                )
    return {
        "ok": True,
        "track": {"index": track["index"], "name": track["name"]},
        "slot": int(slot),
        "clip": clip,
        "stepSize": float(step_size),
        "keyMin": int(key_min),
        "keyMax": int(key_max),
        "noteCount": len(notes),
        "gridNoteCount": len(grid_notes),
        "source": source,
        "warning": warning,
        "notes": notes,
    }


def _normalize_bwmcp_notes(notes: list[dict]) -> list[dict]:
    out: list[dict] = []
    for i, n in enumerate(notes):
        key = n.get("key", n.get("pitch"))
        if key is None:
            raise BridgeError(f"notes[{i}] is missing key/pitch.", 400, "bad_request")
        key = int(key)
        if not (0 <= key <= 127):
            raise BridgeError(f"notes[{i}].key must be 0..127.", 400, "bad_request")
        start = float(n.get("startBeats", n.get("start", 0.0)) or 0.0)
        if start < 0:
            raise BridgeError(f"notes[{i}].startBeats must be >= 0.", 400, "bad_request")
        dur = float(n.get("durationBeats", n.get("duration", 0.25)) or 0.25)
        if dur <= 0:
            raise BridgeError(f"notes[{i}].durationBeats must be > 0.", 400, "bad_request")
        vel = float(n.get("velocity", 0.8) if n.get("velocity") is not None else 0.8)
        if vel > 1.0:
            vel = vel / 127.0
        vel = max(0.001, min(1.0, vel))
        spec = {
            "key": key,
            "startBeats": round(start, 6),
            "durationBeats": round(dur, 6),
            "velocity": round(vel, 6),
            "releaseVelocity": 0.0,
            "channel": int(n.get("channel", 0) or 0),
        }
        chance = n.get("chance")
        if chance is not None:
            ch = float(chance)
            if ch > 1.0:
                ch = ch / 100.0
            if abs(ch - 1.0) > 1e-9:
                spec["chance"] = round(max(0.0, min(1.0, ch)), 6)
        if n.get("muted"):
            spec["muted"] = True
        out.append(spec)
    out.sort(key=lambda n: (n["startBeats"], n["key"]))
    return out


def _clamp_overlapping_durations(notes: list[dict]) -> list[dict]:
    """Clip durations so same-key notes do not overlap (Bitwig truncates these on load).

    Matching the importer's truncation keeps the canonical sidecar's durations consistent
    with what actually lands in the clip.
    """
    by_key: dict[int, list[dict]] = {}
    for n in notes:
        by_key.setdefault(int(n["key"]), []).append(n)
    for group in by_key.values():
        group.sort(key=lambda n: float(n["startBeats"]))
        for i, n in enumerate(group[:-1]):
            gap = float(group[i + 1]["startBeats"]) - float(n["startBeats"])
            if gap > 1e-6 and float(n["durationBeats"]) > gap:
                n["durationBeats"] = round(gap, 6)
    return notes


def _read_settled_grid_notes(
    track_index: int,
    slot: int,
    expected_count: int,
    *,
    attempts: int = 16,
    delay: float = 0.12,
) -> list[dict]:
    """Read the live grid until the note count matches and two reads agree.

    `.bwmcp` imports settle asynchronously; an immediate read can see a partial clip and
    poison the canonical sidecar's grid signature.
    """
    last_key = None
    last_notes: list[dict] = []
    for attempt in range(attempts):
        rb = read_clip_notes(
            slot, track_index=track_index, step_size=GRID_CANONICAL_STEP, use_canonical=False
        )
        grid_notes = rb["notes"]
        sig = [
            (
                n["key"],
                n["startBeats"],
                n["durationBeats"],
                n["velocity127"],
            )
            for n in grid_notes
        ]
        if len(grid_notes) == expected_count and sig == last_key:
            return grid_notes
        last_key = sig
        last_notes = grid_notes
        if attempt + 1 < attempts:
            time.sleep(delay)
    return last_notes


def import_notes_clip(
    track: dict,
    slot: int,
    notes: list[dict],
    *,
    name: str | None = None,
    length_beats: float | None = None,
    overwrite: bool = True,
    take_snapshot: bool = True,
    verify: bool = True,
    session: dict | None = None,
    focus_launcher: bool = True,
    shuffle: bool | None = None,
) -> dict:
    """Write exact notes to a .bwmcp and import into a Clip Launcher slot."""
    if shuffle is not None and not isinstance(shuffle, bool):
        raise BridgeError("shuffle must be a boolean or null.", 400, "bad_request")
    spec_notes = _clamp_overlapping_durations(_normalize_bwmcp_notes(notes))
    if not spec_notes:
        raise BridgeError("notes must not be empty.", 400, "empty_pattern")
    if session is None:
        try:
            session = bridge_request("GET", "/v1/session", timeout=10)
        except Exception:
            session = {}
    probe = _probe_clip(track["index"], int(slot))
    existing_name = probe.get("name") if probe.get("exists") else None
    if probe.get("exists") and not overwrite:
        raise BridgeError(
            f'Slot {slot} on "{track["name"]}" already contains a clip; set overwrite=true.',
            409,
            "slot_occupied",
        )
    snapshot = safe_snapshot(track, int(slot)) if (take_snapshot and probe.get("exists")) else None
    base_name = name or existing_name or f"Edited Pattern t{track['index']}s{slot}"
    clip_name = _unique_clip_name(base_name, existing_name)
    if length_beats is None:
        if probe.get("exists"):
            length = float(probe.get("loopLength", 4.0) or 4.0)
        else:
            max_end = max(float(n["startBeats"]) + float(n["durationBeats"]) for n in spec_notes)
            length = max(4.0, math.ceil(max_end / 4.0) * 4.0)
    else:
        length = float(length_beats)
    if length <= 0:
        raise BridgeError("length_beats must be > 0.", 400, "bad_request")
    time_sig = ((session or {}).get("transport", {}) or {}).get("timeSignature") or "4/4"
    spec = {
        "schemaVersion": 1,
        "type": "notes",
        "name": clip_name,
        "timeSignature": time_sig,
        "durationBeats": round(length, 6),
        "loopStartBeats": 0.0,
        "loopDurationBeats": round(length, 6),
        "loopEnabled": True,
        "notes": spec_notes,
    }
    _ensure_dirs()
    stamp = (
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-")
        + f"{int(time.time() * 1000) % 1000:03d}Z"
    )
    out_path = GENERATED_DIR / f"{stamp}-{_slug(clip_name)}-{random.randrange(36**4):04x}.bwmcp"
    atomic_write_json(out_path, spec, overwrite=True)
    res = bridge_request(
        "POST",
        "/v1/clip/import",
        body={
            "trackIndex": track["index"],
            "slot": int(slot),
            "path": str(out_path),
            "overwrite": bool(overwrite),
            "focusLauncher": bool(focus_launcher),
        },
        timeout=35,
    )
    imported_name = res.get("name", clip_name)
    settlement = _apply_import_settlement(
        track["index"],
        int(slot),
        requested_name=base_name,
        imported_name=imported_name,
        shuffle=shuffle,
    )
    actual_name = settlement["name"] or base_name
    actual_loop = float(res.get("loopLength", length) or length)
    record_clip_source(track["index"], int(slot), str(out_path), actual_name, actual_loop)
    result = {
        "ok": True,
        "track": {"index": track["index"], "name": track["name"]},
        "slot": int(slot),
        "clipName": actual_name,
        "loopLength": actual_loop,
        "settled": res.get("settled"),
        "notesWritten": len(spec_notes),
        "file": str(out_path),
        "snapshotId": snapshot["id"] if snapshot else None,
        "bitwigUndo": "The import/replacement is undoable in Bitwig (Ctrl+Z / transport undo).",
        **_focus_fields(res),
    }
    if shuffle is not None:
        result["shuffle"] = settlement.get("shuffle")
    if not verify and settlement.get("warnings"):
        result["warnings"] = settlement["warnings"]
    if verify:
        warnings: list[str] = list(settlement.get("warnings") or [])
        max_delta = None
        try:
            grid_notes = _read_settled_grid_notes(track["index"], int(slot), len(spec_notes))
            if len(grid_notes) == len(spec_notes):
                save_pattern_store(
                    track["index"],
                    int(slot),
                    clip_name=actual_name,
                    loop_length=actual_loop,
                    notes=spec_notes,
                    grid_notes=grid_notes,
                    grid_step=GRID_CANONICAL_STEP,
                )
            if len(grid_notes) != len(spec_notes):
                warnings.append(f"readback note count {len(grid_notes)} != written {len(spec_notes)}")
            else:
                spec_by_key: dict[int, list[float]] = {}
                grid_by_key: dict[int, list[float]] = {}
                for sn in spec_notes:
                    spec_by_key.setdefault(int(sn["key"]), []).append(float(sn["startBeats"]))
                for gn in grid_notes:
                    grid_by_key.setdefault(int(gn["key"]), []).append(float(gn["startBeats"]))
                if set(spec_by_key) != set(grid_by_key):
                    warnings.append("readback key set differs from written notes")
                else:
                    max_delta = 0.0
                    for k in spec_by_key:
                        s_list = sorted(spec_by_key[k])
                        g_list = sorted(grid_by_key[k])
                        if len(s_list) != len(g_list):
                            warnings.append(f"readback count mismatch for key {k}")
                            continue
                        for s0, g0 in zip(s_list, g_list):
                            # The live step read reports the grid cell a note starts in.
                            expected_cell = math.floor(s0 / GRID_CANONICAL_STEP + 1e-9) * GRID_CANONICAL_STEP
                            max_delta = max(max_delta, abs(expected_cell - g0))
                    if max_delta > 1e-6:
                        warnings.append(
                            f"readback start cell delta {max_delta:.4f} beats exceeds grid cell {GRID_CANONICAL_STEP}"
                        )
            result["readback"] = {
                "noteCount": len(grid_notes),
                "source": "grid",
                "maxGridDeltaBeats": round(max_delta, 4) if max_delta is not None else None,
            }
        except Exception as e:
            warnings.append(f"readback failed: {type(e).__name__}: {e}")
        result["warnings"] = warnings
        result["verified"] = len(warnings) == 0
    return result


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
    actual_loop = float(full.get("loopLength", loop_length) or loop_length)
    notes_exact = None
    try:
        raw_notes = full.get("notes", [])
        norm_for_sig = [
            {
                "startBeats": int(n.get("x", 0)) * SNAPSHOT_STEP_SIZE,
                "key": int(n.get("y", 0)),
                "velocity": float(n.get("velocity", 0.0) or 0.0),
                "durationBeats": float(n.get("duration", 0.0) or 0.0),
            }
            for n in raw_notes
        ]
        store = load_pattern_store(track["index"], slot) if abs(SNAPSHOT_STEP_SIZE - GRID_CANONICAL_STEP) < 1e-9 else None
        if (
            store
            and (store.get("clipName") or "") == clip_name
            and abs(float(store.get("loopLength", 0.0) or 0.0) - actual_loop) < 1e-6
            and store.get("gridSignature") == grid_signature(norm_for_sig, SNAPSHOT_STEP_SIZE)
        ):
            notes_exact = store.get("notes") or None
    except Exception:
        notes_exact = None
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
        "notesExact": notes_exact,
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
        "noteCount": len(snap.get("notesExact") or snap.get("notes", [])),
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
    exact = snap.get("notesExact")
    if exact:
        try:
            clip_meta = snap.get("clip") or {}
            loop_len = clip_meta.get("loopLength") or snap.get("loopLengthBeats") or 4.0
            res = import_notes_clip(
                track,
                slot,
                exact,
                name=clip_meta.get("name") or None,
                length_beats=float(loop_len),
                overwrite=True,
                take_snapshot=False,
                verify=True,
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
            final_name = (container or {}).get("name") if container and container.get("ok") else None
            final_loop = (container or {}).get("loopLength") if container and container.get("ok") else None
            _update_pattern_store_meta(
                snap["trackIndex"],
                slot,
                clip_name=final_name,
                loop_length=float(final_loop) if final_loop is not None else None,
            )
            return (
                f'Restored snapshot {snap["id"]} with exact micro-timed notes ({len(exact)} notes) '
                f'into "{track["name"]}" slot {slot} (clip "{res.get("clipName", "")}").'
                + extra
            )
        except Exception:
            pass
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
            clear_pattern_store(snap["trackIndex"], slot)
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
    clear_pattern_store(snap["trackIndex"], slot)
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
    """Temporary import name used only so /v1/clip/import can detect replacement.

    The exact requested name is restored by ``_apply_import_settlement`` once the
    bridge reports the import settled.
    """
    if not existing_name or base != existing_name:
        return base
    return f"{base} ({datetime.now().strftime('%H:%M:%S')})"


def _apply_import_settlement(
    track_index: int,
    slot: int,
    *,
    requested_name: str | None,
    imported_name: str | None,
    shuffle: bool | None = None,
) -> dict:
    """Restore the exact requested clip name and optional shuffle after import.

    ``.bwmcp`` imports may initially carry a temporary timestamped name (see
    ``_unique_clip_name``) and Bitwig can leave clip shuffle enabled. Once the
    import has settled, apply both through /v1/clip/properties and return its
    verified read-back.
    """
    body: dict = {"trackIndex": int(track_index), "slot": int(slot)}
    if requested_name is not None and requested_name != (imported_name or ""):
        body["name"] = requested_name
    if shuffle is not None:
        body["shuffle"] = bool(shuffle)
    if len(body) == 2:
        return {
            "name": imported_name if imported_name is not None else (requested_name or ""),
            "shuffle": None,
            "verified": True,
            "warnings": [],
            "updated": False,
        }
    res = bridge_request("POST", "/v1/clip/properties", body=body, timeout=25)
    out_name = res.get("name")
    if out_name is None:
        out_name = requested_name if "name" in body else (imported_name or "")
    out_shuffle = res.get("shuffle", shuffle)
    warnings = list(res.get("warnings") or [])
    verified = res.get("verified")
    if verified is None:
        verified = True
        if "name" in body and out_name != requested_name:
            verified = False
            warnings.append(
                f"name not applied: requested '{requested_name}', actual '{out_name}'"
            )
        if "shuffle" in body and bool(out_shuffle) != bool(shuffle):
            verified = False
            warnings.append(
                f"shuffle not applied: requested {bool(shuffle)}, actual {bool(out_shuffle)}"
            )
    return {
        "name": out_name,
        "shuffle": out_shuffle,
        "verified": bool(verified),
        "warnings": warnings,
        "updated": True,
    }


def _safe_abs_file(path: str) -> str:
    return str(resolve_audio_path(path))


def import_clip(
    slot: int,
    path: str,
    track_name: str | None = None,
    track_index: int | None = None,
    overwrite: bool = False,
    focus_launcher: bool = True,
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
            "focusLauncher": bool(focus_launcher),
        },
        timeout=35,
    )
    record_clip_source(
        track["index"], slot, abs_path, res.get("name") or "", res.get("loopLength")
    )
    clear_pattern_store(track["index"], slot)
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
        **_focus_fields(res),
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
    clear_pattern_store(track["index"], slot)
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
    slot: int | None = None,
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
    source_group_child_name: str | None = None,
    source_group_child_index: int | None = None,
    source_clip_index: int | None = None,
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
    if not math.isfinite(float(stop_margin_beats)) or float(stop_margin_beats) < 0:
        raise BridgeError("stop_margin_beats must be >= 0", 400, "bad_request")
    if not math.isfinite(float(stop_lead_sec)) or float(stop_lead_sec) < 0:
        raise BridgeError("stop_lead_sec must be >= 0", 400, "bad_request")
    has_source_child = (
        source_group_child_name is not None or source_group_child_index is not None
    )
    if has_source_child:
        if source_group_child_name is not None and (
            not isinstance(source_group_child_name, str) or not source_group_child_name.strip()
        ):
            raise BridgeError("source_group_child_name must be a non-empty string", 400, "bad_request")
        if source_group_child_index is not None and (
            isinstance(source_group_child_index, bool)
            or not isinstance(source_group_child_index, int)
            or source_group_child_index < 0
        ):
            raise BridgeError(
                "source_group_child_index must be a non-negative integer", 400, "bad_request"
            )
        if source_clip_index is not None and (
            isinstance(source_clip_index, bool)
            or not isinstance(source_clip_index, int)
            or source_clip_index < 0
        ):
            raise BridgeError(
                "source_clip_index must be a non-negative integer", 400, "bad_request"
            )
        if slot is not None:
            raise BridgeError(
                "slot cannot be combined with source_group_child_name/index",
                400,
                "bad_request",
            )
        if mode == "realtime":
            raise BridgeError(
                "source group-child printing is offline-only; use mode=auto or offline",
                400,
                "bad_request",
            )
        if end_beats is None:
            raise BridgeError(
                "end_beats is required when printing from a source group child",
                400,
                "bad_request",
            )
    elif slot is None or int(slot) < 0:
        raise BridgeError("slot >= 0 is required", 400, "bad_request")
    track, session = resolve_track(track_name, track_index)
    if has_source_child:
        start = float(start_beats)
        end = float(end_beats)
        if not (end > start):
            raise BridgeError("end_beats must be greater than start_beats", 400, "bad_request")
        tempo = float(session.get("transport", {}).get("tempo", 120.0) or 120.0)
        body = {
            "trackIndex": track["index"],
            "startBeats": start,
            "endBeats": end,
            "apply": True,
            "replaceOverlapping": bool(replace_overlapping),
            "sourceClipIndex": int(source_clip_index or 0),
        }
        if source_group_child_name is not None:
            body["sourceGroupChildName"] = source_group_child_name.strip()
        if source_group_child_index is not None:
            body["sourceGroupChildIndex"] = int(source_group_child_index)
        if name:
            body["name"] = name
        res = bridge_request("POST", "/v1/5.2/arranger/clip/print", body=body, timeout=60.0)
        res["ok"] = bool(res.get("ok", True))
        res["mode"] = "offline"
        res["track"] = {"index": track["index"], "name": track["name"]}
        res["source"] = {
            "kind": "group_child",
            "name": source_group_child_name,
            "index": source_group_child_index,
            "clipIndex": int(source_clip_index or 0),
        }
        res["startBeats"] = start
        res["endBeats"] = end
        res["durationBeats"] = round(end - start, 4)
        res["tempo"] = tempo
        return res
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
        launch_res = transport(
            "launchClip", track_index=track["index"], slot=int(slot), focus_launcher=False
        )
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
    repeat_grid: bool = False,
    grid: dict[str, str] | None = None,
    hits: list[dict] | None = None,
    name: str | None = None,
    swing: float = 0.0,
    humanize: float = 0.0,
    timing_jitter_ms: float | None = None,
    velocity_jitter: float | None = None,
    seed: int | None = None,
    sync: str = "auto",
    focus_launcher: bool = True,
    swing_grid_beats: float | None = None,
    swing_percent: float | None = None,
    per_pad: dict | None = None,
    shuffle: bool | None = None,
) -> dict:
    """Write a drum pattern to a Clip Launcher slot.

    ``grid`` maps pad names to step strings ('.'/' ' rest, 'X' 1.0, 'x' 0.8,
    'o' 0.6, 'g' 0.3, '1'-'9' = n/9). ``hits`` is a list of dicts with:
      - ``key`` (int 0..127) or ``pad`` / ``pad_name`` (kit pad name)
      - ``step`` (float >=0 in step_beats units) or ``startBeats`` /
        ``start_beats`` / ``beat`` (absolute beats)
      - ``velocity`` (0..1, or int 1..127, default 0.8)
      - ``durationBeats`` / ``duration_beats`` / ``duration`` (beats >0,
        default step_beats), optional ``chance`` (0..1), ``muted`` (bool).

    ``repeat_grid=True`` tiles the grid every ``grid_steps * step_beats`` beats
    across ``length_beats`` before swing, per-pad offsets, and humanize jitter
    are applied; ``length_beats`` must be an exact multiple of the grid span.
    Without it, a grid shorter than the loop returns a ``grid_shorter_than_length``
    warning. Responses include ``perPadCounts`` and ``patternSpanBeats``.

    Swing: ``swing_percent=56`` with ``swing_grid_beats=0.5`` (8th-note pairs)
    places beats at 0.0, 0.56, 1.0, 1.56 (50 = straight, 66.7 = triplet);
    ``swing_grid_beats=0.25`` swings 16th pairs. Legacy ``swing`` is a fraction
    of ``swing_grid_beats`` added to odd subdivisions (kept for compatibility).
    ``per_pad`` maps pad key/name to milliseconds or ``{'timing_offset_ms': ms}``
    (e.g. ``{'606 Snare': 14}``). Nonzero swing/per-pad/humanize forces the
    .bwmcp import path automatically; ``sync='grid'`` rejects micro-timing.
    ``shuffle`` explicitly sets clip shuffle; when omitted it defaults to ``False``
    for .bwmcp imports that carry explicit micro-timing (swing, per-pad offsets,
    humanize/jitter, or fractional hits) so Global Groove cannot alter the written
    timing. The exact requested ``name`` is restored once the import settles.
    """
    if not grid and not hits:
        raise BridgeError("Provide grid (pad name -> step string) or a non-empty hits array.", 400, "bad_request")
    if shuffle is not None and not isinstance(shuffle, bool):
        raise BridgeError("shuffle must be a boolean or null.", 400, "bad_request")
    track, session = resolve_track(track_name, track_index, require_drum_pads=True)
    mode_l = (mode or "replace").lower()
    if mode_l not in ("replace", "merge"):
        raise BridgeError('mode must be "replace" or "merge"', 400, "bad_request")
    if not (step_beats > 0) or not math.isfinite(float(step_beats)):
        raise BridgeError("step_beats must be > 0", 400, "bad_request")
    if not isinstance(focus_launcher, bool):
        raise BridgeError("focus_launcher must be a boolean", 400, "bad_request")
    if not isinstance(repeat_grid, bool):
        raise BridgeError("repeat_grid must be a boolean", 400, "bad_request")
    swing_cfg = resolve_swing_config(swing, swing_percent, swing_grid_beats, step_beats)
    tempo = float(session.get("transport", {}).get("tempo", 120.0) or 120.0)
    kit = bridge_request("GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20)
    pads = kit.get("pads", [])
    per_pad_offsets = resolve_per_pad_timing_offsets(per_pad, pads)
    per_pad_active = any(abs(ms) > 1e-9 for ms in per_pad_offsets.values())

    grid_hits: list[dict] = []
    hit_hits: list[dict] = []
    grid_steps = 0
    if grid:
        parsed, grid_steps = parse_grid(grid, pads, step_beats)
        grid_hits.extend(parsed)
    if hits:
        hit_hits.extend(parse_hits(hits, pads, step_beats))
    all_hits = grid_hits + hit_hits
    if not all_hits:
        raise BridgeError(
            "The pattern contains no hits. Use delete_clip to remove a clip or include at least one hit.",
            400,
            "empty_pattern",
        )
    has_fractional_hits = any(abs(h["step"] - round(h["step"])) > 1e-6 for h in all_hits)

    human = float(humanize or 0.0)
    timing_ms = timing_jitter_ms if timing_jitter_ms is not None else (human * 10.0 if human > 0 else 0.0)
    vel_jitter = velocity_jitter if velocity_jitter is not None else (human * 0.12 if human > 0 else 0.0)
    has_micro = bool(swing_cfg["active"]) or per_pad_active or timing_ms > 0 or vel_jitter > 0
    has_explicit_micro = has_micro or has_fractional_hits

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
        if has_micro:
            raise BridgeError(
                "swing_percent/swing/per_pad timing offsets/humanize require the .bwmcp import path; "
                "use sync:'auto' or sync:'import'.",
                400,
                "bad_request",
            )
        if has_fractional_hits:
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
        extra = max([ms * tempo / 60000.0 for ms in per_pad_offsets.values()] + [0.0])
        if swing_cfg.get("active"):
            if swing_cfg.get("mode") == "percent":
                extra += max(0.0, float(swing_cfg["fraction"]) * float(swing_cfg["pairBeats"]) - float(swing_cfg["gridBeats"]))
            else:
                extra += max(0.0, float(swing_cfg.get("legacy", 0.0)) * float(swing_cfg["gridBeats"]))
        max_end = max(h["step"] * step_beats + h.get("durationBeats", step_beats) for h in all_hits) + max(0.0, extra)
        length = max(4.0, math.ceil(max_end))
    if length <= 0:
        raise BridgeError("length_beats must be > 0", 400, "bad_request")

    grid_span_beats = float(grid_steps) * float(step_beats) if grid_steps > 0 else 0.0
    repeat_copies = 1
    if repeat_grid:
        if not grid or grid_steps <= 0 or grid_span_beats <= 0:
            raise BridgeError(
                "repeat_grid=true requires grid with at least one step.",
                400,
                "bad_request",
            )
        ratio = length / grid_span_beats
        copies = int(round(ratio))
        if copies < 1 or abs(ratio - copies) > 1e-6:
            raise BridgeError(
                f"repeat_grid=true requires length_beats ({_format_beats(length)}) to be an "
                f"exact multiple of the grid span ({_format_beats(grid_span_beats)} beats).",
                400,
                "bad_request",
            )
        repeat_copies = copies
        if copies > 1:
            tiled_grid_hits: list[dict] = []
            for copy_idx in range(copies):
                step_offset = copy_idx * grid_steps
                for h in grid_hits:
                    if copy_idx == 0:
                        tiled_grid_hits.append(h)
                    else:
                        tiled = dict(h)
                        tiled["step"] = float(h["step"]) + float(step_offset)
                        tiled_grid_hits.append(tiled)
            grid_hits = tiled_grid_hits
            all_hits = grid_hits + hit_hits

    effective_grid_span_beats = grid_span_beats * repeat_copies
    warnings: list[str] = []
    if grid and effective_grid_span_beats + 1e-9 < length:
        warnings.append(
            f"grid_shorter_than_length: grid covers {_format_beats(effective_grid_span_beats)} beats "
            f"of the {_format_beats(length)}-beat loop "
            f"(beats {_format_beats(effective_grid_span_beats)}..{_format_beats(length)} are empty)"
        )

    hit_span_beats = max(
        (
            float(h["step"]) * float(step_beats)
            + float(h.get("durationBeats") or step_beats)
            for h in all_hits
        ),
        default=0.0,
    )
    pattern_span_beats = round(max(effective_grid_span_beats, hit_span_beats), 6)

    counts_by_key: dict[int, int] = {}
    for h in all_hits:
        key = int(h["key"])
        counts_by_key[key] = counts_by_key.get(key, 0) + 1
    per_pad_counts: dict[str, int] = {}
    seen_keys: set[int] = set()
    for p in pads:
        try:
            key = int(p.get("key"))
        except (TypeError, ValueError):
            continue
        if key in counts_by_key and key not in seen_keys:
            label = str(p.get("name") or key)
            per_pad_counts[label] = per_pad_counts.get(label, 0) + counts_by_key[key]
            seen_keys.add(key)
    for key in sorted(counts_by_key):
        if key not in seen_keys:
            label = str(key)
            per_pad_counts[label] = per_pad_counts.get(label, 0) + counts_by_key[key]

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
                "focusLauncher": bool(focus_launcher),
            },
            timeout=25,
        )
        clear_clip_source(track["index"], slot)
        clear_pattern_store(track["index"], slot)
        grid_settlement = None
        if shuffle is not None:
            grid_settlement = _apply_import_settlement(
                track["index"],
                int(slot),
                requested_name=None,
                imported_name=None,
                shuffle=shuffle,
            )
        result = {
            "ok": True,
            "sync": "grid",
            "track": {"index": track["index"], "name": track["name"]},
            "slot": slot,
            "mode": mode_l,
            "stepBeats": step_beats,
            "notesWritten": len(notes),
            "perPadCounts": per_pad_counts,
            "patternSpanBeats": pattern_span_beats,
            "warnings": list(warnings),
            "writeVerified": res.get("writeVerified"),
            "clip": res.get("clip"),
            "snapshotId": snap_id,
            "note": "Grid writes are NOT in Bitwig's Undo stack; use restore_snapshot(snapshot_id) to revert.",
            **_focus_fields(res),
        }
        if grid_settlement is not None:
            result["shuffle"] = grid_settlement.get("shuffle")
            result["clipPropertiesVerified"] = grid_settlement.get("verified")
            if grid_settlement.get("warnings"):
                result["warnings"].extend(grid_settlement["warnings"])
        return result

    # Import path: .bwmcp notes preserves micro-timing and is undoable in Bitwig.
    rng = random.Random(seed) if seed is not None else random.Random()
    jitter_beats = timing_ms * tempo / 60000.0

    notes = []
    for h in all_hits:
        start = compute_hit_start_beats(h, step_beats, swing_cfg, per_pad_offsets, tempo)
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
            "focusLauncher": bool(focus_launcher),
        },
        timeout=35,
    )
    imported_name = res.get("name", clip_name)
    effective_shuffle = shuffle
    if effective_shuffle is None and has_explicit_micro:
        effective_shuffle = False
    settlement = _apply_import_settlement(
        track["index"],
        int(slot),
        requested_name=base_name,
        imported_name=imported_name,
        shuffle=effective_shuffle,
    )
    actual_name = settlement["name"] or base_name
    actual_loop = res.get("loopLength", length)
    record_clip_source(track["index"], slot, str(out_path), actual_name, actual_loop)
    try:
        rb = read_clip_notes(slot, track_index=track["index"], use_canonical=False)
        save_pattern_store(
            track["index"],
            slot,
            clip_name=actual_name,
            loop_length=actual_loop,
            notes=notes,
            grid_notes=rb["notes"],
        )
    except Exception:
        clear_pattern_store(track["index"], slot)
    timing_bits = []
    if swing_cfg.get("active"):
        if swing_cfg.get("mode") == "percent":
            timing_bits.append(
                f"swing {float(swing_cfg['percent']):.1f}% of {float(swing_cfg['pairBeats']):g}-beat pair "
                f"(grid {float(swing_cfg['gridBeats']):g} beats)"
            )
        else:
            timing_bits.append(
                f"swing legacy +{float(swing_cfg.get('legacy', 0.0)):.3f} * "
                f"{float(swing_cfg['gridBeats']):g}-beat grid on odd subdivisions"
            )
    if per_pad_active:
        labels = {int(p["key"]): str(p.get("name", "")) for p in pads}
        parts = [
            f"{labels.get(k, str(k))} {ms:+.1f} ms"
            for k, ms in sorted(per_pad_offsets.items())
            if abs(ms) > 1e-9
        ]
        timing_bits.append("per-pad timing: " + ", ".join(parts))
    if timing_ms > 0:
        timing_bits.append(f"timing ±{timing_ms:.1f} ms")
    if vel_jitter > 0:
        timing_bits.append(f"velocity ±{vel_jitter:.2f}")
    if seed is not None:
        timing_bits.append(f"seed {seed}")
    result = {
        "ok": True,
        "sync": "import",
        "track": {"index": track["index"], "name": track["name"]},
        "slot": slot,
        "clipName": actual_name,
        "loopBeats": actual_loop,
        "settled": res.get("settled"),
        "notesWritten": len(notes),
        "perPadCounts": per_pad_counts,
        "patternSpanBeats": pattern_span_beats,
        "microTiming": timing_bits,
        "file": str(out_path),
        **_focus_fields(res),
        "snapshotId": snap_id,
        "note": 'Bitwig Undo can revert this insertion (transport action "undo"); restore_snapshot(snapshot_id) also restores the prior clip.',
    }
    if effective_shuffle is not None:
        result["shuffle"] = settlement.get("shuffle")
    result["clipPropertiesVerified"] = settlement.get("verified")
    result["warnings"] = list(warnings)
    if settlement.get("warnings"):
        result["warnings"].extend(settlement["warnings"])
    return result
