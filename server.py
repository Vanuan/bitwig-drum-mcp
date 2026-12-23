"""drum-mcp — Python FastMCP server for Bitwig Drum Machine control and local DSP."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Literal

# Ensure sibling modules import when launched as `python server.py`.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mcp.server.fastmcp import FastMCP  # noqa: E402
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from bitwig_core_mcp.paths import PathResolutionError  # noqa: E402

import analysis  # noqa: E402
import bitwig  # noqa: E402
import drums  # noqa: E402
import jobs  # noqa: E402
import samples  # noqa: E402
from common import (  # noqa: E402
    BRIDGE_BASE,
    WORK_DIR,
    BridgeError,
    asset_roots,
    audio_root,
    audio_root_source,
    list_audio_files as _list_audio_files,
    project_samples_dir,
    samples_dir,
)

mcp = FastMCP(
    "drum-mcp",
    instructions=(
        "MCP server for Bitwig Studio 5.2 Drum Machine control (over the local DrumsMCP bridge "
        "at 127.0.0.1:8182) plus local CPU audio DSP: WAV-to-drum-pattern matching and "
        "instrument/audio analysis. Pad names always come from inspect_drum_kit; never assume "
        "General MIDI. Before replacing a clip, overwrite defaults to false; snapshots restore "
        "prior clips (step-grid writes are not in Bitwig's Undo stack, .bwmcp imports are). Audio "
        "paths may be absolute or relative to the configured audio root. Two-take vocal alignment "
        "is provided by the separate voice-mcp server; its .bwmcp output can be imported here with "
        "import_clip. Canonical core tools also include launch_scene, read_clip, write_clip, "
        "list_devices, and set_device_param; scene launches may start playback, device tools may "
        "change selection/focus, and clip grid writes are not in Bitwig's Undo stack."
    ),
    log_level="WARNING",
)


def _pretty(result) -> str:
    return json.dumps(result, indent=2, default=str)


def _canonical_tool(fn, *args, **kwargs) -> str:
    """Run a canonical core wrapper and return its structured JSON result/error."""
    try:
        return _pretty(fn(*args, **kwargs))
    except BridgeError as e:
        code = e.code or ("backend_unavailable" if e.status is None else "internal_error")
        payload = {
            "ok": False,
            "backend": "bitwig",
            "error": code,
            "message": str(e),
        }
        raise ToolError(json.dumps(payload, indent=2))
    except Exception as e:
        payload = {
            "ok": False,
            "backend": "bitwig",
            "error": "internal_error",
            "message": f"{type(e).__name__}: {e}",
        }
        raise ToolError(json.dumps(payload, indent=2))


# ---------------------------------------------------------------------------
# Bitwig bridge tools
# ---------------------------------------------------------------------------

@mcp.tool(
    title="Spec capabilities",
    description=(
        "Advertise the implemented bitwig-mcp-core/v0 capabilities, the optional "
        "bitwig-drum-mcp-profile/v0 profile, and workflow extensions."
    ),
)
def capabilities() -> str:
    from bitwig_core_mcp import core as bitwig_core

    return _pretty(
        bitwig_core.capabilities_payload(
            server_name="drumsmcp",
            server_version="1.0.0",
            profiles=["bitwig-drum-mcp-profile/v0"],
            extensions=[
                "bitwig-mcp-ext-dsp/v0",
                "bitwig-mcp-ext-async/v0",
                "bitwig-mcp-ext-audio-warp/v0",
                "bitwig-mcp-ext-verification/v0",
            ],
            capabilities=[*bitwig_core.CAPABILITY_TAGS, "media"],
            conformance="declared",
        )
    )


@mcp.tool(
    title="Bitwig bridge health",
    description="Check the DrumsMCP Bitwig extension at 127.0.0.1:8182: host/app version, API version, importer extension and transport state.",
)
def bridge_health() -> str:
    try:
        return _pretty(bitwig.bridge_health())
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Server status (canonical)",
    description=(
        "Structured bitwig-mcp-core/v0 server status: host/app version, API version, "
        "importer extension, connection state and transport state."
    ),
)
def server_status() -> str:
    return _canonical_tool(bitwig.server_status)


@mcp.tool(
    title="Bitwig session overview",
    description="List transport state, all tracks (with Drum Machine flag, mute/solo/volume), scenes, and occupied clip slots.",
)
def get_session() -> str:
    try:
        return bitwig.get_session()
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Current project",
    description=(
        "Return the currently opened Bitwig project: name from the host, modified flag, "
        "projectBinding (file|untitled|ambiguous|unknown), resolved .bwproject path, "
        "project directory, recordings directory, project samples directory, and managed "
        "samples directory. Read-only. The live project name is read from GET /v1/project "
        "on every call; project roots are discovered from Bitwig's own prefs (with optional "
        "BITWIG_PROJECTS_ROOTS / BITWIG_PROJECT_OVERRIDE overrides). pathResolved=false "
        "means the project file was not found."
    ),
)
def get_project() -> str:
    return _canonical_tool(bitwig.get_project)


@mcp.tool(
    title="List audio files",
    description=(
        "Enumerate audio files under scope='project', 'recordings', 'samples', or 'assets' "
        "(Bitwig-discovered library/sound-content roots, plus optional BITWIG_ASSET_ROOTS). "
        "Optional glob pattern, subdir (relative), recursive, sort, and limit. Returns short "
        "fileId handles (rec:/smp:/proj:/asset:) usable as file_ref/wav_path by DSP tools; "
        "include_metadata reads headers with soundfile.info only. Read-only."
    ),
)
def list_audio_files(
    scope: Literal["project", "recordings", "samples", "assets"] = "recordings",
    pattern: str | None = None,
    sort: Literal["mtime_desc", "mtime", "name", "path", "duration"] = "mtime_desc",
    limit: int = 50,
    include_metadata: bool = True,
    subdir: str | None = None,
    recursive: bool = True,
    extensions: list[str] | None = None,
    name_contains: str | None = None,
) -> str:
    try:
        return _pretty(
            _list_audio_files(
                scope=scope,
                pattern=pattern,
                sort=sort,
                limit=limit,
                include_metadata=include_metadata,
                subdir=subdir,
                recursive=recursive,
                extensions=extensions,
                name_contains=name_contains,
            )
        )
    except PathResolutionError as e:
        payload = {"ok": False, "error": e.code, "message": str(e)}
        if e.details:
            payload["details"] = e.details
        raise ToolError(json.dumps(payload, indent=2))
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="List tracks (canonical)",
    description=(
        "Structured bitwig-mcp-core/v0 track list: index, name, type, Drum Machine flag, "
        "mute, solo and normalized volume."
    ),
)
def list_tracks() -> str:
    return _canonical_tool(bitwig.list_tracks)


@mcp.tool(
    title="List scenes (canonical)",
    description=(
        "Structured bitwig-mcp-core/v0 scene list: index, name, whether the scene has any "
        "occupied clip slots, and occupied track count."
    ),
)
def list_scenes() -> str:
    return _canonical_tool(bitwig.list_scenes)


@mcp.tool(
    title="Launch clip (canonical)",
    description=(
        "Launch a Clip Launcher slot on a resolved track. This may start transport playback; "
        "returns the launched state and settled transport state."
    ),
)
def launch_clip(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
) -> str:
    return _canonical_tool(
        bitwig.launch_clip,
        slot=slot,
        track_name=track_name,
        track_index=track_index,
    )


@mcp.tool(
    title="Launch scene (canonical)",
    description=(
        "Launch a scene by scene_index or scene_name. If both are supplied they must resolve to "
        "the same scene. Launching a scene may start transport playback and affects every track "
        "in the scene; empty scenes are valid. Returns the resolved scene and settled transport "
        "state."
    ),
)
def launch_scene(
    scene_index: int | None = None,
    scene_name: str | None = None,
) -> str:
    return _canonical_tool(
        bitwig.launch_scene,
        scene_index=scene_index,
        scene_name=scene_name,
    )


@mcp.tool(
    title="Read clip notes (canonical)",
    description=(
        "Read a Clip Launcher slot's metadata and MIDI notes. Read-only; may change track/clip "
        "selection and cursor focus. Empty slots return occupied=false, contentType='unknown', "
        "clip=null, notes=[]. Note starts are read on a step_size grid (default 0.0625 beats; "
        "max 1024 scanned steps) and returned in quarter-note beats. Audio clips return metadata "
        "with notes=[]."
    ),
)
def read_clip(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    include_notes: bool = True,
    key_min: int | None = None,
    key_max: int | None = None,
    step_size: float = 0.0625,
) -> str:
    return _canonical_tool(
        bitwig.read_clip,
        slot=slot,
        track_name=track_name,
        track_index=track_index,
        include_notes=include_notes,
        key_min=key_min,
        key_max=key_max,
        step_size=step_size,
    )


@mcp.tool(
    title="Write clip notes (canonical)",
    description=(
        "Write MIDI notes into a Clip Launcher slot, creating the clip if empty. Provides notes "
        "(pitch 0..127, startBeats>=0, durationBeats>0, velocity 1..127 or normalized 0..1, "
        "optional channel 0..15). overwrite defaults to false: an occupied slot returns "
        "slot_occupied without mutation. mode replace clears existing notes; merge adds notes to "
        "the existing clip. Validates the full batch before writing; duplicate pitch/start/channel "
        "notes are rejected. noteCount is notes written in this call. Starts are quantized to a "
        "fine bridge step grid (1/256 beat when the clip fits); grid writes are NOT in Bitwig's "
        "Undo stack."
    ),
)
def write_clip(
    slot: int,
    notes: list[dict],
    track_name: str | None = None,
    track_index: int | None = None,
    overwrite: bool = False,
    mode: Literal["replace", "merge"] = "replace",
    name: str | None = None,
    length_beats: float | None = None,
) -> str:
    return _canonical_tool(
        bitwig.write_clip,
        slot=slot,
        notes=notes,
        track_name=track_name,
        track_index=track_index,
        overwrite=overwrite,
        mode=mode,
        name=name,
        length_beats=length_beats,
    )


@mcp.tool(
    title="List devices (canonical)",
    description=(
        "List devices on a resolved track, or on the selected track when no selector is given "
        "(no selected track -> precondition_failed). Bounded to the first 8 devices per track "
        "and the bridge's 64-track bank. include_parameters reads the active remote-control "
        "page (up to 8 params) and may change selected track/device/page focus; otherwise "
        "read-only."
    ),
)
def list_devices(
    track_name: str | None = None,
    track_index: int | None = None,
    include_parameters: bool = False,
) -> str:
    return _canonical_tool(
        bitwig.list_devices,
        track_name=track_name,
        track_index=track_index,
        include_parameters=include_parameters,
    )


@mcp.tool(
    title="Set device parameter (canonical)",
    description=(
        "Set one device parameter by normalized value 0..1. Resolves track (or selected track), "
        "device by device_index/device_name (omitted -> first instrument/device on the resolved "
        "track; precondition_failed when absent), and parameter by param_index/param_name on the "
        "active remote-control page (optional page_index). All targets and value/expected_current "
        "are validated before writing. expected_current mismatch -> precondition_failed with no "
        "write (tolerance 1e-4). May change selected track/device/page focus; returns observed "
        "value and verification=verified when read back, otherwise acknowledged."
    ),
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
) -> str:
    return _canonical_tool(
        bitwig.set_device_param,
        value=value,
        track_name=track_name,
        track_index=track_index,
        device_index=device_index,
        device_name=device_name,
        param_index=param_index,
        param_name=param_name,
        page_index=page_index,
        expected_current=expected_current,
    )


@mcp.tool(
    title="Assign Drum Machine to track",
    description=(
        "Insert a Drum Machine device on an Instrument track using the public Extension API. "
        "Resolve the track by track_name or track_index. position is end (default), start, "
        "before, after, or replace; before/after/replace require device_index or device_name "
        "to identify the existing device. Returns the resolved track and inserted/replaced "
        "device info with index/name/preset/hasDrumPads."
    ),
)
def assign_drum_machine(
    track_name: str | None = None,
    track_index: int | None = None,
    position: Literal["end", "start", "before", "after", "replace"] = "end",
    device_index: int | None = None,
    device_name: str | None = None,
) -> str:
    return _canonical_tool(
        bitwig.assign_drum_machine,
        track_name=track_name,
        track_index=track_index,
        position=position,
        device_index=device_index,
        device_name=device_name,
    )


@mcp.tool(
    title="Load sample to Drum Machine pad",
    description=(
        "Load an audio file onto a Drum Machine pad using the public DrumPad.insertionPoint().insertFile "
        "API. With pad_key/pad_name omitted, picks the first free pad key (prefers 36..127). "
        "On an empty pad this creates the pad and a Sampler device and names the pad after the sample; "
        "on an occupied pad it replaces the existing sampler sample only when overwrite=true "
        "(otherwise 409 pad_occupied). The inserted sample path must be inside the configured "
        "read roots (project samples/recordings, managed samples, or discovered Bitwig asset roots). "
        "Returns padKey, before/after pad and sample names, created/replaced state, and verified readback."
    ),
)
def load_sample_to_pad(
    sample_path: str,
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    overwrite: bool = False,
    expected_name: str | None = None,
) -> str:
    return _canonical_tool(
        bitwig.load_sample_to_pad,
        sample_path=sample_path,
        track_name=track_name,
        track_index=track_index,
        pad_key=pad_key,
        pad_name=pad_name,
        overwrite=overwrite,
        expected_name=expected_name,
    )


@mcp.tool(
    title="Inspect Drum Machine kit",
    description="Read the Drum Machine on a track: populated pads (MIDI key, name, mute, solo, volume, pan) and the active remote-control page. Pad names are kit-specific — always use this instead of assuming General MIDI.",
)
def inspect_drum_kit(track_name: str | None = None, track_index: int | None = None) -> str:
    try:
        return bitwig.inspect_drum_kit(track_name=track_name, track_index=track_index)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Set pad or macro parameters",
    description=(
        "Change pad mute/solo/volume/pan/name (by pad_key or pad_name), clear all pad "
        "mutes/solos, and/or set a Drum Machine remote control (param_index or param_name, "
        "value 0..1). Volume and value are normalized 0..1; pan is -1..1."
    ),
)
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
    try:
        return bitwig.set_drum_params(
            track_name=track_name,
            track_index=track_index,
            pad_key=pad_key,
            pad_name=pad_name,
            mute=mute,
            solo=solo,
            volume=volume,
            pan=pan,
            pad_label=pad_label,
            clear_pad_mutes=clear_pad_mutes,
            clear_pad_solos=clear_pad_solos,
            param_index=param_index,
            param_name=param_name,
            value=value,
            page_index=page_index,
        )
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Read drum pattern",
    description="Read a clip slot's step grid and return an ASCII pattern with kit pad names (velocity chars: X accent, x hit, o medium, g ghost, . rest). Also returns clip metadata.",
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
    try:
        return bitwig.read_drum_pattern(
            slot=slot,
            track_name=track_name,
            track_index=track_index,
            step_size=step_size,
            steps=steps,
            key_min=key_min,
            key_max=key_max,
            include_notes=include_notes,
        )
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Write drum pattern",
    description=(
        "Write a drum pattern into a Clip Launcher slot. Provide grid (pad name -> step string, e.g. "
        "{'Kick':'x...x...x...x...'}) or hits. By default uses the step grid via /v1/clip/grid; when name, "
        "swing, humanize, timing_jitter_ms or velocity_jitter is set (or sync:'import'), it writes a "
        ".bwmcp file and imports it so micro-timing survives and Bitwig Undo applies. overwrite defaults "
        "to false; a snapshot of the prior clip is saved before any replacement. Grid chars: '.' '-' rest, "
        "'X' accent 1.0, 'x' hit 0.8, 'o' medium 0.6, 'g' ghost 0.3, digits '1'-'9' = velocity/9."
    ),
)
def write_drum_pattern(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    overwrite: bool = False,
    mode: Literal["replace", "merge"] = "replace",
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
    sync: Literal["auto", "grid", "import"] = "auto",
) -> str:
    try:
        result = bitwig.write_drum_pattern(
            slot=slot,
            track_name=track_name,
            track_index=track_index,
            overwrite=overwrite,
            mode=mode,
            step_beats=step_beats,
            length_beats=length_beats,
            grid=grid,
            hits=hits,
            name=name,
            swing=swing,
            humanize=humanize,
            timing_jitter_ms=timing_jitter_ms,
            velocity_jitter=velocity_jitter,
            seed=seed,
            sync=sync,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Import clip file into slot",
    description="Import a .bwmcp, .mid or .wav file into a Clip Launcher slot via the bridge's insertFile path (undoable in Bitwig). overwrite defaults to false; a snapshot is saved first when replacing a Drum Machine clip.",
)
def import_clip(
    slot: int,
    path: str,
    track_name: str | None = None,
    track_index: int | None = None,
    overwrite: bool = False,
) -> str:
    try:
        return _pretty(
            bitwig.import_clip(
                slot=slot,
                path=path,
                track_name=track_name,
                track_index=track_index,
                overwrite=overwrite,
            )
        )
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Delete clip from slot",
    description="Delete the clip in a Clip Launcher slot (slot.deleteObject()). A snapshot of the prior grid is saved for Drum Machine tracks before deletion.",
)
def delete_clip(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
) -> str:
    try:
        return _pretty(bitwig.delete_clip(slot=slot, track_name=track_name, track_index=track_index))
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Transport controls",
    description="Control Bitwig playback and app-level undo/redo: play, continue, stop, togglePlay, undo, redo, setTempo (with tempo 20..999). Grid step edits are not undoable; clip imports and deletes are.",
)
def transport(
    action: Literal[
        "play",
        "continue",
        "stop",
        "togglePlay",
        "undo",
        "redo",
        "setTempo",
        "setPosition",
        "arrangerRecord",
        "returnToArrangement",
        "launchClip",
    ],
    tempo: float | None = None,
    beats: float | None = None,
    enabled: bool | None = None,
    track_name: str | None = None,
    track_index: int | None = None,
    slot: int | None = None,
) -> str:
    try:
        return _pretty(
            bitwig.transport(
                action=action,
                tempo=tempo,
                beats=beats,
                enabled=enabled,
                track_name=track_name,
                track_index=track_index,
                slot=slot,
            )
        )
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Print launcher clip to Arrangement",
    description=(
        "Print a Clip Launcher slot onto its track's Arrangement. mode='auto' (default) tries "
        "offline notes-clip printing first (Bitwig 5.2 SHA-gated document API, no transport playback, "
        "single Undo step) and falls back to realtime only for audio clips or unavailable reflection. "
        "mode='offline' requires a notes clip and supports replace_overlapping=true to clear Arrangement "
        "clips overlapping the target range. mode='realtime' uses global Arranger Record: stop, "
        "setPosition(start_beats), arrangerRecord(true), launchClip(track, slot), play, wait until the "
        "playhead reaches end_beats minus max(stop_margin_beats, stop_lead_sec * tempo / 60), then stop, "
        "arrangerRecord(false), returnToArrangement(track) in a finally block. Realtime playback takes "
        "the full song length (use start_job for long prints); a single Bitwig Undo reverts the pass."
    ),
)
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
    mode: Literal["auto", "offline", "realtime"] = "auto",
    replace_overlapping: bool = False,
    name: str | None = None,
) -> str:
    try:
        return _pretty(
            bitwig.print_slot_to_arrangement(
                slot=slot,
                track_name=track_name,
                track_index=track_index,
                start_beats=start_beats,
                end_beats=end_beats,
                timeout_sec=timeout_sec,
                poll_interval_sec=poll_interval_sec,
                stop_margin_beats=stop_margin_beats,
                stop_lead_sec=stop_lead_sec,
                stop_other_launcher_tracks=stop_other_launcher_tracks,
                mode=mode,
                replace_overlapping=replace_overlapping,
                name=name,
            )
        )
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Restore an MCP snapshot",
    description="Restore a previously saved snapshot of a clip slot (created automatically before write/import/delete on Drum Machine tracks). Imported clips are restored from their original file; grid clips are restored note-for-note.",
)
def restore_snapshot(snapshot_id: str) -> str:
    try:
        return bitwig.restore_snapshot(snapshot_id)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="List MCP snapshots",
    description="List saved clip snapshots (newest first), optionally filtered by track name and slot.",
)
def list_snapshots(
    track_name: str | None = None,
    slot: int | None = None,
    limit: int = 10,
) -> str:
    try:
        snaps = bitwig.list_snapshots(track_name=track_name, slot=slot, limit=limit)
        if not snaps:
            return "No snapshots found."
        return "\n".join(
            f"{s['id']} | {s['createdAt']} | track [{s['trackIndex']}] \"{s['trackName']}\" slot {s['slot']} | "
            + (f"clip \"{s['clipName']}\" ({s['noteCount']} notes)" if s["existed"] else "empty slot")
            + (f" | source: {s['sourceFile']}" if s.get("sourceFile") else "")
            for s in snaps
        )
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# DSP tools
# ---------------------------------------------------------------------------

@mcp.tool(
    title="DSP status",
    description="Report server paths, work/state dirs, disk space, installed versions, and whether the Bitwig bridge is reachable.",
)
def dsp_status() -> str:
    try:
        import os

        import librosa
        import numpy
        import soundfile

        versions = {
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
            "librosa": librosa.__version__,
            "soundfile": soundfile.__version__,
        }
        try:
            import torch

            versions["torch"] = torch.__version__
            versions["torchCuda"] = bool(torch.cuda.is_available())
        except Exception:
            versions["torch"] = None
        try:
            bridge_info = bitwig.bridge_health()
        except Exception as e:
            bridge_info = {"ok": False, "error": str(e)}
        try:
            project = bitwig.get_project().get("data")
        except Exception:
            project = None
        root = audio_root()
        sdir = samples_dir()
        psdir = project_samples_dir() if project else None
        usage_path = str(WORK_DIR) if WORK_DIR.exists() else tempfile.gettempdir()
        usage = shutil.disk_usage(usage_path)
        return _pretty(
            {
                "ok": True,
                "audioRoot": str(root) if root else None,
                "audioRootExists": bool(root and root.is_dir()),
                "audioRootSource": audio_root_source(),
                "project": project,
                "samplesDir": str(psdir) if psdir else None,
                "managedSamplesDir": str(sdir),
                "assetRoots": [str(p) for p in asset_roots()],
                "workDir": str(WORK_DIR),
                "workDirDiskFreeGb": round(usage.free / (1024**3), 2),
                "stateDir": str(bitwig.STATE_DIR),
                "bridgeBase": BRIDGE_BASE,
                "bridge": bridge_info,
                "versions": versions,
                "caches": {
                    "TORCH_HOME": os.environ.get("TORCH_HOME", "(default)"),
                    "HF_HOME": os.environ.get("HF_HOME", "(default)"),
                },
            }
        )
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Extract drum pattern from WAV",
    description=(
        "Detect beats and drum hits in a WAV and classify them into kick, snare, hh_closed, hh_open, "
        "tom, cymbal, perc. Handles raw drum loops and (with is_full_mix=true) full mixes via Demucs "
        "drum-stem isolation. Returns a pattern_id plus cached full hit list; pass the pattern_id to "
        "push_drum_pattern_to_bitwig to write it into Bitwig. Use target_bpm to force a tempo grid, "
        "and sensitivity 0..1 to trade fewer/more onsets. High-band snare candidates below "
        "ghost_conf_max and ghost_vel_max are dropped as hi-hat bleed; co-onset kick/snare pairs "
        "are arbitrated with the 30-100 Hz sub band."
    ),
)
def extract_drum_pattern(
    wav_path: str | None = None,
    is_full_mix: bool = False,
    target_bpm: float | None = None,
    sensitivity: float = 0.5,
    include_hits: bool = False,
    anchor: Literal["file_start", "first_downbeat"] = "file_start",
    start_sec: float | None = None,
    end_sec: float | None = None,
    file_ref: str | None = None,
    ghost_conf_max: float = drums.GHOST_SNARE_CONF_MAX,
    ghost_vel_max: float = drums.GHOST_SNARE_VEL_MAX,
) -> str:
    try:
        result = drums.extract_drum_pattern(
            wav_path=wav_path,
            is_full_mix=is_full_mix,
            target_bpm=target_bpm,
            sensitivity=sensitivity,
            include_hits=include_hits,
            anchor=anchor,
            start_sec=start_sec,
            end_sec=end_sec,
            file_ref=file_ref,
            ghost_conf_max=ghost_conf_max,
            ghost_vel_max=ghost_vel_max,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Push extracted drum pattern to Bitwig",
    description=(
        "Write a previously extracted pattern (pattern_id) into a Bitwig Drum Machine Clip Launcher "
        "slot as a .bwmcp notes clip, using the live kit's pad names (never hardcoded General MIDI). "
        "quantize_ratio: 1.0 = snap to step_beats grid, 0.0 = keep raw extracted micro-timing, values "
        "between interpolate. time_offset_sec shifts every note (e.g. -0.02 when pad samples are sliced "
        "with 20 ms pre-roll). Optional pad_map overrides class->pad (e.g. {'snare':'Snare 1'}); "
        "length_beats trims/fixes the loop length. overwrite defaults to false. Reports patternBpm, "
        "projectBpm, tempoMismatch, and tempoWarning when source BPM differs from the live project "
        "tempo by more than 2 BPM."
    ),
)
def push_drum_pattern_to_bitwig(
    pattern_id: str,
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    pad_map: dict | None = None,
    quantize_ratio: float = 1.0,
    step_beats: float = 0.25,
    length_beats: float | None = None,
    name: str | None = None,
    overwrite: bool = False,
    min_confidence: float = 0.0,
    time_offset_sec: float = 0.0,
    velocity_exponent: float = 1.0,
) -> str:
    try:
        result = drums.push_drum_pattern_to_bitwig(
            pattern_id=pattern_id,
            slot=slot,
            track_name=track_name,
            track_index=track_index,
            pad_map=pad_map,
            quantize_ratio=quantize_ratio,
            step_beats=step_beats,
            length_beats=length_beats,
            name=name,
            overwrite=overwrite,
            min_confidence=min_confidence,
            time_offset_sec=time_offset_sec,
            velocity_exponent=velocity_exponent,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")



@mcp.tool(
    title="Analyze audio file",
    description=(
        "Analyze a WAV: peak/RMS, spectral band profile, harmonic/percussive texture, key estimate, "
        "tempo, optional Demucs stem separation (run_stems=true, heavy on CPU), optional Basic Pitch "
        "polyphonic transcription (transcribe_midi=true, writes a .mid), and heuristic instrument "
        "hints. Percussive audio suppresses key (key=null, rawKey retained); harmonic-only tempo "
        "estimates are marked advisory. Accepts a path or a file_ref/fileId handle "
        "(rec:/smp:/proj:/asset:) in wav_path or file_ref. Returns a compact summary plus cached "
        "artifact paths."
    ),
)
def analyze_audio(
    wav_path: str | None = None,
    run_stems: bool = False,
    transcribe_midi: bool = True,
    precise_beats: bool = False,
    start_sec: float | None = None,
    end_sec: float | None = None,
    file_ref: str | None = None,
) -> str:
    try:
        result = analysis.analyze_audio(
            wav_path=wav_path,
            run_stems=run_stems,
            transcribe_midi=transcribe_midi,
            precise_beats=precise_beats,
            start_sec=start_sec,
            end_sec=end_sec,
            file_ref=file_ref,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Compare two audio tracks",
    description=(
        "Compare a reference WAV and a target WAV: tempo/BPM match with confidence/advisory flags, "
        "key match (suppressed for percussive sources), groove/onset offset in ms, per-band spectral "
        "level differences, and likely masking hotspots. Useful before building a matching Drum "
        "Machine clip or mixing a new layer. Accepts paths or file_ref/fileId handles."
    ),
)
def compare_tracks(
    ref_wav: str | None = None,
    target_wav: str | None = None,
    ref_file_ref: str | None = None,
    target_file_ref: str | None = None,
) -> str:
    try:
        result = analysis.compare_tracks(
            ref_wav=ref_wav,
            target_wav=target_wav,
            ref_file_ref=ref_file_ref,
            target_file_ref=target_file_ref,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Aligned exact-match score for two audio tracks",
    description=(
        "Aligned A/B scorer for matching generated audio to a source recording. Aligns target to ref "
        "by sub-frame onset-envelope cross-correlation, then reports absolute level delta (RMS/peak), "
        "6-band spectral deltas, log-mel spectral distance (relative and level-matched), RMS-envelope "
        "correlation, onset precision/recall/F1 with missed/extra onset times, harmonic/percussive "
        "fractions, and a scalar loss (lower is better) with component breakdown. Use as the objective "
        "for iterative render -> compare -> parameter tuning loops. Accepts paths or file_ref handles."
    ),
)
def match_audio(
    ref_wav: str | None = None,
    target_wav: str | None = None,
    ref_file_ref: str | None = None,
    target_file_ref: str | None = None,
    onset_tolerance_ms: float = 50.0,
    max_lag_ms: float = 1000.0,
    max_report_onsets: int = 30,
) -> str:
    try:
        result = analysis.match_audio(
            ref_wav=ref_wav,
            target_wav=target_wav,
            ref_file_ref=ref_file_ref,
            target_file_ref=target_file_ref,
            onset_tolerance_ms=onset_tolerance_ms,
            max_lag_ms=max_lag_ms,
            max_report_onsets=max_report_onsets,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Search similar samples by fingerprint",
    description=(
        "Fingerprint-based sample search over installed Bitwig factory samples and/or project/sample "
        "roots. Give an isolated sound as wav_path or file_ref (optionally start_sec/end_sec to slice); "
        "returns ranked similar samples with score + breakdown (mel spectral shape, MFCC timbre, "
        "envelope shape, duration, decay). Scopes: installed, assets, project, samples, all. Defaults to "
        "installed + project and skips files longer than max_duration_sec (4s) for one-shot matching. "
        "Fingerprints are cached on disk by path+mtime+size; rebuild=true recomputes the scanned set. "
        "Use the returned path/sample with load_sample_to_pad to assign it to a free kit pad."
    ),
)
def search_samples(
    wav_path: str | None = None,
    file_ref: str | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    scopes: list[str] | None = None,
    name_contains: str | None = None,
    path_contains: str | None = None,
    max_duration_sec: float = samples.DEFAULT_MAX_DURATION_SEC,
    min_duration_sec: float = 0.02,
    limit: int = 10,
    min_score: float = 0.0,
    rebuild: bool = False,
    max_files: int | None = None,
) -> str:
    try:
        result = samples.search_samples(
            wav_path=wav_path,
            file_ref=file_ref,
            start_sec=start_sec,
            end_sec=end_sec,
            scopes=scopes,
            name_contains=name_contains,
            path_contains=path_contains,
            max_duration_sec=max_duration_sec,
            min_duration_sec=min_duration_sec,
            limit=limit,
            min_score=min_score,
            rebuild=rebuild,
            max_files=max_files,
        )
        return _pretty(result)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


def _run_operation(operation: str, parameters: dict):
    """Whitelisted dispatch used by start_job (returns the result object)."""
    op = operation
    if op == "extract_drum_pattern":
        return drums.extract_drum_pattern(**parameters)
    if op == "push_drum_pattern_to_bitwig":
        return drums.push_drum_pattern_to_bitwig(**parameters)
    if op == "analyze_audio":
        return analysis.analyze_audio(**parameters)
    if op == "compare_tracks":
        return analysis.compare_tracks(**parameters)
    if op == "match_audio":
        return analysis.match_audio(**parameters)
    if op == "search_samples":
        return samples.search_samples(**parameters)
    if op == "print_slot_to_arrangement":
        return bitwig.print_slot_to_arrangement(**parameters)
    raise ValueError(f"Unsupported operation: {operation}")


@mcp.tool(
    title="Start async DSP job",
    description=(
        "Run a heavy DSP operation in a background thread and return a job_id immediately. Use for "
        "extract_drum_pattern (cold full-mix Demucs ~30 s for 30 s audio), analyze_audio "
        "(run_stems=true), compare_tracks, match_audio, search_samples (cold sample-library fingerprint scan), "
        "push_drum_pattern_to_bitwig, or print_slot_to_arrangement. Poll get_job_status until completed/error. "
        "parameters is a JSON object matching that tool's arguments."
    ),
)
def start_job(
    operation: Literal[
        "extract_drum_pattern",
        "push_drum_pattern_to_bitwig",
        "analyze_audio",
        "compare_tracks",
        "match_audio",
        "search_samples",
        "print_slot_to_arrangement",
    ],
    parameters: dict | None = None,
) -> str:
    try:
        params = dict(parameters or {})
        job = jobs.submit(operation, params, lambda: _run_operation(operation, params))
        return _pretty(job.snapshot(include_result=False))
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Get async job status",
    description="Poll a job from start_job. Optional wait_seconds (0..60) blocks until the job finishes or the timeout elapses. When completed, result contains the same payload as the synchronous tool.",
)
def get_job_status(job_id: str, wait_seconds: float = 0.0) -> str:
    try:
        job = jobs.wait_for(job_id, wait_seconds or 0.0)
        if job is None:
            raise ToolError(f"Job not found: {job_id}")
        return _pretty(job.snapshot(include_result=True))
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    mcp.run(transport="stdio")
