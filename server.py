"""drum-mcp — Python FastMCP server for Bitwig Drum Machine control and local DSP."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

# Ensure sibling modules import when launched as `python server.py`.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from mcp.server.fastmcp import FastMCP  # noqa: E402
from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from bitwig_core_mcp.paths import PathResolutionError  # noqa: E402

import analysis  # noqa: E402
import beat_wave  # noqa: E402
import bitwig  # noqa: E402
import drums  # noqa: E402
import jobs  # noqa: E402
import pattern_edit  # noqa: E402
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
    resolve_audio_path,
    resolve_output_path,
    samples_dir,
)


STRICT_TOOL_ARGUMENTS_ENABLED = False


def _configure_strict_tool_arguments() -> bool:
    """Force generated FastMCP/Pydantic tool argument models to forbid unknown fields."""
    global STRICT_TOOL_ARGUMENTS_ENABLED
    try:
        from pydantic import ConfigDict, ValidationError
        from mcp.server.fastmcp.utilities import func_metadata as _fm
        from mcp.server.fastmcp.exceptions import ToolError as _ToolError

        class _StrictArgModelBase(_fm.ArgModelBase):
            model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

        _fm.ArgModelBase = _StrictArgModelBase
        original = _fm.FuncMetadata.call_fn_with_arg_validation
        if not getattr(original, "_drummcp_strict_args", False):
            async def _strict_call_fn_with_arg_validation(
                self, fn, fn_is_async, arguments_to_validate, arguments_to_pass_directly=None
            ):
                try:
                    self.arg_model.model_validate(self.pre_parse_json(arguments_to_validate))
                except ValidationError as e:
                    details = [
                        {
                            "loc": [str(part) for part in err.get("loc", [])],
                            "msg": str(err.get("msg", "")),
                            "type": str(err.get("type", "")),
                        }
                        for err in e.errors()
                    ]
                    message = "; ".join(
                        f"{'.'.join(d['loc']) or '<arguments>'}: {d['msg']}" for d in details
                    )
                    payload = {
                        "ok": False,
                        "error": "bad_request",
                        "message": f"Invalid arguments for tool {getattr(fn, '__name__', 'tool')}: {message}",
                        "details": details,
                    }
                    raise _ToolError(json.dumps(payload, indent=2)) from e
                return await original(
                    self,
                    fn,
                    fn_is_async,
                    arguments_to_validate,
                    arguments_to_pass_directly,
                )

            _strict_call_fn_with_arg_validation._drummcp_strict_args = True  # type: ignore[attr-defined]
            _fm.FuncMetadata.call_fn_with_arg_validation = _strict_call_fn_with_arg_validation
        STRICT_TOOL_ARGUMENTS_ENABLED = True
        return True
    except Exception:
        STRICT_TOOL_ARGUMENTS_ENABLED = False
        return False


_configure_strict_tool_arguments()

MCP_SERVER_VERSION = bitwig.MCP_SERVER_VERSION
_MCP_STARTED_EPOCH = time.time()
_MCP_STARTED_AT = (
    datetime.fromtimestamp(_MCP_STARTED_EPOCH, timezone.utc)
    .isoformat()
    .replace("+00:00", "Z")
)
_MCP_MODULE_FILES = {
    "server.py": Path(__file__).resolve(),
    "bitwig.py": Path(bitwig.__file__).resolve(),
}
_MCP_MODULE_MTIMES: dict[str, float] = {}
for _module_name, _module_path in _MCP_MODULE_FILES.items():
    try:
        _MCP_MODULE_MTIMES[_module_name] = _module_path.stat().st_mtime
    except OSError:
        pass
bitwig.register_mcp_server_runtime(
    pid=os.getpid(),
    started_at=_MCP_STARTED_AT,
    started_at_epoch=_MCP_STARTED_EPOCH,
    module_files=_MCP_MODULE_FILES,
    module_mtimes=_MCP_MODULE_MTIMES,
    server_version=MCP_SERVER_VERSION,
    module_hash=bitwig.mcp_module_hash(_MCP_MODULE_FILES),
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
        "import_clip. Prefer complete factory Drum Machine kit presets (list_drum_kits + "
        "load_drum_kit_preset, or assign_drum_machine(preset=...)) over inserting an empty init "
        "Drum Machine and manually loading individual WAVs with load_sample_to_pad, unless the "
        "user explicitly asks to build a custom sample kit. UI/controller tools include "
        "get_view_context/set_view_context (Clip Launcher vs Arranger), get_panels/set_panels "
        "(layout and window toggles), focus_drum_kit/scroll_drum_pad_bank (bring the played Drum "
        "Machine pad bank into view), and get_pad_triggers (verify notes actually fire pads). "
        "Canonical core tools also include launch_scene, read_clip, write_clip, list_devices, and "
        "set_device_param; scene launches may start playback, device/UI tools may change "
        "selection/focus, and clip grid writes are not in Bitwig's Undo stack."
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


def _guarded(fn, **kwargs) -> str:
    """Run a local tool function and return pretty JSON or a structured ToolError."""
    try:
        return _pretty(fn(**kwargs))
    except BridgeError as e:
        payload = {
            "ok": False,
            "error": e.code or "internal_error",
            "message": str(e),
        }
        raise ToolError(json.dumps(payload, indent=2))
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


def _resolve_input_file(path_or_ref: str) -> Path:
    try:
        return resolve_audio_path(path_or_ref)
    except Exception:
        p = Path(str(path_or_ref)).expanduser()
        if p.is_file():
            return p
        raise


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
            server_version=MCP_SERVER_VERSION,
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
    description=(
        "Check the DrumsMCP Bitwig extension at 127.0.0.1:8182: host/app version, API version, "
        "importer extension and transport state. Also includes mcpServer with pid, startedAt, "
        "serverVersion/moduleHash, loaded module mtimes, staleCode/staleFiles, and a warning "
        "when server.py or bitwig.py changed on disk after this MCP process started (restart "
        "the drum-mcp MCP context server in Zed to load the update)."
    ),
)
def bridge_health() -> str:
    try:
        health = bitwig.bridge_health()
        if isinstance(health, dict):
            health = dict(health)
            health.setdefault("mcpServer", bitwig.compute_mcp_server_health())
        return _pretty(health)
    except Exception as e:
        payload = {
            "ok": False,
            "error": "bridge_unavailable",
            "message": f"{type(e).__name__}: {e}",
            "mcpServer": bitwig.compute_mcp_server_health(),
        }
        raise ToolError(json.dumps(payload, indent=2))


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
        "Optional glob pattern, subdir (relative), recursive, sort, and limit. subdir is resolved "
        "across every configured root (including legacy installed-package samples/ layout) and "
        "returns not_found only if it exists in none of them. Duplicate factory samples across "
        "installed-packages versions (e.g. 5.0 and 1.0) are deduplicated by normalized relative "
        "path, preferring the newest package version. For building a custom Drum Machine kit, use "
        "scope='assets', one_shots_only=true, and optionally max_duration_sec to exclude /loops/ "
        "and BPM/loop-named multi-bar loops and filter by duration; one-shots are sorted ahead of "
        "loops and each entry reports isLoop. Returns short fileId handles "
        "(rec:/smp:/proj:/asset:) usable as file_ref/wav_path by DSP tools; include_metadata reads "
        "headers with soundfile.info only. Read-only."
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
    one_shots_only: bool = False,
    max_duration_sec: float | None = None,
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
                one_shots_only=one_shots_only,
                max_duration_sec=max_duration_sec,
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
        "returns the launched state and settled transport state. By default (focus_launcher=true) "
        "the bridge also switches the Bitwig UI to Clip Launcher context: shows the Clip Launcher "
        "pane, selects the track in the editor/mixer, selects the slot and shows the clip in the "
        "detail editor so the playing clip and notes/piano roll are visible. Returns "
        "clipLauncherVisible, isPlaying, isPlaybackQueued, playbackRoute, slotSelected, "
        "slotShownInEditor and focusWarnings."
    ),
)
def launch_clip(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    focus_launcher: bool = True,
) -> str:
    return _canonical_tool(
        bitwig.launch_clip,
        slot=slot,
        track_name=track_name,
        track_index=track_index,
        focus_launcher=focus_launcher,
    )


@mcp.tool(
    title="Launch scene (canonical)",
    description=(
        "Launch a scene by scene_index or scene_name. If both are supplied they must resolve to "
        "the same scene. Launching a scene may start transport playback and affects every track "
        "in the scene; empty scenes are valid. By default (focus_launcher=true) the bridge shows "
        "the Clip Launcher pane and focuses a representative populated/playing slot in that scene "
        "in the Clip Launcher + detail editor. Returns the resolved scene, focused track/slot, "
        "clipLauncherVisible/timelineVisible, and settled transport state."
    ),
)
def launch_scene(
    scene_index: int | None = None,
    scene_name: str | None = None,
    focus_launcher: bool = True,
) -> str:
    return _canonical_tool(
        bitwig.launch_scene,
        scene_index=scene_index,
        scene_name=scene_name,
        focus_launcher=focus_launcher,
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
    focus_launcher: bool = True,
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
        focus_launcher=focus_launcher,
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
        "to identify the existing device. Factory preset loading is supported and returns a "
        "ready-to-play kit in one call: pass preset/kit_name (e.g. 'Legend 808 Normal Kit', "
        "'Legend 606 Multi Kit', 'Legend 909 Normal Kit'); call list_drum_kits to discover names. "
        "Use a preset when the user wants a complete kit. Without a preset this inserts an empty "
        "init Drum Machine rack; when building a custom kit, search with "
        "list_audio_files(scope='assets', one_shots_only=true, name_contains='hat') and load each "
        "hit with load_sample_to_pad(..., pad_label='Kick'/'Snare'/'Closed Hat') instead of loading "
        "multi-bar loops. With a preset the bridge loads the .bwpreset directly, waits for pads to "
        "populate, scrolls/focuses the Drum Machine pad UI to the populated bank, and returns the "
        "populated pads and padMap directly in the response. Ambiguous names return 409 ambiguous_preset; "
        "unknown names return 404 preset_not_found."
    ),
)
def assign_drum_machine(
    track_name: str | None = None,
    track_index: int | None = None,
    position: Literal["end", "start", "before", "after", "replace"] = "end",
    device_index: int | None = None,
    device_name: str | None = None,
    preset: str | None = None,
    kit_name: str | None = None,
) -> str:
    return _canonical_tool(
        bitwig.assign_drum_machine,
        track_name=track_name,
        track_index=track_index,
        position=position,
        device_index=device_index,
        device_name=device_name,
        preset=preset,
        kit_name=kit_name,
    )


@mcp.tool(
    title="List factory Drum Machine kit presets",
    description=(
        "List installed factory Drum Machine kit presets (.bwpreset) discovered from Bitwig's "
        "installed-packages roots (e.g. Classic Drum Machines: Legend 808 Normal Kit, Legend 808 "
        "Multi Kit, Legend 606 Normal Kit, Legend 606 Multi Kit, Legend 909 Normal Kit, Legend 707 Kit, "
        "Berlin 512 Kit, California Kit Hi/Mid/Low, ASM Kit 1/2, YFM Kit 1/2, Tokyo KR55 Kit). "
        "Optional query filters by name/path (case-insensitive substring). Returns name, path, pack, "
        "validated. Use a returned name with load_drum_kit_preset or assign_drum_machine(preset=...). "
        "Prefer loading a complete kit over manually populating an empty init Drum Machine with WAVs "
        "unless the user asks for a custom sample kit."
    ),
)
def list_drum_kits(query: str | None = None) -> str:
    return _canonical_tool(bitwig.list_drum_kits, query=query)


@mcp.tool(
    title="Load Drum Machine kit preset",
    description=(
        "Load a complete factory Drum Machine kit preset onto an Instrument track. By default "
        "replaces the track's existing Drum Machine device in place, or appends one if the track has "
        "no Drum Machine. Provide preset_name (or kit_name alias) from list_drum_kits, e.g. "
        "'Legend 808 Normal Kit' or 'Legend 606 Multi Kit'. position/device_index/device_name force "
        "a specific chain operation (start/end/before/after/replace). The bridge inserts the .bwpreset, "
        "waits until kit pads settle, scrolls the Drum Machine pad view to the populated bank (C1 "
        "36..51 for factory kits), focuses the UI pad bank, and returns the populated pads + padMap, "
        "bankStart/bankEnd, padScrollPosition, UI focus fields, and verification directly so no extra "
        "inspect_drum_kit call is needed. Errors: 404 preset_not_found, 409 ambiguous_preset."
    ),
)
def load_drum_kit_preset(
    track_name: str | None = None,
    track_index: int | None = None,
    preset_name: str | None = None,
    kit_name: str | None = None,
    position: Literal["end", "start", "before", "after", "replace"] | None = None,
    device_index: int | None = None,
    device_name: str | None = None,
) -> str:
    return _canonical_tool(
        bitwig.load_drum_kit_preset,
        track_name=track_name,
        track_index=track_index,
        preset_name=preset_name,
        kit_name=kit_name,
        position=position,
        device_index=device_index,
        device_name=device_name,
    )


@mcp.tool(
    title="Load sample to Drum Machine pad",
    description=(
        "Load an audio file onto a Drum Machine pad using the public DrumPad.insertionPoint().insertFile "
        "API. Pad keys are absolute MIDI notes (0..127), independent of the Drum Machine pad-grid scroll. "
        "The bridge scrolls the visible 16-pad DrumPadBank to the bank containing the target pad "
        "(C1 bank 36..51 by default when no pad_key/pad_name is given, or the containing 16-pad bank "
        "for an explicit pad_key), waits for the scroll position to settle, moves the Drum Machine "
        "pad-grid UI widget (drum_pads_scroller_widget scroll_position) to that bank via reflection, "
        "then focuses the pad in the Drum Machine editor (selectInEditor) so the UI visibly scrolls "
        "to the loaded bank. "
        "On an empty pad this creates the pad and a Sampler device and names the pad after the sample; "
        "on an occupied pad it replaces the existing sampler sample only when overwrite=true "
        "(otherwise 409 pad_occupied). Pass pad_label (e.g. 'Kick', 'Snare', 'Closed Hat') to rename "
        "the pad after the sample settles in the same call; the response includes padLabel, "
        "padLabelRequested, padLabelVerified, and the final newPadName. The inserted sample path must "
        "be inside the configured read roots (project samples/recordings, managed samples, or "
        "discovered Bitwig asset roots). Polls until the pad + Sampler + sampleName settle, and "
        "returns padKey, bankStart/bankEnd, padScrollPosition, padFocused, "
        "uiPadWidgetFound/uiPadBankFocused/uiPadScrollBefore/uiPadScrollAfter, devicePanelVisible, "
        "before/after pad and sample names, created/replaced state, and verified readback."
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
    pad_label: str | None = None,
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
        pad_label=pad_label,
    )


@mcp.tool(
    title="Inspect Drum Machine kit",
    description="Read the Drum Machine on a track: populated pads with their true absolute MIDI keys (0..127, independent of where the pad-grid scroll currently is), pad name, mute, solo, volume, pan, the visible 16-pad bank (padBankStart..padBankEnd / padScrollPosition), and the active remote-control page. Also reports the live Drum Machine UI pad-grid widget focus (uiPadWidgetFound, uiPadBankFocused, uiPadScrollBefore/uiPadScrollAfter) read from drum_pads_scroller_widget scroll_position. Pad names are kit-specific — always use this instead of assuming General MIDI.",
)
def inspect_drum_kit(track_name: str | None = None, track_index: int | None = None) -> str:
    try:
        return bitwig.inspect_drum_kit(track_name=track_name, track_index=track_index)
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Focus Drum Machine kit / pad bank in Bitwig UI",
    description=(
        "Bring the Drum Machine pad bank into focus in the Bitwig window. By default selects the "
        "track and Drum Machine device, ensures the Device panel is visible, and scrolls/focuses "
        "the visible 16-pad bank containing the first populated pad (or the target pad_key, 0..127 "
        "absolute MIDI note). pad_key is independent of the current pad-grid scroll. Returns the "
        "resolved padKey, bankStart/bankEnd, padScrollPosition, track/device/pad editor-selection "
        "flags, live UI pad-grid fields (uiPadWidgetFound, uiPadBankFocused, "
        "uiPadScrollBefore/uiPadScrollAfter, uiPadVisibleColumns/Rows), devicePanelVisible, and "
        "verification. Side effects: changes track/device selection and may show the Device panel."
    ),
)
def focus_drum_kit(
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
) -> str:
    return _canonical_tool(
        bitwig.focus_drum_kit,
        track_name=track_name,
        track_index=track_index,
        pad_key=pad_key,
    )


@mcp.tool(
    title="Scroll Drum Machine pad bank",
    description=(
        "Scroll the visible 16-pad Drum Machine bank to the bank containing pad_key (0..127 "
        "absolute MIDI note) or to an explicit bank_start (0..112; C1 bank starts at 36, C#1 at 52, etc.). If both pad_key and "
        "bank_start are supplied they must agree. The bridge moves DrumPadBank and the live Drum "
        "Machine UI pad-grid widget (drum_pads_scroller_widget scroll_position), waits for the "
        "scroll position to settle, ensures the Device panel is visible, and focuses the pad bank "
        "in the editor. Provide pad_key OR bank_start (at least one required). Returns resolved "
        "bankStart/bankEnd, padScrollPosition, settled, populated pads in that bank, UI focus "
        "fields, devicePanelVisible, and verification (verified when settled). Side effects: "
        "changes track/device selection and may show the Device panel."
    ),
)
def scroll_drum_pad_bank(
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    bank_start: int | None = None,
) -> str:
    return _canonical_tool(
        bitwig.scroll_drum_pad_bank,
        track_name=track_name,
        track_index=track_index,
        pad_key=pad_key,
        bank_start=bank_start,
    )


@mcp.tool(
    title="Get Drum Machine pad trigger latch",
    description=(
        "Read the Drum Machine note-on trigger latch (pads actually triggered by MIDI notes) "
        "maintained by the bridge's pad note observers. Optional pad_key (0..127 absolute MIDI "
        "note) filters to one pad. clear=true resets the latch after reading (default false keeps "
        "it). Returns triggered (bool), padKey, count, lastVelocity, lastAgeMs, clear, and triggers "
        "rows with padKey/name/count/velocity/ageMs. Use it to verify that a written clip note on a "
        "given key actually fires the expected Drum Machine pad."
    ),
)
def get_pad_triggers(
    pad_key: int | None = None,
    clear: bool = False,
) -> str:
    return _canonical_tool(
        bitwig.get_pad_triggers,
        pad_key=pad_key,
        clear=clear,
    )


@mcp.tool(
    title="Get Bitwig view context",
    description=(
        "Read the current Bitwig view context: clipLauncherVisible, timelineVisible (Arranger), "
        "derived context (clip_launcher / arranger / both / none), panelLayout, and displayProfile."
    ),
)
def get_view_context() -> str:
    return _canonical_tool(bitwig.get_view_context)


@mcp.tool(
    title="Set Bitwig view context",
    description=(
        "Switch Bitwig cleanly between the Clip Launcher and Arranger views. context accepts "
        "'clip_launcher' (shows Clip Launcher, hides Arranger timeline) or 'arranger' (shows "
        "Arranger timeline, hides Clip Launcher) or 'both'. Optional clip_launcher/timeline booleans "
        "override individually; layout sets the panel preset (arrange/mix/edit); optional "
        "track_name/track_index/slot also selects the track and slot and shows the clip in the "
        "detail editor. Verified via live readback."
    ),
)
def set_view_context(
    context: Literal["clip_launcher", "arranger", "both"] | None = None,
    clip_launcher: bool | None = None,
    timeline: bool | None = None,
    layout: Literal["arrange", "mix", "edit"] | None = None,
    track_name: str | None = None,
    track_index: int | None = None,
    slot: int | None = None,
) -> str:
    return _canonical_tool(
        bitwig.set_view_context,
        context=context,
        clip_launcher=clip_launcher,
        timeline=timeline,
        layout=layout,
        track_name=track_name,
        track_index=track_index,
        slot=slot,
    )


@mcp.tool(
    title="Get Bitwig panel layout and toggles",
    description=(
        "Read Bitwig's panel layout preset (ARRANGE / MIX / EDIT) and the visibility of the document "
        "panels: devices (Device panel), detailEditor, automationEditor, mixer (mutually exclusive "
        "editor panel types; hiding all hides the editor pane), inspector, browser, mappings, "
        "onscreenKeyboard, project, outputMonitoring, clipLauncher (Clip Launcher panel), and "
        "arranger (Arranger timeline). Returns panels map plus per-panel details/errors."
    ),
)
def get_panels() -> str:
    return _canonical_tool(bitwig.get_panels)


@mcp.tool(
    title="Set Bitwig panel layout and toggles",
    description=(
        "Control Bitwig's window panel toggles explicitly. layout sets the panel preset mode "
        "(arrange, mix, edit). Panel booleans show/hide: devices (Device panel), detail_editor, "
        "automation_editor, mixer (the editor panel types are mutually exclusive; setting one true "
        "switches to it; setting the active one false hides the editor panel completely), inspector, "
        "browser, mappings, onscreen_keyboard, project, output_monitoring, clip_launcher (Clip "
        "Launcher panel), and arranger (Arranger timeline). Only provided fields change; each is "
        "verified by document-widget readback. Note: /v1/kit/focus and load_sample_to_pad now "
        "automatically ensure the Device panel is visible before focusing the Drum Machine bank."
    ),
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
) -> str:
    return _canonical_tool(
        bitwig.set_panels,
        layout=layout,
        devices=devices,
        inspector=inspector,
        mixer=mixer,
        detail_editor=detail_editor,
        automation_editor=automation_editor,
        browser=browser,
        mappings=mappings,
        onscreen_keyboard=onscreen_keyboard,
        project=project,
        output_monitoring=output_monitoring,
        clip_launcher=clip_launcher,
        arranger=arranger,
    )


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
        "Write a drum pattern into a Clip Launcher slot from grid (pad name -> step string) or hits. "
        "Grid chars: '.' '-' rest, 'X' accent 1.0, 'x' hit 0.8, 'o' medium 0.6, 'g' ghost 0.3, "
        "digits '1'-'9' = velocity/9.\n"
        "Swing: use swing_percent (50..75; 50=straight, 56=offbeat at 0.56 of the pair, 66.7=triplet) "
        "with swing_grid_beats (0.5 for 8th-note pairs, 0.25 for 16th-note pairs). Example with 8ths "
        "and 56% swing: positions are 0.0, 0.56, 1.0, 1.56 (never 0.06). Legacy swing is a fraction of "
        "swing_grid_beats added to odd subdivisions (0.2 = +20% of the step; kept for compatibility).\n"
        "Per-pad timing: per_pad={'606 Snare': 14} (or {'606 Snare': {'timing_offset_ms': 14}}) shifts "
        "that pad by milliseconds in the same call. Nonzero swing_percent/swing, per_pad offsets, "
        "humanize, name, or sync='import' writes a .bwmcp import so micro-timing survives and Bitwig "
        "Undo applies; otherwise uses /v1/clip/grid. overwrite=false default; snapshot saved first. "
        "The exact requested name is preserved after import settlement. Micro-timed .bwmcp imports "
        "default to shuffle=false (override with shuffle=true) so Bitwig Global Groove cannot alter "
        "the explicit timing.\n"
        "Tiling: write a crisp 1-bar (16 steps at step_beats=0.25 = 4 beats) or 2-bar grid and set "
        "repeat_grid=True with length_beats=16 to tile it across 4 bars before swing, per_pad, and "
        "humanize. length_beats must be an exact multiple of the grid span; otherwise omitted "
        "repeat_grid returns a grid_shorter_than_length warning when the grid stops early. "
        "Responses include perPadCounts and patternSpanBeats.\n"
        "Hits fields: key int 0..127 OR pad/pad_name str; step float >=0 (in step_beats) OR "
        "startBeats/start_beats float >=0 (absolute beats); velocity float 0..1 (or int 1..127, "
        "default 0.8); durationBeats/duration_beats float >0 beats (default step_beats); optional "
        "chance 0..1 and muted bool.\n"
        "Line 1: hits=[{'pad':'606 Kick','step':0,'velocity':0.9,'durationBeats':0.25},"
        "{'pad_name':'606 Snare','startBeats':1.0,'velocity':0.8}].\n"
        "Line 2: write_drum_pattern(slot=0, step_beats=0.25, "
        "grid={'606 HH Closed':'x.x.x.x.x.x.x.x.','606 Snare':'....x.......x...'}, "
        "swing_percent=56, swing_grid_beats=0.5, per_pad={'606 Snare': 14}, overwrite=True).\n"
        "By default focus_launcher=true shows the Clip Launcher pane, selects the track/slot, and "
        "opens the clip in the Detail Editor."
    ),
)
def write_drum_pattern(
    slot: Annotated[int, Field(description="Clip Launcher slot index (>= 0).", ge=0)],
    track_name: Annotated[str | None, Field(description="Track name selector; omit to use track_index or default drum track.")] = None,
    track_index: Annotated[int | None, Field(description="Track index selector.", ge=0)] = None,
    overwrite: Annotated[bool, Field(description="Replace an existing clip in the slot; a snapshot is saved first.")] = False,
    mode: Annotated[Literal["replace", "merge"], Field(description="replace clears the slot clip; merge adds notes (grid sync only).")] = "replace",
    step_beats: Annotated[float, Field(description="Grid step duration in quarter-note beats: 0.25=16ths, 0.5=8ths. Default 0.25.", gt=0)] = 0.25,
    length_beats: Annotated[float | None, Field(description="Loop length in beats; derived from grid/hits when omitted.")] = None,
    repeat_grid: Annotated[bool, Field(description="Tile the grid across length_beats before swing/per_pad/humanize. Requires length_beats to be an exact multiple of grid_steps*step_beats; use for a crisp 1-bar/2-bar grid tiled to 4 bars.")] = False,
    grid: Annotated[dict[str, str] | None, Field(description="Pad name -> step string. Chars: '.'/'-' rest, 'X'=1.0, 'x'=0.8, 'o'=0.6, 'g'=0.3, '1'-'9'=n/9; '|'/' ' ignored. Example: {'606 Kick':'x...x...x...x...','606 Snare':'....x.......x...'}.")] = None,
    hits: Annotated[list[dict] | None, Field(description="List of hit objects. Each: key int 0..127 OR pad/pad_name str (kit pad name); step float >=0 (in step_beats units) OR startBeats/start_beats/beat float >=0 (absolute beats); velocity float 0..1 (or int 1..127, default 0.8); durationBeats/duration_beats/duration float >0 beats (default step_beats); optional chance float 0..1 and muted bool. Example line 1: [{'pad':'606 Kick','step':0,'velocity':0.9,'durationBeats':0.25}]. Example line 2: [{'pad_name':'606 Snare','startBeats':1.0,'velocity':0.8}].")] = None,
    name: Annotated[str | None, Field(description="Clip name; setting a name forces the .bwmcp import path.")] = None,
    swing: Annotated[float, Field(description="Legacy swing fraction of swing_grid_beats added to odd subdivisions (0.2 = +20% of grid step). Prefer swing_percent for musical 50..75% swing; do not combine with swing_percent.")] = 0.0,
    humanize: Annotated[float, Field(description="Humanize shorthand: adds timing jitter (humanize*10 ms) and velocity jitter (humanize*0.12).")] = 0.0,
    timing_jitter_ms: Annotated[float | None, Field(description="Random ± timing jitter in milliseconds.")] = None,
    velocity_jitter: Annotated[float | None, Field(description="Random ± velocity jitter in normalized 0..1 units.")] = None,
    seed: Annotated[int | None, Field(description="Deterministic RNG seed for jitter.")] = None,
    sync: Annotated[Literal["auto", "grid", "import"], Field(description="auto = grid unless micro-timing/name is present; grid = /v1/clip/grid only (rejects micro-timing); import = .bwmcp import (undoable, preserves micro-timing).")] = "auto",
    focus_launcher: Annotated[bool, Field(description="Show Clip Launcher, select track/slot, and open Detail Editor (default true).")] = True,
    swing_grid_beats: Annotated[float | None, Field(description="Swing subdivision grid in beats: 0.5 = 8th-note pairs (1-beat pair), 0.25 = 16th-note pairs (0.5-beat pair). Default 0.5 for swing_percent, else step_beats.", gt=0)] = None,
    swing_percent: Annotated[float | None, Field(description="Musical swing percent 50..75: 50=straight, 56=offbeat at 0.56 of the pair (8ths with swing_grid_beats=0.5 => 0.0, 0.56, 1.0, 1.56), 66.7=triplet. Do not combine with swing.", ge=50, le=75)] = None,
    per_pad: Annotated[dict | None, Field(description="Per-pad timing offsets in ms keyed by pad key or kit pad name; value is number ms or {'timing_offset_ms': number}. Example: {'606 Snare': 14}. Nonzero offsets force the .bwmcp import path.")] = None,
    shuffle: Annotated[bool | None, Field(description="Explicit clip shuffle; omit to default shuffle=false for micro-timed .bwmcp imports so Global Groove cannot alter written timing. true/false forces the clip shuffle value.")] = None,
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
            repeat_grid=repeat_grid,
            grid=grid,
            hits=hits,
            name=name,
            swing=swing,
            humanize=humanize,
            timing_jitter_ms=timing_jitter_ms,
            velocity_jitter=velocity_jitter,
            seed=seed,
            sync=sync,
            focus_launcher=focus_launcher,
            swing_grid_beats=swing_grid_beats,
            swing_percent=swing_percent,
            per_pad=per_pad,
            shuffle=shuffle,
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
    focus_launcher: bool = True,
) -> str:
    try:
        return _pretty(
            bitwig.import_clip(
                slot=slot,
                path=path,
                track_name=track_name,
                track_index=track_index,
                overwrite=overwrite,
                focus_launcher=focus_launcher,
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
    focus_launcher: bool | None = None,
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
                focus_launcher=focus_launcher,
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
        "the full song length (use start_job for long prints); a single Bitwig Undo reverts the pass. "
        "To copy from a hidden group child Arrangement clip, omit slot and pass "
        "source_group_child_name or source_group_child_index plus end_beats (offline/auto only)."
    ),
)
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
    mode: Literal["auto", "offline", "realtime"] = "auto",
    replace_overlapping: bool = False,
    name: str | None = None,
    source_group_child_name: str | None = None,
    source_group_child_index: int | None = None,
    source_clip_index: int | None = None,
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
                source_group_child_name=source_group_child_name,
                source_group_child_index=source_group_child_index,
                source_clip_index=source_clip_index,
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


@mcp.tool(
    title="Analyze beat waveform (audio or screenshot)",
    description=(
        "Universal drum-sound analyzer. Input: a one-shot audio file (wav_path or file_ref, "
        "optionally sliced with start_sec/duration_sec and onset_sec) or a waveform screenshot "
        "(image_path, with ms_per_px or bpm + grid_beats and a visible grid). Returns onset, "
        "peak position, duration, -20 dB decay, crest, 10 ms amplitude envelope bins, band "
        "energy (sub/low/punch/woody/mid/high + broad bands), click metric, stereo attack/tail "
        "stats, pitch trajectory (Hilbert instantaneous frequency fit f(t)=f_end+df*exp(-t/tau)), "
        "and a synthesis recipe. Pitched sweeps yield kind='pitch_sweep_sine'; other sounds "
        "yield kind='sample_profile' for fingerprint/sample retrieval."
    ),
)
def analyze_beat_wave(
    wav_path: str | None = None,
    file_ref: str | None = None,
    image_path: str | None = None,
    start_sec: float | None = None,
    duration_sec: float | None = None,
    onset_sec: float | None = None,
    bin_ms: float = 10.0,
    max_bins: int = 200,
    max_file_sec: float = 2.0,
    ms_per_px: float | None = None,
    bpm: float | None = None,
    grid_beats: float = 0.0625,
    dark_threshold: int = 120,
) -> str:
    try:
        if image_path:
            if wav_path or file_ref:
                raise ToolError("Provide image_path or wav_path/file_ref, not both.")
            p = _resolve_input_file(image_path)
            res = beat_wave.analyze_waveform_image(
                p,
                ms_per_px=ms_per_px,
                bpm=bpm,
                grid_beats=grid_beats,
                dark_threshold=dark_threshold,
                bin_ms=bin_ms,
                max_bins=max_bins,
            )
        else:
            ref = file_ref or wav_path
            if not ref:
                raise ToolError("Provide wav_path, file_ref or image_path.")
            p = _resolve_input_file(ref)
            res = beat_wave.analyze_audio_wave(
                p,
                start_sec=start_sec,
                duration_sec=duration_sec,
                onset_sec=onset_sec,
                bin_ms=bin_ms,
                max_bins=max_bins,
                max_file_sec=max_file_sec,
            )
        return _pretty(res)
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Synthesize pitch-swept drum waveform",
    description=(
        "Synthesize a pitch-swept drum waveform from a recipe (analyze_beat_wave) or explicit "
        "parameters and write a 48 kHz PCM_24 WAV. All parameters are exposed: f_start_hz, "
        "f_end_hz, pitch_tau_ms or explicit pitch_points [[t_sec,hz],...], duration_sec, "
        "envelope_bins + envelope_bin_ms or envelope_points [[t_sec,amp],...], click_amp/hp/lp/"
        "tau/start, rms50, peak_max, fade_out_ms, edge_fade_ms, seed. Re-analyzes the written "
        "file. With load_to_pad=true loads it onto a Drum Machine pad (overwrite_pad required "
        "for occupied pads) and retries until verified. Default output is the project's managed "
        "samples dir."
    ),
)
def synthesize_beat_wave(
    recipe: dict | None = None,
    f_start_hz: float | None = None,
    f_end_hz: float | None = None,
    pitch_tau_ms: float | None = None,
    pitch_points: list[list[float]] | None = None,
    duration_sec: float | None = None,
    envelope_points: list[list[float]] | None = None,
    envelope_bins: list[float] | None = None,
    envelope_bin_ms: float | None = None,
    click_amp: float | None = None,
    click_hp_hz: float | None = None,
    click_lp_hz: float | None = None,
    click_tau_ms: float | None = None,
    click_start_ms: float | None = None,
    seed: int = 11,
    rms50: float | None = None,
    peak_max: float = 0.85,
    fade_out_ms: float | None = None,
    edge_fade_ms: float = 4.0,
    output_path: str | None = None,
    name: str | None = None,
    load_to_pad: bool = False,
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    overwrite_pad: bool = False,
) -> str:
    try:
        audio, info = beat_wave.synthesize_beat_wave(
            recipe=recipe,
            f_start_hz=f_start_hz,
            f_end_hz=f_end_hz,
            pitch_tau_ms=pitch_tau_ms,
            pitch_points=pitch_points,
            duration_sec=duration_sec,
            envelope_points=envelope_points,
            envelope_bins=envelope_bins,
            envelope_bin_ms=envelope_bin_ms,
            click_amp=click_amp,
            click_hp_hz=click_hp_hz,
            click_lp_hz=click_lp_hz,
            click_tau_ms=click_tau_ms,
            click_start_ms=click_start_ms,
            seed=int(seed),
            rms50=rms50,
            peak_max=float(peak_max),
            fade_out_ms=fade_out_ms,
            edge_fade_ms=float(edge_fade_ms),
        )
        sdir = samples_dir()
        if output_path:
            out = resolve_output_path(output_path, persistent=True, default_root=sdir)
        else:
            base = name or f"beat-wave-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            if not base.lower().endswith(".wav"):
                base += ".wav"
            out = resolve_output_path(base, persistent=True, default_root=sdir)
        p = beat_wave.write_wave(out, audio)
        result = {
            "ok": True,
            "file": str(p),
            "info": info,
            "analysis": beat_wave.analyze_audio_wave(p, duration_sec=info.get("duration_sec")),
        }
        if load_to_pad:
            load_res = None
            last_err = None
            for _ in range(5):
                try:
                    lr = bitwig.load_sample_to_pad(
                        sample_path=str(p),
                        track_name=track_name,
                        track_index=track_index,
                        pad_key=pad_key,
                        pad_name=pad_name,
                        overwrite=bool(overwrite_pad),
                    )
                    load_res = lr
                    if isinstance(lr, dict) and lr.get("verification") == "verified":
                        break
                except Exception as e:
                    last_err = e
                time.sleep(0.35)
            result["padLoad"] = load_res
            if load_res is None and last_err is not None:
                result["padLoadError"] = f"{type(last_err).__name__}: {last_err}"
        return _pretty(result)
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"{type(e).__name__}: {e}")


@mcp.tool(
    title="Read full-resolution clip notes",
    description=(
        "Read every note in a Clip Launcher slot across the entire loop at fine resolution "
        "(default 0.0625 beats). Returns notes with key, startBeats, durationBeats, normalized "
        "velocity + velocity127, chance, muted, channel, plus clip metadata. If a canonical "
        "micro-timing sidecar matches the live clip's grid fingerprint, exact stored timing is "
        "returned (source='canonical'); otherwise the grid read is returned (source='grid')."
    ),
)
def read_clip_notes(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    key_min: int | None = None,
    key_max: int | None = None,
    step_size: float = 0.0625,
) -> str:
    return _guarded(
        bitwig.read_clip_notes,
        slot=slot,
        track_name=track_name,
        track_index=track_index,
        key_min=key_min,
        key_max=key_max,
        step_size=step_size,
    )


@mcp.tool(
    title="Adjust drum pattern timing/velocity/duration",
    description=(
        "Transform every note in a pattern clip: quantize -> timing offset -> swing -> humanize -> "
        "velocity -> duration. Fields: timing_offset_ms (milliseconds) and timing_offset_beats "
        "(absolute beats) shift notes; quantize_grid_beats (>0 beats; null/0 disables) with "
        "quantize_strength (0..1); swing is a legacy fraction of swing_grid_beats added to odd "
        "subdivisions (e.g. swing=0.2, swing_grid_beats=0.25 moves odd 16ths +0.05 beats; for "
        "musical 56% 8th swing use swing=0.12, swing_grid_beats=0.5 -> offbeat 8ths move 0.5 to "
        "0.56). swing_grid_beats default 0.25 (16ths); use 0.5 for 8th-note pairs. humanize_ms / "
        "humanize_velocity add random jitter; velocity_scale/offset/gamma and "
        "duration_scale/duration_beats/duration_offset_beats adjust dynamics/length.\n"
        "per_pad: object mapping a pad key or kit pad name to a transform object using the same "
        "fields (timing_offset_ms, timing_offset_beats, quantize_grid_beats, quantize_strength, "
        "swing, swing_grid_beats, velocity_scale/offset/gamma, duration_scale/duration_beats/"
        "duration_offset_beats, drop). Example line 1: per_pad={'606 Snare': "
        "{'timing_offset_ms': 14, 'quantize_grid_beats': 0}}. Example line 2: "
        "adjust_drum_pattern(slot=0, swing=0.12, swing_grid_beats=0.5, "
        "per_pad={'606 Snare': {'timing_offset_ms': 14}}).\n"
        "dry_run=true returns the plan without writing; otherwise writes via .bwmcp import "
        "(micro-timing preserved, snapshot saved, Bitwig Undo applies)."
    ),
)
def adjust_drum_pattern(
    slot: Annotated[int, Field(description="Clip Launcher slot index (>= 0).", ge=0)],
    track_name: Annotated[str | None, Field(description="Track name selector; omit to use track_index or default drum track.")] = None,
    track_index: Annotated[int | None, Field(description="Track index selector.")] = None,
    name: Annotated[str | None, Field(description="Optional new clip name.")] = None,
    timing_offset_ms: Annotated[float, Field(description="Shift every note by this many milliseconds (+/-).")] = 0.0,
    timing_offset_beats: Annotated[float, Field(description="Shift every note by absolute beat offset (+/-).")] = 0.0,
    quantize_grid_beats: Annotated[float | None, Field(description="Quantize grid in beats (>0; null/0 disables).")] = None,
    quantize_strength: Annotated[float, Field(description="Quantize strength 0..1 (1=full snap).", ge=0, le=1)] = 1.0,
    swing: Annotated[float, Field(description="Legacy swing fraction of swing_grid_beats added to odd subdivisions: offset = swing * swing_grid_beats beats. E.g. swing=0.12, swing_grid_beats=0.5 moves offbeat 8ths from 0.5 to 0.56 (56% swing); swing=0.2, swing_grid_beats=0.25 moves odd 16ths +0.05 beats.")] = 0.0,
    swing_grid_beats: Annotated[float, Field(description="Swing subdivision grid in beats: 0.5 for 8th-note pairs, 0.25 for 16th-note pairs. Default 0.25.")] = 0.25,
    humanize_ms: Annotated[float, Field(description="Random ± timing jitter in milliseconds.")] = 0.0,
    humanize_velocity: Annotated[float, Field(description="Random ± velocity jitter in 0..1 units.")] = 0.0,
    velocity_scale: Annotated[float, Field(description="Multiply note velocities by this factor.")] = 1.0,
    velocity_offset: Annotated[float, Field(description="Add this amount to note velocities.")] = 0.0,
    velocity_gamma: Annotated[float, Field(description="Velocity gamma curve (>0).")] = 1.0,
    duration_scale: Annotated[float, Field(description="Multiply note durations by this factor.")] = 1.0,
    duration_beats: Annotated[float | None, Field(description="Set all note durations to this many beats (>0).")] = None,
    duration_offset_beats: Annotated[float, Field(description="Add this many beats to every duration.")] = 0.0,
    per_pad: Annotated[dict | None, Field(description="Per-pad transform overrides keyed by pad key or kit pad name; value is an object of transform fields: timing_offset_ms, timing_offset_beats, quantize_grid_beats, quantize_strength, swing, swing_grid_beats, velocity_scale, velocity_offset, velocity_gamma, duration_scale, duration_beats, duration_offset_beats, drop. Example: {'606 Snare': {'timing_offset_ms': 14, 'quantize_grid_beats': 0}}.")] = None,
    length_beats: Annotated[float | None, Field(description="Clip loop length in beats; preserves current length when omitted.")] = None,
    seed: Annotated[int | None, Field(description="Deterministic RNG seed for humanize jitter.")] = None,
    dry_run: Annotated[bool, Field(description="Return the planned changes without writing.")] = False,
    verify: Annotated[bool, Field(description="Read back and verify notes after writing.")] = True,
    max_report: Annotated[int, Field(description="Maximum number of change records to include.")] = 20,
) -> str:
    return _guarded(
        pattern_edit.adjust_drum_pattern,
        slot=slot,
        track_name=track_name,
        track_index=track_index,
        name=name,
        timing_offset_ms=timing_offset_ms,
        timing_offset_beats=timing_offset_beats,
        quantize_grid_beats=quantize_grid_beats,
        quantize_strength=quantize_strength,
        swing=swing,
        swing_grid_beats=swing_grid_beats,
        humanize_ms=humanize_ms,
        humanize_velocity=humanize_velocity,
        velocity_scale=velocity_scale,
        velocity_offset=velocity_offset,
        velocity_gamma=velocity_gamma,
        duration_scale=duration_scale,
        duration_beats=duration_beats,
        duration_offset_beats=duration_offset_beats,
        per_pad=per_pad,
        length_beats=length_beats,
        seed=seed,
        dry_run=dry_run,
        verify=verify,
        max_report=max_report,
    )


@mcp.tool(
    title="Edit individual clip notes",
    description=(
        "Fine-grained note edits: edits (match by key/pad_name + startBeats within tolerance, "
        "then set/delete), add_notes, delete_notes. Supports {'match':{...},'set':{...}} or flat "
        "form (key/pad_name, startBeats, toleranceBeats, newStartBeats, newVelocity, "
        "newDurationBeats, newKey). Writes via .bwmcp import (micro-timing preserved, snapshot "
        "saved, Bitwig Undo applies); dry_run=true plans only."
    ),
)
def edit_clip_notes(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    edits: list[dict] | None = None,
    add_notes: list[dict] | None = None,
    delete_notes: list[dict] | None = None,
    name: str | None = None,
    length_beats: float | None = None,
    dry_run: bool = False,
    verify: bool = True,
    max_report: int = 20,
) -> str:
    return _guarded(
        pattern_edit.edit_clip_notes,
        slot=slot,
        track_name=track_name,
        track_index=track_index,
        edits=edits,
        add_notes=add_notes,
        delete_notes=delete_notes,
        name=name,
        length_beats=length_beats,
        dry_run=dry_run,
        verify=verify,
        max_report=max_report,
    )


@mcp.tool(
    title="List native Bitwig devices",
    description=(
        "List installed Bitwig native devices with their insertion UUIDs (parsed from the "
        "Bitwig device index). Filter with query (e.g. 'kick', 'polymer', 'grid', 'sampler'). "
        "Use a returned name or UUID with insert_pad_device."
    ),
)
def list_native_devices(query: str | None = None, limit: int = 500) -> str:
    return _guarded(bitwig.list_native_devices, query=query, limit=limit)


@mcp.tool(
    title="Insert native Bitwig device on pad",
    description=(
        "Insert a native Bitwig device (by name, e.g. 'E-Kick', 'Polymer', 'Poly Grid', or "
        "UUID) onto a Drum Machine pad via DrumPad.insertionPoint().insertBitwigDevice(). "
        "With pad_key/pad_name omitted picks the first free pad key. Bitwig's pad insertion "
        "point replaces the pad's current device; clear_pad=true deletes existing pad "
        "devices first. Returns before/after pad devices and verified readback. "
        "Use inspect_pad_params/set_pad_param afterwards to read/tune device pages."
    ),
)
def insert_pad_device(
    device: str,
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    clear_pad: bool = False,
    expected_name: str | None = None,
) -> str:
    return _guarded(
        bitwig.insert_pad_device,
        device=device,
        track_name=track_name,
        track_index=track_index,
        pad_key=pad_key,
        pad_name=pad_name,
        clear_pad=clear_pad,
        expected_name=expected_name,
    )


@mcp.tool(
    title="Delete pad device",
    description=(
        "Delete a device from a Drum Machine pad's device chain (device_index 0..3) and "
        "return verified before/after pad device readback."
    ),
)
def delete_pad_device(
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    device_index: int = 0,
) -> str:
    return _guarded(
        bitwig.delete_pad_device,
        track_name=track_name,
        track_index=track_index,
        pad_key=pad_key,
        pad_name=pad_name,
        device_index=device_index,
    )


@mcp.tool(
    title="Inspect pad device parameters",
    description=(
        "List a Drum Machine pad's devices and the selected device's remote-control pages/"
        "parameters. Works for the pad Sampler (Overview: Filter Freq/Reso, Vel Sens, Gain, "
        "Pan, Output; Perform: Speed, Pitch, Start Pos, Loop/Start/Len; Amp EG: Attack, Decay, "
        "Sustain, Release, Hold; Vibrato) and native instruments such as E-Kick (Kick: Osc "
        "Decay, Tuning, Tone, Amount, Decay, Shape, Vel Sens, Output) or Polymer. "
        "With page_index omitted every page is read and the original page is restored; "
        "provide page_index to inspect only that page."
    ),
)
def inspect_pad_params(
    track_name: str | None = None,
    track_index: int | None = None,
    pad_key: int | None = None,
    pad_name: str | None = None,
    page_index: int | None = None,
    device_index: int = 0,
) -> str:
    return _guarded(
        bitwig.inspect_pad_params,
        track_name=track_name,
        track_index=track_index,
        pad_key=pad_key,
        pad_name=pad_name,
        page_index=page_index,
        device_index=device_index,
    )


@mcp.tool(
    title="Set pad Sampler parameter",
    description=(
        "Set a normalized (0..1) parameter on a pad's Sampler remote-control page by "
        "param_name or param_index, optionally selecting page_index (0=Overview, 1=Perform, "
        "2=Amp EG, 3=Vibrato). Returns before/after, displayed value, and verified readback; "
        "expected_current guards against stale targets."
    ),
)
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
) -> str:
    return _guarded(
        bitwig.set_pad_param,
        value=value,
        track_name=track_name,
        track_index=track_index,
        pad_key=pad_key,
        pad_name=pad_name,
        device_index=device_index,
        page_index=page_index,
        param_index=param_index,
        param_name=param_name,
        expected_current=expected_current,
    )


@mcp.tool(
    title="Read/update clip container, shuffle and accent",
    description=(
        "Read a Clip Launcher clip's loop bounds, name, shuffle (bool) and accent (0..1) when "
        "called with no update fields. Provide any of loop_enabled, loop_start_beats, "
        "loop_length_beats, play_start_beats, play_stop_beats, name, shuffle, accent to update "
        "and receive verified readback with warnings."
    ),
)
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
) -> str:
    return _guarded(
        bitwig.clip_properties,
        slot=slot,
        track_name=track_name,
        track_index=track_index,
        loop_enabled=loop_enabled,
        loop_start_beats=loop_start_beats,
        loop_length_beats=loop_length_beats,
        play_start_beats=play_start_beats,
        play_stop_beats=play_stop_beats,
        name=name,
        shuffle=shuffle,
        accent=accent,
    )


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
