# drum-mcp — Python MCP server for Bitwig Drum Machine control and CPU DSP

One stdio `FastMCP` server for Bitwig Drum Machine control (over `httpx` to the frozen bridge at
`127.0.0.1:8182`) and local CPU DSP. It owns kit-aware pad resolution, ASCII grid I/O, `.bwmcp`
generation, clip snapshots, caches, and async jobs.

The generic bridge client, track resolution, canonical core helpers, and core tool payloads come
from the sibling [`bitwig-core-mcp`](../bitwig-core-mcp) package (declared as a local path source in
`pyproject.toml`). Keep the sibling checkout next to this directory when running `uv sync`.

Two-take vocal alignment lives in the separate `voice-mcp` server; import its `.bwmcp` output with
`import_clip`.

## Environment / bootstrap

```sh
cd drum-mcp
uv sync --frozen        # Python 3.12 venv at .venv from pyproject.toml + uv.lock
./run.sh                # sets cache/work env defaults and runs server.py (stdio)
```

`pyproject.toml` pins **CPU-only PyTorch** with an explicit index so later `uv add`s cannot pull CUDA
wheels:

```toml
[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cpu" }]
torchaudio = [{ index = "pytorch-cpu" }]
```

Basic Pitch 0.4.0 is installed for its bundled ONNX model (`nmp.onnx`) via `onnxruntime`;
`[tool.uv] exclude-dependencies = ["tensorflow", "tensorflow-macos", "coremltools", "tflite-runtime"]`
keeps the resolver on Python 3.12, and `environments` limits the lock to Linux x86_64.
`requirements.txt` is a freeze snapshot of the working venv.

Environment overrides used by `run.sh`:

| Variable | Default |
| --- | --- |
| `BITWIG_MCP_BASE_URL` / `DRUMSMCP_BASE_URL` | `http://127.0.0.1:8182` (`BITWIG_MCP_BASE_URL` takes precedence) |
| `DRUMSMCP_AUDIO_ROOT` | `~/Bitwig Studio/Projects/New 1/recordings` |
| `DRUMSMCP_DSP_WORK_DIR` | `/tmp/drumsmcp-dsp` |
| `DRUMSMCP_STATE_DIR` | `drum-mcp/state` |
| `DRUMSMCP_PROJECT_ROOT` | parent of `DRUMSMCP_AUDIO_ROOT` (project folder) |
| `DRUMSMCP_SAMPLES_DIR` | `<project>/samples/drumsmcp` (persistent rendered WAVs; never `/tmp`) |
| `DRUMSMCP_DEFAULT_TRACK` | unset (auto-picks the single Drum Machine track) |
| `DRUMSMCP_STEM_CACHE_KEEP` | `10` stem runs under `WORK_DIR/stems` |
| `TORCH_HOME` / `HF_HOME` | `~/.cache/drumsmcp/{torch,hf}` |

## Bitwig tools

| Tool | Purpose |
| --- | --- |
| `capabilities` | Advertise `bitwig-mcp-core/v0` capabilities, `bitwig-drum-mcp-profile/v0`, and extensions. |
| `bridge_health` | Host/app/API version, importer extension, transport state. |
| `server_status` | Canonical structured status envelope for `bitwig-mcp-core/v0` (wraps bridge health). |
| `get_session` | Transport, tracks (Drum Machine flag, mute/solo/volume), scenes, occupied slots. |
| `list_tracks` | Canonical structured track list (index, name, type, Drum Machine flag, mute/solo/volume). |
| `list_scenes` | Canonical structured scene list (index, name, occupation summary). |
| `launch_clip` | Canonical structured Clip Launcher slot launch (`slot`, optional track selector). |
| `inspect_drum_kit(track_name?, track_index?)` | Drum Machine device/preset, populated pads (`key == MIDI note`, name, mute, solo, volume, pan), remote-control page + parameters. |
| `set_drum_params(...)` | Pad `mute`/`solo`/`volume`/`pan` (by `pad_key` or `pad_name`) and/or remote control (`param_index`/`param_name`, `value` 0..1, optional `page_index`). |
| `read_drum_pattern(slot, ...)` | ASCII grid with kit pad names (`X` accent, `x` hit, `o` medium, `g` ghost, `.` rest) + clip metadata; optional raw notes. |
| `write_drum_pattern(slot, ...)` | Write `grid` (pad name -> step string) or `hits`. Step grid for exact steps; `.bwmcp` import automatically when `name`, `swing`, `humanize`, `timing_jitter_ms`, `velocity_jitter` set or `sync="import"`. `overwrite=false` default; snapshots first. |
| `import_clip(slot, path, ...)` | Import `.bwmcp`/`.mid`/`.wav` via the bridge (undoable in Bitwig). `overwrite=false` default; snapshot when replacing. |
| `delete_clip(slot, ...)` | Delete a slot clip (snapshot first for Drum Machine tracks). |
| `transport(action, tempo?, beats?, enabled?, track_name?, track_index?, slot?)` | `play`, `continue`, `stop`, `togglePlay`, `undo`, `redo`, `setTempo` (20..999), `setPosition` (`beats`), `arrangerRecord` (`enabled`), `returnToArrangement` (optional track; global when omitted), `launchClip` (track + `slot`). Returns action extras + transport state (`positionBeats`, `arrangerRecordEnabled`). |
| `print_slot_to_arrangement(slot, track_name?, track_index?, start_beats=0, end_beats?, timeout_sec?, poll_interval_sec=0.1, stop_margin_beats=0.03, stop_other_launcher_tracks=false)` | Real-time print of a launcher clip onto its track's Arrangement. Pre-flight refuses other record-armed tracks (`other_tracks_armed`) and other playing/queued Launcher clips (`other_launcher_playing`, or stop them with `stop_other_launcher_tracks=true`). Sequence: stop → setPosition → arrangerRecord(true) → launchClip → play only if needed → tightly poll playhead to `end_beats - stop_margin_beats` (default 0.03 beats; tail polling tightens to ~3–10 ms) → stop → arrangerRecord(false) → returnToArrangement(track); cleanup always runs. Returns `ok`, `stopTargetBeats`, `preflight`, actions, `timedOut`, `lastPositionBeats`, `cleanupErrors`, final transport. Usable via `start_job` for long prints. |
| `restore_snapshot(snapshot_id)` | Imported clips are re-imported from `sourceFile`; grid clips are re-written note-for-note at 1/64-beat resolution. |
| `list_snapshots(track_name?, slot?, limit?)` | List snapshots newest-first. |

## Specification conformance (`bitwig-mcp-core/v0`)

`capabilities` advertises profile `bitwig-drum-mcp-profile/v0` and the implemented core subset: `health`, `session`, `transport`, `tracks`, `clip-slots` (plus DSP/async/audio-warp/verification extensions). Canonical structured tools: `server_status`, `list_tracks`, `list_scenes`, `launch_clip`.

**`/v1/clip/grid` generic-clip probe (2026-12-22):**

- **Arbitrary track + slot:** yes. The handler resolves any track via `resolveTrackIndex`, uses `Track.clipLauncherSlotBank()` and `cursorTrack.createLauncherCursorClip(...)`; no Drum Machine check. Live GET worked on track 1 (audio) slots 2 and 7 as well as the Drum Machine track.
- **Generic note structure:** yes. Responses use `x` (step), `y` (MIDI pitch 0..127), normalized `velocity`, `duration` and chance/repeat/mute fields; there is no pad-name or Drum Machine mapping.
- **Non-drum MIDI write:** source-level generic (`slot.createEmptyClip` + `cursorClip.setStep`), but live proof is pending: the baseline project has only one Instrument track (track 0, Drum Machine); the other tracks are Audio/Effect/Master. Until a non-drum MIDI instrument track is available for a live write/readback check, the server conservatively keeps the `clip-notes` core capability **unsupported** and does not expose generic `read_clip`/`write_clip`.
- `scenes` is also not advertised as complete because `launch_scene` is not exposed by the frozen v1 bridge; `list_scenes` is available. Generic `devices` (`list_devices`/`set_device_param`) are not advertised for the same bridge-surface reason.

The shared `bitwig-mcp-core/v0` specification and conformance fixtures live in
[`Vanuan/daw-mcp-specification`](https://github.com/Vanuan/daw-mcp-specification); this repository's
smoke test covers the full tool surface locally.

Pattern input details:

- `grid`: `{ "Kick": "x...x...x...x...", "Snare 1": "....x.......x...", "HH Closed": "x.x.x.x.x.x.x.x." }`.
  Characters: `.` `-` `_` rest; `X` 1.0; `x` 0.8; `o` 0.6; `g` 0.3; digits `1`-`9` = velocity/9.
  Pad names resolve case-insensitively / by unique substring against the live kit.
- `hits`: `{pad|pad_name|key, step|beat|start_beats, velocity (0..1 or 1..127), duration_beats?, chance?, muted?}`.
  Fractional steps require `sync="import"`.
- `.bwmcp` import path sets clip name, loop length, micro-timing, chance/muted, and is covered by
  Bitwig's Undo. Grid path supports `mode="merge"`; import path requires `mode="replace"`.

Snapshots live in `state/snapshots/<id>.json`; imported-clip source paths are tracked in
`state/clip-sources.json` and matched by clip name so Undo cannot leave a stale entry. Grid snapshots
read at 0.0625 beats/step up to 1024 steps (16 bars at 4/4); restoration does not preserve clip names.
Snapshots are skipped for non-drum tracks (audio clips cannot be reconstructed).

## DSP tools

| Tool | Key behavior |
| --- | --- |
| `dsp_status` | Paths, disk free, versions, bridge reachability. |
| `extract_drum_pattern(wav_path, is_full_mix=false, target_bpm?, sensitivity=0.5, include_hits=false, anchor="file_start", start_sec?, end_sec?)` | Multi-band spectral-flux onsets (low/mid/high) + rule-based classification into `kick`, `snare`, `hh_closed`, `hh_open`, `tom`, `cymbal`, `perc`. Optional Demucs isolation for full mixes; stem cache capped at 10 runs. `start_sec`/`end_sec` crop before Demucs/analysis (times relative to slice). `anchor="file_start"` (default, `t=0` of WAV) or `"first_downbeat"` (shifts beat 0 to first downbeat/beat, drops pre-origin hits); pattern stores `anchor`, `beatOriginSec`, `slice`, `sourceTimeSec`. |
| `push_drum_pattern_to_bitwig(pattern_id, slot, track_name?, pad_map?, quantize_ratio=1.0, step_beats=0.25, length_beats?, name?, overwrite=false, min_confidence=0.0)` | Maps classes to live kit pad names, emits `.bwmcp` notes, imports via `/v1/clip/import`. `quantize_ratio` 1 = hard grid, 0 = raw timing, in-between blends. |
| `analyze_audio(wav_path, run_stems=false, transcribe_midi=true, precise_beats=false, start_sec?, end_sec?)` | Levels, band profile, key, tempo, optional Demucs stems/energy shares, Basic Pitch transcription (`.mid` + events JSON), heuristic instrument hints, optional beat_this beats. `start_sec`/`end_sec` slice the file before all analysis including Demucs and transcription; response reports `slice` and `analyzedFile`. |
| `compare_tracks(ref_wav, target_wav)` | Tempo/key comparison, onset-envelope offset, per-band dB differences, masking hotspots. |

### Launcher vs Arrangement

The bridge only reads/writes Clip Launcher slots (it cannot read/write the Arrangement). Two workflows are now
supported:

- **Hybrid audition:** `transport(action="setPosition", beats=...)` + `transport(action="launchClip", track_name=..., slot=...)`
  (launching from stopped starts playback itself) — Bitwig's per-track launcher override locks the beat against
  Arrangement WAV/vocal tracks. Release with `transport(action="returnToArrangement", track_name=...)`.
- **Print to Arrangement:** `print_slot_to_arrangement(...)` records the launched clip onto the track timeline in
  real time via global Arranger Record. Verified on a scratch clip at beat 1000 (80 BPM, 4 beats): recorded in ~3 s,
  cleanup disabled Arranger Record and returned the track, and one Bitwig Undo reverted the pass.

`afterTrackInsertionPoint().insertFile()` (dropping `.bwmcp` directly onto the Arrangement) and `createArrangerCursorClip`
remain untested/unexposed.

### Async jobs

Cold Demucs separation of 30 s audio took 28.73 s on CPU;
a cold `extract_drum_pattern(is_full_mix=true)` is ~40 s end-to-end. Use:

- `start_job(operation, parameters)` → returns `{jobId, status: "pending", ...}` immediately.
  Whitelisted operations: `extract_drum_pattern`, `push_drum_pattern_to_bitwig`, `analyze_audio`,
  `compare_tracks`, `print_slot_to_arrangement`.
- `get_job_status(job_id, wait_seconds=0)` → poll; optional blocking wait up to 60 s. Completed jobs
  include `result` (same payload as the synchronous tool); failures include `error`.

Synchronous tools remain available for quick calls (<~5 s). Jobs are in-memory (last 20) and daemon
threads; results/artifacts are still cached on disk.

## Artifacts

- `WORK_DIR/patterns/<patternId>/pattern.json` and `to_bitwig.bwmcp`.
- `WORK_DIR/analysis/<id>.json`, `WORK_DIR/stems/<hash>/{drums,bass,other,vocals}.wav` (max 10 runs),
  `WORK_DIR/midi/<hash>.mid` + events.
- `STATE_DIR/snapshots/`, `STATE_DIR/generated/` (`.bwmcp` patterns from `write_drum_pattern`).

## Accuracy / limitations

- Drum classification is rule-based; simultaneous kick+snare hits are separated by band, but hats
  masked by loud snare/kick spectra may be missed; toms/cymbals are inferred from centroid/decay.
  Per-hit confidence and features are stored; override with `pad_map` or adjust `quantize_ratio`.
- Key/tempo estimates are advisory (librosa chroma Krumhansl / autocorrelation).

## Tests

```sh
.venv/bin/python test/smoke.py
SMOKE_BITWIG=1 .venv/bin/python test/smoke.py   # also pushes into slot 7 and deletes it
```

The smoke test generates synthetic drum + comparison-target fixtures in `/tmp`, exercises all 22 synchronous tools
plus `start_job`/`get_job_status`, and requires slot 7 on the default drum track to be empty.
Set `SMOKE_ARRANGEMENT=1` to also run a print-to-Arrangement pass at beat 1000 and undo it.
