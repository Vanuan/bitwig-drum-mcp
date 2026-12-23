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

The server is live-project-first and Bitwig-config-driven: on every path-dependent call it reads `GET /v1/project` (name + modified), discovers project/library/sound-content roots from Bitwig's `*.prefs`, and uses `tempfile`/`platformdirs` for scratch/caches. Static env vars are optional overrides only; there is no `*_AUDIO_ROOT` override and no CWD fallback. Relative inputs resolve strictly in order: `recordings/` -> `samples/` -> `samples/drumsmcp/` -> project dir -> discovered library/sound-content roots. Tools return short `fileId` handles (`rec:`/`smp:`/`proj:`/`asset:`) accepted as `file_ref` or `wav_path`.

Optional environment overrides (none are required for normal operation; `run.sh` sets only the bridge URL):

| Variable | Default |
| --- | --- |
| `BITWIG_MCP_BASE_URL` / `DRUMSMCP_BASE_URL` | `http://127.0.0.1:8182` (`BITWIG_MCP_BASE_URL` takes precedence) |
| `BITWIG_CONFIG_DIR` | OS-standard Bitwig config dir (discovered from platform defaults) |
| `BITWIG_PROJECTS_ROOTS` | unset — project roots discovered from Bitwig `*.prefs` |
| `BITWIG_ASSET_ROOTS` | unset — uses discovered Bitwig library/sound-content roots |
| `BITWIG_PROJECT_OVERRIDE` | unset (headless project dir or `.bwproject`; never needed in Zed) |
| `DRUMSMCP_WORK_DIR` / `DRUMSMCP_DSP_WORK_DIR` | platform temp dir + `/drumsmcp-dsp` |
| `DRUMSMCP_STATE_DIR` | `drum-mcp/state` |
| `DRUMSMCP_SAMPLES_DIR` / `BITWIG_MANAGED_SAMPLES_DIR` | `<current project>/samples/drumsmcp` (persistent rendered WAVs; never temp; platform data fallback when projectBinding != `file`) |
| `BITWIG_OUTPUT_ROOTS` | unset (optional extra output allowlist) |
| `DRUMSMCP_DEFAULT_TRACK` | unset (auto-picks the single Drum Machine track) |
| `DRUMSMCP_STEM_CACHE_KEEP` | `10` stem runs under `WORK_DIR/stems` |
| `TORCH_HOME` / `HF_HOME` | `platformdirs` cache dir + `/torch` and `/hf` |

## Bitwig tools

| Tool | Purpose |
| --- | --- |
| `capabilities` | Advertise `bitwig-mcp-core/v0` capabilities, `bitwig-drum-mcp-profile/v0`, and extensions. |
| `bridge_health` | Host/app/API version, importer extension, transport state. |
| `server_status` | Canonical structured status envelope for `bitwig-mcp-core/v0` (wraps bridge health). |
| `get_session` | Transport, tracks (Drum Machine flag, mute/solo/volume), scenes, occupied slots. |
| `get_project` | Current opened project: `name`, `modified`, `projectBinding` (`file`/`untitled`/`ambiguous`/`unknown`), resolved `.bwproject` `path`, `projectDir`, `recordingsDir`, `samplesDir`, `managedSamplesDir` (with existence flags). Read-only. |
| `list_audio_files(scope, pattern?, sort?, limit?, include_metadata?, subdir?, recursive?, extensions?)` | Read-only audio discovery under `project`/`recordings`/`samples`/`assets` (discovered Bitwig library/sound-content roots including `installed-packages`, plus optional `BITWIG_ASSET_ROOTS`). Returns `fileId` handles (`rec:`/`smp:`/`proj:`/`asset:`) accepted by DSP tools; header-only `soundfile.info` metadata; no full decode. |
| `list_tracks` | Canonical structured track list (index, name, type, Drum Machine flag, mute/solo/volume). |
| `list_scenes` | Canonical structured scene list (index, name, occupation summary). |
| `launch_clip` | Canonical structured Clip Launcher slot launch (`slot`, optional track selector). |
| `launch_scene` | Canonical scene launch by index or name. **May start transport playback and affects every track in the scene**; empty scenes are valid. |
| `read_clip(slot, ...)` | Canonical clip metadata + MIDI notes (`occupied`, `contentType`, `clip`, `notes`). Read-only; may change track/clip selection. Empty slots return a successful empty result. |
| `write_clip(slot, notes, ...)` | Canonical MIDI note write; `overwrite=false` default, `mode="replace"|"merge"`, full-batch validation, duplicate pitch/start/channel rejected. Grid writes are not in Bitwig's Undo stack. |
| `list_devices(track_name?, track_index?, include_parameters?)` | Canonical device list (first 8 devices on a track or the selected track). `include_parameters=true` reads the active remote-control page and may change selection/focus. |
| `set_device_param(value, ...)` | Canonical normalized device parameter set with optional `expected_current` guard; resolves track/device/param before writing and reports `verified`/`acknowledged`. |
| `assign_drum_machine(track_name?, track_index?, position="end", device_index?, device_name?)` | Insert a Drum Machine device on an Instrument track via `InsertionPoint.insertBitwigDevice(UUID)`. `position` is `end`, `start`, `before`, `after`, or `replace`; before/after/replace require `device_index` or `device_name`. Returns tracked device info with verified index/name/preset. The inserted device starts from the `init` preset (no populated pads); duplicate a populated kit track with `duplicate_track` if you need playable pads immediately. |
| `inspect_drum_kit(track_name?, track_index?)` | Drum Machine device/preset, populated pads (`key == MIDI note`, name, mute, solo, volume, pan), remote-control page + parameters. |
| `load_sample_to_pad(sample_path, track_name?, track_index?, pad_key?, pad_name?, overwrite=false, expected_name?)` | Load an audio file onto a Drum Machine pad via `DrumPad.insertionPoint().insertFile()`. With no pad selector picks the first free key (prefers 36..127). On an empty pad creates the pad + Sampler and names the pad after the sample; on an occupied pad replaces the existing sampler sample only with `overwrite=true` (`409 pad_occupied` otherwise). Returns verified pad/sample names and per-pad device readback. |
| `set_drum_params(...)` | Pad `mute`/`solo`/`volume`/`pan`/`pad_label` (by `pad_key` or `pad_name`), `clear_pad_mutes`/`clear_pad_solos` (clear all pad mutes/solos), and/or remote control (`param_index`/`param_name`, `value` 0..1, optional `page_index`). |
| `read_drum_pattern(slot, ...)` | ASCII grid with kit pad names (`X` accent, `x` hit, `o` medium, `g` ghost, `.` rest) + clip metadata; optional raw notes. |
| `write_drum_pattern(slot, ...)` | Write `grid` (pad name -> step string) or `hits`. Step grid for exact steps; `.bwmcp` import automatically when `name`, `swing`, `humanize`, `timing_jitter_ms`, `velocity_jitter` set or `sync="import"`. `overwrite=false` default; snapshots first. |
| `import_clip(slot, path, ...)` | Import `.bwmcp`/`.mid`/`.wav` via the bridge (undoable in Bitwig). `overwrite=false` default; snapshot when replacing. |
| `delete_clip(slot, ...)` | Delete a slot clip (snapshot first for Drum Machine tracks). |
| `transport(action, tempo?, beats?, enabled?, track_name?, track_index?, slot?)` | `play`, `continue`, `stop`, `togglePlay`, `undo`, `redo`, `setTempo` (20..999), `setPosition` (`beats`), `arrangerRecord` (`enabled`), `returnToArrangement` (optional track; global when omitted), `launchClip` (track + `slot`). Returns action extras + transport state (`positionBeats`, `arrangerRecordEnabled`). |
| `print_slot_to_arrangement(slot, track_name?, track_index?, start_beats=0, end_beats?, timeout_sec?, poll_interval_sec=0.1, stop_margin_beats=0.03, stop_lead_sec=0.2, stop_other_launcher_tracks=false)` | Real-time print of a launcher clip onto its track's Arrangement. Pre-flight refuses other record-armed tracks (`other_tracks_armed`) and other playing/queued Launcher clips (`other_launcher_playing`, or stop them with `stop_other_launcher_tracks=true`). Sequence: stop → setPosition → arrangerRecord(true) → launchClip → play only if needed → tightly poll playhead to the stop target → stop → arrangerRecord(false) → returnToArrangement(track); cleanup always runs. Effective stop margin is `max(stop_margin_beats, stop_lead_sec * tempo / 60)` — `stop_lead_sec` compensates Bitwig control-surface stop latency so a looping clip does not wrap past `end_beats`. Returns `ok`, `stopTargetBeats`, `stopEffectiveMarginBeats`, `preflight`, actions, `timedOut`, `lastPositionBeats`, `cleanupErrors`, final transport. Usable via `start_job` for long prints. |
| `restore_snapshot(snapshot_id)` | Imported clips are re-imported from `sourceFile`; grid clips are re-written note-for-note at 1/64-beat resolution. Both paths then restore stored Launcher container fields (`name`, `loopStart`, `loopLength`, `playStart`, `playStop`, `loopEnabled`) via `POST /v1/clip/properties`. |
| `list_snapshots(track_name?, slot?, limit?)` | List snapshots newest-first. |

## Specification conformance (`bitwig-mcp-core/v0`)

`capabilities` advertises profile `bitwig-drum-mcp-profile/v0`, the **full eight** `bitwig-mcp-core/v0` capabilities (`health`, `session`, `transport`, `tracks`, `scenes`, `clip-slots`, `clip-notes`, `devices`), and the DSP/async/audio-warp/verification extensions. Canonical structured tools: `server_status`, `list_tracks`, `list_scenes`, `launch_clip`, `launch_scene`, `read_clip`, `write_clip`, `list_devices`, `set_device_param`.

**Bridge 1.2.0 core endpoints:**

- `POST /v1/scene` launches scenes by index or name; empty scenes are valid and may start transport. Bounded to the 16-scene bank (`scene.exists()` is checked).
- `GET /v1/devices` and `POST /v1/device/param` provide generic device listing and normalized remote-control parameter writes. Bounded to the first 8 devices and 64-track bank; `include_parameters=true` and `set_device_param` may change selected track/device/page focus. `expectedCurrent` guard tolerance is `1e-4`; readback verification tolerance is `1e-3`.
- `read_clip`/`write_clip` use the generic `/v1/clip/grid` endpoints (arbitrary track + slot, generic MIDI note fields). Note starts are read on a `step_size` grid (default `0.0625` beats, max 1024 scanned steps) and written at 1/256-beat resolution when the clip fits. Live write/readback was verified on the Drum Machine track; the baseline session still has no non-drum MIDI instrument track for a separate non-drum live proof. `clip-notes` is advertised because the tool contract is implemented and tested on an instrument track.

The shared `bitwig-mcp-core/v0` specification lives in
[`Vanuan/daw-mcp-specification`](https://github.com/Vanuan/daw-mcp-specification). This repository
owns the Drum Machine profile fixtures under `fixtures/tools/`, the captured golden baseline in
`fixtures/golden/`, and the replay runner `scripts/replay_fixtures.py`.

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
| `extract_drum_pattern(wav_path, is_full_mix=false, target_bpm?, sensitivity=0.5, include_hits=false, anchor="file_start", start_sec?, end_sec?, ghost_conf_max=0.70, ghost_vel_max=0.40)` | Multi-band spectral-flux onsets (low 30–130 Hz / mid / high) + rule-based classification into `kick`, `snare`, `hh_closed`, `hh_open`, `tom`, `cymbal`, `perc`. BPM is fitted from the beat sequence (half-beat insertions/skips handled) instead of a frame-quantized median gap. `kick`/`snare` co-onsets (±20 ms) are arbitrated against absolute 30–100 Hz sub energy relative to the clip's solo-kick p75; snares require 150–300 Hz body, and high-band snare candidates with `confidence < ghost_conf_max` and `velocity < ghost_vel_max` are dropped as hat bleed (`coOnsetKicksDropped`/`ghostSnaresDropped` reported). Optional Demucs isolation for full mixes; stem cache capped at 10 runs. `start_sec`/`end_sec` crop before Demucs/analysis (times relative to slice). `anchor="file_start"` (default, `t=0` of WAV) or `"first_downbeat"` (shifts beat 0 to first downbeat/beat, drops pre-origin hits); pattern stores `anchor`, `beatOriginSec`, `slice`, `sourceTimeSec`. |
| `push_drum_pattern_to_bitwig(pattern_id, slot, track_name?, pad_map?, quantize_ratio=1.0, step_beats=0.25, length_beats?, name?, overwrite=false, min_confidence=0.0)` | Maps classes to live kit pad names, emits `.bwmcp` notes, imports via `/v1/clip/import`. `quantize_ratio` 1 = hard grid, 0 = raw timing, in-between blends. Reports `patternBpm`, `projectBpm`, `tempoMismatch`, and `tempoWarning` when source BPM differs from live project tempo by >2 BPM. |
| `analyze_audio(wav_path, run_stems=false, transcribe_midi=true, precise_beats=false, start_sec?, end_sec?)` | Levels, band profile, harmonic/percussive texture, key, tempo, optional Demucs stems/energy shares, Basic Pitch transcription (`.mid` + events JSON), heuristic instrument hints, optional beat_this beats. Percussive audio suppresses key (`key: null`, `rawKey` retained); harmonic-only tempo estimates are marked `advisory`. `start_sec`/`end_sec` slice the file before all analysis including Demucs and transcription; response reports `slice` and `analyzedFile`. |
| `compare_tracks(ref_wav, target_wav)` | Tempo/key comparison, onset-envelope offset, per-band dB differences, masking hotspots. Includes `harmonicPercussive` per file, `tempo.refConfidence`/`targetConfidence`/`lowConfidence`, `projectBpm`, and key suppression for percussive sources. |
| `search_samples(wav_path?, file_ref?, start_sec?, end_sec?, scopes?, name_contains?, path_contains?, max_duration_sec=4.0, min_duration_sec=0.02, limit=10, min_score=0.0, rebuild=false, max_files?)` | Fingerprint-based similarity search over `installed` Bitwig factory samples, `assets`, `project`, `samples`, or `all`. Returns ranked matches with score + breakdown (mel spectral shape, MFCC timbre, envelope shape, duration, decay). Fingerprints cached on disk by path+mtime+size; cold library scan is available through `start_job` as `search_samples`. |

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
  `compare_tracks`, `search_samples`, `print_slot_to_arrangement`.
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
.venv/bin/python scripts/replay_fixtures.py --include-writes
```

The smoke test generates synthetic drum + comparison-target fixtures in `/tmp`, exercises all 27 synchronous tools
plus `start_job`/`get_job_status`, and requires slot 7 on the default drum track to be empty.
Set `SMOKE_ARRANGEMENT=1` to also run a print-to-Arrangement pass at beat 1000 and undo it.
