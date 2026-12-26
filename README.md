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
| `list_devices(track_name?, track_index?, include_parameters?)` | Canonical device list (first 8 devices on a track or the selected track). `include_parameters=true` reads only the active remote-control page (no `page_index` query) and may change selection/focus; select a page with `set_device_param(page_index=...)`, or probe pages safely with a nonmatching `param_name` (see below). |
| `set_device_param(value, ...)` | Canonical normalized device parameter set with optional `expected_current` guard; resolves track/device/param before writing and reports `verified`/`acknowledged`. `page_index` is applied before parameter lookup: a nonmatching `param_name` (e.g. `__page_probe__`) returns `param_not_found` without writing but selects the page — pair with `list_devices(include_parameters=true)` to discover pages. `param_name` matches exact case-insensitive then unique substring (`ambiguous_param` on ties). |
| `assign_drum_machine(track_name?, track_index?, position="end", device_index?, device_name?)` | Insert a Drum Machine device on an Instrument track via `InsertionPoint.insertBitwigDevice(UUID)`. `position` is `end`, `start`, `before`, `after`, or `replace`; before/after/replace require `device_index` or `device_name`. Returns tracked device info with verified index/name/preset. The inserted device starts from the `init` preset (no populated pads); duplicate a populated kit track with `duplicate_track` if you need playable pads immediately. |
| `inspect_drum_kit(track_name?, track_index?)` | Drum Machine device/preset, populated pads (`key == MIDI note`, name, mute, solo, volume, pan), remote-control page + parameters. |
| `load_sample_to_pad(sample_path, track_name?, track_index?, pad_key?, pad_name?, overwrite=false, expected_name?)` | Load an audio file onto a Drum Machine pad via `DrumPad.insertionPoint().insertFile()`. With no pad selector picks the first free key (prefers 36..127). On an empty pad creates the pad + Sampler and names the pad after the sample; on an occupied pad replaces the existing sampler sample only with `overwrite=true` (`409 pad_occupied` otherwise). Returns verified pad/sample names and per-pad device readback. |
| `set_drum_params(...)` | Pad `mute`/`solo`/`volume`/`pan`/`pad_label` (by `pad_key` or `pad_name`), `clear_pad_mutes`/`clear_pad_solos` (clear all pad mutes/solos), and/or remote control (`param_index`/`param_name`, `value` 0..1, optional `page_index`). |
| `read_drum_pattern(slot, ...)` | ASCII grid with kit pad names (`X` accent, `x` hit, `o` medium, `g` ghost, `.` rest) + clip metadata; optional raw notes. |
| `write_drum_pattern(slot, ...)` | Write `grid` (pad name -> step string) or `hits`. Step grid for exact steps; `.bwmcp` import automatically when `name`, `swing`, `humanize`, `timing_jitter_ms`, `velocity_jitter` set or `sync="import"`. `overwrite=false` default; snapshots first. |
| `read_clip_notes(slot, track_name?, track_index?, key_min?, key_max?, step_size=0.0625)` | Read every note across the full loop at fine resolution (up to 8192 steps). Returns `key`, `startBeats`, `durationBeats`, normalized `velocity` + `velocity127`, `chance`, `muted`, `channel`, plus clip metadata. When a matching canonical micro-timing sidecar exists (`source="canonical"`) exact timing is returned; otherwise a grid read is returned (`source="grid"`). |
| `adjust_drum_pattern(slot, track_name?, track_index?, timing_offset_ms=0, timing_offset_beats=0, quantize_grid_beats?, quantize_strength=1.0, swing=0, swing_grid_beats=0.25, humanize_ms=0, humanize_velocity=0, velocity_scale=1.0, velocity_offset=0, velocity_gamma=1.0, duration_scale=1.0, duration_beats?, duration_offset_beats=0, per_pad?, length_beats?, seed?, dry_run=false, verify=true, max_report=20)` | Pattern-wide and per-pad transform of timing/velocity/duration. Per-pad overrides accept a pad key or kit pad name (e.g. `{"acoustic-snare": {"timing_offset_ms": 6, "quantize_grid_beats": 0}}`). Order per note: quantize → timing offset → swing → humanize → velocity → duration. `dry_run=true` returns the plan; writes via `.bwmcp` import (micro-timing preserved, snapshot saved, Bitwig Undo applies) and reads the clip back to verify. |
| `edit_clip_notes(slot, track_name?, track_index?, edits?, add_notes?, delete_notes?, name?, length_beats?, dry_run=false, verify=true, max_report=20)` | Fine-grained note edits. Match by `key` or `pad_name` + `startBeats` within `toleranceBeats`, then `set` (startBeats/velocity/durationBeats/key/chance/muted) or delete; also add notes. Supports `{"match": {...}, "set": {...}}` or flat `newStartBeats`/`newVelocity`/`newDurationBeats`/`newKey`. `.bwmcp` rewrite with snapshot and readback verification. |
| `list_native_devices(query?, limit=500)` | List installed Bitwig native devices with insertion UUIDs parsed from `~/.BitwigStudio/index/*-bitwig-devices.index` (works for E-Kick, Polymer, Poly Grid, Sampler, etc.). |
| `insert_pad_device(device, track_name?, track_index?, pad_key?, pad_name?, clear_pad=false, expected_name?)` | Insert a native Bitwig device by name/UUID onto a Drum Machine pad via `DrumPad.insertionPoint().insertBitwigDevice(UUID)`. With no pad selector picks the first free pad key. Bitwig's pad insertion point replaces the pad's current device; `clear_pad=true` deletes existing pad devices first. Returns before/after pad devices and verified readback. |
| `delete_pad_device(track_name?, track_index?, pad_key?, pad_name?, device_index=0)` | Delete a device from a Drum Machine pad's device chain with verified before/after readback. |
| `inspect_pad_params(track_name?, track_index?, pad_key?, pad_name?, page_index?, device_index=0)` | List a pad's devices and the selected device's remote-control pages/parameters. Works for the pad Sampler (Overview: Filter Freq/Reso, Vel Sens, Gain, Pan, Output; Perform: Pitch/Start Pos/Loop; Amp EG: Attack/Decay/Sustain/Release/Hold; Vibrato) and native instruments such as E-Kick (`Kick`: Osc Decay, Tuning, Tone, Amount, Decay, Shape, Vel Sens, Output) or Polymer. Reads all pages by default and restores the original page. |
| `set_pad_param(value, track_name?, track_index?, pad_key?, pad_name?, device_index=0, page_index?, param_index?, param_name?, expected_current?)` | Set a pad Sampler remote-control parameter normalized 0..1, with optional page selection and `expected_current` guard; returns before/after, displayed value and verified readback. |
| `clip_properties(slot, track_name?, track_index?, loop_enabled?, loop_start_beats?, loop_length_beats?, play_start_beats?, play_stop_beats?, name?, shuffle?, accent?)` | Read (no update fields) or update a Launcher clip's loop bounds, name, `shuffle` (bool) and `accent` (0..1), with verified readback and warnings. |
| `import_clip(slot, path, ...)` | Import `.bwmcp`/`.mid`/`.wav` via the bridge (undoable in Bitwig). `overwrite=false` default; snapshot when replacing. |
| `delete_clip(slot, ...)` | Delete a slot clip (snapshot first for Drum Machine tracks). |
| `transport(action, tempo?, beats?, enabled?, track_name?, track_index?, slot?)` | `play`, `continue`, `stop`, `togglePlay`, `undo`, `redo`, `setTempo` (20..999), `setPosition` (`beats`), `arrangerRecord` (`enabled`), `returnToArrangement` (optional track; global when omitted), `launchClip` (track + `slot`). Returns action extras + transport state (`positionBeats`, `arrangerRecordEnabled`). |
| `print_slot_to_arrangement(slot, track_name?, track_index?, start_beats=0, end_beats?, timeout_sec?, poll_interval_sec=0.1, stop_margin_beats=0.03, stop_lead_sec=0.2, stop_other_launcher_tracks=false, mode="auto", replace_overlapping=false, name?)` | Print a launcher clip onto its track's Arrangement. `mode="auto"` (default) tries **offline notes-clip print** first and falls back to realtime only for audio clips or unavailable 5.2 reflection; `mode="offline"` requires a Bitwig notes clip and writes directly through the SHA-gated document API with no transport playback and one Bitwig Undo transaction. Offline print repeats notes across `start_beats..end_beats`, supports `replace_overlapping=true` to clear overlapping Arrangement clips, and returns `mode:"offline"`, `source`, `range`, `output`, `overlaps`, `replacedOverlapping`, `undo`, `verified`, and `warnings`. `mode="realtime"` preserves the original Arranger Record pass: preflight refuses other record-armed tracks (`other_tracks_armed`) and other playing/queued Launcher clips (`other_launcher_playing`, or stop them with `stop_other_launcher_tracks=true`); sequence stop → setPosition → arrangerRecord(true) → launchClip → play only if needed → tightly poll playhead to the stop target → stop → arrangerRecord(false) → returnToArrangement(track); cleanup always runs. Effective stop margin is `max(stop_margin_beats, stop_lead_sec * tempo / 60)`. Realtime returns `mode:"realtime"`, `stopTargetBeats`, `stopEffectiveMarginBeats`, `preflight`, actions, `timedOut`, `lastPositionBeats`, `cleanupErrors`, final transport. Usable via `start_job` for long prints. To copy from a hidden group child's Arrangement clip, omit `slot` and pass `source_group_child_name` or `source_group_child_index` plus `end_beats` (`mode="auto"`/`"offline"` only, optional `source_clip_index=0`); the bridge reads the group child clip and writes it to the resolved visible track. |
| `restore_snapshot(snapshot_id)` | Imported clips are re-imported from `sourceFile`; grid clips are re-written note-for-note at 1/64-beat resolution. Both paths then restore stored Launcher container fields (`name`, `loopStart`, `loopLength`, `playStart`, `playStop`, `loopEnabled`) via `POST /v1/clip/properties`. |
| `list_snapshots(track_name?, slot?, limit?)` | List snapshots newest-first. |

## Specification conformance (`bitwig-mcp-core/v0`)

`capabilities` advertises profile `bitwig-drum-mcp-profile/v0`, the **full eight** `bitwig-mcp-core/v0` capabilities (`health`, `session`, `transport`, `tracks`, `scenes`, `clip-slots`, `clip-notes`, `devices`), and the DSP/async/audio-warp/verification extensions. Canonical structured tools: `server_status`, `list_tracks`, `list_scenes`, `launch_clip`, `launch_scene`, `read_clip`, `write_clip`, `list_devices`, `set_device_param`.

**Bridge 1.2.0 core endpoints:**

- `POST /v1/scene` launches scenes by index or name; empty scenes are valid and may start transport. Bounded to the 16-scene bank (`scene.exists()` is checked).
- `GET /v1/devices` and `POST /v1/device/param` provide generic device listing and normalized remote-control parameter writes. Bounded to the first 8 devices and 64-track bank; `include_parameters=true` and `set_device_param` may change selected track/device/page focus. Only the active remote-control page is listed; `pageIndex` is accepted by `POST /v1/device/param` and is applied before parameter lookup, so a deliberately nonmatching `paramName` selects the page without writing (`404 param_not_found`) and lets you read it via `GET /v1/devices?includeParameters=true`; out-of-range pages return `404 page_not_found`. `expectedCurrent` guard tolerance is `1e-4`; readback verification tolerance is `1e-3`. The 5.2 reflection voicing/modulation tools (`get_device_voicing`, `set_device_voicing`, `inspect_device_modulation`, `assign_device_modulation`) live in `bitwig-core-mcp`; modulation `amount` is raw target units, upserts existing mappings, and `0` zeroes a mapping.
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
| `extract_drum_pattern(wav_path, is_full_mix=false, target_bpm?, sensitivity=0.5, include_hits=false, anchor="file_start", start_sec?, end_sec?, ghost_conf_max=0.70, ghost_vel_max=0.40)` | Multi-band spectral-flux onsets (low 30–130 Hz / mid / high) + rule-based classification into `kick`, `snare`, `hh_closed`, `hh_open`, `tom`, `cymbal`, `perc`. BPM is fitted from the beat sequence (half-beat insertions/skips handled) instead of a frame-quantized median gap. `kick`/`snare` co-onsets (±20 ms) are arbitrated against absolute 30–100 Hz sub energy relative to the clip's solo-kick p75; snares require 150–300 Hz body, and high-band snare candidates with `confidence < ghost_conf_max` and `velocity < ghost_vel_max` are dropped as hat bleed (`coOnsetKicksDropped`/`ghostSnaresDropped` reported). Optional Demucs isolation for full mixes; stem cache capped at 10 runs. `start_sec`/`end_sec` crop before Demucs/analysis (times relative to slice). `anchor="file_start"` (default, `t=0` of WAV) or `"first_downbeat"` (shifts beat 0 to the downbeat nearest the first strong hit, dropping pre-origin hits; avoids a quiet/bleed lead-in downbeat); pattern stores `anchor`, `beatOriginSec`, `slice`, `sourceTimeSec`. Onset acceptance uses the local spectral-flux peak ahead of librosa's onset frame (not just the rising-edge frame), and airy high-frequency hits with high centroid/ZCR are kept as hats rather than misclassified as snares from low-mid bleed. Long files normalise flux against a 2 s running maximum (with a 20% global floor) so quiet ghost hits/rolls are not hidden by loud sections; event timing uses the spectral-flux onset frame while features are measured at the refined transient peak. |
| `push_drum_pattern_to_bitwig(pattern_id, slot, track_name?, pad_map?, quantize_ratio=1.0, step_beats=0.25, length_beats?, name?, overwrite=false, min_confidence=0.0, time_offset_sec=0.0)` | Maps classes to live kit pad names, emits `.bwmcp` notes, imports via `/v1/clip/import`. `quantize_ratio` 1 = hard grid, 0 = raw timing, in-between blends. `time_offset_sec` shifts every note (use `-pre_roll` when pad samples were sliced with pre-roll so audio stays aligned). When `pad_map` includes `snare_ghost`, high-band snare hits are mapped to that pad separately from mid-band main snares. Reports `patternBpm`, `projectBpm`, `tempoMismatch`, and `tempoWarning` when source BPM differs from live project tempo by >2 BPM. |
| `analyze_audio(wav_path, run_stems=false, transcribe_midi=true, precise_beats=false, start_sec?, end_sec?)` | Levels, band profile, harmonic/percussive texture, key, tempo, optional Demucs stems/energy shares, Basic Pitch transcription (`.mid` + events JSON), heuristic instrument hints, optional beat_this beats. Percussive audio suppresses key (`key: null`, `rawKey` retained); harmonic-only tempo estimates are marked `advisory`. `start_sec`/`end_sec` slice the file before all analysis including Demucs and transcription; response reports `slice` and `analyzedFile`. |
| `compare_tracks(ref_wav, target_wav)` | Tempo/key comparison, onset-envelope offset, per-band dB differences, masking hotspots. Includes `harmonicPercussive` per file, `tempo.refConfidence`/`targetConfidence`/`lowConfidence`, `projectBpm`, and key suppression for percussive sources. |
| `match_audio(ref_wav, target_wav, ref_file_ref?, target_file_ref?, onset_tolerance_ms=50, max_lag_ms=1000, max_report_onsets=30)` | Aligned exact-match scorer for source-vs-generated matching loops. Aligns target to ref by sub-frame onset-envelope cross-correlation, then reports absolute level delta (RMS/peak), 6-band deltas, log-mel spectral distance (relative and level-matched), RMS-envelope correlation, onset precision/recall/F1 with missed/extra onset times, harmonic/percussive fractions, and a scalar `loss` (lower is better) with component breakdown. |
| `search_samples(wav_path?, file_ref?, start_sec?, end_sec?, scopes?, name_contains?, path_contains?, max_duration_sec=4.0, min_duration_sec=0.02, limit=10, min_score=0.0, rebuild=false, max_files?)` | Fingerprint-based similarity search over `installed` Bitwig factory samples, `assets`, `project`, `samples`, or `all`. Returns ranked matches with score + breakdown (mel spectral shape, MFCC timbre, envelope shape, duration, decay). Fingerprints cached on disk by path+mtime+size; cold library scan is available through `start_job` as `search_samples`. |
| `analyze_beat_wave(wav_path?, file_ref?, image_path?, start_sec?, duration_sec?, onset_sec?, bin_ms=10, max_bins=200, max_file_sec=2.0, ms_per_px?, bpm?, grid_beats=0.0625, dark_threshold=120)` | Universal drum-sound analyzer for any one-shot (audio or Bitwig-style waveform screenshot). Reports onset, peak position, duration, -20 dB decay, crest, 10 ms amplitude envelope bins, band energy, click metric, stereo attack/tail stats, pitch trajectory via Hilbert instantaneous frequency (`f(t)=f_end+df*exp(-t/tau)`, R², sweep flag) and a synthesis recipe (`pitch_sweep_sine` or `sample_profile`). |
| `synthesize_beat_wave(recipe?, f_start_hz?, f_end_hz?, pitch_tau_ms?, pitch_points?, duration_sec?, envelope_points?, envelope_bins?, envelope_bin_ms?, click_amp?, click_hp_hz?, click_lp_hz?, click_tau_ms?, click_start_ms?, seed=11, rms50?, peak_max=0.85, fade_out_ms?, edge_fade_ms=4.0, output_path?, name?, load_to_pad=false, track_name?, track_index?, pad_key?, pad_name?, overwrite_pad=false)` | Synthesize a pitch-swept drum waveform with every parameter exposed (exponential sweep or arbitrary `pitch_points`, envelope bins or points, click burst, duration, rms/peak normalization, edge fades), write a 48 kHz PCM_24 WAV into the project samples dir, re-analyze it, and optionally load it onto a Drum Machine pad with retry until verified. |

### Micro-timing and pattern edits

Notes written via `.bwmcp` can sit off the 1/64-beat grid. Because Bitwig's step-grid read only exposes grid cells, `read_clip_notes` stores exact written notes in `drum-mcp/state/patterns/<track>-<slot>.json` together with a fingerprint of the live clip's grid read. When the fingerprint matches, exact timing is returned and used by `adjust_drum_pattern` / `edit_clip_notes`; if you edit the clip in Bitwig and the fingerprint no longer matches, the tool falls back to the grid read and includes a warning. Snapshots also store exact notes (`notesExact`) and restore them by `.bwmcp` import, so micro-timed patterns survive rollback.

### Launcher vs Arrangement

The bridge only reads/writes Clip Launcher slots (it cannot read/write the Arrangement). Two workflows are now
supported:

- **Hybrid audition:** `transport(action="setPosition", beats=...)` + `transport(action="launchClip", track_name=..., slot=...)`
  (launching from stopped starts playback itself) — Bitwig's per-track launcher override locks the beat against
  Arrangement WAV/vocal tracks. Release with `transport(action="returnToArrangement", track_name=...)`.
- **Print to Arrangement:** `print_slot_to_arrangement(...)` now prefers an **offline notes-clip write**
  (`mode="auto"`/`"offline"`): the bridge copies/repeats the Launcher clip's notes into an Arrangement `wH2`
  clip through Bitwig 5.2's SHA-gated document API, with no transport playback or Arranger Record and a single
  Undo step. It was verified on a scratch 4-beat/4-note clip printed to 8 beats (8 notes, `verified=true`); one
  Undo removed the clip, and `replaceOverlapping=true` replaced an existing scratch clip in one Undo step that
  restored the original clip. Audio clips or unavailable reflection fall back to the original real-time Arranger
  Record path (`mode="realtime"`), which was verified at beat 1000 (80 BPM, 4 beats) in ~3 s.

`afterTrackInsertionPoint().insertFile()` (dropping `.bwmcp` directly onto the Arrangement) and `createArrangerCursorClip`
remain untested/unexposed.

### Async jobs

Cold Demucs separation of 30 s audio took 28.73 s on CPU;
a cold `extract_drum_pattern(is_full_mix=true)` is ~40 s end-to-end. Use:

- `start_job(operation, parameters)` → returns `{jobId, status: "pending", ...}` immediately.
  Whitelisted operations: `extract_drum_pattern`, `push_drum_pattern_to_bitwig`, `analyze_audio`,
  `compare_tracks`, `match_audio`, `search_samples`, `print_slot_to_arrangement`.
- `get_job_status(job_id, wait_seconds=0)` → poll; optional blocking wait up to 60 s. Completed jobs
  include `result` (same payload as the synchronous tool); failures include `error`.

Synchronous tools remain available for quick calls (<~5 s). Jobs are in-memory (last 20) and daemon
threads; results/artifacts are still cached on disk.

### Match loop script

`scripts/match_loop.py` runs the render → `match_audio` → parameter-sweep loop against a reference
slice. It renders the Arrangement range with `bitwig-core-mcp`'s `render_audio_to_wav`, scores each
candidate with `match_audio`, and performs one coordinate pass over the supplied
`--param NAME=v1,v2,...` list. By default it **restores every touched device parameter** when done;
pass `--apply-best` to leave the best values applied. Example:

```sh
cd drum-mcp
.venv/bin/python scripts/match_loop.py \
  --ref "/home/john/Downloads/2 Drums.mp3" \
  --ref-start-sec 16.875 --ref-end-sec 23.5417 \
  --track-index 0 --start-beats 20.25 --end-beats 28.25 \
  --latency-comp-ms 139 \
  --param "LoPass=0.8,0.9,1.0" --param "Reverb=0.0,0.1,0.2"
```

Each render is realtime (capture takes the range duration + pre-roll/tail), so keep the sweep short
(2–4 bars) and note that `match_audio` aligns capture-latency jitter before scoring.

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

The smoke test generates synthetic drum + comparison-target fixtures in `/tmp`, exercises all 28 synchronous tools
plus `start_job`/`get_job_status`, and requires slot 7 on the default drum track to be empty.
Set `SMOKE_ARRANGEMENT=1` to also run a print-to-Arrangement pass at beat 1000 and undo it.
