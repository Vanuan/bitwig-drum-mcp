"""Stdio smoke test for the drum-mcp Python MCP server.

Generates synthetic /tmp WAVs (drum groove + a guide vocal take used as a comparison
target), then exercises both the Bitwig bridge tools and the DSP tools over MCP stdio.

Bitwig tests use slot 7 on the default drum track and clean up after themselves.
They expect slot 7 to be empty at the start; the read_clip test self-seeds and
cleans up its own scratch notes clip (default slot 3). Set SMOKE_BITWIG=1 to also
exercise push_drum_pattern_to_bitwig (writes and deletes slot 7).
"""

import asyncio
import atexit
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
TRACK = os.environ.get("TRACK_NAME", "Acoustic Drums Kit 3 Clean")
TRACK_INDEX = int(os.environ.get("TRACK_INDEX", "0"))
SLOT = int(os.environ.get("SLOT", "7"))
EXISTING_SLOT = int(os.environ.get("EXISTING_SLOT", "3"))
SMOKE_BASE = Path.home() / ".cache" / "drumsmcp" / "smoke"
SMOKE_BASE.mkdir(parents=True, exist_ok=True)
RUN_DIR = Path(tempfile.mkdtemp(prefix="drum-mcp-smoke-", dir=str(SMOKE_BASE)))
WORK_ROOT = RUN_DIR / "work"
WORK_ROOT.mkdir(parents=True, exist_ok=True)
atexit.register(shutil.rmtree, str(RUN_DIR), ignore_errors=True)


def make_fixtures(base: Path = RUN_DIR):
    import numpy as np
    import soundfile as sf
    from scipy.signal import butter, sosfilt

    sr = 44100
    bpm = 120.0
    beat = 60.0 / bpm
    y = np.zeros(int(sr * (4 * beat + 0.5)), dtype=np.float32)
    rng = np.random.default_rng(7)

    def add(sig, t):
        i = int(t * sr)
        n = min(len(sig), len(y) - i)
        y[i : i + n] += sig[:n]

    def kick():
        n = int(0.2 * sr)
        t = np.arange(n) / sr
        f = np.linspace(120, 48, n)
        ph = 2 * np.pi * np.cumsum(f) / sr
        return (np.sin(ph) * np.exp(-t / 0.045)).astype(np.float32)

    def snare():
        n = int(0.18 * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n).astype(np.float32)
        sos = butter(2, [800 / (sr / 2), 6000 / (sr / 2)], btype="band", output="sos")
        b = sosfilt(sos, noise)
        return ((0.7 * b + 0.5 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t / 0.055)).astype(np.float32)

    def hat(open_=False):
        n = int((0.28 if open_ else 0.06) * sr)
        t = np.arange(n) / sr
        noise = rng.standard_normal(n).astype(np.float32)
        sos = butter(4, 6000 / (sr / 2), btype="high", output="sos")
        b = sosfilt(sos, noise)
        return (b * np.exp(-t / (0.10 if open_ else 0.018))).astype(np.float32)

    for b in range(4):
        add(kick(), b * beat)
        if b in (1, 3):
            add(snare(), b * beat)
        for half in range(2):
            add(hat(open_=(b == 3 and half == 1)), b * beat + half * beat / 2)
    drums = str(base / "drumsmcp-smoke-drums.wav")
    sf.write(drums, y, sr)
    drums_lead = str(base / "drumsmcp-smoke-drums-lead.wav")
    sf.write(drums_lead, np.concatenate([np.zeros(int(0.5 * sr), dtype=np.float32), y]), sr)

    vsr = 22050
    dur = 10.0

    def make_vocal(delays):
        out = np.zeros(int(vsr * dur), dtype=np.float32)
        vrng = np.random.default_rng(3)
        for i, (t0, delay) in enumerate(zip([1.0, 2.8, 4.6, 6.4, 8.2], delays)):
            t2 = t0 + delay
            n = int(0.55 * vsr)
            tt = np.arange(n) / vsr
            f0 = 160 + 20 * i
            tone = (
                np.sin(2 * np.pi * f0 * tt)
                + 0.5 * np.sin(2 * np.pi * 2 * f0 * tt)
                + 0.3 * np.sin(2 * np.pi * 3 * f0 * tt)
            ).astype(np.float32)
            env = np.sin(np.pi * np.clip(tt / 0.55, 0, 1)) ** 2
            sig = tone * env.astype(np.float32)
            noise = (vrng.standard_normal(int(0.04 * vsr)) * 0.5).astype(np.float32)
            sig[: min(len(noise), len(sig))] += noise[: min(len(noise), len(sig))]
            st = int(t2 * vsr)
            if st + len(sig) < len(out):
                out[st : st + len(sig)] += 0.35 * sig
        return out

    guide = str(base / "drumsmcp-smoke-guide.wav")
    sf.write(guide, make_vocal([0, 0, 0, 0, 0]), vsr)
    return drums, drums_lead, guide


async def run():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    drums, drums_lead, guide = make_fixtures()
    env = {**os.environ}
    for key in ("DRUMSMCP_AUDIO_ROOT", "VOICE_MCP_AUDIO_ROOT", "BITWIG_MCP_AUDIO_ROOT"):
        env.pop(key, None)
    env["DRUMSMCP_WORK_DIR"] = str(WORK_ROOT)
    env["DRUMSMCP_DSP_WORK_DIR"] = str(WORK_ROOT)
    from bitwig_core_mcp.paths import installed_package_roots

    env["BITWIG_ASSET_ROOTS"] = os.pathsep.join(
        [str(RUN_DIR)] + [str(p) for p in installed_package_roots()]
    )
    params = StdioServerParameters(
        command=str(SERVER_DIR / "run.sh"),
        args=[],
        env=env,
    )
    failures = []

    def check(label, cond, detail=""):
        if cond:
            print(f"PASS {label}" + (f" :: {str(detail)[:200]}" if detail else ""))
        else:
            failures.append(label)
            print(f"FAIL {label} :: {str(detail)[:500]}")

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            from bitwig_core_mcp import core as core_client
            from bitwig_core_mcp.bridge import bridge_request

            sess0 = bridge_request("GET", "/v1/session", timeout=15)
            initial_flags = {
                t.get("index"): {
                    "name": t.get("name"),
                    "mute": bool(t.get("mute")),
                    "solo": bool(t.get("solo")),
                    "armed": bool(t.get("armed")),
                }
                for t in sess0.get("tracks", [])
            }
            tools = await session.list_tools()
            names = sorted(t.name for t in tools.tools)
            expected = sorted(
                [
                    "capabilities",
                    "bridge_health",
                    "server_status",
                    "get_session",
                    "get_project",
                    "list_audio_files",
                    "list_tracks",
                    "list_scenes",
                    "launch_clip",
                    "launch_scene",
                    "read_clip",
                    "write_clip",
                    "list_devices",
                    "set_device_param",
                    "assign_drum_machine",
                    "inspect_drum_kit",
                    "set_drum_params",
                    "load_sample_to_pad",
                    "read_clip_notes",
                    "adjust_drum_pattern",
                    "edit_clip_notes",
                    "inspect_pad_params",
                    "set_pad_param",
                    "list_native_devices",
                    "insert_pad_device",
                    "delete_pad_device",
                    "clip_properties",
                    "analyze_beat_wave",
                    "synthesize_beat_wave",
                    "search_samples",
                    "read_drum_pattern",
                    "write_drum_pattern",
                    "import_clip",
                    "delete_clip",
                    "transport",
                    "print_slot_to_arrangement",
                    "restore_snapshot",
                    "list_snapshots",
                    "dsp_status",
                    "extract_drum_pattern",
                    "push_drum_pattern_to_bitwig",
                    "analyze_audio",
                    "compare_tracks",
                    "match_audio",
                    "start_job",
                    "get_job_status",
                ]
            )
            check("tools/list", names == expected, names)

            async def call(name, args):
                res = await session.call_tool(name, args)
                txt = res.content[0].text if res.content else ""
                return res, txt

            async def call_until(name, args, predicate, timeout=0.5, interval=0.05):
                deadline = time.monotonic() + timeout
                res, txt = await call(name, args)
                while not ((not res.isError) and predicate(txt)) and time.monotonic() < deadline:
                    await asyncio.sleep(interval)
                    res, txt = await call(name, args)
                return res, txt

            # ---------------- DSP tools ----------------
            res, txt = await call("capabilities", {})
            data = json.loads(txt) if txt.startswith("{") else {}
            cap = data.get("data", {})
            check(
                "capabilities",
                (not res.isError)
                and cap.get("spec") == "bitwig-mcp-core/v0"
                and cap.get("profiles") == ["bitwig-drum-mcp-profile/v0"]
                and "health" in cap.get("capabilities", [])
                and "transport" in cap.get("capabilities", [])
                and "scenes" in cap.get("capabilities", [])
                and "clip-notes" in cap.get("capabilities", [])
                and "devices" in cap.get("capabilities", [])
                and "media" in cap.get("capabilities", []),
                txt[:400],
            )

            # ---------------- DSP tools ----------------
            res, txt = await call("dsp_status", {})
            data = json.loads(txt) if txt.startswith("{") else {}
            dsp_ok = (
                (not res.isError)
                and bool(data.get("ok"))
                and data.get("versions", {}).get("torchCuda") is False
                and data.get("audioRootSource") in ("project", "env", "unresolved")
            )
            if data.get("audioRootSource") == "project":
                proj = data.get("project") or {}
                dsp_ok = (
                    dsp_ok
                    and data.get("audioRoot") == proj.get("recordingsDir")
                    and bool(data.get("audioRootExists"))
                    and bool(data.get("managedSamplesDir"))
                )
            check("dsp_status", dsp_ok, txt[:500])

            res, txt = await call(
                "list_audio_files",
                {
                    "scope": "assets",
                    "pattern": "*drumsmcp-smoke*",
                    "sort": "name",
                    "include_metadata": True,
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            files = data.get("files") or []
            check(
                "list_audio_files assets",
                (not res.isError)
                and data.get("ok") is True
                and data.get("count") == 3
                and all(
                    (f.get("metadata") or {}).get("durationSec", 0) > 0
                    and f.get("path", "").startswith(str(RUN_DIR))
                    and f.get("fileId", "").startswith("asset:")
                    for f in files
                ),
                txt[:500],
            )
            smoke_drums = next(
                (f for f in files if f.get("name") == "drumsmcp-smoke-drums.wav"),
                None,
            )
            res, txt = await call(
                "analyze_audio",
                {
                    "file_ref": smoke_drums.get("fileId") if smoke_drums else None,
                    "run_stems": False,
                    "transcribe_midi": False,
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "file_ref handle resolves",
                (not res.isError)
                and isinstance(data.get("file"), str)
                and data.get("file", "").startswith(str(RUN_DIR)),
                txt[:400],
            )

            res, txt = await call(
                "extract_drum_pattern", {"wav_path": drums, "target_bpm": 120, "sensitivity": 0.6}
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            counts = data.get("classCounts", {})
            check(
                "extract_drum_pattern",
                (not res.isError)
                and counts.get("kick") == 4
                and counts.get("snare") == 2
                and counts.get("hh_closed", 0) >= 1
                and counts.get("hh_open") == 1,
                txt,
            )

            res, txt = await call("compare_tracks", {"ref_wav": drums, "target_wav": guide})
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "compare_tracks",
                (not res.isError)
                and "tempo" in data
                and "spectral" in data
                and "refConfidence" in data.get("tempo", {})
                and "harmonicPercussive" in data.get("ref", {}),
                txt[:400],
            )

            res, txt = await call("match_audio", {"ref_wav": drums, "target_wav": guide})
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "match_audio",
                (not res.isError)
                and isinstance(data.get("loss"), (int, float))
                and isinstance(data.get("alignment"), dict)
                and isinstance(data.get("onsets"), dict)
                and "f1" in data.get("onsets", {})
                and isinstance(data.get("lossComponents"), dict),
                txt[:400],
            )

            # Anchor + section-cropping audits on a take with 0.5 s leading silence.
            res, txt = await call(
                "extract_drum_pattern",
                {
                    "wav_path": drums_lead,
                    "target_bpm": 120,
                    "sensitivity": 0.6,
                    "anchor": "file_start",
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            fh = data.get("firstHits") or []
            check(
                "extract anchor=file_start",
                (not res.isError)
                and data.get("anchor") == "file_start"
                and abs(float(data.get("beatOriginSec", -1))) < 1e-6
                and bool(fh)
                and 0.8 <= float(fh[0].get("beats", -1)) <= 1.2,
                txt[:350],
            )
            res, txt = await call(
                "extract_drum_pattern",
                {
                    "wav_path": drums_lead,
                    "target_bpm": 120,
                    "sensitivity": 0.6,
                    "anchor": "first_downbeat",
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            fh = data.get("firstHits") or []
            check(
                "extract anchor=first_downbeat",
                (not res.isError)
                and data.get("anchor") == "first_downbeat"
                and 0.4 <= float(data.get("beatOriginSec", -1)) <= 0.65
                and bool(fh)
                and float(fh[0].get("beats", 9)) <= 0.15,
                txt[:350],
            )
            res, txt = await call(
                "extract_drum_pattern",
                {
                    "wav_path": drums_lead,
                    "target_bpm": 120,
                    "sensitivity": 0.6,
                    "start_sec": 0.5,
                    "end_sec": 2.0,
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            sl = data.get("slice") or {}
            check(
                "extract section crop",
                (not res.isError)
                and sl.get("cropped") is True
                and abs(float(sl.get("durationSec", 0)) - 1.5) < 0.05
                and int(data.get("hitCount", 0)) > 0,
                txt[:350],
            )
            res, txt = await call(
                "analyze_audio",
                {
                    "wav_path": drums_lead,
                    "run_stems": False,
                    "transcribe_midi": False,
                    "start_sec": 0.5,
                    "end_sec": 2.0,
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            sl = data.get("slice") or {}
            check(
                "analyze_audio section crop",
                (not res.isError)
                and sl.get("cropped") is True
                and abs(float(sl.get("durationSec", 0)) - 1.5) < 0.05
                and abs(float(data.get("basic", {}).get("durationSec", 0)) - 1.5) < 0.1,
                txt[:350],
            )

            res, txt = await call(
                "start_job",
                {
                    "operation": "compare_tracks",
                    "parameters": {"ref_wav": drums, "target_wav": guide},
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            jid = data.get("jobId")
            job_data = {}
            for _ in range(20):
                res2, txt2 = await call(
                    "get_job_status", {"job_id": jid, "wait_seconds": 2}
                )
                job_data = json.loads(txt2) if txt2.startswith("{") else {}
                if job_data.get("status") in ("completed", "error"):
                    break
            check(
                "async job start_job/get_job_status",
                bool(jid)
                and job_data.get("status") == "completed"
                and "tempo" in (job_data.get("result") or {}),
                txt2[:400],
            )

            # ---------------- Bitwig bridge tools ----------------
            res, txt = await call("bridge_health", {})
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "bridge_health",
                (not res.isError)
                and data.get("ok") is True
                and data.get("apiVersion") == 19
                and "positionBeats" in data.get("transport", {})
                and "arrangerRecordEnabled" in data.get("transport", {}),
                txt[:300],
            )
            orig_position = data.get("transport", {}).get("positionBeats", 0.0)

            res, txt = await call("server_status", {})
            data = json.loads(txt) if txt.startswith("{") else {}
            status_data = data.get("data", {})
            check(
                "server_status",
                (not res.isError)
                and data.get("ok") is True
                and status_data.get("connected") is True
                and status_data.get("apiVersion") == 19
                and "transport" in status_data,
                txt[:400],
            )

            res, txt = await call("get_session", {})
            check("get_session", (not res.isError) and TRACK in txt, txt[:300])

            res, txt = await call("get_project", {})
            data = json.loads(txt) if txt.startswith("{") else {}
            gp = data.get("data", {}) if isinstance(data, dict) else {}
            check(
                "get_project",
                (not res.isError)
                and data.get("ok") is True
                and bool(gp.get("name"))
                and gp.get("pathResolved") is True
                and isinstance(gp.get("path"), str)
                and os.path.isfile(gp.get("path", ""))
                and isinstance(gp.get("recordingsDir"), str),
                txt[:500],
            )

            res, txt = await call("list_tracks", {})
            data = json.loads(txt) if txt.startswith("{") else {}
            tracks = data.get("data", {}).get("tracks", [])
            check(
                "list_tracks",
                (not res.isError)
                and data.get("ok") is True
                and any(t.get("name") == TRACK for t in tracks),
                txt[:400],
            )

            res, txt = await call("list_scenes", {})
            data = json.loads(txt) if txt.startswith("{") else {}
            scenes = data.get("data", {}).get("scenes", [])
            check(
                "list_scenes",
                (not res.isError)
                and data.get("ok") is True
                and len(scenes) > 0
                and any(s.get("index") == 0 for s in scenes),
                txt[:400],
            )

            res, txt = await call("launch_clip", {"track_index": TRACK_INDEX, "slot": -1})
            check(
                "launch_clip rejects invalid slot",
                res.isError is True and "bad_request" in txt,
                txt,
            )

            res, txt = await call("launch_scene", {})
            check(
                "launch_scene requires selector",
                res.isError is True and "bad_request" in txt,
                txt[:300],
            )
            res, txt = await call("launch_scene", {"scene_index": 0, "scene_name": "Scene 2"})
            check(
                "launch_scene rejects mismatched selectors",
                res.isError is True and "bad_request" in txt,
                txt[:300],
            )
            res, txt = await call("launch_scene", {"scene_index": 7})
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "launch_scene",
                (not res.isError)
                and data.get("data", {}).get("scene", {}).get("index") == 7
                and data.get("data", {}).get("launched") is True,
                txt[:400],
            )
            await call("transport", {"action": "stop"})
            await call("transport", {"action": "setPosition", "beats": orig_position})

            res, txt = await call("read_clip", {"track_index": TRACK_INDEX, "slot": EXISTING_SLOT})
            data = json.loads(txt) if txt.startswith("{") else {}
            rd = data.get("data", {}) if isinstance(data, dict) else {}
            seed_created = False
            if not rd.get("occupied"):
                seed_res, seed_txt = await call(
                    "write_clip",
                    {
                        "track_index": TRACK_INDEX,
                        "slot": EXISTING_SLOT,
                        "notes": [
                            {"pitch": 36, "startBeats": 0.0, "durationBeats": 0.25, "velocity": 100},
                            {"pitch": 38, "startBeats": 1.0, "durationBeats": 0.25, "velocity": 90},
                        ],
                    },
                )
                seed_created = not seed_res.isError
                if not seed_created:
                    check("seed scratch notes clip", False, seed_txt[:300])
            try:
                res, txt = await call("read_clip", {"track_index": TRACK_INDEX, "slot": EXISTING_SLOT})
                data = json.loads(txt) if txt.startswith("{") else {}
                rd = data.get("data", {}) if isinstance(data, dict) else {}
                check(
                    "read_clip",
                    (not res.isError)
                    and rd.get("occupied") is True
                    and rd.get("contentType") == "notes"
                    and len(rd.get("notes") or []) > 0,
                    txt[:400],
                )
            finally:
                if seed_created:
                    await call("delete_clip", {"track_index": TRACK_INDEX, "slot": EXISTING_SLOT})
            res, txt = await call("write_clip", {"track_index": TRACK_INDEX, "slot": 7, "notes": []})
            check(
                "write_clip validates empty notes",
                res.isError is True and "bad_request" in txt,
                txt[:300],
            )
            res, txt = await call("list_devices", {"track_index": 0})
            data = json.loads(txt) if txt.startswith("{") else {}
            ld = data.get("data", {}) if isinstance(data, dict) else {}
            check(
                "list_devices",
                (not res.isError)
                and ld.get("count", 0) >= 1
                and ld.get("devices", [{}])[0].get("name") == "Drum Machine",
                txt[:400],
            )
            res, txt = await call(
                "set_device_param",
                {"track_index": 0, "device_index": 0, "param_index": 0, "value": 2.0},
            )
            check(
                "set_device_param validates value",
                res.isError is True and "bad_request" in txt,
                txt[:300],
            )

            # New additive transport actions (safe round-trips).
            res, txt = await call("transport", {"action": "setPosition", "beats": 1.0})
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "transport setPosition",
                (not res.isError)
                and abs(float(data.get("transport", {}).get("positionBeats", -1)) - 1.0) < 0.5,
                txt[:300],
            )
            res, txt = await call("transport", {"action": "setPosition", "beats": orig_position})
            data = json.loads(txt) if txt.startswith("{") else {}
            check("transport restore position", not res.isError, txt[:200])

            res, txt = await call("transport", {"action": "arrangerRecord", "enabled": True})
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "transport arrangerRecord on",
                (not res.isError)
                and data.get("transport", {}).get("arrangerRecordEnabled") is True,
                txt[:300],
            )
            res, txt = await call("transport", {"action": "arrangerRecord", "enabled": False})
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "transport arrangerRecord off",
                (not res.isError)
                and data.get("transport", {}).get("arrangerRecordEnabled") is False,
                txt[:300],
            )
            res, txt = await call("transport", {"action": "returnToArrangement"})
            check("transport returnToArrangement", not res.isError, txt[:200])

            res, txt = await call("inspect_drum_kit", {"track_index": TRACK_INDEX})
            check(
                "inspect_drum_kit",
                (not res.isError) and "Kick" in txt and "Remote controls" in txt,
                txt[:300],
            )

            res, txt = await call(
                "set_drum_params", {"track_index": TRACK_INDEX, "pad_name": "Rim", "mute": True}
            )
            check("set_drum_params mute", (not res.isError) and "mute=true" in txt, txt)
            res, txt = await call(
                "set_drum_params", {"track_index": TRACK_INDEX, "pad_name": "Rim", "mute": False}
            )
            check("set_drum_params unmute", (not res.isError) and "mute=false" in txt, txt)

            res, txt = await call("read_drum_pattern", {"track_index": TRACK_INDEX, "slot": SLOT})
            if "is empty" not in txt:
                raise RuntimeError(f"Slot {SLOT} on '{TRACK}' is not empty: {txt}")
            check("slot empty", True, txt)

            res, txt = await call(
                "write_drum_pattern",
                {
                    "track_index": TRACK_INDEX,
                    "slot": SLOT,
                    "step_beats": 0.25,
                    "grid": {
                        "Kick": "x...x...x...x...",
                        "Snare 1": "....x.......x...",
                        "HH Closed": "x.x.x.x.x.x.x.x.",
                    },
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "write_drum_pattern (grid)",
                (not res.isError) and data.get("notesWritten") == 14 and data.get("sync") == "grid",
                txt,
            )

            res, txt = await call(
                "read_drum_pattern",
                {"track_index": TRACK_INDEX, "slot": SLOT, "step_size": 0.25},
            )
            check(
                "read_drum_pattern (after grid write)",
                (not res.isError)
                and "Kick" in txt
                and "Snare 1" in txt
                and "Notes: 14" in txt,
                txt,
            )

            res, txt = await call(
                "read_clip_notes", {"track_index": TRACK_INDEX, "slot": SLOT}
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "read_clip_notes",
                (not res.isError) and data.get("noteCount") == 14 and data.get("source") in ("grid", "canonical"),
                txt[:400],
            )

            res, txt = await call(
                "adjust_drum_pattern",
                {
                    "track_index": TRACK_INDEX,
                    "slot": SLOT,
                    "timing_offset_ms": 4,
                    "velocity_scale": 0.95,
                    "dry_run": True,
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "adjust_drum_pattern dry_run",
                (not res.isError)
                and data.get("dryRun") is True
                and data.get("written") is False
                and data.get("notesRead") == 14
                and data.get("movedNotes", 0) > 0,
                txt[:500],
            )

            res, txt = await call(
                "clip_properties", {"track_index": TRACK_INDEX, "slot": SLOT}
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "clip_properties read",
                (not res.isError)
                and data.get("exists") is True
                and float(data.get("loopLength", 0)) >= 4.0
                and "shuffle" in data,
                txt[:400],
            )

            res, txt = await call("analyze_beat_wave", {"wav_path": drums})
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "analyze_beat_wave",
                (not res.isError)
                and data.get("sourceType") == "audio"
                and isinstance(data.get("envelopeRel"), list)
                and (data.get("recipe") or {}).get("kind") in ("pitch_sweep_sine", "sample_profile"),
                txt[:400],
            )

            if os.environ.get("SMOKE_ARRANGEMENT") == "1":
                res, txt = await call(
                    "print_slot_to_arrangement",
                    {
                        "slot": SLOT,
                        "track_index": TRACK_INDEX,
                        "start_beats": 1000.0,
                        "end_beats": 1004.0,
                        "timeout_sec": 20.0,
                    },
                )
                data = json.loads(txt) if txt.startswith("{") else {}
                check(
                    "print_slot_to_arrangement",
                    (not res.isError)
                    and data.get("ok") is True
                    and abs(float(data.get("stopMarginBeats", -1)) - 0.03) < 1e-6
                    and "preflight" in data,
                    txt[:400],
                )
                # Revert the test recording and restore the pre-test playhead.
                res, txt = await call("transport", {"action": "undo"})
                check("print undo", not res.isError, txt[:200])
                res, txt = await call(
                    "transport", {"action": "setPosition", "beats": orig_position}
                )
                check("print restore position", not res.isError, txt[:200])

            res, txt = await call(
                "write_drum_pattern",
                {"track_index": TRACK_INDEX, "slot": SLOT, "grid": {"Kick": "x..."}},
            )
            check(
                "overwrite=false refused",
                res.isError is True and ("slot_occupied" in txt or "already contains" in txt),
                txt,
            )

            res, txt = await call(
                "write_drum_pattern",
                {
                    "track_index": TRACK_INDEX,
                    "slot": SLOT,
                    "overwrite": True,
                    "name": "Smoke Groove",
                    "swing": 0.2,
                    "seed": 42,
                    "grid": {
                        "Kick": "x...x...x...x...",
                        "Snare 1": "....x.......x...",
                    },
                },
            )
            data = json.loads(txt) if txt.startswith("{") else {}
            check(
                "write_drum_pattern (import+swing)",
                (not res.isError) and data.get("sync") == "import" and data.get("notesWritten") == 6,
                txt,
            )

            res, txt = await call("transport", {"action": "undo"})
            check("transport undo", not res.isError, txt)

            res, txt = await call_until(
                "read_drum_pattern",
                {"track_index": TRACK_INDEX, "slot": SLOT, "step_size": 0.25},
                lambda t: "Notes: 14" in t,
            )
            check("undo restored grid clip", (not res.isError) and "Notes: 14" in txt, txt)

            res, txt = await call("delete_clip", {"track_index": TRACK_INDEX, "slot": SLOT})
            data = json.loads(txt) if txt.startswith("{") else {}
            check("delete_clip", (not res.isError) and data.get("deleted") is True, txt)
            delete_snapshot_id = data.get("snapshotId")

            res, txt = await call("read_drum_pattern", {"track_index": TRACK_INDEX, "slot": SLOT})
            check("slot empty after delete", (not res.isError) and "is empty" in txt, txt)

            if delete_snapshot_id:
                res, txt = await call("restore_snapshot", {"snapshot_id": delete_snapshot_id})
                check(
                    "restore_snapshot",
                    (not res.isError) and "Restored snapshot" in txt,
                    txt,
                )
                res, txt = await call_until(
                    "read_drum_pattern",
                    {"track_index": TRACK_INDEX, "slot": SLOT, "step_size": 0.25},
                    lambda t: "Notes: 14" in t and "Kick" in t,
                )
                check(
                    "restored pattern matches",
                    (not res.isError) and "Notes: 14" in txt and "Kick" in txt,
                    txt,
                )
                res, txt = await call(
                    "list_snapshots", {"track_index": TRACK_INDEX, "slot": SLOT, "limit": 3}
                )
                check("list_snapshots", (not res.isError) and "slot" in txt, txt)
                res, txt = await call("delete_clip", {"track_index": TRACK_INDEX, "slot": SLOT})
                data = json.loads(txt) if txt.startswith("{") else {}
                check("delete_clip cleanup", (not res.isError) and data.get("deleted") is True, txt)

            # ---------------- assign drum machine + pad manipulation (scratch only) ----------------
            scratch_name = "Drum Smoke Track"
            copy_name = "Drum Smoke Kit Copy"
            try:
                created = core_client.create_track(
                    track_type="instrument", position=-1, name=scratch_name
                )
                scratch_idx = created.get("data", {}).get("track", {}).get("index")
                check("create scratch track", scratch_idx is not None, str(created)[:300])
                if scratch_idx is not None:
                    res, txt = await call(
                        "assign_drum_machine",
                        {"track_index": scratch_idx, "position": "end"},
                    )
                    data = json.loads(txt) if txt.startswith("{") else {}
                    dev = data.get("data", {}).get("device", {})
                    check(
                        "assign_drum_machine",
                        (not res.isError)
                        and data.get("ok") is True
                        and dev.get("name") == "Drum Machine"
                        and dev.get("hasDrumPads") is True,
                        txt[:400],
                    )
                    res, txt = await call("inspect_drum_kit", {"track_index": scratch_idx})
                    check(
                        "inspect assigned kit",
                        (not res.isError) and "Drum Machine" in txt,
                        txt[:300],
                    )
                    res, txt = await call("list_native_devices", {"query": "E-Kick"})
                    data = json.loads(txt) if txt.startswith("{") else {}
                    devices = data.get("devices") or []
                    check(
                        "list_native_devices E-Kick",
                        (not res.isError)
                        and len(devices) >= 1
                        and devices[0].get("name") == "E-Kick"
                        and bool(devices[0].get("uuid")),
                        txt[:400],
                    )
                    res, txt = await call(
                        "insert_pad_device",
                        {
                            "track_index": scratch_idx,
                            "pad_key": 80,
                            "device": "E-Kick",
                        },
                    )
                    data = json.loads(txt) if txt.startswith("{") else {}
                    inserted = data.get("devicesAfter") or []
                    check(
                        "insert_pad_device E-Kick",
                        (not res.isError)
                        and data.get("verified") is True
                        and any(d.get("name") == "E-Kick" for d in inserted),
                        txt[:500],
                    )
                    res, txt = await call(
                        "inspect_pad_params",
                        {"track_index": scratch_idx, "pad_key": 80},
                    )
                    data = json.loads(txt) if txt.startswith("{") else {}
                    param_names = [
                        p.get("name")
                        for pg in (data.get("pages") or [])
                        for p in (pg.get("parameters") or [])
                    ]
                    check(
                        "inspect_pad_params E-Kick",
                        (not res.isError)
                        and data.get("deviceName") == "E-Kick"
                        and "Tuning" in param_names
                        and "Amount" in param_names,
                        txt[:500],
                    )
                    res, txt = await call(
                        "delete_pad_device",
                        {"track_index": scratch_idx, "pad_key": 80, "device_index": 0},
                    )
                    data = json.loads(txt) if txt.startswith("{") else {}
                    check(
                        "delete_pad_device E-Kick",
                        (not res.isError)
                        and data.get("verified") is True
                        and data.get("deletedDeviceName") == "E-Kick",
                        txt[:500],
                    )
                    sample_path = None
                    for root in installed_package_roots():
                        for cand in root.rglob("*Clap*.wav"):
                            if cand.is_file():
                                sample_path = cand
                                break
                        if sample_path is not None:
                            break
                    if sample_path is not None:
                        res, txt = await call(
                            "search_samples",
                            {
                                "wav_path": str(sample_path),
                                "scopes": ["installed"],
                                "name_contains": "Clap",
                                "limit": 3,
                            },
                        )
                        data = json.loads(txt) if txt.startswith("{") else {}
                        matches = data.get("matches") or []
                        check(
                            "search_samples",
                            (not res.isError)
                            and len(matches) > 0
                            and float(matches[0].get("score", 0)) >= 0.99,
                            txt[:500],
                        )
                        res, txt = await call(
                            "load_sample_to_pad",
                            {
                                "track_index": scratch_idx,
                                "sample_path": str(sample_path),
                            },
                        )
                        data = json.loads(txt) if txt.startswith("{") else {}
                        pdata = data.get("data", {})
                        check(
                            "load_sample_to_pad",
                            (not res.isError)
                            and data.get("ok") is True
                            and data.get("verification") == "verified"
                            and pdata.get("padCreated") is True
                            and bool(pdata.get("sampleNameAfter")),
                            txt[:600],
                        )
                        loaded_key = pdata.get("padKey")
                        if loaded_key is not None:
                            kit_loaded = bridge_request(
                                "GET",
                                "/v1/kit",
                                query={"trackIndex": scratch_idx},
                                timeout=20,
                            )
                            check(
                                "loaded pad visible in kit",
                                any(
                                    int(p["key"]) == int(loaded_key)
                                    for p in kit_loaded.get("pads", [])
                                ),
                                str(kit_loaded.get("pads"))[:300],
                            )
                            res, txt = await call(
                                "load_sample_to_pad",
                                {
                                    "track_index": scratch_idx,
                                    "pad_key": loaded_key,
                                    "sample_path": str(sample_path),
                                },
                            )
                            check(
                                "load_sample_to_pad pad_occupied guard",
                                res.isError is True and "pad_occupied" in txt,
                                txt[:400],
                            )
                            res, txt = await call(
                                "load_sample_to_pad",
                                {
                                    "track_index": scratch_idx,
                                    "pad_key": loaded_key,
                                    "sample_path": str(sample_path),
                                    "overwrite": True,
                                },
                            )
                            check(
                                "load_sample_to_pad overwrite",
                                (not res.isError) and "verified" in txt,
                                txt[:400],
                            )

                dup = core_client.duplicate_track(track_index=TRACK_INDEX, name=copy_name)
                copy_idx = dup.get("data", {}).get("track", {}).get("index")
                check("duplicate kit for pad test", copy_idx is not None, str(dup)[:300])
                if copy_idx is not None:
                    kit = bridge_request(
                        "GET", "/v1/kit", query={"trackIndex": copy_idx}, timeout=20
                    )
                    pads = kit.get("pads") or []
                    check("duplicated kit has pads", len(pads) > 0, f"pads={len(pads)}")
                    if pads:
                        pad_key = int(pads[0]["key"])
                        res, txt = await call(
                            "set_drum_params",
                            {
                                "track_index": copy_idx,
                                "pad_key": pad_key,
                                "pad_label": "Smoke Pad",
                                "mute": True,
                            },
                        )
                        check(
                            "set_drum_params rename+mute",
                            (not res.isError)
                            and "Smoke Pad" in txt
                            and "mute=true" in txt,
                            txt[:400],
                        )
                        res, txt = await call(
                            "set_drum_params",
                            {"track_index": copy_idx, "clear_pad_mutes": True},
                        )
                        check(
                            "set_drum_params clear_pad_mutes",
                            (not res.isError) and "mutes" in txt,
                            txt[:400],
                        )
                        kit2 = bridge_request(
                            "GET", "/v1/kit", query={"trackIndex": copy_idx}, timeout=20
                        )
                        p2 = next(
                            (p for p in kit2.get("pads", []) if int(p["key"]) == pad_key),
                            {},
                        )
                        check(
                            "pad rename+mute cleared readback",
                            p2.get("name") == "Smoke Pad" and p2.get("mute") is False,
                            f"name={p2.get('name')!r} mute={p2.get('mute')}",
                        )
            finally:
                for target_name in (copy_name, scratch_name):
                    try:
                        tracks = core_client.list_tracks().get("data", {}).get("tracks", [])
                        matches = [t for t in tracks if t.get("name") == target_name]
                        if matches:
                            core_client.remove_track(
                                track_index=matches[0].get("index"),
                                expected_name=target_name,
                            )
                    except Exception:
                        pass

            if os.environ.get("SMOKE_BITWIG") == "1":
                res, txt = await call("extract_drum_pattern", {"wav_path": drums, "target_bpm": 120})
                pid = json.loads(txt)["patternId"]
                res, txt = await call(
                    "push_drum_pattern_to_bitwig",
                    {
                        "pattern_id": pid,
                        "slot": SLOT,
                        "track_index": TRACK_INDEX,
                        "length_beats": 4,
                        "overwrite": True,
                    },
                )
                data = json.loads(txt) if txt.startswith("{") else {}
                check(
                    "push_drum_pattern_to_bitwig",
                    (not res.isError) and data.get("ok") is True,
                    txt[:400],
                )
                res, txt = await call("delete_clip", {"track_index": TRACK_INDEX, "slot": SLOT})
                data = json.loads(txt) if txt.startswith("{") else {}
                check("push cleanup", (not res.isError) and data.get("deleted") is True, txt)

            sess1 = bridge_request("GET", "/v1/session", timeout=15)
            current_by_index = {t.get("index"): t for t in sess1.get("tracks", [])}
            for idx, flags in sorted(initial_flags.items()):
                cur = current_by_index.get(idx)
                if cur is None or cur.get("name") != flags["name"]:
                    continue
                args = {"track_index": idx, "expected_name": flags["name"]}
                changed = False
                for key in ("mute", "solo", "armed"):
                    if bool(cur.get(key)) != flags[key]:
                        args[key] = flags[key]
                        changed = True
                if changed:
                    try:
                        core_client.set_track_state(**args)
                    except Exception:
                        pass
            sess2 = bridge_request("GET", "/v1/session", timeout=15)
            final_flags = {
                t.get("index"): {
                    "name": t.get("name"),
                    "mute": bool(t.get("mute")),
                    "solo": bool(t.get("solo")),
                    "armed": bool(t.get("armed")),
                }
                for t in sess2.get("tracks", [])
            }
            check(
                "track state restored after smoke",
                final_flags == initial_flags,
                f"initial={initial_flags} final={final_flags}",
            )

    if failures:
        print("FAILURES:", failures)
        sys.exit(1)
    print("MCP smoke test OK")


if __name__ == "__main__":
    asyncio.run(run())
