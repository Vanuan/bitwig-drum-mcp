"""Live regression test: Clip Launcher UI/context focus on write/launch.

Verifies that writing or launching clips aligns the Bitwig UI with the Clip Launcher:

  1. ``set_view_context`` switches cleanly between Arranger and Clip Launcher views
     and reports verified readback.
  2. A grid write (``write_drum_pattern`` -> /v1/clip/grid) with ``focus_launcher=true``
     shows the Clip Launcher pane, selects the track and slot, shows the clip in the
     Detail Editor, and returns the focus state.
  3. ``focus_launcher=false`` leaves the current view context untouched.
  4. An import write (``write_drum_pattern`` with name -> /v1/clip/import) does the same.
  5. ``launch_clip`` shows the Clip Launcher + Detail Editor, waits for playback
     (including after ``returnToArrangement`` / Arranger override), and reports
     accurate ``clipLauncherVisible`` / ``isPlaying`` / ``playbackRoute`` state.
  6. ``launch_scene`` focuses a representative populated slot in the launched scene.
  7. Cleans up the scratch track and restores the original view context.

Requires a running Bitwig Studio + bridge (>= 1.35.0).
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

TRACK_NAME = "Clip UI Focus Test"
KIT = "Legend 606 Multi Kit"


def _tool_json(res, txt: str) -> tuple[bool, dict]:
    start = txt.find("{")
    try:
        data = json.loads(txt[start:]) if start >= 0 else {}
    except ValueError:
        data = {}
    return bool(getattr(res, "isError", False)), data


async def run() -> int:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from bitwig_core_mcp import core as core_client
    from bitwig_core_mcp.bridge import bridge_request

    failures: list[str] = []

    def check(label: str, cond: bool, detail: str = "") -> None:
        if cond:
            print(f"PASS {label} :: {str(detail)[:200]}")
        else:
            failures.append(label)
            print(f"FAIL {label} :: {str(detail)[:900]}")

    try:
        health = bridge_request("GET", "/v1/health", timeout=5)
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP: Bitwig bridge is not reachable: {type(exc).__name__}: {exc}")
        return 2
    print(f"bridge {health.get('bridgeVersion')} on {health.get('hostVersion')}")

    original_view = bridge_request("GET", "/v1/view/context", timeout=10)
    print(f"original view context: {original_view.get('context')}")

    env = {**os.environ}
    env.setdefault("DRUMSMCP_BASE_URL", "http://127.0.0.1:8182")
    params = StdioServerParameters(command=str(SERVER_DIR / "run.sh"), args=[], env=env)

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            async def call(name: str, args: dict):
                res = await session.call_tool(name, args)
                txt = res.content[0].text if res.content else ""
                return res, txt

            scratch_idx = None
            try:
                created = core_client.create_track(
                    track_type="instrument", position=-1, name=TRACK_NAME
                )
                scratch_idx = (created.get("data") or {}).get("track", {}).get("index")
                check("create scratch track", scratch_idx is not None, str(created)[:300])
                if scratch_idx is None:
                    return 1

                res, txt = await call(
                    "assign_drum_machine",
                    {"track_index": scratch_idx, "preset": KIT},
                )
                is_err, data = _tool_json(res, txt)
                check(
                    "load scratch Drum Machine kit",
                    (not is_err) and data.get("verification") == "verified",
                    txt[:400],
                )

                # ---- 1. set_view_context toggles ---------------------------
                res, txt = await call("set_view_context", {"context": "arranger"})
                is_err, data = _tool_json(res, txt)
                d = data.get("data") or {}
                check(
                    "set_view_context arranger",
                    (not is_err)
                    and data.get("verification") == "verified"
                    and d.get("clipLauncherVisible") is False
                    and d.get("timelineVisible") is True
                    and d.get("context") == "arranger",
                    txt[:500],
                )
                res, txt = await call("set_view_context", {"context": "clip_launcher"})
                is_err, data = _tool_json(res, txt)
                d = data.get("data") or {}
                check(
                    "set_view_context clip_launcher",
                    (not is_err)
                    and data.get("verification") == "verified"
                    and d.get("clipLauncherVisible") is True
                    and d.get("timelineVisible") is False
                    and d.get("context") == "clip_launcher",
                    txt[:500],
                )

                pattern = {
                    "606 Kick": "x...x...x...x...",
                    "606 Snare": "....x.......x...",
                }

                # ---- 2. grid write focus_launcher=false leaves view alone --
                res, txt = await call(
                    "set_view_context", {"context": "arranger"}
                )
                res, txt = await call(
                    "write_drum_pattern",
                    {
                        "slot": 0,
                        "track_index": scratch_idx,
                        "grid": pattern,
                        "overwrite": True,
                        "length_beats": 4.0,
                        "sync": "grid",
                        "focus_launcher": False,
                    },
                )
                is_err, data = _tool_json(res, txt)
                wdata = data
                check(
                    "write_drum_pattern focus_launcher=false keeps Arranger context",
                    (not is_err)
                    and data.get("ok") is True
                    and wdata.get("focusLauncher") is False
                    and wdata.get("clipLauncherVisible") is False
                    and wdata.get("timelineVisible") is True,
                    txt[:700],
                )

                # ---- 3. grid write with focus_launcher=true ----------------
                res, txt = await call(
                    "set_view_context", {"context": "arranger"}
                )
                res, txt = await call(
                    "write_drum_pattern",
                    {
                        "slot": 0,
                        "track_index": scratch_idx,
                        "grid": pattern,
                        "overwrite": True,
                        "name": "UI Focus Grid",
                        "length_beats": 4.0,
                        "sync": "grid",
                        "focus_launcher": True,
                    },
                )
                is_err, data = _tool_json(res, txt)
                wdata = data
                check(
                    "grid write focuses Clip Launcher + track + slot + detail editor",
                    (not is_err)
                    and data.get("ok") is True
                    and wdata.get("clipLauncherVisible") is True
                    and wdata.get("trackSelectedInEditor") is True
                    and wdata.get("slotSelected") is True
                    and wdata.get("slotShownInEditor") is True
                    and wdata.get("detailEditorVisible") is True
                    and (wdata.get("focusWarnings") or []) == [],
                    txt[:900],
                )
                panels = bridge_request("GET", "/v1/panels", timeout=10)
                pd = {k: (v or {}).get("visible") for k, v in (panels.get("panels") or {}).items()}
                check(
                    "panels show Clip Launcher + Detail Editor",
                    pd.get("clipLauncher") is True and pd.get("detailEditor") is True,
                    str(pd),
                )

                # ---- 4. launch_clip focuses and plays ----------------------
                res, txt = await call("set_view_context", {"context": "arranger"})
                res, txt = await call(
                    "launch_clip",
                    {"slot": 0, "track_index": scratch_idx, "focus_launcher": True},
                )
                is_err, data = _tool_json(res, txt)
                ldata = data.get("data") or {}
                check(
                    "launch_clip focus + playing in Clip Launcher",
                    (not is_err)
                    and data.get("ok") is True
                    and ldata.get("clipLauncherVisible") is True
                    and ldata.get("isPlaying") is True
                    and ldata.get("playbackRoute") == "clip_launcher"
                    and ldata.get("slotSelected") is True
                    and ldata.get("slotShownInEditor") is True
                    and ldata.get("detailEditorVisible") is True,
                    txt[:900],
                )

                # ---- 5. Arranger override then launch_clip switches back ----
                core_client.transport("returnToArrangement", track_index=scratch_idx)
                await asyncio.sleep(0.2)
                res, txt = await call(
                    "launch_clip",
                    {"slot": 0, "track_index": scratch_idx, "focus_launcher": True},
                )
                is_err, data = _tool_json(res, txt)
                ldata = data.get("data") or {}
                check(
                    "launch_clip switches out of Arranger override to clip playback",
                    (not is_err)
                    and ldata.get("clipLauncherVisible") is True
                    and ldata.get("isPlaying") is True
                    and ldata.get("playbackRoute") == "clip_launcher",
                    txt[:800],
                )

                # ---- 6. launch_clip focus_launcher=false -------------------
                core_client.transport("stop")
                res, txt = await call("set_view_context", {"context": "arranger"})
                res, txt = await call(
                    "launch_clip",
                    {"slot": 0, "track_index": scratch_idx, "focus_launcher": False},
                )
                is_err, data = _tool_json(res, txt)
                ldata = data.get("data") or {}
                check(
                    "launch_clip focus_launcher=false preserves Arranger view",
                    (not is_err)
                    and ldata.get("focusLauncher") is False
                    and ldata.get("clipLauncherVisible") is False
                    and ldata.get("timelineVisible") is True,
                    txt[:700],
                )

                # ---- 7. import path (/v1/clip/import) focuses -------------
                res, txt = await call("set_view_context", {"context": "arranger"})
                res, txt = await call(
                    "write_drum_pattern",
                    {
                        "slot": 0,
                        "track_index": scratch_idx,
                        "grid": pattern,
                        "overwrite": True,
                        "name": "UI Focus Import",
                        "swing": 0.08,
                        "length_beats": 4.0,
                        "sync": "import",
                        "focus_launcher": True,
                    },
                )
                is_err, data = _tool_json(res, txt)
                wdata = data
                check(
                    "import write focuses Clip Launcher + detail editor",
                    (not is_err)
                    and wdata.get("sync") == "import"
                    and wdata.get("clipLauncherVisible") is True
                    and wdata.get("slotSelected") is True
                    and wdata.get("slotShownInEditor") is True
                    and wdata.get("detailEditorVisible") is True,
                    txt[:900],
                )

                # ---- 8. launch_scene focuses a populated scene slot --------
                res, txt = await call(
                    "write_clip",
                    {
                        "slot": 1,
                        "track_index": scratch_idx,
                        "notes": [
                            {
                                "pitch": 36,
                                "startBeats": 0.5,
                                "durationBeats": 0.25,
                                "velocity": 110,
                            }
                        ],
                        "overwrite": True,
                        "name": "Scene 2 Clip",
                        "length_beats": 4.0,
                        "focus_launcher": False,
                    },
                )
                is_err, data = _tool_json(res, txt)
                check("write scratch scene-2 clip", (not is_err) and data.get("ok"), txt[:400])
                res, txt = await call("set_view_context", {"context": "arranger"})
                res, txt = await call(
                    "launch_scene",
                    {"scene_index": 1, "focus_launcher": True},
                )
                is_err, data = _tool_json(res, txt)
                sdata = data.get("data") or {}
                focused_track = sdata.get("focusedTrack") or {}
                check(
                    "launch_scene shows Clip Launcher and focuses populated slot",
                    (not is_err)
                    and data.get("ok") is True
                    and sdata.get("clipLauncherVisible") is True
                    and sdata.get("slotSelected") is True
                    and sdata.get("slotShownInEditor") is True
                    and sdata.get("detailEditorVisible") is True
                    and focused_track.get("index") == scratch_idx
                    and int(sdata.get("focusedSlot", -1)) == 1,
                    txt[:900],
                )

                # ---- 9. set_view_context with track/slot focus -------------
                res, txt = await call(
                    "set_view_context",
                    {
                        "context": "clip_launcher",
                        "track_index": scratch_idx,
                        "slot": 0,
                    },
                )
                is_err, data = _tool_json(res, txt)
                d = data.get("data") or {}
                check(
                    "set_view_context clip_launcher + track/slot focus",
                    (not is_err)
                    and data.get("verification") == "verified"
                    and d.get("clipLauncherVisible") is True
                    and d.get("timelineVisible") is False
                    and d.get("trackSelectedInEditor") is True
                    and d.get("slotSelected") is True
                    and d.get("slotShownInEditor") is True,
                    txt[:700],
                )
            finally:
                try:
                    core_client.transport("stop")
                except Exception:  # noqa: BLE001
                    pass
                if scratch_idx is not None:
                    try:
                        core_client.remove_track(
                            track_index=scratch_idx, expected_name=TRACK_NAME
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"WARN cleanup remove_track failed: {exc}")
                try:
                    orig_clip = bool(original_view.get("clipLauncherVisible"))
                    orig_timeline = bool(original_view.get("timelineVisible"))
                    bridge_request(
                        "POST",
                        "/v1/view/context",
                        body={
                            "clipLauncherVisible": orig_clip,
                            "timelineVisible": orig_timeline,
                        },
                        timeout=15,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"WARN restore view context failed: {exc}")

    if failures:
        print(f"\n{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
