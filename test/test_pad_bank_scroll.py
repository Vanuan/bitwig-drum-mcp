"""Live regression test: Drum Machine pad-bank scroll vs. absolute MIDI keys.

Reproduces the "samples land on the wrong octave when the pad grid is scrolled"
bug and verifies the fix end to end:

  1. Creates a scratch instrument track with a Drum Machine (init rack).
  2. Scrolls the visible 16-pad DrumPadBank to a non-C1 bank first
     (pad key 72 -> bank 68..83).
  3. Calls ``load_sample_to_pad`` for absolute key 36 while scrolled away:
       - the visible bank must scroll back to the C1 bank (36..51) and settle,
       - the pad must be focused in the Drum Machine editor (selectInEditor),
       - the response must be verified with padCreated=true and no
         sample_name_not_confirmed warning,
       - the sample must really be on absolute key 36.
  4. ``inspect_drum_kit`` must report key 36 regardless of the visible bank.
  5. Writes a note at key 36 and verifies that the pad actually triggers on
     that matching key (note-on latch /v1/track/drum-pad/triggers).
  6. Also scrolls away again and loads without an explicit key to check the
     default C1 bank (36..51) allocation.
  7. Cleans up: stops transport and removes the scratch track.

Requires a running Bitwig Studio + DrumsMCP bridge (>= 1.31.0). Starts and
stops transport and briefly launches a scratch clip on the scratch track.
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

TRACK_NAME = "Pad Bank Scroll Test"


def _find_sample() -> str | None:
    from bitwig_core_mcp.paths import installed_package_roots

    for root in installed_package_roots():
        for pat in ("*Kick*.wav", "*Clap*.wav", "*Hi-Hat Closed*.wav", "*.wav"):
            try:
                for cand in sorted(root.rglob(pat)):
                    if cand.is_file():
                        return str(cand)
            except OSError:
                continue
    return None


async def run() -> int:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from bitwig_core_mcp import core as core_client
    from bitwig_core_mcp.bridge import bridge_request

    failures: list[str] = []

    def check(label: str, cond: bool, detail: str = "") -> None:
        if cond:
            print(f"PASS {label}" + (f" :: {str(detail)[:200]}" if detail else ""))
        else:
            failures.append(label)
            print(f"FAIL {label} :: {str(detail)[:600]}")

    try:
        health = bridge_request("GET", "/v1/health", timeout=5)
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP: Bitwig bridge is not reachable: {type(exc).__name__}: {exc}")
        return 2
    print(f"bridge {health.get('bridgeVersion')} on {health.get('hostVersion')}")

    sample_path = _find_sample()
    if sample_path is None:
        print("FAIL: no installed factory sample found for the pad-load test")
        return 1
    print(f"sample: {sample_path}")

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
                    "assign_drum_machine", {"track_index": scratch_idx, "position": "end"}
                )
                data = json.loads(txt) if txt.startswith("{") else {}
                dev = (data.get("data") or {}).get("device", {})
                check(
                    "assign_drum_machine",
                    (not res.isError)
                    and dev.get("name") == "Drum Machine"
                    and dev.get("hasDrumPads") is True,
                    txt[:300],
                )

                # ---- 0. hide the editor panel and verify scroll re-shows it ------
                hidden = bridge_request(
                    "POST",
                    "/v1/panels",
                    body={"devices": False},
                    timeout=20,
                )
                check(
                    "hide Device panel before pad-bank scroll",
                    bool(hidden.get("ok"))
                    and isinstance(hidden.get("panels", {}).get("devices"), dict)
                    and hidden["panels"]["devices"].get("visible") is False,
                    str(hidden.get("panels", {}).get("devices"))[:300],
                )

                # ---- 1. scroll the visible bank to a non-C1 bank first ----------
                scrolled = bridge_request(
                    "POST",
                    "/v1/track/drum-pad/scroll",
                    body={"trackIndex": scratch_idx, "padKey": 72},
                    timeout=20,
                )
                check(
                    "scroll to non-C1 bank (68..83)",
                    bool(scrolled.get("ok"))
                    and int(scrolled.get("padScrollPosition", -1)) == 68
                    and int(scrolled.get("bankStart", -1)) == 68
                    and bool(scrolled.get("settled")),
                    str(scrolled)[:300],
                )
                check(
                    "scroll re-shows Device panel before focusing bank",
                    scrolled.get("devicePanelVisible") is True
                    and scrolled.get("devicePanelKnown") is True,
                    str({k: scrolled.get(k) for k in (
                        "devicePanelVisible", "devicePanelKnown", "panelUiError",
                    )})[:300],
                )
                check(
                    "scroll moves Drum Machine UI pad-grid focused bank to 68",
                    bool(scrolled.get("uiPadWidgetFound"))
                    and bool(scrolled.get("uiPadBankFocused"))
                    and int(scrolled.get("uiPadScrollAfter", -1)) == 68,
                    str({k: scrolled.get(k) for k in (
                        "uiPadWidgetFound", "uiPadBankFocused", "uiPadScrollBefore",
                        "uiPadScrollAfter", "uiFocusError",
                    )}),
                )
                kit_scrolled = bridge_request(
                    "GET", "/v1/kit", query={"trackIndex": scratch_idx}, timeout=20
                )
                check(
                    "kit reports the non-C1 scroll",
                    int(kit_scrolled.get("padScrollPosition", -1)) == 68
                    and int(kit_scrolled.get("padBankStart", -1)) == 68,
                    str({k: kit_scrolled.get(k) for k in ("padScrollPosition", "padBankStart")}),
                )

                # ---- 2. load a sample onto absolute key 36 while scrolled away --
                res, txt = await call(
                    "load_sample_to_pad",
                    {
                        "track_index": scratch_idx,
                        "sample_path": sample_path,
                        "pad_key": 36,
                    },
                )
                data = json.loads(txt) if txt.startswith("{") else {}
                pdata = data.get("data") or {}
                check(
                    "load_sample_to_pad verified on first pad of init rack",
                    (not res.isError)
                    and data.get("ok") is True
                    and data.get("verification") == "verified"
                    and pdata.get("padCreated") is True,
                    txt[:600],
                )
                check(
                    "load_sample_to_pad no warnings",
                    (pdata.get("warnings") or []) == [],
                    txt[:500],
                )
                check(
                    "load_sample_to_pad absolute key 36",
                    int(pdata.get("padKey", -1)) == 36
                    and bool(pdata.get("sampleNameAfter")),
                    txt[:500],
                )
                check(
                    "load_sample_to_pad scrolled bank to C1 (36..51)",
                    int(pdata.get("bankStart", -1)) == 36
                    and int(pdata.get("bankEnd", -1)) == 51
                    and int(pdata.get("padScrollPosition", -1)) == 36,
                    txt[:600],
                )
                check(
                    "load_sample_to_pad focused pad in editor",
                    pdata.get("padFocused") is True,
                    txt[:400],
                )
                check(
                    "load_sample_to_pad moves Drum Machine UI bank to C1 (36)",
                    bool(pdata.get("uiPadWidgetFound"))
                    and bool(pdata.get("uiPadBankFocused"))
                    and int(pdata.get("uiPadScrollAfter", -1)) == 36,
                    str({k: pdata.get(k) for k in (
                        "uiPadWidgetFound", "uiPadBankFocused", "uiPadScrollBefore",
                        "uiPadScrollAfter", "uiFocusError",
                    )})[:400],
                )

                # ---- 3. kit readbacks use absolute keys independent of scroll --
                kit_loaded = bridge_request(
                    "GET", "/v1/kit", query={"trackIndex": scratch_idx}, timeout=20
                )
                pads = kit_loaded.get("pads") or []
                by_key = {int(p["key"]): p for p in pads}
                check(
                    "kit reports pad at absolute key 36",
                    36 in by_key,
                    str(pads)[:500],
                )
                check(
                    "kit did not place the sample at key 36+scroll",
                    all(int(p["key"]) in (36,) for p in pads),
                    str([(p["key"], p["name"]) for p in pads])[:500],
                )
                check(
                    "kit scroll is C1 bank",
                    int(kit_loaded.get("padScrollPosition", -1)) == 36
                    and int(kit_loaded.get("padBankStart", -1)) == 36,
                    str({k: kit_loaded.get(k) for k in ("padScrollPosition", "padBankStart")}),
                )
                check(
                    "kit reports UI pad-grid bank focused at absolute key 36",
                    bool(kit_loaded.get("uiPadWidgetFound"))
                    and bool(kit_loaded.get("uiPadBankFocused"))
                    and int(kit_loaded.get("uiPadScrollAfter", -1)) == 36,
                    str({k: kit_loaded.get(k) for k in (
                        "uiPadWidgetFound", "uiPadBankFocused", "uiPadScrollAfter",
                        "uiFocusError",
                    )})[:300],
                )
                res, txt = await call("inspect_drum_kit", {"track_index": scratch_idx})
                line36 = next(
                    (ln for ln in txt.splitlines() if ln.strip().startswith("36 ")),
                    "",
                )
                check(
                    "inspect_drum_kit text reports key 36",
                    (not res.isError) and bool(line36) and "Drum Machine" in txt,
                    txt[:700],
                )

                # ---- 4. write a note at key 36 and verify the pad triggers -----
                notes = [
                    {
                        "pitch": 36,
                        "startBeats": i * 0.5,
                        "durationBeats": 0.25,
                        "velocity": 1.0,
                    }
                    for i in range(16)
                ]
                wrote = core_client.write_clip(
                    slot=0,
                    track_index=scratch_idx,
                    notes=notes,
                    overwrite=True,
                    name="Pad Bank Trigger",
                    length_beats=8.0,
                )
                check(
                    "write note clip at key 36",
                    bool(wrote.get("ok")),
                    str(wrote)[:300],
                )
                # clear any latched triggers, then launch and watch the latch
                bridge_request(
                    "GET",
                    "/v1/track/drum-pad/triggers",
                    query={"clear": "true"},
                    timeout=10,
                )
                launched = core_client.launch_clip(slot=0, track_index=scratch_idx)
                check(
                    "launch key-36 clip",
                    bool(launched.get("ok")),
                    str(launched)[:300],
                )
                triggered36 = False
                seen_keys: set[int] = set()
                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline and not triggered36:
                    trig = bridge_request(
                        "GET",
                        "/v1/track/drum-pad/triggers",
                        query={"padKey": 36},
                        timeout=10,
                    )
                    for row in trig.get("triggers") or []:
                        seen_keys.add(int(row.get("padKey", -1)))
                    if bool(trig.get("triggered")):
                        triggered36 = True
                        break
                    await asyncio.sleep(0.03)
                check(
                    "pad at absolute key 36 triggers on note 36",
                    triggered36,
                    f"triggered keys: {sorted(seen_keys)}",
                )
                check(
                    "no other pad triggered for note 36",
                    seen_keys <= {36},
                    f"triggered keys: {sorted(seen_keys)}",
                )

                # ---- 5. default C1-bank allocation while scrolled away ----------
                scrolled2 = bridge_request(
                    "POST",
                    "/v1/track/drum-pad/scroll",
                    body={"trackIndex": scratch_idx, "padKey": 84},  # 84..99
                    timeout=20,
                )
                check(
                    "scroll to second non-C1 bank (84..99)",
                    bool(scrolled2.get("ok"))
                    and int(scrolled2.get("padScrollPosition", -1)) == 84,
                    str(scrolled2)[:300],
                )
                res, txt = await call(
                    "load_sample_to_pad",
                    {"track_index": scratch_idx, "sample_path": sample_path},
                )
                data = json.loads(txt) if txt.startswith("{") else {}
                pdata = data.get("data") or {}
                check(
                    "default pad_key allocates within C1 bank (36..51)",
                    (not res.isError)
                    and data.get("verification") == "verified"
                    and 36 <= int(pdata.get("padKey", -1)) <= 51
                    and int(pdata.get("bankStart", -1)) == 36
                    and int(pdata.get("padScrollPosition", -1)) == 36,
                    txt[:500],
                )
            finally:
                try:
                    core_client.transport(action="stop")
                except Exception:  # noqa: BLE001
                    pass
                if scratch_idx is not None:
                    try:
                        core_client.remove_track(
                            track_index=scratch_idx, expected_name=TRACK_NAME
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"WARN cleanup remove_track failed: {exc}")

    if failures:
        print(f"\n{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
