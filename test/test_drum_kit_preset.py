"""Live regression test: factory Drum Machine kit preset loading.

Verifies the end-to-end preset path on a scratch Instrument track:

  1. ``list_drum_kits`` discovers installed factory Drum Machine .bwpreset kits.
  2. ``assign_drum_machine(preset=...)`` inserts a complete kit (not an empty
     init rack), returns the populated pads + padMap directly, and scrolls /
     focuses the Drum Machine pad UI to the populated C1 bank (36..51).
  3. After scrolling the visible pad bank away to a non-C1 bank,
     ``load_drum_kit_preset`` replaces the existing Drum Machine in place,
     waits for the kit pads to settle, and scrolls the controller + UI back to
     the populated bank, returning the populated pad map.
  4. ``inspect_drum_kit`` agrees with the returned pad map and reports absolute
     MIDI keys independent of scroll.
  5. A note written at a populated key triggers only that matching pad.
  6. Structured errors: an unknown kit returns ``preset_not_found`` and an
     ambiguous query returns ``ambiguous_preset`` with candidate names.
  7. Cleans up the scratch track.

Requires a running Bitwig Studio + bridge (>= 1.34.0).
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

TRACK_NAME = "Kit Preset Test"
KIT_ONE = "Legend 606 Multi Kit"
KIT_TWO = "Legend 808 Normal Kit"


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
            print(f"PASS {label}" + (f" :: {str(detail)[:200]}" if detail else ""))
        else:
            failures.append(label)
            print(f"FAIL {label} :: {str(detail)[:700]}")

    try:
        health = bridge_request("GET", "/v1/health", timeout=5)
    except Exception as exc:  # noqa: BLE001
        print(f"SKIP: Bitwig bridge is not reachable: {type(exc).__name__}: {exc}")
        return 2
    print(f"bridge {health.get('bridgeVersion')} on {health.get('hostVersion')}")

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

                # ---- 1. kit discovery -------------------------------------
                res, txt = await call("list_drum_kits", {"query": "Legend 606"})
                is_err, data = _tool_json(res, txt)
                kits = (data.get("data") or {}).get("kits") or []
                kit_names = [k.get("name") for k in kits]
                check(
                    "list_drum_kits returns factory 606 kits",
                    (not is_err) and data.get("ok") is True and KIT_ONE in kit_names,
                    txt[:500],
                )
                kit_entry = next((k for k in kits if k.get("name") == KIT_ONE), {})
                check(
                    "listed kit has an existing .bwpreset path",
                    str(kit_entry.get("path", "")).endswith(".bwpreset")
                    and Path(str(kit_entry.get("path", ""))).is_file(),
                    str(kit_entry)[:400],
                )

                # ---- 2. assign_drum_machine with a preset -----------------
                res, txt = await call(
                    "assign_drum_machine",
                    {"track_index": scratch_idx, "preset": KIT_ONE},
                )
                is_err, data = _tool_json(res, txt)
                adata = data.get("data") or {}
                pads_one = adata.get("pads") or []
                keys_one = [int(p.get("key", -1)) for p in pads_one]
                check(
                    "assign_drum_machine(preset) verified with populated pads",
                    (not is_err)
                    and data.get("ok") is True
                    and data.get("verification") == "verified"
                    and len(pads_one) > 0
                    and all(bool(p.get("name")) for p in pads_one),
                    txt[:800],
                )
                check(
                    "assign_drum_machine preset is the requested kit",
                    (adata.get("device") or {}).get("preset") == KIT_ONE
                    and (adata.get("preset") or {}).get("name") == KIT_ONE,
                    str({k: adata.get(k) for k in ("device", "preset")})[:500],
                )
                check(
                    "returned pads use absolute C1-bank keys (36..51)",
                    bool(keys_one) and all(36 <= k <= 51 for k in keys_one),
                    str([(p.get("key"), p.get("name")) for p in pads_one])[:500],
                )
                check(
                    "returned padMap matches pads",
                    (adata.get("padMap") or {}).get("36") == pads_one[0].get("name")
                    if pads_one and pads_one[0].get("key") == 36
                    else bool(adata.get("padMap")),
                    str(adata.get("padMap"))[:400],
                )
                check(
                    "preset load scrolled and focused UI on C1 bank",
                    int(adata.get("bankStart", -1)) == 36
                    and int(adata.get("padScrollPosition", -1)) == 36
                    and bool(adata.get("settled"))
                    and bool(adata.get("uiPadWidgetFound"))
                    and bool(adata.get("uiPadBankFocused"))
                    and int(adata.get("uiPadScrollAfter", -1)) == 36,
                    str({k: adata.get(k) for k in (
                        "bankStart", "bankEnd", "padScrollPosition", "settled",
                        "uiPadWidgetFound", "uiPadBankFocused", "uiPadScrollBefore",
                        "uiPadScrollAfter", "uiFocusError", "warnings",
                    )})[:600],
                )

                # ---- 3. scroll away, then replace with load_drum_kit_preset -
                scrolled = bridge_request(
                    "POST",
                    "/v1/track/drum-pad/scroll",
                    body={"trackIndex": scratch_idx, "padKey": 72},
                    timeout=20,
                )
                check(
                    "scroll visible bank away to 68..83",
                    bool(scrolled.get("ok"))
                    and int(scrolled.get("padScrollPosition", -1)) == 68,
                    str(scrolled)[:300],
                )
                res, txt = await call(
                    "load_drum_kit_preset",
                    {"track_index": scratch_idx, "preset_name": KIT_TWO},
                )
                is_err, data = _tool_json(res, txt)
                adata2 = data.get("data") or {}
                pads_two = adata2.get("pads") or []
                keys_two = [int(p.get("key", -1)) for p in pads_two]
                names_two = [str(p.get("name", "")) for p in pads_two]
                check(
                    "load_drum_kit_preset replaces in place and verifies",
                    (not is_err)
                    and data.get("ok") is True
                    and data.get("verification") == "verified"
                    and (adata2.get("device") or {}).get("preset") == KIT_TWO
                    and int(adata2.get("deviceIndex", -1)) == 0
                    and len(pads_two) > 0,
                    txt[:900],
                )
                check(
                    "replaced kit pads are the 808 kit starting at C1",
                    bool(keys_two)
                    and min(keys_two) == 36
                    and all(36 <= k <= 67 for k in keys_two)
                    and any("808" in n for n in names_two)
                    and not any(n.startswith("606 ") for n in names_two),
                    str(list(zip(keys_two, names_two)))[:600],
                )
                check(
                    "replacement scrolled and focused UI back to C1 bank",
                    int(adata2.get("bankStart", -1)) == 36
                    and int(adata2.get("padScrollPosition", -1)) == 36
                    and bool(adata2.get("settled"))
                    and bool(adata2.get("uiPadBankFocused"))
                    and int(adata2.get("uiPadScrollAfter", -1)) == 36,
                    str({k: adata2.get(k) for k in (
                        "bankStart", "padScrollPosition", "settled",
                        "uiPadWidgetFound", "uiPadBankFocused",
                        "uiPadScrollBefore", "uiPadScrollAfter", "uiFocusError",
                    )})[:600],
                )
                check(
                    "load_drum_kit_preset returned no warnings",
                    (adata2.get("warnings") or []) == []
                    and (adata2.get("kit") or {}).get("name") == KIT_TWO,
                    str({k: adata2.get(k) for k in ("warnings", "kit")})[:500],
                )
                dev_list = core_client.list_devices(track_index=scratch_idx)
                devs = (dev_list.get("data") or {}).get("devices") or []
                check(
                    "replacement did not stack a second Drum Machine",
                    len(devs) == 1
                    and devs[0].get("hasDrumPads") is True
                    and devs[0].get("name") == "Drum Machine",
                    str(devs)[:500],
                )

                # ---- 4. inspect_drum_kit agrees with returned pad map ------
                first_key = keys_two[0] if keys_two else -1
                first_name = names_two[0] if names_two else ""
                res, txt = await call("inspect_drum_kit", {"track_index": scratch_idx})
                line_first = next(
                    (ln for ln in txt.splitlines() if ln.strip().startswith(f"{first_key} ")),
                    "",
                )
                check(
                    "inspect_drum_kit reports replaced kit and key line",
                    (not res.isError)
                    and KIT_TWO in txt
                    and bool(line_first)
                    and first_name in line_first,
                    txt[:800],
                )

                # ---- 5. written note at populated key triggers that pad ----
                trigger_key = first_key
                notes = [
                    {
                        "pitch": trigger_key,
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
                    name="Kit Preset Trigger",
                    length_beats=8.0,
                )
                check(
                    f"write note clip at key {trigger_key}",
                    bool(wrote.get("ok")),
                    str(wrote)[:300],
                )
                bridge_request(
                    "GET",
                    "/v1/track/drum-pad/triggers",
                    query={"clear": "true"},
                    timeout=10,
                )
                launched = core_client.launch_clip(slot=0, track_index=scratch_idx)
                check(
                    f"launch key-{trigger_key} clip",
                    bool(launched.get("ok")),
                    str(launched)[:300],
                )
                triggered = False
                seen_keys: set[int] = set()
                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline and not triggered:
                    trig = bridge_request(
                        "GET",
                        "/v1/track/drum-pad/triggers",
                        query={"padKey": trigger_key},
                        timeout=10,
                    )
                    for row in trig.get("triggers") or []:
                        seen_keys.add(int(row.get("padKey", -1)))
                    if bool(trig.get("triggered")):
                        triggered = True
                        break
                    await asyncio.sleep(0.03)
                check(
                    f"preset pad at key {trigger_key} triggers on note {trigger_key}",
                    triggered,
                    f"triggered keys: {sorted(seen_keys)}",
                )
                check(
                    f"no other pad triggered for note {trigger_key}",
                    seen_keys <= {trigger_key},
                    f"triggered keys: {sorted(seen_keys)}",
                )

                # ---- 6. structured preset errors ---------------------------
                res, txt = await call(
                    "load_drum_kit_preset",
                    {"track_index": scratch_idx, "preset_name": "Definitely Not A Kit"},
                )
                is_err, data = _tool_json(res, txt)
                check(
                    "unknown preset returns preset_not_found",
                    is_err and data.get("ok") is False and data.get("error") == "preset_not_found",
                    txt[:500],
                )
                res, txt = await call(
                    "load_drum_kit_preset",
                    {"track_index": scratch_idx, "preset_name": "Legend 808"},
                )
                is_err, data = _tool_json(res, txt)
                msg = str(data.get("message", ""))
                check(
                    "ambiguous preset returns ambiguous_preset with candidates",
                    is_err
                    and data.get("ok") is False
                    and data.get("error") == "ambiguous_preset"
                    and "Legend 808" in msg
                    and ("Normal" in msg or "Multi" in msg),
                    txt[:700],
                )
                res, txt = await call(
                    "assign_drum_machine",
                    {"track_index": scratch_idx, "preset": "Legend 606"},
                )
                is_err, data = _tool_json(res, txt)
                check(
                    "assign_drum_machine ambiguous preset returns ambiguous_preset",
                    is_err and data.get("error") == "ambiguous_preset",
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
