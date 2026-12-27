"""Unit tests for MCP startup fingerprinting, staleCode detection, and strict args.

No Bitwig connection is required. Temporary ``server.py`` / ``bitwig.py`` files
stand in for the loaded modules so mtimes can be controlled precisely.
"""

import asyncio
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import bitwig  # noqa: E402
import server  # noqa: E402

FAILURES: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"PASS {label}" + (f" :: {detail}" if detail else ""))
    else:
        FAILURES.append(label)
        print(f"FAIL {label} :: {detail}")


def iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def main() -> int:
    original_runtime = bitwig._MCP_SERVER_RUNTIME
    original_core_health = bitwig._core_bridge_health
    try:
        with tempfile.TemporaryDirectory(prefix="bitwig-stale-code-") as td:
            tmp = Path(td)
            server_py = tmp / "server.py"
            bitwig_py = tmp / "bitwig.py"
            server_py.write_text("# server\n", encoding="utf-8")
            bitwig_py.write_text("# bitwig\n", encoding="utf-8")

            started_epoch = time.time() - 60.0
            started_at = iso_utc(started_epoch)
            for p in (server_py, bitwig_py):
                os.utime(p, (started_epoch - 10.0, started_epoch - 10.0))

            bitwig.register_mcp_server_runtime(
                pid=12345,
                started_at=started_at,
                started_at_epoch=started_epoch,
                module_files={"server.py": server_py, "bitwig.py": bitwig_py},
                module_mtimes={
                    "server.py": server_py.stat().st_mtime,
                    "bitwig.py": bitwig_py.stat().st_mtime,
                },
                server_version="test-1.0.0",
                module_hash="abc123def456",
            )
            fresh = bitwig.compute_mcp_server_health()
            check(
                "fresh loaded modules report staleCode=false",
                fresh.get("staleCode") is False
                and fresh.get("staleFiles") == []
                and fresh.get("warning") == ""
                and fresh.get("pid") == 12345
                and fresh.get("startedAt") == started_at
                and fresh.get("serverVersion") == "test-1.0.0",
                str(fresh),
            )

            newer = started_epoch + 5.0
            os.utime(bitwig_py, (newer, newer))
            stale = bitwig.compute_mcp_server_health()
            check(
                "newer bitwig.py mtime flips staleCode=true",
                stale.get("staleCode") is True
                and stale.get("staleFiles") == ["bitwig.py"]
                and stale.get("staleFilePaths") == [str(bitwig_py)],
                str(stale),
            )
            check(
                "stale warning tells the agent to restart the MCP server in Zed",
                "restart" in str(stale.get("warning", "")).lower()
                and "Zed" in str(stale.get("warning", "")),
                str(stale.get("warning")),
            )

            bitwig._core_bridge_health = lambda: {"ok": True, "hostVersion": "test-host"}
            health = bitwig.bridge_health()
            check(
                "bridge_health includes the mcpServer block",
                isinstance(health, dict)
                and health.get("ok") is True
                and health.get("mcpServer", {}).get("staleCode") is True
                and health.get("mcpServer", {}).get("staleFiles") == ["bitwig.py"],
                str(health)[:800],
            )
            tool_payload = json.loads(server.bridge_health())
            check(
                "bridge_health MCP tool exposes mcpServer stale warning",
                tool_payload.get("mcpServer", {}).get("staleCode") is True
                and tool_payload.get("mcpServer", {}).get("staleFiles") == ["bitwig.py"]
                and "Zed" in tool_payload.get("mcpServer", {}).get("warning", ""),
                str(tool_payload)[:800],
            )
    finally:
        bitwig._MCP_SERVER_RUNTIME = original_runtime
        bitwig._core_bridge_health = original_core_health

    # Unknown tool arguments must fail closed with a bad_request validation error.
    async def call_unknown_arg():
        await server.mcp.call_tool(
            "write_drum_pattern", {"slot": 0, "unknown_parameter": 1}
        )

    try:
        asyncio.run(call_unknown_arg())
    except Exception as e:  # noqa: BLE001
        text = str(e)
        check(
            "unknown tool argument is rejected as bad_request",
            "bad_request" in text and "Extra inputs are not permitted" in text,
            text[:500],
        )
    else:
        check(
            "unknown tool argument is rejected as bad_request",
            False,
            "tool call unexpectedly succeeded",
        )

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
