#!/usr/bin/env python3
"""Replay drum-mcp/fixtures/tools/*.json against the drum-mcp MCP server over stdio.

This is a lightweight local conformance runner for the fixture format used in
this repository. It supports expected JSON or exact text outputs, ignored
volatile paths, expected errors, write fixtures, and cleanup calls.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "run.sh"
DEFAULT_FIXTURES = ROOT / "fixtures" / "tools"


def _compare(actual, expected, ignore_paths: set[str], path: str = "") -> list[str]:
    if path in ignore_paths:
        return []
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path or '<root>'}: expected object, got {type(actual).__name__}"]
        diffs: list[str] = []
        for key in expected:
            child = f"{path}.{key}" if path else key
            if key not in actual:
                diffs.append(f"{child}: missing")
            else:
                diffs.extend(_compare(actual[key], expected[key], ignore_paths, child))
        for key in actual:
            if key not in expected:
                child = f"{path}.{key}" if path else key
                diffs.append(f"{child}: unexpected")
        return diffs
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return [f"{path or '<root>'}: expected list, got {type(actual).__name__}"]
        if len(actual) != len(expected):
            return [f"{path or '<root>'}: expected {len(expected)} items, got {len(actual)}"]
        diffs = []
        for i, (a, e) in enumerate(zip(actual, expected)):
            diffs.extend(_compare(a, e, ignore_paths, f"{path}[{i}]"))
        return diffs
    if actual != expected:
        return [f"{path or '<root>'}: expected {expected!r}, got {actual!r}"]
    return []


def _normalize_text(text: str, patterns: list[str]) -> str:
    for pattern in patterns:
        text = re.sub(pattern, "<ignored>", text)
    return text


def _json_from_error_text(text: str):
    start = text.find("{")
    if start < 0:
        return None
    try:
        return json.loads(text[start:])
    except json.JSONDecodeError:
        return None


async def run(fixtures_dir: Path, result_path: Path | None, include_writes: bool,
              repository: str | None = None, commit: str | None = None):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=str(SERVER),
        args=[],
        env={**os.environ},
        cwd=str(ROOT),
    )
    fixture_files = sorted(fixtures_dir.glob("*.json"))
    results: list[dict] = []
    declared: dict = {}
    server_meta: dict = {}
    levels = ["declared"]

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            tool_names = {t.name for t in tools.tools}

            async def call(name: str, args: dict):
                res = await session.call_tool(name, args)
                text = res.content[0].text if res.content else ""
                return res, text

            # Discover declared capabilities/status even if fixtures omit them.
            res, txt = await call("capabilities", {})
            if not res.isError:
                try:
                    declared = json.loads(txt).get("data", {})
                except json.JSONDecodeError:
                    declared = {}
            res, txt = await call("server_status", {})
            if not res.isError:
                try:
                    status = json.loads(txt).get("data", {})
                    server_meta = {
                        "bitwigVersion": status.get("hostVersion"),
                        "apiVersion": status.get("apiVersion"),
                    }
                except json.JSONDecodeError:
                    pass

            for path in fixture_files:
                fixture = json.loads(path.read_text(encoding="utf-8"))
                tool = fixture.get("tool")
                args = fixture.get("input", {})
                fixture_id = fixture.get("case") or path.stem
                capability = (fixture.get("capabilities") or [None])[0]
                is_write = bool(fixture.get("write"))
                entry = {
                    "id": fixture_id,
                    "tool": tool,
                    "capability": capability,
                    "status": "pass",
                    "message": None,
                }

                if is_write and not include_writes:
                    entry["status"] = "skip"
                    entry["message"] = "write fixture skipped (use --include-writes)"
                    results.append(entry)
                    continue
                if tool not in tool_names:
                    entry["status"] = "fail"
                    entry["message"] = f"tool {tool!r} not found in tools/list"
                    results.append(entry)
                    continue

                try:
                    res, text = await call(tool, args)
                    expect_error = bool(fixture.get("expect_error"))
                    ignore = set(fixture.get("ignore_paths") or [])

                    if expect_error:
                        if not res.isError:
                            entry["status"] = "fail"
                            entry["message"] = "expected error, got success"
                        else:
                            needle = fixture.get("expected_error_contains")
                            expected = fixture.get("expected_output")
                            msg = None
                            if needle and needle not in text:
                                msg = f"error text missing {needle!r}"
                            elif isinstance(expected, dict):
                                parsed = _json_from_error_text(text)
                                if parsed is None:
                                    msg = "could not parse JSON error envelope"
                                else:
                                    diffs = _compare(parsed, expected, ignore)
                                    if diffs:
                                        msg = "; ".join(diffs[:5])
                            if msg:
                                entry["status"] = "fail"
                                entry["message"] = msg
                    else:
                        expected = fixture.get("expected_output")
                        if isinstance(expected, dict):
                            try:
                                actual = json.loads(text)
                            except json.JSONDecodeError as e:
                                entry["status"] = "fail"
                                entry["message"] = f"output was not JSON: {e}"
                            else:
                                diffs = _compare(actual, expected, ignore)
                                if diffs:
                                    entry["status"] = "fail"
                                    entry["message"] = "; ".join(diffs[:5])
                        elif isinstance(expected, str):
                            text_patterns = fixture.get("ignore_text_patterns") or []
                            if _normalize_text(text, text_patterns) != _normalize_text(expected, text_patterns):
                                entry["status"] = "fail"
                                entry["message"] = (
                                    f"text mismatch: expected {len(expected)} chars, got {len(text)}"
                                )
                        elif expected is not None:
                            entry["status"] = "fail"
                            entry["message"] = f"unsupported expected_output type {type(expected).__name__}"
                except Exception as e:
                    entry["status"] = "error"
                    entry["message"] = f"{type(e).__name__}: {e}"

                # Cleanup runs even when the fixture failed, except if MCP itself died.
                for cleanup in fixture.get("cleanup") or []:
                    try:
                        await call(cleanup["tool"], cleanup.get("input", {}))
                    except Exception as e:
                        entry["status"] = "error"
                        entry["message"] = (entry["message"] or "") + f"; cleanup failed: {e}"

                results.append(entry)

    summary = {
        "pass": sum(1 for r in results if r["status"] == "pass"),
        "fail": sum(1 for r in results if r["status"] == "fail"),
        "skip": sum(1 for r in results if r["status"] == "skip"),
        "error": sum(1 for r in results if r["status"] == "error"),
    }
    record = {
        "suite": {
            "core": "bitwig-mcp-core/v0",
            "profiles": declared.get("profiles", []),
            "extensions": declared.get("extensions", []),
        },
        "server": {
            "name": declared.get("server", {}).get("name", "drumsmcp"),
            "version": declared.get("server", {}).get("version"),
            "repository": repository,
            "commit": commit,
            "transport": "stdio",
            **server_meta,
            "os": platform.platform(),
        },
        "evaluatedAt": datetime.now(timezone.utc).date().isoformat(),
        "method": "fixture-suite",
        "declared": {
            "capabilities": declared.get("capabilities", []),
            "profiles": declared.get("profiles", []),
            "extensions": declared.get("extensions", []),
        },
        "adapter": None,
        "results": {
            "fixtures": results,
            "levels": levels,
            "summary": summary,
        },
        "notes": [
            "clip-notes is implemented via the generic /v1/clip/grid endpoints; live write/readback was verified on the Drum Machine track. The baseline session has no non-drum MIDI instrument track for a separate non-drum live proof.",
            "scenes and generic devices are implemented via bridge 1.2.0 (/v1/scene, /v1/devices, /v1/device/param); this fixture suite covers the Drum Machine profile and the 16-tool fixture set.",
        ],
    }

    if result_path:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    for r in results:
        print(f"{r['status'].upper():5} {r['tool']:<28} {r['id']}" + (f" :: {r['message']}" if r.get("message") else ""))
    failed = [r for r in results if r["status"] in ("fail", "error")]
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--result", type=Path, default=None)
    parser.add_argument("--include-writes", action="store_true")
    parser.add_argument("--repository", default=None)
    parser.add_argument("--commit", default=None)
    args = parser.parse_args()
    return asyncio.run(
        run(args.fixtures, args.result, args.include_writes, args.repository, args.commit)
    )


if __name__ == "__main__":
    sys.exit(main())
