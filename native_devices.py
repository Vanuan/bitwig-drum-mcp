"""Discover Bitwig's installed native devices and their UUIDs.

Bitwig's stock device UUIDs are stored in the per-user device index files
(``~/.BitwigStudio/index/*-bitwig-devices.index``). The index serializes each
record as a small binary header followed by the device UUID in reversed byte
order; two layout variants exist (with / without an 8-byte timestamp), so this
module probes the plausible offsets and accepts only UUIDs with version 4.
"""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

DEVICE_EXT = ".bwdevice"
_UUID_OFFSETS = (18, 22, 26, 30, 34)


def _bitwig_config_dir() -> Path:
    env = os.environ.get("BITWIG_CONFIG_DIR")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    for cand in (base / "BitwigStudio", Path.home() / ".BitwigStudio"):
        if cand.is_dir():
            return cand
    return Path.home() / ".BitwigStudio"


def _index_files() -> list[Path]:
    cfg = _bitwig_config_dir()
    files = list((cfg / "index").glob("*-bitwig-devices.index"))
    files.sort(key=lambda p: (p.stat().st_size, p.stat().st_mtime), reverse=True)
    return files


def _parse_index(path: Path) -> dict[str, dict]:
    try:
        data = path.read_bytes()
    except Exception:
        return {}
    out: dict[str, dict] = {}
    for m in re.finditer(rb"([A-Za-z0-9][A-Za-z0-9 .+\-]{0,60})\.bwdevice", data):
        name = m.group(1).decode("utf-8", "replace").strip()
        if not name:
            continue
        s = m.end()
        if s + 48 > len(data):
            continue
        typ = int.from_bytes(data[s : s + 4], "little")
        if typ < 0 or typ > 16:
            continue
        found: str | None = None
        for off in _UUID_OFFSETS:
            if s + off + 16 > len(data):
                continue
            raw = data[s + off : s + off + 16]
            try:
                u = uuid.UUID(bytes=raw[::-1])
            except Exception:
                continue
            if u.version == 4:
                found = str(u)
                break
        if found and name not in out:
            out[name] = {"name": name, "uuid": found, "indexType": typ, "indexFile": path.name}
    return out


def _library_dir() -> Path:
    env = os.environ.get("BITWIG_LIBRARY_DIR")
    if env:
        return Path(env).expanduser()
    return Path("/opt/bitwig-studio/Library/devices")


def list_native_devices(query: str | None = None, limit: int = 500) -> dict:
    """List installed Bitwig native devices with their insertion UUIDs."""
    merged: dict[str, dict] = {}
    for f in _index_files():
        for name, info in _parse_index(f).items():
            merged.setdefault(name, info)
    lib = _library_dir()
    devices = []
    q = (query or "").strip().lower()
    for name in sorted(merged, key=lambda s: s.lower()):
        info = merged[name]
        if q and q not in name.lower():
            continue
        path = lib / f"{name}{DEVICE_EXT}"
        item = {
            "name": info["name"],
            "uuid": info["uuid"],
            "installed": path.is_file(),
            "category": info.get("indexType"),
        }
        if path.is_file():
            item["path"] = str(path)
        devices.append(item)
        if len(devices) >= max(1, int(limit)):
            break
    return {"ok": True, "count": len(devices), "query": query, "devices": devices}


def resolve_native_device(ref: str) -> dict:
    """Resolve a device name (exact, then unique partial) or UUID."""
    ref = (ref or "").strip()
    if not ref:
        raise ValueError("device name or UUID is required")
    try:
        u = uuid.UUID(ref)
        return {"name": "", "uuid": str(u), "resolvedBy": "uuid"}
    except ValueError:
        pass
    merged: dict[str, dict] = {}
    for f in _index_files():
        for name, info in _parse_index(f).items():
            merged.setdefault(name, info)
    lower = ref.lower()
    exact = [i for n, i in merged.items() if n.lower() == lower]
    if len(exact) == 1:
        return {**exact[0], "resolvedBy": "exact"}
    partial = [i for n, i in merged.items() if lower in n.lower()]
    if len(partial) == 1:
        return {**partial[0], "resolvedBy": "partial"}
    if len(partial) > 1:
        raise ValueError(
            f"device '{ref}' is ambiguous: " + ", ".join(sorted(i["name"] for i in partial)[:12])
        )
    raise ValueError(
        f"native device '{ref}' not found. Try querying list_native_devices('{ref}')."
    )
