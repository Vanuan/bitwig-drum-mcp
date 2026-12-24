#!/usr/bin/env python3
"""Small helper for tuning track 20's Polymer via the 1.21.0 bridge."""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request

BASE = "http://127.0.0.1:8182"


def _req(method: str, path: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=30) as fh:
        return json.load(fh)


def set_param(page: int, value: float, name: str | None = None, index: int | None = None,
              track: int = 20, device: int = 0):
    body = {"trackIndex": track, "deviceIndex": device, "pageIndex": page, "value": value}
    if name is not None:
        body["paramName"] = name
    if index is not None:
        body["paramIndex"] = index
    res = _req("POST", "/v1/device/param", body)
    print(f"  set page{page} {res.get('paramName')} -> {res.get('displayed')} (verified={res.get('verified')})")
    return res


def assign_mod(source: int, amount: float, key: str, track: int = 20, device: int = 0, apply: bool = True):
    body = {"trackIndex": track, "deviceIndex": device, "sourceIndex": source,
            "parameterKey": key, "amount": amount, "apply": apply}
    res = _req("POST", "/v1/5.2/device/modulation", body)
    created = res.get("created") or {}
    print(f"  mod src{source} -> {key}: amount={amount} created amount={created.get('amount')} raw={created.get('rawAmount')} verified={res.get('verified')}")
    return res


def get_state(track: int = 20, device: int = 0):
    res = _req("GET", f"/v1/5.2/device/modulation?trackIndex={track}&deviceIndex={device}")
    out = {}
    for p in res.get("parameters", []):
        k = p.get("key") or p.get("label")
        if k:
            out[p.get("path", "").split("device_contents/")[-1]] = p.get("value")
    maps = []
    for s in res.get("sources", []):
        for m in s.get("mappings", []):
            maps.append((s["index"], s["shortName"], m["targetPath"], m["rawAmount"]))
    return out, maps


if __name__ == "__main__":
    # CLI: helper.py set <page> <value> <name|index=...> ; helper.py mod <source> <amount> <key>
    if len(sys.argv) >= 2 and sys.argv[1] == "state":
        vals, maps = get_state()
        for k, v in vals.items():
            if any(t in k for t in ("CUTOFF", "SUSTAIN", "DECAY", "ATTACK", "RESONANCE", "PW", "HIGH")):
                print(f"{k:28s} {v}")
        print("mappings:")
        for m in maps:
            print("  ", m)
