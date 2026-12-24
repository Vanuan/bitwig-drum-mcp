#!/usr/bin/env python3
"""Capture a single Drum Machine pad note through Bitwig via pw-record.

Writes a temp 1-note clip into an empty clip slot, solos the track, records
the default sink monitor for a few seconds while launching the clip, then
cleans up (deletes the temp clip, restores solo/transport/position).

Usage:
  capture_pad_note.py --pad-key 57 --out /tmp/cap_pad57.npy
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np


BASE = "http://127.0.0.1:8182"


def api(method: str, path: str, body=None, query=None, timeout: int = 30):
    url = BASE + path
    if query:
        url += "?" + urllib.parse.urlencode(query)
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {}


def default_sink() -> str:
    info = subprocess.check_output(["pactl", "info"], text=True)
    for line in info.splitlines():
        if line.startswith("Default Sink:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit("no default sink")


def capture(
    pad_key: int,
    track_index: int = 0,
    slot: int = 2,
    dur_beats: float = 0.25,
    velocity: float = 1.0,
    wait: float = 4.0,
    preroll: float = 0.3,
    sample_rate: int = 48000,
):
    sink = default_sink()
    st, health = api("GET", "/v1/health")
    orig_pos = float((health.get("transport") or {}).get("positionBeats") or 0.0)

    # Disarm arranger record if enabled to avoid stray clips.
    proc = None
    try:
        api("POST", "/v1/transport", {"action": "stop"})
        api("POST", "/v1/transport", {"action": "returnToArrangement", "trackIndex": track_index})
        api("POST", "/v1/track/state", {"trackIndex": track_index, "solo": True, "mute": False})

        st, r = api(
            "POST",
            "/v1/clip/grid",
            {
                "trackIndex": track_index,
                "slot": slot,
                "overwrite": True,
                "mode": "replace",
                "stepSize": 1 / 256.0,
                "lengthBeats": 4,
                "name": "native-audition",
                "notes": [
                    {
                        "x": 0,
                        "y": int(pad_key),
                        "velocity": float(velocity),
                        "duration": float(dur_beats),
                        "channel": 0,
                    }
                ],
            },
        )
        if st >= 400 or not r.get("ok"):
            raise RuntimeError(f"write clip failed: {st} {r}")

        cmd = [
            "pw-record",
            "--target",
            sink,
            "-P",
            "stream.capture.sink=true",
            "--rate",
            str(sample_rate),
            "--channels",
            "2",
            "--format",
            "f32",
            "--raw",
            "-",
        ]
        proc = subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        chunks: list[bytes] = []
        lock = threading.Lock()

        def read_loop():
            while True:
                b = proc.stdout.read(8192)
                if not b:
                    break
                with lock:
                    chunks.append(b)

        threading.Thread(target=read_loop, daemon=True).start()
        time.sleep(preroll)
        st, r = api(
            "POST",
            "/v1/transport",
            {"action": "launchClip", "trackIndex": track_index, "slot": slot},
        )
        if st >= 400:
            raise RuntimeError(f"launchClip failed: {st} {r}")
        time.sleep(wait)
        api("POST", "/v1/transport", {"action": "stop"})
        api("POST", "/v1/transport", {"action": "returnToArrangement", "trackIndex": track_index})
        time.sleep(0.2)
        proc.terminate()
        time.sleep(0.2)
        with lock:
            raw = b"".join(chunks)
        x = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
        return x.astype(np.float32)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
        api("DELETE", "/v1/clip", query={"trackIndex": track_index, "slot": slot})
        api("POST", "/v1/track/state", {"trackIndex": track_index, "solo": False})
        api("POST", "/v1/transport", {"action": "stop"})
        api("POST", "/v1/transport", {"action": "setPosition", "beats": orig_pos})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pad-key", type=int, required=True)
    ap.add_argument("--out", required=True, help="output .npy (stereo float32) or .wav")
    ap.add_argument("--track-index", type=int, default=0)
    ap.add_argument("--slot", type=int, default=2)
    ap.add_argument("--dur-beats", type=float, default=0.25)
    ap.add_argument("--velocity", type=float, default=1.0)
    ap.add_argument("--wait", type=float, default=4.0)
    args = ap.parse_args()

    x = capture(
        args.pad_key,
        track_index=args.track_index,
        slot=args.slot,
        dur_beats=args.dur_beats,
        velocity=args.velocity,
        wait=args.wait,
    )
    if args.out.lower().endswith(".wav"):
        import soundfile as sf

        sf.write(args.out, x, 48000, subtype="FLOAT")
    else:
        np.save(args.out, x)
    print(f"captured {x.shape[0]} frames ({x.shape[0]/48000:.3f}s), peak={float(np.abs(x).max()):.4f} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
