"""Pattern-level and note-level transforms for Clip Launcher pattern clips.

All transforms operate on the exact notes returned by ``bitwig.read_clip_notes``
(canonical micro-timing sidecar when available, otherwise the fine grid read) and
write the result back as a ``.bwmcp`` import, so micro-timing survives and Bitwig
Undo can revert the change. A snapshot is saved automatically before replacement.
"""

from __future__ import annotations

import math
import random

from bitwig_core_mcp.bridge import BridgeError

import bitwig

TRANSFORM_KEYS = {
    "timing_offset_ms",
    "timing_offset_beats",
    "quantize_grid_beats",
    "quantize_strength",
    "swing",
    "swing_grid_beats",
    "velocity_scale",
    "velocity_offset",
    "velocity_gamma",
    "duration_scale",
    "duration_beats",
    "duration_offset_beats",
    "drop",
}

DEFAULT_TRANSFORM = {
    "timing_offset_ms": 0.0,
    "timing_offset_beats": 0.0,
    "quantize_grid_beats": None,
    "quantize_strength": 1.0,
    "swing": 0.0,
    "swing_grid_beats": 0.25,
    "velocity_scale": 1.0,
    "velocity_offset": 0.0,
    "velocity_gamma": 1.0,
    "duration_scale": 1.0,
    "duration_beats": None,
    "duration_offset_beats": 0.0,
    "drop": False,
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _kit_pads(track: dict) -> list[dict]:
    try:
        kit = bitwig.bridge_request(
            "GET", "/v1/kit", query={"trackIndex": track["index"]}, timeout=20
        )
        return kit.get("pads") or []
    except Exception:
        return []


def _validate_transform(tr: dict, where: str) -> dict:
    unknown = sorted(set(tr) - TRANSFORM_KEYS)
    if unknown:
        raise BridgeError(
            f"{where}: unknown transform field(s) {unknown}. Allowed: {sorted(TRANSFORM_KEYS)}",
            400,
            "bad_request",
        )
    out = dict(tr)
    for k in ("timing_offset_ms", "timing_offset_beats", "swing", "velocity_offset",
              "duration_offset_beats"):
        if k in out and out[k] is not None:
            out[k] = float(out[k])
    if "quantize_grid_beats" in out and out["quantize_grid_beats"] not in (None, 0):
        g = float(out["quantize_grid_beats"])
        if g <= 0:
            raise BridgeError(f"{where}.quantize_grid_beats must be > 0 (or 0/null to disable).", 400, "bad_request")
        out["quantize_grid_beats"] = g
    if "quantize_strength" in out and out["quantize_strength"] is not None:
        s = float(out["quantize_strength"])
        if not (0.0 <= s <= 1.0):
            raise BridgeError(f"{where}.quantize_strength must be 0..1.", 400, "bad_request")
        out["quantize_strength"] = s
    for k in ("swing_grid_beats", "velocity_scale", "velocity_gamma", "duration_scale"):
        if k in out and out[k] is not None:
            v = float(out[k])
            if v <= 0:
                raise BridgeError(f"{where}.{k} must be > 0.", 400, "bad_request")
            out[k] = v
    if "duration_beats" in out and out["duration_beats"] is not None:
        d = float(out["duration_beats"])
        if d <= 0:
            raise BridgeError(f"{where}.duration_beats must be > 0.", 400, "bad_request")
        out["duration_beats"] = d
    if "drop" in out:
        out["drop"] = bool(out["drop"])
    return out


def _resolve_per_pad(per_pad: dict | None, pads: list[dict]) -> tuple[dict, dict]:
    resolved: dict[int, dict] = {}
    labels: dict[int, str] = {int(p["key"]): str(p.get("name", "")) for p in pads}
    if not per_pad:
        return resolved, labels
    for ref, tr in per_pad.items():
        if not isinstance(tr, dict):
            raise BridgeError(
                f"per_pad['{ref}'] must be an object of transform fields.", 400, "bad_request"
            )
        s = str(ref).strip()
        key = None
        if s.isdigit():
            key = int(s)
        else:
            exact = [int(p["key"]) for p in pads if str(p.get("name", "")).lower() == s.lower()]
            partial = [int(p["key"]) for p in pads if s.lower() in str(p.get("name", "")).lower()]
            hits = exact or partial
            if len(hits) == 1:
                key = hits[0]
            elif len(hits) > 1:
                raise BridgeError(
                    f"per_pad key '{ref}' is ambiguous: matches pads {hits}.", 400, "ambiguous_pad"
                )
            else:
                raise BridgeError(
                    f"per_pad key '{ref}' is not a pad key or kit pad name. Pads: "
                    + ", ".join(f"{p['key']}:{p.get('name', '')}" for p in pads),
                    404,
                    "pad_not_found",
                )
        if not (0 <= int(key) <= 127):
            raise BridgeError(f"per_pad key '{ref}' must resolve to 0..127.", 400, "bad_request")
        resolved[int(key)] = _validate_transform(tr, f"per_pad['{ref}']")
    return resolved, labels


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = v
    return out


def _apply_transform(note: dict, tf: dict, tempo: float, rng: random.Random,
                     humanize_ms: float, humanize_velocity: float) -> dict:
    key = int(note["key"])
    start = float(note.get("startBeats", 0.0) or 0.0)
    vel = float(note.get("velocity", 0.8) or 0.0)
    dur = float(note.get("durationBeats", 0.25) or 0.25)
    clamped_to_zero = False

    grid = tf.get("quantize_grid_beats")
    if grid not in (None, 0, False):
        grid = float(grid)
        q = _clamp(float(tf.get("quantize_strength", 1.0) if tf.get("quantize_strength") is not None else 1.0), 0.0, 1.0)
        if grid > 0 and q > 0:
            snapped = round(start / grid) * grid
            start = start + (snapped - start) * q

    offset_ms = float(tf.get("timing_offset_ms", 0.0) or 0.0)
    offset_beats = float(tf.get("timing_offset_beats", 0.0) or 0.0)
    start += offset_beats + offset_ms * tempo / 60000.0

    sw = float(tf.get("swing", 0.0) or 0.0)
    if sw:
        swg = float(tf.get("swing_grid_beats", 0.25) or 0.25)
        if swg > 0:
            idx = int(round(start / swg))
            if idx % 2 != 0:
                start += sw * swg

    if humanize_ms:
        start += rng.uniform(-1.0, 1.0) * humanize_ms * tempo / 60000.0
    if start < 0.0:
        clamped_to_zero = True
        start = 0.0

    vel = vel * float(tf.get("velocity_scale", 1.0) if tf.get("velocity_scale") is not None else 1.0)
    vel += float(tf.get("velocity_offset", 0.0) or 0.0)
    vel = _clamp(vel, 0.0, 1.0)
    gamma = float(tf.get("velocity_gamma", 1.0) if tf.get("velocity_gamma") is not None else 1.0)
    if gamma != 1.0 and vel > 0:
        vel = vel ** gamma
    if humanize_velocity:
        vel += rng.uniform(-1.0, 1.0) * humanize_velocity
    vel = _clamp(vel, 0.004, 1.0)

    if tf.get("duration_beats") is not None:
        dur_new = float(tf["duration_beats"])
    else:
        dur_new = dur * float(tf.get("duration_scale", 1.0) if tf.get("duration_scale") is not None else 1.0)
        dur_new += float(tf.get("duration_offset_beats", 0.0) or 0.0)
    dur_new = max(0.001, dur_new)

    out = {
        "key": key,
        "startBeats": round(start, 6),
        "durationBeats": round(dur_new, 6),
        "velocity": round(vel, 6),
        "velocity127": int(max(1, min(127, round(vel * 127.0)))),
        "chance": note.get("chance"),
        "muted": bool(note.get("muted")),
        "channel": int(note.get("channel", 0) or 0),
    }
    if clamped_to_zero:
        out["_clampedToZero"] = True
    return out


def _dedupe(notes: list[dict], eps: float = 1e-6) -> tuple[list[dict], int]:
    notes_sorted = sorted(notes, key=lambda n: (float(n["startBeats"]), int(n["key"])))
    out: list[dict] = []
    dropped = 0
    for n in notes_sorted:
        if (
            out
            and abs(float(out[-1]["startBeats"]) - float(n["startBeats"])) < eps
            and int(out[-1]["key"]) == int(n["key"])
        ):
            dropped += 1
            if float(n["velocity"]) > float(out[-1]["velocity"]):
                out[-1] = n
        else:
            out.append(n)
    return out, dropped


def adjust_drum_pattern(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    *,
    name: str | None = None,
    timing_offset_ms: float = 0.0,
    timing_offset_beats: float = 0.0,
    quantize_grid_beats: float | None = None,
    quantize_strength: float = 1.0,
    swing: float = 0.0,
    swing_grid_beats: float = 0.25,
    humanize_ms: float = 0.0,
    humanize_velocity: float = 0.0,
    velocity_scale: float = 1.0,
    velocity_offset: float = 0.0,
    velocity_gamma: float = 1.0,
    duration_scale: float = 1.0,
    duration_beats: float | None = None,
    duration_offset_beats: float = 0.0,
    per_pad: dict | None = None,
    length_beats: float | None = None,
    seed: int | None = None,
    dry_run: bool = False,
    verify: bool = True,
    max_report: int = 20,
) -> dict:
    """Apply timing/velocity/duration transforms to a pattern clip.

    Order per note: quantize -> timing offset -> swing -> humanize -> velocity ->
    duration. ``timing_offset_ms`` / ``timing_offset_beats`` shift notes;
    ``quantize_grid_beats`` (>0 beats; null/0 disables) with ``quantize_strength``
    (0..1) snaps; ``velocity_scale``/``velocity_offset``/``velocity_gamma`` and
    ``duration_scale``/``duration_beats``/``duration_offset_beats`` adjust
    dynamics and length.

    Swing math: ``swing`` is a fraction of ``swing_grid_beats`` added to notes on
    odd subdivisions (offset = swing * swing_grid_beats beats; default grid
    0.25 = 16ths). For musical 56% 8th swing use ``swing=0.12``,
    ``swing_grid_beats=0.5`` (offbeat 8ths move from 0.5 to 0.56);
    ``swing=0.2, swing_grid_beats=0.25`` moves odd 16ths +0.05 beats.

    ``per_pad`` maps a pad key or kit pad name to an object of the same
    transform fields (e.g. ``{"606 Snare": {"timing_offset_ms": 14,
    "quantize_grid_beats": 0}}``). Setting ``quantize_grid_beats`` to 0/null in a
    per-pad override disables global quantization for that pad. ``dry_run=true``
    returns the plan without writing; otherwise writes via .bwmcp import.
    """
    track, session = bitwig.resolve_track(track_name, track_index)
    tempo = float((session or {}).get("transport", {}).get("tempo", 120.0) or 120.0)
    read = bitwig.read_clip_notes(slot, track_index=track["index"])
    notes = read["notes"]
    clip = read["clip"]
    pads = _kit_pads(track)
    per_pad_resolved, labels = _resolve_per_pad(per_pad, pads)

    base = dict(DEFAULT_TRANSFORM)
    base.update(
        {
            "timing_offset_ms": float(timing_offset_ms or 0.0),
            "timing_offset_beats": float(timing_offset_beats or 0.0),
            "quantize_grid_beats": quantize_grid_beats,
            "quantize_strength": float(quantize_strength if quantize_strength is not None else 1.0),
            "swing": float(swing or 0.0),
            "swing_grid_beats": float(swing_grid_beats or 0.25),
            "velocity_scale": float(velocity_scale if velocity_scale is not None else 1.0),
            "velocity_offset": float(velocity_offset or 0.0),
            "velocity_gamma": float(velocity_gamma if velocity_gamma is not None else 1.0),
            "duration_scale": float(duration_scale if duration_scale is not None else 1.0),
            "duration_beats": duration_beats,
            "duration_offset_beats": float(duration_offset_beats or 0.0),
        }
    )
    base = _validate_transform(base, "adjustment")
    tf_by_key = {k: _merge(base, v) for k, v in per_pad_resolved.items()}

    rng = random.Random(seed) if seed is not None else random.Random()
    new_notes: list[dict] = []
    dropped_transform = 0
    clamped_to_zero = 0
    moved = vel_changed = dur_changed = 0
    total_shift = 0.0
    max_shift = 0.0
    vel_before_sum = vel_after_sum = 0.0
    changes: list[dict] = []

    for n in notes:
        key = int(n["key"])
        tf = tf_by_key.get(key, base)
        if tf.get("drop"):
            dropped_transform += 1
            continue
        orig = {
            "key": key,
            "startBeats": float(n["startBeats"]),
            "velocity": float(n["velocity"]),
            "durationBeats": float(n["durationBeats"]),
        }
        out = _apply_transform(n, tf, tempo, rng, humanize_ms, humanize_velocity)
        if out.pop("_clampedToZero", False):
            clamped_to_zero += 1
        shift = abs(out["startBeats"] - orig["startBeats"])
        if shift > 1e-6:
            moved += 1
            total_shift += shift
            max_shift = max(max_shift, shift)
        if abs(out["velocity"] - orig["velocity"]) > 1e-6:
            vel_changed += 1
        if abs(out["durationBeats"] - orig["durationBeats"]) > 1e-6:
            dur_changed += 1
        vel_before_sum += orig["velocity"]
        vel_after_sum += out["velocity"]
        out["_orig"] = orig
        out["_tf"] = tf
        new_notes.append(out)

    length = float(length_beats) if length_beats is not None else float(clip.get("loopLength") or 4.0)
    if length <= 0:
        raise BridgeError("length_beats must be > 0.", 400, "bad_request")
    len_filtered: list[dict] = []
    dropped_by_length = 0
    for n in new_notes:
        if float(n["startBeats"]) < length - 1e-9:
            len_filtered.append(n)
        else:
            dropped_by_length += 1
    new_notes = len_filtered
    new_notes, deduped = _dedupe(new_notes)

    for n in new_notes:
        orig = n.get("_orig")
        if orig is None:
            continue
        if (
            abs(n["startBeats"] - orig["startBeats"]) > 1e-6
            or abs(n["velocity"] - orig["velocity"]) > 1e-6
            or abs(n["durationBeats"] - orig["durationBeats"]) > 1e-6
            or n["key"] != orig["key"]
        ):
            changes.append(
                {
                    "key": n["key"],
                    "before": orig,
                    "after": {
                        "key": n["key"],
                        "startBeats": n["startBeats"],
                        "velocity": n["velocity"],
                        "durationBeats": n["durationBeats"],
                    },
                }
            )
    changes.sort(
        key=lambda c: abs(float(c["after"]["startBeats"]) - float(c["before"]["startBeats"])),
        reverse=True,
    )

    per_key: dict[str, int] = {}
    for n in new_notes:
        per_key[str(n["key"])] = per_key.get(str(n["key"]), 0) + 1

    boundary_warnings: list[str] = []
    if clamped_to_zero:
        boundary_warnings.append(
            f"{clamped_to_zero} note(s) shifted before beat 0 and were clamped to 0.0 beats."
        )
    if dropped_by_length:
        boundary_warnings.append(
            f"{dropped_by_length} note(s) were dropped because their shifted startBeats >= "
            f"loop length {round(length, 6)} beats; increase length_beats to keep them."
        )
    if deduped:
        boundary_warnings.append(
            f"{deduped} note(s) were collapsed after transform because they landed on the "
            "same key and startBeats."
        )

    payload_notes = []
    for n in new_notes:
        payload_notes.append(
            {
                "key": n["key"],
                "startBeats": n["startBeats"],
                "durationBeats": n["durationBeats"],
                "velocity": n["velocity"],
                "chance": n.get("chance"),
                "muted": n.get("muted"),
                "channel": n.get("channel", 0),
            }
        )

    summary = {
        "ok": True,
        "track": {"index": track["index"], "name": track["name"]},
        "slot": int(slot),
        "tempo": round(tempo, 3),
        "dryRun": bool(dry_run),
        "written": False,
        "notesRead": len(notes),
        "notesWritten": len(payload_notes),
        "gridNoteCount": read.get("gridNoteCount"),
        "noteSource": read.get("source"),
        "clipNameBefore": clip.get("name"),
        "clipNameAfter": None,
        "lengthBeats": round(length, 6),
        "dropped": dropped_transform + dropped_by_length,
        "droppedByDropFlag": dropped_transform,
        "droppedByLength": dropped_by_length,
        "clampedToZero": clamped_to_zero,
        "deduped": deduped,
        "warnings": list(boundary_warnings),
        "movedNotes": moved,
        "meanAbsShiftBeats": round(total_shift / moved, 6) if moved else 0.0,
        "meanAbsShiftMs": round((total_shift / moved) * 60000.0 / tempo, 3) if moved else 0.0,
        "maxAbsShiftBeats": round(max_shift, 6),
        "velocityChangedNotes": vel_changed,
        "velocityMeanBefore": round(vel_before_sum / len(notes), 4) if notes else 0.0,
        "velocityMeanAfter": round(vel_after_sum / len(new_notes), 4) if new_notes else 0.0,
        "durationChangedNotes": dur_changed,
        "perKey": per_key,
        "perPadOverrides": {
            str(k): {"key": k, "name": labels.get(k, ""), "transform": v}
            for k, v in per_pad_resolved.items()
        },
        "changes": changes[: max(0, int(max_report))],
        "changesTotal": len(changes),
    }
    if read.get("warning"):
        summary["readWarning"] = read["warning"]

    if dry_run:
        return summary
    if not payload_notes:
        raise BridgeError("Transform produced no notes; aborting write.", 400, "empty_pattern")

    res = bitwig.import_notes_clip(
        track,
        int(slot),
        payload_notes,
        name=name or clip.get("name"),
        length_beats=length,
        overwrite=True,
        take_snapshot=True,
        verify=verify,
        session=session,
    )
    summary.update(
        {
            "written": True,
            "clipNameAfter": res.get("clipName"),
            "file": res.get("file"),
            "snapshotId": res.get("snapshotId"),
            "settled": res.get("settled"),
            "verified": res.get("verified"),
            "warnings": [*summary.get("warnings", []), *(res.get("warnings") or [])],
            "readback": res.get("readback"),
            "bitwigUndo": res.get("bitwigUndo"),
        }
    )
    return summary


def _match_spec(m: dict, pads: list[dict], where: str) -> tuple[int, float, float]:
    key = None
    if m.get("key") is not None:
        key = int(m["key"])
    elif m.get("pitch") is not None:
        key = int(m["pitch"])
    elif m.get("pad_key") is not None:
        key = int(m["pad_key"])
    elif m.get("pad_name") is not None or m.get("pad") is not None:
        name = str(m.get("pad_name", m.get("pad")))
        hits = [int(p["key"]) for p in pads if str(p.get("name", "")).lower() == name.lower()]
        if not hits:
            hits = [int(p["key"]) for p in pads if name.lower() in str(p.get("name", "")).lower()]
        if len(hits) != 1:
            raise BridgeError(f"{where}: pad '{name}' matched {len(hits)} pads.", 404, "pad_not_found")
        key = hits[0]
    if key is None:
        raise BridgeError(f"{where}: key or pad_name is required for matching.", 400, "bad_request")
    if not (0 <= key <= 127):
        raise BridgeError(f"{where}: key must be 0..127.", 400, "bad_request")
    at = None
    for k in ("startBeats", "atBeats", "at_beats", "beat", "beats"):
        if m.get(k) is not None:
            at = float(m[k])
            break
    if at is None:
        raise BridgeError(f"{where}: startBeats/atBeats is required for matching.", 400, "bad_request")
    tol = float(m.get("toleranceBeats", m.get("tolerance_beats", 0.02)) or 0.02)
    if tol < 0:
        raise BridgeError(f"{where}: toleranceBeats must be >= 0.", 400, "bad_request")
    return key, at, tol


def _find_matches(notes: list[dict], key: int, at: float, tol: float) -> list[int]:
    return [
        i
        for i, n in enumerate(notes)
        if n is not None
        and int(n["key"]) == key
        and abs(float(n["startBeats"]) - at) <= tol + 1e-9
    ]


def _set_value(field: str, value, where: str):
    if field in ("startBeats", "newStartBeats", "new_start_beats"):
        v = float(value)
        if v < 0:
            raise BridgeError(f"{where}: startBeats must be >= 0.", 400, "bad_request")
        return "startBeats", v
    if field in ("durationBeats", "newDurationBeats", "new_duration_beats", "duration"):
        v = float(value)
        if v <= 0:
            raise BridgeError(f"{where}: durationBeats must be > 0.", 400, "bad_request")
        return "durationBeats", v
    if field in ("velocity", "newVelocity", "new_velocity"):
        v = float(value)
        if v > 1.0:
            v = v / 127.0
        return "velocity", _clamp(v, 0.0, 1.0)
    if field in ("key", "newKey", "new_key", "pitch"):
        v = int(value)
        if not (0 <= v <= 127):
            raise BridgeError(f"{where}: key must be 0..127.", 400, "bad_request")
        return "key", v
    if field in ("chance", "newChance", "new_chance"):
        return "chance", _clamp(float(value), 0.0, 1.0)
    if field in ("muted", "newMuted", "new_muted"):
        return "muted", bool(value)
    raise BridgeError(f"{where}: unknown set field '{field}'.", 400, "bad_request")


def edit_clip_notes(
    slot: int,
    track_name: str | None = None,
    track_index: int | None = None,
    *,
    edits: list[dict] | None = None,
    add_notes: list[dict] | None = None,
    delete_notes: list[dict] | None = None,
    name: str | None = None,
    length_beats: float | None = None,
    dry_run: bool = False,
    verify: bool = True,
    max_report: int = 20,
) -> dict:
    """Fine-grained note edits: move/set/delete matched notes and add notes.

    ``edits`` entries either use ``{"match": {...}, "set": {...}, "delete": false}``
    or the flat form (``key``/``pad_name`` + ``startBeats`` + ``toleranceBeats``
    for matching, ``newStartBeats``/``newVelocity``/``newDurationBeats``/``newKey``
    for setting). ``add_notes`` entries use key/pitch + startBeats + optional
    velocity/durationBeats. ``delete_notes`` entries are match objects.
    """
    track, session = bitwig.resolve_track(track_name, track_index)
    read = bitwig.read_clip_notes(slot, track_index=track["index"])
    clip = read["clip"]
    pads = _kit_pads(track)
    notes: list[dict] = [
        {
            "key": int(n["key"]),
            "startBeats": float(n["startBeats"]),
            "durationBeats": float(n.get("durationBeats", 0.25) or 0.25),
            "velocity": float(n.get("velocity", 0.8) or 0.8),
            "chance": n.get("chance"),
            "muted": bool(n.get("muted")),
            "channel": int(n.get("channel", 0) or 0),
        }
        for n in read["notes"]
    ]
    edits_applied = 0
    deleted = 0
    added = 0
    changes: list[dict] = []
    edit_log: list[dict] = []

    def apply_edits(items: list[dict] | None, label: str) -> None:
        nonlocal edits_applied, deleted
        for i, edit in enumerate(items or []):
            where = f"{label}[{i}]"
            if not isinstance(edit, dict):
                raise BridgeError(f"{where} must be an object.", 400, "bad_request")
            match = edit.get("match") if isinstance(edit.get("match"), dict) else edit
            key, at, tol = _match_spec(match, pads, where)
            idxs = _find_matches(notes, key, at, tol)
            if not idxs:
                raise BridgeError(
                    f"{where}: no note matches key {key} at {at} beats (±{tol}).",
                    404,
                    "note_not_found",
                )
            all_matches = bool(edit.get("allMatches", edit.get("all_matches", False)))
            if len(idxs) > 1 and not all_matches and "delete" not in edit and label == "edits":
                raise BridgeError(
                    f"{where}: {len(idxs)} notes match key {key} at {at}±{tol}; "
                    "tighten tolerance or pass allMatches=true.",
                    409,
                    "ambiguous_note",
                )
            delete_flag = bool(edit.get("delete", label == "delete_notes"))
            set_dict = edit.get("set") if isinstance(edit.get("set"), dict) else None
            set_fields: list[tuple[str, object]] = []
            if set_dict is not None:
                for k, v in set_dict.items():
                    set_fields.append(_set_value(k, v, f"{where}.set"))
            elif not delete_flag:
                flat_keys = (
                    "newStartBeats", "new_start_beats", "newVelocity", "new_velocity",
                    "newDurationBeats", "new_duration_beats", "newKey", "new_key",
                    "newChance", "new_chance", "newMuted", "new_muted",
                )
                for k in flat_keys:
                    if k in edit:
                        set_fields.append(_set_value(k, edit[k], where))
            for idx in sorted(idxs, reverse=True):
                before = dict(notes[idx])
                if delete_flag:
                    changes.append({"op": "delete", "before": before})
                    notes[idx] = None
                    deleted += 1
                else:
                    target = dict(notes[idx])
                    for field, val in set_fields:
                        if field == "startBeats":
                            target["startBeats"] = round(float(val), 6)
                        elif field == "durationBeats":
                            target["durationBeats"] = round(float(val), 6)
                        elif field == "velocity":
                            target["velocity"] = round(float(val), 6)
                        elif field == "key":
                            target["key"] = int(val)
                        else:
                            target[field] = val
                    target["startBeats"] = max(0.0, float(target["startBeats"]))
                    target["durationBeats"] = max(0.001, float(target["durationBeats"]))
                    target["velocity"] = _clamp(float(target["velocity"]), 0.004, 1.0)
                    notes[idx] = target
                    changes.append({"op": "edit", "before": before, "after": dict(target)})
                edits_applied += 1
            edit_log.append({"where": where, "matched": len(idxs), "key": key, "atBeats": at})

    apply_edits(edits, "edits")
    apply_edits(delete_notes, "delete_notes")
    notes = [n for n in notes if n is not None]

    for i, add in enumerate(add_notes or []):
        where = f"add_notes[{i}]"
        if not isinstance(add, dict):
            raise BridgeError(f"{where} must be an object.", 400, "bad_request")
        key = add.get("key", add.get("pitch"))
        if key is None:
            raise BridgeError(f"{where}: key/pitch is required.", 400, "bad_request")
        key = int(key)
        if not (0 <= key <= 127):
            raise BridgeError(f"{where}: key must be 0..127.", 400, "bad_request")
        start = float(add.get("startBeats", add.get("start", 0.0)) or 0.0)
        if start < 0:
            raise BridgeError(f"{where}: startBeats must be >= 0.", 400, "bad_request")
        dur = float(add.get("durationBeats", add.get("duration", 0.25)) or 0.25)
        if dur <= 0:
            raise BridgeError(f"{where}: durationBeats must be > 0.", 400, "bad_request")
        vel = float(add.get("velocity", 0.8) if add.get("velocity") is not None else 0.8)
        if vel > 1.0:
            vel = vel / 127.0
        vel = _clamp(vel, 0.004, 1.0)
        note = {
            "key": key,
            "startBeats": round(start, 6),
            "durationBeats": round(dur, 6),
            "velocity": round(vel, 6),
            "chance": add.get("chance"),
            "muted": bool(add.get("muted", False)),
            "channel": int(add.get("channel", 0) or 0),
        }
        notes.append(note)
        added += 1
        changes.append({"op": "add", "after": dict(note)})

    notes = sorted(notes, key=lambda n: (n["startBeats"], n["key"]))
    length = float(length_beats) if length_beats is not None else float(clip.get("loopLength") or 4.0)
    if length <= 0:
        raise BridgeError("length_beats must be > 0.", 400, "bad_request")
    dropped_by_length = 0
    kept = []
    for n in notes:
        if float(n["startBeats"]) < length - 1e-9:
            kept.append(n)
        else:
            dropped_by_length += 1
    notes = kept
    notes, deduped = _dedupe(notes)

    edit_warnings: list[str] = []
    if dropped_by_length:
        edit_warnings.append(
            f"{dropped_by_length} note(s) were dropped because their startBeats >= "
            f"loop length {round(length, 6)} beats; increase length_beats or edit the note "
            "start earlier to keep them."
        )
    if deduped:
        edit_warnings.append(
            f"{deduped} note(s) were collapsed because they landed on the same key and startBeats."
        )

    per_key: dict[str, int] = {}
    for n in notes:
        per_key[str(n["key"])] = per_key.get(str(n["key"]), 0) + 1

    summary = {
        "ok": True,
        "track": {"index": track["index"], "name": track["name"]},
        "slot": int(slot),
        "tempo": round(float((session or {}).get("transport", {}).get("tempo", 120.0) or 120.0), 3),
        "dryRun": bool(dry_run),
        "written": False,
        "notesRead": len(read["notes"]),
        "notesWritten": len(notes),
        "noteSource": read.get("source"),
        "clipNameBefore": clip.get("name"),
        "clipNameAfter": None,
        "lengthBeats": round(length, 6),
        "edited": edits_applied,
        "deleted": deleted,
        "added": added,
        "droppedByLength": dropped_by_length,
        "deduped": deduped,
        "warnings": list(edit_warnings),
        "perKey": per_key,
        "editLog": edit_log,
        "changes": changes[: max(0, int(max_report))],
        "changesTotal": len(changes),
    }
    if read.get("warning"):
        summary["readWarning"] = read["warning"]
    if dry_run:
        return summary
    if not notes:
        raise BridgeError("Edit produced no notes; aborting write.", 400, "empty_pattern")
    res = bitwig.import_notes_clip(
        track,
        int(slot),
        notes,
        name=name or clip.get("name"),
        length_beats=length,
        overwrite=True,
        take_snapshot=True,
        verify=verify,
        session=session,
    )
    summary.update(
        {
            "written": True,
            "clipNameAfter": res.get("clipName"),
            "file": res.get("file"),
            "snapshotId": res.get("snapshotId"),
            "settled": res.get("settled"),
            "verified": res.get("verified"),
            "warnings": [*summary.get("warnings", []), *(res.get("warnings") or [])],
            "readback": res.get("readback"),
            "bitwigUndo": res.get("bitwigUndo"),
        }
    )
    return summary
