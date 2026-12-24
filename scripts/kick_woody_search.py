#!/usr/bin/env python3
"""Woody-thump kick search (broaden beyond Kicks/).

Scans local Bitwig/user sample folders for dry organic low thumps:
  * cajon / box / crashbox / wood knocks
  * hand/world low percussion (djembe, conga, tumba, quinto, bongo, timbale,
    bodhran/frame-drum, surdo) and muted hand hits
  * organic thumps (vocal-drum kick, knock, stomp, thump, woodblock)
  * low muted/brushed/felt toms
  * dry acoustic kicks (excluding 808/909/electronic and sub drops)

Scoring targets come from Step 1 kick forensics on 2 Drums.mp3
(kick-snare-forensics.json) with woody-thump priorities: match f0 and the
sub(<60) vs low+punch ratio, penalise excess <60 Hz boom and long ringing
tails, reward a soft rounded attack (penalise 2-5 kHz beater click) and a
short dry ~60-120 ms -20 dB decay.

Top finalists get light natural shaping only: varispeed pitch -2..+5 st
(favouring 0..+4), gentle sub HPF 45-75 Hz, optional gentle LPF 1-2.5 kHz,
smooth exponential tail damping to the target dry decay. All filters use the
click-safe ramp-in helper; finalized samples get edge fades to zero.

Writes top 3 shaped candidates to <samples>/acoustic-kick-cand-{1,2,3}.wav
(48 kHz mono PCM_24), copies #1 to acoustic-kick.wav, and reports the top 5.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import acoustic_drum_match as adm  # noqa: E402
import kick_snare_forensics as ksf  # noqa: E402
import synth_drum_match as sdm  # noqa: E402

SR = adm.SR
REF_GRID_MS = list(range(0, 181, 10))

# Tokens that mark electronic/drum-machine material (we exclude for the
# "dry organic thump" search). adm.TIER3_TOKENS already covers 808/909 etc.
ELECTRONIC_NAME_TOKENS = (
    "edm",
    "dnb",
    "ele",
    "fh",
    "th2",
    "808",
    "909",
    "707",
    "606",
    "505",
    "sub",
    "drop",
    "synth",
    "wobble",
)
SKIP_PATH_TOKENS = (
    "evolving sounds and sequences",
    "recordings",
    "/projects/",
    "samples/drumsmcp",
)
SKIP_NAME_TOKENS = (
    "loop",
    "phrase",
    "flam",
    "doublehit",
    "ridecrash",
    "ridcrsh",
)

HPF_CHOICES = [None, 45.0, 55.0, 65.0, 75.0]
LPF_CHOICES = [None, 1000.0, 1400.0, 1800.0, 2500.0]
DAMP_TARGETS = [0.06, 0.08, 0.10, 0.11]
PITCH_MIN, PITCH_MAX = -2, 5


def _bucket_of(rel: str) -> str | None:
    s = rel.lower().replace("\\", "/")
    n = os.path.basename(s)
    if any(tok in n for tok in SKIP_NAME_TOKENS):
        return None
    if any(tok in s for tok in SKIP_PATH_TOKENS):
        return None
    # electronic / drum-machine folders and 808/909 etc
    if adm._tier_of(rel) == 3:
        return None
    if any(tok in n for tok in ELECTRONIC_NAME_TOKENS):
        return None
    # Bitwig drum-machine kits are produced/synthetic; exclude them from the
    # acoustic search, except the EAR Gothenburg recorded kits and explicit
    # organic percussion knocks.
    if "bitwig drum machines" in s and "ear gothenburg" not in s:
        if "kick" in n or "tom " in n:
            return None
        if not any(k in n for k in ("knock", "thump", "percussion", "stomp")):
            return None

    # cajon / box / wooden box
    if "crashbox" in s or "cajon" in s:
        return "cajon_box"
    # vocal-drum kick = mouth thump
    if "vocal drum" in s:
        if "kick" in n or "kick" in s.split("/")[-2]:
            return "organic_thump"
        return None
    # hand/world low percussion
    if any(
        k in s
        for k in (
            "djembe",
            "tumba",
            "conga",
            "quinto",
            "bongo",
            "timbale",
            "bodhran",
            "frame drum",
            "surdo",
        )
    ):
        return "hand_world"
    # wood / knock / thump / stomp / foley / vocal thump
    if any(
        k in s
        for k in (
            "woodblock",
            "knock",
            "thump",
            "stomp",
            "footstomp",
            "foley",
            "impact",
            "thud",
            "table",
            "body knock",
            "guitar body",
        )
    ):
        return "organic_thump"
    # low muted / brushed / felt toms
    if "/toms/" in s or "/tom/" in s or n.startswith("tom ") or n.startswith("tom_"):
        if any(k in n for k in (" hi", "high", " mid", "_hi", "_mid")):
            if not any(k in n for k in ("floor", "low", "l1", "l2")):
                return None
        return "low_toms"
    # acoustic / dry kicks
    if ("kick" in s or "bass drum" in s) and "vocal drum" not in s:
        if "snare" in s or "rim" in s:
            return None
        return "acoustic_kicks"
    return None


def scan_buckets(roots: list[str] | None = None) -> dict[str, list[adm.Candidate]]:
    roots = roots or adm.SCAN_ROOTS
    buckets: dict[str, list[adm.Candidate]] = {
        b: [] for b in ("cajon_box", "hand_world", "organic_thump", "low_toms", "acoustic_kicks")
    }
    seen: set[str] = set()
    for root_raw in roots:
        root = os.path.expanduser(root_raw)
        if not os.path.isdir(root):
            continue
        for dp, dn, fn in os.walk(root):
            low_dp = dp.lower().replace("\\", "/")
            if any(x in low_dp for x in adm.EXCLUDE_SUBSTRINGS) or any(x in low_dp for x in SKIP_PATH_TOKENS):
                dn[:] = []
                continue
            for f in fn:
                if not f.lower().endswith(adm.AUDIO_EXTS):
                    continue
                p = os.path.realpath(os.path.join(dp, f))
                if p in seen:
                    continue
                rel = os.path.relpath(p, root)
                b = _bucket_of(rel)
                if not b:
                    continue
                try:
                    info = adm.sf.info(p)
                    if info.samplerate <= 0 or info.frames <= 0:
                        continue
                    dur = info.frames / info.samplerate
                except Exception:
                    continue
                if not (0.04 <= dur <= 2.5):
                    continue
                seen.add(p)
                parts = rel.split(os.sep)
                pack = "/".join(parts[:-1][-3:]) if len(parts) > 1 else rel
                buckets[b].append(
                    adm.Candidate(path=p, rel=rel, pack=pack, name=f, dur=float(dur), tier=adm._tier_of(rel))
                )
    for b in buckets:
        buckets[b].sort(key=lambda c: c.path)
    return buckets


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def _band_frac_db(seg: np.ndarray, lo: float, hi: float) -> float:
    p, f = ksf._fft_power(seg, SR)
    tot = float(p[(f >= 20.0) & (f <= 16000.0)].sum()) + 1e-18
    return 10.0 * math.log10(max(float(p[(f >= lo) & (f < hi)].sum()) / tot, 1e-12))


def _band_ratio(bands: dict) -> float:
    lp = 10.0 * math.log10(max(10 ** (bands["low"] / 10.0) + 10 ** (bands["punch"] / 10.0), 1e-12))
    return float(bands["sub"] - lp)


def measure_variant(y: np.ndarray) -> dict:
    peak_t = sdm._find_peak(y, 0.0, SR, 0.06)
    a = max(0, int(round((peak_t - 0.005) * SR)))
    b = min(len(y), int(round((peak_t + 0.18) * SR)))
    seg = np.asarray(y[a:b], dtype=np.float64)
    n_need = int(0.18 * SR)
    if len(seg) < n_need:
        seg = np.pad(seg, (0, n_need - len(seg)))
    bands = ksf.band_fractions_db(seg, SR)
    fa = max(0, int(round((peak_t + 0.015) * SR)))
    fb = min(len(y), int(round((peak_t + 0.09) * SR)))
    f0 = ksf.estimate_f0(y[fa:fb], SR)["f0Hz"] if fb - fa > 512 else None
    env = ksf.rms_env(seg, 0.005, 0.0025)
    pk = float(env.max()) + 1e-15
    i0 = int(np.argmax(env))
    env_db = np.array(
        [
            20.0 * math.log10(float(env[i0 + int(ms / 2.5)]) / pk + 1e-12)
            if i0 + int(ms / 2.5) < len(env)
            else -80.0
            for ms in REF_GRID_MS
        ]
    )
    dec = ksf.decay_time_db(env, 0.0025, 20.0, floor=None)[0]
    crest = float(
        np.max(np.abs(seg))
        / (np.sqrt(np.mean(seg[: min(len(seg), int(0.05 * SR))] ** 2)) + 1e-12)
    )
    # attack click (2-5 kHz in first 40 ms after the peak offset; align seg to peak+~0)
    # seg starts at peak-5ms; use 5..45 ms
    attack = seg[int(0.005 * SR): int(0.045 * SR)]
    click = _band_frac_db(attack, 2000.0, 5000.0)
    sub45 = _band_frac_db(seg, 20.0, 45.0)
    return {
        "f0": float(f0) if f0 else None,
        "bands": bands,
        "ratio": _band_ratio(bands),
        "click2to5kDb": float(click),
        "sub20to45Db": float(sub45),
        "envDb": env_db,
        "decay": float(dec),
        "crest": float(crest),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Woody-thump kick candidate search")
    p.add_argument("--forensics", default="/tmp/drumsmcp-dsp/analysis/kick-snare-forensics.json")
    p.add_argument("--source", default="/home/john/Downloads/2 Drums.mp3")
    p.add_argument(
        "--pattern",
        default="/tmp/drumsmcp-dsp/patterns/pat_20261223-041419_9f27cb2134/pattern.json",
    )
    p.add_argument("--out-dir", default="/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp")
    p.add_argument("--report", default="/tmp/drumsmcp-dsp/analysis/kick-woody-search.json")
    p.add_argument("--no-write", action="store_true")
    p.add_argument("--inventory-only", action="store_true")
    p.add_argument("--top", type=int, default=5)
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    import librosa
    import soundfile as sf

    rep = json.loads(Path(args.forensics).read_text())
    rk = rep["kickRef"]
    T_F0 = float(rk["f0Hz"])
    T_BANDS = {k: float(rk["bandsDb"][k]) for k in ("sub", "low", "punch", "woody")}
    T_RATIO = float(rk["subMinusLowPunchDb"])
    T_DECAY = float(rk["decay20Sec"])
    T_CREST = float(rk["crest"])

    # reference click + deep-sub context (from the same isolated source kicks)
    y_ref, _ = librosa.load(args.source, sr=SR, mono=True)
    pattern = json.loads(Path(args.pattern).read_text())
    hits = sorted(pattern.get("hits", []), key=lambda h: float(h["sourceTimeSec"]))
    times = np.array([float(h["sourceTimeSec"]) for h in hits])
    kick_sel = ksf.select_hits(hits, times, "kick", min_next_gap=0.30)
    clicks, sub45s, ratios, envs = [], [], [], []
    for h in kick_sel:
        peak = sdm._find_peak(y_ref, h["timeSec"], SR, 0.06)
        a = int(round((peak - 0.005) * SR))
        b = a + int(0.18 * SR)
        seg = y_ref[a:b]
        clicks.append(_band_frac_db(seg[int(0.005 * SR): int(0.045 * SR)], 2000.0, 5000.0))
        sub45s.append(_band_frac_db(seg, 20.0, 45.0))
        bands = ksf.band_fractions_db(seg, SR)
        ratios.append(_band_ratio(bands))
        env = ksf.rms_env(seg, 0.005, 0.0025)
        pk = float(env.max()) + 1e-15
        i0 = int(np.argmax(env))
        envs.append(
            [
                20.0 * math.log10(float(env[i0 + int(ms / 2.5)]) / pk + 1e-12)
                if i0 + int(ms / 2.5) < len(env)
                else np.nan
                for ms in REF_GRID_MS
            ]
        )
    T_CLICK = float(np.nanmedian(clicks))
    T_SUB45 = float(np.nanmedian(sub45s))
    REF_ENV = np.array(
        [
            float(np.nanmedian([row[i] for row in envs if np.isfinite(row[i])]))
            if any(np.isfinite(row[i]) for row in envs)
            else np.nan
            for i in range(len(REF_GRID_MS))
        ]
    ) if envs else np.zeros(len(REF_GRID_MS))
    ENV_MASK = np.isfinite(REF_ENV) & (np.array(REF_GRID_MS) <= 150)
    print(f"reference kick: f0={T_F0:.2f} Hz ratio={T_RATIO:.2f} dB decay={T_DECAY:.3f} crest={T_CREST:.2f}")
    print(f"  click(2-5k,0-40ms)={T_CLICK:.2f} dB  sub(20-45)={T_SUB45:.2f} dB  (source median)")

    # reference mel target for the bleed-aware <2.5 kHz kick mask
    adm_target = adm.build_target(y_ref, "kick", hits)
    n_fit03 = int(0.3 * SR)
    mel_sel = sdm.MEL_FREQS < 2500.0

    def mel_err_of(y: np.ndarray) -> float:
        seg = adm._window(y, n_fit03)
        mel, _band, _cent = sdm._spectral_all(seg)
        return float(
            np.mean(
                np.abs(
                    np.maximum(mel[mel_sel], -60.0)
                    - np.maximum(adm_target["melDb"][mel_sel], -60.0)
                )
            )
        )

    def score_of(m: dict, mel_err: float, clip_rejected: bool, st: int = 0) -> tuple[float, dict]:
        f0 = m["f0"] or 1.0
        lf0 = abs(12.0 * math.log2(f0 / T_F0)) / 1.5
        # asymmetric: excess sub boom is penalised harder than under-sub
        d_ratio = m["ratio"] - T_RATIO
        lratio = abs(d_ratio) * (1.7 if d_ratio > 0 else 0.7) / 4.0
        lb = float(np.sqrt(np.mean([(m["bands"][k] - T_BANDS[k]) ** 2 for k in T_BANDS]))) / 6.0
        l_env = float(np.mean(np.abs(m["envDb"][ENV_MASK] - REF_ENV[ENV_MASK]))) / 6.0
        # short decay target; penalise longer ringing tails more
        d_dec = math.log((m["decay"] + 0.002) / (T_DECAY + 0.002))
        ldec = abs(d_dec) * (1.6 if d_dec > 0 else 0.8)
        lcr = abs(math.log((m["crest"] + 0.05) / (T_CREST + 0.05)))
        # soft rounded attack: only penalise excess 2-5 kHz click
        lclick = max(0.0, m["click2to5kDb"] - T_CLICK) / 6.0
        # penalise excess deep sub (<45 Hz) boom
        lsub45 = max(0.0, m["sub20to45Db"] - T_SUB45) / 4.0
        lmel = mel_err / 8.0
        pitch_pen = 0.02 * max(0, -st) + 0.01 * max(0, st - 4)
        tot = (
            0.14 * lf0
            + 0.18 * lratio
            + 0.16 * lb
            + 0.08 * l_env
            + 0.09 * ldec
            + 0.05 * lcr
            + 0.13 * lclick
            + 0.10 * lsub45
            + 0.07 * lmel
            + (0.5 if clip_rejected else 0.0)
            + pitch_pen
        )
        return float(tot), {
            "f0": round(m["f0"], 2) if m["f0"] else None,
            "ratio": round(m["ratio"], 2),
            "sub20to45Db": round(m["sub20to45Db"], 2),
            "click2to5kDb": round(m["click2to5kDb"], 2),
            "bands": {k: round(v, 2) for k, v in m["bands"].items()},
            "envDb": [round(float(v), 1) for v in m["envDb"]],
            "decay20Sec": round(m["decay"], 4),
            "crest": round(m["crest"], 3),
            "melErrDb": round(mel_err, 2),
            "terms": {
                "f0": round(lf0, 3),
                "ratio": round(lratio, 3),
                "band": round(lb, 3),
                "env": round(l_env, 3),
                "decay": round(ldec, 3),
                "crest": round(lcr, 3),
                "click": round(lclick, 3),
                "sub45": round(lsub45, 3),
                "mel": round(lmel, 3),
            },
        }

    # === broad scan =======================================================
    buckets = scan_buckets()
    print("candidates found per bucket (after name/path/duration filters):")
    for b, cands in buckets.items():
        print(f"  {b:15s} {len(cands)}")
    if args.inventory_only:
        return 0

    # Load + reject clipped candidates, keeping top per bucket for raw scoring
    raw_rows = []
    rejected_clip = collections.Counter()
    for b, cands in buckets.items():
        for c in cands:
            try:
                yy = adm._load_mono_48k(c.path)
            except Exception:
                continue
            if len(yy) < 512:
                continue
            base = adm._align_base(yy)
            if len(base) < 512:
                continue
            clip_pen, clip_info = adm._clip_penalty(base)
            # "reject flat-topped / hard-limited": nearTopFrac > 1% or crest < 1.45
            if clip_info["nearTopFrac"] > 0.01 or clip_info["rawCrest"] < 1.45:
                rejected_clip[b] += 1
                continue
            raw = measure_variant(base)
            if not raw["f0"]:
                continue
            raw_score, raw_info = score_of(raw, 0.0, False)
            raw_rows.append(
                {
                    "bucket": b,
                    "candidate": c,
                    "base": base,
                    "raw": raw,
                    "raw_score": raw_score,
                    "raw_info": raw_info,
                    "nearTopFrac": clip_info["nearTopFrac"],
                    "rawCrest": clip_info["rawCrest"],
                }
            )
    print("clip-guard rejected (flat-top/limited) per bucket:", dict(rejected_clip))
    print(f"usable raw candidates: {len(raw_rows)}")

    # Take top 20 per overall raw score (plus best per bucket to guarantee
    # every bucket is represented in shaping)
    raw_rows.sort(key=lambda r: r["raw_score"])
    finalists = raw_rows[:20]
    seen_paths = {r["candidate"].path for r in finalists}
    for b in buckets:
        for r in raw_rows:
            if r["bucket"] == b and r["candidate"].path not in seen_paths:
                finalists.append(r)
                seen_paths.add(r["candidate"].path)
                break
    print(f"shaping {len(finalists)} finalists ({len(finalists[:20])} raw top + bucket bests)")

    # === light natural shaping search ====================================
    shaped_results = []
    for ri, row in enumerate(finalists):
        c: adm.Candidate = row["candidate"]
        base = row["base"]
        raw_f0 = row["raw"]["f0"] or T_F0
        st_need = 12.0 * math.log2(T_F0 / raw_f0)
        pitches = sorted(
            {
                int(round(st_need)),
                int(round(st_need)) - 1,
                int(round(st_need)) + 1,
                0,
                2,
                4,
            }
        )
        pitches = [p for p in pitches if PITCH_MIN <= p <= PITCH_MAX]
        if not pitches:
            pitches = [0]
        # prefer 0..+4: drop -2/-1 unless needed to hit f0 closely
        pitches = [p for p in pitches if p >= 0 or abs(p - st_need) <= 0.75] or [0]

        best = None
        prelim = []  # top combos by partial score (without mel) for mel evaluation
        for st in pitches:
            y1 = adm._realign_peak(adm._varispeed(base, st))
            for hpf in HPF_CHOICES:
                y2 = adm._apply_hpf(y1, hpf)
                for lpf in LPF_CHOICES:
                    y3 = adm._apply_lpf(y2, lpf)
                    for damp_t in DAMP_TARGETS:
                        y4, dtau, _ = adm._damped_until_decay(y3, int(0.3 * SR), damp_t)
                        m = measure_variant(y4)
                        if not m["f0"]:
                            continue
                        tot0, info0 = score_of(m, 0.0, False, st)
                        info0.update(
                            {
                                "bucket": row["bucket"],
                                "pitchSemitones": st,
                                "hpfHz": hpf,
                                "lpfHz": lpf,
                                "dampTargetSec": damp_t,
                                "dampTauSec": round(float(dtau), 5),
                                "rawF0": round(raw_f0, 2),
                                "rawDecaySec": round(row["raw"]["decay"], 4),
                                "rawRatio": round(row["raw"]["ratio"], 2),
                                "rawCrest": round(row["raw"]["crest"], 3),
                                "nearTopFrac": row["nearTopFrac"],
                            }
                        )
                        cand = {"total": tot0, "info": info0, "y": y4, "raw": row["raw"], "candidate": c, "bucket": row["bucket"]}
                        prelim.append(cand)
                        if len(prelim) > 24:
                            prelim.sort(key=lambda r: r["total"])
                            prelim = prelim[:8]
        # mel refinement for the best few combos
        prelim.sort(key=lambda r: r["total"])
        for cand in prelim[:4]:
            y4 = cand["y"]
            m = measure_variant(y4)
            mel_e = mel_err_of(y4)
            st = cand["info"]["pitchSemitones"]
            tot, info = score_of(m, mel_e, False, st)
            info.update({k: cand["info"][k] for k in cand["info"] if k not in info})
            if best is None or tot < best["total"]:
                best = {"total": tot, "info": info, "y": y4, "raw": row["raw"], "candidate": c, "bucket": row["bucket"]}
        if best is not None:
            shaped_results.append(best)
        if (ri + 1) % 5 == 0:
            print(f"  shaped {ri+1}/{len(finalists)} ...", flush=True)

    shaped_results.sort(key=lambda r: r["total"])
    by_bucket = {}
    for r in shaped_results:
        by_bucket.setdefault(r["bucket"], r)
    print("best shaped candidate per bucket:")
    for b, r in by_bucket.items():
        inf = r["info"]
        print(
            f"  {b:15s} score={r['total']:.3f} f0={inf['f0']} ratio={inf['ratio']} "
            f"decay={inf['decay20Sec']} crest={inf['crest']} click={inf['click2to5kDb']} | {r['candidate'].name}"
        )

    print(
        f"\nTop {args.top} woody-thump kick candidates "
        f"(ref f0={T_F0:.1f} ratio={T_RATIO:.1f} decay={T_DECAY:.3f} crest={T_CREST:.2f} click={T_CLICK:.1f} sub45={T_SUB45:.1f}):"
    )
    print(
        f"{'#':>2} {'score':>6} {'bucket':>14} {'f0r':>5} {'f0s':>5} {'ratio':>6} {'decay':>5} {'crest':>5} "
        f"{'click':>6} {'sub45':>6} {'st':>3} {'hpf':>4} {'lpf':>4} {'damp':>5} | pack | name"
    )
    for i, r in enumerate(shaped_results[: args.top]):
        c = r["candidate"]
        inf = r["info"]
        print(
            f"{i+1:2d} {r['total']:6.3f} {r['bucket']:>14} {inf['rawF0']:5.1f} {inf['f0']:5.1f} "
            f"{inf['ratio']:6.1f} {inf['decay20Sec']:5.3f} {inf['crest']:5.2f} {inf['click2to5kDb']:6.1f} "
            f"{inf['sub20to45Db']:6.1f} {inf['pitchSemitones']:+3d} {str(inf['hpfHz']):>4} "
            f"{str(inf['lpfHz']):>4} {str(inf['dampTargetSec']):>5} | {c.pack} | {c.name}"
        )

    # === write top 3 + #1 to acoustic-kick ================================
    out_dir = Path(args.out_dir)
    written = {}
    if not args.no_write:
        out_dir.mkdir(parents=True, exist_ok=True)
        # preserve the current pad-56 sample before overwriting it
        cur = out_dir / "acoustic-kick.wav"
        if cur.exists():
            backup = out_dir / "acoustic-kick-v3-hardknock.wav"
            if not backup.exists():
                import shutil

                shutil.copy2(cur, backup)
                print(f"\nbacked up current pad-56 sample -> {backup}")
        for i, r in enumerate(shaped_results[:3]):
            out, norm = adm._finalize_sample(r["y"], adm.DUR_SEC["kick"])
            p = out_dir / f"acoustic-kick-cand-{i+1}.wav"
            sf.write(str(p), out, SR, subtype="PCM_24")
            written[f"cand{i+1}"] = {"path": str(p), "norm": norm}
            print(f"wrote {p} ({norm})")
        # copy #1 to acoustic-kick.wav
        top_out, top_norm = adm._finalize_sample(shaped_results[0]["y"], adm.DUR_SEC["kick"])
        p1 = out_dir / "acoustic-kick.wav"
        sf.write(str(p1), top_out, SR, subtype="PCM_24")
        written["acoustic-kick"] = {"path": str(p1), "norm": top_norm}
        print(f"wrote {p1} ({top_norm})")

    report = {
        "reference": {
            "f0Hz": T_F0,
            "bandsDb": T_BANDS,
            "ratioDb": T_RATIO,
            "decay20Sec": T_DECAY,
            "crest": T_CREST,
            "click2to5kDb": round(T_CLICK, 2),
            "sub20to45Db": round(T_SUB45, 2),
        },
        "bucketCounts": {b: len(v) for b, v in buckets.items()},
        "clipRejected": dict(rejected_clip),
        "scoredRaw": len(raw_rows),
        "byBucket": {
            b: {
                "score": round(r["total"], 4),
                "name": r["candidate"].name,
                "pack": r["candidate"].pack,
                "bucket": b,
                "shaping": r["info"],
            }
            for b, r in by_bucket.items()
        },
        "top": [
            {
                "rank": i + 1,
                "bucket": r["bucket"],
                "pack": r["candidate"].pack,
                "name": r["candidate"].name,
                "path": r["candidate"].path,
                "score": round(r["total"], 4),
                "raw": {
                    "f0": round(r["raw"]["f0"], 2) if r["raw"]["f0"] else None,
                    "ratio": round(r["raw"]["ratio"], 2),
                    "decay20Sec": round(r["raw"]["decay"], 4),
                    "crest": round(r["raw"]["crest"], 3),
                    "click2to5kDb": round(r["raw"]["click2to5kDb"], 2),
                    "sub20to45Db": round(r["raw"]["sub20to45Db"], 2),
                    "bands": {k: round(v, 2) for k, v in r["raw"]["bands"].items()},
                },
                "shaping": r["info"],
            }
            for i, r in enumerate(shaped_results[: max(args.top, 3)])
        ],
        "written": written,
    }
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2))
    print(f"report written to {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
