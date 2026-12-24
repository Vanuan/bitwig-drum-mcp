#!/usr/bin/env python3
"""Anti-boom refit of the dry acoustic kick (pad 56) using forensics targets.

Targets come from kick_snare_forensics.py on isolated 2 Drums.mp3 kicks:
  f0 = 58.27 Hz, sub(<60) -0.64 dB, low(60-110) -9.12 dB, punch(110-250)
  -29.18 dB, woody(250-800) -40.14 dB, sub-(low+punch) +8.36 dB,
  -20 dB decay 0.110 s, crest 1.84, plus the median envelope shape.

Shaping search (no pitch-down, no darkening shelf):
  pitch up 0..+4 st (varispeed), sub HPF in {None, 40, 50, 65} Hz,
  exponential tail damping to a set of tight decay targets.

Writes the #1 candidate to <samples>/acoustic-kick.wav (48k mono PCM_24,
edge-faded, rms50 0.19) plus an unshaped A/B copy acoustic-raw-kick-v3.wav.
"""

from __future__ import annotations

import argparse
import json
import math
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
PITCH_CHOICES = [0, 1, 2, 3, 4]
HPF_CHOICES = [None, 40.0, 50.0, 65.0]
DAMP_TARGETS = [0.055, 0.07, 0.09, 0.11, None]
REF_GRID_MS = list(range(0, 181, 10))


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
    f0 = ksf.estimate_f0(y[fa:fb], SR)["f0Hz"]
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
    return {
        "f0": float(f0) if f0 else None,
        "bands": bands,
        "ratio": _band_ratio(bands),
        "envDb": env_db,
        "decay": float(dec),
        "crest": float(crest),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Anti-boom dry acoustic kick refit")
    ap.add_argument("--forensics", default="/tmp/drumsmcp-dsp/analysis/kick-snare-forensics.json")
    ap.add_argument("--source", default="/home/john/Downloads/2 Drums.mp3")
    ap.add_argument(
        "--pattern",
        default="/tmp/drumsmcp-dsp/patterns/pat_20261223-041419_9f27cb2134/pattern.json",
    )
    ap.add_argument("--out-dir", default=adm.__dict__.get("SAMPLES_DIR", "/home/john/Bitwig Studio/Projects/New 5/samples/drumsmcp"))
    ap.add_argument("--report", default="/tmp/drumsmcp-dsp/analysis/kick-refit.json")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    import librosa

    # === reference targets =================================================
    rep = json.loads(Path(args.forensics).read_text())
    rk = rep["kickRef"]
    T_F0 = float(rk["f0Hz"])
    T_BANDS = {k: float(rk["bandsDb"][k]) for k in ("sub", "low", "punch", "woody")}
    T_RATIO = float(rk["subMinusLowPunchDb"])
    T_DECAY = float(rk["decay20Sec"])
    T_CREST = float(rk["crest"])

    print(f"Loading {args.source} (mono {SR} Hz) for reference envelope ...")
    y_ref, _ = librosa.load(args.source, sr=SR, mono=True)
    pattern = json.loads(Path(args.pattern).read_text())
    hits = sorted(pattern.get("hits", []), key=lambda h: float(h["sourceTimeSec"]))
    times = np.array([float(h["sourceTimeSec"]) for h in hits])
    kick_sel = ksf.select_hits(hits, times, "kick", min_next_gap=0.30)
    envs = []
    for h in kick_sel:
        peak = sdm._find_peak(y_ref, h["timeSec"], SR, 0.06)
        a = int(round((peak - 0.005) * SR))
        b = a + int(0.18 * SR)
        seg = y_ref[a:b]
        env = ksf.rms_env(seg, 0.005, 0.0025)
        pk = float(env.max()) + 1e-15
        i0 = int(np.argmax(env))
        envs.append([
            20.0 * math.log10(float(env[i0 + int(ms / 2.5)]) / pk + 1e-12)
            if i0 + int(ms / 2.5) < len(env) else np.nan
            for ms in REF_GRID_MS
        ])
    REF_ENV = np.nanmedian(np.array(envs), axis=0)
    ENV_MASK = np.isfinite(REF_ENV) & (np.array(REF_GRID_MS) <= 150)
    print(f" reference kick: f0={T_F0} Hz ratio={T_RATIO:.2f} dB decay={T_DECAY:.3f} s crest={T_CREST:.2f}")
    print(" median env dB @", REF_GRID_MS, ":", np.round(REF_ENV, 1))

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

    def score_of(m: dict, mel_err: float, clip_pen: float, tier: int) -> tuple[float, dict]:
        f0 = m["f0"] or 1.0
        lf0 = abs(12.0 * math.log2(f0 / T_F0)) / 1.5
        lratio = abs(m["ratio"] - T_RATIO) / 4.0
        lb = float(np.sqrt(np.mean([(m["bands"][k] - T_BANDS[k]) ** 2 for k in T_BANDS]))) / 6.0
        l_env = float(np.mean(np.abs(m["envDb"][ENV_MASK] - REF_ENV[ENV_MASK]))) / 6.0
        ldec = abs(math.log((m["decay"] + 0.002) / (T_DECAY + 0.002)))
        lcr = abs(math.log((m["crest"] + 0.05) / (T_CREST + 0.05)))
        lmel = mel_err / 8.0
        tot = (
            0.20 * lf0
            + 0.25 * lratio
            + 0.20 * lb
            + 0.15 * l_env
            + 0.08 * ldec
            + 0.06 * lcr
            + 0.06 * lmel
            + clip_pen
            + (0.0 if tier == 1 else 0.05)
        )
        return float(tot), {
            "f0": round(m["f0"], 2) if m["f0"] else None,
            "ratio": round(m["ratio"], 2),
            "bands": {k: round(v, 2) for k, v in m["bands"].items()},
            "envDb": [round(float(v), 1) for v in m["envDb"]],
            "decay20Sec": round(m["decay"], 4),
            "crest": round(m["crest"], 3),
            "melErrDb": round(mel_err, 2),
            "clipPenalty": round(clip_pen, 3),
            "terms": {
                "f0": round(lf0, 3),
                "ratio": round(lratio, 3),
                "band": round(lb, 3),
                "env": round(l_env, 3),
                "decay": round(ldec, 3),
                "crest": round(lcr, 3),
                "mel": round(lmel, 3),
            },
        }

    # === candidate scan ====================================================
    cands, _ = adm.filter_by_tier(adm.scan_inventory()["kick"])
    print(f"scanning {len(cands)} kick candidates ...")

    results = []
    ludwig_variants = {}
    for c in cands:
        try:
            yy = adm._load_mono_48k(c.path)
        except Exception:
            continue
        if len(yy) < 1024:
            continue
        base = adm._align_base(yy)
        if len(base) < 1024:
            continue
        clip_pen, clip_info = adm._clip_penalty(base)
        raw = measure_variant(base)
        f0r = raw["f0"] or 1.0
        st_need = 12.0 * math.log2(T_F0 / f0r)
        pitches = sorted({0} | {int(round(min(max(st_need, 0), 4))), int(round(min(max(st_need + 1, 0), 4))), 2})
        pitches = [int(p) for p in pitches if 0 <= p <= 4]
        if c.name == "Kick Ludwig 2 01.wav":
            pitches = [0, 1, 2]

        best = None
        for st in pitches:
            y1 = adm._realign_peak(adm._varispeed(base, st))
            for hpf in HPF_CHOICES:
                y2 = adm._apply_hpf(y1, hpf)
                for damp_t in DAMP_TARGETS:
                    if damp_t is None:
                        y3 = y2
                        dtau = 0.0
                    else:
                        y3, dtau, _ = adm._damped_until_decay(y2, int(0.3 * SR), damp_t)
                    m = measure_variant(y3)
                    if not m["f0"]:
                        continue
                    me = mel_err_of(y3)
                    tot, info = score_of(m, me, clip_pen, c.tier)
                    info.update(
                        {
                            "pitchSemitones": st,
                            "hpfHz": hpf,
                            "dampTargetSec": damp_t,
                            "dampTauSec": round(float(dtau), 5),
                        }
                    )
                    cand = {"total": tot, "info": info, "y": y3, "damp_tau": dtau}
                    if c.name == "Kick Ludwig 2 01.wav":
                        key = st
                        if key not in ludwig_variants or tot < ludwig_variants[key]["total"]:
                            ludwig_variants[key] = cand
                    if best is None or tot < best["total"]:
                        best = cand
        if best is not None:
            results.append(
                {
                    "candidate": c,
                    "total": best["total"],
                    "info": best["info"],
                    "y": best["y"],
                    "raw": raw,
                    "nearTopFrac": clip_info["nearTopFrac"],
                    "rawCrest": clip_info["rawCrest"],
                }
            )

    results.sort(key=lambda r: r["total"])
    print(
        f"\nTop {args.top} dry kick candidates (target f0={T_F0:.1f} ratio={T_RATIO:.1f} decay={T_DECAY:.3f} crest={T_CREST:.2f}):"
    )
    print(
        f"{'#':>2} {'score':>6} {'f0':>6} {'sub':>6} {'low':>6} {'pnch':>6} {'ratio':>6} {'dec':>5} {'cr':>4} "
        f"{'st':>3} {'hpf':>4} {'damp':>5} {'nt':>5} | pack | name"
    )
    for i, r in enumerate(results[: args.top]):
        c = r["candidate"]
        inf = r["info"]
        b = inf["bands"]
        print(
            f"{i+1:2d} {r['total']:6.3f} {inf['f0']:6.1f} {b['sub']:6.1f} {b['low']:6.1f} {b['punch']:6.1f} "
            f"{inf['ratio']:6.1f} {inf['decay20Sec']:5.3f} {inf['crest']:4.2f} "
            f"{inf['pitchSemitones']:+3d} {str(inf['hpfHz']):>4} {str(inf['dampTargetSec']):>5} "
            f"{r['nearTopFrac']:5.3f} | {c.pack} | {c.name}"
        )

    if ludwig_variants:
        print("\nKick Ludwig 2 01.wav explicit tests (0/+1/+2 st, best hpf+damp each):")
        for st in sorted(ludwig_variants):
            inf = ludwig_variants[st]["info"]
            b = inf["bands"]
            print(
                f"  st={st:+d} score={ludwig_variants[st]['total']:.3f} f0={inf['f0']:.1f} sub={b['sub']:.1f} "
                f"low={b['low']:.1f} punch={b['punch']:.1f} ratio={inf['ratio']:.1f} decay={inf['decay20Sec']:.3f} "
                f"crest={inf['crest']:.2f} hpf={inf['hpfHz']} dampTarget={inf['dampTargetSec']}"
            )

    # === write #1 ==========================================================
    top = results[0]
    c = top["candidate"]
    shaped_out, norm = adm._finalize_sample(top["y"], adm.DUR_SEC["kick"])
    # raw A/B copy of the new source (aligned base, unshaped)
    raw_src = adm._align_base(adm._load_mono_48k(c.path))
    raw_out, raw_norm = adm._finalize_sample(raw_src, adm.DUR_SEC["kick"])
    out_dir = Path(args.out_dir)
    wav_path = out_dir / "acoustic-kick.wav"
    raw_path = out_dir / "acoustic-raw-kick-v3.wav"
    if not args.no_write:
        out_dir.mkdir(parents=True, exist_ok=True)
        import soundfile as sf

        sf.write(str(wav_path), shaped_out, SR, subtype="PCM_24")
        sf.write(str(raw_path), raw_out, SR, subtype="PCM_24")
        print(f"\nwrote {wav_path} ({norm})")
        print(f"wrote {raw_path} ({raw_norm})")

    report = {
        "reference": {
            "f0Hz": T_F0,
            "bandsDb": T_BANDS,
            "ratioDb": T_RATIO,
            "decay20Sec": T_DECAY,
            "crest": T_CREST,
            "envGridMs": REF_GRID_MS,
            "envDb": [round(float(v), 2) for v in REF_ENV],
        },
        "candidatesScored": len(results),
        "top": [
            {
                "rank": i + 1,
                "pack": r["candidate"].pack,
                "name": r["candidate"].name,
                "path": r["candidate"].path,
                "tier": r["candidate"].tier,
                "score": round(r["total"], 4),
                "nearTopFrac": r["nearTopFrac"],
                "rawCrest": r["rawCrest"],
                "shaping": r["info"],
            }
            for i, r in enumerate(results[: args.top])
        ],
        "ludwigTests": {
            str(st): {
                "score": round(v["total"], 4),
                **v["info"],
            }
            for st, v in sorted(ludwig_variants.items())
        },
        "written": {
            "shaped": str(wav_path),
            "raw": str(raw_path),
            "norm": norm,
            "rawNorm": raw_norm,
        },
    }
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2))
    print(f"report written to {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
