"""Stereo-image comparison for a captured snare hit vs the source stem.

Reports per-band L/R correlation and Side/Mid energy (dB) for attack (0-35 ms)
and tail (50-250 ms). Targets measured from 2 Drums.mp3 snare hits:
  attack corr ~0.51 sideMid ~-4.7 dB, tail corr ~0.16 sideMid ~-1.4 dB
  20-150 Hz corr 0.98 / -19.5 dB, 150-800 corr 0.98 / -19.0 dB,
  800-4k corr 0.70 / -7.5 dB, 4k-16k corr 0.29 / -2.6 dB
"""
import sys
import numpy as np
from scipy.signal import butter, sosfiltfilt

SR = 48000

def onset(x, thr=0.15):
    m = np.abs(x).max(axis=1)
    return int(np.argmax(m > m.max() * thr))

def sm(l, r):
    mid = (l + r) / 2
    side = (l - r) / 2
    corr = float(np.corrcoef(l, r)[0, 1]) if l.std() > 0 else float("nan")
    ratio = 20 * np.log10((np.sqrt((side ** 2).mean()) + 1e-12) / (np.sqrt((mid ** 2).mean()) + 1e-12))
    return corr, float(ratio)

def band(x, lo, hi):
    sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos")
    return sosfiltfilt(sos, x, axis=0)

def main():
    path = sys.argv[1]
    a = np.load(path)
    if a.ndim == 1:
        a = np.stack([a, a], axis=1)
    a = a.astype(np.float64)
    i = onset(a)
    att = a[i:i + int(0.035 * SR)]
    tail = a[i + int(0.05 * SR):i + int(0.25 * SR)]
    print(f"{path}")
    for name, seg in (("attack 0-35ms", att), ("tail 50-250ms", tail)):
        c, r = sm(seg[:, 0], seg[:, 1])
        print(f"  {name:14s} corr={c:+.3f}  sideMid={r:+7.1f} dB")
    print("  per band:")
    for lo, hi in ((20, 150), (150, 800), (800, 4000), (4000, 16000)):
        seg = band(a[i:i + int(0.30 * SR)], lo, hi)
        c, r = sm(seg[:, 0], seg[:, 1])
        print(f"    {lo:5d}-{hi:<5d} corr={c:+.3f}  sideMid={r:+6.1f} dB")

if __name__ == "__main__":
    main()
