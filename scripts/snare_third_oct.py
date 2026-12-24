"""Compare 1/3-octave band energies of a captured snare hit against the reference.

Uses a full-length FFT of the first 470 ms (no window) so the decaying attack is
not attenuated by a window taper. Band energy is the mean of the per-channel
energies (total power), so a wide stereo capture is not penalised by folding down
to mono; a mono file yields the same value either way. Prints dB relative to each
file's own max band and the capture-minus-ref difference.
"""
import numpy as np, sys
EDGES=[20,40,60,80,110,150,200,250,315,400,500,630,800,1000,1250,1600,2000,2500,3150,4000,5000,6300,8000,10000,12500,16000,20000]
SR=48000
def onset(x):
    e=np.abs(x); return int(np.argmax(e>e.max()*0.1))
def bands(path):
    a=np.load(path)
    if a.ndim==1: a=np.stack([a,a],axis=1)
    m=a.mean(axis=1); i=onset(m); seg=a[i:i+int(0.47*SR)]
    n=len(seg); F=np.fft.rfftfreq(n,1/SR)
    Y=np.abs(np.fft.rfft(seg,axis=0))**2
    P=Y.mean(axis=1)
    out=np.array([P[(F>=lo)&(F<hi)].sum() for lo,hi in zip(EDGES[:-1],EDGES[1:])])
    return 10*np.log10(out/out.max()+1e-15)
if __name__=="__main__":
    ref=bands(sys.argv[1]); cap=bands(sys.argv[2])
    print(f"{'band':>14} {'ref':>7} {'cap':>7} {'diff':>7}")
    for lo,hi,r,c in zip(EDGES[:-1],EDGES[1:],ref,cap):
        print(f"{lo:6.0f}-{hi:<7.0f} {r:7.1f} {c:7.1f} {c-r:+7.1f}")
