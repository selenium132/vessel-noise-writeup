"""UniqueShip WAV (5 s, 32 kHz, mono; classes tug/cargo/tanker/passengership/background ...) -> 1-minute x 25 band linear power.
Band edges = starter notebook (centres 10**(1.5+0.1k), +-1/20 decade), 2 s Hann periodogram, 30 rows averaged = 1 minute.
One minute = 15 consecutive clips (sorted by name) of the SAME class: approximation (clip adjacency/ship identity unverified).
Input: data/allclass_5hours.zip + .z01 joined by `zip -s 0` into data/joined.zip. Output: out/minutes_<class>.npz. Public data only.
Usage: python convert.py [max_minutes_per_class=400]"""
import collections, io, os, sys, zipfile
import numpy as np, soundfile as sf
from scipy.signal import periodogram
HERE = os.path.dirname(os.path.abspath(__file__)); MAXM = int(sys.argv[1]) if len(sys.argv) > 1 else 400
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))
def seg_power(x, fs):
    n = int(2 * fs); k = x.size // n
    fr, p = periodogram(x[:k * n].reshape(k, n), fs=fs, window="hann", detrend="constant", scaling="density", axis=1)
    df = fr[1] - fr[0]; out = np.full((k, 25), np.nan)
    for b, c in enumerate(CENTRES):
        lo, hi = c / 10 ** 0.05, c * 10 ** 0.05; m = (fr >= lo) & (fr < hi)
        if hi <= fs / 2 and m.any(): out[:, b] = p[:, m].sum(axis=1) * df
    return out
z = zipfile.ZipFile(os.path.join(HERE, "data", "joined.zip"))
by = collections.defaultdict(list)
for n in sorted(i.filename for i in z.infolist() if i.filename.lower().endswith(".wav")):
    parts = n.split("/"); by[parts[-2] if len(parts) > 1 else "all"].append(n)
for cls, names in by.items():
    rows, used = [], []
    for i in range(0, len(names) - 14, 15):
        if len(rows) >= MAXM: break
        segs = []
        for n in names[i:i + 15]:
            x, fs = sf.read(io.BytesIO(z.read(n)), dtype="float64", always_2d=True)
            segs.append(seg_power(x[:, 0], fs)[:2])
        s = np.concatenate(segs)
        if s.shape[0] == 30 and np.isfinite(s).all(): rows.append(s.mean(axis=0)); used.append(names[i])
    np.savez_compressed(os.path.join(HERE, "out", f"minutes_{cls}.npz"), P=np.array(rows), first_clip=np.array(used))
    print(cls, len(names), "clips ->", len(rows), "minutes", flush=True)
print("DONE")
