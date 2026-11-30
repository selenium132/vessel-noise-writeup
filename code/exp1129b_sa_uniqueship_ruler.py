"""2026-11-29 new validation window from UniqueShip minutes (Zenodo 24511980, CC-BY-4.0). Mac CPU, seconds. Test is never read.
Windows: 15 background minutes (contiguous block of class 'background') + a ship passage = max(ship-class minute - background median, 0)
x triangular envelope x gain. y = sum(added)/sum(mix) over 15 min x 25 bands (linear) = ESTIMATE from classification data (ship-class minutes
contain ambient; the excess over the background median is a stand-in for the ship-only energy). Per-band level offset (UniqueShip digital dB ->
SA dB) is the SA real-window median minus the UniqueShip background median (fixed constants, from Train/SA windows).
Usage: python code/exp1129a_uniqueship_ruler.py [zero_frac=0.65] [n=3000] [seed=20261129] [tag=main]"""
import json, sys, glob, os
import numpy as np, lightgbm as lgb
from scipy.stats import pearsonr, spearmanr
from common import WORK, RESULTS
from features import make_features

Z = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20261129
TAG = sys.argv[4] if len(sys.argv) > 4 else "main"
OUT = __import__('os').environ.get("ZV_JOBS", "jobs") + "/zindi_vessel/q1129a_uniqueship/out"
rng = np.random.default_rng(SEED)
P = {os.path.basename(f)[8:-4]: np.load(f)["P"] for f in sorted(glob.glob(OUT + "/minutes_*.npz"))}
bg = P.pop("background"); ships = P
sa = np.load(WORK / "sa_windows.npz")["X"]
SAL = np.power(10.0, sa / 10.0)
off = np.nanmedian(sa, axis=(0, 1)) - 10 * np.log10(np.median(bg, axis=0))          # dB per band
G = 10 ** (off / 10)
bg = bg * G; ships = {k: v * G for k, v in ships.items()}
bgmed = np.median(bg, axis=0); cls = sorted(ships)
X = np.empty((N, 15, 25)); y = np.zeros(N); meta = []
for i in range(N):
    B = SAL[rng.integers(len(SAL))].copy(); obs = np.isfinite(B); B = np.where(obs, B, 0.0)
    if rng.random() < Z:
        mix = B; add = np.zeros_like(B); c = ""
    else:
        c = cls[rng.integers(len(cls))]; S = ships[c]
        k = rng.integers(0, len(S) - 15 + 1)
        E = np.clip(S[k:k + 15] - bgmed, 0, None) * obs
        d = int(rng.integers(2, 11)); a = int(rng.integers(0, 15 - d + 1))
        env = np.zeros(15); env[a:a + d] = np.interp(np.arange(d) + .5, [0, d / 2, d], [.2, 1, .2])
        # gain: ship-to-background energy ratio log-uniform 10^[-2,0.5] on the window total (as the SNR prior in sim_mask2)
        A = E * env[:, None]; tot = A.sum()
        if tot <= 0: mix = B; add = np.zeros_like(B)
        else:
            g = 10 ** rng.uniform(-2, 0.5) * B.sum() / tot; add = A * g; mix = B + add
    X[i] = np.where(obs, 10 * np.log10(np.maximum(mix, 1e-300)), np.nan); y[i] = add.sum() / mix.sum(); meta.append(c)
y = np.clip(y, 0, 1)
np.savez_compressed(f"{OUT}/../../val_{TAG}.npz" if False else WORK / f"sa_uniqueship_val_{TAG}.npz", X=X, y=y)
F = make_features(X, with_cells=True)
def pred(model, shrink):
    b = lgb.Booster(model_file=str(WORK / model)); return shrink * np.clip(b.predict(F[b.feature_name()]), 0, 1)
V = {"M2x1": pred("model_M2_gbm_all_plus_cells_v2.txt", 1.0), "W2x1": pred("model_M1_gbm_all_v2_W2.txt", 1.0),
     "W2x.5": pred("model_M1_gbm_all_v2_W2.txt", 0.5), "const0.1": np.full(N, 0.1)}
pub = {"M2x1": 0.692846, "W2x1": 0.694937, "W2x.5": 0.809035, "const0.1": 0.7539}
loc = {k: float(np.sqrt(((v - y) ** 2).mean())) for k, v in V.items()}
pr = {k: 1 - v for k, v in pub.items()}; ks = list(V)
r = pearsonr([loc[k] for k in ks], [pr[k] for k in ks])[0]; sp = spearmanr([loc[k] for k in ks], [pr[k] for k in ks])[0]
res = dict(tag=TAG, zero_frac=Z, n=N, seed=SEED, y_zero=float((y == 0).mean()), y_mean=float(y.mean()), y2_mean=float((y ** 2).mean()),
           local_rmse=loc, public_rmse=pr, pearson=float(r), spearman=float(sp), pairs=len(ks),
           level_offset_db=off.round(1).tolist(), note="y estimated from classification data; 4 pairs, two of them the same model at x1/x0.5")
json.dump(res, open(RESULTS / f"exp1129b_sa_uniqueship_ruler_{TAG}.json", "w"), indent=1)
print(json.dumps({k: res[k] for k in ("tag", "y_zero", "y_mean", "y2_mean", "local_rmse", "public_rmse", "pearson", "spearman")}, indent=1))
