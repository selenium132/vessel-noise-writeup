"""2026-11-26 exp1126e: background time-variation remix for the simulator, measured by adversarial AUC (recorder-grouped CV)
against Test. Test is the comparison class only (fixed per-window features); nothing is fitted/calibrated on it.
Modes are fixed-prior perturbations of real SA backgrounds (no Test quantile is used to set a parameter):
  base | shuf_rec (15 minutes drawn from random windows of the same recorder, i.e. long-term variation inside a window)
  | shuf_half (half of minutes resampled) | jit_hi{s} (iid per-minute dB noise, sd s, in bands >= 794 Hz, half shared across bands)
Window features identical to exp1126d (med,p25,p75,p90,p98,sd per band)."""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import DATA, RESULTS, WORK, SEED, TEST_BAND_LABELS
rng = np.random.default_rng(SEED + 1126 + 5)
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
Xt = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
XT = Xt[np.isfinite(Xt).all(2).sum(1) >= 13]
sa = np.load(WORK / "sa_windows.npz", allow_pickle=True); XS = sa["X"].astype(np.float64); rec = sa["recorder"]
ok = np.isfinite(XS).all(2).all(1); XS, rec = XS[ok], rec[ok]     # full windows only (minute resampling)
n = min(len(XT), 3000)
si = rng.choice(len(XS), n, replace=False); XB, rb = XS[si], rec[si]
XT = XT[rng.choice(len(XT), n, replace=False)]
HI = np.arange(25) >= 14
def shuf(X, r, frac):
    out = X.copy()
    for k in range(len(X)):
        pool = np.where(rec == r[k])[0]
        m = rng.random(15) < frac
        w = rng.choice(pool, 15); mm = rng.integers(0, 15, 15)
        out[k, m] = XS[w[m], mm[m]]
    return out
def jit(X, s):
    e = rng.normal(0, s, (len(X), 15, 25)); c = rng.normal(0, s, (len(X), 15, 1))
    return X + np.where(HI, (e + c) / np.sqrt(2), 0.0)
def feats(X):
    q = lambda p: np.nanquantile(X, p, axis=1)
    return np.concatenate([np.nanmedian(X, 1), q(.25), q(.75), q(.9), q(.98), np.nanstd(X, 1)], 1)
FT = feats(XT)
nm = [f"{a}_{b}" for a in ["med","p25","p75","p90","p98","sd"] for b in TEST_BAND_LABELS]
def av(XA, ga):
    F = np.concatenate([feats(XA), FT]); F = np.nan_to_num(F, nan=0, posinf=0, neginf=0)
    y = np.r_[np.zeros(n), np.ones(n)]; g = np.r_[pd.factorize(ga)[0], 1000 + np.arange(n)]
    oof = np.zeros(len(y)); gain = np.zeros(F.shape[1])
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(F, y, g):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=4, importance_type="gain").fit(F[tr], y[tr])
        oof[te] = m.predict_proba(F[te])[:, 1]; gain += m.feature_importances_
    return round(float(roc_auc_score(y, oof)), 4), [(nm[i], round(float(gain[i] / gain.sum()), 3)) for i in np.argsort(-gain)[:3]]
V = {"base": XB, "shuf_rec": shuf(XB, rb, 1.0), "shuf_half": shuf(XB, rb, 0.5)}
for s in (2.0, 4.0, 6.0): V[f"jit_hi{s:g}"] = jit(XB, s)
sdq = lambda X: np.round(np.nanmedian(np.nanstd(X[:, :, 20], 1)) if X.ndim == 3 else 0, 2)
out = {"n_per_class": int(n), "median_window_sd_3162Hz_dB": {"Test": float(np.median(np.nanstd(XT[:, :, 20], 1)))}}
for k, X in V.items():
    a, t = av(X, rb); out[k] = {"auc": a, "top3": t}; out["median_window_sd_3162Hz_dB"][k] = float(np.median(np.nanstd(X[:, :, 20], 1)))
    print(k, a, t, flush=True)
(RESULTS / "exp1126e_bgvar_av.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out["median_window_sd_3162Hz_dB"]))
