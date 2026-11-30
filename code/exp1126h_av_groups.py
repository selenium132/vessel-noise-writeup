"""2026-11-26 exp1126h: feature importance and group drop/only ablation of the adversarial classifier
(simulated windows with ships vs Test). Diagnosis only: Test is the comparison side, not used to build/fit the sim.
Recorder-grouped 5-fold CV, same sampling as exp1126g. usage: python3 code/exp1126h_av_groups.py v5"""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import DATA, RESULTS, WORK, SEED, TEST_BAND_LABELS
ver = sys.argv[1]
rng = np.random.default_rng(SEED + 1126 + 11)
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
Xt = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
XT = Xt[np.isfinite(Xt).all(2).sum(1) >= 13]
d = np.load(WORK / f"sim_train_{ver}.npz"); X = d["X"].astype(np.float64)
m = pd.read_csv(WORK / f"sim_train_{ver}_meta.csv"); rec = m["recorder"].to_numpy()
ok = np.isfinite(X).all(2).sum(1) >= 13; X, rec = X[ok], rec[ok]
n = min(3000, len(XT))
ia = rng.choice(len(X), n, replace=False); ib = rng.choice(len(XT), n, replace=False)
A, B = X[ia], XT[ib]
yy = np.r_[np.zeros(n), np.ones(n)]; g = np.r_[pd.factorize(rec[ia])[0], 1000 + np.arange(n)]
bands = list(TEST_BAND_LABELS)
def build(Z, rel=None):
    if rel == "bgmed":      # relative to the window's own time-median per band (dB ratio)
        Z = Z - np.nanmedian(Z, 1, keepdims=True)
    elif rel == "level":    # remove window overall level (mean over bands per time step)
        Z = Z - np.nanmean(Z, 2, keepdims=True)
    q = lambda p: np.nanquantile(Z, p, axis=1)
    med = np.nanmedian(Z, 1); xi = np.arange(Z.shape[2]) - 12
    slope = lambda M: (M * xi).sum(1) / (xi ** 2).sum()
    F = {"med": med, "p25": q(.25), "p75": q(.75), "p90": q(.9), "p98": q(.98), "sd": np.nanstd(Z, 1)}
    cols, names, grp = [], [], []
    G = {"med": "abs_level", "p25": "background_p25", "p75": "upper_pct", "p90": "upper_pct", "p98": "upper_pct", "sd": "within_win_SD"}
    for k, v in F.items():
        for j, b in enumerate(bands): cols.append(v[:, j]); names.append(f"{k}_{b}"); grp.append(G[k])
    for k in ["med", "p25"]:   # band tilt / curvature of the med and p25 spectra
        M = F[k]; cols += [slope(M), slope(M[:, 12:]) if False else (M[:, 12:].mean(1) - M[:, :12].mean(1)), ]
        names += [f"{k}_tilt", f"{k}_hi_minus_lo"]; grp += ["band_tilt"] * 2
    return np.nan_to_num(np.stack(cols, 1), nan=0, posinf=0, neginf=0), names, np.array(grp)
def run(F, sel=None):
    if sel is not None: F = F[:, sel]
    oof = np.zeros(len(yy)); gain = np.zeros(F.shape[1])
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(F, yy, g):
        mm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=4, importance_type="gain").fit(F[tr], yy[tr])
        oof[te] = mm.predict_proba(F[te])[:, 1]; gain += mm.feature_importances_
    return round(float(roc_auc_score(yy, oof)), 4), gain / gain.sum()
F, names, grp = build(np.concatenate([A, B]))
out = {"sim": ver, "n_per_class": n}
auc, gain = run(F); out["full_auc"] = auc
out["top15_gain"] = [(names[i], round(float(gain[i]), 3)) for i in np.argsort(-gain)[:15]]
out["gain_by_group"] = {k: round(float(gain[grp == k].sum()), 3) for k in dict.fromkeys(grp)}
out["drop_group_auc"] = {k: run(F, grp != k)[0] for k in dict.fromkeys(grp)}
out["only_group_auc"] = {k: run(F, grp == k)[0] for k in dict.fromkeys(grp)}
rel = {}
for r in ["bgmed", "level"]:
    Fr, nr, gr = build(np.concatenate([A, B]), rel=r)
    keep = np.array([not (nm.startswith("med_") and r == "bgmed") for nm in nr])
    rel[r] = run(Fr, keep)[0]
out["relativised_auc"] = rel
print(json.dumps(out, indent=1)); (RESULTS / f"exp1126h_av_groups_{ver}.json").write_text(json.dumps(out, indent=1))
