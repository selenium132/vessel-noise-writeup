"""2026-11-26 exp1126e part 2: adversarial AUC of the *simulated* training windows (sim_train_v3c2, with ships) vs Test (comparison only),
recorder-grouped CV; also window-SD quantiles per band. Subsets: all, y==0, y>0, and y>0 restricted to window-SD-matched strata."""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import DATA, RESULTS, WORK, SEED, TEST_BAND_LABELS
rng = np.random.default_rng(SEED + 1126 + 6)
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
Xt = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
XT = Xt[np.isfinite(Xt).all(2).sum(1) >= 13]
d = np.load(WORK / "sim_train_v3c2.npz"); X = d["X"].astype(np.float64); y = d["y"]
m = pd.read_csv(WORK / "sim_train_v3c2_meta.csv"); rec = m["recorder"].to_numpy()
ok = np.isfinite(X).all(2).sum(1) >= 13; X, y, rec = X[ok], y[ok], rec[ok]
def feats(X):
    q = lambda p: np.nanquantile(X, p, axis=1)
    return np.concatenate([np.nanmedian(X, 1), q(.25), q(.75), q(.9), q(.98), np.nanstd(X, 1)], 1)
nm = [f"{a}_{b}" for a in ["med","p25","p75","p90","p98","sd"] for b in TEST_BAND_LABELS]
def av(sel, name):
    idx = np.where(sel)[0]; n = min(len(idx), len(XT), 3000)
    ia = rng.choice(idx, n, replace=False); ib = rng.choice(len(XT), n, replace=False)
    F = np.nan_to_num(np.concatenate([feats(X[ia]), feats(XT[ib])]), nan=0, posinf=0, neginf=0)
    yy = np.r_[np.zeros(n), np.ones(n)]; g = np.r_[pd.factorize(rec[ia])[0], 1000 + np.arange(n)]
    oof = np.zeros(len(yy)); gain = np.zeros(F.shape[1])
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(F, yy, g):
        mm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=4, importance_type="gain").fit(F[tr], yy[tr])
        oof[te] = mm.predict_proba(F[te])[:, 1]; gain += mm.feature_importances_
    r = {"n_per_class": int(n), "auc": round(float(roc_auc_score(yy, oof)), 4), "top3": [(nm[i], round(float(gain[i] / gain.sum()), 3)) for i in np.argsort(-gain)[:3]]}
    print(name, r, flush=True); return r
out = {}
out["sd_quantiles_10_50_90"] = {f"{b}Hz": {"sim_all": np.round(np.quantile(np.nanstd(X[:, :, i], 1), [.1, .5, .9]), 2).tolist(),
    "sim_y0": np.round(np.quantile(np.nanstd(X[y == 0][:, :, i], 1), [.1, .5, .9]), 2).tolist(),
    "sim_ypos": np.round(np.quantile(np.nanstd(X[y > 0][:, :, i], 1), [.1, .5, .9]), 2).tolist(),
    "Test": np.round(np.quantile(np.nanstd(XT[:, :, i], 1), [.1, .5, .9]), 2).tolist()} for i, b in [(14, "794"), (20, "3162"), (24, "7943")]}
for k, s in {"all": np.ones(len(y), bool), "y0": y == 0, "ypos": y > 0, "y_gt0.3": y > 0.3}.items(): out[k] = av(s, k)
(RESULTS / "exp1126e_sim_av.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out["sd_quantiles_10_50_90"]))
