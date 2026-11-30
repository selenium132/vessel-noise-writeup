"""2026-11-26: adversarial AUC (real SA no-ship windows vs Test, recorder-grouped CV) after per-window per-band floor/SD transforms.
Window = 15 min (the recording-level ~20 min is not available in Test: windows are independent rows). Test = unlabeled comparison class only."""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import DATA, RESULTS, WORK, SEED
rng = np.random.default_rng(SEED + 1126)
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
Xt = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
sa = np.load(WORK / "sa_windows.npz", allow_pickle=True); XS = sa["X"].astype(np.float64); rec = sa["recorder"]
ok = np.isfinite(XS).all(2).sum(1) >= 13; XS, rec = XS[ok], rec[ok]
XT = Xt[np.isfinite(Xt).all(2).sum(1) >= 13]
n = min(len(XT), 3000); XT = XT[rng.choice(len(XT), n, replace=False)]
si = rng.choice(len(XS), n, replace=False); XS, rec = XS[si], rec[si]
def tf(X, kind):
    if kind == "raw": return X
    p10 = np.nanquantile(X, .1, axis=1, keepdims=True); sd = np.nanstd(X, axis=1, keepdims=True) + 1e-6
    if kind == "p10sub": return X - p10
    if kind == "sddiv": return (X - np.nanmedian(X, 1, keepdims=True)) / sd
    if kind == "p10sub_sddiv": return (X - p10) / sd
    if kind == "p10sub_lin": return 10 ** (X / 10) - 10 ** (p10 / 10)
    if kind == "p10sub_lin_sddiv":
        L = 10 ** (X / 10); b = 10 ** (p10 / 10); return (L - b) / (np.nanstd(L, 1, keepdims=True) + 1e-12)
def feats(Z):
    q = lambda p: np.nanquantile(Z, p, axis=1)
    return np.concatenate([np.nanmedian(Z, 1), q(.25), q(.75), q(.9), q(.98), np.nanstd(Z, 1)], 1)
X = np.concatenate([XS, XT]); y = np.r_[np.zeros(n), np.ones(n)]
grp = np.r_[pd.factorize(rec)[0], 1000 + np.arange(n)]
out = {"n_per_class": int(n)}
for kind in ["raw", "p10sub", "sddiv", "p10sub_sddiv", "p10sub_lin", "p10sub_lin_sddiv"]:
    F = feats(tf(X, kind)); F = np.nan_to_num(F, nan=0, posinf=0, neginf=0)
    oof = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(F, y, grp):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=4).fit(F[tr], y[tr])
        oof[te] = m.predict_proba(F[te])[:, 1]
    out["auc_" + kind] = round(float(roc_auc_score(y, oof)), 4); print(kind, out["auc_" + kind], flush=True)
(RESULTS / "exp1126c_av.json").write_text(json.dumps(out, indent=1))
