"""2026-11-26: (1) real-vs-real adversarial validation: SA real windows (no ship mixed) vs Test, recorder-grouped CV, raw dB vs linear-power features.
(2) dB-domain non-learning baseline (excess dB over per-window band low-quantile) vs linear-share baseline on val_v3c2.
Test used only as unlabeled comparison class of the classifier (no fit/calibration/pseudo-label). Output results/exp1126b.json"""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from common import DATA, RESULTS, WORK, SEED
from robust_v3 import load_pool
rng = np.random.default_rng(SEED + 1126)
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
Xt = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
sa = np.load(WORK / "sa_windows.npz", allow_pickle=True); XS = sa["X"].astype(np.float64); rec = sa["recorder"]
ok = np.isfinite(XS).all(2).sum(1) >= 13; XS, rec = XS[ok], rec[ok]
tok = np.isfinite(Xt).all(2).sum(1) >= 13; XT = Xt[tok]
n = min(len(XT), 3000); XT = XT[rng.choice(len(XT), n, replace=False)]
si = rng.choice(len(XS), n, replace=False); XS, rec = XS[si], rec[si]
def feats(X, lin):
    Z = 10 ** (X / 10) if lin else X
    q = lambda p: np.nanquantile(Z, p, axis=1)
    F = np.concatenate([np.nanmedian(Z, 1), q(.1), q(.9), np.nanstd(Z, 1)], 1)
    return F
out = {"n_per_class": int(n), "n_test_ge13min": int(tok.sum())}
X = np.concatenate([XS, XT]); y = np.r_[np.zeros(n), np.ones(n)]
grp = np.r_[pd.factorize(rec)[0], 1000 + np.arange(n)]
for name, lin in [("db", False), ("linear_power", True), ("db_levelnorm", None)]:
    if lin is None:
        Xn = X - np.nanmedian(X, axis=(1, 2), keepdims=True); F = feats(Xn, False)
    else: F = feats(X, lin)
    if lin: F = np.log10(F + 1e-12)
    oof = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(F, y, grp):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=4).fit(F[tr], y[tr])
        oof[te] = m.predict_proba(F[te])[:, 1]
    out["auc_" + name] = round(float(roc_auc_score(y, oof)), 4); print(name, out["auc_" + name], flush=True)
    if name == "db":
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=4).fit(F, y)
        names = [f"{s}_b{b:02d}" for s in ("med", "p10", "p90", "sd") for b in range(25)]
        imp = sorted(zip(m.booster_.feature_importance("gain"), names), reverse=True)[:5]
        out["top_db"] = [(k, round(float(g))) for g, k in imp]
# (2) dB-domain baseline vs linear baseline on val
PI = 0.65
Xtr, ytr, _ = load_pool("train_v3c2"); Xva, yva, _ = load_pool("val_v3c2")
def bgdb(X, q): return np.nanquantile(X, q, axis=1, keepdims=True)
def s_db(X, q):
    ex = np.clip(X - bgdb(X, q), 0, None); return np.nanmean(ex, axis=(1, 2))        # mean excess dB
def s_lin(X, q):
    L = 10 ** (X / 10); b = 10 ** (bgdb(X, q) / 10); ex = np.clip(L - b, 0, None)
    return np.nansum(ex, axis=(1, 2)) / np.nansum(L, axis=(1, 2))                       # share, linear power
def wr(y, p):
    z = y == 0; return float(np.sqrt(PI * ((y - p)[z] ** 2).mean() + (1 - PI) * ((y - p)[~z] ** 2).mean()))
res = {}
for q in (0.1, 0.3):
    for nm, f in (("db_excess", s_db), ("lin_share", s_lin)):
        a, b = f(Xtr, q), f(Xva, q); k = float((a * ytr).sum() / (a * a).sum())   # one scale on Train
        pv = np.clip(k * b, 0, 1); res[f"{nm}_q{q}"] = {"val_wrmse": round(wr(yva, pv), 4), "corr": round(float(np.corrcoef(b, yva)[0, 1]), 3)}
        a2 = np.clip(k * a, 0, 1)
out["baseline_val"] = res; print(res)
(RESULTS / "exp1126b.json").write_text(json.dumps(out, indent=1))
