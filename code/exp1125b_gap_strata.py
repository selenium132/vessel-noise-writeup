"""2026-11-25 diagnostic (CPU, no predictor fit). Does the val correlation of the MASK/GBDT predictions fall in the val windows that look most like Test?
Adversarial score (val_v3c2 sim vs Test inputs, 5-fold OOF, same feature set) is used only to stratify val; Test is never used to fit or calibrate a predictor."""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import DATA, RESULTS, WORK
from features import make_features
v = np.load(WORK / "sim_val_v3c2.npz"); Xv, yv = v["X"].astype(np.float64), v["y"]
Xt = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}).drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
Fv, Ft = make_features(Xv), make_features(Xt)
D = pd.concat([Fv, Ft], ignore_index=True); lab = np.r_[np.zeros(len(Fv)), np.ones(len(Ft))]
oof = np.zeros(len(D))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(D, lab):
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=2).fit(D.iloc[tr], lab[tr])
    oof[te] = m.predict_proba(D.iloc[te])[:, 1]
auc = roc_auc_score(lab, oof); sv = oof[:len(Fv)]
P = np.load(RESULTS / "exp1121c_valpreds.npz"); print(list(P.keys()))
PI = 0.65; out = {"auc_val_vs_test": float(auc)}
def wcorr(p, y, w):
    w = w / w.sum(); mp, my = (w * p).sum(), (w * y).sum()
    return float((w * (p - mp) * (y - my)).sum() / np.sqrt((w * (p - mp) ** 2).sum() * (w * (y - my) ** 2).sum()))
q = np.quantile(sv, [0, .2, .4, .6, .8, 1.0]); lbl = np.clip(np.digitize(sv, q[1:-1]), 0, 4)
for name in [k for k in P.keys() if k in ("MASK", "GBDT", "GBDTr")]:
    p = np.clip(P[name], 0, 1); rows = []
    for i in range(5):
        mk = lbl == i; z = (yv == 0) & mk; nz = (yv > 0) & mk
        w = np.where(yv == 0, PI / max(z.sum(), 1), (1 - PI) / max(nz.sum(), 1)) * mk
        rows.append({"quintile_of_test_likeness": i, "n": int(mk.sum()), "mean_adv_score": float(sv[mk].mean()), "mean_y": float(yv[mk].mean()), "wcorr": wcorr(p, yv, w), "wrmse": float(np.sqrt((w / w.sum() * (p - yv) ** 2).sum()))})
    out[name] = rows
    print(name); [print(r) for r in rows]
json.dump(out, open(RESULTS / "exp1125b_gap_strata.json", "w"), indent=1)
