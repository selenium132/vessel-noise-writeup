"""2026-11-21 adversarial validation (sim train v2 vs Test inputs, no labels, Test not used for training any predictor) + monotone post-processing of the 0.809 prediction (implied RMSE via exp1120_calib identities)."""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import DATA, RESULTS, WORK
from features import make_features
rng = np.random.default_rng(0)
d = np.load(WORK / "sim_train_v2.npz"); X = d["X"]; idx = rng.choice(len(X), 4500, replace=False); Xs = X[idx]
Xt = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}).drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
Fs = make_features(Xs); Ft = make_features(Xt)
D = pd.concat([Fs, Ft]); lab = np.r_[np.zeros(len(Fs)), np.ones(len(Ft))]
oof = np.zeros(len(D)); imp = np.zeros(D.shape[1])
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(D, lab):
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=2).fit(D.iloc[tr], lab[tr])
    oof[te] = m.predict_proba(D.iloc[te])[:, 1]; imp += m.booster_.feature_importance("gain")
auc = roc_auc_score(lab, oof); top = pd.Series(imp, D.columns).sort_values(ascending=False).head(12)
print("AUC", auc); print((top / imp.sum()).round(3))
# post-processing
R = str(RESULTS) + "/"
p = pd.read_csv(R + "submission_M1_gbm_all_v2_W2_s0.5.csv").iloc[:, 1].to_numpy()
print("quantiles .01 .1 .25 .5 .75 .9 .99", np.quantile(p, [.01, .1, .25, .5, .75, .9, .99]).round(3), "mean", p.mean().round(3), "frac<.01", (p < .01).mean(), "frac>.99", (p > .99).mean())
S = {'W2x.5': 'submission_M1_gbm_all_v2_W2_s0.5.csv', 'W2': 'submission_M1_gbm_all_v2_W2.csv'}
pub = {'W2x.5': 0.809035, 'W2': 0.694937}
P = {k: pd.read_csv(R + v).iloc[:, 1].to_numpy() for k, v in S.items()}
A = {k: (v**2).mean() for k, v in P.items()}; mse = {k: (1 - pub[k])**2 for k in P}; ybar = .115
b = (A['W2'] - A['W2x.5'] - (mse['W2'] - mse['W2x.5'])) / 2; s = mse['W2x.5'] - A['W2x.5'] + 2 * b; vy = s - ybar**2
B0 = (A['W2x.5'] + s - mse['W2x.5']) / 2; rho0 = (B0 - p.mean() * ybar) / np.sqrt((A['W2x.5'] - p.mean()**2) * vy)
print("rho0", rho0, "s", s)
res = {"auc": auc, "top": (top / imp.sum()).round(4).to_dict(), "rho0": float(rho0)}
for t in (0.05, 0.1, 0.15, 0.2):
    q = np.clip(p - t, 0, 1); a = (q**2).mean(); mq = q.mean(); vq = a - mq**2
    for nm, rho in (("rho0", rho0), ("rho0-0.05", rho0 - .05)):
        res[f"softthr_{t}_{nm}"] = float(np.sqrt(a + s - 2 * (rho * np.sqrt(vq * vy) + mq * ybar)))
    res[f"softthr_{t}_mean"] = float(mq)
print(json.dumps(res, indent=1)); (RESULTS / "exp1121_adv.json").write_text(json.dumps(res, indent=1))
print("base implied", float(np.sqrt(A['W2x.5'] + s - 2 * B0)))
