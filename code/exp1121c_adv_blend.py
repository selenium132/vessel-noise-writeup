"""2026-11-21 22:50 (a) adversarial AUC (sim_train_v3c2 vs Test inputs, no labels, no predictor fit on Test) top-5 gain importance,
(b) blends MASK x GBDT (mean / rank-avg) + window-robust-normalised GBDT (GBDTr). Table: val_v3c2 worst + Test corr + implied RMSE (exp1120_calib identities).
No LB probing: nothing submitted; Test only as unlabeled input to fixed per-window transforms. Run: nice -n 19 .venv/bin/python code/exp1121c_adv_blend.py"""
import json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import DATA, RESULTS, WORK, SEED
from features import make_features
from features_v3 import shape_features
from exp1121b_phys_gbdt_feats import phys
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS
from sim_v3 import clean_transient
clean = lambda X: clean_transient(X)[0]
def wnorm(X):  # per-window robust normalisation in dB: remove window median level, scale by window MAD
    X = np.asarray(X, np.float64); med = np.nanmedian(X.reshape(len(X), -1), 1)[:, None, None]
    mad = np.nanmedian(np.abs(X - med).reshape(len(X), -1), 1)[:, None, None]
    return (X - med) / np.maximum(mad, 0.5) * 3.0
Xtr, ytr, mtr = load_pool("train_v3c2"); Xva, yva, mva = load_pool("val_v3c2")
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}); ids = test["ID"]; Xte = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
# (a) adversarial
rng = np.random.default_rng(0); sub = rng.choice(len(Xtr), 4500, replace=False)
Fs, Ft = make_features(Xtr[sub]), make_features(Xte)
D = pd.concat([Fs, Ft]); lab = np.r_[np.zeros(len(Fs)), np.ones(len(Ft))]; oof = np.zeros(len(D)); imp = np.zeros(D.shape[1])
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(D, lab):
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=2).fit(D.iloc[tr], lab[tr])
    oof[te] = m.predict_proba(D.iloc[te])[:, 1]; imp += m.booster_.feature_importance("gain")
auc = float(roc_auc_score(lab, oof)); top5 = (pd.Series(imp, D.columns).sort_values(ascending=False).head(5) / imp.sum()).round(4).to_dict()
print("AUC", auc, top5, flush=True)
# (b) models
P = dict(objective="regression", learning_rate=0.03, n_estimators=500, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.6, reg_lambda=5.0, random_state=SEED, deterministic=True, force_row_wise=True, num_threads=2, verbose=-1)
def fitpred(tf):
    Ftr, Fva, Fte = phys(tf(clean(Xtr))), phys(tf(clean(Xva))), phys(tf(clean(Xte))); pv, pt = np.zeros(len(Fva)), np.zeros(len(Fte))
    for sd in (0, 1, 2):
        m = lgb.LGBMRegressor(**dict(P, random_state=SEED + sd)).fit(Ftr, ytr); pv += m.predict(Fva) / 3; pt += m.predict(Fte) / 3
    return np.clip(pv, 0, 1), np.clip(pt, 0, 1)
G, Gte = fitpred(lambda X: X); Gr, Grte = fitpred(wnorm)
# auc of robust-normalised features too
Dr = pd.concat([make_features(wnorm(Xtr[sub])), make_features(wnorm(Xte))]); oof2 = np.zeros(len(Dr))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Dr, lab):
    oof2[te] = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=2).fit(Dr.iloc[tr], lab[tr]).predict_proba(Dr.iloc[te])[:, 1]
auc_r = float(roc_auc_score(lab, oof2)); print("AUC wnorm", auc_r, flush=True)
o = np.load(RESULTS / "exp1118m_oof.npz"); y, MASKv = o["y"], o["MASK"]; assert np.allclose(y, yva)
R = str(RESULTS) + "/"
Mte = pd.read_csv(R + "submission_exp1118m_mask_x0.5.csv").set_index("ID").iloc[:, 0]; assert (Mte.index.astype(str) == ids.astype(str)).all(); Mte = Mte.to_numpy() / 0.5  # x1.0 scale
def rankblend(a, b, w, ref):
    r = (1 - w) * rankdata(a) + w * rankdata(b); r = rankdata(r, method="ordinal"); return np.sort(ref)[r.astype(int) - 1]
cands = {}  # name -> (val_x1.0, test_x1.0)
cands["MASK"] = (MASKv, Mte); cands["GBDT"] = (G, Gte); cands["GBDTr"] = (Gr, Grte)
for w in (0.3, 0.5):
    cands[f"mean_M+G_{w}"] = ((1 - w) * MASKv + w * G, (1 - w) * Mte + w * Gte)
    cands[f"mean_M+Gr_{w}"] = ((1 - w) * MASKv + w * Gr, (1 - w) * Mte + w * Grte)
    cands[f"rank_M+G_{w}"] = (rankblend(MASKv, G, w, MASKv), rankblend(Mte, Gte, w, Mte))
    cands[f"rank_M+Gr_{w}"] = (rankblend(MASKv, Gr, w, MASKv), rankblend(Mte, Grte, w, Mte))
np.savez(RESULTS / "exp1121c_valpreds.npz", **{k.replace("+","_"): v[0] for k, v in cands.items()})
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
bi = mva["bg"].to_numpy(); masks = stress_masks(dyn_bg[bi], jump_bg[bi], q); cl = (mva["station"] + "_" + mva["t0"].str[:10]).to_numpy()
S = {'W2x.5': 'submission_M1_gbm_all_v2_W2_s0.5.csv', 'HUR': 'submission_exp1118_hurdle_x0.5.csv', 'MASK': 'submission_exp1118m_mask_x0.5.csv', 'W2': 'submission_M1_gbm_all_v2_W2.csv', 'M2': 'submission_M2_gbm_all_plus_cells_v2.csv'}
pub = {'W2x.5': 0.809035, 'HUR': 0.808858, 'MASK': 0.801327, 'W2': 0.694937, 'M2': 0.692846}
DD = pd.DataFrame({k: pd.read_csv(R + v).set_index('ID').iloc[:, 0] for k, v in S.items()})
ybar = 0.115; A = (DD ** 2).mean(); mm = DD.mean(); mse = {k: (1 - pub[k]) ** 2 for k in DD}
b = (A['W2'] - A['W2x.5'] - (mse['W2'] - mse['W2x.5'])) / 2; s_ = mse['W2x.5'] - A['W2x.5'] + 2 * b; vy = s_ - ybar ** 2
rho_o = float(np.mean([((A[k] + s_ - mse[k]) / 2 - mm[k] * ybar) / np.sqrt((A[k] - mm[k] ** 2) * vy) for k in DD]))
rows = []
for nm, (v, t) in cands.items():
    for l in (0.5, 1.0):
        r = {k: wrmse_sc(y, l * v, masks[k]) for k in STRESS}; worst = max(r.values())
        ci = paired_boot(y, l * v, 0.5 * MASKv, masks["dyn75"], cl) if nm != "MASK" or l != 0.5 else None
        p = l * t; a = float((p ** 2).mean()); mp = float(p.mean()); vp = a - mp ** 2
        imp_r = float(np.sqrt(a + s_ - 2 * (rho_o * np.sqrt(max(vp, 0) * vy) + mp * ybar)))
        rows.append(dict(name=nm, lam=l, val_worst=worst, val_dyn75_ci_vs_MASKx05=ci, val_corr_MASK=float(np.corrcoef(v, MASKv)[0, 1]),
                         test_corr_W2x05=float(np.corrcoef(t, DD['W2x.5'])[0, 1]), test_corr_MASK=float(np.corrcoef(t, DD['MASK'])[0, 1]), test_mean=mp, implied_rmse=imp_r))
        pd.DataFrame({"ID": ids, "share_added_vessel": p, "score_added_vessel": p}).to_csv(RESULTS / f"cand_exp1121c_{nm}_x{l}.csv", index=False)
out = dict(auc=auc, top5=top5, auc_wnorm=auc_r, rho_others=rho_o, base_implied_MASKx05=float(np.sqrt(((0.5*Mte)**2).mean() + s_ - 2 * (rho_o*np.sqrt(max(((0.5*Mte)**2).mean()-(0.5*Mte.mean())**2,0)*vy) + 0.5*Mte.mean()*ybar))), rows=rows)
(RESULTS / "exp1121c_adv_blend.json").write_text(json.dumps(out, indent=1, default=float))
print(pd.DataFrame(rows).drop(columns="val_dyn75_ci_vs_MASKx05").round(4).to_string()); print("base", out["base_implied_MASKx05"])
