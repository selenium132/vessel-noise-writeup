"""2026-11-22 audit (no training of predictors on Test; Test only as unlabeled input to fixed transforms; nothing submitted).
A (Neon 7): sim label definition vs organiser formula; rank-avg marginal check.
B (Neon 9): univariate AUC sim vs Test, AUC after dropping top-k features.
C (Neon 8): sim-independent baseline: per-window excess-over-floor share, scale fitted on nothing (raw); sim val RMSE as diagnostic, Test corr vs existing preds."""
import sys, json
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import DATA, RESULTS, WORK
from features import make_features, excess_share
rng = np.random.default_rng(0)
out = {}
d = np.load(WORK / "sim_train_v3c2.npz"); X, y = d["X"], d["y"]
idx = rng.choice(len(X), 4500, replace=False); Xs, ys = X[idx], y[idx]
Xt = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}).drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
# A: definition. cells observed fraction; whole-minute missingness; y range
def miss(Z): 
    m = ~np.isfinite(Z); return {"cell_nan_frac": float(m.mean()), "win_with_nan": float(m.any(axis=(1,2)).mean()), "partial_minute_nan": float((m.any(axis=2) & ~m.all(axis=2)).mean()), "mean_missing_min": float(m.all(axis=2).sum(1).mean())}
out["A_missing_sim"] = miss(Xs); out["A_missing_test"] = miss(Xt)
out["A_y_sim"] = {"mean": float(ys.mean()), "zero": float((ys==0).mean()), "max": float(ys.max())}
p = pd.read_csv(RESULTS / "submission_M1_gbm_all_v2_W2_s0.5.csv").iloc[:,1].to_numpy()
# rank-avg marginal: candidate rank files should have MASK's marginal
a = pd.read_csv(RESULTS / "cand_exp1121c_rank_M+G_0.3_x0.5.csv").iloc[:,1].to_numpy(); b = pd.read_csv(RESULTS / "cand_exp1121c_MASK_x0.5.csv").iloc[:,1].to_numpy()
out["A_rank_vs_mask_sorted_maxabs"] = float(np.abs(np.sort(a)-np.sort(b)).max()); out["A_rank_in_01"] = [float(a.min()), float(a.max())]
# B
Fs, Ft = make_features(Xs), make_features(Xt)
uni = {c: roc_auc_score(np.r_[np.zeros(len(Fs)), np.ones(len(Ft))], np.r_[Fs[c].fillna(-1e9), Ft[c].fillna(-1e9)]) for c in Fs.columns}
u = pd.Series(uni); u2 = (u-0.5).abs().sort_values(ascending=False)
out["B_uni_top10"] = {k: round(float(u[k]),3) for k in u2.index[:10]}
D = pd.concat([Fs, Ft]); lab = np.r_[np.zeros(len(Fs)), np.ones(len(Ft))]
def adv(cols):
    oof = np.zeros(len(D)); imp = pd.Series(0.0, cols)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(D, lab):
        m = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=4).fit(D.iloc[tr][cols], lab[tr])
        oof[te] = m.predict_proba(D.iloc[te][cols])[:,1]; imp += m.booster_.feature_importance("gain")
    return roc_auc_score(lab, oof), imp.sort_values(ascending=False)
cols = list(D.columns); auc0, imp = adv(cols); out["B_auc_all"] = auc0; order = list(imp.index)
drop = {}
for k in (3, 10, 25):
    c2 = [c for c in cols if c not in order[:k]]; drop[k] = adv(c2)[0]
out["B_auc_drop_topk"] = {str(k): float(v) for k, v in drop.items()}
fam = lambda c: c.rsplit("_b", 1)[0] if "_b" in c else c
fams = ['missing_minutes','temporal_peak','temporal_tot_smooth','level_med','temporal_range','temporal_sd']; fams=[f for f in fams if any(fam(c)==f for c in cols)]; res = {}
for f in fams:
    c2 = [c for c in cols if fam(c) != f]; res[f] = adv(c2)[0]
out["B_auc_drop_family"] = {k: round(float(v),3) for k, v in sorted(res.items(), key=lambda kv: kv[1])[:8]}
# C
for q in (0.1, 0.25, 0.5):
    Ls, Lt = np.power(10, Xs/10), np.power(10, Xt/10)
    es, et = excess_share(Ls, q), excess_share(Lt, q)
    r = {"sim_corr_y": float(np.corrcoef(np.nan_to_num(es), ys)[0,1]), "sim_rmse_raw": float(np.sqrt(np.mean((np.nan_to_num(es)-ys)**2))), "test_mean": float(np.nanmean(et)), "sim_mean": float(np.nanmean(es)),
         "test_corr_W2x.5": float(np.corrcoef(np.nan_to_num(et), p)[0,1]), "test_corr_MASK": float(np.corrcoef(np.nan_to_num(et), b)[0,1])}
    out[f"C_excess_q{q}"] = r
print(json.dumps(out, indent=1)); (RESULTS / "exp1122_audit.json").write_text(json.dumps(out, indent=1))
