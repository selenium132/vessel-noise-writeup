"""2026-11-22 (1122c) = 1121b + NMF activations fitted on sim_train_v3c2 minute-spectra ONLY (never on Test; Test = fixed transform).
2026-11-21 physics/signal-processing features + (a) non-learned background-percentile subtraction, (b) LightGBM (group split).
Trained on sim_train_v3c2 only. Test.csv enters only as unlabeled input to fixed per-window transforms and descriptive stats
(no fit, calibration, pseudo-label). Judge rule same as exp1121_motion_judge.py (x0.5/x1.0, worst of 4 stresses on val_v3c2, dyn75 paired CI vs MASK).
Run: nice -n 19 .venv/bin/python code/exp1121b_phys_gbdt.py -> results/exp1122c_nmf_gbdt.json"""
import json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from common import DATA, RESULTS, WORK, SEED
from features import make_features, quantile_over_minutes
from features_v3 import shape_features
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS, PI
from sim_v3 import clean_transient

LOW, MID, HIGH = slice(0, 9), slice(9, 19), slice(19, 25)

def phys(X):
    X = np.asarray(X, np.float64); L = 10 ** (X / 10)
    obs = np.isfinite(X).any(axis=2)
    f = {"missing_minutes": (~obs).sum(1).astype(float)}
    p10 = quantile_over_minutes(X, .10); p50 = quantile_over_minutes(X, .50); p90 = quantile_over_minutes(X, .90)
    Lp10 = 10 ** (p10 / 10)
    ex = np.clip(L - Lp10[:, None, :], 0, None)
    tot = 10 * np.log10(np.nansum(L, axis=2)); tot[~obs] = np.nan
    tq = lambda q: quantile_over_minutes(tot[:, :, None], q)[:, 0]
    tmax, tmed, t10, t90 = np.nanmax(tot, 1), tq(.5), tq(.1), tq(.9)
    f.update(tot_max=tmax, tot_med=tmed, tot_p10=t10, tot_p90=t90, tot_peak_over_med=tmax - tmed, tot_med_over_floor=tmed - t10,
             tot_range=tmax - np.nanmin(tot, 1), tot_sd=np.nanstd(tot, 1))
    d = np.diff(tot, axis=1)
    f["win_absdiff_med"] = np.nanmedian(np.abs(d), 1); f["win_absdiff_max"] = np.nanmax(np.abs(d), 1)
    h = tot.shape[1] // 2
    f["half_diff"] = np.nanmean(tot[:, h:], 1) - np.nanmean(tot[:, :h], 1)
    f["peak_pos"] = np.where(obs.any(1), np.nanargmax(np.where(np.isfinite(tot), tot, -1e9), 1), 0) / 14.0
    tl = np.nansum(L, axis=(1, 2)); el = ex.sum(axis=(1, 2))
    f["share_q10"] = el / tl
    for nm, s in (("low", LOW), ("mid", MID), ("high", HIGH)):
        Ls, Es, Fs = np.nansum(L[:, :, s], axis=(1, 2)), ex[:, :, s].sum(axis=(1, 2)), Lp10[:, s].sum(1)
        f[f"share_q10_{nm}"] = Es / np.maximum(Ls, 1e-30)
        f[f"pow_frac_{nm}"] = Ls / tl
        f[f"peak_over_p10_{nm}"] = np.nanmean(np.nanmax(X[:, :, s], 1) - p10[:, s], 1)
        f[f"p10_level_{nm}"] = 10 * np.log10(Fs)
        f[f"p50_over_p10_{nm}"] = np.nanmean(p50[:, s] - p10[:, s], 1)
    f["floor_low_mid"] = f["p10_level_low"] - f["p10_level_mid"]; f["floor_mid_high"] = f["p10_level_mid"] - f["p10_level_high"]
    bm = (~np.isfinite(X)) & obs[:, :, None]; f["band_missing_frac"] = bm.any(1).mean(1)
    for b in (15, 20, 23):
        f[f"peak_b{b}"] = np.nanmax(X[:, :, b], 1) - p50[:, b]
    f["p90_over_p10"] = np.nanmean(p90 - p10, 1)
    return pd.DataFrame(f).replace([np.inf, -np.inf], np.nan)

def clean(X): return clean_transient(X)[0]

Xtr, ytr, mtr = load_pool("train_v3c2"); Xva, yva, mva = load_pool("val_v3c2")
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}); ids = test["ID"]; Xte = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)

from sklearn.decomposition import NMF
def _spec(X):
    L = 10 ** (np.asarray(X, np.float64) / 10); L = np.where(np.isfinite(L), L, np.nan)
    return L / np.nansum(L, axis=2, keepdims=True)
_rs = np.random.default_rng(1122); _sub = _spec(clean(Xtr[_rs.choice(len(Xtr), 3000, replace=False)])).reshape(-1, 25)
_sub = _sub[np.isfinite(_sub).all(1)]; _nmf = NMF(6, init="nndsvda", max_iter=400, random_state=0).fit(_sub)
def nmf_feats(X):
    S = _spec(clean(X)); n = len(S); ok = np.isfinite(S).all(2); H = np.full((n, 15, 6), np.nan)
    flat = S.reshape(-1, 25); good = np.isfinite(flat).all(1); out = np.full((len(flat), 6), np.nan); out[good] = _nmf.transform(flat[good]); H = out.reshape(n, 15, 6)
    f = {}
    for k in range(6):
        f[f"nmf{k}_med"] = np.nanmedian(H[:, :, k], 1); f[f"nmf{k}_max"] = np.nanmax(H[:, :, k], 1); f[f"nmf{k}_p10"] = np.nanquantile(H[:, :, k], .1, axis=1)
        f[f"nmf{k}_max_over_p10"] = f[f"nmf{k}_max"] - f[f"nmf{k}_p10"]
    return pd.DataFrame(f)
_old = phys
def phys(X): return pd.concat([_old(X).reset_index(drop=True), nmf_feats(X).reset_index(drop=True)], axis=1)
Ftr, Fva, Fte = phys(clean(Xtr)), phys(clean(Xva)), phys(clean(Xte))
print("features", Ftr.shape, flush=True)
o = np.load(RESULTS / "exp1118m_oof.npz"); y, REF, HUR, MASK = o["y"], o["REF"], o["HUR"], o["MASK"]; assert np.allclose(y, yva)
# (a) non-learned: share_q10 (background p10 subtraction), one fixed scale fitted on Train by least squares through origin
s = Ftr["share_q10"].fillna(0).to_numpy(); c = float((s * ytr).sum() / (s * s).sum())
NL = c * Fva["share_q10"].fillna(0).to_numpy(); NLte = c * Fte["share_q10"].fillna(0).to_numpy()
# (b) LightGBM, group (station) 5-fold for OOF check on train + full fit for val/test
P = dict(objective="regression", learning_rate=0.03, n_estimators=500, num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.6, reg_lambda=5.0, random_state=SEED, deterministic=True, force_row_wise=True, num_threads=2, verbose=-1)
g = mtr["station"].to_numpy(); oof = np.zeros(len(ytr))
for tr, te in GroupKFold(5).split(Ftr, ytr, g):
    oof[te] = lgb.LGBMRegressor(**P).fit(Ftr.iloc[tr], ytr[tr]).predict(Ftr.iloc[te])
oof_rmse = float(np.sqrt(((oof - ytr) ** 2).mean()))
pv, pt = np.zeros(len(yva)), np.zeros(len(Fte))
for sd in (0, 1, 2):
    m = lgb.LGBMRegressor(**dict(P, random_state=SEED + sd)).fit(Ftr, ytr); pv += m.predict(Fva) / 3; pt += m.predict(Fte) / 3
pv, pt = np.clip(pv, 0, 1), np.clip(pt, 0, 1)
imp = dict(sorted(zip(Ftr.columns, m.feature_importances_.tolist()), key=lambda t: -t[1])[:10])
# stresses (same as judge)
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
bi = mva["bg"].to_numpy(); masks = stress_masks(dyn_bg[bi], jump_bg[bi], q); cl = (mva["station"] + "_" + mva["t0"].str[:10]).to_numpy()
T = {}
for nm, p in (("NL", NL), ("GBDT", pv), ("MASK", MASK), ("HUR", HUR), ("REF", REF)):
    for lam in (0.5, 1.0):
        r = {k: wrmse_sc(y, lam * p, masks[k]) for k in STRESS}; r["worst"] = max(r.values()); T[f"{nm}_x{lam}"] = r
ci = {f"{n}{l}_vs_MASK": paired_boot(y, l * p, 0.5 * MASK, masks["dyn75"], cl) for n, p in (("NL", NL), ("GBDT", pv)) for l in (0.5, 1.0)}
# test side: correlation with submissions + implied RMSE (exp1120_calib identities)
R = str(RESULTS) + "/"
S = {'W2x.5': 'submission_M1_gbm_all_v2_W2_s0.5.csv', 'HUR': 'submission_exp1118_hurdle_x0.5.csv', 'MASK': 'submission_exp1118m_mask_x0.5.csv', 'W2': 'submission_M1_gbm_all_v2_W2.csv', 'M2': 'submission_M2_gbm_all_plus_cells_v2.csv'}
pub = {'W2x.5': 0.809035, 'HUR': 0.808858, 'MASK': 0.801327, 'W2': 0.694937, 'M2': 0.692846}
D = pd.DataFrame({k: pd.read_csv(R + v).set_index('ID').iloc[:, 0] for k, v in S.items()}); assert (D.index.astype(str) == ids.astype(str)).all()
ybar = 0.115; A = (D ** 2).mean(); mm = D.mean(); mse = {k: (1 - pub[k]) ** 2 for k in D}
b = (A['W2'] - A['W2x.5'] - (mse['W2'] - mse['W2x.5'])) / 2; s_ = mse['W2x.5'] - A['W2x.5'] + 2 * b; vy = s_ - ybar ** 2
rhos = {k: float(((A[k] + s_ - mse[k]) / 2 - mm[k] * ybar) / np.sqrt((A[k] - mm[k] ** 2) * vy)) for k in D}
rho_o = float(np.mean(list(rhos.values())))
test_corr = {}; implied = {}
for nm, t in (("NL", NLte), ("GBDT", pt)):
    test_corr[nm] = {k: float(np.corrcoef(t, D[k].to_numpy())[0, 1]) for k in D}
    for l in (0.5, 1.0):
        p = l * t; a = float((p ** 2).mean()); mp = float(p.mean()); vp = a - mp ** 2
        B = rho_o * np.sqrt(max(vp, 0) * vy) + mp * ybar; implied[f"{nm}_x{l}"] = dict(rms=float(np.sqrt(a)), mean=mp, implied_rmse_rho_others=float(np.sqrt(a + s_ - 2 * B)))
val_corr = {"NL_MASK": float(np.corrcoef(NL, MASK)[0, 1]), "GBDT_MASK": float(np.corrcoef(pv, MASK)[0, 1]), "GBDT_REF": float(np.corrcoef(pv, REF)[0, 1]),
            "NL_GBDT": float(np.corrcoef(NL, pv)[0, 1])}
out = dict(scale_NL=c, oof_rmse_train_group=oof_rmse, importance_top10=imp, val_worst_table=T, dyn75_ci_vs_MASKx05=ci, val_corr=val_corr, test_corr=test_corr, implied=implied, rho_others=rho_o, n_feat=Ftr.shape[1])
(RESULTS / "exp1122c_nmf_gbdt.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
for nm, t in (("NL", NLte), ("GBDT", pt)):
    for l in (0.5, 1.0): pd.DataFrame({"ID": ids, "share_added_vessel": l * t, "score_added_vessel": l * t}).to_csv(RESULTS / f"cand_exp1122c_{nm}_x{l}.csv", index=False)
