"""2026-11-26 (1) format/scale/leak recheck of the 0.1463-vs-public gap, (2) definition-based band-ratio features + Ridge / HistGradientBoosting.
Trained on sim_train_v3c2 only. Test.csv enters only as unlabeled input to fixed per-window transforms. Judge as exp1121b (worst of 4 stresses on val_v3c2, dyn75 paired CI vs MASK x0.5).
Run: nice -n 19 .venv/bin/python code/exp1126a_gap_and_bandratio.py -> results/exp1126a_gap_and_bandratio.json"""
import json, sys, glob
sys.path.insert(0, "code")
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from common import DATA, RESULTS, WORK, SEED
from features import make_features
from features_v3 import shape_features
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS
from sim_v3 import clean_transient

out = {}
# ---------- (1a) format / scale check of every candidate and submission csv
ss = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str}); ids = ss["ID"]
fmt = {}
for f in sorted(glob.glob(str(RESULTS / "submission_*.csv")) + glob.glob(str(RESULTS / "cand_*.csv"))):
    d = pd.read_csv(f, dtype={"ID": str}); c = d.columns[1:]
    v = d[c].to_numpy(float)
    fmt[f.split("/")[-1]] = bool(len(d) == len(ss) and (d["ID"].values == ids.values).all() and np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 and len(c) == 2 and np.allclose(v[:, 0], v[:, 1]))
out["format_ok_all"] = bool(all(fmt.values())); out["n_files"] = len(fmt); out["format_bad"] = [k for k, ok in fmt.items() if not ok]
out["sample_cols"] = ss.columns.tolist(); out["sample_defaults"] = [float(ss.iloc[0, 1]), float(ss.iloc[0, 2])]
# ---------- (1b) leak: drop val windows whose station-day (or station) appears in train; recompute MASK x0.5 worst
Xtr, ytr, mtr = load_pool("train_v3c2"); Xva, yva, mva = load_pool("val_v3c2")
o = np.load(RESULTS / "exp1118m_oof.npz"); y, REF, HUR, MASK = o["y"], o["REF"], o["HUR"], o["MASK"]; assert np.allclose(y, yva)
sd_tr = set((mtr["station"] + "_" + mtr["t0"].str[:10]).tolist()); sd_va = (mva["station"] + "_" + mva["t0"].str[:10]).to_numpy()
shared = np.array([s in sd_tr for s in sd_va]); st_shared = mva["station"].isin(set(mtr["station"])).to_numpy()
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
bi = mva["bg"].to_numpy(); masks = stress_masks(dyn_bg[bi], jump_bg[bi], q); cl = (mva["station"] + "_" + mva["t0"].str[:10]).to_numpy()
def worst(p, extra=None):
    r = {}
    for k in STRESS:
        m = masks[k] if extra is None else masks[k] & extra
        r[k] = wrmse_sc(y, p, m)
    r["worst"] = float(np.nanmax(list(r.values()))); return r
out["leak"] = {"n_val": int(len(y)), "n_val_stationday_in_train": int(shared.sum()), "n_val_station_in_train": int(st_shared.sum()),
               "MASKx0.5_all_val": worst(0.5 * MASK), "MASKx0.5_without_shared_stationday": worst(0.5 * MASK, ~shared)}
# clip / scale sensitivity of the local metric: hard clip of 0.5*MASK at [0,1] and rounding
out["clip"] = {"clip01": worst(np.clip(0.5 * MASK, 0, 1)), "min_max_pred": [float((0.5 * MASK).min()), float((0.5 * MASK).max())]}
# ---------- (2) band-ratio features
LOW, MID, HIGH = slice(0, 9), slice(9, 19), slice(19, 25)
def bandfeat(X):
    X = np.asarray(X, np.float64); L = 10 ** (X / 10); obs = np.isfinite(X).any(axis=2)
    Lm = np.where(np.isfinite(L), L, np.nan)
    f = {"missing_min": (~obs).sum(1).astype(float)}
    # background by per-band minute-minimum / p10 / p25 (linear), excess = L - background (clip 0)
    bg = {"min": np.nanmin(Lm, 1), "p10": np.nanpercentile(Lm, 10, axis=1), "p25": np.nanpercentile(Lm, 25, axis=1)}
    tot = np.nansum(Lm, axis=(1, 2)) + 1e-30
    for nm, B in bg.items():
        E = np.clip(Lm - B[:, None, :], 0, None); Eb = np.nansum(E, axis=1)  # (n,25) excess energy per band
        Et = Eb.sum(1) + 1e-30; f[f"share_{nm}"] = Et / tot
        for i in range(25): f[f"{nm}_eband{i}"] = Eb[:, i] / Et   # band-energy ratio of the excess (scale-free)
        for lab, s in (("lo", LOW), ("mi", MID), ("hi", HIGH)):
            f[f"{nm}_share_{lab}"] = Eb[:, s].sum(1) / (np.nansum(Lm[:, :, s], axis=(1, 2)) + 1e-30)
        f[f"{nm}_peakmin_ratio"] = np.nanmax(np.nansum(E, 2), 1) / Et
    Lb = np.nansum(Lm, axis=1); Lbt = Lb.sum(1, keepdims=True) + 1e-30
    for i in range(25): f[f"pow_ratio{i}"] = Lb[:, i] / Lbt[:, 0]
    for lab, s in (("lo", LOW), ("mi", MID), ("hi", HIGH)): f[f"powfrac_{lab}"] = Lb[:, s].sum(1) / Lbt[:, 0]
    return pd.DataFrame(f).replace([np.inf, -np.inf], np.nan)
cl_ = lambda X: clean_transient(X)[0]
Ftr, Fva = bandfeat(cl_(Xtr)), bandfeat(cl_(Xva))
test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str}); Xte = test.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25); Fte = bandfeat(cl_(Xte))
med = Ftr.median(); Ftr, Fva, Fte = Ftr.fillna(med), Fva.fillna(med), Fte.fillna(med)
def tf(F):  # log-ish scaling for Ridge: share columns -> log, ratios -> sqrt
    G = F.copy()
    for c in G.columns:
        if c == "missing_min": continue
        G[c] = np.sqrt(np.clip(G[c], 0, None))
    return G
mu, sg = tf(Ftr).mean(), tf(Ftr).std().replace(0, 1)
Z = lambda F: ((tf(F) - mu) / sg).to_numpy()
rid = RidgeCV(alphas=np.logspace(-1, 3, 9)).fit(Z(Ftr), ytr); pr_v, pr_t = np.clip(rid.predict(Z(Fva)), 0, 1), np.clip(rid.predict(Z(Fte)), 0, 1)
g = mtr["station"].to_numpy(); oof = np.zeros(len(ytr))
HP = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=5.0, random_state=SEED)
for a, b in GroupKFold(5).split(Ftr, ytr, g): oof[b] = HistGradientBoostingRegressor(**HP).fit(Ftr.iloc[a], ytr[a]).predict(Ftr.iloc[b])
pg_v, pg_t = np.zeros(len(y)), np.zeros(len(Fte))
for sd in (0, 1, 2):
    m = HistGradientBoostingRegressor(**dict(HP, random_state=SEED + sd)).fit(Ftr, ytr); pg_v += m.predict(Fva) / 3; pg_t += m.predict(Fte) / 3
pg_v, pg_t = np.clip(pg_v, 0, 1), np.clip(pg_t, 0, 1)
out["n_feat"] = int(Ftr.shape[1]); out["ridge_alpha"] = float(rid.alpha_); out["hgb_oof_rmse_train_group"] = float(np.sqrt(((oof - ytr) ** 2).mean()))
# local table + paired CI vs MASK x0.5 (dyn75)
T, CI = {}, {}
for nm, p in (("RIDGE", pr_v), ("HGB", pg_v), ("MASK", MASK)):
    for lam in (0.5, 1.0): T[f"{nm}_x{lam}"] = worst(lam * p)
    if nm != "MASK":
        for lam in (0.5, 1.0): CI[f"{nm}_x{lam}_vs_MASKx0.5"] = paired_boot(y, lam * p, 0.5 * MASK, masks["dyn75"], cl)
out["val_worst_table"] = T; out["dyn75_ci_vs_MASKx05"] = CI
# test-side: correlation with MASK submission + implied RMSE identity (exp1120_calib / exp1121b)
R = str(RESULTS) + "/"
S = {'W2x.5': 'submission_M1_gbm_all_v2_W2_s0.5.csv', 'HUR': 'submission_exp1118_hurdle_x0.5.csv', 'MASK': 'submission_exp1118m_mask_x0.5.csv', 'W2': 'submission_M1_gbm_all_v2_W2.csv', 'M2': 'submission_M2_gbm_all_plus_cells_v2.csv'}
pub = {'W2x.5': 0.809035, 'HUR': 0.808858, 'MASK': 0.801327, 'W2': 0.694937, 'M2': 0.692846}
D = pd.DataFrame({k: pd.read_csv(R + v).set_index('ID').iloc[:, 0] for k, v in S.items()}); assert (D.index.astype(str) == ids.astype(str)).all()
ybar = 0.115; A = (D ** 2).mean(); mm = D.mean(); mse = {k: (1 - pub[k]) ** 2 for k in D}
b = (A['W2'] - A['W2x.5'] - (mse['W2'] - mse['W2x.5'])) / 2; s_ = mse['W2x.5'] - A['W2x.5'] + 2 * b; vy = s_ - ybar ** 2
rhos = {k: float(((A[k] + s_ - mse[k]) / 2 - mm[k] * ybar) / np.sqrt((A[k] - mm[k] ** 2) * vy)) for k in D}; rho_o = float(np.mean(list(rhos.values())))
out["rho_others"] = rho_o; out["test_corr_MASK"] = {}; out["implied"] = {}
for nm, t in (("RIDGE", pr_t), ("HGB", pg_t)):
    out["test_corr_MASK"][nm] = float(np.corrcoef(t, D["MASK"].to_numpy())[0, 1])
    for l in (0.5, 1.0):
        p = l * t; a = float((p ** 2).mean()); mp = float(p.mean()); vp = a - mp ** 2; B = rho_o * np.sqrt(max(vp, 0) * vy) + mp * ybar
        out["implied"][f"{nm}_x{l}"] = dict(mean=mp, implied_rmse=float(np.sqrt(a + s_ - 2 * B)))
(RESULTS / "exp1126a_gap_and_bandratio.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
