"""2026-11-24 nested zero-training post-processing on existing OOF. Rule fixed beforehand: params chosen inside train folds (group = station_day, 5 folds) by worst-of-4-stress RMSE; judged on nested held-out predictions: worst < 0.1463, dyn75 paired CI vs MASK x0.5 below 0, implied test RMSE < 0.1889. Test used only as fixed-transform input to the implied-RMSE identity (params from val only)."""
import json, sys, itertools
sys.path.insert(0, "code")
import numpy as np, pandas as pd
from common import RESULTS, WORK
from features import make_features
from features_v3 import shape_features
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS
J = __import__('os').environ.get("ZV_JOBS", "jobs") + "/zindi_vessel/"
o = np.load(RESULTS / "exp1118m_oof.npz"); y = o["y"]
AUG = np.load(J + "q1123a_aug_full/run/out/pred_val.npy")
P = {"MASK": o["MASK"], "AUG": AUG, "REF": o["REF"], "HUR": o["HUR"]}
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
X, yy, m = load_pool("val_v3c2"); assert np.allclose(yy, y)
bi = m["bg"].to_numpy(); masks = stress_masks(dyn_bg[bi], jump_bg[bi], q); cl = (m["station"] + "_" + m["t0"].str[:10]).to_numpy()
def f(p, lam, g, t, d):
    z = np.clip(lam * np.clip(p, 0, 1) ** g - d, 0, 1); z[z < t] = 0; return z
GRID = list(itertools.product((0.4, 0.5, 0.6, 0.75, 1.0), (0.7, 1.0, 1.5, 2.0), (0, 0.02, 0.05, 0.1), (0, 0.02, 0.05)))
def worst(yv, pv, idx):
    return max(wrmse_sc(yv, pv, masks[s][idx]) for s in STRESS)
def sel(p, idx):
    best = min(GRID, key=lambda a: worst(y[idx], f(p[idx], *a), idx)); return best
u = np.unique(cl); rng = np.random.default_rng(0); fold_of = dict(zip(u, rng.permutation(len(u)) % 5)); fo = np.array([fold_of[c] for c in cl])
res = {}; nested = {}
for nm, p in P.items():
    out = np.zeros_like(p); chosen = []
    for k in range(5):
        tr = np.where(fo != k)[0]; te = np.where(fo == k)[0]
        a = sel(p, tr); chosen.append(a); out[te] = f(p[te], *a)
    nested[nm] = out
    allidx = np.arange(len(y)); full = sel(p, allidx)
    r = {s: wrmse_sc(y, out, masks[s]) for s in STRESS}; r["worst"] = max(r.values())
    base = {s: wrmse_sc(y, 0.5 * p, masks[s]) for s in STRESS}; base["worst"] = max(base.values())
    res[nm] = dict(nested=r, base_x0_5=base, chosen_per_fold=chosen, full_params=full)
ci = {nm: paired_boot(y, nested[nm], 0.5 * P["MASK"], masks["dyn75"], cl) for nm in P}
# implied test RMSE (exp1120_calib identities)
R = str(RESULTS) + "/"
S = {'W2x.5': 'submission_M1_gbm_all_v2_W2_s0.5.csv', 'HUR': 'submission_exp1118_hurdle_x0.5.csv', 'MASK': 'submission_exp1118m_mask_x0.5.csv', 'W2': 'submission_M1_gbm_all_v2_W2.csv', 'M2': 'submission_M2_gbm_all_plus_cells_v2.csv'}
pub = {'W2x.5': 0.809035, 'HUR': 0.808858, 'MASK': 0.801327, 'W2': 0.694937, 'M2': 0.692846}
T = pd.DataFrame({k: pd.read_csv(R + v).set_index('ID').iloc[:, 0] for k, v in S.items()}); ybar = 0.115
A = (T**2).mean(); mm = T.mean(); mse = {k: (1 - pub[k])**2 for k in T}
b = (A['W2'] - A['W2x.5'] - (mse['W2'] - mse['W2x.5'])) / 2; s = mse['W2x.5'] - A['W2x.5'] + 2 * b; vy = s - ybar**2
rhos = {k: ((A[k] + s - mse[k]) / 2 - mm[k] * ybar) / np.sqrt((A[k] - mm[k]**2) * vy) for k in T}; rho_o = float(np.mean(list(rhos.values())))
tp = {"MASK": np.load(J + "q1118m_mask/run/out/pred_test.npy"), "AUG": np.load(J + "q1123a_aug_full/run/out/pred_test.npy"), "HUR": 2 * T["HUR"].to_numpy()}
def implied(p):
    a = float((p**2).mean()); mp = float(p.mean()); vp = a - mp**2
    return float(np.sqrt(a + s - 2 * (rho_o * np.sqrt(vp * vy) + mp * ybar)))
for nm in tp:
    res[nm]["implied_base_x0.5"] = implied(0.5 * tp[nm]); res[nm]["implied_postproc"] = implied(f(tp[nm], *res[nm]["full_params"])); res[nm]["test_mean_post"] = float(f(tp[nm], *res[nm]["full_params"]).mean())
for nm in P: res[nm]["ci_dyn75_vs_MASKx0.5"] = ci[nm]
(RESULTS / "exp1124b_postproc.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))
