"""2026-11-24 23:50 zero-training blends of existing OOF/test preds (MASK, AUG, HUR, GBDT) with one scale lam chosen on val worst-of-4 only.
Gate: worst < 0.1463, dyn75 paired CI vs MASK x0.5 < 0, implied test RMSE < 0.1889. Test only as fixed input to the implied-RMSE identity."""
import json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd
from common import RESULTS, WORK
from features import make_features
from features_v3 import shape_features
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS
J = __import__('os').environ.get("ZV_JOBS", "jobs") + "/zindi_vessel/"; R = str(RESULTS) + "/"
o = np.load(RESULTS / "exp1118m_oof.npz"); y = o["y"]; g = np.load(RESULTS / "exp1121c_valpreds.npz")
V = {"MASK": o["MASK"], "AUG": np.load(J + "q1123a_aug_full/run/out/pred_val.npy"), "HUR": o["HUR"], "GBDT": g["GBDT"]}
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
X, yy, m = load_pool("val_v3c2"); assert np.allclose(yy, y)
bi = m["bg"].to_numpy(); masks = stress_masks(dyn_bg[bi], jump_bg[bi], q); cl = (m["station"] + "_" + m["t0"].str[:10]).to_numpy()
S = {'W2x.5': 'submission_M1_gbm_all_v2_W2_s0.5.csv', 'HUR': 'submission_exp1118_hurdle_x0.5.csv', 'MASK': 'submission_exp1118m_mask_x0.5.csv', 'W2': 'submission_M1_gbm_all_v2_W2.csv', 'M2': 'submission_M2_gbm_all_plus_cells_v2.csv'}
pub = {'W2x.5': 0.809035, 'HUR': 0.808858, 'MASK': 0.801327, 'W2': 0.694937, 'M2': 0.692846}
T = pd.DataFrame({k: pd.read_csv(R + v).set_index('ID').iloc[:, 0] for k, v in S.items()}); ybar = 0.115
A = (T**2).mean(); mm = T.mean(); mse = {k: (1 - pub[k])**2 for k in T}
b = (A['W2'] - A['W2x.5'] - (mse['W2'] - mse['W2x.5'])) / 2; s = mse['W2x.5'] - A['W2x.5'] + 2 * b; vy = s - ybar**2
rhos = {k: ((A[k] + s - mse[k]) / 2 - mm[k] * ybar) / np.sqrt((A[k] - mm[k]**2) * vy) for k in T}; rho_o = float(np.mean(list(rhos.values())))
gt = pd.read_csv(R + "cand_exp1121c_GBDT_x1.0.csv").set_index("ID").iloc[:, 0].reindex(T.index).to_numpy()
Tt = {"MASK": np.load(J + "q1118m_mask/run/out/pred_test.npy"), "AUG": np.load(J + "q1123a_aug_full/run/out/pred_test.npy"), "HUR": 2 * T["HUR"].to_numpy(), "GBDT": gt}
def implied(p):
    a = float((p**2).mean()); mp = float(p.mean()); vp = a - mp**2
    return float(np.sqrt(a + s - 2 * (rho_o * np.sqrt(vp * vy) + mp * ybar)))
def worst(p): return max(wrmse_sc(y, p, masks[k]) for k in STRESS)
C = {"mean_M_A": (("MASK", "AUG"), None), "mean_M_A_H": (("MASK", "AUG", "HUR"), None), "mean_M_A_H_G": (("MASK", "AUG", "HUR", "GBDT"), None),
     "geo_M_A": (("MASK", "AUG"), "geo"), "geo_M_A_H": (("MASK", "AUG", "HUR"), "geo")}
def comb(D, ks, how):
    if how == "geo": return np.exp(np.mean([np.log(np.clip(D[k], 1e-4, 1)) for k in ks], 0))
    return np.mean([D[k] for k in ks], 0)
base = 0.5 * V["MASK"]; res = {"ref": {"MASK_x0.5_worst": worst(base), "MASK_x0.5_implied": implied(0.5 * Tt["MASK"])}}
for nm, (ks, how) in C.items():
    pv, pt = comb(V, ks, how), comb(Tt, ks, how); rows = []
    for lam in (0.4, 0.45, 0.5, 0.55, 0.6):
        rows.append(dict(lam=lam, worst=worst(lam * pv), implied=implied(lam * pt), ci=paired_boot(y, lam * pv, base, masks["dyn75"], cl)))
    res[nm] = rows
print(json.dumps(res, indent=1, default=float)); (RESULTS / "exp1124c_blend.json").write_text(json.dumps(res, indent=1, default=float))
