"""Build submit-check eval (paired by (station,day) cluster, dyn75 mask, candidate rank_M+G_0.3 x0.5 vs MASK x0.5) from exp1121c_valpreds.npz."""
import sys, json, hashlib
sys.path.insert(0, "code")
import numpy as np
from common import RESULTS, WORK
from features import make_features
from features_v3 import shape_features
from robust_v3 import load_pool, stress_masks, wrmse_sc, STRESS
Xva, yva, mva = load_pool("val_v3c2"); V = np.load(RESULTS / "exp1121c_valpreds.npz")
cand = 0.5 * V["rank_M_G_0.3"]; base = 0.5 * V["MASK"]
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
bi = mva["bg"].to_numpy(); masks = stress_masks(dyn_bg[bi], jump_bg[bi], q); cl = (mva["station"] + "_" + mva["t0"].str[:10]).to_numpy()
cs, bs = [], []
for c in np.unique(cl):
    k = cl == c; a = wrmse_sc(yva[k], cand[k], masks["dyn75"][k]); b = wrmse_sc(yva[k], base[k], masks["dyn75"][k])
    if np.isfinite(a) and np.isfinite(b): cs.append(a); bs.append(b)
sha = hashlib.sha256(open(RESULTS / "cand_exp1121c_rank_M+G_0.3_x0.5.csv", "rb").read()).hexdigest()
worst = max(wrmse_sc(yva, cand, masks[k]) for k in STRESS)
ev = {"kind": "paired", "metric": "rmse", "direction": "min", "candidate": "rank_M+G_0.3_x0.5", "baseline": "MASK_x0.5", "candidate_scores": cs, "baseline_scores": bs, "artifact_sha256": sha, "local_score": worst}
json.dump(ev, open(__import__('os').environ.get("ZV_EVAL_OUT", "eval_out.json"), "w")); print(len(cs), np.mean(cs), np.mean(bs), worst)
