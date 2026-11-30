"""2026-11-27 replication of exp1126k candidate A (k=3 median) with other LGB seeds and other station splits; ref = REF_W2 x0.5 refit under same seed/split. Test not read.
(base: 2026-11-26 14:30 three unmeasured post-processing candidates on the 0.809 recipe (REF_W2: old pool sim_train_v2, W2 weights, M1 features, output x0.5), same 5 station folds, same val_v3c2 / val_v3c1.
A: minute-axis moving median of the dB cube (k=3,5) before features, train and val alike. B: per-window per-band floor (p10) subtraction in dB (window-internal; Test has no file context).
C: output aggregation: power vs amplitude space (p^0.5 / p^2 at lam 0.5 fixed, also sqrt-mean blends) and clip bounds (upper 0.4/0.6, lower 0.02/0.05). Transforms fixed before the run; Test not read.
Gate (robust_v3 rule): worst < ref worst, dyn75 paired CI of (cand - ref) < 0, secondary val_v3c1 worst < ref."""
import json, sys, time
sys.path.insert(0, "code")
import numpy as np, pandas as pd, lightgbm as lgb
from common import RESULTS, WORK
from evaluate import FOLDS, LGB_PARAMS, cols
from features import make_features
from features_v3 import shape_features
from sim_v3 import clean_transient
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS, PI
t0 = time.time()
G = ["level", "temporal", "spectral", "excess"]
def medfilt(X, k):
    h = k // 2; Xp = np.pad(X, ((0, 0), (h, h), (0, 0)), constant_values=np.nan)
    S = np.stack([Xp[:, i:i + X.shape[1]] for i in range(k)], 0)
    out = np.nanmedian(S, axis=0); out[~np.isfinite(X)] = np.nan; return out
def p10(X): return np.nanquantile(X, 0.1, axis=1)
def tA3(X): return medfilt(X, 3)
def tA5(X): return medfilt(X, 5)
GB = None
def tB(X): return X - p10(X)[:, None, :] + GB[None, None, :]
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
old = load_pool("train_v2"); Xo, yo, mo = old
GB = np.nanmean(p10(Xo), axis=0)
dyn_old = make_features(np.load(WORK / "sa_windows.npz")["X"])["temporal_tot_sd"].to_numpy(); q50 = np.quantile(dyn_old, .5)
V = {}
for vk in ["val_v3c2", "val_v3c1"]:
    X, y, m = load_pool(vk); bi = m["bg"].to_numpy()
    V[vk] = dict(X=clean_transient(X)[0], y=y, m=m, masks=stress_masks(dyn_bg[bi], jump_bg[bi], q), cl=(m["station"] + "_" + m["t0"].str[:10]).to_numpy())
st = mo["station"].to_numpy(); bgo = mo["bg"].to_numpy()
def w1(y):
    w = np.ones(len(y)); z = y == 0; w[z] = PI / z.sum(); w[~z] = (1 - PI) / (~z).sum(); return w / w.mean()
def fit_pred(tf, folds, seed):
    Ft = make_features(tf(Xo) if tf else Xo); cs = cols(Ft, G)
    Fv = {vk: make_features(tf(v["X"]) if tf else v["X"]) for vk, v in V.items()}
    out = {vk: np.full(len(v["y"]), np.nan) for vk, v in V.items()}
    for fold in folds:
        tr = ~np.isin(st, fold)
        w = w1(yo[tr]) * np.where(dyn_old[bgo[tr]] > q50, 3.0, 1.0); w /= w.mean()
        mdl = lgb.LGBMRegressor(**dict(LGB_PARAMS, random_state=seed)).fit(Ft.loc[tr, cs], yo[tr], sample_weight=w)
        for vk, v in V.items():
            va = v["m"]["station"].isin(fold).to_numpy()
            if va.any(): out[vk][va] = np.clip(mdl.predict(Fv[vk].loc[va, cs]), 0, 1)
    return out
def score(vk, p):
    v = V[vk]; r = {s: wrmse_sc(v["y"], p, v["masks"][s]) for s in STRESS}; r["worst"] = max(r.values()); return r

CFG = [("seed11_foldsA", FOLDS, 11), ("seed22_foldsB", [["01", "07"], ["05", "02"], ["13", "03"], ["10", "04", "09"], ["06"]], 22),
       ("seed33_foldsC", [["01", "09"], ["05", "04"], ["13", "06"], ["10", "07"], ["02", "03"]], 33)]
res = {}
v = V["val_v3c2"]
for name, folds, seed in CFG:
    assert sorted(sum(folds, [])) == sorted(sum(FOLDS, []))
    R = fit_pred(None, folds, seed); A = fit_pred(tA3, folds, seed)
    ref = {vk: 0.5 * R[vk] for vk in V}; c = {vk: 0.5 * A[vk] for vk in V}
    ci = paired_boot(v["y"], c["val_v3c2"], ref["val_v3c2"], v["masks"]["dyn75"], v["cl"], n=1000)
    s_r2, s_c2, s_r1, s_c1 = score("val_v3c2", ref["val_v3c2"]), score("val_v3c2", c["val_v3c2"]), score("val_v3c1", ref["val_v3c1"]), score("val_v3c1", c["val_v3c1"])
    res[name] = dict(seed=seed, folds=folds, ref_c2=s_r2, A_c2=s_c2, ref_c1=s_r1, A_c1=s_c1, ci_dyn75=ci,
                     a=bool(s_c2["worst"] < s_r2["worst"]), b=bool(ci[1] < 0), c=bool(s_c1["worst"] < s_r1["worst"]))
    print(name, round(time.time() - t0), "s", json.dumps(res[name], default=float), flush=True)
(RESULTS / "exp1127a_k3_replicate.json").write_text(json.dumps(res, indent=1, default=float)); print(round(time.time() - t0))
