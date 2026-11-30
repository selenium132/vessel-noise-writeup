"""2026-11-26 14:30 three unmeasured post-processing candidates on the 0.809 recipe (REF_W2: old pool sim_train_v2, W2 weights, M1 features, output x0.5), same 5 station folds, same val_v3c2 / val_v3c1.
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
def fit_pred(tf):
    Ft = make_features(tf(Xo) if tf else Xo); cs = cols(Ft, G)
    Fv = {vk: make_features(tf(v["X"]) if tf else v["X"]) for vk, v in V.items()}
    out = {vk: np.full(len(v["y"]), np.nan) for vk, v in V.items()}
    for fold in FOLDS:
        tr = ~np.isin(st, fold)
        w = w1(yo[tr]) * np.where(dyn_old[bgo[tr]] > q50, 3.0, 1.0); w /= w.mean()
        mdl = lgb.LGBMRegressor(**LGB_PARAMS).fit(Ft.loc[tr, cs], yo[tr], sample_weight=w)
        for vk, v in V.items():
            va = v["m"]["station"].isin(fold).to_numpy()
            if va.any(): out[vk][va] = np.clip(mdl.predict(Fv[vk].loc[va, cs]), 0, 1)
    return out
def score(vk, p):
    v = V[vk]; r = {s: wrmse_sc(v["y"], p, v["masks"][s]) for s in STRESS}; r["worst"] = max(r.values()); return r
P = {}
for name, tf in [("REFrefit", None), ("A_med3", tA3), ("A_med5", tA5), ("B_p10sub", tB)]:
    P[name] = fit_pred(tf); print(name, round(time.time() - t0), "s", flush=True)
ref = {vk: 0.5 * P["REFrefit"][vk] for vk in V}
oof = pd.read_csv(WORK / "oof_v3.csv"); repro = float(np.abs(oof["REF_W2_x0.5"].to_numpy() - ref["val_v3c2"]).max())
cand = {k: {vk: 0.5 * P[k][vk] for vk in V} for k in ["A_med3", "A_med5", "B_p10sub"]}
base = P["REFrefit"]
for lam in (0.5,):
    cand["C_amp_sqrt"] = {vk: 0.5 * np.sqrt(base[vk]) for vk in V}
    cand["C_pow_sq"] = {vk: 0.5 * base[vk] ** 2 for vk in V}
    cand["C_mix"] = {vk: 0.25 * base[vk] + 0.25 * np.sqrt(base[vk]) for vk in V}
    for hi in (0.4, 0.6): cand[f"C_cliphi{hi}"] = {vk: np.minimum(ref[vk], hi) for vk in V}
    for lo in (0.02, 0.05): cand[f"C_clip_lo{lo}"] = {vk: np.where(ref[vk] < lo, 0, ref[vk]) for vk in V}
res = {"repro_max_abs_diff_vs_oof_v3": repro, "ref": {vk: score(vk, ref[vk]) for vk in V}, "n_fit_cands": 3, "cands": {}}
v = V["val_v3c2"]
for k, c in cand.items():
    ci = paired_boot(v["y"], c["val_v3c2"], ref["val_v3c2"], v["masks"]["dyn75"], v["cl"], n=1000)
    s2, s1 = score("val_v3c2", c["val_v3c2"]), score("val_v3c1", c["val_v3c1"])
    res["cands"][k] = dict(c2=s2, c1=s1, ci_dyn75=ci, a=bool(s2["worst"] < res["ref"]["val_v3c2"]["worst"]), b=bool(ci[1] < 0), c=bool(s1["worst"] < res["ref"]["val_v3c1"]["worst"]))
    res["cands"][k]["win"] = res["cands"][k]["a"] and res["cands"][k]["b"] and res["cands"][k]["c"]
(RESULTS / "exp1126k_postproc3.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float)); print(round(time.time() - t0))
