"""2026-11-27 exp1127l (new axis: training weights moment-tilted so train y has E[y]=.115,E[y2]=.0736 from public identities, scalars only; Test not read; base xent). Derived from exp1127g: y>=0.5 weight x3 on xent base; cross_entropy base + independent small add-ons (shallow leaf7, 3-seed average) on the 0.809 recipe; paired vs REF x0.5 and vs XENT; Test not read. Derived from exp1127d."""
import json, sys, time
sys.path.insert(0, 'code')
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
def fmed(X, k):
    h = k // 2; Xp = np.pad(X, ((0, 0), (0, 0), (h, h)), mode="edge")
    S = np.stack([Xp[:, :, i:i + X.shape[2]] for i in range(k)], 0)
    out = np.nanmedian(S, axis=0); out[~np.isfinite(X)] = np.nan; return out
def fmean3(X):
    Xp = np.pad(X, ((0, 0), (0, 0), (1, 1)), mode="edge")
    out = (Xp[:, :, :-2] + 2 * Xp[:, :, 1:-1] + Xp[:, :, 2:]) / 4; out[~np.isfinite(X)] = np.nan; return out
def tA3(X): return fmed(X, 3)
def tA5(X): return fmed(X, 5)
def tB(X): return fmean3(X)

def bandcorr(X, nb=8):
    """inter-band correlation features on the dB cube (N,T,F); window-internal fixed transform."""
    N, T, Fq = X.shape; e = np.linspace(0, Fq, nb + 1).astype(int)
    B = np.stack([np.nanmean(X[:, :, e[i]:e[i + 1]], axis=2) for i in range(nb)], 2)  # N,T,nb
    out = np.full((N, 5), np.nan)
    for n in range(N):
        b = B[n]; ok = np.isfinite(b).all(1)
        if ok.sum() < 5: continue
        b = b[ok]; d = np.diff(b, axis=1)
        out[n, 0] = np.median(b.std(1)); out[n, 1] = np.median(d.std(1))
        z = b - b.mean(0); sd = z.std(0)
        if (sd > 1e-9).all():
            C = (z.T @ z) / len(z) / np.outer(sd, sd)
            adj = np.diag(C, 1); out[n, 2] = adj.mean(); out[n, 3] = adj.min()
            out[n, 4] = C[np.triu_indices(nb, 2)].mean()
    return pd.DataFrame(out, columns=["spectral_bc_sdband", "spectral_bc_sddiff", "spectral_bc_adjcorr", "spectral_bc_adjmin", "spectral_bc_farcorr"])
GB = None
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
from scipy.optimize import least_squares
def _tilt(yv):
    f=lambda t:[(lambda w:[(w*yv).sum()-.115,(w*yv*yv).sum()-.0736])(np.exp(t[0]*yv+t[1]*yv*yv)/np.exp(t[0]*yv+t[1]*yv*yv).sum())][0]
    return least_squares(f,[-3,0]).x
TT=_tilt(yo); print("tilt",TT,flush=True)
FEATS = {}
def fit_pred(params, hi=1.0):
    if not FEATS:
        FEATS["Ft"] = make_features(Xo); FEATS["Fv"] = {vk: make_features(v["X"]) for vk, v in V.items()}
    Ft, Fv = FEATS["Ft"], FEATS["Fv"]; cs = cols(Ft, G)
    out = {vk: np.full(len(v["y"]), np.nan) for vk, v in V.items()}
    for fold in FOLDS:
        tr = ~np.isin(st, fold)
        w = w1(yo[tr]) * np.where(dyn_old[bgo[tr]] > q50, 3.0, 1.0) * np.where(yo[tr] >= 0.5, abs(hi), 1.0) * (np.exp(TT[0]*yo[tr]+TT[1]*yo[tr]**2) if hi < 0 else 1.0); w /= w.mean()
        mdl = lgb.LGBMRegressor(**params).fit(Ft.loc[tr, cs], yo[tr], sample_weight=w)
        for vk, v in V.items():
            va = v["m"]["station"].isin(fold).to_numpy()
            if va.any(): out[vk][va] = np.clip(mdl.predict(Fv[vk].loc[va, cs]), 0, 1)
    return out
def score(vk, p):
    v = V[vk]; r = {s: wrmse_sc(v["y"], p, v["masks"][s]) for s in STRESS}; r["worst"] = max(r.values()); return r
import hashlib
PX = dict(LGB_PARAMS, objective="cross_entropy")
PSH = dict(PX, num_leaves=7, min_child_samples=200, n_estimators=500)
def avg(ps): return {vk: np.mean([p[vk] for p in ps], 0) for vk in V}
P = {"REF": fit_pred(LGB_PARAMS), "XENT": fit_pred(PX)}; print("base", round(time.time()-t0), flush=True)
P["XW"] = fit_pred(PX, hi=-1.0); print("XW", round(time.time()-t0), flush=True)
ref = {vk: 0.5 * P["REF"][vk] for vk in V}
oof = pd.read_csv(WORK / "oof_v3.csv"); repro = float(np.abs(oof["REF_W2_x0.5"].to_numpy() - ref["val_v3c2"]).max())
v = V["val_v3c2"]; y = v["y"]; blk = v["cl"]
def blocks(p):
    return {b: float(np.sqrt(np.mean((y[blk == b] - p[blk == b]) ** 2))) for b in np.unique(blk) if (blk == b).sum() >= 3}
Bref = blocks(ref["val_v3c2"]); xen = {vk: 0.5 * P["XENT"][vk] for vk in V}; Bx = blocks(xen["val_v3c2"])
res = {"repro": repro, "ref": {vk: score(vk, ref[vk]) for vk in V}, "xent": {vk: score(vk, xen[vk]) for vk in V}, "cands": {}}
for k in ["XENT", "XW"]:
    c = {vk: 0.5 * P[k][vk] for vk in V}
    ci = paired_boot(y, c["val_v3c2"], ref["val_v3c2"], v["masks"]["dyn75"], v["cl"], n=1000)
    cix = paired_boot(y, c["val_v3c2"], xen["val_v3c2"], v["masks"]["dyn75"], v["cl"], n=1000)
    s2, s1 = score("val_v3c2", c["val_v3c2"]), score("val_v3c1", c["val_v3c1"])
    Bc = blocks(c["val_v3c2"]); ks = sorted(Bref); d = np.array([Bc[b] - Bref[b] for b in ks])
    rel = float(d.mean() / np.mean([Bref[b] for b in ks])); z = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    dx = np.array([Bc[b] - Bx[b] for b in ks])
    res["cands"][k] = dict(c2=s2, c1=s1, ci_vs_ref=ci, ci_vs_xent=cix, block_rel_vs_ref=rel, block_z=z, block_rel_vs_xent=float(dx.mean() / np.mean([Bx[b] for b in ks])),
        test_mean_unused=None, pass_a=bool(s2["worst"] < res["ref"]["val_v3c2"]["worst"]), pass_ci=bool(ci[1] < 0), pass_c=bool(s1["worst"] < res["ref"]["val_v3c1"]["worst"]), pass_rel=bool(-rel >= 0.02))
(RESULTS / "exp1127l_tilt_train.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float)); print(round(time.time() - t0))
