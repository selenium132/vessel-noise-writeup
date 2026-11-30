"""2026-11-29 exp1129c (base change: add ship diversity. Train pool = old v3 pool + NEW windows: SA real background + UniqueShip (Zenodo 24511980, CC-BY-4.0) ship minutes, zero_frac 0.5).
Evaluated on the ORIGINAL val_v3c2/val_v3c1 stress sets vs REF (W2 params, old pool), station-fold CV as exp1127l. Test not read. y of new windows is an estimate (classification data)."""
import json, sys, time, glob, os
sys.path.insert(0, 'code')
import numpy as np, pandas as pd, lightgbm as lgb
from common import RESULTS, WORK
from evaluate import FOLDS, LGB_PARAMS, cols
from features import make_features
from features_v3 import shape_features
from sim_v3 import clean_transient
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS, PI
t0 = time.time(); G = ["level", "temporal", "spectral", "excess"]
NN = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
OUT = __import__('os').environ.get("ZV_JOBS", "jobs") + "/zindi_vessel/q1129a_uniqueship/out"
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
Xo, yo, mo = load_pool("train_v2"); st = mo["station"].to_numpy(); bgo = mo["bg"].to_numpy()
sa = np.load(WORK / "sa_windows.npz")["X"]; SAL = np.power(10.0, sa / 10.0)
dyn_old = make_features(sa)["temporal_tot_sd"].to_numpy(); q50 = np.quantile(dyn_old, .5)
bg2st = dict(zip(bgo.tolist(), st.tolist())); keys = np.array(sorted(bg2st))
V = {}
for vk in ["val_v3c2", "val_v3c1"]:
    X, y, m = load_pool(vk); bi = m["bg"].to_numpy()
    V[vk] = dict(X=clean_transient(X)[0], y=y, m=m, masks=stress_masks(dyn_bg[bi], jump_bg[bi], q), cl=(m["station"] + "_" + m["t0"].str[:10]).to_numpy())
# ---- new windows (SA bg + UniqueShip ships)
P = {os.path.basename(f)[8:-4]: np.load(f)["P"] for f in sorted(glob.glob(OUT + "/minutes_*.npz"))}
bgm = P.pop("background"); ships = P
off = np.nanmedian(sa, axis=(0, 1)) - 10 * np.log10(np.median(bgm, axis=0)); Gn = 10 ** (off / 10)
bgm = bgm * Gn; ships = {k: v * Gn for k, v in ships.items()}; bgmed = np.median(bgm, axis=0); cls = sorted(ships)
rng = np.random.default_rng(20261129 + 7); Xn = np.empty((NN, 15, 25)); yn = np.zeros(NN); bgn = np.zeros(NN, int)
for i in range(NN):
    bi = int(keys[rng.integers(len(keys))]); bgn[i] = bi
    B = SAL[bi].copy(); obs = np.isfinite(B); B = np.where(obs, B, 0.0)
    mix, add = B, np.zeros_like(B)
    if rng.random() >= 0.5:
        S = ships[cls[rng.integers(len(cls))]]; k = rng.integers(0, len(S) - 15 + 1)
        E = np.clip(S[k:k + 15] - bgmed, 0, None) * obs; d = int(rng.integers(2, 11)); a = int(rng.integers(0, 15 - d + 1))
        env = np.zeros(15); env[a:a + d] = np.interp(np.arange(d) + .5, [0, d / 2, d], [.2, 1, .2]); A = E * env[:, None]; tot = A.sum()
        if tot > 0: add = A * (10 ** rng.uniform(-2, 0.5) * B.sum() / tot); mix = B + add
    Xn[i] = np.where(obs, 10 * np.log10(np.maximum(mix, 1e-300)), np.nan); yn[i] = add.sum() / mix.sum()
yn = np.clip(yn, 0, 1); stn = np.array([bg2st[b] for b in bgn]); print("new windows", round(time.time() - t0), "y0", (yn == 0).mean(), "Ey", yn.mean(), flush=True)
Ft_o = make_features(Xo); Ft_n = make_features(Xn); Fv = {vk: make_features(v["X"]) for vk, v in V.items()}
cs = cols(Ft_o, G); print("feats", round(time.time() - t0), flush=True)
def w1(y):
    w = np.ones(len(y)); z = y == 0; w[z] = PI / z.sum(); w[~z] = (1 - PI) / (~z).sum(); return w / w.mean()
def run(use_new):
    out = {vk: np.full(len(v["y"]), np.nan) for vk, v in V.items()}
    for fold in FOLDS:
        tr = ~np.isin(st, fold); trn = ~np.isin(stn, fold)
        F = Ft_o.loc[tr, cs]; y = yo[tr]; w = w1(y) * np.where(dyn_old[bgo[tr]] > q50, 3.0, 1.0)
        if use_new:
            F = pd.concat([F, Ft_n.loc[trn, cs]], ignore_index=True); yy = yn[trn]
            wn = w1(yy) * np.where(dyn_old[bgn[trn]] > q50, 3.0, 1.0); y = np.concatenate([y, yy]); w = np.concatenate([w, wn])
        w = w / w.mean(); mdl = lgb.LGBMRegressor(**LGB_PARAMS).fit(F, y, sample_weight=w)
        for vk, v in V.items():
            va = v["m"]["station"].isin(fold).to_numpy()
            if va.any(): out[vk][va] = np.clip(mdl.predict(Fv[vk].loc[va, cs]), 0, 1)
    return out
def score(vk, p):
    v = V[vk]; r = {s: wrmse_sc(v["y"], p, v["masks"][s]) for s in STRESS}; r["worst"] = max(r.values()); return r
R = run(False); print("ref", round(time.time() - t0), flush=True); C = run(True); print("cand", round(time.time() - t0), flush=True)
v = V["val_v3c2"]; res = {"n_new": NN, "ref": {}, "cand": {}}
for s in (0.5, 1.0):
    res["ref"][s] = {vk: score(vk, s * R[vk]) for vk in V}; res["cand"][s] = {vk: score(vk, s * C[vk]) for vk in V}
ci = paired_boot(v["y"], 0.5 * C["val_v3c2"], 0.5 * R["val_v3c2"], v["masks"]["dyn75"], v["cl"], n=1000); res["ci_x0.5_dyn75"] = ci
np.savez(WORK / "exp1129c_valpreds.npz", **{f"{k}_{vk}": a[vk] for k, a in (("R", R), ("C", C)) for vk in V})
(RESULTS / "exp1129c_uniqueship_train.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float)); print(round(time.time() - t0))
