"""2026-11-26 non-synthetic per-window decomposition (no learning on Test; Test not read).
Per window: rank-2 NMF on linear (minute x band) with missing mask, share = energy of the 'burstier' component;
plus local-floor spectral subtraction (time-smoothed low quantile). One scale fit on train (sim_train_v3c2) only.
Paired vs MASKx0.5 on val_v3c2. Run: nice -n 19 .venv/bin/python code/exp1126j_window_nmf.py"""
import json, sys
sys.path.insert(0, "code")
import numpy as np
from common import RESULTS
from robust_v3 import load_pool
PI = 0.65
Xva, yva, mva = load_pool("val_v3c2"); Xtr, ytr, mtr = load_pool("train_v3c2")
o = np.load(RESULTS / "exp1121c_valpreds.npz"); P = np.clip(o["MASK"] * 0.5, 0, 1)
def wr(y, p):
    e = (y - p) ** 2; z = y == 0
    return float(np.sqrt(PI * e[z].mean() + (1 - PI) * e[~z].mean()))
def nmf2(X, it=150, seed=0):
    M = (~np.isnan(X)).astype(float); L = np.nan_to_num(10 ** (X / 10), nan=0.0)
    sc = L.sum((1, 2), keepdims=True) / np.maximum(M.sum((1, 2), keepdims=True), 1); L = L / np.maximum(sc, 1e-30)
    N, T, B = L.shape; r = np.random.default_rng(seed)
    W = r.random((N, T, 2)) + .1; H = r.random((N, 2, B)) + .1; eps = 1e-9
    for _ in range(it):
        R = W @ H
        H *= (W.transpose(0, 2, 1) @ (M * L)) / (W.transpose(0, 2, 1) @ (M * R) + eps)
        R = W @ H
        W *= ((M * L) @ H.transpose(0, 2, 1)) / ((M * R) @ H.transpose(0, 2, 1) + eps)
    comp = np.einsum("ntk,nkb,ntb->nk", W, H, M)  # energy per component on observed cells
    # burstier component = larger temporal peak/mean ratio of W
    burst = W.max(1) / (W.mean(1) + eps)
    k = burst.argmax(1); en = comp[np.arange(N), k] / np.maximum(comp.sum(1), eps)
    # flatness gap: if both components similarly bursty, share small
    gap = np.abs(burst[:, 0] - burst[:, 1]) / (burst.max(1))
    return en, en * gap
def floor_sub(X, q=0.3, sm=5):
    L = 10 ** (X / 10); fl = np.nanquantile(L, q, axis=1, keepdims=True)
    # time-local floor: min over sliding window of per-minute band-mean, scaled
    tot = np.nansum(L, 2); N, T = tot.shape; loc = np.empty_like(tot)
    for t in range(T):
        a, b = max(0, t - sm // 2 - 2), min(T, t + sm // 2 + 3); loc[:, t] = np.nanquantile(tot[:, a:b], 0.25, axis=1)
    ex = np.clip(tot - loc, 0, None); return np.nansum(ex, 1) / np.maximum(np.nansum(tot, 1), 1e-30)
res = {}; preds = {}
for name, f in (("nmf2_en", lambda X: nmf2(X)[0]), ("nmf2_gap", lambda X: nmf2(X)[1]), ("localfloor", floor_sub)):
    btr, bva = f(Xtr[:6000]), f(Xva); yt = ytr[:6000]
    s = float((btr * yt).sum() / (btr * btr).sum()); out = {}
    for lam in (1.0, 0.5):
        pv = np.clip(s * bva * lam, 0, 1); out[f"x{lam}"] = wr(yva, pv)
    pv = np.clip(s * bva, 0, 1); preds[name] = pv
    out.update(scale=s, corr_val=float(np.corrcoef(bva, yva)[0, 1]), corr_MASK=float(np.corrcoef(pv, P)[0, 1])); res[name] = out
    print(name, out, flush=True)
ref = wr(yva, P); res["MASKx0.5"] = ref; print("MASK x0.5", ref)
# paired blocks by (station, day) for best candidate vs MASK
import pandas as pd
blk = (mva["station"].astype(str) + "_" + pd.to_datetime(mva["t0"]).dt.date.astype(str)).to_numpy() if "station" in mva else np.arange(len(yva)) // 20
best = min(("nmf2_en", "nmf2_gap", "localfloor"), key=lambda k: res[k]["x1.0"]); pv = preds[best]
z = yva == 0; w = np.where(z, PI / z.sum(), (1 - PI) / (~z).sum())
d = w * ((yva - pv) ** 2 - (yva - P) ** 2)
ub = np.unique(blk); rng = np.random.default_rng(0); idx = {b: np.where(blk == b)[0] for b in ub}
bs = [d[np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])].sum() for _ in range(500)]
res["paired"] = dict(best=best, n_blocks=int(len(ub)), mean_diff_wmse=float(d.sum()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                     per_window_pred=pv[:50].round(4).tolist(), per_window_mask=P[:50].round(4).tolist(), per_window_y=yva[:50].round(4).tolist())
json.dump(res, open(RESULTS / "exp1126j_window_nmf.json", "w"), indent=1); print(res["paired"]["mean_diff_wmse"], res["paired"]["ci95"])
