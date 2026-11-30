"""2026-11-25 per-station optimal shrink on val_v3c2 (existing OOF, zero training, Test not read).
Question: is a single global lam (0.5) right across stations, or does the best lam vary so that a
station-conditioned shrink (station id is a fixed per-window attribute) is a different base from a global one?
Nested: lam per station chosen on other (station,day) folds, judged on held-out fold; worst of 4 stresses."""
import json, sys
sys.path.insert(0, "code")
import numpy as np
from common import RESULTS, WORK
from features import make_features
from features_v3 import shape_features
from robust_v3 import load_pool, stress_masks, wrmse_sc, paired_boot, STRESS
o = np.load(RESULTS / "exp1118m_oof.npz"); y = o["y"]; p = o["MASK"]
bgc = np.load(WORK / "sa_windows_clean.npz"); Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn_bg, .5)), "dyn75": float(np.quantile(dyn_bg, .75)), "jump75": float(np.quantile(jump_bg, .75))}
X, yy, m = load_pool("val_v3c2"); assert np.allclose(yy, y)
bi = m["bg"].to_numpy(); masks = stress_masks(dyn_bg[bi], jump_bg[bi], q)
st = m["station"].to_numpy(); cl = (m["station"] + "_" + m["t0"].str[:10]).to_numpy()
LAM = np.round(np.arange(0.3, 1.21, 0.1), 2)
def mse(idx, lam): return float(np.mean((y[idx] - np.clip(lam * p[idx], 0, 1)) ** 2))
res = {"per_station": {}}
for s in np.unique(st):
    idx = np.where(st == s)[0]
    errs = {float(l): mse(idx, l) for l in LAM}; b = min(errs, key=errs.get)
    res["per_station"][s] = dict(n=int(len(idx)), mean_y=float(y[idx].mean()), mean_p=float(p[idx].mean()), best_lam=b, rmse_best=errs[b] ** .5, rmse_lam05=errs[0.5] ** .5)
u = np.unique(cl); rng = np.random.default_rng(0); fo_of = dict(zip(u, rng.permutation(len(u)) % 5)); fo = np.array([fo_of[c] for c in cl])
out = np.zeros_like(p)
for k in range(5):
    tr = fo != k; te = np.where(fo == k)[0]
    lam_s = {}
    for s in np.unique(st):
        ii = np.where(tr & (st == s))[0]
        lam_s[s] = min(LAM, key=lambda l: mse(ii, l)) if len(ii) >= 30 else 0.5
    out[te] = np.clip(np.array([lam_s[s] for s in st[te]]) * p[te], 0, 1)
r = {s: wrmse_sc(y, out, masks[s]) for s in STRESS}; r["worst"] = max(r.values())
b = {s: wrmse_sc(y, 0.5 * p, masks[s]) for s in STRESS}; b["worst"] = max(b.values())
res["nested_station_lam"] = r; res["base_x0.5"] = b
res["ci_dyn75_vs_x0.5"] = paired_boot(y, out, 0.5 * p, masks["dyn75"], cl)
(RESULTS / "exp1125a_station_lam.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))
