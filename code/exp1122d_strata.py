"""2026-11-22 (1) stratified val error of MASKx0.5 (public-best proxy) (2) learning-free rolling-low-quantile background baseline (3) adv top features.
Test untouched except fixed-transform stats. Run: nice -n 19 .venv/bin/python code/exp1122d_strata.py"""
import json, sys
sys.path.insert(0, "code")
import numpy as np, pandas as pd
from common import RESULTS, WORK
from robust_v3 import load_pool
PI = 0.65
Xva, yva, mva = load_pool("val_v3c2"); Xtr, ytr, mtr = load_pool("train_v3c2")
o = np.load(RESULTS / "exp1121c_valpreds.npz"); P = np.clip(o["MASK"] * 0.5, 0, 1)
e = (yva - P) ** 2; z = yva == 0
def wr(keep):
    a, b = keep & z, keep & ~z
    if a.sum() == 0 or b.sum() == 0: return np.nan
    return float(np.sqrt(PI * e[a].mean() + (1 - PI) * e[b].mean()))
w = np.where(z, PI / z.sum(), (1 - PI) / (~z).sum()); tot = (w * e).sum()
nanmin = np.isnan(Xva).all(2).sum(1)  # missing minutes
L = 10 ** (np.nan_to_num(Xva, nan=-np.inf) / 10)  # linear (missing -> 0)
pk = np.nanmax(np.where(np.isnan(Xva), -np.inf, Xva), axis=(1, 2)); en = L.sum((1, 2)) / np.maximum((~np.isnan(Xva)).sum((1, 2)), 1)
hour = pd.to_datetime(mva["t0"]).dt.hour.to_numpy()
strata = {"all": np.ones(len(yva), bool), "missing>0": nanmin > 0, "missing=0": nanmin == 0, "missing>=3": nanmin >= 3,
          "peak_top10": pk >= np.quantile(pk, .9), "peak_bot10": pk <= np.quantile(pk, .1),
          "energy_low10": en <= np.quantile(en, .1), "energy_top10": en >= np.quantile(en, .9),
          "hour_night(0-6)": (hour < 6), "hour_morning(6-12)": (hour >= 6) & (hour < 12), "hour_day(12-18)": (hour >= 12) & (hour < 18), "hour_eve(18-24)": hour >= 18,
          "y==0": z, "y>0.3": yva > 0.3}
rows = []
for k, m in strata.items():
    rows.append(dict(stratum=k, n=int(m.sum()), rmse_wsplit=wr(m), mean_y=float(yva[m].mean()), mean_pred=float(P[m].mean()),
                     bias=float((P[m] - yva[m]).mean()), loss_share=float((w * e)[m].sum() / tot)))
T = pd.DataFrame(rows); print(T.round(4).to_string(index=False))
# baseline: per-band low quantile over minute axis as background floor, linear share
def base(X, q):
    L = 10 ** (X / 10)  # NaN stays NaN
    fl = np.nanquantile(L, q, axis=1, keepdims=True)
    ex = np.clip(L - fl, 0, None); num = np.nansum(ex, (1, 2)); den = np.nansum(L, (1, 2))
    return num / np.maximum(den, 1e-30)
out = {}
for q in (0.05, 0.1, 0.2, 0.3):
    btr, bva = base(Xtr, q), base(Xva, q)
    # one scalar scale s fit on train (least squares through origin), no Test
    s = float((btr * ytr).sum() / (btr * btr).sum()); pv = np.clip(s * bva, 0, 1)
    e2 = (yva - pv) ** 2
    r = float(np.sqrt(PI * e2[z].mean() + (1 - PI) * e2[~z].mean()))
    out[q] = dict(scale=s, val_wrmse=r, corr_val=float(np.corrcoef(bva, yva)[0, 1]), corr_with_MASK=float(np.corrcoef(pv, P)[0, 1]))
print(json.dumps(out, indent=1))
ref = float(np.sqrt(PI * e[z].mean() + (1 - PI) * e[~z].mean())); print("MASKx0.5 val wrmse (all)", ref)
adv = json.load(open(RESULTS / "exp1121c_adv_blend.json"))
json.dump(dict(strata=rows, baseline=out, mask_ref=ref, adv_top5=adv["top5"], adv_auc=adv["auc"]), open(RESULTS / "exp1122d_strata.json", "w"), indent=1)
T.round(4).to_csv(RESULTS / "exp1122d_strata.csv", index=False)
