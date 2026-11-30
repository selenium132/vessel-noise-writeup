"""Relative vessel-activity map on real South African windows, cross-fitted by station.

Run: nice -n 19 .venv/bin/python code/real_map.py [--sim _v2] [--model M1_gbm_all]
For each station fold (evaluate.FOLDS) a model is trained on simulated mixtures whose backgrounds come only
from the *other* stations, then applied to every real window of the held-out stations (no addition).
The output is the share of window energy that looks like an added vessel passage: a relative proxy, not
vessel-only energy and not calibrated pressure. Real windows already contain natural vessels, wind,
biology and recorder artefacts; nothing here is a label.

Writes work/real_pred_oof<sim>_<model>.csv and results/real_map<sim>_<model>.md
(station x month means with 95 % intervals from a bootstrap over calendar days within each cell).
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import RESULTS, SEED, WORK
from evaluate import FOLDS, LGB_PARAMS, load, model_specs
from features import make_features


def day_boot(values, days, n=500, seed=SEED):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(days, return_inverse=True)
    sums = np.bincount(inv, weights=values); cnt = np.bincount(inv)
    if len(u) < 3:
        return np.nan, np.nan
    bs = []
    for _ in range(n):
        k = rng.integers(0, len(u), len(u))
        bs.append(sums[k].sum() / cnt[k].sum())
    return np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="_v2"); ap.add_argument("--model", default="M1_gbm_all")
    a = ap.parse_args()
    Ftr, ytr, mtr = load("train", True, a.sim)
    cs = model_specs(Ftr)[a.model]
    bg = np.load(WORK / "sa_windows.npz")
    Fr = make_features(bg["X"], with_cells=True)
    st = bg["station"]
    pred = np.full(len(st), np.nan)
    for fold in FOLDS:
        tr = ~mtr["station"].isin(fold).to_numpy()
        m = lgb.LGBMRegressor(**LGB_PARAMS).fit(Ftr.loc[tr, cs], ytr[tr])
        sel = np.isin(st, fold)
        pred[sel] = np.clip(m.predict(Fr.loc[sel, cs]), 0, 1)
        print("fold", fold, "windows", int(sel.sum()), flush=True)
    t0 = pd.to_datetime(bg["t0"])
    d = pd.DataFrame({"station": st, "recorder": bg["recorder"], "t0": bg["t0"], "pred": pred,
                      "received_db": Fr["level_total_med"], "month": t0.strftime("%Y-%m"), "day": t0.strftime("%Y-%m-%d"),
                      "hour": t0.hour})
    d.to_csv(WORK / f"real_pred_oof{a.sim}_{a.model}.csv", index=False)
    rows = []
    for (s, mo), g in d.groupby(["station", "month"]):
        lo, hi = day_boot(g["pred"].to_numpy(), g["day"].to_numpy())
        rows.append(dict(station=s, month=mo, windows=len(g), days=g["day"].nunique(), mean_pred=g["pred"].mean(),
                         ci_lo=lo, ci_hi=hi, received_db_median=g["received_db"].median()))
    t = pd.DataFrame(rows)
    lines = [f"# Relative vessel-activity proxy on real windows (cross-fitted by station; sim {a.sim}; {a.model})", "",
             "Mean predicted added-passage-like share per station and month; 95 % interval = bootstrap over days.", "",
             "| station | month | windows | days | mean | 95% CI | received dB (median) |", "|---|---|---:|---:|---:|---|---:|"]
    for _, r in t.iterrows():
        lines.append(f"| {r.station} | {r.month} | {r.windows} | {r.days} | {r.mean_pred:.3f} | "
                     f"{r.ci_lo:.3f}-{r.ci_hi:.3f} | {r.received_db_median:.1f} |")
    (RESULTS / f"real_map{a.sim}_{a.model}.md").write_text("\n".join(lines) + "\n")
    print(d.groupby("station")["pred"].describe().round(3).to_string())


if __name__ == "__main__":
    main()
