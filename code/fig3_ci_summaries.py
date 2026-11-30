"""Figure 3 with day-cluster intervals, weak-addition failure summary, pred_contrib summary over all stations.

Run: nice -n 19 .venv/bin/python code/fig3_ci_summaries.py
Reads work/real_pred_oof_v2_M1_gbm_all.csv (cross-fitted by station, code/real_map.py; same source as fig3_real_map.png),
work/oof_v3.csv + work/sim_val_v3c2_meta.csv (station-held-out predictions on the rebuilt validation set),
work/sa_windows_clean.npz and work/sim_train_v2.npz (pred_contrib, cross-fitted by evaluate.FOLDS).
Writes writeup/fig3_real_map_ci.png, results/fig3_ci.csv, results/fig3_ci_summaries.json/.md.
No interpolation between cells: a cell with fewer than MIN_DAYS observed days is drawn blank. Nothing from Test.csv.
"""
import json

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS, ROOT, SEED, WORK
from evaluate import FOLDS, LGB_PARAMS, cols
from features import make_features

MIN_DAYS, NB = 3, 1000
GROUPS = ["level", "temporal", "spectral", "excess"]


def day_boot(v, days, n=NB, seed=SEED):
    """Mean with a 95 % interval from resampling whole calendar days (windows of one day are repeated observations)."""
    u, inv = np.unique(days, return_inverse=True)
    s = np.bincount(inv, weights=v); c = np.bincount(inv)
    if len(u) < MIN_DAYS:
        return v.mean(), np.nan, np.nan, len(u)
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(u), (n, len(u)))
    b = s[k].sum(1) / c[k].sum(1)
    return v.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975), len(u)


def part1():
    d = pd.read_csv(WORK / "real_pred_oof_v2_M1_gbm_all.csv", dtype={"station": str})
    d["hour"] = pd.to_datetime(d["t0"]).dt.hour
    d["day"] = d["station"] + pd.to_datetime(d["t0"]).dt.strftime("%Y-%m-%d")
    rows = []
    for (s, h), g in d.groupby(["station", "hour"]):
        m, lo, hi, nd = day_boot(g["pred"].to_numpy(), g["day"].to_numpy())
        rows.append(dict(station=s, hour=h, windows=len(g), days=nd, mean=m, lo=lo, hi=hi))
    cell = pd.DataFrame(rows)
    cell.to_csv(RESULTS / "fig3_ci.csv", index=False)
    st = []
    for s, g in d.groupby("station"):
        m, lo, hi, nd = day_boot(g["pred"].to_numpy(), g["day"].to_numpy())
        st.append(dict(station=s, windows=len(g), days=nd, mean=m, lo=lo, hi=hi))
    st = pd.DataFrame(st)
    sts = list(st["station"])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1]))
    for a, col, title, cm in ((ax[0], "mean", "mean predicted share (cells with < 3 days left blank)", "viridis"),
                              (ax[1], "w", "95 % interval width (day-cluster bootstrap)", "cividis")):
        M = np.full((len(sts), 24), np.nan)
        for _, r in cell.iterrows():
            if np.isfinite(r["lo"]):
                M[sts.index(r["station"]), int(r["hour"])] = r["mean"] if col == "mean" else r["hi"] - r["lo"]
        im = a.imshow(M, aspect="auto", cmap=cm)
        a.set_title(title, fontsize=10); a.set_xlabel("hour of day (export clock, not verified as UTC)")
        a.set_xticks(range(0, 24, 3)); fig.colorbar(im, ax=a, shrink=0.8)
        a.set_yticks(range(len(sts)))
    ax[0].set_yticklabels([f"{s} (n={int(st.set_index('station').loc[s, 'windows'])}, {int(st.set_index('station').loc[s, 'days'])} d)" for s in sts])
    ax[1].set_yticklabels([])
    y = np.arange(len(sts))
    ax[2].errorbar(st["mean"], y, xerr=[st["mean"] - st["lo"], st["hi"] - st["mean"]], fmt="o", color="#333", capsize=3)
    ax[2].set_yticks(y); ax[2].set_yticklabels(sts); ax[2].invert_yaxis(); ax[2].grid(axis="x", alpha=0.3)
    ax[2].set_title("station mean, 95 % day-cluster interval", fontsize=10)
    fig.tight_layout(); fig.savefig(ROOT / "writeup" / "fig3_real_map_ci.png", dpi=130)
    return cell, st


def part2():
    o = pd.read_csv(WORK / "oof_v3.csv", dtype={"station": str})
    m = pd.read_csv(WORK / "sim_val_v3c2_meta.csv", dtype={"station": str})
    assert len(o) == len(m) and (o["station"].to_numpy() == m["station"].to_numpy()).all()
    y = o["y"].to_numpy(); p = o["REF_W2_x0.5"].to_numpy(); c = o["C0_const_0.1"].to_numpy()
    day = (m["station"] + pd.to_datetime(m["t0"]).dt.strftime("%Y-%m-%d")).to_numpy()
    out = {}
    for name, sel in (("zero (y=0)", y == 0), ("weak (0<y<0.05)", (y > 0) & (y < 0.05)),
                      ("small (0.05<=y<0.2)", (y >= 0.05) & (y < 0.2)), ("large (y>=0.2)", y >= 0.2)):
        e = p[sel] - y[sel]
        b = day_boot(e, day[sel])
        r = day_boot((p[sel] - y[sel]) ** 2, day[sel])
        out[name] = dict(n=int(sel.sum()), mean_y=float(y[sel].mean()), mean_pred=float(p[sel].mean()), bias=float(b[0]),
                         bias_ci=[float(b[1]), float(b[2])], rmse=float(np.sqrt(r[0])),
                         rmse_ci=[float(np.sqrt(r[1])), float(np.sqrt(r[2]))], const_0p1_rmse=float(np.sqrt(np.mean((c[sel] - y[sel]) ** 2))),
                         frac_pred_below_half_y=float(np.mean(p[sel] < 0.5 * y[sel])) if name != "zero (y=0)" else None,
                         frac_pred_above_0p1=float(np.mean(p[sel] > 0.1)))
    w = (y > 0) & (y < 0.05)
    out["weak_by_station"] = {s: dict(n=int((w & (o['station'] == s).to_numpy()).sum()),
                                      mean_pred=float(p[w & (o['station'] == s).to_numpy()].mean()))
                              for s in sorted(o["station"].unique()) if (w & (o['station'] == s).to_numpy()).sum() > 0}
    by_env = {}
    for e, g in m.assign(p=p, y=y)[w].groupby("envelope"):
        by_env[e] = dict(n=len(g), mean_pred=float(g["p"].mean()), mean_y=float(g["y"].mean()))
    out["weak_by_envelope"] = by_env
    out["weak_by_coverage_bin"] = {str(k): dict(n=len(g), mean_pred=float(g["p"].mean()), mean_y=float(g["y"].mean()))
                                   for k, g in m.assign(p=p, y=y)[w].groupby(pd.cut(m["coverage"][w], [-0.01, 0.2, 0.5, 1.0]), observed=True)}
    return out


def part3():
    bgc = np.load(WORK / "sa_windows_clean.npz")
    F = make_features(bgc["X"].astype(float), with_cells=False)
    st = bgc["station"]
    d = np.load(WORK / "sim_train_v2.npz")
    m = pd.read_csv(WORK / "sim_train_v2_meta.csv", dtype={"station": str})
    Ftr = make_features(d["X"].astype(float))
    cs = cols(Ftr, GROUPS)
    G = pd.DataFrame(index=range(len(st)), columns=GROUPS, dtype=float)
    base = np.zeros(len(st)); pred = np.zeros(len(st))
    for fold in FOLDS:
        tr = ~m["station"].isin(fold)
        mdl = lgb.LGBMRegressor(**LGB_PARAMS).fit(Ftr.loc[tr, cs], d["y"][tr.to_numpy()])
        sel = np.isin(st, fold)
        c = mdl.booster_.predict(F.loc[sel, cs], pred_contrib=True)
        cc = pd.DataFrame(c[:, :-1], columns=cs)
        for g in GROUPS:
            G.loc[sel, g] = cc[[x for x in cs if x.split("_")[0] == g]].sum(axis=1).to_numpy()
        base[sel] = c[:, -1]; pred[sel] = c.sum(1)
        print("fold", fold, flush=True)
    G["base"] = base; G["raw_pred"] = pred; G["station"] = st
    tab = G.groupby("station")[GROUPS + ["base", "raw_pred"]].mean()
    tab["windows"] = G.groupby("station").size()
    return tab


def main():
    cell, st = part1()
    weak = part2()
    tab = part3()
    tab.to_csv(RESULTS / "pred_contrib_all_stations.csv")
    json.dump(dict(station_ci=st.to_dict("records"), weak=weak, pred_contrib=tab.reset_index().to_dict("records"),
                   cells=dict(total=len(cell), blank=int((~np.isfinite(cell["lo"])).sum()),
                              median_width=float((cell["hi"] - cell["lo"]).median()))),
              open(RESULTS / "fig3_ci_summaries.json", "w"), indent=1, default=float)
    L = ["# Figure 3 intervals, weak-addition failures, pred_contrib over all stations", "",
         "Sources: work/real_pred_oof_v2_M1_gbm_all.csv (cross-fitted by station), work/oof_v3.csv (REF_W2_x0.5, rebuilt validation), work/sa_windows_clean.npz. Intervals: 1000 resamples of (station, day) blocks. No interpolation.", "",
         "## Station mean of predicted share (real windows, no addition)", "", "| station | windows | days | mean | 95 % |", "|---|---:|---:|---:|---|"]
    for r in st.itertuples():
        L.append(f"| {r.station} | {r.windows} | {r.days} | {r.mean:.3f} | {r.lo:.3f}-{r.hi:.3f} |")
    L += ["", f"Station x hour cells: {len(cell)}, blank (<{MIN_DAYS} days) {int((~np.isfinite(cell['lo'])).sum())}, median interval width {float((cell['hi']-cell['lo']).median()):.3f}.", "",
          "## Weak additions: submitted model W2 x 0.5 on the rebuilt validation set (3,000 windows)", "",
          "| bin | n | mean y | mean pred | bias (95 %) | RMSE (95 %) | const 0.1 RMSE |", "|---|---:|---:|---:|---|---|---:|"]
    for k in ("zero (y=0)", "weak (0<y<0.05)", "small (0.05<=y<0.2)", "large (y>=0.2)"):
        r = weak[k]
        L.append(f"| {k} | {r['n']} | {r['mean_y']:.3f} | {r['mean_pred']:.3f} | {r['bias']:+.3f} ({r['bias_ci'][0]:+.3f}, {r['bias_ci'][1]:+.3f}) | {r['rmse']:.3f} ({r['rmse_ci'][0]:.3f}-{r['rmse_ci'][1]:.3f}) | {r['const_0p1_rmse']:.3f} |")
    L += ["", "Weak by envelope: " + json.dumps(weak["weak_by_envelope"], default=float), "",
          "Weak by coverage bin: " + json.dumps(weak["weak_by_coverage_bin"], default=float), "",
          "Weak by station (n, mean pred): " + json.dumps(weak["weak_by_station"], default=float), "",
          "## pred_contrib by feature group, mean over real windows per station (raw model output, before clipping; cross-fitted)", "",
          "```", tab.round(3).to_string(), "```"]
    (RESULTS / "fig3_ci_summaries.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
