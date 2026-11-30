"""Relative vessel-activity map on real South African windows, re-run with the submitted recipe (2026-12-01).

Run: nice -n 19 .venv/bin/python code/real_map_v3_1201.py   (about 1 minute, CPU)
Reads work/sa_windows_clean.npz (17,889 real background windows after the start-of-file transient rule
`sim_v3.clean_transient`) and work/real_pred_oof_v3.csv (column REF_W2_x0.5: the submitted recipe, W2 weights
and output x0.5; each station predicted by the fold model that never saw that station, code/robust_v3.py).
Writes writeup/v3_1201/figE2_real_map.png, results/real_map_v3_1201.json/.md, results/real_map_v3_cells_1201.csv.
Unit: predicted share of received energy that looks like an added passage, dimensionless, not pressure.
Intervals resample whole calendar days per station (windows of one day are repeated observations).
No interpolation between stations. Nothing from Test.csv.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import RESULTS, ROOT, SEED, WORK
from features import excess_share

MIN_DAYS, NB = 3, 1000
COL = "REF_W2_x0.5"
OUT = ROOT / "writeup" / "v3_1201"
OUT.mkdir(parents=True, exist_ok=True)


def day_boot(v, days, n=NB, seed=SEED):
    u, inv = np.unique(days, return_inverse=True)
    s = np.bincount(inv, weights=v); c = np.bincount(inv)
    if len(u) < MIN_DAYS:
        return float(v.mean()), np.nan, np.nan, len(u)
    rng = np.random.default_rng(seed)
    k = rng.integers(0, len(u), (n, len(u)))
    b = s[k].sum(1) / c[k].sum(1)
    return float(v.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), len(u)


def day_boot_spearman(a, b, days, n=NB, seed=SEED):
    u, inv = np.unique(days, return_inverse=True)
    r0 = spearmanr(a, b).statistic
    if len(u) < MIN_DAYS:
        return float(r0), np.nan, np.nan
    idx = [np.flatnonzero(inv == i) for i in range(len(u))]
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(200):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(u), len(u))])
        rs.append(spearmanr(a[pick], b[pick]).statistic)
    return float(r0), float(np.nanquantile(rs, 0.025)), float(np.nanquantile(rs, 0.975))


def main():
    w = np.load(WORK / "sa_windows_clean.npz", allow_pickle=True)
    o = pd.read_csv(WORK / "real_pred_oof_v3.csv", dtype={"station": str})
    assert len(o) == len(w["station"]) and (o["station"].to_numpy() == w["station"]).all()
    X = w["X"].astype(np.float64)
    L = np.power(10.0, X / 10.0)
    tot = np.nansum(L, axis=2)                                   # (N, 15) total linear power per minute
    tot[np.all(np.isnan(X), axis=2)] = np.nan
    d = pd.DataFrame({"station": w["station"], "t0": pd.to_datetime(w["t0"]), "share": o[COL].to_numpy()})
    d["received_db"] = 10 * np.log10(np.nanmedian(tot, axis=1))
    d["excess_q10"] = excess_share(L, 0.1)
    d["observed_min"] = np.sum(~np.all(np.isnan(X), axis=2), axis=1)
    d["hour"] = d["t0"].dt.hour
    d["day"] = d["station"] + "_" + d["t0"].dt.strftime("%Y-%m-%d")

    cells = []
    for (s, h), g in d.groupby(["station", "hour"]):
        m, lo, hi, nd = day_boot(g["share"].to_numpy(), g["day"].to_numpy())
        cells.append(dict(station=s, hour=int(h), windows=len(g), days=nd, mean=m, lo=lo, hi=hi,
                          received_db_med=float(g["received_db"].median())))
    cells = pd.DataFrame(cells)
    cells.to_csv(RESULTS / "real_map_v3_cells_1201.csv", index=False)

    st = []
    for s, g in d.groupby("station"):
        m, lo, hi, nd = day_boot(g["share"].to_numpy(), g["day"].to_numpy())
        r_ex = day_boot_spearman(g["share"].to_numpy(), g["excess_q10"].to_numpy(), g["day"].to_numpy())
        r_lv = day_boot_spearman(g["share"].to_numpy(), g["received_db"].to_numpy(), g["day"].to_numpy())
        st.append(dict(station=s, windows=len(g), days=nd, first=str(g["t0"].min())[:10], last=str(g["t0"].max())[:10],
                       mean=m, lo=lo, hi=hi, frac_zero=float((g["share"] <= 1e-9).mean()),
                       received_db_med=float(g["received_db"].median()),
                       rho_excess=r_ex[0], rho_excess_lo=r_ex[1], rho_excess_hi=r_ex[2],
                       rho_level=r_lv[0], rho_level_lo=r_lv[1], rho_level_hi=r_lv[2]))
    st = pd.DataFrame(st)
    sts = list(st["station"])

    # Old map source (before the transient rule, unweighted, unscaled M1) for the record.
    old = pd.read_csv(WORK / "real_pred_oof_v2_M1_gbm_all.csv", dtype={"station": str}).groupby("station")["pred"].mean()

    rho_all_ex = float(spearmanr(d["share"], d["excess_q10"]).statistic)
    rho_all_lv = float(spearmanr(d["share"], d["received_db"]).statistic)
    valid = cells.dropna(subset=["lo"])
    summary = dict(
        source=f"work/real_pred_oof_v3.csv[{COL}] on work/sa_windows_clean.npz", windows=int(len(d)),
        station_days=int(d["day"].nunique()), cells_total=int(len(cells)), cells_drawn=int(len(valid)),
        cells_blank_lt3days=int(len(cells) - len(valid)), median_ci_width=float((valid["hi"] - valid["lo"]).median()),
        rho_share_excess_all=rho_all_ex, rho_share_level_all=rho_all_lv,
        stations=st.round(4).to_dict(orient="records"),
        old_map_station_mean_unscaled_M1=old.round(4).to_dict())
    (RESULTS / "real_map_v3_1201.json").write_text(json.dumps(summary, indent=1))

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.9, 0.9]))
    for a, kind, title, cm in ((ax[0], "mean", "(a) mean predicted share, submitted recipe\n(blank: < 3 days)", "viridis"),
                               (ax[1], "w", "(b) 95 % interval width\n(calendar-day bootstrap)", "cividis")):
        M = np.full((len(sts), 24), np.nan)
        for _, r in valid.iterrows():
            M[sts.index(r["station"]), int(r["hour"])] = r["mean"] if kind == "mean" else r["hi"] - r["lo"]
        im = a.imshow(M, aspect="auto", cmap=cm)
        a.set_title(title, fontsize=10); a.set_xlabel("hour of day (export clock, zone unchecked)")
        a.set_xticks(range(0, 24, 3)); fig.colorbar(im, ax=a, shrink=0.8); a.set_yticks(range(len(sts)))
    stI = st.set_index("station")
    ax[0].set_yticklabels([f"{s} (n={int(stI.loc[s, 'windows'])}, {int(stI.loc[s, 'days'])} d)" for s in sts])
    ax[1].set_yticklabels([])
    y = np.arange(len(sts))
    ax[2].errorbar(st["mean"], y, xerr=[st["mean"] - st["lo"], st["hi"] - st["mean"]], fmt="o", color="#333", capsize=3)
    ax[2].set_yticks(y); ax[2].set_yticklabels(sts); ax[2].invert_yaxis(); ax[2].grid(axis="x", alpha=0.3)
    ax[2].set_title("(c) station mean share\n95 % day-cluster interval", fontsize=10)
    ax[3].errorbar(st["rho_excess"], y - 0.12, xerr=[st["rho_excess"] - st["rho_excess_lo"], st["rho_excess_hi"] - st["rho_excess"]],
                   fmt="o", color="#1f6f8b", capsize=3, label="vs observed excess over band floor")
    ax[3].errorbar(st["rho_level"], y + 0.12, xerr=[st["rho_level"] - st["rho_level_lo"], st["rho_level_hi"] - st["rho_level"]],
                   fmt="s", color="#b5651d", capsize=3, label="vs received level")
    ax[3].axvline(0, color="#999", lw=0.8); ax[3].set_yticks(y); ax[3].set_yticklabels(sts); ax[3].invert_yaxis()
    ax[3].set_title("(d) within-station Spearman of window share\nwith observed signals (day bootstrap)", fontsize=10)
    ax[3].legend(fontsize=7, loc="lower left"); ax[3].grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "figE2_real_map.png", dpi=130)

    L_ = ["# Relative vessel-activity map, submitted recipe on cleaned real windows (2026-12-01)", "",
          f"Source {summary['source']}. {summary['windows']} windows, {summary['station_days']} station-days. "
          f"Cells drawn {summary['cells_drawn']} of {summary['cells_total']} (blank {summary['cells_blank_lt3days']}, < 3 days). "
          f"Median 95 % interval width {summary['median_ci_width']:.4f}. Spearman over all windows: share vs excess {rho_all_ex:.3f}, share vs received level {rho_all_lv:.3f}.", "",
          "| station | windows | days | dates | mean share (95 %) | zero frac | received dB med | rho excess (95 %) | rho level (95 %) | old map mean (unscaled M1, pre-fix) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in st.itertuples():
        L_.append(f"| {r.station} | {r.windows} | {r.days} | {r.first}..{r.last} | {r.mean:.4f} ({r.lo:.4f}-{r.hi:.4f}) | {r.frac_zero:.2f} | "
                  f"{r.received_db_med:.1f} | {r.rho_excess:.2f} ({r.rho_excess_lo:.2f} to {r.rho_excess_hi:.2f}) | "
                  f"{r.rho_level:.2f} ({r.rho_level_lo:.2f} to {r.rho_level_hi:.2f}) | {old.get(r.station, np.nan):.4f} |")
    (RESULTS / "real_map_v3_1201.md").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
