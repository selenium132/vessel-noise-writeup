"""Figure 5 for the write-up: why station 07 (St Francis) reads as a passage (writeup/fig5_st_francis.png).

Run: nice -n 19 .venv/bin/python code/fig5_st_francis.py
  -> writeup/fig5_st_francis.png, results/fig5_st_francis.json, results/fig5_st_francis.md

Reproduces, as a saved artefact, the two numbers reported in writeup/sec8_st_francis.md section 8 (drafted
2026-10-25 from an interactive session that was not saved as a script): the median per-band spectrum at
St Francis (07) against the other released stations, and the LightGBM pred_contrib breakdown of why a model
trained without stations 07/03/06 reads St Francis real (no-addition) windows higher than four quieter
stations (01 Richards Bay, 02 Durban, 05, 13 -- the stations whose pooled 7.9 kHz median sec8 reports as
58.4 dB). Uses the cleaned release windows (work/sa_windows_clean.npz, section 6.7's start-of-file transient
rule) and the old training pool (work/sim_train_v2.npz, same pool used by code/robust_v3.py's REF_W2 model),
so the station-07 real-window predictions come from a model that never saw 07, 03 or 06 in training. Nothing
is fitted on Test.csv.
"""
import json
import time

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CENTRES, RESULTS, ROOT, SEED, WORK
from evaluate import LGB_PARAMS, cols
from features import make_features

GROUPS = ["level", "temporal", "spectral", "excess"]
OTHER_STATIONS = ["01", "02", "05", "13"]      # same four stations as sec8's "58.4 dB" comparison
HELD_OUT = ["07", "03", "06"]                  # same fold as evaluate.FOLDS[3] / robust_v3.py
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main():
    t0 = time.time()
    bgc = np.load(WORK / "sa_windows_clean.npz")
    Freal = make_features(bgc["X"].astype(float))
    st_real = bgc["station"]

    d = np.load(WORK / "sim_train_v2.npz")
    m = pd.read_csv(WORK / "sim_train_v2_meta.csv", dtype={"station": str})
    Ftr = make_features(d["X"].astype(float))
    cs = cols(Ftr, GROUPS)
    tr = ~m["station"].isin(HELD_OUT)
    mdl = lgb.LGBMRegressor(**LGB_PARAMS).fit(Ftr.loc[tr, cs], d["y"][tr.to_numpy()])
    print("trained", round(time.time() - t0), "s on", int(tr.sum()), "rows, held out", HELD_OUT, flush=True)

    contrib = mdl.booster_.predict(Freal[cs], pred_contrib=True)   # (n, len(cs) + 1); last col = base value
    contrib = pd.DataFrame(contrib[:, :-1], columns=cs)
    group_of = {c: c.split("_")[0] for c in cs}
    by_group = pd.DataFrame({g: contrib[[c for c in cs if group_of[c] == g]].sum(axis=1) for g in GROUPS})
    by_group["station"] = st_real
    pred = np.clip(mdl.predict(Freal[cs]), 0, 1)

    m07 = st_real == "07"
    moth = pd.Series(st_real).isin(OTHER_STATIONS).to_numpy()
    mean07 = by_group.loc[m07, GROUPS].mean()
    meanoth = by_group.loc[moth, GROUPS].mean()
    diff = (mean07 - meanoth).to_dict()
    pred_mean07, pred_meanoth = float(pred[m07].mean()), float(pred[moth].mean())

    # per-band median spectrum (dB), station 07 vs the pooled four quieter stations
    band_med = Freal[[f"level_med_b{b:02d}" for b in range(25)]].to_numpy()
    spec07 = np.nanmedian(band_med[m07], axis=0)
    specoth = np.nanmedian(band_med[moth], axis=0)
    slope07, slopeoth = float(Freal.loc[m07, "spectral_slope"].median()), float(Freal.loc[moth, "spectral_slope"].median())
    fraclow07, fraclowoth = float(Freal.loc[m07, "spectral_frac_low"].median()), float(Freal.loc[moth, "spectral_frac_low"].median())
    top_band_07, top_band_oth = float(spec07[24]), float(specoth[24])

    out = {"held_out_in_training": HELD_OUT, "other_stations": OTHER_STATIONS,
           "n_station07": int(m07.sum()), "n_other": int(moth.sum()),
           "pred_contrib_diff_07_minus_other": {k: float(v) for k, v in diff.items()},
           "pred_contrib_diff_total": float(sum(diff.values())),
           "mean_prediction": {"station07": pred_mean07, "other_four": pred_meanoth},
           "band7943hz_median_db": {"station07": top_band_07, "other_four": top_band_oth},
           "spectral_slope_median": {"station07": slope07, "other_four": slopeoth},
           "spectral_frac_low_median": {"station07": fraclow07, "other_four": fraclowoth},
           "runtime_s": round(time.time() - t0, 1)}
    (RESULTS / "fig5_st_francis.json").write_text(json.dumps(out, indent=1))
    lines = ["# Figure 5 source numbers: St Francis (07) spectrum and pred_contrib breakdown", "",
             f"Model trained on the old v2 pool excluding stations {HELD_OUT} ({int(tr.sum())} rows); "
             f"applied to cleaned real released windows (no addition). n(07)={int(m07.sum())}, n(other four)={int(moth.sum())}.", "",
             f"Mean prediction: station 07 {pred_mean07:.3f}, other four {pred_meanoth:.3f} (diff {pred_mean07 - pred_meanoth:+.3f}).", "",
             "| feature group | 07 minus other four (pred_contrib) |", "|---|---:|"]
    for g in GROUPS:
        lines.append(f"| {g} | {diff[g]:+.3f} |")
    lines.append(f"| **total** | **{sum(diff.values()):+.3f}** |")
    lines += ["", f"7.9 kHz band (b24) median level: 07 = {top_band_07:.1f} dB, other four = {top_band_oth:.1f} dB.",
              f"Spectral slope (median): 07 = {slope07:.1f}, other four = {slopeoth:.1f}.",
              f"Fraction of energy below 200 Hz (median): 07 = {fraclow07:.2f}, other four = {fraclowoth:.2f}."]
    (RESULTS / "fig5_st_francis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figure
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1.2, 1]))
    a.plot(CENTRES, specoth, color=C[0], lw=2, marker="o", ms=4, label="other four stations (01, 02, 05, 13), median")
    a.plot(CENTRES, spec07, color=C[1], lw=2, marker="o", ms=4, label="St Francis (07), median")
    a.set_xscale("log")
    a.set_xlabel("band centre (Hz, log scale)", color=INK2); a.set_ylabel("median band level (dB)", color=INK2)
    a.set_title("St Francis' spectrum is flatter and louder at high bands", fontsize=10, color=INK, loc="left")
    a.legend(fontsize=8, frameon=False, loc="upper left")
    a.annotate(f"7.9 kHz: {top_band_07:.0f} vs {top_band_oth:.0f} dB", (CENTRES[24], spec07[24]),
               xytext=(-120, -4), textcoords="offset points", fontsize=8, color=INK2)

    order = sorted(GROUPS, key=lambda g: diff[g])
    ys = np.arange(len(order))
    vals = [diff[g] for g in order]
    b.barh(ys, vals, color=[C[2] if v >= 0 else C[3] for v in vals])
    b.set_yticks(ys); b.set_yticklabels(order, fontsize=9, color=INK2)
    b.axvline(0, color=GRID, lw=1)
    for y, v in zip(ys, vals):
        b.annotate(f"{v:+.3f}", (v, y), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                    va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK2)
    b.set_xlabel(f"pred_contrib, station 07 minus other four (total {sum(diff.values()):+.3f})", color=INK2)
    b.set_title("The spectral group explains most of the gap", fontsize=10, color=INK, loc="left")
    for ax in (a, b):
        ax.grid(axis="y" if ax is a else "x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "writeup" / "fig5_st_francis.png", dpi=150, facecolor="#fcfcfb")
    print("ok", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
