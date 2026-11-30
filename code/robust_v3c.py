"""Week 4, third pass (code/robust_v3c.py): combinations around v1_rel_norm, the best of the second pass.
Variants: both pools; busy-background weights x3 (W2-style) on top of W1; the temporal-only part of the
shape group (CPA/box fit and spikiness, not the excess-spectrum terms); stronger regularisation
(min_child_samples 200, colsample 0.3). Same scenarios, reference and rule.

Second pass header kept below for context:
features that ignore the station's absolute spectrum (the St Francis diagnosis in
results/robust_v3.md: 40 % of its over-prediction comes from the 'spectral' group, a flat high-frequency floor
that in training mostly appears when an addition is present).

Run (from products/zindi_vessel_noise_2026/, after code/robust_v3.py):
  nice -n 19 .venv/bin/python code/robust_v3b.py   -> results/robust_v3c.md, results/robust_v3c.json

Feature sets
  rel       temporal + excess groups only (no band levels, no median-spectrum shape)
  rel_norm  rel + each band's temporal peak and range divided by that band's own median absolute
            minute-to-minute change (+0.5 dB), i.e. size of the event in units of the band's jitter
Same validation, scenarios, reference and selection rule as code/robust_v3.py (fixed before this run).
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import N_BAND, RESULTS, WORK
from evaluate import FOLDS, LGB_PARAMS, cols
from features import make_features
from features_v3 import shape_features
from robust_v3 import PI, STRESS, load_pool, paired_boot, stress_masks, wrmse_sc
from sim_v3 import clean_transient


def norm_features(X):
    X = np.asarray(X, dtype=np.float64)
    d = np.abs(np.diff(X, axis=1))
    jit = np.nanmedian(d, axis=1) + 0.5                       # (N, 25)
    med = np.nanmedian(X, axis=1)
    f = {}
    for b in range(N_BAND):
        f[f"tnorm_peak_b{b:02d}"] = (np.nanmax(X[:, :, b], axis=1) - med[:, b]) / jit[:, b]
        f[f"tnorm_range_b{b:02d}"] = (np.nanmax(X[:, :, b], axis=1) - np.nanmin(X[:, :, b], axis=1)) / jit[:, b]
    P = np.stack([f[f"tnorm_peak_b{b:02d}"] for b in range(N_BAND)], 1)
    f["tnorm_peak_med"] = np.median(P, axis=1)
    f["tnorm_peak_max"] = P.max(axis=1)
    return pd.DataFrame(f)


SHAPE_T = ["shape_cpa_r2", "shape_cpa_amp", "shape_cpa_tau", "shape_box_r2", "shape_box_amp", "shape_cpa_minus_box",
           "shape_spike_n3", "shape_spike_max", "shape_absdiff_med", "shape_peak_over_mad", "shape_range_over_mad"]


def feats(X):
    X, _ = clean_transient(X)
    return pd.concat([make_features(X), norm_features(X), shape_features(X)[SHAPE_T]], axis=1)


def main():
    t0 = time.time()
    bgc = np.load(WORK / "sa_windows_clean.npz")
    Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
    dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
    q = {"dyn50": float(np.quantile(dyn_bg, 0.5)), "dyn75": float(np.quantile(dyn_bg, 0.75)),
         "jump75": float(np.quantile(jump_bg, 0.75))}
    names = ["train_v3c1", "train_v3c2", "val_v3c2", "val_v3c1"]
    pools = {k: load_pool(k) for k in names}
    F = {k: feats(pools[k][0]) for k in names}
    base = cols(F["val_v3c2"], ["temporal", "excess", "tnorm"])
    REG = dict(LGB_PARAMS, min_child_samples=200, colsample_bytree=0.3)
    grid = {  # name: (pool keys, feature list, busy x3, params)
        "v1_rel_norm": (["train_v3c1"], base, False, LGB_PARAMS),
        "both_rel_norm": (["train_v3c1", "train_v3c2"], base, False, LGB_PARAMS),
        "v1_rel_norm_busy3": (["train_v3c1"], base, True, LGB_PARAMS),
        "v1_rel_norm_shapeT": (["train_v3c1"], base + SHAPE_T, False, LGB_PARAMS),
        "v1_rel_norm_reg": (["train_v3c1"], base, False, REG),
        "both_rel_norm_reg": (["train_v3c1", "train_v3c2"], base, False, REG),
    }
    vals = {}
    for vk in ["val_v3c2", "val_v3c1"]:
        _, y, m = pools[vk]; bi = m["bg"].to_numpy()
        vals[vk] = dict(y=y, m=m, masks=stress_masks(dyn_bg[bi], jump_bg[bi], q),
                        clusters=(m["station"] + "_" + m["t0"].str[:10]).to_numpy())
    oof = pd.read_csv(WORK / "oof_v3.csv", dtype={"station": str})
    ref = oof["REF_W2_x0.5"].to_numpy()
    assert np.allclose(oof["y"].to_numpy(), vals["val_v3c2"]["y"])
    prev = json.loads((RESULTS / "robust_v3.json").read_text())
    Freal = feats(bgc["X"]); st_real = bgc["station"]
    preds, real = {}, {}
    for name, (ks, cs, busy, params) in grid.items():
            Fs = pd.concat([F[k] for k in ks], ignore_index=True)
            ys = np.concatenate([pools[k][1] for k in ks])
            st = np.concatenate([pools[k][2]["station"].to_numpy() for k in ks])
            bgi = np.concatenate([pools[k][2]["bg"].to_numpy() for k in ks])
            if True:
                preds[name] = {vk: np.full(len(V["y"]), np.nan) for vk, V in vals.items()}
                real[name] = np.full(len(st_real), np.nan)
                for fold in FOLDS:
                    tr = ~np.isin(st, fold)
                    y = ys[tr]; w = np.ones(len(y)); z = y == 0
                    w[z] = PI / z.sum(); w[~z] = (1 - PI) / (~z).sum()
                    if busy:
                        w = w * np.where(dyn_bg[bgi[tr]] > q["dyn50"], 3.0, 1.0)
                    w /= w.mean()
                    mdl = lgb.LGBMRegressor(**params).fit(Fs.loc[tr, cs], y, sample_weight=w)
                    for vk, V in vals.items():
                        va = V["m"]["station"].isin(fold).to_numpy()
                        preds[name][vk][va] = np.clip(mdl.predict(F[vk].loc[va, cs]), 0, 1)
                    rv = np.isin(st_real, fold)
                    real[name][rv] = np.clip(mdl.predict(Freal.loc[rv, cs]), 0, 1)
                print(name, f"{time.time() - t0:.0f}s", flush=True)
    rows = {}
    for name, P in preds.items():
        r = {}
        for vk, V in vals.items():
            for s in STRESS:
                r[f"{vk}_{s}"] = wrmse_sc(V["y"], P[vk], V["masks"][s])
            r[f"{vk}_worst"] = max(r[f"{vk}_{s}"] for s in STRESS)
        V = vals["val_v3c2"]; z = V["y"] == 0
        r["zero_mean_dyn75"] = float(P["val_v3c2"][z & V["masks"]["dyn75"]].mean())
        r["st07_rmse"] = float(np.sqrt(np.mean(((V["y"] - P["val_v3c2"])[V["m"]["station"] == "07"]) ** 2)))
        r["real07"] = float(real[name][st_real == "07"].mean())
        rows[name] = r
    T = pd.DataFrame(rows).T
    best = T["val_v3c2_worst"].idxmin()
    ref_w2, ref_w1 = prev["primary"]["REF_W2_x0.5"]["worst"], prev["secondary"]["REF_W2_x0.5"]["worst"]
    V = vals["val_v3c2"]
    ci = paired_boot(V["y"], preds[best]["val_v3c2"], ref, V["masks"]["dyn75"], V["clusters"])
    rule = {"a_worst_below_ref": bool(T.loc[best, "val_v3c2_worst"] < ref_w2), "b_ci_dyn75_below_0": bool(ci[1] < 0),
            "c_secondary_below_ref": bool(T.loc[best, "val_v3c1_worst"] < ref_w1)}
    sweep = {lam: {s: wrmse_sc(V["y"], lam * preds[best]["val_v3c2"], V["masks"][s]) for s in STRESS}
             for lam in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)}
    f3 = lambda x: f"{x:.3f}"
    L = ["# Week 4, second pass: station-spectrum-free features", "", f"Runtime {time.time() - t0:.0f} s. Same scenarios as results/robust_v3.md "
         f"(reference REF_W2_x0.5 worst {ref_w2:.3f} primary / {ref_w1:.3f} secondary).", "",
         "| variant | all | dyn50 | dyn75 | jump75 | worst | worst (v1 val) | mean pred y=0 dyn75 | St Francis val RMSE | St Francis real mean |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in T.sort_values("val_v3c2_worst").iterrows():
        L.append(f"| {k} | " + " | ".join(f3(r[f'val_v3c2_{s}']) for s in STRESS) +
                 f" | {f3(r['val_v3c2_worst'])} | {f3(r['val_v3c1_worst'])} | {f3(r['zero_mean_dyn75'])} | {f3(r['st07_rmse'])} | {f3(r['real07'])} |")
    L += ["", f"Best: **{best}**. Paired bootstrap (candidate - reference) at dyn75: {ci[0]:+.3f} to {ci[1]:+.3f}. Rule {rule} -> "
          f"{'CANDIDATE' if all(rule.values()) else 'not a candidate'}", "", f"Output scale sweep for {best} (reported only):", "",
          "| lambda | " + " | ".join(STRESS) + " |", "|---|" + "---:|" * len(STRESS)]
    for lam, r in sweep.items():
        L.append(f"| {lam} | " + " | ".join(f3(r[s]) for s in STRESS) + " |")
    realT = pd.DataFrame({k: pd.Series(v).groupby(st_real).mean() for k, v in real.items()}).T
    L += ["", "Mean prediction on real released windows by station (out-of-station fold models):", "",
          "| variant | " + " | ".join(realT.columns) + " |", "|---|" + "---:|" * len(realT.columns)]
    for k, r in realT.iterrows():
        L.append(f"| {k} | " + " | ".join(f"{v:.3f}" for v in r) + " |")
    (RESULTS / "robust_v3c.md").write_text("\n".join(L) + "\n")
    (RESULTS / "robust_v3c.json").write_text(json.dumps({"best": best, "rule": rule, "ci_dyn75": ci, "table": T.round(4).to_dict(orient="index"),
                                                         "sweep": sweep, "runtime_s": time.time() - t0}, indent=1))
    pd.DataFrame({k: P["val_v3c2"] for k, P in preds.items()}).assign(y=V["y"]).to_csv(WORK / "oof_v3c.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
