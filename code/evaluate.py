"""Station-held-out evaluation of simple controls and small models on the simulated mixtures.

Run (from products/zindi_vessel_noise_2026/):
  nice -n 19 .venv/bin/python code/evaluate.py [--quick] [--tag NAME] [--train-sim _v2] [--val-sim _v2] [--models A,B]
Reads work/sim_{train,val}.npz + meta (code/simulate.py). Writes results/eval_<tag>.json and results/eval_<tag>.md.

Protocol (declared for the write-up):
  * 5 folds of whole stations (FOLDS). For each fold the models are trained on the *train pool* of the other
    stations (backgrounds from the first 70 % of each recorder's time span, mixed with VTUAD train clips) and
    scored on the *validation pool* of the held-out stations (last 30 % of time, VTUAD val+test clips).
    So every score is out-of-station, out-of-period and out-of-recording.
  * Uncertainty: 95 % intervals from a cluster bootstrap that resamples (station, calendar day) blocks, because
    windows from the same day of the same recorder are repeated observations of one soundscape.
  * Nothing is fitted on Test.csv.
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from common import RESULTS, SEED, WORK, rmse
from features import make_features

FOLDS = [["01"], ["05"], ["13", "10"], ["07", "03", "06"], ["02", "04", "09"]]
LGB_PARAMS = dict(objective="regression", learning_rate=0.03, n_estimators=700, num_leaves=31,
                  min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                  reg_lambda=1.0, random_state=SEED, deterministic=True, force_row_wise=True,
                  num_threads=2, verbose=-1)


def load(name, with_cells, suffix=""):
    d = np.load(WORK / f"sim_{name}{suffix}.npz")
    meta = pd.read_csv(WORK / f"sim_{name}{suffix}_meta.csv", dtype={"station": str})
    return make_features(d["X"], with_cells=with_cells), d["y"], meta


def cols(F, groups):
    return [c for c in F.columns if c.split("_")[0] in groups or (c == "missing_minutes")]


def model_specs(F):
    allg = ["level", "temporal", "spectral", "excess"]
    return {
        "M1_gbm_all": cols(F, allg),
        "M1_minus_temporal": cols(F, ["level", "spectral", "excess"]),
        "M1_minus_excess": cols(F, ["level", "temporal", "spectral"]),
        "M1_minus_spectral": cols(F, ["level", "temporal", "excess"]),
        "M1_level_only": cols(F, ["level"]),
        "M2_gbm_all_plus_cells": cols(F, allg + ["cells"]),
    }


def boot_ci(y, p, clusters, n=1000, seed=SEED, base=None):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(clusters, return_inverse=True)
    idx_by = [np.where(inv == k)[0] for k in range(len(u))]
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx_by[k] for k in rng.integers(0, len(u), len(u))])
        r = rmse(y[pick], p[pick])
        vals.append(r - rmse(y[pick], base[pick]) if base is not None else r)
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--train-sim", default="", help="suffix of the simulated train pool, e.g. _v2")
    ap.add_argument("--val-sim", default="", help="suffix of the simulated validation set, e.g. _v2")
    ap.add_argument("--models", default="", help="comma list to restrict the learned models")
    a = ap.parse_args()
    t_start = time.time()
    params = dict(LGB_PARAMS, n_estimators=150) if a.quick else LGB_PARAMS
    Ftr, ytr, mtr = load("train", True, a.train_sim)
    Fva, yva, mva = load("val", True, a.val_sim)
    specs = model_specs(Ftr)
    if a.quick:
        specs = {k: specs[k] for k in ("M1_gbm_all", "M1_level_only")}
    if a.models:
        specs = {k: specs[k] for k in a.models.split(",")}
    preds = {k: np.full(len(yva), np.nan) for k in
             ["C0_const_0.1", "C1_const_train_mean", "C2_received_energy", "C3_excess_q10_isotonic"] + list(specs)}
    importances = {}
    for fold in FOLDS:
        tr = ~mtr["station"].isin(fold).to_numpy()
        va = mva["station"].isin(fold).to_numpy()
        if va.sum() == 0:
            continue
        preds["C0_const_0.1"][va] = 0.1
        preds["C1_const_train_mean"][va] = ytr[tr].mean()
        for name, col in (("C2_received_energy", "level_total_med"), ("C3_excess_q10_isotonic", "excess_q10")):
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1,
                                     increasing="auto").fit(Ftr.loc[tr, col], ytr[tr])
            preds[name][va] = iso.predict(Fva.loc[va, col])
        for name, cs in specs.items():
            m = lgb.LGBMRegressor(**params).fit(Ftr.loc[tr, cs], ytr[tr])
            preds[name][va] = np.clip(m.predict(Fva.loc[va, cs]), 0, 1)
            if name == "M1_gbm_all":
                imp = pd.Series(m.booster_.feature_importance("gain"), index=cs)
                importances[",".join(fold)] = (imp / imp.sum()).round(4).to_dict()
        print(f"fold {fold} done  {time.time() - t_start:.0f}s", flush=True)
    clusters = (mva["station"] + "_" + mva["t0"].str[:10]).to_numpy()
    pos = (yva > 0).astype(int)
    res = {"n_val": int(len(yva)), "n_train": int(len(ytr)), "folds": FOLDS, "quick": a.quick,
           "train_sim": a.train_sim or "_v1", "val_sim": a.val_sim or "_v1",
           "val_share_mean": float(yva.mean()), "val_zero_frac": float((yva == 0).mean()), "models": {}}
    base = preds["C0_const_0.1"]
    for name, p in preds.items():
        r = {"rmse": rmse(yva, p), "score_1_minus_rmse": 1 - rmse(yva, p),
             "rmse_ci95": boot_ci(yva, p, clusters),
             "rmse_minus_C0_ci95": boot_ci(yva, p, clusters, base=base) if name != "C0_const_0.1" else None,
             "auc_presence": float(roc_auc_score(pos, p)) if np.unique(p).size > 1 else 0.5,
             "rmse_by_station": {s: rmse(yva[mva["station"] == s], p[(mva["station"] == s).to_numpy()])
                                 for s in sorted(mva["station"].unique())},
             "rmse_zero_windows": rmse(yva[yva == 0], p[yva == 0]),
             "rmse_nonzero_windows": rmse(yva[yva > 0], p[yva > 0])}
        res["models"][name] = r
    res["gain_importance_M1"] = importances
    res["runtime_s"] = round(time.time() - t_start, 1)
    out = pd.DataFrame(preds).assign(y=yva, station=mva["station"], clip_label=mva["clip_label"],
                                     coverage=mva["coverage"], stretch=mva["stretch"], t0=mva["t0"],
                                     envelope=mva["envelope"] if "envelope" in mva else "step",
                                     clip_length_m=mva["clip_length_m"])
    out.to_csv(WORK / f"oof_val_{a.tag}.csv", index=False)
    (RESULTS / f"eval_{a.tag}.json").write_text(json.dumps(res, indent=1))
    lines = [f"# Station-held-out evaluation ({a.tag}; train sim {res['train_sim']}, validation sim {res['val_sim']})", "",
             f"validation windows {res['n_val']} (share mean {res['val_share_mean']:.3f}, zero {res['val_zero_frac']:.2f}); "
             f"train windows {res['n_train']}; folds {FOLDS}; runtime {res['runtime_s']} s", "",
             "| model | RMSE | 95% CI | RMSE - C0 (95% CI) | 1-RMSE | AUC (y>0) | RMSE y=0 | RMSE y>0 |",
             "|---|---:|---|---|---:|---:|---:|---:|"]
    for name, r in res["models"].items():
        d = r["rmse_minus_C0_ci95"]
        lines.append(f"| {name} | {r['rmse']:.4f} | {r['rmse_ci95'][0]:.4f}-{r['rmse_ci95'][1]:.4f} | "
                     f"{'' if d is None else f'{d[0]:+.4f} to {d[1]:+.4f}'} | {r['score_1_minus_rmse']:.4f} | "
                     f"{r['auc_presence']:.3f} | {r['rmse_zero_windows']:.4f} | {r['rmse_nonzero_windows']:.4f} |")
    lines += ["", "Per-station RMSE:", "", "| model | " + " | ".join(sorted(mva['station'].unique())) + " |",
              "|---|" + "---:|" * mva["station"].nunique()]
    for name, r in res["models"].items():
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in r["rmse_by_station"].values()) + " |")
    (RESULTS / f"eval_{a.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
