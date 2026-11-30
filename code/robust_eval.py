"""Week 3: why the public score (0.6928) is far below our validation, and which robust variant to submit.

Run (from products/zindi_vessel_noise_2026/):
  nice -n 19 .venv/bin/python code/robust_eval.py            -> results/robust_eval.md, work/oof_robust.csv

What it does (nothing is fitted on Test.csv; the only test-side inputs are two public numbers, the constant-0.1
benchmark score 0.7539 and our own public score 0.6928, plus the descriptive table results/shift_describe.md):
  1. Rebuilt validation scenarios. The out-of-station validation windows (sim v2) are re-weighted along two axes:
       zero fraction pi in {0.30, 0.50, 0.65, 0.80}  (the constant-0.1 benchmark pins E[y^2] - 0.2 E[y] = 0.0506
         on the public split; with our non-zero share density this is met at pi ~ 0.65)
       background stress: 'all' backgrounds, or only backgrounds whose own broadband level varies more than the
         median ('dyn50') or the upper quartile ('dyn75') of the released windows (temporal_tot_sd of the original,
         un-mixed background). The organisers say other acoustic activity can be present and the test periods are
         excluded from the release; busy periods are the case our first validation under-represented.
  2. Training-side variants (station-held-out, same 5 folds as evaluate.py, M1 features, sim v2):
       W0 as before; W1 zero windows up-weighted to an effective pi = 0.65; W2 = W1 and windows on busy
       backgrounds (bg temporal_tot_sd above the release median) weighted x3.
  3. Post-hoc maps of a model output p (fixed functions, chosen on the rebuilt scenarios, never on test):
       shrink  p -> lam * p;  snap  p -> p * 1[p > tau];  both.
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import RESULTS, WORK
from evaluate import FOLDS, LGB_PARAMS, load, model_specs
from features import make_features

PIS = [0.30, 0.50, 0.65, 0.80]
STRESS = ["all", "dyn50", "dyn75"]
PUBLIC = {"C0_const_0.1": 0.2461, "M2_v2_submitted": 0.3072}


def bg_dynamics():
    bg = np.load(WORK / "sa_windows.npz")
    F = make_features(bg["X"].astype(np.float64))
    return F["temporal_tot_sd"].to_numpy()


def scenario_weights(y, dyn, pi, stress, q50, q75):
    keep = np.ones(len(y), bool)
    if stress == "dyn50":
        keep = dyn > q50
    elif stress == "dyn75":
        keep = dyn > q75
    z, nz = (y == 0) & keep, (y > 0) & keep
    w = np.zeros(len(y))
    w[z] = pi / max(z.sum(), 1)
    w[nz] = (1 - pi) / max(nz.sum(), 1)
    return w


def wrmse(y, p, w):
    return float(np.sqrt(np.sum(w * (y - p) ** 2) / np.sum(w)))


def main():
    t0 = time.time()
    dyn_bg = bg_dynamics()
    q50, q75 = np.quantile(dyn_bg, [0.5, 0.75])
    Ftr, ytr, mtr = load("train", False, "_v2")
    Fva, yva, mva = load("val", False, "_v2")
    dtr, dva = dyn_bg[mtr["bg"].to_numpy()], dyn_bg[mva["bg"].to_numpy()]
    cs = model_specs(Ftr)["M1_gbm_all"]
    oof = pd.read_csv(WORK / "oof_val_v2.csv")
    assert np.allclose(oof["y"].to_numpy(), yva)
    preds = {"C0_const_0.1": np.full(len(yva), 0.1), "M1_W0_prev": oof["M1_gbm_all"].to_numpy(),
             "M2_W0_prev": oof["M2_gbm_all_plus_cells"].to_numpy()}
    schemes = {"M1_W1_pi65": "W1", "M1_W2_pi65_busy3": "W2"}
    for name in schemes:
        preds[name] = np.full(len(yva), np.nan)
    for fold in FOLDS:
        tr = ~mtr["station"].isin(fold).to_numpy()
        va = mva["station"].isin(fold).to_numpy()
        if va.sum() == 0:
            continue
        y = ytr[tr]; z = y == 0
        for name, s in schemes.items():
            w = np.ones(tr.sum())
            # effective zero fraction 0.65: zero windows carry 0.65 of the total weight
            w[z] = 0.65 / z.sum(); w[~z] = 0.35 / (~z).sum()
            if s == "W2":
                w = w * np.where(dtr[tr] > q50, 3.0, 1.0)
            w = w / w.mean()
            m = lgb.LGBMRegressor(**LGB_PARAMS).fit(Ftr.loc[tr, cs], y, sample_weight=w)
            preds[name][va] = np.clip(m.predict(Fva.loc[va, cs]), 0, 1)
        print(f"fold {fold} done {time.time() - t0:.0f}s", flush=True)
    # post-hoc maps on the three learned outputs
    base_models = [k for k in preds if k != "C0_const_0.1"]
    post = {}
    for k in base_models:
        p = preds[k]
        for lam in (0.4, 0.5, 0.6, 0.7, 0.8):
            post[f"{k}|shrink{lam}"] = lam * p
        for tau in (0.05, 0.1, 0.15, 0.2):
            post[f"{k}|snap{tau}"] = p * (p > tau)
        for lam, tau in ((0.6, 0.1), (0.7, 0.1), (0.7, 0.15), (0.8, 0.15)):
            post[f"{k}|shrink{lam}_snap{tau}"] = lam * p * (p > tau)
    allp = {**preds, **post}
    rows = []
    for name, p in allp.items():
        r = {"variant": name}
        for pi in PIS:
            for st in STRESS:
                w = scenario_weights(yva, dva, pi, st, q50, q75)
                r[f"{pi:.2f}_{st}"] = wrmse(yva, p, w)
        rows.append(r)
    T = pd.DataFrame(rows).set_index("variant")
    keycols = [c for c in T.columns if c.startswith("0.65")]
    T["worst_pi65"] = T[keycols].max(axis=1)
    T["worst_all"] = T[[c for c in T.columns if c[0] == "0"]].max(axis=1)
    pd.DataFrame({**preds, "y": yva, "station": mva["station"], "bg_dyn": dva}).to_csv(WORK / "oof_robust.csv", index=False)
    T.to_csv(RESULTS / "robust_eval_table.csv")
    # summary
    lines = ["# Rebuilt validation and robust variants (week 3)", "",
             f"Out-of-station validation windows {len(yva)} (sim v2). Background stress uses the original background's "
             f"broadband temporal SD: release median {q50:.2f} dB, upper quartile {q75:.2f} dB. Runtime {time.time() - t0:.0f} s.", "",
             "## Base models under the rebuilt scenarios (RMSE)", "",
             "| variant | " + " | ".join(T.columns[:-2]) + " |", "|---|" + "---:|" * (len(T.columns) - 2)]
    for k in preds:
        lines.append(f"| {k} | " + " | ".join(f"{v:.3f}" for v in T.loc[k].iloc[:-2]) + " |")
    lines += ["", "## Best 15 variants by worst case at pi = 0.65 (all / dyn50 / dyn75)", "",
              "| variant | 0.65 all | 0.65 dyn50 | 0.65 dyn75 | worst over all 12 |", "|---|---:|---:|---:|---:|"]
    for k, r in T.sort_values("worst_pi65").head(15).iterrows():
        lines.append(f"| {k} | {r['0.65_all']:.3f} | {r['0.65_dyn50']:.3f} | {r['0.65_dyn75']:.3f} | {r['worst_all']:.3f} |")
    lines += ["", "C0 rows give the constant's RMSE per scenario; the public benchmark is 0.2461, which pins pi near 0.65 "
              "for our non-zero share density.", ""]
    # what the model predicts on zero windows, by background stress
    lines += ["## Mean prediction on zero-addition windows by background stress", "",
              "| variant | all | dyn50 | dyn75 |", "|---|---:|---:|---:|"]
    for k in base_models:
        p = preds[k]; z = yva == 0
        lines.append(f"| {k} | {p[z].mean():.3f} | {p[z & (dva > q50)].mean():.3f} | {p[z & (dva > q75)].mean():.3f} |")
    (RESULTS / "robust_eval.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "robust_eval.json").write_text(json.dumps({"q50": q50, "q75": q75, "runtime_s": time.time() - t0}))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
