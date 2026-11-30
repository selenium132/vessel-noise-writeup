"""Week-3 follow-up: separate two hypotheses for why the public score (0.6928, later 0.8090) is far below our
validation: (H_bg) the test backgrounds are noisier than ours, vs (H_shape) our added-passage time envelope
(v1 hard-edged vs v2 smooth) does not match the organisers' real envelope. Nothing is fitted on Test.csv; this
script only re-weights and retrains on our own simulated v1/v2 sets (already built by run_week1.sh/run_week1b.sh)
and reports whether the busy-background effect is shape-independent.

Run (from products/zindi_vessel_noise_2026/):
  nice -n 19 .venv/bin/python code/shape_vs_background.py   -> results/shape_vs_background.md

Part A (no retraining): compare the existing M1 OOF predictions already trained+evaluated on v1 (hard-edged)
  and on v2 (smooth) under the same zero-fraction x background-stress re-weighting used in robust_eval.py.
  If the busy-background excess on zero-addition windows is similar for v1 and v2, the effect does not depend
  on the passage shape used at training time, so it is attributable to the backgrounds, not the envelope.
Part B (retrain): fit the W2 scheme (zero windows up-weighted to pi=0.65, busy backgrounds x3) on v1 sim,
  the same recipe already used for v2 in robust_eval.py, and compare the worst-case RMSE reduction at pi=0.65
  across shrink factors to the v2 numbers already in results/robust_eval_table.csv.
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import RESULTS, WORK
from evaluate import FOLDS, LGB_PARAMS, load, model_specs

PIS = [0.30, 0.50, 0.65, 0.80]
STRESS = ["all", "dyn50", "dyn75"]


def bg_dynamics():
    from features import make_features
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


def part_a(dyn_bg, q50, q75):
    """No retraining: compare oof_val_v1.csv and oof_val_v2.csv M1_gbm_all under the same stress grid."""
    out = {}
    for tag in ("v1", "v2"):
        oof = pd.read_csv(WORK / f"oof_val_{tag}.csv")
        y, p = oof["y"].to_numpy(), oof["M1_gbm_all"].to_numpy()
        # bg index is not stored in oof csv; reload meta to get it
        # file naming: v1 has no suffix (sim_val_meta.csv), v2 has suffix (sim_val_v2_meta.csv)
        meta = pd.read_csv(WORK / ("sim_val_v2_meta.csv" if tag == "v2" else "sim_val_meta.csv"))
        dyn = dyn_bg[meta["bg"].to_numpy()]
        assert len(dyn) == len(y), (tag, len(dyn), len(y))
        rows = {}
        for st in STRESS:
            keep = np.ones(len(y), bool)
            if st == "dyn50":
                keep = dyn > q50
            elif st == "dyn75":
                keep = dyn > q75
            zmask = keep & (y == 0)
            rows[st] = {"n_zero_kept": int(zmask.sum()), "mean_pred_zero": float(p[zmask].mean()) if zmask.sum() else None}
        grid = {}
        for pi in PIS:
            for st in STRESS:
                w = scenario_weights(y, dyn, pi, st, q50, q75)
                grid[f"{pi:.2f}_{st}"] = wrmse(y, p, w)
        out[tag] = {"zero_window_mean_pred_by_stress": rows, "wrmse_grid": grid,
                     "n": int(len(y)), "zero_frac": float((y == 0).mean())}
    return out


def part_b(dyn_bg, q50, q75):
    """Retrain the W2 scheme (same recipe as robust_eval.py) on v1 sim; compare to the v2 numbers already on disk."""
    t0 = time.time()
    results = {}
    for tag, suffix in (("v1", ""), ("v2", "_v2")):
        Ftr, ytr, mtr = load("train", False, suffix)
        Fva, yva, mva = load("val", False, suffix)
        dtr, dva = dyn_bg[mtr["bg"].to_numpy()], dyn_bg[mva["bg"].to_numpy()]
        cs = model_specs(Ftr)["M1_gbm_all"]
        p = np.full(len(yva), np.nan)
        for fold in FOLDS:
            tr = ~mtr["station"].isin(fold).to_numpy()
            va = mva["station"].isin(fold).to_numpy()
            if va.sum() == 0:
                continue
            y = ytr[tr]; z = y == 0
            w = np.ones(tr.sum())
            w[z] = 0.65 / z.sum(); w[~z] = 0.35 / (~z).sum()
            w = w * np.where(dtr[tr] > q50, 3.0, 1.0)
            w = w / w.mean()
            m = lgb.LGBMRegressor(**LGB_PARAMS).fit(Ftr.loc[tr, cs], y, sample_weight=w)
            p[va] = np.clip(m.predict(Fva.loc[va, cs]), 0, 1)
        grid = {}
        for pi in PIS:
            for st in STRESS:
                w = scenario_weights(yva, dva, pi, st, q50, q75)
                grid[f"{pi:.2f}_{st}"] = wrmse(yva, p, w)
        shrink = {}
        for lam in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
            sp = lam * p
            shrink[f"shrink{lam}"] = {f"{pi:.2f}_{st}": wrmse(yva, sp, scenario_weights(yva, dva, pi, st, q50, q75))
                                       for pi in PIS for st in STRESS}
        results[tag] = {"w2_grid": grid, "shrink_grid": shrink,
                         "mean_pred_zero_dyn75": float(p[(yva == 0) & (dva > q75)].mean())}
        np.savez(WORK / f"shape_vs_bg_w2_{tag}.npz", y=yva, p=p, dyn=dva,
                 cluster=(mva["station"] + "_" + mva["t0"].str[:10]).to_numpy())
        print(f"{tag} W2 retrain done {time.time() - t0:.0f}s", flush=True)
    results["runtime_s"] = round(time.time() - t0, 1)
    return results


def boot_scenario_ci(y, p, dyn, clusters, pi, stress, q50, q75, n=2000, seed=20261025):
    """Cluster bootstrap ((station, day) blocks) of the weighted RMSE for one scenario."""
    rng = np.random.default_rng(seed)
    u, inv = np.unique(clusters, return_inverse=True)
    idx_by = [np.where(inv == k)[0] for k in range(len(u))]
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx_by[k] for k in rng.integers(0, len(u), len(u))])
        w = scenario_weights(y[pick], dyn[pick], pi, stress, q50, q75)
        vals.append(wrmse(y[pick], p[pick], w))
    return float(np.mean(vals)), [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def main():
    dyn_bg = bg_dynamics()
    q50, q75 = np.quantile(dyn_bg, [0.5, 0.75])
    a = part_a(dyn_bg, q50, q75)
    b = part_b(dyn_bg, q50, q75)
    (RESULTS / "shape_vs_background.json").write_text(json.dumps({"a": a, "b": b, "q50": q50, "q75": q75}, indent=1))

    lines = ["# Shape (v1 hard-edged vs v2 smooth) vs background noisiness: separating the two hypotheses", "",
             "Nothing fitted on Test.csv. Background-stress thresholds (release windows' own broadband temporal SD): "
             f"median {q50:.2f} dB, upper quartile {q75:.2f} dB.", "",
             "## Part A: existing M1 OOF (no retraining) -- mean prediction on zero-addition (y=0) windows, by background stress", "",
             "| passage shape used to simulate+train | all backgrounds | > median (dyn50) | > upper quartile (dyn75) | zero-window n (all/dyn50/dyn75) |",
             "|---|---:|---:|---:|---|"]
    for tag, label in (("v1", "v1 hard-edged"), ("v2", "v2 smooth envelope")):
        r = a[tag]["zero_window_mean_pred_by_stress"]
        lines.append(f"| {label} | {r['all']['mean_pred_zero']:.3f} | {r['dyn50']['mean_pred_zero']:.3f} | "
                      f"{r['dyn75']['mean_pred_zero']:.3f} | {r['all']['n_zero_kept']}/{r['dyn50']['n_zero_kept']}/{r['dyn75']['n_zero_kept']} |")
    lines += ["", "If the two rows are close, busy backgrounds inflate the prediction on true-zero windows by a "
              "similar amount regardless of which passage envelope the model was trained on -- i.e. the effect is "
              "driven by the background, not by the v1/v2 envelope choice.", "",
              "## Part A: weighted RMSE at pi=0.65 by background stress (existing OOF, no retrain)", "",
              "| shape | 0.65_all | 0.65_dyn50 | 0.65_dyn75 |", "|---|---:|---:|---:|"]
    for tag, label in (("v1", "v1 hard-edged"), ("v2", "v2 smooth envelope")):
        g = a[tag]["wrmse_grid"]
        lines.append(f"| {label} | {g['0.65_all']:.3f} | {g['0.65_dyn50']:.3f} | {g['0.65_dyn75']:.3f} |")

    lines += ["", "## Part B: W2 scheme retrained from scratch on v1 vs v2 (same recipe as robust_eval.py)", "",
              f"Runtime {b['runtime_s']} s (both shapes, 5 folds each).", "",
              "| shape | 0.65_all | 0.65_dyn50 | 0.65_dyn75 | mean pred on zero windows, dyn75 |",
              "|---|---:|---:|---:|---:|"]
    for tag, label in (("v1", "v1 hard-edged, W2"), ("v2", "v2 smooth, W2")):
        g = b[tag]["w2_grid"]
        lines.append(f"| {label} | {g['0.65_all']:.3f} | {g['0.65_dyn50']:.3f} | {g['0.65_dyn75']:.3f} | "
                      f"{b[tag]['mean_pred_zero_dyn75']:.3f} |")

    lines += ["", "## Part B: best shrink factor at pi=0.65, dyn75 (worst-case background stress), both shapes", "",
              "| shape | shrink | 0.65_all | 0.65_dyn50 | 0.65_dyn75 |", "|---|---|---:|---:|---:|"]
    for tag, label in (("v1", "v1 hard-edged, W2"), ("v2", "v2 smooth, W2")):
        best_lam, best_v = None, 9
        for lam_name, g in b[tag]["shrink_grid"].items():
            if g["0.65_dyn75"] < best_v:
                best_v, best_lam = g["0.65_dyn75"], lam_name
        g = b[tag]["shrink_grid"][best_lam]
        lines.append(f"| {label} | {best_lam} | {g['0.65_all']:.3f} | {g['0.65_dyn50']:.3f} | {g['0.65_dyn75']:.3f} |")

    # cluster-bootstrap CI for the single comparison that would motivate a new submission:
    # v1 hard-edged W2 x shrink0.6 vs the already-submitted v2 smooth W2 x shrink0.5, at pi=0.65 / dyn75 (worst case)
    d1 = np.load(WORK / "shape_vs_bg_w2_v1.npz", allow_pickle=True)
    d2 = np.load(WORK / "shape_vs_bg_w2_v2.npz", allow_pickle=True)
    ci_rows = []
    for tag, d, lam in (("v1_shrink0.6", d1, 0.6), ("v2_shrink0.5 (submitted)", d2, 0.5)):
        mean, ci = boot_scenario_ci(d["y"], lam * d["p"], d["dyn"], d["cluster"], 0.65, "dyn75", q50, q75)
        ci_rows.append((tag, mean, ci))
    lines += ["", "## Cluster-bootstrap 95% CI (2000 resamples of (station, day) blocks) at pi=0.65, dyn75",
              "comparing the candidate (v1 W2 shrink0.6) to the already-submitted model (v2 W2 shrink0.5)", "",
              "| variant | mean wrmse | 95% CI |", "|---|---:|---|"]
    for tag, mean, ci in ci_rows:
        lines.append(f"| {tag} | {mean:.3f} | {ci[0]:.3f}-{ci[1]:.3f} |")
    overlap = not (ci_rows[0][2][1] < ci_rows[1][2][0] or ci_rows[1][2][1] < ci_rows[0][2][0])
    lines += ["", f"CIs {'overlap' if overlap else 'do not overlap'} -> "
              f"{'the difference is not clearly resolved by this check' if overlap else 'v1 shrink0.6 is clearly better on this rebuilt scenario'}.", ""]

    lines += ["", "For reference, the already-submitted v2 W2 x shrink0.5 scored public 0.8090 (RMSE 0.191); "
              "its own rebuilt-validation worst case at pi=0.65/dyn75 was 0.184 (results/robust_eval.md). "
              "If v1's best-shrink dyn75 number above is close to v2's 0.184-0.185 range, the passage-envelope "
              "choice (v1 vs v2) does not change how much the busy-background robustness fix is needed or how "
              "well it works -- supporting H_bg (background noisiness) over H_shape (envelope mismatch) as the "
              "dominant, actionable driver of the validation-to-public gap.", ""]
    (RESULTS / "shape_vs_background.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
