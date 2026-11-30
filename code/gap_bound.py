"""Can a different share prior alone explain the public RMSE 0.3072 of the submitted model (M2, sim v2)?

Run: nice -n 19 .venv/bin/python code/gap_bound.py  -> results/gap_bound.md

Argument. Write the test MSE as a mixture over target bins b: MSE = sum_b w_b MSE_b, where w_b is the test's
(unknown) share prior and MSE_b the error inside bin b. If the model behaves on test windows of a given target
as it does on our validation windows of that target (only the prior differs), then MSE_b is the validation's
bin error and MSE <= max_b MSE_b, whatever w_b is. So RMSE above sqrt(max_b MSE_b) means the inputs given the
target differ between our simulation and the test (covariate shift), not only the prior.
Uncertainty: cluster bootstrap over (station, day) for the bin errors; the public value is one number on ~450
windows (sampling noise of an RMSE near 0.3 on 450 windows is about +-0.02 when errors are roughly normal).
Also the two moment equations from the constant benchmark (0.7539) give the admissible (E[y], E[y^2]).
"""
import numpy as np
import pandas as pd

from common import RESULTS, SEED, WORK

BINS = [-1, 0, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.01]


def main():
    d = pd.read_csv(WORK / "oof_val_v2.csv", dtype={"station": str})
    y = d["y"].to_numpy(); clusters = (d["station"] + "_" + d["t0"].str[:10]).to_numpy()
    b = np.digitize(y, BINS[1:-1], right=True)
    models = ["M1_gbm_all", "M2_gbm_all_plus_cells", "C0_const_0.1"]
    rng = np.random.default_rng(SEED)
    u, inv = np.unique(clusters, return_inverse=True); idx_by = [np.where(inv == k)[0] for k in range(len(u))]
    lines = ["# Prior-only bound on the public RMSE", "",
             "Validation: sim v2, station-held-out OOF (work/oof_val_v2.csv). RMSE inside each target bin; the bound row adds the 97.5 % point of the cluster-bootstrap (station, day) distribution of the max.", "",
             "| target bin | n | " + " | ".join(models) + " |", "|---|---:|" + "---:|" * len(models)]
    labels = ["0", "(0,0.03]", "(0.03,0.1]", "(0.1,0.2]", "(0.2,0.3]", "(0.3,0.5]", "(0.5,0.7]", "(0.7,1]"]
    maxs = {}
    boots = {m: [] for m in models}
    for _ in range(1000):
        pick = np.concatenate([idx_by[k] for k in rng.integers(0, len(u), len(u))])
        for m in models:
            e = (y[pick] - d[m].to_numpy()[pick]) ** 2; bb = b[pick]
            boots[m].append(max(np.sqrt(e[bb == k].mean()) for k in range(len(labels)) if (bb == k).sum() >= 20))
    for k, lab in enumerate(labels):
        sel = b == k
        cells = []
        for m in models:
            r = np.sqrt(((y[sel] - d[m][sel]) ** 2).mean())
            cells.append(f"{r:.3f}")
            if sel.sum() >= 40:
                maxs[m] = max(maxs.get(m, 0), r)
        lines.append(f"| {lab} | {sel.sum()} | " + " | ".join(cells) + " |")
    lines += ["", "| model | prior-only upper bound on RMSE (max bin, n>=40) | bootstrap 97.5 % of the max | public RMSE |",
              "|---|---:|---:|---:|"]
    pub = {"M2_gbm_all_plus_cells": "0.3072 (submitted 10/23)", "C0_const_0.1": "0.2461 (organiser benchmark)", "M1_gbm_all": "-"}
    for m in models:
        lines.append(f"| {m} | {maxs[m]:.3f} | {np.quantile(boots[m], 0.975):.3f} | {pub[m]} |")
    # moment constraints from the constant benchmark
    lines += ["", "## What the constant benchmark says about the public split", "",
              "1 - RMSE(0.1) = 0.7539 gives E[(y - 0.1)^2] = 0.2461^2 = 0.0606, so E[y^2] = 0.0506 + 0.2 E[y].",
              "With 0 <= y <= 1 (E[y^2] <= E[y] and E[y^2] >= E[y]^2): 0.063 <= E[y] <= 0.346.",
              "Zero fraction implied when the non-zero shares follow a given density g (pi = 1 - 0.0506 / (E[s^2] - 0.2 E[s])):", "",
              "| non-zero density | E[s] | implied zero fraction pi | implied E[y] |", "|---|---:|---:|---:|"]
    rng2 = np.random.default_rng(0)
    fam = {"ours (validation non-zero windows)": y[y > 0], "uniform(0,1)": rng2.uniform(0, 1, 200000)}
    for a, bb in ((-30, 10), (-10, 10), (-20, 0)):
        r = 10 ** rng2.uniform(a / 10, bb / 10, 200000); fam[f"SNR uniform {a}..{bb} dB"] = r / (1 + r)
    for k, s in fam.items():
        g = (s ** 2).mean() - 0.2 * s.mean(); nzf = 0.0506 / g
        txt = f"{1 - nzf:.2f}" if nzf <= 1 else "impossible (needs more than 100 % non-zero)"
        lines.append(f"| {k} | {s.mean():.3f} | {txt} | {nzf * s.mean():.3f} |" if nzf <= 1 else f"| {k} | {s.mean():.3f} | {txt} | - |")
    (RESULTS / "gap_bound.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
