"""How much do the conclusions depend on our own share prior? Re-weight the out-of-station validation
predictions (work/oof_val_<tag>.csv) to other zero fractions and other non-zero share densities.

Run: nice -n 19 .venv/bin/python code/sensitivity.py --tag v1   -> results/sensitivity_<tag>.md
Models are NOT retrained (that is the point: the models saw one prior; we ask how their error moves when the
test's unknown prior differs). Non-zero densities: our log-SNR prior (weight 1), uniform share on (0, 1),
and a low-share prior Beta(1, 4); weights are histogram ratios on 20 bins.
"""
import argparse

import numpy as np
import pandas as pd

from common import RESULTS, WORK

MODELS = ["C0_const_0.1", "C1_const_train_mean", "C2_received_energy", "C3_excess_q10_isotonic",
          "M1_gbm_all", "M2_gbm_all_plus_cells"]


def target_density(name, x):
    if name == "uniform":
        return np.ones_like(x)
    if name == "beta14":
        return 4 * (1 - x) ** 3
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="v1"); a = ap.parse_args()
    d = pd.read_csv(WORK / f"oof_val_{a.tag}.csv")
    y = d["y"].to_numpy(); nz = y > 0
    bins = np.linspace(0, 1, 21); idx = np.clip(np.digitize(y, bins) - 1, 0, 19)
    hist = np.bincount(idx[nz], minlength=20) / nz.sum()
    centres = (bins[:-1] + bins[1:]) / 2
    rows = []
    for dens in ("ours", "uniform", "beta14"):
        if dens == "ours":
            w_nz = np.ones(nz.sum())
        else:
            tgt = target_density(dens, centres); tgt = tgt / tgt.sum()
            ratio = np.where(hist > 0, tgt / np.maximum(hist, 1e-12), 0)
            w_nz = ratio[idx[nz]]
        for pz in (0.1, 0.3, 0.5, 0.7):
            w = np.zeros(len(y))
            w[~nz] = pz / max((~nz).sum(), 1)
            w[nz] = (1 - pz) * w_nz / w_nz.sum()
            r = {"nonzero_density": dens, "zero_frac": pz}
            for m in MODELS:
                if m in d:
                    r[m] = float(np.sqrt(np.sum(w * (y - d[m].to_numpy()) ** 2)))
            rows.append(r)
    t = pd.DataFrame(rows)
    lines = [f"# Prior sensitivity ({a.tag})", "", "Weighted RMSE of the same out-of-station predictions under other share priors.", "",
             "| non-zero density | zero fraction | " + " | ".join(c for c in MODELS if c in t) + " |",
             "|---|---:|" + "---:|" * sum(c in t for c in MODELS)]
    for _, r in t.iterrows():
        lines.append(f"| {r['nonzero_density']} | {r['zero_frac']:.1f} | " +
                     " | ".join(f"{r[c]:.4f}" for c in MODELS if c in t) + " |")
    (RESULTS / f"sensitivity_{a.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
