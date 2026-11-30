"""Train one model on the whole simulated train pool, then predict (a) Test.csv and (b) every real South
African background window (the relative vessel-activity map input).

Run (from products/zindi_vessel_noise_2026/):
  nice -n 19 .venv/bin/python code/train_predict.py [--model M1_gbm_all]
Writes results/submission_<model>.csv (NOT uploaded by this script), work/model_<model>.txt (LightGBM model),
work/real_pred_<model>.csv (station, recorder, t0, prediction, received level) and results/train_<model>.json
(training time, inference time, model size, peak memory).
Test.csv is only transformed by the fixed per-window feature code and passed to predict(); nothing is fitted on it.
"""
import argparse
import json
import resource
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import DATA, RESULTS, WORK
from evaluate import LGB_PARAMS, load, model_specs
from features import make_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="M1_gbm_all")
    ap.add_argument("--sim", default="", help="suffix of the simulated train pool, e.g. _v2 (output files get the suffix)")
    ap.add_argument("--weights", default="", choices=["", "W1", "W2"],
                    help="W1: zero windows carry 0.65 of the weight; W2: W1 and busy backgrounds x3 (code/robust_eval.py)")
    ap.add_argument("--shrink", type=float, default=1.0, help="fixed post-hoc map p -> shrink * p * 1[p > snap]")
    ap.add_argument("--snap", type=float, default=0.0)
    a = ap.parse_args()
    Ftr, ytr, mtr = load("train", True, a.sim)
    cs = model_specs(Ftr)[a.model]
    w = None
    if a.weights:
        from robust_eval import bg_dynamics
        dyn = bg_dynamics(); q50 = float(np.quantile(dyn, 0.5))
        z = ytr == 0
        w = np.ones(len(ytr)); w[z] = 0.65 / z.sum(); w[~z] = 0.35 / (~z).sum()
        if a.weights == "W2":
            w = w * np.where(dyn[mtr["bg"].to_numpy()] > q50, 3.0, 1.0)
        w = w / w.mean()
    tag = a.sim + (f"_{a.weights}" if a.weights else "") + (f"_s{a.shrink:g}" if a.shrink != 1 else "") + (f"_t{a.snap:g}" if a.snap else "")
    t0 = time.time()
    m = lgb.LGBMRegressor(**LGB_PARAMS).fit(Ftr[cs], ytr, sample_weight=w)
    t_train = time.time() - t0
    path = WORK / f"model_{a.model}{tag}.txt"
    m.booster_.save_model(str(path))

    test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
    sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str})
    X = test.drop(columns="ID").to_numpy(np.float32).reshape(-1, 15, 25)
    t1 = time.time()
    p = np.clip(m.predict(make_features(X, with_cells=True)[cs]), 0, 1)
    p = a.shrink * p * (p > a.snap)
    t_inf = time.time() - t1
    sub = sample[["ID"]].merge(pd.DataFrame({"ID": test["ID"], "share_added_vessel": p,
                                             "score_added_vessel": p}), on="ID", how="left")
    assert sub["ID"].tolist() == sample["ID"].tolist() and np.isfinite(sub.iloc[:, 1:].to_numpy()).all()
    assert ((sub.iloc[:, 1:] >= 0) & (sub.iloc[:, 1:] <= 1)).all().all()
    sub.to_csv(RESULTS / f"submission_{a.model}{tag}.csv", index=False)

    bg = np.load(WORK / "sa_windows.npz")
    Fr = make_features(bg["X"], with_cells=True)
    pr = np.clip(m.predict(Fr[cs]), 0, 1)
    pr = a.shrink * pr * (pr > a.snap)
    pd.DataFrame({"station": bg["station"], "recorder": bg["recorder"], "t0": bg["t0"], "pred": pr,
                  "received_db": Fr["level_total_med"]}).to_csv(WORK / f"real_pred_{a.model}{tag}.csv", index=False)
    info = {"model": a.model, "sim": a.sim, "weights": a.weights, "shrink": a.shrink, "snap": a.snap, "n_features": len(cs), "n_train": int(len(ytr)), "train_s": round(t_train, 1),
            "test_inference_s": round(t_inf, 2), "model_bytes": path.stat().st_size,
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
            "test_pred_mean": float(p.mean()), "test_pred_quantiles": np.quantile(p, [0.1, 0.5, 0.9]).round(4).tolist(),
            "real_pred_mean": float(pr.mean())}
    (RESULTS / f"train_{a.model}{tag}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
