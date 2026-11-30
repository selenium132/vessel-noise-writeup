"""One-file path from the declared simulated training pool to the submitted CSV (W2 x 0.5, public 0.809035).

Run (from products/zindi_vessel_noise_2026/):
  nice -n 19 .venv/bin/python code/predict.py --out results/repro_W2_s0.5.csv            # retrain, then predict
  nice -n 19 .venv/bin/python code/predict.py --out results/repro_W2_s0.5.csv --model-file work/model_M1_gbm_all_v2_W2_s0.5.txt   # inference only

Inputs: data/Test.csv, data/sample_submission.csv (organisers), work/sim_train_v2.npz + _meta.csv (the simulated
mixtures built by code/simulate.py from the South African background windows and the VTUAD clips) and, for the
retrain path only, the per-window weight flag work/sim_train_v2_w2flag.csv (written once by --make-flag from
code/robust_eval.py bg_dynamics; one 0/1 value per training window, no measurement values).
Test.csv is only turned into fixed per-window features and passed to predict(); nothing is fitted on it.
Writes the CSV and <out>.json (seconds per step, peak memory, versions, sha-256 of the CSV).
"""
import argparse
import hashlib
import json
import platform
import resource
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from common import DATA, WORK
from evaluate import LGB_PARAMS, load, model_specs
from features import make_features

SHRINK = 0.5


def peak_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)   # macOS: bytes


def make_flag():
    from robust_eval import bg_dynamics
    dyn = bg_dynamics()
    meta = pd.read_csv(WORK / "sim_train_v2_meta.csv", dtype={"station": str})
    flag = (dyn[meta["bg"].to_numpy()] > np.quantile(dyn, 0.5)).astype(int)
    pd.DataFrame({"busy_bg": flag}).to_csv(WORK / "sim_train_v2_w2flag.csv", index=False)
    print("flag written", flag.sum(), "busy of", len(flag))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=False)
    ap.add_argument("--model-file", default="")
    ap.add_argument("--make-flag", action="store_true")
    a = ap.parse_args()
    if a.make_flag:
        return make_flag()
    T = {}
    t = time.time()
    Ftr = None
    if a.model_file:
        booster = lgb.Booster(model_file=a.model_file)
        cs = booster.feature_name()
        T["load_model_s"] = round(time.time() - t, 2)
        predict = lambda X: booster.predict(X[cs])
    else:
        Ftr, ytr, _ = load("train", True, "_v2")
        cs = model_specs(Ftr)["M1_gbm_all"]
        T["pool_features_s"] = round(time.time() - t, 1)
        z = ytr == 0
        w = np.ones(len(ytr)); w[z] = 0.65 / z.sum(); w[~z] = 0.35 / (~z).sum()    # W1: zero windows carry 0.65 of the weight
        busy = pd.read_csv(WORK / "sim_train_v2_w2flag.csv")["busy_bg"].to_numpy()
        w = w * np.where(busy == 1, 3.0, 1.0)                                      # W2: busy backgrounds x3
        w = w / w.mean()
        t = time.time()
        m = lgb.LGBMRegressor(**LGB_PARAMS).fit(Ftr[cs], ytr, sample_weight=w)
        T["fit_s"] = round(time.time() - t, 1)
        predict = lambda X: m.predict(X[cs])
    test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
    sample = pd.read_csv(DATA / "sample_submission.csv", dtype={"ID": str})
    t = time.time()
    X = make_features(test.drop(columns="ID").to_numpy(np.float32).reshape(-1, 15, 25), with_cells=True)
    T["test_features_s"] = round(time.time() - t, 2)
    t = time.time()
    p = SHRINK * np.clip(predict(X), 0, 1)
    T["test_predict_s"] = round(time.time() - t, 2)
    sub = sample[["ID"]].merge(pd.DataFrame({"ID": test["ID"], "share_added_vessel": p, "score_added_vessel": p}),
                               on="ID", how="left")
    assert sub["ID"].tolist() == sample["ID"].tolist() and len(sub) == 1500
    assert np.isfinite(sub.iloc[:, 1:].to_numpy()).all() and ((sub.iloc[:, 1:] >= 0) & (sub.iloc[:, 1:] <= 1)).all().all()
    sub.to_csv(a.out, index=False)
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    info = dict(mode="inference_only" if a.model_file else "retrain", seconds=T, peak_rss_mb=peak_mb(), sha256=sha,
                n_features=len(cs), versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                                  lightgbm=lgb.__version__, sklearn=sklearn.__version__),
                machine=platform.platform(), lgb_threads=LGB_PARAMS["num_threads"])
    open(str(a.out) + ".json", "w").write(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
