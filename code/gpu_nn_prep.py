"""A2 (2026-11-05): pack the v1_rel_norm features and relative windows (15x25) into an npz for GPU training (gpu_nn_train.py).
CPU only (a few minutes). Run: nice -n 19 .venv/bin/python code/gpu_nn_prep.py  -> work/gpu_nn/data.npz
Same feature columns, cleaning (clean_transient), validation and reference (REF_W2_x0.5) as LightGBM v1_rel_norm (code/robust_v3c.py).
"""
import numpy as np, pandas as pd
from common import WORK
from evaluate import cols
from features import make_features
from features_v3 import shape_features
from robust_v3 import PI, STRESS, load_pool, stress_masks
from robust_v3c import feats
from sim_v3 import clean_transient

def rel_window(X):
    X, _ = clean_transient(X); X = np.asarray(X, np.float64)
    med = np.nanmedian(X, axis=1, keepdims=True)
    jit = np.nanmedian(np.abs(np.diff(X, axis=1)), axis=1, keepdims=True) + 0.5
    R = (X - med) / jit
    miss = ~np.isfinite(R)
    return np.nan_to_num(R, nan=0.0).astype(np.float32), miss.astype(np.float32)

bgc = np.load(WORK / "sa_windows_clean.npz")
dyn = make_features(bgc["X"])["temporal_tot_sd"].to_numpy(); jump = shape_features(bgc["X"])["shape_absdiff_med"].to_numpy()
q = {"dyn50": float(np.quantile(dyn, .5)), "dyn75": float(np.quantile(dyn, .75)), "jump75": float(np.quantile(jump, .75))}
out = {}
colnames = None
for k in ["train_v3c1", "train_v3c2", "val_v3c2", "val_v3c1"]:
    X, y, m = load_pool(k)
    F = feats(X)
    if colnames is None:
        colnames = cols(F, ["temporal", "excess", "tnorm"])
    R, M = rel_window(X)
    out[f"{k}_F"] = F[colnames].to_numpy(np.float32); out[f"{k}_y"] = y.astype(np.float32)
    out[f"{k}_st"] = m["station"].to_numpy().astype(str); out[f"{k}_R"] = R; out[f"{k}_M"] = M
    if k.startswith("val"):
        masks = stress_masks(dyn[m["bg"].to_numpy()], jump[m["bg"].to_numpy()], q)
        for s in STRESS: out[f"{k}_mask_{s}"] = masks[s]
        out[f"{k}_cluster"] = (m["station"] + "_" + m["t0"].str[:10]).to_numpy().astype(str)
    print(k, X.shape, len(colnames), flush=True)
oof = pd.read_csv(WORK / "oof_v3.csv", dtype={"station": str})
out["val_v3c2_ref"] = oof["REF_W2_x0.5"].to_numpy(np.float32)
out["colnames"] = np.array(colnames)
np.savez_compressed(WORK / "gpu_nn" / "data.npz", **out)
print("saved", (WORK / "gpu_nn" / "data.npz").stat().st_size)
