"""Week 4: rebuild the simulated pools with (1) start-of-file transients removed from the backgrounds and
(2) optional busy composite backgrounds, so the model sees more natural busy periods without an addition.

Run (from products/zindi_vessel_noise_2026/):
  nice -n 19 .venv/bin/python code/sim_v3.py --shape v2            -> work/sim_{train,val}_v3c2.npz (+ _meta.csv)
  nice -n 19 .venv/bin/python code/sim_v3.py --shape v1            -> work/sim_{train,val}_v3c1.npz
  nice -n 19 .venv/bin/python code/sim_v3.py --shape v2 --composite -> work/sim_train_v3k2.npz (train pool only)
Also writes work/sa_windows_clean.npz (once).

(1) Transient rule, a fixed per-window transform applied to every window we build or predict (also Test.csv):
    minute 1 is set missing when its broadband level is more than 15 dB above the median of the other observed
    minutes. In the release this fires on 9.0 % of windows (03 Cape Recife 96 %, 06 Riy Banks 99 %, 01 Richards
    Bay 16 %: the first minute of each recording file), in Test.csv inputs on 0.4 % (descriptive count only).
    Without it the 03/06 windows look "busy" (broadband SD about 8 dB) for a reason the test does not contain.
(2) Composite backgrounds (train pool only, never in validation): background i of a station + a gain times
    background j of the same station and pool, j drawn from that station's busier half (broadband SD above the
    station's own median), randomly time-reversed; j's energy fraction in the composite ~ U(0.2, 0.7).
    The composite is a real soundscape plus another real stretch of the same site; the target stays the
    share of the VTUAD addition only, so natural events of the second stretch count as background.
The split rules are those of simulate.py (per recorder: first 70 % of time -> train, last 30 % -> validation;
VTUAD frozen split). Nothing from Test.csv is used except the descriptive count above.
"""
import argparse

import numpy as np
import pandas as pd

import simulate
from common import SEED, WORK
from features import make_features

TRANSIENT_DB = 15.0
N_COMPOSITE = 8000


def clean_transient(X):
    """Fixed rule: NaN minute 1 when it is > 15 dB above the median of the other observed minutes."""
    X = np.array(X, dtype=np.float32, copy=True)
    obs = np.isfinite(X).any(axis=2)
    tot = np.where(obs, 10 * np.log10(np.maximum(np.nansum(np.power(10.0, X.astype(np.float64) / 10), axis=2), 1e-30)), np.nan)
    ref = np.nanmedian(tot[:, 1:], axis=1)
    hit = obs[:, 0] & (tot[:, 0] - ref > TRANSIENT_DB)
    X[hit, 0] = np.nan
    return X, hit


def clean_backgrounds():
    path = WORK / "sa_windows_clean.npz"
    if path.exists():
        return dict(np.load(path))
    bg = dict(np.load(WORK / "sa_windows.npz"))
    bg["X"], hit = clean_transient(bg["X"])
    print("transient minute 1 removed in", int(hit.sum()), "windows;", pd.Series(hit).groupby(bg["station"]).mean().round(3).to_dict())
    np.savez_compressed(path, **bg)
    return bg


def composites(bg, tr_idx, rng, n):
    F = make_features(bg["X"].astype(np.float64))
    sd = F["temporal_tot_sd"].to_numpy()
    st = bg["station"]
    out_X, out_i = [], []
    stations = np.unique(st[tr_idx])
    per = {s: tr_idx[st[tr_idx] == s] for s in stations}
    busy = {s: per[s][sd[per[s]] > np.median(sd[per[s]])] for s in stations}
    # composites per station in proportion to the station's train-pool size
    picks = rng.choice(tr_idx, size=n, replace=True)
    for i in picks:
        s = st[i]
        j = int(rng.choice(busy[s]))
        if j == i:
            continue
        Xi = bg["X"][i].astype(np.float64); Xj = bg["X"][j].astype(np.float64)
        if rng.random() < 0.5:
            Xj = Xj[::-1]
        Li, Lj = np.power(10.0, Xi / 10), np.power(10.0, Xj / 10)
        both = np.isfinite(Li).all(axis=1) & np.isfinite(Lj).all(axis=1)
        if both.sum() < 12:
            continue
        f = rng.uniform(0.2, 0.7)
        g = f * np.nansum(Li[both]) / ((1 - f) * np.nansum(Lj[both]))
        M = np.where(both[:, None], 10 * np.log10(Li + g * Lj), np.nan)
        out_X.append(M.astype(np.float32)); out_i.append(i)
    return np.stack(out_X), np.array(out_i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", choices=["v1", "v2"], default="v2")
    ap.add_argument("--composite", action="store_true")
    a = ap.parse_args()
    simulate.SIM_VERSION = a.shape
    rng = np.random.default_rng(SEED + (7 if a.composite else 0))
    bg = clean_backgrounds()
    v = np.load(WORK / "vtuad_segments.npz")
    P, off = v["P"].astype(np.float64), v["offsets"]
    P_list = [P[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    split = v["split"]
    train_clips, val_clips = np.where(split == "train")[0], np.where(split != "train")[0]
    df = pd.DataFrame(dict(station=bg["station"], recorder=bg["recorder"], t0=pd.to_datetime(bg["t0"])))
    df["rank"] = df.groupby(["station", "recorder"])["t0"].rank(pct=True)
    tr_idx, va_idx = np.where(df["rank"] <= 0.7)[0], np.where(df["rank"] > 0.7)[0]
    tag = ("_v3k" if a.composite else "_v3c") + a.shape[1]
    if a.composite:
        Xc, ic = composites(bg, tr_idx, rng, N_COMPOSITE)
        n0 = len(bg["X"])
        ext = {"X": np.concatenate([bg["X"], Xc]), "station": np.concatenate([bg["station"], bg["station"][ic]]),
               "recorder": np.concatenate([bg["recorder"], bg["recorder"][ic]]),
               "t0": np.concatenate([bg["t0"], bg["t0"][ic]])}
        np.savez_compressed(WORK / f"bg_ext{tag}.npz", **ext, base=np.concatenate([np.arange(n0), ic]))
        Xtr, ytr, mtr = simulate.build(ext, np.arange(n0, n0 + len(ic)), train_clips, P_list, 1, rng)
        mtr["composite"] = 1
        sets = [("train", Xtr, ytr, mtr)]
    else:
        Xtr, ytr, mtr = simulate.build(bg, tr_idx, train_clips, P_list, simulate.REPEATS_TRAIN, rng)
        Xva, yva, mva = simulate.build(bg, va_idx, val_clips, P_list, 1, rng, n_max=simulate.N_VAL)
        sets = [("train", Xtr, ytr, mtr), ("val", Xva, yva, mva)]
    for name, X, y, m in sets:
        m["y"] = y
        m["clip_label"] = [v["label"][c] if c >= 0 else "" for c in m["clip"]]
        np.savez_compressed(WORK / f"sim_{name}{tag}.npz", X=X, y=y)
        m.to_csv(WORK / f"sim_{name}{tag}_meta.csv", index=False)
        print(name, tag, X.shape, "share mean %.3f zero %.2f" % (y.mean(), (y == 0).mean()), flush=True)


if __name__ == "__main__":
    main()
