"""Cut real South African background windows (15 min x 25 bands) from the released training parquet files.

Run (from products/zindi_vessel_noise_2026/):  nice -n 19 .venv/bin/python code/sa_windows.py
Writes work/sa_windows.npz with
  X       (N, 15, 25) float32 band levels in the export dB convention, NaN = missing minute
  station (N,) station id string such as "07"
  recorder(N,) recorder string
  t0      (N,) window start (export clock, ISO string)

Window rule (declared for the write-up):
  * windows are aligned to the export clock at quarter hours (hh:00, :15, :30, :45);
  * a row belongs to minute position floor((t - start) / 60 s); if two rows fall in one position the first is kept;
  * a minute is missing (NaN in all 25 bands) when there is no row, dur < 55 s, or any of the 25 bands is not finite;
  * a window is kept when at least 13 of 15 minutes are observed and one recorder produced all of its rows;
  * at most MAX_PER_REC windows per (station, recorder), sampled uniformly at random (seed common.SEED).
Nothing from Test.csv is used here.
"""
import numpy as np
import pandas as pd

from common import DATA, N_BAND, N_MIN, SA_COLS, SEED, WORK

MAX_PER_REC = 1500
MIN_OBS = 13


def windows_for(df):
    df = df.sort_values("t")
    start = df["t"].dt.floor("15min")
    pos = ((df["t"] - start).dt.total_seconds() // 60).astype(int)
    ok = (df["dur"] >= 55) & np.isfinite(df[SA_COLS].to_numpy()).all(axis=1)
    df = df.assign(_start=start, _pos=pos, _ok=ok)
    df = df[df["_ok"] & (df["_pos"] < N_MIN)].drop_duplicates(["_start", "_pos"], keep="first")
    counts = df.groupby("_start")["_pos"].size()
    keep = counts[counts >= MIN_OBS].index
    return df[df["_start"].isin(keep)], keep


def main():
    rng = np.random.default_rng(SEED)
    Xs, st, rec, t0s = [], [], [], []
    for p in sorted((DATA / "sa_real" / "acoustics").glob("*.parquet")):
        station = p.stem.split("_")[0]
        df = pd.read_parquet(p, columns=["recorder", "t", "dur"] + SA_COLS)
        for r, d in df.groupby("recorder"):
            d, keep = windows_for(d)
            if len(keep) == 0:
                continue
            chosen = rng.choice(np.array(keep), size=min(MAX_PER_REC, len(keep)), replace=False)
            d = d[d["_start"].isin(set(chosen))]
            idx = {s: i for i, s in enumerate(sorted(chosen))}
            X = np.full((len(idx), N_MIN, N_BAND), np.nan, np.float32)
            X[d["_start"].map(idx).to_numpy(), d["_pos"].to_numpy()] = d[SA_COLS].to_numpy(np.float32)
            Xs.append(X)
            st += [station] * len(idx)
            rec += [r] * len(idx)
            t0s += [str(s) for s in sorted(chosen)]
            print(f"{p.stem:22s} {r:45s} candidate windows {len(keep):7d} kept {len(idx):5d}", flush=True)
    X = np.concatenate(Xs)
    np.savez_compressed(WORK / "sa_windows.npz", X=X, station=np.array(st), recorder=np.array(rec), t0=np.array(t0s))
    miss = ~np.isfinite(X).all(axis=2)
    print("total", X.shape, "windows with a missing minute", int(miss.any(1).sum()),
          "missing by position", miss.sum(0).tolist())


if __name__ == "__main__":
    main()
