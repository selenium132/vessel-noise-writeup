"""2026-11-26 sim_v5 (new file; sim_v3 untouched). CPU only. Test.csv is not used here.
Changes vs sim_v3 --shape v2:
 (1) y=0 windows (P_ZERO 0.3 -> 0.15) use only backgrounds from the top 35% of 3162 Hz in-window SD of the train pool;
     other windows draw backgrounds with weight 3 for the busier half, 1 for the quieter half.
 (2) passages: 1-3 clips summed (different clips, independent shapes), each with a fast CPA (tau log-U(0.2,3) min) or
     a sharp-ramp taper (0.2-1 min) or step; this raises onsets/overlaps inside the window.
Run: nice -n 19 .venv/bin/python code/sim_v5.py -> work/sim_train_v5b.npz (+_meta.csv)"""
import numpy as np, pandas as pd
import simulate
from common import SEED, WORK, N_MIN, N_BAND
import sim_v3
simulate.P_ZERO = 0.0  # zero decided by caller

P_ZERO4 = 0.15
BAND = 20
orig_shape = simulate.passage_shape

def envelope4(Q_full, rng):
    t = (np.arange(simulate.N_SEG) + 0.5) / simulate.SEG_PER_MIN
    kind = rng.choice(["cpa", "taper", "step"], p=[0.5, 0.25, 0.25])
    if kind == "cpa":
        tau = float(np.exp(rng.uniform(np.log(0.2), np.log(3.0)))); tc = rng.uniform(-3, 18)
        return Q_full * (1.0 / (1.0 + ((t - tc) / tau) ** 2))[:, None], kind, 1.0
    return None, kind, None

def shape_multi(P, rng):
    simulate.SIM_VERSION = "v2"
    simulate.envelope = envelope4
    s, d = orig_shape(P, rng)
    extra = rng.choice([0, 1, 2], p=[0.4, 0.35, 0.25])
    for _ in range(extra):
        P2 = P_LIST[int(rng.choice(TRAIN_CLIPS))]
        s2, _ = orig_shape(P2, rng)
        s = s + s2 * np.exp(rng.uniform(np.log(0.2), np.log(2.0)))
    d["n_pass"] = 1 + extra
    dt = rng.uniform(-7, -1); lf = np.log10(simulate.CENTRES / 1000.0)
    s = s * simulate.db_to_lin(dt * lf)[None, :]; d["dtilt"] = dt
    return s, d

def mix5(bg_db, P_list, clip_idx, rng):
    X = bg_db.copy()
    if rng.random() < 0.4: X[0] = np.nan
    if rng.random() < 0.1: X[-1] = np.nan
    obs = np.isfinite(X); B = simulate.db_to_lin(np.where(obs, X, -300.0)) * obs
    info = dict(clip=-1, stretch=np.nan, tilt=np.nan, coverage=0.0, share_drawn=0.0, envelope="none")
    if clip_idx is None: return X, 0.0, info
    shape, d = simulate.passage_shape(P_list[clip_idx], rng); A = shape * obs
    if A.sum() <= 0: return X, 0.0, info
    r = 10 ** rng.uniform(-2.0, 1.0); sh = r / (1 + r)
    g = sh * B.sum() / ((1 - sh) * A.sum()); M = B + g * A
    y = float((g * A).sum() / M.sum())
    info.update(d, clip=int(clip_idx), share_drawn=sh)
    return np.where(obs, simulate.lin_to_db(M), np.nan).astype(np.float32), y, info

def main():
    global P_LIST, TRAIN_CLIPS
    rng = np.random.default_rng(SEED + 1126)
    bg = sim_v3.clean_backgrounds()
    v = np.load(WORK / "vtuad_segments.npz"); P, off = v["P"].astype(np.float64), v["offsets"]
    P_LIST = [P[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    TRAIN_CLIPS = np.where(v["split"] == "train")[0]
    df = pd.DataFrame(dict(station=bg["station"], recorder=bg["recorder"], t0=pd.to_datetime(bg["t0"])))
    df["rank"] = df.groupby(["station", "recorder"])["t0"].rank(pct=True)
    tr_idx = np.where(df["rank"] <= 0.7)[0]
    sd = np.nanstd(bg["X"][:, :, BAND].astype(np.float64), 1); sd = np.nan_to_num(sd)
    thr35 = np.quantile(sd[tr_idx], 0.65); med = np.median(sd[tr_idx])
    busy_y0 = tr_idx[sd[tr_idx] >= thr35]
    w = np.where(sd[tr_idx] >= med, 3.0, 1.0); w /= w.sum()
    simulate.passage_shape = shape_multi
    N = 25000; Xs, ys, rows = [], [], []
    for _ in range(N):
        zero = rng.random() < P_ZERO4
        i = int(rng.choice(busy_y0)) if zero else int(rng.choice(tr_idx, p=w))
        c = int(rng.choice(TRAIN_CLIPS))
        X, y, info = mix5(bg["X"][i], P_LIST, None if zero else c, rng)
        Xs.append(X); ys.append(y)
        rows.append(dict(bg=i, station=str(bg["station"][i]), recorder=str(bg["recorder"][i]), t0=str(bg["t0"][i]), **info))
    X = np.stack(Xs); y = np.array(ys); m = pd.DataFrame(rows); m["y"] = y
    np.savez_compressed(WORK / "sim_train_v5b.npz", X=X, y=y); m.to_csv(WORK / "sim_train_v5b_meta.csv", index=False)
    print(X.shape, "share mean %.3f zero %.2f" % (y.mean(), (y == 0).mean()))
main()
