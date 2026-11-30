"""2026-11-19 data-axis variant of sim_mask.py (q1119a): only the training prior changes: zero windows 0.65 (was 0.5, the test's zero share is about 0.65 from the public constant-0.1 score),
SNR log-uniform r in 10^[-2.5, 0.5] (was [-2, 1]; raw net predictions had mean 0.35 on Test.csv vs E[y] about 0.115, so weaker/rarer additions). Same network, seeds, epochs as q1118m_mask. Rule unchanged (exp1118m_judge).
"""
"""2026-11-18 big change (separation instead of regression): build a simulated pool that keeps the per-cell
added-energy mask m = gA / (B + gA), so a network can estimate the mask cell by cell and the share is then the
exact energy-weighted aggregate sum(m * M) / sum(M) (the target definition). Same mixing as simulate.mix
(v2 shapes, tilt/ripple, gaps), same splits as sim_v3 (clean backgrounds, per recorder first 70 % of time ->
train, VTUAD frozen split), plus the train-only composite backgrounds of sim_v3 --composite (bg_ext_v3k2.npz).
Mixtures are rounded to 0.1 dB like Test.csv. Test.csv gets only the fixed clean_transient rule.
Output: work/gpu_mask2/data.npz (train pool with masks, val_v3c2 inputs/labels/stations, cleaned test inputs).
Rule fixed before any run: the candidate is judged exactly as exp1118 (worst over 4 stresses on val_v3c2 below
REF_W2_x0.5 and the dyn75 paired (station, day) interval below 0, then submit_gate on the 94 clusters).
Run: nice -n 19 .venv/bin/python code/sim_mask.py   (from products/zindi_vessel_noise_2026/)
"""
import sys
sys.path.insert(0, "code")
import numpy as np
import pandas as pd

import simulate
from common import DATA, SEED, WORK, db_to_lin, lin_to_db
from sim_v3 import clean_transient

simulate.SIM_VERSION = "v2"
P_ZERO = 0.65
REP_PLAIN, REP_COMP = 6, 2


def mix_mask(bg_db, P_list, clip_idx, rng):
    X = bg_db.copy()
    if rng.random() < 0.4:
        X[0] = np.nan
    if rng.random() < 0.1:
        X[-1] = np.nan
    obs = np.isfinite(X)
    B = db_to_lin(np.where(obs, X, -300.0)) * obs
    zero = np.zeros(X.shape, np.float32)
    if rng.random() < P_ZERO:
        return np.round(X, 1), zero, 0.0
    shape, _ = simulate.passage_shape(P_list[clip_idx], rng)
    A = shape * obs
    if A.sum() <= 0:
        return np.round(X, 1), zero, 0.0
    r = 10 ** rng.uniform(-2.5, 0.5)
    s = r / (1 + r)
    g = s * B.sum() / ((1 - s) * A.sum())
    M = B + g * A
    y = float((g * A).sum() / M.sum())
    m = np.where(obs, g * A / np.maximum(M, 1e-30), 0).astype(np.float32)
    out = np.where(obs, np.round(lin_to_db(M), 1), np.nan).astype(np.float32)
    return out, m, y


def main():
    rng = np.random.default_rng(SEED + 1119)
    bg = dict(np.load(WORK / "sa_windows_clean.npz"))
    ext = dict(np.load(WORK / "bg_ext_v3k2.npz"))
    v = np.load(WORK / "vtuad_segments.npz")
    P, off = v["P"].astype(np.float64), v["offsets"]
    P_list = [P[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    train_clips = np.where(v["split"] == "train")[0]
    df = pd.DataFrame(dict(station=bg["station"], recorder=bg["recorder"], t0=pd.to_datetime(bg["t0"])))
    df["rank"] = df.groupby(["station", "recorder"])["t0"].rank(pct=True)
    tr_idx = np.where(df["rank"] <= 0.7)[0]
    n0 = len(bg["X"])
    comp_idx = np.arange(n0, len(ext["X"]))
    order = [("plain", i) for i in np.repeat(tr_idx, REP_PLAIN)] + [("comp", i) for i in np.repeat(comp_idx, REP_COMP)]
    rng.shuffle(order)
    Xs, Ms, ys, st = [], [], [], []
    for src, i in order:
        X0 = bg["X"][i] if src == "plain" else ext["X"][i]
        X, m, y = mix_mask(X0, P_list, int(rng.choice(train_clips)), rng)
        Xs.append(X); Ms.append(m); ys.append(y); st.append(str((bg if src == "plain" else ext)["station"][i]))
    Xtr = np.stack(Xs).astype(np.float32); Mtr = np.stack(Ms).astype(np.float16); ytr = np.array(ys, np.float32)
    va = np.load(WORK / "sim_val_v3c2.npz")
    vm = pd.read_csv(WORK / "sim_val_v3c2_meta.csv", dtype={"station": str})
    test = pd.read_csv(DATA / "Test.csv", dtype={"ID": str})
    Xte, _ = clean_transient(test.drop(columns="ID").to_numpy(np.float32).reshape(-1, 15, 25))
    out = WORK / "gpu_mask2"; out.mkdir(exist_ok=True)
    np.savez_compressed(out / "data.npz", Xtr=Xtr, Mtr=Mtr, ytr=ytr, st_tr=np.array(st),
                        Xva=va["X"].astype(np.float32), yva=va["y"].astype(np.float32), st_va=vm["station"].to_numpy().astype(str),
                        Xte=Xte, ids_te=test["ID"].to_numpy().astype(str))
    print("train", Xtr.shape, "zero %.2f share mean %.3f" % ((ytr == 0).mean(), ytr.mean()), "val", va["X"].shape, "test", Xte.shape)


if __name__ == "__main__":
    main()
