"""Strategy 126 B: how much does the simulated channel randomisation (spectral tilt + ripple) cap accuracy,
and does more simulated data help?

Question, fixed before the run: our in-simulation RMSE (~0.15 at the release prior, ~0.18 at pi=0.65 worst case)
is far from the public top (RMSE ~0.095). Two cheap explanations are testable without Test.csv:
  H1  the tilt U(-A, A) dB/decade + ripple A/2 dB we apply to every passage (A=6 now) hides the spectral
      signature of the ONC/VTUAD reference; the organisers only say "relative acoustic channel ... varied"
      (starter notebook) without a magnitude. If accuracy with A=0..2 is much better *and* a model trained
      on a milder channel does not collapse on A=6, the channel prior is the lever.
  H2  25k training windows are too few: train A=6 with 3x the repeats.
Design: v2 envelopes, cleaned backgrounds (sim_v3.clean_backgrounds), VTUAD frozen split (train clips for the
training pools, val+test clips for validation), backgrounds split by time within each recorder (first 70 % /
last 30 %) -- the test backgrounds are other periods of the same sites, so this time hold-out is the closer
match. M1 features (code/features.py) after the fixed transient rule; W1 weights (zero windows carry 0.65).
Metric: wrmse at pi=0.65 on all backgrounds and on the busy upper quartile (dyn75), as in robust_v3.
Nothing is fitted or tuned on Test.csv; no leaderboard numbers enter.

Run: nice -n 19 .venv/bin/python code/exp126_channel.py  -> results/exp126_channel.md / .json
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import simulate  # noqa: E402
from common import CENTRES, N_BAND, N_MIN, RESULTS, SEED, WORK, db_to_lin  # noqa: E402
from evaluate import LGB_PARAMS, cols  # noqa: E402
from features import make_features  # noqa: E402
from robust_v3 import M1_GROUPS, PI, stress_masks, wrmse_sc, paired_boot  # noqa: E402
from sim_v3 import clean_backgrounds, clean_transient  # noqa: E402
from features_v3 import shape_features  # noqa: E402

def make_shape_fn(A):
    lf = np.log10(CENTRES / 1000.0)

    def fn(P, rng):
        n = len(P)
        k = float(np.exp(rng.uniform(np.log(0.5), np.log(4.0))))
        m = max(2, int(round(n * k)))
        src = np.linspace(0, n - 1, m)
        lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, n - 1); w = (src - lo)[:, None]
        Q = P[lo] * (1 - w) + P[hi] * w
        N_SEG, SPM = simulate.N_SEG, simulate.SEG_PER_MIN
        if m >= N_SEG:
            a0 = rng.integers(0, m - N_SEG + 1); Q = Q[a0:a0 + N_SEG]; start = 0
        else:
            start = int(rng.integers(-m // 2, N_SEG - m // 2))
        grid = np.zeros((N_SEG, N_BAND))
        a, b = max(0, start), min(N_SEG, start + len(Q))
        grid[a:b] = Q[a - start:b - start]
        reps = int(np.ceil(N_SEG / len(Q))) + 1
        Q_full = np.concatenate([Q if r % 2 == 0 else Q[::-1] for r in range(reps)])[:N_SEG]
        env_grid, kind, _ = simulate.envelope(Q_full, rng)
        if kind == "cpa":
            grid, a, b = env_grid, 0, N_SEG
        elif kind == "taper":
            ramp = int(rng.uniform(1, 4) * SPM); ramp = max(1, min(ramp, (b - a) // 2))
            w_on = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
            win = np.ones(b - a); win[:ramp] = w_on; win[-ramp:] = w_on[::-1]
            grid[a:b] *= win[:, None]
        tilt = rng.uniform(-A, A) if A > 0 else 0.0
        ripple = (A / 2) * np.cos(2 * np.pi * (lf * rng.uniform(0.3, 1.5) + rng.uniform()))
        grid *= db_to_lin(tilt * lf + ripple)[None, :]
        shape = grid.reshape(N_MIN, SPM, N_BAND).mean(axis=1)
        return shape, dict(stretch=k, tilt=tilt, coverage=(b - a) / N_SEG, envelope=kind)
    return fn


def w1(y):
    w = np.ones(len(y)); z = y == 0
    w[z] = PI / z.sum(); w[~z] = (1 - PI) / (~z).sum()
    return w / w.mean()


def main():
    t0 = time.time()
    simulate.SIM_VERSION = "v2"
    bg = clean_backgrounds()
    v = np.load(WORK / "vtuad_segments.npz")
    P, off = v["P"].astype(np.float64), v["offsets"]
    P_list = [P[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    split = v["split"]
    trc, vac = np.where(split == "train")[0], np.where(split != "train")[0]
    df = pd.DataFrame(dict(station=bg["station"], recorder=bg["recorder"], t0=pd.to_datetime(bg["t0"])))
    df["rank"] = df.groupby(["station", "recorder"])["t0"].rank(pct=True)
    tr_idx, va_idx = np.where(df["rank"] <= 0.7)[0], np.where(df["rank"] > 0.7)[0]

    bgc = np.load(WORK / "sa_windows_clean.npz")
    Fb = make_features(bgc["X"]); Sb = shape_features(bgc["X"])
    dyn_bg, jump_bg = Fb["temporal_tot_sd"].to_numpy(), Sb["shape_absdiff_med"].to_numpy()
    q = {"dyn50": float(np.quantile(dyn_bg, 0.5)), "dyn75": float(np.quantile(dyn_bg, 0.75)),
         "jump75": float(np.quantile(jump_bg, 0.75))}
    # NB: bg here is clean_backgrounds() (same windows as sa_windows_clean); masks use the window's own features
    def feats(X):
        return make_features(clean_transient(X)[0])

    def pool(A, idx, clips, reps, seed, n_max=None):
        simulate.passage_shape = make_shape_fn(A)
        rng = np.random.default_rng(seed)
        X, y, m = simulate.build(bg, idx, clips, P_list, reps, rng, n_max=n_max)
        return feats(X), y, m

    AS = [0.0, 2.0, 6.0]
    vals = {}
    for A in AS:
        F, y, m = pool(A, va_idx, vac, 1, SEED + 500 + int(A), n_max=simulate.N_VAL)
        bi = m["bg"].to_numpy()
        masks = stress_masks(dyn_bg[bi], jump_bg[bi], q)
        vals[A] = dict(F=F, y=y, m=m, masks=masks,
                       clusters=(m["station"] + "_" + m["t0"].astype(str).str[:10]).to_numpy())
        print(f"val A={A} {len(y)} zero={np.mean(y == 0):.2f} {time.time() - t0:.0f}s", flush=True)
    trains = {}
    for A in AS:
        trains[f"A{A:g}"] = pool(A, tr_idx, trc, simulate.REPEATS_TRAIN, SEED + 100 + int(A))
        print(f"train A={A} {len(trains[f'A{A:g}'][1])} {time.time() - t0:.0f}s", flush=True)
    trains["A6_x3"] = pool(6.0, tr_idx, trc, simulate.REPEATS_TRAIN * 3, SEED + 900)
    print(f"train A6_x3 {len(trains['A6_x3'][1])} {time.time() - t0:.0f}s", flush=True)
    # mixed channel prior: half A=2, half A=6 (a hedge if the organisers' variation is unknown)
    F2, y2, _ = trains["A2"]; F6, y6, _ = trains["A6"]
    trains["A2+A6"] = (pd.concat([F2, F6], ignore_index=True), np.concatenate([y2, y6]), None)

    cs = cols(vals[6.0]["F"], M1_GROUPS)
    preds = {}
    for name, (F, y, _) in trains.items():
        mdl = lgb.LGBMRegressor(**LGB_PARAMS).fit(F[cs], y, sample_weight=w1(y))
        preds[name] = {A: np.clip(mdl.predict(vals[A]["F"][cs]), 0, 1) for A in AS}
        print(f"fit {name} {time.time() - t0:.0f}s", flush=True)

    rows = []
    for name, pa in preds.items():
        for A in AS:
            V = vals[A]
            for lam in (1.0, 0.5):
                p = lam * pa[A]
                r = dict(train=name, val_A=A, shrink=lam)
                for s in ("all", "dyn75"):
                    r[s] = wrmse_sc(V["y"], p, V["masks"][s])
                z = V["y"] == 0
                r["zero_mean"] = float(p[z].mean()); r["corr_nz"] = float(np.corrcoef(p[~z], V["y"][~z])[0, 1])
                rows.append(r)
    T = pd.DataFrame(rows)
    # paired bootstrap for the key comparisons on the A=6 validation (the current assumption)
    V6 = vals[6.0]
    boots = {}
    for a, b in (("A6_x3", "A6"), ("A2+A6", "A6"), ("A2", "A6")):
        boots[f"{a}-{b}@A6"] = {s: paired_boot(V6["y"], preds[a][6.0], preds[b][6.0], V6["masks"][s], V6["clusters"], n=1000)
                               for s in ("all", "dyn75")}
    for a, b in (("A2", "A6"), ("A2+A6", "A6")):
        V2 = vals[2.0]
        boots[f"{a}-{b}@A2"] = {s: paired_boot(V2["y"], preds[a][2.0], preds[b][2.0], V2["masks"][s], V2["clusters"], n=1000)
                               for s in ("all", "dyn75")}
    out = dict(rows=rows, boots=boots, runtime_s=round(time.time() - t0), n_train={k: int(len(v[1])) for k, v in trains.items()})
    (RESULTS / "exp126_channel.json").write_text(json.dumps(out, indent=1))
    L = ["# Exp 126 B: channel randomisation and data size (time-held-out, v2, cleaned backgrounds)", "",
         "wrmse at pi=0.65; rows = training pool, columns = validation channel amplitude A (tilt U(-A,A) dB/dec, ripple A/2 dB).", ""]
    for lam in (1.0, 0.5):
        L += [f"## shrink x{lam}", "", "| train | " + " | ".join(f"A={A:g} all | A={A:g} dyn75" for A in AS) + " |",
              "|---|" + "---:|" * (2 * len(AS))]
        for name in preds:
            cells = []
            for A in AS:
                r = T[(T.train == name) & (T.val_A == A) & (T.shrink == lam)].iloc[0]
                cells += [f"{r['all']:.3f}", f"{r['dyn75']:.3f}"]
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## paired cluster bootstrap 95 % (first minus second; negative = first better)", ""]
    for k, d in boots.items():
        L.append(f"- {k}: all [{d['all'][0]:+.3f}, {d['all'][1]:+.3f}], dyn75 [{d['dyn75'][0]:+.3f}, {d['dyn75'][1]:+.3f}]")
    L += ["", f"runtime {out['runtime_s']} s; n_train {out['n_train']}"]
    (RESULTS / "exp126_channel.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
