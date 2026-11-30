"""Build labelled mixtures the way the test is described: real South African background + an added
VTUAD vessel-passage reference whose energy is known.

Run (from products/zindi_vessel_noise_2026/):
  nice -n 19 .venv/bin/python code/simulate.py work/vtuad_segments.npz          (v1: hard on/off passages)
  nice -n 19 .venv/bin/python code/simulate.py work/vtuad_segments.npz --v2     (v2: + smooth envelopes, files *_v2)
Writes work/sim_train.npz, work/sim_val.npz and, for inspection in the test layout,
work/val_set/Val.csv (ID + 375 columns, same names/order as Test.csv) and work/val_set/Val_labels.csv.
work/ is not shipped: it contains South African measurements, which may be used only inside this challenge.

What the organisers state (Data/Evaluation pages, starter notebook) and how each point is implemented:
  * "real South African background measurements with controlled additions derived from recorded vessel passages"
      -> background = one 15-min window from code/sa_windows.py; addition = one VTUAD vessel clip.
  * "absolute digital gain was discarded; time trajectories, relative acoustic channel and energy were varied"
      -> clip gain is free (set by the target share); time stretch k ~ log-uniform(0.5, 4) with a random
         offset (the passage may cover only part of the window); spectral channel = tilt ~ U(-6, 6) dB/decade
         plus a smooth ripple of +-3 dB (random cosine over log-frequency).
  * "Some windows have no added passage reference" -> P_ZERO = 0.3 of windows get no addition (target 0).
  * "sum of added passage-reference energy divided by the sum of total mixture energy ... same observed
     minute-band cells ... linear energy" -> target computed exactly that way; missing cells are skipped.
  * the share prior is our choice, not given by the organisers: added-to-background energy ratio r with
    log10 r ~ U(-2, 1) (SNR -20..+10 dB), share = r / (1 + r). Sensitivity to this prior is reported separately.
  * whole-minute gaps: natural gaps of the background are kept; in addition minute 1 is dropped with p = 0.4 and
    minute 15 with p = 0.1 (Test.csv inputs show whole-minute gaps concentrated at the window edges; only this
    missingness layout was looked at, no test values are used or fitted).
Splits: VTUAD's frozen recording-level split (train clips -> sim_train, val+test clips -> sim_val);
South African windows split per (station, recorder) by time: first 70 % of windows -> train pool, last 30 % ->
validation pool, so a background never appears in both. Station-held-out evaluation is done in code/evaluate.py.
"""
import sys

import numpy as np
import pandas as pd

from common import CENTRES, N_BAND, N_MIN, SEED, TEST_BAND_LABELS, WORK, db_to_lin, lin_to_db

P_ZERO = 0.3
SEG_PER_MIN = 30
N_SEG = N_MIN * SEG_PER_MIN
REPEATS_TRAIN = 2
N_VAL = 3000


SIM_VERSION = "v1"   # v2 adds smooth envelopes (see envelope())


def envelope(Q_full, rng):
    """v2 only. Q_full covers the whole window (clip mirrored to fill it). Returns it times one of:
    'cpa'   closest-point-of-approach shape 1 / (1 + ((t - tc) / tau)^2), tau ~ log-U(0.5, 5) min,
            tc ~ U(-3, 18) min (the closest point may lie outside the window);
    'taper' the clip as placed in v1 but with raised-cosine ramps of 1-4 min at both ends;
    'step'  the clip as placed in v1 (hard on/off), for a third of the windows."""
    t = (np.arange(N_SEG) + 0.5) / SEG_PER_MIN
    kind = rng.choice(["cpa", "taper", "step"])
    if kind == "cpa":
        tau = float(np.exp(rng.uniform(np.log(0.5), np.log(5.0))))
        tc = rng.uniform(-3, 18)
        return Q_full * (1.0 / (1.0 + ((t - tc) / tau) ** 2))[:, None], kind, 1.0
    return None, kind, None


def passage_shape(P, rng):
    """2-s band power rows of one clip -> (15, 25) linear added-energy shape (arbitrary gain) + descriptors."""
    n = len(P)
    k = float(np.exp(rng.uniform(np.log(0.5), np.log(4.0))))
    m = max(2, int(round(n * k)))
    src = np.linspace(0, n - 1, m)
    lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, n - 1); w = (src - lo)[:, None]
    Q = P[lo] * (1 - w) + P[hi] * w                                   # stretched, linear units
    if m >= N_SEG:                                                      # longer than the window: random crop
        a = rng.integers(0, m - N_SEG + 1)
        Q = Q[a:a + N_SEG]; start = 0
    else:                                                               # random offset, may hang over the edges
        start = int(rng.integers(-m // 2, N_SEG - m // 2))
    grid = np.zeros((N_SEG, N_BAND))
    a, b = max(0, start), min(N_SEG, start + len(Q))
    grid[a:b] = Q[a - start:b - start]
    kind = "step"
    if SIM_VERSION == "v2":
        reps = int(np.ceil(N_SEG / len(Q))) + 1
        Q_full = np.concatenate([Q if r % 2 == 0 else Q[::-1] for r in range(reps)])[:N_SEG]
        env_grid, kind, cov = envelope(Q_full, rng)
        if kind == "cpa":
            grid, a, b = env_grid, 0, N_SEG
        elif kind == "taper":
            ramp = int(rng.uniform(1, 4) * SEG_PER_MIN)
            ramp = max(1, min(ramp, (b - a) // 2))
            w_on = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
            win = np.ones(b - a); win[:ramp] = w_on; win[-ramp:] = w_on[::-1]
            grid[a:b] *= win[:, None]
    lf = np.log10(CENTRES / 1000.0)
    tilt = rng.uniform(-6, 6)
    ripple = 3.0 * np.cos(2 * np.pi * (lf * rng.uniform(0.3, 1.5) + rng.uniform()))
    grid *= db_to_lin(tilt * lf + ripple)[None, :]
    shape = grid.reshape(N_MIN, SEG_PER_MIN, N_BAND).mean(axis=1)
    coverage = (b - a) / N_SEG
    return shape, dict(stretch=k, tilt=tilt, coverage=coverage, envelope=kind)


def mix(bg_db, P_list, clip_idx, rng):
    X = bg_db.copy()
    if rng.random() < 0.4:
        X[0] = np.nan
    if rng.random() < 0.1:
        X[-1] = np.nan
    obs = np.isfinite(X)
    B = db_to_lin(np.where(obs, X, -300.0)) * obs
    info = dict(clip=-1, stretch=np.nan, tilt=np.nan, coverage=0.0, share_drawn=0.0, envelope="none")
    if clip_idx is None or rng.random() < P_ZERO:
        return X, 0.0, info
    shape, d = passage_shape(P_list[clip_idx], rng)
    A = shape * obs
    if A.sum() <= 0:                         # passage fell entirely on missing minutes: no addition
        return X, 0.0, info
    r = 10 ** rng.uniform(-2, 1)
    s = r / (1 + r)
    g = s * B.sum() / ((1 - s) * A.sum())
    M = B + g * A
    y = float((g * A).sum() / M.sum())
    out = np.where(obs, lin_to_db(M), np.nan).astype(np.float32)
    info.update(d, clip=int(clip_idx), share_drawn=s)
    return out, y, info


def build(bg, bg_idx, clips, P_list, repeats, rng, n_max=None):
    rows = []
    order = np.repeat(bg_idx, repeats)
    rng.shuffle(order)
    if n_max is not None:
        order = order[:n_max]
    Xs, ys = [], []
    for i in order:
        c = int(rng.choice(clips))
        X, y, info = mix(bg["X"][i], P_list, c, rng)
        Xs.append(X); ys.append(y)
        rows.append(dict(bg=int(i), station=str(bg["station"][i]), recorder=str(bg["recorder"][i]),
                         t0=str(bg["t0"][i]), **info))
    meta = pd.DataFrame(rows)
    return np.stack(Xs), np.array(ys), meta


def main(seg_path):
    rng = np.random.default_rng(SEED)
    bg = dict(np.load(WORK / "sa_windows.npz"))
    v = np.load(seg_path)
    P, off = v["P"].astype(np.float64), v["offsets"]
    P_list = [P[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    split = v["split"]
    train_clips = np.where(split == "train")[0]
    val_clips = np.where(split != "train")[0]
    if len(val_clips) == 0:                  # dev run with very few clips
        val_clips = train_clips
    # time split of backgrounds within each (station, recorder)
    df = pd.DataFrame(dict(station=bg["station"], recorder=bg["recorder"], t0=pd.to_datetime(bg["t0"])))
    df["rank"] = df.groupby(["station", "recorder"])["t0"].rank(pct=True)
    tr_idx = np.where(df["rank"] <= 0.7)[0]
    va_idx = np.where(df["rank"] > 0.7)[0]
    Xtr, ytr, mtr = build(bg, tr_idx, train_clips, P_list, REPEATS_TRAIN, rng)
    Xva, yva, mva = build(bg, va_idx, val_clips, P_list, 1, rng, n_max=N_VAL)
    for name, X, y, m in (("train", Xtr, ytr, mtr), ("val", Xva, yva, mva)):
        m["y"] = y
        m["clip_uid"] = [v["clip_uid"][c] if c >= 0 else "" for c in m["clip"]]
        m["clip_label"] = [v["label"][c] if c >= 0 else "" for c in m["clip"]]
        m["clip_length_m"] = [float(v["length_m"][c]) if c >= 0 else np.nan for c in m["clip"]]
        np.savez_compressed(WORK / f"sim_{name}{SUFFIX}.npz", X=X, y=y)
        m.to_csv(WORK / f"sim_{name}{SUFFIX}_meta.csv", index=False)
        print(name, X.shape, "share mean %.3f  zero %.2f  median nonzero %.3f" %
              (y.mean(), (y == 0).mean(), np.median(y[y > 0])))
    out = WORK / f"val_set{SUFFIX}"; out.mkdir(exist_ok=True)
    cols = [f"m{mm:02d}_TOL_{b}" for mm in range(1, N_MIN + 1) for b in TEST_BAND_LABELS]
    ids = [f"VAL{i:05d}" for i in range(len(yva))]
    pd.concat([pd.DataFrame({"ID": ids}), pd.DataFrame(Xva.reshape(len(yva), -1), columns=cols)], axis=1) \
        .to_csv(out / "Val.csv", index=False, float_format="%.1f")
    pd.DataFrame({"ID": ids, "share_added_vessel": yva, "station": mva["station"]}).to_csv(out / "Val_labels.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--v2":
        SIM_VERSION = "v2"
    SUFFIX = "" if SIM_VERSION == "v1" else "_v2"
    main(sys.argv[1])
