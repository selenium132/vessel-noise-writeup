"""A2 (2026-11-05): train neural nets (MLP and a small CNN) for the vessel-noise target on a GPU. Input: data.npz from code/gpu_nn_prep.py.
Run as a job on a Windows GPU machine (python 3.12 + torch cu124); needs only numpy and torch. Writes results to out/ and out/DONE at the end.
Same folds (FOLDS), weights (PI=0.65, zero and non-zero windows weighted equally) and validation (four noisiness strata of val_v3c2) as LightGBM v1_rel_norm (code/robust_v3c.py),
with a paired (station x day) cluster bootstrap against REF_W2_x0.5. Settings fixed before running (40 epochs, no early stopping, no selection on validation).
VRAM capped at 4 GB (per_process_memory_fraction 0.5).
"""
import json, sys, time, pathlib
import numpy as np
import torch, torch.nn as nn

OUT = pathlib.Path("out"); OUT.mkdir(exist_ok=True)
PI = 0.65; STRESS = ["all", "dyn50", "dyn75", "jump75"]; SEED = 20261022
FOLDS = [["01"], ["05"], ["13", "10"], ["07", "03", "06"], ["02", "04", "09"]]
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
EPOCHS = 40
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if dev.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.5)
info = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}
D = np.load("data.npz", allow_pickle=False)


def wrmse(y, p, keep):
    z, nz = (y == 0) & keep, (y > 0) & keep
    e = (y - p) ** 2
    return float(np.sqrt(PI * e[z].mean() + (1 - PI) * e[nz].mean()))


def paired_boot(y, p1, p0, keep, clusters, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(clusters, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(u))]
    d = []
    for _ in range(n):
        pick = np.concatenate([idx[k] for k in rng.integers(0, len(u), len(u))])
        d.append(wrmse(y[pick], p1[pick], keep[pick]) - wrmse(y[pick], p0[pick], keep[pick]))
    d = np.array(d)
    return [float(np.nanquantile(d, 0.025)), float(np.nanquantile(d, 0.975))]


class MLP(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 1))
    def forward(s, x): return torch.sigmoid(s.f(x)).squeeze(-1)


class CNN(nn.Module):
    def __init__(s):
        super().__init__()
        s.c = nn.Sequential(nn.Conv2d(2, 24, 3, padding=1), nn.ReLU(), nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(48, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
        s.h = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x): return torch.sigmoid(s.h(s.c(x))).squeeze(-1)


def slog(a): return np.sign(a) * np.log1p(np.abs(a))


def prep_tab(Ftr, Fothers):
    A = slog(Ftr.astype(np.float64)); med = np.nanmedian(A, 0); med = np.where(np.isfinite(med), med, 0)
    fill = lambda B: np.where(np.isfinite(B), B, med)
    A = fill(A); mu, sd = A.mean(0), A.std(0) + 1e-6
    f = lambda B: ((fill(slog(B.astype(np.float64))) - mu) / sd).astype(np.float32)
    return f(Ftr), [f(B) for B in Fothers]


def prep_img(R, M):
    return np.clip(np.stack([R, M], 1), -20, 20).astype(np.float32)  # (N,2,15,25)


def fit_predict(kind, Xtr, ytr, w, Xev, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = (MLP(Xtr.shape[1]) if kind == "mlp" else CNN()).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=EPOCHS * ((len(ytr) + 511) // 512))
    X = torch.tensor(Xtr, device=dev); Y = torch.tensor(ytr, device=dev); W = torch.tensor(w, device=dev, dtype=torch.float32)
    n = len(Y)
    for ep in range(EPOCHS):
        m.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, 512):
            b = perm[i:i + 512]
            loss = (W[b] * (m(X[b]) - Y[b]) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    m.eval(); outs = []
    with torch.no_grad():
        for Xe in Xev:
            outs.append(m(torch.tensor(Xe, device=dev)).cpu().numpy())
    return outs


def pools(keys):
    g = lambda s: np.concatenate([D[f"{k}_{s}"] for k in keys])
    return g("F"), g("R"), g("M"), g("y"), g("st")


V = {k: dict(y=D[f"{k}_y"], st=D[f"{k}_st"], F=D[f"{k}_F"], img=prep_img(D[f"{k}_R"], D[f"{k}_M"])) for k in ["val_v3c2", "val_v3c1"]}
masks = {s: D[f"val_v3c2_mask_{s}"] for s in STRESS}
masks1 = {s: D[f"val_v3c1_mask_{s}"] for s in STRESS}
clusters = D["val_v3c2_cluster"]; ref = D["val_v3c2_ref"]
variants = {"mlp_v1": ("mlp", ["train_v3c1"]), "mlp_both": ("mlp", ["train_v3c1", "train_v3c2"]),
            "cnn_v1": ("cnn", ["train_v3c1"]), "cnn_both": ("cnn", ["train_v3c1", "train_v3c2"])}
t0 = time.time(); preds = {}; per_fold_s = []
for name, (kind, keys) in variants.items():
    Ftr, Rtr, Mtr, ytr, sttr = pools(keys)
    P = {vk: np.zeros((N_SEEDS, len(v["y"])), np.float32) for vk, v in V.items()}
    for fold in FOLDS:
        tr = ~np.isin(sttr, fold)
        y = ytr[tr]; z = y == 0; w = np.ones(len(y), np.float32); w[z] = PI / z.sum(); w[~z] = (1 - PI) / (~z).sum(); w /= w.mean()
        vas = {vk: np.isin(v["st"], fold) for vk, v in V.items()}
        if kind == "mlp":
            Xtr, Xev = prep_tab(Ftr[tr], [V[vk]["F"][vas[vk]] for vk in V])
        else:
            Xtr, Xev = prep_img(Rtr[tr], Mtr[tr]), [V[vk]["img"][vas[vk]] for vk in V]
        tf = time.time()
        for s in range(N_SEEDS):
            outs = fit_predict(kind, Xtr, y, w, Xev, SEED + s)
            for vk, o in zip(V, outs): P[vk][s, vas[vk]] = o
        per_fold_s.append(time.time() - tf)
        print(name, fold, f"{time.time() - t0:.0f}s", flush=True)
    preds[name] = {vk: p.mean(0) for vk, p in P.items()}
    preds[name]["_seed0"] = P["val_v3c2"][0]
rows = {}
for name, P in preds.items():
    r = {}
    for s in STRESS:
        r[f"val_v3c2_{s}"] = wrmse(V["val_v3c2"]["y"], P["val_v3c2"], masks[s])
        r[f"val_v3c1_{s}"] = wrmse(V["val_v3c1"]["y"], P["val_v3c1"], masks1[s])
    r["val_v3c2_worst"] = max(r[f"val_v3c2_{s}"] for s in STRESS); r["val_v3c1_worst"] = max(r[f"val_v3c1_{s}"] for s in STRESS)
    r["single_seed_worst"] = max(wrmse(V["val_v3c2"]["y"], P["_seed0"], masks[s]) for s in STRESS)
    r["ci_dyn75_vs_ref"] = paired_boot(V["val_v3c2"]["y"], P["val_v3c2"], ref, masks["dyn75"], clusters)
    r["sweep"] = {str(l): max(wrmse(V["val_v3c2"]["y"], l * P["val_v3c2"], masks[s]) for s in STRESS) for l in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)}
    rows[name] = r
ref_worst = max(wrmse(V["val_v3c2"]["y"], ref, masks[s]) for s in STRESS)
res = dict(info, n_seeds=N_SEEDS, epochs=EPOCHS, runtime_s=round(time.time() - t0), ref_w2_x05_worst=ref_worst, variants=rows,
           peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20) if dev.type == "cuda" else None)
(OUT / "gpu_nn.json").write_text(json.dumps(res, indent=1))
np.savez(OUT / "gpu_nn_val_preds.npz", **{n: P["val_v3c2"] for n, P in preds.items()})
(OUT / "DONE").write_text("ok\n"); print(json.dumps(res, indent=1))
