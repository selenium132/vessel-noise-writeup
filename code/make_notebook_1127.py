"""Writes writeup/notebook_predict_1127.ipynb (relative paths only). Run from products/zindi_vessel_noise_2026/."""
import json


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.splitlines(True)}


cells = [
    md("# Vessel noise share: from the simulated pool to the submission CSV\n\n"
       "Run from `products/zindi_vessel_noise_2026/` (relative paths only). Uses only the packages in `requirements.txt`. "
       "A LightGBM regressor is trained on simulated mixtures (South African background windows + VTUAD clips) and its output is multiplied by 0.5. "
       "`data/Test.csv` is turned into fixed per-window features and passed to `predict`; nothing is fitted on it."),
    code("import subprocess, sys, pathlib\nimport numpy as np, pandas as pd, lightgbm as lgb\n"
         "print(sys.version.split()[0], 'numpy', np.__version__, 'pandas', pd.__version__, 'lightgbm', lgb.__version__)"),
    md("## 1. Retrain on the simulated pool and predict\n`code/predict.py` builds features, fits the model (W1 + W2 weights), writes the CSV and a JSON with timings and sha-256."),
    code("out = pathlib.Path('results/nb_repro_W2_s0.5.csv')\n"
         "r = subprocess.run([sys.executable, 'code/predict.py', '--out', str(out)], capture_output=True, text=True)\n"
         "print(r.stdout[-1500:], r.stderr[-1500:])\nassert r.returncode == 0"),
    md("## 2. Check the file format"),
    code("sub = pd.read_csv(out, dtype={'ID': str}); sample = pd.read_csv('data/sample_submission.csv', dtype={'ID': str})\n"
         "assert sub['ID'].tolist() == sample['ID'].tolist() and len(sub) == 1500\n"
         "v = sub.iloc[:, 1:].to_numpy()\nassert np.isfinite(v).all() and (v >= 0).all() and (v <= 1).all()\n"
         "print(sub.columns.tolist(), v.mean().round(4), v.max().round(4))"),
    md("## 3. Inference-only path with the saved model"),
    code("out2 = pathlib.Path('results/nb_repro_inference_W2_s0.5.csv')\n"
         "r = subprocess.run([sys.executable, 'code/predict.py', '--out', str(out2), '--model-file', 'work/model_M1_gbm_all_v2_W2_s0.5.txt'], capture_output=True, text=True)\n"
         "assert r.returncode == 0, r.stderr[-800:]\n"
         "a, b = pd.read_csv(out).iloc[:, 1:].to_numpy(), pd.read_csv(out2).iloc[:, 1:].to_numpy()\n"
         "print('max abs diff retrain vs saved model:', float(np.abs(a - b).max()))"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("writeup/notebook_predict_1127.ipynb", "w"), indent=1)
