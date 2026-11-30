"""Executes the code cells of a notebook in order in one namespace (no jupyter needed). Usage: python code/run_notebook_cells_1127.py writeup/notebook_predict_1127.ipynb"""
import json, sys, time
nb = json.load(open(sys.argv[1])); g = {}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        t = time.time(); exec("".join(c["source"]), g); print(f"[cell {i} ok {time.time()-t:.0f}s]", flush=True)
