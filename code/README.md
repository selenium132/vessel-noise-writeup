# Code for the write-up (Zindi vessel noise challenge)

- `predict.py`: training pool to the submitted CSV (about 45 s retraining; inference from the saved model 5 s). Dependencies and versions: `requirements.txt`.
- `fetch_vtuad.sh`: downloads VTUAD (3.71 GB). The challenge release is not redistributed.
- `make_notebook_1127.py`: builds the notebook that runs retraining, a format check and saved-model inference.
- `diag_gap_1125.py`: the overlap diagnosis of Sections 3 and 6.
- Other `exp*.py` and `fig*.py` files are the experiments and figures cited in the write-up by file name.
- Paths: set `ZV_JOBS` (default `./jobs`), `ZV_ROOT` (default `.`), `ZV_EVAL_OUT` (default `eval_out.json`) before rerunning the judge scripts. See `RUN_PATHS.txt`.
