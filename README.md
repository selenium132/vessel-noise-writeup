# Relative vessel-activity share: write-up code

Code, figures and result summaries for a research write-up in the Zindi "Underwater Vessel Noise Challenge by the French Embassy in South Africa" (Zindi user vt_9w4lb7).

- Write-up: [`writeup/writeup_v3.pdf`](writeup/writeup_v3.pdf) (source `writeup/writeup_v3.md`, built by `writeup/build_pdf.sh`)
- External data declaration: Zindi discussion thread 36779 (VTUAD v1.3.2 and UniqueShip, both CC BY 4.0)

The challenge release (South African measurements) and every array derived from it are **not** in this repository; the rules allow their use for this challenge only. Download them from the challenge page into `data/`.

## Layout

| path | what |
|---|---|
| `code/` | pipeline, experiments and figure scripts cited in the write-up by file name |
| `code/uniqueship/` | UniqueShip download (MD5 checked, resumable) and conversion to one-minute, 25-band rows |
| `results/` | small result tables (`*.md`, `*.json`) the write-up numbers come from |
| `writeup/` | PDF, Markdown source, figures, and `notebook_predict_1127.ipynb` |
| `requirements.txt` | frozen dependency versions (Python 3.14.7) |

## Reproduce

```
python3.14 -m venv .venv && .venv/bin/pip install -r requirements.txt
bash code/fetch_vtuad.sh          # VTUAD v1.3.2, 3.71 GB, Zenodo 23037895, SHA-256 checked
bash code/run_week1.sh            # real windows -> VTUAD band rows -> simulated pool -> station-held-out evaluation
bash code/run_week1b.sh           # v2 simulator, cross evaluations, figures
.venv/bin/python code/predict.py  # training pool -> submitted CSV (about 45 s retrain, 5 s inference, 671 MB peak)
for s in v1 v2; do .venv/bin/python code/sim_v3.py --shape $s; .venv/bin/python code/sim_v3.py --shape $s --composite; done
.venv/bin/python code/robust_v3.py              # cleaned windows, station-held-out predictions (work/real_pred_oof_v3.csv)
.venv/bin/python code/real_map_v3_1201.py      # Fig E2: relative activity map with day-bootstrap intervals
.venv/bin/python code/real_examples_1201.py    # Fig F: real windows chosen by rule
```

Scripts read and write relative to the project root (`data/`, `work/`, `results/`, `writeup/`). Judge scripts accept `ZV_JOBS`, `ZV_ROOT`, `ZV_EVAL_OUT` (see `code/RUN_PATHS.txt`). Seeds are fixed (`code/common.py: SEED`). The submitted CSV reproduces to the same SHA-256 on the original machine; other CPUs are untested.

## Data and attribution

- VTUAD v1.3.2: Hao Yuan, Wenbo Wang, Tian Li, Guici Chen, Lingjiang Zeng, Sixian Liu. https://doi.org/10.5281/zenodo.23037895, CC BY 4.0. Upstream Ocean Networks Canada.
- UniqueShip, "12 Classes, 5 Hours Each", revision 4: https://zenodo.org/records/24511980, CC BY 4.0, data owned by Ocean Networks Canada. Used in two diagnostics only, not in the submitted model.
- South African measurements: supplied for this challenge by the data holders named on the challenge page; not redistributed.

## Use of AI

Code and text were drafted with a generative AI coding assistant (Anthropic Claude) under the account holder's direction; numbers were checked against the result files.

## Licence

Code: MIT (see `LICENSE`). Figures and text: CC BY 4.0.
