"""Convert VTUAD v1.3.2 vessel WAV clips into 2-second x 25-band power rows (starter-notebook conversion).

Run (from products/zindi_vessel_noise_2026/):
  nice -n 19 .venv/bin/python code/vtuad_segments.py data/vtuad/wav  work/vtuad_segments.npz
  (dev check on the per-class zip: ... code/vtuad_segments.py data/vtuad/dev_wav work/vtuad_dev.npz)

Source: VTUAD (Yuan et al.), Zenodo record 23037895, v1.3.2, CC BY 4.0 (https://doi.org/10.5281/zenodo.23037895);
upstream Ocean Networks Canada, Oceans 3.0 (https://doi.org/10.17616/R3RW43).
Clip metadata (label, split, hull) come from metadata.csv, clip_acoustic_stats.csv and registry_anonymized.csv
of the same record. Only the derived band-power rows are written; no audio is redistributed.
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import soundfile as sf

from common import DATA, segment_band_power


def main(wav_dir, out):
    v = DATA / "vtuad"
    meta = pd.read_csv(v / "metadata.csv")
    meta["name"] = meta["path"].str.replace("./", "", regex=False)
    split = pd.read_csv(v / "clip_acoustic_stats.csv")[["clip_uid", "split"]]
    hull = pd.read_csv(v / "registry_anonymized.csv")[["clip_uid", "hull_id"]]
    meta = meta.merge(split, on="clip_uid", how="left").merge(hull, on="clip_uid", how="left")
    by_name = meta.set_index("name")
    rows, uids, labels, splits, hulls, lengths, offsets = [], [], [], [], [], [], [0]
    files = sorted(pathlib.Path(wav_dir).rglob("*.wav"))
    for f in files:
        key = f"{f.parent.name}/{f.name}"
        if key not in by_name.index:
            key = f"vessel/{f.name}"           # per-class dev zips store bare file names
        if key not in by_name.index or not key.startswith("vessel/"):
            continue
        m = by_name.loc[key]
        x, fs = sf.read(f, dtype="float64", always_2d=True)
        p = segment_band_power(x[:, 0], fs)
        rows.append(p.astype(np.float32))
        offsets.append(offsets[-1] + len(p))
        uids.append(m["clip_uid"]); labels.append(m["label"]); splits.append(m["split"])
        hulls.append(m["hull_id"]); lengths.append(float(m["length"]))
        print(f"{key:20s} {m['label']:14s} {m['split']:5s} fs={fs} segments={len(p)}", flush=True)
    np.savez_compressed(out, P=np.concatenate(rows), offsets=np.array(offsets), clip_uid=np.array(uids),
                        label=np.array(labels), split=np.array(splits), hull=np.array(hulls),
                        length_m=np.array(lengths))
    print("clips", len(uids), "segments", offsets[-1])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
