#!/bin/bash
# Fetch VTUAD v1.3.2 strict-interval vessel WAVs (3 byte-split parts, 3.71 GB) from Zenodo record 23037895 (CC BY 4.0).
# Run from products/zindi_vessel_noise_2026/: nohup bash code/fetch_vtuad.sh > data/vtuad/fetch.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../data/vtuad"
# the three parts are fetched in parallel (one connection each; ~0.35 MB/s per connection observed 2026-10-22)
for p in part01 part02 part03; do
  f=vtuad_strict_wav_vessel.zip.$p
  ( nice -n 19 curl -sS -L --fail --retry 5 -C - -o "$f" "https://zenodo.org/api/records/23037895/files/$f/content" \
    && echo "$(date '+%F %T') got $f $(stat -f %z "$f")" ) &
done
wait
cat vtuad_strict_wav_vessel.zip.part01 vtuad_strict_wav_vessel.zip.part02 vtuad_strict_wav_vessel.zip.part03 > vtuad_strict_wav_vessel.zip
h=$(shasum -a 256 vtuad_strict_wav_vessel.zip | cut -d' ' -f1)
echo "sha256 $h"
[ "$h" = 96564721a917d8b4dd161fdb90c66db917136786e6f4680028be6c6e03cf8ac6 ] && echo SHA_OK || { echo SHA_MISMATCH; exit 3; }
mkdir -p wav && nice -n 19 unzip -q -o vtuad_strict_wav_vessel.zip -d wav
rm -f vtuad_strict_wav_vessel.zip.part01 vtuad_strict_wav_vessel.zip.part02 vtuad_strict_wav_vessel.zip.part03
echo "$(date '+%F %T') DONE $(find wav -name '*.wav' | wc -l) wav"
