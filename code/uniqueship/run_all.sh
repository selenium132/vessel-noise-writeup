#!/bin/bash
# fetch -> join split zip -> convert. Re-runnable (resume). cwd = this folder.
set -e
cd "$(dirname "$0")"
${PY:-../../.venv/bin/python} -I fetch.py
[ -f data/joined.zip ] || /usr/bin/zip -s 0 data/allclass_5hours.zip --out data/joined.zip
${PY:-../../.venv/bin/python} -I convert.py 400
