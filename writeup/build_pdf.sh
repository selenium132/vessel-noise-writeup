#!/bin/bash
# Build writeup_v3.pdf from writeup_v3.md (pandoc + headless Chrome print). Run from this folder.
set -e
pandoc writeup_v3.md -s --embed-resources --css print.css -V pagetitle="Relative vessel-activity share" -o writeup_v3.html
"/Applications/Google Chrome Beta.app/Contents/MacOS/Google Chrome Beta" --headless=new --disable-gpu --user-data-dir="${TMPDIR:-/tmp}/chr_pdf" --no-pdf-header-footer --print-to-pdf=writeup_v3.pdf "file://$PWD/writeup_v3.html" 2>/dev/null
