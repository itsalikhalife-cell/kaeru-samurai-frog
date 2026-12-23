#!/bin/zsh
# tools/shots.sh s08:4 s09:6 ...   render Workbench previews every Nth frame, in parallel, and make contact sheets build/preview/<shot>.jpg
# RAW=1 leaves out fluids and effects in s08 to s11 and s18 to s20 (bare animation, much faster). COLS=5 W=384 set the sheet layout.
cd "$(dirname "$0")/.."; setopt null_glob
for s in "$@"; do i=${s%%:*}; n=${s##*:}; ( rm -f build/preview/shots/$i/*.jpg; tools/bl src/render.py $i ${RAW:+--raw} --frames 0-$(.venv/bin/python -c "import sys;sys.path.insert(0,'src');from kaeru.timeline import DUR;print(DUR['$i']-1)"):$n 2>&1 | grep -v -E "\[render\]|\[bl\] exit 0"; .venv/bin/python tools/sheet.py build/preview/$i.jpg build/preview/shots/$i/*.jpg --cols ${COLS:-5} --w ${W:-384} >/dev/null ) & done; wait
