#!/bin/bash
# From the finished frames to the finished film, with every test it has to pass.   tools/master.sh   -> out/kaeru.mp4, out/kaeru_web.mp4, out/kaeru_youtube.mp4, out/kaeru_poster.jpg, build/preview/post/master_report.txt
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python; R=build/preview/post/master_report.txt; mkdir -p out build/preview/post
say() { echo "$@" | tee -a "$R"; }
: > "$R"; say "KAERU master, $(date)"
$PY - <<'PY' | tee -a "$R"
import sys, os, glob
sys.path.insert(0, 'src'); from kaeru import timeline as TL
bad = 0
order = list(TL.START); ends = [TL.START[s] for s in order[1:]] + [TL.TOTAL]
for s, e in zip(order, ends):
    n = e - TL.START[s]; exr = f'build/frames/{s}'; ink = f'build/ink/{s}'
    if os.path.isdir(ink) and not glob.glob(exr + '/*.exr'): have = {int(os.path.basename(p)[:4]) for p in glob.glob(ink + '/*.png')}; k = 'ink'
    else: have = {int(os.path.basename(p)[:4]) for p in glob.glob(exr + '/*.exr')}; k = '3D'
    miss = sorted(set(range(n)) - have); bad += len(miss)
    if miss: print(f'  {s} ({k}) misses {len(miss)} of {n}: {miss[:12]}')
print(f'frames: {TL.TOTAL} in {len(order)} scenes = {TL.TOTAL / 24:.1f} s, missing {bad}'); sys.exit(1 if bad else 0)
PY
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: frames are missing"; exit 1; }
t0=$(date +%s); $PY src/post/edit.py --trc srgb --procs "${PROCS:-10}" --out out/kaeru.mp4 2>&1 | tail -3 | cut -c1-300 | tee -a "$R"; say "cut and graded in $(( $(date +%s) - t0 )) s"
say; say "--- picture and sound of the file"; ffmpeg -hide_banner -i out/kaeru.mp4 2>&1 | grep -E "Duration|Stream" | tee -a "$R"
($PY src/post/qc.py out/kaeru.mp4 --json build/preview/post/qc_master.json > build/preview/post/m_qc.txt 2>&1; echo "exit $?" >> build/preview/post/m_qc.txt) &
($PY tools/flash.py out/kaeru.mp4 > build/preview/post/m_flash.txt 2>&1; echo "exit $?" >> build/preview/post/m_flash.txt) &
(ffmpeg -hide_banner -nostats -i out/kaeru.mp4 -vn -af ebur128=peak=true -f null - 2>&1 | tail -14 > build/preview/post/m_loud.txt) &
(ffmpeg -v error -xerror -i out/kaeru.mp4 -f null - > build/preview/post/m_decode.txt 2>&1; echo "full decode, exit $? (0 = no error anywhere)" >> build/preview/post/m_decode.txt) &
# the same film, picture and sound equal to the bit, with the label YouTube expects: with the sRGB label it would convert the picture and make it darker
(ffmpeg -v error -y -i out/kaeru.mp4 -map 0 -c copy -bsf:v h264_metadata=transfer_characteristics=1 -color_trc bt709 -movflags +faststart out/kaeru_youtube.mp4 > build/preview/post/m_youtube.txt 2>&1; echo "exit $?" >> build/preview/post/m_youtube.txt) &
($PY src/post/edit.py --still s16:72 build/preview/post/poster.png > build/preview/post/m_poster.txt 2>&1 && $PY -c "import cv2; cv2.imwrite('out/kaeru_poster.jpg', cv2.imread('build/preview/post/poster.png'), [1, 95])"; echo "exit $?" >> build/preview/post/m_poster.txt) &
($PY src/post/edit.py --web --trc srgb --procs 4 --out out/kaeru_web.mp4 2>&1 | tail -2 | cut -c1-300 > build/preview/post/m_web.txt) &
wait
for f in qc flash loud decode web youtube poster; do say; say "--- $f"; cut -c1-260 "build/preview/post/m_$f.txt" | tee -a "$R"; done
say; ls -la out | awk '{print $5,$8,$9}' | tee -a "$R"; say "done $(date)"
