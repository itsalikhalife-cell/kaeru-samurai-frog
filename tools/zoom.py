#!/usr/bin/env python3
"""Magnifying glass: any stretch of frames of a shot, any part of the picture, as one sheet.   (project root, .venv/bin/python)
  tools/zoom.py build/rehearsal.mp4 s08 20-31 [--crop .3,.1,.8,.9] [--cols 4] [--w 640] [--out X.jpg] [--diff]
Frames are LOCAL to the shot: 20-31  |  20-60:4 (every 4th)  |  5,9,12.   --crop left,top,right,bottom as fractions of the picture.
--diff adds under every picture its change against the frame before (x6), which shows pops, flicker and swimming textures."""
import os, sys
import cv2, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src')); sys.dont_write_bytecode = True
from kaeru import timeline as TL
a = sys.argv[1:]; DIFF = '--diff' in a; a = [x for x in a if x != '--diff']


def opt(k, d):
    if k not in a: return d
    i = a.index(k); v = a[i + 1]; del a[i:i + 2]; return v


crop, cols, W, out = [float(x) for x in opt('--crop', '0,0,1,1').split(',')], int(opt('--cols', '4')), int(opt('--w', '640')), opt('--out', ''); vid, shot, spec = a[:3]; fr = []
for p in spec.split(','):
    r, _, st = p.partition(':'); lo, _, hi = r.partition('-'); fr += range(int(lo), int(hi or lo) + 1, int(st or 1))
fr = [f for f in fr if 0 <= f < TL.DUR[shot]]; cap = cv2.VideoCapture(vid); t0 = TL.START[shot]; need = sorted({f for f in fr} | ({f - 1 for f in fr if f + t0 > 0} if DIFF else set())); got = {}; cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, t0 + need[0] - 30)); i = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
while need and i <= t0 + need[-1]:
    ok, im = cap.read()
    if not ok: break
    if i - t0 in need: got[i - t0] = im
    i += 1
cells = []
for f in fr:
    im = got[f]; h, w = im.shape[:2]; x0, y0, x1, y1 = int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h); cut = lambda x: x[y0:y1, x0:x1]; c = cut(im); H = int(round(W * c.shape[0] / c.shape[1])); q = cv2.resize(c, (W, H), interpolation=cv2.INTER_CUBIC if W > c.shape[1] else cv2.INTER_AREA)
    cv2.rectangle(q, (0, 0), (92, 24), (0, 0, 0), -1); cv2.putText(q, f'{shot} {f}', (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (80, 220, 255), 1, cv2.LINE_AA)
    if DIFF: d = np.clip(np.abs(c.astype(np.int16) - cut(got.get(f - 1, im)).astype(np.int16)) * 6, 0, 255).astype(np.uint8); q = np.vstack([q, cv2.resize(d, (W, H), interpolation=cv2.INTER_AREA)])
    cells.append(q)
h, w = cells[0].shape[:2]; S = np.full((-(-len(cells) // cols) * h, min(cols, len(cells)) * w, 3), 20, np.uint8)
for k, c in enumerate(cells): S[k // cols * h:k // cols * h + h, k % cols * w:k % cols * w + w] = c
out = out or os.path.join(ROOT, 'build', 'review', f'zoom_{shot}_{fr[0]}.jpg'); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); cv2.imwrite(out, S, [cv2.IMWRITE_JPEG_QUALITY, 91]); print(out, S.shape[1], 'x', S.shape[0])
