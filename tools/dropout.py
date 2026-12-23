#!/usr/bin/env python3
"""Finds frames in which something silently went missing.   .venv/bin/python tools/dropout.py [shot ...] [--a build/frames] [--b build/rehearsal] [--top 3] [--sheet OUT.jpg] [--thr 0.16]

Every frame exists twice: as final (--a) and as draft of the run-through (--b), rendered independently. A renderer failure (an object missing for one frame) hits only one of the two.
Both are shrunk to 64 x 27 blocks and compared in a display-like curve; what the two have in common (noise level, motion blur sampling, a different size) is taken off with the median of the neighbouring frames.
Prints per shot the frames with the largest patch that differs, and marks those above --thr with '<<<'. Those have to be looked at (--sheet puts final and draft of the marked frames side by side)."""
import os, sys, glob
import numpy as np, cv2, OpenEXR
from concurrent.futures import ThreadPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); a = sys.argv[1:]


def opt(n, d):
    if n not in a: return d
    i = a.index(n); v = a[i + 1]; del a[i:i + 2]; return v


A, B, top, sheet, thr = opt('--a', 'build/frames'), opt('--b', 'build/rehearsal'), int(opt('--top', 3)), opt('--sheet', None), float(opt('--thr', .16))
cv2.setNumThreads(1); curve = lambda x: np.clip(np.nan_to_num(x), 0, 4.) ** (1 / 2.2)


def read(p):
    """RGB, scene-linear; None if the file is damaged."""
    try:
        with OpenEXR.File(p) as f:
            c = f.channels(); k = next((k for k in c if k.upper().endswith(('RGB', 'RGBA'))), None)
            return np.nan_to_num(c[k].pixels[..., :3].astype(np.float32)) if k else np.nan_to_num(np.dstack([c[next(q for q in c if q.split('.')[-1] == n)].pixels for n in 'RGB']).astype(np.float32))
    except Exception: return None


def small(p):
    m = read(p); return None if m is None else curve(cv2.resize(m, (64, 27), interpolation=cv2.INTER_AREA))


bad, broken = [], []
for sid in a or sorted(os.path.basename(q) for q in glob.glob(f'{R}/{B}/s??')):
    F = sorted(int(os.path.basename(q)[:4]) for q in glob.glob(f'{R}/{A}/{sid}/????.exr') if os.path.exists(f'{R}/{B}/{sid}/{os.path.basename(q)}'))
    if not F: continue
    with ThreadPoolExecutor(6) as ex: X = list(ex.map(small, [f'{R}/{A}/{sid}/{f:04d}.exr' for f in F])); Y = list(ex.map(small, [f'{R}/{B}/{sid}/{f:04d}.exr' for f in F]))
    D = np.array([np.zeros((27, 64)) if x is None or y is None else np.abs(x - y).mean(-1) for x, y in zip(X, Y)]); E = np.empty_like(D)
    for i in range(len(F)): lo = max(0, i - 4); E[i] = np.maximum(D[i] - np.median(D[lo:i + 5], 0), 0)
    S = np.array([cv2.blur(e.astype(np.float32), (3, 3)).max() for e in E]); un = [f for f, x, y in zip(F, X, Y) if x is None or y is None]
    L = np.argsort(-S)[:top]; print(f'{sid} {len(F):4d} frames  typical {np.median(S):.3f}  ' + '  '.join(f'f{F[i]} {S[i]:.3f}{"<<<" if S[i] > thr else ""}' for i in L) + (f'  UNREADABLE {un}' if un else ''), flush=True)
    bad += [(sid, F[i], S[i]) for i in np.argsort(-S) if S[i] > thr]; broken += [(sid, f) for f in un]
print((f'{len(bad)} frames to look at' if bad else 'nothing went missing') + (f'; {len(broken)} DAMAGED FILES: {broken}' if broken else ''))
if sheet and bad:
    rows = []
    for sid, f, s in bad[:14]:
        r = [cv2.resize(np.clip(curve(read(f'{R}/{d}/{sid}/{f:04d}.exr')), 0, 1), (640, 268), interpolation=cv2.INTER_AREA) for d in (A, B)]; r = (np.hstack(r) * 255).astype(np.uint8).copy(); cv2.putText(r, f'{sid} f{f}  {s:.2f}   left {A}  right {B}', (8, 18), 0, .5, (255, 255, 255), 1, cv2.LINE_AA); rows.append(r)
    cv2.imwrite(sheet, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(sheet)
sys.exit(1 if bad or broken else 0)
