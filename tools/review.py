#!/usr/bin/env python3
"""Review kit: turns a cut of the film into pictures and numbers a critic can judge without a player.   (project root, .venv/bin/python)
  tools/review.py build/rehearsal.mp4 [--out build/review] [--shots s08,s09] [--w 320]

Per shot   sNN_strip.jpg   every 3rd frame, 8 across                     (story, staging, light)
           sNN_every_K.jpg every single frame, small, 12 across, 96 per sheet   (motion, pops)
Film       cuts.jpg        for every cut: the last frames before it, the first after it
           thumbs.jpg      one frame per beat (12 frames) at 200 px       (does it read in one glance?)
           curves.jpg      change per frame, brightness, colour warmth over the whole film, cuts marked
           numbers.txt     per shot: jumps, frozen frames, flicker, black or white frames, exposure at the cuts
Frame numbers printed in the pictures are LOCAL to the shot, as everywhere in the project."""
import os, sys
import cv2, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, 'src')); sys.dont_write_bytecode = True
from kaeru import timeline as TL
a = sys.argv[1:]


def opt(k, d):
    if k not in a: return d
    i = a.index(k); v = a[i + 1]; del a[i:i + 2]; return v


OUT, W, ONLY = opt('--out', os.path.join(ROOT, 'build', 'review')), int(opt('--w', '320')), opt('--shots', ''); os.makedirs(OUT, exist_ok=True)
SH = [s for s, _, _ in TL.SHOTS]; pick = ONLY.split(',') if ONLY else SH; H = int(round(W * 1072 / 2560)); w2, h2 = 200, 84
cap = cv2.VideoCapture(a[0]); A, G, L, C = [], [], [], []
while True:
    ok, im = cap.read()
    if not ok: break
    s = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA); A.append(s); g = cv2.cvtColor(cv2.resize(im, (160, 67), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY); G.append(g); L.append(float(g.mean())); b = s.reshape(-1, 3).mean(0); C.append(float(b[2] - b[0]))
N = len(A); print(f'{N} frames (the film has {TL.TOTAL})'); L, C = np.array(L), np.array(C)
D = np.array([0.] + [float(np.abs(G[i].astype(np.float32) - G[i - 1]).mean()) for i in range(1, N)])


def flow(i): f = cv2.calcOpticalFlowFarneback(G[i - 1], G[i], None, .5, 3, 13, 3, 5, 1.1, 0); m = np.hypot(f[..., 0], f[..., 1]); return float(np.percentile(m, 95))


def label(im, t, col=(80, 220, 255)):
    im = im.copy(); k = max(.36, im.shape[1] / 700); (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, k, 1); cv2.rectangle(im, (0, 0), (tw + 6, th + 7), (0, 0, 0), -1); cv2.putText(im, t, (3, th + 3), cv2.FONT_HERSHEY_SIMPLEX, k, col, 1, cv2.LINE_AA); return im


def sheet(name, cells, cols):
    if not cells: return
    h, w = cells[0].shape[:2]; rows = -(-len(cells) // cols); S = np.full((rows * h, cols * w, 3), 20, np.uint8)
    for k, c in enumerate(cells): S[k // cols * h:k // cols * h + h, k % cols * w:k % cols * w + w] = c
    cv2.imwrite(os.path.join(OUT, name), S, [cv2.IMWRITE_JPEG_QUALITY, 88]); print('  ', name, S.shape[1], 'x', S.shape[0])


R = []
for s in pick:
    t0, n = TL.START[s], TL.DUR[s]; fr = [f for f in range(n) if t0 + f < N]
    if not fr: continue
    pickf = sorted(set(range(0, len(fr), 3)) | {len(fr) - 1}); sheet(f'{s}_strip.jpg', [label(A[t0 + f], f'{f}') for f in pickf], 8)
    ev = [label(cv2.resize(A[t0 + f], (w2, h2), interpolation=cv2.INTER_AREA), f'{f}') for f in fr]
    for k in range(0, len(ev), 96): sheet(f'{s}_every_{k // 96}.jpg', ev[k:k + 96], 12)
    d = D[t0 + 1:t0 + len(fr)]; l = L[t0:t0 + len(fr)]; fl = np.array([flow(t0 + f) for f in fr[1:]]); med = lambda x, i, r=5: float(np.median(np.concatenate([x[max(0, i - r):i], x[i + 1:i + 1 + r]]))) if len(x) > 2 else 0.
    pops = [(i + 1, round(float(d[i]), 1), round(med(d, i), 1)) for i in range(len(d)) if d[i] > 3 * med(d, i) + 1.5]; still = [i + 1 for i in range(len(d)) if d[i] < .02]
    dl = np.diff(l); flick = [i + 1 for i in range(1, len(dl)) if abs(dl[i]) > 2.5 and abs(dl[i - 1]) > 2.5 and dl[i] * dl[i - 1] < 0]; blk, wht = [f for f in fr if l[f] < 1.5], [f for f in fr if l[f] > 235]
    R.append(f'{s}  mean brightness {l.mean():5.1f} (first {l[0]:.0f}, last {l[-1]:.0f})   change per frame median {np.median(d):.2f}, highest {d.max():.1f} at f{int(d.argmax()) + 1}   flow p95 median {np.median(fl):.1f} px, highest {fl.max():.1f} at f{int(fl.argmax()) + 1} (picture 160 px wide)')
    for nm, v in (('jumps: change far above its neighbours (frame, value, neighbours)', pops), ('identical to the frame before', still), ('brightness flickers', flick), ('black', blk), ('white', wht)):
        if v: R.append(f'      {nm}: {v if len(v) < 40 else str(v[:40]) + " ..."}')
if not ONLY:
    cells = []; R.append('\ncuts: brightness before -> after, colour warmth (red minus blue) before -> after')
    for p, q in zip(SH, SH[1:]):
        c = TL.START[q]
        if c + 5 >= N: break
        cells += [label(A[c + o], f'{p}:{TL.DUR[p] + o}' if o < 0 else f'{q}:{o}', (80, 220, 255) if o < 0 else (120, 255, 120)) for o in (-6, -3, -1, 0, 2, 5)]; R.append(f'   {p} -> {q}   {L[c - 1]:5.1f} -> {L[c]:5.1f}   {C[c - 1]:5.1f} -> {C[c]:5.1f}')
    sheet('cuts.jpg', cells, 6)
    where = lambda t: max((s for s in SH if TL.START[s] <= t), key=lambda s: TL.START[s]); sheet('thumbs.jpg', [label(cv2.resize(A[t], (w2, h2), interpolation=cv2.INTER_AREA), f'{where(t)}:{t - TL.START[where(t)]}') for t in range(6, N, 12)], 12)
    P = np.full((900, 2400, 3), 24, np.uint8); X = lambda t: int(t / max(1, N) * 2400)
    for s in SH:
        x = X(TL.START[s]); cv2.line(P, (x, 0), (x, 900), (70, 70, 70), 1); cv2.putText(P, s, (x + 3, 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (200, 200, 200), 1, cv2.LINE_AA)
    for v, y0, hh, top, col, t in ((D, 300, 270, max(12, float(np.percentile(D, 99.5))), (90, 200, 255), 'change per frame'), (L, 600, 270, 160, (230, 230, 230), 'brightness'), (C + 20, 890, 270, 140, (80, 140, 255), 'warmth (red minus blue)')):
        pts = np.array([[X(i), int(y0 - min(1, max(0, v[i] / top)) * hh)] for i in range(N)], np.int32); cv2.polylines(P, [pts], False, col, 1, cv2.LINE_AA); cv2.putText(P, t, (8, y0 - hh + 14), cv2.FONT_HERSHEY_SIMPLEX, .5, col, 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, 'curves.jpg'), P, [cv2.IMWRITE_JPEG_QUALITY, 90]); print('   curves.jpg')
open(os.path.join(OUT, 'numbers.txt' if not ONLY else f'numbers_{"_".join(pick)}.txt'), 'w').write('\n'.join(R) + '\n'); print('\n'.join(R[:60]))
