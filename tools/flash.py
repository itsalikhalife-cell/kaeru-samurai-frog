#!/usr/bin/env python3
"""Flash safety after the broadcast rule (ITU-R BT.1702 / WCAG 2.3.1): no more than three flashes in any second.   .venv/bin/python tools/flash.py VIDEO.mp4 [--from F] [--to F]
A flash = a pair of opposite changes of relative luminance of at least 10 % of full scale, the darker state below 80 %, on more than a quarter of the picture at once. Also counts saturated red flashes (red share of at least 80 %, change of 20/320 of the red scale).
Prints every second-long window that breaks the rule, and the worst window of the film. Exit 1 when it fails."""
import os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')); from kaeru import timeline as TL
a = sys.argv[1:]; opt = lambda n, d: int(a[a.index(n) + 1]) if n in a else d; f0, f1 = opt('--from', 0), opt('--to', 10 ** 9); v = cv2.VideoCapture(a[0]); GX, GY = 32, 14; Y, R = [], []
lin = np.where(np.arange(256) / 255. <= .04045, np.arange(256) / 255. / 12.92, ((np.arange(256) / 255. + .055) / 1.055) ** 2.4).astype(np.float32); n = 0
while True:
    ok, im = v.read()
    if not ok: break
    if f0 <= n <= f1:
        q = lin[cv2.resize(im, (GX * 8, GY * 8), interpolation=cv2.INTER_AREA)]; q = cv2.resize(q, (GX, GY), interpolation=cv2.INTER_AREA); b, g, r = q[..., 0], q[..., 1], q[..., 2]; Y.append(.2126 * r + .7152 * g + .0722 * b); R.append(np.where(r / np.maximum(r + g + b, 1e-4) >= .8, np.maximum(0, r - g - b), 0.))
    n += 1
Y, R = np.array(Y), np.array(R); N = len(Y); where = lambda t: (lambda s: f'{s} f{t - TL.START[s]}')(max((s for s in TL.START if TL.START[s] <= t), key=lambda s: TL.START[s])) if t < TL.TOTAL else str(t)


def swings(X, step, dark=None):
    """Per cell: the frames where a rise or a fall of at least `step` is completed (slow drifts count only once, small ripples never)."""
    ev = np.zeros(X.shape, np.int8); lo, hi, d = X[0].copy(), X[0].copy(), np.zeros(X[0].shape, np.int8)
    for t in range(1, len(X)):
        x = X[t]; lo, hi = np.minimum(lo, x), np.maximum(hi, x); up = (x - lo >= step) & (d <= 0) & (lo < .8 if dark is None else True); dn = (hi - x >= step) & (d >= 0) & (x < .8 if dark is None else True) & ~up
        ev[t][up], ev[t][dn] = 1, -1; d[up], d[dn] = 1, -1; hi[up], lo[up] = x[up], x[up]; lo[dn], hi[dn] = x[dn], x[dn]
        hi = np.where(d > 0, np.maximum(hi, x), hi); lo = np.where(d < 0, np.minimum(lo, x), lo)
    return ev


bad = 0
for name, X, step in (('luminance', Y, .10), ('red', R, 20 / 320.)):
    E = swings(X, step, None if name == 'luminance' else 1); K = np.array([[(E[t] == s).mean() for s in (1, -1)] for t in range(N)]); seq = []                       # a swing of the picture: more than a quarter of the cells go the same way within three frames
    t = 0
    while t < N:
        w = K[t:t + 3].sum(0); s = int(w.argmax())
        if w[s] > .25: seq.append((t, 1 if s == 0 else -1)); t += max(1, int(np.argmax(np.cumsum(K[t:t + 3, s]) >= .9 * w[s])) + 1)
        else: t += 1
    alt = [];  [alt.append(q) for q in seq if not alt or alt[-1][1] != q[1]]; T = [q[0] for q in alt]; cnt = [sum(1 for u in T if t <= u < t + 24) / 2 for t in range(N)]; w = int(np.argmax(cnt)) if N else 0
    print(f'{name}: {len(alt)} swings of the whole picture; worst second starts at {where(w + f0)} (film frame {w + f0}) with {cnt[w]:.1f} flashes, allowed 3'); k = 0
    while k < N:
        if cnt[k] > 3: print(f'   FAIL {name} {where(k + f0)}: {cnt[k]:.1f} flashes in one second, swings at ' + ', '.join(f'{where(u + f0)}{"+" if s > 0 else "-"}' for u, s in alt if k <= u < k + 24)); bad += 1; k += 24
        else: k += 1
print('FLASH SAFETY: ' + ('PASS' if not bad else f'FAIL ({bad})')); sys.exit(1 if bad else 0)
