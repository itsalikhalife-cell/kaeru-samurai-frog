#!/usr/bin/env python3
"""warm.py sNN [sNN ..] : frames in which one or more lights are stronger or weaker for ONE frame (a rare fault of the renderer: a light too strong or too weak on a single frame, gone in a second render).
Ratio final/draft per channel in 24 x 10 cells of the picture and of the whole picture; one-frame deviation = ratio minus the median of f-4..f+4. Reads the finished frames and the drafts, changes nothing."""
import sys, os, numpy as np, cv2, OpenEXR; from multiprocessing import Pool
W3 = np.array([.2126, .7152, .0722], np.float32); R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
cv2.setNumThreads(1)


def rd(p):
    """RGB scene-linear float32, or None"""
    try:
        with OpenEXR.File(p) as f:
            c = f.channels(); k = next((k for k in c if k.upper().endswith(('RGB', 'RGBA'))), None)
            a = c[k].pixels[..., :3] if k else np.dstack([c[next(q for q in c if q.split('.')[-1] == n)].pixels for n in 'RGB'])
            return a.astype(np.float32)
    except Exception as e: return None


def job(a):
    s, f = a; p, q = f'{R}/build/frames/{s}/{f:04d}.exr', f'{R}/build/rehearsal/{s}/{f:04d}.exr'
    if not (os.path.exists(p) and os.path.exists(q)): return None
    x, d = rd(p), rd(q)
    if x is None or d is None: return None
    g = lambda z: np.maximum(cv2.resize(np.nan_to_num(z), (24, 10), interpolation=cv2.INTER_AREA), 0) if z.shape[1] > 24 else z
    return g(x), g(d)
if __name__ == '__main__':
    for s in sys.argv[1:]:
        F = sorted(int(n[:4]) for n in os.listdir(f'{R}/build/frames/{s}') if n.endswith('.exr') and n[:4].isdigit())
        with Pool(3) as p: L = p.map(job, [(s, f) for f in F], chunksize=4)
        F = [f for f, l in zip(F, L) if l]; L = [l for l in L if l]
        if len(F) < 8: print(s, 'too few'); continue
        A, D = np.stack([l[0] for l in L]), np.stack([l[1] for l in L]); n = len(F); eps = .004; C = np.log2((A + eps) / (D + eps)); W = np.log2((A.mean((1, 2)) + 1e-4) / (D.mean((1, 2)) + 1e-4))
        dev = lambda X: np.stack([X[i] - np.median(X[[j for j in range(max(0, i - 4), min(n, i + 5)) if j != i]], 0) for i in range(n)])
        w, c = dev(W), dev(C); sw = 1.48 * np.median(np.abs(w), 0); z = np.abs(w) / np.maximum(sw, .0015); k = np.argsort(-z.max(1))[:5]
        area = {t: (np.abs(c).max(-1) > t).sum((1, 2)) for t in (.06, .1)}; a = area[.06]; aa = np.argsort(-(a - np.array([np.median(a[max(0, i - 4):i + 5]) for i in range(n)])))[:5]
        print(f'{s} {n} frames, scatter R G B {sw.round(4)}; whole picture:', ' '.join(f'f{F[i]} {w[i].round(3).tolist()} z{z[i].max():.0f}' for i in k)); print('     cells (of 240) off by > .06 stops for one frame:', ' '.join(f'f{F[i]}:{a[i]} (usual {np.median(a[max(0, i - 4):i + 5]):.0f}, > .1: {area[.1][i]})' for i in aa), flush=True)
