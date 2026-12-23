"""Finds animation keys that are meant as a hold but swing: two equal neighbouring keys of an anim.Track in 'spline' mode, where the curve leaves the value in between (no render, writes nothing).

    BL_LIGHT=1 tools/bl tools/holdcheck.py s01 s02 ...        one line per place: shot, source line of the track, frames, value, largest swing in between and as a share of the track's whole range"""
import sys, importlib, inspect, time
import numpy as np
from kaeru import anim as A, core as C
from kaeru.shot import Shot
REG = []; _i = A.Track.__init__


def init(s, keys=None, kind='val'):
    _i(s, keys, kind); f = inspect.currentframe().f_back; w = []
    while f and len(w) < 3:
        n = f.f_code.co_filename
        if '/shots/' in n: w.append(f'{n.rsplit("/", 1)[-1]}:{f.f_lineno}')
        f = f.f_back
    s._where = ' < '.join(w) or '?'; REG.append(s)


A.Track.__init__ = init
for sid in sys.argv[sys.argv.index('--') + 1:]:
    t0 = time.time(); REG.clear(); C.reset()
    for m in [m for m in sys.modules if m.startswith('kaeru.shots.s')]: sys.modules.pop(m)
    try:
        mod = importlib.import_module('kaeru.shots.' + sid); S = Shot(sid); S.mode = 'check'; mod.build(S); S.finished or S.finish(fx=False, light=False)
    except Exception as e: print(sid, 'build stopped at', repr(e)[:160])
    seen = set(); n = 0
    for t in REG:
        K = t.K
        if len(K) < 3 or t.kind == 'dir': continue
        V = np.array([np.atleast_1d(np.asarray(k[1], float)) for k in K]); span = np.ptp(V, axis=0).max() + 1e-9
        for (a, x, _), (b, y, e) in zip(K, K[1:]):
            if e != 'spline' or b - a < 2 or np.abs(np.asarray(x) - np.asarray(y)).max() > .02 * span or b < 0 or a > S.dur: continue
            F = np.linspace(a, b, 41); D = np.array([np.abs(np.atleast_1d(np.asarray(t(f), float)) - np.atleast_1d(np.asarray(x, float))).max() for f in F]); w = D.max()
            if w > .06 * span and (sid, t._where, a, b) not in seen:
                seen.add((sid, t._where, a, b)); n += 1; print(f'{sid} {t._where:34s} f {a:g}-{b:g} value {np.round(np.atleast_1d(x), 2).tolist()} swings by {w:.3f} at f{F[D.argmax()]:.0f} = {w / span:.0%} of the range {span:.2f}', flush=True)
    print(f'{sid}: {len(REG)} tracks, {n} swinging holds ({time.time() - t0:.0f}s)', flush=True)
