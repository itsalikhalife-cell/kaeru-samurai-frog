"""The hero bowl.  tools/bl src/kaeru/ramen.py   rebuilds build/assets/ramen.blend from nothing (about 2-3 min).

Layout of this file
  1  numpy toolbox (noise, splines, 2D distance fields)          - runs in Blender and in .venv
  2  LAYOUT: where every topping sits, and the bowl profile
  3  precompute (.venv, numba): noodle rods with contact, painted textures  -> build/cache/ramen/*.npz
  4  geometry (Blender)
  5  shaders
  6  build()  and class Ramen, the API used by shots and by fluid.py
"""
import math, os, sys, time, hashlib, subprocess
import numpy as np
try:
    import bpy
    from kaeru import core as C
except ImportError: bpy = C = None                      # .venv side: only sections 1-3 are used

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CACHE = os.path.join(ROOT, 'build', 'cache', 'ramen')
RIM_R, RIM_Z, LIP_R, BROTH_Z, BROTH_R = 10.3, 8.2, .26, 6.7, 9.45      # same numbers as core.py (core cannot be imported without bpy)
PAD_XY, PAD_R, PAD_TOP, PAD_H = (0., -3.4), 2.35, 7.02, .80


# =====================================================================================================================
# 1  numpy toolbox
# =====================================================================================================================
class Noise:
    """Perlin gradient noise in 2D/3D, optional integer period (tileable). Values about -1..1."""
    def __init__(s, seed=0):
        r = np.random.default_rng(seed); p = r.permutation(256); s.p = np.concatenate([p, p, p]).astype(np.int32)
        a = r.uniform(0, 2 * np.pi, 256); s.g2 = np.stack([np.cos(a), np.sin(a)], 1).astype(np.float32); g = r.normal(size=(256, 3)); s.g3 = (g / np.linalg.norm(g, axis=1, keepdims=True)).astype(np.float32)

    def n2(s, x, y, per=None):
        x = np.asarray(x, np.float32); y = np.asarray(y, np.float32); xi = np.floor(x).astype(np.int32); yi = np.floor(y).astype(np.int32); xf, yf = x - xi, y - yi; u = xf ** 3 * (xf * (xf * 6 - 15) + 10); v = yf ** 3 * (yf * (yf * 6 - 15) + 10); px, py = per or (256, 256)
        def g(i, j): h = s.p[s.p[(xi + i) % px & 255] + ((yi + j) % py & 255)]; q = s.g2[h]; return q[..., 0] * (xf - i) + q[..., 1] * (yf - j)
        a, b = g(0, 0), g(1, 0); c, d = g(0, 1), g(1, 1); return 1.5 * ((a + (b - a) * u) * (1 - v) + (c + (d - c) * u) * v)

    def n3(s, P):
        P = np.asarray(P, np.float32); I = np.floor(P).astype(np.int32); f = P - I; w = f ** 3 * (f * (f * 6 - 15) + 10); r = 0.
        for i in (0, 1):
            for j in (0, 1):
                for k in (0, 1):
                    h = s.p[s.p[s.p[(I[..., 0] + i) & 255] + ((I[..., 1] + j) & 255)] + ((I[..., 2] + k) & 255)]; q = s.g3[h]
                    d = q[..., 0] * (f[..., 0] - i) + q[..., 1] * (f[..., 1] - j) + q[..., 2] * (f[..., 2] - k)
                    r = r + d * (w[..., 0] if i else 1 - w[..., 0]) * (w[..., 1] if j else 1 - w[..., 1]) * (w[..., 2] if k else 1 - w[..., 2])
        return 1.5 * r

    def fbm2(s, x, y, oct=4, gain=.5, per=None):
        r, a, t = 0., 1., 0.
        for o in range(oct): k = 2 ** o; r = r + a * s.n2(np.asarray(x) * k + 17.3 * o * (per is None), np.asarray(y) * k + 9.1 * o * (per is None), None if per is None else (per[0] * k, per[1] * k)); t += a; a *= gain
        return r / t

    def fbm3(s, P, oct=4, gain=.5):
        r, a, t = 0., 1., 0.
        for o in range(oct): r = r + a * s.n3(np.asarray(P) * 2 ** o + 13.7 * o); t += a; a *= gain
        return r / t


def worley2(x, y, seed=0, per=None):
    """F1, F2 cell distances and a random value per cell, unit cell size."""
    r = np.random.default_rng(seed); T = r.random((256, 3)).astype(np.float32); p = r.permutation(256); p = np.concatenate([p, p]); x = np.asarray(x, np.float32); y = np.asarray(y, np.float32); xi = np.floor(x).astype(np.int32); yi = np.floor(y).astype(np.int32)
    F1 = np.full(x.shape, 9., np.float32); F2 = F1.copy(); H = np.zeros(x.shape, np.float32); px, py = per or (256, 256)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            cx, cy = xi + i, yi + j; h = p[p[(cx % px) & 255] + ((cy % py) & 255)]; q = T[h]; d = np.hypot(cx + q[..., 0] - x, cy + q[..., 1] - y); m = d < F1; F2 = np.where(m, F1, np.minimum(F2, d)); H = np.where(m, q[..., 2], H); F1 = np.where(m, d, F1)
    return F1, F2, H


def sstep(a, b, x): t = np.clip((np.asarray(x) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def lerp(a, b, t): return a + (b - a) * t
def mixc(a, b, t): t = np.asarray(t)[..., None]; return np.asarray(a, np.float32) * (1 - t) + np.asarray(b, np.float32) * t
def nrm(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def spline(P, n=None, ds=None, closed=False):
    """Centripetal-ish Catmull-Rom through P, resampled to n points (or spacing ds) uniformly by arc length."""
    P = np.asarray(P, float); Q = np.vstack([P[-1], P, P[0], P[1]]) if closed else np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); m = 24; t = np.linspace(0, 1, m, endpoint=False)[:, None]; out = []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]; out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    X = np.vstack(out + [Q[-2][None]]); return resample(X, n, ds)


def resample(X, n=None, ds=None):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]); n = n or max(4, int(round(s[-1] / ds)) + 1); q = np.linspace(0, s[-1], n); return np.stack([np.interp(q, s, X[:, k]) for k in range(X.shape[1])], 1)


def frame(n, x=(1, 0, 0)):
    """3x3 with columns (long axis, side, normal)."""
    n = nrm(n); x = np.asarray(x, float); x = nrm(x - n * (x @ n)); return np.stack([x, np.cross(n, x), n], 1)


# =====================================================================================================================
# 2  layout
# =====================================================================================================================
# c = centre of the visible face, n = face normal, x = long-axis hint.  Everything the noodles must not run through is listed here.
LAY = dict(
    EGG_A=dict(c=(5.25, .55, 7.52), n=(-.52, -.50, .69), x=(.84, -.45, .30), a=2.55, b=1.95),      # the "rising sun" of shot s01
    EGG_B=dict(c=(4.55, 4.15, 8.20), n=(-.30, -.58, .76), x=(.90, -.42, .05), a=2.50, b=1.92),
    CHASHU_1=dict(c=(-5.05, -.25, 7.28), n=(.30, -.50, .81), x=(1, 0, 0), r=2.55, h=.44),
    CHASHU_2=dict(c=(-5.70, 1.75, 7.80), n=(.40, -.40, .82), x=(.4, 1, 0), r=2.60, h=.42),
    CHASHU_3=dict(c=(-5.02, 3.72, 8.36), n=(.30, -.48, .82), x=(-1, .3, 0), r=2.50, h=.44),
    NARUTO_2=dict(c=(-2.10, 5.22, 8.80), n=(.14, -.78, .61), x=(1, .2, 0), r=1.95, h=.66),
    NORI_1=dict(c=(-4.35, 6.75, 8.35), n=(.30, -.93, .20), x=(1, .3, 0), w=4.5, h=6.6),             # c = middle of the sheet
    NORI_2=dict(c=(-.75, 8.00, 8.90), n=(-.02, -.975, .22), x=(1, 0, 0), w=4.9, h=7.2),
    NORI_3=dict(c=(2.70, 7.55, 8.30), n=(-.26, -.94, .21), x=(1, -.25, 0), w=4.4, h=6.2),
    NEST=dict(c=(-.10, 1.45), r=(3.55, 2.75), h=2.15),
    MOUND=dict(c=(.05, 2.75), r=1.75))


def bowl_profile():
    """(r, z) polylines, cm: inner (centre bottom -> lip), outer (lip -> foot -> underside). The lip is an exact torus arc."""
    cr, cz = RIM_R, RIM_Z - LIP_R; tor = lambda a: np.array([cr + LIP_R * math.cos(math.radians(a)), cz + LIP_R * math.sin(math.radians(a))])
    inner = spline([(0, 1.25), (1.0, 1.26), (2.2, 1.36), (4.1, 1.85), (6.0, 2.92), (7.55, 4.22), (8.68, 5.55), (BROTH_R, BROTH_Z), (9.74, 7.24), (9.925, 7.62)], ds=.26)
    fillet_in = spline([(9.925, 7.62), (9.985, 7.735), tor(205)], n=8); lip = np.array([tor(a) for a in np.linspace(205, -62, 48)]); fillet_out = spline([tor(-62), (10.39, 7.66), (10.345, 7.54)], n=8)
    outer = spline([(10.345, 7.54), (10.27, 7.25), (10.12, 6.75), (9.78, 5.92), (9.02, 4.62), (7.85, 3.30), (6.45, 2.17), (5.45, 1.52), (4.92, 1.16), (4.66, .90)], ds=.22)
    foot = spline([(4.66, .90), (4.55, .70), (4.52, .45), (4.50, .14)], ds=.06); base = spline([(4.50, .14), (4.42, .03), (4.28, 0), (4.10, 0), (3.98, .05), (3.92, .25), (3.80, .55), (3.45, .72), (1.5, .74), (0, .74)], ds=.16)
    P, Z = [], []                                                   # zone id per point: 0 inside, 1 lip, 2 outside, 3 foot
    for z, seg in enumerate((inner, fillet_in, lip, fillet_out, outer, foot, base)):
        k = 0 if not P else 1; P.append(seg[k:]); Z += [(0, 0, 1, 2, 2, 3, 3)[z]] * (len(seg) - k)
    return np.concatenate(P), np.array(Z)


def inner_radius(z):
    P, Z = bowl_profile(); Q = P[Z == 0]; return np.interp(z, Q[:, 1], Q[:, 0])


def nest_height(x, y):
    """Designed skyline of the noodle nest."""
    N = LAY['NEST']; q = np.hypot((x - N['c'][0]) / N['r'][0], (y - N['c'][1]) / N['r'][1]); e = np.clip(1.10 - q, -9, 9); up = N['h'] * np.clip(1 - (q / 1.10) ** 2, 0, 1) ** 1.12
    return np.where(q < 1.10, BROTH_Z - .10 + up, BROTH_Z - .10 + e * (.55 + .9 * np.clip(-e, 0, 2)))         # crest, then an apron that skims just under the broth


# =====================================================================================================================
# 3  precompute (.venv)
# =====================================================================================================================
NOODLE_R = .080                                                   # collision radius; the drawn section is 0.172 x 0.145 with soft corners
DS = .14


def noodle_guides(seed=11):
    """Artist's intent: folded, combed locks. A hero lock swoops up out of the pond at the front left, over the crest and dives at the back right; others cross under it.
    Returns [(polyline, kind)] kinds: 0 nest, 1 filler under the toppings, 2 pond strands under the surface."""
    r = np.random.default_rng(seed); N = LAY['NEST']; cx, cy = N['c']; rx, ry = N['r']; nz = Noise(seed); G = []
    def crimp(P, amp, wl, ph, lift=.5, wob=.25):
        """Wavy 'chijire' texture: sideways + a little up/down. Neighbours share the phase so they nest into each other."""
        P = resample(P, ds=DS); T = nrm(np.gradient(P, axis=0)); s = np.arange(len(P)) * DS; B = nrm(np.cross(T, [0, 0, 1.]) + 1e-6); W = np.cross(B, T); k = np.arange(0, s[-1] + 5, 1.7); d = np.cumsum(np.interp(s, k, r.uniform(-wob, wob, len(k)))) * DS
        q = 2 * np.pi * s / wl + ph + 1.4 * d; e = np.minimum(1, np.minimum(s, s[-1] - s) / .8); return P + B * (amp * np.sin(q) * e)[:, None] + W * (amp * lift * np.sin(q * .93 + 1.1) * e)[:, None]
    def lock(ctrl, wid, n, layers, amp=.06, wl=1.9, up=0., dive0=1.5, dive1=1.2, slope=.8):
        """A combed ribbon of strands following a centre line in plan. ctrl [(x, y, width factor)], wid = full width in cm."""
        c = spline(ctrl, n=90); xy, wf = c[:, :2], c[:, 2]; T = nrm(np.gradient(xy, axis=0)); S = np.stack([-T[:, 1], T[:, 0]], 1); ph = r.uniform(0, 6.28); t = np.linspace(0, 1, 90); L = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum(); d = t * L
        for l in range(layers):
            m = n - l
            for i in range(m):
                v = ((i + .5) / m * 2 - 1) + r.normal(0, .25 / m); wander = .10 * np.sin(t * r.uniform(2, 5) + r.uniform(0, 6)); q = xy + S * ((v * wid / 2 * wf) + wander)[:, None]; z = nest_height(q[:, 0], q[:, 1]) + up - l * .15 - .10 * v * v + r.normal(0, .025)
                z = z - np.clip(1 - d / (.9 + .3 * r.random()), 0, 1) ** 1.6 * dive0 - np.clip(1 - (L - d) / 1.1, 0, 1) ** 1.6 * dive1; a, b = r.integers(0, 5), 90 - r.integers(0, 6)
                G.append((crimp(np.column_stack([q, z])[a:b], amp * r.uniform(.75, 1.3), wl * r.uniform(.97, 1.03), ph + slope * v + r.normal(0, .22)), 0))
    lock([(-4.6, -2.1, .75), (-3.3, -1.55, .9), (-1.7, -.55, 1.05), (.1, .45, 1.1), (1.75, 1.45, 1.05), (2.75, 2.75, 1.1), (2.9, 4.3, 1.2)], 2.5, 16, 2, up=.42, amp=.066, wl=2.05, dive0=.75)          # hero swoop
    lock([(3.7, -1.9, .8), (2.75, -.95, .95), (1.55, .1, 1.1), (.0, 1.25, 1.1), (-1.5, 2.2, 1.), (-3.1, 3.0, 1.)], 2.2, 14, 2, up=.16, amp=.072, wl=1.85, dive0=.7)                                          # counter fold, crosses under it
    lock([(-3.9, -.1, .8), (-2.6, .85, 1.), (-1.2, 1.85, 1.05), (.4, 2.6, 1.), (2.0, 3.0, 1.), (3.5, 3.6, 1.)], 2.0, 12, 2, up=.22, amp=.072, wl=1.8)                                            # back-left fold
    lock([(-3.4, -.75, 1.), (-2.0, -1.12, .9), (-.3, -1.20, .85), (1.4, -1.05, .9), (2.9, -.55, 1.), (3.9, .5, 1.)], .95, 6, 2, up=-.02, amp=.075, wl=1.7, dive0=.8, dive1=.8)                      # shoreline strands
    lock([(-2.9, 2.4, 1.), (-1.3, 3.2, 1.), (.6, 3.55, 1.), (2.6, 3.3, 1.)], 1.5, 8, 2, up=.0, amp=.07, wl=1.8)                                                                                 # behind the crest
    for k in range(44):                                             # the unseen core that carries the locks
        a = r.uniform(0, 6.28); b = a + r.uniform(2.2, 4.0); q0, q1 = r.uniform(.7, 1.0, 2); m = r.uniform(-.4, .4, 2); A_, B_, M = [np.array([cx + rx * q * math.cos(h), cy + ry * q * math.sin(h)]) for q, h in ((q0, a), (q1, b), (np.hypot(*m), np.arctan2(m[1], m[0])))]
        xy = spline([A_, (A_ + M) / 2 + r.normal(0, .3, 2), M, (B_ + M) / 2 + r.normal(0, .3, 2), B_], n=70); z = nest_height(xy[:, 0], xy[:, 1]) - .42 - r.uniform(0, 1.3); G.append((crimp(np.column_stack([xy, z]), r.uniform(.06, .11), r.uniform(1.6, 2.1), r.uniform(0, 6)), 0))
    for ctrl in ([(-2.9, -1.9), (-1.9, -.5), (-1.3, .9), (-1.9, 2.1), (-3.0, 2.8)], [(-3.3, -1.6), (-1.6, -.75), (.3, -.55), (1.7, .5), (1.9, 2.0)], [(2.5, 1.0), (1.7, 1.25), (.4, 1.0), (-1.1, 1.5), (-2.6, 1.3)]):    # strays: cooked, not modelled
        xy = spline(ctrl, n=70); G.append((crimp(np.column_stack([xy, nest_height(xy[:, 0], xy[:, 1]) + .52]), r.uniform(.07, .10), r.uniform(1.6, 2.1), r.uniform(0, 6)), 0))
    for k in range(120):                                            # filler: the noodle bed everything else rests on (back half and both flanks)
        a0 = r.uniform(-38, 160); sw = r.uniform(60, 120); t = np.linspace(0, 1, 60); R0 = 3.0 + 5.4 * r.random() ** .75; R1 = np.clip(R0 + r.normal(0, 1.3), 2.6, 8.5); a = np.radians(a0 + sw * t); R_ = lerp(R0, R1, t) + .5 * np.sin(t * 6 + k); x, y = R_ * np.cos(a), .55 + R_ * .93 * np.sin(a)
        z = 6.62 + .55 * nz.n2(x * .45 + k * .13, y * .45) + r.uniform(-.70, .40) - .5 * sstep(7.6, 8.8, np.hypot(x, y)); z = z - 1.7 * sstep(1.0, -1.4, y); G.append((crimp(np.stack([x, y, z], 1), r.uniform(.06, .11), r.uniform(1.6, 2.1), r.uniform(0, 6)), 1))
    for k in range(30):                                             # pond: a few lazy strands just under the surface, some breaking it, fading down into the amber
        a0 = r.uniform(-172, -20); sw = r.uniform(35, 95) * r.choice([-1, 1]); R0 = r.uniform(3.2, 8.7); t = np.linspace(0, 1, 60); a = np.radians(a0 + sw * t); R_ = R0 + 1.1 * np.sin(t * r.uniform(2, 5) + r.uniform(0, 6)) * r.uniform(.3, 1); x, y = R_ * np.cos(a), -.2 + R_ * np.sin(a) * .97; dep = r.choice([.16, .28, .45, .8, 1.2], p=[.22, .26, .22, .18, .12])
        z = BROTH_Z - dep - .28 * (1 + np.sin(t * r.uniform(3, 7) + r.uniform(0, 6))); G.append((crimp(np.stack([x, y, z], 1), r.uniform(.06, .11), r.uniform(1.6, 2.2), r.uniform(0, 6)), 2))
    return G


def colliders():
    """Analytic shapes the rods must stay out of: (type, centre, R (cols), params)."""
    out = []
    for k in ('EGG_A', 'EGG_B'): e = LAY[k]; out.append((0, e['c'], frame(e['n'], e['x']), (e['a'] + .03, e['b'] + .03, e['b'] + .03)))
    for k in ('CHASHU_1', 'CHASHU_2', 'CHASHU_3', 'NARUTO_2'): e = LAY[k]; F = frame(e['n'], e['x']); out.append((1, np.array(e['c']) - F[:, 2] * e['h'] / 2, F, (e['r'], e['h'] / 2 + .02, 0)))
    for k in ('NORI_1', 'NORI_2', 'NORI_3'): e = LAY[k]; F = frame(e['n'], e['x']); out.append((2, e['c'], F, (e['w'] / 2, e['h'] / 2, .06)))
    out.append((1, (*PAD_XY, PAD_TOP - PAD_H / 2), np.eye(3), (PAD_R + .10, PAD_H / 2 + .16, 0))); return out


def solve_noodles():
    """Position-based rods: stretch, bending and capsule-capsule contact on a hash grid, pulled gently towards the guides, then released to settle."""
    from numba import njit, prange
    G = noodle_guides(); P = np.concatenate([g for g, _ in G]); n = np.array([len(g) for g, _ in G]); off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64); nid = np.repeat(np.arange(len(n)), n); kind = np.array([k for _, k in G]); kn = kind[nid].astype(np.int64)
    L1 = np.zeros(len(P)); L1[:-1] = np.linalg.norm(P[1:] - P[:-1], axis=1); L3 = np.zeros(len(P)); L3[:-3] = np.linalg.norm(P[3:] - P[:-3], axis=1)
    col = colliders(); cT = np.array([c[0] for c in col]); cC = np.array([c[1] for c in col], float); cR = np.array([c[2] for c in col], float); cS = np.array([c[3] for c in col], float); prof, Z = bowl_profile(); Q = prof[Z == 0]; zq = np.linspace(1.3, 9.5, 400); rq = np.interp(zq, Q[:, 1], Q[:, 0]) - NOODLE_R - .03

    @njit(cache=False, fastmath=True)
    def contact(P, nid, off_end, rad, stiff, head, nxt, cell, nx, ny, nz, lo):
        N = len(P); head[:] = -1; lo0, lo1, lo2 = lo
        for i in range(N - 1):
            if nid[i] != nid[i + 1]: nxt[i] = -2; continue
            cx = int((.5 * (P[i, 0] + P[i + 1, 0]) - lo0) / cell); cy = int((.5 * (P[i, 1] + P[i + 1, 1]) - lo1) / cell); cz = int((.5 * (P[i, 2] + P[i + 1, 2]) - lo2) / cell)
            cx = min(max(cx, 0), nx - 1); cy = min(max(cy, 0), ny - 1); cz = min(max(cz, 0), nz - 1); h = (cx * ny + cy) * nz + cz; nxt[i] = head[h]; head[h] = i
        hits = 0; worst = 0.; D2 = 4 * rad * rad; d1 = np.empty(3); d2 = np.empty(3); r = np.empty(3)
        for i in range(N - 1):
            if nid[i] != nid[i + 1]: continue
            cx = min(max(int((.5 * (P[i, 0] + P[i + 1, 0]) - lo0) / cell), 0), nx - 1); cy = min(max(int((.5 * (P[i, 1] + P[i + 1, 1]) - lo1) / cell), 0), ny - 1); cz = min(max(int((.5 * (P[i, 2] + P[i + 1, 2]) - lo2) / cell), 0), nz - 1)
            for ax in range(max(cx - 1, 0), min(cx + 2, nx)):
                for ay in range(max(cy - 1, 0), min(cy + 2, ny)):
                    for az in range(max(cz - 1, 0), min(cz + 2, nz)):
                        j = head[(ax * ny + ay) * nz + az]
                        while j >= 0:
                            if j > i and not (nid[i] == nid[j] and j - i < 6):
                                a = 0.; e = 0.; f = 0.; c = 0.; b = 0.
                                for k in range(3): d1[k] = P[i + 1, k] - P[i, k]; d2[k] = P[j + 1, k] - P[j, k]; r[k] = P[i, k] - P[j, k]; a += d1[k] * d1[k]; e += d2[k] * d2[k]; f += d2[k] * r[k]; c += d1[k] * r[k]; b += d1[k] * d2[k]
                                den = a * e - b * b; s = min(max((b * f - c * e) / den, 0.), 1.) if den > 1e-9 else .5; t = (b * s + f) / (e + 1e-12)
                                if t < 0: t = 0.; s = min(max(-c / (a + 1e-12), 0.), 1.)
                                elif t > 1: t = 1.; s = min(max((b - c) / (a + 1e-12), 0.), 1.)
                                x = r[0] + d1[0] * s - d2[0] * t; y = r[1] + d1[1] * s - d2[1] * t; z = r[2] + d1[2] * s - d2[2] * t; q = x * x + y * y + z * z
                                if q < D2:
                                    q = np.sqrt(q)
                                    if q < 1e-6: x, y, z, q = 0., 0., 1e-6, 1e-6
                                    pen = 2 * rad - q; hits += 1; worst = max(worst, pen); w = (1 - s) ** 2 + s * s + (1 - t) ** 2 + t * t; m = stiff * pen / (q * w)
                                    for k, g in ((0, x), (1, y), (2, z)): P[i, k] += m * g * (1 - s); P[i + 1, k] += m * g * s; P[j, k] -= m * g * (1 - t); P[j + 1, k] -= m * g * t
                            j = nxt[j]
        return hits, worst

    @njit(cache=False, fastmath=True)
    def rods(P, nid, L1, L3, kb):
        N = len(P)
        for i in range(N - 3):
            if nid[i] == nid[i + 3]:
                x = P[i + 3, 0] - P[i, 0]; y = P[i + 3, 1] - P[i, 1]; z = P[i + 3, 2] - P[i, 2]; l = np.sqrt(x * x + y * y + z * z) + 1e-9; m = .5 * kb * (l - L3[i]) / l; P[i, 0] += m * x; P[i, 1] += m * y; P[i, 2] += m * z; P[i + 3, 0] -= m * x; P[i + 3, 1] -= m * y; P[i + 3, 2] -= m * z
        for i in range(N - 1):
            if nid[i] == nid[i + 1]:
                x = P[i + 1, 0] - P[i, 0]; y = P[i + 1, 1] - P[i, 1]; z = P[i + 1, 2] - P[i, 2]; l = np.sqrt(x * x + y * y + z * z) + 1e-9; m = .5 * (l - L1[i]) / l; P[i, 0] += m * x; P[i, 1] += m * y; P[i, 2] += m * z; P[i + 1, 0] -= m * x; P[i + 1, 1] -= m * y; P[i + 1, 2] -= m * z

    @njit(cache=False, fastmath=True)
    def bounds(P, kn, rad, cT, cC, cR, cS, rq, z0, dz):
        for i in range(len(P)):
            for c in range(len(cT)):
                dx = P[i, 0] - cC[c, 0]; dy = P[i, 1] - cC[c, 1]; dz_ = P[i, 2] - cC[c, 2]; u = cR[c, 0, 0] * dx + cR[c, 1, 0] * dy + cR[c, 2, 0] * dz_; v = cR[c, 0, 1] * dx + cR[c, 1, 1] * dy + cR[c, 2, 1] * dz_; w = cR[c, 0, 2] * dx + cR[c, 1, 2] * dy + cR[c, 2, 2] * dz_; a, b, h = cS[c, 0] + rad, cS[c, 1] + rad, cS[c, 2] + rad; du = 0.; dv = 0.; dw = 0.; hit = False
                if cT[c] == 0:                                        # egg half: ellipsoid below its cut face
                    if w < rad:
                        q = np.sqrt((u / a) ** 2 + (v / b) ** 2 + (w / h) ** 2)
                        if q < 1:
                            hit = True; g = (1 / max(q, .15) - 1)
                            if w > -.45 and (1 - q) * b > rad - w: dw = rad - w
                            else: du, dv, dw = u * g, v * g, w * g
                elif cT[c] == 1:                                      # disc
                    q = np.sqrt(u * u + v * v)
                    if q < a and abs(w) < b:
                        hit = True
                        if a - q < (b - abs(w)) * 1.2: du, dv = u / (q + 1e-9) * (a - q), v / (q + 1e-9) * (a - q)
                        else: dw = (b - abs(w)) * (1. if w > 0 else -1.)
                else:                                                 # sheet
                    if abs(u) < a and abs(v) < b and abs(w) < h: hit = True; dw = (h - abs(w)) * (1. if w > 0 else -1.)
                if hit:
                    k = .6
                    for q in range(3): P[i, q] += k * (cR[c, q, 0] * du + cR[c, q, 1] * dv + cR[c, q, 2] * dw)
            f = (P[i, 2] - z0) / dz; k = min(max(int(f), 0), len(rq) - 2); rm = rq[k] + (rq[k + 1] - rq[k]) * min(max(f - k, 0.), 1.); q = np.sqrt(P[i, 0] ** 2 + P[i, 1] ** 2)
            if q > rm: P[i, 0] *= rm / q; P[i, 1] *= rm / q
            if P[i, 2] < 1.6: P[i, 2] = 1.6
            if kn[i] == 2 and P[i, 2] > 6.7 - .02 : P[i, 2] = 6.7 - .02 + .6 * (P[i, 2] - 6.68)

    lo = np.array([-10.2, -10.2, 1.2]); cell = .38; nx = ny = int(20.4 / cell) + 1; nzc = int(10. / cell) + 1; head = np.empty(nx * ny * nzc, np.int64); nxt = np.empty(len(P), np.int64); X = P.copy(); V = np.zeros_like(X); guide = P.copy(); it = 900; t0 = time.time()
    for k in range(it):
        u = k / it; kg = max(.10 * (1 - u) ** 2, .006) if u < .9 else 0.; rad = NOODLE_R * min(1., .35 + 1.1 * u); O = X.copy(); above = X[:, 2] > BROTH_Z - .05
        V *= .86; V[:, 2] -= np.where(above, .0008, .00016 * (kn != 2)); X += np.clip(V, -.03, .03); X += (guide - X) * kg * np.where(kn == 0, 1., .5)[:, None]
        for q in range(2): rods(X, nid, L1, L3, .35)
        h, w = contact(X, nid, off, rad, .55, head, nxt, cell, nx, ny, nzc, lo); bounds(X, kn, NOODLE_R, cT, cC, cR, cS, rq, zq[0], zq[1] - zq[0]); V = (X - O) * (.9 if u < .9 else .5)
        if k % 150 == 0 or k == it - 1: print(f'  noodles it {k:4d}  contacts {h:6d}  worst overlap {w:.4f}  z max {X[:, 2].max():.2f}', flush=True)
    for q in range(60): rods(X, nid, L1, L3, .15); h, w = contact(X, nid, off, NOODLE_R, .7, head, nxt, cell, nx, ny, nzc, lo); bounds(X, kn, NOODLE_R, cT, cC, cR, cS, rq, zq[0], zq[1] - zq[0])
    print(f'  noodles done: {len(n)} rods, {len(P)} nodes, contacts {h}, worst overlap {w:.4f}, {time.time() - t0:.1f}s', flush=True); return dict(P=X.astype(np.float32), off=off, kind=kind)


# ---- painted textures (all row 0 = top) ------------------------------------------------------------------------------
def seg_dist(x, y, a, b, square=.65):
    """Distance to a segment; `square` blends the Euclidean metric with a Chebyshev one for brush-square corners."""
    ax, ay = a; bx, by = b; dx, dy = bx - ax, by - ay; t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1); u, v = np.abs(x - ax - t * dx), np.abs(y - ay - t * dy); return lerp(np.hypot(u, v), np.maximum(u, v), square)


def paint_raimon(px=32, units=8):
    """Greek-key band, `units` hand-painted keys per tile, 11 cells high. Returns ink density 0..1 (tileable in x)."""
    W, H = units * 8 * px, 11 * px; nz = Noise(5); X, Y = np.meshgrid((np.arange(W) + .5) / px, 8.5 - (np.arange(H) + .5) / px); per = units * 8
    wx = .085 * nz.fbm2(X * .5, Y * .5 + 40, 3, per=(per // 2, 64)); wy = .085 * nz.fbm2(X * .5, Y * .5 + 9, 3, per=(per // 2, 64)); x, y = X + wx, Y + wy; key = [(0, 0), (0, 6), (6, 6), (6, 0), (2, 0), (2, 4), (4, 4), (4, 2)]; D = np.full(X.shape, 9.); r = np.random.default_rng(2)
    for u in range(-1, units + 1):
        q = np.random.default_rng(100 + u % units); sc = 1 + q.uniform(-.018, .018); K = [((6 - a if u % 2 else a) * sc + q.normal(0, .045) + u * 8 + 1, b * sc + q.normal(0, .045)) for a, b in key]; m = (X > u * 8 - 1) & (X < u * 8 + 9); xs, ys = x[m], y[m]; d = np.full(xs.shape, 9.)
        for i in range(7): d = np.minimum(d, seg_dist(xs, ys, K[i], K[i + 1]) - .47 * (1 + q.normal(0, .035)))
        D[m] = np.minimum(D[m], d)
    for yy, w in ((-1.72, .24), (7.72, .30)): D = np.minimum(D, np.abs(y + .03 * nz.n2(X * .25, Y * 0 + yy, (per // 4, 64)) - yy) - w * (1 + .22 * nz.n2(X * .5, Y * 0 + 3 + yy, (per // 2, 64))))
    A_ = sstep(.055, -.055, D); pool = .80 + .20 * np.exp(-np.maximum(-D, 0) / .10) + .16 * nz.fbm2(X, Y, 3, per=(per, 64)); return np.clip(A_ * pool, 0, 1).astype(np.float32)


def paint_seigaiha(R=256):
    """Wave scales: tile of 8R x 4R, white slip density 0..1. Lower rows overlap upper ones."""
    W, H = 8 * R, 4 * R; X, Y = np.meshgrid((np.arange(W) + .5) / R, 4 - (np.arange(H) + .5) / R); nz = Noise(8); wx = .022 * nz.fbm2(X * 1.5, Y * 1.5, 3, per=(12, 6)); wy = .022 * nz.fbm2(X * 1.5, Y * 1.5 + 3, 3, per=(12, 6)); x, y = X + wx, Y + wy; out = np.zeros(X.shape); done = np.zeros(X.shape, bool)
    for j in range(-3, 10):                                         # front (low) to back (high)
        cy = j * .5; ox = (j % 2) * 1.
        for i in range(-1, 5):
            cx = 2 * i + ox; q = np.random.default_rng(1000 + (j % 8) * 16 + i % 4); d = np.hypot(x - cx, y - cy); m = (d < 1) & ~done
            if not m.any(): continue
            dm = d[m]; th = np.arctan2(x[m] - cx, y[m] - cy); v = np.zeros(dm.shape); rough = nz.n2(np.cos(th) * 3 + i * 3.1, np.sin(th) * 3 + j * 1.7)
            for k, (f, w) in enumerate(((.945, .046), (.715, .036), (.50, .033), (.295, .030))):
                f = f + q.normal(0, .008); w = w * (1 + q.normal(0, .10) + .30 * rough); a = 1 - sstep(w * .72, w * 1.12, np.abs(dm - f + .008 * np.sin(th * 3 + k))); load = .84 + .20 * np.cos(th * 1.3 + q.uniform(-.8, .8)) + .16 * rough; v = np.maximum(v, a * load)
            v = np.maximum(v, .085 * sstep(1., .2, dm)); out[m] = v; done |= m
    grain = 1 + .16 * nz.fbm2(X * 10, Y * 10, 3, per=(80, 40)); return np.clip(out * grain, 0, 1).astype(np.float32)


def paint_mon(n=512):
    """The hidden crest: a little frog face in a ring. Returns (white line density, inside-of-disc mask)."""
    g = (np.arange(n) + .5) / n * 2 - 1; X, Y = np.meshgrid(g * 1.05, -g * 1.05); nz = Noise(3); x = X + .012 * nz.fbm2(X * 3, Y * 3, 3); y = Y + .012 * nz.fbm2(X * 3 + 9, Y * 3, 3); ell = lambda cx, cy, a, b: (np.hypot((x - cx) / a, (y - cy) / b) - 1) * min(a, b); line = lambda d, w: 1 - sstep(w * .8, w * 1.2, np.abs(d)); R_ = np.hypot(x, y)
    head = ell(0, -.16, .64, .44); eL, eR = ell(-.36, .27, .235, .235), ell(.36, .27, .235, .235); u = np.minimum(np.minimum(head, eL), eR); ink = np.maximum(line(R_ - .92, .035), line(u, .034))
    for sx in (-1, 1): ink = np.maximum(ink, 1 - sstep(.8, 1.2, np.hypot((x - .36 * sx) / .125, (y - .27) / .05))); ink = np.maximum(ink, 1 - sstep(.8, 1.2, np.hypot((x - .07 * sx) / .022, (y - .02) / .016)))
    mouth = np.abs(y - (-.27 + .25 * (np.abs(x) / .5) ** 2.2)); ink = np.maximum(ink, (1 - sstep(.020, .034, mouth)) * (np.abs(x) < .47)); return np.stack([ink * (.88 + .12 * nz.fbm2(X * 6, Y * 6, 2)), 1 - sstep(.955, .975, R_)], -1).astype(np.float32)


def paint_naruto(n=1024, half=2.45, seed=4, turns=2.05):
    """Signed distance (cm) to the pink swirl, + = inside the dye. Encoded .5 + d/.6."""
    nz = Noise(seed); g = (np.arange(n) + .5) / n * 2 - 1; X, Y = np.meshgrid(g * half, -g * half); x = X + .045 * nz.fbm2(X * .7, Y * .7, 2); y = Y + .045 * nz.fbm2(X * .7 + 7, Y * .7, 2); t = np.linspace(0, 1, 900); th = 2 * np.pi * turns * t + .9; r = .09 + 1.58 * t ** .95 + .030 * np.sin(th * 2.3); w = .175 * (1 + .13 * np.sin(th * 1.7 + 1)) * np.minimum(1, (1 - t) / .05 + .02) ** .5 * lerp(1.15, 1., np.minimum(t / .1, 1))
    from scipy.spatial import cKDTree
    d, i = cKDTree(np.column_stack([r * np.cos(th), r * np.sin(th)])).query(np.column_stack([x.ravel(), y.ravel()]), workers=-1); D = (w[i] - d).reshape(X.shape) + .012 * nz.fbm2(X * 7, Y * 7, 3); return np.clip(.5 + D / .6, 0, 1).astype(np.float32)


def paint_chashu(seed, n=1024, half=2.80):
    """Rolled belly slice. Returns albedo (n,n,3 linear), height (n,n), fat mask (n,n).
    The strip runs along L (arc length) and q (depth, cm): lean | thin fat, often pinched out | lean | thick fat, then the next turn. All detail follows the strip, so there is no seam."""
    nz, n2 = Noise(seed), Noise(seed + 50); g = (np.arange(n) + .5) / n * 2 - 1; X, Y = np.meshgrid(g * half, -g * half); q_ = np.random.default_rng(seed); wx = X + .30 * nz.fbm2(X * .5, Y * .5, 2) + .055 * nz.fbm2(X * 1.9, Y * 1.9, 3); wy = Y + .30 * nz.fbm2(X * .5 + 5, Y * .5 + 2, 2) + .055 * nz.fbm2(X * 1.9 + 7, Y * 1.9, 3)
    cx, cy = q_.uniform(-.15, .15, 2); r = np.hypot(wx - cx, (wy - cy) * 1.08); th = np.arctan2(wy - cy, wx - cx); pitch = q_.uniform(1.30, 1.45); p = r / pitch - th / (2 * np.pi) + q_.random(); k = np.floor(p); f = p - k; phi = th + 2 * np.pi * k; L = pitch * phi * np.abs(phi) / (4 * np.pi) + phi * .3; q = f * pitch; w1 = lambda s, o, oc=3: nz.fbm2(L * s, 0 * L + o, oc)
    rag = .050 * nz.fbm2(X * 2.6, Y * 2.6, 4) + .020 * n2.fbm2(X * 9, Y * 9, 2); fq = f + rag; a1 = .30 + .13 * w1(.55, 3); a2 = a1 + np.maximum(.075 + .20 * w1(.75, 9), 0); a3 = np.maximum(.70 + .16 * w1(.42, 21), a2 + .08); soft = .010 + .030 * sstep(-.3, .5, n2.fbm2(X * 1.3, Y * 1.3, 2)); band = lambda lo, hi: sstep(lo - soft, lo + soft, fq) * (1 - sstep(hi - soft, hi + soft, fq)); fat = np.maximum(band(a1, a2), sstep(a3 - soft, a3 + soft, fq)); fat = np.maximum(fat, 1 - sstep(0, .030 + .03 * w1(.8, 33), f))
    # marbling: thin seams of fat that follow the fibres
    m1 = 1 - np.abs(nz.fbm2(L * .75 + 5, q * 4.6 + 1.2 * nz.fbm2(X * 1.3, Y * 1.3, 2), 3)) * 9; m2 = 1 - np.abs(n2.fbm2(L * 1.5, q * 8.5 + .8 * nz.fbm2(X * 2, Y * 2, 2), 3)) * 13; marb = np.clip(np.maximum(m1 * sstep(-.05, .30, nz.fbm2(X * .9, Y * .9 + 4, 2)), .8 * m2 * sstep(.0, .35, n2.fbm2(X * 1.1, Y * 1.1, 2))), 0, 1); core = sstep(.34, .10, r); fat = np.clip(fat * (1 - .7 * core), 0, 1)
    # lean: bundles of fibres cut across, each with its own tone, thin pale walls between them
    F1, F2, H = worley2(L * 1.9 + .55 * nz.fbm2(X * 2, Y * 2, 2), q * 7.5 + .55 * n2.fbm2(X * 2, Y * 2, 2), seed); wall = 1 - sstep(.02, .16, F2 - F1); G1, G2, H2 = worley2(L * 6.5 + .5 * nz.fbm2(X * 5, Y * 5, 2), q * 19, seed + 9); streak = nz.fbm2(L * 1.3, q * 15 + 1.0 * nz.fbm2(X * 1.6, Y * 1.6, 2), 4, .6); grain = n2.fbm2(L * 11, q * 30, 3, .6); tone = nz.fbm2(X * .75 + 3, Y * .75, 3)
    v = np.clip(.50 + .26 * (H - .5) + .16 * (H2 - .5) + .38 * streak + .20 * grain + .50 * tone, 0, 1); meat = mixc(mixc((.205, .076, .033), (.415, .194, .096), sstep(0, .55, v)), (.620, .360, .212), sstep(.52, 1., v)); meat = mixc(meat, (.70, .48, .335), .34 * wall * sstep(-.25, .35, n2.fbm2(X * 1.7, Y * 1.7, 2))); pink = sstep(2.1, .7, r) * sstep(-.35, .35, n2.fbm2(X * .6, Y * .6, 2)); meat = meat * (1 + pink[..., None] * np.array([.07, -.03, .02])); meat = mixc(meat, (.80, .59, .42), .75 * marb)
    # fat: creamy, slightly translucent, faint membranes and stained creases
    c = np.clip(.55 + .60 * nz.fbm2(X * 1.6, Y * 1.6, 3) + .20 * n2.fbm2(X * 7, Y * 7, 3), 0, 1); mem = np.clip(1 - np.abs(nz.fbm2(L * .6 + 11, q * 6 + 3, 3)) * 8, 0, 1); fatc = mixc((.76, .545, .360), (.90, .755, .580), c); fatc = mixc(fatc, (.80, .56, .36), .30 * mem)
    gap = (1 - sstep(.0, .020 + .012 * w1(1.4, 40), np.minimum(f, 1 - f) * pitch)) * sstep(.02, .30, w1(.55, 52)) * (1 - core); C_ = meat * (1 - fat[..., None]) + fatc * fat[..., None]; C_ = C_ * (1 - .72 * gap)[..., None]
    h = .50 + .17 * (fat - .5) + (1 - fat) * (.13 * streak + .10 * grain + .12 * (H - .5) - .030 * wall + .07 * marb) + .10 * tone + fat * (.03 * mem + .05 * nz.fbm2(X * 3.4, Y * 3.4, 3)) - .34 * gap; return C_.astype(np.float32), np.clip(h, 0, 1).astype(np.float32), fat.astype(np.float32)


def paint_nori(n=1024):
    """Laver sheet: (thickness 0..1, fine fibre height 0..1)."""
    nz = Noise(21); X, Y = np.meshgrid((np.arange(n) + .5) / n * 6, (np.arange(n) + .5) / n * 6); X, Y = X * 1.7, Y * 1.7; wx, wy = X + .25 * nz.fbm2(X * 1.5, Y * 1.5, 3), Y + .25 * nz.fbm2(X * 1.5 + 4, Y * 1.5, 3); F1, F2, H = worley2(wx * 5, wy * 5, 3); G1, G2, H2 = worley2(wx * 13, wy * 13, 4); a = nz.fbm2(wx * 2.2, wy * 3.0, 5, .6); veins = 1 - sstep(.0, .13, F2 - F1); v2 = 1 - sstep(0, .16, G2 - G1)
    fib = np.zeros((n, n)); r = np.random.default_rng(5)
    for k in range(5): ang = r.uniform(0, np.pi); c, s = np.cos(ang), np.sin(ang); u, v = wx * c + wy * s, -wx * s + wy * c; fib = np.maximum(fib, sstep(.42, .75, nz.fbm2(u * 1.7 + k * 9, v * 17, 2)))
    t = np.clip(.54 + .60 * a + .10 * veins + .07 * v2 + .26 * fib + .12 * (H - .5) + .22 * nz.fbm2(X * 7, Y * 7, 3), 0, 1); return np.stack([t, np.clip(.4 + .30 * veins + .22 * fib + .25 * v2 + .25 * nz.fbm2(X * 16, Y * 16, 2), 0, 1)], -1).astype(np.float32)


EGG_YOLK = (.16, .03)                                                  # centre of the yolk on the cut face


def paint_egg(n=1024, half=2.15, seed=60):
    """The cut face of an ajitama in egg space (radius 1 = edge of the yolk, 2 = rim of the white), half float.
    R how set the yolk is, G relief, B signed distance to the yolk's edge, A soy stain (+) or yolk dragged over the white by the wire (-)."""
    nz, n2 = Noise(seed), Noise(seed + 1); q_ = np.random.default_rng(seed); g = (np.arange(n) + .5) / n * 2 - 1; X, Y = np.meshgrid(g * half, -g * half); r = np.hypot(X, Y); th = np.arctan2(Y, X); c, s = np.cos(th), np.sin(th); a = math.radians(28); U = X * math.cos(a) + Y * math.sin(a); W = -X * math.sin(a) + Y * math.cos(a) + .05 * U * U
    b = r - 1 + .016 * nz.fbm2(c * 2.2, s * 2.2, 3) + .007 * n2.fbm2(X * 7, Y * 7, 2)
    # yolk: a liquid heart off centre, gel, a thin set ring under the white
    wx = X + .26 * nz.fbm2(X * .9, Y * .9, 3); wy = Y + .26 * nz.fbm2(X * .9 + 7, Y * .9, 3); q = np.hypot(wx - .10, wy + .07); F1, F2, H = worley2(X * 6 + .6 * nz.fbm2(X * 4, Y * 4, 2), Y * 6 + .6 * n2.fbm2(X * 4, Y * 4, 2), seed); band = sstep(.45, .85, r) * (1 - sstep(.93, 1., r)); soft = sstep(.05, 1.10, q + .10 * nz.fbm2(X * 2.6, Y * 2.6, 4)); ring = sstep(.79 + .13 * nz.n2(c * 1.7 + 4, s * 1.7) + .03 * n2.fbm2(X * 6, Y * 6, 2), .975, r); st = np.maximum(.78 * soft + .07 * band * (H - .5) + .05 * band * (sstep(.02, .22, F2 - F1) - .6), ring)
    # relief: lumpy gel, wire marks across everything, pores
    drag = n2.fbm2(U * .8, W * 9, 3); fine = n2.fbm2(U * 2., W * 34, 2); iny = sstep(.01, -.05, b); gel = .42 * nz.fbm2(X * 1.8 + 2, Y * 1.8, 2) + .13 * n2.fbm2(X * 5, Y * 5, 2); h = iny * (gel * (1 - .7 * ring) + .06 * drag + .008 * fine + .05 * ring * n2.fbm2(X * 9, Y * 9, 2)) + (1 - iny) * (.060 * drag + .006 * fine + .10 * nz.fbm2(X * 1.3, Y * 1.3 + 9, 2))
    pit = np.zeros_like(X)
    for _ in range(46): R, t, e = q_.uniform(1.04, 1.95), q_.uniform(0, 2 * np.pi), q_.uniform(.006, .017); d = np.hypot(X - R * np.cos(t), Y - R * np.sin(t)); pit = np.maximum(pit, sstep(e, .3 * e, d))
    out = np.maximum(b, 0); reach = .05 + .42 * np.maximum(n2.fbm2(W * 2.6 + 3, U * .25, 2) + .10, 0) * sstep(-.2, .7, U) + .10 * np.maximum(nz.fbm2(W * 4., U * .3 + 5, 2), 0); sm = np.exp(-out / reach) * sstep(-.30, .45, n2.fbm2(U * .9 + 8, W * 12, 3)) * (1 - iny); smear = np.clip(.46 * sm, 0, 1)
    w = .17 * (1 + .45 * nz.n2(c * 1.5 + 3, s * 1.5) + .22 * nz.n2(c * 5, s * 5)); t = np.maximum(2 - r, 0) / w; stain = np.exp(-1.35 * t ** 1.15) * (1 + .30 * n2.fbm2(X * 5, Y * 5, 3) * np.minimum(t, 1)) + .10 * np.exp(-.42 * t) * sstep(-.1, .5, nz.fbm2(X * 2.2, Y * 2.2 + 5, 3))
    return np.stack([np.clip(st, 0, 1), h - .10 * pit, np.clip(b, -.5, .5), np.where(r > 1.45, np.clip(stain, 0, 1.2), 0) - smear * (r < 1.7)], -1).astype(np.float16)


def paint_grain(n=1024):
    """One tileable texture that stands in for procedural noise in every shader: a lookup costs a fraction of five octaves of Perlin under a bump node.
    Mean .5, deviation .13. Cells per tile: R 4, G 16, B 48. A = scattered pores."""
    g = (np.arange(n) + .5) / n; X, Y = np.meshgrid(g, g); r = np.random.default_rng(90); out = []
    for c, octv, gain in ((4, 6, .5), (16, 5, .55), (48, 3, .6)):
        f = 0.
        for o in range(octv): k = c * 2 ** o; f = f + gain ** o * Noise(int(r.integers(1 << 30))).n2(X * k + r.uniform(0, 9), Y * k + r.uniform(0, 9), (k, k))
        out.append(np.clip(.5 + .13 * (f - f.mean()) / f.std(), 0, 1))
    D = np.zeros((n, n)); per = lambda d: np.abs((d + .5) % 1 - .5)
    for x, y, R, a in np.column_stack([r.random((150, 2)), .0022 + .0050 * r.random(150) ** 2.5, r.uniform(.4, 1, 150)]): d = np.hypot(per(X - x), per(Y - y)); D = np.maximum(D, a * sstep(R, .3 * R, d))
    return np.stack(out + [D], -1).astype(np.float16)


def paint_wave(n=512):
    """Tileable calm liquid: R,G = dh/du, dh/dv with unit RMS, B = slow clouds 0..1. Spectral, so the slopes are exact and smooth."""
    r = np.random.default_rng(12); k = np.fft.fftfreq(n, 1 / n); KU, KV = np.meshgrid(k, k); K = np.hypot(KU, KV); f = lambda amp: np.fft.fft2(r.normal(size=(n, n))) * amp(np.maximum(K, .5)); H = f(lambda q: q ** -2.1 * (q > 1.5) * np.exp(-(q / 22) ** 2)); sl = [np.fft.ifft2(2j * np.pi * q * H).real for q in (KU, KV)]; m = math.sqrt((sl[0] ** 2 + sl[1] ** 2).mean() / 2); c = np.fft.ifft2(f(lambda q: q ** -1.7 * (K > .5) * np.exp(-(q / 40) ** 2))).real
    return np.stack([sl[0] / m, sl[1] / m, np.clip(.5 + .16 * (c - c.mean()) / c.std(), 0, 1)], -1)[::-1].astype(np.float16)          # row 0 = v 1


def solve_textures():
    t = time.time(); u8 = lambda a: np.clip(np.asarray(a) * 255 + .5, 0, 255).astype(np.uint8); d = dict(raimon=u8(paint_raimon()), seigaiha=u8(paint_seigaiha()), mon=u8(paint_mon()), naruto=u8(paint_naruto()), naruto2=u8(paint_naruto(seed=9, turns=1.9)), nori=u8(paint_nori()), grain=paint_grain(), wave=paint_wave(), egg=paint_egg())
    for k in (1, 2, 3): c, h, _ = paint_chashu(30 + k); d[f'chashu{k}'] = u8(np.concatenate([np.clip(c, 0, 1) ** (1 / 2.2), h[..., None]], -1))
    print(f'  textures painted in {time.time() - t:.1f}s', flush=True); return d


NOODLE_DEPS = ('noodle_guides', 'solve_noodles', 'colliders', 'nest_height', 'bowl_profile')
TEX_DEPS = ('solve_textures', 'paint_raimon', 'paint_seigaiha', 'paint_mon', 'paint_naruto', 'paint_chashu', 'paint_nori', 'paint_grain', 'paint_wave', 'paint_egg', 'seg_dist', 'worley2', 'Noise')


def cache_npz(name, fn, *deps):
    """Memoise a dict of arrays on a hash of its inputs."""
    os.makedirs(CACHE, exist_ok=True); p = os.path.join(CACHE, name + '.npz')
    if os.path.exists(p):
        with np.load(p) as z:
            if str(z['key']) == '|'.join(map(str, deps)): return {k: z[k] for k in z.files}
    d = fn(); np.savez_compressed(p, key='|'.join(map(str, deps)), **d); return d


def src_hash(*names, layout=True):
    """Hash of the source text of the named top-level functions, so an edit invalidates only what it touches."""
    import re
    t = open(os.path.abspath(__file__)).read(); h = hashlib.md5()
    for n in names: m = re.search(rf'^(def|class) {n}\b.*?(?=^\S)', t, re.S | re.M); h.update(m.group(0).encode() if m else n.encode())
    if layout: h.update(repr(LAY).encode())
    return h.hexdigest()[:12]


def precompute():
    cache_npz('noodles', solve_noodles, src_hash(*NOODLE_DEPS)); cache_npz('textures', solve_textures, src_hash(*TEX_DEPS, layout=False))



# =====================================================================================================================
# 4  geometry (Blender)
# =====================================================================================================================
def join(parts):
    """Fast merge of [(V, F(m,4) int array, attrs dict)] with equal attribute keys."""
    Vs, Fs, A, o = [], [], {}, 0
    for V, F, at in parts:
        Vs.append(V); Fs.append(np.asarray(F) + o); o += len(V)
        for k, x in at.items(): A.setdefault(k, []).append(np.broadcast_to(np.asarray(x, np.float32), (len(V),) + np.shape(x)[1:] if np.ndim(x) else (len(V),)))
    return np.concatenate(Vs), np.concatenate(Fs), {k: np.concatenate(x) for k, x in A.items()}


def outward(V, F, up=False):
    """Fix the winding: closed bodies face out (signed volume), open skins (up=True) face +Z. Fresnel and refraction depend on it."""
    F = np.asarray(F); a, b, c, d = (np.asarray(V)[F[:, i]] for i in range(4)); n = np.cross(c - a, d - b); s = n[:, 2].sum() if up else (n * (a + b + c + d - 4 * np.mean(V, 0))).sum(); return F if s > 0 else F[:, ::-1]


def grid_faces(n, m, wrap=True, flip=False):
    """Quads of an n x m vertex grid (rows, columns); columns wrap."""
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if wrap else m - 1), indexing='ij'); k = (j + 1) % m; F = np.stack([i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j], -1).reshape(-1, 4); return F[:, ::-1] if flip else F


def section(w, h, sides, soft=.36):
    """Cut-noodle profile: a rectangle with rounded corners, sides / 4 points per corner. Returns X, Y and the unit circle position of each point."""
    rc = soft * min(w, h); q = np.linspace(0, np.pi / 2, sides // 4); X, Y = [], []
    for j, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))): a = q + j * np.pi / 2; X.append(sx * (w / 2 - rc) + rc * np.cos(a)); Y.append(sy * (h / 2 - rc) + rc * np.sin(a))
    X, Y = np.concatenate(X), np.concatenate(Y); r = np.hypot(X / w, Y / h); return X, Y, X / w / r, Y / h / r


def rod(P, w, h, sides=12, twist=None):
    """One noodle: soft-cornered rectangle w x h swept along P, closed by tapering rows. Returns V, F and the shader coordinates (s along in cm, ca/sa around)."""
    n = len(P); T = nrm(np.gradient(P, axis=0)); u = np.array([0, 0, 1.]) if abs(T[0][2]) < .9 else np.array([1., 0, 0]); U = np.empty_like(P)
    for i in range(n): u = u - T[i] * (u @ T[i]); u = u / (math.sqrt(u @ u) + 1e-12); U[i] = u
    W = np.cross(T, U)
    if twist is not None: c, s = np.cos(twist)[:, None], np.sin(twist)[:, None]; U, W = U * c + W * s, W * c - U * s
    X, Y, ca, sa = section(w, h, sides); k = np.ones(n); k[0] = k[-1] = .02; k[1] = k[-2] = .80; P = P.copy(); P[0] = P[1] - T[1] * .02; P[-1] = P[-2] + T[-2] * .02
    V = P[:, None] + W[:, None] * (X[None] * k[:, None])[..., None] + U[:, None] * (Y[None] * k[:, None])[..., None]; sl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); return V.reshape(-1, 3), grid_faces(n, sides, flip=True), dict(s=np.repeat(sl, sides).astype(np.float32), ca=np.tile(ca, n).astype(np.float32), sa=np.tile(sa, n).astype(np.float32))


def noodle_mesh(paths, seed=3, w=.170, h=.146, sides=12, ds=.13):
    r = np.random.default_rng(seed); out = []
    for i, P in enumerate(paths):
        P = spline(P, ds=ds); n = len(P); k = r.uniform(.93, 1.07); tw = r.uniform(0, np.pi) + np.cumsum(r.normal(0, 1) * .10 + .06 * np.interp(np.arange(n), np.arange(0, n + 20, 12), r.normal(size=len(np.arange(0, n + 20, 12)))))
        V, F, A = rod(P, w * k, h * k, sides, twist=tw); out.append((V, F, dict(nid=float(r.random()), **A)))
    return join(out)


def off_the_eggs(P):
    """False for a strand that came to rest across the cut face of an egg."""
    for k in ('EGG_A', 'EGG_B'):
        e = LAY[k]; q = (P - np.array(e['c'])) @ frame(e['n'], e['x'])
        if ((np.hypot(q[:, 0] / e['a'], q[:, 1] / e['b']) < .78) & (q[:, 2] > -.1) & (q[:, 2] < 1.1) & (P[:, 2] > BROTH_Z)).any(): return False
    return True


def make_noodles(co, mats):
    d = cache_npz('noodles', None, src_hash(*NOODLE_DEPS)); o = d['off']; P = [d['P'][o[i]:o[i + 1]].astype(float) for i in range(len(o) - 1)]; k = d['kind']; out = []
    for name, sel, sides, ds in (('NOODLES', k == 0, 12, .13), ('NOODLE_BED', k > 0, 8, .17)): V, F, A = noodle_mesh([p for p, q in zip(P, sel) if q and off_the_eggs(p)], sides=sides, ds=ds); out.append(C.mesh_obj(name, V, F, co, mats['noodle'], attrs=A))
    return out


def make_broth(co, mats, nr=84, ns=512, R=9.62):
    r = np.linspace(0, R, nr + 1)[1:]; a = np.linspace(0, 2 * np.pi, ns, endpoint=False); V = np.stack([r[:, None] * np.cos(a), r[:, None] * np.sin(a), np.full((nr, ns), BROTH_Z)], -1).reshape(-1, 3); V = np.vstack([[0, 0, BROTH_Z], V]); F = grid_faces(nr, ns, flip=True) + 1; hub = [(0, 1 + j, 1 + (j + 1) % ns) for j in range(ns)]
    return C.mesh_obj('BROTH', V, [tuple(f) for f in F.tolist()] + hub, co, mats['broth'])


def place(ob, c, F, S=None):
    from mathutils import Matrix
    M = np.eye(4); M[:3, :3] = F; M[:3, 3] = c; ob.matrix_world = Matrix(M.tolist()); return ob


def set_loop_uv(ob, name, U, V):
    """Per-loop UVs for a wrapped grid made by grid_faces(flip=True): U (segs+1,) per column, V (rows,) per row. No seam artefacts."""
    me = ob.data; n, m = len(V), len(U) - 1; i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing='ij'); u = np.stack([U[j], U[j + 1], U[j + 1], U[j]], -1); v = np.stack([V[i], V[i], V[i + 1], V[i + 1]], -1); u, v = u[..., ::-1], v[..., ::-1]; l = me.uv_layers.new(name=name); l.uv.foreach_set('vector', np.stack([u, v], -1).astype(np.float32).ravel())


BAND = dict(n=88, lo=.13, cell=.0915)                              # raimon: keys around, start above the waterline (cm of wall), cell size
WAVE = dict(n=34, top=6.28)                                        # seigaiha: scales around, z of the uppermost wave row centre
MON = dict(ang=-90., z=5.95, r=.74)


def bowl_marks():
    """Landmarks on the profile, as arc length S (cm): waterline, lip, conformal coordinate for the waves."""
    P, Z = bowl_profile(); S = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); ins = Z == 0; lip = np.nonzero(Z == 1)[0]; out = np.nonzero(Z == 2)[0]; Sw = np.interp(BROTH_Z, P[ins, 1], S[ins]); ang = np.degrees(np.arctan2(P[:, 1] - (RIM_Z - LIP_R), P[:, 0] - RIM_R)); ang = np.where(ang < -150, ang + 360, ang)
    con = np.zeros(len(P)); con[1:] = np.cumsum(np.diff(S) / np.maximum(.5 * (P[1:, 0] + P[:-1, 0]), .3)); zo = P[out, 1]; at = lambda z: np.interp(-z, -zo, con[out]); return P, Z, S, dict(Sw=Sw, Slip0=S[lip[0]], Slip1=S[lip[-1]], Sout=S[out[-1]], ang=ang, con=con, con_wave=at(WAVE['top']), con_mon=at(MON['z']))


def make_bowl(co, mats, segs=320):
    P, Z, S, K = bowl_marks(); n = len(P); a = np.linspace(0, 2 * np.pi, segs, endpoint=False); nz = Noise(77); A_, I = np.meshgrid(a, np.arange(n)); R = np.repeat(P[:, :1], segs, 1); H = np.repeat(P[:, 1:], segs, 1)
    # hand-thrown wobble: throwing rings + slow drift, fading to nothing at the lip, the waterline and the foot so the dimensions in core.py hold
    keep = sstep(.0, 1.6, S[-1] - S) * sstep(0, 1.2, np.abs(S - K['Sw'])) * np.where(Z == 1, 0, 1) * sstep(.0, .9, np.minimum(np.abs(S - K['Slip0']), np.abs(S - K['Slip1']))); wob = .030 * nz.n2(np.cos(A_) * 1.2 + 9, np.sin(A_) * 1.2 + S[:, None] * .15) + .010 * np.sin(S[:, None] * 5.2 + 1.3 * nz.n2(np.cos(A_) * 2, np.sin(A_) * 2) + A_); R = R + wob * keep[:, None]
    V = np.stack([R * np.cos(a), R * np.sin(a), H], -1).reshape(-1, 3); rep = lambda x: np.repeat(np.asarray(x, np.float32), segs); ob = C.mesh_obj('BOWL', V, grid_faces(n, segs, flip=True), co, mats['bowl'], attrs=dict(S=rep(S), lip=rep(np.where(Z == 1, K['ang'], np.where(Z == 0, 300, -300)))))
    t = np.arange(segs + 1) / segs; set_loop_uv(ob, 'UVMap', t, S); set_loop_uv(ob, 'glaze', t * 6, K['con'] * 6 / (2 * np.pi)); set_loop_uv(ob, 'raimon', t * BAND['n'] / 8, (S - K['Sw'] - BAND['lo']) / (11 * BAND['cell']))
    R_ = np.pi / WAVE['n']; set_loop_uv(ob, 'wave', t * WAVE['n'] / 4, 1 - (K['con'] - K['con_wave']) / (4 * R_)); w = MON['r'] / 9.75; set_loop_uv(ob, 'mon', (t * 2 * np.pi - math.radians(MON['ang'] % 360)) / (2 * w) + .5, .5 - (K['con'] - K['con_mon']) / (2 * w)); return ob


def naruto_mesh(R, H, lobes=17, depth=.17, dome=.07, seed=1):
    """Fluted fish-cake slice, local origin at its middle, top centre at +H/2."""
    nz = Noise(seed); m = lobes * 18; th = np.linspace(0, 2 * np.pi, m, endpoint=False); c, s = np.cos(th), np.sin(th); lob = np.abs(np.sin(lobes * (th + .035 * nz.n2(c * 1.7, s * 1.7)) / 2)); F = R * (1 + .012 * nz.n2(c + 5, s)) - depth * (1 - lob ** .70) * (1 + .22 * nz.n2(c * 2.5, s * 2.5)); e = .10; q = np.linspace(0, np.pi / 2, 8)
    ins = [np.linspace(R, e * 1.6, 40), e * 1.6 + 0 * q[:1], e * (1 - np.sin(q)), np.full(5, 0.), e * (1 - np.cos(q[1:])), np.linspace(.35, R, 7)]; zz = [np.zeros(40), 0 * q[:1] - .002, -e * (1 - np.cos(q)), -np.linspace(e, H - e, 7)[1:-1], -(H - e) - e * np.sin(q[1:]), np.full(7, -H)]; ins, zz = np.concatenate(ins)[:, None], np.concatenate(zz)[:, None]
    rad = np.maximum((R - ins) + (F[None] - R) * np.exp(-ins / .50), 0) * (1 + .010 * np.sin(np.clip(-zz / H, 0, 1) * np.pi)); x, y = rad * c, rad * s; k = np.clip(1 + zz / H, 0, 1); z = zz + k * (-dome * (rad / R) ** 2.8 + .013 * nz.fbm2(x * .8, y * .8, 3) + .004 * nz.fbm2(x * 4, y * 4, 2)) + H / 2; V = np.stack([x, y, z], -1); return V.reshape(-1, 3), grid_faces(len(ins), m, flip=True), dict(side=np.repeat(sstep(.12, .0, ins[:, 0]), m))


def film_ring(F, th, z=0., h=.045, w=.16, inner=.05, sign=1):
    """Meniscus: thin sheet climbing onto a body whose outline is F(th). Local xy, z=0 at the still broth level. The skirt below the surface shows only when the body is lifted: broth pulled up with it."""
    q = np.array([-inner, 0, .012, .03, .055, .09, w, w * 1.25, w * 1.38])[:, None]; hh = np.array([h * 1.05, h, h * .72, h * .44, h * .22, h * .07, -.006, -.045, -.16])[:, None]; r = F[None] + sign * q; return np.stack([r * np.cos(th), r * np.sin(th), np.broadcast_to(hh + z, r.shape)], -1).reshape(-1, 3), grid_faces(len(q), len(th), flip=sign > 0)


def make_pads(co, mats):
    V, F, A = naruto_mesh(PAD_R, PAD_H, seed=1); V = V - (0, 0, PAD_H / 2); pad = C.mesh_obj('PAD', V, F, co, mats['naruto'], attrs=A); pad.location = (*PAD_XY, PAD_TOP);      # origin = centre of the TOP face: shots pose it with (*C.PAD_POS, C.PAD_TOP)
    m = 17 * 18; n0 = 40 + 1 + 8 + 2; ring = V.reshape(-1, m, 3)[n0]; th = np.arctan2(ring[:, 1], ring[:, 0]); th = np.unwrap(th)
    V2, F2 = film_ring(np.hypot(ring[:, 0], ring[:, 1]), th, z=BROTH_Z - PAD_TOP); men = C.mesh_obj('PAD_MENISCUS', V2, F2, co, mats['film']); C.parent(men, pad)
    r = np.random.default_rng(3); beads = []; done = []
    while len(beads) < 38:
        a, q, R = r.uniform(0, 6.28), r.uniform(1.30, 2.12), .012 + .052 * r.random() ** 2.6; x, y = q * math.cos(a), q * math.sin(a)
        if any(math.hypot(x - u, y - v) < R + w + .02 for u, v, w in done): continue
        done.append((x, y, R)); B, Q, At = droplet((x, y), [(0, 0, R)], R, r); ring_z = V.reshape(-1, m, 3); near = ring_z[:40].reshape(-1, 3); near = near[np.hypot(near[:, 0] - x, near[:, 1] - y).argsort()[:4], 2].mean(); B = B - (0, 0, BROTH_Z); B[:, 2] = B[:, 2] * 1.5 + near + .001; beads.append((B, Q, {**At, 'tone': .15}))
    dew = C.mesh_obj('PAD_DEW', *join(beads)[:2], co, mats['dew'], attrs=join(beads)[2]); C.parent(dew, pad)
    e = LAY['NARUTO_2']; V, F, A = naruto_mesh(e['r'], e['h'], lobes=16, depth=.15, dome=.05, seed=6); T = frame(e['n'], e['x']); return pad, place(C.mesh_obj('NARUTO_2', V, F, co, mats['naruto2'], attrs=A), np.array(e['c']) - T[:, 2] * e['h'] / 2, T)


def make_egg(name, co, mats, seed=0, ooze=0.):
    """Half an ajitama. Row coordinate s: 0 yolk centre, 1 yolk edge, 2 rim of the white, 3 outer pole."""
    e = LAY[name]; a, b = e['a'], e['b']; nz = Noise(40 + seed); m = 224; th = np.linspace(0, 2 * np.pi, m, endpoint=False); c, s = np.cos(th), np.sin(th); T = frame(e['n'], e['x']); yc = np.array(EGG_YOLK); down = math.atan2(-T[2, 1], -T[2, 0])
    Y = 1.17 * (1 + .022 * nz.n2(c * 1.2, s * 1.2) + .010 * nz.n2(c * 4, s * 4)); tongue = np.exp(-(((th - down - .35 + np.pi) % (2 * np.pi) - np.pi) / .17) ** 2) * ooze; Yr = Y + tongue * .52; lo, hi = np.zeros(m), np.full(m, 4.)
    for _ in range(40): t = (lo + hi) / 2; x, y = yc[0] + t * c, yc[1] + t * s; ins = (x / a) ** 2 + (y / (b * (1 - .10 * x / a))) ** 2 < 1; lo, hi = np.where(ins, t, lo), np.where(ins, hi, t)
    E = lo; rows, S = [], []; add = lambda x, y, z, v: (rows.append(np.stack([x, y, np.broadcast_to(z, x.shape)], -1)), S.append(np.full(m, v)))
    for u in np.concatenate([np.linspace(0, .9, 24), np.linspace(.92, 1, 8)]):
        r = u * Yr; x, y = yc[0] + r * c, yc[1] + r * s; lip = np.clip(1 - u, 0, 1); z = .066 * (1 - u ** 2) ** .6 - .012 + .016 * nz.fbm2(x * 1.5, y * 1.5, 3) * sstep(0, .2, lip) + tongue * .05 * sstep(.6, .95, u) * (1 - sstep(.97, 1., u)); add(x, y, z, u)
    for u in np.concatenate([np.linspace(0, .06, 5)[1:], np.linspace(.09, .955, 22)]):
        r = lerp(Yr, E, u); x, y = yc[0] + r * c, yc[1] + r * s; add(x, y, -.030 * np.exp(-((r - Yr) / .035)) * (1 - tongue) + .016 * nz.fbm2(x * .9 + 5, y * .9, 3) + .004 * nz.n2(x * 1.1 + y * 4.6, 0 * x + 3), 1 + u)
    for q in np.linspace(.15, np.pi / 2, 7): r = E - .045 * (E - Yr) / (E - Yr).mean() * (1 - np.sin(q)); add(yc[0] + r * c, yc[1] + r * s, -.045 * (1 - np.cos(q)), 2 - .045 * (1 - np.sin(q)))
    for q in np.linspace(.045, np.pi / 2, 30)[1:]:
        x, y = (yc[0] + E * c) * math.cos(q), (yc[1] + E * s) * math.cos(q); w = 1 + .012 * nz.fbm2(x * .7, y * .7 + q, 2); add(x * w, y * w, -b * math.sin(q) * w, 2 + q / (np.pi / 2))
    V = np.concatenate(rows); return place(C.mesh_obj(name, V, grid_faces(len(rows), m, flip=True), co, mats['egg'], attrs=dict(s=np.concatenate(S), spin=np.full(len(V), .08 + .37 * (seed > 0)))), e['c'], T)


def make_chashu(k, co, mats, tex):
    e = LAY[f'CHASHU_{k}']; R, H = e['r'], e['h']; nz = Noise(60 + k); m = 224; th = np.linspace(0, 2 * np.pi, m, endpoint=False); c, s = np.cos(th), np.sin(th); T = frame(e['n'], e['x']); F = R * (1 + .045 * nz.n2(c * .9, s * .9) + .020 * nz.n2(c * 2.6, s * 2.6) + .008 * nz.n2(c * 8, s * 8)); hm = tex[f'chashu{k}'][..., 3] / 255.; n = hm.shape[0]; q = np.linspace(0, np.pi / 2, 7); ed = .09
    def smp(x, y): i = np.clip((.5 - y / 5.6) * n - .5, 0, n - 1.01); j = np.clip((.5 + x / 5.6) * n - .5, 0, n - 1.01); a, b = i.astype(int), j.astype(int); f, g = i - a, j - b; return (hm[a, b] * (1 - g) + hm[a, b + 1] * g) * (1 - f) + (hm[a + 1, b] * (1 - g) + hm[a + 1, b + 1] * g) * f
    ins = np.concatenate([np.linspace(R, ed * 1.3, 72), ed * (1 - np.sin(q)), np.zeros(5), ed * (1 - np.cos(q[1:])), np.linspace(.3, R, 8)])[:, None]; zz = np.concatenate([np.zeros(72), -ed * (1 - np.cos(q)), -np.linspace(ed, H - ed, 7)[1:-1], -(H - ed) - ed * np.sin(q[1:]), np.full(8, -H)])[:, None]
    rad = np.maximum((R - ins) + (F[None] - R) * np.clip((R - ins) / R, 0, 1), 0); x, y = rad * c, rad * s; top = np.clip(1 + zz / H, 0, 1); sag = T.T @ np.array([0, 0, -1.]); u = (x * sag[0] + y * sag[1]) / R; bend = .17 * (u ** 2) * np.sign(u) - .06 * nz.fbm2(x * .35, y * .35 + k, 2)
    z = zz + top * ((smp(x, y) - .5) * .11) + bend + .02 * nz.n2(x * 1.1, y * 1.1); V = np.stack([x, y, z], -1).reshape(-1, 3); edge = np.where(zz > -ed * 1.01, F[None] - rad, 0) * np.where(zz < -H + .02, 0, 1); return place(C.mesh_obj(f'CHASHU_{k}', V, grid_faces(len(ins), m, flip=True), co, mats[f'chashu{k}'], attrs=dict(edge=edge.ravel())), e['c'], T)


def make_nori(k, co, mats):
    e = LAY[f'NORI_{k}']; nz = Noise(80 + k); nu, nv = 84, 120; U, V = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(-1, 1, nv)); w, h = e['w'] / 2, e['h'] / 2; x, y = U * w, V * h; rx, ry = 1 - .5 * np.abs(nz.fbm2(x * .55 + k, y * .55, 3)), nz.fbm2(x * .9, y * .9 + 7, 3)
    x = x + .030 * nz.fbm2(V * 9 + k, U * 0 + 3, 3) * np.abs(U) ** 6 * np.sign(U); y = y + .035 * nz.fbm2(U * 8 + k, V * 0 + 1, 3) * np.abs(V) ** 6 * np.sign(V); ridge = lambda f, o: 1 - 2 * np.abs(nz.fbm2(x * f + o, y * f * .8 + o * 2, 3)); free = sstep(-.6, .4, V)
    z = .16 * nz.fbm2(x * .30, y * .22 + k, 2) + .070 * ridge(.62, 3 * k) + .026 * ridge(1.7, 5) + .010 * ridge(4.2, 9) + .20 * (U ** 2) * (1 if k != 2 else -1) * free * .8 + .50 * free * np.clip(U * (1 if k == 1 else -1) + V - 1.05, 0, 1) ** 1.5 - .16 * free * V ** 2
    P = np.stack([x, y, z], -1).reshape(-1, 3); uv = np.stack([(x / 6 + .5 + k * .37), (y / 6 + .5 + k * .21)], -1).reshape(-1, 2); return place(C.mesh_obj(f'NORI_{k}', P, grid_faces(nv, nu, wrap=False), co, mats['nori'], uv=uv, attrs=dict(rim=np.maximum(np.abs(U), np.abs(V)).ravel())), e['c'], frame(e['n'], e['x']))


def make_menma(co, mats):
    """Seven bamboo-shoot batons fanned against the nori, feet in the broth. Fibres are modelled: they catch the light along the length."""
    r = np.random.default_rng(12); out = []; nz = Noise(31); foot = np.array([1.05, 5.75, 6.15]); m, n = 48, 50; a = np.linspace(0, 2 * np.pi, m, endpoint=False); ca, sa = np.cos(a), np.sin(a); e = .62; X = np.sign(ca) * np.abs(ca) ** e; Y = np.sign(sa) * np.abs(sa) ** e; g = np.arange(m) + 0.
    for i, (dx, dy, lean, back, L, bow) in enumerate([(-.62, .74, -12, 9, 3.9, -.20), (.12, .84, 1, 6, 4.5, .16), (.84, .78, 9, 8, 4.1, -.22), (1.50, .66, 21, 9, 4.2, .22), (-.22, .28, -5, 17, 3.6, .24), (.52, .22, 6, 19, 3.9, -.18), (1.28, .16, 17, 18, 3.6, .22)]):
        u, v = math.radians(lean), math.radians(back); d = nrm([math.sin(u), math.sin(v) * .9, math.cos(u) * math.cos(v)]); side = nrm(np.cross(d, [0, 1., 0])); up = np.cross(side, d); t = np.linspace(0, 1, n); P = foot + (dx, dy, 0) + np.outer(t * L, d) - np.outer(.30 * t ** 2.4 * r.uniform(.3, 1.), up) * np.sign(up[1]) + np.outer(bow * np.sin(np.pi * t) + .05 * np.sin(t * 7 + i), side); T = nrm(np.gradient(P, axis=0)); tw = np.radians(r.uniform(-26, 26)) * (t - .3)
        U0 = nrm(up - T * (T @ up)[:, None]); S0 = np.cross(T, U0); S0 = S0 * np.sign(S0 @ side)[:, None]; S = S0 * np.cos(tw)[:, None] + U0 * np.sin(tw)[:, None]; U = U0 * np.cos(tw)[:, None] - S0 * np.sin(tw)[:, None]; tt = t[:, None]; ang = g[None] / m * 2 * np.pi; per = lambda f, o, q: nz.n3(np.stack(np.broadcast_arrays(np.cos(ang) * f + o, np.sin(ang) * f, tt * q + o), -1))
        w = r.uniform(.60, .82) * (1 + .16 * nz.n2(t * 1.9 + i * 7, 0 * t)) * (1 - .16 * t); h = r.uniform(.25, .33) * (1 + .16 * nz.n2(t * 2.3 + i * 3, 0 * t + 5)); rid = 1 + .10 * per(2.2, i * 9, 1.0) + .075 * per(6.5, i * 5, 1.6) + .015 * per(3., i, 26); k = np.ones(n); k[[0, -1]] = .02; k[[1, -2]] = .86; k[[2, -3]] = .97
        P[[0, 1]] = P[2] - np.outer([.022, .018], T[2]); P[[-1, -2]] = P[-3] + np.outer([.022, .018], T[-3]); cut = math.tan(math.radians(r.uniform(-30, 30))) * sstep(.80, 1., t); rag = .11 * per(3.4, i * 11, 0.) * sstep(.86, 1., t)[:, None]
        V = P[:, None] + S[:, None] * (X[None] * w[:, None] / 2 * rid * k[:, None])[..., None] + U[:, None] * (Y[None] * h[:, None] / 2 * rid * k[:, None])[..., None] + T[:, None] * (X[None] * w[:, None] / 2 * k[:, None] * cut[:, None] + rag)[..., None]
        V = V.reshape(-1, 3); F = grid_faces(n, m); out.append((V, outward(V, F), dict(ca=np.tile(ca, n).astype(np.float32), sa=np.tile(sa, n).astype(np.float32), s=np.repeat(t * L, m).astype(np.float32), nid=float(r.random()))))
    V, F, A = join(out); return C.mesh_obj('MENMA', V, F, co, mats['menma'], attrs=A)


def scallion(r, green=None, R=None, segs=20):
    """One slice, local origin at its centre, axis Z. Nested thin walls with rounded rims. attrs: wall 0 inside..1 outside, cut 1 on the cut faces, gd greenness, tone."""
    gd = r.beta(2.2, 1.1) if green is None else green; R = R or (r.uniform(.18, .37) if gd > .4 else r.uniform(.20, .31)); h = r.uniform(.11, .26) if gd > .4 else r.uniform(.10, .19); ecc = 1 + min(abs(r.normal(0, .16)), .4); a = np.linspace(0, 2 * np.pi, segs, endpoint=False); ph = r.uniform(0, 6.28); walls = []; ro = R; t = r.uniform(.24, .34) * R; n = 1 + (r.random() < .55) if gd > .4 else r.integers(3, 5); t *= 1 if gd > .4 else .72
    for k in range(n): walls.append((ro, t)); ro -= t + r.uniform(.008, .035 if gd > .4 else .014); t *= r.uniform(.7, .95)
    out = []; tilt = r.normal(0, .10, 2); tone = r.random(); shape = 1 + .055 * np.sin(2 * a + ph) + .028 * np.sin(3 * a + ph * 2.1) + .006 * np.sin(5 * a + ph)
    for k, (ro, t) in enumerate(walls):
        if ro - t < .03: t = max(ro - .02, .02)
        q = np.array([(1, -.36), (1, .36), (.93, .47), (.72, .5), (.28, .5), (.07, .47), (0, .36), (0, -.36), (.07, -.47), (.28, -.5), (.72, -.5), (.93, -.47)]); rr = ro - t + t * q[:, 0]; hk = h * (1 - .10 * k * r.random()); dz = r.normal(0, .02) * (k > 0); X = rr[:, None] * np.cos(a) * shape * ecc; Y = rr[:, None] * np.sin(a) * shape / ecc; Z = q[:, 1:2] * hk + dz + (X * tilt[0] + Y * tilt[1]) * np.sign(q[:, 1:2]) * .5; V = np.stack([X, Y, Z], -1); m = len(q); F = grid_faces(m + 1, segs); F = np.where(F >= m * segs, F - m * segs, F)
        out.append((V.reshape(-1, 3), F, dict(wall=np.repeat(q[:, 0], segs), cut=np.repeat(sstep(.36, .47, np.abs(q[:, 1])), segs), ca=np.tile(np.cos(a), m).astype(np.float32), sa=np.tile(np.sin(a), m).astype(np.float32), gd=float(gd * (1 - .25 * k)), tone=float(tone))))
    V, F, A = join(out); return V, F, A, R * ecc, h


def seed_mesh(L=.30, W=.18, H=.085, n=10, m=12):
    v, u = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, m, endpoint=False), indexing='ij'); t = np.cos(v); w = np.sin(v) * (1 - .32 * t); return np.stack([t * L / 2, w * np.cos(u) * W / 2, w * np.sin(u) * H / 2], -1).reshape(-1, 3), grid_faces(n, m, flip=True)


def top_heightfield(obs, n=96, half=5.6, c=(0, 2.0)):
    """Highest static surface on a grid (what the garnish lands on)."""
    H = np.full((n, n), 5.5); st = 2 * half / (n - 1)
    for ob in obs:
        V = C.get_verts(ob.data).astype(float); M = np.array(ob.matrix_world); V = V @ M[:3, :3].T + M[:3, 3]; i = np.round((V[:, 0] - c[0] + half) / st).astype(int); j = np.round((V[:, 1] - c[1] + half) / st).astype(int); k = (i >= 0) & (j >= 0) & (i < n) & (j < n); np.maximum.at(H, (i[k], j[k]), V[k, 2])
    g = np.linspace(-half, half, n); X, Y = np.meshgrid(g + c[0], g + c[1], indexing='ij'); return np.stack([X, Y, H], -1)


def garnish_parts(nring=250, nseed=46):
    """Deterministic list of pieces: (kind, V, F, attrs, proxy half sizes, start position, start rotation)."""
    r = np.random.default_rng(5); mx, my = LAY['MOUND']['c']; mr = LAY['MOUND']['r']; out = []
    for i in range(nring + nseed):
        if i < nring: V, Q, A, R, h = scallion(r, green=.12 + .2 * r.random() if r.random() < .22 else None); rad = mr * r.random() ** .62 * (1 - .45 * i / nring); a = r.uniform(0, 6.28); out.append(('ring', V, Q, A, (np.abs(V[:, 0]).max(), np.abs(V[:, 1]).max(), h / 2), (mx + 1.12 * rad * math.cos(a), my + .92 * rad * math.sin(a), 9.6 + .042 * i), (*r.uniform(-.7, .7, 2), r.uniform(0, 6.28)), float(r.random())))
        else: V, Q = seed_mesh(); a = r.uniform(0, 6.28); rad = 3.1 * r.random() ** .5; out.append(('seed', V, Q, {}, (.13, .08, .04), (-.1 + rad * math.cos(a), 1.3 + .8 * rad * math.sin(a), 11.5 + .25 * (i - nring)), tuple(r.uniform(-1, 1, 3)), float(r.random())))
    return out


def settle(parts, G):
    """Rigid bodies: low-poly stand-ins fall onto the height field of the real toppings. Returns world matrices (n,4,4)."""
    sc = bpy.context.scene; tmp = C.coll('TMP_RB'); n = len(G); ground = C.mesh_obj('rb_ground', G.reshape(-1, 3), grid_faces(n, n, wrap=False, flip=True), tmp); act = []; bpy.ops.rigidbody.world_add(); rw = sc.rigidbody_world; rw.collection = C.coll('RB_SET'); rw.substeps_per_frame = 8; rw.solver_iterations = 16
    def body(ob, kind, shape, margin):
        [o.select_set(False) for o in bpy.context.selected_objects]; bpy.context.view_layer.objects.active = ob; ob.select_set(True); bpy.ops.rigidbody.object_add(type=kind); b = ob.rigid_body; b.collision_shape = shape; b.friction = .95; b.restitution = 0.; b.use_margin = True; b.collision_margin = margin; b.linear_damping = .35; b.angular_damping = .5; return b
    body(ground, 'PASSIVE', 'MESH', .012); a = np.linspace(0, 2 * np.pi, 9, endpoint=False)
    for i, (kind, V, Q, A, (hx, hy, hz), p, e, nid) in enumerate(parts): P = np.array([(hx * math.cos(t), hy * math.sin(t), z) for z in (-hz, hz) for t in a]); F = [tuple(range(8, -1, -1)), tuple(range(9, 18))] + [(j, (j + 1) % 9, 9 + (j + 1) % 9, 9 + j) for j in range(9)]; ob = C.mesh_obj(f'rb{i}', P, F, tmp, smooth=False); ob.location = p; ob.rotation_euler = e; body(ob, 'ACTIVE', 'CONVEX_HULL', .003).mass = .02; act.append(ob)
    rw.point_cache.frame_start = 1; rw.point_cache.frame_end = 260
    for f in range(1, 200): sc.frame_set(f)
    dg = bpy.context.evaluated_depsgraph_get(); M = np.array([np.array(o.evaluated_get(dg).matrix_world) for o in act]); bpy.ops.rigidbody.world_remove(); [bpy.data.objects.remove(o) for o in list(tmp.objects)]; [bpy.data.collections.remove(bpy.data.collections[q]) for q in ('TMP_RB', 'RB_SET')]; sc.frame_set(1); return M


GARNISH_DEPS = NOODLE_DEPS + ('make_noodles', 'off_the_eggs', 'garnish_parts', 'settle', 'scallion', 'seed_mesh', 'top_heightfield', 'make_egg', 'make_chashu', 'make_menma', 'naruto_mesh')


def in_the_way(p):
    """Garnish that would sit on a yolk, or between the s01 camera and the rising-sun egg."""
    for k in ('EGG_A', 'EGG_B'):
        e = LAY[k]; q = frame(e['n'], e['x']).T @ (np.asarray(p) - e['c'])
        if -.4 < q[2] < 1.2 and math.hypot(q[0] / (e['a'] * .92), q[1] / (e['b'] * .92)) < 1: return True
    a = np.array([-7, -5.5, 7.45]); b = np.array([*LAY['EGG_A']['c'][:2], 7.6]); d = nrm(b - a); t = (p - a) @ d; return 6 < t < 14 and np.linalg.norm((p - a) - t * d) < 1.45


def drop_garnish(co, mats, statics):
    """Scallion mound and sesame, dropped onto the real noodles, then frozen into one mesh each."""
    parts = garnish_parts(); M = cache_npz('garnish', lambda: dict(M=settle(parts, top_heightfield(statics))), src_hash(*GARNISH_DEPS))['M']; rings, seeds = [], []
    for (kind, V, Q, A, _, _, _, nid), m in zip(parts, M):
        if m[2, 3] < BROTH_Z - .4 or np.hypot(*m[:2, 3]) > 8.6 or in_the_way(m[:3, 3]): continue
        (rings if kind == 'ring' else seeds).append((V @ m[:3, :3].T + m[:3, 3], Q, {**A, 'nid': nid}))
    V, F, A = join(rings); m = C.mesh_obj('SCALLIONS', V, F, co, mats['scallion'], attrs=A); V, F, A = join(seeds); q = C.mesh_obj('SESAME', V, F, co, mats['sesame'], attrs=A); print(f'  garnish: {len(rings)} rings, {len(seeds)} seeds'); return m, q


# ---- contact with the broth ----------------------------------------------------------------------------------------------
def edt_capped(seed, cap):
    """Exact Euclidean distance (pixels) to True pixels, capped."""
    big = 1e6; g = np.where(seed, 0., big).astype(np.float32); a = g.copy()
    for d in range(1, cap + 1): a[:, d:] = np.minimum(a[:, d:], g[:, :-d] + d * d); a[:, :-d] = np.minimum(a[:, :-d], g[:, d:] + d * d)
    b = a.copy()
    for d in range(1, cap + 1): b[d:] = np.minimum(b[d:], a[:-d] + d * d); b[:-d] = np.minimum(b[:-d], a[d:] + d * d)
    return np.minimum(np.sqrt(b), cap)


def waterline(obs, n=2048, half=9.7, z=BROTH_Z):
    """Rasterise where the static objects cut the still surface. Row 0 = +Y."""
    S = np.zeros((n, n), bool)
    for ob in obs:
        me = ob.data; V = C.get_verts(me).astype(float); M = np.array(ob.matrix_world); V = V @ M[:3, :3].T + M[:3, 3]; me.calc_loop_triangles(); T = np.zeros(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', T); T = T.reshape(-1, 3); h = V[:, 2][T] - z; k = (h.min(1) < 0) & (h.max(1) > 0); T, h = T[k], h[k]; seg = []
        for a, b in ((0, 1), (1, 2), (2, 0)): c = h[:, a] * h[:, b] < 0; t = np.where(c, h[:, a] / np.where(c, h[:, a] - h[:, b], 1), np.nan)[:, None]; seg.append(V[T[:, a], :2] + (V[T[:, b], :2] - V[T[:, a], :2]) * t)
        seg = np.stack(seg, 1); ok = ~np.isnan(seg[..., 0]); two = ok.sum(1) == 2; seg, ok = seg[two], ok[two]; o = np.argsort(~ok, axis=1, kind='stable')[:, :2]; A_, B_ = seg[np.arange(len(seg)), o[:, 0]], seg[np.arange(len(seg)), o[:, 1]]
        for t in np.linspace(0, 1, 14): P = A_ + (B_ - A_) * t; i = np.floor((half - P[:, 1]) / (2 * half) * n).astype(int); j = np.floor((P[:, 0] + half) / (2 * half) * n).astype(int); q = (i >= 0) & (j >= 0) & (i < n) & (j < n); S[i[q], j[q]] = True
    return S


def contact_maps(statics, half=9.7, n=2048):
    """Meniscus slope map for the broth shader: R,G = -dh/dx, -dh/dy with the nest in place, B,A = the same without it (after the theft). Plus a coarse distance field for placing droplets."""
    px = 2 * half / n; out = []; D = None
    for obs in (statics, [o for o in statics if o.name != 'NOODLES']):
        S = waterline(obs, n, half); d = edt_capped(S, 34) * px
        for _ in range(2): d = (d + np.roll(d, 1, 0) + np.roll(d, -1, 0) + np.roll(d, 1, 1) + np.roll(d, -1, 1)) / 5
        h = .050 * np.exp(-d / .060) * np.clip(1 - d / .32, 0, 1); gy, gx = np.gradient(h, px); out += [np.clip(.5 - gx / 2.4, 0, 1), np.clip(.5 + gy / 2.4, 0, 1)]
        if D is None: k = 4; D = edt_capped(S.reshape(n // k, k, n // k, k).any((1, 3)), 60) * px * k
    return np.stack(out, -1), D


# ---- things that float ---------------------------------------------------------------------------------------------------
def droplet(c, blobs, big, r):
    """Oil lens on the surface. blobs [(dx, dy, R)], merged when they overlap. Rows run from the middle over the rim and down a small concave skirt."""
    m = int(np.clip(8 + 66 * big, 9, 44)); th = np.linspace(0, 2 * np.pi, m, endpoint=False); ux, uy = np.cos(th), np.sin(th); cen = np.average([[b[0], b[1]] for b in blobs], axis=0, weights=[b[2] ** 2 for b in blobs]); lo, hi = np.zeros(m), np.full(m, 4 * big + .1)
    for _ in range(26):
        t = (lo + hi) / 2; x, y = cen[0] + t * ux, cen[1] + t * uy; D = np.full(m, 9.)
        for bx, by, R in blobs: d = np.hypot(x - bx, y - by) - R; h = np.clip(.5 + .5 * (D - d) / .07, 0, 1); D = D + (d - D) * h - .07 * h * (1 - h) * (len(blobs) > 1)
        lo, hi = np.where(D < 0, t, lo), np.where(D < 0, hi, t)
    F = lo * (1 + .012 * np.sin(3 * th + r.uniform(0, 6))); H = min(.34 * big, .048) * r.uniform(.8, 1.1); wr = min(.55 * big, .13); nr = 2 if big < .055 else (3 if big < .11 else (5 if big < .2 else 8)); rows, rim = [], []
    for u in np.concatenate([np.linspace(0, .75, nr, endpoint=False), [.75, .92, 1.] if big < .055 else [.75, .86, .93, .975, 1.]]): x = np.maximum((1 - u) * F, 0); z = H * np.sqrt(np.clip(1 - (1 - np.minimum(x / wr, 1)) ** 2, 0, 1)) + .10 * H * (1 - u ** 2); rows.append(np.stack([cen[0] + u * F * ux, cen[1] + u * F * uy, z + .003], -1)); rim.append(np.full(m, u))
    for x, z, v in ((.010, .0016, 1.15), (.028, .0004, 1.5), (.055, -.010, 2.)): q = F + x * min(1, big / .12); rows.append(np.stack([cen[0] + q * ux, cen[1] + q * uy, np.full(m, z)], -1)); rim.append(np.full(m, v))
    V = np.concatenate(rows) + (c[0], c[1], BROTH_Z); return V, grid_faces(len(rows), m, flip=True), dict(rim=np.concatenate(rim), tone=float(r.random()), size=float(big))


def make_oil(co, mats, D, floats, half=9.7, sea=False):
    """Fat eyes: big ones gather in the open pond, small ones crowd round them and drift along the edges. Plus froth at the walls."""
    r = np.random.default_rng(18 if sea else 17); nD = len(D); dist = lambda x, y: D[np.clip(((half - y) / (2 * half) * nD).astype(int), 0, nD - 1), np.clip(((x + half) / (2 * half) * nD).astype(int), 0, nD - 1)]; pl = [(x, y, R) for x, y, R in floats]; out = []; nz = Noise(23)
    if sea:                                                         # OIL_SEA: fills the pad's place when the pad is hidden (s01)
        def free(x, y, R, gap): return math.hypot(x - PAD_XY[0], y - PAD_XY[1]) < PAD_R + .12 - R and dist(np.array(x), np.array(y)) > R + .05 and all((x - a) ** 2 + (y - b) ** 2 > (R + c + gap) ** 2 for a, b, c in pl)
    else:
        def free(x, y, R, gap): return math.hypot(x, y) < 9.40 - R and dist(np.array(x), np.array(y)) > R + .05 and math.hypot(x - PAD_XY[0], y - PAD_XY[1]) > PAD_R + R + .10 and all((x - a) ** 2 + (y - b) ** 2 > (R + c + gap) ** 2 for a, b, c in pl)
    for lo, hi, n, gap in (((.30, .42, 2, .10), (.20, .30, 6, .06), (.11, .19, 16, .035), (.055, .10, 34, .02), (.025, .05, 60, .012)) if sea else ((.36, .62, 17, .10), (.20, .34, 46, .06), (.11, .19, 105, .035), (.055, .10, 210, .02), (.025, .05, 330, .012))):
        k = 0; tries = 0
        while k < n and tries < n * 260:
            tries += 1; a = r.uniform(0, 2 * np.pi); q = (2.4 if sea else 9.4) * math.sqrt(r.random()); x, y = q * math.cos(a) + PAD_XY[0] * sea, q * math.sin(a) + PAD_XY[1] * sea; R = lo + (hi - lo) * r.random() ** 1.6
            if r.random() > .35 + .9 * max(0, float(nz.n2(np.array(x * .30), np.array(y * .30))) + .35) or not free(x, y, R, gap): continue
            blobs = [(0, 0, R)]
            if R > .11 and r.random() < .30:
                b = r.uniform(0, 6.28); R2 = R * r.uniform(.4, .85); s = (R + R2) * r.uniform(.80, .93)
                if free(x + s * math.cos(b), y + s * math.sin(b), R2, .02): blobs.append((s * math.cos(b), s * math.sin(b), R2)); pl.append((x + s * math.cos(b), y + s * math.sin(b), R2))
            pl.append((x, y, R)); k += 1; out.append(droplet((x, y), blobs, max(b[2] for b in blobs), r))
    if sea: V, F, A = join(out); ob = C.mesh_obj('OIL_SEA', V, F, co, mats['oil'], attrs=A); ob.hide_render = ob.hide_viewport = True; return ob
    V, F, A = join(out); nf = len(F); v, u = np.meshgrid(np.linspace(0, np.pi * .56, 5), np.linspace(0, 2 * np.pi, 9, endpoint=False), indexing='ij'); S = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)], -1).reshape(-1, 3); bub = []
    for i in range(26):                                             # froth: little rafts hugging the wall
        a0 = r.uniform(-np.pi, np.pi); m = r.integers(3, 15)
        for j in range(m): R = r.uniform(.018, .062) * (1.25 if j == 0 else 1); a = a0 + r.normal(0, .016 * math.sqrt(m)); q = 9.44 - R - abs(r.normal(0, .05 + .012 * m)); x, y = q * math.cos(a), q * math.sin(a); bub.append((S * R + (x, y, BROTH_Z + R * .12), grid_faces(5, 9, flip=True), dict(rim=2., tone=float(r.random()), size=float(R))))
    for i in range(70):                                             # singles anywhere
        a = r.uniform(-np.pi, 0); q = 9.2 * math.sqrt(r.random()); x, y = q * math.cos(a), q * math.sin(a); R = r.uniform(.014, .036)
        if free(x, y, R, .0): bub.append((S * R + (x, y, BROTH_Z + R * .12), grid_faces(5, 9, flip=True), dict(rim=2., tone=float(r.random()), size=float(R))))
    Vb, Fb, Ab = join(bub); V2, F2, A2 = join([(V, F, A), (Vb, Fb, Ab)]); ob = C.mesh_obj('OIL', V2, F2, co, mats['oil'], attrs=A2); ob.data.materials.append(mats['bubble']); mi = np.zeros(len(F2), np.int32); mi[nf:] = 1; ob.data.polygons.foreach_set('material_index', mi); return ob


FLOATS = [(-3.6, -4.6, .40), (-4.3, -3.95, .27), (3.4, -4.4, .37), (4.05, -3.8, .30), (3.7, -5.3, .24), (-2.2, -7.0, .35), (-1.35, -7.45, .26), (1.9, -7.3, .39), (-5.6, -5.4, .32), (5.9, -4.6, .36), (6.6, -2.7, .27), (-6.4, -3.3, .30), (.6, -8.5, .28), (-3.7, -7.7, .25), (7.9, -1.0, .34), (4.6, -7.2, .27)]


def make_floaters(co, mats):
    """FLOAT_n: scallion rings (each with its own meniscus) then sesame seeds. Origin at the centre, at the still broth level."""
    r = np.random.default_rng(29); par = C.empty('FLOATERS', co); par.empty_display_size = .5; out = []; n = 0
    for x, y, R in FLOATS:
        n += 1; V, F, A, Ro, h = scallion(r, green=r.uniform(.55, 1), R=R, segs=40); sink = h * r.uniform(-.10, .12); V = V + (0, 0, sink); o = V.reshape(-1, 40, 3)[0]; th = np.unwrap(np.arctan2(o[:, 1], o[:, 0])); Fo = np.hypot(o[:, 0], o[:, 1]); Vm, Fm = film_ring(Fo, th, h=.040, w=.14, inner=.02); nw = V.reshape(-1, 40, 3); parts = [(V, F, A), (Vm, Fm, dict(wall=1., cut=0., ca=0., sa=0., gd=.5, tone=.5))]; inn = nw[min(7, len(nw) - 1)]; Fi = np.hypot(inn[:, 0], inn[:, 1])
        if len(nw) == 12 and Fi.min() > .12: Vi, Fi_ = film_ring(Fi, np.unwrap(np.arctan2(inn[:, 1], inn[:, 0])), h=.034, w=.12, inner=.02, sign=-1); parts.append((Vi, Fi_, dict(wall=1., cut=0., ca=0., sa=0., gd=.5, tone=.5)))
        W, Q, B = join(parts); ob = C.mesh_obj(f'FLOAT_{n}', W, Q, co, mats['scallion'], attrs=B); ob.data.materials.append(mats['film']); mi = np.zeros(len(Q), np.int32); mi[len(F):] = 1; ob.data.polygons.foreach_set('material_index', mi); ob.location = (x, y, BROTH_Z); ob.rotation_euler = (r.normal(0, .05), r.normal(0, .05), r.uniform(0, 6.28)); ob['kind'] = 'scallion'; ob['r'] = float(Ro); C.parent(ob, par); out.append(ob)
    k = 0
    while k < 13:
        a = r.uniform(-np.pi, 0); q = 9 * math.sqrt(r.random()); x, y = q * math.cos(a), q * math.sin(a)
        if math.hypot(x, y + 3.4) < 2.7 or any(math.hypot(x - u, y - v) < w + .3 for u, v, w in FLOATS) or y > -1.9: continue
        k += 1; n += 1; V, F = seed_mesh(); ob = C.mesh_obj(f'FLOAT_{n}', V, F, co, mats['sesame'], attrs=dict(nid=np.full(len(V), r.random()))); ob.location = (x, y, BROTH_Z + .012); ob.rotation_euler = (0, 0, r.uniform(0, 6.28)); ob['kind'] = 'sesame'; ob['r'] = .15; C.parent(ob, par); out.append(ob)
    return out


# =====================================================================================================================
# 5  shaders
# =====================================================================================================================
def group(name, ins, outs, fill):
    """Shared node group. ins/outs: [(socket name, 'Color'|'Float'|'Shader'|'Vector', default)]. fill(m, inputs, set_output)."""
    g = bpy.data.node_groups.new(name, 'ShaderNodeTree')
    for n, t, d in ins:
        s = g.interface.new_socket(n, in_out='INPUT', socket_type='NodeSocket' + t)
        if d is not None: s.default_value = d
    for n, t, _ in outs: g.interface.new_socket(n, in_out='OUTPUT', socket_type='NodeSocket' + t)
    m = C.Mat.__new__(C.Mat); m.mat = g; m.nt = g; gi = g.nodes.new('NodeGroupInput'); go = g.nodes.new('NodeGroupOutput'); fill(m, gi.outputs, lambda k, v: g.links.new(v, go.inputs[k])); return g


def value(m, name, v): n = m.nt.nodes.new('ShaderNodeValue'); n.name = n.label = name; n.outputs[0].default_value = v; return n.outputs[0]
def xyz(m, x, y, z): return m.node('CombineXYZ', X=x, Y=y, Z=z)['Vector']
def split(m, v): n = m.node('SeparateXYZ', Vector=v); return n['X'], n['Y'], n['Z']
def image(m, im, vec, ext='REPEAT', out='Color'): return m.node('TexImage', dict(image=im, extension=ext, interpolation='Linear'), Vector=vec)[out]
def noise(m, vec, scale, detail=2., rough=.5, w=None, dist=0.): return m.node('TexNoise', dict(noise_dimensions='4D' if w is not None else '3D'), Vector=vec, Scale=scale, Detail=detail, Roughness=rough, Distortion=dist, **({'W': w} if w is not None else {}))['Fac']
def fac(m, name): return m.attr(name)['Fac']


def float_image(name, a):
    """Half-float data texture, row 0 = top."""
    a = np.asarray(a, np.float32); h, w, c = a.shape; a = a if c == 4 else np.concatenate([a, np.ones((h, w, 4 - c), np.float32)], -1); im = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True); im.colorspace_settings.name = 'Non-Color'; im.alpha_mode = 'CHANNEL_PACKED'; im.pixels.foreach_set(a[::-1].ravel()); im.update(); im.pack(); return im


def grain(m, vec, box=False):
    """(R, G, B, A) of the shared grain texture. box = triplanar, vec in object space already scaled to tiles."""
    n = m.node('TexImage', dict(image=bpy.data.images['rm_grain'], projection='BOX' if box else 'FLAT', projection_blend=.35), Vector=vec); return (*split(m, n['Color']), n['Alpha'])


def around(m, u=None):
    """0..1 around a tube from the ca/sa attributes (fluid.py's tubes carry u_ instead)."""
    ca, sa = fac(m, 'ca'), fac(m, 'sa'); a = m.math('DIVIDE', m.math('ARCTAN2', sa, ca), 2 * math.pi); return a if u is None else m.math('ADD', a, u)


def schlick(m, f0, N=None):
    """Side-independent Fresnel. The stock node returns total internal reflection for shadow rays leaving the liquid, which would shut the low lantern out of the broth."""
    f = m.node('LayerWeight', Blend=.5, **({'Normal': N} if N is not None else {}))['Facing']; return m.math('ADD', f0, m.math('MULTIPLY', m.math('POWER', f, 5.), 1. - f0))


def broth_groups():
    """KAERU_DEPTH: how deep below the still surface a shading point lies -> absorption colour T, fog amount, wet waterline.
    KAERU_WET(Color): stains and absorbs a base colour.  KAERU_MURK(Shader): fades any shader into lit amber fog with depth.
    The named Value nodes inside are the tuning knobs (Ramen.murk / Ramen.deep)."""
    if 'KAERU_MURK' in bpy.data.node_groups: return
    def depth(m, i, o):
        z = split(m, m.node('NewGeometry')['Position'])[2]; lvl = value(m, 'level', BROTH_Z); d = m.math('MULTIPLY', m.math('MAXIMUM', m.math('SUBTRACT', lvl, z), 0.), value(m, 'density', 1.)); e = lambda k: m.math('EXPONENT', m.math('MULTIPLY', d, -k)); o('T', m.node('CombineColor', Red=e(.22), Green=e(.95), Blue=e(3.0))['Color']); fog = m.math('SUBTRACT', 1., e(1.75)); deep = value(m, 'deep', 0.); vd = m.node('CameraData')['View Distance']; fd = m.math('SUBTRACT', 1., m.math('EXPONENT', m.math('MULTIPLY', vd, m.math('MULTIPLY', value(m, 'deep_density', .16), -1.)))); f = m.nt.nodes.new('ShaderNodeMix'); m.set(f, 0, deep); m.set(f, 2, fog); m.set(f, 3, fd); o('Fog', f.outputs[0]); o('Depth', d); o('Wet', m.maprange(m.math('SUBTRACT', z, lvl), .24, .02, smooth=True)); o('Deep', deep); o('Z', m.math('SUBTRACT', z, lvl))
    D = group('KAERU_DEPTH', [], [('T', 'Color', 0), ('Fog', 'Float', 0), ('Depth', 'Float', 0), ('Wet', 'Float', 0), ('Deep', 'Float', 0), ('Z', 'Float', 0)], depth)
    def wet(m, i, o): g = m.node('Group', dict(node_tree=D)); c = m.mix(m.math('MULTIPLY', g['Wet'], i['Amount']), i['Color'], m.mix(1., i['Color'], (.86, .56, .24), 'MULTIPLY')); o('Color', m.mix(i['Inside'], c, m.mix(1., c, g['T'], 'MULTIPLY')))
    group('KAERU_WET', [('Color', 'Color', (1, 1, 1, 1)), ('Amount', 'Float', .6), ('Inside', 'Float', 1.)], [('Color', 'Color', 0)], wet)
    def murk(m, i, o):
        g = m.node('Group', dict(node_tree=D)); col = m.ramp(m.maprange(g['Depth'], 0., 2.6), [(0, (1.52, .96, .188)), (.22, (1.34, .69, .069)), (.55, (1.02, .415, .0255)), (1, (.72, .242, .010))]); lit = m.node('AddShader', _0=m.node('BsdfDiffuse', Color=col, Normal=(0., 0., 1.))['BSDF'], _1=m.node('Emission', Color=(1., .42, .045), Strength=value(m, 'ember', .035))['Emission'])['Shader']; glow = m.node('Emission', Color=m.ramp(m.maprange(g['Z'], -5.4, 0.), [(0, (.10, .022, .002)), (.55, (.42, .13, .012)), (1, (1., .47, .080))]), Strength=value(m, 'deep_glow', .9))['Emission']; o('Shader', m.mixshader(m.math('MULTIPLY', g['Fog'], i['Amount']), i['Shader'], m.mixshader(g['Deep'], lit, glow)))
    group('KAERU_MURK', [('Shader', 'Shader', None), ('Amount', 'Float', 1.)], [('Shader', 'Shader', None)], murk)


def wet(m, col, amount=.6, inside=1.): return m.node('Group', dict(node_tree=bpy.data.node_groups['KAERU_WET']), Color=col, Amount=amount, Inside=inside)['Color']
def finish(m, sh, amount=1.): m.surface(m.node('Group', dict(node_tree=bpy.data.node_groups['KAERU_MURK']), Shader=sh, Amount=amount)['Shader']); return m.mat


def mat_noodle():
    """Reads s, ca, sa, nid from my meshes, or v_ (cm along), u_ (0..1 around), strand from fluid.py's tubes: absent attributes are 0, so the sums work for both."""
    m = C.Mat('noodle'); i = m.math('FRACT', m.math('ADD', fac(m, 'nid'), m.math('MULTIPLY', fac(m, 'strand'), 7.37))); s = m.math('ADD', fac(m, 's'), fac(m, 'v_')); u = around(m, fac(m, 'u_')); st, _, fine, _ = grain(m, xyz(m, m.math('MULTIPLY', u, 4.), m.math('ADD', m.math('MULTIPLY', s, .22), m.math('MULTIPLY', i, 7.31)), 0.)); _, g2, rid, _ = grain(m, xyz(m, m.math('MULTIPLY', i, 3.7), m.math('ADD', m.math('MULTIPLY', s, .42), i), 0.))
    col = m.ramp(st, [(.28, (.785, .54, .120)), (.52, (.880, .690, .210)), (.78, (.945, .795, .340))]); col = m.mix(1., col, m.ramp(i, [(0, (.90, .86, .80)), (.5, (1, 1, 1)), (1, (1., .95, .86))]), 'MULTIPLY'); col = m.mix(m.math('MULTIPLY', m.maprange(m.node('LayerWeight', Blend=.5)['Facing'], .22, .92, smooth=True), .75), col, m.mix(1., col, (.90, .72, .40), 'MULTIPLY')); nb = m.bump(m.math('ADD', m.math('MULTIPLY', st, 1.1), m.math('MULTIPLY', m.math('ADD', rid, g2), .20)), .24, .013)
    return finish(m, m.bsdf(connect=False, Base_Color=wet(m, col, .55), Roughness=.32, IOR=1.42, Subsurface_Weight=1., Subsurface_Radius=(1., .72, .25), Subsurface_Scale=.13, Coat_Weight=1., Coat_Roughness=.062, Coat_IOR=1.85, Normal=nb, Coat_Normal=nb))


def mat_egg():
    """s = radius in egg space (1 yolk edge, 2 rim, 3 outer pole), spin = turns the painted face so the two halves differ."""
    m = C.Mat('egg'); s = fac(m, 's'); x, y, _ = split(m, m.coord()); flat = m.vmath('NORMALIZE', xyz(m, m.math('SUBTRACT', x, EGG_YOLK[0]), m.math('SUBTRACT', y, EGG_YOLK[1]), 0.)); q = m.node('VectorRotate', dict(rotation_type='Z_AXIS'), Vector=m.vmath('SCALE', flat, s), Angle=m.math('MULTIPLY', fac(m, 'spin'), 2 * math.pi))['Vector']
    t = m.node('TexImage', dict(image=bpy.data.images['rm_egg'], extension='EXTEND'), Vector=m.vmath('ADD', m.vmath('SCALE', q, 1 / 4.3), (.5, .5, 0.))); st, h, b = split(m, t['Color']); a = t['Alpha']; big, n, vf, _ = grain(m, m.vmath('SCALE', q, .31)); isw = m.maprange(b, -.004, .008); isk = m.maprange(s, 1.985, 2.02)
    yolk = m.ramp(st, [(0., (.76, .105, .0015)), (.30, (.87, .165, .003)), (.56, (.95, .250, .007)), (.76, (1., .345, .018)), (.90, (1., .475, .065)), (1., (1., .60, .165))])
    white = m.ramp(a, [(0., (.915, .830, .690)), (.10, (.905, .790, .625)), (.28, (.830, .640, .420)), (.52, (.620, .380, .180)), (.78, (.400, .190, .066)), (1., (.285, .115, .034))]); white = m.mix(m.maprange(b, .07, .0, smooth=True), white, m.mix(1., white, (1., .88, .62), 'MULTIPLY')); white = m.mix(m.math('MINIMUM', m.math('MAXIMUM', m.math('MULTIPLY', a, -1.), 0.), .6), white, (1., .585, .150))
    sb, sn, _, _ = grain(m, m.vmath('SCALE', m.coord(), .22), True); skin = m.mix(m.maprange(sb, .30, .70, smooth=True), (.290, .148, .056), (.490, .300, .135)); skin = m.mix(m.math('MULTIPLY', m.maprange(sn, .48, .70, smooth=True), .25), skin, (.200, .090, .032)); col = m.mix(isk, m.mix(isw, yolk, white), skin); hh = m.mix(isk, xyz(m, h, 0., 0.), xyz(m, m.math('MULTIPLY', sn, .10), 0., 0.)); nb = m.bump(m.math('ADD', split(m, hh)[0], m.math('MULTIPLY', vf, m.maprange(isk, 0., 1., .03, 0.))), 1., .020)
    dry = m.maprange(st, .55, .97); return finish(m, m.bsdf(connect=False, Base_Color=wet(m, col, .55), Roughness=m.mix(isw, m.maprange(dry, 0., 1., .14, .34), m.maprange(big, .35, .65, .30, .40)), IOR=1.42, Subsurface_Weight=1., Subsurface_Radius=m.mix(isw, (1., .42, .10), (1., .70, .46)), Subsurface_Scale=m.maprange(isw, 0., 1., .26, .20), Coat_Weight=m.mix(isk, m.mix(isw, m.maprange(dry, 0., 1., 1., .5), m.maprange(big, .35, .65, .45, .80)), .50), Coat_Roughness=m.mix(isk, m.mix(isw, m.maprange(dry, 0., 1., .035, .16), m.maprange(big, .35, .65, .17, .08)), .20), Coat_IOR=1.48, Normal=nb, Coat_Normal=nb))


def mat_chashu(k, im, nm='chashu'):
    m = C.Mat(f'{nm}{k}'); o = m.coord(); uv = m.vmath('ADD', m.vmath('MULTIPLY', o, (1 / 5.6, 1 / 5.6, 0.)), (.5, .5, 0.)); t = m.node('TexImage', dict(image=im, extension='EXTEND'), Vector=uv); col, h = t['Color'], t['Alpha']; e = fac(m, 'edge'); n, n2, n3, _ = grain(m, m.vmath('ADD', m.vmath('SCALE', o, .30), (.17 * k, .29 * k, .1)), True); d = m.math('ADD', e, m.math('MULTIPLY', m.math('SUBTRACT', n2, .5), .20)); soy = m.maprange(m.math('ADD', d, m.math('MULTIPLY', m.math('SUBTRACT', n, .5), .9)), .62, 0., smooth=True)
    col = m.mix(m.math('MULTIPLY', soy, .70), col, m.mix(1., col, (.68, .44, .25), 'MULTIPLY')); tor = m.maprange(m.math('ADD', n, m.math('MULTIPLY', n2, .30)), .70, .86, smooth=True); col = m.mix(m.math('MULTIPLY', tor, .55), col, m.mix(1., col, (.42, .22, .11), 'MULTIPLY')); crust = m.maprange(d, .19, .02, smooth=True); col = m.mix(crust, col, m.mix(n2, (.022, .007, .003), (.140, .046, .012))); nb = m.bump(m.math('ADD', h, m.math('MULTIPLY', m.math('ADD', n2, m.math('MULTIPLY', n3, .6)), .16)), .30, .05)
    return finish(m, m.bsdf(connect=False, Base_Color=wet(m, col, .5), Roughness=m.maprange(h, .3, .8, .46, .28), IOR=1.45, Subsurface_Weight=m.maprange(crust, 0., 1., .85, .1), Subsurface_Radius=(1., .42, .22), Subsurface_Scale=.10, Coat_Weight=.9, Coat_Roughness=.10, Coat_IOR=1.5, Coat_Tint=(1., .90, .74), Normal=nb, Coat_Normal=nb))


def mat_naruto(name, im, half):
    m = C.Mat(name); o = m.coord(); uv = m.vmath('ADD', m.vmath('MULTIPLY', o, (.5 / half, .5 / half, 0.)), (.5, .5, 0.)); d = m.math('SUBTRACT', image(m, im, uv, 'EXTEND'), .5); big, n, _, p1 = grain(m, m.vmath('SCALE', o, .24), True); _, fine, vf, p2 = grain(m, m.vmath('ADD', m.vmath('SCALE', o, .83), (.4, .7, .2)), True); ink = m.maprange(d, -.022, .022, smooth=True); halo = m.maprange(d, -.20, .02, smooth=True); white = m.mix(m.maprange(n, .3, .75), (.80, .745, .66), (.88, .845, .775)); pink = m.mix(m.maprange(n, .3, .72), (.72, .100, .205), (.84, .185, .300))
    col = m.mix(m.math('MULTIPLY', halo, .16), white, (.86, .42, .46)); col = m.mix(m.math('MULTIPLY', ink, .97), col, pink); pit = m.math('MAXIMUM', p1, m.math('MULTIPLY', p2, .7)); col = m.mix(m.math('MULTIPLY', pit, .25), col, m.mix(1., col, (.80, .66, .52), 'MULTIPLY')); cl = noise(m, o, 1.15, 1., .35); wetp = m.maprange(cl, .44, .58, smooth=True); hh = m.math('SUBTRACT', m.math('ADD', m.math('MULTIPLY', m.math('ADD', fine, m.math('MULTIPLY', vf, .5)), m.maprange(wetp, 0., 1., .40, .20)), m.math('MULTIPLY', n, .45)), m.math('MULTIPLY', pit, .7)); nb = m.bump(hh, .30, .026); nc = m.bump(m.math('ADD', noise(m, m.vmath('ADD', o, (7., 3., 0.)), 1.9, 0.), m.math('MULTIPLY', fine, .020)), 1., .028)
    return finish(m, m.bsdf(connect=False, Base_Color=wet(m, col, .75), Roughness=m.maprange(n, .3, .7, .38, .50), IOR=1.42, Subsurface_Weight=1., Subsurface_Radius=(1., .66, .50), Subsurface_Scale=.105, Coat_Weight=m.maprange(wetp, 0., 1., .35, .80), Coat_Roughness=m.maprange(wetp, 0., 1., .26, .085), Coat_IOR=1.38, Normal=nb, Coat_Normal=nc))


def mat_nori(im):
    m = C.Mat('nori'); uv = m.node('TexCoord')['UV']; t = m.node('TexImage', dict(image=im), Vector=uv); th, fb, _ = [t2 for t2 in split(m, t['Color'])]; r = fac(m, 'rim'); thin = m.math('ADD', m.math('SUBTRACT', 1., th), m.maprange(r, .975, 1., 0., .22)); col = m.ramp(thin, [(.15, (.0045, .0070, .0052)), (.55, (.0100, .0185, .0095)), (.90, (.032, .062, .016))]); nb = m.bump(fb, .50, .022)
    p = m.bsdf(connect=False, Base_Color=wet(m, col, .3), Roughness=m.maprange(fb, .2, .8, .52, .30), IOR=1.5, Coat_Weight=.22, Coat_Roughness=.22, Sheen_Weight=.12, Sheen_Tint=(.45, .75, .40), Normal=nb); tr = m.node('BsdfTranslucent', Color=m.ramp(thin, [(.25, (.002, .006, .001)), (.55, (.016, .040, .005)), (.80, (.070, .135, .018)), (1., (.22, .34, .045))]), Normal=nb)['BSDF']; return finish(m, m.mixshader(.45, p, tr))


def mat_menma():
    m = C.Mat('menma'); s, i = fac(m, 's'), fac(m, 'nid'); f, f2, _, _ = grain(m, xyz(m, m.math('MULTIPLY', around(m), 9.), m.math('ADD', m.math('MULTIPLY', s, .11), m.math('MULTIPLY', i, 7.7)), 0.)); g, br, _, _ = grain(m, m.vmath('SCALE', m.coord(), .28), True)
    col = m.ramp(m.math('ADD', m.math('MULTIPLY', f, .75), m.math('MULTIPLY', g, .25)), [(.28, (.56, .295, .070)), (.50, (.70, .430, .135)), (.74, (.84, .610, .265))]); col = m.mix(m.maprange(i, 0., 1., 0., .45), col, m.mix(1., col, (.80, .60, .38), 'MULTIPLY')); col = m.mix(m.math('MULTIPLY', m.maprange(g, .50, .72, smooth=True), .55), col, m.mix(1., col, (.62, .40, .20), 'MULTIPLY')); nb = m.bump(m.math('ADD', m.math('ADD', f, m.math('MULTIPLY', f2, .5)), m.math('MULTIPLY', br, .3)), .30, .026)
    return finish(m, m.bsdf(connect=False, Base_Color=wet(m, col, .5), Roughness=.38, IOR=1.45, Subsurface_Weight=1., Subsurface_Radius=(1., .52, .16), Subsurface_Scale=.19, Coat_Weight=m.maprange(br, .35, .65, .30, .75), Coat_Roughness=m.maprange(br, .3, .7, .24, .10), Normal=nb, Coat_Normal=nb))


def mat_scallion():
    """Outer skin deep green with fine fibres along the stalk; cut faces pale, with a dark epidermis line and wet cells."""
    m = C.Mat('scallion'); w, c, g, t = (fac(m, k) for k in ('wall', 'cut', 'gd', 'tone')); _, fib, _, _ = grain(m, xyz(m, m.math('MULTIPLY', around(m), 4.), m.math('MULTIPLY', t, 7.7), 0.)); _, n, cell, _ = grain(m, m.vmath('SCALE', m.coord(), .62), True)
    dark = m.mix(t, (.016, .080, .006), (.080, .240, .018)); skin = m.mix(m.maprange(g, .10, .72, smooth=True), (.74, .79, .50), dark); skin = m.mix(m.maprange(w, .55, .15), skin, m.mix(.6, skin, (.52, .70, .24))); skin = m.mix(1., skin, m.ramp(fib, [(.32, (.62, .72, .55)), (.52, (1., 1., 1.)), (.72, (1.55, 1.38, 1.5))]), 'MULTIPLY')
    gc = m.ramp(w, [(0., (.34, .52, .13)), (.07, (.60, .76, .32)), (.35, (.50, .70, .21)), (.70, (.25, .49, .065)), (.90, (.070, .230, .016)), (1., (.022, .100, .007))]); wc = m.ramp(w, [(0., (.62, .68, .42)), (.08, (.82, .85, .65)), (.6, (.85, .87, .70)), (.92, (.66, .77, .42)), (1., (.44, .60, .22))]); cut = m.mix(m.maprange(g, .15, .60, smooth=True), wc, gc); cut = m.mix(1., cut, m.ramp(cell, [(.30, (.80, .86, .74)), (.60, (1.08, 1.06, 1.05))]), 'MULTIPLY')
    col = m.mix(c, skin, cut); col = m.mix(1., col, m.ramp(n, [(.3, (.82, .86, .76)), (.7, (1.06, 1.04, 1.02))]), 'MULTIPLY'); nb = m.bump(m.math('ADD', m.mix(c, fib, m.math('MULTIPLY', cell, .7)), m.math('MULTIPLY', n, .5)), .28, .012)
    return finish(m, m.bsdf(connect=False, Base_Color=wet(m, col, .35), Roughness=m.mix(c, .27, .36), IOR=1.42, Subsurface_Weight=.9, Subsurface_Radius=(.55, 1., .22), Subsurface_Scale=.055, Coat_Weight=.8, Coat_Roughness=.07, Normal=nb, Coat_Normal=nb))


def mat_sesame():
    m = C.Mat('sesame'); i = fac(m, 'nid'); n = noise(m, m.coord(), 11., 2.); return finish(m, m.bsdf(connect=False, Base_Color=wet(m, m.mix(m.math('MULTIPLY', n, .8), m.mix(i, (.76, .55, .28), (.60, .36, .13)), (.40, .20, .06)), .5), Roughness=.36, Subsurface_Weight=.5, Subsurface_Radius=(1., .6, .3), Subsurface_Scale=.05, Coat_Weight=.6, Coat_Roughness=.1, Normal=m.bump(n, .2, .01)))


def mat_broth(im, wv):
    """Cheap broth: Fresnel mirror over a clear layer that shows the real submerged geometry (which fades itself with depth, KAERU_MURK), plus a little surface haze.
    Lighting reaches the noodles below through a transparent shadow path, so nothing here is noisy. Two drifting slope maps make the living surface on top of the mesh's own ripples.
    Knobs: 'swell' (RMS slope of the micro-waves), 'time', 'haze' (milkiness), 'mirror' (reflection boost, a cheat for s04), 'nest' (1 = menisci of the noodles present)."""
    m = C.Mat('broth'); G = m.node('NewGeometry'); x, y, _ = split(m, G['Position']); T = value(m, 'time', 0.); drift = lambda a, k: m.math('ADD', a, m.math('MULTIPLY', T, k)); f1, f2 = .105, .171
    a1 = split(m, image(m, wv, xyz(m, drift(m.math('MULTIPLY', x, f1), .050), drift(m.math('MULTIPLY', y, f1), .022), 0.))); a2 = split(m, image(m, wv, xyz(m, drift(m.math('MULTIPLY', y, f2), -.041), drift(m.math('MULTIPLY', x, -f2), .047), 0.))); gx = m.math('SUBTRACT', a1[0], m.math('MULTIPLY', a2[1], .7)); gy = m.math('ADD', a1[1], m.math('MULTIPLY', a2[0], .7)); sw = m.math('MULTIPLY', value(m, 'swell', .012), -1.)
    tx = m.node('TexImage', dict(image=im, extension='EXTEND'), Vector=m.vmath('ADD', m.vmath('MULTIPLY', xyz(m, x, y, 0.), (1 / 19.4, 1 / 19.4, 0.)), (.5, .5, 0.))); c4 = split(m, tx['Color']); nest = value(m, 'nest', 1.); lerp_ = lambda a, b: m.math('ADD', b, m.math('MULTIPLY', m.math('SUBTRACT', a, b), nest)); r, g = lerp_(c4[0], c4[2]), lerp_(c4[1], tx['Alpha']); sl = xyz(m, m.math('ADD', m.math('MULTIPLY', gx, sw), m.maprange(r, 0., 1., -1.2, 1.2)), m.math('ADD', m.math('MULTIPLY', gy, sw), m.maprange(g, 0., 1., -1.2, 1.2)), 0.); N = m.vmath('NORMALIZE', m.vmath('ADD', G['Normal'], sl)); F = m.math('MINIMUM', m.math('MULTIPLY', schlick(m, .026, N), value(m, 'mirror', 1.)), .97); gl = m.node('BsdfGlossy', dict(distribution='GGX'), Color=(1., .985, .96), Roughness=.028, Normal=N)['BSDF']
    see = m.mixshader(m.node('LightPath')['Is Camera Ray'], m.node('BsdfTransparent', Color=(1., .91, .74))['BSDF'], m.node('BsdfRefraction', Color=(1., .93, .78), Roughness=0., IOR=1.30, Normal=N)['BSDF']); cl = m.math('MULTIPLY', m.math('ADD', a1[2], a2[2]), .5); hz = m.math('ADD', m.math('MULTIPLY', value(m, 'haze', .24), m.maprange(cl, .3, .7, .55, 1.45)), m.math('MULTIPLY', m.node('LayerWeight', Blend=.35, Normal=N)['Facing'], .14)); sc = m.node('BsdfDiffuse', Color=m.mix(cl, (.72, .38, .041), (.86, .545, .087)), Normal=(0., 0., 1.))['BSDF']; m.surface(m.mixshader(F, m.mixshader(hz, see, sc), gl)); return m.mat


def mat_film():
    m = C.Mat('film'); F = schlick(m, .024); m.surface(m.mixshader(F, m.node('BsdfTransparent', Color=(1., .965, .89))['BSDF'], m.node('BsdfGlossy', dict(distribution='GGX'), Color=(1., .985, .96), Roughness=.028)['BSDF'])); return m.mat


def mat_splash():
    """For free broth: crowns, ligaments, drops (closed meshes). No world-space maps, warm glow through thin parts."""
    m = C.Mat('broth_splash'); F = schlick(m, .026); th = m.node('LayerWeight', Blend=.35)['Facing']; see = m.mixshader(m.node('LightPath')['Is Camera Ray'], m.node('BsdfTransparent', Color=(1., .86, .60))['BSDF'], m.node('BsdfRefraction', Color=(1., .80, .42), Roughness=0., IOR=1.30)['BSDF']); body = m.mixshader(.5, m.node('BsdfDiffuse', Color=(.95, .47, .085))['BSDF'], m.node('BsdfTranslucent', Color=(1., .55, .12))['BSDF']); m.surface(m.mixshader(F, m.mixshader(m.math('ADD', .34, m.math('MULTIPLY', th, .25)), see, body), m.node('BsdfGlossy', dict(distribution='GGX'), Color=(1., .985, .96), Roughness=.025)['BSDF'])); return m.mat


def mat_oil():
    """Fat lens. The mirrored normal in the diffuse lobe lights the side AWAY from the lamp, the way a real droplet focuses light."""
    m = C.Mat('oil'); r, t, sz = fac(m, 'rim'), fac(m, 'tone'), fac(m, 'size'); N = m.node('NewGeometry')['Normal']; nx, ny, nz = split(m, N); flip = m.vmath('NORMALIZE', xyz(m, m.math('MULTIPLY', nx, -1.7), m.math('MULTIPLY', ny, -1.7), m.math('ADD', nz, .55))); F = m.math('MINIMUM', schlick(m, .036), .62); gold = m.mix(t, (1.55, .98, .215), (1.45, .70, .085)); tint = m.mix(1., m.ramp(m.math('DIVIDE', r, 2.), [(0., (1., .86, .56)), (.36, (1., .80, .44)), (.455, (1., .74, .32)), (.492, (.96, .62, .22)), (.53, (.96, .78, .50)), (.62, (1., .97, .90)), (1., (1., 1., 1.))]), m.mix(t, (1., 1., 1.), (1., .84, .66)), 'MULTIPLY')
    gr = m.maprange(m.node('LayerWeight', Blend=.5, Normal=(0., 0., 1.))['Facing'], .35, .80, smooth=True); gf = m.mix(gr, m.ramp(m.math('DIVIDE', r, 2.), [(0., .10), (.30, .12), (.405, .24), (.462, .62), (.492, .50), (.53, .0)]), m.ramp(m.math('DIVIDE', r, 2.), [(0., .34), (.30, .36), (.405, .62), (.47, .80), (.495, .62), (.53, .0)])); body = m.mixshader(gf, m.node('BsdfTransparent', Color=tint)['BSDF'], m.node('BsdfDiffuse', Color=gold, Normal=flip)['BSDF']); m.surface(m.mixshader(F, body, m.node('BsdfGlossy', dict(distribution='GGX'), Color=(1., .97, .90), Roughness=.018)['BSDF'])); return m.mat


def mat_dew():
    """Clear beads of moisture on the narutomaki."""
    m = C.Mat('dew'); N = m.node('NewGeometry')['Normal']; nx, ny, nz = split(m, N); flip = m.vmath('NORMALIZE', xyz(m, m.math('MULTIPLY', nx, -2.), m.math('MULTIPLY', ny, -2.), nz)); f = fac(m, 'rim'); body = m.mixshader(m.ramp(m.math('DIVIDE', f, 2.), [(0., .05), (.30, .10), (.46, .42), (.50, .12), (.54, 0.)]), m.node('BsdfTransparent', Color=(.985, .95, .885))['BSDF'], m.node('BsdfDiffuse', Color=(1.3, 1.15, .92), Normal=flip)['BSDF']); m.surface(m.mixshader(schlick(m, .024), body, m.node('BsdfGlossy', dict(distribution='GGX'), Color=(1., 1., 1.), Roughness=.02)['BSDF'])); return m.mat


def mat_bubble():
    m = C.Mat('bubble'); F = schlick(m, .030); f = m.node('LayerWeight', Blend=.30)['Facing']; body = m.mixshader(m.math('MULTIPLY', m.math('POWER', f, 2.2), .8), m.node('BsdfTransparent', Color=(1., .96, .88))['BSDF'], m.node('BsdfDiffuse', Color=(.95, .74, .42))['BSDF']); m.surface(m.mixshader(F, body, m.node('BsdfGlossy', Color=(1, 1, 1), Roughness=.03)['BSDF'])); return m.mat


def mat_bowl(im):
    """Glazed porcelain: cream inside with a vermilion raimon band, gold on the lip, indigo with white seigaiha outside, bare clay foot."""
    P, Z, _, K = bowl_marks(); m = C.Mat('bowl'); S, lip = fac(m, 'S'), fac(m, 'lip'); uvm = lambda n: m.node('UVMap', dict(uv_map=n))['UV']; gz = uvm('glaze'); n1, w1, _, speck = grain(m, gz); n2, w2, n3, hole = grain(m, m.vmath('ADD', m.vmath('SCALE', gz, 3.), (.37, .61, 0.))); cream = m.mix(m.maprange(n1, .3, .7), (.74, .635, .475), (.80, .715, .565)); cream = m.mix(m.math('MULTIPLY', speck, .45), cream, (.42, .27, .14))
    # glaze pools in the groove under the lip and thins to a warm edge on the bead
    pool = m.maprange(m.math('ABSOLUTE', m.math('SUBTRACT', S, K['Slip0'] - .06)), .17, .0, smooth=True); cream = m.mix(m.math('MULTIPLY', pool, .55), cream, (.50, .455, .32)); rv = uvm('raimon'); rw = split(m, rv)[1]; rin = m.math('MULTIPLY', m.math('GREATER_THAN', rw, .004), m.math('LESS_THAN', rw, .996)); wob = xyz(m, m.math('MULTIPLY', m.math('SUBTRACT', w1, .5), .010), m.math('MULTIPLY', m.math('SUBTRACT', n2, .5), .050), 0.); ink = m.math('MULTIPLY', m.math('MULTIPLY', image(m, im['raimon'], m.vmath('ADD', rv, wob)), rin), m.maprange(w2, .24, .42, .55, 1.)); ver = m.ramp(ink, [(0., (.86, .30, .16)), (.55, (.70, .085, .024)), (1., (.52, .034, .010))]); inside = m.mix(m.maprange(ink, .02, .55), cream, ver)
    # outside: keep whole scales only: above the top row, show just what lies inside a top-row circle
    ind = m.mix(m.maprange(m.math('ADD', m.math('MULTIPLY', n1, .6), m.math('MULTIPLY', n2, .4)), .32, .68), (.0125, .024, .110), (.030, .060, .230)); wv = uvm('wave'); wu, ww, _ = split(m, wv); X, Y = m.math('MULTIPLY', wu, 8.), m.math('MULTIPLY', m.math('SUBTRACT', ww, 1.), 4.); cell = lambda off: m.math('SUBTRACT', m.math('MULTIPLY', m.math('FRACT', m.math('DIVIDE', m.math('ADD', X, 1. - off), 2.)), 2.), 1.); sq = lambda a: m.math('MULTIPLY', a, a)
    R0 = m.math('ADD', sq(cell(0.)), sq(m.math('MAXIMUM', Y, 0.))); R1 = m.math('ADD', sq(cell(1.)), sq(m.math('MAXIMUM', m.math('ADD', Y, .5), 0.))); keep = m.math('MULTIPLY', m.math('LESS_THAN', m.math('MINIMUM', R0, R1), .984), m.maprange(S, K['Sout'] - .35, K['Sout'] - .75)); slip = m.math('MULTIPLY', m.math('MULTIPLY', image(m, im['seigaiha'], wv), keep), m.maprange(w2, .24, .44, .60, 1.)); mt = split(m, image(m, im['mon'], uvm('mon'), 'CLIP')); slip = m.mix(mt[1], slip, mt[0]); outc = m.mix(slip, ind, (.80, .82, .80))
    foot = m.maprange(m.math('ADD', S, m.math('MULTIPLY', m.math('SUBTRACT', n2, .5), .35)), K['Sout'] - .04, K['Sout'] + .04); outc = m.mix(foot, outc, m.mix(n3, (.40, .305, .215), (.55, .45, .335)))
    # lip: indigo creeps up the outer shoulder, a hand-drawn gold line runs along the crown
    isout = m.maprange(m.math('ADD', lip, m.math('MULTIPLY', m.math('SUBTRACT', n1, .5), 16.)), 16., 8.); col = m.mix(isout, inside, outc); gw = m.math('ADD', m.math('MULTIPLY', m.math('SUBTRACT', n2, .5), 7.), m.math('MULTIPLY', m.math('SUBTRACT', n3, .5), 1.2)); gd = m.math('ABSOLUTE', m.math('SUBTRACT', m.math('ADD', lip, gw), 72.)); gold = m.math('MULTIPLY', m.maprange(gd, 20., 17.5), m.maprange(w2, .14, .20)); col = m.mix(gold, col, m.mix(m.maprange(n1, .35, .65), (1., .640, .195), (1., .740, .300)))
    hole = m.math('MULTIPLY', hole, m.maprange(n1, .46, .60, .12, 1., smooth=True)); col = m.mix(m.math('MULTIPLY', hole, .60), col, (.15, .095, .055)); hh = m.math('SUBTRACT', m.math('ADD', n2, m.math('MULTIPLY', n1, 1.2)), m.math('MULTIPLY', hole, .5)); nb = m.bump(hh, .30, .050); rough = m.mix(foot, m.maprange(n2, .3, .7, .10, .20), .72); rough = m.mix(gold, rough, m.maprange(n2, .3, .7, .19, .27))
    ins = m.math('LESS_THAN', S, K['Slip0']); return finish(m, m.bsdf(connect=False, Base_Color=wet(m, col, m.math('MULTIPLY', ins, .45), ins), Metallic=m.math('MULTIPLY', gold, .68), Roughness=rough, IOR=1.52, Coat_Weight=m.math('MULTIPLY', m.math('SUBTRACT', 1., foot), m.maprange(gold, 0., 1., .9, .0)), Coat_Roughness=.040, Coat_IOR=1.52, Normal=nb), ins)


def materials():
    broth_groups(); T = cache_npz('textures', None, src_hash(*TEX_DEPS, layout=False)); im = {}; f = lambda a: a.astype(np.float32) / 255; float_image('rm_grain', T['grain']); float_image('rm_wave', T['wave']); float_image('rm_egg', T['egg'])
    for k in ('raimon', 'seigaiha', 'naruto', 'naruto2'): im[k] = C.np_image('rm_' + k, f(T[k]), 'Non-Color')
    for k in ('mon', 'nori'): a = f(T[k]); im[k] = C.np_image('rm_' + k, np.concatenate([a, a[..., :1] * 0], -1), 'Non-Color')
    for k in (1, 2, 3): im[f'chashu{k}'] = C.np_image(f'rm_chashu{k}', f(T[f'chashu{k}'])); im[f'chashu{k}'].alpha_mode = 'CHANNEL_PACKED'
    q = dict(noodle=mat_noodle(), egg=mat_egg(), nori=mat_nori(im['nori']), menma=mat_menma(), scallion=mat_scallion(), sesame=mat_sesame(), naruto=mat_naruto('naruto', im['naruto'], 2.45), naruto2=mat_naruto('naruto2', im['naruto2'], 2.03), film=mat_film(), splash=mat_splash(), dew=mat_dew(), oil=mat_oil(), bubble=mat_bubble(), bowl=mat_bowl(im)); q.update({f'chashu{k}': mat_chashu(k, im[f'chashu{k}']) for k in (1, 2, 3)})
    for mt in q.values():                                           # Burley looks the same as the random walk here at a quarter of its cost; and only what the camera sees directly needs it, light bouncing inside the nest does not
        nt = mt.node_tree
        for n in [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED']:
            n.subsurface_method = 'BURLEY'; w = n.inputs['Subsurface Weight']
            if not w.is_linked and w.default_value == 0: continue
            k = nt.nodes.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.name = 'cam_sss'; k.inputs[1].default_value = w.default_value
            if w.is_linked: nt.links.new(w.links[0].from_socket, k.inputs[1])
            nt.links.new(nt.nodes.new('ShaderNodeLightPath').outputs['Is Camera Ray'], k.inputs[0]); nt.links.new(k.outputs[0], w)
    return q, T


# =====================================================================================================================
# 6  build and API
# =====================================================================================================================
def check_winding(co):
    """Report any mesh whose faces point the wrong way (closed bodies by volume, water skins by +Z)."""
    for ob in co.all_objects:
        if ob.type != 'MESH' or ob.name.startswith('NORI'): continue
        me = ob.data; V = C.get_verts(me).astype(float); me.calc_loop_triangles(); T = np.zeros(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get('vertices', T); a, b, c = V[T.reshape(-1, 3)].transpose(1, 0, 2); n = np.cross(b - a, c - a); v = n[:, 2].sum() if ob.name in ('BROTH', 'OIL', 'OIL_SEA', 'PAD_MENISCUS') else (n * a).sum()
        if v < 0: print(f'  WARNING: {ob.name} is inside out ({v:.2f})', flush=True)


def run_precompute():
    r = subprocess.run([os.path.join(ROOT, '.venv', 'bin', 'python'), os.path.abspath(__file__)], capture_output=True, text=True); print(r.stdout[-1500:], r.stderr[-3000:])
    if r.returncode: raise RuntimeError('ramen precompute failed')


def build(parts=('all',), save=True):
    if save: C.reset()
    t0 = time.time(); co = C.coll('RAMEN'); run_precompute(); m, T = materials(); al = 'all' in parts; has = lambda k: al or k in parts; st = []; say = lambda s: print(f'  [{time.time() - t0:5.1f}s] {s}', flush=True)
    if has('bowl'): st.append(make_bowl(co, m))
    if has('noodles'): st += make_noodles(co, m)
    if has('egg'): st += [make_egg('EGG_A', co, m, 0), make_egg('EGG_B', co, m, 7, ooze=1.)]
    if has('chashu'): st += [make_chashu(k, co, m, T) for k in (1, 2, 3)]
    if has('nori'): st += [make_nori(k, co, m) for k in (1, 2, 3)]
    if has('menma'): st.append(make_menma(co, m))
    if has('pad'): st.append(make_pads(co, m)[1])
    say('solids'); bpy.context.view_layer.update()
    if has('garnish') and has('noodles'): drop_garnish(co, m, [o for o in st if o.name != 'BOWL']); say('garnish')
    if has('broth'):
        im, D = contact_maps(st); say('contact map'); ci = C.np_image('rm_contact', im, 'Non-Color'); ci.alpha_mode = 'CHANNEL_PACKED'; m['broth'] = mat_broth(ci, bpy.data.images['rm_wave']); make_broth(co, m)
        if has('oil'): make_floaters(co, m); fl = [(x, y, R * 1.15) for x, y, R in FLOATS]; make_oil(co, m, D, fl); make_oil(co, m, D, fl, sea=True); sw = C.mesh_obj('RAMEN_SWATCH', [(0, 0, 0), (.01, 0, 0), (0, .01, 0)], [(0, 1, 2)], co, m['splash']); sw.hide_render = sw.hide_viewport = True; say('oil and floaters')
    check_winding(co)
    if save: C.save_asset('ramen', co)
    return co


class Ramen:
    """The bowl as shots use it.
        R = Ramen.load()                      # append the asset; everything is parked in the BIBLE geography
        R.bowl R.broth R.pad R.floaters R.oil R.noodles R.toppings    objects (floaters and toppings are lists)
        R.show_nest(False)                    # noodles (and the garnish on them) gone, e.g. from the moment the chopsticks lift them
        R.show_pad(False)                     # s01: open sea, no narutomaki; extra oil closes the gap
        R.pad_free(f)                         # the pad leaves the broth on frame f: drop its meniscus
        R.sea(f0, f1, swell=.018, speed=.5)   # living micro-waves in the shading (RMS slope; on top of any real ripples)
        R.submerge(ob_or_material)            # make a foreign object fade into the broth like the toppings do
        R.murk(1.)                            # how fast things disappear below the surface
        R.mirror(6.)                          # cheat: stronger reflections at steep angles (s04: his face in the broth)
        R.haze(.24)                           # milkiness of the surface layer; .10 = clear and dark, .5 = tonkotsu
        R.deep(density=.16, glow=.9)          # s15: camera under the surface, golden distance fog instead of depth fog"""
    TOP = ('EGG_A', 'EGG_B', 'CHASHU_1', 'CHASHU_2', 'CHASHU_3', 'NARUTO_2', 'NORI_1', 'NORI_2', 'NORI_3', 'MENMA', 'SCALLIONS', 'SESAME')

    def __init__(s, coll):
        s.coll = coll; o = {x.name.split('.')[0]: x for x in coll.all_objects}; s.ob = o; g = o.get; s.bowl, s.broth, s.pad, s.pad_meniscus, s.noodles, s.bed, s.oil, s.oil_sea = (g(k) for k in ('BOWL', 'BROTH', 'PAD', 'PAD_MENISCUS', 'NOODLES', 'NOODLE_BED', 'OIL', 'OIL_SEA')); s.floaters = sorted((x for k, x in o.items() if k.startswith('FLOAT_')), key=lambda x: int(x.name.split('.')[0][6:])); s.toppings = [o[k] for k in s.TOP if k in o]; s.mat = {}
        for x in coll.all_objects:
            for m in (x.data.materials if x.type == 'MESH' else ()):
                if m: s.mat[m.name.split('.')[0]] = m
        s.groups = {k: next((n.node_tree for m in s.mat.values() for n in m.node_tree.nodes if n.type == 'GROUP' and n.node_tree and n.node_tree.name.startswith(k)), None) for k in ('KAERU_WET', 'KAERU_MURK')}; s.groups['KAERU_DEPTH'] = next(n.node_tree for n in s.groups['KAERU_MURK'].nodes if n.type == 'GROUP')

    @classmethod
    def load(cls): return cls(C.load_asset('ramen'))

    def _vis(s, obs, on, f=None):
        for x in obs:
            if x is None: continue
            if f is None: x.hide_render = x.hide_viewport = not on
            else: C.bake_visible(x, [int(f) - 1, int(f)], [not on, on])

    def show_nest(s, on=True, f=None):
        s._vis([s.noodles, s.ob.get('SCALLIONS'), s.ob.get('SESAME')], on, f); t, k = s.knob('broth', 'nest')           # the broth forgets their menisci too
        if f is None: k.default_value = float(on)
        else: C.bake_curve(t, 'nodes["nest"].outputs[0].default_value', 0, [int(f) - 1, int(f)], [float(not on), float(on)], 'CONSTANT')

    def show_pad(s, on=True):
        s._vis([s.pad, s.pad_meniscus, s.ob.get('PAD_DEW')], on); s._vis([s.oil_sea], not on)                # call before Ripples.bake: it moves the oil that is visible

    def pad_free(s, f): s._vis([s.pad_meniscus], False, f)
    def knob(s, group, name): t = s.groups.get(group) or s.mat[group].node_tree; return t, t.nodes[name].outputs[0]

    def sea(s, f0=0, f1=240, swell=.018, speed=.5):
        t, k = s.knob('broth', 'swell'); k.default_value = swell; C.bake_curve(t, 'nodes["time"].outputs[0].default_value', 0, [f0, f1], [0., speed * (f1 - f0) / 24])

    def mirror(s, k=1.): s.knob('broth', 'mirror')[1].default_value = k
    def haze(s, k=.24): s.knob('broth', 'haze')[1].default_value = k
    def murk(s, density=1.): s.knob('KAERU_DEPTH', 'density')[1].default_value = density
    def deep(s, on=True, density=.16, glow=.9): s.knob('KAERU_DEPTH', 'deep')[1].default_value = float(on); s.knob('KAERU_DEPTH', 'deep_density')[1].default_value = density; s.knob('KAERU_MURK', 'deep_glow')[1].default_value = glow

    def submerge(s, *things):
        """Route the surface of the given objects/materials through the broth fog. Safe to call twice."""
        for th in things:
            for m in ([th] if isinstance(th, bpy.types.Material) else [q for q in th.data.materials if q]):
                nt = m.node_tree; out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
                if out is None or not out.inputs['Surface'].is_linked: continue
                src = out.inputs['Surface'].links[0].from_socket
                if src.node.type == 'GROUP' and src.node.node_tree == s.groups['KAERU_MURK']: continue
                n = nt.nodes.new('ShaderNodeGroup'); n.node_tree = s.groups['KAERU_MURK']; nt.links.new(src, n.inputs['Shader']); nt.links.new(n.outputs['Shader'], out.inputs['Surface'])


if __name__ == '__main__':
    if bpy is None: precompute()
    else: build()
