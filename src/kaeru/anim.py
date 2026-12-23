"""Pure-numpy animation toolkit: easing, keyed tracks, pose tracks, noise, springs, verlet chains. No bpy here."""
import math
import numpy as np


# ---- easing: every function maps 0..1 -> 0..1 (some overshoot) ----------------------------------------------------------
def _bounce(u):
    n, d = 7.5625, 2.75
    if u < 1 / d: return n * u * u
    if u < 2 / d: u -= 1.5 / d; return n * u * u + .75
    if u < 2.5 / d: u -= 2.25 / d; return n * u * u + .9375
    u -= 2.625 / d; return n * u * u + .984375


EASE = {
    'lin': lambda u: u, 'hold': lambda u: 0. if u < 1 else 1., 'snap': lambda u: 1. if u > 0 else 0.,
    'io': lambda u: u * u * (3 - 2 * u), 'io3': lambda u: u ** 3 * (u * (u * 6 - 15) + 10),
    'in': lambda u: u * u, 'in3': lambda u: u ** 3, 'in5': lambda u: u ** 5,
    'out': lambda u: 1 - (1 - u) ** 2, 'out3': lambda u: 1 - (1 - u) ** 3, 'out5': lambda u: 1 - (1 - u) ** 5,
    'expo_in': lambda u: 0. if u <= 0 else 2 ** (10 * u - 10), 'expo_out': lambda u: 1. if u >= 1 else 1 - 2 ** (-10 * u),
    'back_out': lambda u: 1 + 2.70158 * (u - 1) ** 3 + 1.70158 * (u - 1) ** 2, 'back_in': lambda u: 2.70158 * u ** 3 - 1.70158 * u * u,
    'elastic': lambda u: 0. if u <= 0 else (1. if u >= 1 else 2 ** (-9 * u) * math.sin((u * 9 - .75) * 2 * math.pi / 3) + 1),
    'bounce': _bounce,
}


def ease(name, u): return EASE[name](min(1., max(0., u)))
def lerp(a, b, u): return a + (b - a) * u
def clamp(x, a=0., b=1.): return min(b, max(a, x))
def ramp(f, f0, f1, name='io'): return ease(name, (f - f0) / (f1 - f0)) if f1 != f0 else float(f >= f0)
def pulse(f, f0, attack, decay):
    """0 -> 1 in `attack` frames, exponential fall over `decay` frames. For flashes, shakes, impacts."""
    d = f - f0
    return 0. if d < 0 else (d / attack if d < attack else math.exp(-3 * (d - attack) / decay))


def norm(v): v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)


def slerp_dir(a, b, u):
    a, b = norm(a), norm(b); d = float(np.clip(a @ b, -1, 1)); t = math.acos(d)
    if t < 1e-4: return norm(lerp(a, b, u))
    if math.pi - t < 1e-3: b = norm(b + np.array([1e-2, 7e-3, 5e-3])); t = math.acos(float(np.clip(a @ b, -1, 1)))
    return (math.sin((1 - u) * t) * a + math.sin(u * t) * b) / math.sin(t)


class Track:
    """Keyed channel of floats or vectors.  Track().key(0,0).key(12,1,'back_out')(6)
    The ease named on a key shapes the segment ARRIVING at it. ease='spline' passes through keys with C1 continuity (arcs, camera paths).
    kind='dir' interpolates unit vectors on the sphere."""
    def __init__(s, keys=None, kind='val'):
        s.K = []; s.kind = kind
        for k in keys or []: s.key(*k)

    def key(s, f, v, e='io'):
        v = np.asarray(v, float) if hasattr(v, '__len__') else float(v); s.K = [k for k in s.K if k[0] != f] + [(float(f), v, e)]; s.K.sort(key=lambda k: k[0]); return s

    def move(s, f0, f1, v, e='io'):
        """Hold the current value until f0, then arrive at v on f1."""
        s.key(f0, s(f0), s._ease_at(f0)); return s.key(f1, v, e)

    def _ease_at(s, f):
        for k in s.K:
            if k[0] >= f: return k[2] if k[2] in ('lin', 'spline') else 'io'
        return 'hold'

    def _tan(s, i):
        K = s.K
        if i <= 0 or i >= len(K) - 1 or K[i + 1][2] != 'spline' or K[i][2] != 'spline':
            # one-sided at spline ends: ease out of a hold
            return 0. * np.asarray(K[i][1])
        a, b, c = K[i - 1], K[i], K[i + 1]; h0, h1 = b[0] - a[0], c[0] - b[0]; d0, d1 = (np.asarray(b[1]) - a[1]) / h0, (np.asarray(c[1]) - b[1]) / h1
        return (d0 * h1 + d1 * h0) / (h0 + h1)

    def __call__(s, f):
        K = s.K
        if not K: return 0.
        if f <= K[0][0]: return K[0][1]
        if f >= K[-1][0]: return K[-1][1]
        i = next(j for j in range(len(K)) if K[j][0] > f); a, b = K[i - 1], K[i]; h = b[0] - a[0]; u = (f - a[0]) / h
        if b[2] == 'spline' and s.kind != 'dir':
            m0, m1 = s._tan(i - 1) * h, s._tan(i) * h; u2, u3 = u * u, u ** 3
            r = (2 * u3 - 3 * u2 + 1) * np.asarray(a[1]) + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * np.asarray(b[1]) + (u3 - u2) * m1
            return float(r) if np.ndim(r) == 0 else r
        w = ease('io' if b[2] == 'spline' else b[2], u); return slerp_dir(a[1], b[1], w) if s.kind == 'dir' else lerp(a[1], b[1], w)


class PoseTrack:
    """A bundle of Tracks, one per pose channel.
        pt = PoseTrack(POSE['stand'])            # base values
        pt.move(10, 16, 'out', hip=(0,0,-.4))    # hold until f10, arrive on f16   <- use this for nearly everything
        pt.pose(20, 26, POSE['kamae'], 'back_out')  # move many channels at once
        pt.set(30, grip='B')                     # step change
        pt.layer(lambda f: dict(hip=(0,0,.02*math.sin(f*.2))))   # additive layer (numeric channels)
        pt.at(f) -> dict"""
    DIRS = {'sw_dir', 'sw_edge', 'sw_wdir', 'sw_wedge'}

    def __init__(s, base): s.T = {}; s.steps = {}; s.layers = []; s.base = dict(base); [s._ch(k) for k in base]

    def _ch(s, k):
        v = s.base.get(k)
        if isinstance(v, str) or v is None:
            s.steps.setdefault(k, [(-1e9, v)]); return None
        if k not in s.T: s.T[k] = Track([(-1e6, v, 'hold')], 'dir' if k in s.DIRS else 'val')
        return s.T[k]

    def move(s, f0, f1, e='io', **ch):
        for k, v in ch.items():
            if isinstance(v, str) or (k in s.steps): s.set(f1, **{k: v}); continue
            if k not in s.base: s.base[k] = v if k in s.DIRS else np.asarray(v, float) * 0.
            s._ch(k).move(f0, f1, v, e)
        return s

    def pose(s, f0, f1, P, e='io', only=None): return s.move(f0, f1, e, **{k: v for k, v in P.items() if only is None or k in only})

    def key(s, f, e='spline', **ch):
        """Raw key (no hold). Use a run of these with 'spline' for continuous paths such as pos."""
        for k, v in ch.items():
            if k not in s.base: s.base[k] = v
            t = s._ch(k)
            if len(t.K) == 1 and t.K[0][0] < -1e5: t.K = []
            t.key(f, v, e)
        return s

    def set(s, f, **ch):
        for k, v in ch.items():
            if isinstance(v, str) or v is None or k in s.steps: s.base.setdefault(k, v); s.steps.setdefault(k, [(-1e9, s.base[k])]); s.steps[k] = sorted([x for x in s.steps[k] if x[0] != f] + [(f, v)], key=lambda x: x[0])
            else:
                if k not in s.base: s.base[k] = np.asarray(v, float) * 0.
                t = s._ch(k); t.key(f - 1e-3, t(f), 'hold'); t.key(f, v, 'snap')
        return s

    def layer(s, fn): s.layers.append(fn); return s

    def at(s, f):
        P = {k: t(f) for k, t in s.T.items()}
        for k, st in s.steps.items(): P[k] = [v for (g, v) in st if g <= f + 1e-6][-1]
        for fn in s.layers:
            for k, v in (fn(f) or {}).items(): P[k] = (np.asarray(P.get(k, 0.), float) + np.asarray(v, float)) if np.ndim(v) or np.ndim(P.get(k, 0.)) else P.get(k, 0.) + v
        return P


# ---- signals --------------------------------------------------------------------------------------------------------------
def noise1(x, seed=0):
    """Smooth value noise in [-1,1]; vectorised."""
    x = np.asarray(x, float) + seed * 37.17; i = np.floor(x); u = x - i; u = u * u * u * (u * (u * 6 - 15) + 10)
    h = lambda n: 2 * np.modf(np.abs(np.sin(n * 127.1 + seed * 311.7) * 43758.5453))[0] - 1
    return h(i) * (1 - u) + h(i + 1) * u


def fbm1(x, seed=0, octaves=3): return sum(noise1(np.asarray(x) * 2 ** o, seed + 11 * o) * .5 ** o for o in range(octaves)) / (2 - .5 ** (octaves - 1))


def spring(target, freq=3., zeta=.45, fps=24, sub=8, x0=None):
    """Second-order follow of a per-frame signal (F,) or (F,D): overshoot and settle, for secondary motion."""
    T = np.asarray(target, float); w = 2 * math.pi * freq; dt = 1 / (fps * sub); x = np.array(T[0] if x0 is None else x0, float); v = x * 0; out = [x.copy()]
    for i in range(1, len(T)):
        for k in range(sub):
            t = T[i - 1] + (T[i] - T[i - 1]) * (k + 1) / sub; v = v + dt * (w * w * (t - x) - 2 * zeta * w * v); x = x + dt * v
        out.append(np.array(x))
    return np.array(out)


def chain(root, dirs, n, seg, fps=24, sub=10, gravity=(0, 0, -60), drag=2.0, stiff=0.0, wind=None, spheres=None, warm=24, iters=12):
    """Verlet ribbon/rope. root (F,3) pinned point, dirs (F,3) rest direction at the root, n segments of length seg.
    wind(f, P)->accel (n+1,3); spheres = list of (centres (F,3), radius). Returns (F,n+1,3). `stiff` 0..1 pulls towards the rest direction near the root."""
    root = np.asarray(root, float); dirs = np.asarray(dirs, float); F = len(root); dt = 1 / (fps * sub); g = np.asarray(gravity, float)
    P = root[0] + np.outer(np.arange(n + 1) * seg, norm(dirs[0])); Q = P.copy(); out = np.zeros((F, n + 1, 3)); w = stiff * np.linspace(1, 0, n + 1) ** 1.5
    for fi in range(-warm, F):
        a, b = max(fi - 1, 0), max(fi, 0)
        for k in range(sub):
            u = (k + 1) / sub; r = root[a] + (root[b] - root[a]) * u; d = norm(dirs[a] + (dirs[b] - dirs[a]) * u); acc = np.tile(g, (n + 1, 1))
            if wind is not None: acc = acc + wind(fi + u, P)
            V = (P - Q) * math.exp(-drag * dt); Q = P.copy(); P = P + V + acc * dt * dt
            if stiff > 0:
                R = r + np.outer(np.arange(n + 1) * seg, d); P += (R - P) * (w * (60 * dt))[:, None].clip(0, 1)
            P[0] = r; P[1] = r + d * seg if stiff > .5 else P[1]
            for _ in range(iters):
                for j in range(n):
                    e = P[j + 1] - P[j]; l = math.sqrt(e @ e) + 1e-9; c = e * (1 - seg / l)
                    if j == 0: P[1] -= c
                    else: P[j] += .5 * c; P[j + 1] -= .5 * c
                if spheres:
                    for cs, rad in spheres:
                        c0 = np.asarray(cs, float); c0 = c0[a] + (c0[b] - c0[a]) * u if c0.ndim == 2 else c0; e = P[1:] - c0; l = np.linalg.norm(e, axis=1, keepdims=True); hit = l[:, 0] < rad
                        P[1:][hit] = c0 + e[hit] / (l[hit] + 1e-9) * rad
        if fi >= 0: out[fi] = P
    return out


def ballistic(p0, p1, f0, f1, height):
    """Jump arc: returns fn(f)->pos, passing p0 at f0 and p1 at f1 with its apex `height` above the higher end."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); top = max(p0[2], p1[2]) + height; a, b = math.sqrt(top - p0[2]), math.sqrt(top - p1[2]); ua = a / (a + b)
    def fn(f):
        u = clamp((f - f0) / (f1 - f0)); z = top - (top - p0[2]) * (1 - u / ua) ** 2 if u < ua else top - (top - p1[2]) * ((u - ua) / (1 - ua)) ** 2
        return np.array([*(p0[:2] + (p1[:2] - p0[:2]) * u), z])
    return fn


def rim_point(angle_deg, r=10.3, z=8.2):
    """World position on the bowl rim. angle 0 = +X, 90 = +Y (kitchen), -90 = -Y (diner)."""
    a = math.radians(angle_deg); return np.array([r * math.cos(a), r * math.sin(a), z])


def yaw_to(d):
    """Frog yaw (degrees) that faces world direction d. yaw 0 faces -Y, 90 faces +X."""
    return math.degrees(math.atan2(d[0], -d[1]))
