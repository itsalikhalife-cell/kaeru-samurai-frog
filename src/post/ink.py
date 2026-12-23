"""KAERU ink department: the sumi-e sequences (title 蛙侍, s17 "The cut", s21 end card).

    .venv/bin/python src/post/ink.py [title|s17|s21|all] [asset]      frames to build/ink/, clips to build/preview/ink/
    .venv/bin/python src/post/ink.py mattes [asset]                   only the black silhouettes from the 3D rig
    .venv/bin/python src/post/ink.py tip                              trial: title and s17 written with the hairy tip of s21 (TIP), into build/ink_tip/

asset = a frog in build/assets (default 'frog'; until that file exists the first of STAND_IN is used). s17 and s21 re-render their mattes by
themselves whenever the .blend, rig.py or the acting changes: SLASH below for s17, src/post/ink_frog.py for the frog of s21 (SIT, LEAP and TUCK are
the poses of an older end card; they stay, because they belong to the key of the mattes of s17). Timing and layout live in TITLE, CUT and END, the
lettering in KAERU(), SAMURAI() and TSUDZUKU() (src/audio/foley.py reads the first three, so the brush sounds follow the strokes).

Nothing here is a font with a filter. Every kanji, the noodles, the sun, the chopsticks and the big cut are painted by a brush simulation:
a leaf-shaped tuft of a few hundred bristles is dragged along pressure/speed curves, every bristle carries its own ink, runs dry (hihaku),
skips over the tooth of the paper, pools where the brush rests and wicks into the washi fibres.
"""
import sys, os, math
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = os.path.join(ROOT, 'build', 'ink'); PREV = os.path.join(ROOT, 'build', 'preview', 'ink')
W, H = 2560, 1072
try: import bpy; BLENDER = True
except ImportError: BLENDER = False

if not BLENDER:
    os.environ.setdefault('NUMBA_NUM_THREADS', '4')
    import cv2
    from numba import njit, prange
    from scipy import ndimage as ndi
    from scipy.interpolate import CubicSpline
    cv2.setNumThreads(4)
else:
    def njit(*a, **k): return (lambda f: f) if not (a and callable(a[0])) else a[0]
    prange = range


# ======================================================================================================================
#  noise and small maths
# ======================================================================================================================
def smooth(a, b, x): x = np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def lerp(a, b, u): return a + (b - a) * u
def clamp(x, a=0., b=1.): return min(b, max(a, x))
def io(u): u = clamp(u); return u * u * (3 - 2 * u)
def out3(u): return 1 - (1 - clamp(u)) ** 3
def hexc(s): s = s.lstrip('#'); return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255


@njit(cache=True, inline='always')
def _hash(ix, iy, s):
    n = (ix * 374761393 + iy * 668265263 + s * 974634777) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / 16777215.0


@njit(cache=True)
def vnoise(x, y, s):
    """Smooth value noise in 0..1."""
    ix, iy = math.floor(x), math.floor(y); u, v = x - ix, y - iy; ix, iy = int(ix), int(iy); u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v)
    a = _hash(ix, iy, s); b = _hash(ix + 1, iy, s); c = _hash(ix, iy + 1, s); d = _hash(ix + 1, iy + 1, s)
    return (a + (b - a) * u) * (1 - v) + (c + (d - c) * u) * v


def field(h, w, cell, seed, octaves=1, gain=.5, stretch=(1., 1.), rot=None):
    """Fast smooth random field, zero mean, unit variance. cell = feature size in px, stretch = (x, y) multipliers.
    rot = degrees the lattice is turned by (each octave a little further), so that slopes never line up with the edges of the frame."""
    if rot is not None:
        r = np.random.default_rng(seed); o = np.zeros((h, w), np.float32); a = 1.; R = math.hypot(h, w) / 2
        for k in range(octaves):
            cx, cy = max(1., cell * stretch[0]), max(1., cell * stretch[1]); g = r.standard_normal((int(2 * R / cy) + 6, int(2 * R / cx) + 6)).astype(np.float32); t = math.radians(rot + 37 * k); c, s_ = math.cos(t), math.sin(t); ox, oy = 2 + r.random() + R / cx, 2 + r.random() + R / cy
            f = lambda X, Y: (((X - w / 2) * c + (Y - h / 2) * s_) / cx + ox, ((Y - h / 2) * c - (X - w / 2) * s_) / cy + oy)
            if min(cx, cy) > 40: q = 8; X, Y = np.meshgrid(np.arange(w // q + 3) * q, np.arange(h // q + 3) * q); X, Y = f(X, Y); v = cv2.warpAffine(ndi.map_coordinates(g, [Y, X], order=3, mode='nearest'), np.float32([[q, 0, 0], [0, q, 0]]), (w, h), flags=cv2.INTER_LINEAR)
            else: (u0, v0), (u1, v1), (u2, v2) = f(0, 0), f(1, 0), f(0, 1); v = cv2.warpAffine(g, np.float64([[u1 - u0, u2 - u0, u0], [v1 - v0, v2 - v0, v0]]), (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
            o += a * v; a *= gain; cell *= .5
        return (o - o.mean()) / (o.std() + 1e-9)
    r = np.random.default_rng(seed); o = np.zeros((h, w), np.float32); a = 1.
    for k in range(octaves):
        cx, cy = max(1., cell * stretch[0]), max(1., cell * stretch[1]); g = r.standard_normal((int(h / cy) + 4, int(w / cx) + 4)).astype(np.float32)
        ox, oy = .5 + r.random(), .5 + r.random()
        if min(cx, cy) > 40:                                              # warpAffine snaps to 1/32 of a cell, which shows as steps on big soft blotches
            q = 8; X, Y = np.meshgrid((np.arange(w // q + 3) * q) / cx + ox, (np.arange(h // q + 3) * q) / cy + oy); v = ndi.map_coordinates(g, [Y, X], order=3, mode='nearest'); v = cv2.warpAffine(v, np.float32([[q, 0, 0], [0, q, 0]]), (w, h), flags=cv2.INTER_LINEAR)
        else: v = cv2.warpAffine(g, np.float32([[cx, 0, -cx * ox], [0, cy, -cy * oy]]), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        o += a * v; a *= gain; cell *= .5
    return (o - o.mean()) / (o.std() + 1e-9)


# ======================================================================================================================
#  the brush
# ======================================================================================================================
@njit(cache=True, fastmath=True)
def _drag(D, U, T, tooth, X, Y, R, L, CA, SA, P, TM, Q, LOAD, SPD, ba, bw, lift, bq, brad, bph, ds, soft, seed, streak, tooth_amt, edge_dry):
    """Drag a tuft along a path. D ink density (+=), U density weighted by wetness (+=), T first-contact time (min).
    One row per path sample, one entry per bristle. ba,bw: bristle position in the leaf footprint (axial, lateral).
    LOAD: ink reserve along the path, 1 = dripping, 0 = bone dry."""
    h, w = D.shape; nb = len(ba); n = len(X)
    for i in range(nb):
        s = 0.; wob = bph[i]
        for k in range(n):
            s += ds; c = P[k] - lift[i] * (1.15 - min(1., LOAD[k]))
            if c <= 0.: continue
            j = (vnoise(s * .011 + wob, i * 7.7, seed + 5) - .5) * .10 + (vnoise(s * .05 + wob, i * 3.1, seed + 6) - .5) * .035
            la = bw[i] + j; ax = ba[i]
            lx = ax * L[k] if ax > 0 else ax * R[k] * .92
            x = X[k] + CA[k] * lx - SA[k] * la * R[k]; y = Y[k] + SA[k] * lx + CA[k] * la * R[k]
            # streaks: bristle clumps that share ink, coherent across the tuft and slowly changing along the stroke
            lat = bw[i] * streak
            st = .46 * vnoise(lat * .22 + 9.1, s * .0016 + 3.3, seed) + .30 * vnoise(lat * .62, s * .0028, seed + 1) + .24 * vnoise(lat * 1.55, s * .0052, seed + 2)
            e = abs(la); a = LOAD[k] * 1.55 - .55 + (st - .5) * 2.1 - edge_dry * e * e * e * e * (.35 + SPD[k])
            wet = a / soft
            if wet <= 0.: continue
            if wet > 1.: wet = 1.
            r = brad[i] * (.72 + .5 * wet); q = Q[k] * bq[i] * wet * ds / r; tt = TM[k]; lw = min(1.4, max(0., LOAD[k]))
            thr = 1. - wet * (1.25 + .9 * LOAD[k]) * (1.08 - .30 * SPD[k])
            x0 = int(x - r - 1); x1 = int(x + r + 2); y0 = int(y - r - 1); y1 = int(y + r + 2)
            if x0 < 0: x0 = 0
            if y0 < 0: y0 = 0
            if x1 > w: x1 = w
            if y1 > h: y1 = h
            for yy in range(y0, y1):
                for xx in range(x0, x1):
                    dx = xx + .5 - x; dy = yy + .5 - y; d = r + .5 - math.sqrt(dx * dx + dy * dy)
                    if d <= 0: continue
                    if d > 1.: d = 1.
                    if thr > 0.:
                        g = (tooth[yy, xx] - thr * tooth_amt) * 7.
                        if g <= 0: continue
                        if g < 1.: d *= g
                    D[yy, xx] += q * d; U[yy, xx] += q * d * lw
                    if tt < T[yy, xx]: T[yy, xx] = tt


@njit(cache=True, fastmath=True, inline='always')
def _cap(u, v, r1, r2, l):
    """Signed distance to a tapered capsule along +v, radius r1 at 0 and r2 at l. u >= 0 is the lateral coordinate."""
    b = min(.98, max(-.98, (r1 - r2) / l)); a = math.sqrt(1 - b * b); q = -b * u + a * v
    if q < 0: return math.sqrt(u * u + v * v) - r1
    if q > a * l: return math.sqrt(u * u + (v - l) * (v - l)) - r2
    return u * a + v * b - r1


@njit(cache=True, fastmath=True)
def _body(E, T, X, Y, R, TL, HL, CA, SA, TM, every):
    """Outline of the pressed tuft: running minimum of the signed distance to a leaf (long pointed tip, short blunt heel) along the path."""
    h, w = E.shape; n = len(X)
    for k in range(0, n, every):
        r = R[k] * .93; tl = TL[k]; hl = HL[k]; m = 5.
        if r < .8: continue
        tx = X[k] + CA[k] * tl; ty = Y[k] + SA[k] * tl; g = max(r, hl + r * .4)
        x0 = max(0, int(min(X[k] - g, tx) - m)); x1 = min(w, int(max(X[k] + g, tx) + m + 1)); y0 = max(0, int(min(Y[k] - g, ty) - m)); y1 = min(h, int(max(Y[k] + g, ty) + m + 1)); tt = TM[k]
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                px = xx + .5 - X[k]; py = yy + .5 - Y[k]; v = px * CA[k] + py * SA[k]; u = abs(-px * SA[k] + py * CA[k])
                d = min(_cap(u, v, r, .6, tl), _cap(u, -v, r, r * .34, hl))
                if d < E[yy, xx]: E[yy, xx] = d
                if d < .5 and tt < T[yy, xx]: T[yy, xx] = tt


def pts_fill(pts):
    """Every control point becomes (x, y, pressure, speed, hold[, 'c'])."""
    o = []
    for p in pts:
        q = [float(v) for v in p if not isinstance(v, str)]; q += [1., 0.][len(q) - 3:]; o.append(tuple(q) + (('c',) if isinstance(p[-1], str) else ()))
    return o


def spline(pts, step):
    """pts: [(x, y, *attrs)], a trailing 'c' marks a sharp corner. Returns samples (n, 2 + attrs) about `step` apart, and the length."""
    from scipy.interpolate import PchipInterpolator
    seg, segs, out = [], [], []
    for p in pts:
        c = isinstance(p[-1], str); q = [float(v) for v in (p[:-1] if c else p)]; seg.append(q)
        if c and len(seg) > 1: segs.append(seg); seg = [q]
    if len(seg) > 1: segs.append(seg)
    for sg in segs:
        a = np.array(sg); u = np.concatenate([[0], np.cumsum(np.maximum(np.linalg.norm(np.diff(a[:, :2], axis=0), axis=1), 1e-3) ** .75)]); uu = np.linspace(0, u[-1], max(24, 40 * len(a)))
        xy = CubicSpline(u, a[:, :2], bc_type='natural')(uu) if len(a) > 2 else np.stack([np.interp(uu, u, a[:, i]) for i in (0, 1)], 1)
        at = PchipInterpolator(u, a[:, 2:])(uu) if len(a) > 2 else np.stack([np.interp(uu, u, a[:, i]) for i in range(2, a.shape[1])], 1)
        A = np.concatenate([xy, at], 1); out.append(A if not out else A[1:])
    A = np.concatenate(out); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(A[:, :2], axis=0), axis=1))]); n = max(4, int(s[-1] / step)); ss = np.linspace(0, s[-1], n)
    return np.stack([np.interp(ss, s, A[:, i]) for i in range(A.shape[1])], 1), s[-1]


class Stroke:
    """One brush stroke.
    pts   [(x, y, p[, v[, hold]][, 'c'])]  p = pressure 0..1+ (half width = p * w), v = relative speed (1 = cruising), hold 0..1 keeps the tuft at its entry angle, 'c' = corner
    w     half width in px at p = 1      load  (ink reserve at the start, at the end): 1.2 dripping, .75 first streaks, .3 ragged, 0 bone dry      phi  direction of the tip at entry, degrees (y down)
    t0, dur  time window in frames       squeeze  how much extra ink pressure presses out of the belly"""
    def __init__(s, pts, w=40., load=(1.3, .9), phi=-135., t0=0., dur=1., tail=1.55, seed=1, n=None, q=1., edge=.55, lag=1.0, soft=.34, streak=None, tooth=1., ink=3.4, squeeze=.35, heel=.80, human=1., soak=.55):
        s.__dict__.update(pts=pts_fill(pts), w=w, load=load, phi=phi, t0=t0, dur=dur, tail=tail, seed=seed, n=n, q=q, edge=edge, lag=lag, soft=soft, streak=streak, tooth=tooth, ink=ink, squeeze=squeeze, heel=heel, human=human, soak=soak)

    def bounds(s, pad=0.):
        A, _ = spline(s.pts, 2.); r = (A[:, 2].max() * s.w) * (1 + .6 * s.tail) + pad; return A[:, 0].min() - r, A[:, 1].min() - r, A[:, 0].max() + r, A[:, 1].max() + r

    def draw(s, D, U, E, T, tooth, ss=2., ox=0., oy=0.):
        """Paint into D/U/E/T (canvas px = (x - ox) * ss). Returns the sampled path for splatter and sheen."""
        A, ln = spline([(p[0] * ss, p[1] * ss, *p[2:]) for p in s.pts], max(.8, min(2.2, s.w * ss * .02))); n = len(A); X, Y, P, V, HOLD = A.T; X = X - ox * ss; Y = Y - oy * ss; ds = ln / max(n - 1, 1); S = np.arange(n) * ds / ss
        nz = lambda f, o: np.array([vnoise(q * f / s.w + 3.7, o * 5.3 + .5, s.seed + 77) - .5 for q in S]); P = np.maximum(P * (1 + .16 * s.human * nz(.55, 1)), 0); X = X + s.human * s.w * ss * .11 * nz(.33, 2); Y = Y + s.human * s.w * ss * .11 * nz(.33, 3)      # a living hand
        dx, dy = np.gradient(X), np.gradient(Y); head = np.unwrap(np.arctan2(dy, dx)); R = np.maximum(P * s.w * ss, .6); phi = np.empty(n); a = p0 = math.radians(s.phi)
        for k in range(n):                                               # the tuft trails behind the motion with a lag of about its own width
            d = (head[k] + math.pi - a + math.pi) % (2 * math.pi) - math.pi; d0 = (p0 - a + math.pi) % (2 * math.pi) - math.pi; hld = clamp(HOLD[k]); a += (d * (1 - hld) + d0 * hld) * min(1., ds / (s.lag * max(R[k], 2.))); phi[k] = a
        Vn = np.maximum(V, .03); tm = np.concatenate([[0], np.cumsum(.5 * (1 / Vn[1:] + 1 / Vn[:-1]))]); TM = s.t0 + s.dur * tm / tm[-1]
        used = np.cumsum(.35 + .65 * P); LOAD = s.load[0] + (s.load[1] - s.load[0]) * used / used[-1]; pm = ndi.uniform_filter1d(P, max(3, int(6 * s.w * ss / ds)), mode='nearest'); LOAD = LOAD + s.squeeze * (P - pm) + s.soak * (1 - np.clip(V / .75, 0, 1))      # pressing and dwelling both wring ink out of the belly
        SPD = np.clip(V, 0, 1.6); nb = s.n or int(np.clip(s.w * ss * 3.4, 40, 1800)); r = np.random.default_rng(s.seed)
        ax = r.uniform(-1, 1, nb); lat = np.where(ax < 0, np.sqrt(np.maximum(0, 1 - ax ** 2)), np.maximum(0, 1 - ax) ** .72 * (1 + .55 * ax)); u = (np.arange(nb) + r.random(nb)) / nb * 2 - 1; r.shuffle(u); bw = u * lat
        stray = r.random(nb) < .035; bw = np.where(stray & (np.abs(bw) > .5), bw * r.uniform(1.03, 1.16, nb), bw); lift = (.10 + .9 * np.abs(bw)) * r.random(nb) * .30
        bq = r.uniform(.55, 1.45, nb); br = np.clip(s.w * ss * .021, .85, 2.6) * r.uniform(.75, 1.35, nb); over = nb * 2 * br.mean() / (2 * s.w * ss) * 1.55
        _drag(D, U, T, tooth, X, Y, R, R * s.tail, np.cos(phi), np.sin(phi), P, TM, s.q * s.ink / over * (.72 + .55 / (.35 + Vn)), LOAD, SPD, ax, bw, lift, bq, br, r.random(nb) * 90, ds, s.soft, s.seed * 13, s.streak or s.w * .62, s.tooth, s.edge)
        _body(E, T, X, Y, R, R * s.tail, R * s.heel, np.cos(phi), np.sin(phi), TM, max(1, int(s.w * ss * .035 / ds)))
        return dict(X=X / ss + ox, Y=Y / ss + oy, P=P, T=TM, head=head, V=V, S=S, LOAD=LOAD, w=s.w)


def fuse(D, U, E, tooth, ss=2., rough=1., seed=0):
    """Wet ink pulls itself together: where the brush was loaded, gaps close and the outline is the pressed tuft itself, nibbled by the paper. Dry streaks stay open.
    Returns coverage 0..1 and wetness 0..1."""
    k = lambda a, sg: cv2.GaussianBlur(a, (0, 0), sg); h, w = D.shape
    Db = k(D, .9 * ss); D2 = k(D, 2.2 * ss); wet = np.clip(k(U, 2.2 * ss) / (D2 + .02), 0, 1.4)
    e = E + rough * ss * (.62 * field(h, w, 7 * ss, seed + 21, 2) + 1.5 * (tooth - .5)) * .55 + .45 * ss
    body = smooth(.6 * ss, -.5 * ss, e) * smooth(0, .22, np.minimum(Db, 1.6) * .42 + wet * 1.35 - 1.02)
    return np.maximum((1 - np.exp(-1.5 * D)) * smooth(2.6 * ss, .6 * ss, E), body), smooth(.5, .95, wet) * body


def tooth_map(h, w, seed=3):
    """Height of the paper surface in 0..1 (uniform histogram): fibres, felt marks and grain. High spots catch a dry brush first."""
    from scipy.special import erf
    a = .55 * field(h, w, 5.5, seed, 2, stretch=(1.5, .8)) + .75 * field(h, w, 2.3, seed + 1) + .45 * field(h, w, 14, seed + 2, stretch=(2.2, .7)); return (.5 + .5 * erf(a / a.std() / math.sqrt(2))).astype(np.float32)


# ======================================================================================================================
#  stroke archetypes (em units, 1000 = one character; w = half width)
# ======================================================================================================================
def heng(x0, y0, x1, y1, w, mid=.64, bow=8, v=1.2, head=.86, end='stop', foot=.84, nose=1.0):
    """Horizontal: the tip bites in at 45 degrees, the arm lifts and hurries. end: 'stop' sits down on the far shoulder, 'lift' leaves the paper running, 'turn' whips back towards the next stroke."""
    dx, dy = x1 - x0, y1 - y0; at = lambda u, o=0.: (x0 + dx * u, y0 + dy * u - bow * math.sin(math.pi * u) + o * w); l = math.hypot(dx, dy); a = min(.30, 1.9 * w / l); b = min(.30, 1.4 * w / l)
    p = [(x0 - .95 * w * nose, y0 - .70 * w * nose, .05, .7, 1), (x0 - .30 * w, y0 - .10 * w, .58, .5, .9), (x0 + .25 * w, y0 + .12 * w, head, .4, .6), (*at(a, .03), (head + mid) * .5, .9, 0), (*at(.5), mid, v, 0)]
    if end == 'lift': return p + [(*at(.74), mid * 1.08, v * 1.15, 0), (*at(.90), mid * 1.06, v * 1.3, 0), (*at(.98), mid * .84, v * 1.5, 0), (*at(1.05), .0, v * 1.6, 0)]
    if end == 'turn': return p + [(*at(1 - b), mid * .98, v * .9, 0), (x1 - .50 * w, y1 - .14 * w, mid * .95, .7, .6), (x1 + .02 * w, y1 + .02 * w, foot, .4, .9), (x1 - .02 * w, y1 + .34 * w, foot * .72, .7, .5), (x1 - .62 * w, y1 + .82 * w, .30, 1.3, 0), (x1 - 1.25 * w, y1 + 1.15 * w, 0., 1.8, 0)]
    return p + [(*at(1 - b), mid * .98, v * .9, 0), (x1 - .52 * w, y1 - .06 * w, mid * .98, .7, .7), (x1 - .08 * w, y1 + .05 * w, .5 * (mid + foot), .45, 1), (x1 + .18 * w, y1 + .18 * w, foot, .3, 1), (x1 + .04 * w, y1 + .20 * w, foot * .85, .5, 1)]


def shu(x0, y0, x1, y1, w, mid=.72, end='stop', v=1.1, head=.90, bow=0, nose=1.0, foot=.84):
    """Vertical. end: 'stop' pressed foot, 'needle' torn off to a point, or 'hook' flicked to the left."""
    at = lambda u: (x0 + (x1 - x0) * u + bow * math.sin(math.pi * u), y0 + (y1 - y0) * u); l = math.hypot(x1 - x0, y1 - y0); a = min(.34, 2.0 * w / l)
    p = [(x0 - 1.15 * w * nose, y0 - .75 * w * nose, .05, .7, 1), (x0 - .42 * w, y0 - .12 * w, .56, .5, .9), (x0 + .08 * w, y0 + .30 * w, head, .4, .6), (*at(a), (head + mid) * .5, .9, 0), (*at(.55), mid, v, 0)]
    if end == 'needle': return p + [(*at(.76), mid * .90, v * 1.25, 0), (*at(.91), mid * .60, v * 1.5, 0), (*at(1.), 0., v * 1.8, 0)]
    if end == 'hook': return p + [(*at(.82), mid * 1.02, v * .8, 0), (x1 - .02 * w, y1 - .42 * w, .90, .35, .1), (x1 - .30 * w, y1 - .06 * w, .98, .25, .0), (x1 - .78 * w, y1 - .10 * w, .74, .7, 0), (x1 - 1.6 * w, y1 - .55 * w, .40, 1.3, 0), (x1 - 2.9 * w, y1 - 1.45 * w, 0., 1.8, 0)]
    return p + [(*at(1 - a * .8), mid * 1.0, v * .8, 0), (x1 + .03 * w, y1 - .35 * w, foot * .96, .4, .3), (x1 + .06 * w, y1 - .04 * w, foot, .3, .8), (x1 - .12 * w, y1 - .06 * w, foot * .8, .5, .9)]


def na_dot(x0, y0, x1, y1, w, end=1.0, sag=.12):
    """Dot: lands on a point, leans into its belly, stops dead."""
    dx, dy = x1 - x0, y1 - y0; n = lambda u, o: (x0 + dx * u + dy * o, y0 + dy * u - dx * o)
    return [(x0, y0, .05, .8, 1), (*n(.32, sag * .8), .46, .7, .4), (*n(.66, sag), .84, .5, .3), (*n(.90, sag * .3), end, .35, .5), (*n(.84, -.02), end * .85, .5, .7)]


def pie(x0, y0, x1, y1, w, bow=.10, head=.94, v=1.3, tail=.36):
    """Left-falling sweep: heavy head, long bend, torn to a point."""
    dx, dy = x1 - x0, y1 - y0; at = lambda u: (x0 + dx * u - dy * bow * math.sin(math.pi * u), y0 + dy * u + dx * bow * math.sin(math.pi * u))
    return [(x0 - .85 * w, y0 - .85 * w, .05, .7, 1), (x0 - .20 * w, y0 - .15 * w, .60, .5, .9), (*at(.09), head, .5, .4), (*at(.30), .82, 1.0, 0), (*at(.56), .68, v, 0), (*at(.80), tail, v * 1.3, 0), (*at(1.), 0., v * 1.7, 0)]


def ti(x0, y0, x1, y1, w):
    """Rising flick: pressed root, launched to the upper right."""
    at = lambda u: (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u + .22 * w * math.sin(math.pi * u))
    return [(x0 - .75 * w, y0 - .95 * w, .05, .7, 1), (x0 - .18 * w, y0 - .22 * w, .62, .45, .9), (x0 + .34 * w, y0 + .04 * w, .92, .4, .4), (*at(.34), .70, .9, 0), (*at(.62), .46, 1.3, 0), (*at(.84), .22, 1.7, 0), (*at(1.), 0., 2.0, 0)]


def zhe(x0, y0, x1, y1, x2, y2, w, mid=.60, down=.84):
    """Horizontal that folds into a vertical: climb to the shoulder, sit, pull down."""
    at = lambda u: (x1 + (x2 - x1) * u, y1 + (y2 - y1) * u)
    return [(x0 - .5 * w, y0 - .4 * w, .05, .7, 1), (x0 + .1 * w, y0, .60, .6, .8), (x0 + (x1 - x0) * .45, y0 + (y1 - y0) * .45 - .08 * w, mid, 1.1, 0), (x1 - .85 * w, y1 - .14 * w, mid * .95, .8, .5), (x1 - .32 * w, y1 - .16 * w, mid * 1.05, .5, 1), (x1 + .02 * w, y1 + .20 * w, .98, .35, .9),
            (*at(.42), down, .8, .0), (*at(.78), down * .92, .9, 0), (*at(.97), down * .96, .5, .2), (x2 - .10 * w, y2, down * .7, .6, .5)]


# ======================================================================================================================
#  lettering: centrelines in em units, drawn in the correct stroke order. (points, w, ink (start, end), duration, pause before)
# ======================================================================================================================
def KAERU():
    """蛙, 12 strokes: 虫 (6) then 圭 (6)."""
    return [
        (shu(104, 322, 146, 560, 42, mid=.78, foot=.74, v=1.), 42, (1.30, .95), 1.5, 0),
        (zhe(150, 326, 380, 276, 356, 520, 46, mid=.60, down=.84), 46, (1.15, .80), 2.2, .8),
        (heng(168, 528, 344, 494, 34, mid=.70, bow=2, head=.74, foot=.62, nose=.5), 34, (.95, .75), 1.1, .6),
        (shu(268, 106, 256, 810, 54, mid=.76, foot=.72, bow=-6), 54, (1.05, .50), 2.3, 1.0),
        (ti(56, 872, 446, 726, 50), 50, (1.15, .55), 1.6, .8),
        (na_dot(334, 640, 462, 836, 58), 58, (1.35, 1.1), 1.3, .7),
        (heng(530, 268, 872, 206, 42, mid=.66, end='turn', foot=.78), 42, (1.25, .80), 1.8, 1.3),
        (shu(700, 68, 692, 450, 58, mid=.80, foot=.66), 58, (1.05, .64), 1.6, .7),
        (heng(478, 486, 952, 402, 46, mid=.64, bow=8, foot=.80), 46, (1.0, .56), 1.9, .7),
        (heng(534, 676, 884, 616, 40, mid=.68, bow=5, end='turn', foot=.76), 40, (1.05, .66), 1.6, .7),
        (shu(704, 516, 694, 884, 56, mid=.80, foot=.66), 56, (.98, .60), 1.5, .6),
        (heng(396, 944, 1022, 852, 76, mid=.68, bow=14, v=1.5, head=.90, end='lift'), 76, (1.02, .20), 3.4, 1.4)]


def SAMURAI():
    """侍, 8 strokes: 亻 (2) then 寺 (6)."""
    return [
        (pie(338, 84, 14, 600, 68, tail=.52), 68, (1.12, .22), 2.4, 0),
        (shu(226, 372, 214, 990, 60, mid=.78, end='needle'), 60, (1.05, .34), 2.2, 1.0),
        (heng(432, 262, 846, 192, 42, mid=.66, end='turn', foot=.78), 42, (1.25, .78), 1.7, 1.1),
        (shu(642, 48, 630, 432, 60, mid=.80, foot=.66), 60, (1.05, .66), 1.5, .7),
        (heng(340, 480, 1000, 382, 58, mid=.64, bow=14, v=1.4, foot=.84), 58, (1.02, .48), 2.8, .8),
        (heng(396, 672, 950, 592, 42, mid=.66, bow=8, v=1.3, foot=.78), 42, (1.05, .60), 2.0, .8),
        (shu(776, 494, 764, 972, 66, mid=.76, end='hook'), 66, (1.08, .52), 3.0, .8),
        (na_dot(476, 716, 594, 878, 60), 60, (1.4, 1.2), 1.4, 1.2)]


def lay(glyph, x, y, size, t0, frames, seed=1, wk=1., **kw):
    """Place a glyph (top-left x, y; em size in px) and time it: returns [Stroke] filling `frames` frames from t0."""
    k = size / 1000.; tot = sum(d + p for *_, d, p in glyph); t = t0; out = []; u = frames / tot
    for i, (pts, w, ld, d, p) in enumerate(glyph):
        t += p * u; out.append(Stroke([(x + q[0] * k, y + q[1] * k, *q[2:]) for q in pts], w=w * k * wk, load=ld, t0=t, dur=d * u, seed=seed * 100 + i, **kw)); t += d * u
    return out


# ======================================================================================================================
#  the tip: what one sees of the brush while it writes
# ======================================================================================================================
TIP = dict(title=True, s17=True, s21=True)                                 # who writes with hairs. False: the front of a stroke is a soft fade half a frame long


def hairs(q, seed=0, k=1., du=.2, strand=(3.8, .45, 420.), hair=(1.35, .35, 260.), tuft=(13., 320.)):
    """When does each hair of the brush touch the paper? The tuft is a bundle of strands and single hairs, each of its own width and with a length of its own by which it runs ahead of the body of the brush. That length changes slowly
    on the way: the tip lives, but it does not boil. The faster and the drier the brush, the longer the hairs; where it turns on the spot they fold; a hairline has a point. None of them ever runs back, so nothing breaks off.
    q = path as returned by Stroke.draw; k = how coarse the brush is; strand, hair = (width in px, spread of the widths, px of way for which a length holds); tuft = (width of the lobes of the whole, the same).
    Returns a table of moments (rows: across the stroke, du px apart; columns: samples of the path), the place of its first row, du, and the speed in px a frame."""
    from scipy.special import erf
    S, TM, r = q['S'], q['T'], q['P'] * q['w']; n = len(S); ds = S[1] - S[0]; rng = np.random.default_rng(3900 + seed); m = r.max() + 6; u = np.arange(-m, m + du, du); sm = lambda a, l: ndi.uniform_filter1d(a, max(1, int(l / ds)), mode='nearest'); ease = lambda v: v * v * (3 - 2 * v)
    sp = sm(np.gradient(S) / np.maximum(np.gradient(TM), 1e-6), 20.); bend = np.abs(np.gradient(sm(np.unwrap(q['head']), .8 * q['w']))) / ds; dry = np.clip((1.1 - q['LOAD']) / .8, 0, 1); thin = smooth(2.5, 9., r); x = np.clip(np.abs(u)[:, None] / np.maximum(r, 1.)[None], 0, 1.3)
    h = np.unwrap(q['head']); off = np.triu(np.abs(h[None] - h[:, None]) > .25); room = np.minimum(np.where(off.any(1), S[off.argmax(1)] - S, 1e3), .6 * (S[-1] - S)) + 1e-3; st = sm(thin / (1 + (1.6 * bend * r) ** 2), 14.)      # room: px of way a hair may run ahead. It is stiff and does not reach round a corner, nor to the very end of the stroke
    def along(rows, c):                                                      # every row its own slow noise along the way, evenly spread over 0..1
        c = c * k; g = rng.standard_normal((rows, int(S[-1] / c) + 4)); a = S[None] / c + rng.random((rows, 1)); j = a.astype(int); v = ease(a - j); z = np.arange(rows)[:, None]; return .5 + .5 * erf((g[z, j] * (1 - v) + g[z, j + 1] * v) / np.sqrt((1 - v) ** 2 + v ** 2) / math.sqrt(2))
    def lanes(w, spread, c):                                                 # length, place inside the hair, half its width
        w = w * k; e = np.cumsum(w * np.exp(rng.normal(0, spread, int(3.2 * m / w) + 12))); e = e - e[len(e) // 2] + rng.uniform(0, w); z = np.clip(np.searchsorted(e, u) - 1, 0, len(e) - 2); hw = (e[z + 1] - e[z]) / 2; return along(len(e), c)[z], (np.abs(u - (e[z] + e[z + 1]) / 2) / hw)[:, None], hw[:, None]
    b = (u + m) / tuft[0] / k + 1; g = along(int(2 * m / tuft[0] / k) + 5, tuft[1]); j = b.astype(int); v = ease(b - j)[:, None]; g0 = g[j] * (1 - v) + g[j + 1] * v; g1, q1, h1 = lanes(*strand); g2, q2, h2 = lanes(*hair)
    body = .45 * r * np.sqrt(np.clip(1 - x * x, 0, 1)) + (.30 * r + 3.) * g0 * st + room * np.tanh((1.5 + .07 * sp + .0004 * np.minimum(sp, 250.) ** 2) * (.7 + .6 * dry) / room) * g1 * st - 2. * h1 * q1 ** 3 * thin; l = np.minimum(1.7 * r + .05 * sp + 1e-3, room); down = r * smooth(S[-1] - 1.2 * r - 1., S[-1], S)      # down: at the end of the stroke the whole tuft comes to rest
    lone = l * np.tanh((4. + .34 * sp) * (.7 + .7 * dry) / l) * g2 ** 1.5 * (1 - .8 * np.clip(x, 0, 1) ** 2) * st - 8. * h2 * q2 ** 2; ahead = np.maximum(body, body + lone) - x ** 2 * np.minimum(5 + .05 * sp, 3. * r) * (1 - thin) + down
    F = np.maximum.accumulate(S[None] + ahead, 1) + np.arange(n)[None] * 1e-6; sp = np.maximum(sp, 15.); return np.stack([np.interp(S, a, TM) - np.maximum(a[0] - S, 0) / sp[0] for a in F]).astype(np.float32), u[0], du, sp.astype(np.float32)


class Tip:
    """The front end of one stroke while it is being written: hairs, hard and wet. T = moment of contact in every px of its canvas (px = (x - x0) * ss). A = coverage of the finished stroke. Behind the hairs it is at once what it will be."""
    def __init__(s, info, T, A, ss, x0, y0, seed=0, k=1.):
        t, u0, du, sp = hairs(info, seed, k); T = T[tuple(ndi.distance_transform_edt(T > 1e8, return_distances=False, return_indices=True))]; s.T, s.A = T, A; h, w = T.shape; c = np.interp(T.ravel(), info['T'], np.arange(len(info['T']))).reshape(h, w).astype(np.float32); at = lambda v: cv2.remap(np.asarray(v, np.float32)[None], c, np.zeros_like(c), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32); a = at(np.unwrap(info['head'])); ca, sa = np.cos(a), np.sin(a); u = ((y + .5) / ss + y0 - at(info['Y'])) * ca - ((x + .5) / ss + x0 - at(info['X'])) * sa; s.t = np.minimum(cv2.remap(t, c, ((u - u0) / du).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), T).astype(np.float32); v = at(sp)
        g = np.unwrap(info['head']); r = info['P'] * info['w']; j = len(g) - int(np.argmax((np.abs(g[::-1] - g[-1]) > 1.2) & (info['S'][-1] - info['S'][::-1] < 1.3 * r.max())))
        if j < len(g): late = c >= j - 1; s.t = np.where(late, s.t[tuple(ndi.distance_transform_edt(late, return_distances=False, return_indices=True))], s.t)      # the brush folds back into its own ink to end the stroke: that is one touch with what came before
        s.v = np.clip(1 / np.maximum((cv2.Sobel(s.t, cv2.CV_32F, 1, 0, ksize=3) * ca + cv2.Sobel(s.t, cv2.CV_32F, 0, 1, ksize=3) * sa) / 8 * ss, 1e-3), v, 4 * v)      # px a frame at which the front of the hairs really runs here: where the whole tuft comes down at once it is faster than the hand
    def past(s, f): return (f - s.t) * s.v                                    # how far (px of the picture) the hair has run on beyond this place
    def at(s, f):
        a = np.clip(s.past(f) / (3. + .02 * s.v) + .5, 0, 1); b = s.T <= f; n, l = cv2.connectedComponents((a * s.A > .25).astype(np.uint8)); held = np.zeros(n, np.uint8); held[l[b]] = 1; held[0] = 0
        return a * (b | (cv2.dilate(held[l], np.ones((5, 5), np.uint8)) > 0))      # a hair hangs on the brush: whatever lies ahead of it all by itself is not there yet


# ======================================================================================================================
#  layers: a stroke rendered once, revealed over time
# ======================================================================================================================
class Layer:
    """One stroke on its own cropped canvas at ss x resolution: coverage A, contact time T; relief (wet meniscus m, dried bristle streaks s) and tone are kept at 1x."""
    tip = None
    def __init__(s, st, tooth, ss, w, h, rough=1., tip=False):
        x0, y0, x1, y1 = st.bounds(8); s.x0, s.y0 = int(max(0, math.floor(x0))), int(max(0, math.floor(y0))); s.x1, s.y1 = int(min(w, math.ceil(x1))), int(min(h, math.ceil(y1))); s.st, s.ss = st, ss
        sl = np.s_[int(s.y0 * ss):int(s.y1 * ss), int(s.x0 * ss):int(s.x1 * ss)]; th = tooth[sl]; D = np.zeros_like(th); U = D.copy(); E = np.full_like(D, 1e3); T = np.full_like(D, 1e9)
        s.info = st.draw(D, U, E, T, th, ss, s.x0, s.y0); s.A, wet = fuse(D, U, E, th, ss, rough, st.seed); k = max(3, int(1.6 * ss) | 1); s.T = np.minimum(T, cv2.erode(T, np.ones((k, k), np.uint8)))
        g = lambda z: [s.down(cv2.Sobel(z, cv2.CV_32F, *d, ksize=3)) / 8 * ss for d in ((1, 0), (0, 1))]; dome = cv2.GaussianBlur(smooth(0, -.70 * st.w * ss, E) * wet * st.w * .5, (0, 0), .9 * ss); s.mx, s.my = g(dome); s.sx, s.sy = g(cv2.GaussianBlur(np.minimum(D, 8.) * .30, (0, 0), .62 * ss))
        s.tone = s.down(smooth(1.2, 6.5, cv2.GaussianBlur(D, (0, 0), 1.2 * ss))); s.a1 = s.down(s.A); T1 = np.where(s.A > .02, np.minimum(s.T, 1e8), 0); s.t1 = s.down(T1) / np.maximum(s.down((s.A > .02).astype(np.float32)), 1e-3); s.end = st.t0 + st.dur
        if tip: s.tip, s.dome = Tip(s.info, s.T, s.A, ss, s.x0, s.y0, st.seed), dome
    def down(s, a): return cv2.resize(a.astype(np.float32), (s.x1 - s.x0, s.y1 - s.y0), interpolation=cv2.INTER_AREA)
    @property
    def sl(s): return np.s_[s.y0:s.y1, s.x0:s.x1]
    def at(s, f, shutter=.5):
        """Coverage on frame f: ink laid down while the shutter is open smears like a real exposure."""
        if f - shutter / 2 >= s.end: return s.a1
        if f + shutter / 2 <= s.st.t0: return None
        return s.down(s.A * (s.tip.at(f) if s.tip else np.clip((f + shutter / 2 - s.T) / shutter, 0, 1)))
    def bulge(s, f):
        """Slope of the wet ink. At the tip it falls off towards the end of every hair, so one sees the grooves between them."""
        if not s.tip or f - .25 >= s.end: return s.mx, s.my
        z = (s.dome * smooth(-2., .8 * s.st.w, cv2.GaussianBlur(np.clip(s.tip.past(f), -9, 99), (0, 0), .8 * s.ss))).astype(np.float32); return [s.down(cv2.Sobel(z, cv2.CV_32F, *d, ksize=3)) / 8 * s.ss for d in ((1, 0), (0, 1))]


@njit(cache=True, fastmath=True)
def _drops(A, T, X, Y, R, ANG, EL, TM, seed):
    """Droplets: wobbly discs drawn out into a tail against their flight."""
    h, w = A.shape
    for i in range(len(X)):
        r = R[i]; l = max(.01, EL[i] * r); m = r * 2.4 + l + 3; ca, sa = math.cos(ANG[i]), math.sin(ANG[i])
        for yy in range(max(0, int(Y[i] - m)), min(h, int(Y[i] + m) + 1)):
            for xx in range(max(0, int(X[i] - m)), min(w, int(X[i] + m) + 1)):
                dx, dy = xx + .5 - X[i], yy + .5 - Y[i]; v = -(dx * ca + dy * sa); u = abs(-dx * sa + dy * ca); th = math.atan2(dy, dx); q = 1. + (.10 * math.sin(2 * th + i * 2.1) + .055 * math.sin(3 * th + i * 1.3) + .035 * math.sin(5 * th + i * 4.7)) * min(1., r / 4.); d = math.sqrt(dx * dx + dy * dy) - r * q
                if l > r * .6: e = _cap(u, v, r * .52, max(.35, r * .05), l + r * .8); g = r * .42; f = min(1., max(0., .5 + .5 * (e - d) / g)); d = e + (d - e) * f - g * f * (1 - f)
                c = .5 - d
                if c <= 0: continue
                if c > 1.: c = 1.
                if c > A[yy, xx]: A[yy, xx] = c
                if TM[i] < T[yy, xx]: T[yy, xx] = TM[i]


class Spray:
    """Splatter thrown by fast strokes. Collects droplets with fling(), then behaves like a Layer."""
    def __init__(s, ss, w, h): s.ss, s.w, s.h, s.d = ss, w, h, []
    def fling(s, info, n, reach=60., size=(.7, 3.), spread=.5, seed=1, speed=70., lo=0., hi=1., ahead=.5, wet=0.):
        """n droplets leave the stroke where it is fast and still wet, between path fractions lo..hi, and land `reach` px away on average."""
        r = np.random.default_rng(seed); N = len(info['X']); u = np.linspace(0, 1, N); pr = np.clip(info['V'], 0, 2) ** 2 * np.maximum(info['P'], .05) * np.clip(info['LOAD'] + wet, .05, 1) * ((u >= lo) & (u <= hi)); k = r.choice(N, n, p=pr / pr.sum()); wd = info['w'] * info['P'][k]
        side = np.where(r.random(n) < .5, -1., 1.); hd = info['head'][k]; off = side * wd * r.uniform(.5, 1.05, n); a = hd + side * np.abs(r.normal(0, spread, n)) + side * .10; q = r.exponential(1, n) ** 1.15; dist = reach * q * (.35 + .65 * np.clip(info['V'][k], .2, 1.8)) + ahead * wd
        x = info['X'][k] - np.sin(hd) * off + np.cos(a) * dist; y = info['Y'][k] + np.cos(hd) * off + np.sin(a) * dist; z = size[0] + (size[1] - size[0]) * r.random(n) ** 3.2; z = z / (1 + .28 * q); el = np.clip(r.exponential(1.1, n) * np.clip(info['V'][k], .3, 1.6) * 1.5 - .6, 0, 6) * (z > .8)
        s.d.append(np.stack([x, y, z, a, el, info['T'][k] + dist / speed], 1)); return s
    def build(s, seed=1, w0=12.):
        ss = s.ss; q = np.concatenate(s.d) if s.d else np.zeros((0, 6)); A = np.zeros((int(s.h * ss), int(s.w * ss)), np.float32); T = np.full_like(A, 1e9); _drops(A, T, q[:, 0] * ss, q[:, 1] * ss, q[:, 2] * ss, q[:, 3], q[:, 4], q[:, 5], seed)
        s.A, s.T, s.x0, s.y0, s.x1, s.y1 = A, T, 0, 0, s.w, s.h; s.a1 = s.down(A); s.end = float(q[:, 5].max()) if len(q) else 0.; s.t0 = float(q[:, 5].min()) if len(q) else 0.; z = cv2.GaussianBlur(A, (0, 0), 1.1 * ss) * 1.6; s.mx, s.my = (s.down(cv2.Sobel(z, cv2.CV_32F, *d, ksize=3)) / 8 * ss for d in ((1, 0), (0, 1)))
        s.sx = s.sy = np.zeros((s.h, s.w), np.float32); s.tone = np.full((s.h, s.w), .6, np.float32); m = (A > .02).astype(np.float32); s.t1 = s.down(np.where(A > .02, np.minimum(T, 1e8), 0)) / np.maximum(s.down(m), 1e-3); s.st = s; return s
    tip, down, at, bulge, sl = None, Layer.down, Layer.at, Layer.bulge, Layer.sl


def write_state(layers, f, w, h):
    """Composite of everything written up to frame f: coverage, meniscus and streak gradients, tone, frames since contact."""
    A = np.zeros((h, w), np.float32); G = [np.zeros((h, w), np.float32) for _ in range(5)] + [np.full((h, w), 99., np.float32)]
    for L in layers:
        a = L.at(f)
        if a is None: continue
        q = L.sl
        for M, v in zip(G, (*L.bulge(f), L.sx, L.sy, L.tone, np.maximum(f - L.t1, 0))): M[q] = M[q] * (1 - a) + v * a
        A[q] = 1 - (1 - A[q]) * (1 - a)
    return (A, *G)


def tracked(text, font, size, tracking, idx=0, up=8):
    """Letterspaced caption as a list of (alpha mask at 1x with sub-pixel placement, x advance)."""
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(font, int(size * up), index=idx); x = 0.; o = []
    for c in text: o.append((c, x)); x += f.getlength(c) / up + tracking
    return f, o, x - tracking


def caption(w, h, text, font, size, tracking, cx, base, idx=0, weights=None, up=6, spread=0., align='c'):
    """Render a letterspaced line centred on cx with its baseline at `base`. weights: per-letter opacity. Returns (h,w) coverage."""
    from PIL import Image, ImageDraw
    f, L, tot = tracked(text, font, size, tracking + spread, idx, up); y0, y1 = int(base - size * 1.1), int(base + size * .45); M = np.zeros((h, w), np.float32); x = cx - tot / 2 if align == 'c' else cx
    im = np.zeros(((y1 - y0) * up, w * up), np.float32)
    for i, (c, dx) in enumerate(L):
        g = 1. if weights is None else float(weights[i])
        if c == ' ' or g <= 0: continue
        gx = (x + dx) * up; m = Image.new('L', (int(size * up * 1.6), im.shape[0]), 0); ox = int(gx) - int(size * up * .3); ImageDraw.Draw(m).text((gx - ox, (base - y0) * up), c, font=f, fill=255, anchor='ls'); m = np.asarray(m, np.float32) / 255
        a, b = max(0, ox), min(im.shape[1], ox + m.shape[1])
        if b > a: im[:, a:b] = np.maximum(im[:, a:b], m[:, a - ox:b - ox] * g)
    M[y0:y1] = cv2.resize(im, (w, y1 - y0), interpolation=cv2.INTER_AREA); return M


# ======================================================================================================================
#  the seal: a scalloped slice of narutomaki with its spiral, cut in stone and pressed in cinnabar
# ======================================================================================================================
def seal(size, seed=5, up=4, frame=True):
    """Coverage (size, size) of the print: 1 = cinnabar paste."""
    n = int(size * up); y, x = (np.mgrid[0:n, 0:n].astype(np.float32) + .5) / n * 2 - 1; wob = lambda c, a, o: a * field(n, n, c * up, seed + o)
    x = x + wob(size * .10, .010, 1) + wob(size * .30, .012, 2); y = y + wob(size * .10, .010, 3) + wob(size * .30, .012, 4); r = np.hypot(x, y); th = np.arctan2(y, x); aa = 2.2 / n * up * .5
    ln = lambda d, w: smooth(aa, -aa, np.abs(d) - w)
    q = np.maximum(np.abs(x), np.abs(y)); k = .16; box = np.hypot(np.maximum(np.abs(x) - .95 + k, 0), np.maximum(np.abs(y) - .95 + k, 0)) - k; body = smooth(aa, -aa, box)
    rim = .80 + .045 * np.cos(14 * th + .3); scal = ln(r - rim, .036)                                                                  # fluted edge of the fish cake
    turns = 2.1; a = -th + math.pi * .15; sp = np.zeros_like(r)
    for m in range(-1, 4):
        t = (a + 2 * math.pi * m) / (2 * math.pi)                                                                                        # Archimedean swirl, r = c t, swelling like a brush line
        ok = (t > -.03) & (t < turns); sp = np.maximum(sp, ln(r - (.055 + .245 * t), (.034 + .030 * np.clip(t / turns, 0, 1)) * np.sqrt(np.clip((turns - t) * 4.5, 0, 1)) * np.sqrt(np.clip((t + .03) * 9, 0, 1))) * ok)
    cut = np.maximum(scal, sp); ink = body * (1 - cut); g = .6 * field(n, n, size * .05 * up, seed + 9, 2) + .5 * field(n, n, 1.2 * up, seed + 8) + .55 * field(n, n, size * .22 * up, seed + 7)
    edge = smooth(-.22, -.02, box); cov = smooth(-2.15, -1.35, g + .9 * edge); chip = smooth(.030, -.008, box + .030 * (field(n, n, size * .06 * up, seed + 11, 2) - .9)); ink = ink * cov * (.25 + .75 * chip)
    return cv2.resize(ink, (int(size), int(size)), interpolation=cv2.INTER_AREA)


# ======================================================================================================================
#  white-gold ink, dust, steam
# ======================================================================================================================
GOLD = dict(deep=hexc('#7E5B2C'), mid=hexc('#E2BC7A'), body=hexc('#FFF5E0'), hot=hexc('#FFFEFA'))
VERMILION = np.array([.835, .185, .095], np.float32)


def gild(mx, my, sx, sy, tone, age, grain, dry=22.):
    """Shade white-gold ink: creamy body with faint bristle lines, gold where the paste thins, a wet meniscus and gleam that die as it dries."""
    wet = np.exp(-np.maximum(age, 0) / dry); gx = mx * wet * .40 + sx * .34; gy = my * wet * .40 + sy * .34; nz = 1 / np.sqrt(1 + gx * gx + gy * gy); nx, ny = -gx * nz, -gy * nz; l = np.array([-.50, -.60, .62]); l /= np.linalg.norm(l); d = nx * l[0] + ny * l[1] + nz * l[2]
    hv = l + [0, 0, 1]; hv = hv / np.linalg.norm(hv); sp = np.clip(nx * hv[0] + ny * hv[1] + nz * hv[2], 0, 1); u = np.clip(.60 + .95 * (d - l[2]) + .26 * tone + .035 * grain - .05 * wet, 0, 1)[..., None]
    c = np.where(u < .5, lerp(GOLD['deep'], GOLD['mid'], u * 2), lerp(GOLD['mid'], GOLD['body'], u * 2 - 1)); gl = (wet * (sp ** 40 * .45 + sp ** 220 * .8))[..., None]; return np.clip(c + (GOLD['hot'] - c) * np.clip(gl, 0, 1), 0, 1)


def over(rgb, a, crgb, ca):
    """Straight-alpha 'over': put (crgb, ca) on top of (rgb, a)."""
    ca = ca[..., None] if ca.ndim == 2 else ca; ao = ca + a * (1 - ca); return np.where(ao > 1e-5, (crgb * ca + rgb * a * (1 - ca)) / np.maximum(ao, 1e-5), crgb), ao


class Dust:
    """Specks thrown out by an impact: ballistic, dragged by air, drawn as tiny motion-blurred dabs."""
    def __init__(s, x, y, half, f0, n=90, speed=9., seed=1, size=(.6, 2.2), life=(7, 20), rise=.0):
        r = np.random.default_rng(seed); side = r.integers(0, 4, n); u = r.uniform(-1, 1, n) * half; ex = np.select([side == 0, side == 1, side == 2], [u, u, -half * np.ones(n)], half); ey = np.select([side == 0, side == 1, side == 2], [-half * np.ones(n), half * np.ones(n), u], u)
        s.p = np.stack([x + ex, y + ey], 1); d = np.stack([ex, ey], 1) / half + r.normal(0, .35, (n, 2)); d /= np.linalg.norm(d, axis=1, keepdims=True); s.v = d * (speed * r.random(n) ** 1.8 + .6)[:, None]; s.r = r.uniform(*size, n) * r.random(n) ** .5 + .35; s.life = r.uniform(*life, n); s.f0 = f0; s.a = r.uniform(.35, 1, n); s.rise = rise
    def pos(s, t): k = .20; return s.p + s.v * ((1 - np.exp(-k * t)) / k) + np.array([0, -s.rise * t])
    def draw(s, A, f, up=2):
        t = f - s.f0
        if t < 0 or t > s.life.max(): return A
        h, w = A.shape; im = np.zeros((h * up, w * up), np.uint8); a, b = s.pos(max(t - .25, 0)), s.pos(t + .25); al = s.a * np.clip(1 - t / s.life, 0, 1) ** .8
        for i in np.nonzero(al > .02)[0]: cv2.line(im, *(tuple(int(v * up * 16) for v in q[i]) for q in (a, b)), int(255 * al[i]), max(1, int(round(s.r[i] * up * (1 - .4 * t / s.life[i])))), cv2.LINE_AA, 4)
        return np.maximum(A, cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255)


class Steam:
    """A small incompressible flow that carries finished ink away. at(f) gives the backward map, so detail stretches into wisps instead of smearing."""
    def __init__(s, cover, f0, frames, cell=6, lift=4.5, swirl=3.2, seed=1, sub=3):
        from scipy.fft import dctn, idctn
        h, w = cover.shape; gh, gw = h // cell + 1, w // cell + 1; s.cell, s.f0, s.size = cell, f0, (w, h); src = cv2.resize(cv2.GaussianBlur(cover, (0, 0), cell * 1.2), (gw, gh), interpolation=cv2.INTER_AREA); gy, gx = np.mgrid[0:gh, 0:gw].astype(np.float32)
        kx = 2 - 2 * np.cos(np.pi * np.arange(gw) / gw); ky = 2 - 2 * np.cos(np.pi * np.arange(gh) / gh); K = (ky[:, None] + kx[None]); K[0, 0] = 1
        u = np.zeros((gh, gw), np.float32); v = u.copy(); mx, my = gx.copy(), gy.copy(); s.maps = [(gx * cell, gy * cell)]; smp = lambda a, x, y: cv2.remap(a, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); dt = 1. / sub; rho = src.copy()
        psi = [field(gh, gw, c, seed + i) for i, c in enumerate((22, 9, 4.5))]
        for k in range(frames * sub):
            t = k * dt; ramp = min(1., .15 + t / 4.); P = sum(a * np.roll(p, int(-t * r), 0) for a, p, r in zip((2.4, .95, .34), psi, (1.6, 2.6, 3.2))); u = u + dt * ramp * swirl * (.10 * np.gradient(P, axis=0)); v = v - dt * ramp * swirl * (.10 * np.gradient(P, axis=1)); v = v - dt * lift * ramp * .10 * rho
            wz = np.gradient(v, axis=1) - np.gradient(u, axis=0); m = np.abs(wz); ny, nx = np.gradient(m); q = np.hypot(nx, ny) + 1e-4; u = u + dt * .32 * ny / q * wz; v = v - dt * .32 * nx / q * wz      # vorticity confinement keeps the curls alive
            x, y = gx - dt * u, gy - dt * v; u, v = smp(u, x, y) * .985, smp(v, x, y) * .985; div = np.zeros_like(u); div[:, :-1] += u[:, 1:]; div[:, 1:] -= u[:, :-1]; div[:-1] += v[1:]; div[1:] -= v[:-1]
            p = idctn(dctn(-.5 * div, type=2) / K, type=2).astype(np.float32); u = u - np.gradient(p, axis=1); v = v - np.gradient(p, axis=0); x, y = gx - dt * u, gy - dt * v; mx, my = smp(mx, x, y), smp(my, x, y); rho = smp(rho, x, y)
            if (k + 1) % sub == 0: s.maps.append((mx * cell, my * cell))
    def map(s, f):
        t = clamp(f - s.f0, 0, len(s.maps) - 1.001); i = int(t); u = t - i; up = lambda a: cv2.resize(a.astype(np.float32), s.size, interpolation=cv2.INTER_CUBIC); w, h = s.size
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); sc = lambda m, g, ax: up(m - g) + 0.; c = s.cell; gh, gw = s.maps[0][0].shape; bx, by = s.maps[0]
        dx = lerp(s.maps[i][0], s.maps[i + 1][0], u) - bx; dy = lerp(s.maps[i][1], s.maps[i + 1][1], u) - by; return gx + up(dx), gy + up(dy)


def plate(w=W, h=H, seed=11):
    """Test plate: the dark, warm, out-of-focus ramen counter the title has to live over."""
    r = np.random.default_rng(seed); im = np.zeros((h, w, 3), np.float32) + np.array([.030, .020, .017]); y, x = np.mgrid[0:h, 0:w].astype(np.float32); im += np.exp(-(((x - w * .68) / 620) ** 2 + ((y - h * .75) / 420) ** 2))[..., None] * np.array([.42, .20, .07]); im += np.exp(-(((x - w * .9) / 500) ** 2 + ((y - h * .2) / 300) ** 2))[..., None] * np.array([.30, .07, .03])
    pal = [(1., .52, .18), (1., .33, .10), (.95, .20, .08), (1., .70, .35), (.15, .55, .60), (.80, .18, .45)]
    for i in range(58):
        cx, cy, q = r.uniform(0, w), r.uniform(0, h * .8), r.uniform(26, 82); d = np.hypot((x - cx) * 1.35, y - cy); c = np.array(pal[r.choice(6, p=[.3, .22, .16, .16, .09, .07])]) * r.uniform(.03, .20 if cx > w * .33 else .10); im += (smooth(q + 3, q - 3, d) * (.72 + .5 * smooth(q * .6, q, d)))[..., None] * c
    return np.clip(im, 0, 1) ** (1 / 1.35)


def save_png(path, a, level=1):
    """8-bit PNG from float RGB(A), dithered against banding (with alpha: only the alpha, flat colour stays flat and small)."""
    os.makedirs(os.path.dirname(path), exist_ok=True); a = np.clip(a, 0, 1); d = (np.random.default_rng(1).random(a.shape[:2], np.float32)[..., None] - .5) * .9 * ((a > 0) & (a < 1)); d = d * np.array([0, 0, 0, 1], np.float32) if a.shape[2] == 4 else d; u = np.clip(a * 255 + .5 + d, 0, 255).astype(np.uint8)
    cv2.imwrite(path, u[..., [2, 1, 0, 3]] if a.shape[2] == 4 else u[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, level])


# ======================================================================================================================
#  black mattes from the 3D rig (this file runs itself inside Blender through tools/bl)
# ======================================================================================================================
MATTES = os.path.join(OUT, 'mattes')
SLASH = dict(pivot=1.2, rot=(40, 0, 0), hip_rot=(3, -20, 0), torso=(-9, -23, 0), head=(-24, 10, -5), handL=(1.02, .78, .48), fistL=0., footL=(.54, 1.42, .32), footR=(-.52, .72, -.42), footL_rot=(82, 8, 0), footR_rot=(60, -10, 0),
             gripR=1., gripL=0., sheathed=0., sw_w=1., sw_wpos=(-.35, -1.98, 2.30), sw_wdir=(0, -.87, .49), sw_wedge=(0, -.49, -.87), brow=1., squint=.3, mouth=0., wind=(0, 170, 40))
_PADS = dict(handL_pin=(.30, -1.10, .10), handR_pin=(-.30, -1.10, .10), handL_w=1., handR_w=1., handL_fwd=(.2, -1, 0), handR_fwd=(-.2, -1, 0), handL_palm=(0, 0, -1), handR_palm=(0, 0, -1), handL_aim=1., handR_aim=1., fistL=0., fistR=0.)
SIT = dict(_PADS, hip=(0, .26, -.60), hip_rot=(50, 0, 0), torso=(16, 0, 0), head=(-62, 0, 0), footL=(.86, -.05, 0), footR=(-.86, -.05, 0), kneeL=20, kneeR=20, footL_yaw=20, footR_yaw=-20, wind=(0, 60, 25))      # a proper frog: rump down, hands planted
LEAP = dict(rot=(20, 0, 0), hip_rot=(18, 0, 0), torso=(4, 0, 0), head=(-30, 0, 0), footL=(.62, 1.05, -.26), footR=(-.62, 1.15, -.34), footL_rot=(66, 10, 0), footR_rot=(66, -10, 0), handL=(.86, -.72, .40), handR=(-.86, -.72, .40), fistL=0., fistR=0., pivot=1.2, wind=(0, 120, 30))
TUCK = dict(hip_rot=(30, 0, 0), torso=(22, 0, 0), head=(-26, 0, 0), footL=(.60, -.34, .55), footR=(-.60, -.34, .55), footL_rot=(14, 6, 0), footR_rot=(14, -6, 0), handL=(.60, -.98, -.30), handR=(-.60, -.98, -.30), fistL=0., fistR=0., pivot=1.3, wind=(0, 90, 60))


STAND_IN = ('frog_A', 'frog_B', 'frog_C', 'mannequin')                       # used, in this order, only while build/assets/frog.blend does not exist
def make_mattes(asset='frog', force=False):
    """Silhouettes of the hero, straight from the rig: the slash of s17 (body, sword) and the squatting, leaping and tucked frog of s21, with the projected joints in points.json.
    Rendered again only when the asset, the rig or the poses changed. Returns the folder."""
    import subprocess, json, time
    src = os.path.join(ROOT, 'build', 'assets', asset + '.blend')
    if not os.path.exists(src): asset = next(n for n in STAND_IN if os.path.exists(os.path.join(ROOT, 'build', 'assets', n + '.blend'))); src = os.path.join(ROOT, 'build', 'assets', asset + '.blend'); print(f'[ink] no frog.blend yet: using {asset}')
    d = os.path.join(MATTES, asset); js = os.path.join(d, 'points.json'); new = max(os.path.getmtime(src), os.path.getmtime(os.path.join(ROOT, 'src', 'kaeru', 'rig.py')))
    key = repr((SLASH, SIT, LEAP, TUCK, 4)); old = json.load(open(js)).get('key') if os.path.exists(js) else None
    if force or old != key or os.path.getmtime(js) < new:
        t = time.time() - 1; subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'bl'), os.path.abspath(__file__), 'mattes', asset, d], check=True, cwd=ROOT)
        for n in os.listdir(d):
            if n.endswith('.png') and os.path.getmtime(os.path.join(d, n)) < t: os.remove(os.path.join(d, n))      # leftovers of an older version
    return d


def _blender_mattes(asset, out):
    import json
    from mathutils import Matrix, Vector
    from bpy_extras.object_utils import world_to_camera_view
    from kaeru import core as C, rig as R
    os.makedirs(out, exist_ok=True); C.reset(); size = (1800, 1500); sc = C.setup_workbench(size); sh = sc.display.shading; sh.light = 'FLAT'; sh.color_type = 'SINGLE'; sh.single_color = (1, 1, 1); sh.show_cavity = sh.show_shadows = False; sc.render.film_transparent = True; sc.display.render_aa = '16'
    fr = R.FrogRig.load(asset); poses = [SLASH, SIT, LEAP, TUCK]; seg = 30; fr.bake(lambda f: poses[int(min(max(f, 0) // seg, len(poses) - 1))], 0, seg * len(poses) - 1); fr.wear_helmet(False)                  # he cuts bare-headed: the helmet is at the bottom of the bowl
    cam = bpy.data.cameras.new('c'); cam.lens = 85; co = C.link(bpy.data.objects.new('c', cam)); sc.camera = co; meshes = [o for o in bpy.data.objects if o.type == 'MESH' and not o.hide_render]
    sword = {fr.sword, *fr.sword.children_recursive}; masks = []; body = [o for o in meshes if o not in sword]
    for o in body:                                                           # the headband tails are painted by hand later: cut them out of the silhouettes, whichever mesh they belong to
        tg = {g.index for g in o.vertex_groups if g.name.startswith('tail')}
        if not tg: continue
        ix = [v.index for v in o.data.vertices if sum(g.weight for g in v.groups if g.group in tg) > .5]
        if ix: g = o.vertex_groups.new(name='ink_tails'); g.add(ix, 1., 'REPLACE'); q = o.modifiers.new('ink', 'MASK'); q.vertex_group = 'ink_tails'; q.invert_vertex_group = True; masks.append(q)
    groups = dict(sword=[o for o in meshes if o in sword], body=body)
    def shoot(name, f, only):
        for o in meshes: o.hide_render = o not in only
        sc.frame_set(f); im = sc.render.image_settings; im.file_format = 'PNG'; im.color_mode = 'RGBA'; im.color_depth = '8'; sc.render.use_file_extension = False; sc.render.filepath = os.path.join(out, name + '.png'); bpy.ops.render.render(write_still=True)
    def px(p): v = world_to_camera_view(sc, co, Vector(tuple(map(float, p)))); return [v.x * size[0], (1 - v.y) * size[1], v.z]
    J = dict(size=size); az = math.radians(38); co.matrix_world = Matrix(C.look_at((-21 * math.cos(az), -21 * math.sin(az), -.4), (0, -.62, 1.95)).tolist()); f = seg - 4; bpy.context.view_layer.update()
    for k, g in groups.items(): shoot('slash_' + k, f, g)
    w = lambda b, q=None: px(fr.world(b, f, q)); rest = fr.solver.rest; T = fr.solver.bone_table(); J['blade'] = [px(fr.blade(f, u)) for u in np.linspace(-.35, 1, 24)]
    for k, c in fr.solver.CH.items(): J[k] = [w(f'{k}.{i}') for i in range(c['n'])] + [w(f'{k}.{c["n"] - 1}', T[f'{k}.{c["n"] - 1}'][1])]
    for t in 'LR':
        for b in ('foot', 'toes', 'hand', 'fing1', 'fing2', 'eye'): J[f'{b}.{t}'] = [w(f'{b}.{t}', T[f'{b}.{t}'][0]), w(f'{b}.{t}', T[f'{b}.{t}'][1])]
    J['throat'] = w('throat'); view = np.array([-math.cos(az), -math.sin(az), 0]); c0 = np.array(fr.world('head', f, (0, -.12, 2.45))); up = np.array([math.sin(az), -math.cos(az), 0])
    J['eye_r'] = abs(px(c0 + up * R.SKEL['eye_r'])[0] - px(c0)[0]); lip = [np.array(fr.world('head', f, (.86 * math.sin(u), -.16 - .86 * math.cos(u), 2.34 - .15 * (u / 1.15) ** 2))) for u in np.linspace(-1.25, 1.25, 41)]; J['mouth'] = [px(q) for q in lip if (q - c0) @ view > .26 * np.linalg.norm(q - c0)]      # the lip line, a samurai's scowl, where it faces us
    az = math.radians(28); eye = np.array([-21 * math.cos(az), -21 * math.sin(az), 1.5]); co.matrix_world = Matrix(C.look_at(eye.tolist(), (0, -.2, 1.35)).tolist()); bpy.context.view_layer.update(); right = np.array([-math.sin(az), math.cos(az), 0]); right = right if px(right)[0] > px(-right)[0] else -right
    for i, n in enumerate(('sit', 'leap', 'tuck')): shoot(n, seg * (i + 2) - 4, meshes)
    f = seg * 2 - 4; q = lambda b, o=(0, 0, 0): np.array(fr.world(b, f, np.array(fr.solver.K['throat'], float) + np.array(o))); sac = []
    for t in np.linspace(0, 1, 11): r = .10 + .56 * t; c = q('head', (0, -.02 - .62 * r, .12 - .30 * r)); sac.append(px(c)[:2] + [abs(px(c + right * r)[0] - px(c)[0])])      # the vocal sac: centre and radius in pixels for eleven stages of a croak
    J['knot'] = {n: [px(fr.world(k + '.0', seg * (i + 2) - 4)) for k in ('tailA', 'tailB')] for i, n in enumerate(('sit', 'leap', 'tuck'))}
    J['sit'] = dict(sac=sac, unit=abs(px(right)[0] - px((0, 0, 0))[0]), base=px((0, 0, 0)), hub=px((0, 0, 1.2)), eye={q: [px(fr.world('eye.' + q, f, T['eye.' + q][i])) for i in (0, 1)] for q in 'LR'}); J['key'] = repr((SLASH, SIT, LEAP, TUCK, 4))
    json.dump(J, open(os.path.join(out, 'points.json'), 'w')); print('[ink] mattes', asset, {k: len(g) for k, g in groups.items()}, 'meshes with ribbons cut:', len(masks))


# ======================================================================================================================
#  washi
# ======================================================================================================================
def washi(h, w, ss=1., seed=2):
    """Warm handmade paper. Returns (rgb, fibre): sRGB colour, and a 0..1 map of the long kozo fibres that ink likes to follow."""
    r = np.random.default_rng(seed); q = lambda c, o, n=1, st=(1., 1.): field(h, w, c * ss, seed * 100 + o, n, stretch=st, rot=17 + 29 * o)
    L = .011 * q(260, 1, 2) + .009 * q(46, 2, 2) + .0075 * q(9, 3, 2, (1.6, .8)) + .0085 * q(1.5, 4); warm = .006 * q(330, 5) + .0025 * q(30, 6)
    lay = [np.zeros((h, w), np.uint8) for _ in range(3)]                       # light fibres, dark fibres, bark flecks
    def fibre(im, n, l0, l1, wmin, wmax, amin, amax):
        for _ in range(n):
            m = 26; t = np.linspace(0, 1, m); ln = r.uniform(l0, l1) * ss; a = r.normal(0, .8) + (math.pi if r.random() < .5 else 0); a = a + np.cumsum(r.normal(0, .10, m)) + r.normal(0, 1.1) * t ** 2; x = r.uniform(-.05, 1.05) * w + np.cumsum(np.cos(a)) * ln / m; y = r.uniform(-.05, 1.05) * h + np.cumsum(np.sin(a)) * ln / m
            cv2.polylines(im, [np.round(np.stack([x, y], 1) * 16).astype(np.int32)], False, int(255 * r.uniform(amin, amax)), max(1, int(round(r.uniform(wmin, wmax) * ss))), cv2.LINE_AA, 4)
    k = h * w / (ss * ss) / 2.7e6; fibre(lay[0], int(2600 * k), 40, 420, .5, 1.4, .15, .9); fibre(lay[1], int(1500 * k), 30, 320, .4, 1.1, .1, .7); fibre(lay[2], int(150 * k), 4, 20, .7, 1.7, .3, 1.)
    f0, f1, f2 = (cv2.GaussianBlur(v, (0, 0), .55 * ss).astype(np.float32) / 255 for v in lay); L = L + .030 * f0 - .030 * f1 - .13 * f2; hgt = L + .010 * q(3.2, 7); gx = cv2.Sobel(hgt, cv2.CV_32F, 1, 1, ksize=3) / max(1, ss * .7); L = L + .20 * gx
    c = hexc('#EFE2C8')[None, None] * (1 + L[..., None] * np.array([.62, 1., 1.75], np.float32)) + (warm + .02 * f2)[..., None] * np.array([.6, 0, -1.], np.float32) - .035 * f2[..., None] * np.array([.2, .6, 1.], np.float32)
    return np.clip(c, 0, 1).astype(np.float32), np.clip(f0 + f1, 0, 1)


@njit(cache=True, fastmath=True)
def _march(T, F, rounds, lim):
    """Fast sweeping for |grad T| F = 1: how long ink needs to wick to every point of the sheet."""
    h, w = T.shape
    for q in range(rounds * 4):
        ys = range(h) if q % 4 < 2 else range(h - 1, -1, -1); fw = q % 2 == 0
        for y in ys:
            for k in range(w):
                x = k if fw else w - 1 - k
                a = min(T[y, x - 1] if x > 0 else 1e9, T[y, x + 1] if x < w - 1 else 1e9); b = min(T[y - 1, x] if y > 0 else 1e9, T[y + 1, x] if y < h - 1 else 1e9)
                if min(a, b) > lim: continue
                f = 1. / F[y, x]; t = min(a, b) + f if abs(a - b) >= f else .5 * (a + b + math.sqrt(2 * f * f - (a - b) * (a - b)))
                if t < T[y, x]: T[y, x] = t


def wick(A, wet, fibre, seed=1, lim=40.):
    """Arrival time (in px of clean paper) of ink creeping out of coverage A. Fibres are express lanes, so the front grows feathers."""
    h, w = A.shape; n = field(h, w, 3.2, seed, 2); F = np.clip(.34 + .20 * n + 1.9 * fibre ** 1.5 + .22 * field(h, w, 24, seed + 3), .07, 3.).astype(np.float32); T = np.where(A > .5, (1 - np.clip(wet, 0, 1)) * lim * .8, 1e9).astype(np.float32); _march(T, F, 2, lim); return T


# ======================================================================================================================
#  1. title: 蛙侍 over s02
# ======================================================================================================================
COCHIN = '/System/Library/Fonts/Supplemental/Cochin.ttc'
TITLE = dict(f0=84, write=46, stamp=132, latin=(131, 141), sub=(133, 143), out=(173, 190), cx=382, size=384, top=62, seal=92, veil=.40)


class Title:
    """The lettering, once. at(f) -> straight-alpha RGBA of the whole frame."""
    RW = 1000                                                            # working width: the overlay lives in the left third
    def __init__(s):
        c = TITLE; ss = 2.5; w, h = s.RW, H; tooth = tooth_map(int(h * ss), int(w * ss), 31); x = c['cx'] - c['size'] * .52; n1 = c['write'] * .56
        s.st = lay(KAERU(), x, c['top'], c['size'], c['f0'], n1, 11) + lay(SAMURAI(), x + .012 * c['size'], c['top'] + c['size'] * .985, c['size'], c['f0'] + n1 + .8, c['write'] - n1 - .8, 12); s.L = [Layer(q, tooth, ss, w, h, tip=TIP['title']) for q in s.st]
        sp = Spray(ss, w, h); K = lambda i: s.L[i].info
        for i, n, reach, size, spread, lo, hi in ((3, 5, 22, (.6, 2.), .5, .3, 1), (4, 7, 34, (.6, 2.2), .35, .4, 1), (11, 26, 46, (.6, 3.4), .42, .15, 1), (12, 22, 40, (.6, 3.2), .45, .25, 1), (13, 8, 30, (.6, 2.4), .35, .5, 1), (16, 12, 36, (.6, 2.8), .4, .2, .8), (18, 16, 48, (.6, 3.), .5, .72, 1), (19, 9, 26, (.7, 3.), 1.2, .5, 1)): sp.fling(K(i), n, reach, size, spread, 40 + i, 60., lo, hi)
        for q in sp.d: q[q[:, 0] > 640, 0] = -1e4                       # a few specks flew past the edge of the curtain: over the dark steamer they look like dead pixels, not like ink
        s.L.append(sp.build(9))
        s.grain = field(h, w, 1.6, 5, 2); s.seal = seal(c['seal'], 5); s.done = write_state(s.L, 400, w, h); s.steam = None
    def seal_xy(s): c = TITLE; return c['cx'] + c['size'] * .515, c['top'] + c['size'] * 1.90
    def captions(s, f):
        """KAERU / THE LAST BOWL fade up from the middle outwards, and later let go in place, opening by a hair, while the ink above turns to steam."""
        c = TITLE; w, h = s.RW, H; cap = np.zeros((h, w), np.float32); base = c['top'] + c['size'] * 2 + 92
        for i0, (txt, sz, tr, by, (f0, f1)) in enumerate((('KAERU', 58, 33, base + 6, c['latin']), ('THE LAST BOWL', 27, 11.6, base + 68, c['sub']))):
            if f <= f0: continue
            n = len(txt); q = [abs(i - (n - 1) / 2) / ((n - 1) / 2) for i in range(n)]; t = (f - c['out'][0] - 1.5 * (1 - i0)) / 8.5; g = [io((f - f0 - (f1 - f0) * .5 * u) / ((f1 - f0) * .5)) * (1 - io(t * 1.45 - .45 * u)) for u in q]
            if max(g) > 0: cap = np.maximum(cap, caption(w, h, txt, COCHIN, sz, tr, c['cx'], by, weights=g, spread=(-2.2 * (1 - out3((f - f0) / (f1 - f0 + 10))) + 1.6 * max(t, 0) ** 1.5) * sz / 44))
        return cap * .96
    def ink(s, f):
        """Lettering and seal, before they start to evaporate."""
        c = TITLE; w, h = s.RW, H; A, *G, age = write_state(s.L, f, w, h) if f < c['f0'] + c['write'] + 1 else (*s.done[:-1], np.maximum(f - (400 - s.done[-1]), 0)); rgb = gild(*G, age, s.grain); a = A[..., None]
        if f >= c['stamp'] - 2:
            d = f - c['stamp']; k = {-2: 1.42, -1: 1.16, 0: .985}.get(d, 1.); al = {-2: .22, -1: .62}.get(d, 1.); n = int(round(c['seal'] * k)); cx, cy = s.seal_xy(); m = cv2.resize(s.seal, (n, n), interpolation=cv2.INTER_AREA if n <= c['seal'] else cv2.INTER_CUBIC)
            if d < 0: m = cv2.GaussianBlur(np.pad(m, 12), (0, 0), 3.2 if d == -2 else 1.4); n += 24
            S = np.zeros((h, w), np.float32); x0, y0 = int(cx - n / 2), int(cy - n / 2); S[y0:y0 + n, x0:x0 + n] = m * al; S = s.dust(S, f); rgb, a = over(rgb, a, np.broadcast_to(VERMILION, rgb.shape) * (1 + .05 * s.grain[..., None]), np.clip(S, 0, 1))
        return rgb, a
    def dust(s, S, f):
        if not hasattr(s, '_d'): cx, cy = s.seal_xy(); s._d = Dust(cx, cy, TITLE['seal'] / 2, TITLE['stamp'], 70, 6.5, 4, (.5, 1.7), (6, 16), .35)
        return s._d.draw(S, f)
    def veil(s, f):
        """A breath of night behind the lettering: the camera is still drawing back while he writes, and the bright rim of the bowl slides past underneath."""
        c = TITLE; x = (np.arange(s.RW) - c['cx'] - 10) / 215.; y = (np.arange(H) - H * .49) / (H * .40); g = np.exp(-.5 * x * x)[None] * np.exp(-.5 * np.abs(y) ** 2.6)[:, None] * smooth(s.RW, s.RW * .72, np.arange(s.RW))[None]
        return (c['veil'] * g * io((f - c['f0'] + 3) / 20.) * (1 - io((f - c['out'][0]) / 14.))).astype(np.float32)
    def at(s, f):
        c = TITLE; rgb, a = s.ink(f); f0, f1 = c['out']; w, h = s.RW, H
        if f > f0:
            if s.steam is None: A0 = s.ink(f0)[1][..., 0]; s.steam = Steam(A0, f0, f1 - f0 + 1, seed=3); s.when = .62 * smooth(-1.6, 1.6, field(h, w, 60, 8, 3)) + .38 * np.linspace(0, 1, w)[None]
            mx, my = s.steam.map(f); sm = lambda q: cv2.remap(q.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT); t = (f - f0) / (f1 - f0); pre = np.concatenate([rgb * a, a], 2).astype(np.float32); pre = np.stack([sm(pre[..., i]) for i in range(4)], 2); wh = sm(s.when)
            b = 7. * t ** 1.6; pre = cv2.GaussianBlur(pre, (0, 0), b) * .5 + cv2.GaussianBlur(pre, (0, 0), max(.3, b * .22)) * .5 if b > .3 else pre; g = np.clip(1.15 - smooth(0, 1, t * 1.62 - wh * .62) * 1.15, 0, 1) ** 1.2; pre = pre * g[..., None] * (1 - io((t - .74) / .26)); a = pre[..., 3:]; rgb = np.where(a > 1e-4, pre[..., :3] / np.maximum(a, 1e-4), rgb); rgb = lerp(rgb, rgb * np.array([1.0, .86, .64]), io(t * 1.3))
        rgb, a = over(rgb, a, np.broadcast_to(GOLD['body'], rgb.shape), s.captions(f))
        sh = cv2.GaussianBlur(a[..., 0], (0, 0), 16) * .42 + cv2.GaussianBlur(a[..., 0], (0, 0), 5) * .22; r2, a2 = over(np.zeros_like(rgb) + np.array([.02, .012, .01]), (1 - (1 - np.clip(sh, 0, .5)) * (1 - s.veil(f)))[..., None], rgb, a[..., 0]); O = np.zeros((H, W, 4), np.float32); O[:, :w, :3] = r2; O[:, :w, 3:] = np.where(a2 > .002, a2, 0); return O


def movie(name, frames, size=(1280, 536), crf=15):
    """Preview clip in build/preview/ink/ from an iterable of float RGB frames."""
    import subprocess
    os.makedirs(PREV, exist_ok=True); q = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % size, '-r', '24', '-i', '-', '-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', os.path.join(PREV, name + '.mp4')], stdin=subprocess.PIPE)
    for im in frames: q.stdin.write((np.clip(cv2.resize(np.asarray(im, np.float32), size, interpolation=cv2.INTER_AREA), 0, 1) * 255 + .5).astype(np.uint8).tobytes())
    q.stdin.close(); return q.wait()


def load_png(path): a = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255; return a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1]


def title(preview=True, d=None):
    """build/ink/title/0084.png .. 0190.png, straight-alpha RGBA for s02 (frames without content are not written), and a composite over a dark warm test plate."""
    T = Title(); c = TITLE; d = d or os.path.join(OUT, 'title'); keep = set()
    for f in range(c['f0'], c['out'][1] + 1):
        im = T.at(f)
        if im[..., 3].max() > .004: save_png(f'{d}/{f:04d}.png', im); keep.add(f'{f:04d}.png')
    for n in os.listdir(d):
        if n.endswith('.png') and n not in keep: os.remove(os.path.join(d, n))
    if preview:
        P = plate(); comp = lambda f: (lambda q: P * (1 - q[..., 3:]) + q[..., :3] * q[..., 3:])(load_png(f'{d}/{f:04d}.png')) if f'{f:04d}.png' in keep else P
        for f in (104, 131, 150, 168, 180): save_png(os.path.join(PREV, f'title_over_plate_{f:04d}.png'), comp(f))
        movie('title', (comp(f) for f in range(78, 192)))


# ======================================================================================================================
#  2. s17, "The cut"
# ======================================================================================================================
class Sheet:
    """A big ink layer: brush strokes, splatter and mattes painted together on a canvas with a margin (coordinates are frame pixels)."""
    def __init__(s, ss, m, tooth): s.ss, s.m, s.tooth = ss, m, tooth; n = tooth.shape; s.D, s.U, s.E, s.T = np.zeros(n, np.float32), np.zeros(n, np.float32), np.full(n, 1e3, np.float32), np.full(n, 1e9, np.float32); s.A = np.zeros(n, np.float32); s.info = []
    def stroke(s, st): i = st.draw(s.D, s.U, s.E, s.T, s.tooth, s.ss, -s.m, -s.m); s.info.append(i); return i
    def flush(s, rough=1., seed=0):
        """Dry the strokes painted so far into coverage."""
        a, w = fuse(s.D, s.U, s.E, s.tooth, s.ss, rough, seed); s.A = 1 - (1 - s.A) * (1 - a); s.D[:] = 0; s.U[:] = 0; s.E[:] = 1e3; return a, w
    def over(s, st, halo=0., rough=.7, seed=0):
        """Paint one stroke over ink that has dried, sparing a sliver of bare paper along its contour, so crossing strokes stay legible the way a woodcut keeps them apart."""
        k, m = s.ss, s.m; x0, y0, x1, y1 = st.bounds(abs(halo) + 8); hh, ww = s.A.shape; a, b, c, d = int(max(0, (x0 + m) * k)), int(max(0, (y0 + m) * k)), int(min(ww, (x1 + m) * k)), int(min(hh, (y1 + m) * k)); q = np.s_[b:d, a:c]; th = s.tooth[q]; D = np.zeros_like(th); U = D.copy(); E = np.full_like(D, 1e3); T = np.full_like(D, 1e9)
        i = st.draw(D, U, E, T, th, k, a / k - m, b / k - m); v, _ = fuse(D, U, E, th, k, rough, seed + st.seed)
        if halo > 0: hl = halo * k * np.clip(.80 + .34 * field(*E.shape, 34 * k, seed + st.seed + 1), .12, 1.25); s.A[q] *= smooth(hl * .72, hl * 1.12 + .3, E)
        if halo < 0: s.A[q] = np.maximum(s.A[q] - v, 0)                       # a negative halo carves the stroke out of the ink instead
        else: s.A[q] = np.maximum(s.A[q], v); s.T[q] = np.minimum(s.T[q], T)
        return i


CUT = dict(ss=2., m=48, sun=(1010, 538, 452), frog=(1020, 408, 25.), a=(-90, 1040), b=(2660, 118), w=112, hub=(1860, 385), bite=(1806, 604, 100),
           sticks=(((1592, 956), 15, (2005, -60), 84), ((1640, 950), 15, (2262, -60), 92)))


def cut_line(): a, b = np.array(CUT['a'], float), np.array(CUT['b'], float); d = (b - a) / np.linalg.norm(b - a); return a, d, np.array([-d[1], d[0]])


def strand(xl, xr, top, bottom, r, spread, seed, w, cx, wav=1.):
    """One ramen noodle hung over the sticks like washing on a line: up one side, over, and down the other, with the crimp of a noodle that dried in a nest."""
    P = []; ph = r.uniform(-.5, .5); lam = r.uniform(104, 132); xm = (xl + xr) / 2; rad = max(7., (xr - xl) / 2)
    def leg(x0, s_, y): h = y - top; k = 1 - math.exp(-max(h, 0) / 190.); fall = (x0 - cx) * spread * k; return x0 + fall + wav * (min(1., h / 70.) * (6.6 * math.sin(2 * math.pi * h / lam + ph + x0 * .021) + 2.6 * math.sin(2 * math.pi * h / (lam * .43) + s_ + ph * 3)))
    n = 13
    for y in np.linspace(bottom, top + rad * 1.05, n): P.append((leg(xl, 0., y), y))
    for a in (150, 115, 90, 65, 30): P.append((xm + rad * math.cos(math.radians(a)), top + rad * (1 - math.sin(math.radians(a)))))
    for y in np.linspace(top + rad * 1.05, bottom, n): P.append((leg(xr, 1.7, y), y))
    return Stroke([(x, y, .95 + .10 * math.sin(i * 1.7 + ph * 5), 1.05, 0) for i, (x, y) in enumerate(P)], w=w, load=(1.25, r.uniform(.80, 1.05)), seed=seed, human=.35, tail=.9, heel=.8, n=48)


def curtain(sheet, cx, top, half, seed=6, n=17, front=False):
    """A curtain of ramen. Every noodle keeps its own contour, so the mass reads as noodles and not as a mop."""
    r = np.random.default_rng(seed); order = r.permutation(n)
    for i in order:
        u = (i + .5) / n * 2 - 1 + r.normal(0, .05); g = r.uniform(13, 46); x = cx + half * u; y = top + 24 * u * u + r.uniform(-15, 15) - (9 if front else 0); sheet.over(strand(x - g / 2, x + g / 2, y, H + 64, r, .26, seed * 100 + int(i), r.uniform(6.0, 7.3), cx), halo=2.0, rough=.6)


@njit(cache=True, fastmath=True)
def _chain(E, X, Y, R):
    """Signed distance to a dense chain of discs (hard union)."""
    h, w = E.shape
    for i in range(len(X)):
        m = R[i] + 30
        for yy in range(max(0, int(Y[i] - m)), min(h, int(Y[i] + m) + 1)):
            for xx in range(max(0, int(X[i] - m)), min(w, int(X[i] + m) + 1)):
                d = math.sqrt((xx + .5 - X[i]) ** 2 + (yy + .5 - Y[i]) ** 2) - R[i]
                if d < E[yy, xx]: E[yy, xx] = d


def wave(sheet, ox, oy, k=1., seed=21):
    """The wake of the leap, frozen as a claw-footed wave: a body, fingers that neck and bead like a real liquid (smooth union of distance fields), and flow lines spared from the ink."""
    r = np.random.default_rng(seed); q = sheet.ss; m = sheet.m; pt = lambda P: np.array([(ox + x * k, oy - y * k) for x, y in P]); cr = lambda P, n: np.stack([CubicSpline(np.arange(len(P)), P[:, i])(np.linspace(0, len(P) - 1, n)) for i in (0, 1)], 1)
    back = pt([(-40, -60), (60, 62), (170, 172), (290, 236), (395, 246), (470, 206), (506, 140)]); belly = pt([(506, 140), (448, 168), (384, 158), (342, 108), (338, 40), (380, -60)]); B, I = cr(back, 220), cr(belly, 140)
    x0, y0 = int(max(0, (ox - 160 * k + m) * q)), int(max(0, (oy - 470 * k + m) * q)); x1, y1 = int(min(sheet.A.shape[1], (ox + 760 * k + m) * q)), sheet.A.shape[0]; sl = np.s_[y0:y1, x0:x1]; hh, ww = y1 - y0, x1 - x0; to = lambda P: (np.asarray(P, float) + m) * q - np.array([x0, y0])
    im = np.zeros((hh, ww), np.uint8); cv2.fillPoly(im, [np.round(to(np.concatenate([B, I])) * 16).astype(np.int32)], 255, cv2.LINE_8, 4); sd = cv2.distanceTransform(255 - im, cv2.DIST_L2, 5) - cv2.distanceTransform(im, cv2.DIST_L2, 5); K = 3.0 * k * q; S = np.exp(-np.clip(sd, -9 * K, 40 * K) / K); drops = []
    def finger(p, a, L, w, curl, bead=True, sub=0):
        nonlocal S
        t = np.linspace(0, 1, 90); ang = a + curl * t ** 1.4; ds = L / 89; x = p[0] + np.cumsum(np.cos(ang)) * ds; y = p[1] + np.cumsum(np.sin(ang)) * ds + .10 * L * t * t; pr = (1 - t) ** .80 * .92 + .12 + (.10 * np.sin(t * r.uniform(9, 15) + r.uniform(0, 6)) * t); pr = pr + (np.exp(-((t - .965) / .045) ** 2) * r.uniform(.10, .30) if bead else 0) - smooth(.985, 1., t) * .1
        E = np.full((hh, ww), 1e3, np.float32); P = to(np.stack([x, y], 1)); _chain(E, P[:, 0], P[:, 1], np.maximum(pr * w, .5) * q); S = S + np.exp(-E / (K * .62)); e = np.array([math.cos(ang[-1]), math.sin(ang[-1])]); tip = np.array([x[-1], y[-1]]); g = w * .5
        for j in range(r.integers(1, 5)): g += r.uniform(7, 24) * k; c = tip + e * g + r.normal(0, 2.4 * k, 2) + np.array([0, .0016 * g * g]); drops.append((*c, w * r.uniform(.12, .34) / (1 + .2 * j) + .5, math.atan2(e[1], e[0]), r.uniform(0, 1.2)))
        for j in range(sub): i = int(r.uniform(.30, .66) * 89); s_ = -1 if j % 2 else 1; finger((x[i], y[i]), ang[i] + s_ * r.uniform(.45, .85), L * r.uniform(.30, .50), max(3.2 * k, w * pr[i] * .80), curl * .9 - s_ * .2, True, 0)
    tb = np.gradient(B, axis=0); tb /= np.linalg.norm(tb, axis=1, keepdims=True)
    for i, u in enumerate(np.linspace(.38, 1., 12)):                       # claws along the crest: short on the back, long and hooked at the lip
        j = int(u * 219); n = np.array([tb[j, 1], -tb[j, 0]]); a = math.atan2(*(n * lerp(1.0, .55, u) + tb[j] * lerp(.50, .9, u))[::-1]) + r.normal(0, .10); L = k * lerp(70, 158, ((u - .38) / .62) ** .9) * r.uniform(.72, 1.15); finger(B[j] - n * 6 * k, a, L, k * lerp(8.5, 11.5, r.random()), lerp(.75, 1.25, u) * r.uniform(.8, 1.25), True, 1 + int(r.random() < .55 * u + .2))
    for u in (.10, .24, .40): j = int(u * 139); ti = np.gradient(I, axis=0)[j]; ti = ti / np.linalg.norm(ti); finger(I[j], math.atan2(ti[1], ti[0]) - .95 + r.normal(0, .1), k * r.uniform(34, 62), k * r.uniform(6, 9), .5, True, 0)      # the lip drips
    e = -K * np.log(S + 1e-30); e = e + (1.1 * field(hh, ww, 9 * q, seed, 2) + 2.0 * (sheet.tooth[sl] - .5)) * q * .28; cov = smooth(.7 * q, -.7 * q, e)
    for i, (o0, u0, u1) in enumerate(((24, .16, .80), (47, .24, .90), (72, .30, .97), (99, .40, .93), (128, .46, .84))):      # flow lines
        g = np.linspace(u0, u1, 40); j = (g * 219).astype(int); n = np.stack([tb[j, 1], -tb[j, 0]], 1); t = (g - u0) / (u1 - u0); P = to(B[j] - n * (o0 * k * (1 - .62 * g ** 1.5))[:, None]); wd = np.sin(np.pi * t ** .8) ** .8 * r.uniform(1.7, 2.7) * q; E = np.full((hh, ww), 1e3, np.float32); PP = np.stack([np.interp(np.linspace(0, 39, 600), np.arange(40), P[:, c]) for c in (0, 1)], 1); _chain(E, PP[:, 0], PP[:, 1], np.interp(np.linspace(0, 39, 600), np.arange(40), wd)); th = sheet.tooth[sl]; cov = cov * (1 - smooth(.8 * q, -.5 * q, E + (th - .42) * 3.0 * q))
    sheet.A[sl] = 1 - (1 - sheet.A[sl]) * (1 - cov); return drops


def drip(sheet, d, seed=1, t=0.):
    q = np.array(d, float); k = sheet.ss; _drops(sheet.A, sheet.T, (q[:, 0] + sheet.m) * k, (q[:, 1] + sheet.m) * k, q[:, 2] * k, q[:, 3], q[:, 4], np.full(len(q), t), seed)


def plug(a, area):
    """Close pinholes in a matte: a gap smaller than `area` px reads as a stray eye, not as air."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((a < .5).astype(np.uint8), connectivity=4); small = np.array([i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] < area]); m = cv2.dilate(np.isin(lab, small).astype(np.uint8), np.ones((5, 5), np.uint8)); return np.where(m > 0, 1., a).astype(np.float32)


def ink_matte(sheet, png, box, ang, streak=26., seed=3, rough=1., share=.42, keep=()):
    """Press a black matte into the sheet as brushed ink: nibbled edges, and a few long dry drags torn off the trailing side along `ang`. box = (x0, y0, scale) of the matte."""
    k = sheet.ss; h, w = sheet.A.shape; M = np.float32([[box[2] * k, 0, (box[0] + sheet.m) * k], [0, box[2] * k, (box[1] + sheet.m) * k]]); im = cv2.GaussianBlur(png, (0, 0), max(.3, .40 / box[2] / k)); a = cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR)
    ys, xs = np.nonzero(a > .02); p = int(streak * k + 12); y0, y1, x0, x1 = max(0, ys.min() - p), min(h, ys.max() + p), max(0, xs.min() - p), min(w, xs.max() + p); a = a[y0:y1, x0:x1]; th = sheet.tooth[y0:y1, x0:x1]; hh, ww = a.shape
    e = (cv2.GaussianBlur(a, (0, 0), .7 * k) - .5) + rough * (.10 * field(hh, ww, 5 * k, seed, 2) + .30 * (th - .5)) * .8; core = smooth(-.10, .12, e); yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32); c, s_ = math.cos(ang), math.sin(ang); lat = -xx * s_ + yy * c
    n = int(np.ptp(lat)) + 8; g = field(1, n, 5.2 * k, seed + 4)[0]; f2 = field(1, n, 1.4 * k, seed + 5)[0]; from scipy.special import erf
    g = .5 + .5 * erf((g * .92 + f2 * .38) / math.sqrt(2)); L = (np.clip((g - (1 - share)) / share, 0, 1) ** 1.3 * streak * k)[(lat - lat.min()).astype(np.int32)]; tr = np.zeros_like(a); n = 2 * int(3.4 * k) + 1; thick = cv2.morphologyEx(core, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))      # horns, toes and ribbons stay crisp
    for q in np.linspace(.03, 1, 34): d = q * streak * k; b = cv2.warpAffine(thick, np.float32([[1, 0, c * d], [0, 1, s_ * d]]), (ww, hh), flags=cv2.INTER_LINEAR); tr = np.maximum(tr, b * smooth(d - .5 * k, d + .8 * k, L) * smooth(.05 + .62 * q, .20 + .62 * q, th + .25))
    tr = smooth(.30, .70, tr)
    for px, py, pr in keep: tr = tr * smooth(pr * .75 * k, pr * 1.05 * k, np.hypot(xx - (px + sheet.m) * k + x0, yy - (py + sheet.m) * k + y0))      # no drags across these
    o = np.maximum(core, tr); v = sheet.A[y0:y1, x0:x1]; v[:] = 1 - (1 - v) * (1 - o)


class Cut:
    def __init__(s, asset='frog'):
        import json
        c = CUT; ss, m = c['ss'], c['m']; s.cw, s.ch = W + 2 * m, H + 2 * m; hh, ww = int(s.ch * ss), int(s.cw * ss); tooth = tooth_map(hh, ww, 41); s.tooth = tooth; s.paper, s.fibre = washi(hh, ww, ss, 7)
        # the sun: one wide brush wound outwards, the narutomaki crest hidden in its grain
        x, y, R = c['sun']; bw = 66.; turns = (R - bw * .55) / (bw * 1.42); P = []
        for t in np.linspace(0, 1, 90): th = 2 * math.pi * turns * t + 2.5; q = (R - bw * .62) * t; P.append((x + q * math.cos(th), y + q * math.sin(th), 1., 1., 0))
        sh = Sheet(ss, m, tooth); sh.stroke(Stroke(P, w=bw, load=(1.25, .80), seed=71, human=.35, edge=.2, soft=.5, n=700)); D = cv2.GaussianBlur(np.minimum(sh.D, 9), (0, 0), 1.0 * ss); a, _ = sh.flush(1.3, 4); yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32); d = np.hypot(xx / ss - m - x, yy / ss - m - y) + 1.7 * field(hh, ww, 38 * ss, 72) + .55 * field(hh, ww, 4 * ss, 73, 2)
        disc = smooth(R + .8, R - .8, d); s.sun = np.maximum(a * smooth(R + 5, R + 2, d), disc * .97); n = .30 * field(hh, ww, 110 * ss, 74, 2) + .62 * (D - D.mean()) / D.std() + .55 * (tooth - .5) + .16 * field(hh, ww, 1.6 * ss, 75); rim = np.exp(-((d - R + 5) / 5.) ** 2) + .55 * np.exp(-((d - R + 13) / 9.) ** 2); u = np.clip(.47 + .17 * n + .27 * rim, 0, 1)[..., None]
        s.suncol = np.where(u < .5, lerp(hexc('#EA5A38'), hexc('#D8391B'), u * 2), lerp(hexc('#D8391B'), hexc('#A91E10'), u * 2 - 1)).astype(np.float32)
        # the giants: far stick, curtain of noodles, near stick, and a few noodles lapped over both. The cut splits this layer later.
        s.sticks = Sheet(ss, m, tooth); bx_, by_, bw_ = c['bite']
        def stick(i):
            t, w0, b, w1 = c['sticks'][i]; t, b = np.array(t, float), np.array(b, float); d = (b - t) / np.linalg.norm(b - t); L = np.linalg.norm(b - t) + 60; wk = (w1 - w0) / np.linalg.norm(b - t); f = lambda u: (*(t + d * L * u), (w0 + wk * L * u) / w1, 1.2, 0); P = [(*(t - d * 5), .55 * w0 / w1, .8, 0)] + [f(u) for u in (.015, .06, .2, .4, .6, .8, 1.)]
            return Stroke(P, w=w1, load=(1.12, .36), seed=80 + i, human=.12, tail=.6, heel=.5, edge=.55, soft=.42, phi=math.degrees(math.atan2(d[1], d[0])) + 180, n=900)
        s.sticks.over(stick(1), 0., .9, 1); curtain(s.sticks, bx_, by_, bw_, 6, 14); s.sticks.over(stick(0), 2.8, .9, 2); curtain(s.sticks, bx_ - 22, by_ - 10, bw_ * .62, 7, 4, True); nx, ny = bx_, by_ + 80
        # frog
        s.hero = Sheet(ss, m, tooth); d = make_mattes(asset); J = json.load(open(os.path.join(d, 'points.json'))); rd = lambda n: cv2.imread(os.path.join(d, n + '.png'), -1)[..., 3].astype(np.float32) / 255; body = plug(rd('slash_body'), .6 * J['eye_r'] ** 2); k = c['frog'][2] / J['eye_r']; bx = (c['frog'][0] - k * J['throat'][0], c['frog'][1] - k * J['throat'][1], k); s.J, s.bx = J, bx
        ang = math.atan2(-.42, 1) + math.pi; q = lambda n: np.array(J[n])[:, :2] * k + np.array(bx[:2]); ink_matte(s.hero, body, bx, ang, 34., keep=[(*q(n).mean(0), 34.) for n in ('toes.L', 'toes.R')]); B = q('blade'); ax_ = B[-1] - B[0]; ax_ = ax_ / np.linalg.norm(ax_)
        inside = lambda p: cv2.getRectSubPix(body, (1, 1), tuple(float(v) for v in (p - np.array(bx[:2])) / k))[0, 0] > .5; g0 = B[0] + (B[-1] - B[0]) * .27; sh = [t for t in range(0, 60) if not inside(g0 + ax_ * t)]; B = B + ax_ * ((sh[0] if sh else 0) + 5)      # hold the guard clear of the head, or the katana reads as a needle
        at = lambda u: B[0] + 0 * u if u <= 0 else np.array([np.interp(u, np.linspace(0, 1, len(B)), B[:, i]) for i in (0, 1)])
        s.hero.stroke(Stroke([(*at(.0), .75, 1, 0), (*at(.12), .80, 1, 0), (*at(.27), .78, 1, 0)], w=5.2, load=(1.3, 1.2), seed=91, tail=.8, n=60, human=.2)); g = at(.27); dd = at(.32) - at(.22); dd /= np.linalg.norm(dd); nn = np.array([-dd[1], dd[0]]); s.hero.stroke(Stroke([(*(g - nn * 9), .6), (*g, 1.), (*(g + nn * 9), .6)], w=4.4, load=(1.3, 1.2), seed=92, tail=.6, n=50, human=.2))
        tip = at(1.) + (at(1.) - at(.8)) * .16; s.hero.stroke(Stroke([(*at(.27), .80, 1, 0), (*at(.5), .86, 1.3, 0), (*at(.75), .74, 1.6, 0), (*at(.93), .50, 1.8, 0), (*tip, .0, 2, 0)], w=5.0, load=(1.3, .95), seed=93, tail=1.2, n=70, human=.15, phi=math.degrees(math.atan2(dd[1], dd[0])) + 180))
        for n, w in (('tailA', 6.6), ('tailB', 5.4)):                          # headband tails, longer and livelier than life
            Q = q(n); v = Q[-1] - Q[0]; L = np.linalg.norm(v) + 1e-6; e = v / L; o = np.array([-e[1], e[0]]); L2 = 104 if n == 'tailA' else 78; sg = 1 if n == 'tailA' else -1; s.hero.stroke(Stroke([(*(Q[0] + e * L2 * t + o * sg * (9 * math.sin(t * 5.2 + .4) * (.3 + t))), pr, 1 + t, 0) for t, pr in ((0, .55), (.2, .85), (.45, 1.), (.7, .85), (.9, .55), (1., .05))], w=w, load=(1.3, .62), seed=94 + sg, tail=1.1, n=80, human=.4, phi=math.degrees(math.atan2(e[1], e[0])) + 180))
        for n, w, ln, fan in (('toes.L', 4.0, 30, .55), ('toes.R', 3.6, 22, .5), ('fing2.L', 3.0, 17, .6)):      # the stand-in has no webbed feet: paint them, the one thing that says frog at any size
            if not d.endswith('mannequin'): break
            Q = q(n); e = Q[1] - Q[0]; e = e / (np.linalg.norm(e) + 1e-6); a0 = math.atan2(e[1], e[0])
            for j in (-1, 0, 1): a1 = a0 + j * fan; f = np.array([math.cos(a1), math.sin(a1)]); l = ln * (1. if j == 0 else .86); s.hero.stroke(Stroke([(*(Q[0] - e * 2), .9), (*(Q[0] + f * l * .45), .62), (*(Q[0] + f * l * .82), .75), (*(Q[0] + f * l), 1.25), (*(Q[0] + f * l * 1.04), .9)], w=w, load=(1.3, 1.1), seed=100 + j, tail=.8, n=44, human=.4, phi=math.degrees(a1) + 180))
        s.hero.flush(.55, 95); mid = (q('eye.L')[0] + q('eye.R')[0]) / 2; er = J['eye_r'] * k
        for n in ('eye.L', 'eye.R'):                                         # woodcut lines spared from the ink: the ball of each eye, and a slit of sun looking through it
            E = q(n); fw = E[1] - E[0]; c = E[0] + fw * .10; inw = np.sign(mid[0] - c[0]); s.hero.over(Stroke([(c[0] + er * 1.0 * math.cos(math.radians(t)), c[1] + er * 1.0 * math.sin(math.radians(t)), pr, 1, 0) for t, pr in ((8, .0), (35, .65), (70, 1.), (110, 1.), (145, .65), (172, .0))], w=1.35, load=(1.3, 1.1), seed=140 + (n == 'eye.L'), human=.5, tail=.8, n=40), -1)
            c = E[0] + fw * .34 + np.array([0, er * .20]); l = er * .60; tt = np.linspace(-1, 1, 15); up = [(c[0] + l * t, c[1] + inw * l * .40 * t - 1.0 * (1 - t * t)) for t in tt]; dn = [(c[0] + l * t, c[1] + inw * l * .40 * t + l * .44 * (1 - t * t)) for t in tt[::-1]]
            im = np.zeros(s.hero.A.shape, np.uint8); cv2.fillPoly(im, [np.round((np.array(up + dn) + m) * ss * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); s.hero.A *= 1 - im.astype(np.float32) / 255
        Q = q('mouth'); u = np.linspace(0, 1, 9); i = np.linspace(0, len(Q) - 1, 9); s.hero.over(Stroke([(np.interp(j, np.arange(len(Q)), Q[:, 0]), np.interp(j, np.arange(len(Q)), Q[:, 1]), .1 + 1.0 * math.sin(math.pi * v) ** .6, 1, 0) for j, v in zip(i, u)], w=1.5, load=(1.3, 1.1), seed=143, human=.5, tail=.8, n=40), -1)
        # frozen splash: the wake of his leap, torn off the bottom edge, and drops shaken from the noodles
        s.lower2 = Sheet(ss, m, tooth); r = np.random.default_rng(97); dr = wave(s.lower2, 210, H + 6, 1.02, 21)
        for _ in range(46): u = r.normal(0, 1); dr.append((nx + 170 * u, ny + r.uniform(40, 420), r.uniform(1.2, 5.) * r.random() ** .6 + .7, math.pi / 2, r.uniform(0, 1.6)))
        for _ in range(34): t = r.random(); dr.append((lerp(650, 900, t) + r.normal(0, 44), lerp(980, 560, t) + r.normal(0, 40), r.uniform(1., 7.) * r.random() ** 1.2 + .8, -.95, r.uniform(0, 2.2)))
        drip(s.lower2, dr, 98)
        # the stroke that ends it
        p0, d, n = cut_line(); L = np.linalg.norm(np.array(CUT['b'], float) - p0); f = lambda u, o=0.: tuple(p0 + d * L * u + n * o); s.slash = Sheet(ss, m, tooth)
        s.big = s.slash.stroke(Stroke([(*f(0, 6), .95, .8, 0), (*f(.12, 3), 1.04, 1., 0), (*f(.30, -5), .96, 1.3, 0), (*f(.50, -3), .84, 1.6, 0), (*f(.70, 0), .80, 1.8, 0), (*f(.88, 1), .92, 2., 0), (*f(1.0, 0), .98, 2.1, 0)], w=CUT['w'], load=(.90, .16), seed=110, human=.22, tail=1.3, edge=.95, soft=.42, t0=10., dur=6., n=1500)); s.zslash = np.minimum(s.slash.D, 9.) * .34; s.tslash = smooth(1., 6., s.slash.D); s.slash.flush(1.4, 111); s.tip = Tip(s.big, s.slash.T, s.slash.A, ss, -m, -m, 110, 2.8) if TIP['s17'] else None; g = field(H + 2 * m, W + 2 * m, 3.2, 134, 3); yy, xx = np.mgrid[0:s.ch, 0:s.cw].astype(np.float32); la = (xx - m - p0[0]) * n[0] + (yy - m - p0[1]) * n[1]; lo = (xx - m - p0[0]) * d[0] + (yy - m - p0[1]) * d[1]; g = cv2.remap(field(900, 900, 3.2, 135, 3, stretch=(9., 1.)), ((lo * .30) % 899).astype(np.float32), np.clip(la + 450, 0, 898).astype(np.float32), cv2.INTER_LINEAR); s.gash = smooth(-1.6, 1.6, g); q = Sheet(ss, m, tooth); q.over(Stroke([(*f(.62, 2), .8, 1.6, 0), (*f(.70, 0), 1., 1.8, 0), (*f(.78, -1), .96, 2, 0), (*f(.87, 0), .7, 2, 0)], w=50, load=(.66, .36), seed=112, human=.2, tail=1.2, edge=.7, soft=.42, n=900), 0., 1.2, 5); s.scar = q.A; del q
        s.spray = Spray(ss, s.cw, s.ch); i = dict(s.big); i['X'] = i['X'] + m; i['Y'] = i['Y'] + m; s.spray.fling(i, 260, 120, (1., 13.), .26, 120, 260., .02, .98).fling(i, 420, 70, (.7, 4.), .5, 121, 200., .02, 1.).fling(i, 60, 240, (1.5, 9.), .10, 122, 340., .35, 1.); s.spray.build(12)

        s.finish()

    def finish(s):
        """Everything that only has to be computed once: backdrop, wicking times, relief of the wet stroke."""
        ss = s.ss = CUT['ss']; m = CUT['m']; hh, ww = s.sun.shape; dn = lambda a: cv2.resize(a, (s.cw, s.ch), interpolation=cv2.INTER_AREA); up = lambda a: cv2.resize(a, (ww, hh), interpolation=cv2.INTER_LINEAR); v = s.sun[..., None]
        s.bg = (s.paper * (1 - v) + s.suncol * v * (.90 + .10 * s.paper / .88)).astype(np.float32); fib = dn(s.fibre); s.still = 1 - (1 - s.sticks.A) * (1 - s.hero.A) * (1 - s.lower2.A)
        s.t_still = wick(dn(s.still), np.full((s.ch, s.cw), .62, np.float32), fib, 131, 30.); a1 = dn(s.slash.A); lon = np.clip((np.arange(s.cw)[None] - m) / W, 0, 1); s.t_slash = wick(np.maximum(a1, dn(s.spray.A)), (.98 - .55 * lon) * np.ones_like(a1), fib, 132, 40.); s.t_sun = wick(dn(s.sun), np.full_like(a1, .8), fib, 133, 20.)
        z = cv2.GaussianBlur(s.zslash, (0, 0), 1.3 * ss); s.rx, s.ry = (dn(cv2.Sobel(z, cv2.CV_32F, *d, ksize=3)) / 8 * ss for d in ((1, 0), (0, 1))); s.tone = dn(cv2.GaussianBlur(s.tslash, (0, 0), 1.5 * ss)); s.fib = fib; del s.suncol, s.paper, s.zslash, s.tslash

    # -- camera and timing ------------------------------------------------------------------------------------------------
    @staticmethod
    def cam(f):
        """zoom, look offset: a slam out of the white, a breath of drift, a kick when the brush passes, then one slow push on the wound."""
        r = np.random.default_rng(int(f) * 7 + 1); z = 1.014 + .045 * math.exp(-(f - 2) / 1.15) + .010 * (f - 2) / 28; k = 9.5 * max(0., 1 - abs(f - 11.5) / 1.5) if f < 11.5 else 9.5 * math.exp(-(f - 11.5) / 2.6); a, d, n = cut_line(); q = (d * r.normal(0, 1) * .9 + n * r.normal(0, 1)) * k * .7
        u = max(0., f - 30.) / 17.; z += .062 * u ** 1.6; z += .016 * (math.exp(-(f - 12) / 3.) if f >= 12 else 0); return z, q[0], q[1]

    def view(s, f, off=(0., 0.), k=1.):
        """Output pixel -> layer pixel (k = layer resolution) for a layer displaced by `off`."""
        z, tx, ty = s.cam(f); hx, hy = CUT['hub']; u = io(max(0., f - 30.) / 24.); px, py = lerp(1280, hx, .34 + .5 * u), lerp(536, hy, .34 + .5 * u); g = k / z; return np.float32([[g, 0, (px - px / z + CUT['m'] - off[0] + tx) * k - .5 + .5 * g], [0, g, (py - py / z + CUT['m'] - off[1] + ty) * k - .5 + .5 * g]])

    def frame(s, f):
        if f < 2: return np.ones((H, W, 3), np.float32)
        ss = s.ss; p0, d, n = cut_line(); grab = lambda A, off=(0., 0.), k=ss: cv2.warpAffine(A, s.view(f, off, k), (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        V = s.view(f, (0, 0), 1.); X = V[0, 0] * np.arange(W, dtype=np.float32) + V[0, 2] - CUT['m'] + .5; Y = V[1, 1] * np.arange(H, dtype=np.float32) + V[1, 2] - CUT['m'] + .5; side = ((X - p0[0]) * n[0])[None] + ((Y - p0[1]) * n[1])[:, None]; lon = ((X - p0[0]) * d[0])[None] + ((Y - p0[1]) * d[1])[:, None]
        bg = grab(s.bg); w = .62 * math.exp(-(f - 2) / 1.25); bg = lerp(bg, 1., w) if w > .004 else bg; fib = grab(s.fib, k=1.)
        # layers: the sticks part along the cut from f31
        o = io(clamp((f - 30.5) / 17.)); o = (f > 30.5) * (.35 * clamp((f - 30.5) / 16.5) + .65 * o); sl, gp = 15. * o, 3.4 * o; o_up, o_lo = d * sl * .5 - n * gp * .5, -d * sl * .5 + n * gp * .5; dr = .11 * (f - 2); hero_o = d * dr * .55 - n * dr * .10
        cutmask = lambda sg, off: np.clip(.5 + sg * (side - off @ n), 0, 1); ku = grab(s.sticks.A, o_up) * cutmask(-1, o_up); kl = grab(s.sticks.A, o_lo) * cutmask(1, o_lo); sticks = np.minimum(ku + kl, 1); hero = grab(s.hero.A, hero_o); K = 1 - (1 - sticks) * (1 - hero) * (1 - grab(s.lower2.A, hero_o * .4))
        soft = lambda T, r: np.clip((r - T) / (1.2 + .35 * r), 0, 1) * np.exp(-T / (r * 1.1 + 1.)) if r > .3 else 0.
        halo = .62 * soft(grab(s.t_still, k=1.), 1.2 + 2.9 * math.sqrt(max(0, f - 2) / 45)); rs = 0.; S = 0.; tone = 1.
        if f >= 10:
            rv = (s.tip.at(f) if s.tip else np.clip((f + .25 - s.slash.T) / .5, 0, 1)) if f < 17 else None; S = grab(s.slash.A * rv if rv is not None else s.slash.A); P = grab(s.spray.A * np.clip((f + .25 - s.spray.T) / .5, 0, 1) if f < s.spray.end + 1 else s.spray.A)
            if f >= 14: rs = 9.5 * math.sqrt((f - 13) / 34); halo = np.maximum(halo, .66 * soft(grab(s.t_slash, k=1.), rs))
            S0 = S; S = 1 - (1 - S) * (1 - P); tone = grab(s.tone, k=1.)
        # ink on paper: a warm grey halo where it creeps, near black where it lies, fibres glinting through
        im = bg * (1 - np.clip(halo, 0, 1)[..., None] * (1 - hexc('#3A2F2A'))); ink = 1 - (1 - K) * (1 - S); blk = hexc('#121012')[None, None] + (.030 * (1 - np.clip(tone, 0, 1)) * S0 * (1 - K) if f >= 10 else 0.)[..., None] * np.array([1.15, 1., .9]) if f >= 10 else hexc('#121012'); im = im * (1 - ink[..., None]) + (blk + .028 * (fib * ink)[..., None]) * ink[..., None]
        if f >= 10:                                                          # the stroke is still wet: a cold gleam runs up it and dies
            gx, gy = grab(s.rx, k=1.), grab(s.ry, k=1.); nz = 1 / np.sqrt(1 + gx * gx + gy * gy); l = np.array([-.42, -.70, .58]); h_ = l + [0, 0, 1]; h_ /= np.linalg.norm(h_); sp = np.clip(-gx * nz * h_[0] - gy * nz * h_[1] + nz * h_[2], 0, 1); age = f - (10 + 6 * np.clip(lon / 2900, 0, 1)); wet = np.exp(-np.maximum(age, 0) / 11.) * (age > -.5); run = np.exp(-((lon - 2900 * ((f - 11.) / 15.)) / 420.) ** 2)
            g = S0 * wet * (.16 * sp ** 10 + .62 * sp ** 46 * (.35 + 1.3 * run)); im = im + (np.array([.93, .95, 1.]) - im) * np.clip(g, 0, .85)[..., None]
        if f >= 13:                                                          # the wound: bare paper torn through the lacquer, closing to a hairline that starts to burn. With hairs at the tip it opens behind the hairs of the same brush, too, instead of behind a fade of 60 px (f14, the only frame in which its front can be seen)
            t = f - 13.2; hw = 1.0 + 46. * math.exp(-max(t, 0) / 2.9) * clamp(t * 1.2 + .4); nb = grab(s.gash, k=1.); q = np.abs(side) / (hw * (.35 + 1.25 * nb)); K2 = sticks; L = smooth(1.12, .80, q) * grab(s.scar) * K2 * (grab(s.tip.at(np.interp(493 * (f - 9.75) - 230, s.big['S'], s.big['T']))) if s.tip and f < 16 else smooth(0, 60, 2900 * clamp((f + .25 - 10) / 6.) * 1.02 - lon)); u = float(smooth(7.5, 2.2, hw)); col = lerp(np.array([.985, .955, .88]), np.array([1., .30, .12]), u); im = im + (col - im) * (L * lerp(1., .95, u))[..., None]
            e = float(smooth(18., 29., f)); burn = np.clip((f - 17.5) / 9. * 640 + 1560 - lon, 0, 90) / 90; near = np.clip(cv2.GaussianBlur(sticks, (0, 0), 9) * 1.35, 0, 1); fl = 1 + .06 * math.sin(f * 1.9) + .04 * math.sin(f * 3.7 + 1); I = e * burn * fl * (1 + .55 * o); c1 = 1.05 + .55 * gp
            core = np.exp(-(side / c1) ** 2) * near; g1 = np.exp(-np.abs(side) / 5.5) * near; g2 = np.exp(-np.abs(side) / 19.) * near ** 2; gl = (I * (.60 * g1 + .27 * g2))[..., None] * np.array([1., .23, .085]); im = 1 - (1 - im) * (1 - np.clip(gl, 0, 1)); im = im + (np.array([1., .62 + .16 * o, .36 + .20 * o]) - im) * np.clip(core * I, 0, 1)[..., None]
        x, y = (np.arange(W) - W / 2) / (W / 2), (np.arange(H) - H / 2) / (H / 2); vg = 1 - .085 * np.clip((x[None] ** 2 * .8 + y[:, None] ** 2 * .45), 0, 2) ** 1.4 * (1 - w); return np.clip(im * vg[..., None], 0, 1).astype(np.float32)


def cut(asset='frog', preview=True, d=None):
    """build/ink/s17/0000.png .. 0047.png, RGB."""
    C = Cut(asset); d = d or os.path.join(OUT, 's17')
    for f in range(48): save_png(f'{d}/{f:04d}.png', C.frame(f))
    if preview: movie('s17', (load_png(f'{d}/{f:04d}.png') for f in range(48)))



# ======================================================================================================================
#  3. s21, the end card: つづく
# ======================================================================================================================
# old pond / a frog jumps in / the sound of water. Times in frames of the shot, places in px of the picture.
END = dict(dur=192, x0=800, x=892, y=112, k=.338, write=(8, 48), stamp=54, seal=(1002, 862, 94), text=(1084, 848, 911, 668), latin=(43, 54), credit=(72.5, 76.5, 77.5, 81.5), line1=40., line2=50., perch=1592, eye=18.,
           hop=(55, 67), kero=72, blink=(100.6, 107.4), turn=(125.2, 128.2), crouch=128, leap=132, dive=144, dive_x=2034, water=(2034, 896), wave=(145.5, 84., 5.5), black=182)      # credit: the last line begins, reaches its comma, goes on, is written; wave: born, px a frame, life of the writing after it has passed
WAVES = ((143.6, 12., 1.00, 9., 34., 0), (148.0, 9.5, .84, 8., 31., 4), (152.6, 8.0, .66, 7., 28., 18))      # the rings: born, half width of the line, reach, dries from .. to (frames of age), px to the right of the first
DROPS = np.array([(2.1, 20.4, .3, 4.2, 0.), (-11.5, 18.5, .9, 3.0, .1), (-5.6, 27., -.7, 1.9, .3), (9.4, 24.5, -.9, 2.5, .2), (16.5, 13.5, 1.0, 2.1, 0.), (-19., 11.5, -.4, 1.5, .2), (6.2, 12.5, 1.6, 1.4, .7), (3.4, 31., -.3, 1.2, .5)])      # across, up, towards us (px a frame), radius, delay; the first falls back into the middle and makes the last ring


def TSUDZUKU():
    """つづく in one breath, the characters linked by hairlines (renmen) as in a letter; 1000 units = the width of the column. The last stroke of く simply runs on, because so does the story.
    Durations and pauses add up to the 40 frames of f8-f48, so they are frames: the brush sounds in src/audio/foley.py (ink_end) sit on 8, 20.5, 31.5, 34.2 and 38.5."""
    return [([(92, 214, .06, .8, 1), (134, 244, .52, .55, .9), (166, 252, .74, .42, .6), (262, 212, .56, .85, .1), (430, 164, .36, 1.2), (640, 134, .46, 1.05), (815, 172, .92, .66), (908, 292, 1.20, .56), (850, 430, .98, .85), (668, 548, .46, 1.3), (476, 622, .13, 1.5), (330, 694, .050, 1.7), (205, 776, .060, 1.4),
              (146, 842, .32, .7), (196, 846, .66, .48), (320, 794, .58, .85), (530, 710, .37, 1.2), (745, 676, .52, 1.05), (934, 738, 1.02, .60), (992, 880, 1.28, .60), (890, 1048, .98, .92), (660, 1176, .50, 1.35), (462, 1242, .16, 1.55), (384, 1266, .0, 1.7)], 60, (1.12, .26), 21.5, 0.),
            ([(1000, 512, .10, .8, 1), (1032, 548, .62, .7, .8), (1082, 616, .92, .5, .6), (1098, 646, .50, .4, .5)], 58, (1.1, .95), 1.6, 2.0), ([(1130, 440, .10, .8, 1), (1160, 474, .58, .7, .8), (1206, 538, .86, .5, .6), (1221, 566, .46, .4, .5)], 58, (1.0, .85), 1.6, 1.1),
            ([(752, 1288, .10, .8, .8), (708, 1322, .50, .7, .3), (560, 1410, .70, .95), (374, 1526, .92, .85), (290, 1612, 1.04, .42), (350, 1698, .86, .62), (520, 1772, .94, .95), (760, 1830, 1.04, 1.15), (1060, 1858, .88, 1.5), (1450, 1854, .66, 1.9), (1880, 1828, .50, 2.3), (2260, 1798, .30, 2.6), (2520, 1778, .04, 2.8)], 60, (1.05, .14), 9.5, 2.7)]


def card_mattes(asset='frog'):
    """The acting of the end card, straight from the rig (src/post/ink_frog.py): a map of his body parts for every frame in which he moves, and his bones in card.json. Rendered again only when the asset, the rig or the acting changed.
    It has a folder of its own: the silhouettes of s17 are never touched."""
    import subprocess
    src = [os.path.join(ROOT, *q) for q in (('build', 'assets', asset + '.blend'), ('src', 'kaeru', 'rig.py'), ('src', 'post', 'ink_frog.py'))]; d = os.path.join(MATTES, asset + '_card'); js = os.path.join(d, 'card.json')
    if not os.path.exists(js) or os.path.getmtime(js) < max(map(os.path.getmtime, src)): subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'bl'), src[2], asset, d], check=True, cwd=ROOT, env={**os.environ, 'BL_LIGHT': '1'})
    return d


def rot2(d): c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return np.array([[c, -s], [s, c]])


SAC = dict(c=(-.58, .28, 2.30, .66), wide=1.16, sag=.08, flat=1.10, strip=4.4, gap=2.7, open=(-.75, .30), dir=-98., R0=.62, pt=.35, tone=(-.42, .46), spec=.15, rim=.30, ao=.30, relief=.70)      # the vocal sac. c: where it hangs from the head (y, z; how far it sinks as it fills), form; strip of chin above it, black sliver round it (px) and where that opens; direction and scale of the bristle marks; tone in shadow and light, gleam, light at the edge, shadow under the lip, relief


class Croaker:
    """The tiny hero of the end card, painted. The rig gives a map of his body parts and his bones (card_mattes); everything one sees is brushwork: the parts are filled with strokes of the lettering's own white-gold paste, slivers of bare black part them
    (the woodcut principle of s17), and eyes, lip line, headband, sword and ribbons are strokes of the brush engine, set on the bones in three dimensions. Mirrored, so that he faces the lettering."""
    UP, N = 4, 380                                                       # he is painted at UP times the size of the picture, in a window of N px
    TONE = dict(body=-.75)                                               # clothes a little deeper than skin
    LIP = ([0, .3, .6, .82, 1., 1.18], [.035, .03, .01, -.02, -.075, -.16])      # the scowl: height of the lip line from the middle of the mouth to its corner
    def __init__(s, asset='frog'):
        import json
        s.d = card_mattes(asset); s.J = J = json.load(open(os.path.join(s.d, 'card.json'))); s.w, s.h = J['size']; s.F = {int(k): {b: np.array(m) for b, m in v.items()} for k, v in J['frames'].items()}; s.P = np.array(J['P']); s.rest = {k: np.array(v) for k, v in J['rest'].items()}; s.parts = list(J['parts']); s.maps = {}
        ppc = 85 / 36 * s.w / 21.; s.k = END['eye'] / (J['eye_r'] * ppc); s.cm = ppc * s.k; n = s.N * s.UP      # k: map px -> picture px; cm: picture px to one centimetre of frog
        s.tooth = tooth_map(n, n, 77); s.grain = cv2.resize(field(s.N, s.N, 1.6, 58, 2), (n, n), interpolation=cv2.INTER_CUBIC); s.wob = field(n, n, 9 * s.UP, 83, 2); B = np.array(J['band']); s.bang = B[:, 0]; s.band = np.stack([B[:, 1], B[:, 2], B[:, 3] - .15 * smooth(100, 60, np.abs(B[:, 0]))], 1)
        # the paste: a sheet of overlapping strokes of the brush that wrote the characters
        D, U, E, T = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32), np.full((n, n), 1e3, np.float32), np.full((n, n), 1e9, np.float32)
        for i, y in enumerate(np.arange(8, s.N, 25.)): q = 16 * math.sin(i * 2.4); Stroke([(-30, y + q * .3, .9, 1, 0), (s.N * .3, y - 5, 1., 1, 0), (s.N * .7, y + 4, .95, 1.2, 0), (s.N + 30, y - q * .3, .9, 1.2, 0)][::1 if i % 2 else -1], w=18., load=(1.05, .55), phi=180. if i % 2 else 0., seed=300 + i, ink=3.0).draw(D, U, E, T, s.tooth, s.UP)
        s.paste = np.stack(s.relief(D), 2); D, U, E, T = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32), np.full((n, n), 1e3, np.float32), np.full((n, n), 1e9, np.float32)
        Stroke([(-60, s.N * .5 + 4, .92, 1, 0), (s.N * .3, s.N * .5 - 4, 1., 1, 0), (s.N * .7, s.N * .5 + 3, .96, 1.2, 0), (s.N + 60, s.N * .5 - 3, .9, 1.2, 0)], w=52., load=(1.08, .72), phi=180., seed=320, ink=3.0).draw(D, U, E, T, s.tooth, s.UP); s.dab = np.stack(s.relief(D), 2)      # one broad stroke: the skin of the throat
    def relief(s, D): return cv2.GaussianBlur(np.minimum(D, 8.) * .30, (0, 0), .62 * s.UP), smooth(1.2, 6.5, cv2.GaussianBlur(D, (0, 0), 1.2 * s.UP))      # ridges of the bristles; body of the paste
    # -- where things are
    def key(s, f): return max((k for k in s.F if k <= f), default=min(s.F))
    def px(s, f, bone, p):
        """Points of the rest pose that hang on a bone -> px of the map (mirrored)."""
        p = np.atleast_2d(np.asarray(p, float)); v = np.c_[p, np.ones(len(p))] @ s.F[s.key(f)][bone].T @ s.P.T; return np.c_[s.w - v[:, 0] / v[:, 2], v[:, 1] / v[:, 2]]
    def depth(s, f, bone, p): return float(s.P[2] @ s.F[s.key(f)][bone] @ [*p, 1.])
    def map(s, f):
        """Number of the body part in every px, 0 = nothing."""
        f = s.key(f)
        if f not in s.maps:
            a = cv2.imread(os.path.join(s.d, f'f{f:03d}.png'), -1)[:, ::-1]; q = (a[..., 2::-1] > 94).astype(np.int32) + (a[..., 2::-1] > 222); c = q @ np.array([9, 3, 1]); o = np.zeros(c.shape, np.uint8)
            for i, v in enumerate(s.J['parts'].values()): o[(c == np.dot(v, [9, 3, 1])) & (a[..., 3] > 127)] = i + 1
            n, lb, st, _ = cv2.connectedComponentsWithStats((o == 1).astype(np.uint8), connectivity=8)
            for i in np.argsort(-st[1:, 4])[1:] + 1: o[lb == i] = 2      # scraps of the neck in the armholes belong to the body
            s.maps = {f: o} if len(s.maps) > 3 else {**s.maps, f: o}
        return s.maps[f]
    # -- the brush
    def line(s, M, P, w, pr, load=(1.3, 1.05), seed=140, tail=.8, human=.5, paste=None):
        """One line of the brush on the canvas M: P in canvas px, w = half width in picture px, pr = pressure along it. paste = (relief, tone, shade): the sheet it leaves its own paste on."""
        U = s.UP; P = np.asarray(P, float) / U; a = np.clip(np.floor(P.min(0) - 3 * w - 3), 0, s.N).astype(int); b = np.clip(np.ceil(P.max(0) + 3 * w + 3), 0, s.N).astype(int)
        if (b - a).min() < 2: return
        sl = np.s_[a[1] * U:b[1] * U, a[0] * U:b[0] * U]; th = s.tooth[sl]; D = np.zeros_like(th); W_, E, T = D.copy(), np.full_like(D, 1e3), np.full_like(D, 1e9)
        Stroke([(*p, float(r), 1., 0) for p, r in zip(P, np.broadcast_to(pr, len(P)))], w=w, load=load, seed=seed, human=human, tail=tail, n=44, phi=math.degrees(math.atan2(*(P[1] - P[0])[::-1])) + 180).draw(D, W_, E, T, th, U, *a); c, _ = fuse(D, W_, E, th, U, .6, seed); M[sl] = np.maximum(M[sl], c)
        if paste: h, t = s.relief(D); paste[0][sl] += (h - paste[0][sl]) * c; paste[1][sl] += (t + paste[2] - paste[1][sl]) * c
    def draw(s, f, anchor, rot=0., sq=1., blink=0., puff=0., gape=0., age=99., drag=None, ribbons=None, silk=False):
        """The frog of frame f, with px `anchor` of the map at (N/2, .62 N) of his window: premultiplied colour and coverage, UP times the size of the picture. rot in degrees, sq = squash; blink, puff (throat), gape (mouth) 0..1;
        age = frames since the paste was laid (it gleams while it is wet); drag = (dx, dy): dry streaks torn off against the motion; ribbons: two lines in picture px, seen from the knot; silk: they are not torn along with him."""
        U = s.UP; N = s.N * U; k = s.k * U; ids = s.map(f); L = rot2(rot) @ np.diag([1 / math.sqrt(sq), sq]) * k; o = np.array([s.N / 2, s.N * .62]) * U; anchor = np.asarray(anchor, float); T = lambda p: (np.asarray(p, float) - anchor) @ L.T + o; b = o - L @ anchor; M = np.float32([[*L[0], b[0]], [*L[1], b[1]]]); zero = lambda: np.zeros((N, N), np.float32)
        warp = lambda a: cv2.warpAffine(cv2.GaussianBlur(a.astype(np.float32), (0, 0), max(.4, .42 / k)), M, (N, N), flags=cv2.INTER_LINEAR); dist = lambda a: cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, 3); th = s.tooth; full = warp(ids > 0); G = {n: warp(m) for n, v in dict(head=('head', 'tongue'), body=('torso', 'shorts'), armL=('armL',), armR=('armR',), legL=('legL',), legR=('legR',)).items() if (m := np.isin(ids, [s.parts.index(j) + 1 for j in v])).any()}
        if puff > .02:                                                       # the vocal sac: an ellipse under his chin (offset sx, sy, radius sr, distance sd). Half empty it is no more than a bulge of the throat
            yy, xx = np.mgrid[0:N, 0:N].astype(np.float32); r3 = .10 + .54 * puff; C = T(s.px(f, 'head', (0, SAC['c'][0] - SAC['c'][1] * r3, SAC['c'][2] - SAC['c'][3] * r3)))[0]; sr = r3 * s.cm * U; sx, sy = xx - C[0], yy - C[1]; an = np.arctan2(sy, sx); sd = np.hypot(sx / (SAC['wide'] + SAC['sag'] * sy / sr), sy * SAC['flat']) + .018 * sr * np.sin(2 * an + .6) + .012 * sr * np.sin(3 * an + 2.) + U * (.40 * (th - .5) + .25 * s.wob); bag = sx, sy, sr, sd
            if puff <= .5: b_ = smooth(sr + .5 * U, sr - .5 * U, sd); full = np.maximum(full, b_); G = {n: np.maximum(v, b_) if n == 'head' else v * (1 - b_) for n, v in G.items()}
        # every part is filled with paste, brushed along its own length; between two parts a sliver stays bare
        A = smooth(-.16, .16, cv2.GaussianBlur(full, (0, 0), .45 * U) - .5 + .13 * (th - .5)); cut, relief, tone = zero(), zero(), zero()
        for i, (n, v) in enumerate(G.items()):
            ys, xs = np.nonzero(v[::8, ::8] > .5)
            if len(xs) < 4: continue
            c = np.array([xs.mean(), ys.mean()]) * 8; ax = np.linalg.eigh(np.cov(np.stack([xs, ys])) + np.eye(2) * .5)[1][:, 1]; R = rot2(-8. + rot if n == 'head' else math.degrees(math.atan2(ax[1], ax[0]))); src = np.array([.32 + .11 * (i % 4), .30 + .13 * (i % 3)]) * N; p = cv2.warpAffine(s.paste, np.float32([[*R.T[0], src[0] - R.T[0] @ c], [*R.T[1], src[1] - R.T[1] @ c]]), (N, N), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
            w = smooth(.35, .65, v); relief += (p[..., 0] - relief) * w; tone += (p[..., 1] + s.TONE.get(n, 0.) - tone) * w; ins = v > .5; wd = 1.9 * U * (.62 + .26 * s.wob) * (1.2 if n == 'head' else 1.); cut = np.maximum(cut, smooth(wd + .5 * U, wd - .5 * U, dist(~ins)) * ~ins)
        A = A * (1 - cut * smooth(-.35, .05, .42 - (th - .5) + .25 * s.wob)); out = dist(cv2.GaussianBlur(full, (0, 0), .45 * U) <= .5)
        # the scabbard: one stroke, behind him
        S = zero(); y0, d0 = s.rest['saya'][:3, 3], s.rest['saya'][:3, 2]; own = [zero(), zero(), -.35]; s.line(S, T(s.px(f, 'saya', y0 + d0 * np.linspace(-.1, 2.5, 9)[:, None])), 2.6, (.8, .95, 1., 1., 1., 1., .96, .86, .45), load=(1.1, .62), seed=170, human=.3, tail=.4, paste=own); v = smooth(1.6 * U, 2.5 * U, out); S *= v; relief += (own[0] - relief) * (v > .01); tone += (own[1] - tone) * (v > .01)
        # the face, set on the bones of the head: lines of bare black
        K = zero(); hd = lambda p: T(s.px(f, 'head', p)); view = s.P[2, :3] / np.linalg.norm(s.P[2, :3]); Bh = s.F[s.key(f)]['head'][:3, :3]; er, Er = END['eye'] * U, s.J['eye_r']; far = {t: s.depth(f, 'head', s.rest['eye.' + t][:3, 3]) for t in 'LR'}; order = sorted('LR', key=lambda t: -far[t]); up = s.P[:2, :3] @ Bh @ [0, 0, 1.]; lean = math.radians(rot) - math.atan2(up[0], -up[1])
        for t in order:                                                      # a ball under a heavy, almost level lid; the near one covers the far one
            g = 1 if t == 'L' else -1; c3 = s.rest['eye.' + t][:3, 3]; C = hd(c3)[0]; a = math.radians(16. * g); R0 = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); face = -(view @ (Bh @ R0 @ [0, -1., 0])); on = lambda ya, pi: hd(c3 + Er * (R0 @ np.stack([np.sin(ya) * np.cos(pi), -np.cos(ya) * np.cos(pi), np.sin(pi)])).T)
            if t == order[1] and abs(far['L'] - far['R']) > .3: cv2.circle(K, (int(C[0]), int(C[1])), int(er * .97), 0., -1)
            an = np.radians(np.linspace(14, 166, 15)) + lean; fl = float(smooth(-.35, .1, face))
            if fl > .05: s.line(K, C + er * .98 * np.stack([np.cos(an), np.sin(an)], 1), 1.25, (.12 + np.sin(np.linspace(0, math.pi, 15)) ** .6) * fl, seed=140 + (g > 0))
            if face > .12:
                ya = np.radians(np.linspace(-42, 42, 19)); u = np.linspace(-1, 1, 19); rd = np.sqrt(np.clip(1 - u * u, 0, 1)); lid = np.radians(4. + 7. * u * g); low = np.radians(-25.) * rd + lid * (1 - rd); hi, lo = on(ya, lid + (low - lid) * blink), on(ya, low)
                if blink < .92: im = np.zeros((N, N), np.uint8); cv2.fillPoly(im, [np.round(np.r_[hi, lo[::-1]] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); K = np.maximum(K, im.astype(np.float32) / 255)
                s.line(K, hi, 1.05 + .45 * blink, .25 + .9 * np.sin(np.linspace(0, math.pi, 19)) ** .5, seed=150 + (g > 0))
        a = np.radians(np.linspace(-60, 60, 81)); t = np.abs(a) / math.radians(51); r = 1.18 + .065 * np.clip(t, 0, 1.2) ** 2; z = 2.405 + np.interp(t, *s.LIP); vis = -(np.stack([np.sin(a), -np.cos(a), 0 * a], 1) @ Bh.T @ view) > .05; lip = lambda dz: hd(np.stack([r * np.sin(a), .15 - r * np.cos(a), z - dz], 1))[vis]; Q = lip(0.)      # the wide line of the lips, far back under the eyes
        if len(Q) > 6:
            u = np.linspace(0, 1, 17); rs = lambda P: np.stack([np.interp(u * (len(P) - 1), np.arange(len(P)), P[:, j]) for j in (0, 1)], 1); s.line(K, rs(Q), 2.1, .30 + .85 * np.sin(math.pi * u ** .9) ** .55, seed=143)
            if gape > .02: lo = lip(.26 * gape * np.clip(np.cos(a * 1.55), 0, 1) ** .8); im = np.zeros((N, N), np.uint8); sd = np.array([math.copysign(12. * U, Q[0][0] - Q[-1][0]), 0]); ex = lambda P, *k: np.r_[[P[0] + sd], P, [P[-1] - sd * a - [0, b * U] for a, b in k]]; cv2.fillPoly(im, [np.round(np.r_[ex(Q, (.06, 1.2), (.18, 4.), (1., 16.)), ex(lo, (1., 0.))[::-1]] * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); K = np.maximum(K, im.astype(np.float32) / 255); s.line(K, rs(lo), 1.0, .3 + .7 * np.sin(math.pi * u) ** .6, seed=144)
        A = np.maximum(A * (1 - K), S); d = dist(A > .5) / U; tone = tone * smooth(0, 2.4, d) - .10 * smooth(1.6, 0, d); wet = cv2.GaussianBlur(smooth(0, 7., d) * 6., (0, 0), .9 * U) if age < 110 else zero()
        # the vocal sac: his own skin, blown up. It hangs out from under the lower lip, one broad dab of the same brush whose bristle marks run round the form; the sliver that parts his limbs parts it from his body too, and dies out towards the lip
        ball = zero()
        if puff > .5 and len(Q) > 6:
            sx, sy, sr, sd = bag; o_ = np.argsort(Q[:, 0]); lipy = np.interp(np.arange(N), Q[o_, 0], Q[o_, 1]).astype(np.float32)[None]; below = yy - lipy - SAC['strip'] * U; under = smooth(-.5 * U, .5 * U, below)
            gap = SAC['gap'] * U * (.74 + .26 * s.wob) * smooth(*SAC['open'], sy / sr); A = A * (1 - smooth(gap + .5 * U, gap - .5 * U, sd - sr) * np.minimum(gap / U, 1) * under); ball = smooth(sr + .5 * U, sr - .5 * U, sd) * under
            q = np.clip(sd / sr, 0, 1); z = np.sqrt(np.clip(1 - q * q, 0, 1)); nx, ny = sx / sr / SAC['wide'], sy / sr * SAC['flat']; g_ = math.radians(SAC['dir'] + rot); ux, uy = math.cos(g_), math.sin(g_); al, be = nx * ux + ny * uy, -nx * uy + ny * ux; lat = np.arcsin(np.clip(al * .94 + z * .34, -1, 1)); lon = np.arctan2(be, z * .94 - al * .34); lit = -.46 * nx - .56 * ny + .69 * z; R0 = SAC['R0'] * s.cm * U
            pr, pt = (cv2.remap(s.dab[..., i], (N * .40 + lon * R0).astype(np.float32), (N * .5 - lat * R0).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) for i in (0, 1)); back = smooth(.80, .95, q) * smooth(.30, .85, nx * .64 + ny * .77)
            tone = tone * (1 - ball) + ball * (SAC['pt'] * pt + lerp(*SAC['tone'], smooth(-.12, .66, lit)) + SAC['spec'] * smooth(.930, .985, lit + .012 * (pt - .5)) + SAC['rim'] * back - SAC['ao'] * smooth(3.4 * U, 0, below)); A = A * (1 - ball) + ball * (1 - K); relief = relief * (1 - ball) + ball * pr * SAC['relief']; wet = wet * (1 - ball)
        # the headband: one stroke round the brow, below the crowns of the two domes; knot and ribbons
        R, B = zero(), zero(); nv = np.stack([np.sin(np.radians(s.bang)), -np.cos(np.radians(s.bang)), 0 * s.bang], 1) @ Bh.T @ view; i = np.nonzero(nv < -.12)[0]; j = np.nonzero(np.diff(i) > 1)[0]; i = np.r_[i[j[0] + 1:], i[:j[0] + 1]] if len(j) else i; P = hd(s.band[i])
        if len(P) > 6:
            t = np.gradient(P, axis=0); mid = int(np.argmin(nv[i])); e = t[mid] / np.hypot(*t[mid]); t = t / np.maximum(np.hypot(*t.T), 1e-6)[:, None]; ok = t @ e > .42; a0 = a1 = mid      # as far as it runs across the head; where it turns away from us it ends
            while a0 > 0 and ok[a0 - 1]: a0 -= 1
            while a1 < len(P) - 1 and ok[a1 + 1]: a1 += 1
            P = P[a0:a1 + 1]; X = np.r_[[P[0] - t[a0] * 14 * U], P, [P[-1] + t[a1] * 14 * U]]; s.line(R, X, 3.2, np.interp(np.linspace(0, 1, len(X)), [0, .5, 1], [.92, 1.06, .96]), load=(1.15, .74), seed=160, human=.35, tail=.5); on = np.zeros((N, N), np.uint8); cv2.polylines(on, [np.round(P[1:-1] * 16).astype(np.int32)], False, 1, int(9 * U), cv2.LINE_8, 4); h = (G['head'] > .5).astype(np.uint8); e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(26 * U) | 1,) * 2); R *= np.maximum(smooth(1.5 * U, .7 * U, dist(h == 0)), on * cv2.morphologyEx(h, cv2.MORPH_CLOSE, e))      # it bridges the dip between the domes
        kn = T(s.px(f, 'head', (0, .84, 2.63)))[0]
        if ribbons is not None:
            for j, P in enumerate(ribbons): s.line(B, np.asarray(P) * U + kn, (3.3, 2.8)[j], np.interp(np.linspace(0, 1, len(P)), [0, .10, .55, .9, 1], [.45, .75, 1.1, .85, .15]), load=(1.05, .42), seed=165 + j, human=.35, tail=.5)
            cv2.ellipse(B, (int(kn[0]), int(kn[1])), (int(3.7 * U), int(3.0 * U)), 20, 0, 360, 1., -1, cv2.LINE_AA)
        B *= smooth(.6 * U, 1.9 * U, out)                                    # what flutters behind him does not show through the slivers
        # ribbons, frog, headband: one over the other
        grad = lambda a: [cv2.Sobel(a.astype(np.float32), cv2.CV_32F, *q, ksize=3) / 8 * U for q in ((1, 0), (0, 1))]; gr = s.grain * (1 - ball); red = VERMILION * 1.06 * (1 + .05 * gr[..., None]); back = np.dstack([red, np.ones_like(gr)]) * B[..., None]; im = back * (not silk)
        for c, a in ((gild(*grad(wet), *grad(relief), tone, np.full((N, N), age, np.float32), gr), A), (red, R)): im = im * (1 - a[..., None]) + np.dstack([c, np.ones_like(a)]) * a[..., None]
        im = im.astype(np.float32); im = s.smear(im, drag, np.maximum(K * .94, cut * .45)) if drag is not None and math.hypot(*drag) > 6 else im; return (im + back * (1 - im[..., 3:])).astype(np.float32) if silk else im
    def smear(s, im, drag, keep, seed=5):
        """Dry drags torn off the trailing side, as in s17: bristles that keep a little paste run on against the motion. keep: what stays black (his face does not lose its lines)."""
        from scipy.special import erf
        U = s.UP; N = im.shape[0]; an = math.degrees(math.atan2(drag[1], drag[0])); ln = math.hypot(*drag) * U; turn = lambda a, d, **q: cv2.warpAffine(a, cv2.getRotationMatrix2D((N / 2, N / 2), d, 1.), (N, N), flags=cv2.INTER_LINEAR, **q); q = turn(im, an); th = turn(s.tooth, an, borderMode=cv2.BORDER_REFLECT)      # now it runs along +x
        g = .5 + .5 * erf((field(1, N, 2.6 * U, seed)[0] * .8 + field(1, N, .8 * U, seed + 1)[0] * .6) / math.sqrt(2)); reach = np.clip((g - .45) / .55, 0, 1) ** 1.4 * ln; e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2.5 * U) | 1,) * 2); a = q[..., 3]; src = q * (np.minimum(cv2.morphologyEx(a, cv2.MORPH_OPEN, e), a) / np.maximum(a, 1e-4))[..., None]; tr = np.zeros_like(q)
        for v in np.linspace(.03, 1, 36): d = int(round(v * ln)); sh = np.zeros_like(q); sh[:, d:] = src[:, :N - d]; sh *= (smooth(d - .6 * U, d + .8 * U, reach)[:, None] * smooth(.05 + .62 * v, .22 + .62 * v, th + .22))[..., None]; tr = np.where(sh[..., 3:] > tr[..., 3:], sh, tr)
        return (im + turn(tr, -an) * ((1 - im[..., 3:]) * (1 - keep[..., None]))).astype(np.float32)
    def place(s, im, x, y, blur=(0., 0.)):
        """His window at the size of the picture, the anchor at (x, y), exact to a fraction of a px; blur = way in px while the shutter is open. Returns it with the place of its upper left corner."""
        U = s.UP; N = s.N * U; X, Y = math.floor(x), math.floor(y); im = cv2.warpAffine(im, np.float32([[1, 0, (x - X) * U], [0, 1, (y - Y) * U]]), (N, N), flags=cv2.INTER_LINEAR); l = math.hypot(*blur) * U
        if l > 2: h = int(l / 2) + 2; yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32); c, n = blur[0] * U / l, blur[1] * U / l; q = np.clip(l / 2 - np.abs(xx * c + yy * n) + .5, 0, 1) * np.clip(1.2 - np.abs(-xx * n + yy * c), 0, 1); im = cv2.filter2D(im, -1, q / q.sum())
        return cv2.resize(im, (s.N, s.N), interpolation=cv2.INTER_AREA), X - s.N // 2, Y - int(round(s.N * .62))


class Pond:
    """Black water, seen flat. A ring is one stroke of the brush, an enso: painted once by the engine along a straight line, at N degrees of dryness, then bent round its circle on the plane of the water (true perspective) and shaded like the lettering."""
    LEN, HW, N, SS, D, ASPECT = 2400, 34., 9, 2, 470., .225                  # length and half width of the straight stroke, degrees of dryness, oversampling, distance of the eye, how flat a circle looks
    RINGS = [dict(load=(1.02, .40), last=-.13, start=214, turns=1.05, spiral=.055, wob=((1, .010, 1.), (2, .016, .6), (3, .012, 2.1), (5, .004, 4.)), pts=[(0, .25, .8, 1, 0), (.015, .66, .5, .7, .02), (.05, .95, .8, .1, .03), (.16, 1.0, 1.2, 0, -.05), (.32, .74, 1.4, 0, .06), (.48, .50, 1.5, 0, 0), (.64, .66, 1.4, 0, -.06), (.80, .92, 1.3, 0, .05), (.92, .62, 1.6, 0, .0), (.985, .22, 1.9, 0, .02), (1., .0, 2., 0, .03)]),
             dict(load=(.92, .26), last=-.04, start=40, turns=.97, spiral=-.035, wob=((1, .012, 4.), (2, .018, 3.6), (3, .013, .4), (5, .005, 1.)), pts=[(0, .20, .8, 1, 0), (.02, .60, .5, .7, .02), (.08, .84, .9, 0, .04), (.26, .62, 1.3, 0, -.05), (.45, .90, 1.2, 0, .04), (.62, .96, 1.3, 0, -.03), (.80, .56, 1.6, 0, .05), (.96, .24, 1.9, 0, 0), (1., .0, 2., 0, 0)]),
             dict(load=(.84, .18), last=.08, start=262, turns=.93, spiral=.04, wob=((1, .012, 2.), (2, .020, 1.6), (3, .014, 5.), (4, .007, 2.)), pts=[(0, .20, .8, 1, 0), (.03, .62, .5, .7, .02), (.12, .86, 1., 0, .04), (.34, .58, 1.3, 0, -.05), (.58, .78, 1.3, 0, .05), (.80, .48, 1.6, 0, .0), (.96, .20, 1.9, 0, 0), (1., .0, 2., 0, 0)])]      # pts: way along the ring, pressure, speed, how round the brush stands, offset
    M = 80                                                                   # margin round the straight stroke
    def __init__(s, x, y, seed=7):
        s.x, s.y = x, y; s.tex = []; s.h = h = int(s.HW * 2 + 70); w = s.LEN + 2 * s.M
        for i, q in enumerate(s.RINGS):
            tooth = tooth_map(h, w, seed * 10 + i); A, Z = [], None
            for dry in np.linspace(0, 1, s.N):                                # from wet to the last hair: at 1 nothing is left on the paper
                D, U, E, T = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32), np.full((h, w), 1e3, np.float32), np.full((h, w), 1e9, np.float32); Stroke([(s.M + s.LEN * u, h / 2 + s.HW * o, p, v, hd) for u, p, v, hd, o in q['pts']], w=s.HW, load=(q['load'][0] - (q['load'][0] - q['last']) * dry, q['load'][1] - (q['load'][1] + .45) * dry), phi=-150., seed=seed * 100 + i, human=.8, tail=1.3, edge=.75, soft=.36, soak=.25, ink=3.0, n=110).draw(D, U, E, T, tooth, 1., 0., 0.)
                A.append(fuse(D, U, E, tooth, 1., .9, seed + i)[0]); Z = cv2.GaussianBlur(np.minimum(D, 8.) * .30, (0, 0), .7) if Z is None else Z
            s.tex.append((np.stack(A).astype(np.float32), Z.astype(np.float32)))
    @staticmethod
    def spread(t): return 44. * (1 - math.exp(-t / .5)) + 384. * (1 - math.exp(-t / 13.)) + 2.15 * t      # radius of a ring t frames after its birth; the widest stays inside the picture until it is dry
    def plane(s, x0, y0, w, h):
        """Distance and direction on the water (px of the picture at the point of entry; 90 degrees = away from us) for a window of the picture."""
        k = s.SS; x = (np.arange(w * k, dtype=np.float32) + .5) / k + x0 - s.x; y = (np.arange(h * k, dtype=np.float32) + .5) / k + y0 - s.y; q = np.maximum(1 + y / s.D, .05)[:, None]; X = x[None] / q; Z = s.D / s.ASPECT * (1 / q - 1) * np.ones_like(X); return np.hypot(X, Z), np.arctan2(Z, X)
    def ring(s, i, r, th, R, hw, dry):
        """Coverage and relief of ring i at radius R; hw = half width of the line in px on our side; dry 0..1."""
        q = s.RINGS[i]; k = s.SS; A, H_ = s.tex[i]; wob = sum(a * np.cos(n * th + p) for n, a, p in q['wob']); u0 = ((math.radians(q['start']) - th) % (2 * math.pi)) / (2 * math.pi); lw = hw * (.72 - .28 * np.sin(th)); gy, gx = np.gradient(r); g = np.hypot(gx, gy) * k + 1e-6; L_ = s.LEN + 2 * s.M
        size = (max(8, int(round(L_ * min(1., 2 * math.pi * R * .72 * k / s.LEN)))), max(6, int(round(s.h * min(1., 1.25 * hw * k / s.HW))))); j = clamp(dry) * (s.N - 1); a = min(s.N - 2, int(j)); tx = cv2.resize(A[a] + (A[a + 1] - A[a]) * (j - a), size, interpolation=cv2.INTER_AREA); hx = cv2.resize(H_, size, interpolation=cv2.INTER_AREA); C, Z = np.zeros_like(r), np.zeros_like(r)
        for wrap in (0, 1)[:1 + (q['turns'] > 1)]:                       # the end of the stroke runs on past its beginning, a little outside it
            u = (u0 + wrap) / q['turns']; v = (r - R * (1 + wob + q['spiral'] * (u - .5))) / g / lw; ok = (np.abs(v) < 1.7) & (u < 1.02); mx = np.where(ok, (s.M + s.LEN * u) / L_ * size[0] - .5, -9.).astype(np.float32); my = np.where(ok, (s.h / 2 + v * s.HW) / s.h * size[1] - .5, -9.).astype(np.float32); c, z = (cv2.remap(t, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) for t in (tx, hx)); C = 1 - (1 - C) * (1 - c); Z = np.maximum(Z, z * c)
        return C, Z


class EndCard:
    RW = 1420                                                            # working window of the lettering
    def __init__(s, asset='frog'):
        c = END; ss = 2.5; w, h = s.RW, H; s.x0 = c['x0']; tooth = tooth_map(int(h * ss), int(w * ss), 51); k = c['k'] * 1000; a, b = c['write']; s.st = lay(TSUDZUKU(), c['x'] - s.x0, c['y'], k, a, b - a, 23); s.L = [Layer(q, tooth, ss, w, h, tip=TIP['s21']) for q in s.st]; sp = Spray(ss, w, h); K = lambda i: s.L[i].info
        for i, n, reach, size, spread, lo, hi in ((0, 10, 26, (.6, 2.4), .5, .15, .45), (0, 10, 30, (.6, 2.4), .45, .72, .97), (3, 34, 44, (.6, 3.0), .30, .45, .98), (3, 9, 90, (.7, 2.6), .14, .8, 1.)): sp.fling(K(i), n, reach, size, spread, 200 + i * 7 + n, lo=lo, hi=hi, wet=.35)
        s.L.append(sp.build(9)); s.grain = field(h, w, 1.6, 55, 2); s.seal = seal(c['seal'][2], 5); s.done = write_state(s.L, 400, w, h); q = s.L[3].info; j = np.nonzero(q['X'] > c['perch'] - s.x0)[0]; j = j[0] if len(j) else -1; s.seat = q['Y'][j] - q['P'][j] * q['w'] * .62
        g = np.mgrid[0:h, 0:w].astype(np.float32); s.yy, s.xx = g; s.frog = Croaker(asset); s.pond = Pond(*c['water']); s.shore = field(1, W, 16., 91)[0]; s.blocking(); s.ropes()
    # -- his way through the card
    def blocking(s):
        """Where he stands, takes off and goes in, measured on the maps, so that soles and fingertips touch what they have to touch."""
        c = END; F = s.frog; px = c['perch']; chest = lambda f: F.px(f, 'chest', (0, 0, 1.5))[0]; s.chest = chest; q = F.P @ [0, -.25, 0, 1.]; s.spot = np.array([F.w - q[0] / q[2], np.nonzero((F.map(72) > 0).any(1))[0].max() - 6 / F.k])      # the point between his limbs that rests on the stroke
        def sole(f): ys, xs = np.nonzero(np.isin(F.map(f), [F.parts.index(n) + 1 for n in ('legL', 'legR')])); j = ys > ys.max() - 12; return (np.array([xs[j].mean(), ys.max()]) - chest(f)) * F.k      # his toes, seen from the chest
        s.land = (chest(67) - s.spot) * F.k; hand = np.mean([F.px(144, 'hand.' + t, F.rest['hand.' + t][:3, 3])[0] - chest(144) for t in 'LR'], 0) * F.k + [2, 26]; s.c0, s.c1, s.c2 = np.array([px, s.seat + 2.]) - sole(132), np.array([px - 4., s.seat - 6.]) - sole(133), np.array(c['water'], float) - [22, 0] - hand      # his chest when the toes push (132), when they let go (133), when the fingertips meet the water (143.6)
        T, rise, dy = 143.6 - 133., 128., s.c2[1] - s.c1[1]; g = ((math.sqrt(2 * rise) + math.sqrt(2 * (rise + dy))) / T) ** 2; s.fly = (s.c2[0] - s.c1[0]) / T, math.sqrt(2 * rise * g), g      # one clean parabola
    @staticmethod
    def puff(f):
        """ke-ro: a big bubble, a dip, a smaller one."""
        return float(np.interp(f, (70.6, 71.4, 72.3, 73.4, 74.4, 75.4, 76.6, 78.5, 80.5), (0, .22, .92, 1.05, .80, .92, .78, .28, 0)))
    @staticmethod
    def bough(f):
        """The dry stroke is a twig: it dips when he lands, breathes while he sits, gives under the crouch, lets him go and springs back."""
        o = 0.
        if f >= 67: t = f - 67; o += 8.5 * math.exp(-t / 4.2) * math.sin(min(t * 1.35, 60) + .55) + 1.6 * (1 - math.exp(-t / 3.)) * (1 - float(smooth(125, 126.4, f))) + 1.5 * math.sin(2 * math.pi * (f - 79) / 36.) * float(smooth(79, 88, f) * smooth(127, 124, f))
        if f >= 125.4: t = f - 125.4; o -= 2.4 * math.exp(-t / 2.4) * math.sin(1.5 * t)
        if 128.2 <= f < 132.4: t = f - 128.2; o += 4.6 * math.exp(-t / 2.6) * math.sin(1.35 * t + .3) + 6.6 * io(t / 3.4)
        if f >= 132.4: t = f - 132.4; o += 11.5 * math.exp(-t / 4.8) * math.cos(1.35 * t + .92)
        return o
    def flex(s, f): b = s.bough(f); r = 1130 - s.x0; q = np.clip((s.xx[0] - r) / (END['perch'] - s.x0 - r), 0, 1.35) ** 1.7; return b * q
    def stance(s, f):
        """Where he is and how: px of the map, its place in the picture, rotation, squash."""
        c = END; f0, f1 = c['hop']; px = c['perch']
        if f < f1: u = max(0., (f - f0) / (f1 - f0)); return s.chest(f), np.array([px + 1080 * (1 - u), lerp(760., s.seat, u) - 4 * 190 * u * (1 - u)]) + s.land, 0., 1.
        if f < 131.6: u = (f - c['turn'][0]) / (c['turn'][1] - c['turn'][0]); pf = s.puff(f); lift = 4 * 15 * u * (1 - u) if 0 < u < 1 else 0.; return s.spot, np.array([px, s.seat + s.bough(f) - lift]), 2.4 * float(smooth(67, 70, f) * smooth(127, 125, f)) + 1.6 * pf, float(np.interp(f - f1, (0, 1, 2, 3.5, 5), (.90, .93, 1.045, .985, 1.))) * (1 + .03 * pf)      # he turns round in a tiny hop
        if f <= 133: u = f - 132; return s.chest(f), s.c0 + (s.c1 - s.c0) * u + [0, s.bough(132) * (1 - u)], 0., 1.
        t = f - 133; vx, vy, g = s.fly; q = max(0., f - 143.6); t -= q; return s.chest(f), s.c1 + [vx * t, -vy * t + g * t * t / 2] + q * (g * t - vy) * np.array([.17, 1.]), 0., 1.      # the water takes hold of him: from there on he slides in along his own axis
    @staticmethod
    def breeze(f):
        """The breeze in his ribbon: strength, phase of the wave that runs through the silk, phases of two slow swells. While he sits there it draws breath: it sinks and slows down as if it were waiting too, comes back a little stronger, and from f120 on it is the steady breeze of the beginning."""
        p = float(smooth(84, 114, f)); return 1. - .40 * float(smooth(84, 98, f) * smooth(111, 101, f)) + .20 * float(smooth(103, 112, f) * smooth(120, 113, f)), .078 * f - .872 * p, .31 * f - 1.157 * p, .23 * f + .763 * p
    def ropes(s, sub=10):
        """The two ribbons of the headband: chains in a light breeze, solved in the frame of the knot. Every move of his head drags them along, but only a part of its jolt goes through them (they are silk). They stream behind him all the time: when he turns round, their picture swings to the other side with him."""
        from scipy.interpolate import PchipInterpolator
        F = s.frog; F0, F1 = END['hop'][0] - 1, END['dive'] + 4; K = []
        for f in range(F0, F1 + 1): a, p, r, sq = s.stance(f); K.append(p + rot2(r) @ (np.diag([1 / math.sqrt(sq), sq]) @ (F.px(f, 'head', (0, .84, 2.63))[0] - a)) * F.k)
        q = PchipInterpolator(np.arange(len(K)), K); dt = 1. / sub; vk = np.gradient(q(np.clip(np.arange((F1 - F0) * sub + 2) * dt, 0, len(K) - 1)), dt, axis=0); ak = np.gradient(vk, dt, axis=0); n = 15; L = 112., 86.; u = np.linspace(0, 1, n); X = [np.stack([l * u, l * u * .1], 1) for l in L]; V = [x * 0 for x in X]; s.rope = {}
        for k in range((F1 - F0) * sub + 1):
            f = F0 + k * dt; m = math.cos(math.pi * io((f - 125.5) / 2.7)); sg = np.array([(1. if m >= 0 else -1.) * (1 - float(smooth(124.2, 125., f) * smooth(129., 128.2, f))), 1.]); vq, aq = vk[k] * sg, ak[k] * sg
            br, w0, w1, w2 = s.breeze(f); lift = 44. * float(smooth(132.6, 134.2, f) * smooth(141.5, 138.5, f))      # the leap throws the silk up: one arc above his back
            if k % sub == 0: s.rope[F0 + k // sub] = [x * [m, 1.] for x in X]
            for j in (0, 1):
                x, v = X[j], V[j]; tg = np.gradient(x, axis=0); tg /= np.maximum(np.hypot(*tg.T), 1e-6)[:, None]; nm = np.stack([-tg[:, 1], tg[:, 0]], 1); rel = np.array([11. + 1.8 * math.sin(w1 + j), (-3.4, -.6)[j] + .8 * math.sin(w2 + 2 * j)]) * br - [0., lift] - vq - v
                a = nm * (rel * nm).sum(1)[:, None] * .66 + tg * (rel * tg).sum(1)[:, None] * .16 + [0, 1.2] - aq * .20 + nm * ((3.4, 2.8)[j] * br * u * np.sin(2 * math.pi * (1.05 * u - w0) + j * 1.9))[:, None]; d0 = L[j] / (n - 1); y = np.r_[[[-d0, -.25 * d0]], x + (v + a * dt) * dt]; r0 = y[0].copy(); y[1] = 0
                for _ in range(16):                                          # silk bends in an arc, it does not crease; the first point lies inside the knot and lets it leave his head backwards
                    d = y[2:] - y[:-2]; r = np.maximum(np.hypot(*d.T), 1e-6); c = d * (np.minimum(r - 1.92 * d0, 0) / r)[:, None] * .25; y[:-2] += c; y[2:] -= c; y[0] = r0; y[1] = 0
                    d = y[1:] - y[:-1]; r = np.maximum(np.hypot(*d.T), 1e-6); c = d * ((r - d0) / r)[:, None] * .5; y[:-1] += c; y[1:] -= c; y[0] = r0; y[1] = 0
                y = y[1:]; V[j] = (y - x) / dt * .995; X[j] = y
    # -- the picture
    def ink(s, f):
        """Lettering, captions and seal in the window of the lettering: colour, coverage."""
        c = END; w, h = s.RW, H; A, *G, age = write_state(s.L, f, w, h) if f < c['write'][1] + 4 else (*s.done[:-1], np.maximum(f - (400 - s.done[-1]), 0))
        if f >= c['hop'][1]:
            dy = s.flex(f)[None] * smooth(560, 640, s.yy); my = (s.yy - dy).astype(np.float32); mp = lambda q: cv2.remap(q.astype(np.float32), s.xx, my, cv2.INTER_LINEAR); A = mp(A); G = [mp(q) for q in G]; age = mp(age)
        rgb = gild(*G, age, s.grain); a = A[..., None]
        # captions: a lockup under the running stroke
        x, y1, y2, wd = c['text']; cap = np.zeros((h, w), np.float32)
        f0, f1 = c['latin']; txt = 'TO BE CONTINUED'; n = len(txt); col = np.broadcast_to(GOLD['body'] * np.array([1., .97, .90], np.float32), rgb.shape)
        if f > f0: cap = caption(w, h, txt, COCHIN, c['line1'], s.fit(txt, c['line1'], wd, 0), x - s.x0, y1, 0, weights=[io(((f - f0) / (f1 - f0) * 1.55 - .55 * i / (n - 1)) / 1.) for i in range(n)], align='l')
        if f > c['credit'][0]: ln, t = s.answer(); cap = np.maximum(cap, ln * np.clip((f - t) * 12., 0, 1)); col = col + (GOLD['hot'] - col) * (np.exp(-np.maximum(f - t, 0) / 4.) * (ln > 0))[..., None]      # fresh ink shines
        rgb, a = over(rgb, a, col, cap)
        # seal
        if f >= c['stamp'] - 2:
            cx, cy, z = c['seal']; cx -= s.x0; d = f - c['stamp']; k = {-2: 1.42, -1: 1.16, 0: .975}.get(d, 1.); al = {-2: .20, -1: .60}.get(d, 1.); n = int(round(z * k)); m = cv2.resize(s.seal, (n, n), interpolation=cv2.INTER_AREA if n <= z else cv2.INTER_CUBIC)
            if d < 0: m = cv2.GaussianBlur(np.pad(m, 12), (0, 0), 3.2 if d == -2 else 1.4); n += 24
            S = np.zeros((h, w), np.float32); X, Y = int(cx - n / 2), int(cy - n / 2); S[Y:Y + n, X:X + n] = m * al
            rgb, a = over(rgb, a, np.broadcast_to(VERMILION * 1.06, rgb.shape) * (1 + .05 * s.grain[..., None]), np.clip(S, 0, 1))
        return rgb, a
    def answer(s, txt='written in code, even the ribbit'):
        """He has said it, and now it stands there: the last line writes itself under his feet in the rhythm of his croak, ke (as far as the comma) - ro. Coverage, and the moment at which the pen passes."""
        if not hasattr(s, 'line'):
            c = END; x, _, y, wd = c['text']; sz, x = c['line2'], x - s.x0; tr = s.fit(txt, sz, wd, 2); L = tracked(txt, COCHIN, sz, tr, 2, 6)[1]; i = txt.index(',') + 1
            s.line = caption(s.RW, H, txt, COCHIN, sz, tr, x, y, 2, align='l'), np.interp(s.xx + .30 * (s.yy - y), [x + v for v in (-.1 * sz, L[i][1], L[i + 1][1] - .1 * sz, wd + .3 * sz)], c['credit']).astype(np.float32)      # its front leans like the letters
        return s.line
    def fit(s, txt, sz, wd, idx):
        """Letterspacing that makes a line exactly wd wide."""
        from PIL import ImageFont
        f = ImageFont.truetype(COCHIN, int(sz * 6), index=idx); return (wd - sum(f.getlength(q) for q in txt) / 6) / (len(txt) - 1)
    def hero(s, f):
        """The frog of frame f: a window of premultiplied colour and coverage, and its place."""
        c = END; a, p, r, sq = s.stance(f); v = (s.stance(f + .3)[1] - s.stance(f - .3)[1]) / .6 if not 66.6 <= f < 131.7 else np.zeros(2); b0, b1 = c['blink']; fast = clamp((math.hypot(*v) - 25) / 30) * (float(np.interp(f, (131.5, 132, 133, 144, 145.5), (0, .42, 1, 1, .5))) if f > 90 else 1.)
        im = s.frog.draw(f, a, rot=r, sq=sq, blink=io(float(np.interp(f, (b0, b0 + 2.2, b1 - 2.8, b1), (0, 1, 1, 0)))), puff=s.puff(f), gape=.25 * float(np.interp(f, (71, 72, 73.2, 74.2, 75.2, 76.2, 77.4), (0, 1, .85, .25, .75, .55, 0))), age=max(f - 60., 1.), drag=-v * .62 * fast, ribbons=s.rope.get(int(f)), silk=f > 90); w, X, Y = s.frog.place(im, *p, blur=v * .05)
        if f >= c['dive'] - 1: yy, xx = np.mgrid[0:s.frog.N, 0:s.frog.N].astype(np.float32); yy += Y; xx += X; x, y = c['water']; y = y - 2 + 9. * np.sqrt(np.clip(1 - ((xx - x) / 64.) ** 2, 0, 1)) + 1.2 * s.shore[np.clip(xx, 0, W - 1).astype(np.int32)]; w = w * smooth(y + 1.2, y - 1.2, yy)[..., None]      # below the line of the water there is nothing
        return w, X, Y
    def wave(s, P, f):
        """The black is water, and the writing only ever lay on it as a reflection. From the point where he went in a wave runs out under it: letter after letter is lifted, catches the light, sways, breaks into slivers and is gone."""
        c = END; t0, speed, life = c['wave']; x, y = c['water']
        if f <= t0: return P
        if not hasattr(s, 'lake'): s.lake = .62 * field(H, W, 24., 92, 2, .5, (8., 1.)), .60 * field(1, W, 26., 95, 2, .5) + .20 * field(H, W, 9., 94, 1, .5, (4., 1.)), np.clip(field(H, W, 26., 93, 1, .5, (3., 1.)), -1.6, 1.6) / 1.6
        n, n2, m = s.lake; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); d = np.hypot(xx - x, (yy - y) * .9); q = speed * (f - t0) - d; big = np.maximum(smooth(800, 780, yy), smooth(1066, 1056, xx)); t = np.clip((q / speed - .4) / lerp(life + 1.5, life, big), 0, 1)      # big: the characters and the seal; the captions break on a smaller scale, each letter in its own way
        lam = lerp(12., 16., big); n = lerp(n2, n, big); dy = lerp(5.5, 8.5, big) * smooth(0, 40, q) * np.exp(-np.maximum(q, 0) / 210.) * np.sin(2 * math.pi * (d - 34. * (f - t0) - 1.) / 118.); dx = lerp(6., 17., big) * t ** .8 * np.sin(2 * math.pi * (yy / (2.6 * lam) + .5 * n) + .9 * (f - t0) + 2.54)
        P = cv2.remap(P, (xx + dx + .35 * dy * (xx - x) / np.maximum(d, 1)).astype(np.float32), (yy + dy).astype(np.float32), cv2.INTER_LINEAR); P = P + (np.minimum(cv2.blur(P, (5, 1)) * 1.3, 1.) - P) * ((1 - big) * smooth(.3, .8, t))[..., None]; rgb = np.maximum(P[..., :3], 0)
        rim = big * smooth(.95, .45, cv2.GaussianBlur(P[..., 3], (0, 0), 8.)); band = .5 + .5 * np.cos(2 * math.pi * (yy / lam + n + .05 * (f - t0))) + .20 * m; th = lerp(-.45, 1.34, t ** 1.1) + .42 * rim * np.minimum(t * 3, 1); k = smooth(th - 2.2 / lam, th + 2.2 / lam, band) * (1 - .22 * t)      # the cuts open from the contour inwards, so every sliver ends in a point
        gl = np.exp(-((q / speed - .3) / .5) ** 2) * smooth(.45, .75, rgb[..., 2] / np.maximum(rgb[..., 0], 1e-3)); rgb = rgb + (GOLD['hot'] * P[..., 3:] - rgb) * (.75 * gl)[..., None]; return np.dstack([rgb * k[..., None] * np.dstack([np.ones_like(t), 1 - .10 * t, 1 - .26 * t]), P[..., 3] * k]).astype(np.float32)
    def rings(s, f, box=(1480, 760, 1080, 312)):
        """What the frog leaves behind, seen flat as on a pond: premultiplied colour and coverage of a window of the picture."""
        x0, y0, w, h = box; R = s.pond; k = R.SS; C, Z, age = (np.zeros((h * k, w * k), np.float32) for _ in range(3))
        if not hasattr(s, 'water'): s.water = {ox: R.plane(x0 - ox, y0, w, h) for *_, ox in WAVES}; s.wgrain = field(h, w, 1.6, 57, 2)
        for i, (b, hw, reach, d0, d1, ox) in enumerate(WAVES):
            t = f - b
            if t > .1: c, z = R.ring(i, *s.water[ox], max(R.spread(t) * reach, 5.), hw * (.34 + .66 * float(smooth(0., 7., t))), clamp((t - d0) / (d1 - d0)) ** 2); C = 1 - (1 - C) * (1 - c); age = np.where(c > .3, t, age); Z = np.maximum(Z, z * c)
        dn = lambda a: cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA); g = [dn(cv2.Sobel(Z, cv2.CV_32F, *d, ksize=3)) / 8 * k for d in ((1, 0), (0, 1))]; a = dn(C); return gild(0. * a, 0. * a, *g, .1 + .7 * a, np.maximum(dn(age), 1.), s.wgrain) * a[..., None], a, x0, y0
    def drops(s, f, box=(1480, 640, 1080, 360), u=3):
        """A few drops, thrown up where he went in."""
        x0, y0, w, h = box; x, y = END['water']; vx, vy, vz, r, d = DROPS.T; t = f - END['dive'] - .1 - d; up = vy * t - 2.4 * t * t; ok = (t > 0) & (up > -1)
        if not ok.any(): return
        A = np.zeros((h * u, w * u), np.float32); T = np.full_like(A, 1e9); sy = vz - vy + 4.8 * t; _drops(A, T, ((x - 8 + vx * (1.7 + t) - x0) * u)[ok], ((y + vz * t - up - y0) * u)[ok], (r * u)[ok], np.arctan2(sy, vx)[ok], np.clip(np.hypot(vx, sy) / 6., 0, 4)[ok], t[ok], 5); a = cv2.resize(A, (w, h), interpolation=cv2.INTER_AREA); return GOLD['body'] * np.array([1., .95, .84], np.float32) * a[..., None], a, x0, y0
    @staticmethod
    def lay(P, rgb, a, x, y):
        """Premultiplied 'over' of a window into the full frame."""
        h, w = a.shape; xa, xb, ya, yb = max(0, x), min(W, x + w), max(0, y), min(H, y + h)
        if xb > xa and yb > ya: sl = np.s_[ya - y:yb - y, xa - x:xb - x]; e = a[sl][..., None]; v = P[ya:yb, xa:xb]; v[..., :3] = v[..., :3] * (1 - e) + rgb[sl]; v[..., 3:] = v[..., 3:] * (1 - e) + e
    def at(s, f):
        """Finished RGB frame."""
        c = END; o = np.zeros((H, W, 3), np.float32); wy = c['water'][1]
        if not c['write'][0] - 1 <= f < c['black']: return o
        if f < c['hop'][0]: x0, w = s.x0, s.RW; rgb, a = s.ink(f); p = rgb * a
        else:
            x0, w = 0, W; P = np.zeros((H, W, 4), np.float32); t0, speed, life = c['wave']
            if f < t0 + 1400 / speed + life + 1: rgb, a = s.ink(f); P[:, s.x0:s.x0 + s.RW] = np.dstack([rgb * a, a]); P = s.wave(P, f)
            if f >= c['dive']: rgb, a, x, y = s.rings(f); s.lay(P, rgb[:wy - y], a[:wy - y], x, y)      # the far half of the rings lies behind him, the near half in front
            if f < c['dive'] + 3: q, X, Y = s.hero(f); s.lay(P, q[..., :3], q[..., 3], X, Y)
            if f >= c['dive']: s.lay(P, rgb[wy - y:], a[wy - y:], x, wy)
            if f >= c['dive'] and (q := s.drops(f)): s.lay(P, *q)
            p, a = P[..., :3], P[..., 3:]
        glow = np.maximum(cv2.GaussianBlur(a[..., 0], (0, 0), 22) - .06, 0)[..., None] * np.array([.030, .020, .010], np.float32); p = p + glow * (1 - a)
        if f in (c['stamp'], c['stamp'] + 1): p = cv2.warpAffine(p, np.float32([[1, 0, 0], [0, 1, 6. if f == c['stamp'] else -2.5]]), (w, H))      # the table jumps
        o[:, x0:x0 + w] = np.maximum(p, 0); return o


def endcard(asset='frog', preview=True):
    """build/ink/s21/0000.png .. 0191.png, RGB."""
    E = EndCard(asset); d = os.path.join(OUT, 's21'); n = END['dur']
    for f in range(n): save_png(f'{d}/{f:04d}.png', E.at(f))
    if preview: movie('s21', (load_png(f'{d}/{f:04d}.png') for f in range(n)))


if __name__ == '__main__':
    if BLENDER: a = sys.argv[sys.argv.index('--') + 1:]; _blender_mattes(a[1], a[2])
    else:
        what, who = (sys.argv[1:] + ['all', 'frog'][len(sys.argv) - 1:])[:2]
        if what not in ('mattes', 'tip', 'title', 's17', 's21', 'all'): sys.exit(__doc__)
        if what == 'mattes': print(make_mattes(who, True))
        if what == 'tip': make_mattes = lambda asset='frog', force=False: os.path.join(MATTES, asset); TIP.update(title=True, s17=True); t = os.path.join(ROOT, 'build', 'ink_tip'); title(False, os.path.join(t, 'title')); cut(who, False, os.path.join(t, 's17'))      # with the silhouettes that are there: a trial of the tip and of nothing else
        if what in ('title', 'all'): title()
        if what in ('s17', 'all'): cut(who)
        if what in ('s21', 'all'): endcard(who)
