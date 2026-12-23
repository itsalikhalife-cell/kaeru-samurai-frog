"""KAERU props: the enemy (urushi chopsticks), the steel (katana + saya), the fork.

    tools/bl src/kaeru/props.py [sticks] [katana] [fork]        rebuilds build/assets/<name>.blend (no names = all three)

Shots use
    Sticks, StickActor, open_for      the enemy: place, act, cut, fall, lean on the rim
    Fork                              the punchline
    equip(frog)                       the hero katana and scabbard for any frog; Shot.frog() already calls it. It also makes the rig's `sheathed` / `draw` behave like a real draw (arc_draw): on the
                                      rig's straight line the handle hangs in the air up to 1.2 cm from his fist and the curved blade cuts through the scabbard
    glint, blade_glint, mirror_spot   a LIGHT put exactly where polished steel or lacquer mirrors it into the lens (fx.blade_glint is the drawn star; they go well together)

Living examples: enemy() in shots/s06.py (StickActor), shots/s07.py (draw), shots/s18.py (sheathe, cut, fall).

Recipes (numbers are frames and cm):
    # a bigger enemy: never set delta_scale by hand, the closed tips would overlap
    st = S.sticks(fn); st.rescale(1.6)
    # an enemy that acts: the tips really meet on f72 and f96 and stay in contact for two frames, so the contact is seen
    e = StickActor(aim=(.9, -9.5, 44.), frm=(5., -24., 82.), open=5., seed=4); e.to(0, 56, 'out', aim=(.35, -7.8, 11.6), frm=(3.6, -21., 57.)).sniff(56, 67, 2, .7).clack(72, after=4.5)
    e.tilt(78, 87, -14, back=104).clack(96, power=1.4, after=4.).to(114, 125, 'back_out', open=9.5); st = S.sticks(e); st.rescale(1.6)
    # the cut. After rescale() and BEFORE S.finish(): fluid.py hangs its noodles on the tips, .45 to 3.85 cm from the end, and they must stay with the severed piece, so s >= 4.2.
    # It shows only if it is inside the frame and in focus: rack to st.point('a', 100, s) between the click and the crash
    st.cut(66, s=4.4, slope=(1, 0, 0)); st.bake_pieces(104, 168, throw=34, hi_vel=(4, 8, 0)); print(st.impacts)
    # after the fight (s19, s20) the severed tips rest on the far right rim, cut faces to the lens: same size and length as s18 leaves them (4.3 cm at 1.6 = 2.7 stick-cm)
    st = Sticks.load(1.6); st.lean('a', 19, s=2.7, inside=1.5, depth=.5, face=eye, roll=60); st.lean('b', 31, s=2.7, inside=1.2, depth=.4, face=eye, roll=200)
    # a flash runs up the blade (after S.camera)
    blade_glint(fr, lambda f: S.cam_M[min(max(int(f), S.f0), S.f1)][:3, 3], 50, 60)

The maki-e painter, the rigid bodies and the actor are plain numpy, so they also run (and can be tested) outside Blender.
"""
import math, os, sys
import numpy as np
from kaeru import anim as A
try:
    import bpy
    from mathutils import Matrix
    from kaeru import core as C
except ImportError: bpy = Matrix = C = None

TAU = 2 * math.pi
def ss(x, a, b): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def rot2(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s], [s, c]])


# =============================================================================================================================
# 1. THE STICK: shape
# =============================================================================================================================
STICK_L, STICK_R0, STICK_R1 = 30., .25, .625            # length, half-width at the tip and at the butt
CUT_S = 9.                                              # default cut, distance from the tip
RED_S = 10.                                             # vermilion lower third ends about here
RING = (10.62, 11.14)                                   # the wide engraved gold ring
RING2 = (28.55, 28.80)                                  # thin ring near the butt
CLAW, GROOVES = 2.98, (np.array([[1.05], [1.70], [2.35]]) + [-.10, 0., .10]).ravel()      # black gripping tip up to a gold line, and the three triple rings cut into it


def stick_h(s):
    """Half-width of the stick (face distance) at s cm from the tip."""
    return STICK_R0 + (STICK_R1 - STICK_R0) * np.clip(np.asarray(s, float) / STICK_L, 0, 1)


def stick_n(s):
    """Superellipse exponent: 2 = round (tip), about 5 = softly rounded square (butt)."""
    return 2. + 3.1 * ss(s, 3., 21.)


def stick_sec(th, s):
    """Radius of the section at polar angle th and distance s from the tip (no tip dome, no rings)."""
    n = stick_n(s); return stick_h(s) / (np.abs(np.cos(th)) ** n + np.abs(np.sin(th)) ** n) ** (1. / n)


# =============================================================================================================================
# 2. THE MAKI-E PAINTER.  Everything is a variable-width stroke, drawn as an exact distance field on the unrolled stick, so gold
#    edges stay razor sharp at any magnification. Channels:
#       D  signed distance to solid gold (cm, negative inside)
#       G  outside the solid gold: density of sprinkled gold dust 0..1;   inside: tint 0 rich gold .. 1 pale gold
#       B  inside the solid gold: engraved line depth 0..1;               outside: vermilion lacquer accent 0..1
# =============================================================================================================================
class Scroll:
    PX, NT, DMAX = 200, 1000, .045                      # px per cm along the stick, samples around, distance range

    def __init__(s, seed=0, s0=10., s1=30.):
        s.S0, s.S1 = s0, s1; nx = int((s.S1 - s.S0) * s.PX); s.nx = nx; s.rng = np.random.default_rng(seed); s.s = (s.S0 + (np.arange(nx) + .5) / s.PX).astype(np.float32)
        s.th = -math.pi + TAU * (np.arange(s.NT) + .5) / s.NT; r = stick_sec(s.th[:, None], s.s[None]); dr = (np.roll(r, -1, 0) - np.roll(r, 1, 0)) / (2 * TAU / s.NT)
        dl = np.sqrt(r * r + dr * dr) * TAU / s.NT; s.per = dl.sum(0).astype(np.float32); s.arc = (np.cumsum(dl, 0) - .5 * dl).astype(np.float32)
        s.D = np.full((s.NT, nx), .2, np.float32); s.G = np.zeros((s.NT, nx), np.float32); s.B = np.zeros((s.NT, nx), np.float32)

    def patch(s, s0, th0, R, rot=0., k=1., flip=1): return Patch(s, s0, th0, R, rot, k, flip)

    def dust(s, fn):
        """Add sprinkled gold: fn(s, theta, around_cm) -> density, combined by maximum with what is there (never over solid gold)."""
        S_, T = s.s[None], s.th[:, None]; g = np.asarray(fn(S_, T, s.arc), np.float32); s.G = np.where(s.D > 0, np.maximum(s.G, g), s.G)

    def atlas(s):
        """Fold the scroll into 10 cm rows with wrapped margins -> (1024 rows, 2048, 3) floats 0..1, row 0 = top."""
        M, m, half = 24, 12, 10 * s.PX; k = s.nx // half; out = np.zeros((1024 * k, 2048, 3), np.float32); ch = np.stack([np.clip(.5 + .5 * s.D / s.DMAX, 0, 1), np.clip(s.G, 0, 1), np.clip(s.B, 0, 1)], -1)
        for row in range(k): ix = np.clip(np.arange(-M, half + M) + row * half, 0, s.nx - 1); iy = np.arange(-m, s.NT + m) % s.NT; out[row * 1024:(row + 1) * 1024] = ch[np.ix_(iy, ix)]
        return out


class Patch:
    """A window of the scroll with local motif coordinates X (along the stick towards the butt, before `rot`), Y (around), in cm / k."""
    def __init__(s, cv, s0, th0, R, rot, k, flip):
        s.cv, s.k, s.rng = cv, k, cv.rng; i0, i1 = max(0, int((s0 - R - cv.S0) * cv.PX)), min(cv.nx, int((s0 + R - cv.S0) * cv.PX)); s.cols = np.arange(i0, max(i1, i0 + 1)); jc = int((th0 + math.pi) / TAU * cv.NT) % cv.NT
        arc0 = np.array([np.interp(th0, cv.th, cv.arc[:, i]) for i in s.cols[::16]]); arc0 = np.interp(s.cols, s.cols[::16], arc0); half = min(cv.NT // 2, int(R / max(.3, float(cv.per[s.cols].min())) * cv.NT * 1.35) + 4); s.rows = (jc + np.arange(-half, half)) % cv.NT
        per = cv.per[s.cols]; Y = cv.arc[np.ix_(s.rows, s.cols)] - arc0; Y = (Y + per / 2) % per - per / 2; X = np.broadcast_to(cv.s[s.cols] - s0, Y.shape); c, q = math.cos(rot), math.sin(rot)
        s.X = ((X * c + Y * q) / k).astype(np.float32); s.Y = (flip * (-X * q + Y * c) / k).astype(np.float32); g = np.ix_(s.rows, s.cols); s.D, s.G, s.B = cv.D[g] / k, cv.G[g], cv.B[g]

    def done(s): g = np.ix_(s.rows, s.cols); s.cv.D[g] = s.D * s.k; s.cv.G[g] = s.G; s.cv.B[g] = s.B

    def box(s, P, m):
        P = np.asarray(P); a, b = P.min(0) - m, P.max(0) + m; M = (s.X > a[0]) & (s.X < b[0]) & (s.Y > a[1]) & (s.Y < b[1])
        if not M.any(): return None
        r, c = np.flatnonzero(M.any(1)), np.flatnonzero(M.any(0)); return slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1)

    def field(s, P, r, m=.06):
        """Distance to a polyline P (N,2) of half-width r (N,): returns window, d, t along 0..1, signed side offset."""
        P = np.asarray(P, np.float32); r = np.broadcast_to(np.asarray(r, np.float32), (len(P),)); w = s.box(P, float(r.max()) + m)
        if w is None: return None
        X, Y = s.X[w], s.Y[w]; L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); L = L / max(L[-1], 1e-9); d = np.full(X.shape, 9., np.float32); t = np.zeros_like(d); q = np.zeros_like(d)
        for i in range(len(P) - 1):
            a, ab = P[i], P[i + 1] - P[i]; ll = float(ab @ ab) + 1e-12; dx, dy = X - a[0], Y - a[1]; h = np.clip((dx * ab[0] + dy * ab[1]) / ll, 0, 1); e = np.hypot(dx - h * ab[0], dy - h * ab[1]) - (r[i] + (r[i + 1] - r[i]) * h); k = e < d
            d[k] = e[k]; t[k] = (L[i] + h * (L[i + 1] - L[i]))[k]; q[k] = ((dy * ab[0] - dx * ab[1]) / math.sqrt(ll))[k]
        return w, d, t, q

    def solid(s, F, gap=.012, tint=0., engrave=None):
        """Solid raised gold, keeping a thin dark line (kakiwari) from whatever lies beneath."""
        if F is None: return
        w, d = F[0], F[1]; D = np.maximum(s.D[w], gap - d); s.D[w] = np.minimum(D, d); i = d < .004; s.G[w] = np.where(i, tint, s.G[w]); s.B[w] = np.where(i, 0. if engrave is None else engrave, np.where(d < gap, 0, s.B[w]))

    def leaf(s, F, gap=.012, line=.008, dens=0., tint=0.):
        """An outlined shape: gold contour line, sprinkled inside with density `dens` (scalar or array)."""
        if F is None: return
        w, d = F[0], F[1]; D = np.maximum(s.D[w], gap - d); band = np.maximum(d, -(d + line)); s.D[w] = np.minimum(D, band); i = d <= -line; o = (d < 0) & ~i; s.G[w] = np.where(i, dens, np.where(o, tint, np.where(d < gap, 0, s.G[w]))); s.B[w] = np.where(d < gap, 0, s.B[w])

    def cut(s, F, width=0.):
        """Scratch a fine line out of the gold (hikkaki)."""
        if F is None: return
        w, d = F[0], F[1] - width; s.D[w] = np.maximum(s.D[w], -d); s.G[w] = np.where(d < 0, 0, s.G[w])

    def red(s, F):
        if F is None: return
        w, d = F[0], F[1]; s.D[w] = np.maximum(s.D[w], .010 - d); s.B[w] = np.where(d < 0, 1., s.B[w]); s.G[w] = np.where(d < .01, 0, s.G[w])


def bez(P, n=14):
    """Bezier curve of any degree through control points P."""
    P = np.asarray(P, float); t = np.linspace(0, 1, n)[:, None]; Q = [np.broadcast_to(p, (n, 2)) for p in P]
    while len(Q) > 1: Q = [a * (1 - t) + b * t for a, b in zip(Q, Q[1:])]
    return Q[0]


def feather(p, base, tip, w, bend=0., style='line', gap=.011, dens=(.15, .85), tint=.2, n=11):
    """One feather from base to tip, half-width w; bend = sideways bow as a fraction of its length."""
    base, tip = np.asarray(base, float), np.asarray(tip, float); ax = tip - base; ln = float(np.linalg.norm(ax)); nrm = np.array([-ax[1], ax[0]]); P = bez([base, base + ax * .55 + nrm * bend, tip], n); t = np.linspace(0, 1, n)
    r = w * (.42 + .58 * ss(t, 0, .45)) * np.sqrt(np.clip(1 - np.clip((t - .74) / .262, 0, 1) ** 2.4, 0, 1)); F = p.field(P, np.maximum(r, .0015))
    if F is None: return
    win, d, tt, q = F; lw = .0078 / p.k; gap = max(gap, .0085 / p.k); barb = .5 + .5 * np.sin(TAU * (tt * ln / (.026 / p.k) + np.abs(q) * 22)); rc = np.exp(-(q / (.0036 / p.k)) ** 2) * ss(tt, .0, .06) * (1 - ss(tt, .80, .90))
    if style == 'solid': p.solid(F, gap, tint + .30 * tt, np.clip(.85 * rc, 0, 1))
    else:
        p.leaf(F, gap, lw, np.clip((dens[0] + (dens[1] - dens[0]) * ss(tt, .10, .95)) * (.80 + .40 * barb), 0, 1), tint)
        ts = np.linspace(.02, .86, n); Ps = np.stack([np.interp(ts, t, P[:, i]) for i in (0, 1)], 1); G = p.field(Ps, np.linspace(.0062, .0022, n) / p.k, .02)
        if G is not None: w2, d2 = G[0], G[1]; p.D[w2] = np.minimum(p.D[w2], d2); p.G[w2] = np.where(d2 < 0, tint, p.G[w2])


def plume(cv, s0, th0, rot=0., k=1., flip=1, bend=.22, seed=0, tint=.15):
    """One shed crane feather, 1.6 k long, quill at -x: curved shaft, uneven vanes whose barbs sweep forward, a few splits, down at the root."""
    r = np.random.default_rng(seed); p = cv.patch(s0, th0, 1.05 * k, rot, k, flip); n = 40; P = bez([(-.80, -.10 * bend), (-.30, .62 * bend), (.30, .50 * bend), (.80, -.55 * bend)], n); F = p.field(P, 0., .42)
    if F is None: return
    w, d, u, q = F; L = 1.7; a = np.abs(q); up = q > 0; b = u * L - a * np.where(up, .95, 1.25); v = np.clip((b - .26) / (L - .26 - .02), 0, 1); wd = np.where(up, .115, .200) * np.sin(np.pi * np.clip(v, 0, 1) ** .72) ** .62 * (1 - .15 * v); ln = b + .004 * np.sin(a * 60); lines = .5 + .5 * np.sin(TAU * ln / (.0215 / k ** .5)); sp = np.zeros_like(a)
    for g in (0, 1):
        for c in np.sort(r.uniform(.45, 1.45, 3 + g)): o = r.uniform(.05, .16); sp = np.maximum(sp, np.where(up == bool(g), (.004 + o * a) - np.abs(b - c - .25 * o * a), -9))
    e = np.maximum(a - wd, sp * .9) * .80; e = np.where((v <= 0) | (v >= 1), np.maximum(e, .02), e); shaft = d - np.interp(u, [0, .12, .75, 1], [.012, .0135, .0065, .002]); down = np.zeros_like(a)
    p.solid((w, np.minimum(e, 9), u, q), .016 / k, np.clip(tint + .55 * v + .25 * (lines - .5), 0, 1), np.clip((1 - lines) ** 2 * .95 + 1. * np.exp(-((a - .017) / .0042) ** 2), 0, 1) * (e < -.003)); D = p.D[w]; p.D[w] = np.minimum(D, shaft); i = shaft < .002; p.G[w] = np.where(i, .95, p.G[w]); p.B[w] = np.where(i, 0, p.B[w])
    for c in range(13):                                                                                   # down: a few loose curls at the root
        g = 1 if c % 2 else -1; x = -.62 + .24 * r.random(); y = np.interp(x, P[:, 0], P[:, 1]); q0 = np.array([x, y]); m = r.uniform(.07, .17); c1 = bez([q0, q0 + [m * .3, g * m * .7], q0 + [m * 1.1, g * m * r.uniform(.6, 1.1)], q0 + [m * r.uniform(.8, 1.3), g * m * r.uniform(1.1, 1.6)]], 9); p.solid(p.field(c1, np.linspace(.0055, .0022, 9)), .0, .5)
    p.done()


def scales(x, y, a):
    """Engraved overlapping scallops of size a (cm); x runs towards the head, scales lie pointing back."""
    e = np.full(np.shape(x), 9., np.float32); best = np.full(np.shape(x), -9., np.float32)
    for i in (0, 1, 2):
        for j in (-1, 0, 1):
            r = np.floor(x / (a * .5)) + i; o = (r % 2) * .5; c = (np.floor(y / a - o + .5) + o + j) * a; cx = r * a * .5; d = np.hypot((x - cx) / 1.0, y - c) - a * .56; k = (d < 0) & (-cx > best - 0) & (cx - x > -9) ; k &= (x <= cx + a * .2); k &= (-cx > best); e = np.where(k, d, e); best = np.where(k, -cx, best)
    return np.clip(1 - np.abs(e + .0035) / .0042, 0, 1)


def crane(cv, s0, th0, rot=0., k=1., flip=1, spread=1., beat=0., look=0.):
    """A red-crowned crane in flight, seen from above. +x = where it is going. About 4.2 k long; wing reach about 2.1 k each side."""
    p = cv.patch(s0, th0, 2.75 * k, rot, k, flip); J = cv.rng.normal
    for g in (-1, 1):                                                                                     # legs trail behind, toes together
        L = bez([(-.55, .035 * g), (-1.1, .05 * g + .02), (-1.72, .035 * g + .05)], 10); p.solid(p.field(L, np.linspace(.017, .010, 10)), .008, .1)
        for a in (-.16, 0., .16): p.solid(p.field([L[-1], L[-1] + rot2(a) @ np.array([-.20, .01])], [.009, .003]), .004, .1)
    for i in np.argsort(-np.abs(np.linspace(-1, 1, 9))): u = np.linspace(-1, 1, 9)[i]; feather(p, (-.30, .055 * u), (-.98 + .16 * u * u, .34 * u), .074, -.10 * u, dens=(.04, .34), tint=.0)      # dark tail
    for g in (1, -1):                                                                                     # wings
        b = beat * g; Sh, El, Wr, Ha = np.array([.34, .10 * g]), np.array([.70, (.50 + .06 * b) * g * spread]), np.array([.62, (1.02 + .10 * b) * g * spread]), np.array([.38, (1.42 + .16 * b) * g * spread]); arm = bez([Sh, El, Wr, Ha], 40)
        on = lambda u: np.array([np.interp(u, np.linspace(0, 1, 40), arm[:, 0]), np.interp(u, np.linspace(0, 1, 40), arm[:, 1])]); N = 19
        for i in range(N):                                                                                # flight feathers, innermost first, each lapping over the last
            u = i / (N - 1); q = on(.04 + .96 * u); an = math.radians(180 - 8 - 74 * u ** 1.55 + J() * 1.1); ln = (.78 + .30 * math.sin(math.pi * min(1, u * 1.02)) ** 1.0 + .22 * u ** 3 - .30 * max(0, u - .90) / .10 * .6) * (1 + .02 * J()); tip = q + ln * np.array([math.cos(an), math.sin(an) * g])
            feather(p, q + .10 * (tip - q), tip, .066 + .012 * (1 - u), .055 * g * (1 - .4 * u), dens=(.22, 1.) if i > 7 else (.10, .70), tint=.35)
        for row, (n, ln, w, off) in enumerate(((13, .46, .064, .02), (10, .27, .060, .012), (8, .150, .052, .0)) if k > .55 else ((10, .44, .082, .02), (8, .22, .076, .0))):      # coverts: three rows of solid scales
            for i in range(n): u = (i + .5 * (row % 2)) / (n - .5); q = on(.03 + .93 * u); an = math.radians(180 - 10 - 62 * u ** 1.4 + J() * 1.5); tip = q + ln * (1 - .22 * u) * np.array([math.cos(an), math.sin(an) * g]); feather(p, q + off * (tip - q), tip, w, .04 * g, 'solid', .010, tint=.20 + .25 * row, n=7)
        p.solid(p.field(arm, np.interp(np.linspace(0, 1, 40), [0, .5, .9, 1], [.070, .058, .034, .012])), .010, .85)
    B = bez([(-.52, 0), (-.20, 0), (.25, 0), (.72, .02 * (1 + look))], 20); F = p.field(B, np.interp(np.linspace(0, 1, 20), [0, .2, .55, .85, 1], [.030, .115, .165, .105, .070])); w, d, t, q = F     # body with fine overlapping scale marks
    p.solid(F, .012 / k ** .5, .62, scales(t * 1.24, q, .088) * ss(-d, .006, .022) * .62)
    N_ = bez([(.66, .0), (.98, .02 + .05 * look), (1.18, -.07 + .16 * look), (1.52, .01 + .22 * look)], 22); F = p.field(N_, np.interp(np.linspace(0, 1, 22), [0, .25, .8, 1], [.082, .058, .043, .050])); w, d, t, q = F; p.solid(F, .0, .40, np.clip(np.exp(-((np.abs(q) - .022 * (1.6 - t)) / .0042) ** 2) * ss(t, .02, .2) * (1 - ss(t, .86, .97)) + .7 * np.exp(-(q / .0036) ** 2) * (1 - ss(t, .2, .55)), 0, 1))      # neck with hackle lines
    D_ = unit(N_[-1] - N_[-4]); H = N_[-1] + D_ * .045; M = np.array([-D_[1], D_[0]]); p.solid(p.field([H - D_ * .07, H, H + D_ * .06], [.050, .062, .046]), .0, .55); p.solid(p.field([H + D_ * .09, H + D_ * .23, H + D_ * .385], [.030, .019, .004]), .007, .0)      # head and bill
    p.red(p.field([H - D_ * .035, H + D_ * .025], [.030, .026]))                                          # the red crown
    for g in (1, -1): p.cut(p.field([H + D_ * .048 + M * .043 * g, H + D_ * .050 + M * .044 * g], .0065))   # eyes
    p.done()


def curl(c, r, a0, a1, turns=1.15, shrink=.80, n=54):
    """Arc of radius r from angle a0 to a1 (radians) that rolls up into a spiral."""
    c = np.asarray(c, float); g = 1 if a1 > a0 else -1; a = np.linspace(a0, a1 + g * TAU * turns, n); u = np.clip((a - a1) * g / (TAU * max(turns, 1e-6)), 0, 1); rr = r * (1 - shrink * u ** .85); d = np.array([math.cos(a1), math.sin(a1)])
    return c + np.stack([np.cos(a), np.sin(a)], 1) * rr[:, None] + d * (r * .10 * u)[:, None]


def cloud(cv, s0, th0, rot=0., k=1., flip=1, lobes=None, tails=4):
    """An auspicious cloud: rolling scrolls with double contour lines, bokashi dust inside, long streaming tails along -x.
    lobes = [(x, y, r, g)], painted back to front; g = +1 rolls in from the right, -1 from the left."""
    p = cv.patch(s0, th0, 2.7 * k, rot, k, flip); lobes = lobes or CLOUD3; base = -.08; clip = lambda F: None if F is None else (F[0], np.maximum(F[1], base - .01 - p.Y[F[0]]), F[2], F[3])
    for x, y, r, g in lobes:
        c = np.array([x, y]); F = clip(p.field([c, c + [1e-3, 0]], r)); w, d = F[0], F[1]; p.D[w] = np.maximum(p.D[w], .016 - d); den = np.exp(-np.maximum(-d - .03, 0) / (.34 * r)) * .85; low = .12 + .88 * ss(p.Y[w] - (y - r), r * .2, r * 1.5); p.G[w] = np.where(d < 0, den * low, np.where(d < .016, 0, p.G[w])); p.B[w] = np.where(d < .016, 0, p.B[w])
        a = curl(c, r, math.radians(-62), math.radians(150), 1.45, .86); a = a if g > 0 else np.stack([2 * x - a[:, 0], a[:, 1]], 1); p.solid(clip(p.field(a, np.interp(np.linspace(0, 1, len(a)), [0, .12, .4, .8, 1], [.004, .019, .023, .013, .014]))), .0, .15)
        a = curl(c, r - .055, math.radians(-30), math.radians(112), .0, .8, 30); a = a if g > 0 else np.stack([2 * x - a[:, 0], a[:, 1]], 1); p.solid(clip(p.field(a, .0055 * np.sin(np.linspace(.1, math.pi - .1, 30)) + .001)), .0, .5)
    x0, x1 = min(l[0] - l[2] for l in lobes), max(l[0] + l[2] for l in lobes)
    for i in range(tails):                                                                                # wind-drawn tails under the scrolls
        y = base - .040 - .070 * i; b, a = x1 - .10 - .30 * i, x0 - .55 - .34 * ((i * 2 + 1) % 3) + .10 * i; P = bez([(b, y), (b - .5, y - .015), ((a + b) / 2, y + .05), (a + .55, y - .06), (a, y + .03)], 28); p.solid(p.field(P, .0165 * np.sin(np.linspace(.12, math.pi, 28)) ** .8 + .002), .010, .1 * i)
    p.solid(p.field(bez([(x0 - .28, base + .03), (x0 + .2, base - .03), ((x0 + x1) / 2, base + .015), (x1 - .2, base - .02), (x1 + .24, base + .02)], 34), .021 * np.sin(np.linspace(.06, math.pi - .06, 34)) ** .7 + .001), .012, .1); p.done()


CLOUD3 = [(-.66, .02, .24, -1), (.62, .06, .29, 1), (-.33, .16, .27, -1), (.95, -.02, .17, 1), (.10, .24, .36, 1)]
CLOUD2 = [(-.42, .04, .22, -1), (.42, .05, .24, 1), (.0, .18, .32, -1)]
CLOUD4 = [(-1.0, -.01, .19, -1), (-.62, .10, .27, -1), (.86, .03, .25, 1), (.42, .17, .32, 1), (-.12, .27, .39, -1)]


def mist(cv, s0, th0, L, rows=3, h=.24, dens=.85, side=1, seed=0):
    """Suyari-gasumi: stacked bars of mist with round ends, a crisp edge on one side and dust fading out on the other."""
    r = np.random.default_rng(seed); p = cv.patch(s0, th0, L * .5 + .8, 0., 1., 1); d = np.full(p.X.shape, 9., np.float32)
    for i in range(rows): a = -L / 2 + r.uniform(0, .45) * L * (i % 2); b = L / 2 - r.uniform(0, .45) * L * ((i + 1) % 2); y = (i - (rows - 1) / 2) * h; d = np.minimum(d, np.hypot(np.maximum(np.abs(p.X - (a + b) / 2) - (b - a) / 2 + h * .52, 0), p.Y - y) - h * .52)
    y = p.Y * side / (rows * h * .5); g = dens * ss(-d, -.004, .012) * (.10 + .90 * ss(y, -.9, 1.) ** 1.6); m = (d < .012) & (p.D > 0); p.G = np.where(m, np.maximum(p.G, g), p.G); ln = np.maximum(np.abs(d + .006) - .0045, -(y - .1) * .2); p.D = np.where(p.D > .02, np.minimum(p.D, ln), p.D); p.done()


def leaf_squares(cv, s0, s1, n, seed=0, th=None, size=(.028, .075)):
    """Kirihaku: little squares and slivers of cut gold leaf, tumbled at random."""
    r = np.random.default_rng(seed)
    for _ in range(n):
        q = r.uniform(s0, s1); t = r.uniform(-math.pi, math.pi) if th is None else r.normal(th[0], th[1]); t = (t + math.pi) % TAU - math.pi; a = r.uniform(*size) * (.6 + .8 * r.random()); b = a * (1 if r.random() < .72 else r.uniform(.12, .3)); p = cv.patch(q, t, a * 1.7 + .05, r.uniform(0, math.pi))
        if p.D.min() < .03: continue
        u, v = np.abs(p.X) - a, np.abs(p.Y) - b; d = np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0); p.solid(((slice(None), slice(None)), d), .0, r.uniform(0, .9)); p.done()


def ring_raimon(cv, s0, s1, n=8):
    """Solid gold band, its key-fret (raimon, the pattern on every ramen bowl) cut through to the black."""
    m = (cv.s > s0) & (cv.s < s1); cv.D[:, m] = -.04; cv.G[:, m] = .0; cv.B[:, m] = 0; ix = np.flatnonzero(m); S_ = cv.s[ix][None]; U = cv.arc[:, ix] / cv.per[ix] * n; X = (U % 1) - .5; w = cv.per[ix] / n; h = s1 - s0; Y = (S_ - (s0 + s1) / 2) / h; e = .30
    path = np.array([(.46, .30), (-.36, .30), (-.36, -.26), (.24, -.26), (.24, .10), (-.13, .10), (-.13, -.08), (.05, -.08)]); d = np.full(X.shape, 9.)
    for a, b in zip(path, path[1:]):                                                                      # square strokes: Chebyshev distance to each segment
        c, q = (a + b) / 2, np.abs(b - a) / 2; d = np.minimum(d, np.maximum((np.abs(X - c[0]) - q[0]) * w, (np.abs(Y - c[1]) - q[1]) * h))
    cv.D[:, ix] = np.maximum(cv.D[:, ix], -(d - .0125)); lip = np.minimum(np.abs(S_ - s0 - .038), np.abs(S_ - s1 + .038)) - .0055; cv.D[:, ix] = np.maximum(cv.D[:, ix], -lip)


def noise2(shape, cells, seed, octaves=4, wrap=True):
    """Smooth tiling value noise in 0..1 (rows, cols); `cells` = (rows, cols) of the coarsest lattice."""
    r = np.random.default_rng(seed); out = np.zeros(shape, np.float32); amp = 1.; tot = 0.
    for o in range(octaves):
        cy, cx = cells[0] * 2 ** o, cells[1] * 2 ** o; g = r.random((cy, cx)).astype(np.float32); y, x = np.arange(shape[0]) / shape[0] * cy, np.arange(shape[1]) / shape[1] * cx; iy, ix = y.astype(int), x.astype(int); fy, fx = (y - iy)[:, None], (x - ix)[None]; fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx); i2, j2 = (iy + 1) % cy, (ix + 1) % cx
        out += amp * ((g[np.ix_(iy, ix)] * (1 - fx) + g[np.ix_(iy, j2)] * fx) * (1 - fy) + (g[np.ix_(i2, ix)] * (1 - fx) + g[np.ix_(i2, j2)] * fx) * fy); tot += amp; amp *= .5
    return out / tot


def paint_scroll(which):
    """The picture on stick A or B, read upwards from the ring: mist, clouds, cranes climbing towards a dawn of gold dust at the butt.
    theta: +H is the face that points up when a stick leans over with roll 0 (the hero runs there), 0 the outer face of the pair, pi the inner."""
    cv = Scroll(11 if which == 'a' else 29); H = math.pi / 2
    if which == 'a':
        sun = (23.7, H * .98, .46); fog = ((15.6, .15, 3.4, 3, 1), (15.2, 2.9, 2.8, 3, -1), (19.4, .0, 3.2, 3, 1), (20.4, 2.9, 3.4, 4, 1), (24.6, -2.4, 3.0, 3, -1), (23.95, 1.95, 2.6, 3, 1), (27.3, .3, 1.9, 3, 1), (17.6, 2.9, 2.4, 2, 1))
        clouds = ((13.35, -H * 1.02, .92, 1, CLOUD4), (13.45, H * .95, .92, -1, CLOUD3), (20.75, -H * 1.02, .84, 1, CLOUD3), (21.1, H * .98, .92, 1, CLOUD4), (25.1, -.1, .80, 1, CLOUD2)); birds = ((16.85, -H * 1.04, .10, .70, 1, .96, .4, 0.), (16.9, H * 1.02, -.08, .70, 1, .96, -.3, .5), (18.75, .05, .12, .44, -1, 1., .5, .2), (23.75, -.92, .06, .78, -1, 1., -.2, -.3), (26.3, H * 1.08, .10, .74, 1, 1., .4, .5), (26.75, -H * 1.1, -.10, .60, 1, 1., -.4, -.4))
    else:
        sun = (18.7, -H * 1.0, .44); fog = ((14.5, -2.6, 3.2, 3, 1), (14.4, 2.4, 2.8, 3, 1), (18.0, .9, 3.0, 4, -1), (18.95, -1.95, 2.6, 3, 1), (22.8, 2.8, 3.2, 3, 1), (23.6, .1, 2.6, 3, 1), (24.9, -2.3, 3.0, 4, 1), (27.4, 2.2, 2.0, 3, -1))
        clouds = ((13.2, .05, .88, -1, CLOUD3), (15.9, -H * 1.0, .84, 1, CLOUD2), (19.0, H * .96, .92, -1, CLOUD4), (20.0, .1, .74, 1, CLOUD2), (25.2, H * .98, .92, 1, CLOUD3), (25.0, -.95, .80, 1, CLOUD2)); birds = ((14.7, H * 1.02, -.07, .66, 1, .96, .3, .4), (16.75, .1, .12, .46, -1, 1., -.4, 0.), (21.6, -H * .98, .05, .78, 1, 1., .2, .3), (22.3, H * 1.0, -.12, .74, -1, 1., .4, -.4), (26.9, -H * 1.0, .10, .70, 1, 1., -.3, .2), (27.0, .62, -.06, .48, -1, 1., .4, .5))
    for i, (q, a, L, n, sd) in enumerate(fog): mist(cv, q, a, L, n, .20, .8, sd, 40 + i + ord(which))
    p = cv.patch(sun[0], sun[1], sun[2] + .2, 0.); d = np.hypot(p.X, p.Y) - sun[2]; w = (slice(None), slice(None)); bars = np.maximum(np.abs((p.Y / sun[2] - .1) % .46 - .23) * sun[2] - .030 - .020 * p.Y / sun[2], -(p.Y / sun[2] + .15)); p.solid((w, np.maximum(d, -(bars - .0))), .02, .12); p.D[...] = np.where((d < .0) & (p.D > 0), np.maximum(p.D, .001), p.D); p.done()      # the sun, its lower half veiled
    for q, a, k, fl, lb in clouds: cloud(cv, q, a, 0., k, fl, lb, 3 + (k > .8))
    for q, a, r, k, fl, sp, bt, lk in birds: crane(cv, q, a, r, k, fl, sp, bt, lk)
    leaf_squares(cv, 11.35, 13.6, 46, 5 + ord(which)); leaf_squares(cv, 13.5, 27., 60, 6 + ord(which), None, (.02, .05)); leaf_squares(cv, 26.8, 28.45, 70, 7 + ord(which))
    n = noise2((cv.NT, cv.nx), (4, 40), 3 + ord(which)); f = lambda S_, T, a: (.55 * np.exp(-np.maximum(S_ - RING[1], 0) / .55) * (S_ > RING[1]) + .60 * ss(S_, 25.6, 28.5) ** 1.5 + .035) * (.35 + 1.3 * n)
    cv.dust(f); ring_raimon(cv, *RING); m = (cv.s > RING2[0]) & (cv.s < RING2[1]); cv.D[:, m] = -.04; cv.G[:, m] = .2; cv.B[:, m] = 0; return cv


def paint_lower(which):
    """The vermilion third: feathers shed by the cranes above, sinking through a thinning drizzle of gold towards the claws."""
    cv = Scroll(17 if which == 'a' else 41, 0., 10.); H = math.pi / 2; o = ord(which)
    F = ((8.55, H * 1.02, 2.55, .86, 1, .24), (8.35, -.35, -2.2, .74, -1, .30), (8.75, -H * 1.05, 3.5, .80, 1, .20), (6.75, 2.75, 2.2, .72, 1, .28), (6.45, H * .62, -2.75, .66, -1, .26), (6.55, -.95, 2.8, .62, 1, .34), (4.95, H * 1.35, 2.0, .54, 1, .30), (4.75, -H * .85, -2.5, .52, -1, .26), (4.35, .35, 2.9, .44, 1, .30)) if which == 'a' else ((8.6, H * .95, -2.6, .88, -1, .24), (8.4, 3.05, 2.4, .76, 1, .28), (8.7, -.75, 2.9, .80, 1, .22), (6.9, .25, -2.3, .70, -1, .30), (6.6, H * 1.45, 2.7, .64, 1, .26), (6.5, -H * 1.1, 2.25, .70, 1, .30), (5.05, H * .75, 2.95, .56, 1, .28), (4.7, -.55, -2.8, .50, -1, .30), (4.45, 2.9, 2.5, .46, 1, .26))
    n = noise2((cv.NT, cv.nx), (4, 14), 5 + o); st = noise2((cv.NT, cv.nx), (16, 3), 9 + o, 3); cv.dust(lambda S_, T, a: (.42 * ss(S_, 6.0, 10.) ** 1.6 + .09 * ss(S_, 3.1, 6.)) * (.25 + 1.5 * n * st * 1.6))
    for i, (s0, a, rot, k, fl, bd) in enumerate(F): plume(cv, s0, (a + math.pi) % TAU - math.pi, rot, k, fl, bd, 100 * o + i, .10 + .1 * (i % 3))
    leaf_squares(cv, 7.2, 9.9, 26, 15 + o, None, (.016, .040)); leaf_squares(cv, 3.3, 7.2, 14, 16 + o, None, (.014, .028)); m = (cv.s > CLAW) & (cv.s < CLAW + .085); cv.D[:, m] = -.04; cv.G[:, m] = .25; cv.B[:, m] = 0; return cv


# =============================================================================================================================
# 3. WEAR: one tiling 4 x 4 cm map shared by lacquer and steel. R = fingerprint grease, G = hairline scratches, B = smudges and dust.
# =============================================================================================================================
WEAR_CM = 4.


def fingerprint(n, seed, ridge=11.5):
    """(n, n) picture of one finger's grease, by the AM-FM model: a warped whorl phase plus spiral phase dislocations, which ARE minutiae."""
    r = np.random.default_rng(seed); y, x = np.mgrid[0:n, 0:n].astype(np.float32) - n / 2; w = lambda k: (noise2((n, n), (3, 3), seed * 7 + k, 3) - .5) * n; X, Y = x + .16 * w(1), y + .16 * w(2) + n * .06; low = ss(Y, -.02 * n, .35 * n)
    g = np.sqrt((X * (1 - .35 * low)) ** 2 + (Y * (.72 + .5 * low)) ** 2 + 9); ph = TAU * g / ridge + math.copysign(1, r.random() - .5) * np.arctan2(Y, X)
    for _ in range(46): a, b = r.uniform(-.42, .42, 2) * n; ph = ph + (1 if r.random() < .5 else -1) * np.arctan2(y - b, x - a)
    pore = np.zeros((n, n), np.float32); k = r.integers(3, n - 3, (n * n // 170, 2)); pore[k[:, 0], k[:, 1]] = 1; pore = pore + np.roll(pore, 1, 0) + np.roll(pore, 1, 1) + np.roll(pore, (1, 1), (0, 1)); rd = ss(.5 + .5 * np.cos(ph) + .22 * (noise2((n, n), (9, 9), seed + 3, 3) - .5), .34, .62) * (1 - .75 * np.clip(pore, 0, 1))
    m = 1 - ss(np.hypot(x / (.36 * n), y / (.47 * n)) + .35 * (noise2((n, n), (4, 4), seed + 9, 3) - .5), .72, 1.0); return (rd * m * (.45 + .55 * noise2((n, n), (5, 5), seed + 5, 3) * 1.3)).astype(np.float32)


def wear_maps(n=1024):
    px = n / WEAR_CM; r = np.random.default_rng(5); P = np.zeros((n, n), np.float32); S_ = np.zeros((n, n), np.float32); m = int(2.3 * px); yy, xx = np.mgrid[0:m, 0:m].astype(np.float32) - m / 2
    for i, (cx, cy, ang, amp) in enumerate(((.24, .22, 14, 1.), (.71, .36, -28, .75), (.30, .74, 72, .85), (.82, .84, -8, .6), (.55, .60, 160, .35))):      # five touches at different angles; the last one smeared
        f = fingerprint(m, 21 + i, .046 * px); c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang)); u, v = xx * c + yy * s + m / 2, -xx * s + yy * c + m / 2; ui, vi = np.clip(u, 0, m - 2), np.clip(v, 0, m - 2); a, b = ui.astype(int), vi.astype(int); fu, fv = ui - a, vi - b; q = (f[b, a] * (1 - fu) + f[b, a + 1] * fu) * (1 - fv) + (f[b + 1, a] * (1 - fu) + f[b + 1, a + 1] * fu) * fv
        q = q * (np.hypot(xx, yy) < m * .5); q = q if i < 4 else sum(np.roll(q, k, 1) for k in range(0, 60, 3)) / 20; iy, ix = (int(cy * n) - m // 2 + np.arange(m)) % n, (int(cx * n) - m // 2 + np.arange(m)) % n; g = np.ix_(iy, ix); P[g] = np.maximum(P[g], amp * q)
    for i in range(620):                                                                                  # hairlines: most run along the stick (image x), some anywhere
        L = r.uniform(.06, 1.) ** 2 * 1.7 * px + 8; a = r.normal(0, .16) if r.random() < .68 else r.uniform(0, math.pi); cx, cy = r.uniform(0, n, 2); bow = r.normal(0, .03); t = np.linspace(-.5, .5, int(L * 1.6)); x = cx + L * t * math.cos(a) - L * bow * (t * t) * 4 * math.sin(a); y = cy + L * t * math.sin(a) + L * bow * (t * t) * 4 * math.cos(a); w = (.12 + .88 * r.random() ** 3) * np.clip(1.15 - np.abs(t) * 2.2, 0, 1) ** .5
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = x - x0, y - y0
        for dx, dy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)): np.maximum.at(S_, ((y0 + dy) % n, (x0 + dx) % n), (w * np.sqrt(k)).astype(np.float32))
    B = ss(noise2((n, n), (3, 3), 77, 6), .42, .80) * .8 + .5 * ss(noise2((n, n), (7, 2), 78, 5), .50, .78); return np.stack([np.clip(P, 0, 1), np.clip(S_, 0, 1), np.clip(B, 0, 1)], -1)


# =============================================================================================================================
# 4. STICK MESHES (whole and cut)
# =============================================================================================================================
def claw_taper(s): return .34 * (1 - ss(s, -.55, 1.55))


def claw_dx(s):
    """The claw is carved like a beak: its inner face (-X, towards the other stick) runs straight to the point and all the taper is on the outside, so closed tips really touch."""
    return -claw_taper(s) * stick_h(s)


def stick_r(th, s):
    """Full surface radius including the worn tip dome, the raised rings and the rounded butt."""
    s = np.asarray(s, float); r = stick_sec(th, s) * (1 - claw_taper(s)); q = np.clip((.15 - s) / .15, 0, 1); r = r * np.clip(1 - q ** 2.2, 0, 1) ** (1 / 2.2)
    for a, b, h in ((*RING, .016), (*RING2, .012), (CLAW, CLAW + .085, .009)): r = r + h * ss(s, a - .012, a + .014) * (1 - ss(s, b - .014, b + .012))
    if np.min(s) < 3.: r = r - .0068 * np.exp(-(np.min(np.abs(s[..., None] - GROOVES), -1) / .0165) ** 4)
    e = np.clip((s - (STICK_L - .08)) / .08, 0, 1); return r - .08 * (1 - np.sqrt(np.clip(1 - e * e, 0, 1)))


def _stations():
    q = lambda c: c + np.array([-.03, -.012, -.006, 0, .007, .014, .03]); return np.unique(np.round(np.concatenate([.15 * (1 - np.cos(np.linspace(.04, math.pi / 2, 14))), np.arange(.2, 1.6, .1), np.arange(1.8, 30, .3), (GROOVES[:, None] + np.array([-.026, -.0195, -.016, -.012, 0, .012, .016, .0195, .026])).ravel(), q(CLAW), q(CLAW + .085), q(RING[0]), q(RING[1]), q(RING2[0]), q(RING2[1]), STICK_L - .08 + .08 * np.sin(np.linspace(0, math.pi / 2, 7))]), 5))


def _cut_s(th, s, nrm):
    """Where the plane through (0,0,s) with normal nrm (stick space) crosses each generator line, solved on the tapered surface."""
    n = np.asarray(nrm, float) / nrm[2]; z = np.full(np.shape(th), float(s))
    for _ in range(12): r = stick_r(th, z); z = s - r * (np.cos(th) * n[0] + np.sin(th) * n[1])
    return z


def stick_mesh(part='all', s=CUT_S, nrm=None, nth=144, seed=0):
    """Vertices, faces (list), material index per face, attribute `rim` (cm from the lacquer edge on a cut face, -1 elsewhere). part: 'all', 'lo', 'hi'."""
    th = -math.pi + TAU * np.arange(nth) / nth; st = _stations(); C_, S_ = np.cos(th), np.sin(th); V, F, M, RM = [], [], [], []
    if part == 'all': Z = np.repeat(st[:, None], nth, 1)
    else:
        zc = _cut_s(th, s, nrm); k = np.linspace(0, 1, 14)[:, None]; k = 1 - (1 - k) ** 1.7
        if part == 'lo': a = zc.min() - .35; Z = np.concatenate([np.repeat(st[st < a - .02][:, None], nth, 1), a + (zc - a) * k])
        else: a = zc.max() + .35; Z = np.concatenate([(a + (zc - a) * k)[::-1], np.repeat(st[st > a + .02][:, None], nth, 1)])
    m = len(Z); R_ = stick_r(th[None], Z); V.append(np.stack([R_ * C_ + claw_dx(Z), R_ * S_, Z], -1).reshape(-1, 3)); i, j = np.meshgrid(np.arange(m - 1), np.arange(nth), indexing='ij'); jn = (j + 1) % nth
    F += [tuple(f) for f in np.stack([i * nth + j, i * nth + jn, (i + 1) * nth + jn, (i + 1) * nth + j], -1).reshape(-1, 4).tolist()]; M += [0] * len(F); RM.append(np.full(m * nth, -1.)); o = m * nth
    def fan(ring0, z, up, k):                                                                            # smooth closing disc that shares the last ring
        nonlocal o; V.append(np.array([[float(claw_dx(z)) if z < 2 else 0., 0, z]])); RM.append(np.array([-1.])); fs = [((o, ring0 + a, ring0 + (a + 1) % nth) if up else (o, ring0 + (a + 1) % nth, ring0 + a)) for a in range(nth)]; F.extend(fs); M.extend([k] * nth); o += 1
    if part != 'hi': fan(0, -.0005, False, 0)
    if part != 'lo': fan((m - 1) * nth, STICK_L + .012, True, 0)
    if part != 'all':                                                                                     # the cut face: rings at exact distances from the lacquer edge, so the edge colour is crisp
        up = part == 'lo'; g = 1. if up else -1.; n = unit(nrm) * g; ed = np.stack([stick_r(th, zc) * C_, stick_r(th, zc) * S_, zc], 1); c = np.array([0, 0, s]); L = np.linalg.norm(ed - c, axis=1); ds = [0, .003, .008, .013, .016, .022, .05, .10, .17, .24, .31]; rings = []
        for q in ds: f = np.clip(1 - q / L, .02, 1); lift = -.0022 * min(1, q / .003) - .0045 * float(ss(q, .012, .022)); rings.append(c + (ed - c) * f[:, None] + n * lift)
        W = np.array(rings); V.append(W.reshape(-1, 3)); RM.append(np.repeat(np.array(ds) + 1e-4, nth)); i, j = np.meshgrid(np.arange(len(ds) - 1), np.arange(nth), indexing='ij'); jn = (j + 1) % nth; Q = np.stack([i * nth + j, i * nth + jn, (i + 1) * nth + jn, (i + 1) * nth + j], -1).reshape(-1, 4) + o
        F += [tuple(f if up else f[::-1]) for f in Q.tolist()]; M += [1] * len(Q); a0 = o + (len(ds) - 1) * nth; o += len(ds) * nth; V.append((c - n * .0067)[None]); RM.append(np.array([.36])); F += [((o, a0 + a, a0 + (a + 1) % nth) if up else (o, a0 + (a + 1) % nth, a0 + a)) for a in range(nth)]; M += [1] * nth; o += 1
        rg = np.random.default_rng(90 + seed); low = th[np.argmax(zc)] if up else th[np.argmin(zc)]                      # splinters stand along the thin acute edge, where the blade left the wood
        for q in range(10):
            big = q < 3; a = low + rg.normal(0, .20 if big else .42); e = rg.uniform(.006, .020) if big else rg.uniform(.005, .026); rr = float(stick_r(np.array([a]), np.array([s]))[0]); z0 = float(_cut_s(np.array([a]), s, nrm)[0]); f = 1 - e / rr; p = np.array([rr * f * math.cos(a), rr * f * math.sin(a), s + (z0 - s) * f]) - np.array([0, 0, g * .05]); ln = rg.uniform(.08, .19) if big else rg.uniform(.025, .085); w = rg.uniform(.013, .026) if big else rg.uniform(.004, .010); out = np.array([math.cos(a), math.sin(a), 0]); ta = np.array([-math.sin(a), math.cos(a), 0]); lean = rg.normal(.30, .24); sd = rg.normal(0, .42)
            T = np.linspace(0, 1, 5); B = [p + np.array([0, 0, g]) * (ln + .05) * t + out * lean * ln * t * t + ta * sd * ln * t * t for t in T]; sec = [(1, .16), (-.3, .30), (-1, -.06), (.4, -.26)]; tw = rg.normal(0, .35)
            V.append(np.array([b + (out * (y * math.cos(tw) + x * math.sin(tw)) + ta * (x * math.cos(tw) - y * math.sin(tw)) + (ta * .35 * t)) * w * (1 - t) ** .55 for b, t in zip(B[:-1], T) for x, y in sec] + [B[-1]])); RM.append(np.full(17, .2))
            for u in range(3): F.extend([(o + u * 4 + v, o + u * 4 + 4 + v, o + u * 4 + 4 + (v + 1) % 4, o + u * 4 + (v + 1) % 4) for v in range(4)])
            F.extend([(o + 12 + v, o + 16, o + 12 + (v + 1) % 4) for v in range(4)]); M.extend([1] * 16); o += 17
    return np.concatenate(V), F, np.array(M, np.int32), np.concatenate(RM)


def cut_normal(angle=35., az=0.):
    """Stick-space unit normal of a diagonal cut. angle = slant of the cut in degrees away from a straight crosscut, az = direction it slopes down to (0 = towards the outer face)."""
    a, z = math.radians(angle), math.radians(az); return np.array([math.sin(a) * math.cos(z), math.sin(a) * math.sin(z), math.cos(a)])


# =============================================================================================================================
# 5a. PLACING STICKS (numpy)
# =============================================================================================================================
def axis_rot(ax, deg):
    x, y, z = unit(ax); c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); k = 1 - c
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s], [y * x * k + z * s, c + y * y * k, y * z * k - x * s], [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


def swing(d):
    """Smallest rotation that takes +Z to d. Smooth for every direction except straight down, so nothing ever flips while the enemy sways."""
    d = unit(d); v = np.array([-d[1], d[0], 0.]); c = d[2]; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / max(1 + c, 1e-6)


def stick_matrix(tip, d, roll=0.):
    """4x4 of a stick whose tip is at `tip` and whose butt lies in direction d. roll turns it about its own axis (degrees)."""
    M = np.eye(4); M[:3, :3] = axis_rot(d, roll) @ swing(d); M[:3, 3] = tip; return M


def flat_roll(d, up=(0, 0, 1)):
    """Roll that turns the +Y face (the one with the best picture) of a stick lying along d squarely upwards, so somebody can run on it."""
    d = unit(d); R = swing(d); u = np.asarray(up, float); u = unit(u - d * (u @ d)); return math.degrees(math.atan2(-(u @ R[:, 0]), u @ R[:, 1]))


def pair_matrices(p, scale=1.):
    """{'a': 4x4, 'b': 4x4} for one frame of the enemy. p is either the pair form
         aim     midpoint of the two tips            frm    any point up the axis the pair comes from
         open    degrees between the sticks; 0 = tips touching along their inner faces, never overlapping
         roll    turns the pair about its axis (0: they open along world X when they lean towards -Y or +Y; A is on the +X side)
         gap     free space between the butts, cm (default 0.9, the way a hand holds them; 0 = flush along their whole length)
         bias    -1..1: 0 both sticks open equally, 1 only A moves, -1 only B
         slip    cm by which A's tip runs ahead of B's       twist = (degA, degB) extra roll of each stick about itself
       or the explicit form a=(tip, dir, roll), b=(tip, dir, roll) with dir pointing from the tip up to the butt."""
    if 'a' in p or 'b' in p: return {k: stick_matrix(*(tuple(p[k]) + (0.,))[:3]) for k in 'ab' if k in p}
    aim, frm = np.asarray(p['aim'], float), np.asarray(p['frm'], float); d = unit(frm - aim); R = axis_rot(d, p.get('roll', 0.)) @ swing(d); w = R[:, 0]; L = STICK_L * scale; h0, h1 = STICK_R0 * scale, STICK_R1 * scale
    g = p.get('gap', .9) / 2 * scale; th = math.radians(max(0., p.get('open', 0.))); b = p.get('bias', 0.); be = math.asin((g + h1 - h0) / L); out = {}; X = {}
    for k, sg, sh in (('a', 1, .5 + .5 * b), ('b', -1, .5 - .5 * b)):
        psi = th * sh - be; xt = g + h1 + L * math.sin(psi); D = d * math.cos(psi) - w * sg * math.sin(psi); T = w * sg * xt - d * (L * math.cos(psi)); x = unit(w * sg - D * (D @ (w * sg))); X[k] = (T, D, x)
    mid = (X['a'][0] + X['b'][0]) / 2; tw = p.get('twist', (0., 0.)); sl = p.get('slip', 0.) * .5
    for k, sg, q in (('a', 1, tw[0]), ('b', -1, tw[1])):
        T, D, x = X[k]; Q = np.stack([x, np.cross(D, x), D], 1); M = np.eye(4); M[:3, :3] = axis_rot(D, q) @ Q if q else Q; M[:3, 3] = aim + T - mid - d * sl * sg; out[k] = M
    return out


# =============================================================================================================================
# 5. MATERIALS
# =============================================================================================================================
def _wear_image():
    return bpy.data.images.get('PROPS_wear') or C.np_image('PROPS_wear', wear_maps(), 'Non-Color')


def _rgb(m, sock): n = m.node('SeparateColor', Color=sock); return n[0], n[1], n[2]
def _xyz(m, sock): n = m.node('SeparateXYZ', Vector=sock); return n[0], n[1], n[2]
def _vec(m, x, y, z=0.): return m.node('CombineXYZ', X=x, Y=y, Z=z)[0]
def _noise(m, P, scale, detail=2., rough=.5, stretch=None, dist=0.):
    if stretch is not None: P = m.vmath('MULTIPLY', P, stretch)
    return m.node('TexNoise', Vector=P, Scale=scale, Detail=detail, Roughness=rough, Distortion=dist)[0]


def _under(m, P, depth, ior=1.5):
    """Object-space point `depth` cm below the surface along the refracted view ray: anything evaluated there shows true parallax inside the clear lacquer."""
    g = m.node('NewGeometry'); I = m.vmath('NORMALIZE', m.node('VectorTransform', dict(vector_type='VECTOR', convert_from='WORLD', convert_to='OBJECT'), Vector=m.vmath('SCALE', g['Incoming'], -1.))[0]); N = m.vmath('NORMALIZE', m.node('VectorTransform', dict(vector_type='NORMAL', convert_from='WORLD', convert_to='OBJECT'), Vector=g['Normal'])[0])
    n = m.nt.nodes.new('ShaderNodeVectorMath'); n.operation = 'REFRACT'; m.set(n, 0, I); m.set(n, 1, N); m.set(n, 'Scale', 1. / ior); T = n.outputs[0]; c = m.math('MAXIMUM', m.math('MULTIPLY', m.vmath('DOT_PRODUCT', T, N, 1), -1.), .2); return m.vmath('ADD', P, m.vmath('SCALE', T, m.math('DIVIDE', depth, c)))


GOLD, GOLD_PALE, GOLD_DEEP = (.94, .57, .16), (1., .80, .44), (.74, .36, .065)
BLACK, VERMILION, MAROON = (.0032, .0026, .0028), (.262, .0112, .0048), (.052, .0044, .0026)


def lacquer_mat(which, scroll, lower):
    """Urushi: black over the upper two thirds, worn vermilion below, sprinkled and raised gold, tips rubbed to bare wood. Works purely from object space
    (origin at the tip, +Z to the butt), so whole sticks and cut halves match perfectly."""
    M, mul, add, sub_ = (m := C.Mat('urushi_' + which)).math, *(lambda op: [(lambda a, b, o=o: m.math(o, a, b)) for o in op])(('MULTIPLY', 'ADD', 'SUBTRACT')); P = m.coord('Object'); x, y, z = _xyz(m, P); th = M('ARCTAN2', y, x); off = 0. if which == 'a' else 1.7
    # -- the painted scroll
    zr = sub_(M('MINIMUM', M('MAXIMUM', z, 10.004), 29.985), 10.); row = M('GREATER_THAN', zr, 10.); u = M('MULTIPLY_ADD', sub_(zr, mul(row, 10.)), 200 / 2048, 24 / 2048); v = sub_(1 - (12 + 500) / 2048, M('MULTIPLY_ADD', th, 1000 / TAU / 2048, mul(row, .5)))
    ul = M('MULTIPLY_ADD', M('MINIMUM', M('MAXIMUM', z, .004), 9.985), 200 / 2048, 24 / 2048); vl = sub_(1 - (12 + 500) / 1024, mul(th, 1000 / TAU / 1024)); pic = lambda im, a, b: m.node('TexImage', dict(image=im, interpolation='Cubic', extension='EXTEND'), Vector=_vec(m, a, b))[0]
    R_, G, B = _rgb(m, m.mix(M('GREATER_THAN', z, 10.), pic(lower, ul, vl), pic(scroll, u, v))); D = mul(sub_(R_, .5), 2 * Scroll.DMAX)
    # -- wear and handling
    h = M('MULTIPLY_ADD', z, (STICK_R1 - STICK_R0) / STICK_L, STICK_R0); wv = _vec(m, M('MULTIPLY_ADD', z, 1 / WEAR_CM, .13 + off), M('MULTIPLY_ADD', mul(th, h), 1.12 / WEAR_CM, .31 + off)); prn, scr, smu = _rgb(m, m.node('TexImage', dict(image=_wear_image(), interpolation='Cubic'), Vector=wv)[0])
    big = _noise(m, P, 1.3, 3.); med = _noise(m, P, 7., 3., .6); fine = _noise(m, P, 90., 2.); sin2 = M('ABSOLUTE', M('SINE', mul(th, 2.))); corner = mul(M('POWER', sin2, 3.), m.maprange(z, 5., 16., 0., 1.)); rub = m.maprange(add(mul(corner, .34), med), .62, .95, 0., 1.)
    Dw = add(add(D, mul(rub, .016)), mul(sub_(fine, .5), .0055)); solid = m.maprange(Dw, .0011, -.0011)
    # -- vermilion: laid over black and polished back through it (akebono), so black breathes out of it at the upper edge, along the corners and behind the claws
    zb = add(z, add(mul(sub_(big, .5), 1.7), mul(sub_(med, .5), .34))); hair = _noise(m, P, 1., 3., .6, (42., 42., 1.1)); low = _noise(m, P, 1., 3., .5, (1.6, 1.6, .62)); film = m.maprange(add(zb, mul(sub_(hair, .5), .8)), RED_S + .15, RED_S - 1.75, 0., 1., True)
    thin = add(mul(mul(M('POWER', sin2, 2.), m.maprange(z, 3., 9., .14, .46)), add(.4, low)), add(mul(m.maprange(low, .48, .74, 0., 1., True), .62), mul(sub_(hair, .5), .34))); thin = add(thin, mul(m.maprange(add(z, mul(sub_(med, .5), .8)), 4.1, CLAW, 0., 1., True), .42)); film = mul(film, m.maprange(thin, .72, .18, .16, 1., True)); film = mul(film, M('GREATER_THAN', z, CLAW + .04))
    red = m.ramp(film, [(0., BLACK), (.28, (.0095, .0026, .0024)), (.60, MAROON), (.86, (.168, .0086, .0040)), (1., VERMILION)]); red = m.mix(.5, red, m.mix(m.maprange(med, .3, .7), (.72, .72, .72), (1.18, 1.14, 1.10)), 'MULTIPLY'); cap = M('GREATER_THAN', z, STICK_L - .045); red = m.mix(cap, red, VERMILION)
    # -- gold: painted solid, sprinkled grains, and large nashiji flakes hanging at depth in the lacquer
    gr = m.node('TexVoronoi', Vector=P, Scale=150.); gc = _rgb(m, gr['Color']); grain = mul(M('LESS_THAN', gr['Distance'], M('MULTIPLY_ADD', G, .30, .36)), M('LESS_THAN', gc[0], mul(G, .96)))
    pf = m.node('TexVoronoi', Vector=_under(m, P, .016), Scale=27.); pc = _rgb(m, pf['Color']); dens = add(add(m.maprange(z, 11., 16., .16, .045), m.maprange(z, 24., 29., 0., .34)), mul(m.maprange(zb, 6.5, 10.2, .0, .13), M('LESS_THAN', z, 10.6))); flake = mul(M('LESS_THAN', add(pf['Distance'], mul(sub_(_noise(m, P, 46., 1.), .5), .42)), M('MULTIPLY_ADD', pc[1], .16, .24)), M('LESS_THAN', pc[0], mul(mul(dens, m.maprange(z, CLAW - .2, CLAW + 1.2, .06, 1.)), m.maprange(big, .3, .7, .4, 1.6))))
    accent = mul(m.maprange(B, .4, .6), sub_(1., solid)); gold = m.mix(solid, m.mix(gc[1], GOLD_DEEP, GOLD_PALE), m.mix(G, GOLD, GOLD_PALE)); gold = m.mix(mul(flake, sub_(1., M('MAXIMUM', solid, grain))), gold, m.mix(pc[2], (.60, .27, .050), (.92, .58, .18))); eng = mul(B, solid); gold = m.mix(mul(eng, .80), gold, (.10, .045, .012)); gold = m.mix(mul(m.maprange(med, .45, .8), .35), gold, m.mix(.5, gold, (.50, .25, .07)))
    metal = M('MAXIMUM', solid, M('MAXIMUM', grain, flake)); col = m.mix(accent, red, VERMILION); col = m.mix(metal, col, gold)
    # -- claws: matte black, ring-cut to grip; the lands between the grooves are polished by use and chewed to the wood at the very end
    gz = M('PINGPONG', sub_(z, .725), .325); gd = M('PINGPONG', gz, .05); groove = mul(mul(m.maprange(M('ABSOLUTE', sub_(M('PINGPONG', add(sub_(gz, .325), .5), .05), 0.)), .017, .010), M('GREATER_THAN', gz, .21)), mul(M('LESS_THAN', z, 2.5), M('GREATER_THAN', z, .9))); claw = m.maprange(z, CLAW + .02, CLAW - .02); wr = _noise(m, P, 1., 4., .62, (8., 8., 5.)); fib = _noise(m, P, 1., 4., .65, (70., 70., 3.5))
    wood = mul(m.maprange(add(z, mul(sub_(wr, .5), 1.7)), .10, .02, 0., 1., True), sub_(1., mul(groove, .85))); undr = mul(m.maprange(add(z, mul(sub_(wr, .5), 2.6)), .55, .15, 0., 1., True), sub_(1., wood)); dull = mul(claw, m.maprange(add(z, mul(sub_(med, .5), 1.6)), 2.6, .5, .12, 1., True)); col = m.mix(mul(undr, .7), col, (.016, .0075, .0045)); col = m.mix(wood, col, m.ramp(fib, [(.32, (.034, .017, .009)), (.60, (.11, .058, .029)), (.8, (.20, .115, .060))])); col = m.mix(mul(groove, .8), col, (.0020, .0014, .0012))
    # -- relief, in cm
    ht = mul(m.maprange(Dw, .0055, -.0090, 0., 1., True), .0034); ht = sub_(ht, mul(eng, .0016)); ht = add(ht, mul(big, .0060)); ht = add(ht, mul(_noise(m, P, 15., 1.), .00016)); ht = sub_(ht, mul(scr, .00022)); ht = add(ht, mul(smu, .00004)); ht = sub_(ht, mul(add(wood, mul(undr, .4)), .0050)); ht = add(ht, mul(mul(wood, fib), .0035)); ht = add(ht, mul(mul(dull, fine), .00040)); dent = m.node('TexVoronoi', dict(feature='SMOOTH_F1'), Vector=m.vmath('MULTIPLY', P, (1., 1., .55)), Scale=3.4, Smoothness=.35)['Distance']; ht = add(ht, mul(mul(m.maprange(dent, .05, .34, 0., 1., True), m.maprange(z, 5., 2.6)), .0050)); cn = m.bump(ht, 1., 1.)
    tilt = m.vmath('SCALE', m.vmath('SUBTRACT', m.mix(flake, gr['Color'], pf['Color']), (.5, .5, .5)), mul(sub_(M('MAXIMUM', grain, flake), mul(solid, .95)), .95)); pw = m.vmath('SCALE', m.vmath('SUBTRACT', gr['Color'], (.5, .5, .5)), mul(solid, .075)); bn = m.vmath('NORMALIZE', m.vmath('ADD', cn, m.vmath('ADD', tilt, pw)))
    # -- gloss
    hand = m.maprange(z, 9., 15., .55, 1.); cr = add(.028, mul(mul(prn, hand), .20)); cr = add(cr, mul(smu, .055)); cr = add(cr, mul(scr, .12)); cr = add(cr, mul(dull, .10)); cr = add(cr, mul(rub, .05)); cr = add(cr, mul(groove, .3)); cr = add(cr, mul(mul(sub_(1., film), M('LESS_THAN', z, 9.6)), .05)); cr = m.math('MINIMUM', cr, .7); cw = sub_(1., mul(solid, .80)); cw = mul(cw, sub_(1., M('MAXIMUM', wood, mul(undr, .5))))
    br = m.mix(metal, m.mix(wood, (.30,) * 3, (.75,) * 3), m.mix(solid, (.36,) * 3, (.40,) * 3)); br = add(_rgb(m, br)[0], mul(mul(solid, prn), .12))
    m.bsdf(**{'Base Color': col, 'Metallic': metal, 'Roughness': br, 'Normal': bn, 'Coat Weight': cw, 'Coat Roughness': cr, 'Coat IOR': 1.54, 'Coat Tint': (1., .93, .84), 'Coat Normal': cn, 'Specular IOR Level': add(.035, add(mul(wood, .28), mul(metal, .46)))}); m.mat.diffuse_color = (.02, .015, .015, 1); return m.mat


def wood_mat():
    """Fresh end grain of pale keyaki on the slanted cut: uneven rings around a pith outside the stick, pores crowding at the start of each ring, silver rays, faint marks of the blade, a crisp black-and-red lacquer edge."""
    m = C.Mat('stick_cut'); M = m.math; mul, add, sub_ = (lambda a, b: M('MULTIPLY', a, b)), (lambda a, b: M('ADD', a, b)), (lambda a, b: M('SUBTRACT', a, b)); P = m.coord('Object'); rim = m.attr('rim')['Fac']
    wob = m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (1., 1., .12)), Scale=2.2, Detail=3.)['Color']; Q = m.vmath('ADD', m.vmath('ADD', P, m.vmath('SCALE', m.vmath('SUBTRACT', wob, (.5, .5, .5)), .075)), (.72, .40, 0.)); qx, qy, qz = _xyz(m, Q); r = M('SQRT', add(mul(qx, qx), mul(qy, qy))); yr = add(mul(r, 12.5), mul(sub_(_noise(m, _vec(m, mul(r, 5.3), 0.), 1., 1.), .5), 2.6)); vary = _noise(m, _vec(m, M('FLOOR', yr), 0.), 7.31, 0.); f = M('FRACT', yr); late = mul(M('POWER', m.maprange(f, .26, .93, 0., 1.), 1.7), m.maprange(f, 1., .955)); late = mul(late, m.maprange(vary, .3, .7, .22, 1.))
    ang = M('ARCTAN2', qy, qx); ray = m.maprange(_noise(m, _vec(m, mul(ang, 62.), mul(r, 1.3), mul(qz, .5)), 1., 1.), .60, .74); po = m.node('TexVoronoi', Vector=m.vmath('MULTIPLY', P, (1., 1., .07)), Scale=95.); pore = mul(M('LESS_THAN', po['Distance'], m.maprange(f, .10, .34, .40, .13)), M('LESS_THAN', _rgb(m, po['Color'])[0], m.maprange(f, .16, .36, .93, .34))); fib = _noise(m, P, 1., 3., .7, (130., 130., 5.)); tone = _noise(m, P, 2.2, 2.)
    col = m.mix(late, m.mix(tone, (.93, .800, .600), (.85, .665, .420)), (.56, .310, .140)); col = m.mix(mul(ray, .30), col, (.95, .84, .64)); col = m.mix(mul(pore, .62), col, (.25, .115, .045)); col = m.mix(m.maprange(fib, .38, .70, .0, .34), col, (.95, .83, .62)); col = m.mix(m.maprange(fib, .62, .30, .0, .16, True), col, (.42, .22, .09))
    ed = add(rim, mul(sub_(_noise(m, P, 55., 2.), .5), .0045)); prim = m.maprange(ed, .0165, .0150); lac = m.maprange(ed, .0118, .0108); redl = mul(m.maprange(ed, .0052, .0044), 1.); col = m.mix(m.maprange(ed, .040, .014, 0., .55, True), col, (.34, .16, .065)); col = m.mix(prim, col, (.10, .040, .018)); col = m.mix(lac, col, (.0045, .0035, .0035)); col = m.mix(redl, col, (.36, .020, .008))
    saw = _noise(m, P, 1., 2., .6, (9., 210., 9.)); ht = add(mul(late, .00016), mul(fib, .0008)); ht = add(ht, mul(saw, .0005)); ht = sub_(ht, mul(pore, .0017)); m.bsdf(**{'Base Color': col, 'Roughness': m.mix(lac, (.58,) * 3, (.16,) * 3), 'Normal': m.bump(ht, 1., 1.), 'Subsurface Weight': sub_(.22, mul(prim, .22)), 'Subsurface Radius': (1., .55, .28), 'Subsurface Scale': .03, 'Specular IOR Level': .35}); m.mat.diffuse_color = (.75, .55, .32, 1); return m.mat


# =============================================================================================================================
# 6. ASSETS
# =============================================================================================================================
def _stick_ob(name, part, mats, coll, s=CUT_S, nrm=None, seed=0):
    V, F, mi, rim = stick_mesh(part, s, nrm, seed=seed); ob = C.mesh_obj(name, V, F, coll, None, True, None, {'rim': rim} if part != 'all' else None); [ob.data.materials.append(k) for k in mats[:1 if part == 'all' else 2]]; ob.data.polygons.foreach_set('material_index', mi)
    return ob


def build_sticks():
    C.reset(); co = C.coll('STICKS'); wood = wood_mat()
    for i, k in enumerate('ab'):
        mt = [lacquer_mat(k, C.np_image('PROPS_scroll_' + k, paint_scroll(k).atlas(), 'Non-Color'), C.np_image('PROPS_lower_' + k, paint_lower(k).atlas(), 'Non-Color')), wood]; K = 'STICK_' + k.upper(); _stick_ob(K, 'all', mt, co)
        for p in ('lo', 'hi'): o = _stick_ob(f'{K}_{p.upper()}', p, mt, co, CUT_S, cut_normal(), i); o.hide_render = o.hide_viewport = True
    C.save_asset('sticks', co)


# =============================================================================================================================
# 6b. KATANA and SAYA.  Contract: KATANA origin = middle of the handle, +Z to the tip, +X = cutting edge, guard at z .43, blade to z 2.88.
#     SAYA origin = its mouth, +Z towards the kojiri, +X = edge side (same axes as the 'saya' bone). Blade and scabbard share one circular arc,
#     so a true draw is a rotation about its centre: sheath_pose() gives that.
# =============================================================================================================================
KH, KL, KR, KA0 = .43, 2.452, 17., math.radians(1.5)     # guard height, blade arc length, radius of the curve (sori), lean of the blade at the guard
KY = KL - .165                                           # where the yokote line sits
SAYA_Z = KH + .05                                        # katana z of the scabbard mouth when sheathed (rig convention)


def blade_frame(l):
    """Centre line of the blade at arc length l from the guard: point, tangent, direction to the edge (all (n,3), y = 0)."""
    l = np.atleast_1d(np.asarray(l, float)); p = KA0 - l / KR; o = np.zeros_like(p); return np.stack([KR * (np.cos(p) - math.cos(KA0)), o, KH + KR * (math.sin(KA0) - np.sin(p))], 1), np.stack([np.sin(p), o, np.cos(p)], 1), np.stack([np.cos(p), o, -np.sin(p)], 1)


def sheath_pose(saya, draw):
    """World 4x4 of KATANA when it is drawn by draw (0 home .. 1 tip at the mouth) out of a scabbard whose world 4x4 is `saya`: slides along the arc, never through the wood.
    equip() already makes the rig's own `sheathed` / `draw` channels follow it; call this only for a loose sword and scabbard."""
    S_ = np.eye(4); S_[2, 3] = -SAYA_Z; c = np.array([-KR * math.cos(KA0), 0, KH + KR * math.sin(KA0)]); a = draw * KL / KR; R = np.eye(4); R[:3, :3] = axis_rot((0, 1, 0), math.degrees(a)); T = np.eye(4); T[:3, 3] = c; Ti = np.eye(4); Ti[:3, 3] = -c; return np.asarray(saya, float) @ S_ @ T @ R @ Ti


def loft(R_, cap0=False, cap1=False, closed=False, flip=False):
    """Skin a stack of rings (n, m, 3), closed around m. Caps are triangle fans. Returns V, faces (list)."""
    R_ = np.asarray(R_, float); n, m, _ = R_.shape; V = R_.reshape(-1, 3); i, j = np.meshgrid(np.arange(n if closed else n - 1), np.arange(m), indexing='ij'); i2, j2 = (i + 1) % n, (j + 1) % m; F = np.stack([i * m + j, i * m + j2, i2 * m + j2, i2 * m + j], -1).reshape(-1, 4).tolist(); k = len(V)
    for on, r0, up in ((cap0, 0, False), (cap1, (n - 1) * m, True)):
        if on: V = np.concatenate([V, V[r0:r0 + m].mean(0)[None]]); F += [[k, r0 + a, r0 + (a + 1) % m] if up else [k, r0 + (a + 1) % m, r0 + a] for a in range(m)]; k += 1
    return V, [f[::-1] for f in F] if flip else F


def sheet(G, flip=False):
    """Open grid (n, m, 3) -> V, faces."""
    G = np.asarray(G, float); n, m, _ = G.shape; i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing='ij'); F = np.stack([i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j], -1).reshape(-1, 4); return G.reshape(-1, 3), (F[:, ::-1] if flip else F).tolist()


def sweep(P, U, W, a, b, m=14, n=2.6, **kw):
    """Superellipse section (half sizes a along U, b along W; scalars or per point) swept along P."""
    P = np.asarray(P, float); t = TAU * np.arange(m) / m; c, s = np.cos(t), np.sin(t); x, y = np.sign(c) * np.abs(c) ** (2 / n), np.sign(s) * np.abs(s) ** (2 / n); a, b = np.broadcast_to(a, len(P)), np.broadcast_to(b, len(P)); return loft(P[:, None] + U[:, None] * (x[None] * a[:, None])[..., None] + W[:, None] * (y[None] * b[:, None])[..., None], **kw)


class Kit:
    """Collects parts into ONE mesh with several material slots and one vector attribute 'kt' that the shaders read."""
    def __init__(o, mats): o.names, o.mats = list(mats), mats; o.V, o.F, o.M, o.K, o.n = [], [], [], [], 0
    def add(o, VF, mat, kt=None):
        V, F = np.asarray(VF[0], float), VF[1]; o.V.append(V); o.F += [[int(i) + o.n for i in f] for f in F]; o.M += [o.names.index(mat)] * len(F); o.K.append(np.zeros((len(V), 3)) if kt is None else np.broadcast_to(np.asarray(kt, float), (len(V), 3))); o.n += len(V); return o
    def object(o, name, coll, shift=(0, 0, 0)):
        ob = C.mesh_obj(name, np.concatenate(o.V) + np.asarray(shift, float), o.F, coll, None, True, None, {'kt': np.concatenate(o.K)}); [ob.data.materials.append(o.mats[k]) for k in o.names]; ob.data.polygons.foreach_set('material_index', np.array(o.M, np.int32)); return ob


def blade_parts():
    """Four ground surfaces per side, each with its own vertices so the ridge lines stay razor crisp. kt = (arc length, distance from the cutting edge, zone)."""
    out = []; l = np.concatenate([np.linspace(-.03, KY, 150)]); q = np.linspace(0, 1, 30) ** .8; qk = q
    def dims(l): u = np.clip(l / KY, 0, 1); return .1235 - .0330 * u ** .9 + .007 * np.exp(-np.maximum(l, 0) / .10), .0178 - .0052 * u
    w, ts = dims(l); wy, ty = dims(np.array([KY])); wy, ty = float(wy[0]), float(ty[0]); lk = KY + (KL - KY) * qk; em = np.concatenate([-w / 2, -wy / 2 + .05 * wy * qk ** 2]); ed = np.concatenate([w / 2, (-wy / 2 + .05 * wy * qk ** 2) + wy * (1 - .05 * qk ** 2) * (1 - qk ** 2.25)]); es = np.concatenate([-w / 2 + .335 * w, -wy / 2 + .05 * wy * qk ** 2 + .335 * wy * (1 - qk) ** 1.05]); th = np.concatenate([ts, ty * (1 - qk) ** .92]); tm = th * .80
    es[-1] = ed[-1] = em[-1]; L = np.concatenate([l, lk]); c, T, N = blade_frame(L); n0 = len(l); Y = np.array([0, 1., 0]); E = c + N * ed[:, None]
    def edge_dist(P): return np.array([np.min(np.linalg.norm(E - p, axis=1)) for p in P])
    for g in (1, -1):
        for a, b, z in ((0, n0, 0), (n0, len(L), 2)):
            k = slice(a, b); m = 15; v = np.linspace(0, 1, m); G = c[k, None] + N[k, None] * (es[k, None] + (ed - es)[k, None] * v)[..., None] + Y * (g * (th[k, None] * (1 - v) + (.16 if z == 0 else .10) * th[k, None] * np.sin(np.pi * v)))[..., None]; V, F = sheet(G, g < 0); d = np.repeat((ed - es)[k], m) * np.tile(1 - v, b - a) if z == 0 else edge_dist(V * [1, 0, 1]); out.append(((V, F), np.stack([np.repeat(L[k], m), d, np.full(len(V), z)], 1)))      # hira / kissaki
            m = 4; v = np.linspace(0, 1, m); G = c[k, None] + N[k, None] * (es[k, None] + (em - es)[k, None] * v)[..., None] + Y * (g * (th[k, None] + (tm - th)[k, None] * v))[..., None]; V, F = sheet(G, g > 0); out.append(((V, F), np.stack([np.repeat(L[k], m), np.full(len(V), .08), np.full(len(V), 1)], 1)))      # shinogi-ji
        m = 3; v = np.linspace(0, 1, m); G = c[:, None] + N[:, None] * (em[:, None] - (.05 * wy * (1 - np.concatenate([np.zeros(n0), qk])))[:, None] * v)[..., None] + Y * (g * tm[:, None] * (1 - v))[..., None]; u = np.delete(np.arange(len(L)), n0); V, F = sheet(G[u], g > 0); out.append(((V, F), np.stack([np.repeat(L[u], m), np.full(len(V), .10), np.full(len(V), 3)], 1)))      # mune, a little roof
    return out


def _oval(z, ax, ay, off=0., m=40, n=2.35):
    t = TAU * np.arange(m) / m; c, s = np.cos(t), np.sin(t); x, y = np.sign(c) * np.abs(c) ** (2 / n), np.sign(s) * np.abs(s) ** (2 / n); return np.stack([(ax + off) * x, (ay + off) * y, np.full(m, z)], 1)


TK0, TK1 = -.352, .330                                   # ito runs between these heights
def tsuka_ax(z): u = np.clip((np.asarray(z, float) - TK0) / (TK1 - TK0), 0, 1); k = 4 * u * (1 - u); return .0575 - .0055 * k, .0435 - .0040 * k


def tsuka_pt(ph, z, off, n=2.35):
    """Point on the handle at angle ph (0 = edge side, 90 deg = the +Y face), height z, `off` above the ray skin; plus the outward normal."""
    ax, ay = tsuka_ax(z); c, s = np.cos(ph), np.sin(ph); x, y = np.sign(c) * np.abs(c) ** (2 / n), np.sign(s) * np.abs(s) ** (2 / n); N = np.stack([np.sign(c) * np.abs(c) ** (2 - 2 / n) / ax, np.sign(s) * np.abs(s) ** (2 - 2 / n) / ay, np.zeros_like(c)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); return np.stack([ax * x, ay * y, np.broadcast_to(z, np.shape(x))], -1) + N * np.asarray(off)[..., None], N


ITO_D = (TK1 - TK0) / 15.                                # half the diamond spacing: seven and a half diamonds per face
MENUKI = ((math.pi / 2, .075), (3 * math.pi / 2, -.085))  # a golden tadpole under the wrap on each face


def ito_strand(g, turns=7.5, per=84):
    """Centre line of one strand of the handle wrap. g = +1 / -1 turns either way; the two cross on both flat faces and lie side by side along the edges."""
    n = int(turns * per) + 1; k = np.arange(n) / per; ph = math.pi / 2 + g * TAU * k; u = (2 * k) % 1.; half = np.floor(2 * k + 1e-9); z = TK1 - ITO_D * .5 - ITO_D * (half + u + .72 * np.sin(TAU * u) / TAU); x = np.minimum(u, 1 - u); near = np.exp(-(x / .085) ** 2); idx = np.where(u < .5, half, half + 1); over = np.where((idx % 2 == 0) == (g > 0), 1., -1.); off = .0062 + near * np.where(over > 0, .0150, .0010)
    for a, zz in MENUKI: off = off + .0085 * np.exp(-((z - zz) / .060) ** 2) * np.exp(-(((ph - a + math.pi) % TAU - math.pi) / .75) ** 2)
    P, N = tsuka_pt(ph, z, off); T = unit(np.gradient(P, axis=0)); W = unit(np.cross(N, T)); tw = np.radians(30) * near * g * np.where(u < .5, 1, -1) * ss(x, .0, .05); W, N = W * np.cos(tw)[:, None] + N * np.sin(tw)[:, None], N * np.cos(tw)[:, None] - W * np.sin(tw)[:, None]; w = ITO_D * .47 * (1 - .36 * near); t = .0060 + .0032 * near; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); return P, W, N, w, t, s


def build_handle(K):
    # core, ray skin nodules only where the wrap leaves a window
    z = np.linspace(TK0 - .02, TK1 + .01, 60); K.add(loft(np.array([tsuka_pt(TAU * np.arange(56) / 56, q, np.zeros(56))[0] for q in z])), 'same'); St = [ito_strand(g) for g in (1, -1)]; Pc = np.concatenate([s[0] for s in St]); Wc = np.concatenate([s[3] for s in St]); rg = np.random.default_rng(3); sp = .0088; pts = []
    for i, q in enumerate(np.arange(TK0, TK1, sp * .866)): m = int(.335 / sp); pts += [((j + .5 * (i % 2)) / m * TAU + rg.normal(0, .02), q + rg.normal(0, .0008)) for j in range(m)]
    pts = np.array(pts); B, Nn = tsuka_pt(pts[:, 0], pts[:, 1], np.zeros(len(pts))); d = np.array([np.min(np.linalg.norm(Pc - b, axis=1) - Wc) for b in B]); keep = d > -.004; e = np.linspace(0, math.pi / 2, 5); a = TAU * np.arange(8) / 8; dome = np.array([[math.cos(x) * math.cos(y), math.cos(x) * math.sin(y), math.sin(x)] for x in e[:-1] for y in a] + [[0, 0, 1]]); DF = [[i * 8 + j, i * 8 + (j + 1) % 8, (i + 1) * 8 + (j + 1) % 8, (i + 1) * 8 + j] for i in range(3) for j in range(8)] + [[24 + j, 24 + (j + 1) % 8, 32] for j in range(8)]
    for b, nn, h in zip(B[keep], Nn[keep], rg.random(keep.sum())): r = .0034 + .0016 * h ** 2; t = unit(np.cross(nn, [0, 0, 1.])); K.add((b + (t * dome[:, :1] + np.cross(nn, t) * dome[:, 1:2]) * r + nn * dome[:, 2:] * r * .85, DF), 'same', (h, 0, 1))
    for g, (P, W, N, w, t, s) in zip((1, -1), St): m = 14; V, F = sweep(P, W, N, w, t, m, 2.7, cap0=True, cap1=True); c = np.cos(TAU * np.arange(m) / m); kt = np.stack([np.tile(np.sign(c) * np.abs(c) ** (2 / 2.7), len(P)), np.repeat(s, m), np.full(len(P) * m, g)], 1); K.add((V, F), 'ito', np.concatenate([kt, [[0, 0, g]] * 2]))
    for a, zz in MENUKI:                                                                                  # the tadpole he used to be
        P0, N0 = tsuka_pt(np.array([a]), np.array([zz]), np.array([.0])); P0, N0 = P0[0], N0[0]; X = np.array([0, 0, 1.]); Y = np.cross(N0, X); t = np.linspace(0, 1, 26); x = .052 - .170 * t; y = .0135 * np.sin(np.clip(t - .30, 0, 1) * 9.4) * ss(t, .30, .7); r = np.where(t < .34, .0265 * np.sqrt(np.clip(1 - ((t - .17) / .175) ** 2, .02, 1)), .0); r = np.maximum(r, .0105 * (1 - ss(t, .3, 1.02)) + .0012 + .006 * np.exp(-((t - .72) / .12) ** 2)); hgt = np.maximum(.0205 * np.sqrt(np.clip(1 - ((t - .17) / .19) ** 2, 0, 1)), .0085 * (1 - .7 * t)); Q = P0 + X * x[:, None] + Y * y[:, None] + N0 * .001; K.add(sweep(Q, np.broadcast_to(Y, (26, 3)), np.broadcast_to(N0, (26, 3)), r, hgt, 14, 2., cap0=True, cap1=True), 'gold')
        for g in (1, -1): b = P0 + X * .036 + Y * .0135 * g + N0 * .0165; K.add((b + dome @ np.stack([Y, X, N0]) * .0052, DF), 'gold')
    # fuchi (collar) and kashira (pommel cap): blackened shakudo with gold beads
    ax, ay = tsuka_ax(TK1); prof = [(.0, TK1 - .004), (.0135, TK1 - .002), (.0155, TK1 + .006), (.0155, TK1 + .066), (.0140, TK1 + .0735), (.0, TK1 + .0755)]; K.add(loft(np.array([_oval(q, ax, ay, o, 64) for o, q in prof])), 'shakudo')
    ring = lambda zz, ax, ay, off, r, mat='gold': K.add(sweep(_oval(zz, ax, ay, off, 72), unit(_oval(0, ax, ay, 0, 72) * [1 / ax ** 2, 1 / ay ** 2, 0]), np.broadcast_to([0, 0, 1.], (72, 3)), r, r, 10, 2., closed=True), mat)
    for q in (.0085, .0630): ring(TK1 + q, ax, ay, .0155, .0042)
    ax, ay = tsuka_ax(TK0); e = np.linspace(0, math.pi / 2, 9); prof = [(.0, TK0 + .004), (.0125, TK0 + .002), (.0150, TK0 - .006), (.0150, TK0 - .040)] + [(.0150 - .034 * (1 - math.cos(q)), TK0 - .040 - .034 * math.sin(q)) for q in e[1:]]; K.add(loft(np.array([_oval(q, ax, ay, o, 64) for o, q in prof]), cap1=True, flip=True), 'shakudo'); ring(TK0 - .003, ax, ay, .0145, .0046); ring(TK0 - .046, ax, ay, .0140, .0034); th = np.linspace(.35, TAU * 1.95, 120); r = .0038 + .0270 * (th / th[-1]) ** 1.0
    sx, sy = 1.18, .92; P = np.stack([r * np.cos(th) * sx, r * np.sin(th) * sy, np.full(120, TK0 - .0745)], 1); T = unit(np.gradient(P, axis=0)); K.add(sweep(P, np.cross(T, [0, 0, 1.]), np.broadcast_to([0, 0, -1.], (120, 3)), .0042 * np.sin(np.linspace(.25, math.pi - .25, 120)) ** .5, .0042, 10, 2.2, cap0=True, cap1=True), 'gold')      # his mon on the end of the pommel, where s07 looks straight at it


def build_guard(K):
    """Cut from thick gold plate: a scalloped rim (the wavy edge of a narutomaki slice), the spiral in openwork, and a line of coral enamel laid into both faces of it."""
    Zp = np.array([0, 0, 1.]); th = TAU * np.arange(480) / 480; r = .1715 + .0100 * np.abs(np.sin(6 * th)) ** .7; P = np.stack([r * np.cos(th), r * np.sin(th), np.full(480, KH)], 1); N = unit(P * [1, 1, 0]); K.add(sweep(P, N, np.broadcast_to(Zp, P.shape), .0150, .0170, 28, 5.5, closed=True), 'gold', (1, 0, 0))
    n = 320; u = np.linspace(0, 1, n); th = -.2 + (TAU * 1.98 + .2) * u; r = .050 + (.163 - .050) * u ** .95; P = np.stack([r * np.cos(th + .9), r * np.sin(th + .9), np.full(n, KH)], 1); T = unit(np.gradient(P, axis=0)); S_ = np.cross(T, Zp); w = np.interp(u, [0, .45, 1], [.0125, .0165, .0150]); K.add(sweep(P, S_, np.broadcast_to(Zp, P.shape), w, .0150, 28, 5.5, cap0=True, cap1=True), 'gold'); k = slice(10, n - 2)
    for g in (1, -1): K.add(sweep(P[k] + Zp * g * .0143, S_[k], np.broadcast_to(Zp, P[k].shape), w[k] * .46, .0016, 14, 3., cap0=True, cap1=True), 'enamel')
    e = np.array([(-.0025, -.0165), (0, -.0150), (0, .0150), (-.0025, .0165)]); K.add(loft(np.array([_oval(KH + z, .0760, .0560, o, 64) for o, z in e]), True, True), 'shakudo')
    for g in (1, -1): z0 = KH + g * .0165; K.add(loft(np.array([_oval(z0 + g * z, .0800, .0600, o, 120) for o, z in ((-.002, 0), (.0008, .001), (.0008, .0060), (-.002, .0072))]), True, True, flip=g < 0), 'habaki')      # seppa


def build_habaki(K):
    l = np.array([.018, .021, .026, .080, .118, .1235, .126, .126]); off = np.array([.0095, .0118, .0122, .0098, .0082, .0070, .0045, -.0010]); rings = []
    for q, o in zip(l, off):
        c, T, N = blade_frame(q); w = .1235 + .007 * math.exp(-q / .10); t = .0178; pts = [(-w / 2 - .004 - o, 0), (-w / 2 - o * .8, t * .8 + o * .55), (-w / 2 + .335 * w, t + o), (w * .22, t * .62 + o * .95), (w / 2 + o * .25, .0035 + o * .55), (w / 2 + o * .62, 0)]; pts = pts + [(x, -y) for x, y in pts[-2:0:-1]]; p = np.array(pts)
        for _ in range(2): p = np.stack([p * .78 + np.roll(p, -1, 0) * .22, p * .22 + np.roll(p, -1, 0) * .78], 1).reshape(-1, 2)
        rings.append(c[0] + N[0] * p[:, :1] + np.array([0, 1., 0]) * p[:, 1:])
    nr = len(rings[0]); K.add(loft(np.array(rings), flip=True), 'habaki', np.repeat([[0, 0, k] for k in (0, 0, 0, 1, 1, 0, 0, 0)], nr, 0))


def saya_ring(l, ax, ay, m=56, n=2.3):
    c, T, N = blade_frame(l); t = TAU * np.arange(m) / m; a, b = np.cos(t), np.sin(t); return c[0] + N[0] * (ax * np.sign(a) * np.abs(a) ** (2 / n))[:, None] + np.array([0, 1., 0]) * (ay * np.sign(b) * np.abs(b) ** (2 / n))[:, None]


def build_saya_parts(K):
    """Modelled in katana space around the sheathed blade, shifted to its own origin at the end."""
    ax, ay = (lambda l: .0885 - .0125 * np.clip(l / KL, 0, 1)), (lambda l: .0560 - .0095 * np.clip(l / KL, 0, 1)); l0, l1 = .0245, KL + .105; e = np.linspace(0, math.pi / 2, 9)
    K.add(loft(np.array([saya_ring(q, float(ax(q)), float(ay(q))) for q in np.linspace(.095, l1 - .11, 90)]), flip=True), 'urushi')
    K.add(loft(np.array([saya_ring(q, float(ax(q)) + o, float(ay(q)) + o) for q, o in ((l0 + .0002, -.0035), (l0 + .0012, -.0012), (l0 + .0040, .0004), (l0 + .0300, .0022), (l0 + .0520, .0022))]), flip=True), 'horn'); K.add(loft(np.array([saya_ring(q, float(ax(q)) + o, float(ay(q)) + o) for q, o in ((l0 + .0500, .0010), (l0 + .0520, .0045), (l0 + .0560, .0058), (l0 + .0660, .0058), (l0 + .0700, .0045), (l0 + .0725, .0)) ]), flip=True), 'gold')      # koiguchi of dark horn with a gold collar
    lip = [saya_ring(l0 + .0002, float(ax(0)) - .0035, float(ay(0)) - .0035), saya_ring(l0 + .0002, .0735, .0290), saya_ring(l0 + .0030, .0715, .0270), saya_ring(l0 + .06, .0700, .0255), saya_ring(l0 + .60, .0680, .0240)]; K.add(loft(np.array(lip), cap1=True), 'horn', (0, 0, 1))
    K.add(loft(np.array([saya_ring(l1 - .118 + q, float(ax(KL)) + o, float(ay(KL)) + o) for q, o in ((0, .0005), (.002, .0038), (.006, .0050), (.060, .0046))] + [saya_ring(l1 - .058 + .058 * math.sin(q), (float(ax(KL)) + .0046) * (1 - (1 - math.cos(q)) ** 1.15 * .97), (float(ay(KL)) + .0046) * (1 - (1 - math.cos(q)) ** 1.15 * .97)) for q in e[1:]]), cap1=True, flip=True), 'gold')      # kojiri
    def on(l, ph, off):                                                                                   # a point on the lacquer, ph = 0 edge side, 90 deg = outer face
        c, T, N = blade_frame(l); a, b = math.cos(ph), math.sin(ph); X, Y = float(ax(l)) * np.sign(a) * abs(a) ** (2 / 2.3), float(ay(l)) * np.sign(b) * abs(b) ** (2 / 2.3); n = unit(N[0] * (np.sign(a) * abs(a) ** (2 - 2 / 2.3) / float(ax(l))) + np.array([0, 1., 0]) * (np.sign(b) * abs(b) ** (2 - 2 / 2.3) / float(ay(l)))); return c[0] + N[0] * X + np.array([0, 1., 0]) * Y + n * off, n, T[0]
    k0 = .46; a = np.linspace(-.25, math.pi + .25, 26); P0, n0, t0 = on(k0, math.pi / 2, 0.); s0 = np.cross(n0, t0); K.add(sweep(np.array([P0 + s0 * .030 * math.cos(q) + n0 * (.034 * math.sin(q) - .001) for q in a]), np.broadcast_to(t0, (26, 3)), np.array([s0 * math.cos(q) + n0 * math.sin(q) for q in a]), .0200, .0078, 16, 2.8), 'horn'); [K.add(sweep(np.array([P0 + t0 * (g * .0205) + s0 * .030 * math.cos(q) + n0 * (.034 * math.sin(q) - .001) for q in a]), np.broadcast_to(t0, (26, 3)), np.array([s0 * math.cos(q) + n0 * math.sin(q) for q in a]), .0020, .0092, 10, 2.), 'gold') for g in (1, -1)]      # kurikata
    def cord(P, N, w=.0165, t=.0052, taper=None):
        P, N = np.asarray(P, float), np.asarray(N, float); T = unit(np.gradient(P, axis=0)); N = unit(N - T * (N * T).sum(1, keepdims=True)); W = np.cross(N, T); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); k = np.ones(len(P)) if taper is None else taper; m = 12; V, F = sweep(P, W, N, w * k, t * k, m, 2.8, cap0=True, cap1=True); c = np.cos(TAU * np.arange(m) / m); K.add((V, F), 'sageo', np.concatenate([np.stack([np.tile(np.sign(c) * np.abs(c) ** (2 / 2.8), len(P)), np.repeat(s, m), np.full(len(P) * m, 5.)], 1), [[0, 0, 5.]] * 2]))
    h = np.linspace(0, 1, 260); ph = math.pi / 2 + TAU * 4.0 * h; L_ = k0 + .058 + .134 * h + .0016 * np.sin(ph * 3 + 1); Q = [on(a, b, .0055 + .0012 * math.sin(b * 2.3)) for a, b in zip(L_, ph)]; cord([q[0] for q in Q], [q[1] for q in Q])      # four snug turns below the knob
    q0, n1, t1 = on(k0 + .125, math.pi / 2, .010); dn = -unit(np.array([1., 0, 0]) - t1 * t1[0]); br = lambda P, m=70: np.array([sum(math.comb(len(P) - 1, i) * (1 - u) ** (len(P) - 1 - i) * u ** i * np.asarray(P[i], float) for i in range(len(P))) for u in np.linspace(0, 1, m)])      # gravity in the worn position is -X
    a1 = q0 + n1 * .004; cord(br([P0 + n0 * .016 - t0 * .05, P0 + n0 * .016 + t0 * .03, q0 + n1 * .03 - t1 * .02, a1 + n1 * .010]), np.broadcast_to(n0, (70, 3)))
    th = np.linspace(0, TAU, 60); cord([a1 + dn * (.012 * math.cos(q)) + t1 * (.024 * math.sin(q)) + n1 * (.012 + .006 * math.sin(2 * q)) for q in th], np.broadcast_to(n1, (60, 3)), .0135, .0060)      # the knot
    for g, ln, sd in ((1, .30, 1), (-1, .24, 2)): b0 = a1 + n1 * .012; cord(br([b0, b0 + t1 * .09 * g + n1 * .05 - dn * .03, b0 + t1 * .16 * g + n1 * .045 + dn * .10, b0 + t1 * .10 * g + n1 * .03 + dn * ln, b0 + t1 * .02 * g + n1 * .02 + dn * .14, b0 + dn * .01 + n1 * .004]), np.broadcast_to(n1, (70, 3)), .0140, .0046)      # two loops
    for g, ln, wv in ((1, .62, .040), (-1, .54, -.034)):
        b0 = a1 + n1 * .008; u = np.linspace(0, 1, 90); X = b0 + dn * (ln * u)[:, None] + t1 * (g * .055 * np.sin(u * 2.2) + wv * np.sin(u * 7.5) * u)[:, None] + n1 * (.030 * np.sin(u * 2.6) + .012 * np.sin(u * 9 + g) * u)[:, None]; cord(X, np.broadcast_to(n1, (90, 3)) + t1 * (.6 * np.sin(u * 5 + g))[:, None], .0150, .0048); e1, d1 = X[-1], unit(X[-1] - X[-4])      # hanging ends with tassels
        for i in range(26): r = .0125 * math.sqrt((i + .5) / 26); a = 2.4 * i; o1, o2 = unit(np.cross(d1, n1)), n1; of = o1 * r * math.cos(a) * 1.25 + o2 * r * math.sin(a) * .7; v = np.linspace(0, 1, 7); K.add(sweep(e1 - d1 * .004 + of * .5 + d1 * (v * .085)[:, None] + of * (1.0 * v ** .6)[:, None], np.broadcast_to(o1, (7, 3)), np.broadcast_to(o2, (7, 3)), .0019 * (1 - .4 * v), .0019 * (1 - .4 * v), 5, 2., cap1=True), 'sageo', (0, 0, 6))
        K.add(sweep(e1 + d1 * np.linspace(-.012, .008, 6)[:, None], np.broadcast_to(unit(np.cross(d1, n1)), (6, 3)), np.broadcast_to(n1, (6, 3)), .0165, .0085, 16, 2.4, cap0=True, cap1=True), 'gold')


# -- jewellery materials ---------------------------------------------------------------------------------------------------------
def steel_mat():
    """Polished tamahagane: mirror-dark shinogi-ji, softly grained ji (hada), frosty hardened edge, and between them the cloudy nioi line of the hamon.
    Gunome: round lobes in uneven pairs that lean a little, foam (nie) thrown off their crests, faint legs (ashi) running to the edge."""
    m = C.Mat('kt_steel'); M = m.math; mul, add, sub_ = (lambda a, b: M('MULTIPLY', a, b)), (lambda a, b: M('ADD', a, b)), (lambda a, b: M('SUBTRACT', a, b)); val = lambda f, a, b: _rgb(m, m.mix(f, a if not isinstance(a, float) else (a,) * 3, b if not isinstance(b, float) else (b,) * 3))[0]
    l, d, zn = _xyz(m, m.attr('kt')['Vector']); hira = M('LESS_THAN', zn, .5); kis = mul(M('GREATER_THAN', zn, 1.5), M('LESS_THAN', zn, 2.5)); body = add(hira, kis); shj = mul(M('GREATER_THAN', zn, .5), M('LESS_THAN', zn, 1.5)); mune = M('GREATER_THAN', zn, 2.5); y = _xyz(m, m.coord())[1]; side = M('GREATER_THAN', y, 0.)
    n1 = _noise(m, _vec(m, mul(l, 2.3), side), 1., 1.); n2 = _noise(m, _vec(m, mul(l, 30.), mul(side, 5.)), 1., 3., .6); n3 = _noise(m, _vec(m, mul(l, 9.), mul(side, 9.)), 1., 1.); w = add(add(l, mul(side, .043)), add(mul(sub_(n1, .5), .16), mul(sub_(n3, .5), .030))); sn = M('SINE', mul(w, math.pi / .066)); s2 = M('SINE', add(mul(w, math.pi / .101), .8)); lobe = M('SQRT', add(mul(sn, sn), .10)); lob2 = M('SQRT', add(mul(s2, s2), .12)); amp = m.maprange(n3, .3, .7, .0045, .0150, True)
    h = add(add(.0165, add(mul(lobe, amp), mul(lob2, .0085))), add(mul(sub_(n1, .5), .010), mul(sub_(n2, .5), .0050))); h = val(kis, h, .0200); h = mul(h, m.maprange(l, .02, .15, .3, 1., True))
    fz = _noise(m, _vec(m, mul(l, 150.), mul(d, 300.), side), 1., 5., .70); fog = _noise(m, _vec(m, mul(l, 38.), mul(d, 90.), side), 1., 3., .6); x = add(sub_(d, h), add(mul(sub_(fz, .5), .0130), mul(sub_(fog, .5), .0080)))
    ha = mul(m.maprange(x, .0055, -.0065, 0., 1., True), body); q = M('DIVIDE', add(x, .0008), .0052); nioi = mul(M('EXPONENT', mul(mul(q, q), -1.)), body); mist = mul(mul(m.maprange(x, .034, .0, 0., 1., True), m.maprange(fog, .34, .72)), mul(body, sub_(1., ha))); ashi = mul(mul(m.maprange(_noise(m, _vec(m, mul(l, 75.), mul(d, 9.), side), 1., 2.), .50, .74), ha), m.maprange(M('DIVIDE', d, M('MAXIMUM', h, .001)), .1, .9))
    nv = m.node('TexVoronoi', Vector=_vec(m, l, d, mul(side, 2.)), Scale=560.); nie = mul(mul(M('LESS_THAN', nv['Distance'], .30), M('GREATER_THAN', _rgb(m, nv['Color'])[0], .76)), mul(m.maprange(M('ABSOLUTE', add(x, -.003)), .015, .0), body))
    wq = _noise(m, _vec(m, mul(l, 9.), mul(d, 44.), side), 1., 3., .55, None, 1.2); hd = M('PINGPONG', mul(wq, 15.), .5); hada = mul(m.maprange(hd, .05, .45, 0., 1., True), body); fine = _noise(m, _vec(m, mul(l, 60.), mul(d, 900.), side), 1., 2.)
    col = m.mix(hada, (.420, .438, .470), (.462, .480, .512)); col = m.mix(mul(mist, .50), col, (.66, .675, .70)); col = m.mix(ha, col, m.mix(ashi, (.70, .712, .728), (.82, .83, .84))); col = m.mix(mul(nioi, .85), col, (.96, .965, .975)); col = m.mix(mul(nie, .85), col, (1., 1., 1.)); col = m.mix(shj, col, (.50, .515, .54)); col = m.mix(mune, col, (.50, .515, .54))
    rg = add(.235, mul(hada, .020)); rg = add(rg, mul(mist, .10)); rg = val(ha, rg, .42); rg = add(rg, mul(nioi, .05)); rg = val(kis, rg, val(ha, .15, .33)); rg = val(shj, rg, .062); rg = val(mune, rg, .085)
    ht = add(mul(hada, .0000045), mul(fine, mul(sub_(1., shj), .000008))); m.bsdf(**{'Base Color': col, 'Metallic': 1., 'Roughness': rg, 'Normal': m.bump(ht, 1., 1.)}); m.mat.diffuse_color = (.8, .82, .86, 1); return m.mat


def gold_mat(name, col, dark, rough, marks=0.):
    """Worked gold or brass: burnished high points, patina down in the recesses, tiny tool marks."""
    m = C.Mat(name); M = m.math; P = m.coord(); pt = m.node('NewGeometry')['Pointiness']; n = _noise(m, P, 38., 3., .6); f = _noise(m, P, 420., 2.); cav = m.maprange(M('ADD', pt, M('MULTIPLY', M('SUBTRACT', n, .5), .05)), .44, .505, 0., 1., True); ht = M('ADD', M('MULTIPLY', n, .00045), M('MULTIPLY', f, .00004))
    if marks: x, y, z = _xyz(m, P); s = M('SINE', M('MULTIPLY', M('ADD', M('MULTIPLY', z, .82), M('MULTIPLY', x, .57)), marks)); on = _xyz(m, m.attr('kt')['Vector'])[2]; ht = M('ADD', ht, M('MULTIPLY', M('MULTIPLY', M('POWER', M('ABSOLUTE', s), 5.), -.00016), on))
    m.bsdf(**{'Base Color': m.mix(cav, dark, m.mix(m.maprange(n, .3, .7), col, tuple(min(1., c * 1.12) for c in col))), 'Metallic': 1., 'Roughness': M('ADD', m.maprange(cav, 0., 1., rough + .22, rough), M('MULTIPLY', f, .06)), 'Normal': m.bump(ht, 1., 1.)}); m.mat.diffuse_color = (*col, 1); return m.mat


def shakudo_mat():
    """Blue-black patinated alloy with a punched fish-roe (nanako) ground."""
    m = C.Mat('kt_shakudo'); P = m.coord(); v = m.node('TexVoronoi', dict(feature='F1'), Vector=P, Scale=165., Randomness=.28)['Distance']; h = m.maprange(v, .05, .52, 1., 0., True); m.bsdf(**{'Base Color': m.mix(h, (.010, .010, .014), (.052, .050, .070)), 'Metallic': 1., 'Roughness': m.maprange(h, 0., 1., .45, .20), 'Normal': m.bump(h, 1., .0016), 'Coat Weight': .25, 'Coat Roughness': .10}); m.mat.diffuse_color = (.05, .05, .07, 1); return m.mat


def braid_mat(name, col, hi, f=78., sheen=.35):
    """Flat silk braid from kt = (across -1..1, along cm, id): chevrons of twisted yarn with a soft sheen; id 6 = loose tassel threads."""
    m = C.Mat(name); M = m.math; mul, add, sub_ = (lambda a, b: M('MULTIPLY', a, b)), (lambda a, b: M('ADD', a, b)), (lambda a, b: M('SUBTRACT', a, b)); u, v, k = _xyz(m, m.attr('kt')['Vector']); col4 = M('PINGPONG', mul(add(u, 1.), 2.), 1.); w = add(mul(v, f), mul(col4, .95)); yarn = M('ABSOLUTE', M('SINE', mul(w, math.pi))); seam = M('ABSOLUTE', sub_(mul(col4, 2.), 1.)); h = mul(M('POWER', yarn, .55), sub_(1., mul(M('POWER', seam, 6.), .55))); fib = M('SINE', mul(add(mul(v, 3.1), mul(u, 1.6)), 420.)); tas = M('GREATER_THAN', k, 5.5); h = _rgb(m, m.mix(tas, h, (.6,) * 3))[0]
    n = _noise(m, m.coord(), 30., 2.); c = m.mix(m.maprange(h, .25, 1.), tuple(q * .22 for q in col), m.mix(m.maprange(n, .35, .7, 0., .8), col, hi)); m.bsdf(**{'Base Color': c, 'Roughness': .56, 'Normal': m.bump(add(mul(h, .0019), mul(fib, .00010)), 1., 1.), 'Sheen Weight': sheen, 'Sheen Roughness': .35, 'Sheen Tint': (*hi, 1), 'Specular IOR Level': .40}); m.mat.diffuse_color = (*col, 1); return m.mat


def same_mat():
    """Ray skin: pearly nodules, one tone per bead."""
    m = C.Mat('kt_same'); h, _, on = _xyz(m, m.attr('kt')['Vector']); m.bsdf(**{'Base Color': m.mix(on, (.34, .29, .20), m.mix(h, (.74, .69, .55), (.90, .87, .76))), 'Roughness': m.maprange(on, 0., 1., .6, .24), 'Subsurface Weight': .25, 'Subsurface Radius': (1., .8, .5), 'Subsurface Scale': .006, 'Coat Weight': .5, 'Coat Roughness': .12}); m.mat.diffuse_color = (.85, .82, .7, 1); return m.mat


def saya_mat():
    """Deep black urushi (roiro) with a breath of gold dust near both ends and faint wear."""
    m = C.Mat('kt_urushi'); M = m.math; P = m.coord(); x, y, z = _xyz(m, P); gr = m.node('TexVoronoi', Vector=_under(m, P, .004), Scale=150.); gc = _rgb(m, gr['Color']); dn = M('ADD', m.maprange(z, 2.42, 1.75, .30, 0., True), m.maprange(z, .10, .42, .12, 0., True)); f = M('MULTIPLY', M('LESS_THAN', gr['Distance'], M('MULTIPLY_ADD', gc[1], .16, .26)), M('LESS_THAN', gc[0], dn)); scr = _rgb(m, m.node('TexImage', dict(image=_wear_image()), Vector=_vec(m, M('MULTIPLY', z, .55), M('MULTIPLY', M('ARCTAN2', y, x), .07)))[0]); ht = M('ADD', M('MULTIPLY', _noise(m, P, 9., 1.), .0010), M('MULTIPLY', scr[1], -.00006)); cn = m.bump(ht, 1., 1.)
    bn = m.vmath('NORMALIZE', m.vmath('ADD', cn, m.vmath('SCALE', m.vmath('SUBTRACT', gr['Color'], (.5, .5, .5)), M('MULTIPLY', f, .9)))); m.bsdf(**{'Base Color': m.mix(f, BLACK, m.mix(gc[2], (.60, .28, .05), (.92, .60, .20))), 'Metallic': f, 'Roughness': .28, 'Normal': bn, 'Coat Weight': 1., 'Coat IOR': 1.54, 'Coat Roughness': M('ADD', .032, M('MULTIPLY', scr[1], .10)), 'Coat Normal': cn}); m.mat.diffuse_color = (.01, .01, .012, 1); return m.mat


def katana_mats():
    return dict(steel=steel_mat(), habaki=gold_mat('kt_brass', (.83, .60, .27), (.30, .17, .055), .19, 1150.), gold=gold_mat('kt_gold', (.93, .60, .20), (.26, .115, .028), .17), shakudo=shakudo_mat(), ito=braid_mat('kt_ito', (.013, .016, .036), (.055, .066, .13), 70.), same=same_mat(), horn=C.simple_mat('kt_horn', (.010, .008, .008), .16, **{'Coat Weight': .6, 'Coat Roughness': .05}), urushi=saya_mat(), enamel=C.simple_mat('kt_enamel', (.62, .085, .070), .12, **{'Coat Weight': 1., 'Coat Roughness': .03, 'Subsurface Weight': .1, 'Subsurface Scale': .004}), sageo=braid_mat('kt_sageo', (.52, .034, .012), (.90, .16, .07), 62., .5))


def build_katana():
    C.reset(); co = C.coll('KATANA_SET'); mats = katana_mats(); K = Kit({k: mats[k] for k in ('steel', 'habaki', 'gold', 'shakudo', 'ito', 'same', 'enamel')}); [K.add(VF, 'steel', kt) for VF, kt in blade_parts()]; build_habaki(K); build_guard(K); build_handle(K); a = K.object('KATANA', co); S_ = Kit({k: mats[k] for k in ('urushi', 'horn', 'gold', 'sageo')}); build_saya_parts(S_); b = S_.object('SAYA', co, (0, 0, -SAYA_Z))
    for o in (a, b): print('[katana]', o.name, len(o.data.polygons), 'faces', [tuple(round(q, 3) for q in o.bound_box[i]) for i in (0, 6)])
    C.save_asset('katana', co)


def arc_draw(frog, pull=.95, reach=1.18, home_in=12):
    """Make the rig's `sheathed` / `draw` channels behave like a real draw. Called by equip(); works before or after bake (a finished bake is corrected in place, only the frames and bones that change).
    1. The sword slides along the curve of its scabbard. The rig itself uses a straight line, and a curved blade then comes out through the wood by .7 mm.
    2. Sayabiki: the blade (2.45) is longer than his stretched arm (1.7), so on a plain draw the handle leaves his fist by up to 1.2 cm. As soon as the right arm is stretched beyond `reach` times
       its length, the left hand (gripSaya) draws the scabbard back through the belt along its own curve, up to `pull` cm, and the right shoulder comes forward with it; once the blade is out the
       scabbard glides home in `home_in` frames. pull=0 turns this off."""
    from kaeru import rig as R
    sv = frog.solver
    if not hasattr(sv, 'solve_straight'): sv.solve_straight = sv.solve
    straight, K, home = sv.solve_straight, sv.K, sv.rest['saya'].copy(); arm = K['uparm'] + K['loarm']; grip = np.array([-K['palm'], -.13, R.SWORD['gripR']])   # the wrist, seen from the sword
    S0 = np.eye(4); S0[2, 3] = SAYA_Z; i0 = np.linalg.inv(sheath_pose(np.eye(4), 0.)); back = lambda b: np.linalg.inv(S0) @ i0 @ sheath_pose(np.eye(4), -b / KL) @ S0    # b cm deeper along the curve, in scabbard space

    def once(P, b):
        """Solve with the scabbard b cm back and the right shoulder forward in proportion -> result, how much the arm is over its comfortable reach (cm)."""
        d, w = float(P['draw']), float(P['sheathed']); Q0 = {**P, 'shR': np.asarray(P['shR'], float) - [0, .38 * min(1., b / max(pull, 1e-6)), 0]}; sv.rest['saya'] = home @ back(b)
        try:
            x = straight(Q0); M = x['M']; Rr = M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0); T = sheath_pose(x['G']['saya'], d); p, Q = T[:3, 3], T[:3, :3]
            if w < 1: y = straight({**Q0, 'sheathed': 0.})['sword']; p = A.lerp(R.ap(R.inv4(M), y[:3, 3]), p, w); Q = R.slerp_R(Rr.T @ y[:3, :3], Q, w)
            x = straight({**Q0, 'sheathed': 0., 'sw_w': 1., 'sw_wpos': R.ap(M, p), 'sw_wdir': Rr @ Q[:, 2], 'sw_wedge': Rr @ Q[:, 0]})
        finally: sv.rest['saya'] = home
        x['S']['saya'] = x['G']['saya'] @ R.inv4(home); x['pose'] = P; x['pull'] = b; return x, np.linalg.norm(p + Q @ grip - x['G']['uparm.R'][:3, 3]) - reach * arm

    def solve(pose):
        x = straight(pose); P = x['pose']
        if P['draw'] <= 0 or P['sheathed'] <= 0: return x
        hold = pull * min(1., 4. * float(P['gripSaya'])) * min(1., float(P['gripR'])); x, e = once(P, 0.); D = .15
        s = 0. if e <= -D else e if e >= D else (e + D) ** 2 / (4 * D)                                                                       # how much to take back: starts softly, no pop
        if hold <= 0 or s <= 0: return x
        goal, b = e - s, min(hold, s / 1.35)
        for _ in range(5):
            x, e = once(P, b); nb = min(hold, max(0., b + (e - goal) / 1.35))
            if abs(nb - b) < .002: return x
            b = nb
        return once(P, b)[0]

    def settle():
        o = frog.out; n = len(o['M']); on = [i for i in range(n) if o['raw'][i]['pose']['draw'] > 0 and o['raw'][i]['pose']['sheathed'] > 0]
        if not on: return
        fr = list(range(frog.f0, frog.f0 + n)); bones = ['saya'] + [b + t for t in 'LR' for b in ('uparm.', 'loarm.', 'hand.', 'fing1.', 'fing2.', 'thumb.')]; b = np.zeros(n)
        for i in on:
            x = o['raw'][i] = sv.solve(o['raw'][i]['pose']); o['sword'][i] = x['sword']; b[i] = x.get('pull', 0.)
            for k in bones: o['S'][k][i] = x['S'][k]
        for i in on:                                                                                                                         # the blade is out: glide home
            for k in range(1, home_in + 1):
                if i + k >= n or i + 1 in on: break
                if b[i] > 0: u = k / (home_in + 1.); b[i + k] = b[i] * (1 - u * u * (3 - 2 * u)); o['S']['saya'][i + k] = o['raw'][i + k]['SH']['hips'] @ home @ back(b[i + k]) @ R.inv4(home)
        C.bake_matrix(frog.sword, fr, o['sword'])
        for k in bones:
            if k in frog.arm.pose.bones: B = np.array(frog.arm.data.bones[k].matrix_local); C.bake_bone(frog.arm, k, fr, R.inv4(B) @ o['S'][k] @ B)
    sv.solve = solve
    if not hasattr(frog, 'bake_plain') and hasattr(frog, 'bake'):
        frog.bake_plain = frog.bake
        def bake(*a, **k): o = frog.bake_plain(*a, **k); frog.settle_saya(); return o
        frog.bake = bake
    frog.settle_saya = settle
    if frog.out is not None: settle()
    return frog


def equip(frog, sword=True, saya=True):
    """Give a loaded frog (rig.FrogRig) this katana and scabbard in place of its own. Call right after S.frog(...) or FrogRig.load(); baked motion stays valid, before or after bake.
    The sword keeps the frog's own object (frog.sword), only its mesh changes; the scabbard is bound rigidly to the 'saya' bone and the frog's old SAYA is hidden. Drawing and sheathing then follow
    the curve of the blade (arc_draw). Returns (sword object, saya object)."""
    if getattr(frog, 'gear', None): return frog.gear                    # S.frog() has done it already
    have = {o.name for o in bpy.data.objects}; co = C.load_asset('katana'); new = [o for o in co.all_objects if o.name not in have]; K = next(o for o in new if o.name.startswith('KATANA')); Y = next(o for o in new if o.name.startswith('SAYA')); old = [o for o in frog.arm.children_recursive if 'saya' in o.name.lower()]; kids = list(frog.sword.children_recursive)
    if sword:
        for m in list(frog.sword.modifiers): frog.sword.modifiers.remove(m)
        frog.sword.data = K.data
        for o in kids: o.hide_render = o.hide_viewport = True
        bpy.data.objects.remove(K)
    if saya:
        for o in old: o.hide_render = o.hide_viewport = True
        Y.data.transform(Matrix(np.asarray(frog.solver.rest['saya'], float).tolist())); Y.name = 'SAYA_props'; frog.bind(Y, frog.arm, 'saya')
    else: bpy.data.objects.remove(Y); Y = None
    if sword and saya: arc_draw(frog)
    frog.gear = (frog.sword, Y); return frog.gear


# =============================================================================================================================
# 6c. FORK.  Origin between the tine tips, +Z up the handle, concave face to -Y (tines curve towards -Y, so with roll 0 it reaches for the lens).
#     One implicit surface: polygonised, pulled onto the exact zero set, shaded with the exact gradient, so the mirror has no ripples.
# =============================================================================================================================
FORK_L, FORK_ZC, FORK_G = 23.7, 4.9, .17


def spline1(x, y):
    """Natural cubic spline through the knots, clamped outside."""
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x); h = np.diff(x); A_ = np.eye(n); b = np.zeros(n)
    for i in range(1, n - 1): A_[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]; b[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    m = np.linalg.solve(A_, b)
    def f(q): q = np.clip(q, x[0], x[-1]); i = np.clip(np.searchsorted(x, q, 'right') - 1, 0, n - 2); a, c, k = x[i + 1] - q, q - x[i], h[i]; return (m[i] * a ** 3 + m[i + 1] * c ** 3) / (6 * k) + (y[i] / k - m[i] * k / 6) * a + (y[i + 1] / k - m[i + 1] * k / 6) * c
    return f


FK_W = spline1((4.9, 5.6, 6.5, 7.3, 8., 8.7, 9.5, 10.5, 12., 15., 18., 20.5, 22.2, 22.8), (1.27, 1.288, 1.235, 1.04, .72, .45, .315, .262, .272, .352, .47, .582, .64, .645)); FK_TW = spline1((0, .5, 1.5, 3., 4.9), (.098, .122, .150, .173, .190))
FK_T = spline1((0, 1., 3., 4.9, 6.5, 8., 9.5, 11., 13., 17., 21., 23.7), (.070, .098, .122, .130, .120, .150, .205, .200, .160, .125, .105, .085)); FK_Y = spline1((0, 1.2, 2.6, 4.2, 5.6, 7., 8.3, 9.6, 11., 13.5, 16.5, 19.5, 22., 23.7), (0, .30, .55, .70, .70, .52, .20, -.14, -.40, -.66, -.74, -.58, -.28, -.02)); FK_C = spline1((0, 3., 5.5, 7., 8.8), (0, .035, .062, .050, 0))


def fork_d2(x, z):
    """Signed distance (cm) to the outline seen from the front, and the width of the rounded edge there."""
    ax = np.abs(x); k = 1 - .045 * np.clip(1 - z / FORK_ZC, 0, 1) ** 2; xi = np.where(ax < .72 * k, .36, 1.08) * k; wt = FK_TW(z); rt = float(FK_TW(0.)); tine = np.where(z < rt, np.hypot(ax - xi, z - rt) - rt, np.abs(ax - xi) - wt)
    slot = FORK_G - np.minimum(np.hypot(ax, z - FORK_ZC), np.hypot(ax - .72, z - FORK_ZC)); ze = 22.6; a, b = .645, FORK_L - ze; out = np.where(z < ze, ax - FK_W(z), (np.sqrt((ax / a) ** 2 + (np.maximum(z - ze, 0) / b) ** 2) - 1) * a); w = np.where(z < FORK_ZC, wt, np.minimum(.19 + .13 * ss(z, FORK_ZC, 6.4), FK_W(z)))
    return np.where(z < FORK_ZC, tine, np.maximum(slot, out)), w


def fork_f(P, p=2.2):
    """Implicit surface: 0 on the steel, < 0 inside, roughly in cm."""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]; d, e = fork_d2(x, z); t = FK_T(z); yy = y - FK_Y(z) + FK_C(z) * x * x; return ((np.maximum(0., 1 + d / e) ** p + (np.abs(yy) / t) ** p) ** (1 / p) - 1) * np.minimum(e, t)


def fork_grad(P, h=2e-4): return np.stack([(fork_f(P + e) - fork_f(P - e)) / (2 * h) for e in np.eye(3) * h], -1)


def fork_engraving(W=640, H=2048):
    """Two distance fields (front, back) of the engraved lines over x -1.4..1.4, z 4..24: a double border on the handle, a crown over crossed cutlery, scrolls on the shoulders, punches on the back."""
    X, Z = np.meshgrid((np.arange(W) + .5) / W * 2.8 - 1.4, 4. + (np.arange(H) + .5) / H * 20.); D = [np.full((H, W), 1., np.float32) for _ in (0, 1)]; d2, _ = fork_d2(X, Z)
    def line(P, w=.012, side=0, both=True):
        P = np.asarray(P, float); w = np.broadcast_to(w, len(P)).astype(float)
        for g in ((1, -1) if both else (1,)):
            Q = P * [g, 1]; lo, hi = Q.min(0) - .12, Q.max(0) + .12; j0, j1 = np.clip(((lo[0] + 1.4) / 2.8 * W, (hi[0] + 1.4) / 2.8 * W + 1), 0, W).astype(int); i0, i1 = np.clip(((lo[1] - 4) / 20 * H, (hi[1] - 4) / 20 * H + 1), 0, H).astype(int); x, z = X[i0:i1, j0:j1], Z[i0:i1, j0:j1]; b = np.full(x.shape, 9.)
            for a, c, wa, wc in zip(Q[:-1], Q[1:], w[:-1], w[1:]): e = c - a; h = np.clip(((x - a[0]) * e[0] + (z - a[1]) * e[1]) / (e @ e + 1e-12), 0, 1); b = np.minimum(b, np.hypot(x - a[0] - e[0] * h, z - a[1] - e[1] * h) - (wa + (wc - wa) * h))
            D[side][i0:i1, j0:j1] = np.minimum(D[side][i0:i1, j0:j1], b)
    line0 = line; line = lambda P, w=.012, side=0, both=True: line0(P, np.asarray(w, float) * (1. if side else .52), side, both); swell = lambda n, a=.004, b=.015: a + (b - a) * np.sin(np.linspace(0, math.pi, n)) ** .8
    def scroll(c, r, a0, turns, g, tail=None, w=.014): t = np.linspace(0, 1, 46); a = a0 + g * TAU * turns * t; R_ = r * (1 - .86 * t); P = np.array(c) + np.stack([R_ * np.cos(a), R_ * np.sin(a)], 1); P = P if tail is None else np.concatenate([bez(np.array([tail[0], tail[1], P[0] + (P[0] - P[1]) * 5, P[0]], float), 24)[:-1], P]); line(P, swell(len(P), .004, w))
    fade = ss(Z, 11.6, 13.2); D[0] = np.minimum(D[0], np.where(Z > 11.4, np.maximum(np.abs(d2 + .105) - .0115 * fade, (11.6 - Z) * .5), 1.)); D[0] = np.minimum(D[0], np.where(Z > 12.4, np.maximum(np.abs(d2 + .150) - .0055, (12.8 - Z) * .5), 1.))
    def crest(c, s):                                                                                      # crown over crossed fork and knife
        q = lambda *p: np.array(p, float) * s + c; line(q((-.20, .26), (.20, .26)), .012 * s ** .5, both=False); line(q((-.20, .31), (.20, .31)), .007, both=False); line(q((-.20, .31), (-.27, .56), (-.13, .42), (-.09, .64), (0, .45), (.09, .64), (.13, .42), (.27, .56), (.20, .31)), .009, both=False); [line(q((x, z), (x + .001, z)), .020, both=False) for x, z in ((-.27, .59), (-.09, .67), (.09, .67), (.27, .59))]
        line(q((-.30, -.52), (.17, .12)), .017, both=False); [line(q((.17, .12), (.17 + a, .12 + b), (.25 + a, .23 + b)), .008, both=False) for a, b in ((-.035, .035), (0, 0), (.035, -.035))]; line(q((.30, -.52), (.02, -.14)), .017, both=False); u = np.linspace(0, 1, 16)[:, None]; line(np.array([[.02, -.14]]) * s * (1 - u) + np.array([[-.27, .24]]) * s * u + np.array([[-.05, -.045]]) * s * np.sin(u * math.pi) + c, swell(16, .010, .026), both=False)
    crest(np.array([0, 6.25]), .92); crest(np.array([0, 21.45]), .72)
    scroll((.72, 6.05), .20, -2.2, 1.35, 1, ((.10, 5.52), (.40, 5.50))); scroll((.60, 6.72), .15, 2.6, 1.2, -1, ((.30, 5.75), (.42, 6.35))); scroll((.30, 7.52), .11, -1.8, 1.2, 1, ((.05, 7.05), (.18, 7.15))); [line(bez(np.array([a, b, c, d], float), 18), swell(18, .003, .011)) for a, b, c, d in (((.92, 6.02), (1.02, 6.2), (1.0, 6.45), (.90, 6.60)), ((.44, 5.55), (.62, 5.44), (.84, 5.50), (.98, 5.66)), ((.14, 7.62), (.18, 7.95), (.10, 8.2), (.02, 8.45)), ((.20, 5.62), (.24, 5.80), (.20, 5.95), (.12, 6.02)))]
    scroll((.30, 20.35), .11, 1.6, 1.2, 1, ((.02, 19.55), (.12, 19.95))); scroll((.18, 19.25), .075, 1.4, 1.1, 1, ((.0, 18.7), (.06, 18.95)))
    for i, z in enumerate((14.0, 14.42, 14.84, 15.26)):                                                       # punches: K, frog's leg, crown, 07
        b = np.maximum(np.abs(X) - .13, np.abs(Z - z) - .13) + .03; D[1] = np.minimum(D[1], np.abs(np.where(b > 0, b, b)) - .006); g = {0: [((-.05, -.08), (-.05, .08)), ((.06, .08), (-.04, .0), (.06, -.08))], 1: [((-.05, .08), (.0, .02), (-.05, -.03), (.04, -.08)), ((.04, -.08), (.075, -.05)), ((.04, -.08), (.08, -.085))], 2: [((-.07, -.05), (.07, -.05), (.08, .06), (.03, .0), (0, .07), (-.03, .0), (-.08, .06), (-.07, -.05))], 3: [((-.07, .07), (-.02, .07), (-.02, -.07), (-.07, -.07), (-.07, .07)), ((.02, .07), (.07, .07), (.035, -.07))]}[i]
        for q in g: line(np.array(q) + [0, z], .010, 1, both=False)
    return D


def fork_mat():
    """Mirror-polished steel: hairline scratches, fingerprints that only show in the reflections, blackened engraving."""
    m = C.Mat('fk_steel'); M = m.math; mul, add, sub_ = (lambda a, b: M('MULTIPLY', a, b)), (lambda a, b: M('ADD', a, b)), (lambda a, b: M('SUBTRACT', a, b)); P = m.coord(); x, y, z = _xyz(m, P); ny = m.attr('side')['Fac']; D = fork_engraving(); H, W = D[0].shape; a = np.ones((H, W, 4), np.float32); a[..., 0], a[..., 1] = (np.clip(d[::-1] / .10 + .5, 0, 1) for d in D); a[..., 2] = 0; im = C.np_image('fork_engraving', a, 'Non-Color'); en = _rgb(m, m.node('TexImage', dict(image=im, extension='EXTEND', interpolation='Cubic'), Vector=_vec(m, M('MULTIPLY_ADD', x, 1 / 2.8, .5), M('DIVIDE', sub_(z, 4.), 20.)))[0]); back = M('GREATER_THAN', ny, .5); e = mul(sub_(_rgb(m, m.mix(back, m.node('CombineColor', Red=en[0])[0], m.node('CombineColor', Red=en[1])[0]))[0], .5), .10); cut = m.maprange(e, .003, -.0035, 0., 1., True)
    w = lambda ox, oz, k: _rgb(m, m.node('TexImage', dict(image=_wear_image()), Vector=_vec(m, M('MULTIPLY_ADD', x, k / WEAR_CM, ox), add(M('MULTIPLY_ADD', z, k / WEAR_CM, oz), mul(back, .37))))[0]); pr, sc, sm = w(.13, .21, 1.); _, sc2, _ = w(.57, .68, 1.9); n = _noise(m, P, .55, 1.); pz = m.maprange(n, .42, .66)
    ht = add(add(mul(sc, -.000035), mul(sc2, -.00002)), add(mul(cut, -.0014), mul(m.maprange(e, .008, .0, 0., 1., True), .0001))); rg = add(add(.030, mul(mul(pr, pz), .125)), add(mul(sm, .035), mul(add(sc, sc2), .03))); rg = add(rg, mul(cut, .25)); m.bsdf(**{'Base Color': m.mix(cut, m.mix(mul(mul(pr, pz), .5), (.690, .692, .690), (.62, .625, .63)), (.10, .10, .11)), 'Metallic': 1., 'Roughness': rg, 'Normal': m.bump(ht, 1., 1.)}); m.mat.diffuse_color = (.8, .82, .85, 1); return m.mat


def build_fork(voxel=.036):
    C.reset(); co = C.coll('FORK_SET'); V, F = C.sdf_mesh(lambda P: fork_f(P.astype(np.float64)), (-1.45, -1.10, -.12), (1.45, .98, FORK_L + .15), voxel)
    for _ in range(6): g = fork_grad(V); V = V - g * (fork_f(V) / (np.einsum('ij,ij->i', g, g) + 1e-9))[:, None].clip(-.03, .03)
    N = unit(fork_grad(V)); q = V[F]; fn = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]); F = F if (fn * N[F].mean(1)).sum() > 0 else F[:, ::-1]; ob = C.mesh_obj('FORK', V, F, co, fork_mat(), True, None, {'side': (N[:, 1] > 0).astype(np.float32)}); ob.data.normals_split_custom_set_from_vertices(N.tolist()); print('[fork]', len(V), 'verts', len(F), 'quads, residual', float(np.abs(fork_f(V)).max())); C.save_asset('fork', co)


# =============================================================================================================================
# 7. RIGID BODIES: a tiny deterministic impulse solver for severed sticks (numpy + plain floats, runs in a second or two)
# =============================================================================================================================
def _seg_near(a0, a1, b0, b1):
    """Closest points of two segments: parameters (s, t)."""
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0; a, e, f = d1 @ d1, d2 @ d2, d2 @ r; c, b = d1 @ r, d1 @ d2; den = a * e - b * b; s_ = min(1., max(0., (b * f - c * e) / den)) if den > 1e-9 else .5; t = (b * s_ + f) / e
    if t < 0: t = 0.; s_ = min(1., max(0., -c / a))
    elif t > 1: t = 1.; s_ = min(1., max(0., (b - c) / a))
    return s_, t


def bowl_polygon():
    """Closed (r, z) outline of the bowl wall for collisions; uses the real profile from ramen.py when it is there."""
    try:
        from kaeru.ramen import bowl_profile
        P = np.asarray(bowl_profile()[0], float)
        if len(P) > 8 and P[:, 0].max() < 12: return P
    except Exception: pass
    lip = [(10.3 + .26 * math.cos(t), 7.94 + .26 * math.sin(t)) for t in np.linspace(-.3, math.pi + .3, 9)]; return np.array([(0, .9), (4, 1.), (4.2, 0), (4.6, 0), (4.8, 1.1), (8.2, 3.2), (9.9, 6.2)] + lip + [(9.4, 6.4), (7.6, 3.6), (4, 1.6), (0, 1.4)])


class Env:
    """Counter top (z = 0), the bowl as a precomputed (r, z) distance grid, and the noodle nest as a soft, clinging heap."""
    H = .05
    def __init__(o, bowl=True, nest=True):
        o.bowl = bowl; o.nest = None
        if bowl:
            a = bowl_polygon(); b = np.roll(a, -1, 0); ab = b - a; ll = (ab * ab).sum(1) + 1e-12; r, z = np.arange(-2, 236) * o.H, np.arange(-6, 190) * o.H; Q = np.stack(np.meshgrid(r, z, indexing='ij'), -1).reshape(-1, 2); best = np.full(len(Q), 1e9); wn = np.zeros(len(Q))
            for k in range(len(a)):
                w = Q - a[k]; h = np.clip((w @ ab[k]) / ll[k], 0, 1); e = w - ab[k] * h[:, None]; best = np.minimum(best, (e * e).sum(1)); up, dn = (a[k, 1] <= Q[:, 1]) & (b[k, 1] > Q[:, 1]), (a[k, 1] > Q[:, 1]) & (b[k, 1] <= Q[:, 1]); c = ab[k, 0] * w[:, 1] - ab[k, 1] * w[:, 0]; wn += (up & (c > 0)) * 1. - (dn & (c < 0)) * 1.
            o.D = (np.sqrt(best) * np.where(wn != 0, -1, 1)).reshape(len(r), len(z)); o.Gr, o.Gz = np.gradient(o.D, o.H)
        if nest and bowl:
            o.nest = lambda x, y: 6.55 + 1.1 * np.exp(-((x / 3.6) ** 2 + ((y - 1.4) / 3.2) ** 2)) - 3.2 * ss(-y, .2, 2.4) - 2. * ss(np.hypot(x, y), 7.2, 9.2)
            try:
                from kaeru.ramen import nest_height
                q = np.asarray(nest_height(np.array([0., 1.]), np.array([1., -5.])), float)
                if q.shape == (2,) and 5. < q[0] < 9.5: g = np.linspace(-9.5, 9.5, 78); X, Y = np.meshgrid(g, g, indexing='ij'); H_ = np.asarray(nest_height(X.ravel(), Y.ravel()), float).reshape(X.shape); o.nest = lambda x, y: H_[np.clip(np.round((x + 9.5) / 19 * 77).astype(int), 0, 77), np.clip(np.round((y + 9.5) / 19 * 77).astype(int), 0, 77)] - .25
            except Exception: pass

    def __call__(o, P):
        """Signed distance (n,) and outward normal (n,3) of the hard surfaces."""
        d = P[:, 2].copy(); n = np.zeros_like(P); n[:, 2] = 1.
        if o.bowl:
            r = np.hypot(P[:, 0], P[:, 1]); m = np.flatnonzero((r < 11.6) & (P[:, 2] < 9.3) & (P[:, 2] > -.25))
            if len(m):
                a, b = r[m] / o.H + 2, P[m, 2] / o.H + 6; i, j = a.astype(int), b.astype(int); u, v = a - i, b - j; f = lambda G: (G[i, j] * (1 - v) + G[i, j + 1] * v) * (1 - u) + (G[i + 1, j] * (1 - v) + G[i + 1, j + 1] * v) * u; D = f(o.D); k = D < d[m]
                if k.any(): gr, gz = f(o.Gr)[k], f(o.Gz)[k]; l = np.hypot(gr, gz) + 1e-9; q = m[k]; e = P[q, :2] / (r[q, None] + 1e-9); d[q] = D[k]; n[q] = np.stack([e[:, 0] * gr / l, e[:, 1] * gr / l, gz / l], 1)
        return d, n


class Piece:
    """One severed length of stick between axial positions s0..s1 (stick space, unscaled), with mass properties and surface contact points."""
    def __init__(o, name, s0, s1, nrm, part, scale=1., rho=.75):
        o.name, o.part, o.scale = name, part, scale; k = max(8, int((s1 - s0) / .30)); st = np.linspace(s0, s1, k); th = np.arange(8) * TAU / 8 + TAU / 16; pts = []
        for i, z in enumerate(st): pts.append(np.stack([stick_sec(th, z) * np.cos(th), stick_sec(th, z) * np.sin(th), np.full(8, z)], 1))
        cut = _cut_s(th, s1 if part == 'lo' else s0, nrm); r = stick_sec(th, cut); pts[-1 if part == 'lo' else 0] = np.stack([r * np.cos(th), r * np.sin(th), cut], 1)
        if part == 'lo': pts[0] = np.concatenate([pts[0] * [.72, .72, 0] + [0, 0, .06], [[0, 0, 0.]]])
        o.loc = np.concatenate(pts); o.bin = np.clip((o.loc[:, 2] - s0) / (s1 - s0) * (10 if s1 - s0 > 14 else 5), 0, None).astype(int); z = np.linspace(s0, s1, 60); q = np.linspace(-.65, .65, 9); X, Y, Z = np.meshgrid(q, q, z, indexing='ij'); X, Y = X * stick_h(Z) * 1.5, Y * stick_h(Z) * 1.5; ins = np.hypot(X, Y) < stick_sec(np.arctan2(Y, X), Z); W = (stick_h(Z) ** 2)[ins]; G = np.stack([X[ins], Y[ins], Z[ins]], 1); o.com = (G * W[:, None]).sum(0) / W.sum(); G = (G - o.com) * scale
        o.m = 1.; I = ((G * G).sum(1)[:, None, None] * np.eye(3) - G[:, :, None] * G[:, None, :]); o.I = (I * W[:, None, None]).sum(0) / W.sum(); o.Ii = np.linalg.inv(o.I); o.loc = (o.loc - o.com) * scale; o.s0, o.s1 = s0, s1; o.ends = np.array([[0, 0, s0 + float(stick_h(s0))], [0, 0, s1 - float(stick_h(s1))]]); o.ends = (o.ends - o.com) * scale; o.h0, o.h1 = float(stick_h(s0)) * scale, float(stick_h(s1)) * scale
        o.v = np.zeros(3); o.w = np.zeros(3); o.on = o.wet = False; o.wt = (1. if part == 'hi' else .8) * 88 / len(o.loc); o.rho, o.still, o.last = rho, 0, -9.; o.reach = float(np.abs(o.ends[:, 2]).max()) + .8 * scale

    def place(o, M): R = M[:3, :3] / np.cbrt(np.linalg.det(M[:3, :3])); o.R = R.copy(); o.x = M[:3, 3] + R @ (o.com * o.scale)
    def matrix(o): M = np.eye(4); M[:3, :3] = o.R * o.scale; M[:3, 3] = o.x - o.R @ (o.com * o.scale); return M


def rigid_step(B, env, dt, g, mu, rest, broth, hits, tnow):
    """One substep for the active pieces B: gravity, broth and noodles, then contacts with the world and each other (projected Gauss-Seidel on impulses)."""
    Rw, own = [], []; NB = len(B); W = [o.R @ o.Ii @ o.R.T for o in B]; touch = [False] * NB
    def rows(i, j, ra, rb, n, pen, what):
        vr = B[i].v + np.cross(B[i].w, ra); vr = vr - B[j].v - np.cross(B[j].w, rb) if j >= 0 else vr; vn = float(vr @ n); hit = vn < -9.; tgt = -(rest if hit else 0.) * vn if pen < .002 and hit else max(-(rest if hit else 0.) * vn, min(9., .25 * max(0., pen - .002) / dt)); touch[i] = True
        if j >= 0: touch[j] = True
        if vn < -14. and tnow - B[i].last > .05: B[i].last = tnow; hits.append((tnow, B[i].name, round(-vn, 1), tuple(round(float(q), 2) for q in B[i].x + ra), what))
        t1 = vr - n * vn; l = float(np.linalg.norm(t1)); t1 = t1 / l if l > 1e-3 else unit(np.cross(n, [.3, .5, .81])); base = len(Rw)
        for q, tg, kind in ((n, tgt, -1), (t1, 0., base), (np.cross(n, t1), 0., base)):
            ca = np.cross(ra, q); wa = W[i] @ ca; K = 1. + float(ca @ wa); cb = wb = (0., 0., 0.)
            if j >= 0: cb = np.cross(rb, q); wb = W[j] @ cb; K += 1. + float(cb @ wb); cb, wb = cb.tolist(), wb.tolist()
            Rw.append([i, j, q.tolist(), ca.tolist(), wa.tolist(), cb, wb, 1. / K, tg, kind, 0.])
    for i, o in enumerate(B):
        o.v[2] -= g * dt; P = o.x + o.loc @ o.R.T; low = P[:, 2] < 9.2
        if broth is not None and low.any():
            z0, r0, drag = broth; r2 = P[:, 0] ** 2 + P[:, 1] ** 2; inside = low & (r2 < r0 * r0); q = inside & (P[:, 2] < z0); F = np.zeros_like(P); V = o.v + np.cross(np.broadcast_to(o.w, P.shape), P - o.x)
            if q.any():
                wet = np.clip((z0 - P[q, 2]) / .4, 0, 1)[:, None]; F[q] -= V[q] * drag * wet; F[q, 2] += (g / o.rho * wet)[:, 0]
                if not o.wet: o.wet = True; hits.append((tnow, o.name, round(float(np.linalg.norm(o.v)), 1), tuple(round(float(c), 2) for c in P[q].mean(0)), 'broth'))
            if env.nest is not None and inside.any(): dep = np.where(inside, env.nest(P[:, 0], P[:, 1]) - P[:, 2], 0.); k = dep > 0; e = np.minimum(dep[k], 2.5)[:, None]; F[k] -= V[k] * (26. + 30. * e); F[k, 2] += (780. * e)[:, 0]
            if F.any(): F = F / len(P); o.v = o.v + F.sum(0) * dt; o.w = o.w + W[i] @ np.cross(P - o.x, F).sum(0) * dt
        d, n = env(P); k = np.flatnonzero(d < .45)
        if len(k):
            vn = ((o.v + np.cross(np.broadcast_to(o.w, (len(k), 3)), P[k] - o.x)) * n[k]).sum(1); e = d[k] + np.minimum(vn, 0) * dt; q = e < .001; k, e = k[q], e[q]; b = o.bin[k]; g_ = np.lexsort((e, b)); k, b = k[g_], b[g_]; k = k[np.concatenate([[True], b[1:] != b[:-1]])] if len(k) else k; k = k[np.argsort(d[k])[:7]]
        for c in k: ra = P[c] - o.x; rows(i, -1, ra, None, n[c], -float(d[c]), 'counter' if P[c, 2] < .3 and n[c, 2] > .99 else 'bowl')
    for i in range(NB):
        for j in range(i + 1, NB):
            a, b = B[i], B[j]
            if np.linalg.norm(a.x - b.x) > a.reach + b.reach: continue
            Pa, Pb = a.x + a.ends @ a.R.T, b.x + b.ends @ b.R.T; u, t = _seg_near(Pa[0], Pa[1], Pb[0], Pb[1]); cand = [(u, t)]; eb = Pb[1] - Pb[0]
            for q in (max(0., u - .25), min(1., u + .25)): cand.append((q, min(1., max(0., float((Pa[0] + (Pa[1] - Pa[0]) * q - Pb[0]) @ eb / (eb @ eb))))))
            for u, t in cand:
                pa, pb = Pa[0] + (Pa[1] - Pa[0]) * u, Pb[0] + eb * t; e = pa - pb; l = float(np.linalg.norm(e)); rb = b.h0 + (b.h1 - b.h0) * t; pen = a.h0 + (a.h1 - a.h0) * u + rb - l
                if pen > -.003 and l > 1e-6: c = pb + e / l * (rb - pen * .5); rows(i, j, c - a.x, c - b.x, e / l, pen, 'stick')
    if Rw:
        v = [o.v.tolist() + o.w.tolist() for o in B]
        for _ in range(8):
            for R_ in Rw:
                i, j, q, ca, wa, cb, wb, Ki, tg, kind, lam = R_; a = v[i]; vn = a[0] * q[0] + a[1] * q[1] + a[2] * q[2] + a[3] * ca[0] + a[4] * ca[1] + a[5] * ca[2]
                if j >= 0: b = v[j]; vn -= b[0] * q[0] + b[1] * q[1] + b[2] * q[2] + b[3] * cb[0] + b[4] * cb[1] + b[5] * cb[2]
                new = lam + (tg - vn) * Ki
                if kind < 0: new = new if new > 0. else 0.
                else: m = mu * Rw[kind][10]; new = m if new > m else (-m if new < -m else new)
                dl = new - lam; R_[10] = new
                if dl:
                    a[0] += q[0] * dl; a[1] += q[1] * dl; a[2] += q[2] * dl; a[3] += wa[0] * dl; a[4] += wa[1] * dl; a[5] += wa[2] * dl
                    if j >= 0: b[0] -= q[0] * dl; b[1] -= q[1] * dl; b[2] -= q[2] * dl; b[3] -= wb[0] * dl; b[4] -= wb[1] * dl; b[5] -= wb[2] * dl
        for o, q in zip(B, v): o.v, o.w = np.array(q[:3]), np.array(q[3:])
    for i, o in enumerate(B):
        o.w = o.w * math.exp(-dt * (1.5 if touch[i] else .05)); o.v = o.v * math.exp(-dt * (.6 if touch[i] else .02)); w = float(np.linalg.norm(o.w)); slow = touch[i] and float(o.v @ o.v) < 1.2 and w < .35; o.still = o.still + 1 if slow else 0
        if o.still > 40: k = math.exp(-dt * 30); o.v, o.w = o.v * k, o.w * k
        o.x = o.x + o.v * dt
        if w > 1e-7: o.R = axis_rot(o.w / w, math.degrees(w * dt)) @ o.R; z = unit(o.R[:, 2]); x = unit(o.R[:, 0] - z * (o.R[:, 0] @ z)); o.R = np.stack([x, np.cross(z, x), z], 1)


# =============================================================================================================================
# 8. THE CLASSES SHOTS USE
# =============================================================================================================================
def open_for(width, s=1., gap=.9, scale=1.):
    """Opening angle (degrees) that leaves `width` cm of clear space between the inner faces at s cm from the tips: open_for(1.05) just holds a frog's belly."""
    lo, hi = 0., 60.
    for _ in range(40):
        m = (lo + hi) / 2; M = pair_matrices(dict(aim=(0, 0, 0), frm=(0, 0, 9), open=m, gap=gap), scale); c = M['a'][0, 3] + M['a'][0, 2] * s - float(stick_h(s / scale)) * scale; lo, hi = (m, hi) if 2 * c < width else (lo, m)
    return (lo + hi) / 2


class Sticks:
    """The enemy.
        st = Sticks.load(scale=1.)            # the film mostly uses 1.6; the tips meet at any scale and every query stays in world cm
        st.bake(fn, f0, f1)                   # fn(f) -> pair or explicit dict, see pair_matrices(); a StickActor works too
        st.rescale(1.6)                       # bigger, after S.sticks(fn)
        st.tip('a', f)  st.point('a', f, s)  st.axis('a', f)  st.radius(s)  st.matrix('a', f)      f may be fractional
        st.surface('a', f, s) -> (point, normal) on the upward face;   st.run_pose('a', f, s) -> dict(pos, rot) for the frog standing or running there
        st.clamp(f) -> (point between the tips, axis);   st.gap(f, s) clear space between the sticks
        st.cut(f, s=9, normal=None);  st.bake_pieces(f_slip, f1, ...);  st.impacts -> [(frame, piece, speed cm/s, (x,y,z), what)]
        st.lean('a', angle, s=5.6, face=eye) puts a severed tip at rest on the bowl rim (s19)
    `st.ob` = {'a': STICK_A, 'b': STICK_B}, `st.half` = {'a_lo': ..., 'a_hi': ..., ...}."""
    L = STICK_L

    def __init__(o, coll, scale=1.):
        by = {x.name.split('.')[0]: x for x in coll.all_objects}; o.coll, o.scale = coll, scale; o.ob = {k: by['STICK_' + k.upper()] for k in 'ab'}; o.half = {f'{k}_{p}': by[f'STICK_{k.upper()}_{p.upper()}'] for k in 'ab' for p in ('lo', 'hi')}; o.M = None; o.fcut = None; o.plane = {}; o.PM = None; o.impacts = []

    @classmethod
    def load(cls, scale=1.): return cls(C.load_asset('sticks'), scale)

    def _put(o, ob, fr, M): S_ = np.array(M); S_[:, :3, :3] *= o.scale; C.bake_matrix(ob, fr, S_)

    def bake(o, fn, f0, f1):
        at = fn.at if hasattr(fn, 'at') else fn; o.fn = fn; o.PM = None; o.fr = list(range(int(f0), int(f1) + 1)); Q = [pair_matrices(at(f), o.scale) for f in o.fr]; o.M = {k: np.array([q[k] for q in Q]) for k in 'ab'}
        for k in 'ab': o._put(o.ob[k], o.fr, o.M[k])
        return o

    def rescale(o, scale):
        """Make the pair bigger after S.sticks(fn): lays it out again, so the tips still just touch at open=0 (setting delta_scale by hand makes them overlap). Call before cut()."""
        o.scale = float(scale); [setattr(x, 'delta_scale', (1., 1., 1.)) for x in (*o.ob.values(), *o.half.values())]; return o.bake(o.fn, o.fr[0], o.fr[-1])

    # -- queries ------------------------------------------------------------------------------------------------------------------
    def matrix(o, k, f):
        """Rigid 4x4 of stick k (columns: X outer face, Y picture face, Z towards the butt), without scale. Once the pieces fall it follows the severed tip."""
        src, f00 = (o.PM[k + '_lo'], o.pf0) if o.PM and k + '_lo' in o.PM and f >= o.pf0 else (o.M[k], o.fr[0]); i = min(max(float(f) - f00, 0.), len(src) - 1.); a = int(i); u = i - a; rg = lambda m: m if src is o.M[k] else np.block([[m[:3, :3] / o.scale, m[:3, 3:]], [m[3:]]]); M = rg(src[a])
        if u < 1e-6: return M.copy()
        N = rg(src[a + 1]); Q = M + (N - M) * u; z = unit(Q[:3, 2]); x = unit(Q[:3, 0] - z * (Q[:3, 0] @ z)); Q[:3, 0], Q[:3, 1], Q[:3, 2] = x, np.cross(z, x), z; return Q

    def _sc(o): return o.scale * float(o.ob['a'].delta_scale[0])
    def tip(o, k, f): return o.matrix(k, f)[:3, 3]
    def axis(o, k, f): return o.matrix(k, f)[:3, 2]
    def point(o, k, f, s): M = o.matrix(k, f); return M[:3, 3] + M[:3, 2] * s
    def radius(o, s): q = o._sc(); return float(stick_h(s / q)) * q

    def surface(o, k, f, s, up=(0, 0, 1)):
        """World point and outward normal where the stick's skin faces `up` most squarely, s cm from the tip."""
        M = o.matrix(k, f); q = o._sc(); u = np.asarray(up, float); u = unit(u - M[:3, 2] * (u @ M[:3, 2])); l = M[:3, :3].T @ u; th = math.atan2(l[1], l[0]); r = float(stick_sec(th, s / q)) * q; return M[:3, 3] + M[:3, 2] * s + u * r, u

    def run_pose(o, k, f, s, up=(0, 0, 1), towards=1):
        """pos and rot channels for a frog on the stick's top side, facing the butt (towards=1) or the tip (-1). Add your own hop to pos along the normal."""
        p, n = o.surface(k, f, s, up); fw = o.axis(k, f) * towards; R = np.stack([np.cross(-fw, n), -fw, n], 1); return dict(pos=p, rot=(math.degrees(math.asin(max(-1., min(1., R[2, 1])))), math.degrees(math.atan2(-R[0, 1], R[1, 1])), math.degrees(math.atan2(-R[2, 0], R[2, 2]))))

    def clamp(o, f, s=.6): return (o.point('a', f, s) + o.point('b', f, s)) / 2, unit(o.axis('a', f) + o.axis('b', f))
    def gap(o, f, s=1.): return float(np.linalg.norm(o.point('a', f, s) - o.point('b', f, s))) - 2 * o.radius(s)

    def _half(o, k, part, sc, nl, seed=0):
        """Model a severed half for a cut at sc with stick-space normal nl."""
        h = o.half[f'{k}_{part}']; V, F, mi, rim = stick_mesh(part, sc, nl, seed=seed + int(sc * 10)); mats = [m for m in h.data.materials]; t = C.mesh_obj('tmp', V, F, o.coll, None, True, None, {'rim': rim}); me = t.data; [me.materials.append(m) for m in mats]; me.polygons.foreach_set('material_index', mi); h.data = me; bpy.data.objects.remove(t); h.hide_render = h.hide_viewport = False; return h

    # -- the cut ------------------------------------------------------------------------------------------------------------------
    def cut(o, f, s=CUT_S, normal=None, angle=35., point=None, which='ab', slope=None):
        """From frame f on, show severed halves instead of the whole sticks. One world plane goes through both of them:
        point (default: midway between the sticks, s cm from the tips) and normal (default: the pair's axis leaned over by `angle` degrees across the pair).
        slope = world direction the cut faces run downhill to, e.g. (1, 0, 0): the upper parts will slide and fall that way.
        The halves are modelled on the spot for exactly this plane, so any diagonal works. Until bake_pieces() they stay together, moving with the pair."""
        o.fcut = int(f); Ma, Mb = o.matrix('a', f), o.matrix('b', f); d = unit(Ma[:3, 2] + Mb[:3, 2]); p = (Ma[:3, 3] + Mb[:3, 3]) / 2 + d * s if point is None else np.asarray(point, float); w = Ma[:3, 3] + Ma[:3, 2] * s - Mb[:3, 3] - Mb[:3, 2] * s; w = unit(w - d * (w @ d)) if np.linalg.norm(w) > 1e-3 else Ma[:3, 0]
        if slope is not None: w = np.asarray(slope, float); w = unit(w - d * (w @ d))
        n = unit(math.cos(math.radians(angle)) * d + math.sin(math.radians(angle)) * w) if normal is None else unit(normal); n = n if n @ d > 0 else -n; vis = [g < f for g in o.fr]; o.n = n
        for i, k in enumerate(which):
            M = o.matrix(k, f); sc = float(n @ (p - M[:3, 3]) / (n @ M[:3, 2])) / o.scale; nl = M[:3, :3].T @ n
            if not .8 < sc < 29.: print(f'[props] cut: the plane misses stick {k} (s = {sc:.1f})'); continue
            o.plane[k] = (sc, nl)
            for part in ('lo', 'hi'):
                h = o._half(k, part, sc, nl, i); h.delta_scale = o.ob[k].delta_scale; o._put(h, o.fr, o.M[k]); C.bake_visible(h, o.fr, [not v for v in vis])
            C.bake_visible(o.ob[k], o.fr, vis)
        return o

    def bake_pieces(o, f0, f1=None, slide=14, travel=.85, lo_delay=None, hi='fall', throw=26., topple=1.0, hi_vel=(0., 0., 0.), hi_spin=(0., 0., 0.), lo_vel=(0., 0., 0.), lo_spin=None, g=300., mu=.34, bounce=.22, bowl=True, broth=True, nest=True, time=None, sub=32, seed=1):
        """Everything after the cut. f0: the frame the upper parts begin to slip.
        slide, travel   the upper part glides down the cut face for `slide` frames, `travel` x the length of the cut, then topples off
        lo_delay        frames after f0 at which the lower tips let go; default: just before the uppers come off, so the slow diagonal slip is seen first against a still tip
        hi              'fall' | 'lift' (the unseen hand snatches the uppers back into the dark) | 'stay'
        throw, topple   sideways speed (cm/s, down the slope of the cut) and forward roll (rad/s) of the uppers as they come off: 26 clears the bowl, 0 drops them into it
        hi_vel, lo_vel  extra velocity (cm/s, world) when a piece comes free, or a dict per piece {'a_hi': (x,y,z), ...}: steer where things land.   *_spin  extra spin (rad/s, world axes)
        g               cm/s2; 300 makes them feel like falling timbers, 981 is true scale.     time = fn(f)->f for slow motion (frame remap)
        bowl, broth, nest   collide with the porcelain; float and slow down in the soup; stick in the noodles
        Fills st.impacts for sound and splashes, and st.piece(name, f) -> 4x4."""
        f0 = int(f0); f1 = o.fr[-1] if f1 is None else int(f1); lo_delay = max(0., slide - 1.5) if lo_delay is None else lo_delay; tf = time or (lambda f: f); T0 = tf(f0); env = Env(bowl, nest and broth); rg = np.random.default_rng(seed); P = {}; pend = {}; o.impacts = hits = []; o.PM = {}; bz = (C.BROTH_Z if C else 6.7, 9.4, 24.) if broth else None; pick = lambda v, nm: np.asarray(v.get(nm, (0, 0, 0)) if isinstance(v, dict) else v, float)
        for k, (sc, nl) in o.plane.items():
            M = o.matrix(k, f0); n = M[:3, :3] @ nl; dn = np.array([0, 0, -1.]); t = dn - n * (dn @ n); t = unit(t) if np.linalg.norm(t) > .05 else unit(M[:3, 0]); L = 2 * float(stick_h(sc)) * o.scale / max(.2, float(abs(n @ M[:3, 2])))
            for part in ('lo', 'hi'): q = Piece(f'{k}_{part}', *((0., sc) if part == 'lo' else (sc, STICK_L)), nl, part, o.scale); q.place(M); q.M0 = M.copy(); P[q.name] = q; q.t, q.n, q.L = t, n, L * travel; q.go = T0 + (lo_delay + (1.4 if k == 'b' else 0) if part == 'lo' else slide + (1.0 if k == 'b' else 0.))
        for h in P.values():
            if h.part == 'hi' and hi == 'stay': h.go = 1e9
        out = {n: [] for n in P}; fr = list(range(f0, f1 + 1)); tm = T0
        for f in fr:
            t1 = tf(f); steps = max(1, int(math.ceil((t1 - tm) * sub))) if t1 > tm else 0
            for i in range(steps):
                dtf = (t1 - tm) / steps; tn = tm + dtf * (i + 1); act = []
                for q in P.values():
                    if q.on: act.append(q); continue
                    u = tn - T0
                    if q.part == 'hi' and hi in ('fall', 'lift'):
                        w = max(0., u - (1. if q.name[0] == 'b' else 0.)) / slide
                        if hi == 'fall': e = min(1., w) ** 1.9; N = q.M0.copy(); N[:3, 3] += q.t * q.L * e + q.n * .003; q.place(N)
                        else: e = min(1.7, max(0., u - 3) / 24); N = q.M0.copy(); N[:3, 3] += q.M0[:3, 2] * (46 * e ** 2.4) + q.t * q.L * .18 * min(1, w); N[:3, :3] = axis_rot(q.t, 7 * math.exp(-u / 9) * math.sin(u * .8) * min(1, u / 3)) @ q.M0[:3, :3]; q.place(N)
                    if tn >= q.go and not (q.part == 'hi' and hi == 'lift'):
                        q.on = True; s_ = 1 if q.name[0] == 'a' else -1
                        th = unit(q.t * [1, 1, 0])
                        if q.part == 'hi': q.v = q.t * (1.9 * q.L / slide * 24) * .8 + th * throw * (1. if s_ > 0 else .86) + pick(hi_vel, q.name) + rg.normal(0, .8, 3); q.w = np.cross([0, 0, 1.], th) * topple * (1. if s_ > 0 else 1.2) + pick(hi_spin, q.name) + rg.normal(0, .12, 3)
                        else: q.v = pick(lo_vel, q.name) + rg.normal(0, .6, 3) * [1, 1, 0]; q.w = (pick(lo_spin, q.name) if lo_spin is not None else np.array([1.3, .9 * s_, 0]) - np.cross([0, 0, 1.], th) * .8) + rg.normal(0, .15, 3)
                        act.append(q)
                if act: rigid_step(act, env, dtf / 24., g, mu, bounce, bz, hits, tn / 24.)
            tm = max(tm, t1)
            for q in P.values(): out[q.name].append(q.matrix())
        o.pf0 = f0; o.impacts = [(round(float(np.interp(a * 24, [tf(f) for f in fr], fr)), 1), *b) for a, *b in hits]
        for n, M in out.items():
            M = np.array(M); o.PM[n] = M; pre = [g_ for g_ in o.fr if g_ < f0]; k = n[0]; R_ = o.M[k][:len(pre)].copy(); R_[:, :3, :3] *= o.scale; full = np.concatenate([R_, M]) if len(pre) else M; C.bake_matrix(o.half[n], pre + fr, full)
        return o

    def piece(o, name, f): return o.PM[name][int(min(max(f - o.pf0, 0), len(o.PM[name]) - 1))].copy()

    def lean(o, k, angle=-60., inside=2.7, depth=.9, s=CUT_S, face=None, slant=35., roll=0.):
        """Rest a severed tip (the _LO half) in the bowl, as in s19: its claw under the broth `inside` cm from the wall and `depth` cm down, its cut end up over the rim at rim angle `angle` (degrees, -90 = diner side).
        s = length of the tip: use the s of the cut in s18.   face = world point the pale cut turns to (the camera; default: straight up).   roll turns the pictures.
        Needs no bake(); whole sticks that were never baked are hidden. Returns the 4x4."""
        a = math.radians(angle); e = np.array([math.cos(a), math.sin(a), 0]); q = o.scale; tip = e * (9.45 - inside) + np.array([0, 0, (C.BROTH_Z if C else 6.7) - depth]); c = np.array([10.3 * e[0], 10.3 * e[1], 7.94]); d = unit(c - tip)
        for _ in range(12): s_ = float((c - tip) @ d); r = float(stick_h(s_ / q)) * q + .26; up = unit(np.array([0, 0, 1.]) - d * d[2]); d = unit(c + up * r - tip)
        M = stick_matrix(tip, d, roll); end = tip + d * s * q; w = np.array([0, 0, 1.]) if face is None else np.asarray(face, float) - end; w = unit(w - d * (w @ d)); g = math.radians(slant); h = o._half(k, 'lo', s, M[:3, :3].T @ (math.cos(g) * d + math.sin(g) * w), 'ab'.index(k)); h.animation_data_clear(); h.delta_scale = (1., 1., 1.)
        for x in (o.ob.values() if o.M is None else [o.ob[k]]): x.hide_render = x.hide_viewport = True
        Q = M.copy(); Q[:3, :3] *= q; h.matrix_world = Matrix(Q.tolist()); return M


class StickActor:
    """Plays the pair as one huge, thinking animal. Build a performance, hand it to Sticks.bake().
        e = StickActor(aim=(0, -9, 16), frm=(3, -20, 46), open=6)
        e.to(0, 40, aim=(0, -8, 13))              hold, then travel (channels: aim frm open roll gap bias slip life twist)
        e.sniff(44, 62)                           two or three quick curious dips
        e.tilt(60, 72, 14)                        cocks its head
        e.clack(72)  e.clack(96, power=1.4)       tips strike EXACTLY on that frame: gape, snap, a held frame of contact, rebound, softer second knock 6 frames later, twang
        e.strike(120, (0, -3.4, 7.0))             coils back, stabs, tips arrive EXACTLY on that frame, shudders, withdraws
        e.flinch(140, (0, -1, .4))                knocked away by a parry, springs back
        e.freeze(150, 200)                        dead still (s17, s18)
        sticks.bake(e, 0, 200)
    It is never still otherwise: slow sway from the unseen hand above, tips trailing the movement, the opening breathing. life=0 switches that off."""
    def __init__(o, aim, frm, open=5., roll=0., life=1., gap=.9, seed=1, drag=.55):
        o.T = {k: A.Track([(-1e5, v, 'hold')]) for k, v in dict(aim=aim, frm=frm, open=open, roll=roll, life=life, gap=gap, bias=0., slip=0., twist=(0., 0.)).items()}; o.fx = []; o.quiet = []; o.seed, o.drag = seed, drag

    def to(o, f0, f1, e='io', **ch): [o.T[k].move(f0, f1, v, e) for k, v in ch.items()]; return o
    def path(o, keys, ch='aim'): [o.T[ch].key(f, v, e[0] if e else 'spline') for f, v, *e in keys]; return o
    def layer(o, fn): o.fx.append(fn); return o
    def freeze(o, f0, f1=None): o.T['life'].move(f0, f0 + 4, 0.); (o.T['life'].move(f1, f1 + 14, 1.) if f1 else None); return o
    def axis(o, f): return unit(np.asarray(o.T['frm'](f)) - o.T['aim'](f))

    def clack(o, f, power=1., gape=None, lead=9, after=None, double=True):
        t = o.T['open']; b = float(t(f - lead)); gp = gape if gape is not None else max(b + 3., 6.5 + 3. * power); after = b if after is None else after
        t.key(f - lead, b, 'io'); t.key(f - 3, gp, 'out'); t.key(f - 2, gp * 1.03, 'lin'); t.key(f, 0., 'in3'); t.key(f + 2, 0., 'lin'); t.key(f + 4, 2.4 * power, 'out'); t.key(f + 6, 0. if double else 1.2 * power, 'in'); t.key(f + 8, 1.1 * power, 'out'); t.key(f + 10, .35 * power, 'io'); t.key(f + 17, after, 'io'); o.quiet.append((f, 2.5))
        def fx(g):
            u = g - f
            if u < -lead or u > 26: return None
            if u < 0: a = A.ease('io', (u + lead) / (lead - 2)) if u < -2 else 1 + (u + 2) * .5; return dict(push=.55 * power * a, roll=2.2 * power * a)
            k = math.exp(-u / 5.5); return dict(push=-.42 * power * k * math.cos(u * 1.9), roll=2.4 * power * k * math.sin(u * 1.7 + .5), lean=.35 * power * k * math.sin(u * 1.35), slip=.10 * power * k * math.cos(u * 2.4))
        o.fx.append(fx); return o

    def strike(o, f, target, frm=None, wind=11, coil=3.4, open=2.5, hold=5, out=16, to=None, sink=.35):
        """out=0 leaves the sticks planted. `to` is where the tips go afterwards (default: back where they came from)."""
        a, r, w = o.T['aim'], o.T['frm'], o.T['open']; f0 = f - wind; p0, q0, o0 = np.asarray(a(f0), float), np.asarray(r(f0), float), float(w(f0)); tg = np.asarray(target, float); dv = unit(p0 - tg) * .75 + unit(q0 - p0) * .5; dv = unit(dv); q1 = q0 + (tg - p0) * .82 if frm is None else np.asarray(frm, float); fc = f - max(3, int(round(wind * .36)))
        a.key(f0, p0, 'io'); a.key(fc, p0 + dv * coil, 'out'); a.key(f, tg, 'in3'); a.key(f + 2, tg + unit(tg - p0) * sink, 'out'); a.key(f + hold, tg + unit(tg - p0) * sink * .5, 'io'); r.key(f0, q0, 'io'); r.key(fc, q0 + dv * coil * 1.35, 'out'); r.key(f, q1, 'in'); r.key(f + 3, q1 + unit(tg - p0) * sink * 2.4, 'out'); r.key(f + hold, q1, 'io'); w.key(f0, o0, 'io'); w.key(fc, o0 + 3.5, 'out'); w.key(f, open, 'in3'); w.key(f + hold, open, 'lin')
        if out: e = p0 if to is None else np.asarray(to, float); a.key(f + hold + out, e, 'io3'); r.key(f + hold + out, q0 + (e - p0) * .8, 'io3'); w.key(f + hold + out, o0, 'io')
        o.quiet.append((f, hold + 1.))
        def fx(g):
            u = g - f
            if u < 0 or u > 22: return None
            k = math.exp(-u / 4.5); return dict(roll=3.2 * k * math.sin(u * 2.1), bend=.55 * k * math.sin(u * 2.35 + .4))
        o.fx.append(fx); return o

    def sniff(o, f0, f1, n=3, amp=1.):
        w = (f1 - f0) / n; ph = lambda f: (f - f0) / w
        def fx(f):
            if f < f0 or f > f1: return None
            u = ph(f) % 1; k = math.sin(math.pi * (f - f0) / (f1 - f0)) ** .5; dip = (A.ease('out', u / .30) if u < .30 else 1 - A.ease('io', (u - .30) / .70)); tw = math.exp(-((u - .30) / .09) ** 2) + .8 * math.exp(-((u - .52) / .09) ** 2); return dict(push=-.62 * amp * dip * k, open=(-1.5 * tw + .9 * dip) * amp * k, lean=.42 * amp * k * math.sin(math.pi * ph(f) * .9), roll=3.5 * amp * k * math.sin(math.pi * ph(f) * .9 + .6))
        o.fx.append(fx); return o

    def tilt(o, f0, f1, deg=12., back=None):
        r = o.T['roll']; b = float(r(f0)); r.move(f0, f1, b + deg, 'back_out'); o.T['open'].move(f0, f1, max(1.5, float(o.T['open'](f0)) * .72), 'io')
        if back: r.move(back, back + (f1 - f0) + 4, b, 'io')
        return o

    def flinch(o, f, dirn, power=1.):
        d = unit(dirn)
        def fx(g):
            u = g - f
            if u < 0 or u > 34: return None
            k = math.exp(-u / 8.) * math.sin(min(u, 40) * .42 + .02) * 1.6; q = math.exp(-u / 4.); return dict(aim=d * 2.3 * power * k, frm=d * .7 * power * k, roll=7. * power * q * math.sin(u * 1.6), open=2.8 * power * q * abs(math.sin(u * .9 + .3)), bend=.6 * power * q * math.sin(u * 2.3))
        o.fx.append(fx); return o

    def at(o, f):
        V = {k: t(f) for k, t in o.T.items()}; aim, frm = np.array(V['aim'], float), np.array(V['frm'], float); d0 = unit(frm - aim); R = axis_rot(d0, V['roll']) @ swing(d0); L = max(0., V['life']); q = 1.
        for g, w in o.quiet: q = min(q, 1 - .92 * math.exp(-((f - g) / (w * 1.6)) ** 2))
        n = lambda sp, i: float(A.noise1(f * sp, o.seed * 13 + i)); l = L * q
        aim += np.array([.34 * n(.042, 1), .22 * n(.037, 2), .30 * n(.050, 3)]) * l; frm += np.array([1.5 * n(.026, 4), 1.1 * n(.022, 5), .9 * n(.030, 6)]) * l; vel = (np.asarray(o.T['frm'](f + 1.5)) - np.asarray(o.T['frm'](f - 2.5))) / 4.; aim -= vel * o.drag * min(1., 1.6 / (np.linalg.norm(vel) + 1e-6)) * q
        op = V['open'] + l * (.55 * math.sin(f * TAU / 58. + o.seed) + .35 * n(.08, 7)) * (V['open'] > .8); rl = V['roll'] + l * 2.4 * n(.033, 8); sl = V['slip'] + l * .16 * n(.05, 9)
        for fx in o.fx:
            e = fx(f) or {}; aim += d0 * e.get('push', 0.) + R[:, 0] * e.get('lean', 0.) + np.asarray(e.get('aim', (0, 0, 0)), float); frm += d0 * e.get('push', 0.) * .6 + R[:, 0] * e.get('bend', 0.) * 2.2 + np.asarray(e.get('frm', (0, 0, 0)), float); op += e.get('open', 0.); rl += e.get('roll', 0.); sl += e.get('slip', 0.)
        return dict(aim=aim, frm=frm, open=max(0., op), roll=rl, gap=V['gap'], bias=V['bias'], slip=sl, twist=tuple(np.atleast_1d(V['twist'])))
    __call__ = at


class Fork:
    """The fork.   fk = Fork.load(); fk.bake(lambda f: dict(tip=(x,y,z), dir=(.1,-.1,1), roll=0), f0, f1)
    tip = world point between the four tine tips, dir = from the tips up the handle, roll = degrees about dir (0: the hollow face looks to -Y, towards the diner's lens)."""
    L = FORK_L
    def __init__(o, ob, scale=1.): o.ob, o.scale, o.fr, o.M = ob, scale, [0], [np.eye(4)]
    @classmethod
    def load(cls, scale=1.): c = C.load_asset('fork'); return cls(next(x for x in c.all_objects if x.name.startswith('FORK')), scale)
    @staticmethod
    def pose(p): d = unit(np.asarray(p.get('dir', (0, 0, 1)), float)); x = np.cross([0, 1., 0], d); x = unit(x) if np.linalg.norm(x) > 1e-3 else np.array([1., 0, 0]); R = axis_rot(d, float(p.get('roll', 0.))); M = np.eye(4); M[:3, 0], M[:3, 2] = R @ x, d; M[:3, 1] = np.cross(M[:3, 2], M[:3, 0]); M[:3, 3] = p['tip']; return M
    def bake(o, fn, f0, f1):
        o.fr = list(range(int(f0), int(f1) + 1)); o.M = [o.pose(fn(f)) for f in o.fr]; W = np.array(o.M); W[:, :3, :3] *= o.scale; C.bake_matrix(o.ob, o.fr, W); return o
    def matrix(o, f): return o.M[int(np.clip(int(f) - o.fr[0], 0, len(o.fr) - 1))]
    def tine(o, i, f, s=0.): """World point on tine i (0..3, left to right) s cm up from its tip."""; k = 1 - .045 * max(0., 1 - s / FORK_ZC) ** 2; q = np.array([(-1.08, -.36, .36, 1.08)[i] * k, float(FK_Y(s)), s]) * o.scale; M = o.matrix(f); return M[:3, :3] @ q + M[:3, 3]
    def point(o, f, s): """World point on the centre line, s cm up from the tips."""; M = o.matrix(f); return M[:3, :3] @ (np.array([0, float(FK_Y(s)), s]) * o.scale) + M[:3, 3]


# =============================================================================================================================
# 9. TEST BENCH:  tools/bl src/kaeru/props.py view NAME [NAME...] [--spp N] [--w PX]
# =============================================================================================================================
def mirror_spot(cam, p, n, dist=10.):
    """Where a light card has to stand to be seen reflected at point p (surface normal n) from the camera position cam. Returns (position, direction from p)."""
    p, n = np.asarray(p, float), unit(np.asarray(n, float)); d = unit(np.asarray(cam, float) - p); r = 2 * float(d @ n) * n - d; return p + r * dist, r


def glint(obs, path, normal, eye, f0, f1, watts=260., size=(.7, 1.3), dist=9., color=(1., .96, .90), name='GLINT'):
    """A flash of light that runs over polished metal. For every frame it puts a card exactly where the surface mirrors it into the lens, and it is linked to `obs` only: nothing else in the shot changes.
    path(f) -> world point the flash is on, normal(f) -> surface normal there, eye(f) -> camera position. Fades in and out over f0..f1. Returns the light object."""
    obs = obs if isinstance(obs, (list, tuple)) else [obs]; L = bpy.data.lights.new(name, 'AREA'); L.shape = 'RECTANGLE'; L.size, L.size_y = size; L.color = color; o = C.link(bpy.data.objects.new(name, L)); o.visible_camera = False; o.visible_diffuse = False; o.visible_transmission = False; q = bpy.data.collections.new('LL_' + name); [q.objects.link(x) for x in obs]; o.light_linking.receiver_collection = q; fr = list(range(int(f0) - 1, int(f1) + 2)); M = []
    for f in fr:
        e, p = np.asarray(eye(f), float), np.asarray(path(f), float); n = unit(np.asarray(normal(f), float)); n = n if n @ (e - p) > 0 else -n; c, _ = mirror_spot(e, p, n, dist); M.append(C.look_at(c, p))
    C.bake_matrix(o, fr, np.array(M)); k = [(f - f0) / max(1., f1 - f0) for f in fr]; C.bake_curve(L, 'energy', 0, fr, [watts * float(max(0., math.sin(math.pi * min(1., max(0., u))))) ** .6 if 0 < u < 1 else 0. for u in k]); return o


def blade_glint(frog, eye, f0, f1, u0=0., u1=1., side=None, **kw):
    """The flash travels up the drawn blade from u0 (guard) to u1 (point) between f0 and f1.  blade_glint(fr, lambda f: S.cam_M[f][:3, 3], 47, 54)   (call after S.camera)"""
    a = math.atan2(.0178, .665 * .1235); W = lambda f: frog.out['sword'][int(np.clip(int(f) - frog.f0, 0, len(frog.out['sword']) - 1))]; u = lambda f: u0 + (u1 - u0) * float(A.ease('io', min(1., max(0., (f - f0) / max(1., f1 - f0)))))
    def nrm(f): M = W(f); g = side or (1. if M[:3, 1] @ (np.asarray(eye(f)) - M[:3, 3]) > 0 else -1.); return unit(M[:3, 1] * g * math.cos(a) + M[:3, 0] * math.sin(a))
    return glint(frog.sword, lambda f: frog.blade(int(np.clip(f, frog.f0, frog.f0 + len(frog.out['sword']) - 1)), u(f)), nrm, eye, f0, f1, **kw)


def _softbox(name, eye, target, w, h, watts, color=(1, 1, 1)):
    l = bpy.data.lights.new(name, 'AREA'); l.shape = 'RECTANGLE'; l.size, l.size_y = w, h; l.energy = watts; l.color = color; o = C.link(bpy.data.objects.new(name, l)); o.matrix_world = Matrix(C.look_at(eye, target, up=(0, 0, 1) if abs(np.dot(unit(np.subtract(target, eye)), (0, 0, 1))) < .98 else (0, 1, 0)).tolist()); return o


def _bokeh(pts):
    for i, (p, r, c, e) in enumerate(pts): m = C.Mat(f'bk{i}'); m.surface(m.node('Emission', Color=c, Strength=e)[0]); V, F, _ = C.revolve([(r * math.sin(t), -r * math.cos(t)) for t in np.linspace(0, math.pi, 13)], 24); o = C.mesh_obj(f'bk{i}', V, F, None, m.mat); o.location = p


def _camera(eye, target, lens=50., focus=None, fstop=.14, roll=0.):
    cd = bpy.data.cameras.new('CAM'); o = C.link(bpy.data.objects.new('CAM', cd)); cd.lens = lens; cd.clip_start = .02; cd.clip_end = 3000; o.matrix_world = Matrix(C.look_at(eye, target, roll).tolist()); bpy.context.scene.camera = o
    cd.dof.use_dof = fstop is not None; cd.dof.aperture_ratio = 1.6; cd.dof.focus_distance = float(np.linalg.norm(np.subtract(focus if focus is not None else target, eye))); cd.dof.aperture_fstop = fstop or 1.; return o


def _room(world=(.006, .010, .020)):
    w = C.Mat('w', 'world'); w.surface(w.node('Background', Color=world, Strength=1.)[0]); bpy.context.scene.world = w.mat


def _table(rough=.22, color=(.035, .016, .008)):
    m = C.Mat('tbl'); P = m.coord('Object'); g = _noise(m, P, 1., 5., .6, (.25, 3.2, 1.)); m.bsdf(**{'Base Color': m.ramp(g, [(.3, tuple(c * .5 for c in color)), (.7, tuple(c * 1.6 for c in color))]), 'Roughness': m.maprange(g, .3, .7, rough, rough + .15), 'Normal': m.bump(g, 1., .02)}); C.mesh_obj('table', [(-200, -200, 0), (200, -200, 0), (200, 200, 0), (-200, 200, 0)], [(0, 1, 2, 3)], None, m.mat)


def _bowl_proxy():
    a = [(C.BOWL_RIM_R + C.BOWL_LIP_R * math.cos(t), C.BOWL_RIM_Z - C.BOWL_LIP_R + C.BOWL_LIP_R * math.sin(t)) for t in np.linspace(-.3, math.pi + .3, 14)]; C.mesh_obj('bowl', *C.revolve([(0, .9), (4, 1.), (4.2, 0), (4.6, 0), (4.8, 1.1), (8.2, 3.2), (9.9, 6.2)] + a + [(9.4, 6.4), (7.6, 3.6), (4, 1.6), (0, 1.4)], 160)[:2], None, C.simple_mat('bowlp', (.75, .68, .55), .12))
    m = C.Mat('brothp'); m.bsdf(**{'Base Color': (.42, .17, .025), 'Roughness': .06, 'Normal': m.bump(_noise(m, m.coord(), .8, 2.), 1., .05)}); C.mesh_obj('broth', *C.revolve([(q, C.BROTH_Z) for q in np.linspace(0, C.BROTH_R, 30)], 128)[:2], None, m.mat); p = C.mesh_obj('pad', *C.revolve([(0, .0), (C.PAD_R * .95, 0), (C.PAD_R, -.1), (C.PAD_R, -.4), (C.PAD_R * .9, -.5), (0, -.5)], 48)[:2], None, C.simple_mat('padp', (.9, .84, .8), .4)); p.location = (*C.PAD_POS, C.PAD_TOP)


COOL, WARM, TEAL, MAG = (.55, .78, 1.), (1., .60, .28), (.10, .75, .85), (1., .16, .50)
NIGHT = [((-60, -150, 62), 9, TEAL, 2.2), ((-22, -170, 40), 7, MAG, 2.4), ((36, -165, 70), 10, MAG, 1.4), ((78, -150, 44), 8, TEAL, 2.6), ((8, -180, 96), 12, (.35, .6, 1.), 1.2), ((-95, -140, 100), 10, (1., .55, .2), 1.4), ((58, -170, 112), 9, (.3, .9, .9), 1.1)]
HOME = [((-46, 130, 40), 10, (1., .28, .08), 4.), ((10, 150, 52), 12, (1., .30, .08), 3.), ((58, 140, 34), 7, (1., .62, .25), 4.), ((-90, 140, 66), 8, (1., .6, .25), 2.5), ((92, 150, 60), 9, (1., .42, .12), 2.5)]


def view(name, out, spp=48, w=1280):
    """Render one bench view of a prop."""
    C.reset(); sc = C.setup_cycles((w, int(w / 2.39)), spp); _room(); H = math.pi / 2; T = None
    def put(o, tip, d, roll=0.): o.matrix_world = Matrix(stick_matrix(tip, d, roll).tolist()); o.hide_render = False; return o
    if name.startswith('stick'):
        co = C.load_asset('sticks'); ob = {o.name: o for o in co.all_objects}; A_, B_ = ob['STICK_A'], ob['STICK_B']
    if name == 'stick_loom':                                                                              # frog's eye on the pad, 24 mm, looking up into the cold dark
        _bowl_proxy(); _table(); _bokeh(NIGHT + HOME); _softbox('rimL', (-34, -30, 34), (0, -10, 22), 5, 46, 5200, COOL); _softbox('rimR', (30, -34, 40), (0, -10, 22), 4, 46, 3800, (.7, .5, 1.)); _softbox('key', (14, 30, 34), (0, -8, 18), 16, 10, 5200, WARM); M = pair_matrices(dict(aim=(.6, -8.6, 13.4), frm=(4., -20., 46.), open=9., roll=8.)); put(A_, M['a'][:3, 3], M['a'][:3, 2]); A_.matrix_world = Matrix(M['a'].tolist()); B_.matrix_world = Matrix(M['b'].tolist()); _camera((.4, -3.0, 9.9), (.7, -9.6, 17.0), 24., (.6, -9., 14.), .2)
    elif name in ('stick_run', 'stick_run2', 'stick_run3'):                                               # what the hero runs over (s11), camera 6 cm off the surface
        q = dict(stick_run=17.2, stick_run2=26.2, stick_run3=10.9)[name]; d = unit((-.22, -.80, .55)); M = stick_matrix((4.6, 8.4, 8.6), d, flat_roll(d)); A_.matrix_world = Matrix(M.tolist()); B_.hide_render = True; _bowl_proxy(); _table(); _bokeh(NIGHT); up, lat = M[:3, 1], M[:3, 0]; p = M[:3, 3] + d * q + up * float(stick_h(q)); _softbox('rimL', p + lat * 22 + up * 16 + d * 26, p, 5, 40, 3600, COOL); _softbox('strip', p - lat * 16 + up * 22 + d * 18, p, 3, 34, 2200, (1., .85, .7)); _softbox('key', p + up * 26 - d * 26 + lat * 6, p, 14, 14, 2600, WARM); _camera(p - d * 3.4 + up * 4.2 + lat * 1.4, p + d * .25, 50., p, .16)
    elif name in ('stick_tip', 'stick_mid'):
        M = stick_matrix((0, 0, 12), unit((.1, -.75, .7)), 0.); A_.matrix_world = Matrix(M.tolist()); B_.hide_render = True; q = 1.6 if name == 'stick_tip' else 10.4; p = M[:3, 3] + M[:3, 2] * q; _table(); _bokeh(NIGHT + HOME); _softbox('rimL', p + np.array([-20, -10, 16]), p, 4, 40, 3400, COOL); _softbox('key', p + np.array([16, 20, 14]), p, 10, 14, 2600, WARM); _camera(p + np.array([5.6, 1.8, 2.2]) * (1. if q < 5 else 1.15), p, 50., None, .16)
    elif name in ('stick_cut', 'stick_cut2'):                                                             # cut faces, macro
        A_.hide_render = B_.hide_render = True; lo, hi = ob['STICK_A_LO'], ob['STICK_A_HI']; put(lo, (0, 0, 0), (.12, .22, 1.), -90.); M = np.array(lo.matrix_world); put(hi, M[:3, 3] + M[:3, 2] * 1.5 + M[:3, 0] * 1.15, unit(M[:3, 2] + np.array([.10, 0, 0])), -90.); p = M[:3, 3] + M[:3, 2] * (9.0 if name == 'stick_cut' else 9.7); _table(); _bokeh([(np.multiply(b[0], (1, -1, 1)), *b[1:]) for b in NIGHT] + [((-50, 130, 30), 12, (1., .28, .08), 4.)]); _softbox('key', (-14, -16, 22), p, 8, 8, 1900, WARM); _softbox('rim', (18, 10, 16), p, 4, 30, 2400, COOL); _softbox('fill', (10, -26, 12), p, 10, 10, 500, (.8, .9, 1.)); _camera(p + np.array([.6, -5.2, 3.1]) * (.62 if name == 'stick_cut' else 1.), p, 60., None, .2)
    elif name in ('stick_pair', 'stick_whole'):
        _table(.12); _bokeh([(np.multiply(b[0], (1, -1, 1)), *b[1:]) for b in NIGHT]); _softbox('strip1', (0, -6, 34), (0, 0, 0), 46, 3, 4200, (1, .95, .9)); _softbox('strip2', (0, 26, 16), (0, 0, 1), 50, 3, 4200, COOL); _softbox('key', (-26, -22, 22), (0, 0, 0), 10, 10, 3000, WARM); put(A_, (-15, -.9, .64), (1, .0, .0), 0.); put(B_, (-15, 1.2, .64), (1, .04, .0), 0.); _camera((-1, -30, 17), (-.2, .2, .4), 50., None, .5)
    elif name.startswith('kat'):
        co = C.load_asset('katana'); ob = {o.name: o for o in co.all_objects}; K, S_ = ob['KATANA'], ob['SAYA']; _table(.25); NB = [(np.multiply(q[0], (1, -1, 1)), *q[1:]) for q in NIGHT]
        def rig(p, k=1.): _softbox('strip', p + np.array([-3, -5, 9]) * k, p, 1.2 * k, 14 * k, 420 * k * k, (1, .97, .93)); _softbox('rim', p + np.array([9, 5, 3]) * k, p, 1.5 * k, 12 * k, 460 * k * k, COOL); _softbox('key', p + np.array([-8, 2, 5]) * k, p, 5 * k, 5 * k, 300 * k * k, WARM); _softbox('top', p + np.array([1, -1, 12]) * k, p, 8 * k, 2 * k, 260 * k * k, (1, .9, .8))
        lay = np.array([[0, 0, 1., 0], [1., 0, 0, 0], [0, 1., 0, .35], [0, 0, 0, 1]])                     # lies along world X, edge towards world +Y, flat face up
        if name == 'kat_whole': _bokeh(NB); K.matrix_world = Matrix((np.array([[1, 0, 0, -1.25], [0, 1, 0, .55], [0, 0, 1, 0], [0, 0, 0, 1.]]) @ lay).tolist()); S_.matrix_world = Matrix((np.array([[1, 0, 0, -1.0], [0, 1, 0, -.55], [0, 0, 1, 0], [0, 0, 0, 1.]]) @ lay).tolist()); rig(np.array([0, 0, .3]), 1.5); _camera((0, -3.2, 4.6), (0, 0, .3), 50., None, None)
        elif name in ('kat_hilt', 'kat_guard', 'kat_blade', 'kat_tip', 'kat_menuki'): S_.hide_render = True; _bokeh(NB); x = dict(kat_hilt=.12, kat_guard=.44, kat_blade=1.35, kat_tip=2.72, kat_menuki=.05)[name]; K.matrix_world = Matrix(lay.tolist()); p = np.array([x, -.04 * (x > 1), .35]); rig(p); e = dict(kat_hilt=(-.45, -1.25, 1.35), kat_guard=(1.05, -.62, .85), kat_blade=(-.3, -.75, 1.15), kat_tip=(-.15, -.42, .72), kat_menuki=(.0, -.06, .85))[name]; _camera(p + np.array(e), p, 60., None, .9); q, _ = mirror_spot(p + np.array(e), p, (0, 0, 1), 9.); _softbox('card', q + np.array([-2.2, 0, 0]), p, 5.5, 2.6, 150, (1, .95, .88))
        elif name in ('kat_hamon', 'kat_hamon2', 'kat_mune'):
            S_.hide_render = True; K.matrix_world = Matrix(lay.tolist()); x = dict(kat_hamon=1.0, kat_hamon2=2.55, kat_mune=2.72)[name]; p = np.array([x, blade_frame(x - KH)[0][0, 0], .36]); c = p + np.array([0, -.10, 1.15]) if name != 'kat_mune' else p + np.array([.1, -.75, .10]); q, _ = mirror_spot(c, p, (0, 0, 1.) if name != 'kat_mune' else (0, -1, 0), 9.); _softbox('card', q + np.array([-2., 1.8, 0]), p, 5., 3.2, 170, (1, .97, .94)); _softbox('side', p + np.array([5, 6, 6]), p, 2, 8, 200, (.8, .9, 1)); _camera(c, p, 60., None, None)
        elif name == 'kat_pommel': S_.hide_render = True; _bokeh(NIGHT + HOME); M = np.eye(4); M[:3, :3] = axis_rot((1, 0, 0), 78) @ axis_rot((0, 0, 1), 100); M[:3, 3] = (0, 0, 3.); K.matrix_world = Matrix(M.tolist()); p = M[:3, 3] - M[:3, 2] * .40; rig(p); _camera(p - M[:3, 2] * 1.7 + np.array([.55, 0, .62]), p + M[:3, 2] * .18, 60., p, .9)
        elif name in ('kat_sheathed', 'kat_draw'): S0 = lay.copy(); S_.matrix_world = Matrix(S0.tolist()); K.matrix_world = Matrix(sheath_pose(S0, 0. if name == 'kat_sheathed' else .16).tolist()); _bokeh(NB); p = np.array([.12, 0, .35]); rig(p); _camera(p + np.array([-.55, -1.35, 1.25]), p, 60., None, .9)
    elif name.startswith('fork'):
        fk = Fork.load(); fk.bake(lambda f: dict(tip=(0, 0, 10.), dir=(.10, -.10, 1.), roll=6), 0, 0); p = fk.point(0, 5.); _table(.35); _bokeh([(np.multiply(q[0], (1.4, -1.6, 1)), *q[1:]) for q in HOME]); COLD = (.62, .80, 1.)
        _softbox('stripL', (-16, -10, 17), p, 3, 34, 5200, COLD); _softbox('stripR', (15, 4, 18), p, 2.5, 34, 4200, COLD); _softbox('front', (4, -30, 26), p, 16, 5, 2600, (.85, .93, 1)); _softbox('warm', (10, 26, 9), p, 12, 6, 2600, WARM); _softbox('floor', (-3, -12, .6), p, 9, 5, 500, (.8, .9, 1))
        if name == 'fork_hero': _camera((-3.4, -16.5, 8.2), p + [0, 0, .4], 40., None, .5)
        elif name == 'fork_tines': _camera((-1.9, -7.5, 9.0), fk.point(0, 2.2), 45., fk.tine(1, 0, .4), .35)
        elif name == 'fork_crest': _camera(fk.point(0, 6.2) + np.array([-1.5, -5.4, 1.2]), fk.point(0, 6.3), 60., None, .9)
        elif name == 'fork_back': q = fk.point(0, 13.6); _softbox('k2', q + np.array([-5, 9, 6]), q, 5, 5, 700, (1, .95, .9)); _camera(q + np.array([2.4, 5.6, 1.0]), q, 60., None, .9)
        elif name == 'fork_whole': _camera((-9, -52, 22), (.9, -.9, 21.4), 58., None, None)
    elif name.startswith('set_'):
        """Macro and hero views under the film's own lights: the real stage, the real bowl."""
        from kaeru.stage import Stage
        mood = dict(set_loom='threat', set_fork='fork', set_kat='heroic', set_kat2='victory').get(name, 'fight'); S = Stage.load(mood); has = lambda n: os.path.exists(os.path.join(C.ASSETS, n + '.blend'))
        if has('ramen') and name not in ('set_kat',):
            from kaeru.ramen import Ramen
            Ramen.load()
        if name in ('set_tip', 'set_red', 'set_ring', 'set_run', 'set_back'):
            st = Sticks.load(); d = unit((.62, -.40, .52)); tip = np.array([-1.2, -4.0, 10.2]); r0 = flat_roll(d); st.bake(lambda f: dict(a=(tip, d, r0), b=(tip + (-3, 3, 2), d, 0.)), 0, 0); s, D_, az, el = dict(set_tip=(1.5, 6.5, -.6, .5), set_red=(6.2, 9., -.4, .55), set_ring=(10.6, 8., -.3, .5), set_run=(16.5, 6., -.9, .35), set_back=(22.5, 9., .3, .6))[name]; p, n = st.surface('a', 0, s); lat = np.cross(d, n); e = p + unit(lat * (-1. if name != 'set_back' else 1.) * .8 + n * el - d * az * .0 + d * az * .55) * D_; _camera(e, p, 50. if name != 'set_run' else 24., p, .35)
        elif name in ('set_cut', 'set_cut2'):
            st = Sticks.load(); st.bake(lambda f: dict(aim=(.8, -3.2, 9.4), frm=(8., -9., 37.), open=1.8, roll=8), 0, 40); st.cut(1, s=5.6, slope=(1, -.35, 0)); st.bake_pieces(2, 40, slide=14, travel=.85); sc = bpy.context.scene; f = 12 if name == 'set_cut2' else 4; sc.frame_set(f); [setattr(st.half[q], 'hide_render', True) or st.half[q].animation_data_clear() for q in ('a_hi', 'b_hi') if name == 'set_cut']; [setattr(st.half[q], 'hide_render', True) for q in ('a_hi', 'b_hi') if name == 'set_cut']; M = st.piece('a_lo' if name == 'set_cut' else 'a_hi', f); s_, nl = st.plane['a']; p = M[:3, 3] + M[:3, 2] * s_; n = M[:3, :3] @ nl * (1 if name == 'set_cut' else -1); e = p + unit(n * .75 + np.array([.10, -.95, .12])) * 4.2; _camera(e, p + M[:3, 2] * (-.15 if name == 'set_cut' else .15), 60., p, .5); dt = C.render_still(out, f); return dt
        elif name == 'set_loom': st = Sticks.load(); st.bake(lambda f: dict(aim=(.4, -7.4, 13.2), frm=(3., -13., 53.), open=11, roll=-8), 0, 0); _camera((1.9, 1.2, 9.2), (.35, -7.0, 14.6), 24., st.tip('a', 0), .4)
        elif name.startswith('set_fork'): fk = Fork.load(); fk.bake(lambda f: dict(tip=(2.0, 2.5, 8.9), dir=(.10, -.10, 1.), roll=3), 0, 0); _camera((-1.1, -12.8, 8.8), (1.3, -2.2, 11.2), 34., fk.point(0, 3.), .3)
        elif name.startswith('set_kat'): co = C.load_asset('katana'); ob = {o.name: o for o in co.all_objects}; ob['SAYA'].hide_render = True; M = np.eye(4); z = unit((.80, .06, .60)); x = unit(np.cross(z, (.15, -1., .25))); M[:3, 2], M[:3, 0], M[:3, 1] = z, x, np.cross(z, x); M[:3, 3] = (-.9, -4.2, 9.7); ob['KATANA'].matrix_world = Matrix(M.tolist()); p = M[:3, 3] + z * 1.2; _camera(p + np.array([-.5, -6., .5]), p, 60., p, .4)
    dt = C.render_still(out); return dt


if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    def _o(n, d):
        if n in a: i = a.index(n); v = a[i + 1]; del a[i:i + 2]; return type(d)(v)
        return d
    if a and a[0] == 'view':
        spp, w = _o('--spp', 48), _o('--w', 1280)
        for n in a[1:]: view(n, os.path.join(C.BUILD, 'preview', 'props', n + '.jpg'), spp, w)
    else:
        for n, f in (('sticks', 'build_sticks'), ('katana', 'build_katana'), ('fork', 'build_fork')):
            if (not a or n in a) and f in globals(): globals()[f]()
