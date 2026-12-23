"""s16 Breach (96 f). Slow motion. A red moon lies on black broth; it bulges, a blade comes through it, it bursts (f6), and he rises out of a crown of soup: bare head, red band, streaming.
He gasps, he finds the enemy, his mouth closes. Then the arm: down, round and up, and the broth peels off the steel in one long sheet. f72 everything hangs: the poster of the film.
He, the sheets and the drops obey one clock: thrown up together they reach their height together, on f72, where time almost stands still.
The last frame puts the moon where the red sun of s17 stands (1010, 538, r 452 of 2560x1072)."""
import math
import numpy as np
from .. import anim as A, core as C, rig as R
SHOT = dict(id='s16', dur=96, mood='heroic')
EVENTS = [(3, 'pierce', dict(pos=(-.05, .13, 6.7))), (6, 'breach', dict(pos=(0., 1.1, 6.7))), (72, 'raise', dict(pos=(1.2, .8, 17.3)))]
BREACH, TOP = 6, 72
V, L = np.array, A.lerp
up = lambda f, a, b, e='io': A.ramp(f, a, b, e)
T = lambda *k, kind='val': A.Track([(q[0], q[1], q[2] if len(q) > 2 else 'spline') for q in k], kind)
G = 61.3                                                                            # the film's gravity, cm/s2 (fluid.G)

# ---- one clock for body, sheets and drops: film seconds since the breach --------------------------------------------------------------------
RISE = 7.4                                                                          # how far his chest rises after the breach
RATE = T((-2, 1.0), (6, .96), (14, .56), (30, .33), (50, .24), (66, .125), (76, .09), (86, .16), (96, .46))           # how fast time runs (relative)
_f = np.arange(-2, 98, .125); _t = np.concatenate([[0], np.cumsum([RATE(x) for x in _f[:-1]])]); _t -= np.interp(BREACH, _f, _t); T_TOP = math.sqrt(2 * RISE / G); _t *= T_TOP / np.interp(TOP, _f, _t)
clock = lambda f: float(np.interp(f, _f, _t))                                       # f72 = the top of his ballistic path, exactly
SPOT = V([.0, 1.1, 5.2]); V0 = G * T_TOP; PIV = 1.45


def chest(f): t = clock(f); return SPOT + V([.4 * t, -.5 * t, V0 * t - .5 * G * t * t if t > 0 else -3.2 * (1 - math.exp(V0 * t / 3.2))])          # below the surface: still gathering way from his kick


ROT = T((0, (2, 0, 0)), (10, (-4, 0, 0)), (24, (-13, -4, 4)), (38, (-4, -14, -3)), (56, (-8, 4, 9)), (72, (-10, 14, 20)), (82, (-10, 13, 19)), (95, (-2, 20, 28), 'in'))
# right hand relative to the chest in world axes, and the blade: the vow (f0-16), past the lens down to his side, round and up
HAND = T((0, (-.03, -1.06, .52)), (12, (-.05, -1.02, .74)), (20, (-.22, -1.12, .60)), (30, (-.86, -.95, .02)), (42, (-1.18, -.40, -.42)), (52, (-1.36, -.34, .18)), (62, (-1.26, -.28, 1.05)), (72, (-.86, -.20, 1.72)), (81, (-.89, -.17, 1.72), 'io'), (95, (-.58, -.42, 1.80), 'in'))
SDIR = T((0, (.0, .02, 1.)), (12, (.0, .0, 1.)), (20, (-.24, -.22, .94)), (26, (-.80, -.42, .42)), (32, (-.95, -.34, -.10)), (42, (-.78, -.18, -.62)), (52, (-.97, .05, -.02)), (62, (-.66, .02, .75)), (72, (.55, .05, .83)), (81, (.555, .08, .826), 'io'), (95, (.785, -.02, .62), 'in'))
GAZE = T((0, (0., -24., 12.)), (22, (.4, -24., 12.4)), (26, (.8, -20., 12.6)), (33, (3.7, -3.2, 11.1), 'io'), (56, (3.4, -3.2, 11.0), 'io'), (68, (3.6, -3.3, 12.9), 'io'), (95, (3.7, -3.4, 12.9), 'lin'))                        # the lens, then the thief: from f33 on he never lets go of him
SROLL = T((0, 0.), (20, 0.), (42, 0.), (72, 0.), (95, 0.))
HL = T((0, (.12, -1.0, .20)), (14, (.16, -1.0, .42)), (24, (.62, -1.0, .30)), (38, (.95, -.95, -.10)), (56, (1.30, -.70, -.10)), (72, (1.66, -.50, .16)), (84, (1.63, -.52, .12)), (95, (1.40, -.75, .20)))
FR = T((0, (-.32, .10, -1.10)), (6, (-.30, .15, -1.45)), (14, (-.30, .30, -2.02)), (24, (-.52, .32, -1.96)), (34, (-.62, .30, -1.92)), (72, (-1.05, .50, -1.72)), (84, (-1.08, .52, -1.70)), (95, (-1.15, .62, -1.60)))
FL = T((0, (.32, .10, -1.10)), (6, (.30, .15, -1.45)), (14, (.30, -.10, -1.85)), (24, (.42, -.42, -1.48)), (34, (.47, -.45, -1.42)), (72, (.44, -.82, -1.12)), (84, (.42, -.82, -1.14)), (95, (.35, -.70, -1.25)))


def _even(a, b, k0, k1):
    """The same path in one breath: between frames a and b the tip runs along its arc with a single swell of speed (x^k0 (1-x)^k1) instead of hurrying from key to key."""
    q = np.linspace(a, b, 600); P = np.array([HAND(x) + 2.7 * A.norm(SDIR(x)) for x in q]); l = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); x = (q - a) / (b - a); w = np.cumsum(x ** k0 * (1 - x) ** k1); w = (w - w[0]) / (w[-1] - w[0]); return lambda f: float(np.interp(np.interp(f, q, w), l / l[-1], q))


_down, _rise = _even(13, 42, 1.3, 1.5), _even(42, 72, 3., 2.)                     # the blade sinks to his side; the arm rises, fastest at f60, and floats into the top
beat = lambda f: f if f <= 13 or f >= 72 else _down(f) if f < 42 else _rise(f)


def sword(f): d = A.norm(SDIR(beat(f - .8 * A.ramp(f, 42, 48) * (1 - A.ramp(f, 66, 74))))); e = A.norm(np.cross([0, 1., 0], d)); return chest(f) + HAND(beat(f)) - d * R.SWORD['gripR'], d, R.axis_rot(d, SROLL(f)) @ e          # the hand leads, the steel follows


def perf():
    pt = A.PoseTrack({**R.NEUTRAL, 'pivot': PIV, 'sheathed': 0., 'gripR': 1., 'gripL': 1., 'sw_w': 1., 'handL_w': 1., 'gaze_w': 1., 'blink': 1., 'brow': .5, 'squint': .5, 'pupil': .8, 'mouth': 0., 'smile': -.25, 'fistL': .5})
    pt.move(9, 16, 'out', mouth=.85, throat=.5).move(17, 24, 'out', blink=-.10, squint=0., brow=-.4).move(22, 30, throat=.0).move(26, 38, 'io', mouth=.0, smile=-.35).move(28, 36, 'io', brow=1., squint=.30, pupil=.42).move(34, 40, blink=.04)
    pt.move(18, 26, 'io', gripL=0.).move(24, 40, fistL=.75).move(50, 68, fistL=-.12).move(38, 54, throat=.55).move(57, 64, 'out', mouth=.66, smile=-.9, throat=.10).move(68, 80, 'io', mouth=.92, squint=.40, throat=.30)
    for f, h in ((0, (0, 0, 0)), (12, (-10, 0, 0)), (20, (-14, 3, -3)), (27, (-5, 8, -4)), (38, (9, 38, -6)), (48, (10, 36, -6)), (60, (9, 14, -9)), (72, (7, 0, -11)), (84, (7, 1, -10)), (95, (5, 2, -8))): pt.key(f, head=h)
    pt.key(0, torso=(0, 0, 0)).move(28, 42, torso=(10, -22, 0)).move(46, 70, torso=(-8, 14, 4)).move(82, 95, torso=(-10, 0, 0)).move(44, 70, shR=(-.02, -.02, .14))
    return pt


def low_plate(fr):
    """With the arm straight up the right shoulder plate was pushed through arm and jaw, and its scales stood out of the skin like teeth: it falls back behind the arm on its cords."""
    o, k = fr.out, 'sode.R'; n = len(o['M']); D = np.tile(np.eye(4), (n, 1, 1)); D[:, :3, 3] = [V([.08, .50, 0]) * up(i + fr.f0, 46, 64) for i in range(n)]; o['S'][k] = np.asarray(o['S'][k]) @ D; B = np.array(fr.arm.data.bones[k].matrix_local); C.bake_bone(fr.arm, k, list(range(fr.f0, fr.f0 + n)), R.inv4(B) @ o['S'][k] @ B)


def tuck(fr):
    """The underside of his trunk hangs lower than the seat of the breeches and showed between his thighs as a pale patch (the same as in s12 and s13): it is always covered, so it is pulled up into the cloth."""
    T = next(o for o in fr.coll.all_objects if o.name.startswith('FROG_torso')); v = C.get_verts(T.data); k = v[:, 2] < .96; c = V([0, .045, 1.025]); v[k] = (v[k] - c) * .45 + c; assert T.data.shape_keys is None; T.data.vertices.foreach_set('co', v.astype(np.float32).ravel()); T.data.update()


def build(S):
    st, ram = S.stage(), S.ramen(); pt = perf(); cl = lambda f: max(0, min(95, f))
    def pose(f):
        P = pt.at(f); P['rot'] = tuple(ROT(f)); b = chest(f); P['pos'] = b - [0, 0, PIV]; p, d, e = sword(f); P.update(sw_wpos=p, sw_wdir=d, sw_wedge=e, handL_pin=b + HL(f)); Rr = R.pyr(P['rot'])
        for q, X, limp in (('L', FL, 28.), ('R', FR, 50.)): o = Rr.T @ V(X(f)) + [0, 0, PIV]; P['foot' + q] = o; sh = o - [0, .05, .90]; P[f'foot{q}_rot'] = (limp - math.degrees(math.atan2(-sh[1], -sh[2])), 0, 0)
        P['gaze'] = GAZE(f); P['wind'] = L(V([0, 0, -170.]), V([-46., 26., 22.]), up(f, 12, 46)); return P
    fr = S.frog(pose)
    # the operator tilts up after him, a little late, and lets him settle left of centre
    lag = lambda f: chest(cl(f - 3))[2] * .5 + chest(cl(f))[2] * .5
    AIM = T((0, 7.3), (6, 7.7), (14, 9.6), (24, 11.35), (40, 12.6), (56, 13.2), (72, 13.4), (95, 13.5))
    S.camera(T((0, (-.6, -19.5, 11.5)), (24, (-.2, -18.9, 11.3)), (72, (.8, -18.2, 11.0)), (95, (.9, -18.0, 11.0))), lambda f: V([L(.0, 1.62, up(f, 14, 72)), .6, AIM(f)]), lens=T((0, 37.), (72, 37.), (95, 37.5)), focus=lambda f: fr.world('head', cl(f)) if f > 6 else (*SPOT[:2], 7.), fstop=.07)
    MOON(S); sk = enemy(S)
    if not isinstance(fr.out, dict): return                                         # with a stand-in for Blender the staging ends here
    tuck(fr); fr.plate('R', lambda f, a: L(-6., a, up(f, 21, 27))); low_plate(fr)                             # (both plates hang while he shoots out of the broth; the right one stood out like a stub and dropped within one frame)
    V_ = veils(S, fr)
    broth(S, fr, ram, V_); S.finish(fluid=False, fx=False, light=False); light(S, st, fr)


INK = dict(b=((598, 362), (722, 0), 15.2, 14.2), a=((618, 358), (850, 0), 14.8, 13.5))                                                                     # the two sticks in the ink of s17: tip, a point on the upper edge (960x402), and how deep they stand (he is at 19)


def enemy(S, f=95):
    """The thief, still holding what he stole: two dark poles in the right third, nearer to us than he is, on the last frame exactly where the ink of s17 draws them. When the bowl bursts he flinches, slowly like everything here;
    he creeps back towards the small thing, and draws away from the raised blade."""
    M, h = S.cam_M[f], 18. / S.cam_lens[f]; at = lambda q, D: M[:3, 3] + M[:3, :3] @ V([(q[0] / 480 - 1) * h, (1 - q[1] / 201) * h * 402 / 960, -1.]) * D; J = {k: (at(p, D0), A.norm(at(q, D1) - at(p, D0))) for k, (p, q, D0, D1) in INK.items()}
    jolt = T((0, 0.), (9, 0.), (22, 1., 'out'), (34, .85), (60, 0., 'io'), (95, 0.)); creep = lambda q: up(q, 38, 68) * (1 - up(q, 74, 92)); air = lambda q: V([.05 * math.sin(q * .07), 0, .06 * math.sin(q * .05 + 1.)]) * (1 - up(q, 70, 90))
    return S.sticks(lambda q: {k: (p + V([.35, .3, .62]) * jolt(q) + V([-.50, -.1, -.22]) * creep(q) + air(q), A.norm(d + V([.05, 0, 0]) * jolt(q)), 0.) for k, (p, d) in J.items()})


def MOON(S, f=95, xy=(1010 / 1280 - 1, 1 - 538 / 536), r=452 / 536., dist=66.):
    """Where the lantern moon hangs: on the last frame it stands where the ink sun of s17 will be."""
    M = S.cam_M[f]; h = 18. / S.cam_lens[f]; v = 1072 / 2560; d = A.norm(M[:3, :3] @ V([xy[0] * h, xy[1] * h * v, -1.])); S.moon = (M[:3, 3] + d * dist, dist * h * v * r * (d @ -M[:3, 2])); S.moon_dir = d


# =============================================================================================================================================
# broth
# =============================================================================================================================================
soft = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0, 1))


slow = lambda f: clock(f) if f < 74 else clock(74) + .4 * (clock(f) - clock(74))        # once it has left the steel the sheet ages more slowly than he falls: the last picture is the net, not its crumbs


class Veil:
    """Broth shed by a moving line (the steel, a hem): line(f, U) -> (n, 3), U = 0..1 along it. What leaves the line at time q (0..1 of the emission) takes a share of the line's own velocity with it and flies
    ballistically by the shot's clock, so the sheet IS the history of the movement. It ages as thrown water does: close to the line a clear film crossed by ribs that run with the flow; then the film tears and
    only the ribs are left; then the ribs bead up and part into drops. Along its outer edge it throws fingers that trail like flames."""
    NQ, NU, M = 200, 56, 14

    def __init__(s, name, line, f0, f1, nu=72, nt=200, over=0., keep=.2, slip=None, out=0., lo=0., hi=1., a0=.030, tear=.030, bead=.045, ribs=13, rib=(.030, .062), rim=.050, rag=.05, cusps=(4, 7), fingers=(3, 12), churn=4., flute=.03, pull=.5, seed=0):
        s.__dict__.update(name=name, f0=f0, f1=f1, a0=a0, rim=rim, pull=pull, nu=nu, nt=nt, flute=flute, over=over, line=line, tear=tear, bead=bead, churn=churn); rg = np.random.default_rng(seed); un = rg.uniform; s.t0, s.t1 = clock(f0), clock(f1); s.U = np.linspace(0, 1 + over, s.NU); Q = np.linspace(0, 1, s.NQ); s.tE = L(s.t0, s.t1, Q)
        fi = np.arange(int(f0) - 2, int(f1) + 4); H = V([line(int(f), np.minimum(s.U, 1.)) for f in fi]); E = np.interp(s.tE, _t, _f); k = np.clip(np.floor(E).astype(int) - fi[0], 1, len(fi) - 3); w = (E - fi[k])[:, None, None]; a, b, c, d = (H[k + j] for j in (-1, 0, 1, 2)); s.X = .5 * (2 * b + (c - a) * w + (2 * a - 5 * b + 4 * c - d) * w ** 2 + (3 * b - a - 3 * c + d) * w ** 3)
        ax = s.X[:, int(np.argmin(abs(s.U - 1)))] - s.X[:, 0]; ax /= np.linalg.norm(ax, axis=-1, keepdims=True) + 1e-9; s.W = np.gradient(s.X, s.tE, axis=0) * (keep(s.U)[None, :, None] if callable(keep) else keep) + ax[:, None] * (out * (np.maximum(s.U - .5, 0) + 5. * np.maximum(s.U - 1, 0)))[None, :, None] + (0 if slip is None else V([slip(u) for u in s.U])[None])
        P1 = s.X[-1] * 0 + s.X + s.W * (s.t1 - s.tE)[:, None, None]; m_ = P1[:, int(.65 * s.NU)]; s.al = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(m_, axis=0), axis=1))])                       # centimetres along the flow
        fn = lambda x: x if callable(x) else (lambda q: x + 0 * q); nz = lambda ks, p=.8: (lambda c: lambda x: sum(a * np.cos(2 * math.pi * j * x + ph) for a, j, ph in c))([(un(.5, 1.) / j ** p, j, un(0, 6.3)) for j in ks])
        def edge(f, n, sg): wob, C_ = nz((2, 3, 5, 9)), [((i + un(.15, .85)) / n, rag * un(.5, 1.6), un(.014, .035)) for i in range(n)]; return lambda q: f(q) + sg * (rag * .5 * wob(q) + sum(h * np.exp(-((q - c) / w) ** 2) for c, h, w in C_) - .5 * rag)
        s.lo, s.hi = edge(fn(lo), cusps[0], -1), edge(fn(hi), cusps[1], 1); s.top = nz((1, 2, 3, 5)); s.wv = [(j * un(.85, 1.15), un(0, 6.3), un(.5, 1.) / j ** .6, un(.1, .35), un(0, 6.3)) for j in (2, 3, 5)]
        s.patch = [(un(1, 6), un(.25, 1.1), un(0, 6.3), un(.4, 1.)) for _ in range(9)]; s.gust = [(un(1.5, 8), un(.15, .8), un(0, 6.3), rg.normal(0, 1, 3) * .33) for _ in range(10)]; F2 = lambda: (un(2.6, 5.5), un(0, 6.3), un(1.1, 2.1), un(0, 6.3), un(.24, .40), un(0, 6.3), un(0, 6.3))
        s.ribs = [((k + un(.2, .8)) / ribs, un(*rib), F2(), un(1.5, 4.), un(0, 6.3), un(.1, .9)) for k in range(ribs)]; s.edges = [(e, rim, F2(), 3., 0., 1.) for e in (0., 1.)]
        s.tips = [(c, side, un(5., 11.), un(.30, .95), un(.017, .030), un(-1, 1, 3), un(.4, 1.1)) for side in (0, 1) for c in np.sort(un(.10, .995, fingers[side]))]

    def at(s, q, u, t):
        """Where the parcel (q, u) is at time t, its velocity, its age."""
        x = np.clip(q, 0, 1) * (s.NQ - 1); y = np.clip(u / (1 + s.over), 0, 1) * (s.NU - 1); i, j = np.minimum(x.astype(int), s.NQ - 2), np.minimum(y.astype(int), s.NU - 2); a, b = (x - i)[..., None], (y - j)[..., None]; S_ = lambda X: (X[i, j] * (1 - a) + X[i + 1, j] * a) * (1 - b) + (X[i, j + 1] * (1 - a) + X[i + 1, j + 1] * a) * b
        g = np.maximum(t - L(s.t0, s.t1, np.clip(q, 0, 1)), 0)[..., None]; W = S_(s.W); l = np.interp(q, np.linspace(0, 1, s.NQ), s.al); W = W + s.churn * sum(v * np.cos(2 * math.pi * (ku * u + kl * l) + ph)[..., None] for ku, kl, ph, v in s.gust) * np.clip(g / .02, 0, 1); return S_(s.X) + W * g - V([0, 0, .5 * G]) * g * g, W - V([0, 0, G]) * g, g[..., 0], l

    def cage(s, f):
        t = slow(f); now = float(np.clip((t - s.t0) / (s.t1 - s.t0), 0, 1)); a = np.linspace(0, 1, s.nu)[None]; b = np.linspace(0, 1, s.nt)[:, None]; free = max(0., t - s.t1); K = len(s.tips); F_ = np.zeros((K * s.M * 2, 3)); tau = 2 * math.pi
        if t <= s.t0: P = np.broadcast_to(s.X[0, -1], (s.nt * s.nu + len(F_), 3)).copy(); return P, np.zeros(len(P)), P * 0
        top = now - np.minimum(free * 2.5 * (1 + .6 * s.top(a)), .4) * (free > 0); q = b * np.maximum(top, .02); lo, hi = s.lo(q), s.hi(q); age0 = np.maximum(t - L(s.t0, s.t1, q), 0); back = np.minimum(s.pull * age0 ** .8, .40 * (hi - lo).clip(0)); lo, hi = lo + back, hi - back; wd = (hi - lo).clip(.004); u = np.clip((lo + hi) / 2 - wd / 2 + wd * a, 0, 1 + s.over); P, Vn, g, l = s.at(q, u, t)
        du, dq = np.gradient(P, axis=1), np.gradient(P, axis=0); n = np.cross(du, dq); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; P = P + n * (s.flute * np.clip(g / .02, 0, 1) * sum(am * np.sin(tau * (k * u + .10 * np.sin(tau * r * l + ps)) + ph) for k, ph, am, r, ps in s.wv))[..., None]
        W_ = np.linalg.norm(du, axis=-1).sum(1, keepdims=True); L_ = np.linalg.norm(dq, axis=-1).sum(0, keepdims=True); young = soft(l / .8); film = s.a0 * np.exp(-g / s.tear) * (1 + .30 * sum(am * np.cos(tau * (ku * u + kl * l) + ph) for ku, kl, ph, am in s.patch) / 1.6).clip(.5, 1.6); r = np.where(film > .0135, film, 0.)
        part = .12 + 1.55 * soft((g - .8 * s.tear) / s.bead)
        for c0, r0, (l1, p1, l2, p2, lb, p3, p4), le, pe, on in s.ribs + s.edges:           # ribs with the flow, and the two rims
            edge = le == 3. and on == 1.; c = c0 if edge else c0 + .030 * np.sin(tau * l / l1 + p1) + .016 * np.sin(tau * l / l2 + p2); d = np.abs(a - c) * W_; be = .62 * np.cos(tau * l / lb + 1.3 * np.sin(tau * l / l1 + p3) + p4) + .38 * np.cos(tau * 1.7 * l / lb + p3); en = 1. if edge else (.62 + .5 * np.sin(tau * l / le + pe)).clip(.12, 1.)
            R_ = r0 * en * young * (1 + part * be).clip(0, 2.) * np.minimum(1., .4 + W_ / .8); r = np.maximum(r, R_ * np.exp(-(d / (.95 * r0)) ** 2))
        if free > 0: r = np.maximum(r, s.rim * .8 * (1 + part * np.cos(tau * a * W_ / .33 + 2 * np.sin(5 * a))).clip(0, 1.7) * np.exp(-((1 - b) * L_ / s.rim) ** 2))
        if f > 75: r = r * (1 - up(f, 75, 84) * soft((.18 - a) / .07) * soft((b - .68) / .08))      # the last bit of the lower hem, next to the guard, stayed behind as a straight glass rod: it thins out
        F_r, F_v = np.zeros(len(F_)), np.zeros_like(F_); m = np.linspace(0, 1, s.M)
        for k, (c, side, v, lm, r0, jit, lag) in enumerate(s.tips):                  # fingers: they grow out of the edge, trail behind its flight, thin, and carry a drop at the end
            sl = slice(k * 2 * s.M, (k + 1) * 2 * s.M); ag = t - L(s.t0, s.t1, c)
            if ag <= .002 or c > now: F_[sl] = P[-1, -1]; continue
            row = int(np.clip(c / max(now, 1e-3) * (s.nt - 1), 1, s.nt - 2)); A_, B_ = (P[row, 0], P[row, 3]) if side == 0 else (P[row, -1], P[row, -4]); e = A.norm(A.norm(A_ - B_) + .30 * jit); T_ = A.norm(P[row + 1, 0 if side == 0 else -1] - P[row - 1, 0 if side == 0 else -1]); ln = lm * (1 - math.exp(-v * (ag - .002) / lm)); gone = float(np.clip((ag - .03) / .05, 0, 1))
            pts = A_ + e * (m * ln)[:, None] - T_ * (lag * ln * m ** 1.6)[:, None]; bd = np.cos(tau * m * ln / .26 + 6 * jit[1]); rr = r0 * (1.25 - .55 * m) * (1 + 1.5 * gone * bd).clip(0, 1.9); rr[-1] = r0 * 1.9; rr[-2] = r0 * 1.6; pts[-2] = pts[-1] - A.norm(pts[-1] - pts[-3]) * r0 * .6
            F_[sl] = np.repeat(pts, 2, 0); F_[sl][1::2] += n[row, 0] * .004; F_r[sl] = np.repeat(rr, 2); F_v[sl] = Vn[row, 0 if side == 0 else -1]
        return np.concatenate([P.reshape(-1, 3), F_]), np.concatenate([r.ravel(), F_r]), np.concatenate([Vn.reshape(-1, 3), F_v])

    def faces(s):
        I = np.arange(s.nt * s.nu).reshape(s.nt, s.nu); F = [np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4)]
        for k in range(len(s.tips)): J = s.nt * s.nu + k * 2 * s.M + np.arange(2 * s.M).reshape(s.M, 2); F.append(np.stack([J[:-1, 0], J[:-1, 1], J[1:, 1], J[1:, 0]], -1))
        return np.concatenate(F)


    def bake(s, S, mat, voxel=.017):
        from .. import fluid as FL
        fr = np.arange(int(s.f0) - 1, S.f1 + 2); X = []
        for f in fr: P, r, Vn = s.cage(f); X.append(np.concatenate([P, np.stack([r, r * 0, r * 0], 1), Vn * (slow(f + .5) - slow(f - .5)) * 24]))
        N = len(P); ob = FL._points_mesh(s.name, 3 * N, s.faces(), mat); FL._bake(ob, s.name, np.array(X, np.float32), int(fr[0])); ob.modifiers.new('Skin', 'NODES').node_group = FL._skin_tree(s.name, N, voxel, mat, thin=.007); C.bake_curve(ob, 'hide_render', 0, [int(fr[0]) - 1, int(fr[0]) + 1], [1., 0.], 'CONSTANT'); return ob


def veils(S, fr):
    cl = lambda f: int(max(0, min(95, f)))
    steel = lambda f, U: V([fr.steel(cl(f), .04 + .96 * u) for u in U])                     # (lo: it begins as a thread at the point and opens into a sail; born a hand wide, it made the sword a cleaver)
    return [Veil('veil_steel', steel, 53, 73.5, over=.08, keep=lambda u: .13 + .10 * u, out=2., lo=lambda q: L(.985, L(.80, .16, q ** .8), soft(q / .38)), hi=lambda q: L(.98, 1.04, q), a0=.033, tear=.046, bead=.050, rib=(.034, .068), seed=5)]


def clear(S, fr, ob, r=1.2):
    """The drops hang still for seconds, so they are looked at: none between the lens and his face, no two clinging together, big and tiny ones instead of one size, and round (5 cage points each: centre and axes)."""
    import struct
    from .. import fluid as FL
    m = ob.modifiers['Cache']; raw = open(m.filepath, 'rb').read(); _, _, N, _, _, F = struct.unpack('<12siiffi', raw[:32]); X = np.frombuffer(raw, '<f4', offset=32).reshape(F, N, 3).copy(); f0 = int(m.frame_start); bad = np.zeros(N // 5, bool); k_ = np.exp(np.random.default_rng(N).normal(-.22, .42, N // 5)).clip(.38, 1.5)[None, :, None]
    for k in range(1, 5): X[:, k::5] = X[:, ::5] + (X[:, k::5] - X[:, ::5]) * k_
    at = ob.data.attributes['lod'].data; v = np.empty(len(at), np.float32); at.foreach_get('value', v); at.foreach_set('value', np.minimum(4., v + 1.))
    for i in range(F):
        f = f0 + i
        if not 10 <= f <= S.f1: continue
        M = S.cam_M[f]; q = (X[i, ::5] - M[:3, 3]) @ M[:3, :3]; w = np.maximum(-q[:, 2], 1e-3); h = (fr.world('head', f, (0, -.2, 2.72)) - M[:3, 3]) @ M[:3, :3]; bad |= (w < -h[2]) & (np.hypot(q[:, 0] / w + h[0] / h[2], q[:, 1] / w + h[1] / h[2]) * -h[2] < r)
    for f in range(max(44, f0), min(S.f1, f0 + F - 1) + 1):                         # none in the gap between his legs
        M = S.cam_M[f]; see = lambda P: (np.atleast_2d(P) - M[:3, 3]) @ M[:3, :3]; h, t = see(fr.world('hips', f))[0], see((fr.world('toes.L', f) + fr.world('toes.R', f)) / 2)[0]; q = see(X[f - f0, ::5]); w = np.maximum(-q[:, 2], 1e-3); bad |= (np.abs(q[:, 0] / w - h[0] / -h[2]) * -h[2] < .42) & (q[:, 1] / w < h[1] / -h[2]) & (q[:, 1] / w > (h[1] / -h[2] * .15 + t[1] / -t[2] * .85))
    for f in (16, 24, 34, 46, 58, 72, 84, 95):                                      # and no foam: where two drops cling together the smaller one goes
        i = min(max(f - f0, 0), F - 1); c = X[i, ::5]; R_ = np.mean([np.linalg.norm(X[i, k::5] - c, axis=1) for k in (1, 2, 3)], axis=0); D = np.linalg.norm(c[:, None] - c[None], axis=2) if N // 5 < 4000 else None
        if D is not None: near = (D < 1.25 * (R_[:, None] + R_[None])) & (R_[None] > 1e-4) & (R_[:, None] > 1e-4) & ~bad[None] & ((R_[:, None] < R_[None]) | ((R_[:, None] == R_[None]) & (np.arange(N // 5)[:, None] > np.arange(N // 5)[None]))); bad |= near.any(1)
    s_ = np.linalg.norm(X[:, 1::5] - X[:, ::5], axis=2)
    for j in np.nonzero(s_.max(0) > 1e-5)[0]:                                       # whole from its first frame: the engine lets a free drop swell from a third by the slow clock, so it blinked where its bead let go
        b = int(np.argmax(s_[:, j] > 1e-5)); g = s_[b:b + 9, j].max()
        for i in (range(b, min(b + 8, F)) if b else ()):
            if s_[i, j] >= .93 * g: break
            X[i, 5 * j + 1:5 * j + 5] = X[i, 5 * j] + (X[i, 5 * j + 1:5 * j + 5] - X[i, 5 * j]) * g / s_[i, j]
    for k in range(1, 5): X[:, k::5][:, bad] = X[:, ::5][:, bad]
    FL._bake(ob, ob.name + '_clear', X, f0); print(f'[s16] {ob.name}: {int(bad.sum())} of {N // 5} drops taken out (in front of his face, or clinging together)', flush=True)


def part(S, fr, ob):
    """The jets of the column stand straight under him, and he is not a fountain: from f30 on the broth thins out between his legs, and what stands beneath him ends below his feet."""
    import struct
    from .. import fluid as FL
    m = ob.modifiers['Cache']; raw = open(m.filepath, 'rb').read(); _, _, N, _, _, F = struct.unpack('<12siiffi', raw[:32]); X = np.frombuffer(raw, '<f4', offset=32).reshape(F, N, 3).copy(); f0 = int(m.frame_start); n = N // 3
    for i in range(F):
        f = min(f0 + i, S.f1); k = up(f, 28, 44)
        if k <= 0: continue
        M = S.cam_M[f]; see = lambda P: (np.atleast_2d(P) - M[:3, 3]) @ M[:3, :3]; h = see(fr.world('hips', f))[0]; low = min(fr.world('toes.' + q, f)[2] for q in 'LR') - .45; q = see(X[i, :n]); x = np.abs(q[:, 0] / -q[:, 2] - h[0] / -h[2]) * -h[2]
        X[i, n:2 * n, 0] *= 1 - k * (1 - soft((x - .75) / .45)) * soft((X[i, :n, 2] - low) / .5) * (1 - soft((X[i, :n, 2] - chest(f)[2] - 3.2) / .4))
    FL._bake(ob, ob.name + '_part', X, f0)


def still(S, ob, a=56, last=9.):
    """The last jets under his feet flickered like a flame while everything else hung in the air (f60-95): the rims of the holes in the film run over a net that is coarser than they are, so they jumped from point to point.
    From f56 on the tearing slows down (at most 9 frames of it are left) and stands still with everything else, and what still changes changes by and by: the radii are read from their own, smoothed past."""
    import struct
    from .. import fluid as FL
    m = ob.modifiers['Cache']; raw = open(m.filepath, 'rb').read(); _, _, N, _, _, F = struct.unpack('<12siiffi', raw[:32]); X = np.frombuffer(raw, '<f4', offset=32).reshape(F, N, 3).copy(); f0 = int(m.frame_start); n = N // 3; R = X[:, n:2 * n, 0].copy(); T = np.arange(F) + f0
    c = np.where(np.arange(n) < 5920, np.arange(n) // 20, -99); E = np.round(last + (20. - last) * np.clip((c - 104) / 6, 0, 1) * np.clip((146 - c) / 6, 0, 1), 3)
    for i in range(F):
        f = f0 + i
        if f <= a: continue
        for e in np.unique(E): q = E == e; w = np.exp(-.5 * ((T - (a + e * (1 - math.exp(-(f - a) / e)))) / 1.5) ** 2); X[i, n:2 * n, 0][q] = L(R[i][q], (w / w.sum()) @ R[:, q], up(f, a, a + 6))
    FL._bake(ob, ob.name + '_still', X, f0)


def tear(ob):
    """The tongue of the crown beside him rose as a square pane with a straight upper edge. A notch opens in its lip and two holes in its film, slowly, by the shot's clock (the crown is a net of 296 columns with 20 points each, lip first)."""
    import struct
    from .. import fluid as FL
    m = ob.modifiers['Cache']; raw = open(m.filepath, 'rb').read(); _, _, N, _, _, F = struct.unpack('<12siiffi', raw[:32]); X = np.frombuffer(raw, '<f4', offset=32).reshape(F, N, 3).copy(); f0 = int(m.frame_start); n, k = N // 3, 296 * 20; th = np.repeat(np.arange(296) * 2 * math.pi / 296, 20)
    for j, i, a, v in ((24, 1, 14.5, 6.5), (17, 10, 16.5, 4.6), (31, 12, 18, 4.6)):                                                                          # column, point, first frame, cm per unit of the clock
        for q in range(F):
            g = clock(f0 + q) - clock(a); P, r = X[q, :k], X[q, n:n + k, 0]
            if g > 0: w = .050 + .028 * min(1.5, v * g); e = np.linalg.norm(P - P[j * 20 + i], axis=1) - v * g * (1 + .16 * np.sin(9 * th + j) + .10 * np.sin(P[:, 2] * 6 + i)); X[q, n:n + k, 0] = np.where(e < 0, 0, r + (w - r).clip(0) * np.exp(-(e / (w * 1.1)) ** 2) * (r > .004))
    FL._bake(ob, ob.name + '_torn', X, f0)


def broth(S, fr, ram, V_):
    import bpy
    from .. import fluid as FL
    mat = FL.liquid_mat('fluid_gold', tint=(.98, .68, .16), density=3., body=.035); ram.show_nest(False); f = BREACH - 1; rip = FL.Ripples(S.f0, S.f1, calm=.005, pad=True, time=clock); src = SPOT[:2]; o = []
    for n in ('NORI_1', 'NORI_2', 'NORI_3', 'MENMA', 'NARUTO_2'): ram.ob[n].hide_render = ram.ob[n].hide_viewport = True                                      # they stood between the moon and the broth, and right behind his legs
    q_ = list(range(S.f0 - 1, S.f1 + 2)); [C.bake_vec(o_, 'location', q_, [V(z0) - [0, 0, 1.3 * up(q, 34, 58)] for q in q_]) for n, o_ in ram.ob.items() if n.startswith(('CHASHU', 'EGG')) for z0 in (tuple(o_.location),)]                       # (the tops of meat and egg peeped over the lower edge under his feet)
    PX = V([-6.2, .5]); rip.pad_move = (-30., *PX); ram.mirror(3.8); ram.haze(.10)                                                                             # his seat has drifted off: the middle of the pond belongs to the moon
    for q in ram.floaters: d = V(q.location[:2]) - V(C.PAD_POS[:2]) - PX; q.hide_render = q.hide_viewport = q.hide_render or float(np.hypot(*d)) < C.PAD_R + .45
    o.append(FL.splash('breach', f, src, kind='column', power=1.7, radius=1.15, height=6.2, spray=.6, dirn=(0, 1, 1), time=lambda q: clock(q) - clock(f), f_end=S.f1, ripples=rip, mat=mat))
    o.append(FL.drips('runoff', f + 3, S.f1, FL.body_source(fr, [('toes.R', (-.05, -.25, -.03)), ('foot.R', (0, .05, -.12)), ('toes.L', (.05, -.25, -.03)), ('fing2.L', (.08, 0, -.05)), ('saya', (.5, 1.5, -.45)), ('tailA.7', (.1, .15, -.05)), ('tailB.7', (0, .15, -.05))]), flow=.6, rate=2.5, decay=.16, kick=2., time=clock, ripples=rip, mat=mat))
    o.append(FL.fling('fling', 46, 74, lambda q, u: fr.steel(int(max(0, min(95, q))), u), n=220, size=.024, along=(.25, 1.), throw=.36, out=.18, time=clock, f_end=S.f1, ripples=rip, mat=mat))
    [clear(S, fr, q.drops) for q in o]; part(S, fr, o[0].skin); tear(o[0].skin); still(S, o[0].skin); film = FL.liquid_mat('fluid_film', body=.012, density=2.2); [q.bake(S, film) for q in V_]
    FL.NoodleLift('loot', S._sticks, S.f0, S.f1, start='hang', n=26, s0=2.3, width=1.5, layers=2, length=(8., 10.), sway=.12, floor=ram.noodles, mat=FL.noodle_mat('loot_noodle', pale=.35, tone=(1., .76, .36), glow=.02)).solve().bake(ripples=rip, coat=0, drips=0)      # what he stole, still hanging from the sticks
    rip.drop(2.3, -.05, .13, .30, .30); rip.solve(); X, Y = rip.r[:, None] * np.cos(np.arange(rip.no) * 2 * math.pi / rip.no), rip.r[:, None] * np.sin(np.arange(rip.no) * 2 * math.pi / rip.no); g = lambda x, y, r: np.exp(-((X - src[0] - x) ** 2 + (Y - src[1] - y) ** 2) / r ** 2); cap = lambda x, y, r: np.exp(-((X - src[0] - x) ** 2 + (Y - src[1] - y) ** 2) ** 2 / r ** 4); skin = np.maximum(.52 * g(0, .05, 1.9), np.maximum(cap(-.60, -.22, .66), cap(.60, -.22, .66)))   # the skin of the soup, stretched over two eyes
    for q, h in zip(range(0, 9), (.02, .05, .10, .18, .30, .46, .68, .42, .0)): rip.H[q - S.f0] += (skin * h).astype(np.float32)
    rip.bake(ram); return rip


def light(S, st, fr):
    import bpy
    from .. import fx as FX
    fb = list(range(S.f0 - 2, S.f1 + 3)); cl = lambda f: int(min(max(f, S.f0), S.f1)); c = S.cam_M[95][:3, 3]; moon = lambda: st.red_moon(lambda q: c, lambda q: c + S.moon_dir * 20., size=452 / 536., hold=95, dist=46., lens=S.cam_lens[95])
    moon(); FX.dress(S, 1., only={'motes'}); st.apply(S); moon(); FX.back_haze(bpy.data.objects['RED_MOON'], S.f0, S.f1, fr, .30, streaks=1.7, seed=3)
    for n in ('KIT_steel', 'KIT_tint', 'KIT_bowlware', 'KIT_sticks', 'KIT_print', 'KITGLOW_bottle', 'TRAY', 'TEACUP', 'BOWLSTACK'): st.show(n, False)          # nothing behind him but the moon, the dark and a few bulbs
    st.set(st_moon=.50, st_kitchen=.03, KIT__W=0., st_lantern=.03, st_window=.1, COLD__W=0., st_haze=1.1, KEY__color=(1., .85, .68), KEY__W=90., LAMP__W=2200., FILL__W=70., KICK__W=2000., KICK2__W=1300., RIM_L__W=900., RIM_R__W=60.)
    st.set(f=(5, 20), LAMP__W=9000.); st.set(f=(5, 12), KICK__W=8000., KICK2__W=5000., RIM_L__W=3000., RIM_R__W=600.); st.set(f=(7, 22), KEY__W=2800.); st.set(f=(38, 70), KEY__W=8500., FILL__W=260.)
    foe = [o for o in bpy.data.objects if o.type == 'MESH' and (o.name.startswith('loot') or o.name in {q.name for q in S._sticks.coll.all_objects})]
    for k in ('KEY', 'FILL', 'KICK2'):                                                       # the thief gets no light on his face: a dark shape with a burning edge
        lc = st.lights[k].light_linking.receiver_collection; [lc.objects.link(o) for o in foe]
        for q in lc.collection_objects: q.light_linking.link_state = 'EXCLUDE'
    wet = [o for o in bpy.data.objects if o.type == 'MESH' and (o.name in {q.name for q in fr.coll.all_objects} or o.name.startswith(('veil_', 'breach', 'runoff', 'fling')))]
    # (HALO_R stands where the lacquer of the scabbard mirrors it: it burnt like a second drawn sword)
    for n, p, size, col, W in (('HALO_L', (-7.5, 5.5, 2.6), (1.6, 8.), (.34, .72, 1.), 11000.), ('HALO_R', (8.8, 6.2, 3.2), (1.6, 8.), (1., .55, .22), 8000.), ('HALO_T', (.5, 4.5, 7.5), (6., 1.6), (1., .45, .20), 3500.)):
        l = bpy.data.lights.new(n, 'AREA'); l.shape = 'RECTANGLE'; l.size, l.size_y = size; l.color = col; o = C.link(bpy.data.objects.new(n, l), st.co); o.visible_camera = False; k = bpy.data.collections.new('LL_' + n); [k.objects.link(q) for q in wet if not q.name.startswith(('EYE', 'CORNEA', 'TEAR') + (dict(HALO_L=('breach',), HALO_R=('SAYA',)).get(n, ())))]; o.light_linking.receiver_collection = k
        C.bake_matrix(o, fb, np.array([C.look_at(chest(cl(f)) + V(p), chest(cl(f)) + V([0, 0, .8])) for f in fb])); C.bake_curve(l, 'energy', 0, fb, [W * (.15 + .85 * up(f, 5, 12)) for f in fb])
    l = bpy.data.lights.new('LOOT', 'AREA'); l.shape = 'SQUARE'; l.size = 3.; l.color = (1., .84, .58); o = C.link(bpy.data.objects.new('LOOT', l), st.co); o.visible_camera = False; k = bpy.data.collections.new('LL_LOOT'); [k.objects.link(q) for q in foe if q.name.startswith('loot')]; o.light_linking.receiver_collection = k      # golden egg noodles, even in his hands
    C.bake_matrix(o, [S.f0 - 1, S.f1 + 1], np.array([C.look_at((-2.5, -12., 15.5), (4.6, -4.6, 9.5))] * 2)); C.bake_curve(l, 'energy', 0, fb, [L(30., L(420., 230., up(f, 40, 70)), up(f, 5, 14)) for f in fb])
    # the steel: it flashes as it comes up through the broth, turns black against the moon, and one gleam runs up it and bursts at the point
    def seen(u, d=5.):                                                              # where a lamp must hang for the lens to see it in the flat of the blade, u along it
        def M(f): b, X = fr.steel(f, u(f)), fr.out['sword'][f - fr.f0]; ax, n = X[:3, 2], X[:3, 1]; v = A.norm(b - S.cam_M[f][:3, 3]); r = v - 2 * (v @ n) * n; x = A.norm(ax - r * (ax @ r)); Q = np.eye(4); Q[:3, 0], Q[:3, 1], Q[:3, 2], Q[:3, 3] = x, np.cross(r, x), r, b + r * d; return Q
        return M
    for n, M, size, W in (('STEEL_flat', seen(lambda f: .5), (5.2, 2.2), lambda f: 90. * (.25 + .75 * up(f, 2, 8)) * L(1., .35, up(f, 16, 24) * (1 - up(f, 32, 40))) * L(1., .06, up(f, 50, 64))), ('STEEL_run', seen(lambda f: L(-.15, 1.0, up(f, 60, TOP, 'in'))), (.7, 2.2), lambda f: 220. * up(f, 58, 62) * (1 - up(f, 73, 78)))):
        l = bpy.data.lights.new(n, 'AREA'); l.shape = 'RECTANGLE'; l.size, l.size_y = size; l.color = (1., .93, .82); o = C.link(bpy.data.objects.new(n, l), st.co); o.visible_camera = False; k = bpy.data.collections.new('LL_' + n); [k.objects.link(q) for q in fr.coll.all_objects if q.type == 'MESH' and q.name.startswith('KATANA')]; o.light_linking.receiver_collection = k
        C.bake_matrix(o, fb, np.array([M(cl(f)) for f in fb])); C.bake_curve(l, 'energy', 0, fb, [W(f) for f in fb])
    FX.glint(TOP, lambda q: fr.steel(cl(q), .985), size=.85, dur=14, color=(1., .86, .66), name='GLINT_top')
