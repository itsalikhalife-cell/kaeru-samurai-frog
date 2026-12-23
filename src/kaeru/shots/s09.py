"""s09 Rim run (120 f). One lap of the bowl at full sprint, on a lip half a centimetre wide. The lens flies inside the bowl, ahead of him, looking back and out, so he runs left to right and the whole bar
turns round behind him: storm window, door, kitchen, red lantern, storm window. The enemy strides after him on its two sticks like on stilts: f12, f36, f60, f84, every blow lands in one of his own footprints,
each one fresher than the last. Meanwhile the other stick overtakes him outside, and at f96 it sweeps back across the lip from ahead: he drops into a knee slide, flat on his back, blade trailing on the glaze,
and comes up in the stance that s10 begins with (its first two poses are played here, f118 and f119).
Everything lives in path coordinates: s = centimetres run along the lip (he runs clockwise seen from above, the rim angle falls), n = towards the middle of the bowl (his right, the lens), z = above the lip."""
import functools, math, os, sys
import numpy as np
from .. import anim as A, core as C, poses as PO, props, rig as R
SHOT = dict(id='s09', dur=120, mood='fight')
STABS, SWEEP = (12, 36, 60, 84), 96
R0, TOP, TH0, TH1 = C.BOWL_RIM_R, C.BOWL_RIM_Z, 215., 275.507 - 360.
Q = 1.6                                                                                             # size of the enemy, the same as in s10 and s11
sp = lambda *k: A.Track([(f, v, 'spline') for f, v in k])
key = lambda *k: A.Track([(x[0], x[1], x[2] if len(x) > 2 else 'io') for x in k])


# ---- the path ----------------------------------------------------------------------------------------------------------------------
_v = key((-14, 0.), (-10.5, .0), (-4, .46, 'out'), (0, .49), (11, .49), (13.5, .43, 'out'), (18, .52), (32, .50), (35, .58), (41, .46), (47, .51), (59, .50), (63, .55), (83, .53), (87, .62), (91, .60), (99, .55), (110, .532), (119, .527), (120.4, .38, 'lin'), (124, .2))
_F = np.arange(-14, 124.01, .125); _S = np.concatenate([[0.], np.cumsum([(_v(a) + _v(b)) / 2 * .125 for a, b in zip(_F[:-1], _F[1:])])]); _S -= np.interp(0., _F, _S)
_S *= math.radians(TH0 - TH1) * R0 / np.interp(119., _F, _S)                                        # one lap, exactly into the first frame of s10
def run_s(f): return float(np.interp(f, _F, _S))
def ang(s): return TH0 - math.degrees(s / R0)
def angle(f): return ang(run_s(f))
def tn(s): q = math.radians(ang(s)); return np.array([math.sin(q), -math.cos(q), 0.]), np.array([-math.cos(q), -math.sin(q), 0.])
def W(s, n=0., z=0.): q = math.radians(ang(s)); return np.array([(R0 - n) * math.cos(q), (R0 - n) * math.sin(q), TOP + z])
def D(s, t, n, u): a, b = tn(s); return a * t + b * n + np.array([0, 0, u], float)
def L(s, a, n, z): return W(s) + D(s, a, n, z)                                                       # straight axes at s, for things far from the lip


# ---- footfalls: (first frame of contact, frames on the ground, side, reach of the ankle ahead of the pelvis) -------------------------------
FALLS = [(-14, 3.7, 'R', .18), (-9.6, 3.7, 'L', .20), (-4.8, 3.7, 'R', .20), (0, 3.7, 'L', .20), (4.8, 3.6, 'R', .20), (9.4, 3.3, 'L', .20), (13.6, 2.7, 'R', .20), (17.1, 2.9, 'L', .20), (20.8, 3.5, 'R', .20), (25.4, 3.7, 'L', .22), (30.2, 3.4, 'R', .22), (34.6, 3.4, 'L', .20),
         (41.6, 3.8, 'R', .40), (46.6, 3.7, 'L', .24), (51.6, 3.6, 'R', .22), (56.2, 3.1, 'L', .22), (60., 2.6, 'R', .20), (63.2, 2.7, 'L', .20), (66.6, 3.1, 'R', .22), (70.8, 3.7, 'L', .24), (75.7, 3.6, 'R', .22), (80.4, 3.1, 'L', .22), (84.2, 3.2, 'R', .20), (90., 99., 'L', 1.12)]
PRINT = {12: 0, 36: 30.2, 60: 56.2, 84: 80.4}                                                         # which footprint each blow lands in: two strides behind him, one and a half, one, and the last while the foot is still leaving it
BALL, ANK, TOE = .40, .14, .46
_side = {g: [k for k in FALLS if k[2] == g] for g in 'LR'}
_ank = lambda h: (-BALL * math.cos(math.radians(h)) + (ANK - .05) * math.sin(math.radians(h)), .05 + BALL * math.sin(math.radians(h)) + (ANK - .05) * math.cos(math.radians(h)))     # ankle from the ball when the heel is lifted by h


def _stance(k, f):
    """Ankle (s, z), heel lift and toe bend of a foot standing in footprint k: ball first, a slap, the pelvis passes over it, the heel peels off, the toes push last."""
    u = (f - k[0]) / k[1]; h = 74. * A.ramp(u, .36, 1.02, 'in') + 7. * (1 - A.ramp(f, k[0], k[0] + .8)); a, z = _ank(h); return run_s(k[0]) + k[3] + BALL + a, z, h, h


def _need(h, b): p, t = math.radians(h), math.radians(h - b); return max(ANK * math.cos(p) + BALL * math.sin(p) + TOE * math.sin(t), ANK * math.cos(p) + BALL * math.sin(p), ANK * math.cos(p) - .14 * math.sin(p), .12)   # ankle height at which no part of the foot touches the glaze


def hermite(K, w):
    """Smooth curve through rows (parameter, values...), flat at both ends."""
    i = min(max(j for j in range(len(K)) if K[j][0] <= w + 1e-9), len(K) - 2); g = lambda j, c: K[min(max(j, 0), len(K) - 1)][c]; h = K[i + 1][0] - K[i][0]; u = (w - K[i][0]) / h; out = []
    for c in range(1, len(K[0])):
        m = lambda j: (g(j + 1, c) - g(j - 1, c)) / (g(j + 1, 0) - g(j - 1, 0)) if 0 < j < len(K) - 1 else 0.
        u2, u3 = u * u, u ** 3; out.append((2 * u3 - 3 * u2 + 1) * K[i][c] + (u3 - 2 * u2 + u) * h * m(i) + (3 * u2 - 2 * u3) * K[i + 1][c] + (u3 - u2) * h * m(i + 1))
    return out


def _swing(a, b, f):
    """From footprint a to footprint b: the heel whips up behind, the leg folds and passes under him, the knee drives up in front, the shin reaches and is already coming back as it lands."""
    t0, t1 = a[0] + a[1], b[0]; w = A.clamp((f - t0) / (t1 - t0)); s0, z0, h0, _ = _stance(a, t0); r0, r1 = s0 - run_s(t0), b[3]; big = A.clamp((t1 - t0) / 6.2, .8, 1.25)
    s, z, h = hermite(((0, r0, z0, h0), (.14, r0 - .12, .72, 104.), (.36, -.80, 1.02, 122.), (.56, -.04, .90, 92.), (.76, .54, .72 * big, 36.), (.90, .52 + .10 * big, .38 * big, 6.), (1., r1, _ank(7.)[1], 7.)), w)
    toe = h0 * max(0., 1 - w * 4.) - 10. * math.sin(math.pi * A.clamp((w - .2) / .6)); return run_s(f) + s, max(z, _need(h, toe)), h, toe


def foot(g, f):
    """(ankle s, ankle z, heel lift, toe bend, sideways) of foot g on frame f, while he runs."""
    L = _side[g]; a = [k for k in L if k[0] <= f + 1e-6]
    if not a: return (*_stance(L[0], L[0][0]), 0.)
    a = a[-1]
    if f <= a[0] + a[1]: return (*_stance(a, f), 0.)
    b = next((k for k in L if k[0] > f), None)
    if b is None: return (*_stance(a, a[0] + a[1]), 0.)
    w = (f - a[0] - a[1]) / (b[0] - a[0] - a[1]); return (*_swing(a, b, f), (-.18 if g == 'L' else .18) * math.sin(math.pi * A.clamp(w)))


# ---- what the footfalls do to the pelvis ------------------------------------------------------------------------------------------------------
def _cycle():
    z, yw, rl, pt = [], [], [], []
    for a, b in zip(FALLS[:-1], FALLS[1:]):
        t, T = a[0], b[0] - a[0]; g = 1 if a[2] == 'L' else -1; k = A.clamp((T / 4.8) ** 1.5, .7, 2.1); v = A.clamp((t + 14) / 9.)
        z += [(t + .24 * T, -.085 * k ** .5 * v), (t + (.86 if T < 6 else .72) * T, (.125 * k if T < 6 else .36) * v)]; yw += [(t + .02 * T, -17. * g * v)]; rl += [(t + .34 * T, -6. * g * v)]; pt += [(t + .28 * T, -4. * v), (t + .84 * T, (4. if T < 6 else 11.) * v)]               # the back opens when he is low and folds when he flies: his head hardly bobs
    return [sp(*x) for x in (z, yw, rl, pt)]
_z, _yw, _rl, _pt = _cycle()


# ---- rotation helpers -----------------------------------------------------------------------------------------------------------------------------
def unpyr(M): return np.array([math.degrees(math.asin(A.clamp(M[2, 1], -1, 1))), math.degrees(math.atan2(-M[0, 1], M[1, 1])), math.degrees(math.atan2(-M[2, 0], M[2, 2]))])


def set_foot(P, g, pos, yaw, h, toe):
    """Put the ankle of foot g at world point pos, the foot turned to yaw, its heel lifted by h, the toes bent back by `toe` against the foot. All pitch goes through the heel, so the knee keeps pointing where the foot does."""
    q = P['squash']; Rr = R.pyr(P['rot']); M = R.mat4(Rr, P['pos']) @ np.diag([q ** -.5, q ** -.5, q, 1.]); Rf = R.rz(yaw); ball = np.asarray(pos) - Rf @ R.rx(h) @ np.array([0, BALL, ANK - .05])
    P['foot' + g] = R.ap(R.inv4(M), ball - Rf @ np.array([0, -BALL, .05])); P[f'foot{g}_rot'] = unpyr(Rr.T @ Rf); P['heel' + g] = h; P['toe' + g] = toe - h; P[f'foot{g}_w'] = 0.


# ---- the slide: where the parts of him are, relative to his ground point: (along, inwards, up) -----------------------------------------------------
_ff = lambda g, f: (lambda q: (q[0] - run_s(f), q[4], q[1], q[2], q[3]))(foot(g, f))
LAND_L, KNEE, STAND = 90., 91., 108.
_slL = A.Track([(LAND_L, (1.12, 0., .14, -6., 0.)), (93, (1.16, 0., .14, -5., 0.), 'io'), (104, (1.08, 0., .14, -3., 0.), 'io'), (114, (.95, -.05, .14, 0., 0.), 'io')])           # left foot, flat, ahead
_slR = [(87.2, *_ff('R', 87.2)), (88., -.98, .10, .72, 116., 0.), (88.9, -.80, .12, .84, 128., 0.), (90.1, -.36, .05, .36, 160., 0.), (KNEE, -.16, 0., .12, 172., 0.)]                                                           # right foot folds under him, instep on the glaze
_slR2 = [(103., -.16, 0., .12, 172., 0.), (103.8, -.18, .04, .46, 158., 6.), (104.8, -.40, .10, .78, 122., 10.), (106.2, -.86, .02, .66, 60., 16.), (STAND, -1.10, -.15, .19, 8., 0.)]
_yL, _yR = key((87, -12.), (91, -6.), (104, -8.), (114, -19.5)), key((87, 12.), (91, 4.), (103, 4.), (108, -60.), (114, -75.5))


def feet(f):
    """{'L': (ankle world, yaw, heel, toe), 'R': ...}"""
    s = run_s(f); out = {}
    for g in 'LR':
        if f < (LAND_L if g == 'L' else 87.2): a, z, h, toe, side = foot(g, f); p = W(a, side, z); y = ang(a + .3) + (12. if g == 'R' else -12.)
        else:
            if g == 'L': d, n, z, h, toe = _slL(f)
            elif f < KNEE: d, n, z, h, toe = hermite(_slR, f)
            elif f < 103.: d, n, z, h, toe = _slR[-1][1:]
            elif f < STAND: d, n, z, h, toe = hermite(_slR2, f)
            else: d, n, z, h, toe = A.lerp(np.array(_slR2[-1][1:]), np.array((-1.10, -.188, .196, 8., 0.)), A.ramp(f, STAND, 114))
            p = W(s + d, n, z); y = ang(s + d) + (_yL if g == 'L' else _yR)(f)
        out[g] = (p, y, h, toe)
    return out


# ---- distance of points from the porcelain of the lip ---------------------------------------------------------------------------------------------
def lip_gap(X): r = np.hypot(X[:, 0], X[:, 1]) - R0; return np.hypot(r, X[:, 2] - (TOP - C.BOWL_LIP_R)) - C.BOWL_LIP_R


# ---- the enemy: two sticks held by a hand nobody sees ------------------------------------------------------------------------------------------------
@functools.lru_cache(None)
def prints(F): k = next(x for x in FALLS if x[0] == PRINT[F]); return run_s(k[0]) + k[3] + {12: .22, 36: .22, 60: -.13, 84: .02}[F]          # in the middle of that print, later at its heel, because the foot has only just left


REL = dict(                                                                                          # free flight of the tips, relative to him: (along, inwards, up)
    b=key((-2, (-5.0, -2.6, 5.2)), (4, (-4.3, -1.9, 4.0)), (8.6, (-5.2, -2.6, 5.4)), (12, (-3.4, -.4, 1.), 'in'), (18, (-6., -1.6, 3.4)), (28, (-9., -3., 7.)), (44, (-7.6, -3.4, 7.)), (52.4, (-3.7, -2.0, 4.0)), (56.4, (-4.8, -3.0, 5.6)), (60, (-2., -.4, 1.), 'in'), (66, (-4., -2.4, 3.4)), (73, (-3.4, -5.6, 5.6)), (80, (2.4, -5.0, 4.6)), (86.6, (4.4, -3.4, 3.7)), (91., (4.95, -2.67, 3.3))),
    a=key((-2, (-8., -3.4, 7.)), (14, (-8., -3.2, 7.)), (28, (-4.2, -1.9, 4.1)), (32.4, (-5.2, -2.7, 5.5)), (36, (-2.6, -.4, 1.), 'in'), (43, (-6., -2., 4.)), (54, (-9., -3.4, 7.)), (74, (-4.0, -2.2, 4.5)), (80.4, (-4.2, -2.8, 5.6)), (84, (-1.4, -.4, 1.), 'in'), (91, (-4.6, -2.6, 5.0)), (99, (-5.2, -6.4, 9.0)), (106, (-1., -8.2, 9.0)), (112, (4.6, -6.6, 8.0)), (116, (6.9, -3.6, 6.4)), (121, (5.3, -1.6, 4.0))))
HAND = dict(                                                                                         # the unseen hand: straight axes of the point of the lip where he is
    b=key((-2, (-22., 6., 43.)), (30, (-24., 2., 43.)), (56, (-19., 3., 44.)), (66, (-17., -4., 44.)), (80, (8., -30., 34.)), (89, (30., -34., 20.)), (96, (27., -37., 13.5)), (102, (10., -40., 19.)), (112, (-14., -26., 42.))),
    a=key((-2, (-26., 0., 40.)), (30, (-19., 6., 44.)), (44, (-24., 0., 42.)), (78, (-13., 1., 46.)), (92, (-10., -6., 46.)), (104, (5., -20., 44.)), (116, (15., -24., 42.))))
HOLD = 5.4


# ---- acting tracks: where the face points in the path frame (0 = ahead, minus = over his right shoulder, past the lens), nod, tilt ----------------
face = key((-6, -14.), (4, -12.), (5.6, -14.), (8.8, -100., 'io'), (11.4, -102.), (15.4, -8., 'io'), (24, -16.), (27.6, -12.), (31.2, -112.), (33.4, -110.), (37, -6.), (43, -20.), (51, -14.), (53.8, -114.), (56., -112.), (59.4, -4.), (66, -14.), (74.6, -12.), (77.6, -96.), (79.6, -96.), (82.8, -8.), (87, -2.), (91, -42.), (95.4, -72.), (98.6, -72.), (105, -28.), (112, -44.), (118, -54.))
nod = key((-6, 4.), (5.6, 4.), (9.4, -12.), (12, -8.), (13.4, 12., 'out'), (18, 0.), (27.6, 4.), (31.2, -16.), (33.4, -12.), (37, -10.), (40.8, 0.), (42.6, 14., 'out'), (47, 0.), (51, 4.), (53.8, -12.), (56., -10.), (59.2, -4.), (61.2, 16., 'out'), (66, 6.), (74.6, 8.), (77.6, -8.), (79.6, -6.), (83.6, 4.), (85.4, 10., 'out'), (87.6, -8.), (92, -26.), (95.6, -30.), (98.6, -31.), (104, -14.), (109, 10.), (113, 4.), (118, 0.))
tilt = key((-6, 0.), (6, 0.), (9, 8.), (13.5, -6., 'out'), (18, 0.), (28, -2.), (32, 9.), (37, -4.), (42, 5.), (47, 0.), (55, 8.), (60.5, -7., 'out'), (66, -2.), (78, 6.), (82, 0.), (85.5, -6., 'out'), (89.6, 0.), (95.2, -42.), (98.6, -43.), (104.6, -4.), (109, 5.), (118, 0.))
gaze_k = [(8., 12.6, 'b'), (30., 35.4, 'a'), (52.8, 57.4, 'b'), (76.6, 81.4, 'a'), (85.6, 101., 'b')]                       # when his eyes are on the enemy, and on which stick
blink = key((-6, 0.), (5.6, 0.), (7., .85, 'in'), (8.8, -.20, 'out'), (12, -.22), (13.2, .95, 'out'), (14.2, .95), (16.2, .0), (27.6, 0.), (29.2, .85, 'in'), (31., -.22, 'out'), (34, -.22), (35.6, .5, 'in'), (37.4, -.25, 'out'), (41, -.1), (42.4, .92, 'out'), (43.2, .92), (45.4, 0.), (50.4, 0.), (52., .85, 'in'), (53.8, -.22, 'out'), (60.2, -.25), (61.4, .95, 'out'), (62.4, .95), (64.2, -.05), (74.6, 0.), (76.2, .8, 'in'), (77.8, -.24, 'out'), (81, -.24), (82.4, -.1), (84.2, -.15), (85.2, .9, 'out'), (85.8, .9), (87.2, -.25, 'out'), (96.6, -.25), (97.9, .9, 'out'), (98.8, .9), (100.8, -.15, 'out'), (105, .0), (118, 0.))
wide = key((-6, 0.), (7, 0.), (9, 1., 'out'), (12, 1.), (15, 0.), (29, 0.), (31, 1., 'out'), (39, .9), (43, 0.), (53, 0.), (55, 1., 'out'), (61, 1.), (65, 0.), (76.4, 0.), (78, 1., 'out'), (81, 1.), (83.6, .4), (86.4, 1.2, 'out'), (97, 1.1), (103, .3), (108, 0.))    # fright: brows up, pupils small
jaw = key((-6, .10), (8, .10), (10, .22, 'out'), (12, .20), (13.4, .42, 'out'), (18, .12), (29, .12), (32, .28), (36, .34, 'out'), (40, .40), (42.6, .10, 'out'), (52, .14), (56, .34), (60.4, .56, 'out'), (64, .20), (75, .14), (79, .34), (84.6, .5, 'out'), (86.4, .30), (88, .62, 'out'), (91.4, .30), (95, .10), (98.6, .10), (101, .34), (107, .10), (112, .0), (118, 0.))
handL = key((58, (.88, -.18, -.62)), (61.4, (1.30, -.55, .42), 'out'), (64, (1.34, -.10, .30)), (69, (.88, -.18, -.62)), (87, (.88, -.18, -.62)), (90, (.95, -.85, -.30)), (95, (.95, -.05, -1.0)), (99, (.95, -.15, -.95)), (104, (.85, -.90, -.36)), (109, (.2, -.85, -.35)))
wr = lambda f: 1 - A.ramp(f, 86.8, 90.6)                                                              # how much he is still running
hz = key((84, 0.), (88., .15, 'out'), (91.4, -.46, 'in'), (93., -.40, 'out'), (95.6, -.47), (100, -.47), (107, -.52), (112, -.36), (118, -.34))
hy = key((86, .04), (91, .10), (101, .10), (107, .0), (118, .10))
hp = key((84, 25.), (88, 10.), (92, -34.), (96, -46.), (99, -43.), (105, -2.), (110, 14.), (118, 4.))
hyw = key((86, 0.), (92, 0.), (96, -10.), (106, -14.), (118, -6.))
tp = key((84, 33.), (88.4, 14.), (93, -30.), (96.4, -48.), (99, -44.), (104.5, 6.), (109.5, 20.), (118, -6.))
tyw = key((86, 0.), (92, 10.), (97, 14.), (106, -10.), (118, -14.))
trl = key((86, 0.), (94, -4.), (104, 6.), (118, 4.))
turn = key((86, 0.), (92, -14.), (98, -16.), (108, -34.), (118, -29.5))
lean = key((59, -13.), (62, -25., 'out'), (67, -9.), (71, -13.), (84, -13.), (92, -6.), (104, -4.), (114, 0.))     # f60: the blow lifts the glaze under his heel, he nearly goes into the soup
trip = key((59.6, 0.), (62, 1., 'out'), (68, 0.))
SP = key((-14, (-.54, 1.05, 1.06)), (85, (-.54, 1.05, 1.06)), (89, (-.88, 1.02, 1.10)), (93, (-.92, 1.20, .70)), (99, (-.90, 1.22, .60)), (106, (-.95, .98, .84)), (112, (-.86, .82, .93)), (118, (-.951, .537, .95)))
SD = A.Track([(-14, (-.95, .10, .16)), (85, (-.95, .10, .16)), (89, (-.96, .0, .10), 'io'), (92, (-.95, -.20, -.22), 'io'), (107, (-.95, -.20, -.22), 'io'), (113, (-.94, -.10, .10), 'io'), (118, (-.938, -.260, .231), 'io')], kind='dir')      # SP and SD end exactly on the blade of s10 at f-2 (its axes stand 8 degrees further round the rim), else the point of the blade clicks 100 px sideways at f118
SE = A.Track([(-14, (0., .2, -1.)), (86, (0., .2, -1.)), (92, (-.2, .1, -1.), 'io'), (107, (-.2, .1, -1.), 'io'), (118, (.1, .3, -1.), 'io')], kind='dir')


@functools.lru_cache(None)
def nxt():
    from . import s10
    return s10.act()['pose']


# ---- the blade on the glaze -------------------------------------------------------------------------------------------------------------------
DRAG = (92., 107.)
_ed = None


def edge_pts(p, d, e):
    """World points along the cutting edge of a katana held at p (middle of the handle), pointing along d, edge towards e."""
    global _ed
    from . import s10
    if _ed is None: _ed = s10.edge(np.linspace(.3, .995, 60))
    return np.asarray(_ed) @ s10.frame(d, e).T + p




@functools.lru_cache(None)
def drag(f):
    """Direction of the blade that lays its point on the lip behind him, exactly touching; and the point that touches."""
    s = run_s(f); q = SP(f); h = W(s + q[0], q[1], q[2]); e = D(s, *SE(f))
    def aim(z):
        a, b = q[0] - 2.95, q[0] - 1.5
        for _ in range(24): m = (a + b) / 2; a, b = (m, b) if np.linalg.norm(W(s + m, .06, z) - h) > 2.86 else (a, m)
        return A.norm(W(s + a, .06, z) - h)
    a, b = -.5, 1.2
    for _ in range(26): m = (a + b) / 2; a, b = (m, b) if lip_gap(edge_pts(h, aim(m), e)).min() < 0. else (a, m)
    d = aim(b); X = edge_pts(h, d, e); return d, X[int(lip_gap(X).argmin())]
def grip_up(f):
    """The right thigh throws the skirt plate up in front of his fist: the fist rides over it, once per stride."""
    v = 0.
    for i, k in enumerate(FALLS):
        a = 5.4 if k[0] - FALLS[i - 1][0] > 6. else 3.6
        if k[2] == 'R' and k[0] > 0 and k[0] - a < f < k[0] + 1.4: v = max(v, math.sin(math.pi * (f - k[0] + a) / (a + 1.4)) ** 2)
    return .30 * v
wd = lambda f: A.ramp(f, DRAG[0] - 1.6, DRAG[0]) * (1 - A.ramp(f, DRAG[1], DRAG[1] + 3.))


def pose(f):
    if f >= 117.99: return {**nxt()(f - 120.), 'gripL': 0., 'gripSaya': 1.}                                                            # the cut: s10's own first poses
    s = run_s(f); w = wr(f); jolt = max(A.pulse(f, x, 1., 7) * k for x, k in zip(STABS, (.7, .8, 1., 1.2))); P = {**{k: (np.array(v, float) if isinstance(v, tuple) else v) for k, v in R.NEUTRAL.items()}, 'sheathed': 0., 'gripR': 1., 'brow': 1., 'squint': .30, 'pupil': .62, 'smile': -.25}
    # body
    P['pos'] = W(s); P['rot'] = np.array([0., ang(s) + turn(f), lean(f)]); P['hip'] = np.array([0., hy(f), .02 * w + _z(f) * w - .05 * jolt * w + (hz(f) if f > 84 else 0.)]); P['hip_rot'] = np.array([hp(f) + .4 * _pt(f) * w, (_yw(f) - 3.) * w + hyw(f), _rl(f) * w]); P['torso'] = np.array([tp(f) + _pt(f) * w + 15. * trip(f), (-1.7 * _yw(f) - 8.) * w + tyw(f), -.8 * _rl(f) * w + trl(f)]); P['squash'] = 1. + .12 * _z(f) * w
    # head: held in the path frame, the body works underneath it
    Rc = R.pyr(P['rot']) @ R.pyr(P['hip_rot']) @ R.pyr(P['torso']); P['head'] = unpyr(Rc.T @ R.rz(ang(s) + face(f)) @ R.rx(nod(f)) @ R.ry(tilt(f) - 6. * w))
    q = A.clamp(wide(f), 0, 1.2); P['blink'] = blink(f); P['brow'] = 1. - 1.1 * q; P['squint'] = (.30 + .12 * A.ramp(f, 104, 114)) * (1 - min(q, 1.)); P['pupil'] = .62 - .20 * q; P['mouth'] = jaw(f) * (1 + .25 * math.sin(f * 1.31) * w); P['smile'] = -.25 - .30 * q - .10 * A.ramp(f, 104, 114)
    g = W(s + 9., -.5, 1.6); g = A.lerp(g, np.array([-8., -13.3, 14.2]), A.ramp(f, 103, 112))
    for a, b, k in gaze_k:
        u = A.ramp(f, a - 1.2, a + .6) * (1 - A.ramp(f, b - .6, b + 1.6))
        if u > 0: T, d_, _ = enemy(round(f, 3))[k]; g = A.lerp(g, T + d_ * (1.2 if f < 90 else 2.6), u)
    P['gaze'] = g; P['gaze_w'] = 1.
    # feet
    for g, (p, y, h, toe) in feet(f).items(): set_foot(P, g, p, y, h, toe)
    P['kneeL'] = P['kneeR'] = 14.
    # sword low behind, left hand on the scabbard
    bob = _z(f - 1.) * w; P['sw_w'] = 1.; p = np.array(SP(f)); d = np.array(SD(f)); P['sw_wpos'] = W(s + p[0], p[1], p[2] + .8 * bob + grip_up(f) * w); P['sw_wdir'] = A.norm(D(s, *d) + [0, 0, .5 * _z(f - 1.5) * w]); P['sw_wdir'] = A.norm(A.lerp(P['sw_wdir'], drag(round(f, 3))[0], wd(f))) if wd(f) > 0 else P['sw_wdir']; P['sw_wedge'] = D(s, *SE(f))
    P['gripSaya'] = max((1. - A.ramp(f, 87, 89.5)) * (1 - A.ramp(f, 59.4, 60.8) * (1 - A.ramp(f, 66.5, 70))), A.ramp(f, 104, 110)); P['gripL'] = 0.
    P['handL'] = np.array(handL(f)); P['fistL'] = .15
    t, n = tn(s); low = A.ramp(f, 88, 92) * (1 - A.ramp(f, 101, 106)); P['wind'] = (-t + n * .25 * low + np.array([0, 0, .12 + .75 * low])) * (95. + 40. * low - 25. * A.ramp(f, 100, 118))
    return P


@functools.lru_cache(None)
def _nib():
    th, z = np.meshgrid(np.linspace(-math.pi, math.pi, 48, endpoint=False), np.r_[0., .004, .012, .03, .06, .10, .15, .22, .32, .45, .65, .9]); r = props.stick_r(th, z); return np.stack([r * np.cos(th) + props.claw_dx(z), r * np.sin(th), z], -1).reshape(-1, 3) * Q


def seat(T, d, roll):
    """Lift a tip standing at T so that its lacquer just touches the lip."""
    X = _nib() @ props.stick_matrix(T, d, roll)[:3, :3].T + T; a, b = -.3, .6
    for _ in range(18): m = (a + b) / 2; a, b = (m, b) if lip_gap(X + [0, 0, m]).min() < 0 else (a, m)
    return T + np.array([0, 0, b])


@functools.lru_cache(None)
def enemy(f):
    """{'a': (tip, direction, roll), 'b': ...}: the tips fly along with him, then stop dead in his footprints while the hand goes on."""
    s = run_s(f); out = {}
    for k in 'ab':
        r, h = REL[k](f), HAND[k](f); H = L(s, *h); T = W(s + r[0], r[1], r[2])
        if k == 'b' and f > 91.:                                                                      # the sweep: across the lip against his run, then up and away
            sw = key((91., (6.0, -1.2, 3.3)), (SWEEP - 3, (5.0, .5, 2.25), 'in'), (SWEEP, (-1.15, .75, 2.09), 'lin'), (SWEEP + 3, (-7.4, .3, 2.5), 'lin'), (105, (-11., -1.6, 6.), 'out'), (116, (-8., -5.4, 13.)), (122, (-7.6, -6., 14.)))(f); T = L(s, *sw)
        for F in STABS:
            if (F in (12, 60)) != (k == 'b') or not F - 3.4 < f < F + 14: continue
            g = W(prints(F), 0., 0.); u = A.ramp(f, F - 3.4, F, 'in3') if f <= F else 1 - A.ramp(f, F + HOLD, F + 14, 'io'); T = A.lerp(T, g, u)
            if f >= F: q = f - F; H = H + (tn(s)[0] * math.sin(q * 2.3 + .4) + tn(s)[1] * math.sin(q * 1.9)) * 1.5 * math.exp(-q / 3.2)
            if u > 0: d = A.norm(H - T); T = T + (seat(g, d, props.flat_roll(d, tn(s)[1] + np.array([0, 0, .3]))) - g) * u
        d = A.norm(H - T); out[k] = (T, d, props.flat_roll(d, tn(s)[1] + np.array([0, 0, .3])))
    return out


_at = lambda s, z=0.: tuple(map(float, W(s, 0., z)))
EVENTS = [(0, 'run', dict(until=87))] + [(int(k[0]) if float(k[0]).is_integer() else k[0], 'step', dict(foot=k[2], pos=_at(run_s(k[0]) + k[3]))) for k in FALLS if 0 <= k[0] < LAND_L] + [(f, 'stab', dict(i=i, stick='baba'[i], pos=_at(prints(f)))) for i, f in enumerate(STABS)] + [(int(LAND_L), 'land', dict(pos=_at(run_s(LAND_L) + 1.1))), (int(KNEE), 'skid', dict(until=107, pos=_at(run_s(KNEE)))), (SWEEP, 'sweep', dict(stick='b', pos=_at(run_s(SWEEP), 2.2))), (int(STAND), 'step', dict(foot='R', pos=_at(run_s(STAND) - 1.1)))]
SINK = dict(NORI_1=(0, 0, -3.5), NORI_2=(0, 0, -4.2), NORI_3=(0, 0, -3.2), MENMA=(0, 0, -1.75), NARUTO_2=(0, 0, -1.5), EGG_A=(0, 0, -.45), EGG_B=(0, 0, -1.0), CHASHU_3=(0, 0, -1.10), CHASHU_2=(0, 0, -.75), CHASHU_1=(0, 0, -.30))
_smooth = np.convolve(np.pad([run_s(f) for f in range(-10, 131)], 6, mode='edge'), np.exp(-.5 * (np.arange(-6, 7) / 2.6) ** 2) / np.exp(-.5 * (np.arange(-6, 7) / 2.6) ** 2).sum(), 'valid')
cam_s = lambda f: float(np.interp(f, np.arange(-10, 131), _smooth))


def camera():
    """(psi: degrees ahead of him, distance, height), aim (along, up), lens"""
    psi = key((-2, 36.), (30, 28.), (60, 34.), (84, 24.), (95, 12.), (100, 13.), (119, 27.)); dist = key((-2, 7.4), (14, 8.2), (40, 7.8), (62, 7.6), (84, 8.0), (95, 6.7), (101, 7.0), (107, 7.5), (110, 7.3), (119, 5.9)); z = key((-2, 1.4), (30, 1.6), (60, 1.4), (84, 1.3), (95, .80), (119, .90))
    aim = key((-2, (.65, 2.0)), (11, (-.65, 2.05)), (22, (.3, 1.95)), (35, (-.75, 2.12)), (40, (-.4, 2.25)), (47, (.3, 1.95)), (59, (-.65, 2.05)), (70, (.4, 1.90)), (83, (-.45, 2.05)), (88.4, (-.1, 2.3)), (94, (.15, 1.35)), (100, (-.45, 1.45)), (104.5, (-.35, 1.78)), (109, (-.1, 1.95)), (119, (.45, 2.22))); lens = key((-2, 22.), (86, 22.), (95, 24.), (109, 25.), (119, 28.))
    def eye(f): s = cam_s(f); t, n = tn(s); a = math.radians(psi(f)); return W(s) + dist(f) * (math.sin(a) * t + math.cos(a) * n) + [0, 0, z(f)]
    def tgt(f): s = cam_s(f); a = aim(f); return W(s + a[0], 0., a[1])
    return eye, tgt, lens


# ---- my own effects ---------------------------------------------------------------------------------------------------------------------------------
STICK = {12: 'b', 36: 'a', 60: 'b', 84: 'a'}


def floor(x, y):
    """What chips and sparks fall on: the lip, the broth (they go under), the counter."""
    r = math.hypot(x, y); return TOP if abs(r - R0) < .24 else C.BROTH_Z - .7 if r < R0 else 0.


def lip_point(s, a):
    """A point of the glaze: s along the lip, a = centimetres round its little circle, towards the lens."""
    q = a / C.BOWL_LIP_R; return W(s, C.BOWL_LIP_R * math.sin(q), C.BOWL_LIP_R * (math.cos(q) - 1.))


def scar(F, seed):
    """What a blow leaves in the glaze: a chip of raw white clay and hair cracks that run away from it, from frame F on."""
    rg = np.random.default_rng(seed); s0 = prints(F); V, Fc, k = [], [], 0; up = lambda p: A.norm(p - W(s0, 0., -C.BOWL_LIP_R) * np.array([1., 1., 1.]))
    def ribbon(P, w):
        nonlocal k
        for i, (s, a) in enumerate(P):
            j = min(i + 1, len(P) - 1); h = max(j - 1, 0); d = np.array(P[j]) - np.array(P[h]); d = d / (np.linalg.norm(d) + 1e-9); q = w * (1 - i / (len(P) - .6)) ** .7
            for e in (-1, 1): m = lip_point(s - d[1] * q * e, a + d[0] * q * e); c = lip_point(s, a) * 0 + W(s, 0., -C.BOWL_LIP_R); V.append(m + A.norm(m - c) * .004)
        Fc.extend((k + 2 * i, k + 2 * i + 1, k + 2 * i + 3, k + 2 * i + 2) for i in range(len(P) - 1)); k += 2 * len(P)
    n = int(rg.integers(6, 9)); th = np.sort(rg.uniform(0, 1, n) * .7 + np.arange(n)) / n * 2 * math.pi
    for t in th:
        L_ = rg.uniform(.5, 1.7) * (1. if abs(math.cos(t)) > .5 else .55); m = 12; P = [(s0 + .10 * math.cos(t), .10 * math.sin(t))]; q = t
        for i in range(m): q += rg.normal(0, .34); q = t + (q - t) * .8; P.append((P[-1][0] + math.cos(q) * L_ / m, P[-1][1] + math.sin(q) * L_ / m))
        ribbon(P, .017)
        if rg.uniform() < .7: j = int(rg.integers(3, 8)); q = t + rg.choice([-1, 1]) * rg.uniform(.5, .9); B = [P[j]]; [B.append((B[-1][0] + math.cos(q) * L_ * .06, B[-1][1] + math.sin(q + rg.normal(0, .3)) * L_ * .06)) for _ in range(7)]; ribbon(B, .010)
    crack = C.mesh_obj(f'CRACK_{F}', np.array(V), Fc, None, C.simple_mat('crack', (.055, .040, .030), .8), smooth=False)
    m = 22; t = np.linspace(0, 2 * math.pi, m, endpoint=False); r = .20 * (1 + .34 * np.convolve(np.tile(rg.normal(size=m), 3), [.25, .5, .25], 'same')[m:2 * m]); Q = [lip_point(s0, 0.) + np.array([0, 0, .002])]; c = W(s0, 0., -C.BOWL_LIP_R)
    for u in (.55, 1.): Q += [(lambda p: p + A.norm(p - W(s0 + x * u, 0., -C.BOWL_LIP_R)) * (.006 if u == 1. else .003))(lip_point(s0 + x * u, y * u * .8)) for x, y in zip(r * 1.25 * np.cos(t), r * np.sin(t))]
    F3 = [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)] + [(1 + i, 1 + m + i, 1 + m + (i + 1) % m, 1 + (i + 1) % m) for i in range(m)]; clay = C.Mat('clay'); nz = clay.node('TexNoise', Vector=clay.coord('Object'), Scale=26., Detail=4.)['Fac']; clay.bsdf(**{'Base Color': clay.mix(nz, (.62, .55, .46), (.90, .87, .81)), 'Roughness': .9}); hole = C.mesh_obj(f'SCAR_{F}', np.array(Q), F3, None, clay.mat, smooth=False)
    for o in (crack, hole): o.visible_shadow = False; C.bake_visible(o, [F - 1, F], [False, True])


def ripple_air(S, F, seed):
    """The tip bends the air: a bow wave in front of it while it falls, a ring that opens from the blow; the blow itself is a clean picture (in a sharp frame the pane shows a second stick). One pane that faces the lens and only refracts where the wave is."""
    k = STICK[F]; fr = list(range(F - 4, F + 8)); Ms = []
    for f in fr:
        T, d, _ = enemy(float(f))[k]; e = S.cam_M[int(A.clamp(f, -1, S.dur))][:3, 3]; v = A.norm(e - T); o = T + v * .75; y = A.norm(d - v * (d @ v)); Ms.append(R.mat4(np.stack([np.cross(y, v), y, v], 1), o))
    h = 3.4; ob = C.mesh_obj(f'AIR_{F}', [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [(0, 1, 2, 3)], None, None, smooth=False); C.bake_matrix(ob, fr, np.array(Ms))
    m = C.Mat(f'air_{F}'); p = m.node('SeparateXYZ', Vector=m.coord('Object')); x, y = p['X'], p['Y']; M = m.math
    def anim(name, vals): n = m.nt.nodes.new('ShaderNodeValue'); n.name = name; n.outputs[0].default_value = vals[0]; C.bake_curve(m.nt, f'nodes["{name}"].outputs[0].default_value', 0, fr, vals); return n.outputs[0]
    bow = anim('bow', [A.clamp(1 - abs(f - (F - .6)) / 2.2) if f < F else 0. for f in fr]); ring = anim('ring', [math.exp(-(f - F) / 1.7) * (f > F) for f in fr]); rad = anim('rad', [.35 + 2.7 * (1 - math.exp(-max(f - F, 0) / 3.4)) for f in fr])
    wave = lambda d, w: (lambda q: M('MULTIPLY', q, M('EXPONENT', M('MULTIPLY', M('MULTIPLY', q, q), -1.))))(M('DIVIDE', d, w))
    d1 = M('SUBTRACT', M('ADD', y, .38), M('MULTIPLY', M('MULTIPLY', x, x), .85)); g = M('MULTIPLY', M('MULTIPLY', wave(d1, .17), bow), M('EXPONENT', M('MULTIPLY', M('MAXIMUM', y, 0.), -.75))); nx = M('MULTIPLY', x, -1.7); ln = M('SQRT', M('ADD', M('MULTIPLY', nx, nx), 1.))
    r = M('SQRT', M('ADD', M('ADD', M('MULTIPLY', x, x), M('MULTIPLY', y, y)), 1e-6)); part = M('MULTIPLY', m.maprange(y, -.15, .35, 0., 1., smooth=True), m.maprange(m.node('TexNoise', Vector=m.vmath('SCALE', m.vmath('NORMALIZE', m.coord('Object')), .9 + .1 * seed), Scale=1.6, Detail=1.)['Fac'], .36, .60, .12, 1., smooth=True)); h2 = M('MULTIPLY', M('MULTIPLY', wave(M('SUBTRACT', r, rad), .20), ring), part)
    tx = M('ADD', M('DIVIDE', M('MULTIPLY', g, nx), ln), M('DIVIDE', M('MULTIPLY', h2, x), r)); ty = M('ADD', M('DIVIDE', g, ln), M('DIVIDE', M('MULTIPLY', h2, y), r)); size = M('SQRT', M('ADD', M('MULTIPLY', tx, tx), M('MULTIPLY', ty, ty)))
    t = m.node('VectorTransform', dict(vector_type='VECTOR', convert_from='OBJECT', convert_to='WORLD')); m.set(t.n, 0, m.node('CombineXYZ', X=tx, Y=ty, Z=0.)[0]); N = m.vmath('NORMALIZE', m.vmath('ADD', m.node('NewGeometry')['Incoming'], m.vmath('SCALE', t[0], .80)))
    glass = m.node('BsdfRefraction', Color=(1, 1, 1), Roughness=0., IOR=1.33, Normal=N); bell = lambda d, w: M('EXPONENT', M('MULTIPLY', M('POWER', M('DIVIDE', d, w), 2.), -1.))
    glow = M('ADD', M('MULTIPLY', M('MULTIPLY', bell(M('SUBTRACT', r, rad), .06), M('MULTIPLY', ring, part)), .32), M('MULTIPLY', M('MULTIPLY', M('MULTIPLY', bell(d1, .06), bow), M('EXPONENT', M('MULTIPLY', M('MAXIMUM', y, 0.), -1.6))), .30)); add = m.nt.nodes.new('ShaderNodeAddShader'); m.nt.links.new(glass[0], add.inputs[0]); m.nt.links.new(m.node('Emission', Color=(1., .90, .78, 1.), Strength=glow)[0], add.inputs[1])      # the front of the wave catches the light, like the edge of a drop
    m.surface(m.mixshader(m.maprange(size, .012, .03), m.node('BsdfTransparent')['BSDF'], add.outputs[0])); m.mat.diffuse_color = (1, 1, 1, 0.); ob.data.materials.append(m.mat)
    ob.visible_shadow = ob.visible_diffuse = ob.visible_glossy = ob.visible_transmission = False; C.bake_visible(ob, [fr[0] - 1, fr[0], fr[-1], fr[-1] + 1], [False, True, True, False])


def shin(f): fr_ = f; s = run_s(f); return W(s - .10, .02, .02)                                       # where the right shin guard grinds along the glaze


SPLASH = {12: (-.45, 1.10, 1.45), 36: (-.55, 1.05, 1.40), 60: (-.65, 1.05, 1.40), 84: (-2.0, .85, 1.15)}         # each blow shakes the wall of the bowl and the broth leaps, always behind him: (offset along the lip, power, reach)


def waves(S, ram):
    from .. import fluid as FL
    FL.PREFIX = os.environ.get('FL_TAG', '') + S.id; rip = FL.Ripples(S.f0, S.f1, calm=.006)
    for i, F in enumerate(STABS): d, pw, h = SPLASH[F]; s = prints(F); q = W(s + d, 1.5, 0.); sp_ = FL.splash(f'stab{i}', F, q[:2], kind='slam', power=pw, radius=.62, reach=h, dirn=D(s, -.55, .12, -.8), ripples=rip, voxel=.040); [ride(S, o, sp_.f0, sp_.f1, .85) for o in sp_.objs]
    rip.solve(); rip.bake(ram)


def bounce(S, st, fr, W0=250.):
    """Before the kitchen every lamp stands behind him and his face sinks into the bokeh: a white card runs along next to the lens and gives him back the light of the window. Only him, not the glaze."""
    import bpy
    k = list(range(S.f0 - 1, S.f1 + 2)); L_ = bpy.data.lights.new('L_CARD', 'AREA'); L_.shape = 'DISK'; L_.size = 4.5; L_.color = (1., .93, .84); o = bpy.data.objects.new('L_CARD', L_); st.co.objects.link(o); o.visible_camera = o.visible_glossy = o.visible_transmission = False
    head = [fr.world('head', min(max(f, 0), S.dur - 1), (0, -.3, 2.6)) for f in k]; C.bake_matrix(o, k, np.array([C.look_at(h + D(run_s(f), 4.2, 6.5, 4.6), h) for f, h in zip(k, head)])); C.bake_curve(L_, 'energy', 0, k, [W0 * A.ramp(f, 14, 36) * (1 - A.ramp(f, 62, 84)) for f in k])
    c = bpy.data.collections.new('LL_CARD'); [c.objects.link(q) for q in fr.coll.all_objects if q.type == 'MESH']; o.light_linking.receiver_collection = c


def lens_at(S, t):
    """The camera the way Blender moves it between two frames."""
    from mathutils import Matrix
    i = int(math.floor(t)); w = t - i; a, b = S.cam_M[i], S.cam_M[min(i + 1, S.f1 + 1)]; qa, qb = (Matrix(np.asarray(m)[:3, :3].tolist()).to_quaternion() for m in (a, b)); qb = -qb if qa.dot(qb) < 0 else qb
    q = qa * (1 - w) + qb * w; q.normalize(); return R.mat4(np.array(q.to_matrix()), np.asarray(a)[:3, 3] * (1 - w) + np.asarray(b)[:3, 3] * w)


def ride(S, ob, f0, f1, k=1.):
    """The lens races along with him, so whatever stays behind in the world is dragged sideways over the picture and broth, chips and sparks turn into hay. This object goes k of the way with the lens while the shutter is open; on the full frame it stands exactly where it belongs."""
    assert np.allclose(np.array(ob.matrix_basis), np.eye(4)) and ob.parent is None, ob.name
    t, M = [], []
    for f in range(max(int(f0), S.f0), min(int(f1), S.f1) + 1):
        I = R.inv4(lens_at(S, f)); q = k(f) if callable(k) else k
        for d in (-.25, 0., .25): t.append(f + d); M.append(lens_at(S, f + q * d) @ I)
    C.bake_matrix(ob, t, np.array(M)); ob.cycles.use_motion_blur = True; return ob


def streaks(S, name, a, b, at, dirn, n, v=46., life=.20, spread=26., width=.0062, gain=1., inherit=.35, watts=90., wild=1.9, seed=0, K=7):
    """Sparks the way a camera sees them: each one is a point, and its streak is the way it runs across the PICTURE while the shutter is open. (fx.sparks draws the way through the world and the racing lens smears that sideways into straw.)
    a, b: first and last frame of birth; at(f): the contact; dirn: mean direction along the path; v: cm/s; wild: how far the odd one leaves the cone."""
    from .. import fx
    g = np.random.default_rng(seed + sum(map(ord, name))); te = a + (b - a) * (np.arange(n) + g.uniform(0, 1, n)) / n; lf = life * np.exp(g.normal(0, .5, n)); heat = g.uniform(.72, 1.12, n); wd = width * g.uniform(.6, 1.35, n); P, V = np.empty((n, 3)), np.empty((n, 3))
    for i in range(n):
        s = run_s(te[i]); d = A.norm(D(s, *dirn)); e = A.norm(np.cross(d, [.3, .5, .81])); u = np.cross(d, e); th = math.radians(spread) * math.sqrt(g.uniform()) * (wild if g.uniform() < .16 else 1.); ph = g.uniform(0, 6.283)
        P[i] = np.asarray(at(te[i]), float) + g.normal(size=3) * .012; V[i] = (d * math.cos(th) + (e * math.cos(ph) + u * math.sin(ph)) * math.sin(th)) * v * math.exp(g.normal(-.1, .45)) + tn(s)[0] * (run_s(te[i] + .5) - run_s(te[i] - .5)) * 24. * inherit
    dt = 1 / 480.; T = int(lf.max() / dt) + 2; H = np.empty((T, n, 3)); zc = TOP - C.BOWL_LIP_R; B = g.uniform(.3, .55, n)
    for q in range(T):
        H[q] = P; V *= math.exp(-3. * dt); V[:, 2] -= 420. * dt; P = P + V * dt; r = np.hypot(P[:, 0], P[:, 1]) - R0; z = zc + np.sqrt(np.maximum(C.BOWL_LIP_R ** 2 - r * r, 0.)); h = (np.abs(r) < C.BOWL_LIP_R - .01) & (P[:, 2] < z + .008) & (P[:, 2] > zc) & (V[:, 2] < 0); P[h, 2] = z[h] + .008; V[h, 2] *= -B[h]; V[h, :2] *= .8
    F = list(range(max(int(math.floor(a)), S.f0), min(int(math.ceil(b + lf.max() * 24)) + 1, S.f1) + 1)); x = np.linspace(0, 1, K); prof = np.array([.35, .8, 1., 1., 1., .85, .40]); Ps, Ds = [], []
    for f in F:
        t = f + (x - .5) * (.20 if f in STABS else .5); age = np.clip((t[None] - te[:, None]) / 24., 0, lf[:, None]); on = age[:, -1] > age[:, 0] + 1e-6; q = age / dt; i0 = np.minimum(q.astype(int), T - 2); w = (q - i0)[..., None]; J = np.arange(n)[:, None]; X = H[i0, J] * (1 - w) + H[i0 + 1, J] * w
        tc = np.where(on[:, None], te[:, None] + age * 24., f); m = np.clip((tc - f) / .25, -1, 1); L0 = lens_at(S, f); E = {c: L0 @ R.inv4(lens_at(S, f + .25 * c)) for c in (-1, 1)}; Y = X.copy()                    # where the lens saw it at that instant
        for c in (-1, 1): M = E[c]; Y += (X @ M[:3, :3].T + M[:3, 3] - X) * np.clip(m * c, 0, 1)[..., None]
        k = age / lf[:, None]; ht = heat[:, None] * (1 - k) ** .8; r = wd[:, None] * prof * (.5 + .5 * np.clip(ht, 0, 1)) * on[:, None]; Ps.append(fx._sweep(Y, r, 4).reshape(-1, 3)); Ds.append(np.stack([np.repeat(ht * on[:, None], 4, 1).ravel(), np.tile(np.repeat(x, 4), n), np.repeat(k, 4, 1).ravel()], -1))
    m = C.Mat('fx_' + name); c = m.node('SeparateXYZ', Vector=m.attr('fx')['Vector']); hot = m.math('MULTIPLY', c['X'], m.maprange(c['Y'], 0., .85, .42, 1.)); ends = m.math('MULTIPLY', m.maprange(c['Y'], 0., .14, 0., 1., smooth=True), m.maprange(c['Y'], 1., .88, 0., 1., smooth=True)); one = m.math('SUBTRACT', 1., m.node('NewGeometry')['Backfacing'])
    col = m.ramp(hot, [(0., (.55, .020, .001)), (.30, (1., .14, .004)), (.58, (1., .36, .030)), (.85, (1., .66, .22)), (1., (1., .88, .62))]); mat = fx._emissive(m, col, m.math('MULTIPLY', m.math('MULTIPLY', m.math('ADD', m.math('MULTIPLY', m.math('POWER', hot, 3.), 34. * gain), m.math('MULTIPLY', hot, 4. * gain)), ends), one)); fx._layers(48); m.mat.diffuse_color = (1, .7, .3, 1)
    ob = fx.anim_mesh('STREAKS_' + name, np.array(Ps), np.array(Ds), fx._repeat_faces(fx._grid_faces(K, 4, True), n, K * 4), mat, F[0], blur=False); C.bake_visible(ob, [F[0] - 1, F[0], F[-1], F[-1] + 1], [False, True, True, False]); ride(S, ob, F[0], F[-1])
    G = list(range(int(a) - 1, min(int(b) + 7, S.f1) + 1)); fx._flash('STREAKLIGHT_' + name, G, [np.asarray(at(min(max(f, a), b)), float) + A.norm(D(run_s(f), *dirn)) * .3 for f in G], [watts * (.75 + .25 * math.sin(f * 2.7 + seed)) * (1. if a - .5 <= f <= b else 0. if f < a else math.exp(-(f - b) / 1.7)) for f in G], (1., .62, .28), None); return ob


def steel(S, st, fr, w):
    """In s08 his blade turned to wood and here to pink copper: at its mirror angle hang the orange and the pink lamps. While w(f) is 1 they are dark for the blade alone (from each of them a twin takes over that nothing but the blade sees) and it mirrors a large cool card, near both of its facets but never quite on them (as in s10). While w is 0 nothing at all changes. s08 calls this from the somersault on, so it runs through the cut."""
    F = list(range(S.f0 - 1, S.f1 + 2)); on = np.array([float(w(f)) for f in F]); L = st._light('BLADE', 'RECTANGLE'); L.data.size, L.data.size_y, L.data.color = 44., 30., (.70, .85, 1.); st._link(L, [fr.sword]); Ms = []
    for k in ('KICK', 'GLINT', 'RIM_R', 'SLASH_R'):
        o = st.lights[k]; q = o.light_linking.receiver_collection; q.objects.link(fr.sword); q.collection_objects[-1].light_linking.link_state = 'EXCLUDE'; a = o.data.animation_data; c = C._bag(o.data).fcurves.find('energy') if a and a.action else None; e = np.array([c.evaluate(f) if c else o.data.energy for f in F])
        t = o.copy(); t.data = o.data.copy(); t.name = t.data.name = o.name + '_BLADE'; st.co.objects.link(t); t.data.animation_data_clear(); st._link(t, [fr.sword]); C.bake_curve(t.data, 'energy', 0, F, e * (1. - on))
    for f in F: g = min(max(f, S.f0), S.f1); K = fr.out['sword'][g - fr.f0]; m = K[:3, 3] + K[:3, 2] * 1.6; v = A.norm(S.cam_M[g][:3, 3] - m); n = A.norm(K[:3, 1] * (1. if K[:3, 1] @ v > 0 else -1.) - .13 * K[:3, 0]); r = A.norm(2 * (n @ v) * n - v + .10 * K[:3, 2]); Ms.append(C.look_at(m + r * 30., m, up=K[:3, 2]))
    C.bake_matrix(L, F, np.array(Ms)); C.bake_curve(L.data, 'energy', 0, F, 2400. * on); return L


def dressing(S, st, fr):
    import bpy
    from .. import fx
    for o in bpy.data.objects:                                                                       # a drinks fridge that does not shine through his hand (as in s08)
        if o.name.startswith('FRIDGE'): a = o.data.attributes['glow'].data; v = np.empty(4 * len(a), np.float32); a.foreach_get('color', v); v = v.reshape(-1, 4); v[:, :3] *= .2; a.foreach_set('color', v.ravel())
    for i, F in enumerate(STABS):
        s = prints(F); hit = W(s, 0., .02); q = 1. + .10 * i
        o = ride(S, fx.chips(f'stab{i}', F, hit, D(s, -.30, .34, 1.), 22 + 4 * i, power=1.05 * q, floor=floor, seed=i + 3, size=.80, dust=.35, spread=52.), F - 1, F + 40, .85)
        if F == STABS[-1]: C.bake_visible(o, [F - 1, F, SWEEP - 1, SWEEP], [False, True, True, False])      # all splinters but one have left the picture by then: that one fell past the window at f96 and f97 like a scratch on the film
        streaks(S, f'stab{i}', F - .2, F + .45, lambda f, h=hit: h, (-.50, -.10, .8), 90, v=46. * q, spread=48., life=.17, inherit=0., watts=60. * q, seed=i)
        scar(F, i); ripple_air(S, F, i); st.flash(F, hit + D(s, -.25, .5, .6), (1., .70, .42), 420. * q, 3.5, size=.25, gloss=False)
    streaks(S, 'blade', *DRAG, lambda f: drag(round(float(A.clamp(f, *DRAG)), 2))[1], (-.94, -.05, .30), 620, v=54., spread=22., wild=1.35, gain=.7, seed=5, watts=105.)
    streaks(S, 'shin', KNEE, 103.5, shin, (-.95, .10, .22), 260, v=42., spread=22., wild=1.35, gain=.7, life=.17, seed=6, watts=55.)
    fx.sword_trail(fr, 86, 118, gain=.6); fx.steam(0, S.dur - 1, .42, frog=fr, shot=S, near=(4.5, 12.))                    # near: as in s08, no veil between the lens and him, so the cut stays invisible


flap = key((89.6, 0.), (91, 30.), (92, 66.), (95, 90.), (97.4, 90.), (100, 76.), (101, 58.), (102, 34.), (104, 6.), (106, 0.))


def lay_plate(fr, keys=True):
    """During the slide the back plate of his skirt folds out flat on the glaze and is dragged along (the hinge of the rig knows nothing about the lip)."""
    h = fr.solver.HG['skirt.B']; p, ax = np.array(h['p'], float), np.cross([0, 0, -1.], np.array(h['out'], float)); H, S = fr.out['S']['hips'], fr.out['S']['skirt.B'].copy(); F = list(range(fr.f0, fr.f0 + len(S)))
    for i, f in enumerate(F):
        a = flap(f)
        if a <= 0: continue
        M = R.inv4(H[i]) @ S[i]; now = math.degrees(math.acos(A.clamp((np.trace(M[:3, :3]) - 1) / 2, -1, 1))); S[i] = H[i] @ R.mat4(p=p) @ R.mat4(R.axis_rot(ax, max(a, now))) @ R.mat4(p=-p)
    fr.out['S']['skirt.B'] = S
    if keys: B = np.array(fr.arm.data.bones['skirt.B'].matrix_local); C.bake_bone(fr.arm, 'skirt.B', F, R.inv4(B) @ S @ B)


def keep_out(fr, sk, keys=True):
    """The cloth of the rig knows neither porcelain nor lacquer: every link of ribbons, sash and cape that ends up inside the lip or a stick is pushed out to its surface, the links keep their length."""
    sv = fr.solver; N = len(fr.out['M'])
    for k, c in sv.CH.items():
        n = c['n']; gap = .20 if k.startswith("cape") else .15 if k.startswith("tail") else .06; T = {i: fr.out['S'][f'{k}.{i}'].copy() for i in range(n)}; hit = False
        for j in range(N):
            f = fr.f0 + j; M = fr.out['M'][j]; Lk = [T[i][j] @ sv.rest[f'{k}.{i}'] for i in range(n)]; q = np.array([l[:3, 3] for l in Lk] + [Lk[-1][:3, 3] + Lk[-1][:3, 1] * c['seg']]); X = q @ M[:3, :3].T + M[:3, 3]; X0 = X.copy(); seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
            for _ in range(6):
                r = np.hypot(X[:, 0], X[:, 1]); cc = np.stack([X[:, 0] / r * R0, X[:, 1] / r * R0, 0 * r + TOP - C.BOWL_LIP_R], 1); v = X - cc; d = np.linalg.norm(v, axis=1); m = d < C.BOWL_LIP_R + gap; m[0] = False; X[m] = cc[m] + v[m] / d[m, None] * (C.BOWL_LIP_R + gap)
                if k.startswith('cape'): m = np.abs(r - R0) < .9; m[0] = False; X[m, 2] = np.maximum(X[m, 2], TOP + .10)           # a sheet cannot hang on both sides of the lip: it lies on top
                for w in 'ab':
                    t, a = sk.tip(w, max(f, -1)), sk.axis(w, max(f, -1)); s = (X - t) @ a; v = X - t - s[:, None] * a; d = np.linalg.norm(v, axis=1); rr = np.array([sk.radius(max(x, 0.)) for x in s]) + gap; m = (s > -.02) & (d < rr); m[0] = False; X[m] += v[m] / np.maximum(d[m, None], 1e-6) * (rr - d)[m, None]
                if not (np.abs(X - X0).max() > 1e-6): break
                for i in range(n): e = X[i + 1] - X[i]; l = np.linalg.norm(e); X[i + 1] = X[i] + e / l * seg[i]
            if np.abs(X - X0).max() < 1e-6: continue
            hit = True; Mi = R.inv4(M); q = X @ Mi[:3, :3].T + Mi[:3, 3]; x = Lk[0][:3, 0]
            for i in range(n): L_ = sv._link(q[i], q[i + 1], x); x = L_[:3, 0]; T[i][j] = L_ @ R.inv4(sv.rest[f'{k}.{i}'])
        if not hit: continue
        for i in range(n):
            b = f'{k}.{i}'; fr.out['S'][b] = T[i]
            if keys and b in fr.arm.pose.bones: B = np.array(fr.arm.data.bones[b].matrix_local); C.bake_bone(fr.arm, b, list(range(fr.f0, fr.f0 + N)), R.inv4(B) @ T[i] @ B)


def knee_skin(fr, ref=100):
    """Under the shin guard he has no skin: it ends in an open, jagged edge just inside the upper rim (frog_B, Limbs.build), and behind the knee this edge hangs on the thigh by a third. With the leg stretched out in the slide
    the thigh pulled it out of the guard: a torn leaf over the blue cloth. From f95 to f106 a shape key (made in the pose of frame ref) leads the skin behind the left knee through a funnel into the guard; all other frames stay as they are."""
    import bpy
    ob = next(o for o in fr.coll.all_objects if o.name.split('.')[0] == 'FROG_legs'); me = ob.data; V = C.get_verts(me).astype(float); r = fr.solver.rest; kn = r['shin.L'][:3, 3]; l = A.norm(r['foot.L'][:3, 3] - kn); j = np.nonzero((V[:, 0] > 0) & (np.linalg.norm(V - kn, axis=1) < .5) & (V[:, 2] > .36))[0]
    N = {g.index: R.inv4(fr.out['S']['shin.L'][ref - fr.f0]) @ fr.out['S'][g.name][ref - fr.f0] for g in ob.vertex_groups if g.name in fr.out['S']}; M = np.array([sum(N[g.group] * g.weight for g in me.vertices[int(n)].groups) for n in j]); X = np.einsum('nab,nb->na', M[:, :3, :3], V[j]) + M[:, :3, 3] - kn          # where the skin is, seen from the shin
    k = X @ l; q = X - k[:, None] * l; d = np.linalg.norm(q, axis=1); over = lambda k: .03 * np.logaddexp(0, (d - .118 - 1.8 * np.maximum(.03 - k, 0)) / .03); k = k + over(k)          # how far the skin stands out of the funnel (k centimetres down the shin), with a soft edge: that much it moves down and in
    D = np.zeros_like(V); D[j] = np.linalg.solve(M[:, :3, :3], (kn + k[:, None] * l + q * (1 - over(k) / d)[:, None] - M[:, :3, 3])[..., None])[..., 0] - V[j]; E = np.array([e.vertices[:] for e in me.edges]); E = np.concatenate([E, E[:, ::-1]]); n = np.bincount(E[:, 0], minlength=len(V))[:, None]
    for _ in range(10): m = np.zeros_like(D); np.add.at(m, E[:, 0], D[E[:, 1]]); D = (D + m / n) / 2                                                       # no ripples in the highlight
    ob.shape_key_add(name='Basis'); ob.shape_key_add(name='knee', from_mix=False).data.foreach_set('co', (V + D).astype(np.float32).ravel()); v = key((94.3, 0.), (95.9, 1.), (105.3, 1.), (106.7, 0.)); t = np.arange(94., 107.01, .1); C.bake_curve(me.shape_keys, 'key_blocks["knee"].value', 0, t, [v(x) for x in t])


def build(S):
    # he is baked from f-11 on: ribbons and cape come out of the run-up of s08, so that they hang the same on both sides of the cut
    st = S.stage(); st.place('HASHI_BOX', (-52., -27.5, 0)); ram = S.ramen(); ram.show_nest(False); fr = S.frog(pose); fr.bake(pose, -11, S.f1); lay_plate(fr, S.mode != 'fast'); sk = S.sticks(enemy); sk.rescale(Q); keep_out(fr, sk, S.mode != 'fast')
    if S.mode != 'fast': knee_skin(fr)
    eye, tgt, lens = camera(); S.camera(eye, tgt, lens=lens, focus=lambda f: fr.world('head', max(0, min(119, f)), (0, -.5, 2.8)), fstop=.16, shake=[(12, .7), (36, .9), (60, 1.1), (84, 1.4)], handheld=.5)
    if S.mode == 'fast': return
    for n, d in SINK.items(): ram.ob[n].delta_location = d                                            # what stands between the lens and him goes down until only its top flies past
    if '--raw' in sys.argv: return
    ks = list(range(S.f0 - 1, S.f1 + 2)); C.bake_curve(S.sc, 'render.motion_blur_shutter', 0, ks, [.05 if f in STABS else next((w for d, w in ((5, .2), (6, .35)) if any(b < f <= b + d for b in STABS)), .5) for f in ks], 'CONSTANT')      # one clean picture on every blow. (Not S.crisp: whoever is held still in the world is smeared by a lens that runs along with him)
    if S.mode == 'check': S.finished = True; return
    bare = next(o for o in fr.coll.all_objects if o.name.split('.')[0] == 'FROG_torso').data; bare.materials.append(C.simple_mat('s09_cloth', (.018, .032, .125), .8)); [setattr(p, 'material_index', len(bare.materials) - 1) for p in bare.polygons if p.center.z < .95]      # in the slide his bare body showed between the legs of the shorts: down there it is cloth
    waves(S, ram); S.finish(fluid=False, fx=False); bounce(S, st, fr); dressing(S, st, fr); steel(S, st, fr, lambda f: 1. - A.ramp(f, 10, 18))
