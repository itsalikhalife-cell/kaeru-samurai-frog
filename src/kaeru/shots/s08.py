"""s08 First strike (72 f). The end of waiting. f0 two lacquer towers cock back over him, he sinks and never takes his eyes off them; f11 he is gone, f12 they hit the spot where he stood: the fish cake
flips like a tossed coin, the broth stands up in a crown. The lens leaps with him: time stretches, one forward somersault over the pond, the whole bar turning round behind him from the warm kitchen
to the cold window; f41 his face comes round again and looks for the lip before his feet do. f48 porcelain. Knees, spine, head, ribbons; one long skid; and he looks back up at what missed him. f62 he runs,
and the lens is already flying where s09 flies: the cut into s09 cannot be seen, body, enemy, camera and even the hand that holds it run on through it.
One clock (`clock`) drives everything that falls: him, the pad, every drop. His centre of mass flies a true parabola, the body turns around it, slow when long, fast when small."""
import math
import sys
import numpy as np
try: import bpy; from mathutils import Matrix
except ImportError: bpy = None
from .. import anim as A, core as C, fluid as FL, fx as FX, props, rig as R
from . import s09
from .s07 import END
SHOT = dict(id='s08', dur=72, mood='fight')
UP, SLAM, DOWN = 11, 12, 48                                                                         # his toes leave the pad, the blow, his foot finds the lip
Q = 1.6                                                                                             # size of the enemy, as in s09, s10, s11
HOME = np.array([0, C.PAD_POS[1] + .1, C.PAD_TOP])
G = 981. * .0625                                                                                    # the film's gravity, the same the drops of fluid.py obey
vec = lambda *v: np.array(v, float)
key = lambda *k: A.Track([(x[0], x[1], x[2] if len(x) > 2 else 'io') for x in k])
spl = lambda *k: A.Track([(f, v, 'spline') for f, v in k])


# ---- one clock: real time on the ground, stretched at the top of the arc ---------------------------------------------------------------------
RATE = key((13, 1.), (18, .30), (32, .30), (40, 1.))
_F = np.arange(-14, 90.01, .125); _T = np.concatenate([[0.], np.cumsum([RATE((a + b) / 2) * .125 for a, b in zip(_F[:-1], _F[1:])])]); _T -= np.interp(SLAM, _F, _T)
def clock(f): """Film seconds since the blow."""; return float(np.interp(f, _F, _T)) / 24.


# ---- his centre of mass (mostly head), for a true flight -------------------------------------------------------------------------------------------
SOL = R.Solver(); _j = lambda b: SOL.rest[b][:3, 3]
MASS = [('head', vec(0, .05, 2.80), 3.4), ('chest', vec(0, .02, 1.62), 1.1), ('hips', vec(0, .05, 1.0), .8)] + [(b + g, _j(b + g), m) for g in 'LR' for b, m in (('loarm.', .16), ('hand.', .08), ('shin.', .24), ('foot.', .20))]
def com(P):
    o = SOL.solve({**P, 'pos': (0, 0, 0)}); return sum(m * R.ap(o['M'], R.ap(o['S'][b], p)) for b, p, m in MASS) / sum(m for *_, m in MASS)


def to_chest(P, p, d, e):
    """A sword given in the world, as the chest-space channels that hold it there."""
    o = SOL.solve(P); Rr = R.pyr(P['rot']); c = o['G']['chest']; T = c[:3, :3].T; return dict(sw_pos=T @ (R.ap(R.inv4(o['M']), p) - c[:3, 3]), sw_dir=T @ Rr.T @ A.norm(d), sw_edge=T @ Rr.T @ A.norm(e))


def face(P, yaw, nod, tilt=0.):
    """Hold the head in the world, whatever the body does underneath."""
    P['head'] = s09.unpyr((R.pyr(P['rot']) @ R.pyr(P['hip_rot']) @ R.pyr(P['torso'])).T @ R.rz(yaw) @ R.rx(nod) @ R.ry(tilt)); P['look_w'] = 0.; return P


# ---- the lip: s09's path coordinates (s along the lip, n towards the lens, z up), so that the last frame is s09's frame -1 ------------------------
REST = s09.run_s(-14); S0 = REST - 2.0                                                               # where the skid ends and begins
W, D = s09.W, s09.D
slide = key((DOWN, S0), (60, REST, 'out'))
def path(f): return slide(f) if f < 60 else s09.run_s(f - 72)


def sole(a, h):
    """(ankle s, ankle z, pitch, toe bend) of a foot whose flat ankle stands at a, heel lifted by h degrees about the ball."""
    c, q = math.cos(math.radians(h)), math.sin(math.radians(h)); return a + s09.BALL * (1 - c) + (s09.ANK - .05) * q, .05 + s09.BALL * q + (s09.ANK - .05) * c, h, h


def ground():
    """From the first touch of the lip to the first strides of s09."""
    b = {**R.NEUTRAL, 'sheathed': 0., 'gripR': 1., 'brow': 1., 'squint': .40, 'pupil': .50, 'smile': -.25, 'sw_w': 1., 'gaze_w': 1.}
    pt = A.PoseTrack({**b, 'hip': (0, .10, -.04), 'hip_rot': (2, -8, 0), 'torso': (12, -14, 0), 'handL': (.95, -.75, .40), 'fistL': .1, 'squash': 1.06})
    pt.move(48, 51, 'out', hip=(0, .20, -.54), hip_rot=(12, -16, 0), squash=.86).move(48.8, 52.2, 'out', torso=(26, -20, 0)).move(48, 52.5, 'out', handL=(.92, -.86, .32))                      # feet, knees, spine ...
    pt.move(51.5, 56, 'io', squash=1.02).move(52.5, 59, 'io', hip=(0, .12, -.28), torso=(12, -20, 0)).move(57, 62, 'io', hip=(0, .06, -.22), hip_rot=(16, -10, 0)).move(56, 61.5, 'io', handL=(.70, -.60, -.30), gripSaya=1.).move(50.5, 54, 'io', kneeR=45.)
    pt.move(48.4, 50, 'out', blink=.62, mouth=.10, squint=.8).move(51, 54, 'io', blink=0., mouth=0., squint=.40)
    lean = key((48, -14.), (52.5, 5., 'io'), (58, 0.)); roll = key((48, 3.), (52, -7., 'out'), (60, -8.)); turn = key((48, 12.), (53, 4., 'out'), (59, 0.))
    yaw = key((48, -6.), (52, -20.), (55, -22.), (58.4, -80.), (61.2, -80.), (65.5, -12.)); nod = key((48, 24.), (50.5, 2., 'io'), (53.2, 13., 'out'), (56, -2.), (58.8, -15.), (61.2, -15.), (65.5, 4.)); tilt = key((48, 0.), (52, 5.), (58.4, -7.), (65, 0.))          # ... and the head last
    # feet: the front one reaches ahead and touches first; both slide; the front one ends where s09 finds it, the rear one pushes off
    aL = s09.run_s(-9.6) + s09.FALLS[1][3] - path(60); aL = key((48, 1.10), (51, 1.02, 'out'), (60, aL)); aR = key((48, -.62), (51, -.90, 'out'), (60, -.84)); hR = key((48, 10.), (49.3, 30., 'in'), (51, 56., 'out'), (59, 48.)); up = key((48, .34), (49.3, 0., 'in'))
    # blade: trailing low behind
    H = key((48, (-.62, .92, 1.75)), (51, (-.86, .98, .86), 'out'), (56, (-.84, .96, 1.10)), (61, (-.62, .95, 1.06))); B = A.Track([(48, vec(-.80, .10, .58)), (52, vec(-.97, .12, .06), 'out'), (57, vec(-.93, .16, .30), 'io'), (62, vec(-.95, .10, .18), 'io')], 'dir')

    def pose(f):
        P = pt.at(f); s = path(f); w = A.ramp(f, 60.5, 67.); N = s09.pose(f - 72) if w > 0 else None
        P['pos'] = W(s); P['rot'] = vec(lean(f), s09.ang(s) - 360. + turn(f), roll(f)); lift = math.sin(math.pi * A.clamp((f - 62.) / 8.)); P['sw_wpos'] = W(s + H(f)[0], *H(f)[1:]); P['sw_wdir'] = A.norm(D(s, *B(f))); P['sw_wedge'] = D(s, 0., .2, -1.)
        if N:
            N['rot'] = N['rot'] - [0, 360., 0]
            for k in ('rot', 'hip', 'hip_rot', 'torso', 'squash', 'kneeL', 'kneeR', 'brow', 'squint', 'pupil', 'smile', 'sw_wpos', 'sw_wdir', 'sw_wedge', 'wind', 'handL', 'fistL', 'mouth', 'blink'): P[k] = A.lerp(np.asarray(P[k], float), np.asarray(N[k], float), w) if np.ndim(P[k]) else A.lerp(P[k], N[k], w)
        P['sw_wpos'] = np.asarray(P['sw_wpos'], float) + W(s, .20 * lift, .22 * lift) - W(s)     # the grip clears the skirt plate that the thigh lifts
        face(P, s09.ang(s) - 360. + yaw(f), nod(f), tilt(f))
        if N: P['head'] = A.lerp(P['head'], N['head'], w)
        foe = vec(-1.5, -4.5, 13.); g = A.lerp(A.lerp(W(s + 2.2, 0., 0.), W(s + 9., .5, 1.), A.ramp(f, 49, 51)), foe, A.ramp(f, 54.5, 57.5)); P['gaze'] = A.lerp(g, N['gaze'], A.ramp(f, 61, 64)) if N else g
        for k in 'LR':
            a, z, p, toe = sole(s + aL(f), 0.) if k == 'L' else sole(s + aR(f), hR(f)); side = 0.
            if k == 'R': z += up(f)
            if N: a9, z9, p9, t9, s_9 = s09.foot(k, f - 72); v = A.ramp(f, 60.5, 65.5); a, z, p, toe, side = (A.lerp(x, y, v) for x, y in ((a, a9), (z, z9), (p, p9), (toe, t9), (side, s_9))); z += .30 * math.sin(math.pi * v) * (k == 'R')
            s09.set_foot(P, k, W(a, side, z), s09.ang(a + .3) - 360. + (12. if k == 'R' else -12.), p, toe)
        return P
    return pose


# ---- the flight --------------------------------------------------------------------------------------------------------------------------------------
YAW = spl((UP, -34.), (17, -34.), (24, -46.), (33, -76.), (41, -100.), (DOWN, s09.ang(S0) - 360. + 10.))
TWIST = key((12.5, 0.), (18.5, -46.), (33, -46.), (41, 0.))                                          # in the dive he turns his face and his chest to the lens
SIZE = key((29.5, 2.6), (33.5, 1.), (38, 1.), (42, 1.5), (47, 2.2))                          # moment of inertia: long, small, long
_w = np.array([RATE(f) / SIZE(f) if UP <= f <= DOWN else 0. for f in _F]); _w = np.concatenate([[0.], np.cumsum((_w[1:] + _w[:-1]) / 2)]); _w /= _w[-1]
def spin(f): return float(np.interp(f, _F, _w))


def act():
    """The whole performance without Blender: dict(pose, com)."""
    land = ground(); PD = land(DOWN); foot0 = {g: HOME + R.rz(8.) @ np.asarray(END['foot' + g], float) for g in 'LR'}
    pt = A.PoseTrack({**END, 'pos': HOME, 'footL_pin': foot0['L'], 'footR_pin': foot0['R'], 'footL_yaw': 28., 'footR_yaw': 8., 'footL_w': 1., 'footR_w': 1.})
    # -- he sinks: hips first, the blade falls back out of the guard, the eyes never leave the tips ---------------------------------------------------------
    pt.move(1.8, 5.8, 'io', hip=(0, .22, -.58), hip_rot=(24, -10, 0), heelL=30., heelR=18.).move(2.2, 6.2, 'io', torso=(14, -16, 0)).move(2.8, 6.6, 'io', squash=.88).move(.8, 2.6, 'out', squint=.14, brow=.55, pupil=.44)
    pt.move(1.4, 4, 'in', sw_pos=(-1.06, -.66, .16), sw_dir=(-.66, .44, .60), elbowR=0.).move(4, 7, 'out', sw_pos=(-1.02, -.10, -.10), sw_dir=(-.44, .84, -.02), sw_edge=(-.1, .0, -1.)).move(2.6, 6, 'io', gripL=0.).move(2.8, 7.8, 'io', handL=(1.00, .30, -.24), fistL=.5)
    pt.move(6, 8.2, 'io', hip=(0, .26, -.69), squash=.80, smile=-.6).move(5.6, 7.6, 'io', squint=.42, brow=1.)
    # -- and goes off like a spring ----------------------------------------------------------------------------------------------------------------------------
    pt.move(8, UP, 'in', hip=(0, .0, .08), hip_rot=(4, 0, 0), heelL=64., heelR=64., squash=1.20).move(8.2, 11.6, 'in', torso=(-10, 0, 0)).move(8, 11.6, 'io', handL=(.72, -.80, 1.05), fistL=.05)
    pt.move(8.6, 12.6, 'io', sw_pos=(-.96, .16, -.42), sw_dir=(-.16, .74, -.66), sw_edge=(0, -.7, -.7)).move(9.4, 11.6, 'out', mouth=.75, squint=.10, brow=.55, smile=-.1, blink=-.22)
    pt.set(UP + 1, footL_w=0., footR_w=0., heelL=0., heelR=0.); pt.set(UP + .5, footL=(.40, .10, -.72), footR=(-.36, .30, -.74), footL_rot=(62, 4, 0), footR_rot=(66, -4, 0))
    # -- long: a dive over the pond, chest and face to the lens, one leg drawn up, the blade a long tail ----------------------------------------------------------
    pt.move(13, 18.5, 'io', squash=1.06, hip_rot=(-4, 0, 0)).move(13.5, 19, 'io', torso=(-10, 10, 0)).move(13, 19, 'io', footL=(.50, -.75, .62), footL_rot=(10, 6, 0)).move(13, 20, 'io', footR=(-.34, 1.00, -.25), footR_rot=(84, -6, 0))
    pt.move(13, 19.5, 'io', handL=(1.10, -.55, .75), fistL=.1).move(13.5, 20, 'io', sw_pos=(-1.02, .10, -.20), sw_dir=(-.40, .80, -.45), sw_edge=(0, -.5, -.8)).move(15, 19, 'io', mouth=0., smile=.10).move(15.5, 20, 'io', blink=0.)
    pt.move(19.5, 29, 'io', footL=(.46, -.83, .53), footR=(-.30, 1.07, -.14), handL=(1.14, -.47, .86), torso=(-6, 13, 0), sw_dir=(-.36, .84, -.40))      # he hangs, but he is no figurine: every limb goes on drifting, a millimetre
    # -- small: knees up, chin in, one whirl against the light of the window -------------------------------------------------------------------------------------
    pt.move(29, 34, 'io', squash=1., hip_rot=(2, 0, 0)).move(29, 34, 'io', torso=(42, 0, 0)).move(29, 34, 'io', footL=(.50, -1.18, 1.0), footL_rot=(-16, 6, 0)).move(29.5, 34.5, 'io', footR=(-.50, -.92, .68), footR_rot=(2, -6, 0))
    pt.move(29, 34, 'io', handL=(.64, -.95, -.55), fistL=.6).move(29, 34, 'io', sw_pos=(-1.0, .06, -.22), sw_dir=(-.22, .96, -.04), sw_edge=(0, 0, -1)).move(29, 33, 'io', smile=-.4)
    # -- open: eyes and head first, then the legs reach for the lip, the arm last ----------------------------------------------------------------------------
    kD = {**PD, **to_chest(PD, PD['sw_wpos'], PD['sw_wdir'], PD['sw_wedge'])}; pick = lambda *k: {x: kD[x] for x in k}
    pt.move(39, 46, 'io', **pick('hip', 'hip_rot', 'torso', 'squash')).move(38.5, 45.5, 'io', **pick('footL', 'footL_rot', 'toeL', 'heelL')).move(39.5, 47, 'io', **pick('footR', 'footR_rot', 'toeR', 'heelR')).move(39, 48, 'io', **pick('handL', 'fistL')).move(38.5, 48, 'io', **pick('sw_pos', 'sw_dir', 'sw_edge')).move(39, 45, 'io', **pick('smile', 'squint', 'pupil', 'brow'))
    yaw0 = key((1.5, 8.), (8, -4.), (UP, -34., 'in')); lean = key((1.5, 0.), (8, 4.), (UP, 20., 'in')); shift = key((1.5, (0, 0, 0)), (8, (-.06, -.10, 0)), (UP, (-.42, -.62, .86), 'in'))
    o = SOL.solve(END); h0 = s09.unpyr(R.pyr(END['rot']) @ o['G']['head'][:3, :3]); fy = key((1, h0[1]), (4, 0.), (8, -4.), (UP, -46., 'io')); fn = key((1, h0[0]), (5, -15.), (8.4, -17.), (UP, -24., 'io')); ft = key((1, h0[2]), (5, -4.), (UP, 0.))
    spot = W(S0 + 1.)

    def raw(f):
        P = pt.at(f); w = A.ramp(f, 1, 8.5)
        if f <= UP: P['pos'] = HOME + shift(f); P['rot'] = vec(lean(f), yaw0(f), 0.)
        else: u = spin(f); P['pos'] = vec(0, 0, 0); P['R'] = R.rz(YAW(f)) @ R.rx(20. + (360. + PD['rot'][0] - 20.) * u) @ R.rz(TWIST(f)) @ R.ry(PD['rot'][2] * A.ramp(f, 41, 48))
        P['wind'] = vec(0, 0, 0)
        return P
    P0 = face(raw(UP), fy(UP), fn(UP), ft(UP)); c0 = P0['pos'] + com(P0); c1 = PD['pos'] + com(PD); T0, T1 = clock(UP), clock(DOWN); v0 = (c1 - c0) / (T1 - T0) + [0, 0, .5 * G * (T1 - T0)]
    head_t = key((UP, tuple(P0['head'])), (13, (-16., -8., 0.)), (15, (-14., -16., 0.)), (19, (-20., -30., 0.)), (29, (-20., -30., 0.)), (34, (20., 0., 0.)), (39, (28., 0., 0.)), (43, (26., -6., 0.)), (47.5, tuple(kD['head'])))
    look = lambda f: 1. - A.ramp(f, 28, 30) + A.ramp(f, 44, 47)                                       # the pupils: at the blow, then at the lip, before he folds up; and the lip again as soon as his feet are out of the way
    arc = lambda f: c0 + v0 * (clock(f) - T0) - [0, 0, .5 * G * (clock(f) - T0) ** 2]

    def pose(f, tips=None):
        if f >= DOWN: return land(f)
        P = raw(f); foe = vec(2.1, -13., 9.) if tips is None else tips(f)
        if f > UP:
            P['head'] = head_t(f); P['look_w'] = 0.; P['gaze'], P['gaze_w'], P['eyes'] = A.lerp(vec(1.2, -2.8, 7.), spot, A.ramp(f, 22, 25)), look(f), vec(16. * (1 - look(f)), 0.); P['pos'] = arc(f) - com({**P, 'gaze_w': 0.})
        else: face(P, fy(f), fn(f), ft(f)); P['gaze'] = A.lerp(A.lerp(vec(2.1, -13., 9.), vec(-2.2, -10.7, 13.2), A.ramp(f, .4, 1.9)), foe, A.ramp(f, 9.6, 11)); P['gaze_w'] = 1.      # the sticks stand so steeply over him that his pupils would vanish under the lids: he looks at a point on the way to them
        return P
    return dict(pose=pose, arc=arc, com=lambda f: (lambda P: P['pos'] + com(P))(pose(f)), spot=spot)


# ---- the coin ------------------------------------------------------------------------------------------------------------------------------------------
PAD_C, PAD_TO, PAD_H = vec(*C.PAD_POS, C.PAD_TOP - .40), vec(-2.4, -4.9), 4.2
_PT = 2 * math.sqrt(2 * PAD_H / G) * 24.                                                             # film frames in the air
FLOP = float(np.interp((_PT + 1.) / 24., _T / 24., _F))                                              # the frame on which it smacks down again
def pad(f):
    """The fish cake, as a map of rest space onto the world: hammered down on its far side, thrown up, two turns like a tossed coin, flat on the broth again. None while it floats."""
    t = clock(f) * 24.
    if not 0 <= t < _PT + 1.: return None
    a = 78. * A.ease('out', t / 2.2) if t < 2.2 else 78. + 642. * (t - 2.2) / (_PT - 1.2); u = max(0., t - 1.) / _PT; z = -.30 * math.sin(math.pi * A.clamp(t)) + PAD_H * 4 * u * (1 - u); d = (PAD_TO - PAD_C[:2]) * u
    M = R.mat4(R.axis_rot((.16, 1., 0.), a)); M[:3, 3] = PAD_C + [*d, z] - M[:3, :3] @ PAD_C; return M


EVENTS = [(UP, 'leap', {}), (SLAM, 'slam', dict(pos=(1.4, -2.35, 6.9))), (int(math.ceil(FLOP)), 'flop', dict(pos=(*map(float, PAD_TO), C.BROTH_Z))), (DOWN, 'land', dict(pos=tuple(map(float, W(S0 + 1.1))))), (49, 'skid', dict(until=60))]


# ---- the enemy -------------------------------------------------------------------------------------------------------------------------------------------
def enemy():
    aim = key((-3, (.3, -6.1, 11.3)), (1, (.3, -6.1, 11.3)), (6.6, (.7, -7.0, 11.7), 'out'), (SLAM, (1.40, -2.35, 6.9), 'in3'), (SLAM + 2, (1.27, -2.30, 5.5), 'out'), (35, (1.30, -2.35, 5.7)), (47, (2.0, -3.6, 11.4), 'io3'), (56, (3.4, -5.2, 14.0)), (72, (3.0, -8.0, 14.0)))
    frm = key((-3, (13., -20., 52.)), (1, (13., -20., 52.)), (6.6, (17., -23., 55.), 'out'), (SLAM, (17., -5., 46.), 'in3'), (35, (17., -5.4, 46.)), (47, (17., -9., 50.), 'io3'), (58, (16., -12., 54.)))
    opn = key((1, 5.), (6.6, 6.5, 'out'), (SLAM, 2.2, 'in3'), (35, 2.2), (47, 5.), (72, 6.))
    def fn(f):
        u = max(0., clock(f) * 24.); k = math.exp(-u / 5.) if f >= SLAM else 0.; w = A.ramp(f, 56, 69); out = {}
        for q, M in props.pair_matrices(dict(aim=aim(f), frm=np.asarray(frm(f)) + [1.6 * k * math.sin(u * 2.3), 1.1 * k * math.sin(u * 1.9 + .5), 0], open=opn(f) + .5 * k * math.sin(u * 2.), roll=84. + 3. * k * math.sin(u * 2.1)), Q).items():
            T, d = M[:3, 3], M[:3, 2]; x = props.swing(d).T @ M[:3, 0]; r = math.degrees(math.atan2(x[1], x[0]))
            if w > 0: T9, d9, r9 = s09.enemy(round(min(f - 72., 0.), 3))[q]; T, H = A.lerp(T, T9, w), A.lerp(T + 44. * d, T9 + 44. * d9, w); d = A.norm(H - T); r += ((r9 - r + 180.) % 360. - 180.) * w
            out[q] = (T, d, r)
        return out
    return fn


# ---- the lens: it circles him. az = where it looks (0 = +X, the kitchen side; -90 = the window), el = how far it looks down on him, d = distance; (nx, ny) = his place in the frame -----
AZ = spl((0, 24.), (8, 21.), (12, 6.), (18, -14.), (26, -40.), (35, -70.), (42, -91.), (48, -101.), (57, -104.), (71, -108.))
EL = spl((0, 2.), (8, 1.), (12, 2.), (18, 11.), (24, 25.), (30, 27.), (36, 12.), (42, 7.), (48, 7.), (57, 5.), (71, 6.))
DI = spl((0, 12.4), (8, 12.0), (12, 13.8), (18, 13.8), (25, 11.8), (34, 10.2), (43, 10.4), (48, 9.2), (57, 7.2), (71, 7.8))
NX = spl((0, -.30), (9, -.28), (13, -.05), (20, .16), (29, .16), (37, .06), (44, .0), (48, .0), (53, .12), (61, .20), (71, .10))
NY = spl((0, -.28), (9, -.30), (12, .10), (15, .30), (20, .36), (29, .34), (36, .22), (41, .18), (44.5, .19), (48, .07), (53, -.10), (61, -.04), (71, .0))
LENS = 24.


def held(e, t, f, amp):
    """The hand that holds the camera: S.camera's own drift, written out here so that it can run on into s09 without a jump."""
    k = amp * .012 * float(np.linalg.norm(t - e)); j = lambda q, sp: float(A.noise1(f * sp, q)); return e + k * vec(j(4, .045), j(5, .04), j(6, .05)), t + .7 * k * vec(j(10, .05), j(11, .045), j(12, .05))


def lens(co):
    """eye(f), target(f), lens(f): computed from where he is, a little late, like an operator who is good but human; over the last frames they become the camera of s09, exactly."""
    F = np.arange(-6, 80); still = HOME + [0, 0, 1.62]; X = np.array([A.lerp(still, co(min(max(f, 0), 71)), A.ramp(f, 8, 12)) if f < 12 else co(min(f, 71)) for f in F]); k = np.exp(-(np.arange(-4, 5) / 1.5) ** 2 / 2); k /= k.sum(); Xs = np.stack([np.convolve(np.pad(X[:, c], 4, 'edge'), k, 'valid') for c in range(3)], 1)
    at = lambda T, f: np.array([np.interp(f, F, T[:, c]) for c in range(3)]); E9, T9, L9 = s09.camera(); w = lambda f: A.ramp(f, 59., 71.)
    def mine(f):
        a, e = math.radians(AZ(f)), math.radians(EL(f)); e = at(Xs, f) - DI(f) * vec(math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), -math.sin(e)); t = x = at(.6 * Xs + .4 * X, f); h = 18. / LENS
        for _ in range(4): M = C.look_at(e, t); q = float((x - e) @ -M[:3, 2]); t = x - M[:3, 0] * NX(f) * h * q - M[:3, 1] * NY(f) * h * q * 1072 / 2560
        return e, t
    def both(f):
        e, t = held(*mine(f), f, .3)
        if w(f) > 0: e9, t9 = held(np.asarray(E9(f - 72), float), np.asarray(T9(f - 72), float), f - 72, .5); d, d9 = t - e, t9 - e9; e = A.lerp(e, e9, w(f)); t = e + A.norm(A.lerp(A.norm(d), A.norm(d9), w(f))) * A.lerp(np.linalg.norm(d), np.linalg.norm(d9), w(f))
        return e, t
    return (lambda f: both(f)[0]), (lambda f: both(f)[1]), (lambda f: A.lerp(LENS, float(L9(f - 72)), w(f)))


def gold(name, body, rim, k, col=(1., .70, .05), pale=(1., .88, .45), tint=(.99, .74, .18), density=2.6):
    """Broth torn into the air: a thin sheet is clear, a thick lip or a drop is golden and cloudy. The way the light has gone INSIDE it decides (k = clouding per cm), and a wet skin catches the lamps."""
    m = C.Mat(name); lp = m.node('LightPath'); L = lp['Ray Length']; bf = m.node('NewGeometry')['Backfacing']; d = m.math('MULTIPLY', L, density); comb = m.node('CombineColor'); [m.set(comb.n, i, m.math('POWER', t, d)) for i, t in enumerate(tint)]
    edge = m.math('POWER', m.node('LayerWeight', Blend=.45)['Facing'], 2.6); c = m.mix(edge, col, pale); glass = m.node('BsdfGlass', Color=m.mix(bf, (1, 1, 1), comb['Color']), Roughness=0., IOR=1.34)['BSDF']
    thick = m.math('SUBTRACT', 1., m.math('EXPONENT', m.math('MULTIPLY', L, -k))); front = m.math('ADD', body, m.math('MULTIPLY', edge, rim)); cloud = m.math('ADD', m.math('MULTIPLY', bf, thick), m.math('MULTIPLY', m.math('SUBTRACT', 1., bf), front), clamp=True)
    milk = m.mixshader(.80, m.node('BsdfDiffuse', Color=c)['BSDF'], m.node('BsdfTranslucent', Color=c)['BSDF']); wet = m.mixshader(cloud, glass, milk)
    m.surface(m.mixshader(lp['Is Shadow Ray'], m.mixshader(m.math('ADD', .10, m.math('MULTIPLY', edge, .35)), wet, m.node('BsdfGlossy', Color=(1., .97, .90), Roughness=.06)['BSDF']), m.node('BsdfTransparent', Color=(.98, .84, .54))['BSDF'])); m.mat.diffuse_color = (.95, .62, .2, 1); return m.mat


# ---- the broth: everything on the film's clock ---------------------------------------------------------------------------------------------------------
def water(S, ram, sk, fr):
    FL.PREFIX = S.id; since = lambda g: (lambda f: clock(f) - clock(g)); rip = FL.Ripples(S.f0, S.f1, calm=.006, time=clock); on = lambda f: f >= SLAM - 1 and sk.tip('a', f)[2] < C.BROTH_Z
    rip.pad_hit(8.6, .7, (0., .4)); rip.pad_fn, rip.pad_move = pad, (FLOP, *map(float, PAD_TO - PAD_C[:2])); rip.pad_hit(FLOP, 1.6, (.35, .5)); rip.drop(FLOP, *PAD_TO, power=2.1, radius=1.9)
    for q in 'ab': rip.push(lambda f, q=q: (*sk.tip(q, f)[:2], .5) if on(f) else None, .45)
    rip.push(lambda f: (*PAD_TO, .03) if f >= FLOP - 1.5 else None, 2.75, gain=0.)                    # the scallions make room for it
    sheet, bead, fleck = gold('s08_sheet', .035, .32, 3.), gold('s08_bead', .05, .35, 3.5), gold('s08_fleck', .45, .55, 30., (1., .80, .12), (1., .90, .52))
    o = dict(crown=FL.splash('crown', SLAM, (.55, -2.9), kind='crown', power=2.5, radius=2.3, dirn=(.10, .22, -1.), spread=.95, spray=1.6, reach=1.6, time=clock, ripples=rip, mat=sheet))
    o['flop'] = FL.splash('flop', FLOP, PAD_TO, kind='crown', crown=False, power=.34, radius=2.4, spread=.7, spray=.8, time=since(FLOP), ripples=rip, mat=sheet)
    out = next(f for f in range(SLAM + 4, S.f1) if sk.tip('a', f)[2] > C.BROTH_Z); o['tips'] = FL.drips('tips', out, S.f1, FL.stick_source(sk), flow=1., size=.10, rate=2.5, decay=.35, time=since(out), ripples=rip, mat=bead)
    feet = [fr.world(b, DOWN + 1) - [0, 0, .1] for b in ('toes.L', 'foot.L', 'toes.R')]; o['wet'] = FL.spatter('land', DOWN, feet, n=60, speed=11., size=.020, time=since(DOWN), ripples=rip, mat=fleck)      # the glaze is wet from the crown
    wet = [q for v in o.values() for q in getattr(v, 'objs', [v] if isinstance(v, bpy.types.Object) else [])]; [n.inputs['Material'].__setattr__('default_value', fleck if 'land' in q.name else bead) for q in wet if 'drops' in q.name for md in q.modifiers if md.type == 'NODES' for n in md.node_group.nodes if n.type == 'SET_MATERIAL']
    ram.pad_free(SLAM); rip.solve(); rip.bake(ram); rip.carry(fr); [s09.ride(S, q, SLAM - 1, 63, lambda f: .85 * (f > SLAM)) for q in o['crown'].objs]; return wet


def scuff(S):
    """Porcelain dust: a burst under the foot that hits, then a low plume pushed ahead of both soles for as long as they slide."""
    rng = np.random.default_rng(8); F = np.arange(DOWN, 66); n = 84; born = np.concatenate([np.full(28, float(DOWN)), np.linspace(DOWN + .6, 55., n - 28)]); cen, rad, den = np.zeros((len(F), n, 3)), np.zeros((len(F), n)), np.zeros((len(F), n))
    for i, b in enumerate(born):
        s = path(b); v = slide(b + .5) - slide(b - .5) if b > DOWN else .30; front = i % 3 > 0 or b < DOWN + .5; t, m = s09.tn(s); p = W(s + (float(np.interp(b, (48, 53, 57, 60), (2.05, 1.95, 1.45, 1.25))) if front else -.55), rng.normal(0, .05), .03); u = (t * rng.uniform(1.5, 7.) + m * rng.normal(0, 3.2) + vec(0, 0, rng.uniform(.8, 4.2))) * min(1., v / .22); r, d = rng.uniform(.6, 1.4), rng.uniform(.5, 1.2) * min(1., v / .16)
        for j, f in enumerate(F): a = clock(f) - clock(b); on = a >= 0; a = max(a, 0.); cen[j, i] = p + u * (1 - math.exp(-a * 5.)) / 5. + vec(0, 0, .5 * a); rad[j, i] = (.07 + .34 * r * (1 - math.exp(-a * 5.))) * on + 1e-4; den[j, i] = .40 * d * math.exp(-a * 5.5) * on * min(1., a * 40. + .3) * (1. - A.ramp(f, 59, 65))
    return FX.puffs('SKID', F, cen, rad, den, color=(.86, .80, .72), noise=3.4, lo=.30, hi=.76, floor=.10, soft=4., near=(1., 3.), seed=8, fast=True)


def air(S, sk, fr):
    beat = lambda f: SLAM + 24. * clock(f); o = dict(steam=FX.steam(S.f0, S.f1, .42, style='blast', frog=fr, shot=S, sticks=sk, gusts=[(SLAM, (*C.PAD_POS, C.BROTH_Z), .49)], time=beat, near=(4.5, 12.)), trail=FX.sword_trail(fr, 31, DOWN - 1, gain=.7), dust=scuff(S)); return o


def light(S, st, ram, wet, sk):
    """On top of the mood: two lamps that only the broth in the air can see, an edge for him while he whirls through the dark corner, and a drinks fridge that does not shout."""
    soup = vec(.4, -3.0, 7.8)
    for n, d, sx, sy, W, col in (('CROWN_B', (.80, -.48, .52), 10., 8., 8500., (1., .88, .48)), ('CROWN_F', (-.60, .32, .74), 9., 8., 500., (1., .90, .58))):
        L = st._light(n, 'RECTANGLE'); L.data.size, L.data.size_y, L.data.color = sx, sy, col; L.matrix_world = Matrix(C.look_at(soup + A.norm(vec(*d)) * 36., soup).tolist()); st._link(L, wet); C.bake_curve(L.data, 'energy', 0, [0, SLAM - 1, SLAM, 40, 60], [0., 0., W, W, .35 * W])
    for k in ('SLASH_R', 'RIM_R', 'KICK'):                                                          # no magenta, no red on the soup and the yolks: broth is gold
        q = st.lights[k].light_linking.receiver_collection
        if q is not None: [(q.objects.link(o), setattr(q.collection_objects[-1].light_linking, 'link_state', 'EXCLUDE')) for o in (ram.broth, ram.ob['EGG_A'], ram.ob['EGG_B']) if o.name not in q.objects]
    st.set(KEY__W=4600.); st.set(f=(9, 16), KEY__W=6000.)
    st.set(f=(25, 31), RIM_L__W=13000., KICK2__W=9500., st_window=1.6); st.set(f=(39, 47), RIM_L__W=6000., KICK2__W=5200.); st.set(f=(42, 54), st_window=1.)
    # before they strike: a hairline of window light along the lacquer, seen by the sticks alone
    L = st._light('EDGE', 'RECTANGLE'); L.data.size, L.data.size_y, L.data.color = 5., 34., (.62, .80, 1.); st._link(L, list(sk.ob.values())); p = (sk.point('a', 5, 4.) + sk.point('b', 5, 4.)) / 2; M = S.cam_M[5]; q = p + A.norm(-.55 * M[:3, 2] - .80 * M[:3, 0] + .25 * M[:3, 1]) * 26.
    L.matrix_world = Matrix(C.look_at(q, p, up=A.norm(sk.point('a', 5, 10.) - sk.point('a', 5, 0.))).tolist()); C.bake_curve(L.data, 'energy', 0, [1, 3.5, 10, 11], [0., 900., 900., 0.])
    for o in bpy.data.objects:
        if o.name.startswith('FRIDGE'): a = o.data.attributes['glow'].data; v = np.empty(4 * len(a), np.float32); a.foreach_get('color', v); v = v.reshape(-1, 4); v[:, :3] *= .12; a.foreach_set('color', v.ravel())


def build(S):
    st = S.stage(); st.place('HASHI_BOX', (-52., -27.5, 0)); st.show('TEACUP', False); st.show('TEA_STEAM', False); ram = S.ramen(); K = act(); en = enemy(); sk = S.sticks(en); sk.rescale(Q); tips = lambda f: (sk.tip('a', f) + sk.tip('b', f)) / 2
    fr = S.frog(lambda f: K['pose'](max(f, 0), tips)); cache = {}
    def co(f):
        f = int(f)
        if f not in cache: cache[f] = K['com'](f)
        return cache[f]
    eye, target, zoom = lens(co); S.pad_fn = pad
    S.camera(eye, target, lens=zoom, focus=lambda f: fr.world('head', max(0, min(71, f)), (0, -.5, 2.8)), fstop=.16, shake=[(SLAM, 1.0), (DOWN, .5)])
    if S.mode == 'fast': return
    for n, d in s09.SINK.items(): [C.bake_curve(ram.ob[n], 'delta_location', c, [46, 57], [0., d[c]]) for c in range(3) if d[c]]      # behind the lens the tall toppings go down to where s09 has them: its camera flies through that place
    if '--raw' in sys.argv:
        M0 = np.array(ram.pad.matrix_basis); F = range(S.f0, S.f1 + 1); T = np.eye(4); T[:2, 3] = PAD_TO - PAD_C[:2]; ram.pad_free(SLAM); C.bake_matrix(ram.pad, F, np.array([(pad(f) if pad(f) is not None else T if f > SLAM else np.eye(4)) @ M0 for f in F])); return
    wet = water(S, ram, sk, fr); S.crisp(SLAM, obs=list(sk.ob.values()))                              # the blow is one clean picture
    if S.mode == 'check': S.finish(fluid=False, fx=False, light=False); return
    air(S, sk, fr); S.finish(fluid=False, fx=False); s09.steel(S, st, fr, lambda f: A.ramp(f, 30, 32)); light(S, st, ram, wet, sk)
    k = [(-1, .5), (8, .5), (10, .24), (14, .24), (18, .35), (30, .24), (32, .30), (41, .30), (45, .5)]; F = list(range(-1, 73)); C.bake_curve(S.sc, 'render.motion_blur_shutter', 0, F, np.interp(F, *zip(*k)), 'LINEAR')      # a short shutter where the poses are too quick to read
