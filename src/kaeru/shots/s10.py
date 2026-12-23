"""s10 Parry (72 f). He turns on the front lip of the bowl and stands. The lens is over the pond, looking out at the storm; the enemy comes out of the dark, from the right, from behind, from above.
f12 rising block to the right, f24 caught from behind (one arm, no time), f36 smashed into the splits under a blade braced with both hands, f48 the thrust locks on the upright blade and drives him back
along the porcelain; f62 his heel holds; his eyes leave the pain and climb the stick: a bridge.
Everything is laid out in rim-side axes (r, d, u): r = screen right along the lip, d = away from the lens, u = up from the lip. The sword is authored in the world, the stick is solved onto its real edge."""
import math
import sys
import numpy as np
from .. import anim as A, core as C, poses as PO, props, rig as R
SHOT = dict(id='s10', dur=72, mood='fight')
HITS, LOCK = (12, 24, 36), 48
EVENTS = [(0, 'skid', dict(until=6, pos=(.1, -10.3, 8.2))),                                          # out of the run, both feet sideways on the glaze
          (12, 'parry', dict(i=0, pos=(-2.25, -10.07, 10.49))), (13, 'skid', dict(until=18, pos=(.9, -10.0, 8.2))), (19, 'step', dict(foot='L', power=1.3, pos=(-.7, -10.3, 8.2))),      # from the right; knocked back; a stamp
          (24, 'parry', dict(i=1, pos=(2.64, -10.08, 9.81))), (31, 'step', dict(foot='L', pos=(-1.9, -10.2, 8.2))), (33, 'land_rim', dict(foot='R', power=1.2, pos=(1.1, -10.2, 8.2))),      # from behind; thrown forward, both feet off the lip f27-31
          (36, 'parry', dict(i=2, pos=(-.48, -9.51, 11.18))), (43, 'whoosh', dict(what='he heaves the stick off, up to the right', pos=(-2., -11., 13.))),                          # from above; rammed down until f40, heave f41-43
          (LOCK, 'lock', dict(until=72, pos=(-2.12, -9.96, 10.83))), (50, 'skid', dict(until=61, pos=(.8, -10.3, 8.2))), (61, 'step', dict(foot='R', power=1.5, what='the heel holds', pos=(3.3, -9.6, 8.2))),
          (61, 'glint', dict(until=66, pan=.25, what='one hard glint leaves the contact, runs up the lacquer and out of the picture; his eyes climb after it'))]
Q = 1.6                                                                                             # size of the enemy, the same in s11
W = lambda r, d, u: np.array([-r, -10.3 - d, 8.2 + u], float)
D = lambda r, d, u: A.norm([-r, -d, u])
yaw = lambda phi: -90. - phi                                                                       # phi: 0 = profile to screen right, 90 = facing the lens


def rim(r, out=0.): return A.rim_point(270. - math.degrees(r / 10.3), 10.3 + out)


# ---- exact contact --------------------------------------------------------------------------------------------------------------
US = np.linspace(0., .985, 160)
def edge(u):
    """The cutting edge of the katana in its own space, u = 0 at the guard, 1 at the tip."""
    l = np.asarray(u, float) * 2.45; p = .02618 - l / 17.; return np.stack([17. * (np.cos(p) - math.cos(.02618)) + (.1235 - .033 * (l / 2.45) ** .9 + .007 * np.exp(-l / .10)) / 2, 0 * l, .43 + 17. * (math.sin(.02618) - np.sin(p))], -1)


def frame(d, e): d, e = R.ortho(d, e); return np.stack([e, np.cross(d, e), d], 1)


def clearance(E, tip, ds, roll):
    """Smallest gap between the edge points E and the real lacquer of a stick; also where: index on the edge, cm from the tip."""
    M = props.stick_matrix(tip, ds, roll); L = (E - M[:3, 3]) @ M[:3, :3] / Q; z = L[:, 2]; zc = np.clip(z, 0, props.STICK_L); x = L[:, 0] - props.claw_dx(zc); r = np.hypot(x, L[:, 1]) - props.stick_r(np.arctan2(L[:, 1], x), zc); g = np.where(z < 0, np.hypot(np.maximum(r, 0), z) + 1e-3, r) * Q; i = int(g.argmin()); return float(g[i]), i, float(z[i] * Q)


def touch(E, tip, ds, m, roll, far=1.6):
    """Slide the stick along m, its way in, until its skin just touches the edge. Returns (tip, contact point)."""
    t0 = tip - m * far; a, b = 0., None
    for t in np.arange(0, far * 2 + .01, .05):
        if clearance(E, t0 + m * t, ds, roll)[0] <= 0: b = t; break
        a = t
    if b is None: print('[s10] the stick misses the blade'); return tip, E[80]
    for _ in range(16): c = (a + b) / 2; a, b = (c, b) if clearance(E, t0 + m * c, ds, roll)[0] > 0 else (a, c)
    return t0 + m * a, E[clearance(E, t0 + m * a, ds, roll)[1]]


tr = lambda f, k, sp=1.35: float(A.noise1(f * sp, k))                                                # muscle tremor


def act():
    """The performance without Blender: pose(f) and the tracks the enemy needs. s09 ends on act()['pose'](-1)."""
    # -- feet and ground: he lands out of the run, is knocked back, thrown forward, driven back ----------------------------------------
    base = A.Track([(-2, -1.45), (7, .10, 'out3'), (13, .10), (18, -.75, 'out'), (25, -.76), (32.5, .32, 'io'), (48, .30), (49.5, .16, 'out'), (61.5, -2.15, 'io'), (71, -2.12)])
    fl = A.Track([(-2, -.50), (7, 1.05, 'out3'), (14.5, 1.05), (19, .28, 'io'), (26, .28), (31, 1.48, 'io'), (49.5, 1.42), (61.5, -.93, 'io'), (71, -.93)])
    frr = A.Track([(-2, -2.55), (7, -1.00, 'out3'), (13, -1.0), (18, -1.76, 'out3'), (28, -1.76), (33, -.83, 'io'), (49.5, -.86), (61.5, -3.22, 'io'), (71, -3.22)])
    lift = lambda f, a, b, h: h * math.sin(math.pi * A.clamp((f - a) / (b - a)))
    judder = lambda f: .035 * math.sin(f * 2.4) * A.ramp(f, 50, 53) * (1 - A.ramp(f, 58, 62))      # wet skin on glaze: stick, slip, stick
    phi = A.Track([(0, 24.), (8, 32.), (12, 28.), (18, 42., 'out'), (24, 24., 'io'), (26, 24.), (34, 82., 'io'), (41, 82.), (47, 38., 'io'), (62, 40.), (71, 30., 'io')])
    lyaw, ryaw = A.Track([(0, 14.), (28, 20.), (32, 32., 'io'), (42, 32.), (47, 18., 'io')]), A.Track([(0, 70.), (22, 62.), (30, 62.), (34, 128., 'io'), (42, 128.), (47, 84., 'io')])
    # -- the sword: middle of the handle (from his ground point), direction, edge --------------------------------------------------------
    H, B, G = A.Track(), A.Track(kind='dir'), A.Track(kind='dir')
    for f, h, b, g, e in ((-2, (-.80, -.80, .95), (-.92, .12, .22), (.1, -.3, -1.), 'lin'), (5, (-.74, -1.06, 1.26), (-.60, .16, .78), (.8, .2, .5), 'io'), (8, (-.94, -1.00, 1.22), (-.82, .16, .55), (.5, .3, .8), 'io'), (10.7, (.05, -1.48, 1.58), (-.05, -.40, .91), (.9, .1, .1), 'in'),
                          (12, (.90, -.80, 1.48), (.80, .34, .50), (.1, .8, .6), 'lin'), (13, (.86, -.80, 1.47), (.79, .34, .52), (.1, .8, .6), 'lin'), (14.6, (.28, -1.40, 1.68), (.24, -.22, .94), (.8, .4, .2), 'lin'), (17.5, (-.38, -1.10, 1.66), (-.34, .04, .94), (.5, .6, .4), 'out'), (21, (-.92, -.78, 1.42), (-.70, .10, .70), (.2, .8, .5), 'io'),
                          (24, (-1.06, -.60, 1.10), (-.82, .32, .47), (-.3, .7, .6), 'in'), (25, (-1.02, -.61, 1.10), (-.81, .32, .49), (-.3, .7, .6), 'lin'), (29, (-.72, -1.02, 1.55), (-.30, -.30, .90), (-.5, .6, .4), 'out'), (32.2, (-1.08, -.92, 2.30), (.28, -.28, .92), (-.4, .3, .8), 'in'),
                          (35, (-1.22, -.78, 2.84), (.99, -.02, .10), (.05, .35, .94), 'out'), (36, (-1.22, -.78, 2.82), (.99, -.02, .08), (.05, .35, .94), 'lin'), (37, (-1.22, -.78, 2.81), (.99, -.02, .08), (.05, .35, .94), 'lin'), (40, (-1.21, -.80, 2.54), (.99, -.02, .06), (.05, .35, .94), 'out'), (40.8, (-1.21, -.80, 2.53), (.99, -.02, .06), (.05, .35, .94), 'io'),
                          (43.2, (-1.12, -1.02, 2.70), (.95, .0, .32), (.1, .35, .92), 'in'), (44.7, (-.25, -2.02, 1.90), (0.78, -0.06, 0.62), (.5, .35, .6), 'lin'), (46.3, (.98, -1.19, 1.88), (0.22, 0.02, 0.97), (.85, .3, .1), 'lin'), (48, (1.62, -.70, 1.12), (.10, .22, .97), (.95, .25, -.1), 'out'), (49, (1.57, -.70, 1.11), (.08, .22, .97), (.95, .25, -.1), 'lin'), (54, (1.46, -.72, 1.08), (.02, .20, .98), (.95, .25, -.1), 'io'), (63, (1.40, -.74, 1.08), (.00, .20, .98), (.95, .25, -.1), 'io'), (71, (1.50, -.72, 1.06), (.03, .21, .98), (.95, .25, -.1), 'io')):
        H.key(f, h, e); B.key(f, D(*b), e); G.key(f, D(*g), e)
    strain = lambda f: A.ramp(f, 48, 51) * (1 - .6 * A.ramp(f, 59, 64))
    def sword(f):
        h = H(f); s = strain(f); return W(base(f) + judder(f) + h[0] + .018 * s * tr(f, 1), h[1] + .012 * s * tr(f, 2), h[2] + .016 * s * tr(f, 3)), B(f), G(f)
    def edge_w(f): p, d, e = sword(f); return edge(US) @ frame(d, e).T + p
    # -- body ---------------------------------------------------------------------------------------------------------------------------------
    pt = A.PoseTrack({**R.NEUTRAL, 'sheathed': 0., 'gripR': 1., 'gripSaya': 1., 'footL_w': 1., 'footR_w': 1., 'sw_w': 1., 'hip': (0, .10, -.34), 'hip_rot': (4, -6, 0), 'torso': (-6, -14, 4), 'heelR': 8., 'brow': 1., 'squint': .42, 'pupil': .62, 'smile': -.35, 'gaze': W(8, 3, 6), 'gaze_w': 1.})
    pt.move(3, 8.4, 'io', hip=(0, .22, -.52), hip_rot=(10, -16, 0), torso=(6, -28, 8), heelR=2., squash=.93)                                          # load
    pt.move(8, 11, 'io', hip=(0, -.10, -.26), hip_rot=(10, 8, 0)); pt.move(9, 12, 'io', torso=(8, 14, -4), heelR=30., squash=1.03); pt.move(9, 13, 'io'); pt.move(10, 12, 'out', mouth=.60, smile=-.1)
    pt.move(12, 14, 'out', squash=.94, blink=.62); pt.move(13.4, 17, 'out', hip=(0, .16, -.30), hip_rot=(-4, -4, 0), torso=(-13, -8, 8)); pt.move(14, 18, 'out', squash=1.03, mouth=.25, heelR=6.); pt.move(15, 17, 'out', blink=-.10)
    pt.move(16, 18, 'out', gaze=W(-7, 1.5, 4.), brow=-.25, squint=.0, pupil=.45); pt.set(16, gripSaya=1.); pt.move(16, 18, 'io', gripSaya=0.); pt.move(17, 22, 'io', torso=(8, -30, 4), hip_rot=(6, -16, 0), hip=(0, -.02, -.32), handL=(1.02, -.62, .25), fistL=.1); pt.move(18, 21, 'out', blink=-.25, mouth=.32)
    pt.move(24, 26, 'out', blink=.80, squash=.95, mouth=.55, smile=-.4); pt.move(25.2, 27.5, 'out', hip_rot=(-6, 6, 0)); pt.move(25.4, 29, 'out', hip=(0, -.22, -.30), torso=(-10, 4, 6), handL=(1.02, -.72, .72), fistL=.0); pt.move(26, 30, 'out', blink=-.22, squash=1.03)
    pt.move(28, 31, 'out', gaze=W(.3, -.9, 9.), brow=-.7, squint=.0); pt.move(27.5, 32, 'io', hip_rot=(17, 0, 0)); pt.move(29, 34, 'io', hip=(0, .10, -.38), torso=(-15, 0, 0), shL=(0, -.05, .28), shR=(0, -.05, .28), heelR=0.); pt.move(31, 35, 'io', mouth=.12, smile=-.8, squint=.12, brow=1., cheeks=.08, squash=1.02, blink=0.)
    pt.move(36.8, 40, 'out', hip=(0, .10, -.66), squash=.89, cheeks=.85, mouth=0.); pt.move(36, 37.4, 'out', blink=.92); pt.move(36.8, 40.4, 'out', torso=(-9, 0, 0)); pt.move(39, 41.5, 'io', blink=.10); pt.move(40.4, 42, 'io', squash=.95)
    pt.move(40.6, 43.4, 'in', hip=(0, .02, -.44), squash=1.03); pt.move(41, 43, 'io', mouth=.62, smile=-.4, cheeks=.30); pt.move(41, 45, 'out', gaze=W(4, 1, 4.)); pt.move(44.2, 46.5, 'io', mouth=.10); pt.move(42, 47, 'io', hip=(0, .02, -.38), hip_rot=(10, 4, 0), torso=(6, 2, 0), shR=(0, 0, .05), shL=(.05, -.20, 0)); pt.set(42, handL=(1.30, -1.00, .80)); pt.move(44.6, 47, 'io', gripL=1.)
    pt.move(47.5, 49, 'out', blink=.85); pt.move(49.8, 52, 'io', blink=0.); pt.move(47.5, 50, 'out', squash=.93, squint=.30, mouth=.0, smile=-1., cheeks=.60, hip=(0, .08, -.44), torso=(4, 0, 0)); pt.move(50, 58, 'io', cheeks=.95, squash=.95, hip=(0, .04, -.52), hip_rot=(12, 4, 0), torso=(8, 0, 0)); pt.set(49, gaze=W(5.5, .6, 7.))
    pt.move(58.5, 62, 'io', squint=.15, cheeks=.30, smile=-.5); pt.move(61.5, 65, 'io', brow=-.2, blink=-.24, squint=0., pupil=1.0, smile=.05); pt.move(67.5, 71, 'io', brow=.6, blink=-.02, smile=.55, squint=.12); pt.move(61, 65, 'io', torso=(4, 0, 0), squash=1.02); pt.move(66.5, 71.5, 'io', hip=(0, .06, -.64), torso=(12, 0, 0), squash=.95, heelR=26.)
    # the head is an actor of its own: where the face points (0 = profile right, 90 = lens, 130 = over his shoulder), how it nods, how it tilts. It holds the enemy while the body is thrown about, and whips a frame late
    face = A.Track([(0, 46.), (8, 50., 'io'), (12, 42., 'io'), (13, 42.), (15, 52., 'out'), (17, 56., 'io'), (21, 104., 'io'), (25, 106.), (28, 84., 'io'), (34, 86., 'io'), (41, 84.), (47, 56., 'io'), (52, 60., 'io'), (59, 64.), (67, 67., 'io'), (71, 63., 'io')])
    nod = A.Track([(0, 2.), (8, 6., 'io'), (12, -4., 'in'), (14, 9., 'out'), (17, -6., 'io'), (21, -3., 'io'), (24, -2.), (25, 4., 'out'), (28, -7., 'io'), (32, -8., 'io'), (35, -5., 'io'), (36.6, -5.), (40, 15., 'out'), (43, -4., 'io'), (45, -4.), (48, 2., 'io'), (50, 8., 'out'), (59, 6., 'io'), (66, -3., 'io'), (71, 0., 'io')])
    tilt = A.Track([(0, 0.), (8, -7., 'io'), (12, 3., 'io'), (16, 8., 'out'), (21, -4., 'io'), (25, 6., 'out'), (30, -6., 'io'), (35, 0., 'io'), (41, 0.), (46, -4., 'io'), (52, -7., 'io'), (60, -5.), (67, 4., 'io'), (71, 3.)])
    # the glance: (azimuth, elevation) of the eyes, cheated towards the lens so that we can read them: the contact, then hand over hand up the stick, then the top
    look, climb = A.Track([(59, (38., -12.)), (61.6, (38., -8.), 'io'), (63.4, (41., 14.), 'io'), (64.4, (41., 15.)), (66.2, (40., 34.), 'io'), (71, (39., 36.), 'io')]), lambda f: A.ramp(f, 49.5, 51.5)
    jit = lambda f, k: tr(f, k) * strain(f)
    # room for the arms: with a head like his every raised arm has to go round it (measured: no forearm in a cheek at any blow)
    c5 = lambda f: A.ramp(f, 43, 45) * (1 - A.ramp(f, 46.3, 48.3)); c1, c3, c4 = (lambda a, b, c, d: lambda f: A.ramp(f, a, b) * (1 - A.ramp(f, c, d)))(9, 11.5, 15.5, 18.5), (lambda a, b, c, d: lambda f: A.ramp(f, a, b) * (1 - A.ramp(f, c, d)))(30.5, 33, 41.5, 45), lambda f: A.ramp(f, 43, 48); v = lambda *x: np.array(x, float)
    pt.layer(lambda f: dict(torso=v(-7, 4, 6) * c1(f) + v(-8, 0, 0) * c3(f) + v(-4, 10, 4) * c4(f), shL=v(-.09, -.09, 0) * c1(f) + v(.26, -.35, .03) * c3(f), shR=v(.05, .05, .15) * c1(f) + v(-.26, -.30, .05) * c3(f), elbowL=-16. * c1(f) + 15. * c3(f), elbowR=-53. * c1(f) - 40. * c3(f)))
    pt.layer(lambda f: dict(head=v(-12.7, -15, 5.5) * c5(f), torso=v(-.6, -7.5, 1.4) * c5(f), shL=v(.24, -.48, .05) * c5(f), shR=v(-.19, -.43, .16) * c5(f), elbowR=-44. * c5(f), handL=v(.15, -.13, -.68) * c5(f)))      # after the heave: head thrown back, the sword comes down in front of his chest, the face follows last
    chin, turn = lambda f: 9. * c1(f) + 7.5 * c3(f) + 6. * c4(f), lambda f: -3.5 * c1(f) + 4. * c4(f)
    pt.layer(lambda f: dict(torso=(1.6 * jit(f, 11), 1.4 * jit(f, 12), 1.6 * jit(f, 13)), head=(1.8 * jit(f, 14), 1.4 * jit(f, 15), 1.8 * jit(f, 16)), throat=.12 * (.5 + .5 * math.sin(f * .75)) + .25 * strain(f) * (.5 + .5 * tr(f, 17, .8)), eyes=(1.2 * tr(f, 18, .5), 1.5 * tr(f, 19, .5))))
    palm_u = .74; palm_w = A.Track([(32, 0.), (35, 1., 'io'), (42.8, 1.), (45.4, 0., 'io')])          # the left palm under the back of the blade for the third blow; for the lock it is back on the hilt
    def pose(f):
        P = pt.at(f); b = base(f) + judder(f); p, d, e = sword(f); n = lambda r, ph: math.sin(math.radians(ph)) * .20                       # a foot that points at the lens stands with its middle, not its heel, on the lip
        P['head'] = np.asarray(P['head']) + [nod(f) - chin(f) - P['hip_rot'][0] - P['torso'][0], phi(f) - face(f) - turn(f) - P['hip_rot'][1] - P['torso'][1], tilt(f) - P['hip_rot'][2] - P['torso'][2]]
        P['pos'] = rim(b); P['rot'] = (0, yaw(phi(f)), 0); P['sw_wpos'], P['sw_wdir'], P['sw_wedge'] = p, d, e
        L, Rr = rim(fl(f) + judder(f - 1), n(0, lyaw(f))), rim(frr(f) + judder(f), n(0, ryaw(f)))
        P['footL_pin'], P['footR_pin'] = L + [0, 0, lift(f, 14.5, 19, .36) + lift(f, 26, 31, .46)], Rr + [0, 0, lift(f, 28, 33, .40)]
        P['footL_yaw'], P['footR_yaw'] = yaw(lyaw(f)), yaw(ryaw(f)); P['toeL'] = 26 * (A.pulse(f, 13, 3, 9) if f < 24 else 0.)
        if f > 49.4: az, el = np.radians(look(f)); P['gaze'] = A.lerp(np.asarray(P['gaze'], float), W(b + .3 + 10 * math.cos(el) * math.cos(az), -.3 - 10 * math.cos(el) * math.sin(az), 2.6 + 10 * math.sin(el)), climb(f))
        P['pos'] = P['pos'] + [0, 0, .24 * math.sin(math.pi * A.clamp((f - 26.8) / 5.6))]                                                         # knocked off his feet by the second blow
        w = palm_w(f)
        if w > 0: F = frame(d, e); q = edge(palm_u); P['handL_pin'] = p + F @ np.array([q[0] - .32, 0, q[2]]); P['handL_w'] = P['handL_aim'] = w; P['handL_fwd'], P['handL_palm'] = (.25, -.75, .60), (0., .62, .78); P['fistL'] = .1 * (1 - w)
        return P
    return dict(pose=pose, base=base, judder=judder, edge_w=edge_w)


def start(): """His pose one frame before this shot begins, for the end of s09."""; return act()['pose'](-1)


def build(S):
    st = S.stage(); ram = S.ramen(); ram.show_nest(False)                                            # the lens hangs where the noodles are
    K_ = act(); pose, base, judder, edge_w = (K_[k] for k in ('pose', 'base', 'judder', 'edge_w')); fr = S.frog(pose)
    # shoulder plates: where an arm crosses the chest above the horizontal the rig throws them up, or drops them, within one frame. Here they swing: the near one out of the first blow, the far one down after the heave, and in the glance it simply hangs
    plates = dict(L=(A.Track([(43, 80.), (49.5, -4., 'io'), (51, -1.1, 'io')]), A.Track([(69, -6.), (73, -4., 'io')])), R=(A.Track([(12, 15.3), (13, 3., 'out'), (16.3, 36., 'io'), (18.7, 31., 'io'), (21, 37., 'io')]), ))
    for q in 'LR': fr.plate(q, lambda f, a, q=q: next((T(f) for T in plates[q] if T.K[0][0] <= f <= T.K[-1][0]), a))
    # -- the enemy: free flight between the hits, solved onto the edge on every frame of contact --------------------------------------------
    TA, DA, TB, DB = A.Track(), A.Track(kind='dir'), A.Track(), A.Track(kind='dir'); S.hits = {}
    up = lambda d: props.flat_roll(d, D(0, -1, .3))                                                # the gold feathers face the lens
    def meet(T, K, f, tip, ds, m, e='in3', rel=True):
        b = base(f) + judder(f) if rel else 0.; ds = D(*ds); t, c = touch(edge_w(f), W(tip[0] + b, *tip[1:]), ds, D(*m), up(ds)); T.key(f, t, e); K.key(f, ds, e if e != 'in3' else 'in'); S.hits[f] = c
    for f, t, d, e in ((-4, (6.6, 3.2, 8.2), (.26, .50, .82), 'lin'), (3, (5.05, 1.3, 3.05), (.30, .46, .84), 'out'), (5, (4.9, 1.2, 2.95), (.32, .46, .83), 'io'), (8.4, (5.3, 2.1, 4.1), (.50, .42, .76), 'io')): TA.key(f, W(*t), e); DA.key(f, D(*d), e)
    for f in (12, 13): meet(TA, DA, f, (2.25, 1.0, 1.45), (.30, .42, .86), (-.35, -.94, 0), 'in3' if f == 12 else 'lin')
    for f, t, d, e in ((18, (5.4, 2.6, 4.3), (.42, .44, .79), 'out'), (25, (3.0, 1.6, 9.0), (.12, .46, .88), 'io'), (31, (.6, -.6, 9.6), (.10, .46, .88), 'io')): TA.key(f, W(*t), e); DA.key(f, D(*d), e)
    for f in range(36, 44): meet(TA, DA, f, (0., -.85, 3.2), (.10, .46, .88), (0, -.35, -.94), 'in3' if f == 36 else 'lin')
    for f, t, d, e in ((46.2, (4.6, 1.7, 4.9), (.54, .42, .73), 'io'), ): TA.key(f, W(*t), e); DA.key(f, D(*d), e)
    grind = A.Track([(48, 2.52), (54, 2.40, 'io'), (71, 2.18, 'lin')])
    for f in range(48, 73): meet(TA, DA, f, (1.95, -.35, grind(f)), (.70, .36, .62), (-.8, -.2, -.3), 'in3' if f == 48 else 'lin')
    for f, t, d, e in ((-2, (-9., 6., 14.), (-.20, .50, .84), 'lin'), (12, (-8., 5., 9.), (-.20, .50, .84), 'io'), (18, (-5.6, 3.0, 3.6), (-.42, .42, .80), 'out'), (20, (-6.1, 3.0, 3.8), (-.46, .42, .78), 'io')): TB.key(f, W(*t), e); DB.key(f, D(*d), e)
    for f in (24, 25): meet(TB, DB, f, (-2.1, .9, .75), (-.26, .42, .87), (.35, -.94, 0), 'in3' if f == 24 else 'lin')
    for f, t, d, e in ((31, (-5.6, 2.8, 4.4), (-.40, .42, .81), 'out'), (40, (-8., 6., 12.), (-.25, .50, .82), 'io'), (71, (-8., 7., 14.), (-.20, .50, .84), 'io')): TB.key(f, W(*t), e); DB.key(f, D(*d), e)
    sk = S.sticks(lambda f: dict(a=(TA(f), DA(f), up(DA(f))), b=(TB(f), DB(f), up(DB(f))))); sk.rescale(Q)
    # -- camera: over the pond, close; every blow shakes it; in the lock it closes on his face, then follows his eyes up the stick ----------------
    eye = A.Track([(0, (.9, -12.3, 1.35)), (12, (1.1, -11.7, 1.45), 'io'), (24, (.35, -11.6, 1.35), 'io'), (36, (.7, -11.2, 1.50), 'io'), (48, (1.0, -10.9, 1.55), 'io'), (50.5, (1.0, -10.9, 1.55)), (59.5, (-.1, -10.8, 1.50), 'io'), (66.5, (-.9, -8.3, 1.70), 'io'), (72, (-1.5, -8.2, 1.15), 'io')])
    tgt = A.Track([(0, (.10, 0, 1.95)), (12, (.60, 0, 2.05), 'io'), (24, (-.85, 0, 2.05), 'io'), (36, (.30, 0, 2.15), 'io'), (48, (.95, 0, 2.05), 'io'), (50.5, (.95, 0, 2.05)), (59.5, (-.70, 0, 1.90), 'io'), (66.5, (-1.20, 0, 2.20), 'io'), (72, (-.05, 0, 3.05), 'io')])
    zoom = A.Track([(0, 34.), (48, 34.), (61, 34.), (72, 26., 'io')]); horizon = A.Track([(0, -1.5), (11.4, -.5, 'io'), (12.6, 3.2, 'out'), (22, 1.5, 'io'), (23.4, 1.5), (24.6, -4.2, 'out'), (34, -1.5, 'io'), (35.4, -1.5), (36.6, 1.6, 'out'), (47.4, .6, 'io'), (48.6, -2.6, 'out'), (62, -5., 'io'), (72, -2.5, 'io')])
    S.camera(lambda f: W(*eye(f)), lambda f: W(*tgt(f)), lens=lambda f: zoom(f) * (1 + sum(k * A.pulse(f, h, .6, 7) for h, k in ((12, .05), (24, .06), (36, .08), (48, .05)))), focus=lambda f: fr.world('head', max(0, min(71, f)), (0, -.5, 2.8)), fstop=.14, roll=horizon, shake=[(12, .8), (24, 1.0), (36, 1.5), (48, 1.0)], handheld=.5)
    if '--raw' in sys.argv or S.mode in ('check', 'fast'): return
    # -- dressing: my own, because every spark has to start where the edge really touches ----------------------------------------------------
    import bpy
    from .. import fx
    from .s09 import ride, lens_at                                                                      # the lens does not drag the sparks of a hit sideways into slivers
    S.crisp(*HITS, LOCK); S.finish(fx=False); [bpy.data.objects.remove(o) for o in list(bpy.data.objects) if o.name.startswith('L_FLASH')]
    def floor(x, y): r = math.hypot(x, y); return 8.2 if abs(r - 10.3) < .27 else C.BROTH_Z if r < 10. else 0.
    def near(f): d = float(np.linalg.norm(S.hits[f] - S.cam_M[f][:3, 3])); return .40 * d, .85 * d
    hit = lambda q: S.hits[int(A.clamp(round(q), LOCK, 72))]; kw = dict(floor=floor, light=.4)
    fx.sparks('parry0', 11.6, S.hits[12], D(.72, -.42, .55), 80, power=1.1, near=near(12), seed=1, **kw)
    ride(S, fx.sparks('parry1', 23.6, S.hits[24], D(-.70, -.40, .60), 80, power=1.25, near=near(24), seed=2, **kw), 23, 40)
    for j, r in enumerate((-.86, .86)): ride(S, fx.sparks(f'parry2{j}', 35.6, S.hits[36], D(r, -.30, .34), 64, power=1.5, near=near(36), seed=3 + j, spread=30., **kw), 35, 52)
    ride(S, fx.sparks('lock', 47.6, S.hits[48], D(.35, -.55, .75), 60, power=1.2, near=near(48), seed=6, **kw), 47, 60)
    late = fx.sparks('grind', (48.5, 61.5), hit, D(.42, -.62, .06), 270, power=.85, near=near(58), seed=7, spread=26., life=.30, **kw); q = [(f, f + d) for f in range(50, 72) for d in (-.25, 0., .25)]      # they ride with the lens as soon as it pans: standing still in the world they were dragged into strips of orange paper (f52-58)
    C.bake_matrix(late, [48., 49.6] + [b for _, b in q], np.array([np.eye(4)] * 2 + [lens_at(S, b) @ R.inv4(lens_at(S, a)) for a, b in q])); late.cycles.use_motion_blur = True
    ride(S, fx.sparks('grind_thin', (61.5, 72), hit, D(.42, -.62, -.10), 50, power=.55, near=near(66), seed=8, spread=24., life=.26, **kw), 61, 72)
    [fx.sword_trail(fr, a, b, gain=g, width=w) for a, b, g, w in ((8, 12, 1., .62), (13, 20, .15, .34), (21, 24, .9, .55), (29, 35, .45, .42), (43, 47, .45, .42))]; fx.steam(0, 71, .5, frog=fr, shot=S, near=(5., 8.5))      # no wisp right in front of the lens: it stood at the edge of the picture like a brown post
    nt = bpy.data.materials['fx_TRAIL_8'].node_tree; g = next(n for n in nt.nodes if n.type == 'MATH' and n.operation == 'MULTIPLY' and not n.inputs[1].is_linked and n.inputs[1].default_value == 1.)
    C.bake_curve(nt, f'nodes["{g.name}"].inputs[1].default_value', 0, (9, 10, 11, 12, 13), (.45, .45, .55, 1., 1.))      # on the way to the hit the front of the trail stands beside the smeared blade like a card of paper; the crescent of the hit stays as it is
    # the road: when the grinding dies one hard glint leaves the contact and runs up the lacquer, gathering speed, out of the picture; his eyes climb after it, then the lens does
    def road(f): g = int(A.clamp(f, 48, 71)); s = .4 + .086 * max(0., f - 60.5) ** 2; d = sk.axis('a', g); p = sk.tip('a', g) + d * s; v = A.norm(S.cam_M[g][:3, 3] - p); return p + A.norm(v - d * (v @ d)) * sk.radius(s) + v * .12
    fx.glint((61, 70), road, size=.85, color=(.94, .97, 1.), angle=45., spin=0., name='GLINT_ROAD')
    # light of the blows: a hot point on the lacquer, and a softer one nearer to the lens that carries it over his armour
    def burst(f, off, hot, wide, dec=4): st.flash(f, S.hits[f] + D(0, -1, .1) * .22, (1., .66, .32), hot, dec, size=.10); st.flash(f, S.hits[f] + W(*off) - W(0, 0, 0), (1., .56, .22), wide, dec, size=.35, gloss=False)
    burst(12, (.5, -1.5, .2), 220., 1000.); burst(24, (-.5, -1.5, .4), 220., 1100.); burst(36, (0, -2.4, .9), 60., 850.); burst(48, (.8, -1.3, .2), 120., 700.)
    rg = np.random.default_rng(3)
    for f in range(50, 72, 2): a = 1. if f < 61 else .35; st.flash(f, S.hits[f] + D(.5, -.8, -.1) * .3, (1., .60, .26), float(rg.uniform(30, 80)) * a, 3, size=.10); st.flash(f, S.hits[f] + D(.75, -.8, -.1) * 1.5, (1., .55, .22), float(rg.uniform(140, 420)) * a, 3, size=.35, gloss=False)
    # polished steel shows what stands opposite: a cool card, seen by the blade alone, always near its mirror angle, never quite on it
    L = bpy.data.lights.new('L_BLADE', 'AREA'); L.shape = 'RECTANGLE'; L.size, L.size_y, L.color, L.energy = 9., 26., (.70, .85, 1.), 850.; o = C.link(bpy.data.objects.new('L_BLADE', L)); o.visible_camera = False; lc = bpy.data.collections.new('LL_BLADE'); lc.objects.link(fr.sword); L.id_data; o.light_linking.receiver_collection = lc
    fs, Ms = list(range(-1, S.dur + 1)), []
    for f in fs:
        K = fr.out['sword'][int(A.clamp(f, 0, S.dur - 1)) - fr.f0]; m = K[:3, 3] + K[:3, 2] * 1.6; v = A.norm(S.cam_M[f][:3, 3] - m); n = K[:3, 1]; r = 2 * (n @ v) * n - v; r = A.norm(r + np.array([tr(f, 31, .12), tr(f, 32, .12), tr(f, 33, .12)]) * .10); Ms.append(C.look_at(m + r * 30., m, up=K[:3, 2]))
    C.bake_matrix(o, fs, np.array(Ms))
    st.set(st_window=.66)
    # one street lamp in the window burns a white hole beside his cheek: put it out for this shot
    m = C.Mat('lampcover'); g = m.node('SeparateXYZ', Vector=m.coord('Generated')); q = m.vmath('LENGTH', m.node('CombineXYZ', X=m.math('SUBTRACT', g['X'], .5), Y=m.math('SUBTRACT', g['Z'], .5))['Vector'], out=1); e = m.node('Emission', Color=(.046, .028, .0275), Strength=1.); t = m.node('BsdfTransparent'); m.surface(m.mixshader(m.maprange(q, .28, .5, 0., 1., smooth=True), e['Emission'], t['BSDF']))
    x, z = -11.6, 12.7; c = C.mesh_obj('LAMPCOVER', [(x - 4.4, -104.4, z - 6.), (x + 4.4, -104.4, z - 6.), (x + 4.4, -104.4, z + 6.), (x - 4.4, -104.4, z + 6.)], [(0, 1, 2, 3)], None, m.mat, smooth=False); c.visible_shadow = c.visible_diffuse = c.visible_glossy = False
