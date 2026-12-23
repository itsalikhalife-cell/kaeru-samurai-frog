"""s13 Caught (96 f = 4 s). The diner's eye, nailed down, deadpan. f0 squeeze: cheeks, eyes, the helmet hops and sits crooked. A still moment. Then he pedals and points his sword at us, all dignity;
the sticks bring him closer to have a look. f32 they tighten, the fingers open, f36 the sword is gone, his eyes follow it down, f48 plop. He looks up at us: f52 "kero". f66 flick: he leaves, the
helmet stays in the air for a blink. We tilt down after it: f84 splash far below, f91 the helmet."""
import math
import numpy as np
from .. import anim as A, core as C, rig as R
from . import s12 as P                                         # the enemy's grip and the frog's pose on the last frame before the cut

SHOT = dict(id='s13', dur=96, mood='fight')
EVENTS = [(0, 'squeeze', {}), (17, 'swish', dict(gain=-9)), (20, 'swish', dict(gain=-9)), (23, 'swish', dict(gain=-9)), (32, 'creak', dict(gain=3)), (36, 'drop_sword', {}), (48, 'plop', {}), (52, 'kero', {}), (59, 'pop', {}), (66, 'flick', {}), (84, 'splash', dict(pos=(4.5, -4.7))), (91, 'helmet_plop', dict(pos=(4.7, -4.5))), (91, 'splash', dict(pos=(4.7, -4.5), power=.5))]     # 17-23: he saws at the lacquer; 32: the sticks tighten; 59: the helmet pops off; 91: it lands
G0, W0, MID = P.place(119), P.turn(119, P.PHI(119)), P.MID     # his middle and the attitude of the grip when s12 ends
EL = math.radians(28); BACK = np.array([0, -math.cos(EL), math.sin(EL)]); EYE = G0 + [0, 0, .5] + BACK * 15.6                 # the diner's eye
sp = lambda *k: A.Track([(f, v, 'spline') for f, v in k])

NEAR = A.Track([(0, 0.), (3, -.25, 'out'), (8, 0., 'io'), (46, 3.9, 'io'), (58, 4.05, 'io'), (64, 4.4, 'io'), (66, 4.2, 'in'), (69, 1.6, 'out'), (76, 2.4, 'io')])                                     # how far the sticks have brought him towards us, cm
SIDE = sp((0, 0.), (14, .16), (26, -.20), (38, .12), (50, 0.), (60, 0.))
TILT = A.Track([(0, -6.), (8, -8., 'io'), (46, -15., 'io'), (58, -15., 'io'), (64, -20., 'io'), (68, 26., 'in3'), (74, 10., 'io')])       # pitch of the whole grip (he leans back into it)
TWIST = sp((0, 0.), (10, 0.), (20, 7.), (31, -7.), (42, 2.), (50, 0.), (57, -3.), (63, 0.))                   # the hand turns him left and right to see what it has got
GAP = A.Track([(0, .60), (2, .34, 'out'), (5, .44, 'io'), (9, .41, 'io'), (26, .41), (31, .46, 'io'), (33, .30, 'out'), (40, .38, 'io'), (58, .38), (60, .32, 'out'), (64, .36, 'io'), (66, .60, 'in'), (68, 2.3, 'out'), (76, 2.8, 'io')])


PART = A.Track([(70, 0.), (79, 11., 'io3'), (95, 16., 'io')])                                                # after the flick the sticks part and leave, one to each side


def broth(name, body, gold, pale, tint=(.99, .76, .20), density=2.2):
    """Broth torn into the air: golden, a good half of what lies behind shines through, pale only on the wet edge and where it breaks into drops."""
    m = C.Mat(name); lp = m.node('LightPath'); d = m.math('MULTIPLY', lp['Ray Length'], density); comb = m.node('CombineColor'); [m.set(comb.n, i, m.math('POWER', t, d)) for i, t in enumerate(tint)]
    edge = m.math('POWER', m.node('LayerWeight', Blend=.45)['Facing'], 2.6); col = m.mix(edge, gold, pale); glass = m.node('BsdfGlass', Color=m.mix(m.node('NewGeometry')['Backfacing'], (1, 1, 1), comb['Color']), Roughness=0., IOR=1.34)['BSDF']
    milk = m.mixshader(.45, m.node('BsdfTranslucent', Color=col)['BSDF'], m.node('BsdfDiffuse', Color=col)['BSDF']); wet = m.mixshader(m.math('ADD', body, m.math('MULTIPLY', edge, .55), clamp=True), glass, milk)
    m.surface(m.mixshader(lp['Is Shadow Ray'], m.mixshader(m.math('ADD', .05, m.math('MULTIPLY', edge, .22)), wet, m.node('BsdfGlossy', Color=(1., .97, .90), Roughness=.16)['BSDF']), m.node('BsdfTransparent', Color=(.98, .84, .54))['BSDF'])); m.mat.diffuse_color = (.95, .62, .2, 1); return m.mat


def grip(f): return G0 + BACK * NEAR(f) + np.array([SIDE(f), 0, 0])                                           # his middle


def hand(f): return R.pyr((TILT(f), 6 * (1 - A.ramp(f, 2, 14)), TWIST(f)))                                    # attitude of the grip


def sticks(f):
    """The jaws of s12, carried rigidly by the grip."""
    J, W, g = P.jaw(119, GAP(f), GAP(f), 0.), hand(f) @ W0.T, grip(f); out = {}
    for k, (t, d, r) in J.items():
        Q = P.swing(d); face = W @ (Q[:, 0] * math.cos(math.radians(r)) + Q[:, 1] * math.sin(math.radians(r))); d1 = W @ d; Q1 = P.swing(d1); out[k] = (g + W @ (t - G0) + np.array([PART(f) * (1 if k == 'a' else -1), 0, 0]), d1, math.degrees(math.atan2(face @ Q1[:, 1], face @ Q1[:, 0])))
    return out


def droop(fr):
    """The loose ends of the scabbard cord were made for a scabbard at his hip; now that it dangles upright they stood out sideways like wires. Bent at the knot until they hang."""
    o = next(o for o in fr.coll.all_objects if o.name.startswith('SAYA_props')); Y0 = fr.solver.rest['saya']; v = C.get_verts(o.data); q = (v - Y0[:3, 3]) @ Y0[:3, :3]; knot = np.array([.005, .080, .535]); cord = (abs(q[:, 2] - .53) < .20) & ((q[:, 0] < -.11) | (q[:, 0] < -.01) & (q[:, 1] > .0665))
    for i in np.flatnonzero(cord): q[i] = knot + R.axis_rot((0, .88, -.43), 80 * A.ramp(-q[i, 0], .01, .07, 'io')) @ (q[i] - knot)
    v[cord] = q[cord] @ Y0[:3, :3].T + Y0[:3, 3]; o.data.vertices.foreach_set('co', v.astype(np.float32).ravel()); o.data.update()


def act():
    b = P.act().at(119); b = {k: v for k, v in b.items() if k not in ('R', 'pos', 'gaze', 'wind')}; pt = A.PoseTrack({**b, 'blinkL': .28, 'blinkR': .28, 'blink': 0., 'gaze_w': 1., 'eyes': (0, 0), 'fistR': 0., 'handR': (-1.1, -.5, .4)}); m = pt.move
    # squeeze: everything that can go outwards goes outwards
    m(0, 2, 'out', blinkL=-.5, blinkR=-.5, pupil=.40, brow=-.5, cheeks=1.35, throat=.55, smile=-.35, mouth=0., squash=1.13, head=(-13, 0, -3), handL=(1.28, -.42, .62), handL_fwd=(.75, -.35, .55), handL_palm=(.1, -.95, -.2), sw_pos=(-1.30, -.40, .62), sw_dir=(-.60, -.10, .79), footL=(.42, -.34, -.10), footR=(-.42, -.30, -.06), footL_rot=(-10, 22, 0), footR_rot=(-10, -22, 0), kneeL=-10., kneeR=-10.)
    m(0, 2, 'out', hip=(0, 0, -.13)); m(66, 70, 'io', hip=(0, 0, 0))
    m(5, 10, 'io', blinkL=-.1, blinkR=-.1); m(2, 8, 'io', squash=1.06, cheeks=1.15, throat=.35, head=(0, 0, 3)); m(3, 10, 'io', footL=(.33, -.06, -.22), footR=(-.34, -.10, -.18), footL_rot=(44, 6, 0), footR_rot=(40, -6, 0)); m(3, 9, 'io', handL=(1.10, -.60, .54), elbowL=30., elbowR=16., handL_fwd=(.12, -.94, -.30), handL_palm=(0, -.30, -.95), sw_pos=(-1.24, -.58, .36), sw_dir=(-.66, -.34, .66))
    # dignity: he saws at the lacquer, the feet pedal along. No effect. He lifts the sword for the great blow
    m(11, 16, 'out', brow=.95, squint=.40, blinkL=0., blinkR=0., pupil=.55); m(12.5, 18.5, 'io', head=(8, -21, -5)); m(11, 17, 'io', torso=(-7, -9, 0), cheeks=1.0, throat=.2); m(11, 17, 'io', elbowR=60., shR=(0, -.2, 0)); m(26, 31, 'io', elbowR=10., shR=(0, 0, 0)); m(10, 13, 'io', sw_pos=(-1.40, -1.05, .46)); m(16, 20, 'io', sw_pos=(-1.50, -1.05, .72), sw_dir=(-.66, .10, .74), sw_edge=(-.5, -.8, -.3)); m(28.5, 32, 'io', sw_pos=(-1.42, -.46, .90)); m(25.5, 29, 'io', head=(6, -4, -4)); m(26, 31, 'io', torso=(-6, 4, 3), handL=(1.08, -.66, .56))
    # and the sticks tighten: the hand flies open, the sword pops out like a cork, turns over once in the air, dives
    m(31.5, 34, 'out', cheeks=1.4, throat=.5, squash=1.13, brow=-.9, squint=0., blinkL=-.45, blinkR=-.45, pupil=.42, head=(-9, -3, 4), torso=(-6, 0, 0)); m(34.5, 36, 'in', gripR=0.); m(35, 37, 'out', handR=(-1.30, -.46, .92), fistR=0., handL=(1.16, -.60, .62)); m(37, 44, 'io', squash=1.08, cheeks=1.15, throat=.3, handL=(1.10, -.60, .54))
    m(36.5, 39., 'io', head=(-11, -24, 2)); m(36, 38, 'io', gaze_w=.5); m(39.5, 44, 'io', head=(12, -22, -3), brow=-.55, torso=(-6, -6, 0)); m(40, 44, 'io', blinkL=.22, blinkR=.22); m(39.5, 45.5, 'io', handR=(-1.44, -.66, .36), elbowR=22.)
    m(40.5, 43.5, 'io', gaze_w=0., eyes=(17, -7)); m(48.5, 50.5, 'io', gaze_w=1.); m(47, 48.5, 'out', blinkL=1., blinkR=1.); m(49, 51, 'io', blinkL=.02, blinkR=.02)
    # up to us. kero.
    m(48.5, 52, 'io', head=(-15, 0, 9), torso=(0, 0, 0), brow=-.75, pupil=.78); m(51, 53, 'out', mouth=.40, cheeks=.5, throat=.9, smile=-.1); m(54, 56.5, 'io', mouth=0., throat=.1, cheeks=.75, smile=-.3); m(55, 57, 'io', blinkL=.38, blinkR=.38, head=(-9, 0, 6)); m(58, 60, 'out', blinkL=-.5, blinkR=-.5, pupil=.42, cheeks=1.35, throat=.5, squash=1.12, brow=-.5, head=(-5, 0, 3)); m(60.5, 63, 'io', head=(-17, 0, 1), cheeks=1.0, squash=1.08)
    # flick: he goes backwards, arms and legs trailing up, face to us
    m(65, 68, 'out', mouth=.9, cheeks=.2, squash=1.12, head=(-14, 0, 0), handL=(1.05, -.55, 1.05), handR=(-1.10, -.50, 1.0), handL_aim=0., footL=(.46, -.95, .30), footR=(-.44, -.80, .10), footL_rot=(10, 10, 0), footR_rot=(24, -10, 0), kneeL=0., kneeR=0.); m(68, 76, 'io', squash=1., head=(12, 0, 6), handL=(.80, -1.05, .72), handR=(-.95, -.95, .86), footL=(.52, -1.02, .62), footR=(-.46, -.96, .34)); m(76, 84, 'io', handL=(1.12, -.80, .95), handR=(-.80, -1.08, .62), footL=(.42, -.98, .36), footR=(-.54, -1.02, .66))
    a = A.Track([(0, 0.), (10, 0.), (16, 1., 'io'), (31, 1.), (35, .15, 'out'), (46, .18), (62, .18), (65, 0., 'io')]); w = A.Track([(0, 0.), (15, 3.2, 'lin'), (31, 14.2, 'lin'), (62, 25., 'lin')])                      # pedalling: how much, and the turning cranks
    def swim(f): k, c = a(f), w(f); L = lambda q: (0, -.12 * k - .40 * k * math.cos(q), .14 * k + .24 * k * math.sin(q)); return dict(footL=L(c), footR=L(c + math.pi), footL_rot=(-26 * k * math.sin(c + .6), 0, 0), footR_rot=(26 * k * math.sin(c + .6), 0, 0), hip_rot=(0, 5 * k * math.sin(c), 4 * k * math.sin(c)), torso=(0, -7 * k * math.sin(c), -4 * k * math.sin(c)), head=(0, 4 * k * math.sin(c), 0), throat=.13 * (A.ramp(f, 36, 42) - A.ramp(f, 57, 58.5)) * (.5 - .5 * math.cos(f * .82)))          # ... and while he hangs there and thinks, his throat goes, like any frog's
    pt.layer(swim); return pt


def build(S):
    S.stage(); S.ramen(); pt = act(); fr = S.frog(); P.lids(fr); at = lambda f: int(min(max(round(f), 0), 95)); LET = 66.6; E0 = None if isinstance(fr, float) else P.edge_line(fr.sword); shoot = lambda f: (lambda u: u * (1.08 - .08 * u))(A.clamp((f - LET) / (84.5 - LET))); Z0, Z1 = grip(LET), np.array([4.5, -4.7, C.BROTH_Z - .6])
    fall = lambda f: Z0 + (Z1 - Z0) * shoot(f) + np.array([0, 0, -.24 * min(6., max(0., f - 84.5))])
    def body(f):
        Q = pt.at(f); g = grip(f) if f < LET else fall(f); W = hand(f); t = max(0., f - LET)
        if t: u = min(t, 18.); W = R.pyr((A.lerp(TILT(LET), -88., A.ramp(t, 0, 9, 'out')), -2.6 * u, 14 * math.sin(u * .3)))
        Q['R'] = W; Q['pos'] = np.asarray(g, float) - [0, 0, MID]; Q['pivot'] = MID; Q['wind'] = (0, 0, 90. * (t > 0)); return Q

    still = lambda f: G0 + BACK * NEAR(min(f, 60)) * .5 + np.array([0, 0, A.lerp(.84, 1.62, A.ramp(f, 8, 46))]) - EYE; deg = math.degrees; aim0 = lambda f: (lambda v: (deg(math.atan2(-v[2], math.hypot(v[0], v[1]))), deg(math.atan2(v[0], v[1]))))(still(f))
    PIT = sp((58, 0.), (63, -4.7), (67, -5.), (71, -5.), (73, -3.6), (75, 3.), (78, 16.4), (80, 25.4), (82, 31.8), (84, 34.9), (86.5, 35.7), (95, 35.8)); YAW = sp((71, 0.), (75, 2.4), (80, 9.2), (84, 14.4), (88, 16.6), (95, 17.2))        # the eye goes to the helmet, follows it down, overtakes it: there is the bowl, and there is he
    def aim(f): a, b = aim0(f); a, b = math.radians(a + PIT(f)), math.radians(b + YAW(f)); return EYE + 14. * np.array([math.sin(b) * math.cos(a), math.cos(b) * math.cos(a), -math.sin(a)])
    zoom = sp((0, 36.), (6, 36.2), (30, 38.), (74, 38.), (84, 41.), (95, 47.))
    if isinstance(fr, float): S.frog(body); S.sticks(sticks); S.camera(lambda f: EYE, aim, lens=zoom); return          # with a stand-in for Blender only the staging is wanted

    # the sword on the stick: edge on lacquer, 1 cm in front of him; zc = where along the blade it touches
    zc = A.Track([(17, 1.62), (20, .82, 'io'), (23, 1.62, 'io'), (26, .82, 'io'), (31, 1.2, 'io')]); high = A.Track([(11, 1.1), (17, 0., 'in'), (25.5, 0.), (30, 1.2, 'in')])
    def saw(f):
        t, d, _ = sticks(f)['b']; W = hand(f); s = 2.65; n = W @ [0, 0, 1.]; n = A.norm(n - d * (d @ n)); c = np.array(t) + d * s + n * P.h_(s); D = W @ A.norm([-.93, -.16, .06]); D = A.norm(D - n * (n @ D)); z = zc(f); E = -n; i = int(np.argmin(abs(E0[:, 2] - z)))
        return c - D * z - E * (E0[i][0] + .003) + n * high(f) + W @ np.array([0, -.62, -.16]) * math.sin(math.pi * onto(f)), np.stack([E, np.cross(D, E), D], 1)          # there and back the handle swings round his cheek
    onto = lambda f: A.ramp(f, 10.5, 16.5, 'io') * (1 - A.ramp(f, 26, 30.5, 'io')); M0 = fr.solver.solve(body(35.7))['sword']; com = M0[:3, 3] + M0[:3, 2] * 1.05; T0, TOP = 35.7, 39.
    def cork(f):
        """Out of his hand: up, a breath of nothing, down. It turns about its middle and leaves point first."""
        q = f - T0; h = .95; u = min(q, TOP - T0) / (TOP - T0); w = max(0., f - TOP); c = com + np.array([-.13 * min(q, 4.5), -.03 * q, h * (1 - (1 - u) ** 2) - .5 * .64 * w * w]); a = 11. * q + 2.6 * q * q
        return c, R.axis_rot((.12, -1., .10), a) @ M0[:3, :3]
    def blade(f):
        if f > T0: c, Rw = cork(f); return c - Rw[:, 2] * 1.05, Rw
        return saw(f)
    look = lambda f: (lambda M: M[0] + M[1][:, 2] * 1.1)(blade(min(f, 43.))); us = EYE + [0, 0, -.3]
    def pose(f):
        Q = body(f); w = 1. if f > T0 else onto(f)
        if w > 0: p, Rw = blade(f); Q.update(sw_w=w, sw_wpos=p, sw_wdir=Rw[:, 2], sw_wedge=Rw[:, 0])
        g = grip(f) if f < LET else fall(f); ahead = g + hand(min(f, LET)) @ np.array([0, -9., 2.6]); J = sticks(f) if f < LET else None
        sA = np.array(J['a'][0]) + np.array(J['a'][1]) * 3.2 if J else ahead
        T = [(-9, g + hand(min(f, LET)) @ np.array([0, -1.2, -.2])), (0, ahead), (8, sA), (11, look(min(max(f, 12), 26))), (25.5, us), (31.5, ahead), (36.2, look(max(f, 36))), (49, us), (60.2, g + hand(min(f, LET)) @ np.array([0, -1.2, 4.6])), (67, us)]; z = T[0][1]
        for t0, p in T[1:]: z = A.lerp(np.asarray(z, float), np.asarray(p, float), A.ramp(f, t0, t0 + 2., 'io'))
        Q['gaze'] = tuple(z); return Q
    fr.bake(pose, 0, 95)
    C.bake_visible(fr.sword, list(range(-1, 97)), [f < 47 for f in range(-1, 97)]); S.sticks(sticks); S._sticks.rescale(P.SC); P.tuck(fr); droop(fr); P.dent(fr, lambda f: GAP(f) if f < 67 else 9., belly=.20); P.hang(fr, lambda f: 1 - A.ramp(f, 68, 74), lambda f: 9 * math.sin(f * .42) * (f < 66)); pop = A.Track([(0, 1.), (2, 1.15, 'out'), (7, 1.07, 'io'), (14, 1.05, 'io'), (31, 1.05), (34, 1.14, 'out'), (41, 1.06, 'io'), (62, 1.05), (66, 1.12, 'out'), (74, 1., 'io')]); P.bulge(fr, pop, lambda f: (pop(f) - 1) * .55)
    for o in fr._named(*fr.HEADBAND): v = C.get_verts(o.data); v[:, :2] = (v[:, :2] - [0, .05]) * 1.025 + [0, .05]; o.data.vertices.foreach_set('co', v.astype(np.float32).ravel()); o.data.update()          # a little wider: his lids, open with shock, stood through it

    # the helmet: hops at the squeeze, sits crooked, stays behind at the flick, then remembers gravity
    POP, DROP, LAND = 59., 71., 91.
    hop = A.Track([(0, 0.), (1, .12, 'lin'), (3.5, .62, 'out'), (6.5, .07, 'in'), (8, .17, 'out'), (9.5, .06, 'in'), (31, .06), (33, .16, 'out'), (35, .06, 'in'), (POP, .06), (64., 1.22, 'out'), (66, 1.26, 'lin')]); lean = A.Track([(0, 0.), (4, -15., 'io'), (6.5, -19., 'in'), (9, -13., 'out'), (12, -15., 'io'), (31, -15.), (35, -19., 'out'), (47, -18.), (52, -15., 'io'), (POP, -15.), (66, -6., 'io')])
    worn = lambda f: fr.helmet_matrix(f) @ R.mat4(R.pyr((5 * min(1, hop(min(f, POP)) * 8), lean(f) * .35, -lean(f))), (0, 0, hop(f)))
    H0 = worn(66); Hr, END = H0[:3, :3], R.pyr((-74, -66, 0)); sink = np.array([4.7, -4.5, C.BROTH_Z + .74]); T_ = LAND - DROP
    def helmet(f):
        """On his head; popped off it; left behind; and down it goes, once over, to lie on its back in the broth as s14 finds it."""
        if f <= 66: return worn(f)
        q = f - 66.; t = A.clamp(f - DROP, 0., T_); go = lambda t: 1.019 * (t - 1.2 * (1 - math.exp(-t / 1.2))) + .015 * t * t; u = go(t) / go(T_); p = H0[:3, 3] + [0, 0, .10 * (1 - math.exp(-q / 2.6))]; w = max(0., f - LAND)      # nothing, nothing, then all at once
        return R.mat4(R.slerp_R(Hr, END, A.ease('io', u)) @ R.pyr((7 * math.exp(-w / 5) * math.sin(w * .7), 0, -360. * u ** 1.15 + 1.6 * min(q, 5.) * (1 - u) + 5 * math.exp(-w / 5) * math.sin(w * .6))), p + (sink - p) * u - [0, 0, .5 * math.exp(-w / 2.5) * math.sin(min(w, 6.) * .8)])
    from .. import core
    F = list(range(-1, 97)); [core.bake_visible(o, F, [f < 78 for f in F]) for o in S.helmet(helmet, start=0) if 'BROW' in o.name]; [core.bake_visible(o, F, [f >= 60 for f in F]) for o in fr._named(*fr.HEADBAND)]          # his brow plate belongs to the front of the helmet: seen from inside it would be a red tongue

    foc = lambda f: A.lerp(A.lerp(fr.world('head', at(min(f, 66)), (0, -.5, 2.7)), helmet(f)[:3, 3], A.ramp(f, 65, 68)), np.array([4.6, -4.6, 7.]), A.ramp(f, 79, 84))
    S.camera(lambda f: EYE, aim, lens=zoom, focus=foc, fstop=.17, shake=[(0, .7), (66, 1.1), (84, .5)], handheld=.25)
    sheet, drops = broth('s13_sheet', .17, (1., .71, .20), (1., .90, .60)), broth('s13_drops', .34, (1., .80, .36), (1., .93, .70)); o = S.finish(gain=.5, power=2.2, spray=5., mat=sheet)
    # light: it stays with him, then with the helmet, and goes down with it. Two lamps only the splash can see draw its rim and every drop
    import bpy
    st = S._stage; saw_ = P.steel(S, fr, A.Track([(12, 0.), (16, 1200., 'io'), (36, 1200.), (40, 400., 'io'), (41, 280.), (42, 170.), (43, 0., 'io')]), last=46); saw_.name = 'STEEL_saw'; saw_.data.size, saw_.data.size_y = 4., 8.; only = bpy.data.collections.new('ONLY_sword'); only.objects.link(fr.sword); saw_.light_linking.blocker_collection = only          # while he saws, the blade mirrors a direction that runs down through the stick: this wide card shines through everything but the sword, so that everybody sees a bright blade saw in vain. It stays lit until the sword has left his hand, for the second squeeze costs him the sword (f32-36), and is dimmed in flight: at 1200 W the blurred blade of f40-41 looked like white paper
    bulbs = st.ob['KITGLOW_glow'].data; v = C.get_verts(bulbs); v[np.linalg.norm(v - [-14., 50., -3.2], axis=1) < 2.4, 2] -= 400.; bulbs.vertices.foreach_set('co', v.astype(np.float32).ravel()); bulbs.update()          # one lamp of the kitchen lay on his open palm like a glowing ball
    st.place('AKACHOCHIN', rz=67)          # cut by the edge of the picture its lettering grinned like a carved pumpkin: turned away
    P.steel(S, fr, A.Track([(6, 0.), (12, 70., 'io'), (40, 90.), (46, 0., 'io')]), last=46); hang_ = fr.world('chest', 60); st.follow(lambda f: fr.world('chest', at(f)) if f <= 60 else A.lerp(hang_, np.array([3.4, -4.2, 8.]), A.ramp(f, 74, 84)))
    st.set(KEY__W=7600., KIT__W=28000., st_kitchen=1.22); st.set(f=(74, 84), KEY__W=2100., BAR__W=3800., FILL__W=150.); soup = np.array([4.5, -4.5, 6.7]); wet = [q for v in o['fluid'].values() for q in getattr(v, 'objs', [])]; [n.inputs['Material'].__setattr__('default_value', drops if 'drops' in q.name else sheet) for q in wet for md in q.modifiers if md.type == 'NODES' for n in md.node_group.nodes if n.type == 'SET_MATERIAL']
    for nm, dr, sx, sy, W, col, who, on in (('RINGS', (5.7, 16.3, 28.8), 9., 5., 2600., (1., .80, .55), [S._ramen.broth], (84, 87)), ('CROWN_F', (.17, -.69, .70), 9., 8., 8000., (1., .96, .86), wet, (74, 84)), ('CROWN_B', (-.60, .62, .50), 7., 5., 5000., (1., .94, .80), wet, (74, 84))):          # RINGS waits for the rings: before the splash its mirror image lay on him like white foam
        L = st._light(nm, 'RECTANGLE'); L.data.size, L.data.size_y, L.data.color = sx, sy, col; L.matrix_world = C.Matrix(C.look_at(soup + A.norm(np.array(dr)) * 36., soup, 0.).tolist()); st._link(L, who); C.bake_curve(L.data, 'energy', 0, [0, *on, 95], [0., 0., W, W])
