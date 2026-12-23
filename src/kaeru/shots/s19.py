"""s19 Itadakimasu (144 f). Home. Palms together, a bow that is meant (f30), he leans out over the edge of the pad for one noodle, slurps it (f78-108), swallows as frogs do, with his eyes (f114), and sighs (f122).

Screen plan: three-quarter view from his right, one slow push that never stops. He sits left of centre, the wet helmet beside him like a hat taken off at table, the two severed tips lean on the far rim like felled trees.
The pad is a scale: when he leans out for the noodle it tips under him (rip.pad_load), and he, the helmet and the noodle ride it."""
import math, sys
import numpy as np
from .. import anim as A, core as C, fluid as FL, fx as FX, poses as PO, props as PR, rig as R
from .s18 import steel
SHOT = dict(id='s19', dur=144, mood='calm')
EVENTS = [(14, 'pat', dict(pos=(-.65, -4.5, 7.7), what='palm on palm')), (30, 'bow', {}), (57, 'pat', dict(gain=-8, pos=(-.1, -3.9, 7.1), what='the left hand on the leaf')), (61, 'plop', dict(gain=-6, pos=(-2.4, -4.4, 6.7), what='two fingers close on the noodle')),
          (78, 'slurp', dict(until=108)), (98, 'drip', dict(pos=(-2.9, -3.4, 6.7), what='the tail of the noodle leaves the broth')), (102, 'flap', dict(what='it slaps him across both eyes')), (108, 'pop', dict(gain=-5, what='the lips close behind it')), (114, 'gulp', {}), (122, 'content', {})]
HOME, YAW = np.array([-.85, -3.65, C.PAD_TOP]), 14.          # where and how he sits
PICK = np.array([-2.40, -4.42, C.BROTH_Z + .06])             # where the noodle floats, just off the edge of the pad
HELMET = (np.array([1.32, -2.62, C.PAD_TOP + .87]), (0., -38., 0.))   # middle of the kabuto, (pitch, yaw, roll): it looks where he looks
LIPS = np.array([0, -1.06, 2.40])
LEFT, FLAT = HOME + R.rz(YAW) @ np.array([.66, -.46, .235]), np.array([-.22, -1., .10])   # his left wrist and fingers when the hand rests on the leaf beside his foot
SAYA = (0., 8., 13., 0.)                                     # sitting, the scabbard is pushed up in the sash until its end lies on the leaf


def sip(fr):
    """His right hand as a pair of tweezers. Extra pose channels:
      pick      0..1  the point between thumb and finger is taken to a goal in the world
      pick_to         that goal
      pick_lips 0..1  the goal slides to the middle of his lips, wherever his head is
      plant     0..1  the left hand stays where it is put on the leaf (handL_pin), flat, however he leans
    And a rule for his eyes: a look at something sinks only as far as the lower lid lets the pupil show."""
    sv = fr.solver; straight = sv.solve; T = sv.bone_table(); r0 = sv.rest

    def see(P, x):
        lo = max(0., P['blink']) + (1 - max(0., P['blink'])) * .55 * P['squint']; lim = 37. - 34. * lo + .5 * 34. * lo * lo - 9.; H = x['G']['head']; Rd = H[:3, :3] @ np.linalg.inv(r0['head'][:3, :3]); e = .5 * (x['G']['eye.L'][:3, 3] + x['G']['eye.R'][:3, 3])
        d = Rd.T @ (R.ap(np.linalg.inv(x['M']), np.asarray(P['gaze'], float)) - e); h = max(.8, math.hypot(d[0], d[1])); low = -math.tan(math.radians(lim)) * h
        return P if d[2] >= low else {**P, 'gaze': R.ap(x['M'], e + Rd @ np.array([d[0], d[1], low]))}

    def solve(pose):
        P = {**R.NEUTRAL, **pose}; w = P.get('pick', 0.); x = straight(P); h = P.get('plant', 0.)
        if h > 0: Rc = x['G']['chest'][:3, :3].T; P.update(handL_w=h, handL_fwd=A.lerp(np.asarray(P['handL_fwd'], float), Rc @ FLAT, h), handL_palm=A.lerp(np.asarray(P['handL_palm'], float), Rc @ np.array([0, 0, -1.]), h)); x = straight(P)
        if w > 1e-4:
            M, Q = x['M'], x['S']; at = lambda b, p: R.ap(M @ Q[b], p); lip = .5 * (at('jaw', LIPS) + at('head', LIPS)); u = P.get('pick_lips', 0.); goal = A.lerp(np.asarray(P['pick_to'], float), lip, u) + np.array([0, -.55 * math.sin(math.pi * u), 0])
            for _ in range(2):
                M, Q = x['M'], x['S']; at = lambda b, p: R.ap(M @ Q[b], p); now = .5 * (at('fing2.R', T['fing2.R'][1]) + at('thumb.R', T['thumb.R'][1])); wr = R.ap(M, x['G']['hand.R'][:3, 3]); x = straight({**P, 'handR_pin': wr + (goal - now), 'handR_w': w}); q = wr + (goal - now)
        if P['gaze_w'] > 1e-3: G = see(P, x); x = x if G is P else straight({**G, 'handR_pin': q, 'handR_w': w} if w > 1e-4 else G)
        x['pose'] = P; return x
    sv.solve = solve; return fr


def act(S):
    """The performance as a PoseTrack."""
    snout = HOME + R.rz(YAW) @ np.array([0, -1.75, 1.72])     # just in front of his lips: his eyes cross when the noodle arrives
    base = {**PO.full('meditate'), 'pos': HOME, 'rot': (0, YAW, 0), 'torso': (6, 0, 0), 'head': (10, -10, 0), 'blink': .40, 'squint': .10, 'smile': .35, 'brow': 0., 'throat': .05, 'mouth': 0., 'cheeks': 0., 'gaze': (-2.6, -8.6, 7.1), 'gaze_w': 1., 'handL_aim': 1., 'handR_aim': 1.,
            'sheathed': 1., 'draw': 0., 'air': 0., 'lay': 0., 'saya': SAYA, 'pick': 0., 'pick_to': PICK, 'pick_lips': 0., 'pupil': .95, 'plant': 0., 'handL_pin': LEFT}
    pt = A.PoseTrack(base)
    # f0-14 the look at the food, he sits up, the hands find each other; the eyes close as the palms touch
    pt.move(2, 12, 'io', torso=(-2, 0, 0), head=(2, -6, 0), throat=.2)
    pt.move(4, 14, 'io3', handL=(.115, -.90, -.10), handL_fwd=(-.05, -.34, 1), handL_palm=(-1, 0, 0), fistL=0.).move(5, 14, 'io3', handR=(-.115, -.90, -.10), handR_fwd=(.05, -.34, 1), handR_palm=(1, 0, 0), fistR=0.)
    pt.move(9, 15, 'io', blink=1., gaze_w=0.).move(14, 20, 'io', throat=.05)
    # f17-30 the bow: from the hips, then the chest, the big head arrives last and stays down; he means it (never so deep that we lose his closed eyes, and a little to the left, past the helmet: its crescent must not grow out of his head)
    pt.move(17, 28, 'io3', hip_rot=(12, -14, 0)).move(17, 30, 'io3', torso=(25, -10, 0)).move(19, 32, 'io3', head=(1, -4, 0)).move(17, 30, 'io3', handL=(.115, -.92, .04), handR=(-.115, -.92, .04)).move(30, 39, 'io', torso=(27, -10, 0)).move(32, 40, 'io', head=(4, -4, 0))
    # f38-50 up again, chest first, head last; the eyes open before the head is up, and they are already on the food
    pt.move(38, 48, 'io', torso=(3, 0, 0), hip_rot=(3, 0, 0), handL=(.115, -.90, -.10), handR=(-.115, -.90, -.10)).move(41, 52, 'io', head=(1, -14, 0)).move(42, 47, 'io', blink=.12, squint=0.)
    pt.set(42, gaze=PICK).move(42, 46, 'io', gaze_w=1., pupil=1.15).move(46, 51, 'io', brow=-.1)
    # f46-61 the hands part; he leans out over the edge, the left hand holds on to the leaf, two fingers close on the noodle
    pt.move(46, 56, 'io', handL=(.60, -.62, -.40), handL_fwd=(-.25, -1, -.15), handL_palm=(0, 0, -1), fistL=.20).move(48, 57, 'io', plant=1.)
    pt.move(47, 60, 'io', torso=(27, -42, 0), hip_rot=(8, -14, 0)).move(47, 59, 'io', head=(-19, -10, 0), blink=.04).move(47, 57, 'io', pick=1.).set(46, pick_to=PICK + [.10, 0, .50]).move(52, 59, 'io', pick_to=PICK).move(45, 58, 'io', handR=(-.80, -1.0, -.40), handR_fwd=(-.10, -.66, -.74), handR_palm=(.80, -.30, .15), fistR=.32).move(50, 58, 'io', mouth=.10)
    pt.move(59, 61.5, 'io', fistR=.78)
    # f63-78 he draws it up, the eyes ride on it until they cross, the mouth opens in time, and closes on it
    pt.move(63, 76, 'io', torso=(-1, 0, 0), hip_rot=(0, 0, 0)).move(63, 77, 'io', pick_lips=1.).move(63, 75, 'io', handR_fwd=(.42, .30, .85), handR_palm=(.95, -.15, -.40)).move(64, 76, 'io', head=(-6, -2, 0)).move(64, 76, 'io', gaze=snout).move(66, 74, 'io', mouth=.50, blink=.03).move(74.5, 78, 'io', mouth=.14)
    # f78-108 the slurp. Two happy pulls and a long one; the first taste shuts his eyes, the cheeks fill, the hand goes home to the knee
    pt.move(77, 82, 'io', gaze_w=0.).move(79, 82, 'io', fistR=.35).move(80, 92, 'io', pick=0., handR=(-.60, -.62, -.52), handR_fwd=(.25, -1, .06), handR_palm=(0, 0, -1), fistR=.26).move(78, 85, 'io', smile=1.).move(80, 86, 'io', blink=1.).move(80, 104, 'lin', cheeks=.80).move(104, 108, 'out', cheeks=1., mouth=0.)
    # f108-121 one bite, then the gulp: a frog pushes with his eyes. They open wide: that good?
    pt.move(110, 114, 'in', squint=1., smile=.35, head=(8, -2, 0), cheeks=.40, throat=.85).move(114, 119, 'io', head=(-5, -2, 0), cheeks=.12, throat=.05, squint=0.).set(112, gaze=(-1.7, -10.0, 8.25), gaze_w=1.).move(115, 118.5, 'io', blink=-.10, pupil=1.2, smile=.5, mouth=.05).move(114, 121, 'io', torso=(-5, 0, 0))
    # f122 the smallest sigh, and he basks: the breath sinks out of his chest, the chin stays up like a frog in the sun. From below his lid lines are two happy arches (from above they are only two flat lines)
    pt.move(122, 131, 'io', smile=1., cheeks=.26).move(122.5, 129, 'io', blink=1.).move(122, 133, 'io', torso=(7, 0, 0)).move(123, 137, 'io', head=(-13, -13, 9)).move(120.5, 124, 'io', mouth=.17).move(126, 133, 'io', mouth=0.)
    chew = lambda f: A.ramp(f, 79, 83) * (1 - A.ramp(f, 103, 107)); pull = lambda f: sum(A.pulse(f, c, 3., 7) for c in (80, 88, 97))

    def life(f):
        q = pull(f); br = math.sin(f * 2 * math.pi / 50 + .4); up = A.ramp(f, 115, 121) * (1 - A.ramp(f, 122, 130)); jl = A.pulse(f, 108, 1., 4.); sl = A.pulse(f, 101.4, 1., 6.); bow = A.ramp(f, 17, 27) * (1 - A.ramp(f, 44, 56))      # wet ribbons hang when he bows
        return dict(head=(-4.5 * q + .5 * br - 4. * jl - 2. * sl, -4. * sl, 2.2 * math.sin(f * .31) * chew(f) - 5. * sl), squint=.6 * sl, shL=(0, 0, .085 * q + .012 * br + .07 * up), shR=(0, 0, .085 * q + .012 * br + .07 * up), handR=(0, 0, .14 * A.ramp(f, 46, 52) * (1 - A.ramp(f, 53, 59))), torso=(-2. * q - .8 * br, 0, 0), fistL=.07 * q, fistR=.4 * q * A.ramp(f, 88, 94), throat=.07 * (.5 + .5 * math.sin(f * 2 * math.pi / 13)) * (1 - A.ramp(f, 76, 80)) + .06 * (.5 + .5 * br),
                    toeL=(13 + 13 * math.sin(f * 1.25)) * chew(f), toeR=(13 + 13 * math.sin(f * 1.25 + 1.6)) * chew(f), wind=(5 * math.sin(f * .06) + 30 * bow, 7 + 40 * bow, 24 - 260 * bow))
    pt.layer(life); return pt


def lean(f):
    """What the pad carries: his weight goes out with him to the noodle and comes home. (sink cm, dx, dy) from the middle of the pad."""
    o = A.ramp(f, 48, 60, 'io') * (1 - A.ramp(f, 63, 76, 'io')); b = A.ramp(f, 18, 30, 'io') * (1 - A.ramp(f, 38, 49, 'io')); return .050, -.30 - .95 * o, -.10 - .45 * o - .45 * b


def catchlight(S, fr, at=(-.30, .24), size=(5., 7.), dist=14., watts=2600., color=(1., .87, .68)):
    """The window of the shop in his eyes: a warm card that only his corneas mirror, always at the same place of the eyeball (at = right, up, in radii) wherever camera and head go."""
    import bpy
    L = bpy.data.lights.new('CATCH', 'AREA'); L.shape = 'RECTANGLE'; L.size, L.size_y = size; L.color = color; L.energy = watts; o = C.link(bpy.data.objects.new('CATCH', L)); o.visible_camera = o.visible_diffuse = o.visible_transmission = False
    q = bpy.data.collections.new('LL_CATCH'); [q.objects.link(x) for x in fr.coll.all_objects if x.name.startswith(('CORNEA', 'TEAR'))]; o.light_linking.receiver_collection = q; n = np.array([*at, math.sqrt(1 - at[0] ** 2 - at[1] ** 2)]); r = 2 * n[2] * n - [0, 0, 1]; F = list(range(S.f0 - 1, S.f1 + 2)); M = []
    for f in F: e = fr.world('head', f, (0, -.3, 2.98)); M.append(C.look_at(e + np.asarray(S.cam_M[f])[:3, :3] @ r * dist, e))
    C.bake_matrix(o, F, np.array(M)); return o


# how much noodle still hangs out of his mouth (cm): from f92 the third pull takes it faster, the tail leaves the broth in f98; what is left lands on his face in f102, sticks there and goes last of all
OUT = A.Track([(f, x, 'lin') for f, x in ((92, 7.27), (94, 6.10), (95, 5.40), (96, 4.75), (97, 4.15), (98, 3.65), (99, 3.35), (100, 3.15), (101, 3.03), (102, 2.95), (103, 2.85), (104, 2.70), (105, 2.45), (106, 1.75), (107, 0.80), (108, -0.45))])


# the last of it is drawn by hand. LASH: the loop that runs down the noodle while its end flies (cm to the right of his lips and above them, in the picture plane); FACE: the way it lies on his skin,
# out of the corner of the mouth, over the cheek and across both closed eyes (head space, laid with a probe)
LASH = {99: ((0.00, 0.00), (0.32, -0.18), (0.65, -0.48), (0.76, -0.87), (0.61, -1.23), (0.29, -1.45), (-0.10, -1.52), (-0.48, -1.50), (-0.84, -1.43), (-1.19, -1.34)), 100: ((0.00, 0.00), (0.35, -0.10), (0.74, -0.19), (1.10, -0.39), (1.32, -0.71), (1.29, -1.06), (1.06, -1.32), (0.74, -1.39), (0.39, -1.32), (0.19, -1.26)), 101: ((0.00, 0.00), (0.32, 0.06), (0.65, 0.23), (0.97, 0.39), (1.32, 0.39), (1.58, 0.16), (1.61, -0.19), (1.39, -0.45), (1.06, -0.48), (0.81, -0.37))}
FACE = np.array([(-0.00, -1.06, 2.40), (0.15, -1.09, 2.35), (0.30, -1.11, 2.45), (0.46, -1.05, 2.53), (0.61, -0.97, 2.62), (0.73, -0.88, 2.74), (0.75, -0.83, 2.90), (0.59, -0.85, 2.99), (0.41, -0.81, 3.02), (0.25, -0.72, 2.98), (0.10, -0.61, 2.96), (-0.04, -0.57, 3.00), (-0.16, -0.65, 3.10), (-0.31, -0.76, 3.14), (-0.48, -0.83, 3.16), (-0.67, -0.83, 3.18), (-0.85, -0.78, 3.15), (-0.99, -0.69, 3.07)])


def whip(S, fr, mouth):
    """The noodle of the slurp. Until f98 the solver has it; then its end flies round (f99-101), slaps him across the eyes (f102), sticks there for three more frames and is drawn in along its own way."""
    n = FL.SlurpNoodle('slurp', mouth, 40, 116, slurp=(78, 108)); d = n.feed; L = (n.M - 1) * n.seg; n.feed = lambda f: d(f) if f < 92 else (L - OUT(f)) / (L + .45); n.solve(); sl = np.arange(n.M) * n.seg
    for f in range(99, 108):
        p, o = n.mouth(f); M = np.asarray(S.cam_M[f])[:3, :3]; q = np.array([M @ [x, y, .10 + .28 * min(1., math.hypot(x, y) / .8)] for x, y in LASH[f][1:]]) + p if f < 102 else np.array([fr.world('head', f, x) for x in FACE[1:]]); q = np.vstack([p, q])
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; way = A.Track([(a, b, 'spline') for a, b in zip(t, q)]); q = np.array([way(u) for u in np.linspace(0, t[-1], 300)]); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; s = sl - (L - OUT(f)); deep = np.maximum(-s, 0)[:, None]
        n.X[f - n.f0, 0] = np.where(s[:, None] > 0, np.stack([np.interp(s, t, q[:, a]) for a in range(3)], 1), p - o * (.42 * (1 - np.exp(-deep / .42)) + 1e-3 * deep))
    x = n.X[82 - n.f0, 0, 5:16]; w = np.asarray(S.cam_M[82])[:3, 3] - x; n.X[82 - n.f0, 0, 5:16] = x + .45 * w / np.linalg.norm(w, axis=1, keepdims=True) * np.sqrt(np.sin(np.pi * np.arange(11) / 10).clip(0))[:, None]      # f82: for this one frame it ran through his hand and cuff (f81 and f83 it is in front of them). Moved along the line of sight only: in the picture it stays where it was
    n.V = np.gradient(n.X, axis=0) * 24.; n.tail_free = 98; return n


# the drop that stays behind on his chin: point and normal in jaw space, f105-114 (a fixed way over his skin)
BEAD = np.array([(.087, -1.020, 2.293, .14, -.83, -.54), (.127, -.968, 2.273, .11, -.74, -.66), (.174, -.917, 2.218, .15, -.80, -.59), (.211, -.862, 2.155, .19, -.84, -.51), (.211, -.840, 2.108, .22, -.86, -.46), (.206, -.825, 2.075, .23, -.83, -.51), (.218, -.853, 2.047, .28, -.81, -.51), (.254, -.941, 2.014, .40, -.85, -.34), (.295, -1.043, 1.982, .43, -.90, -.07), (.314, -1.094, 1.970, .46, -.89, .02)])


def bead(S, fr):
    """One drop of broth runs from the corner of his mouth down the chin and hangs on until the gulp shakes it off (f114). A deeper amber than his chin becomes in the grade, but never red."""
    V, K = FX._icosphere(4); V = np.asarray(V, float); V = V * np.stack([1 - .18 * V[:, 2], 1 - .18 * V[:, 2], np.ones(len(V))], 1); m = C.Mat('s19_bead'); m.bsdf(**{'Base Color': (.92, .35, .04, 1), 'Roughness': .03, 'IOR': 1.34, 'Coat Weight': 1., 'Coat Roughness': .02}); o = C.mesh_obj('BEAD', V, K, None, m.mat); F = list(range(104, 122)); M = []
    for f in F:
        q = BEAD[min(max(f, 105), 114) - 105]; g = min(f, 114); J = lambda x: np.asarray(fr.world('jaw', g, x), float); p = J(q[:3]); n = A.norm(J(q[:3] + q[3:]) - p); d = max(0, f - 114); fall = A.ramp(f, 114, 116); z = A.norm(np.array([0, 0, 1.]) * (1 + 3 * fall) - n * n[2] * (1 - fall)); y = A.norm(n - z * (n @ z)); r = .092 * A.ramp(f, 104, 107.5, 'out')
        M.append(R.mat4(np.stack([np.cross(y, z) * r, y * r * A.lerp(.72, .95, fall), z * r * 1.18], 1), p + n * r * .45 - np.array([0, 0, .05 * d + .053 * d * d])))
    C.bake_matrix(o, F, np.array(M)); C.bake_visible(o, [104, 105, 120], [False, True, False]); return o


def lamp(S, fr, name, obs, off, size, color, watts):
    """A soft lamp for a few things alone, without a mirror image on anything wet. It hangs at off (cm) from the middle of his face; watts(f)."""
    import bpy
    L = bpy.data.lights.new(name, 'AREA'); L.shape = 'DISK'; L.size = size; L.color = color; o = C.link(bpy.data.objects.new(name, L)); o.visible_camera = o.visible_glossy = o.visible_transmission = False; q = bpy.data.collections.new('LL_' + name); [q.objects.link(x) for x in obs]; o.light_linking.receiver_collection = q
    F = list(range(S.f0 - 1, S.f1 + 2)); at = [fr.world('head', max(S.f0, min(S.f1, f)), (0, -.6, 2.6)) for f in F]; C.bake_matrix(o, F, np.array([C.look_at(p + np.array(off), p) for p in at])); C.bake_curve(L, 'energy', 0, F, [watts(f) for f in F])


def build(S):
    st = S.stage(); ram = S.ramen(); FL.PREFIX = S.id; cl = lambda f: max(S.f0, min(S.f1, f)); fr = sip(steel(S.frog(None))); fr.bake(act(S), S.f0, S.f1); fr.wet(.55)
    # the lens looks down over the rim into his world and sinks to his eye level as it comes closer
    D = A.Track([(0, 19.0), (60, 17.0, 'io'), (112, 13.0, 'io'), (143, 12.5, 'io')]); az = A.Track([(0, 21.), (143, 18., 'io')]); up = A.Track([(0, 3.9), (60, 3.6, 'io'), (112, 1.75, 'io'), (143, 1.45, 'io')]); tgt = A.Track([(0, (.50, -3.4, 8.62)), (60, (.02, -3.5, 8.34), 'io'), (112, (-.40, -3.6, 8.66), 'io'), (143, (-.45, -3.65, 8.72), 'io')])
    eye = lambda f: tgt(f) + np.array([-math.sin(math.radians(az(f))) * D(f), -math.cos(math.radians(az(f))) * D(f), up(f)])
    tips = PR.Sticks.load(1.6); tips.lean('a', 21, s=3.6, inside=1.5, depth=.5, face=eye(30), slant=60., roll=60); tips.lean('b', 31, s=3.6, inside=2.1, depth=.35, face=eye(30), slant=51., roll=200)
    raw = S.mode in ('num', 'raw') or '--raw' in sys.argv; kab = R.mat4(R.pyr(HELMET[1]), HELMET[0])
    if not raw:                                              # the pad moves first, everybody on it follows, then the noodle hangs from lips that are really there
        rip = FL.Ripples(S.f0, S.f1, calm=.010); rip.pad_load(lean); rip.solve(); ride = rip.P.copy(); rip.carry(fr)
    S.camera(eye, tgt, lens=A.Track([(0, 49.), (112, 54., 'io')]), focus=lambda f: fr.world('head', cl(f), (0, -.75, 2.65)), fstop=.12, handheld=.10)
    if raw: S.helmet(lambda f: kab); S.finished = True; return
    for o in S.helmet(lambda f: rip.pad_matrix(cl(f)) @ kab): o['wet'] = 1.      # it came out of the broth as he did
    L = FL.lips(fr, 'R', (75, 78)); p0 = L(61)[0]; mouth = lambda f: (A.lerp(p0, L(f)[0], A.ramp(f, 60, 61.5)), L(f)[1]); mouth.body = L.body
    n = whip(S, fr, mouth); n.bake(ripples=rip); C.bake_visible(n.drops, [39, 117], [True, False])      # their flight is stored up to f116: what is still in the air then would hang there until the cut (one did, before the helmet)
    rip.solve(); rip.P = ride; rip.bake(ram); S.finish(fluid=False, fx=False, light=S.mode != 'check')
    if S.mode == 'check': return
    # steam only behind him, where the lamps of the kitchen shine through it. The sigh has no cloud: anything white in front of this face is one thing too many
    FX.steam(S.f0, S.f1, .85, region=(.6, 4.6, C.BROTH_Z, 5.0), frog=fr, shot=S, near=(11., 17.), avoid=[(*HELMET[0], 1.7)], seed=4); FX.dress(S, only={'motes'})
    st.mood(S.mood, **LIGHT); ca = catchlight(S, fr); ca.light_linking.receiver_collection.objects.link(bead(S, fr))
    # during the bow the big yolk was brighter than the hero; and the noodle on his face shall be as yellow as it was in the air
    lamp(S, fr, 'HIM', [o for o in fr.coll.all_objects if o.type == 'MESH' and not o.name.startswith(('LOOSE', 'CORNEA', 'TEAR'))], (-7., -10., 9.), 9., (1., .86, .66), lambda f: 1200. * (1 - A.ramp(f, 38, 62))); lamp(S, fr, 'NOODLE', [n.obj], (-5., -8., 7.), 6., (1., .84, .58), lambda f: 900. * A.ramp(f, 99, 102) * (1 - A.ramp(f, 106, 108)))


# the warmest light of the film: gold from behind on both shoulders, the kitchen a little lower than usual so that he is the brightest thing at his own table
LIGHT = dict(kitchen=.52, fill=.7, lamp=2.5, key=1.05, KICK__color=(1., .62, .28), KICK__W=6800., KICK2__W=6800., RIM_L__color=(1., .72, .42), RIM_L__W=1800.)
