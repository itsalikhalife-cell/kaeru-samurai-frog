"""s12 Perfection (120 f = 5 s). Time has stopped. An arrow (he drills through the air behind his blade, f0-40), a circle (the blade unfolds, kisses the lower stick
f48, the upper f60, the lower again f72: a ring of sparks closes around him), a statue (he turns upright, sword out, eyes shut: perfection, f86-100). Then the sticks shut on his belly.
World: he flies towards -X at C0; the sticks reach in from the diner (-Y) as an over/under jaw and turn upright with him. The camera goes 200 degrees round him: neon, black, lanterns."""
import math
import numpy as np
from .. import anim as A, core as C, rig as R, poses as PO, props

SHOT = dict(id='s12', dur=120, mood='fight')
EVENTS = [(0, 'slowmo', {}), (48, 'ring', dict(until=74)), (60, 'glint', dict(gain=3, pan=-.1)), (72, 'glint', dict(gain=5)), (94, 'glint', dict(gain=1, pan=-.3)), (100, 'snap', {})]             # 60, 72: the blade kisses the upper, then the lower stick again; 94: a star on the tip
C0 = np.array([0., -7., 28.])                                  # where time stops for him
SC = 1.35                                                      # size of the enemy
MID = 1.35                                                     # height on his body about which he turns
SR = 1.5                                                       # the sticks hold him this far from their tips
HOLD = .60                                                     # half the clear distance between the sticks when they have him
WAIST = MID - .23                                              # ... at this height (rest space): the sash
sp = lambda *k: A.Track([(f, v, 'spline') for f, v in k])
h_ = lambda s: float(props.stick_h(s / SC)) * SC               # half thickness of a stick s cm from its tip

HERO = ((26, .60, -.62, 9.8, .30, 'clear'), (26, .84, .10, 10.8, .17, 'amber'), (26, .30, -.80, 9.4, .12, 'clear'), (26, -.80, .52, 11.5, .15, 'amber'), (26, .72, -.18, 10.4, .07, 'clear'), (64, -.62, -.30, 11., .20, 'clear'), (64, .66, .30, 12.5, .22, 'amber'), (94, -.78, -.42, 9.5, .17, 'amber'), (94, .44, .58, 9.8, .12, 'clear'))      # the drops that matter: placed where the lens wants them (frame, screen x, y, depth, radius)
DROPS = '-6.087,-7.724,26.949,0.3,c -7.164,-7.995,29.091,0.17,a -3.231,-4.908,26.486,0.12,c 3.456,-6.32,30.261,0.15,a -6.969,-8.302,29.022,0.07,c -0.76,-1.215,27.759,0.2,c 0.924,-12.683,28.838,0.22,a -5.661,-5.917,28.448,0.17,a 3.449,-6.836,30.193,0.12,c 6.356,-3.396,30.545,0.0765,a 6.225,-7.121,29.402,0.0583,a -7.48,-6.917,25.265,0.1466,c 4.023,-6.254,29.507,0.0812,c 4.737,-2.404,28.655,0.0395,a 3.877,-1.04,26.114,0.0612,a -3.268,-10.118,27.878,0.0435,a -6.471,-3.644,29.446,0.0905,c -0.449,-15.439,26.659,0.0635,a 5.885,-10.195,25.147,0.1676,c -2.773,-3.412,25.956,0.1128,a -1.61,-1.064,30.86,0.0545,a -2.505,-3.965,29.959,0.1623,a 7.158,-4.417,31.047,0.0835,c 5.063,-7.442,32.521,0.0436,a 9.196,-8.951,26.848,0.1334,a -2.175,-4.585,24.792,0.099,a -2.081,-6.377,22.925,0.0422,a -2.252,-1.235,28.205,0.1106,a 8.326,-6.071,29.52,0.044,c 9.543,-8.666,29.151,0.03,c 5.25,-9.68,27.126,0.0541,c 1.692,-8.105,33.491,0.079,a 4.455,-11.059,24.113,0.1015,c -8.493,-5.027,30.67,0.2351,a 7.615,-9.062,29.592,0.0474,a -3.238,-6.621,31.995,0.0375,a -2.2,-14.012,28.948,0.0691,a -8.094,-6.455,28.72,0.0962,a -2.511,-1.552,23.916,0.0634,a -2.484,-1.343,25.22,0.03,a -2.66,-3.927,23.109,0.0307,a -4.524,-3.946,31.251,0.0839,a 6.24,-13.121,28.079,0.0316,a 5.563,-6.444,25.459,0.1762,a 5.113,-10.961,26.559,0.1072,a 1.671,-7.777,25.226,0.0712,a -4.2,0.503,28.248,0.03,a -9.117,-8.082,28.723,0.0713,c 6.112,-6.496,27.547,0.0342,a 1.769,0.149,31.012,0.1442,a 3.757,-11.199,26.876,0.0351,a 0.007,-14.984,28.868,0.0363,c 8.815,-8.537,29.646,0.0643,a 1.82,-11.422,29.272,0.1142,a 3.067,0.772,28.703,0.1506,a 4.075,-8.665,31.337,0.0546,a -1.738,-2.029,31.808,0.0517,c 2.215,-3.707,28.543,0.0786,a 7.103,-11.933,30.556,0.125,a 1.654,1.539,28.406,0.0719,c -1.969,-10.677,27.484,0.0396,a -0.04,0.471,30.893,0.1504,a 0.243,-10.809,27.472,0.0322,a 8.427,-6.25,31.035,0.0441,a 1.712,-2.397,28.344,0.0657,a -3.993,-2.714,29.67,0.1669,a -1.759,-4.358,25.277,0.24,a 6.144,-6.415,25.818,0.079,a 2.672,-8.98,23.509,0.0918,a 5.678,-9.097,31.934,0.0824,a 3.183,-10.848,24.812,0.0603,c -4.853,-6.581,30.743,0.147,a 1.89,-4.363,31.096,0.093,a -5.205,-1.286,24.533,0.0509,a -2.83,-0.997,28.505,0.1936,c -3.438,-14.026,28.088,0.1102,a 4.902,-10.816,25.842,0.0862,a 1.433,-11.542,28.494,0.0307,a -5.387,-7.901,30.028,0.24,a -3.86,-6.548,31.609,0.0344,a 5.297,-8.627,29.564,0.0706,a -4.893,-2.543,28.723,0.0442,c -7.739,-2.917,29.938,0.0456,c 7.654,-8.361,28.839,0.0406,c 3.336,-6.716,25.4,0.1388,a 6.98,-4.21,29.55,0.0523,a 3.576,-4.118,33.161,0.0829,c -6.15,-4.506,23.564,0.03,a 8.397,-5.159,27.892,0.0887,a 4.838,-9.382,30.095,0.0566,a 2.8,-4.408,30.217,0.0927,a 7.855,-10.321,29.916,0.0969,c'          # all 92 as beads() found them for the first opening (x, y, z, radius, clear / amber): the ones above and 83 thrown dice. Written down, because the dice fall differently as soon as he or the camera moves
KISS = ((48, 'b', 0.), (60, 'a', 180.), (72, 'b', 360.))       # blade on lacquer, on the beat: frame, stick, polar angle of the blade tip
PHI = sp((-6, -232.), (0, -160.), (6, -124.), (12, -106.), (24, -92.), (34, -72.), (42, -66.), (48, -36.), (54, 84.), (60, 205.), (64, 258.), (68, 304.), (72, 385.), (77, 396.), (84, 380.), (92, 368.), (119, 366.))       # twist about his long axis; build() shifts the kisses so that the tip is exactly at its lowest / highest there
FACE = sp((24, 0.), (36, -6.), (43, -20.), (49, -52.), (54, 10.), (59, 50.), (64, 8.), (68, -34.), (71, -50.), (76, -30.), (84, -6.), (90, 0.))        # the head stays behind, whips ahead and waits for the body: the face stands upright in the middle of the ring
BETA = A.Track([(73, 0.), (88, 90., 'io3')])                   # lying in the air -> upright, and the jaws turn with him
COME = A.Track([(0, (-.97, -.24, .04)), (34, (-.76, -.65, .04), 'io'), (48, (-.45, -.89, .04), 'io'), (60, (-.10, -.99, .04), 'io'), (72, (0, -1., .05), 'io'), (88, (0, -.985, .16), 'io')], 'dir')       # where the sticks come from: he flies straight into them
AZ = sp((-6, 74.), (0, 84.), (12, 96.), (24, 105.), (36, 122.), (48, 146.), (60, 176.), (72, 205.), (84, 240.), (92, 257.), (100, 265.), (119, 269.))
EL = sp((0, -17.), (24, -14.), (48, -9.), (60, -4.), (72, 0.), (88, 13.), (100, 16.), (119, 17.))
RR = sp((-4, 19.), (0, 17.), (12, 13.2), (24, 11.2), (34, 10.8), (48, 12.4), (60, 11.9), (72, 11.6), (86, 11.2), (100, 10.7), (119, 10.2))
LENS = sp((0, 27.), (24, 32.), (34, 32.), (48, 27.), (60, 26.), (72, 26.), (86, 32.), (100, 35.), (119, 36.))
AIM = sp((0, (-1.7, 0, .1)), (24, (-1.4, 0, .62)), (34, (-1.35, 0, .55)), (47, (-.55, 0, -.55)), (60, (-.1, 0, 0.)), (72, (0, 0, -.1)), (88, (0, 0, .95)), (100, (0, 0, 1.22)), (119, (0, 0, 1.3)))      # what the camera looks at, seen from his middle
ROLL = sp((0, -5.), (24, 0.), (48, -5.), (60, -7.), (72, 7.), (86, 0.), (119, 0.))

ARROW = dict(hip=(0, 0, .06), hip_rot=(-8, 0, 0), torso=(-10, 0, 0), head=(-46, 0, 0), footL=(.24, .46, -.44), footR=(-.30, .30, -.34), footL_rot=(74, 0, 0), footR_rot=(70, 0, 0), kneeL=0., kneeR=0.,
             gripL=1., gripR=1., sw_pos=(0, -1.08, 1.10), sw_dir=(0, -.28, .96), sw_edge=(0, -.96, -.28), handL=(.5, -.9, 1.0), elbowL=28., elbowR=28., fistL=1., brow=.75, squint=.22, blink=0., blinkL=0., blinkR=0., pupil=.62, mouth=.25, smile=0., throat=0., cheeks=0.)
REACH = dict(sw_pos=(-.42, -.82, .20), sw_dir=(-.30, -.52, -.66), sw_edge=(-.60, .25, -.10))               # first kiss: the blade goes ahead, down in front of him; the body follows
RING = dict(hip=(0, 0, .04), hip_rot=(-10, 0, 0), torso=(-12, 0, 0), head=(-44, 0, 0), footL=(.36, .60, -.40), footR=(-.44, .12, -.02), footL_rot=(72, 0, 0), footR_rot=(46, 0, 0), kneeL=0., kneeR=0., elbowL=0., elbowR=0.,
            gripL=0., gripR=1., sw_pos=(-.66, -.46, .15), sw_dir=(-.64, .68, -.35), sw_edge=(-.70, -.71, 0), handL=(1.02, -.22, .42), fistL=.05, brow=.85, squint=.24, mouth=0., smile=.0, pupil=.70)
PRIDE = dict(hip=(0, 0, .02), hip_rot=(0, -4, 0), torso=(-8, 8, 0), head=(-10, -8, 5), footL=(.30, .16, -.02), footR=(-.34, -.42, .46), footL_rot=(34, 4, 0), footR_rot=(26, -6, 0), kneeL=0., kneeR=6.,
             gripL=0., gripR=1., sw_pos=(-1.06, -.42, .40), sw_dir=(-.82, -.22, .53), sw_edge=(-.5, 0, -.86), handL=(1.12, -.34, .50), handL_fwd=(.86, -.16, .44), handL_palm=(.42, -.16, -.90), handL_aim=1., elbowL=26., fistL=0., brow=-.15, squint=0., blink=1., smile=.55, mouth=0., cheeks=.12)


def turn(f, phi):
    """His root rotation: local up (the crest) points along the flight, -X; phi spins him about it, BETA sets him upright."""
    return R.ry(-90 + BETA(f)) @ R.rz(phi) @ R.rx(-6 * BETA(f) / 90)


def place(f):
    """World position of his middle: he shoots in from the lower left, and time brakes him."""
    e = 1 - A.ease('expo_out', A.clamp((f + 3) / 17.)); return C0 + np.array([4.6, .3, -2.2]) * e + np.array([-.010 * f, 0, .10 * math.sin(f * .05)])


def act():
    """The performance as a PoseTrack. s13 starts from act().at(119), turn(119, PHI(119)), place(119) and jaw(119, HOLD, HOLD, 0)."""
    pt = A.PoseTrack({**R.NEUTRAL, **ARROW, 'sheathed': 0., 'pivot': MID, 'handL_aim': 0., 'handL_fwd': PRIDE['handL_fwd'], 'handL_palm': PRIDE['handL_palm']}); pick = lambda P, *no: {k: v for k, v in P.items() if k not in no}; only = lambda P, *k: {q: P[q] for q in k}
    # his eyes: time stops and he takes everything in; a drop hangs before him; a blink, and he has seen what to do
    pt.key(0, pupil=.46, eyes=(-10, -6), head=(-34, 0, 0)).move(4, 18, 'io', head=ARROW['head']).move(11, 13, 'io', eyes=(12, -16)).move(23.2, 25, 'io', eyes=(10, -9)).move(47, 53, 'io', eyes=(0, 0)).move(3, 11, 'io', pupil=.78).move(20.5, 23, 'io', blink=1.).move(23.8, 26.5, 'io', blink=0.).move(24, 27, 'io', pupil=.42).move(25, 31, 'io', brow=.95, squint=.34)
    # arrow -> reach -> ring: the blade goes ahead, the body follows
    pt.move(26, 36, 'io', mouth=0.).move(33, 39, 'io', gripL=0.).pose(34, 47, {**pick(RING, 'gripL', 'footR', 'footR_rot', 'kneeR', 'mouth'), **REACH}, 'io').pose(48, 57, only(RING, *REACH), 'io').move(38, 56, 'io', footR=RING['footR'], footR_rot=RING['footR_rot'], kneeR=14.)
    # ring -> statue: trunk, praying hand, head, blade, feet arrive one after the other
    pt.pose(73, 87, only(PRIDE, 'hip', 'hip_rot', 'torso'), 'io3').move(72, 85, 'io', handL=PRIDE['handL'], handL_aim=1., fistL=0.).move(75, 89, 'io', head=PRIDE['head']).pose(73, 89, only(PRIDE, 'sw_pos', 'sw_dir', 'sw_edge'), 'io').pose(77, 93, only(PRIDE, 'footL', 'footL_rot'), 'io').pose(74, 90, only(PRIDE, 'footR', 'footR_rot', 'kneeL', 'kneeR'), 'io')
    pt.move(74, 84, 'io', brow=-.15, squint=0.).move(80, 87, 'io', blink=1.).move(83, 93, 'io', smile=.6, cheeks=.14)
    # the snap: his body is jolted, his face has not heard of it yet
    pt.move(99, 101, 'out', hip=(0, 0, .10), footL=(.44, -.04, .06), footR=(-.50, -.30, .10), squash=1.06).move(101, 106, 'back_out', hip=(0, 0, .02), footL=(.36, .06, -.16), footR=(-.38, -.16, -.08), footL_rot=(46, 6, 0), footR_rot=(40, -6, 0), squash=1.02)
    pt.key(100, head=PRIDE['head']).key(102, head=(-3, -8, 2)).key(105, head=(-15, -8, 7)).key(109, head=(-10, -8, 5)).key(112, head=(-9, -5, 4))
    pt.move(108, 111, 'out', blinkL=0.).move(110, 113, 'io', smile=.05).move(112, 118, 'io', head=(13, 2, -2), smile=-.25, cheeks=0., brow=-.5)
    lag = sp((38, 0.), (47, 10.), (53, -24.), (60, -6.), (66, 6.), (72, 24.), (82, 10.), (90, 0.))                                                 # the legs follow the shoulders
    pt.layer(lambda f: dict(head=(0, FACE(f), 0), hip_rot=(0, -lag(f), 0), torso=(0, lag(f), 0)))
    return pt


def swing(d): Q = props.swing(d); return np.eye(3) if isinstance(Q, float) else Q                 # (with stand-ins for Blender and the props a stick has no roll)


def jaw(f, ga, gb, gx, wide=0.):
    """Both sticks: ga, gb = clear distance from his axis to their inner faces, SR cm from the tips; gx = where along his body they pass while he lies in the air; wide = degrees by which the upper one is opened like a mouth, its tip up, its far end down."""
    b = math.radians(BETA(f)); u = BETA(f) / 90.; c = np.array([math.sin(b), 0, math.cos(b)]); G = place(f) + np.array([gx, 0, 0]) * (1 - u) + np.array([0, 0, -.23]) * u
    d0 = COME(f); sg = math.radians(A.lerp(-2., 18., u)); out = {}
    for k, s, g, q in (('a', 1, ga, sg - math.radians(wide)), ('b', -1, gb, sg)):
        d = A.norm(d0 * math.cos(q) + c * s * math.sin(q)); tip = G + c * s * (g + h_(SR)) - d * SR; o = A.norm(c * s - d * (d @ c) * s); Q = swing(d); out[k] = (tip, d, math.degrees(math.atan2(o @ Q[:, 1], o @ Q[:, 0])))
    return out


def rebake(fr, bone, S):
    """Overwrite the baked motion of one bone: S (F,4,4) takes rest space to root space, like FrogRig.out['S']."""
    B = np.array(fr.arm.data.bones[bone].matrix_local); F = list(range(fr.f0, fr.f0 + len(S))); fr.out['S'][bone] = S; C.bake_bone(fr.arm, bone, F, R.inv4(B) @ S @ B)


def tuck(fr):
    """The underside of his trunk hangs lower than the seat of the breeches and showed between his thighs as a bare cream egg. It is always covered, so it is pulled up into the cloth. Call it before dent()."""
    T = next(o for o in fr.coll.all_objects if o.name.startswith('FROG_torso')); v = C.get_verts(T.data); k = v[:, 2] < .90; c = np.array([0, .045, .965]); v[k] = (v[k] - c) * .65 + c; T.data.vertices.foreach_set('co', v.astype(np.float32).ravel()); T.data.update()


def dent(fr, gap, g0=.34, slope=.27, splay=.325, belly=.09):
    """He is soft. Shape keys on everything he wears round the belly keep the outermost layer exactly on the lacquer, gap(f) = half the clear distance between the sticks at his waist.
    slope, splay: how the sticks run past him (rise and spread per cm towards the front); belly = how much of him bulges out above and below."""
    def blur(G, s_): x = np.arange(-6, 7); k = np.exp(-(x / s_) ** 2 / 2); k /= k.sum(); f = lambda v: np.convolve(np.pad(v, 6, mode='edge'), k, 'valid'); return np.apply_along_axis(f, 1, np.apply_along_axis(f, 0, G))
    def look(G, u, v): u, v = np.clip(u, 0, 60.999), np.clip(v, 0, 60.999); i, j = u.astype(int), v.astype(int); a, b = u - i, v - j; return G[i, j] * (1 - a) * (1 - b) + G[i + 1, j] * a * (1 - b) + G[i, j + 1] * (1 - a) * b + G[i + 1, j + 1] * a * b
    obs = [o for o in fr.coll.all_objects if o.type == 'MESH' and o.name.startswith(('ARMOR_do', 'ARMOR_skirt', 'SASH', 'SHORTS', 'FROG_torso', 'FROG_legs')) and o.name != 'SASH_ends']; V = {o: C.get_verts(o.data) for o in obs}
    y0, z0, st = -.9, .3, .03; E = np.zeros((62, 62)); allv = np.concatenate(list(V.values())); i, j = ((allv[:, 1] - y0) / st).round().astype(int), ((allv[:, 2] - z0) / st).round().astype(int); ok = (i >= 0) & (i < 62) & (j >= 0) & (j < 62); np.maximum.at(E, (i[ok], j[ok]), abs(allv[ok, 0])); E = blur(np.max([np.roll(E, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1)], 0), .8) + .01
    Y, Z = np.meshgrid(y0 + st * np.arange(62), z0 + st * np.arange(62), indexing='ij'); h, n = h_(SR), float(props.stick_n(SR / SC)); q = abs(Z - WAIST + slope * Y) / h; face = np.where(q < 1, h * (1 - (1 - np.minimum(q, 1) ** n) ** (1 / n)), 9.)
    raw = np.minimum(1., np.maximum(.05, g0 - splay * Y + face) / E); r = np.minimum(raw, blur(raw, 1.6)); lift = belly * np.exp(-((q * h - h - .15) / .11) ** 2) * (Y > -.6); at = lambda G, v: look(G, (v[:, 1] - y0) / st, (v[:, 2] - z0) / st); X0 = float(at(E, np.array([[0, 0, WAIST]]))[0])
    F = list(range(fr.f0, fr.f0 + len(fr.out['M']))); val = [A.clamp((1 - gap(f) / X0) / (1 - g0 / X0), 0, 1.4) for f in F]
    for o, v in V.items():
        k = at(r, v); w = v.copy(); w[:, 0] *= k * (1 + at(lift, v)); w[:, 1] *= 1 + .30 * (1 - k); o.shape_key_add(name='Basis', from_mix=False); K = o.shape_key_add(name='dent', from_mix=False); K.slider_max = 2.; K.data.foreach_set('co', w.astype(np.float32).ravel()); C.bake_curve(o.data.shape_keys, 'key_blocks["dent"].value', 0, F, val)
    return X0


def hang(fr, w, swing=lambda f: 0.):
    """w(f) 0..1: the grip knocks his scabbard down, it dangles behind his legs, and presses the skirt plates flat."""
    N = len(fr.out['M']); F = range(fr.f0, fr.f0 + N); H = fr.out['S']['hips']; Y0 = fr.solver.rest['saya']; S = fr.out['S']['saya'].copy(); L, Q = fr.out['S']['skirt.L'].copy(), fr.out['S']['skirt.R'].copy()
    for i, f in enumerate(F):
        k = float(w(f))
        if k <= 0: continue
        a = math.radians(swing(f)); d, e = R.ortho([.20 + math.sin(a), .42, -.88], [1, 0, 0]); T = H[i] @ R.mat4(np.stack([e, np.cross(d, e), d], 1), (.34, .46, .66)); M = S[i] @ Y0; S[i] = R.mat4(R.slerp_R(M[:3, :3], T[:3, :3], k), A.lerp(M[:3, 3], T[:3, 3], k)) @ R.inv4(Y0)
        for q in (L, Q): q[i] = R.mat4(R.slerp_R(q[i][:3, :3], H[i][:3, :3], k), A.lerp(q[i][:3, 3], H[i][:3, 3], k))
    rebake(fr, 'saya', S); rebake(fr, 'skirt.L', L); rebake(fr, 'skirt.R', Q)


def lids(fr):
    """frog.blend: blink below 0 (shock) also fires the driver of the happy lower lid, which then covers half the eye. In my copy only a closing upper lid counts."""
    for d in fr.arm.animation_data.drivers:
        if 'x.lid' in d.data_path and 'u*.73456' in d.driver.expression: d.driver.expression = d.driver.expression.replace('u*.73456', 'min(u,0)*.73456')


def bulge(fr, k, out=lambda f: 0.):
    """Eyes that pop: k(f) = size of eyeball and lids about the middle of the eye, out(f) = cm forward."""
    N = len(fr.out['M']); F = list(range(fr.f0, fr.f0 + N))
    for t in 'LR':
        e = fr.solver.rest['eye.' + t][:3, 3]; d = np.array([0, -1., 0]); S = np.array([m @ R.mat4(p=e + d * out(f)) @ np.diag([k(f)] * 3 + [1.]) @ R.mat4(p=-e) for f, m in zip(F, fr.out['S']['eye.' + t])]); rebake(fr, 'eye.' + t, S)
        for b in ('x.lidU.', 'x.lidF.', 'x.lidM.', 'x.lidL.'):
            if b + t not in fr.arm.pose.bones: continue
            B = np.array(fr.arm.data.bones[b + t].matrix_local)[:3, :3]; C.bake_vec(fr.arm, f'pose.bones["{b + t}"].scale', F, [[k(f)] * 3 for f in F]); C.bake_vec(fr.arm, f'pose.bones["{b + t}"].location', F, [B.T @ (d * out(f)) for f in F])


def frozen(f, tau=4.5):
    """Everything that flew when time stopped: distance still to go (in frames of flight) at f, 0 = it hangs."""
    return -tau * math.exp(-max(f, -2) / tau)


def beads(S, fr, n=92, seed=11):
    """Drops of broth he tore up with him, hanging in the air like glass. They arrive with him, stop with him, and fall when time does."""
    import bpy
    from .. import fluid, fx
    rng = np.random.default_rng(seed); amber, clear = fluid.liquid_mat('s12_amber', tint=(.98, .70, .20), density=3.4, body=.03, shadow=(.99, .90, .66)), fluid.liquid_mat('s12_clear', tint=(.97, .90, .72), density=2.0, body=0., shadow=(.98, .98, .96)); V, F = fx._icosphere(4); me = {}; co = C.coll('S12_DROPS')
    for k, m in (('amber', amber), ('clear', clear)): o = C.mesh_obj('DROP_' + k, V, F, co, m); me[k] = o.data; [setattr(q, 'use_smooth', True) for q in o.data.polygons]; bpy.data.objects.remove(o)
    fs = list(range(0, 100, 3)); eyes = np.array([S.cam_M[f][:3, 3] for f in fs]); body = np.array([[fr.world(b, f, p) for b, p in (('head', (0, -.2, 2.6)), ('head', (0, 0, 3.6)), ('chest', None), ('hips', None), ('foot.L', None), ('foot.R', None), ('hand.L', None), ('hand.R', None))] for f in fs]).reshape(-1, 3); steel = np.array([fr.blade(f, u) for f in fs for u in (.25, .5, .75, 1.)]); J = [sum(((np.array(S._sticks.tip(k, f)), np.array(S._sticks.axis(k, f))) for k in 'ab'), ()) for f in fs]
    heads = np.array([fr.world('head', f, (0, -.3, 2.75)) for f in fs]); rot = np.array([S.cam_M[f][:3, :3] for f in fs]); hq = np.einsum('nji,nj->ni', rot, heads - eyes)
    bq = np.einsum('nji,nj->ni', rot, np.array([fr.world('chest', f, (0, -.2, 1.5)) for f in fs]) - eyes)
    def veils(p, r):
        """Nothing may ever hang in front of his face or his chest."""
        q = np.einsum('nji,nj->ni', rot, p - eyes); w = np.maximum(-q[:, 2], .05); hit = lambda c, R_: ((q[:, 2] < 0) & (w < -c[:, 2] + .6) & (np.hypot(q[:, 0] / w + c[:, 0] / c[:, 2], q[:, 1] / w + c[:, 1] / c[:, 2]) < -R_ / c[:, 2] + r / w)).any(); return bool(hit(hq, 1.45) or hit(bq, .9))
    def free(p, r):
        if veils(p, r) or np.linalg.norm(eyes - p, axis=1).min() < 1.9 + 3 * r or np.linalg.norm(body - p, axis=1).min() < 1.25 + r or np.linalg.norm(steel - p, axis=1).min() < .4 + r: return False
        for t0, d0, t1, d1 in J:
            for t, d in ((t0, d0), (t1, d1)):
                s_ = (p - t) @ d
                if s_ > -.5 and np.linalg.norm(p - t - d * s_) < 1.15 + r: return False
        return True
    def seen(f, x, y, d): M, h = S.cam_M[f], 18. / S.cam_lens[f]; return M[:3, 3] + M[:3, :3] @ np.array([x * h * d, y * h * d / (2560 / 1072), -d])
    rows = [(np.array([float(x) for x in q.split(',')[:3]]), float(q.split(',')[3]), dict(a='amber', c='clear')[q[-1]]) for q in DROPS.split()]; rng.bit_generator.state = {'bit_generator': 'PCG64', 'state': {'state': 160048653998931497423289127878400038843, 'inc': 7937318808080196428804369945471644491}, 'has_uint32': 0, 'uinteger': 0}
    fr_ = list(range(-1, 121)); out = []
    for i, (p, r, k) in enumerate(rows):
        o = bpy.data.objects.new(f'S12_DROP_{i}', me[k]); co.objects.link(o); w = rng.uniform(.9, 1.12, 3); o.scale = tuple(r * w / w.prod() ** (1 / 3)); o.rotation_euler = tuple(rng.uniform(0, 6.28, 3)); v = np.array([-.30, 0, .26]) * rng.uniform(.5, 1.3) + rng.normal(0, .05, 3); g, wob = rng.uniform(.75, 1.1), rng.uniform(0, 6.28, 3)
        path = lambda f: p + (i == 5) * (1 - A.ramp(f, 8, 34, 'io')) * np.array([.05, .24, .43]) + v * frozen(f) + .035 * np.sin(f * .045 + wob) + np.array([0, 0, -.5 * g * max(0., f - 99.4) ** 2]); C.bake_vec(o, 'location', fr_, [path(f) for f in fr_]); out.append(o)
    return out


def steel(S, fr, watts, last=None):
    """The jeweller's card: a strip light only the sword can see, kept where the flat of the blade mirrors it into the lens."""
    st = S._stage; L = st._light('STEEL', 'RECTANGLE'); L.data.size, L.data.size_y, L.data.color = 1.3, 7., (.86, .93, 1.); st._link(L, [fr.sword]); F, M, W = list(range(S.f0 - 1, S.f1 + 2)), [], []
    for f in F:
        q = int(min(max(f, 0), S.f1 if last is None else last)); X = fr.out['sword'][q - fr.f0]; p, d, n = fr.blade(q, .55), X[:3, 2], X[:3, 1]; v = A.norm(S.cam_M[q][:3, 3] - p); r = A.norm(2 * (n @ v) * n - v); M.append(C.look_at(p + r * 9., p, 0.)); u = d - r * (d @ r); M[-1][:3, 1] = A.norm(u) if np.linalg.norm(u) > .1 else M[-1][:3, 1]; M[-1][:3, 0] = np.cross(M[-1][:3, 1], M[-1][:3, 2]); W.append(watts(f))
    C.bake_matrix(L, F, np.array(M)); C.bake_curve(L.data, 'energy', 0, F, W); return L


def off_face(S, fr, ob, frames):
    """Not one needle across his face: the sparks that pass between it and the lens are taken out of the burst."""
    import struct
    m = ob.modifiers['Cache']; raw = open(m.filepath, 'rb').read(); _, _, N, _, _, F = struct.unpack('<12siiffi', raw[:32]); X = np.frombuffer(raw, '<f4', offset=32).reshape(F, N, 3).copy(); f0 = int(m.frame_start); K = 28; n = N // 2 // K; bad = np.zeros(n, bool)          # a spark = 28 corners; the second half of the file are its colours
    for f in frames:
        M = S.cam_M[f]; q = (X[f - f0, :n * K] - M[:3, 3]) @ M[:3, :3]; w = np.maximum(-q[:, 2], 1e-3); h = 18. / S.cam_lens[f]; x, y = q[:, 0] / (w * h), q[:, 1] / (w * h) * (2560 / 1072); lo, mid, hi = (S.ndc(fr.world('head', f, (0, -.5, z)), f) for z in (1.35, 2.7, 3.9))
        P = np.stack([x, y], 1).reshape(n, K, 2)[:, ::4]; W = w.reshape(n, K)[:, ::4].min(1); t = np.linspace(0, 1, 9)[None, :, None, None]; L = (P[:, None, :-1] * (1 - t) + P[:, None, 1:] * t).reshape(n, -1, 2); bad |= ((((L[..., 0] - mid[0]) / .24) ** 2 + ((L[..., 1] - (lo[1] + hi[1]) / 2) / ((hi[1] - lo[1]) / 2)) ** 2) < 1).any(1) & (W < mid[2] + .6)
    X[:, :n * K].reshape(F, n, K, 3)[:, bad] = (0, 0, -40.); C.bake_verts(ob, ob.name.lower() + '_clear', X, f0); print(f'[s12] {ob.name}: {int(bad.sum())} of {n} sparks taken out in front of his face', flush=True)


def effects(S, fr, touch):
    """Sparks, trail, glints. All of it lives in his time: it leaves the steel fast, hangs, and goes off when the sticks shut."""
    from .. import fx
    def hang_(name, *a, size, **k):
        """Sparks that hang in the air as golden beads until f99; when time returns the very same ones fly on as thin, hot needles (the golden ones would be straw)."""
        o = fx.sparks(name, *a, size=size, color='gold', **k); q = fx.sparks(name[::-1], *a, size=size * .55, color='steel', **{**k, 'light': 0.}); F = list(range(-1, S.dur + 1)); a0 = int(np.min(a[0])) - 1; C.bake_visible(o, F, [a0 <= f < 100 for f in F]); C.bake_visible(q, F, [f >= 100 for f in F])          # name backwards = same seed
        for n in q.active_material.node_tree.nodes:
            if n.type == 'VALTORGB': n.color_ramp.elements[-1].color = (1., .52, .13, 1.)
    b = fx._Blade(fr); tip = lambda f: b(f, .985); run = lambda f: A.norm(tip(f + .4) - tip(f - .4)); mid = lambda f: place(f)
    for i, (f, k, _) in enumerate(KISS):
        n = A.norm(mid(f) - tip(f)); slow = lambda q, f=f: 3.4 * (1 - math.exp(-max(0., q - f + 1.) / 2.6)) + .012 * max(0., q - f) + max(0., q - 99.5)
        hang_(f'kiss{f}', (f - 1, f + 1.6), tip, lambda q, n=n: A.norm(run(q) + n * .22), n=(130, 170, 210)[i], power=1.25 + .25 * i, spread=24, time=slow, life=.46, gravity=-160., drag=5.5, light=.7, size=1.25, near=(1.5, 4.), seed=i)
        fx.glint(f + 1.6, tip(f), size=1.25 + .15 * i, dur=6, power=1.1)
    lag = lambda q: .024 * (min(q, 100.) - 40.) + max(0., q - 99.5)
    hang_('ring', (47.5, 73.), lambda f: b(f, .97), run, n=720, power=.22, spread=22, time=lag, life=.6, gravity=-30., drag=5., fork=.0, embers=0., light=.5, size=1.9, near=(1.5, 4.), seed=5)
    tr = fx.sword_trail(fr, 45, 74, length=32., width=.26, gain=2.3, color=(1., .80, .52), v0=.3, v1=.9); fx.sword_trail(fr, 0, 8, length=5., gain=.8)
    for n in tr.data.materials[0].node_tree.nodes:          # at this gain the front of the sweep was a solid white strip, like paper: the line of the tip and its beads glow, the band behind them is only a breath
        for old, new in ((1.7, .20), (.42, .10)):
            if n.type == 'MATH' and n.operation == 'MULTIPLY' and abs(n.inputs[1].default_value - old) < 1e-4: n.inputs[1].default_value = new
    fx.glint(94, lambda f: fr.steel(min(max(f, 0), 119), .985), size=1.45, dur=15, power=1.3, spin=24.)
    for k, sx in (('a', 1), ('b', -1)):
        c = place(100) + np.array([sx * HOLD, -.35, WAIST - MID + .28]); ob = fx.sparks('snap_' + k, 100, c, A.norm([sx * .62, -.70, .42]), n=150, power=1.5, spread=38, life=.42, light=.24, size=.88, near=(1.5, 4.), seed=7 + sx); off_face(S, fr, ob, range(100, 107))
    fx.embers(0, 119, 120, ((-9, -16, 21), (8, 3, 36)), size=(.006, .018), time=lambda f: f * .12 + max(0., f - 99.5))


def edge_line(sword, n=40):
    """The cutting edge of the real blade mesh in sword space (n,3)."""
    V = np.empty(len(sword.data.vertices) * 3); sword.data.vertices.foreach_get('co', V); V = V.reshape(-1, 3); z = np.linspace(.6, V[:, 2].max() - .03, n); w = (z[1] - z[0]) * .6; return np.array([V[abs(V[:, 2] - q) < w][V[abs(V[:, 2] - q) < w][:, 0].argmax()] for q in z])


def clearance(E, stick):
    """Smallest distance from points E to the skin of one stick (tip, dir, roll)."""
    t, d = np.asarray(stick[0], float), np.asarray(stick[1], float); s = (E - t) @ d; r = np.linalg.norm(E - t - s[:, None] * d, axis=1) - np.array([h_(max(0., x)) for x in s]); r[s < 0] = np.linalg.norm(E[s < 0] - t, axis=1); i = int(r.argmin()); return float(r[i]), i


def build(S):
    S.stage(); S.ramen(); pt = act(); fr = S.frog(); at = lambda f: int(min(max(round(f), 0), 119)); phi = A.Track(list(PHI.K))
    aim = lambda f: place(f) + np.array(AIM(f))
    def eye(f): a, e, r = math.radians(AZ(f)), math.radians(EL(f)), RR(f); return A.lerp(C0, place(f), .5) + r * np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
    def pose(f, ph=None):
        P = pt.at(f); P['R'] = turn(f, phi(f) if ph is None else ph); P['pos'] = place(f) - np.array([0, 0, MID]); P['gaze'] = tuple(place(f) + [0, -1.2, -.35]); P['gaze_w'] = A.ramp(f, 111, 112.5); P['throat'] += .30 * math.sin(math.pi * A.clamp((f - 6) / 24.)) ** 2 + .34 * math.sin(math.pi * A.clamp((f - 84) / 15.)) ** 2      # one slow breath as time stops, one before the end
        P['wind'] = np.array([26., 9 * math.sin(f * .21), 46 + 7 * math.sin(f * .13)]) * (1 - A.ramp(f, 99, 101))                    # no gravity while time stands still
        if f >= 108: P['blinkR'], P['blinkL'], P['blink'] = 1 - .72 * A.ramp(f, 113, 116, 'out'), 1 - .86 * A.ramp(f, 108, 110.5, 'out') + .14 * A.ramp(f, 112, 114), 0.          # one eye first
        return P
    if isinstance(fr, float): S.frog(pose); S.sticks(lambda f: jaw(f, 3.2, 3.2, 0.)); S.camera(eye, aim, lens=LENS, roll=ROLL); return          # with a stand-in for Blender only the staging is wanted
    def lag(f): M = fr.solver.solve(pose(f, 0.))['sword']; t = M[:3, 3] + M[:3, 2] * 2.75 - place(f); return math.degrees(math.atan2(-t[1], -t[2]))                  # polar angle of the blade tip when phi = 0
    off = {f: g - lag(f) - PHI(f) for f, _, g in KISS}; k0, k1, k2 = [k[0] for k in KISS]; off.update({34: off[k0] * .1, 42: off[k0] * .5, 54: (off[k0] + off[k1]) / 2, 64: A.lerp(off[k1], off[k2], .33), 68: A.lerp(off[k1], off[k2], .66), 77: off[k2] * .6}); phi = A.Track([(f, v + off.get(f, 0.), e) for f, v, e in PHI.K]); print('[s12] phase', {f: round(x, 1) for f, x in off.items()}, flush=True)
    lids(fr); fr.bake(pose, 0, 119)

    # the blade really touches the lacquer: find the gap that just meets the edge on the three kisses
    E0 = edge_line(fr.sword); edge = lambda f: (lambda M: E0 @ M[:3, :3].T + M[:3, 3])(fr.out['sword'][at(f) - fr.f0]); gx = {f: edge(f)[-4][0] - place(f)[0] for f, _, _ in KISS}; GX = A.Track([(40, gx[k0]), (k0, gx[k0]), (k1, gx[k1], 'io'), (k2, gx[k2], 'io')])
    J = lambda f, a, b, w=0.: jaw(f, a, b, GX(f), w); touch = {}
    for f, k, _ in KISS:
        g = 3.6
        for _i in range(10): g -= clearance(edge(f), J(f, g, g)[k])[0] + .004
        touch[f] = g
    b1, a1, b2 = (touch[k[0]] for k in KISS); print(f'[s12] kisses at gap b{k0} {b1:.2f}  a{k1} {a1:.2f}  b{k2} {b2:.2f}', flush=True)
    END = [(96, None, 'io'), (100, .62, 'in5'), (102, .52, 'out'), (106, HOLD, 'io'), (119, HOLD)]; end = lambda g: [(96, g, 'io')] + END[1:]
    WIDE = A.Track([(0, 0.), (30, 9., 'io'), (k0, 11., 'io'), (k1, 0., 'in')])                    # the upper jaw stands wide open over him: nearer, his crest lay on the black lacquer and he hung from it like an ornament. When the blade kisses the lower one, it begins to bite
    GA = A.Track([(0, 4.2), (28, a1 + 1.85, 'io'), (k0, a1 + 1.6, 'io'), (k1, a1, 'in'), (k1 + 5, a1 + .36, 'out'), (82, a1 + .1, 'io')] + end(a1 + .35))
    GB = A.Track([(0, 4.0), (30, b1 + .5, 'io'), (38, b1 + .45, 'io'), (k0, b1, 'in'), (k0 + 5, b1 + .36, 'out'), (k2, b2, 'in'), (k2 + 6, b2 + .85, 'out'), (88, b2 + .15, 'io')] + end(b2 + .35))
    S.sticks(lambda f: J(f, GA(f), GB(f), WIDE(f))); S._sticks.rescale(SC); tuck(fr); [fr.plate(q, lambda f, a: A.lerp(min(a, 45.), a, A.ramp(f, 30, 36, 'io'))) for q in 'LR']; dent(fr, lambda f: GA(f) if f >= 98 else 9.); hang(fr, lambda f: A.ramp(f, 99, 101.5, 'out'), lambda f: 16 * math.exp(-max(0, f - 101) / 7) * math.sin((f - 101) * .55))
    low = {k: min((clearance(edge(f), J(f, GA(f), GB(f), WIDE(f))[k])[0], f) for f in range(40, 96)) for k in 'ab'}; print('[s12] deepest blade contact', low, flush=True)

    S.camera(eye, aim, lens=LENS, focus=lambda f: fr.world('head', at(f), (0, -.4, 2.8)), fstop=.16, roll=ROLL, shake=[(100, 1.4)])
    S.crisp(k0, k1, k2, 100); S.finish(fx=False); beads(S, fr); effects(S, fr, touch); steel(S, fr, A.Track([(8, 0.), (26, 90., 'io'), (36, 90.), (46, 20., 'io'), (78, 20.), (90, 110., 'io'), (119, 110.)]))
    import bpy
    card = steel(S, fr, A.Track([(61, 0.), (65, 120., 'io'), (73, 120.), (77, 0., 'io')])); card.name = 'STEEL_ring'; card.data.size, card.data.size_y = 4., 8.; only = bpy.data.collections.new('ONLY_blade'); only.objects.link(fr.sword); card.light_linking.blocker_collection = only          # we see the blade that draws the ring: a wide, weak card that nothing but the sword itself can block
