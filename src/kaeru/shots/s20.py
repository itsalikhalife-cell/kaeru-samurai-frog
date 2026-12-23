"""s20 The fork (120 f). Mid-slurp of the next noodle, eyes shut with bliss. f18 a long metallic ring: the noodle and the crest of his helmet hear it first and hum; he only stops chewing. f36 a cold gleam slides over
his face, the gold goes out of the light. The eyes go up, the head follows late, he blinks once, and when he looks again an immense steel fork is coming down behind him out of the dark. f84 he looks into the lens.
Nothing moves but the noodle: tick, tock. f96 thp. Then, without looking, he lifts the sword out of his lap, f112 the thumb pushes the guard: a slit of steel. Black at f120.

Screen plan: dead frontal, symmetrical, he sits in the middle of the picture with too much air above his head; the lens backs away only as long as the fork comes down, then everything is locked.
He sits exactly as in s19 (HOME, YAW, helmet, tips); the lens has gone round to his face."""
import math, sys
import numpy as np
from .. import anim as A, core as C, fluid as FL, fx as FX, poses as PO, props as PR, rig as R
from .s18 import steel
from .s19 import HELMET, HOME, LIGHT, YAW, catchlight, sip
SHOT = dict(id='s20', dur=120, mood='fork')
EVENTS = [(18, 'metal_ring', {}), (36, 'gleam', {}), (84, 'stare', {}), (96, 'thp', {}), (104, 'rustle', dict(until=111, pos=(-.4, -4.4, 7.6), what='the left hand lifts the sword out of his lap')), (112, 'draw', dict(pos=(-.8, -4.7, 8.1), what='the thumb pushes the guard'))]
FRONT = R.rz(YAW) @ np.array([0, -1., 0])                    # the way he faces: the lens stands on this line
FORK = 1.15                                                  # scale: a dinner fork, eight times as long as he is tall sitting
CROWN = HOME - FRONT * 1.9 + np.array([0, 0, 3.22])          # where the four points come to rest: above and just behind his head, exactly as wide as it is
SHAFT = -FRONT * math.sin(math.radians(48)) + np.array([0, 0, math.cos(math.radians(48))])   # the handle leads up and back into the dark
_x0, _x1 = A.norm(np.cross([0, 1., 0], SHAFT)), A.norm(np.cross(-FRONT, [0, 0, 1.])); ROLL = math.degrees(math.atan2(SHAFT @ np.cross(_x0, _x1), _x0 @ _x1))      # its four points level for the lens
OUT = 1.02                                                   # cm of noodle that hang out of his mouth while he stares
COLD = (.74, .88, 1.)


def lens_at(f):
    """The camera: straight in front of him, backing away from f40 to f84 to make room for the fork, then nailed down."""
    u = A.ramp(f, 38, 84, 'io'); return HOME + FRONT * A.lerp(11.0, 15.4, u) + np.array([0, 0, A.lerp(2.35, 2.75, u)])


def fork_at(f):
    """The fork: points first, slow and heavy, sliding down along its own axis; it arrives with f83 and settles by a hair."""
    d = A.Track([(0, 12.), (38, 11.6), (83, 0., 'io'), (87, .06, 'io'), (98, .06), (119, -.12, 'io')])(f); return dict(tip=CROWN + SHAFT * d, dir=SHAFT, roll=ROLL)


def act(S):
    base = {**PO.full('meditate'), 'pos': HOME, 'rot': (0, YAW, 0), 'torso': (3, 0, 0), 'head': (3, 0, 0), 'blink': 1., 'smile': 1., 'mouth': .14, 'cheeks': .75, 'brow': 0., 'squint': 0., 'throat': .05, 'pupil': .95, 'eyes': (0, 0), 'gaze': lens_at(90), 'gaze_w': 0.,
            'handR_aim': 1., 'handR': (-.60, -.62, -.52), 'handR_fwd': (.25, -1, .06), 'handR_palm': (0, 0, -1), 'fistR': .26, 'fistL': .3, 'sheathed': 1., 'draw': 0., 'air': 0., 'lay': 0., 'pick': 0., 'pick_lips': 0.,
            'held': 1., 'held_pos': (.20, -1.00, .30), 'held_dir': (1., .05, -.07), 'held_edge': (0, -.2, 1.), 'held_fwd': (0, -.75, .66)}      # for the second helping the sword has come out of the sash: it lies on his toes, the left hand on it
    pt = A.PoseTrack(base)
    # f18-34 the ring. He goes on chewing for a moment, slower, stops with a full cheek; only then the lids come up, and the smile has gone
    pt.move(27, 34, 'io', blink=.30).move(25, 36, 'io', smile=0.).move(24, 30, 'io', cheeks=.55)
    # f36-62 the gleam: the pupils close on it, the eyes go up to where it came from, the head follows late and only a little
    pt.move(38, 42, 'out', pupil=.62).move(42, 46, 'io', eyes=(-24, 0), blink=.02).move(51, 62, 'io', head=(-6, 0, 0))
    # f62-84 one slow blink. Then the head comes level, and last of all the eyes come down, into the lens
    pt.move(62, 65, 'io', blink=1.).move(66.5, 71, 'io', blink=.16).move(70, 79, 'io', head=(2, 0, 0), torso=(4, 0, 0)).move(77, 83, 'io', gaze_w=1., blink=.32, pupil=.85).move(76, 83, 'io', smile=-.15)
    # f96 thp: nothing but the lips and the cheek
    pt.move(94, 95.5, 'io', mouth=.07).move(96.5, 98, 'out', mouth=0.).move(95, 98, 'out', cheeks=.75).move(98, 104, 'io', cheeks=.45)
    # f104-112 his face has not finished thinking about it when the left hand already lifts the sword; the brows come down over wide-awake eyes, the thumb pushes the guard: a slit of steel
    pt.move(104, 111, 'io', held_pos=(.10, -1.02, .98), held_dir=(.965, .06, -.25), held_fwd=(0, -.6, .8)).move(105, 111, 'io', brow=.6, squint=.3, blink=-.08, pupil=.7).move(110.2, 112, 'in', draw=.13).move(102, 111, 'io', torso=(5.2, 0, 0))
    chew = lambda f: 1 - A.ramp(f, 19, 25)

    def life(f):
        c = chew(f); w = f * 1.15 - 1.5 * A.ramp(f, 18, 26); br = math.sin(f * 2 * math.pi / 50 + 2.); calm = 1 - A.ramp(f, 80, 84)
        return dict(cheeks=.16 * math.sin(w) * c, head=(1.8 * math.sin(w) * c + .4 * br * calm, 0, 1.6 * math.sin(w * .5) * c), throat=.05 * (.5 + .5 * br), shL=(0, 0, .010 * br), shR=(0, 0, .010 * br), wind=(4 * math.sin(f * .06), 7, 24))
    pt.layer(life); return pt


def noodle(S, fr):
    """The noodle: until f12 the solver slurps it out of the broth, then it is a pendulum under his lips, set by hand: one swing in 16 frames, far left on f84, far right on f92, in the middle when it goes."""
    lo = A.Track([(0, 4.6), (9, 2.3, 'lin'), (19, 1.2, 'lin'), (25, OUT, 'out'), (94.2, OUT), (97.6, 0., 'in'), (98, -.45, 'lin')]); n = FL.SlurpNoodle('thp', FL.lips(fr), S.f0, 104, length=4.6, slurp=(94, 98), whip=.5, flick=.25); L = (n.M - 1) * n.seg; n.feed = lambda f: (L - lo(f)) / (L + .45); n.solve(); j = np.arange(n.M) * n.seg
    for i, f in enumerate(range(n.f0, n.f1 + 1)):
        p, d = n.mouth(f); s = j - (L - lo(f)); r = np.asarray(S.cam_M[f])[:3, 0]; w = A.ramp(f, 9, 16); short = 1 - max(0., lo(f)) / OUT if f > 94 else 0.; q = np.linspace(0, max(1e-3, s[-1]), 90); ds = q[1] - q[0]
        th = np.radians((26. * math.exp(-(f - 24) / 145.) * np.sin(2 * math.pi * (f - 88) / 16 - .55 * q / OUT) + 62. * short ** 1.4) * (.45 + .55 * q / OUT)); k = np.clip(q / .32, 0, 1); k = (k * k * (3 - 2 * k))[:, None]
        t = (1 - k) * d + k * (np.sin(th)[:, None] * r - np.cos(th)[:, None] * np.array([0, 0, 1.])); t /= np.linalg.norm(t, axis=1, keepdims=True); path = p + np.concatenate([np.zeros((1, 3)), np.cumsum(.5 * (t[1:] + t[:-1]) * ds, 0)])
        X = np.stack([np.interp(s, q, path[:, a]) for a in range(3)], 1); deep = np.maximum(-s, 0)[:, None]; X = np.where(s[:, None] > 0, X, p - d * (.42 * (1 - np.exp(-deep / .42)) + 1e-3 * deep)); X = n.X[i, 0] * (1 - w) + X * w
        n.X[i, 0] = X + (.045 * hum(f) * np.sin(2.7 * np.clip(s, 0, None)))[:, None] * r
    n.V = np.gradient(n.X, axis=0) * 24.; n.tail_free = 95; n.bake(ripples=None, drops=0.); whole(n.drops); return n      # no spray: on his pale chin the drops read as dirt, and the joke has to be spotless


def whole(ob):
    """The one drop that falls off the end of the noodle (f70). In the very frame in which the noodle lets go of it the engine gives it no width: it was gone for one frame between hanging and falling. It gets the shape of the next frame."""
    import struct; m = ob.modifiers['Cache']; raw = open(m.filepath, 'rb').read(); _, _, N, _, _, F = struct.unpack('<12siiffi', raw[:32]); X = np.frombuffer(raw, '<f4', offset=32).reshape(F, N, 3).copy()
    for j in range(0, N, 5):                                 # five points a drop: centre, three axes, tail
        i = int(np.argmax(np.linalg.norm(X[:, j + 1] - X[:, j], axis=1) > 1e-5))
        if i: X[i - 1, j + 1:j + 5] = X[i - 1, j] + X[i, j + 1:j + 5] - X[i, j]
    FL._bake(ob, ob.name + '_whole', X, int(m.frame_start))


def hum(f):
    """What the ring does to everything thin on the table: +-1 from one frame to the next, dying away."""
    return 0. if f < 18 or f > 42 else (-1) ** int(f) * math.exp(-(f - 18) / 7.) * A.ramp(f, 17, 19)


def card(name, ob, p, way, size, watts, dist):
    """A cold window with soft edges that nothing but this piece of steel mirrors. It hangs dist cm away from p in the direction the steel looks (way)."""
    import bpy; from mathutils import Matrix
    L = bpy.data.lights.new(name, 'AREA'); L.shape = 'RECTANGLE'; L.size, L.size_y = size; L.color = COLD; L.energy = watts; o = C.link(bpy.data.objects.new(name, L)); o.visible_camera = o.visible_diffuse = o.visible_transmission = False; q = bpy.data.collections.new('LL_' + name); q.objects.link(ob); o.light_linking.receiver_collection = q
    L.use_nodes = True; nt = L.node_tree; em = next(q for q in nt.nodes if q.type == 'EMISSION'); xy = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(nt.nodes.new('ShaderNodeNewGeometry').outputs['Parametric'], xy.inputs[0]); soft = []
    for k in 'XY':                                           # bright in the middle, nothing at the edge
        a, b = nt.nodes.new('ShaderNodeMath'), nt.nodes.new('ShaderNodeMath'); a.operation, b.operation = 'MULTIPLY', 'SINE'; nt.links.new(xy.outputs[k], a.inputs[0]); a.inputs[1].default_value = math.pi; nt.links.new(a.outputs[0], b.inputs[0]); soft.append(b)
    m = nt.nodes.new('ShaderNodeMath'); m.operation = 'MULTIPLY'; [nt.links.new(q.outputs[0], m.inputs[i]) for i, q in enumerate(soft)]; nt.links.new(m.outputs[0], em.inputs['Strength'])
    p = np.asarray(p, float); o.matrix_world = Matrix(C.look_at(p + A.norm(way) * dist, p).tolist()); return o


def build(S):
    st = S.stage(); ram = S.ramen(); FL.PREFIX = S.id; cl = lambda f: max(S.f0, min(S.f1, f)); fr = sip(steel(S.frog(None))); fr.bake(act(S), S.f0, S.f1); fr.wet(.45)
    tips = PR.Sticks.load(1.6); tips.lean('a', 21, s=3.6, inside=1.5, depth=.5, face=lens_at(90), slant=60., roll=60); tips.lean('b', 31, s=3.6, inside=2.1, depth=.35, face=lens_at(90), slant=51., roll=200)
    fk = PR.Fork.load(FORK); fk.bake(fork_at, S.f0 - 1, S.f1 + 1)
    raw = S.mode in ('num', 'raw') or '--raw' in sys.argv; kab = lambda f: R.mat4(R.pyr(np.add(HELMET[1], (0, 0, 1.1 * hum(f)))), HELMET[0])      # the crest is metal too: it hums along
    # the lens is square to him: he is on the axis, his chin a third up, the rest of the picture belongs to the fork
    tgt = lambda f: HOME + np.array([0, 0, A.lerp(2.10, 2.80, A.ramp(f, 38, 84, 'io'))]); fov = A.Track([(38, 62.), (84, 38.5, 'io')])      # it begins a clear step closer than s19 ends: the same shut eyes, but not the same picture
    if not raw:
        rip = FL.Ripples(S.f0, S.f1, calm=.010); rip.pad_load(lambda f: (.050, -.30, -.10)); rip.solve(); ride = rip.P.copy(); rip.carry(fr)
    S.camera(lens_at, tgt, lens=fov, focus=lambda f: fr.world('head', cl(f), (0, -.75, 2.65)), fstop=A.Track([(38, .17), (84, .12, 'io')]))
    if raw: S.helmet(kab); S.finished = True; return
    for o in S.helmet(lambda f: rip.pad_matrix(cl(f)) @ kab(f)): o['wet'] = 1.
    noodle(S, fr)
    for f, p in ((18, .42), (21, .36), (25, .30), (31, .20), (38, .12)): rip.thump(f, p, center=(2., 3.))
    rip.solve(); rip.P = ride; rip.bake(ram); S.crisp(112); S.finish(fluid=False, fx=False, light=S.mode != 'check')
    if S.mode == 'check': return
    import bpy
    bpy.data.objects['NARUTO_2'].location.z -= 2.4            # for this lens the fish cake would stand exactly in the gap between his eyes
    FX.steam(S.f0, S.f1, .7, region=(.6, 4.6, C.BROTH_Z, 5.0), frog=fr, shot=S, near=(9., 14.), avoid=[(*HELMET[0], 1.7), (-2.0, 1.2, 9.4, 1.5), (-2.9, 4.6, 9.4, 1.8)], seed=4); FX.dress(S, only={'motes'})
    # the light of s19 is still on him (from the front it needs a stronger key to look the same); with the gleam the gold drains out of the room and steel takes its place
    st.mood('calm', **{**LIGHT, 'key': 1.6, 'fill': 1.05, 'kitchen': .62}); st.mood('fork', f=(36, 68), kitchen=.72, fill=1.0, lamp=1.4, rim=1.3, key=1.35)
    # the window in his eyes; when he looks into the lens the lids come down over it, and it hangs lower
    F = list(range(S.f0 - 1, S.f1 + 2)); hi, lo = catchlight(S, fr), catchlight(S, fr, at=(-.25, -.12), size=(4., 5.)); u = [A.ramp(f, 77, 83) for f in F]; C.bake_curve(hi.data, 'energy', 0, F, [2600. * (1 - x) for x in u]); C.bake_curve(lo.data, 'energy', 0, F, [2600. * x for x in u])
    for o in [o for o in bpy.data.objects if o.name.startswith('L_GLEAM')]: bpy.data.objects.remove(o)
    eye = lens_at(90); g = st.gleam(35, 61, fr.world('head', 40, (0, -.8, 2.4)), cam=lens_at(40), watts=52., width=.55); q = bpy.data.collections.new('LL_GLEAM'); [q.objects.link(o) for o in bpy.data.objects if o.name.startswith(('CHASHU', 'SCALLIONS', 'FLOAT', 'NORI'))]; g.light_linking.receiver_collection = q
    for k in q.collection_objects: k.light_linking.link_state = 'EXCLUDE'      # not on the blurred pork and scallions: there it was a white ghost beside him (f37-42) before it reached his face; nor on the wet seaweed: it threw the light back through the gap between his eyes, a pale blue pane for three frames (f51-53)
    card('FORK_SKY', fk.ob, fk.point(84, 2.2), -FRONT * .53 + np.array([0, 0, .85]), (10., 13.), 700., 26.)      # the hollow side of the tines looks up and back: cold light runs down the middle of every one, the kitchen stays on their edges
    FX.glint((66, 81), lambda f: fk.tine(0, int(round(f)), A.lerp(4.2, .12, A.ramp(f, 66, 79, 'io'))), size=1.7, color=(.86, .95, 1.), angle=8., name='TINE')      # a star runs down the outer tine and is gone before he looks at us
    FX.glint((112, 119), fr.blade(113, .095), size=.8, color=(.86, .95, 1.), angle=8., name='GUARD'); PR.blade_glint(fr, lambda f: eye, 109, 128, u0=.06, u1=.13, color=COLD, watts=420.)
