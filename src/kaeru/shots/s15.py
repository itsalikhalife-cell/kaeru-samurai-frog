"""s15 The deep (120 f). Under the golden broth. He sinks out of the light, limp, into close-up. His helmet falls past him down the shaft of light: he lets it go. Then the
katana comes down the same shaft, turning. His fingers stir before he does; f72 his eyes open; f74-96 he reaches (the longest, most careful movement of the film); f96 the hand
closes, the water tenses, he pulls himself up to the blade and goes up after the light.
Limp is a diagonal: eye -> hand -> hilt -> blade -> light, lower left to upper right. Resolve is a vertical: the blade upright between his eyes."""
import math
import numpy as np
from .. import anim as A, core as C, rig as R
SHOT = dict(id='s15', dur=120, mood='deep')
EVENTS = [(0, 'under', dict(pos=(.27, 2.29, 2.91))), (22, 'helmet_passes', dict(pos=(2.63, -3.26, .38))), (54, 'steel_glint', dict(pos=(3.35, -.25, 2.14))), (72, 'eyes_open', dict(pos=(-1.76, -.13, .47))), (96, 'grab', dict(pos=(-.2, -1.15, -.4))), (113, 'kick', dict(pos=(-.05, -1.0, -1.9)))]
OPEN, GRAB, KICK = 72, 96, 113
PIV = 1.55                                                                          # he turns about his chest
V = np.array
L = A.lerp
up = lambda f, a, b, e='io': A.ramp(f, a, b, e)
T = lambda *k, kind='val': A.Track([(q[0], q[1], q[2] if len(q) > 2 else 'spline') for q in k], kind)

BODY = T((-2, (.15, 2.4, 3.0)), (24, (-.40, 1.4, 1.45)), (48, (-.92, .45, .15)), (72, (-1.30, -.28, -.80)), (86, (-1.30, -.42, -1.05)), (96, (-1.12, -.48, -1.05)), (100, (-.96, -.50, -1.02)), (106, (-.24, -.50, -1.12)), (112, (-.05, -.48, -1.30)), (114, (-.04, -.45, -1.10)), (121, (.1, .2, 6.4)))       # chest
ROT = T((-2, (-80, 70, 16)), (24, (-72, 64, 6)), (48, (-60, 56, -4)), (72, (-50, 48, -2)), (96, (-36, 40, 4)), (100, (-29, 34, 4)), (106, (-6, 12, 2)), (112, (4, 6, 0)), (116, (-10, 6, 0)), (121, (-4, 6, 0)))

# the sword: hilt point (where his hand will close), direction to the tip, roll about its own axis
HILT = T((14, (2.3, 1.4, 12.)), (32, (2.05, .8, 5.4)), (50, (1.70, -.2, 2.05)), (72, (.95, -1.15, .42)), (96, (-.20, -1.14, -.38)), (99, (-.20, -1.16, -.44)), (106, (-.03, -1.60, -.66)), (112, (-.02, -1.78, -.76)), (114, (-.02, -1.72, -.47)), (121, (.1, -.2, 8.2)))
SDIR = T((14, (.88, .30, -.46)), (32, (.93, .25, -.30)), (50, (.95, .10, .22)), (72, (.84, .06, .54)), (96, (.52, .10, .85)), (106, (.05, .0, 1.)), (112, (.02, -.05, 1.)), (116, (.02, -.02, 1.)), (121, (.02, .10, .99)))
SROLL = T((14, -330.), (32, -240.), (50, -160.), (72, -66.), (96, 0.), (106, -50.), (121, -60.))
HELM = lambda f: (2.42 + .22 * math.sin(f * .055 + .6), -3.0 - .012 * f, 3.15 - .132 * f + .16 * math.sin(f * .10))                  # nearer to us than he is, clear of the noodles: the empty moon goes by, and he does not know
HROT = T((-2, (38, -66, -24)), (14, (22, -30, -12)), (30, (0, 6, 14)), (46, (-26, 40, 34)), (62, (-52, 66, 50)))

# hands and feet relative to the chest, in world axes (x right, z up)
HR = T((-2, (.26, -.72, .44)), (26, (.30, -.78, .56)), (56, (.44, -.84, .52)), (66, (.50, -.86, .34)), (78, (.52, -.88, .28)))
HL = T((-2, (.55, 1.05, .85)), (40, (.60, 1.15, .62)), (72, (.55, 1.25, .30)), (92, (.60, 1.0, -.1)), (106, (.95, -.25, .1)), (121, (.5, .4, -1.0)))
FR = T((-2, (.80, -.55, .30)), (40, (.92, -.70, -.35)), (72, (.62, -.95, -1.15)), (96, (.05, -.85, -1.55)), (104, (-.25, -.75, -1.25)), (112, (-.50, -.62, -.95)), (113, (-.50, -.62, -.95)), (116, (-.32, .05, -1.95)), (121, (-.30, .20, -2.0)))
FL = T((-2, (1.35, .25, .75)), (40, (1.55, .05, -.05)), (56, (1.40, -.10, -.75)), (72, (1.15, -.18, -1.25)), (96, (.95, -.25, -1.30)), (104, (.55, -.60, -1.15)), (112, (.50, -.62, -.95)), (113, (.50, -.62, -.95)), (116, (.32, .10, -1.95)), (121, (.30, .25, -2.0)))


DIM = T((-2, .96), (14, .90), (60, .56), (74, .56), (92, .68), (104, .98), (112, 1.0), (114, .92), (121, .34))                                                     # how much light is left in the water: it goes out as he sinks, comes back with the sword, and leaves with him


def cR(P): return R.pyr(P['rot']) @ R.pyr(P['hip_rot']) @ R.pyr(P['torso'])
def aim(P, q, fwd, palm): Rc = cR(P); P[f'hand{q}_fwd'] = Rc.T @ A.norm(fwd); P[f'hand{q}_palm'] = Rc.T @ A.norm(palm); P[f'hand{q}_aim'] = 1.
def sword(f): d = A.norm(SDIR(f)); e = A.norm(np.cross([0, 1., 0], d)); e = R.axis_rot(d, SROLL(f)) @ e; return V(HILT(f)) - d * R.SWORD['gripR'], d, e           # e = cutting edge; at the grab it points right, so his fingers do too
def grip_wrist(f): p, d, e = sword(f); n = np.cross(d, e); return p + d * R.SWORD['gripR'] - n * .13 - e * R.SKEL['palm'], e, n                                    # the wrist the weld will ask for
WAIT = grip_wrist(GRAB)[0]


def reach(f):
    """His near hand. It lies where the water left it, then travels to the place where the hilt is going to be, slower and slower, waits there open, and the sword comes into it."""
    u = up(f, OPEN + 1, 93, 'io3'); p = L(V(BODY(f)) + HR(f) + V([.25, -.25, .25]) * (1 - A.ramp(f, 22, 46, 'io')), WAIT + V([-.05, .02, -.06]), u) + V([0, -.05, .17]) * math.sin(math.pi * u) * (1 - .3 * u); return L(p, grip_wrist(min(f, GRAB))[0], up(f, 92, GRAB))


def drift_saya(fr, f0=0):
    """The scabbard is wood: in the broth it does not hang off his back, it drifts along his legs, and it settles into the sash again when he pulls himself upright."""
    o, sv = fr.out, fr.solver; home = sv.rest['saya']; n = len(o['M']); d = A.norm(home[:3, 2]); ax = np.cross(d, A.norm((.16, .30, -.94)))
    for i in range(n):
        f = i + fr.f0; a = L(L(-14., 48., up(f, 28, 68)), 0., up(f, 72, 104)) + 5. * math.sin(f * .07) * (1 - up(f, 80, 104)) + 13. * A.pulse(f, GRAB, 5, 14) - 16. * A.pulse(f, KICK, 3, 10); H = o['raw'][i]['SH']['hips'] @ home; Q = H.copy(); Q[:3, :3] = H[:3, :3] @ (home[:3, :3].T @ R.axis_rot(ax, a) @ home[:3, :3]); o['S']['saya'][i] = Q @ R.inv4(home)
    if hasattr(C, 'bake_bone') and 'saya' in fr.arm.pose.bones: B = np.array(fr.arm.data.bones['saya'].matrix_local); C.bake_bone(fr.arm, 'saya', list(range(fr.f0, fr.f0 + n)), R.inv4(B) @ o['S']['saya'] @ B)


def perf():
    """Limp: back first; arms, legs, ribbons trail up. Then, one after the other: fingers, lids, pupils, gaze, head, shoulder, elbow, hand."""
    pt = A.PoseTrack({**R.NEUTRAL, 'pivot': PIV, 'sheathed': 0., 'blink': 1., 'mouth': .10, 'smile': -.12, 'brow': -.25, 'pupil': 1., 'handR_w': 1., 'handL_w': 1., 'sw_w': 1., 'gaze_w': 1.,
        'hip_rot': (-6, 0, 0), 'torso': (4, -4, 3), 'head': (6, -26, 10), 'fistL': .24, 'fistR': .20, 'elbowR': -14.})
    pt.move(56, 62, fistR=.44).move(62, 70, fistR=.10).move(OPEN - 2, OPEN + 7, 'out', blink=-.08).move(OPEN + 8, OPEN + 14, blink=0.).move(OPEN + 1, OPEN + 9, 'io', pupil=.34).move(OPEN + 4, OPEN + 13, brow=.30, mouth=.02)
    pt.move(74, 90, fistR=-.12).move(93, GRAB, 'in', gripR=1.).move(GRAB - 1, GRAB + 3, 'out', brow=.8, squint=.30, smile=-.3).move(99, 105, 'io', gripL=1.)
    for f, h in ((-2, (20, -22, 8)), (30, (22, -28, 12)), (58, (24, -36, 15)), (74, (30, -38, 13)), (80, (29, -32, 9)), (91, (22, -12, 3)), (98, (20, -12, 2)), (107, (2, -6, 0)), (112, (-6, -4, 0)), (114, (-8, -4, 0)), (119, (-26, -4, 0))): pt.key(f, head=h)
    for f, y in ((-2, -.5), (22, -.5), (46, 0.)): pt.key(f, shR=(0, y, 0))                                                                # unconscious, his arm floats in front of the breastplate (it lay inside it)
    for f, y in ((-2, -62.), (22, -54.), (58, 0.), (125, 0.)): pt.key(f, hip_rot=(-6, y, 0))                                              # lying in the water he has his sleeping face to us, and rolls slowly off his back
    pt.move(76, 95, torso=(8, 14, 2), shR=(-.02, -.10, .02)).move(GRAB + 2, 107, torso=(8, 0, 0), shR=(0, 0, 0)).move(107, 112, torso=(16, 0, 0)).move(KICK, 118, torso=(-6, 0, 0))
    return pt


def build(S):
    pt = perf()
    def pose(f):
        P = pt.at(f); P['rot'] = tuple(ROT(f)); b = V(BODY(f)); P['pos'] = b - [0, 0, PIV]; p, d, e = sword(f); P.update(sw_wpos=p, sw_wdir=d, sw_wedge=e, handR_pin=reach(f), handL_pin=b + HL(f)); Rr = R.pyr(P['rot'])
        for q, X, limp in (('L', FL, 44.), ('R', FR, 34.)): o = Rr.T @ V(X(f)) + [0, 0, PIV]; P['foot' + q] = o; sh = o - [0, .05, .90]; P[f'foot{q}_rot'] = (limp - math.degrees(math.atan2(-sh[1], -sh[2])), 0, 0)      # soles hang along the shins
        _, gf, gp = grip_wrist(min(f, GRAB)); aim(P, 'R', A.slerp_dir(A.norm((.70, -.25, -.55 + .5 * up(f, 58, 70))), gf, up(f, 75, 95)), A.slerp_dir(A.norm((-.35, .45, -.8)), gp, up(f, 75, 95)))
        ahead, him, lens, light = b + V((3., -6., 1.5)), V(HILT(f)) + d * .35 + V([0, -1.4, 0]), V((0., -8.6, -1.6)), V((.5, -2., 30.)); P['gaze'] = L(L(L(ahead, him, up(f, 75.5, 79)), lens, up(f, 101, 104.5)), light, up(f, KICK + 1, KICK + 3))
        P['wind'] = V([-26 + 14 * math.sin(f * .05), -14, L(170., 62., up(f, 30, 84))]) + V([-190., 60., 0.]) * A.pulse(f, GRAB, 2, 9); return P
    fr = S.frog(pose); real = isinstance(fr.out, dict); real and drift_saya(fr); real and [fr.plate(q, lambda f, a: min(a, -6. + 25. * A.pulse(f, KICK, 3, 8)) if f > 103 else a) for q in 'LR']; fr.wet(.22)                                                                       # soaked cloth, but no beads and no hanging drops: he is under the surface
    S.helmet(lambda f: R.mat4(R.pyr(HROT(f)), HELM(f)))
    S.camera(T((0, (-1.6, -14.6, -4.4)), (36, (-.9, -12.2, -2.4)), (72, (-.15, -9.9, -.35)), (96, (-.05, -9.0, -.55)), (112, (.0, -8.5, -1.25)), (121, (.0, -8.7, -1.6))), T((0, (.5, 1.6, 1.75)), (36, (.12, .5, .60)), (72, (-.25, -.4, .02)), (96, (-.42, -.6, -.02)), (106, (-.10, -.6, -.10)), (112, (-.02, -.6, -.14)), (121, (.05, -.2, 1.9))),
             lens=A.Track([(0, 27.), (72, 35., 'io'), (106, 38., 'io')]), focus=lambda f: fr.world('head', max(0, min(119, f))), fstop=.14, handheld=.5)
    S.finish(fx=False, light=False)
    if real: water(S, fr)                                               # (not with a stand-in for Blender)


def soak(ob, k):
    """Soaked cloth is dark: the cream lining with its red cords glowed inside the empty helmet like a row of teeth. (ob has its own copies of its materials.)"""
    for sl in ob.material_slots:
        t = sl.material.node_tree
        for n in [n for n in t.nodes if n.type in ('BSDF_PRINCIPLED', 'BSDF_TRANSLUCENT', 'BSDF_DIFFUSE')]:
            i = n.inputs.get('Base Color') or n.inputs['Color']; v = t.nodes.new('ShaderNodeVectorMath'); v.operation = 'MULTIPLY'; v.inputs[1].default_value = k
            if i.is_linked: t.links.new(i.links[0].from_socket, v.inputs[0])
            else: v.inputs[0].default_value = tuple(i.default_value)[:3]
            t.links.new(v.outputs[0], i)


def take_out(ob, n, test, why):
    """Drop single specks or bubbles (n points each) from a baked cloud, for the whole shot. test(f, centres) -> mask."""
    import struct
    from .. import fx as FX
    m = ob.modifiers['Cache']; raw = open(m.filepath, 'rb').read(); _, _, N, f0, _, F = struct.unpack('<12siiffi', raw[:32]); f0 = int(m.frame_start); X = np.frombuffer(raw, '<f4', offset=32).reshape(F, N // n, n, 3).copy(); Q = X.mean(2); bad = np.zeros(N // n, bool)
    for f in range(max(0, f0), min(119, f0 + F - 1) + 1): bad |= test(f, Q[f - f0])
    X[:, bad] = X[:, bad, :1]; X[:, bad, :, 2] = -60.; ob.modifiers.remove(m); FX._bake(ob, X.reshape(F, N, 3), f0, 'clean15'); print(f'[s15] {ob.name}: {bad.sum()} of {N // n} taken out ({why})')


def clean(S, fr, D):
    """A speck near the lens blurs into a soft coin of light. In the open water that is depth; in front of him it is a stain on his shin. And no bubble rings an eye while he wakes."""
    body = (('head', (0, -.1, 2.55), 1.25), ('head', (0, -.1, 1.9), 1.1), ('chest', None, .95), ('hips', None, .85), ('hand.R', None, .4), ('hand.L', None, .4), ('foot.R', None, .5), ('foot.L', None, .5))
    see = lambda f, P: (np.atleast_2d(P) - S.cam_M[f][:3, 3]) @ S.cam_M[f][:3, :3]
    def over(f, Q, parts, front, coin):
        q = see(f, Q); z = -q[:, 2]; ap = float(S.cam_lens[f]) / .28 * 1e-3; bad = np.zeros(len(q), bool)
        for b, r, size in parts: h = see(f, fr.world(b, f) if r is None else fr.world(b, f, r))[0]; H = -h[2]; blur = ap * np.abs(H - z) / np.maximum(z, .3); bad |= (z > .1) & (z < H - front) & (blur > coin) & (np.hypot(q[:, 0] / z * H - h[0], q[:, 1] / z * H - h[1]) < size + blur)
        return bad
    take_out(D['DEEP_motes'], 12, lambda f, Q: over(f, Q, body, .6, .045), 'soft coins in front of him')
    take_out(D['DEEP_bubbles'], 162, lambda f, Q: over(f, Q, (('eye.L', None, .60), ('eye.R', None, .60)), -.1, 0.) if f >= OPEN - 8 else np.zeros(len(Q), bool), 'over an eye')


def aside(ob, move):
    """Four strands stood exactly behind his head while the lens glides in: feelers on his headband. They stand further left now, and with them the one whose curl stood beside his eye and whose stem grew out of his back (strand: cm; 624 points each)."""
    import struct
    from .. import fx as FX
    m = ob.modifiers['Cache']; raw = open(m.filepath, 'rb').read(); N, F = (struct.unpack('<12siiffi', raw[:32])[k] for k in (2, 5)); X = np.frombuffer(raw, '<f4', offset=32).reshape(F, N, 3).copy(); f0, step = int(m.frame_start), round(1 / m.frame_scale)
    for k, d in move.items(): X[:, k * 624:(k + 1) * 624] += np.array(d, '<f4')
    ob.modifiers.remove(m); FX._bake(ob, X, f0, 'aside15', step)


def unmirrored(S, w, obs, a, b):
    """The lantern's mirror image burnt white patches into the hold: on the bridge of his nose and on the end of a noodle. From frame a to b these things pass to a twin of the same lamp that gives them the same light but no mirror image."""
    import bpy
    fb = list(range(S.f0 - 2, S.f1 + 3)); sun = bpy.data.objects['deep_sun']; W = sun.data.energy
    def own(o): c = bpy.data.collections.new('LL_' + o.name); [c.objects.link(q) for q in obs]; o.light_linking.receiver_collection = c; return c
    for nm, gloss, k in (('deep_sun_wet', True, lambda f: 1 - up(f, a, b)), ('deep_sun_dull', False, lambda f: up(f, a, b))): o = sun.copy(); o.data = sun.data.copy(); o.name = o.data.name = nm; w['coll'].objects.link(o); o.visible_glossy = gloss; own(o); C.bake_curve(o.data, 'energy', 0, fb, [W * k(f) for f in fb])
    for q in own(sun).collection_objects: q.light_linking.link_state = 'EXCLUDE'


def water(S, fr):
    """The deep and everything that lives in it (fx.dress would do the standard version)."""
    import bpy
    from .. import fx as FX
    D = bpy.data.objects; fb = list(range(S.f0 - 2, S.f1 + 3)); cl = lambda f: min(max(f, S.f0), S.f1); ey = lambda f: S.cam_M[cl(f)][:3, 3]
    # fog: he keeps his contrast against the glow, his helmet drowns in it
    helm = [o for o in D if o.name.startswith('LOOSE_')]
    [C.bake_visible(o, [S.f0, S.f1], [False, False]) for o in helm if 'BROW' in o.name]                                                             # the brow strip is made for his face, it stands out of the empty helmet
    for o in helm:
        for sl in o.material_slots: sl.material = sl.material.copy()
        if 'lining' in o.name: soak(o, (.20, .13, .08))
    FX.submerge(fr.coll, FX.DEEP, .50); FX.submerge([o for o in D if o.name.startswith('SAYA')], FX.DEEP, .50); FX.submerge(helm, FX.DEEP, 1.15); w = FX.deep_world(S); air = dict(top=w['surface'], deep=w); bub = lambda name, n, src, a, b, **k: FX.bubbles(S.f0, S.f1, n, src, emit=(a, b), name=name, **air, **k)
    for i in (1, 2, 6): D[f'DEEP_ring_{i}'].hide_render = D[f'DEEP_ring_{i}'].hide_viewport = True                                                  # they hung where the helmet and the katana come down, and at his ear
    clean(S, fr, D); ob = D['DEEP_noodles']; n = len(ob.data.vertices); aside(ob, {5: (-2.2, 0, 0), 6: (-5., 0, 0), 7: (-3.0, 0, 0), 8: (-4.6, 0, 0), 9: (-3.8, 0, 0)}); g = ob.vertex_groups.new(name='hide'); g.add([*range(n - 6 * 624, n - 5 * 624), *range(n - 4 * 624, n - 624)], 1., 'REPLACE'); m = ob.modifiers.new('hide', 'MASK'); m.vertex_group = 'hide'; m.invert_vertex_group = True   # the near garlands crossed behind his back, and one strand hung in front of the passing helmet
    unmirrored(S, w, [o for o in D if o.name.startswith(('FROG_', 'LID', 'DEEP_noodles'))], 91, 98)
    mouth = lambda f: (*fr.world('head', cl(f), (0, -1.15, 2.15)), .05); corner = lambda f: (*fr.world('head', cl(f), (-1.02, -.62, 2.20)), .10); steel = lambda f: (*fr.blade(cl(f), .55), .55); shed = lambda f: (*fr.steel(cl(f), .30 + .60 * (f * 7.3 % 1.)), .22); feet = lambda f: (*((fr.world('foot.L', cl(f)) + fr.world('foot.R', cl(f))) / 2), .42)
    bub('BREATH', 20, mouth, 2, 66, rise=3.2, size=(.018, .075), seed=2); bub('WAKE', 11, corner, OPEN + 1, OPEN + 12, rise=1.7, size=(.035, .12), seed=3); bub('STEEL', 60, steel, 18, 92, rise=2.6, size=(.012, .05), seed=4); bub('HELM', 22, lambda f: (*HELM(cl(f)), 1.), -26, 40, rise=2.8, size=(.02, .09), seed=5)
    bub('GRAB', 46, shed, GRAB, GRAB + 4, rise=3.4, size=(.012, .07), seed=6); bub('KICK', 120, feet, KICK, KICK + 6, rise=3.6, size=(.02, .13), seed=7)
    star = lambda a, b, u0, u1, col, nm: FX.glint((a, b), lambda f: fr.steel(cl(int(round(f))), L(u0, u1, up(f, a, b))), size=.55, color=col, name=nm)          # it sits on the real, curved steel
    star(50, 64, .95, .02, (1., .90, .66), 'GLINT_sink'); star(107, KICK, .52, .99, (1., .93, .74), 'GLINT_rise')

    C.bake_curve(S.sc, 'cycles.film_exposure', 0, fb, [float(DIM(f)) for f in fb]); keep = lambda f: 1 / float(DIM(f))
    # lamps that belong to one thing only: his eyes and the steel do not fade with the water
    def lamp(name, M, size, color, W, only=(), gloss=1., shade=True, to=()):
        l = bpy.data.lights.new(name, 'AREA'); l.shape = 'RECTANGLE'; l.size, l.size_y = size; l.color = color; l.specular_factor = gloss; o = C.link(bpy.data.objects.new(name, l), w['coll']); o.visible_camera = False; c = bpy.data.collections.new('LL_' + name); [c.objects.link(q) for q in (to or [q for q in fr.coll.all_objects if q.type == 'MESH' and q.name.startswith(only)])]; o.light_linking.receiver_collection = c
        if not shade: o.light_linking.blocker_collection = c                                                                                     # his heavy lids may not shade it
        C.bake_matrix(o, fb, np.array([M(cl(f)) for f in fb])); C.bake_curve(l, 'energy', 0, fb, [W(f) * keep(f) for f in fb]); return o
    eyes = lambda f: (fr.world('eye.L', f) + fr.world('eye.R', f)) / 2; toward = lambda pos, aim: (lambda f: C.look_at(pos(f), aim(f)))
    v = A.norm(V(HELM(21)) - ey(21)); n = R.pyr(HROT(21)) @ V([0, -1., .10]); gold = A.norm(v - 2 * (v @ n) * n)                                    # hung where the lens finds it in the golden moon at f21: as the helmet turns, the light runs through the crescent once
    lamp('MOONLET', toward(lambda f: V(HELM(f)) + gold * 4.5, lambda f: V(HELM(f))), (1.5, 2.6), (1., .80, .42), lambda f: 330. * up(f, 6, 16) * (1 - up(f, 34, 46)), to=helm)
    lamp('EYE', toward(lambda f: L(eyes(f), ey(f), .55) + V([1.3, 0, 1.3]), eyes), (1.2, .5), (1., .88, .56), lambda f: 90. * up(f, OPEN - 4, OPEN + 2, 'out'), ('EYE', 'CORNEA'), shade=False)
    for nm, k, who in (('CROWN', lambda f: 1., ('ARMOR', 'KATANA', 'HACHI', 'TAILS', 'CAPE', 'COLLAR', 'BROW', 'SHORTS', 'SASH')), ('CROWN_wet', lambda f: 1 - up(f, 91, 98), ('FROG', 'LID')), ('CROWN_dull', lambda f: up(f, 91, 98), ('FROG', 'LID'))):      # (from f98 on without its mirror image on his skin, see unmirrored)
        lamp(nm, toward(lambda f: eyes(f) + V([1.6, 4.5, 6.]), eyes), (2.8, 2.8), (1., .80, .45), lambda f, k=k: k(f) * (300. * up(f, 97, 107) + 60. * up(f, 40, 80)), gloss=.35, only=who).visible_glossy = nm != 'CROWN_dull'
    def mirror(u, d=5.):                                                                                                                             # where a lamp must hang for the lens to see it in the steel, u along the blade
        def M(f):
            b, i = fr.steel(f, u(f) if callable(u) else u), f - fr.f0; ax, n = fr.out['sword'][i][:3, 2], fr.out['sword'][i][:3, 1]; v = A.norm(b - ey(f)); r = v - 2 * (v @ n) * n; X = A.norm(ax - r * (ax @ r)); Q = np.eye(4); Q[:3, 0], Q[:3, 1], Q[:3, 2], Q[:3, 3] = X, np.cross(r, X), r, b + r * d; return Q
        return M
    lamp('STEEL_base', mirror(.5), (4.6, 1.8), (1., .93, .80), lambda f: 34. * (.45 + .55 * math.sin(SROLL(f) * .035) ** 2), ('KATANA',))
    lamp('STEEL_run', mirror(lambda f: L(1.1, -.1, up(f, 44, 62)) if f < 70 else (L(1.1, -.1, up(f, 73, 90)) if f < 96 else L(-.1, 1.15, up(f, GRAB, 111)))), (.8, 2.), (1., .97, .90), lambda f: 70. * max(A.pulse(f, 44, 5, 40) if f < 70 else 0, up(f, 73, 77) * (1 - up(f, 88, 92)), up(f, 95, 97) * (1 - .5 * up(f, 110, 114))), ('KATANA',))
