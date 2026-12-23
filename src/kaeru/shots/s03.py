"""s03 Stillness (144 f). "He hears everything." A slow push on a sleeping volcano. f3 he breathes in, f26 out, f47 a drop falls past the lanterns, f60 plip: a ring, the pad nods, he rides it like a buoy and
his head stays level. Only the throat stops. f85 the deep breath in, f109 out, while one bead of condensation creeps down his cheek."""
import math
import bpy
import numpy as np
from .. import anim as A, core as C, fluid as FL, fx as FX, poses as PO, rig as R
SHOT = dict(id='s03', dur=144, mood='calm')
EVENTS = [(60, 'drip', dict(pos=(3.35, -5.2)))]
MOVING = ((50, 143),)                                                                          # motion blur from the falling drop on
HOME = np.array([0, C.PAD_POS[1] + .1, C.PAD_TOP])


def bob(f): return .035 * math.sin(f * .062) + (.10 * math.exp(-(f - 66) / 26) * math.sin((f - 66) * .36) if f > 66 else 0.)      # (s02 borrows the first term)


def build(S):
    st = S.stage(); ram = S.ramen(); f1 = S.f1
    move = {'FLOAT_3': (5.5, -5.9), 'FLOAT_4': (6.5, -4.6), 'FLOAT_5': (1.9, -8.3)}                                                                          # three scallion rings drift aside: the drop gets open water
    for o in ram.floaters:
        if o.name.split('.')[0] in move: o.location[:2] = move[o.name.split('.')[0]]
    rip = FL.wire(S, bake=False, power=1.35)['ripples']; rip.solve(); g = np.exp(-.5 * (np.arange(-6, 7) / 1.7) ** 2); g /= g.sum()
    Q = np.pad(rip.P, ((6, 6), (0, 0)), 'edge'); rip.P = np.stack([np.convolve(Q[:, k], g, 'valid') for k in range(3)], 1); rip.bake(ram)                       # the swell lifts the pad softly, it does not kick it
    pt = A.PoseTrack({**PO.full('meditate'), 'pos': HOME, 'rot': (0, -14, 0), 'smile': -.05})
    br = A.Track([(0, .10), (3, .05, 'io'), (20, .75, 'io'), (26, .72, 'io'), (49, .04, 'io'), (85, .0, 'io'), (105, 1.15, 'io'), (109, 1.12, 'io'), (137, .0, 'io'), (143, .06, 'io')])             # breath, on the frames the sound was given
    still = lambda f: A.ramp(f, 58, 62, 'io') * (1 - A.ramp(f, 80, 86, 'io'))                                                                                # the throat stops: he heard it

    def lean(f): (p, _, r), a = rip.tilt(max(0, f)), math.radians(-14); return p * math.cos(a) + r * math.sin(a), r * math.cos(a) - p * math.sin(a)             # the pad's tilt as he feels it: he sits 14 degrees off its axis

    def pose(f):
        P = pt.at(f); b = br(f); (tp, tr), (tp2, tr2) = lean(f), lean(f - 1.2); k = still(f)
        th = max(0., math.sin(2 * math.pi * f / 13.)) ** 2 * .22 * (1 - k) * (1 - .8 * A.ramp(f, 86, 92, 'io') * (1 - A.ramp(f, 112, 124, 'io'))); sway = .8 * math.sin(f * .043 + .4)
        P['pos'] = rip.ride(f, HOME); P['rot'] = (tp, -14. + .6 * math.sin(f * .031), tr); P['hip'] = (P['hip'][0], P['hip'][1], P['hip'][2] + .020 * b)
        P['torso'] = (P['torso'][0] - 3.4 * b - .55 * tp2, .5 * sway, -.55 * tr2); P['head'] = (P['head'][0] + 2.6 * b - .45 * tp2, .5 * sway, -.45 * tr2); P['shL'] = P['shR'] = (0, 0, .05 * b)
        P['throat'] = th + .26 * max(0., b - .2) * A.ramp(f, 84, 90) * (1 - A.ramp(f, 109, 126, 'io')); P['wind'] = (5 * math.sin(f * .06), 10, A.ramp(f, 0, 40, 'io') * (15 + 5 * math.sin(f * .09)) + 26 * A.pulse(f, 112, 6, 22)); P['squint'] = .25 * k; return P
    fr = S.frog(pose)

    # -- camera: a slow push along his line of sight, round towards his face; it holds back while the ring crosses the pond, then goes in with the deep breath
    slow = A.Track([(0, 0.), (30, .08, 'spline'), (60, .155, 'spline'), (84, .24, 'spline'), (112, .53, 'spline'), (150, 1.06, 'spline')])
    run = A.Track([(54, slow(54), 'spline'), (62, slow(62), 'spline'), (74, .201, 'spline'), (86, .276, 'spline'), (98, .401, 'spline'), (110, .568, 'spline'), (122, .753, 'spline'), (134, .925, 'spline'), (143, slow(143), 'spline'), (152, 1.125, 'spline')])        # one long swell up to 42 % a second instead of a late rush to 52; the last picture is the one s04 opens on
    go = lambda f: slow(f) if f <= 62 else run(f); mix = lambda a, b: lambda f: A.lerp(a, b, go(f)); H = np.array([0, -3.4, 9.2])
    az, hi, d, dx, dz = mix(32., 27.), mix(2.0, .50), mix(9.7, 5.0), mix(.66, .06), A.Track([(0, -.54), (62, -.55, 'spline'), (86, -.42, 'spline'), (116, .20, 'spline'), (150, .12, 'spline')])
    air = A.Track([(62, 0.), (73, .085, 'io'), (106, .085, 'io'), (143, 0., 'io')])                    # the ring lifts him: the lens goes along a little, so that the points of the crest keep clear of the top edge until the end of the push
    def frame(f): a = math.radians(az(f)); u, r = np.array([-math.sin(a), -math.cos(a), 0]), np.array([math.cos(a), -math.sin(a), 0]); return H + u * d(f) + [0, 0, hi(f)], H + r * dx(f) + [0, 0, dz(f) + air(f)]
    S.camera(lambda f: frame(f)[0], lambda f: frame(f)[1], lens=mix(28.5, 35.), focus=lambda f: fr.world('eye.R', max(0, min(f1, f)), (-.60, -.70, 2.98)), fstop=mix(.13, .25), handheld=.08)
    bead(fr, f1); fall(S); print('[s03] drop lands at', FL._open_water(S, *EVENTS[0][2]['pos']))
    S.finish(fluid=False, fx=False, light=False); FX.dress(S, only={'motes'}); FX.steam(S.f0, f1, .85, region=(3.4, 2.6, C.BROTH_Z, 4.6), wind=(1.2, .8), frog=fr, shot=S, near=(6., 10.)); clear(); st.apply(S); st.place('AKACHOCHIN', rz=59.5); lamps(S, st, ram, frame)


def clear():
    """f11-51: one sheet of steam hangs 11 to 12 cm from the lens and ends in a line as straight as a pane of glass (plain to see f24-37). While it is there the steam near the lens fades later."""
    n = next(n for n in bpy.data.objects['STEAM_gentle_1'].active_material.node_tree.nodes if n.type == 'MAP_RANGE' and abs(n.inputs['From Min'].default_value - 6) < 1e-4 and abs(n.inputs['From Max'].default_value - 10) < 1e-4)
    for f, a, b in ((10, 6., 10.), (22, 11.5, 13.5), (30, 11.5, 13.5), (38, 12.2, 14.2), (52, 6., 10.)):
        for k, v in (('From Min', a), ('From Max', b)): n.inputs[k].default_value = v; n.inputs[k].keyframe_insert('default_value', frame=f)


def setup(S, mode):
    """Motion blur nearly doubles the price of a frame, whether something moves or not: the shutter only opens where it can be seen (elsewhere nothing travels more than 2 px of a 2560 frame while it is open)."""
    def shutter(sc, *_): sc.render.use_motion_blur = any(a <= sc.frame_current <= b for a, b in MOVING)
    bpy.app.handlers.frame_change_pre.append(shutter)


def water(m, glint, shine, glow, dark, edge):
    """Clear water that does not bend the view (real glass showed the cold dark room: the bead read as a grey hole, the falling drop as a grain of rice): what lies behind it shows through, darker towards the lamp;
    one glint on the side of the lamp, and its light gathered warm on the far side."""
    g = m.node('NewGeometry'); N = g['Normal']; to = lambda *v: m.vmath('DOT_PRODUCT', N, tuple(A.norm(np.array(v))), out=1); em = lambda c, s: m.node('Emission', Color=(*c, 1), Strength=s)[0]; far = to(.80, -.35, -.60)
    t = m.math('MULTIPLY', m.maprange(m.vmath('DOT_PRODUCT', g['Incoming'], N, out=1), .10, .60, edge, 1., smooth=True), m.maprange(far, -.90, .30, dark, 1., smooth=True))
    x = FX._add(m, m.node('BsdfTransparent', Color=m.node('CombineColor', Red=t, Green=t, Blue=t)[0])[0], em((1., .62, .26), m.math('MULTIPLY', m.maprange(far, .15, .90, 0., 1., smooth=True), glow)))
    m.surface(m.mixshader(g['Backfacing'], m.mixshader(m.maprange(to(-.67, -.55, .50), *glint, 0., 1., smooth=True), x, em((1., .95, .85), shine)), m.node('BsdfTransparent')[0]))


def fall(S, f=60):
    """The drop is seen coming: a thin clear streak with a line of light in it, on the very path of the fluid's own drop (9 cm, no air); it touches the broth on f."""
    n = math.sqrt(18. / FL.G) * 24.; x, y = FL._open_water(S, *EVENTS[0][2]['pos'])[:2]; F = [f - 10 + .5 * i for i in range(21)]; V, Q = FX._icosphere(3); V = V * np.array([.045, .045, .110]); V[:, 2] += .10 * np.clip(V[:, 2] / .11, 0, 1) ** 2
    m = C.Mat('s03_fall'); water(m, (.90, .96), 12., 2., .45, .30); o = C.mesh_obj('S03_FALL', V, Q, None, m.mat)
    M = []
    for q in F: z = 9. * (1 - (max(0., q - f + n) / n) ** 2); P = np.eye(4); P[:3, 3] = x, y, C.BROTH_Z + max(z, -.3); M.append(P)
    C.bake_matrix(o, F, np.array(M)); C.bake_visible(o, [f - 11, f - 10, f, f + 1], [False, True, True, False]); return o


def bead(fr, f1):
    """Condensation: a bead swells under the gold rivet of the helmet, lets go with his breath, runs down the brow guard, thinks about it, rolls between his nostrils and hangs from the lip. He lets it."""
    P = np.array([(0, -.640, 2.930), (0, -.695, 2.878), (0, -.727, 2.800), (0, -.775, 2.757), (.004, -.840, 2.712), (.010, -.958, 2.638), (.004, -1.034, 2.560), (0, -1.054, 2.480), (0, -1.040, 2.425)]); N = A.norm(np.array([(0, -.70, .60), (0, -.62, .79), (0, -.70, .71), (0, -.62, .78), (0, -.50, .87), (0, -.65, .76), (0, -.86, .50), (0, -1., .04), (0, -.93, -.36)])); u = np.arange(len(P), dtype=float)
    go = A.Track([(0, 0.), (98, 0., 'lin'), (106, .25, 'io'), (110, .30, 'lin'), (117, 2.75, 'io'), (125, 3.0, 'lin'), (131, 6.6, 'in'), (135, 8.0, 'out'), (143, 8.06, 'lin')]); size = A.Track([(0, .05), (52, .30, 'io'), (100, 1., 'io'), (118, .95, 'io'), (135, .92, 'io'), (143, 1.10, 'io')]); at = lambda X, s: np.array([np.interp(s, u, X[:, k]) for k in range(3)])
    F = [-1 + .5 * i for i in range(2 * f1 + 5)]; Ms = []
    for f in F:
        s = go(f); v = go(f + .5) - go(f - .5); p, n = at(P, s), A.norm(at(N, s)); d = at(P, min(s + .3, u[-1])) - at(P, max(s - .3, 0)); d = A.norm(d - n * (d @ n)); hang = A.ramp(f, 132, 136, 'out'); r = .053 * size(f); k = 1 + min(.8, 1.1 * abs(v)) + hang * (.22 + .10 * math.sin(f * 1.05) * math.exp(-(f - 134) / 9.) + .05 * math.sin(f * .42)); d = A.norm(d * (1 - hang) + np.array([.05 * math.sin(f * .5), -.15, -1.]) * hang)
        n = A.norm(n - d * (n @ d)); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = np.cross(d, n) * r / k ** .5, d * r * k * 1.10, n * r * (.74 + .16 * hang), p + n * r * .24 + d * r * .35 * hang
        i = float(np.clip(f, 0, f1)) - fr.f0; j = min(int(i), f1 - 1); w = i - j; X = [fr.out['M'][q] @ fr.out['S']['head'][q] for q in (j, j + 1)]; Ms.append((X[0] * (1 - w) + X[1] * w) @ M)
    V, Q = FX._icosphere(4); V = V * np.stack([1 - .20 * np.clip(-V[:, 1], 0, 1) ** 2, np.ones(len(V)), 1 - .10 * np.clip(-V[:, 1], 0, 1) ** 2], 1); m = C.Mat('s03_bead'); water(m, (.982, .993), 3.2, .52, .48, .38)
    o = C.mesh_obj('S03_BEAD', V, Q, None, m.mat); o.visible_shadow = False; C.bake_matrix(o, F, np.array(Ms)); return o


def lamps(S, st, ram, frame):
    """He sits in the lantern light, the food behind him lies in its shadow, the yolk is his rising sun, and one lamp lies in the still pond where the drop will break it."""
    food = [o for n, o in ram.ob.items() if n.startswith(('NOODLE', 'NARUTO', 'EGG', 'CHASHU', 'MENMA', 'NEGI', 'SCALLION'))]; pond = [o for o in bpy.data.objects if o.name.startswith(('BROTH', 'OIL', 'PAD_MENISCUS'))]; egg = ram.ob['EGG_A']
    def lamp(name, pos, aim, size, W, color, on): o = st._light(name, 'DISK'); L = o.data; L.size, L.energy, L.color = size, W, color; C.bake_matrix(o, [0], np.array([C.look_at(np.asarray(pos, float), np.asarray(aim, float))])); st._link(o, on); return o
    st._link(st.lights['KEY'], food, 'EXCLUDE'); st._link(st.lights['RIM_L'], food, 'EXCLUDE'); st._link(st.lights['KICK'], pond, 'EXCLUDE'); st.set(KEY__pos=(-18., 4., 17.), KEY__W=8600., KEY__color=(1., .54, .24), FILL__W=105., FILL__color=(.62, .74, 1.), KICK2__W=8000., LAMP__W=7000., st_kitchen=.55, st_amb=.65)
    lamp('FOOD', (-20., -4.5, 21.), (0, 1., 8.), 13., 1900., (1., .70, .36), [o for o in food if o is not egg]); lamp('SUN', (-3., -7.5, 17.), (5.2, .5, 7.6), 6., 680., (1., .66, .34), [egg])
    e = frame(60)[0]; q = np.array([3.1, -5.2, C.BROTH_Z]); v = A.norm(q - e); v[2] *= -1; lamp('POND', q + v * 52., q, 30., 7000., (1., .50, .20), pond)
