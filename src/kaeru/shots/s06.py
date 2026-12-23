"""s06 Descent (144 f). David sees Goliath. Low behind him, over black water: a thumbnail samurai on his white stage in front of a glowing teal sign.
f8 two lacquer towers come down out of the dark and eclipse the light; he looks up and gets to his feet without hurry. f72 they clack. They bend down, cock their head and look
him in the face; he takes hold of his scabbard. f96 they rear up and clack again, harder, under one flash of lightning. f120 they open like jaws: the light bursts out between
them and he stands in it, small and black, sinking into his stance."""
import math
import bpy
import numpy as np
from mathutils import Matrix
from .. import anim as A, core as C, fluid as FL, poses as PO, rig as R
from ..props import StickActor
SHOT = dict(id='s06', dur=144, mood='threat')
EVENTS = [(8, 'loom', {}), (31, 'step', {}), (40, 'step', {}), (63, 'step', {}), (69, 'step', {}), (72, 'clack', dict(g=.8)), (78, 'knock', dict(power=.4)), (87, 'grab', dict(gain=4)), (96, 'clack', dict(g=1.)), (102, 'knock', dict(power=.6)),
          (120, 'spread', {}), (127, 'step', {}), (134, 'drip', dict(pos=(7.7, -2.2), gain=6))]
HOME = np.array([0, C.PAD_POS[1] + .1, C.PAD_TOP])
BIG, SMALL = 3.2, .78                                                               # forced perspective: the enemy is bigger, he is smaller than life


def enemy():
    e = StickActor(aim=(.30, -8.3, 24.), frm=(4.6, -23., 92.), open=2.4, seed=4)
    e.path([(-2, (.30, -8.4, 17.9)), (8, (.30, -8.3, 17.6)), (24, (.28, -8.1, 16.0)), (42, (.24, -7.9, 14.2)), (56, (.2, -7.8, 13.1))]); e.path([(-2, (4.4, -22.6, 86.)), (24, (4.2, -22., 84.)), (56, (3.6, -21., 80.))], 'frm')          # the tips hang in the window from the first frame, as in the pupil of s05, and sink from the loom f8 on
    sniff = lambda f, f0, n=9.: (lambda u: 0. if u <= 0 or u >= 1 else math.sin(math.pi * u ** .72) ** 2)((f - f0) / n)                                                             # one inquisitive dip: quick down, slower up
    e.layer(lambda f: dict(push=-1.0 * sniff(f, 57) - 1.35 * sniff(f, 64, 8.), open=-.9 * sniff(f, 57) - 1.1 * sniff(f, 64, 8.), lean=.5 * sniff(f, 57) - .4 * sniff(f, 64, 8.)))
    e.clack(72, gape=3.0, lead=6, after=1.9)                                                                  # two sniffs, then the first clack: a taunt (wound up inside the turquoise pane: any wider and both hide behind its bars)
    e.to(78, 84, 'io3', aim=(-.02, -6.8, 12.0), frm=(17.6, -18., 77.)).to(84, 89, aim=(-.04, -6.5, 11.7), frm=(18.2, -17.7, 76.7)).to(89, 94, aim=(.2, -8.0, 14.2), frm=(2.2, -21.5, 81.)).clack(96, power=1.5, gape=6.4, lead=6, after=1.2)       # like a bird: a quick cock of the head, a stare; then they rear up and strike
    e.to(101, 111, aim=(.15, -7.6, 15.2), frm=(2.6, -20., 83.)).to(105, 111, open=.7)                          # a breath in
    e.path([(111, (.15, -7.6, 15.2), 'io'), (121, (.05, -2.1, 9.5), 'io'), (127, (.05, -1.9, 9.9), 'io')]); e.path([(111, .7, 'io'), (121, 9.8, 'io'), (127, 8.9, 'io')], 'open'); e.to(111, 122, frm=(2.0, -15., 76.)).to(127, 143, open=8.4, aim=(.05, -1.7, 9.4))      # and the jaws, on either side of him
    return e


def drool(sk, rip, f, r=.22):
    """The left jaw waters: a drop swells at its tip, lets go and lands in the mirror on frame f."""
    skin = C.get_verts(sk.ob['a'].data) * sk.scale; skin = skin[skin[:, 2] < 2.]; low = lambda q: (lambda W: W[W[:, 2].argmin()])(skin @ sk.matrix('a', q)[:3, :3].T + sk.tip('a', q)); z0 = low(f - 1)[2] - .9 * r; T = 24 * math.sqrt(2 * (z0 - C.BROTH_Z) / 981.); go = f - T; at = low(go); fr = list(range(f - 20, f + 1)); P, K = [], []
    for q in fr:
        u = A.ramp(q, f - 20, go, 'in'); k = r * (.12 + .88 * u ** .6)
        P.append(tuple(low(q) - [0, 0, .9 * k * (.4 + .6 * u)]) if q <= go else (at[0], at[1], z0 - .5 * 981. * ((q - go) / 24.) ** 2)); K.append((k, k, k * (1 + .35 * u)) if q <= go else (.92 * r, .92 * r, 1.18 * r))
    V, F = C.revolve([(math.sin(t) * (1 + .24 * math.cos(t)), -math.cos(t)) for t in np.linspace(0, math.pi, 17)], 24)[:2]; ob = C.mesh_obj('DROOL', V, F, None, FL.liquid_mat()); C.bake_vec(ob, 'location', fr, P); C.bake_vec(ob, 'scale', fr, K); C.bake_visible(ob, [f - 21, f - 20, f], [False, True, False])
    sp = FL.splash('drool', f, at[:2], kind='plip', power=.7, ripples=rip); C.bake_visible(sp.drops, [f - 9, f], [False, True]); print('[s06] drop lets go at', round(go, 2), 'lands', f, np.round(at, 2)); return at


def swing(fr, to=(.80, .56, .02)):
    """Channel `out`: 0 = the scabbard hangs at rest, 1 = his left hand has turned it out and up, tail to the left: from behind and thumbnail-size that line IS the threat (same trick as s07's `back`)."""
    sv = fr.solver; inner, home = sv.solve, sv.rest['saya'].copy(); d0, d1 = A.norm(home[:3, 2]), A.norm(to); ax = np.cross(d0, d1); ang = math.degrees(math.atan2(np.linalg.norm(ax), d0 @ d1))
    def solve(P):
        k = P.get('out', 0.)
        if k <= 0: return inner(P)
        M = home.copy(); M[:3, :3] = R.axis_rot(A.norm(ax), ang * k) @ home[:3, :3]; sv.rest['saya'] = M
        try: x = inner(P)
        finally: sv.rest['saya'] = home
        x['S']['saya'] = x['G']['saya'] @ R.inv4(home); return x
    sv.solve = solve


def build(S):
    st = S.stage(); ram = S.ramen(); ram.show_nest(False); ram._vis([ram.bed], False); ram.haze(.10); ram.mirror(2.5); ram.sea(0, S.dur, swell=.003, speed=.5); st.show('MENU', False)        # the camera stands where the noodles were: open black water
    for o in ram.toppings: o.hide_render = o.hide_viewport = True
    w = st.ob['WINDOW']; w.location.x = 168.                                                                   # the izakaya sign stands exactly behind him
    for v in w.data.vertices: v.co.x *= 3.
    sky = next((i for i in bpy.data.images if i.name.startswith('city_sky')), None)
    if sky: px = np.empty(len(sky.pixels), np.float32); sky.pixels.foreach_get(px); px = px.reshape(sky.size[1], sky.size[0], 4); px[..., 1] = np.roll(px[..., 1], int(56 * sky.size[0] / 1080.), 1); sky.pixels.foreach_set(px.ravel()); sky.update()          # the bolt falls beside the towers, not behind a mullion
    st.place('HASHI_BOX', (-34., -27.5, 0))
    V = C.get_verts(ram.oil.data); V[V[:, 1] > .5, 2] -= 3.; ram.oil.data.vertices.foreach_set('co', V.astype(np.float32).ravel()); ram.oil.data.update()                                  # no fat eyes in front of the lens
    blank = bpy.data.images.new('s06_calm', 8, 8, alpha=True, float_buffer=True, is_data=True); blank.pixels.foreach_set(np.full(256, .5, np.float32))                                     # ... and no dents where the noodles stood
    for n in ram.mat['broth'].node_tree.nodes:
        if n.type == 'TEX_IMAGE' and n.extension == 'EXTEND': n.image = blank
    e = enemy(); sk = S.sticks(e); sk.rescale(BIG); mid = lambda f: (sk.tip('a', f) + sk.tip('b', f)) / 2
    # -- he: seated, awake. The head finds them first, then he gets up as if he had all evening ------------------------------------------
    pt = A.PoseTrack({**PO.full('meditate'), 'pos': HOME, 'blink': 0., 'brow': .75, 'squint': .25, 'pupil': .45, 'smile': 0., 'out': 0.})
    pt.move(9, 23, 'io', look_w=.92)
    pt.move(18, 27, 'io', hip=(0, -.02, -.60), torso=(20, 0, 0), handR=(-.50, -.62, -.16), handL=(.50, -.46, -.24), handR_aim=0., handL_aim=0., fistR=.15, fistL=.4)                 # weight forward, one hand to the knee
    pt.move(23, 28, 'io', footR=(-.48, -.36, .13), footR_rot=(0, 20, 0), kneeR=10.).move(28, 31, 'in', footR=(-.46, -.30, 0), footR_rot=(0, 4, 0), kneeR=0.)
    pt.move(27, 39, 'io', hip=(0, .02, -.38), torso=(17, 4, 0), handR=(-.52, -.60, -.24), handL=(.52, -.44, -.32)).move(32, 37, 'io', footL=(.47, .06, .13), footL_rot=(4, -10, 0), kneeL=8.).move(37, 40, 'in', footL=(.48, .16, 0), footL_rot=(0, 0, 0), kneeL=0.)
    pt.move(38, 55, 'io3', hip=(0, .0, .0)).move(41, 58, 'io', torso=(-2, 0, 0)).move(43, 57, 'io', handR=(-.80, -.26, -.60), fistR=.55).move(41, 54, 'io', handL=(.80, -.22, -.60), fistL=.5)
    pt.move(57, 63, 'io', footR=(-.52, -.20, 0), footR_rot=(0, 12, 0)).move(63, 69, 'io', footL=(.55, .08, 0), footL_rot=(0, -12, 0)).move(55, 60, 'io', hip=(.055, 0, -.02), torso=(0, 0, 2)).move(60, 66, 'io', hip=(-.05, 0, -.03), torso=(1, 0, -1.6)).move(66, 71, 'io', hip=(0, .0, -.04), torso=(1, 0, 0))      # he plants his feet, one, two
    pt.move(72, 74, 'out', hip=(0, .02, -.085), torso=(-1.5, 0, 0)).move(75, 88, 'io', hip=(0, 0, -.05), torso=(2, 2, 0))
    pt.move(80, 87, 'io', gripSaya=1., handL=(.62, -.50, -.40)).move(80, 90, 'io', torso=(3, 6, 0)).move(84, 90, 'io', out=.62).move(90, 95, 'io', out=.52)                                  # the left hand takes the scabbard while they stare at each other
    pt.move(96, 98, 'out', hip=(0, .05, -.13), torso=(-3, 6, 0)).move(99, 113, 'io', hip=(0, .0, -.06), torso=(3, 7, 0))
    # the light opens: he slides the left foot back, sinks, and the right hand travels to the hilt. The cut to s07 falls into the movement: there the right foot lands and the fingers close
    pt.move(119, 127, 'io', footL=(.56, .50, 0), footL_rot=(0, 24, 0)).move(118, 146, 'io', rot=(0, 8, 0), hip=(0, .07, -.17), hip_rot=(7, 8, 0)).move(121, 147, 'io', torso=(12, 14, 0)).move(124, 134, 'io', handR=(-.72, -.84, -.06)).move(133, 147, 'io', handR=(-.02, -1.02, -.06), fistR=.12).move(138, 146, 'io', footR=(-.42, -.20, .04))
    pt.move(118, 130, 'io', squint=.3, brow=.8).move(121, 134, 'io', out=1.)
    hop = lambda f, a, b, h: 0. if not a < f < b else h * math.sin(math.pi * ((f - a) / (b - a)) ** .62)
    gust = lambda f: .9 * A.pulse(f, 72, 1.5, 16) + 1.5 * A.pulse(f, 96, 1.5, 20) + .8 * A.pulse(f, 118, 3, 18)
    pt.layer(lambda f: dict(wind=(10 * math.sin(f * .09) - 14 * A.ramp(f, 100, 140), 34 + 12 * math.sin(f * .063 + 1) + 210 * gust(f), 16 + 50 * gust(f)), torso=(.9 * math.sin(f * .19), 0, 0), hip=(0, 0, .012 * math.sin(f * .19 + .8)), footL=(0, 0, hop(f, 32, 38, .07) + hop(f, 63, 69, .10) + hop(f, 119, 127, .11)), footR=(0, 0, hop(f, 23, 29, .07) + hop(f, 57, 63, .10))))

    def pose(f):
        """The head keeps its eye on the tips: elevation is limited (a frog cannot look straight up), and the crest stays nearly level whatever the body does below it."""
        P = pt.at(f); tip = lambda q: (lambda k: mid(min(max(q, -1), S.f1)) * (1 - k) + np.array([.2, -13., 14.]) * k)(A.ramp(q, 112, 120)); g = tip(f - 2.5) * .5 + tip(f - 5) * .5; ph = np.radians(P['hip_rot'][0] + P['torso'][0]); r = np.array([0, -.6 * math.sin(ph), 2.5 + P['hip'][2]]); d = g - (HOME + SMALL * r); h = HOME + r
        el = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))); el = 36 * math.tanh(el / 36); az = math.radians(.6 * math.degrees(math.atan2(d[0], -d[1]))); e = math.radians(el); P['look'] = h + 30 * np.array([math.sin(az) * math.cos(e), -math.cos(az) * math.cos(e), math.sin(e)]); P['gaze'], P['gaze_w'] = h + tip(f) - (HOME + SMALL * r), 1.
        Rc = R.pyr(P['hip_rot']) @ R.pyr(P['torso']); q = Rc.T @ A.norm(P['look'] - h); w = P['look_w']; y = A.clamp(math.degrees(math.atan2(q[0], -q[1])), -78, 78) * w + P['head'][1] * (1 - w); t = A.clamp(-math.degrees(math.atan2(q[2], math.hypot(q[0], q[1]))), -50, 50) * w + P['head'][0] * (1 - w)
        level = min(np.linspace(-40, 40, 81), key=lambda r: abs((Rc @ R.pyr((t, y, r)))[2, 0])); P['head'] = np.array([P['head'][0], P['head'][1], P['head'][2] + .72 * level + 9. * (A.ramp(f, 81, 88) - A.ramp(f, 92, 96))]); return P
    # the towers meet between two frames, so that the frame of contact itself is dead sharp (the shutter opens a quarter of a frame early)
    for o in sk.ob.values():
        for fc in C._bag(o).fcurves:
            for f in (72, 96): fc.keyframe_points.insert(f - .27, fc.evaluate(f)).interpolation = 'LINEAR'
    fr = S.frog(pose); swing(fr); fr.bake(pose, S.f0, S.f1); fr.miniature(SMALL, HOME * (1 - SMALL)); seen = lambda f, b='head', p=(0, .3, 2.6): HOME + SMALL * (fr.world(b, int(min(max(f, 0), S.f1)), p) - HOME)
    # -- the camera sinks towards the water and looks up; the tilt is over (f36) before he rises, so that his head climbs in the picture ------
    S.camera(A.Track([(-14, (.30, 9.13, 7.77)), (60, (.30, 8.7, 7.45), 'io'), (158, (.30, 7.82, 7.37), 'io')]), A.Track([(-6, (0, -3.3, 9.47)), (36, (0, -3.3, 10.75), 'io'), (54, (0, -3.3, 10.75), 'lin'), (158, (0, -3.3, 10.58), 'io')]), lens=14., focus=seen, fstop=.10, shake=[(72, .3), (96, .8), (120, .3)], handheld=.2)
    if not isinstance(FL.Ripples, type): return                                                                # with a stand-in for Blender only the staging can be seen: it ends here
    # -- one black mirror, one light behind him ----------------------------------------------------------------------------------------------
    rip = FL.Ripples(S.f0, S.f1, calm=.0025); rip.thump(72, .35, center=C.PAD_POS); rip.thump(96, .9, center=C.PAD_POS)
    drool(sk, rip, 134)
    o = S.finish(ripples=rip, gain=.5)
    mist = o['fx'].get('steam')                                                                                # vapour 5 to 8 cm from the lens turned the black sticks into smoked glass: from the sniffing on it fades out in front of them. The wet air of the opening stays
    for n in mist.data.materials[0].node_tree.nodes if mist is not None and mist.type == 'MESH' else ():
        if n.type == 'MAP_RANGE' and n.inputs[0].is_linked and n.inputs[0].links[0].from_node.type == 'CAMERA':
            for i, a, b in ((1, 2., 8.), (2, 7.5, 10.5)): C.bake_curve(n.id_data, f'nodes["{n.name}"].inputs[{i}].default_value', 0, range(S.f0 - 1, S.f1 + 2), [a + (b - a) * A.ramp(f, 52, 66, 'io') for f in range(S.f0 - 1, S.f1 + 2)])
            nt = n.id_data; near = n.outputs[0].links[0].to_socket; sheet = next(q for q in nt.nodes if q.type == 'SEPXYZ' and q.inputs[0].is_linked and q.inputs[0].links[0].from_node.type == 'ATTRIBUTE').outputs['Z']      # two folded sheets had hard outlines, a feather across the pink sign (the top of sheet 4) and a tent of foil on the rim (sheet 12): a third of their density, every other sheet as it is
            def calc(op, a, b):
                q = nt.nodes.new('ShaderNodeMath'); q.operation = op
                for s, v in zip(q.inputs, (a, b)):
                    if isinstance(v, bpy.types.NodeSocket): nt.links.new(v, s)
                    else: s.default_value = v
                return q.outputs[0]
            pos = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(next(q for q in nt.nodes if q.type == 'NEW_GEOMETRY').outputs['Position'], pos.inputs[0]); high = nt.nodes.new('ShaderNodeMapRange'); high.inputs[1].default_value, high.inputs[2].default_value = 10., 10.8; nt.links.new(pos.outputs['Z'], high.inputs[0])
            for z, top, t0, t1, t2, t3 in ((30.75, high.outputs[0], 60, 68, 88, 96), (89.25, 1., 124, 132, 900, 901)):
                v = nt.nodes.new('ShaderNodeValue'); v.name = f'SOFT_{z:.0f}'; C.bake_curve(nt, f'nodes["{v.name}"].outputs[0].default_value', 0, range(S.f0 - 1, S.f1 + 2), [.7 * A.ramp(f, t0, t1, 'io') * (1 - A.ramp(f, t2, t3, 'io')) for f in range(S.f0 - 1, S.f1 + 2)])
                k = calc('LESS_THAN', calc('ABSOLUTE', calc('SUBTRACT', sheet, z), 0.), 2.); src = near.links[0].from_socket; nt.links.new(calc('MULTIPLY', src, calc('SUBTRACT', 1., calc('MULTIPLY', calc('MULTIPLY', k, top), v.outputs[0]))), near)
    for k in ('st_flash', 'BOLT.W'): st.add.pop(k, None); st.dirty.add(k)
    st.lightning(96, 1.4, side=1); st.set(KEY__W=500., BAR__W=300., KICK__W=500., KICK2__W=400., LAMP__W=200., GLINT__W=0., KIT__W=0., st_window=.9)
    for k in ('KEY', 'RIM_L', 'RIM_R'):                                                                        # the mirror shows the city, not my lamps
        q = st.lights[k].light_linking.receiver_collection; q.objects.link(ram.broth); q.collection_objects[-1].light_linking.link_state = 'EXCLUDE'

    def lamp(name, pos, aim, watts, color, size=6.):
        o = st._light(name, 'DISK', True); o.data.size = size; o.data.color = color; o.data.energy = watts; o.matrix_world = Matrix(C.look_at(pos, aim).tolist()); st._link(o, [x for x in fr.coll.all_objects if x.type == 'MESH']); return o
    lamp('HE_TEAL', (-9., -13., 15.), (0, -3.3, 9.), 2600., (.10, .85, .80)); lamp('HE_MAG', (9., -12., 14.), (0, -3.3, 9.), 2000., (1., .12, .45)); lamp('HE_WARM', (5., 10., 8.6), (0, -3.3, 9.), 700., (1., .42, .16))      # only he sees these: a wet edge on either side, a breath of the kitchen on his back
    for name, x, color in (('HE_STICK_MAG', 16., (1., .12, .45)), ('HE_STICK_TEAL', -14., (.10, .85, .80))):   # the enemy's entrance: black lacquer in front of black window bars. From the loom to the sniffing a hairline of the neon runs down either edge; it stands where only the edge can mirror it. The clacks stay black
        q = st._light(name, 'ELLIPSE', True); st._link(q, list(sk.ob.values())); q.data.size, q.data.size_y, q.data.color = 6., 18., color; q.matrix_world = Matrix(C.look_at((x, -25., 28.), (0, -8., 17.)).tolist()); C.bake_curve(q.data, 'energy', 0, range(S.f0 - 1, S.f1 + 2), [1000. * A.ramp(f, 8, 16) * (1 - A.ramp(f, 50, 60)) for f in range(S.f0 - 1, S.f1 + 2)])
