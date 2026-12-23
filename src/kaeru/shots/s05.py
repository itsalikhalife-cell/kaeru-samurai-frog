"""s05 The eye (48 f). "Awake." Extreme close-up of his left eye. A closed lid in lantern light, beating with his heart (f0, 7, 13, 17). Two long shadows slide across it, one, two, and the warmth goes with them.
The lid tightens. f22 it snaps open in two frames; a flash of lightning, and in the black of his pupil hangs the neon street with two chopsticks in front of it. The pupil clamps down to a slit of night in
molten gold. f33 one small jump of the eye, up, to the tips. The brow comes down: steel."""
import math
import bpy
import numpy as np
from .. import anim as A, core as C, poses as PO, rig as R
SHOT = dict(id='s05', dur=48, mood='dread')
EVENTS = [(22, 'eye_open', {})]
MOVING = ((0, 45),)                                                                            # motion blur: the two shadows, the lid, the pupil, the jump of the eye
HOME = np.array([0, C.PAD_POS[1] + .1, C.PAD_TOP])
BEATS = [(0, 1.), (7, .6), (13, 1.), (17.5, .7), (29, .5), (37, .5), (44, .6)]                # the heart, on the frames the sound was given
R_COR = .414                                                                               # the cornea is a little ball mirror


def beat(f): return sum(a * (0. if f < q - 1 else (f - q + 1) ** 1. * math.exp(1 - (f - q + 1) / 1.) if f < q else math.exp(-(f - q) / 2.2)) for q, a in BEATS)


def build(S):
    st = S.stage(); S.ramen()
    lid = A.Track([(0, 1.), (21, 1., 'lin'), (22, .42, 'lin'), (23, -.25, 'lin'), (24, -.22, 'lin'), (31, .0, 'io')])                                          # shut on 21, half on 22, wide on 23, comes down with the pupil
    pupil = A.Track([(0, 1.5), (24, 1.5, 'lin'), (26, 1.18, 'in'), (30, .42, 'lin'), (33, .27, 'out'), (38, .36, 'io'), (47, .32, 'io')])                       # clamps down, overshoots, breathes
    eyes = A.Track([(0, (3, -2)), (33, (2, -2), 'lin'), (34, (-5, 0), 'lin'), (35, (-7.6, 1), 'out'), (38, (-7, 1), 'io')])                                      # one small jump, up, to the tips
    pt = A.PoseTrack({**PO.full('meditate'), 'pos': HOME})
    pt.move(13, 20, 'io', squint=.34).move(20, 21, 'io', squint=.20, brow=-.10).move(21, 23, 'out', squint=0., brow=-1.).move(24, 31, 'io', brow=-.15).move(35, 42, 'io', brow=.42, squint=.22)      # he is awake behind the lid; it gathers itself; after the look, steel

    def pose(f):
        P = pt.at(f); b = beat(f); P['blink'], P['pupil'] = lid(f), pupil(f); P['squint'] += .05 * b * (f < 21); P['pos'] = P['pos'] + np.array([0, 0, .0045 * b]); P['head'] = (P['head'][0] + .10 * math.sin(f * .2), P['head'][1], P['head'][2])
        P['eyes'] = np.asarray(eyes(f)) + [.25 * float(A.noise1(f * .5, 3)), .35 * float(A.noise1(f * .43, 5))]; return P
    fr = S.frog(pose); at = lambda f: fr.world('eye.L', max(0, min(47, f)), (.60, -.30, 2.98)); E = at(24)

    # -- camera: straight into the eye, creeping closer
    a, el = math.radians(16.), math.radians(3.); u = np.array([math.sin(a) * math.cos(el), -math.cos(a) * math.cos(el), math.sin(el)]); go = lambda f: A.ramp(f, -6, 52, 'io'); LENS = 88.
    eye = lambda f: E + u * A.lerp(3.35, 2.45, go(f)); tgt = lambda f: E + np.array([.0, 0, A.lerp(-.045, -.032, go(f))])

    def seen(f, x, y, D):
        """The world point, D cm away, whose mirror image stands on the cornea at (x, y) of picture f (-1..1 both ways)."""
        e, w = eye(f), A.norm(tgt(f) - eye(f)); r = A.norm(np.cross(w, [0, 0, 1.])); d = A.norm(w + 18. / LENS * (x * r + y * 1072 / 2560 * np.cross(r, w))); c = at(f); b = (c - e) @ d; q = e + d * (b - math.sqrt(max(0., b * b - (c - e) @ (c - e) + R_COR ** 2))); n = A.norm(q - c); return q + (d - 2 * (d @ n) * n) * D

    # -- the enemy, seen only in his eye: two lacquer poles hang in front of the street and come down to where he will look
    tip = {g: (lambda f, g=g: A.lerp(seen(24, -.01 + .080 * g, .19 + .03 * g, 7.), seen(47, .005 + .075 * g, .03 + .03 * g, 6.), A.ramp(f, 22, 46, 'io'))) for g in (1, -1)}; far = {g: seen(47, .12 + .085 * g, .95, 9.5) for g in (1, -1)}
    S.sticks(lambda f: dict(a=(tip[1](f), A.norm(far[1] - tip[1](f)), 0.), b=(tip[-1](f), A.norm(far[-1] - tip[-1](f)), 0.))).rescale(1.7)
    S.camera(eye, tgt, lens=LENS, focus=lambda f: at(f) + u * A.lerp(.43, .20, A.ramp(f, 21, 25, 'io')), fstop=1.2, shake=[(22, .18)])
    S.finish(fluid=False, light=False); st.apply(S); lamps(S, st, fr, E, u, seen)


def setup(S, mode):
    """Motion blur nearly doubles the price of a frame, whether something moves or not: the shutter only opens where it can be seen (elsewhere nothing travels more than 2 px of a 2560 frame while it is open)."""
    def shutter(sc, *_): sc.render.use_motion_blur = any(a <= sc.frame_current <= b for a, b in MOVING)
    bpy.app.handlers.frame_change_pre.append(shutter)


def lamps(S, st, fr, E, u, seen):
    """Warm lantern light from his left, raking over the lid; two long shadows cross it and it is gone; then only the storm window, cold, in everything that is wet, and the gold that glows by itself."""
    F = list(range(-1, S.dur + 1)); poles = list(S._sticks.ob.values()); pick = lambda *n: [o for o in fr.coll.all_objects if o.type == 'MESH' and o.name.startswith(n)]; flesh = pick('FROG_head', 'LID', 'TEAR', 'CORNEA', 'EYE', 'DEW'); wet = pick('TEAR', 'CORNEA')
    for o in pick('BROW', 'KABUTO'): o.visible_camera = False                                 # from here the helmet is only a few stray gold lines at the edge of the picture
    for o in bpy.data.objects:
        if o.name.startswith('WIN_tint'): o.hide_render = True                                 # no bottles on the window sill: in the slit of his pupil only two things may stand, the sticks
    def lamp(name, pos, aim, size, W, color, on, shape='DISK'):
        o = st._light(name, shape); L = o.data; L.color = color; L.size = size if np.isscalar(size) else size[0]
        if not np.isscalar(size): L.size_y = size[1]
        C.bake_matrix(o, [0], np.array([C.look_at(np.asarray(pos, float), np.asarray(aim, float))])); C.bake_curve(L, 'energy', 0, F, [float(W(f)) if callable(W) else W for f in F]); st._link(o, on)
        if on is not poles: c = bpy.data.collections.new('BL_' + name); [c.objects.link(q) for q in poles]; o.light_linking.blocker_collection = c; [setattr(q.light_linking, 'link_state', 'EXCLUDE') for q in c.collection_objects]      # the real poles are staged for the mirror; the shadows on the lid are staged on their own
        return o
    st.set(KEY__W=0., LAMP__W=0., GLINT__W=0., RIM_L__W=0., RIM_R__W=0., KICK__W=0., KICK2__W=0., FILL__W=0., BOUNCE__W=0., st_amb=.22, st_kitchen=.35, st_lantern=.35, st_window=1.2); st.set(f=(8, 21), st_window=13.); st.set(f=(22, 23), ease='lin', st_window=64.); st.set(f=(23, 24), ease='lin', st_window=20.); st.set(f=(24, 25), ease='lin', st_window=46.); st.set(f=(25, 29), ease='out', st_window=13.); st._link(st.lights['BOLT'], flesh); st.ob['WINDOW'].location.z -= 24.             # the neon hangs lower: at his eye level, where the pupil can hold it
    P = E + np.array([8.5, -5.2, 5.4]); cold = lambda f: A.ramp(f, 9, 21, 'io'); flash = lambda f: 0. if f < 22.5 else math.exp(-(f - 23) / 1.4) + (.7 * math.exp(-(f - 25) / 1.2) if f >= 25 else 0.); lamp('WARM', P, E, .45, lambda f: 2100. * (1 - .92 * A.ramp(f, 15, 20, 'io')), (1., .31, .075), flesh)
    lamp('SKY', E + np.array([-9., -20., 22.]), E, 14., lambda f: (120. + 520. * A.ramp(f, 1, 7, 'io') + 4080. * cold(f)) * (1 + .9 * flash(f)), (.50, .74, 1.), [o for o in flesh if o not in wet]); lamp('BROTH', E + np.array([1.5, -6., -5.5]), E, 4., 160., (1., .55, .22), flesh)
    lamp('CATCH', seen(30, -.27, .36, 9.), E, (1.6, 2.4), lambda f: 110. * cold(f) * (1 + 5. * math.exp(-abs(f - 23) / 1.2)), (.72, .88, 1.), wet, 'RECTANGLE')
    q, ax = (S._sticks.point('a', 41, .9) + S._sticks.point('b', 41, .9)) / 2, A.norm(S._sticks.axis('a', 40) + S._sticks.axis('b', 40)); ey = A.norm(E - q); e1 = A.norm(ey - ax * (ey @ ax)); e2 = np.cross(ax, e1)
    def edge(name, deg, W, color): k = ey @ ax; t = math.radians(deg); v = -k * ax + math.sqrt(1 - k * k) * (math.cos(t) * e1 + math.sin(t) * e2); lamp(name, q + v * 9., q, 8., lambda f: W * cold(f), color, poles)      # a light that runs down the lacquer as one clean line, `deg` round the pole from where the eye sees it
    edge('POLE_A', 104., 240000., (.62, .84, 1.)); edge('POLE_B', -104., 170000., (1., .34, .52)); edge('POLE_C', -42., 40000., (1., .42, .16))
    m = next(o for o in pick('EYE_L')).data.materials[0].node_tree; bs = next(n for n in m.nodes if n.type == 'BSDF_PRINCIPLED'); l = bs.inputs['Emission Strength'].links[0].from_socket; k = m.nodes.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.name = 'gold'; m.links.new(l, k.inputs[0]); m.links.new(k.outputs[0], bs.inputs['Emission Strength'])
    C.bake_curve(m, 'nodes["gold"].inputs[1].default_value', 0, F, [.24 + .32 * A.ramp(f, 24, 33, 'io') for f in F])                                  # as the pupil shuts, the gold lights up
    # the hollow under the lids falls into quiet black: the mask that darkens its colour takes its shine and its relief as well (they made wrinkled purple tissue of it, beside the eyeball, f23-38)
    t = next(q.material for q in pick('FROG_head')[0].material_slots if q.material.name.startswith('hero_skin')).node_tree; old = list(t.nodes); hollow = next(n for n in old if n.type == 'MAP_RANGE' and abs(n.inputs[1].default_value - .4595) + abs(n.inputs[2].default_value - .4535) < 1e-4).outputs[0]
    def times(sock, a, k=None): n = t.nodes.new('ShaderNodeMath'); n.operation = 'MULTIPLY' if k is None else 'MULTIPLY_ADD'; t.links.new(a, n.inputs[0]); n.inputs[1].default_value = sock.default_value if k is None else k; k is None and sock.is_linked and t.links.new(sock.links[0].from_socket, n.inputs[1]); n.inputs[2].default_value = 1.; sock is not None and t.links.new(n.outputs[0], sock); return n.outputs[0]
    keep = times(None, hollow, -.9); [times(n.inputs[i], keep) for n in old for i in dict(BSDF_PRINCIPLED=('Coat Weight', 'Specular IOR Level', 'Subsurface Weight'), BUMP=('Height',)).get(n.type, ())]
    # two long shadows, one after the other: tapered rods that nothing but the shadow rays can see
    d = A.norm(E - P); r = A.norm(np.cross(d, [0, 0, 1.])); up = np.cross(r, d); ax = A.norm(up + .34 * r); V, Q = C.revolve([(.11, -3.), (.15, 0.), (.30, 9.)], 12)[:2]
    for i, trk in enumerate((A.Track([(-1, .42), (0, .38, 'lin'), (12, -.80, 'lin'), (47, -1.6, 'lin')]), A.Track([(0, .95), (8, .80, 'lin'), (19, -.20, 'io'), (47, -.30, 'lin')]))):
        M = []
        for f in F: m = np.eye(4); m[:3, 2] = ax; m[:3, 1] = np.cross(ax, r); m[:3, 0] = np.cross(m[:3, 1], ax); m[:3, 3] = E - d * 2.4 + r * trk(f) - up * .6; M.append(m)
        o = C.mesh_obj(f'GOBO_{i}', V, Q, None, C.simple_mat('gobo', (0, 0, 0))); C.bake_matrix(o, F, np.array(M))
        for k in ('camera', 'diffuse', 'glossy', 'transmission', 'volume_scatter'): setattr(o, 'visible_' + k, False)
