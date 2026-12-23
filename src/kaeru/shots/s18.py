"""s18 Sheathe (168 f). The samurai ending: he lands on the front rim, rises, flicks the broth off the blade (f48), slides it home without looking (f66-96, click) and closes his eyes.
Everything important happens behind him, out of focus: f104 the frozen sticks slip apart, f120 the noodles crash back. When his eyes open again it is over.

Screen plan: long lens from the diner's side, a little below his feet. He stands side-on on the lip, right foot leading to screen left, the blade is choreographed in the picture plane (world x, z);
the red lantern hangs exactly where the ink sun of s17 stood, the sticks lean out of the right third as they did in the ink."""
import math, sys
import numpy as np
from .. import anim as A, core as C, fluid as FL, fx as FX, poses as PO, props as PR, rig as R
SHOT = dict(id='s18', dur=168, mood='victory')
EVENTS = [(6, 'land', dict(pos=(-4.1, -9.1, 8.2))), (8, 'palm', dict(pos=(-3.9, -9.3, 8.2), what='the left palm slaps the porcelain')), (48, 'flick', dict(pos=(-8.1, -9.8, 10.5))), (66, 'sheathe', dict(pos=(-4.1, -10., 9.1), until=96)), (96, 'click', dict(pos=(-4.1, -10., 9.1))),
          (104, 'slide', dict(pos=(.75, .8, 12.5), until=117)), (120, 'crash', dict(pos=(.4, .9, 6.7))), (132, 'clatter', dict(pos=(41.7, 9.5, 0.), what='the far end of the first pole slams on the counter')), (136, 'clatter', dict(pos=(44.1, 2.9, 0.), what='the second pole'))]
YAW = -38.                                                  # he stands side-on: chest to screen left
RIM = C.BOWL_RIM_R


def on_rim(deg, r=RIM): a = math.radians(deg); return np.array([r * math.cos(a), r * math.sin(a), C.BOWL_RIM_Z])


def steel(fr):
    """Hero katana and scabbard, and a sword arm that is choreographed for the lens. Extra pose channels:
      saya   (back, yaw, pitch, twist, out): what his left hand does with the scabbard in the sash: cm along its own curve, then degrees about the sash, then cm away from the hip (may be left out)
      air    1: sw_pos, sw_dir, sw_edge are read in WORLD axes, sw_pos from his chest joint
      lay    1: the back of the blade rests on the left hand at the mouth of the scabbard; lay_l cm of blade are past it, the tip points along lay_d (world).
             lay_l = KL along the scabbard is exactly the pose sheathed=1, draw=1, so the tip drops in without a jump.
      held   1: the scabbard is out of the sash, in his left hand: held_pos (its mouth), held_dir (towards its end), held_edge, held_fwd (his fingers) are read in the frame he sits in,
             the thumb lies at the guard."""
    PR.equip(fr); sv = fr.solver; straight = getattr(sv, 'solve_straight', sv.solve); home = sv.rest['saya'].copy(); S0 = np.eye(4); S0[2, 3] = PR.SAYA_Z; i0 = np.linalg.inv(PR.sheath_pose(np.eye(4), 0.))
    back = lambda b: np.linalg.inv(S0) @ i0 @ PR.sheath_pose(np.eye(4), -b / PR.KL) @ S0; o = home[:3, 3] + home[:3, 2] * .5; side = A.norm(np.cross(home[:3, 2], [0, 0, 1.]))
    orth = lambda M: np.block([[M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0), M[:3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]])

    def solve(pose):
        P = {**R.NEUTRAL, **pose}; b, yw, pt, tw, *so = P.get('saya', (0, 0, 0, 0)); T = np.eye(4); T[:3, 3] = o + side * (so[0] if so else 0.); Ti = np.eye(4); Ti[:3, 3] = -o; Q = np.eye(4); Q[:3, :3] = R.rz(yw) @ R.axis_rot(side, pt) @ R.axis_rot(home[:3, 2], tw); sv.rest['saya'] = T @ Q @ Ti @ home @ back(b)
        try:
            if P.get('held', 0.) > 0:
                x = straight({**P, 'sheathed': 0.}); w = P['held']; d, e = R.ortho(P['held_dir'], P['held_edge']); want = np.linalg.inv(orth(x['SH']['hips'])) @ R.mat4(np.stack([e, np.cross(d, e), d], 1), P['held_pos']); now = sv.rest['saya']; sv.rest['saya'] = R.mat4(R.slerp_R(orth(now)[:3, :3], want[:3, :3], w), A.lerp(now[:3, 3], want[:3, 3], w))
                Tn, Fn = R.ortho(-d, np.asarray(P['held_fwd'], float)); Pn = np.cross(Fn, Tn); Rc = orth(x['G']['chest'])[:3, :3].T; wr = np.asarray(P['held_pos'], float) + d * .16 - Pn * .13 - Fn * sv.K['palm']
                P = {**P, 'gripSaya': 0., 'handL_pin': R.ap(x['M'], wr), 'handL_w': w, 'handL_aim': w, 'handL_fwd': Rc @ Fn, 'handL_palm': Rc @ Pn, 'fistL': max(P['fistL'], w)}
            x = straight({**P, 'sheathed': 0.}); M = x['M']; W = orth(x['sword']); ch = R.ap(M, x['G']['chest'][:3, 3]); Y = orth(M @ x['G']['saya'])
            if P.get('air', 0.) > 0: d, e = R.ortho(P['sw_dir'], P['sw_edge']); w = P['air']; W = R.mat4(R.slerp_R(W[:3, :3], np.stack([e, np.cross(d, e), d], 1), w), A.lerp(W[:3, 3], ch + np.asarray(P['sw_pos'], float), w))
            if P.get('lay', 0.) > 0:
                l = min(PR.KL, max(.05, float(P['lay_l']))); p, t, e = (q[0] for q in PR.blade_frame(l)); fit = A.ramp(l, 2.0, PR.KL); d, ed = R.ortho(A.slerp_dir(P['lay_d'], Y[:3, 2], P.get('lay_in', 0.)), Y[:3, 0]); L_ = np.stack([e, np.cross(t, e), t], 1); Rw = np.stack([ed, np.cross(d, ed), d], 1) @ L_.T
                W2 = R.mat4(Rw, Y[:3, 3] + ed * .175 * (1 - fit) - Rw @ p); w = P['lay']; W = R.mat4(R.slerp_R(W[:3, :3], Rw, w), A.lerp(W[:3, 3], W2[:3, 3], w))
            if P['sheathed'] > 0: w = P['sheathed']; T2 = PR.sheath_pose(Y, float(P['draw'])); W = R.mat4(R.slerp_R(W[:3, :3], T2[:3, :3], w), A.lerp(W[:3, 3], T2[:3, 3], w))
            x = straight({**P, 'sheathed': 0., 'sw_w': 1., 'sw_wpos': W[:3, 3], 'sw_wdir': W[:3, 2], 'sw_wedge': W[:3, 0]})
        finally: sv.rest['saya'] = home
        x['S']['saya'] = x['G']['saya'] @ R.inv4(home); x['pose'] = P; return x
    sv.solve = solve; fr.bake = getattr(fr, 'bake_plain', fr.bake); return fr


def tidy(st):
    """Cheats on the set for this lens: the lantern hangs where the ink sun stood, turned so that its lettering falls on the two limbs (a blank red disc); the steel lid that shone blue
    beside it is off its hook, and the big noodle pot, a mirror for the lantern, stands further left. The left edge stays dark for the blade."""
    sun = st.place('AKACHOCHIN', (-8.1, 60., 15.7), rz=93); sun.scale = (.713, .713, .547)
    for name, lo, hi, by in (('KIT_steel', (-27., 59.6, 11.6), (-17.8, 61.1, 20.6), (0, 0, -400)), ('KIT_steel', (-50.5, 67.5, -4.1), (-17.9, 100.5, 23.1), (-17, 0, 0)), ('KITGLOW_glow', (-50.5, 67.5, -12.), (-17.9, 100.5, 23.1), (-17, 0, 0))):
        me = st.ob[name].data; v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); m = ((v > lo) & (v < hi)).all(1); v[m] += by; me.vertices.foreach_set('co', v.ravel()); me.update()
    o = st.ob['POT_STEAM_0']; o.location.x -= 17


def gold(st):
    """Broth is gold, not orange and never lilac: the lamps behind it burn yellower, and the cold window light, which mixes with the pink of the lantern, does not touch the eruption."""
    import bpy
    q = st.lights['RIM_L'].light_linking.receiver_collection; [q.objects.link(o) for o in bpy.data.objects if 'crash' in o.name.lower() and o.name not in q.objects]
    for k in q.collection_objects: k.light_linking.link_state = 'EXCLUDE'
    st.set(LAMP__color=(1., .77, .45), KICK__color=(1., .67, .34), KICK2__color=(1., .71, .38))


def dark(st, fr):
    """The empty scabbard does not mirror the kicker: a second bright blade behind his back spoils the sheathing."""
    q = st.lights['KICK'].light_linking.receiver_collection; q.objects.link(fr.gear[1])
    for k in q.collection_objects: k.light_linking.link_state = 'EXCLUDE'


def gap(S, fr):
    """Between his eyes, under the headband, lantern and steam shone through like a third eye (f35-167). Something quiet stands behind the gap, dark as his skin in the shade; seen from the lens it never rises above the band, however deep he bows."""
    V, K = FX._icosphere(3); o = C.mesh_obj('GAP', np.asarray(V) * (.42, .10, .30), K, None, C.simple_mat('gap', (.012, .028, .007), .95)); F = list(range(S.f0 - 1, S.f1 + 2)); M = []
    for f in F:
        f = max(S.f0, min(S.f1, f)); p, *q = (np.asarray(fr.world('head', f, x), float) for x in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))); H = np.eye(4); H[:3, 3] = p; H[:3, :3] = np.stack([x - p for x in q], 1); e = np.linalg.inv(H) @ [*np.asarray(S.cam_M[f])[:3, 3], 1.]
        top = 3.46 + (3.46 - e[2]) * (.07 + .54) / (-.54 - e[1]) - .04; M.append(H @ R.mat4(np.eye(3), (0, .02, min(3.42, max(2.80, top)) - .30)))      # the line of sight over the upper edge of the band (y -.54, z 3.46)
    C.bake_matrix(o, F, np.array(M))


def edge(S, sk):
    """Black lacquer on black: a thin warm line down the left stick alone, so that its cut is seen to slip as well. It comes with the star that runs along the cut and is gone with the crash."""
    import bpy
    p, u = np.asarray(sk.point('b', 100, CUT['s'] * sk.scale), float), A.norm(sk.axis('b', 100)); v = A.norm(np.asarray(S.cam_M[108])[:3, 3] - p); l = A.norm(np.cross(v, u)); l = l if l[0] < 0 else -l; v = np.cross(l, u) * (1 if np.cross(l, u) @ v > 0 else -1); a = math.radians(120.); d = v * math.cos(a) + l * math.sin(a)      # 120: mirrored where the round flank turns 60 degrees away from the lens
    L = bpy.data.lights.new('EDGE', 'AREA'); L.shape = 'RECTANGLE'; L.size, L.size_y = 8., 16.; L.color = (1., .68, .34); o = C.link(bpy.data.objects.new('EDGE', L)); o.visible_camera = o.visible_diffuse = o.visible_transmission = False
    C.bake_matrix(o, [S.f0], np.array([R.mat4(np.stack([np.cross(u, d), u, d], 1), p + d * 15.)])); q = bpy.data.collections.new('LL_EDGE'); [q.objects.link(sk.half[f'b_{x}']) for x in ('lo', 'hi')]; o.light_linking.receiver_collection = q
    F = list(range(S.f0 - 1, S.f1 + 2)); C.bake_curve(L, 'energy', 0, F, [3400. * A.ramp(f, 101, 106) * (1 - A.ramp(f, 114, 119)) for f in F])


def enemy(f):
    """The pair, frozen: tips over the nest, leaning to the upper right as in the ink; the faintest sway of a hand that has not understood yet."""
    t = np.array([-.75, 1.2, 9.25 + .04 * math.sin(min(f, 96) * .05)]); lean = lambda a, y: (math.sin(math.radians(a)), y, math.cos(math.radians(a)))
    return dict(b=(t - [.42, 0, 0], lean(16., -.16), 0.), a=(t + [.42, .1, 0], lean(30., -.10), 0.))


# one plane through both sticks: it rises to the right, a third down from the top of the picture, where the ink stroke crossed them; and it leans back, so that the upper halves glide away from us
# and their pale cut faces open to the lens
CUT = dict(s=3.6, normal=(-math.sin(math.radians(24)), .45, math.cos(math.radians(24))))
PALM = (1.1, -.22, .10)                                      # where the left palm lands on the lip: degrees along it, cm across, cm above


def quiet(ob, i, keys):
    """One speck of dust hangs nearer to the lens than he does and wandered over his eye (f30: like a tear) and his breastplate. Its strength follows a curve, every other speck stays exactly as it was."""
    import os, struct, zlib
    m = ob.modifiers['Cache']; p = m.filepath; q = f'{p[:-4]}_q{i}_{zlib.crc32(repr(keys).encode()):08x}.pc2'
    if not os.path.exists(q):
        h = open(p, 'rb').read(32); n = struct.unpack('<i', h[16:20])[0]; a = np.fromfile(p, '<f4', offset=32).reshape(-1, n, 3); f, k = zip(*keys); v = n // 2 + 6 * i
        a[:, v:v + 6, 0] *= np.interp(np.arange(len(a)) + m.frame_start, f, k).astype('<f4')[:, None]
        with open(f'{q}.{os.getpid()}', 'wb') as w: w.write(h); a.tofile(w)
        os.replace(f'{q}.{os.getpid()}', q)
    m.filepath = q


def build(S):
    st = S.stage(); ram = S.ramen(); at = -114.; home = on_rim(at); fR, fL = on_rim(at - 3.0, RIM - .30), on_rim(at + 2.9, RIM - .36); cl = lambda f: max(S.f0, min(S.f1, f)); FL.PREFIX = S.id; fr = steel(S.frog(None))
    base = {**PO.full('stand'), 'pos': home, 'rot': (0, YAW, 0), 'hip': (0, .04, -.06), 'hip_rot': (12, 0, 0), 'torso': (10, 4, 0), 'head': (4, 12, 0), 'footL': (.40, .20, .05), 'footR': (-.40, -.12, .02), 'footL_rot': (38, 0, 0), 'footR_rot': (34, 0, 0),
            'footL_pin': fL, 'footR_pin': fR, 'footL_yaw': -34., 'footR_yaw': -34., 'handL': (.98, -.30, .34), 'sheathed': 0., 'gripR': 1., 'air': 1., 'sw_pos': (-1.10, -.62, -.30), 'sw_dir': (-.74, -.10, -.66), 'sw_edge': (-.6, 0, .7),
            'lay': 0., 'lay_l': .3, 'lay_d': (.975, -.16, .10), 'lay_in': 0., 'saya': (0., 0., 0., 0., 0.), 'blink': .80, 'brow': .5, 'squint': .15, 'throat': .05}
    pt = A.PoseTrack(base)
    # f0-6 he has been falling for a while and drops into the picture; f6 contact, the weight goes through him one joint after the other, f8 the palm slaps the porcelain
    fall = lambda f: .052 * (121. - (min(f, 6.) + 5.) ** 2); pt.move(4, 6, 'in', footL_w=1., footR_w=1., footL_rot=(0, 0, 0), footR_rot=(0, 0, 0))
    pt.move(5, 9, 'out', hip=(0, .12, -.60), hip_rot=(24, 0, 0)).move(9, 16, 'io', hip=(0, .12, -.53)).move(6, 10, 'out', torso=(25, 6, 0)).move(10, 17, 'io', torso=(20, 6, 0)).move(6, 12, 'out', head=(6, 14, 0)).move(12, 20, 'io', head=(0, 14, 0)).move(5, 7, 'out', squash=.90).move(7, 14, 'back_out', squash=1.)
    pt.move(5, 9, 'out', sw_pos=(-1.22, -.40, -.16), sw_dir=(-.96, .02, -.10), sw_edge=(-.1, 0, .9)).move(9, 18, 'io', sw_pos=(-1.24, -.36, .02), sw_dir=(-.95, .06, .20), sw_edge=(.2, 0, .9)).move(4, 8, 'out', handL=(.56, -.52, -.46)).move(5, 8, 'out', blink=1.)
    x = fr.solver.solve(pt.at(11)); Rw = x['M'][:3, :3] @ x['G']['chest'][:3, :3]; Rw = Rw / np.linalg.norm(Rw, axis=0); pr = on_rim(at + PALM[0], RIM + PALM[1]) + [0, 0, PALM[2]]; out = A.norm(on_rim(at + PALM[0]) * [1, 1, 0])
    pt.set(0, handL_pin=pr, handL_fwd=Rw.T @ (out + [0, 0, -.12]), handL_palm=Rw.T @ np.array([0, 0, -1.])).move(5, 8, 'out', handL_w=1., handL_aim=1., fistL=.05).move(21, 27, 'io', handL_w=0., fistL=.35).move(25, 32, 'io', handL_aim=0.)
    pt.move(4, 8, 'out', kneeL=-32.).move(22, 36, 'io', kneeL=0.)                                        # the left knee kneels on the lip, exactly
    # f18-43 he rises: hips, chest, neck, lids, one after the other, and the blade rises with him in one long arc; the left hand goes home to the scabbard
    pt.move(16, 19, 'io', hip=(0, .12, -.56)).move(19, 41, 'io3', hip=(0, .04, -.10), hip_rot=(3, 0, 0)).move(21, 44, 'io3', torso=(1, 6, 0)).move(25, 48, 'io', head=(2, 14, 0)).move(21, 41, 'io', handL=(.60, -.55, -.42)).move(30, 42, 'io', gripSaya=1.).move(33, 43, 'io', blink=.30, squint=.10)
    pt.move(20, 42, 'io', sw_pos=(-1.36, -.46, .34), sw_dir=(-.50, .02, .87), sw_edge=(.87, 0, .50))
    # f42-49 chiburi: a breath of wind-up, the snap, a dead stop with the last of it ringing in the steel
    pt.move(42, 46, 'io', sw_pos=(-1.30, -.34, .52), sw_dir=(-.10, .22, .97), sw_edge=(1, 0, .1), torso=(-1, 13, 0)).move(46, 48.6, 'in', sw_pos=(-1.28, -.53, -.33), sw_dir=(-.92, -.14, -.36), sw_edge=(-.34, 0, .93)).move(45.6, 49.4, 'out', torso=(4, -9, 0)).move(49.4, 53, 'io', torso=(3, -5, 0)).move(46.4, 49.6, 'out', hip=(0, .05, -.15)).move(50, 58, 'io', hip=(0, .04, -.10))
    # f53-66 the point comes round in front of him, the back of the blade is laid on the left hand and drawn along it until the tip finds the mouth
    pt.move(50, 58, 'io', saya=(-.52, 4., 3., 0., 0.)).move(53, 56.5, 'in', sw_pos=(-.82, -.93, -.38), sw_dir=(-.16, -.95, .26), sw_edge=(.2, .25, .95)).move(56.5, 60, 'out', sw_dir=(.975, -.16, .10)).move(55.5, 60, 'io', lay=1.).key(59.5, 'lin', lay_l=.35).key(66, 'io', lay_l=PR.KL).move(59.5, 66, 'io', lay_in=1.).move(59, 66, 'io', saya=(1.2, 16., 0., 0., .18)).move(57, 66, 'io', torso=(8, 30, 0), shR=(0, -.42, 0)).set(66, sheathed=1., draw=1., lay=0.)
    # f66-96 home: the tip rests a moment, one long even slide, a finger's breadth is left; the lids sink with the blade and close with the click
    # the right shoulder stays forward: drawn back, the arm would have to reach straight through the chest to the hilt. It gives a little while he pushes (so the elbow glides out instead of popping), then settles
    pt.move(75, 87, 'io', shR=(-.12, -.37, -.02)).move(87, 96, 'io', shR=(.05, -.42, -.06)).move(70, 87, 'io', elbowR=60.)
    pt.move(68, 90, 'io', draw=.10).move(67, 91, 'io', saya=(0., 4., 0., 0., 0.), torso=(3, 6, 0)).move(93, 96, 'in', draw=0.).move(70, 92, 'io', blink=.62).move(92.5, 96, 'in', blink=1.).move(84, 95, 'io', hip=(0, .05, -.13)).move(96, 100, 'out', torso=(4, 6, 0), head=(4, 14, 0))
    # it is over when he opens his eyes
    pt.move(140, 152, 'io', blink=.34).move(154, 163, 'io', smile=.22)
    ring = lambda f: math.exp(-(f - 48.6) / 1.6) * math.sin((f - 48.6) * 2.35) if f > 48.6 else 0.
    def life(f):
        br = math.sin(f * 2 * math.pi / 46 + 1.2); pant = A.ramp(f, 9, 12) * (1 - A.ramp(f, 24, 34)); hv = pant * math.sin((f - 9) * 2 * math.pi / 12.5); calm = A.ramp(f, 100, 112); gust = A.pulse(f, 121, 2., 15); jolt = A.pulse(f, 120.6, .8, 3.5)
        return dict(pos=(0, 0, fall(f) + .022 * jolt), torso=(-2.6 * hv - .7 * br * (1 - pant) - 1.3 * gust, 0, 0), head=(1.6 * hv + .5 * br - .6 * gust, 0, 0), shL=(0, 0, .035 * hv + .012 * br), shR=(0, 0, .035 * hv + .012 * br), throat=.22 * max(0, hv) + .10 * (.5 + .5 * br) * calm, sw_dir=(0, .02 * ring(f), .13 * ring(f)), wind=(-6 - 46 * gust, 8 - 170 * gust, 18 + 60 * gust))
    def lip(f, P):                                          # sash and ribbon ends lie on the porcelain instead of passing through it
        a = np.zeros_like(P); r = np.hypot(P[:, 0], P[:, 1]); on = np.abs(r - RIM) < .42; a[:, 2] = np.where(on, 5200. * np.clip(C.BOWL_RIM_Z + .05 - P[:, 2], 0, .25), 0); return a
    pt.layer(life); fr.bake(pt, S.f0, S.f1, wind=lip); fr.wet(.8)
    # the enemy, exactly as the ink left it: a V that leans to the upper right, the noodles in its fork
    sk = S.sticks(enemy); sk.rescale(1.6); sk.cut(60, **CUT); sk.bake_pieces(104, S.f1 + 1, **DROP); cutp = (sk.point('a', 100, CUT['s']) + sk.point('b', 100, CUT['s'])) / 2; print('[s18] impacts', [(a, b, round(c), np.round(p, 1).tolist(), w) for a, b, c, p, w in sk.impacts][:14])
    # one slow push that never stops; focus: the enemy (the picture the ink left behind) -> him -> the slip, just enough to read it -> home to his face before the broth goes up
    LENS = 73.8; D = A.Track([(0, 24.), (96, 19.8, 'io'), (120, 19.3, 'io'), (167, 17.8, 'io')]); eye = lambda f: np.array([-3.2, home[1] - D(f), 8.35]); tz = A.Track([(0, 10.25), (97, 10.22, 'io'), (112, 10.38, 'io'), (124, 10.36), (150, 10.32, 'io')]); w = A.Track([(0, 1.), (2, 1.), (6, 0., 'io'), (97, 0.), (104, 1., 'io'), (114, 1.), (121, 0., 'io')])
    him = lambda f: fr.world('head', cl(f), (0, -.7, 2.6)) if f > 5 else np.array([home[0], home[1] - .5, 11.])
    S.camera(eye, lambda f: np.array([-3.1, home[1], tz(f)]), lens=LENS, focus=lambda f: A.lerp(him(f), cutp, w(f)), fstop=A.Track([(0, .16), (2, .16), (6, .085, 'io'), (97, .085), (104, .16, 'io'), (115, .16), (121, .34, 'io'), (134, .34), (148, .16, 'io')]), shake=[(6, .25), (121, .5)], handheld=.12)
    if S.mode != 'num': tidy(st)
    if S.mode in ('num', 'raw') or '--raw' in sys.argv: S.finished = True; return                        # bare animation
    rip = FL.Ripples(S.f0, S.f1, calm=.006); hang = FL.NoodleLift('hang', sk, S.f0, S.f1, start='hang', n=42, radius=.085, s0=.7, width=2.15, layers=3, length=(9., 11.5), floor=ram.noodles).release(114.5).solve(); hang.bake(ripples=rip, coat=0); print('[s18] noodles hit', hang.hit)
    FL.spatter('land', 6, [fr.world(b, 6) - [0, 0, .1] for b in ('toes.L', 'toes.R', 'foot.L', 'foot.R')], ripples=rip); run = FL.drips('runoff', 2, S.f1, FL.body_source(fr), flow=1., rate=.35, size=.055, decay=.32, kick=1.4, ripples=rip); [C.bake_visible(o, [S.f0 - 1, 2], [False, True]) for o in run.objs]; FL.fling('flick', 46.2, 49.6, fr.blade, n=260, size=.046, throw=.22, along=(.25, 1.), mat=FL.liquid_mat('s18_flick', tint=(.99, .86, .52), density=2.2, body=.2), ripples=rip)
    FL.splash('crash', 120, (.7, -1.), kind='crown', power=3.6, radius=2.3, spread=1.15, ripples=rip); FL.splash('crash_ropes', 120, (.9, -.8), kind='collapse', crown=False, power=2.6, radius=1.9, seed=11); rip.solve(); rip.bake(ram)
    S.crisp(6, 96)                                          # the two hard contacts: the landing and the click
    S.finish(fluid=False, fx=False, light=S.mode != 'check')
    if S.mode == 'check': return
    # the steam of the dressing, but it parts along the line from the lens to the cut until the crash: no veil may hang in front of the slip
    part = lambda u: (lambda f, p=A.lerp(cutp, eye(108), u): (*p, max(.02, 2.4 * (1 - A.ramp(f, 116.5, 121)))))
    FX.dress(S, only={'trail'}); FX.glint((96, 103), fr.blade(96, 0.), size=.65, name='CLICK')      # the star is born with the click, not three frames before it
    FX.steam(S.f0, S.f1, .5, style='blast', gusts=[(120, (.5, .5, C.BROTH_Z), 2.2)], frog=fr, shot=S, avoid=[part(u) for u in (0., .09, .18, .27)])
    quiet(FX.embers(S.f0, S.f1, 60, ((-10., -14., 8.), (-1.6, 2., 17.)), name='MOTES_him'), 40, ((13, 1.), (14.5, 0.), (72, 0.), (79, 1.))); FX.embers(S.f0, S.f1, 60, ((-1.6, -3., 8.), (12., 3., 17.)), seed=5, name='MOTES_enemy')      # on the side of the sticks only specks that are as far away as they are: a near one is a grey blot on the cut
    # light: a dark warm room, a strong edge, the red sun; a soft low lamp so that the lacquer and the hands read; the cut line flashes once, as it did in the ink
    st.mood(S.mood, kitchen=.42, fill=.5, rim=1.5, key=.9, st_lantern=1.25); gold(st); dark(st, fr); edge(S, sk); gap(S, fr); st.set(BOUNCE__pos=(-6.8, -16.5, 7.0), BOUNCE__aim=(-4.2, -9.4, 9.4), BOUNCE__size=(5., 5.), BOUNCE__color=(1., .78, .56), BOUNCE__W=90.)
    PR.blade_glint(fr, eye, 58, 65); c0, c1 = (sk.point(k, 100, s_) for k, s_ in zip('ba', [sk.plane[k][0] * sk.scale for k in 'ba'])); d = A.norm(c1 - c0); FX.glint((101, 108), lambda f: A.lerp(c0 - d * .7, c1 + d * .7, A.ramp(f, 101.5, 107.5)) + [0, -.7, 0], size=.9, name='CUT_LINE')
    from .s19 import catchlight
    catchlight(S, fr, at=(-.20, -.18))                        # low in the eye: his lids are half shut


# picked from 840 simulated falls: one pole topples in sight of us (f122-131), nothing ever comes in front of him or touches the outline of his head, the far ends slam on the counter in f132 and f136
# (the bell of the score is f140), and both come to rest on the right rim with their pale cut faces to the lens
DROP = dict(slide=13.5, throw=0., topple=-.1066, hi_vel=dict(a_hi=(10.1684, 12.3019, 0.), b_hi=(17.8394, 13.3802, 0.)), hi_spin=(0., .3619, 0.), lo_vel=(3., 0., 0.), seed=7761)
