"""s07 The draw (96 f). "No."
f0-4 the front foot lands, f2-9 the right hand settles on the hilt, f20 the thumb pops the guard, f27-34 he coils, f34-39 the blade slides out along the curve of its scabbard, f39-46 one arc from his
left hip across the lens and up beside his head, f52 the left hand closes on the hilt, f57-65 he breathes in, f66 "ke-ro", and then the hold. f84 (first downbeat of the fight) he blinks. Once."""
import math, types
import bpy
import numpy as np
from .. import anim as A, core as C, fluid as FL, fx as FX, poses as PO, props, rig as R
SHOT = dict(id='s07', dur=96, mood='threat')
EVENTS = [(4, 'foot', dict(pos=(-.46, -3.76))), (20, 'tsuba', {}), (34, 'draw', dict(until=46)), (52, 'grip', {}), (66, 'kero', {})]
MOVING = ((0, 10), (17, 20), (27, 56), (66, 74), (83, 90))                                     # motion blur: the foot, the eyes, the thumb, the draw, the word, the blink

HOME = np.array([0, C.PAD_POS[1] + .1, C.PAD_TOP])
FOE = np.array([2.1, -13., 9.0])                                               # where he looks: just past the lens, on his left
FEET = dict(footL=(.52, .48, 0), footR=(-.46, -.46, 0), footL_rot=(0, 20, 0), heelL=12.)
# how he stands at the end of the shot (s08 starts from it): feet of chudan, blade upright at his right shoulder, face free
END = {**PO.full('kamae'), **FEET, 'rot': (0, 8, 0), 'hip': (0, .02, -.24), 'hip_rot': (4, -10, 0), 'torso': (6, -20, 0), 'head': (-4, 14, 0),
       'sw_pos': (-.86, -1.06, .42), 'sw_dir': (-.24, .13, .96), 'sw_edge': (-.56, -.83, .08), 'elbowR': 14., 'brow': .85, 'squint': .70, 'smile': -.35, 'pupil': .38}
REL, PULL, GLIDE = 39, .62, 6                                                  # last frame with the tip in the scabbard's mouth; how far the left hand draws the scabbard back (cm); frames it takes to glide home
K = 66                                                                         # "ke-ro"
SIGN = (-118., 133.5, 72.8)                                                     # the green exit sign of the kitchen


def saya_back(b):
    """The scabbard b cm back along its own curve, in scabbard space (as in props.arc_draw)."""
    S0 = np.eye(4); S0[2, 3] = props.SAYA_Z; return np.linalg.inv(S0) @ np.linalg.inv(props.sheath_pose(np.eye(4), 0.)) @ props.sheath_pose(np.eye(4), -b / props.KL) @ S0


def rigged(frog):
    """The hero sword with a true draw, and a left hand that stays on the scabbard while it glides home (channel `back`)."""
    props.arc_draw(frog, pull=PULL, home_in=GLIDE); sv = frog.solver; inner, home = sv.solve, sv.rest['saya'].copy()
    def solve(P):
        if P.get('back', 0.) <= 0: return inner(P)
        sv.rest['saya'] = home @ saya_back(P['back'])
        try: x = inner(P)
        finally: sv.rest['saya'] = home
        x['S']['saya'] = x['G']['saya'] @ R.inv4(home); return x
    sv.solve = solve; return sv


def build(S):
    st = S.stage(); S.ramen()
    iai = {**PO.full('iai'), **FEET, 'rot': (0, 8, 0), 'hip_rot': (7, 8, 0), 'torso': (12, 14, 0), 'smile': -.3, 'pupil': .66}
    pt = A.PoseTrack({**iai, 'pos': HOME, 'hip': (0, .07, -.16), 'look': FOE, 'look_w': .88, 'gaze': FOE + [-1.2, 0, 6.5], 'gaze_w': 1., 'throat': 0., 'back': 0., 'footR': (-.42, -.20, .03), 'gripR': 0., 'handR': (-.02, -1.02, -.06), 'fistR': .12, 'squint': .30})
    # he steps into it: the foot lands on f4, the weight arrives after it, the hand closes on the hilt finger by finger
    pt.move(0, 2, 'out', footR=(-.45, -.36, .10)).move(2, 4, 'in', footR=(-.46, -.46, 0.)).move(0, 5, 'in', hip=(0, .03, -.29)).move(5, 13, 'back_out', hip=(0, .04, -.25)).move(2, 8, 'io', gripR=1.).move(7, 14, 'io', torso=(14, 16, 0))
    pt.move(8, 10, 'io', gaze=FOE).move(9, 15, 'io', squint=.42)                                                                                           # the eyes come down from the sticks to the one who holds them
    pt.move(18, 20, 'out3', draw=.075).move(18.5, 21, 'out', squint=.62).move(17, 20, 'out', torso=(14.8, 17, 0)).move(19, 25, 'out', pupil=.46)          # koiguchi: the guard pops, lids and pupil answer
    pt.move(26, 34, 'io', hip=(0, .10, -.34), hip_rot=(8, 13, 0), torso=(17, 26, 0), squint=.72)                                                              # coil
    pt.move(34, 39, 'in', draw=.90).move(33, 39, 'io', hip_rot=(9, 17, 0), hip=(0, -.10, -.33), torso=(22, 36, 0))                                             # the hips pull, the left hand draws the scabbard back
    pt.move(38.5, 45.5, 'io', hip_rot=(4, -14, 0), hip=(0, -.02, -.25)).move(39, 46.5, 'io', torso=(4, -26, 0)).move(45.5, 49, 'out', hip=(0, .0, -.285)).move(49, 57, 'io', hip=END['hip']).move(46.5, 56, 'io', hip_rot=END['hip_rot'], torso=END['torso'])
    pt.set(REL, sw_pos=END['sw_pos'], sw_dir=END['sw_dir'], sw_edge=END['sw_edge'])
    pt.move(41, 45, 'io', gripSaya=0., handL=(.78, -.70, .02), fistL=.15).move(45, 52, 'io', gripL=1.).move(40, 46, 'io', elbowR=END['elbowR'])                # left hand: scabbard, air, hilt
    pt.move(46, 56, 'io', squint=.40, brow=.85, smile=-.35).move(44, 52, 'io', pupil=.42).move(75, 80, 'io', squint=.62).move(84, 89, 'io', squint=.70, pupil=.38)      # and in the hold only the lower lids move

    br = A.Track([(0, .5), (10, .1, 'io'), (24, .35, 'io'), (30, .1, 'io'), (34, .5, 'io'), (46, 0., 'io'), (56, 0., 'hold'), (65, 1., 'io'), (69, .55, 'out'), (74, .28, 'out'), (95, .34, 'io')])           # breath in his chest
    mouth = A.Track([(K - 1, 0.), (K, .09, 'lin'), (K + 1, .16, 'lin'), (K + 2, .15, 'lin'), (K + 3, .05, 'lin'), (K + 4, .14, 'lin'), (K + 5, .185, 'lin'), (K + 6, .15, 'lin'), (K + 7, .05, 'lin'), (K + 8, 0., 'lin')])
    sac = A.Track([(56, 0.), (64, .10, 'io'), (K, .12, 'lin'), (K + 1, .20, 'lin'), (K + 2, .26, 'lin'), (K + 3, .34, 'lin'), (K + 4, .72, 'lin'), (K + 5, .86, 'lin'), (K + 6, .70, 'lin'), (K + 7, .36, 'lin'), (K + 8, .14, 'lin'), (K + 10, 0., 'out')])
    chin = A.Track([(57, 0.), (65, 2.4, 'io'), (K + 1, 5., 'out'), (K + 3, 3.4, 'io'), (K + 5, 6., 'out'), (K + 8, -1.6, 'io'), (K + 12, 0., 'io')])      # degrees: up with each syllable, then down like a full stop
    lid = A.Track([(83, 0.), (84, .55, 'lin'), (85, 1., 'out'), (86, 1., 'hold'), (87, .62, 'lin'), (88, .22, 'lin'), (90, 0., 'out')])
    gust = A.Track([(40, 0.), (43, 1., 'out'), (47, .8, 'lin'), (57, 0., 'io')])

    ghost = types.SimpleNamespace(solver=R.Solver(chains={}, hinges={}), out=None); sv = rigged(ghost)                                                      # his skeleton without Blender: it answers questions while the pose is written

    def level(P, tilt=-1.):                                                    # whatever the body does under it, the head stays level: he never takes his eyes off them
        for _ in range(2): x = sv.solve_straight(P); v = R.ap(x['M'], x['G']['eye.L'][:3, 3]) - R.ap(x['M'], x['G']['eye.R'][:3, 3]); h = P['head']; P = {**P, 'head': (h[0], h[1], h[2] + math.degrees(math.atan2(v[2], math.hypot(v[0], v[1]))) - tilt)}
        return P

    def body(f):
        P = pt.at(f); b = br(f); fl = .10 * max(0., math.sin(2 * math.pi * f / 11.)) ** 3 * (1 - A.ramp(f, 24, 31, 'io'))                                      # adrenaline: a small quick pulse in the throat until he holds his breath
        P['torso'] = (P['torso'][0] - 2.6 * b, *P['torso'][1:]); P['hip'] = (*P['hip'][:2], P['hip'][2] + .018 * b); w = A.ramp(f, 44, 52, 'io'); P['shL'] = (0, -.40 * w, .045 * b); P['shR'] = (0, 0, .045 * b); P['elbowL'] = 60. * w; P['throat'] = max(sac(f), fl); P['mouth'] = mouth(f); P['blink'] = lid(f)
        P['look'] = FOE + [0, 0, 9.6 * math.tan(math.radians(chin(f) / .88))]; g = gust(f); P['wind'] = (-52 * g, 70 * g, 26 * g); return P

    # -- the sword: inside the scabbard until REL, then one path through the air (world space, relative to HOME), then it belongs to his chest again ------------------------------------------------
    raw = lambda P: (lambda M: (M[:3, 3] - HOME, A.norm(M[:3, 2]), A.norm(M[:3, 0])))(sv.solve(P)['sword'])
    keys = [(f, *raw(body(f))) for f in (REL - 2, REL - 1, REL)]; Hz, dz, ez = raw({**body(56), 'sheathed': 0., 'draw': 0.}); b0 = sv.solve(body(REL)).get('pull', 0.)
    keys += [(40, (.50, -2.40, .88), (.45, .88, -.10), (.50, -.20, .84)), (41, (.02, -2.32, 1.16), (.94, .08, .06), (.10, -.80, .58)), (42, (-.46, -2.04, 1.46), (.46, -.87, .18), (-.86, -.36, .34)),
             (43, (-.86, -1.64, 1.68), (-.58, -.77, .27), (-.74, .20, .62)), (44, (-1.12, -1.38, 1.80), (-.78, -.17, .60), (-.48, -.42, .60)), (45, (-1.26, -1.18, 1.83), (-.58, .18, .79), (-.34, -.88, .22)),
             (46.5, Hz + [-.05, -.04, .03], dz + [-.10, .16, 0], ez), (49, Hz, dz + [.02, -.03, 0], ez), (52, Hz, dz, ez), (96, Hz, dz, ez)]
    TH, TD, TE = (A.Track([(k[0], np.asarray(k[i], float), 'spline') for k in keys]) for i in (1, 2, 3)); w = A.Track([(44, 1.), (51, 0., 'io')])

    def pose(f):
        P = body(f)
        if f > REL:
            d, e = R.ortho(TD(f), TE(f)); P.update(sheathed=0., draw=0., sw_w=w(f), sw_wpos=TH(f) + HOME, sw_wdir=d, sw_wedge=e)
            u = min(1., (f - REL) / (GLIDE + 1.)); P['back'] = b0 * (1 - u * u * (3 - 2 * u))
        return level(P)
    fr = S.frog(pose)
    if isinstance(fr, R.FrogRig): rigged(fr); fr.bake(pose, S.f0, S.f1)

    S.camera(A.Track([(0, (2.45, -9.0, 7.58)), (34, (2.4, -8.95, 7.58), 'io'), (50, (2.2, -8.8, 7.64), 'io'), (95, (1.95, -8.4, 7.70), 'io')]), A.Track([(0, (.30, -3.4, 8.98)), (34, (.30, -3.4, 8.95), 'io'), (48, (.14, -3.4, 9.50), 'io'), (95, (.10, -3.4, 9.55), 'io')]), lens=A.Track([(0, 22.), (34, 22.3, 'io'), (50, 25.5, 'io'), (95, 28., 'io')]),
             focus=lambda f: fr.world('eye.L', max(0, min(95, f)), (.60, -.68, 2.98)), fstop=.13, shake=[(42, .45)], handheld=.05)

    # -- finish ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    rip = FL.Ripples(S.f0, S.f1, calm=.006); rip.pad_hit(4, .30, at=(-.45, -.5)); S.finish(fx=False, light=False, ripples=rip)                                 # his foot makes the pad nod
    vapour = FX.steam(S.f0, S.f1, .64, wind=(-3., 7.), frog=fr, shot=S, near=(5., 9.)); FX.sword_trail(fr, 33, 50, gain=.5); [bpy.data.objects.remove(o) for o in list(bpy.data.objects) if o.name.startswith('BREATH')]
    kero_breath(fr, size=.17, reach=2.8); star(S, fr, (46, 52.5), lambda f: on_steel(fr, f, A.lerp(.04, 1., A.ramp(f, 46, 52, 'io'))), .62, 'BLADE')
    FX.glint(20, lambda f: (lambda p: p + A.norm(S.cam_M[20][:3, 3] - p) * .22)(fr.blade(int(f), .03)), size=.28, dur=8, spin=25, name='GLINT_COLLAR')                         # the collar catches the light when the guard pops
    st.apply(S); st.show('PENDANT', False); st.show('GARLAND', False); st.place('AKACHOCHIN', (13., 55, 27.), rz=80.4); steel(S, st, fr, 74); blackout(S, SIGN, (10., 7.), 60)
    for k in ('KEY', 'RIM_L'): c = st.lights[k].light_linking.receiver_collection; c.objects.link(vapour); [setattr(q.light_linking, 'link_state', 'EXCLUDE') for q in c.collection_objects]      # the two cold lamps stay off the steam: they made a violet fin of it, right beside his face (f22-40)
    st._link(st.lights['KICK'], [o for o in bpy.data.objects if o.name.startswith('EGG')], 'EXCLUDE')                                                          # the hot edge is for him, not for the egg white
    st.set(KEY__pos=(-22., -13.5, 19.), KEY__W=4200., KEY__color=(.66, .82, 1.), FILL__W=60., KICK__W=14000., EYE__W=3200., EYE__size=(9., 9.), EYE__color=(.86, .94, 1.))


def setup(S, mode):
    """Motion blur nearly doubles the price of a frame, whether something moves or not: the shutter only opens where it can be seen (elsewhere nothing travels more than 2 px of a 2560 frame while it is open)."""
    def shutter(sc, *_): sc.render.use_motion_blur = any(a <= sc.frame_current <= b for a, b in MOVING)
    bpy.app.handlers.frame_change_pre.append(shutter)


def kero_breath(fr, f=K + 4, reach=2.0, down=-.32, size=.125, dens=1.25, glow=.6, up=.9, name='KERO_BREATH'):
    """The word leaves a tiny cloud: it rolls off his lip the way he faces, past the cold steel, lifts, and is gone before he blinks. It never touches his eyes, and it keeps its own cool white: lit by the lanterns it
    would have the colour of his skin."""
    rng = np.random.default_rng(4); F = list(range(f, f + 14)); n = 9; p0 = fr.world('head', f, (-.04, -1.10, 2.12)); d = A.norm(np.asarray(fr.world('head', f, (-.04, -2.10, 2.12))) - p0 + [0, 0, down]); q = rng.normal(size=(n, 3)); q /= np.linalg.norm(q, axis=1)[:, None]; lag = np.sort(rng.uniform(0, .08, n)); far = rng.uniform(.70, 1.10, n)
    a = np.maximum((np.array(F)[:, None] - f + .6) / 24. - lag, 0); go = 1 - np.exp(-a * 6.5); sm = lambda x, u, v: (lambda t: t * t * (3 - 2 * t))(np.clip((x - u) / (v - u), 0, 1))
    cen = p0 + d * (reach * go * far)[..., None] + (q - d * (q @ d)[:, None]) * (.02 + .75 * size * go)[..., None] + np.array([0, 0, 1.]) * (up * a ** 1.7)[..., None]
    o = FX.puffs(name, F, cen, .035 + size * go * rng.uniform(.65, 1.25, n), dens * sm(a, 0, .05) * (1 - sm(a, .13, .50)), noise=4.6, lo=.38, hi=.68, soft=2.4, near=(1., 2.2), seed=2)
    nt = o.data.materials[0].node_tree; out = next(q for q in nt.nodes if q.type == 'OUTPUT_MATERIAL'); mix = out.inputs['Surface'].links[0].from_node; e = nt.nodes.new('ShaderNodeEmission'); e.inputs['Color'].default_value, e.inputs['Strength'].default_value = (.80, .91, 1., 1.), glow; nt.links.new(e.outputs[0], mix.inputs[2]); return o


def on_steel(fr, f, u):
    """The middle of the real blade, 0 at the guard, 1 at the point. (fr.blade is the straight axis of the hilt: the steel leans back from it, .14 cm at the point.)"""
    return R.ap(fr.out['sword'][int(f) - fr.f0], (-.10 * u * u - .04 * max(0., (u - .95) / .05) ** 2, 0, R.SWORD['half'] + u * R.SWORD['blade']))


def star(S, fr, span, pos, size, name, power=1.):
    """A glint that sits exactly on the steel, pulled a little towards the lens so that the blade never cuts into it."""
    def at(f): p = np.asarray(pos(f), float); return p + A.norm(S.cam_M[int(max(0, min(S.f1, round(f))))][:3, 3] - p) * .30
    return FX.glint(span, at, size=size, power=power, name='GLINT_' + name)


def steel(S, st, fr, f, W=3000.):
    """A tall soft window that only the sword sees, placed where the flat of the resting blade mirrors it into the lens: steel, not violet plastic."""
    M = np.asarray(fr.out['sword'][f - fr.f0]); P = fr.blade(f, .55); V = A.norm(P - S.cam_M[f][:3, 3]); n = A.norm(M[:3, 1]); r = V - 2 * (V @ n) * n
    o = st._light('STEEL', 'ELLIPSE'); L = o.data; L.size, L.size_y, L.energy, L.color = 13., 15., W, (.86, .94, 1.); C.bake_matrix(o, [0], np.array([C.look_at(P + r * 18. + [0, 0, 4.], P)])); st._link(o, [fr.sword]); C.bake_curve(L, 'energy', 0, [0, 53, 57, 61, 65, 95], [W, W, .75 * W, .45 * W, .33 * W, .33 * W]); return o            # it steps back when he is about to speak


def blackout(S, p, half, f):
    """The kitchen's green exit sign glows right behind the blade: hang a dark board in front of it."""
    M = S.cam_M[f]; q = M[:3, 3] + (np.asarray(p, float) - M[:3, 3]) * .97; u, v = M[:3, 0] * half[0], M[:3, 1] * half[1]; m = C.simple_mat('s07_board', (.010, .006, .004), .9)
    return C.mesh_obj('S07_BOARD', np.array([q - u - v, q + u - v, q + u + v, q - u + v]), [(0, 1, 2, 3)], None, m)
