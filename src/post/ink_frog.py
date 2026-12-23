"""KAERU ink department: the acting of the little ink frog on the end card (s21).

    tools/bl src/post/ink_frog.py [asset] OUT_DIR        (src/post/ink.py s21 does it by itself whenever the .blend, rig.py or this file changed)

The hero of the film sits down, turns round, gathers himself, leaps and dives: pose(f) is a pure function of the frame, solved by the same rig as every other shot. Blender renders one flat map of
body parts for each frame in which he moves (OUT_DIR/f058.png ..) and writes card.json: for each of them the projection and the matrices of his bones, so that ink.py can set eyes, lip line, headband
and ribbons on the living head with the brush. No armour, no cape: seen this small, plates and cloth turn him into an owl. What makes a frog is the haunch, the two domes and the wide mouth.
"""
import math, sys
import numpy as np

FRAMES = [*range(58, 73), *range(124, 148)]                                  # f73-123 he sits as in f72
AZ0, AZ1, AZ2, EL = 45., 26., 8., 4.                                         # how far round he is seen while he sits, leaps and dives (0 = pure profile), and from how high
LEAP, VX, VY, G = 132., 33.7, 62.3, 15.2                                     # his flight in picture px a frame, for the angle of the body: along, up, and the pull of the earth (EndCard.fly)
HOP = (58., 67., 430., 118.)                                                 # the hop in: from, to, how far, how high

io = lambda u: (lambda q: q * q * (3 - 2 * q))(min(1., max(0., u)))
def turn(axis, d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return np.array(dict(x=[[1, 0, 0], [0, c, -s], [0, s, c]], y=[[c, 0, s], [0, 1, 0], [-s, 0, c]], z=[[c, -s, 0], [s, c, 0], [0, 0, 1]])[axis])
def pyr(t): return turn('z', t[1]) @ turn('x', t[0]) @ turn('y', t[2])
def un_pyr(R): return math.degrees(math.asin(max(-1., min(1., R[2, 1])))), math.degrees(math.atan2(-R[0, 1], R[1, 1])), math.degrees(math.atan2(-R[2, 0], R[2, 2]))
def mix(a, b, u): return {k: tuple(np.asarray(a[k], float) + (np.asarray(b[k], float) - np.asarray(a[k], float)) * u) if isinstance(a[k], tuple) else a[k] + (b[k] - a[k]) * u for k in a}
def P(b, **k): return {**b, **k}


# ======================================================================================================================
#  poses. face = where the head points in the world: (pitch, + is down; yaw against the body; roll)
# ======================================================================================================================
SIT = dict(hip=(0, .26, -.60), hip_rot=(50, 0, 0), torso=(16, 0, 0), face=(2, 0, 0), footL=(1.1, .45, 0), footR=(-1.1, .45, 0), footL_rot=(0, 0, 0), footR_rot=(0, 0, 0), footL_yaw=20., footR_yaw=-20., kneeL=-50., kneeR=-50., handL_pin=(.26, -1.10, .10), handR_pin=(-.26, -1.10, .10), handL_w=1., handR_w=1.,
           handL=(.62, -.98, -.30), handR=(-.62, -.98, -.30), handL_fwd=(.2, -1, 0), handR_fwd=(-.2, -1, 0), handL_palm=(0, 0, -1), handR_palm=(0, 0, -1), handL_aim=1., handR_aim=1., fistL=0., fistR=0., wind=(0, 60, 25), pivot=1.2, brow=1., squint=.35, smile=-.7)
UP = P(SIT, hip=(0, .20, -.42), hip_rot=(42, 0, 0), torso=(12, 0, 0), footL=(.78, .16, -.14), footR=(-.78, .16, -.14), footL_rot=(22, 0, 0), footR_rot=(22, 0, 0), kneeL=-20., kneeR=-20., handL_pin=(.42, -1.00, -.03), handR_pin=(-.42, -1.00, -.03))      # the turn on the spot: in the air for a moment, limbs hanging
LOW = P(SIT, hip=(0, .46, -.70), hip_rot=(58, 0, 0), torso=(22, 0, 0), face=(10, 0, 0), footL=(1.05, .40, 0), footR=(-1.05, .40, 0), handL_pin=(.36, -.94, .10), handR_pin=(-.36, -.94, .10))      # gathered, chin low, eyes on the water
LOWER = P(LOW, hip=(0, .66, -.78), hip_rot=(62, 0, 0), torso=(28, 0, 0), face=(4, 0, 0))
PUSH = P(SIT, hip=(0, 0, 0), hip_rot=(8, 0, 0), torso=(4, 0, 0), face=(-14, 0, 0), handL_w=0., handR_w=0., handL=(.84, -.16, -.66), handR=(-.84, -.16, -.66), handL_fwd=(.1, -.1, -1), handR_fwd=(-.1, -.1, -1), handL_palm=(0, -1, 0), handR_palm=(0, -1, 0), handL_aim=.7, handR_aim=.7,
         footL=(.30, .20, -.50), footR=(-.30, .28, -.46), footL_rot=(82, 6, 0), footR_rot=(80, -6, 0), footL_yaw=0., footR_yaw=0., kneeL=0., kneeR=0.)      # stretched to the tips of his toes
KICK = P(PUSH, hip_rot=(16, 0, 0), torso=(8, 0, 0), footL=(.74, .16, .78), footR=(-.74, .20, .80), footL_rot=(40, 6, 0), footR_rot=(38, -6, 0), kneeL=-44., kneeR=-44., face=(-4, 0, 0), handL=(.84, -.60, -.02), handR=(-.84, -.60, -.02), handL_fwd=(.2, -.6, -.8), handR_fwd=(-.2, -.6, -.8))      # still pushing: the soles are on the stroke, the legs half open
FLY = P(PUSH, hip_rot=(6, 0, 0), face=(-8, 0, 0), handL=(.70, .30, -.62), handR=(-.70, .30, -.62), handL_fwd=(.1, .5, -1), handR_fwd=(-.1, .5, -1), handL_palm=(1, 0, 0), handR_palm=(-1, 0, 0))
TOP = P(FLY, face=(12, 0, 0))
DIVE = P(FLY, hip_rot=(3, 0, 0), torso=(0, 0, 0), face=(60, 0, 0), handL=(.40, -.78, 1.40), handR=(-.40, -.78, 1.40), handL_fwd=(-.12, -.12, 1), handR_fwd=(.12, -.12, 1), handL_palm=(0, -1, 0), handR_palm=(0, -1, 0), handL_aim=1., handR_aim=1., footL=(.24, .18, -.52), footR=(-.24, .24, -.49))
SWIM = P(DIVE, face=(34, 0, 0), handL=(.52, -1.10, .30), handR=(-.52, -1.10, .30), handL_fwd=(-.05, -.8, .6), handR_fwd=(.05, -.8, .6), handL_palm=(0, -.6, -.8), handR_palm=(0, -.6, -.8))      # the arms come round to the front
POUNCE = P(SIT, hip=(0, .06, -.06), hip_rot=(46, 0, 0), torso=(20, 0, 0), face=(8, 0, 0), footL=(.62, 1.22, .50), footR=(-.62, 1.22, .50), footL_rot=(84, 0, 0), footR_rot=(84, 0, 0), footL_yaw=0., footR_yaw=0., kneeL=-20., kneeR=-20., handL_w=0., handR_w=0., handL=(.44, -1.00, .74), handR=(-.44, -1.00, .74), handL_fwd=(0, -.7, .7), handR_fwd=(0, -.7, .7), handL_palm=(0, -.7, -.7), handR_palm=(0, -.7, -.7))
REACH = P(POUNCE, hip=(0, .10, -.26), hip_rot=(54, 0, 0), torso=(22, 0, 0), face=(14, 0, 0), footL=(.92, .98, .42), footR=(-.92, .98, .42), footL_rot=(56, 0, 0), footR_rot=(56, 0, 0), handL=(.40, -1.16, .34), handR=(-.40, -1.16, .34), handL_fwd=(0, -1, .1), handR_fwd=(0, -1, .1), handL_palm=(0, -.2, -1), handR_palm=(0, -.2, -1))
KEYS_IN = [(57., P(FLY, face=(-4, 0, 0))), (61., P(FLY, face=(-4, 0, 0))), (64., POUNCE), (66.2, REACH), (67., P(LOW, hip=(0, .42, -.74), face=(12, 0, 0))), (68., P(LOW, hip=(0, .42, -.74), face=(12, 0, 0))), (70.2, P(SIT, hip=(0, .24, -.56), face=(-2, 0, 0))), (72., SIT), (123., SIT)]
KEYS = [(124.4, SIT), (126.2, UP), (127.2, UP), (128.4, LOW), (131.3, LOWER), (132., KICK), (133., PUSH), (134.4, FLY), (136.4, FLY), (138., TOP), (139.6, SWIM), (141.6, DIVE), (148., DIVE)]


def path_angle(f): t = min(max(f - LEAP - 1., 0.), 12.); return math.degrees(math.atan2((VY - G * t) * math.cos(math.radians(AZ1)), VX))
def pose(f):
    K = KEYS if f >= 123. else KEYS_IN; q = min(max(f, K[0][0]), K[-1][0]); i = max(j for j in range(len(K) - 1) if K[j][0] <= q); p = mix(K[i][1], K[i + 1][1], io((q - K[i][0]) / (K[i + 1][0] - K[i][0]))); face = p.pop('face')
    full = -(180 - AZ0 - AZ1); yaw = full * io((f - 125.) / 3.3) - (AZ1 - AZ2) * io((f - 135.) / 6.); look = max(-42., min(42., full * (io((f - 124.2) / 2.8) - io((f - 125.) / 3.3)))); c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))      # the head turns first, the body follows
    for k in ('handL_pin', 'handR_pin'): x, y, z = p[k]; p[k] = (c * x - s * y, s * x + c * y, z)
    if f >= 123.: pitch = (90. - path_angle(f)) * io((f - 131.) / 2.)
    else: u = min(max((f - HOP[0]) / (HOP[1] - HOP[0]), 0.), 1.); pitch = (90. - math.degrees(math.atan2(4 * HOP[3] * (1 - 2 * u) * math.cos(math.radians(AZ0)), HOP[2]))) * (1 - io((f - 61.) / 4.6))
    # he sits on a line, not on a floor: the limbs nearer to us are held a little lower or higher in space, so that all of them meet the stroke in the picture
    near, far = ('R', 'L') if f < 126.7 else ('L', 'R')
    if 66.9 <= f < 131.7:
        for k, dz in ((f'hand{near}_pin', .06), (f'hand{far}_pin', -.07), (f'foot{near}', -.36 if f < 126 else -.34)): x, y, z = p[k]; p[k] = (x, y, z + dz)
    p['head'] = un_pyr((pyr(p['hip_rot']) @ pyr(p['torso'])).T @ turn('x', pitch).T @ pyr((face[0], face[1] + look, face[2]))); p['rot'] = (pitch, yaw, 0.); return p
def haunch(f):
    """How much thicker than on the model thigh and shin are drawn: (across, along)."""
    w = 1 - io((f - 131.2) / .8) if f >= 123. else io((f - 61.) / 4.); return dict(thigh=(1.35 + .45 * w, 1. + .2 * w), shin=(1.12 + .16 * w, 1.))
def scabbard(f):
    """Direction of the scabbard in the frame of his body: up behind the back while he sits, along the legs when he flies."""
    a, b, c = np.array([-.34, .80, .50]), np.array([.05, .80, .60]), np.array([.02, .30, -1.]); u = io((f - 125.) / 3.); v = io((f - 131.) / 2.5) if f >= 123. else 1 - io((f - 61.) / 4.); d = a + (b - a) * u; d = d / np.linalg.norm(d)
    t = math.atan2(d[2], d[1]); t += (math.atan2(c[2], c[1]) - t) * v; q = np.array([d[0] + (c[0] - d[0]) * v, math.cos(t), math.sin(t)]); return q / np.linalg.norm(q)


# ======================================================================================================================
#  the maps (inside Blender)
# ======================================================================================================================
PARTS = dict(head=(2, 2, 2), torso=(2, 0, 0), shorts=(1, 1, 1), armL=(2, 0, 2), armR=(0, 2, 2), legL=(1, 0, 0), legR=(0, 1, 0), tongue=(0, 1, 1))      # flat colours, in halves
OF = [('FROG_head', 'head'), ('LID', 'head'), ('TEAR', 'head'), ('EYE', 'head'), ('CORNEA', 'head'), ('TONGUE', 'tongue'), ('FROG_torso', 'torso'), ('ARMOR_do', 'torso'), ('COLLAR', 'torso'), ('SHORTS', 'shorts'), ('SASH_ends', None), ('SASH', 'torso'), ('FROG_arms', 'arm'), ('ARMOR_kote', 'arm'), ('FROG_legs', 'leg'), ('ARMOR_suneate', 'leg')]      # everything else stays out of the picture; under forearm and shin plates the skin has holes, so these stay in


def render(asset, out):
    import bpy, json, os
    from mathutils import Matrix
    from kaeru import core as C, rig as R
    size, lens, f0, f1 = (1800, 1500), 85., 50, 148; os.makedirs(out, exist_ok=True); C.reset(); sc = C.setup_workbench(size); sh = sc.display.shading; fr = R.FrogRig.load(asset); fr.bake(pose, f0, f1); fr.wear_helmet(False); S, A, rest, fs = fr.out['S'], fr.arm.data.bones, fr.solver.rest, list(range(fr.f0, fr.f0 + len(fr.out['M'])))
    # two liberties of the draughtsman: a scabbard that reads as one stroke, and haunches
    p0, d0 = (np.array(fr.solver.K[k], float) for k in ('saya_mouth', 'saya_dir')); d0 = d0 / np.linalg.norm(d0); q = []
    for i, f in enumerate(fs): hips = fr.out['raw'][i]['SH']['hips']; w = hips[:3, :3].T @ scabbard(f); n = np.cross(d0, w); q.append(hips @ R.mat4(p=p0) @ R.mat4(R.axis_rot(n, math.degrees(math.atan2(np.linalg.norm(n), d0 @ w)))) @ R.mat4(p=-p0) @ R.inv4(hips) @ S['saya'][i])
    S['saya'] = np.array(q)
    for b in ('thigh.L', 'thigh.R', 'shin.L', 'shin.R'): r = np.array(rest[b]); S[b] = np.array([S[b][i] @ r @ np.diag([*(lambda x, y: (x, y, x))(*haunch(f)[b[:-2]]), 1.]) @ R.inv4(r) for i, f in enumerate(fs)]); B = np.array(A[b].matrix_local); C.bake_bone(fr.arm, b, fs, R.inv4(B) @ S[b] @ B)
    cam = bpy.data.cameras.new('c'); cam.lens = lens; co = C.link(bpy.data.objects.new('c', cam)); sc.camera = co; obs = [o for o in fr.coll.all_objects if o.type == 'MESH' and not o.hide_render]; part = {o: next((p for n, p in OF if o.name.startswith(n)), None) for o in obs}
    for o in list(obs):                                                      # left and right limbs apart
        if part[o] not in ('arm', 'leg'): continue
        x = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get('co', x); g = o.vertex_groups.new(name='card_L'); g.add(np.nonzero(x[::3] > 0)[0].tolist(), 1., 'REPLACE'); t = o.copy(); fr.coll.objects.link(t); part[t] = part[o] + 'R'; part[o] += 'L'; obs.append(t)
        for ob, inv in ((o, False), (t, True)): m = ob.modifiers.new('card', 'MASK'); m.vertex_group = 'card_L'; m.invert_vertex_group = inv
    sh.light = 'FLAT'; sh.color_type = 'OBJECT'; sh.show_cavity = sh.show_shadows = False; sc.render.film_transparent = True; sc.display.render_aa = 'OFF'; im = sc.render.image_settings; im.file_format = 'PNG'; im.color_mode = 'RGBA'; im.color_depth = '8'; sc.render.use_file_extension = False
    for o in obs: o.color = (*(c / 2 for c in PARTS.get(part[o], (0, 0, 0))), 1.)
    az, el, d, t = math.radians(AZ0), math.radians(EL), 21., (0, -.2, 1.35); co.matrix_world = Matrix(C.look_at((t[0] - d * math.cos(az) * math.cos(el), t[1] - d * math.sin(az) * math.cos(el), t[2] + d * math.sin(el)), t).tolist()); bpy.context.view_layer.update(); k = lens / 36. * size[0]; proj = np.array([[k, 0, -size[0] / 2], [0, -k, -size[1] / 2], [0, 0, -1.]]) @ np.linalg.inv(np.array(co.matrix_world))[:3]
    J = dict(size=size, parts=PARTS, frames={}, P=proj.tolist(), eye_r=float(fr.solver.K['eye_r']), rest={b: np.array(rest[b]).tolist() for b in ('head', 'eye.L', 'eye.R', 'hand.L', 'hand.R', 'saya')})
    for f in FRAMES:
        for o in obs: o.hide_render = part[o] is None or (part[o] == 'legL' and 64 <= f <= 125)      # the far leg only muddles the outline of the sitting frog
        sc.frame_set(f); sc.render.filepath = os.path.join(out, f'f{f:03d}.png'); bpy.ops.render.render(write_still=True); j = fs.index(f); J['frames'][f] = {b: (fr.out['M'][j] @ S[b][j]).tolist() for b in ('head', 'chest', 'eye.L', 'eye.R', 'hand.L', 'hand.R', 'saya')}
    band = next(o for o in fr.coll.all_objects if o.name.startswith('HACHIMAKI')); V = np.array([v.co[:] for v in band.data.vertices]); a = np.degrees(np.arctan2(V[:, 0], -(V[:, 1] - .07))); J['band'] = [[g, *np.median(V[np.abs((a - g + 180) % 360 - 180) < 4], 0).tolist()] for g in range(-180, 181, 6)]      # the line of the headband round his head
    json.dump(J, open(os.path.join(out, 'card.json'), 'w')); print('[ink] end card:', len(FRAMES), 'maps of', asset)


if __name__ == '__main__' and '--' in sys.argv: a = sys.argv[sys.argv.index('--') + 1:]; render(*(a if len(a) > 1 else ['frog', a[0]]))
