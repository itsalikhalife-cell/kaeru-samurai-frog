"""FrogRig: a numpy full-body solver baked onto a flat armature. See docs/RIG.md for the pose channels.

The frog faces -Y at yaw 0; his LEFT is +X (suffix .L). Rotation triples are (pitch, yaw, roll) in degrees:
  pitch + = lean forward / look down,  yaw + = turn to his left (+X),  roll + = tilt towards his left (+X).
Spaces: 'root' = origin on the ground under the pelvis; 'chest' = origin at the chest pivot, moving with the torso.
"""
import math
import numpy as np
from . import anim as A

SKEL = dict(                       # rest joints in root space, LEFT side (+X); the right side is mirrored
    hips=(0, .05, .95), spine=(0, .03, 1.16), chest=(0, .0, 1.38), head=(0, -.02, 1.94),
    shoulder=(.50, .02, 1.70), wrist=(1.42, -.05, 1.02), uparm=.60, loarm=.58,
    hipj=(.33, .05, .90), foot=(.50, .12, 0.), ankle_h=.14, thigh=.64, shin=.62,
    palm=.13, knuckle=.22, mid=.42, tip=.62, thumb=(.08, .12, .30),   # along the hand; thumb = (base along, base side, length)
    ball=.40, toe=.86, foot_yaw=16.,
    eye=(.60, -.30, 2.98), eye_r=.40, eye_yaw=16., jaw=(0, .15, 2.40), chin=(0, -.95, 2.30),
    throat=(0, -.52, 1.98), cheek=(.74, -.52, 2.34), mcorner=(.72, -.66, 2.44),
    sode=(.56, .02, 1.84), waist=(0, .03, 1.02), waist_r=(.52, .44),
    saya_mouth=(.46, -.42, 1.02), saya_dir=(.30, .92, -.26), saya_edge=(.05, .25, .97))
SWORD = dict(blade=2.45, tsuka=.86, half=.43, gripR=.17, gripL=-.23)    # KATANA object: origin = middle of the handle, +Z to the tip, +X = cutting edge
CHAINS = dict(                     # secondary ribbons: parent bone, root point, rest direction, segments, segment length
    tailA=dict(parent='head', root=(.10, .80, 2.62), dir=(.35, .85, -.25), n=8, seg=.20),
    tailB=dict(parent='head', root=(-.06, .80, 2.60), dir=(-.15, .9, -.4), n=8, seg=.17),
    sashA=dict(parent='hips', root=(-.40, -.36, 1.00), dir=(-.1, -.25, -.95), n=4, seg=.15),
    sashB=dict(parent='hips', root=(-.48, -.28, 1.00), dir=(-.3, -.1, -.95), n=4, seg=.13))
HINGES = {                         # armour plates: parent, pivot, outward direction, gain on limb motion, max angle
    'sode.L': dict(parent='chest', p=(.60, .02, 1.86), out=(1, 0, 0)), 'sode.R': dict(parent='chest', p=(-.60, .02, 1.86), out=(-1, 0, 0)),
    'skirt.F': dict(parent='hips', p=(0, -.44, 1.02), out=(0, -1, 0)), 'skirt.B': dict(parent='hips', p=(0, .50, 1.02), out=(0, 1, 0)),
    'skirt.L': dict(parent='hips', p=(.52, .03, 1.02), out=(1, 0, 0)), 'skirt.R': dict(parent='hips', p=(-.52, .03, 1.02), out=(-1, 0, 0))}

NEUTRAL = dict(                    # every numeric channel and its default
    pos=(0, 0, 0), rot=(0, 0, 0), pivot=0., squash=1.,
    hip=(0, 0, 0), hip_rot=(0, 0, 0), torso=(0, 0, 0), head=(0, 0, 0), look=(0, -50, 3), look_w=0.,
    footL=(.50, .12, 0), footR=(-.50, .12, 0), footL_rot=(0, 0, 0), footR_rot=(0, 0, 0), heelL=0., heelR=0., toeL=0., toeR=0., kneeL=0., kneeR=0.,
    footL_pin=(0, 0, 0), footR_pin=(0, 0, 0), footL_yaw=0., footR_yaw=0., footL_w=0., footR_w=0.,
    handL=(.88, -.18, -.62), handR=(-.88, -.18, -.62), handL_rot=(0, 0, 0), handR_rot=(0, 0, 0), elbowL=0., elbowR=0., fistL=.35, fistR=.35,
    handL_pin=(0, 0, 0), handR_pin=(0, 0, 0), handL_w=0., handR_w=0., shL=(0, 0, 0), shR=(0, 0, 0),
    handL_fwd=(0, -1, 0), handL_palm=(0, 0, -1), handL_aim=0., handR_fwd=(0, -1, 0), handR_palm=(0, 0, -1), handR_aim=0.,
    gripL=0., gripR=0., gripSaya=0.,
    sheathed=1., draw=0., sw_pos=(0, -.85, .05), sw_dir=(0, -.6, .8), sw_edge=(0, -.8, -.6),
    sw_w=0., sw_wpos=(0, 0, 0), sw_wdir=(0, 0, 1), sw_wedge=(0, -1, 0),
    blink=0., blinkL=0., blinkR=0., brow=0., squint=0., gaze=(0, -50, 3), gaze_w=0., eyes=(0, 0), pupil=1.,
    mouth=0., smile=0., cheeks=0., throat=0., wind=(0, 0, 0), R=None)    # R: optional 3x3 root rotation that overrides rot (for rolls about the body axis)


# ---- small linear algebra -------------------------------------------------------------------------------------------------
def rx(d): c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(d): c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(d): c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def pyr(t): return rz(t[1]) @ rx(t[0]) @ ry(t[2])


def axis_rot(ax, deg):
    x, y, z = A.norm(ax); c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s], [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def mat4(R=None, p=(0, 0, 0)): M = np.eye(4); M[:3, :3] = np.eye(3) if R is None else R; M[:3, 3] = p; return M
def inv4(M): return np.linalg.inv(M)
def ap(M, p): return M[:3, :3] @ np.asarray(p, float) + M[:3, 3]
def ortho(d, e): d = A.norm(d); e = np.asarray(e, float); e = e - d * (e @ d); return d, (A.norm(e) if np.linalg.norm(e) > 1e-6 else A.norm(np.cross(d, [.3, .5, .8])))


def mat_quat(R):
    t = np.trace(R)
    if t > 0: s = math.sqrt(t + 1) * 2; q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3; s = math.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
        q = [0, 0, 0, 0]; q[0] = (R[k, j] - R[j, k]) / s; q[i + 1] = s / 4; q[j + 1] = (R[j, i] + R[i, j]) / s; q[k + 1] = (R[k, i] + R[i, k]) / s
    return np.array(q) / np.linalg.norm(q)


def quat_mat(q):
    w, x, y, z = q; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def slerp_R(Ra, Rb, u):
    if u <= 0: return Ra
    if u >= 1: return Rb
    a, b = mat_quat(Ra), mat_quat(Rb); d = a @ b
    if d < 0: b, d = -b, -d
    if d > .9995: q = a + (b - a) * u
    else: t = math.acos(d); q = (math.sin((1 - u) * t) * a + math.sin(u * t) * b) / math.sin(t)
    return quat_mat(q / np.linalg.norm(q))


def seg_frame(a, b, n):
    """Frame at a, +Y towards b, +Z towards the bend direction n."""
    y = A.norm(np.asarray(b, float) - a); z = np.asarray(n, float) - y * (np.asarray(n, float) @ y); z = A.norm(z) if np.linalg.norm(z) > 1e-6 else A.norm(np.cross([1, 0, 0], y))
    return mat4(np.stack([np.cross(y, z), y, z], 1), a)


def ik2(S, W, a, b, pole, max_stretch):
    """Two-bone IK. Returns elbow, wrist, stretch factor, bend direction."""
    v = W - S; L = np.linalg.norm(v); d = v / (L + 1e-9); k = 1.
    if L > (a + b) * .995: k = min(L / ((a + b) * .995), max_stretch);
    A_, B_ = a * k, b * k; L = min(L, (A_ + B_) * .9995); L = max(L, abs(A_ - B_) + 1e-3); n = pole - d * (pole @ d); n = A.norm(n) if np.linalg.norm(n) > 1e-6 else A.norm(np.cross(d, [0, 0, 1]))
    c = (A_ * A_ + L * L - B_ * B_) / (2 * A_ * L); s = math.sqrt(max(0., 1 - c * c)); return S + d * (A_ * c) + n * (A_ * s), S + d * L, k, n


SIDES = (('L', 1.), ('R', -1.))
ARM_POLE = (.50, .60, -.62)       # elbows point down, back and out
LEG_POLE = (.62, -.80, .15)        # knees point forward and out, frog style
def mir(p, s): return np.array([p[0] * s, p[1], p[2]], float)


def lid(a, b):
    """One lid from the common and the single blink. Closing: the stronger one wins. Opening wider than rest (below 0, limit -.25): the two add up, and any closing beyond .2 overrides them; continuous everywhere."""
    p = max(a, b, 0.); return A.clamp(p + max(-.25, min(a, 0.) + min(b, 0.)) * max(0., 1. - 5. * p), -.25, 1.)


class Solver:
    """pose dict -> bone transforms. Instantiate with SKEL overrides if a character's proportions differ."""
    def __init__(s, skel=None, chains=None, hinges=None):
        s.K = {**SKEL, **(skel or {})}; s.CH = CHAINS if chains is None else chains; s.HG = HINGES if hinges is None else hinges; s.rest = s._rest()

    # -- rest frames ------------------------------------------------------------------------------------------------------
    def _rest(s):
        K = s.K; r = {k: mat4(p=K[k]) for k in ('hips', 'spine', 'chest', 'head', 'jaw', 'throat')}
        for t, g in SIDES:
            sh, wr = mir(K['shoulder'], g), mir(K['wrist'], g); el, wr, _, n = ik2(sh, wr, K['uparm'], K['loarm'], mir(ARM_POLE, g), 1.); r['sh.' + t] = mat4(p=sh)
            r['uparm.' + t] = seg_frame(sh, el, n); r['loarm.' + t] = seg_frame(el, wr, n); F = A.norm(wr - el); T = np.array([0, -1., 0]); T = A.norm(T - F * (T @ F)); Pm = np.cross(F, T) * g
            r['hand.' + t] = mat4(np.stack([-g * T, F, Pm], 1), wr)     # columns: F x P, fingers F, palm normal P  (thumb side = -g * X)
            r['fing1.' + t] = mat4(r['hand.' + t][:3, :3], wr + F * K['knuckle']); r['fing2.' + t] = mat4(r['hand.' + t][:3, :3], wr + F * K['mid']); r['thumb.' + t] = mat4(r['hand.' + t][:3, :3], wr + F * K['thumb'][0] + T * K['thumb'][1])
            hj = mir(K['hipj'], g); Rf = rz(K['foot_yaw'] * g); sole = mir(K['foot'], g); an = sole + np.array([0, 0, K['ankle_h']]); kn, an, _, n = ik2(hj, an, K['thigh'], K['shin'], mir(LEG_POLE, g) * .6 + Rf @ np.array([0, -1., 0]) * .4, 1.)
            r['thigh.' + t] = seg_frame(hj, kn, n); r['shin.' + t] = seg_frame(kn, an, n); r['foot.' + t] = mat4(Rf, an); r['toes.' + t] = mat4(Rf, sole + Rf @ np.array([0, -K['ball'], .05]))
            r['eye.' + t] = mat4(rz(K['eye_yaw'] * g), mir(K['eye'], g)); r['lidU.' + t] = r['eye.' + t]; r['lidL.' + t] = r['eye.' + t]; r['cheek.' + t] = mat4(p=mir(K['cheek'], g)); r['mcorner.' + t] = mat4(p=mir(K['mcorner'], g))
        d, e = ortho(K['saya_dir'], K['saya_edge']); r['saya'] = mat4(np.stack([e, np.cross(d, e), d], 1), K['saya_mouth'])
        for k, h in s.HG.items(): r[k] = mat4(p=h['p'])
        for k, c in s.CH.items():
            p = np.array(c['root'], float); d = A.norm(c['dir'])
            for i in range(c['n']): r[f'{k}.{i}'] = s._link(p + d * c['seg'] * i, p + d * c['seg'] * (i + 1), np.array([1., 0, 0]))
        return r

    @staticmethod
    def _link(a, b, X):
        y = A.norm(b - a); x = X - y * (X @ y); x = A.norm(x) if np.linalg.norm(x) > 1e-4 else A.norm(np.cross(y, [0, .3, 1])); return mat4(np.stack([x, y, np.cross(x, y)], 1), a)

    def bone_table(s):
        """{bone: (head, tail)} in rest/root space, for building the armature and for auto-weights."""
        K, r, t = s.K, s.rest, {}; j = lambda b: r[b][:3, 3]
        t.update(hips=(j('hips') - [0, 0, .12], j('spine')), spine=(j('spine'), j('chest')), chest=(j('chest'), j('head') - [0, 0, .08]), head=(j('head'), j('head') + [0, -.1, .9]), jaw=(j('jaw'), np.array(K['chin'], float)), throat=(j('throat'), j('throat') + [0, -.3, 0]))
        for q, g in SIDES:
            F = r['hand.' + q][:3, 1]; T = -g * r['hand.' + q][:3, 0]; W = j('hand.' + q); e = A.norm(r['foot.' + q][:3, :3] @ np.array([0, -1., 0]))
            t['uparm.' + q] = (j('uparm.' + q), j('loarm.' + q)); t['loarm.' + q] = (j('loarm.' + q), W); t['hand.' + q] = (W, W + F * K['knuckle']); t['fing1.' + q] = (W + F * K['knuckle'], W + F * K['mid']); t['fing2.' + q] = (W + F * K['mid'], W + F * K['tip']); tb = j('thumb.' + q); t['thumb.' + q] = (tb, tb + A.norm(F * .8 + T * .6) * K['thumb'][2])
            t['thigh.' + q] = (j('thigh.' + q), j('shin.' + q)); t['shin.' + q] = (j('shin.' + q), j('foot.' + q)); t['foot.' + q] = (j('foot.' + q), j('toes.' + q)); t['toes.' + q] = (j('toes.' + q), j('toes.' + q) + e * (K['toe'] - K['ball']))
            for b, l in (('eye.', K['eye_r']), ('lidU.', K['eye_r'] * 1.05), ('lidL.', K['eye_r'] * 1.02)): t[b + q] = (j('eye.' + q), j('eye.' + q) + r['eye.' + q][:3, :3] @ np.array([0, -l, 0]))
            t['cheek.' + q] = (j('cheek.' + q), j('cheek.' + q) + [.15 * g, -.1, 0]); t['mcorner.' + q] = (j('mcorner.' + q), j('mcorner.' + q) + [.12 * g, 0, 0])
        t['saya'] = (j('saya'), j('saya') + r['saya'][:3, 2] * 2.5)
        for k, h in s.HG.items(): t[k] = (j(k), j(k) + np.array([0, 0, -.45]))
        for k, c in s.CH.items():
            for i in range(c['n']): t[f'{k}.{i}'] = (j(f'{k}.{i}'), j(f'{k}.{i}') + r[f'{k}.{i}'][:3, 1] * c['seg'])
        return t

    # -- one frame ----------------------------------------------------------------------------------------------------------
    def solve(s, pose):
        P = {**NEUTRAL, **pose}; K, r0, S, G = s.K, s.rest, {}, {}
        q = max(.3, P['squash']); Rr = pyr(P['rot']) if P.get('R') is None else np.asarray(P['R'], float); pv = np.array([0, 0, P['pivot']]); R0 = mat4(Rr, np.asarray(P['pos'], float) + pv - Rr @ pv); M = R0 @ np.diag([q ** -.5, q ** -.5, q, 1.]); Mi = inv4(M); w2r = lambda p: ap(Mi, p); dirw = lambda d: Rr.T @ A.norm(d)
        # torso
        Rh = pyr(P['hip_rot']); ph = np.array(K['hips'], float) + P['hip']; Rc = Rh @ pyr(P['torso']); Rm = slerp_R(Rh, Rc, .5); j0 = lambda b: r0[b][:3, 3]
        ps = ph + Rh @ (j0('spine') - j0('hips')); pc = ps + Rm @ (j0('chest') - j0('spine')); G['hips'], G['spine'], G['chest'] = mat4(Rh, ph), mat4(Rm, ps), mat4(Rc, pc); hd = pc + Rc @ (j0('head') - j0('chest'))
        # head, with look-at
        p, y, ro = P['head']
        if P['look_w'] > 0:
            d = Rc.T @ (w2r(P['look']) - (hd + Rc @ np.array([0, -.2, .8]))); ty, tp = math.degrees(math.atan2(d[0], -d[1])), -math.degrees(math.atan2(d[2], math.hypot(d[0], d[1]))); w = P['look_w']; y += (A.clamp(ty, -78, 78) - y) * w; p += (A.clamp(tp, -50, 50) - p) * w
        Rd = Rc @ pyr((p, y, ro)); G['head'] = mat4(Rd, hd); H = G['head'] @ inv4(r0['head']); on = lambda par, b, R=None: mat4(par[:3, :3] @ (np.eye(3) if R is None else R) @ r0[b][:3, :3], ap(par, j0(b)))
        SH = {b: G[b] @ inv4(r0[b]) for b in ('hips', 'spine', 'chest')}; SH['head'] = H
        # sword
        d, e = ortho(Rc @ np.asarray(P['sw_dir'], float), Rc @ np.asarray(P['sw_edge'], float)); sp = pc + Rc @ np.asarray(P['sw_pos'], float); Rs = np.stack([e, np.cross(d, e), d], 1)
        if P['sw_w'] > 0: d, e = ortho(dirw(P['sw_wdir']), dirw(P['sw_wedge'])); sp = A.lerp(sp, w2r(P['sw_wpos']), P['sw_w']); Rs = slerp_R(Rs, np.stack([e, np.cross(d, e), d], 1), P['sw_w'])
        G['saya'] = on(SH['hips'], 'saya')
        if P['sheathed'] > 0: Y = G['saya']; sp = A.lerp(sp, Y[:3, 3] - Y[:3, 2] * (SWORD['half'] + .05 + P['draw'] * SWORD['blade']), P['sheathed']); Rs = slerp_R(Rs, Y[:3, :3], P['sheathed'])
        sword = mat4(Rs, sp)
        # arms
        for t, g in SIDES:
            sh = ap(SH['chest'], j0('sh.' + t)) + Rc @ np.asarray(P['sh' + t], float); W = pc + Rc @ np.asarray(P['hand' + t], float)
            if P[f'hand{t}_w'] > 0: W = A.lerp(W, w2r(P[f'hand{t}_pin']), P[f'hand{t}_w'])
            R_g, gw = None, P['grip' + t]
            if gw > 0 or (t == 'L' and P['gripSaya'] > 0):
                if t == 'L' and P['gripSaya'] > gw: gw = P['gripSaya']; Y = G['saya']; Tn, Fn, c = -Y[:3, 2], A.norm(Y[:3, 0] * .3 - Y[:3, 1] * 1.), Y[:3, 3] + Y[:3, 2] * .16
                else: Tn, Fn, c = Rs[:, 2], Rs[:, 0], sp + Rs[:, 2] * SWORD['grip' + t]
                Tn, Fn = ortho(Tn, Fn); Pn = np.cross(Fn, Tn) * g; R_g = np.stack([-g * Tn, Fn, Pn], 1); W = A.lerp(W, c - Pn * .13 - Fn * K['palm'], gw)
            pole = axis_rot(W - sh, P['elbow' + t] * g) @ (Rc @ mir(ARM_POLE, g)); el, wr, k, n = ik2(sh, W, K['uparm'], K['loarm'], pole, 1.45); st = np.diag([k ** -.5, k, k ** -.5, 1.])
            G['uparm.' + t] = seg_frame(sh, el, n) @ st; G['loarm.' + t] = seg_frame(el, wr, n) @ st; Rl = seg_frame(el, wr, n)[:3, :3] @ r0['loarm.' + t][:3, :3].T
            fl, dv, tw = P[f'hand{t}_rot']; Ro = Rl @ r0['hand.' + t][:3, :3] @ axis_rot((1, 0, 0), fl) @ axis_rot((0, 0, 1), dv * g) @ axis_rot((0, 1, 0), tw * g)
            if P[f'hand{t}_aim'] > 0: f, pm = ortho(Rc @ np.asarray(P[f'hand{t}_fwd'], float), Rc @ np.asarray(P[f'hand{t}_palm'], float)); Ro = slerp_R(Ro, np.stack([np.cross(f, pm), f, pm], 1), P[f'hand{t}_aim'])
            if R_g is not None: Ro = slerp_R(Ro, R_g, gw)
            G['hand.' + t] = mat4(Ro, wr); fist = max(P['fist' + t], gw); c1, c2 = 78 * fist, 95 * fist; f1 = wr + Ro @ np.array([0, K['knuckle'], 0]); R1 = Ro @ axis_rot((1, 0, 0), c1)
            G['fing1.' + t] = mat4(R1, f1); G['fing2.' + t] = mat4(R1 @ axis_rot((1, 0, 0), c2), f1 + R1 @ np.array([0, K['mid'] - K['knuckle'], 0])); G['thumb.' + t] = mat4(Ro @ axis_rot((0, 1, 0), 65 * fist * g) @ axis_rot((1, 0, 0), 25 * fist), wr + Ro @ np.array([-g * K['thumb'][1], K['thumb'][0], 0]))
        # legs
        for t, g in SIDES:
            hj = ap(SH['hips'], j0('thigh.' + t)); Rf0 = r0['foot.' + t][:3, :3]; Rf = pyr(P[f'foot{t}_rot']) @ Rf0; so = np.array(P['foot' + t], float); w = P[f'foot{t}_w']
            if w > 0: so = A.lerp(so, w2r(P[f'foot{t}_pin']), w); Rf = slerp_R(Rf, Rr.T @ rz(P[f'foot{t}_yaw']) @ Rf0, w)
            hl = P['heel' + t]; Rk = Rf @ rx(hl); ball = so + Rf @ np.array([0, -K['ball'], .05]); an = ball + Rk @ np.array([0, K['ball'], K['ankle_h'] - .05])
            pole = axis_rot(an - hj, P['knee' + t] * g) @ (Rh @ mir(LEG_POLE, g) * .6 + Rf @ np.array([0, -1., 0]) * .4); kn, an2, k, n = ik2(hj, an, K['thigh'], K['shin'], pole, 1.6); st = np.diag([k ** -.5, k, k ** -.5, 1.])
            G['thigh.' + t] = seg_frame(hj, kn, n) @ st; G['shin.' + t] = seg_frame(kn, an2, n) @ st; G['foot.' + t] = mat4(Rk, an2); G['toes.' + t] = mat4(Rf @ rx(-P['toe' + t]), an2 + Rk @ np.array([0, -K['ball'], .05 - K['ankle_h']]))
        # face
        op = P['mouth'] * 30; G['jaw'] = on(H, 'jaw', rx(op)); th, ck, sm = P['throat'], P['cheeks'], P['smile']; G['throat'] = on(H, 'throat', np.diag([1 + .9 * th, 1 + 1.1 * th, 1 + .8 * th])); G['throat'][:3, 3] += Rd @ np.array([0, -.10, -.06]) * th
        for t, g in SIDES:
            G['cheek.' + t] = on(H, 'cheek.' + t, np.eye(3) * (1 + .5 * ck)); G['cheek.' + t][:3, 3] += Rd @ np.array([.12 * g, -.06, 0]) * ck; G['mcorner.' + t] = on(H, 'mcorner.' + t); G['mcorner.' + t][:3, 3] += Rd @ np.array([.06 * g * abs(sm), .03 * abs(sm), .13 * sm - .05 * P['mouth']])
            c = ap(H, j0('eye.' + t)); ep, ey = P['eyes'][0], P['eyes'][1]; Re0 = r0['eye.' + t][:3, :3]
            if P['gaze_w'] > 0: dl = Rd.T @ (w2r(P['gaze']) - c); ty = math.degrees(math.atan2(dl[0], -dl[1])) - K['eye_yaw'] * g; tp = -math.degrees(math.atan2(dl[2], math.hypot(dl[0], dl[1]))); ey += (A.clamp(ty, -38, 38) - ey) * P['gaze_w']; ep += (A.clamp(tp, -32, 32) - ep) * P['gaze_w']
            G['eye.' + t] = mat4(Rd @ Re0 @ rz(ey) @ rx(ep), c); bl = lid(P['blink'], P['blink' + t]); br = P['brow']; up = bl + (1 - max(bl, 0)) * (.36 * P['squint'] + .20 * max(br, 0)); lo = max(0, bl) + (1 - max(bl, 0)) * .55 * P['squint']; ro = ry(-24 * br * g * (1 - max(bl, 0) * .8))
            G['lidU.' + t] = mat4(Rd @ Re0 @ ro @ rx(78 * up), c); G['lidL.' + t] = mat4(Rd @ Re0 @ rx(-34 * lo), c)
        # hinged armour: target angles (deg); springs are applied over the whole shot in simulate()
        hinge = {}
        for k, h in s.HG.items():
            par = SH[h['parent']]; o = np.array(h['out'], float); a = 0.
            if k.startswith('sode'): t = k[-1]; dl = Rc.T @ G['uparm.' + t][:3, 1]; el_ = math.degrees(math.atan2(dl @ o, -dl[2])) if abs(dl[2]) + abs(dl @ o) > 1e-3 else 0; a = A.clamp(el_ - 38, -8, 95) * .85 if el_ > -90 else 60
            else:
                for t, _ in SIDES: dl = Rh.T @ G['thigh.' + t][:3, 1]; a = max(a, A.clamp(math.degrees(math.atan2(dl @ o, max(-dl[2], .02))) - 22, 0, 88) * (.9 if (k[-1] in 'FB' or k[-1] == t) else 0))
            hinge[k] = a
        S = {b: m @ inv4(r0[b]) for b, m in G.items()}; sw = M @ sword; sw[:3, :3] = Rr @ sword[:3, :3]
        return dict(M=M, S=S, G=G, SH=SH, hinge=hinge, sword=sw, pose=P)

    # -- a whole shot ---------------------------------------------------------------------------------------------------------
    def simulate(s, poses, wind=None, warm=24):
        """poses: list of pose dicts on consecutive frames -> dict(M (F,4,4), S {bone:(F,4,4)}, sword (F,4,4)). Adds springy armour and ribbons.
        wind(f_index, world_points)->acceleration (n,3) in cm/s^2, or None for a soft draught plus the pose channel 'wind'."""
        X = [s.solve(p) for p in poses]; F = len(X); M = np.array([x['M'] for x in X]); S = {b: np.array([x['S'][b] for x in X]) for b in X[0]['S']}; SHp = {b: np.array([x['SH'][b] for x in X]) for b in X[0]['SH']}
        for k, h in s.HG.items():
            par = SHp[h['parent']]; p, o = np.array(h['p'], float), np.array(h['out'], float); W = np.array([ap(M[i], ap(par[i], p)) for i in range(F)]); acc = np.zeros_like(W)
            if F > 2: acc[1:-1] = (W[2:] - 2 * W[1:-1] + W[:-2]) * 24 * 24
            ow = np.array([A.norm(M[i][:3, :3] @ par[i][:3, :3] @ o) for i in range(F)]); kick = np.clip(-(acc * ow).sum(1) * .030 - np.minimum(acc[:, 2], 0) * -.028, -30, 60); tgt = np.array([x['hinge'][k] for x in X]); a = A.spring(np.clip(tgt + kick, -6, 105), 4.5, .32); a = np.maximum(a, tgt * .8 - 6); ax = np.cross([0, 0, -1.], o)
            S[k] = np.array([par[i] @ mat4(p=p) @ mat4(axis_rot(ax, a[i])) @ mat4(p=-p) for i in range(F)])
        for k, c in s.CH.items():
            par = SHp[c['parent']]; root = np.array([ap(M[i], ap(par[i], c['root'])) for i in range(F)]); dr = np.array([A.norm(M[i][:3, :3] @ par[i][:3, :3] @ np.array(c['dir'], float)) for i in range(F)]); hc = np.array([ap(M[i], ap(SHp['head'][i], (0, -.08, 2.52))) for i in range(F)]); bc = np.array([ap(M[i], ap(SHp['chest'][i], (0, .02, 1.45))) for i in range(F)]); wv = np.array([x['pose']['wind'] for x in X], float); sd = sum(map(ord, k))
            def w(f, Pt, sd=sd, wv=wv):
                i = min(max(int(f), 0), F - 1); n = len(Pt); j = np.arange(n) * .35; b = np.stack([A.noise1(f * .055 + j, sd), A.noise1(f * .05 + j, sd + 1), A.noise1(f * .06 + j, sd + 2)], 1) * 26 + wv[i] * (1 + .5 * A.noise1(f * .12 + j, sd + 3))[:, None]
                return b + (wind(f, Pt) if wind else 0)
            Q = A.chain(root, dr, c['n'], c['seg'], sub=6, iters=8, gravity=(0, 0, -46), drag=3.2, stiff=.10, wind=w, spheres=[(hc, .98), (bc, .60)], warm=warm)
            for i in range(c['n']): S[f'{k}.{i}'] = np.zeros((F, 4, 4))
            for f in range(F):
                Mi = inv4(M[f]); q = np.array([ap(Mi, p) for p in Q[f]]); X0 = par[f][:3, :3] @ np.array([1., 0, 0])
                for i in range(c['n']): L = s._link(q[i], q[i + 1], X0); X0 = L[:3, 0]; S[f'{k}.{i}'][f] = L @ inv4(s.rest[f'{k}.{i}'])
        return dict(M=M, S=S, sword=np.array([x['sword'] for x in X]), raw=X)

    def auto_weights(s, V, bones, radius=None, power=4.):
        """Smooth distance-based skin weights {bone:(N,)} for rest-pose vertices V, restricted to `bones`. `radius` {bone: r} biases fat bones."""
        V = np.asarray(V, float); T = s.bone_table(); W = []
        for b in bones:
            a, c = (np.asarray(x, float) for x in T[b]); ab = c - a; h = np.clip(((V - a) @ ab) / (ab @ ab + 1e-12), 0, 1); d = np.linalg.norm(V - a - h[:, None] * ab, axis=1) / ((radius or {}).get(b, .25)); W.append(1 / (d + .02) ** power)
        W = np.array(W); W /= W.sum(0); W[W < .01] = 0; W /= W.sum(0); return dict(zip(bones, W))


def loose_parts(parts, centre, coll, frames, fn):
    """Unrigged copies of rest-pose helmet parts, re-centred on `centre` and animated by fn(f) -> 4x4."""
    import bpy
    from mathutils import Matrix
    from . import core
    out, M = [], np.array([np.asarray(fn(f), float) for f in frames])
    for w in parts:
        me = w.data.copy(); me.transform(Matrix.Translation(tuple(-float(x) for x in centre))); o = bpy.data.objects.new('LOOSE_' + w.name, me); o.vertex_groups.clear(); coll.objects.link(o)
        for m in w.modifiers:
            if m.type not in ('ARMATURE', 'CORRECTIVE_SMOOTH'):
                n = o.modifiers.new(m.name, m.type)
                for p in m.bl_rna.properties:
                    if not p.is_readonly and p.identifier not in ('name', 'type'): setattr(n, p.identifier, getattr(m, p.identifier))
        core.bake_matrix(o, frames, M); out.append(o)
    return out


# ---- Blender side -----------------------------------------------------------------------------------------------------------
class FrogRig:
    """Wraps the appended frog asset (objects FROG_rig + KATANA) and bakes PoseTracks onto it.
        frog = FrogRig.load(); frog.bake(pt, 0, 120)     # pt: PoseTrack or callable f->pose"""
    def __init__(s, arm, sword, solver): s.arm, s.sword, s.solver = arm, sword, solver; s.out = None

    @staticmethod
    def make_armature(solver, collection, name='FROG_rig'):
        import bpy
        ar = bpy.data.armatures.new(name); ob = bpy.data.objects.new(name, ar); collection.objects.link(ob); bpy.context.view_layer.objects.active = ob; ob.select_set(True); bpy.ops.object.mode_set(mode='EDIT')
        for b, (h, t) in solver.bone_table().items(): e = ar.edit_bones.new(b); e.head = tuple(h); e.tail = tuple(t) if np.linalg.norm(np.asarray(t) - h) > 1e-3 else tuple(np.asarray(h) + [0, 0, .1]); e.use_deform = True
        bpy.ops.object.mode_set(mode='OBJECT'); ob.hide_render = True; ar.display_type = 'STICK'; return ob

    @staticmethod
    def bind(mesh_ob, arm, weights):
        """weights: {bone: (N,) array}, or a bone name for a rigid part. Parents the mesh to the rig and adds the Armature modifier (first)."""
        from . import core
        n = len(mesh_ob.data.vertices)
        if isinstance(weights, str): mesh_ob.vertex_groups.new(name=weights).add(list(range(n)), 1.0, 'REPLACE')
        else:
            for b, w in weights.items():
                g = mesh_ob.vertex_groups.new(name=b); w = np.asarray(w)
                for q in np.unique(np.round(w[w > .004], 3)): g.add(np.nonzero(np.abs(np.round(w, 3) - q) < 5e-4)[0].tolist(), float(q), 'REPLACE')
        core.parent(mesh_ob, arm); m = mesh_ob.modifiers.new('Armature', 'ARMATURE'); m.object = arm; m.use_deform_preserve_volume = False; mesh_ob.modifiers.move(len(mesh_ob.modifiers) - 1, 0); return mesh_ob

    @classmethod
    def load(cls, name='frog'):
        """Append build/assets/<name>.blend. Falls back to the mannequin when the sculpted frog does not exist yet."""
        import bpy, json, os
        from . import core
        if not os.path.exists(os.path.join(core.ASSETS, name + '.blend')): name = 'mannequin'
        c = core.load_asset(name); arm = next(o for o in c.all_objects if o.type == 'ARMATURE'); sw = next(o for o in c.all_objects if o.name.startswith('KATANA') and o.parent is None)
        d = json.loads(arm.get('solver', '{}')); r = cls(arm, sw, Solver(d.get('skel'), d.get('chains'), d.get('hinges'))); r.coll = c; return r

    def bake(s, pose_at, f0, f1, wind=None, pad=1):
        """Solve and key every frame f0-pad .. f1+pad. Returns the solver output; s.world(bone, f, rest_point) then gives positions."""
        from . import core
        at = pose_at.at if hasattr(pose_at, 'at') else pose_at; fr = list(range(int(f0) - pad, int(f1) + pad + 1)); o = s.solver.simulate([at(f) for f in fr], wind); s.out, s.f0 = o, fr[0]; core.bake_matrix(s.arm, fr, o['M'])
        for b, Sb in o['S'].items():
            if b not in s.arm.pose.bones: continue
            B = np.array(s.arm.data.bones[b].matrix_local); core.bake_bone(s.arm, b, fr, inv4(B) @ Sb @ B)
        core.bake_matrix(s.sword, fr, o['sword'])
        for ob in s.arm.children_recursive:
            if 'pupil' in ob: core.bake_curve(ob, '["pupil"]', 0, fr, [x['pose']['pupil'] for x in o['raw']])
        return o

    def world(s, bone, f, rest_point=None):
        """World position, on frame f of the last bake, of a rest-space point attached to `bone` (default: the bone's own joint)."""
        i = int(f) - s.f0; p = s.solver.rest[bone][:3, 3] if rest_point is None else rest_point; return ap(s.out['M'][i], ap(s.out['S'][bone][i], p))

    def blade(s, f, u=1.):
        """World point along the blade on frame f: u=0 at the guard, 1 at the tip."""
        return ap(s.out['sword'][int(f) - s.f0], (0, 0, SWORD['half'] + u * SWORD['blade']))

    def steel(s, f, u=1.):
        """World point on the real, curved steel (middle of the blade): u=0 at the guard, 1 at the point. blade() is the straight axis of the hilt, which the steel leaves by .14 cm at the point: use steel() for whatever must SIT on the blade (glint, spark, drop)."""
        return ap(s.out['sword'][int(f) - s.f0], (-.10 * u * u - .04 * max(0., (u - .95) / .05) ** 2, 0, SWORD['half'] + u * SWORD['blade']))

    def plate(s, side, fn):
        """Swing the shoulder plate 'L' or 'R' by hand: fn(f, a) -> angle in degrees (0 hangs straight down, 90 stands out), a = the angle the rig had chosen. Call it after bake().
        For arms that cross the chest above the horizontal: there the rig throws the plate from hanging to 60 degrees within one frame."""
        from . import core
        k = 'sode.' + side; h = s.solver.HG[k]; p, o = np.array(h['p'], float), np.array(h['out'], float); ax = np.cross([0, 0, -1.], o); S = []
        for i, x in enumerate(s.out['raw']): P = x['SH'][h['parent']] @ mat4(p=p); v = (inv4(P) @ s.out['S'][k][i])[:3, :3] @ np.array([0, 0, -1.]); S.append(P @ mat4(axis_rot(ax, float(fn(i + s.f0, math.degrees(math.atan2(v @ o, -v[2])))))) @ mat4(p=-p))
        s.out['S'][k] = S = np.array(S); B = np.array(s.arm.data.bones[k].matrix_local); core.bake_bone(s.arm, k, list(range(s.f0, s.f0 + len(S))), inv4(B) @ S @ B)

    def wet(s, x=1.):
        """How wet he is: 0 dry, .5 damp, 1 just out of the broth. Constant or fn(f). Materials read the object property 'wet' (glossier skin, dark clinging
        cloth, beaded lacquer); objects called WET* (running drops, drips from his chin and elbows) show only when he is wetter than .25. Call it after bake()."""
        from . import core
        for o in s.coll.all_objects:
            if o.type != 'MESH': continue
            if callable(x): fr = list(range(s.f0, s.f0 + len(s.out['M']))); o['wet'] = 0.; core.bake_curve(o, '["wet"]', 0, fr, [float(x(f)) for f in fr])
            else: o['wet'] = float(x)
            if o.name.startswith('WET'):
                if callable(x): core.bake_visible(o, fr, [x(f) > .25 for f in fr])
                else: o.hide_render = o.hide_viewport = x <= .25
        return s

    def miniature(s, scale, pos, yaw=0.):
        """Shrink the whole frog, sword and all, about his own ground point and stand him at pos: forced perspective (the tiny samurai on the horizon of s01).
        Call it after bake(). fr.world() and fr.blade() go on answering in unscaled space."""
        import bpy
        from mathutils import Matrix
        from . import core
        e = bpy.data.objects.new('FROG_scale', None); s.coll.objects.link(e); M = mat4(rz(yaw) * scale, pos); e.matrix_world = Matrix(M.tolist())
        for o in [s.arm, s.sword, *[x for x in s.coll.all_objects if x.name.startswith('LOOSE_')]]: core.parent(o, e)
        return e

    # -- the helmet: worn from s02 until it is knocked off in s13; he wins without it ------------------------------------------------------
    HELMET_PARTS = ('KABUTO', 'BROW')                                                             # names (prefixes) of everything that comes off with it
    HEADBAND = ('HACHIMAKI', 'BADGE', 'FROG_mon')                                                # under the helmet nobody sees it: the red band with its badge is revealed when the helmet is lost
    HELMET = np.array([0., .10, 3.05])                                                          # middle of the helmet in rest space

    def _named(s, *names): return [o for o in s.coll.all_objects if o.type == 'MESH' and o.name.startswith(names)] if getattr(s, 'coll', None) else []

    def wear_helmet(s, on=True):
        """Helmet on (it hides the headband, which would cut across his eye domes) or off (bare head, red headband with its narutomaki badge)."""
        for o in s._named(*s.HELMET_PARTS): o.hide_render = o.hide_viewport = not on
        for o in s._named(*s.HEADBAND): o.hide_render = o.hide_viewport = bool(on and s._named(*s.HELMET_PARTS))
        s.helmeted = on; return s

    def helmet_matrix(s, f):
        """World matrix of the worn helmet on (baked) frame f: origin in its middle, +Z up, facing -Y. A loose one starts from here."""
        i = int(f) - s.f0; return s.out['M'][i] @ s.out['S']['head'][i] @ mat4(None, s.HELMET)

    def loose_helmet(s, fn, f0, f1, start=None):
        """A helmet that is not on his head: fn(f) -> 4x4 world matrix (see helmet_matrix; build others with rig.mat4(rig.pyr((pitch, yaw, roll)), position)).
        start = frame on which it leaves his head (until then the worn one shows); None = he does not wear it in this shot at all.
        Returns the loose parts (they share one motion). Size: about 3 wide, 2.2 high with its crest."""
        from . import core
        w = s._named(*s.HELMET_PARTS); fr = list(range(int(f0) - 1, int(f1) + 2)); s.wear_helmet(start is not None)
        o = loose_parts(w, s.HELMET, s.coll, fr, fn)
        if start is not None:
            for x in o: core.bake_visible(x, fr, [f >= start for f in fr])
            for x in w: core.bake_visible(x, fr, [f < start for f in fr])
            for x in s._named(*s.HEADBAND): core.bake_visible(x, fr, [f >= start for f in fr])
        return o
