"""s14 The theft (72 f). They have won. Low over the water: the empty helmet, on its back like a little boat, on the rings he left. Behind it the sticks plunge into the nest (f8), dig,
clamp (f19) and heave (f24) a great streaming curtain of noodles up into cold light. Their swell reaches the helmet: it takes on broth, sits up, looks at us with nobody in it, and the
golden crescent sets like a moon (f64)."""
import math
import bpy
import numpy as np
from mathutils import Matrix
from .. import anim as A, core as C, fluid as FL, fx as FX, rig as R
from ..props import StickActor, stick_h
SHOT = dict(id='s14', dur=72, mood='threat', bounces=6)
EVENTS = [(8, 'plunge', {}), (24, 'heave', dict(until=72)), (50, 'gulp', dict(pos=(4.3, -4.2), gain=-4)), (57, 'glint', dict(pos=(4.2, -4.1), gain=-6)), (65, 'plop', dict(pos=(4.2, -4.1), gain=-4)), (68, 'bubble', dict(pos=(4.2, -4.1), gain=-6))]
BIG, CLAMP = 1.5, 19
V = np.array
AIM = [(-2, (1.4, -1.2, 20.5)), (8, (-1.2, 1.6, 6.3), 'in'), (10, (-1.3, 1.6, 6.5), 'out'), (17, (-4.0, 1.7, 6.3), 'io'), (24, (-4.0, 1.7, 5.9), 'io'), (36, (-4.0, 1.2, 11.1), 'io'), (45, (-3.9, 1.0, 11.5), 'io'), (49, (-3.9, 1.0, 10.6), 'io'), (53, (-3.9, .9, 11.8), 'io'), (57, (-3.8, .9, 11.2), 'io'), (80, (-3.1, .3, 17.2), 'io')]      # two shakes, to get the broth off


def enemy():
    e = StickActor(aim=AIM[0][1], frm=(17., -15., 50.), open=6., roll=0., seed=9, life=.6); e.path(AIM)
    e.path([(-2, (17., -15., 48.)), (8, (14., -11., 36.), 'in'), (10, (14.6, -11., 35.2), 'out'), (17, (28., -11., 12.8), 'io'), (24, (28., -11., 12.3), 'io'), (36, (28., -12., 13.8), 'io'), (45, (28., -12., 13.6), 'io'), (49, (28., -12., 14.), 'io'), (53, (28., -12., 14.), 'io'), (57, (28., -12., 14.2), 'io'), (80, (27., -13., 23.), 'io')], 'frm')
    e.path([(0, 4.6), (8, 3.4, 'io'), (13, 4.6, 'io'), (CLAMP, .9, 'io3'), (72, .9)], 'open'); e.path([(0, 0.), (8, 0.), (17, 20., 'io'), (72, 20.)], 'roll')
    return e


def firm(sk, f):
    """The front stick while they lift: from f20 on it keeps the place beside the rear one that it has in the moment of the grip. (By itself the pair breathes open to twice that, f24 to f66, and all the noodles hung on the rear stick.)"""
    q = CLAMP + 1; return sk.matrix('a', f) @ np.linalg.inv(sk.matrix('a', q)) @ sk.matrix('b', q) if f > q else sk.matrix('b', f)


GRIP = A.Track(AIM[2:])           # fx.dress lets a veil of steam rise from here
# the helmet. pitch: -90 lies on its back like a boat, 0 stands upright; lift = its middle above the broth
PIT = A.Track([(0, -74.), (34, -66., 'io'), (44, -56., 'io'), (57, -16., 'io'), (72, 4., 'io')])
YAW = A.Track([(0, -66.), (34, -34., 'spline'), (57, -8., 'spline'), (72, 2., 'spline')])
LIFT = A.Track([(0, .74), (32, .72), (46, .46, 'io'), (57, .02, 'io'), (66, -1.55, 'in'), (72, -2.6, 'lin')])


REAL = isinstance(FL.NoodleLift, type)              # False with a stand-in for Blender: then build(S) only sets up the staging


class Feast(FL.NoodleLift if REAL else object):
    """The whole nest goes up. fluid.NoodleLift, but the pile lies free and has come to rest before the first frame, the closing sticks gather it, and the strands are heavier in the air."""
    def _simulate(s):
        X = FL._Strands(s._init(), s.seg, s.rad, air=1.6, inner=10.); X.floor = s.bed; idx = (np.arange(s.n), s.mid); g0, g1 = s.grip_f - 3, s.grip_f + 3; sticks = [False]; X.colliders.append(lambda f: s.grip(min(max(f, s.f0), s.f1))[4] if sticks[0] else []); ph = s.rng.uniform(0, 6, s.n)
        X.wind = lambda f, x: (np.stack([np.sin(f * .061 + ph * .25) + .5 * np.sin(f * .13 + ph), .7 * np.cos(f * .053 + ph * .25), 0 * ph], 1) * 2.4 * s.sway)[:, None]; out = []; loose = None; c = np.array(s.nest[:2]); reach = np.random.default_rng(12).uniform(.55, 1.05, (s.n, 1, 1))
        def fence():                                                                                             # open water between them and the helmet: no tails towards the lens
            d = X.X[..., :2] - c; r = V([6., 4.6]) * reach; l = np.linalg.norm(d / r, axis=-1, keepdims=True); X.X[..., :2] = np.where((l > 1) & (X.X[..., 2:] < 7.3) & (d[..., 1:] < 1.), c + d * (1 + (l - 1) * .85) / np.maximum(l, 1e-6), X.X[..., :2]); X.X[..., 0] = np.where(X.X[..., 0] < -4.6, -4.6 + (X.X[..., 0] + 4.6) * np.where(X.X[..., 2] > 7.3, .72, 1.), X.X[..., 0])      # (nor stiff ends sticking out in the air)
        for k in range(100): X.frame(s.f0, s.f0, (lambda f: (idx, s.held(s.grip_f) - [0, 0, .02 * k])) if k < 25 else None, damp=7. if k < 40 else 3. if k < 70 else 1.); fence()
        sticks[0] = True
        for f in range(s.f0, s.f1 + 1):
            if f == g0: loose = X.X[idx].copy()
            if f == 9:                                                                                           # the blow: the pile jumps where they went in
                for k in 'ab': d = X.X - s.clamp.point(k, 8, 1.); q = np.exp(-(d ** 2).sum(-1, keepdims=True) / 5.); X.V += q * (d * [1, 1, 0] / (np.linalg.norm(d, axis=-1, keepdims=True) + .3) * 26. + [0, 0, 34.])
            if f > s.f0: X.frame(f - 1, f, (lambda g: (idx, loose + (s.held(max(g, s.grip_f - 1)) - loose) * A.ramp(g, g0, g1, 'io'))) if f > g0 else None); fence()
            out.append(X.X.copy())
        out = np.array(out, np.float32); m = out.shape[2] - 1
        for i, u in ((56, .14), (85, .13)):                                                                      # two tails that stood out stiffly to the left of the curtain (f38 to f47): those noodles are a little shorter
            q = np.linspace(u * m, m, m + 1); a = np.minimum(q.astype(int), m - 1); w = (q - a)[None, :, None]; out[:, i] = out[:, i][:, a] * (1 - w) + out[:, i][:, a + 1] * w
        return dict(X=out)

    def solve(s):
        """What the simulation left undone. Two loose ends that fell through the pork are cut (strand 57 f43, strand 84 f61). And when the heave stops dead (f35), and at both shakes, the outer strands swing on:
        one smooth sideways field, late at the edges, zero at the sticks and at the broth, so that no strand can cut through its neighbour."""
        super().solve(); X = s.X; m = X.shape[2] - 1; L = np.linspace(0, 3, 31)
        for i, u, v in ((57, .15, 1.), (84, 0., .82)): q = np.linspace(u * m, v * m, m + 1); a = np.minimum(q.astype(int), m - 1); w = (q - a)[None, :, None]; X[:, i] = X[:, i][:, a] * (1 - w) + X[:, i][:, a + 1] * w
        ring = lambda t, T, k: 0. if t <= 0 else A.ramp(t, 0, 3) * math.exp(-t / k) * math.sin(2 * math.pi * t / T); half = s.width / 2
        for f in range(35, s.f1 + 1):
            o, u = s.grip(f)[:2]; c = o + u * (s.s0 + half); n = u[:2] / np.linalg.norm(u[:2]); x = X[f - s.f0]; y = (x[..., :2] - c[:2]) @ n / half; top = c[2] + u[2] / np.linalg.norm(u[:2]) * y * half; h = np.clip((top - x[..., 2]) / (top - C.BROTH_Z), 0, 1); e = np.clip((np.abs(y) - .25) / .75, 0, 1); late = 1.6 * h + 1.2 * np.minimum(np.abs(y), 1)
            puff, sway = (np.interp(late, L, [sum(g * ring(f - l - b, T, k) for b, g in K) for l in L]) for T, k, K in ((12., 7., ((34.5, .55), (46.5, .45), (53., .30))), (14., 8., ((34.5, .16), (46.5, .11), (53., .08)))))
            x[..., :2] += (np.sin(np.pi * h ** .85) ** 1.2 * (np.sign(y) * e * e * (3 - 2 * e) * puff + sway))[..., None] * n
        soft = lambda x: (lambda q: q * q * (3 - 2 * q))(np.clip(x, 0, 1))
        for f in range(CLAMP + 2, s.f1 + 1):                                                                     # the grip stays closed (see firm): what lies between the sticks is squeezed along by half the way, what lies over the front one goes with it, two hand's breadths away nothing has moved
            a, b, new = s.clamp.matrix('a', f), s.clamp.matrix('b', f), firm(s.clamp, f); x = X[f - s.f0]; l = (x - b[:3, 3]) @ b[:3, 2]; at = lambda M: M[:3, 3] + M[:3, 2] * l[..., None]; e = at(b) - at(a); d = np.linalg.norm(e, axis=-1); e /= d[..., None]; r = stick_h(l / BIG) * BIG; g = d - 2 * r
            q = x - at(a); t = (q * e).sum(-1); v = np.linalg.norm(q - t[..., None] * e - ((q @ b[:3, 2])[..., None] * b[:3, 2]), axis=-1); t = t - r; k = np.maximum(g / 2 - .275, .02); h = .5 * np.clip(t / k, 0, 1) + .5 * np.clip((t - g + k) / k, 0, 1)      # .275 = half the thickness of the three layers
            x += (at(new) - at(b)) * (h * (1 - soft((v - .45) / 2.2)) * soft(1 + l / 1.2))[..., None]
        s.V = np.gradient(X, axis=0) * 24; return s

    def _stir(s, rip):
        """Two hundred strands leave the broth at once: together they may drag it up by .38 cm, not into a wall."""
        super()._stir(rip); g = rip.fields.pop(); rip.fields.append(lambda f: (lambda d: None if d is None else .38 * np.tanh(d / .38))(g(f)))


def tilt(gx, gy):
    """Rotation that lays +Z along the normal of a slope (gx, gy)."""
    n = A.norm((-gx, -gy, 1.)); ax = np.cross((0, 0, 1.), n); q = float(np.linalg.norm(ax)); return np.eye(3) if q < 1e-6 else R.axis_rot(ax / q, math.degrees(math.asin(min(1., q))))


def afloat(rip, at, f0, f1, w=6.5, z=.5):
    """What the broth does to something light that floats at at(f): (heave, slope x, slope y), felt through its own inertia (a damped spring at w rad/s)."""
    r = np.array([(q * math.cos(a), q * math.sin(a)) for q in (.5, 1.1) for a in np.arange(6) * math.pi / 3]); pinv = np.linalg.pinv(np.c_[np.ones(len(r)), r]); sub = 8; dt = 1 / 24 / sub
    want = lambda f: pinv @ (np.asarray(rip.height(f, at(f)[0] + r[:, 0], at(f)[1] + r[:, 1])) - C.BROTH_Z); x, v, out = want(f0), np.zeros(3), {}
    for i in range((f1 - f0 + 3) * sub): out[i / sub + f0] = x.copy(); v += dt * (w * w * (want(f0 + i / sub) - x) - 2 * z * w * v); x = x + dt * v
    fr = np.array(sorted(out)); X = np.array([out[k] for k in fr]); return lambda f: [float(np.interp(f, fr, X[:, k])) for k in range(3)]


def scatter(lift, ram, rip, f0, n=17, seed=5):
    """The spring onions that lay on the nest: thrown up by the blow on f0, they come down in the broth, never near the helmet. Returns the function that bakes them once the ripples are solved."""
    r = np.random.default_rng(seed); X0 = lift.X[0].reshape(-1, 3); c = V([-.6, 1.2]); src = [o for o in ram.floaters if len(o.data.vertices) > 1000]; J = []
    for i in range(n):
        a = i * 2.4 + r.uniform(-.3, .3); q = c + V([math.cos(a), math.sin(a)]) * 2.3 * math.sqrt((i + .5) / n); near = X0[np.hypot(X0[:, 0] - q[0], X0[:, 1] - q[1]) < .4]; z = (near[:, 2].max() if len(near) else 7.) + .17; out = A.norm(np.append(q - c, 0)); v = out * r.uniform(8, 26) + [0, 0, r.uniform(38, 92)]
        t = (v[2] + math.sqrt(v[2] ** 2 + 2 * 981 * (z - C.BROTH_Z))) / 981; land = q + v[:2] * t
        if land[0] > 2.2 and land[1] < -.6: v[:2] *= -.6; land = q + v[:2] * t
        J.append((V([*q, z]), v, t, land, r.normal(size=3), r.uniform(300, 1100), R.pyr(r.uniform(-24, 24, 3)) @ R.pyr((0, r.uniform(0, 360), 0)), r.uniform(.52, .8))); rip.drop(f0 + 24 * t, *land, .35, .22)

    def bake():
        fr = list(range(lift.f0, lift.f1 + 1))
        for i, (p, v, t, land, ax, w, R0, k) in enumerate(J):
            o = bpy.data.objects.new(f'S14_onion_{i}', src[i % len(src)].data); C.link(o); M = []
            for f in fr:
                u = (f - f0) / 24.
                if u <= 0: M.append(R.mat4(R0 * k, p))
                elif u < t: M.append(R.mat4(R.axis_rot(A.norm(ax), w * u) @ R0 * k, p + v * u - V([0, 0, .5 * 981 * u * u])))
                else: M.append(R.mat4(R.pyr((3 * math.sin(f * .3 + i), i * 77., 3 * math.cos(f * .27 + i))) * k, (*land, rip.height(f, *land) + .02 - .5 * math.exp(-(u - t) * 9) * math.cos((u - t) * 24))))
            C.bake_matrix(o, fr, np.array(M))
    return bake


def last_air(rip, at, births, seed=3):
    """The air that was under the helmet: a few glassy domes come up where it went and sit on the broth; most of them burst, each with a ring of its own. Returns the function that bakes them."""
    r = np.random.default_rng(seed); J = [(b, b + r.uniform(5, 13), V(at) + r.normal(0, .42, 2), float(np.exp(r.uniform(math.log(.09), math.log(.30))))) for b in births]; [rip.drop(p, *q, .30 * k / .15, .16) for b, p, q, k in J]; [rip.drop(b, *q, -.22 * k / .15, .18) for b, p, q, k in J]
    def bake():
        m = C.Mat('s14_dome'); x = m.node('MixShader', _0=m.node('Fresnel', IOR=1.45)[0], _1=m.node('BsdfTransparent')[0], _2=m.node('BsdfGlossy', Roughness=.02)[0]); m.set(m.out, 'Surface', x[0])
        VV, F = C.revolve([(math.cos(a), math.sin(a)) for a in np.linspace(-.25, math.pi / 2, 14)], 28)[:2]; fr = list(range(rip.f0, rip.f1 + 1))
        for i, (b, p, q, k) in enumerate(J):
            o = C.mesh_obj(f'S14_air_{i}', VV, F, None, m.mat); C.bake_vec(o, 'location', fr, [(*q, rip.height(g_, *q)) for g_ in fr]); C.bake_vec(o, 'scale', fr, [(k * A.ramp(g_, b, b + 3, 'out'),) * 2 + (.72 * k * A.ramp(g_, b, b + 3, 'out'),) for g_ in fr]); C.bake_visible(o, fr, [b < g_ < p for g_ in fr])
    return bake


def late_rain(rip, at, n=18, seed=11):
    """The last of his splash is still coming down when we cut in. Returns the function that bakes the drops."""
    r = np.random.default_rng(seed); J = []
    while len(J) < n:
        q = V(at) + r.normal(0, 1, 2) * (2.8, 2.2); k = float(np.exp(r.uniform(math.log(.035), math.log(.085)))); f = float(-1 + 10 * r.uniform() ** 1.3)
        if np.hypot(*(q - at)) > 1.9 and q[1] > -7.2 and np.hypot(*q) < 8.6: J.append((f, q, k, max(math.sqrt(2 * 981 * r.uniform(5, 16)), (f + 1) / 24 * 981 / 1.7))); rip.drop(f, *q, .55 * k / .06, .2)
    def bake():
        VV, F = C.revolve([(math.sin(a), -math.cos(a)) for a in np.linspace(0, math.pi, 9)], 14)[:2]; fr = list(range(-1, 11)); m = FL.liquid_mat()
        for i, (f, q, k, v) in enumerate(J):
            u = lambda g_: max(f - g_, 0) / 24.; o = C.mesh_obj(f'S14_rain_{i}', VV, F, None, m); C.bake_vec(o, 'location', fr, [(*q, C.BROTH_Z + v * u(g_) - .5 * 981 * u(g_) ** 2) for g_ in fr]); o.scale = (k, k, 1.25 * k); C.bake_visible(o, fr + [11], [g_ < f for g_ in fr] + [False])
    return bake


def soak(ob, k):
    """Soaked cloth is dark (as in s15, but milder: here it is only wet)."""
    for sl in ob.material_slots:
        sl.material = sl.material.copy(); t = sl.material.node_tree
        for n in [n for n in t.nodes if n.type in ('BSDF_PRINCIPLED', 'BSDF_TRANSLUCENT', 'BSDF_DIFFUSE')]:
            i = n.inputs.get('Base Color') or n.inputs['Color']; v = t.nodes.new('ShaderNodeVectorMath'); v.name = 'SOAK'; v.operation = 'MULTIPLY'; v.inputs[1].default_value = k
            if i.is_linked: t.links.new(i.links[0].from_socket, v.inputs[0])
            else: v.inputs[0].default_value = tuple(i.default_value)[:3]
            t.links.new(v.outputs[0], i)


def fray(ob, seed, gain, torn):
    """The steam before the big lantern, f0 to f16. Every sheet of FX.steam has two straight sides (u = 0 and 1) and begins at one height, and five sheets of STEAM_right ended in the same place: the picture opened on a curtain cut by a ruler across the writing.
    Where torn(f) = 1 each sheet frays out along a line of its own, at both sides and at the foot; 0 = as simulated. gain(f) = how much vapour there is; without any the object is hidden."""
    if ob.type != 'MESH': return                                                                                 # (wb knows no steam)
    F = range(-1, 19); C.bake_visible(ob, F, [gain(f) > 0 for f in F]); m = C.Mat.__new__(C.Mat); m.mat = ob.active_material; m.nt = m.mat.node_tree; x, age, z = next(n for n in m.nt.nodes if n.type == 'SEPXYZ').outputs; to = x.links[0].to_socket; now = m.nt.nodes['Time'].outputs[0]; u = m.math('MODULO', m.math('SUBTRACT', z, seed), 7.31)
    line = lambda k, a, b, c: m.maprange(m.node('TexNoise', Vector=m.node('CombineXYZ', X=a, Y=b, Z=c)[0], Scale=1., Detail=1.)['Fac'], .3, .7, 0., k)
    side = line(.25, m.math('MULTIPLY', m.math('SUBTRACT', z, u), .424), m.math('MULTIPLY', m.math('SUBTRACT', now, age), 2.6), m.math('ADD', m.math('MULTIPLY', m.math('ROUND', u), 6.8), 1.3)); foot = line(.35, m.math('MULTIPLY', z, 3.2), m.math('MULTIPLY', now, 1.2), 5.5)
    rag = m.math('MULTIPLY', m.maprange(m.math('MINIMUM', u, m.math('SUBTRACT', 1., u)), side, m.math('ADD', side, .25), smooth=True), m.maprange(age, foot, m.math('ADD', foot, .5), smooth=True))
    m.nt.links.new(m.math('MULTIPLY', x, m.math('MULTIPLY', FX._value(m, 'Gain', F, [gain(f) for f in F]), m.maprange(FX._value(m, 'Torn', F, [torn(f) for f in F]), 0., 1., 1., rag))), to)


def lens(S, **kw):
    S.camera(A.Track([(0, (.5, -9.1, 9.0)), (40, (.5, -9.0, 8.8), 'io'), (82, (1.0, -8.6, 7.45), 'io')]), A.Track([(0, (1.3, 1., 8.35)), (40, (1.3, 1., 8.55), 'io'), (82, (2.2, 1., 7.8), 'io')]), lens=13.5, fstop=.12, shake=[(8, .7), (24, .4)], handheld=.3, **kw)


def build(S):
    if not REAL: return lens(S)
    st = S.stage(); ram = S.ramen(); ram.show_nest(False); e = enemy(); sk = S.sticks(e); sk.rescale(BIG); FL.PREFIX = S.id; tip = lambda f: np.asarray(sk.tip('a', f), float); print('[s14] gap at the clamp', [round(sk.gap(CLAMP, x), 2) for x in (.5, 3.5, 6.5)])
    H = lambda f: A.lerp(V([4.7, -4.5]), V([4.2, -4.1]), A.ramp(f, 0, 66, 'lin'))                              # where it drifts
    ram.show_pad(False); rip = FL.Ripples(S.f0, S.f1, calm=.003, pad=False)                                                             # his seat has drifted out of the picture
    rip.drop(-9, *H(0), 3.2, 1.0); rip.drop(-5, *H(0), 1.3, .7); rip.thump(-7, 1.1, center=H(0), lam=1.25, extent=4.6, dur=9.); rip.push(lambda f: (*H(f), .30 * (1 - A.ramp(f, 56, 66))), 1.25, .6)
    rip.push(lambda f: (*tip(f)[:2], .35) if tip(f)[2] < C.BROTH_Z + .3 else None, .35, .5); rip.drop(8, *tip(8)[:2], 1.8, .8)
    for o in ram.floaters:                                                                                       # open water round the helmet
        if int(o.name.split('.')[0][6:]) not in (12, 15, 18, 27): o.hide_render = o.hide_viewport = True
    Q = C.get_verts(ram.oil.data); Q[np.hypot(Q[:, 0] - 4.2, Q[:, 1] + 4.6) < 4.2, 2] -= 3.; Q[Q[:, 1] < -5., 2] -= 3.; ram.oil.data.vertices.foreach_set('co', Q.astype(np.float32).ravel()); ram.oil.data.update(); ram._vis([ram.bed], False)
    ram._vis([ram.ob[k] for k in ('EGG_A', 'EGG_B', 'NORI_1', 'NORI_2', 'NORI_3', 'MENMA')], False)
    lift = Feast('feast11', sk, S.f0, S.f1, grip=CLAMP, n=99, radius=.09, width=7.4, length=(12., 15.), layers=3, s0=.5, nest=(-.6, 1.2, 3.5), mat=FL.noodle_mat('fluid_noodle_cold', .9, (1., .67, .22), .15, (1., .57, .20))).bake(ripples=rip, drips=2.2)
    for n in bpy.data.materials['fluid_noodle_cold'].node_tree.nodes:                                            # same picture without it (side by side at 1920), a fifth faster
        if n.type == 'BSDF_PRINCIPLED': n.inputs['Subsurface Weight'].default_value = 0.
    rain = late_rain(rip, H(0)); toss = scatter(lift, ram, rip, 8); rip.drop(65, *H(66), 2.2, .9); air = last_air(rip, H(66), (61, 62.5, 64, 64.5, 65.5, 66, 67, 68, 69.5))
    rip.solve(); rain(); toss(); air(); rip.bake(ram); ram.haze(.10); ram.mirror(2.2)
    ride = afloat(rip, H, S.f0, S.f1)
    def helm(f):
        z, gx, gy = ride(f); w = 1 - A.ramp(f, 50, 62); q = f + 5.; a = math.exp(-q / 17.); gx, gy = 1.5 * gx + .15 * a * math.cos(q * .33), 1.5 * gy + .12 * a * math.sin(q * .29 + .5)       # it fell in five frames ago and still rocks
        return R.mat4(tilt(gx * w, gy * w) @ R.pyr((PIT(f), YAW(f), 0)), (*H(f), (z + .10 * a * math.cos(q * .38 + .4)) * w + C.BROTH_Z + LIFT(f)))
    print('[s14] helmet rides', [(f, *(round(x, 3) for x in ride(f))) for f in range(0, 72, 3)])
    L = S.helmet(helm); ram.submerge(*[o for o in L if o.type == 'MESH']); M0 = ram.groups['KAERU_MURK']; M1 = M0.copy()                                     # his lamps must not light the broth over him: a darker, browner fog for the helmet alone
    for n in M1.nodes:
        if n.type == 'BSDF_DIFFUSE' and n.inputs['Color'].is_linked:
            for e in getattr(n.inputs['Color'].links[0].from_node, 'color_ramp').elements: e.color = (.50 * e.color[0], .36 * e.color[1], .30 * e.color[2], 1.)
    for m in {q for o in L if o.type == 'MESH' for q in o.data.materials if q}:
        for n in m.node_tree.nodes:
            if n.type == 'GROUP' and n.node_tree == M0: n.node_tree = M1
    for o in L:
        if 'BROW' in o.name: o.hide_render = o.hide_viewport = True
        if 'lining' in o.name: soak(o, (.45, .33, .22))                                                       # cream cloth with red cords: the brightest patch of the helmet read as the dial of a wristwatch
    kab = next(o for o in L if 'KABUTO' in o.name); W = C.get_verts(kab.data); horn = W[np.argmax(W[:, 2] + .2 * W[:, 0])]; FX.glint(57, lambda f: helm(f)[:3, :3] @ horn + helm(f)[:3, 3], size=.75, dur=10, color=(1., .86, .55), name='S14_star')
    lens(S, focus=lambda f: helm(f)[:3, 3])
    cool = (.72, .88, 1.); FX.steam(S.f0, S.f1, 1.2, style='billow', region=(-4.6, 4.2, 3.4), sticks=sk, seed=3, tint=cool, near=(10., 12.), name='STEAM_left'); right = FX.steam(S.f0, S.f1, .8, style='billow', region=(3.6, 5.2, 2.8), seed=5, tint=cool, near=(5., 9.), quality=.7, name='STEAM_right')
    FX.STEAM['curl'] = {**FX.STEAM['billow'], 'turb': 5.8, 'L': (2.4, 6.5), 'dens': .80, 'bands': ((9., 8, .8), (4.4, 12, 1.2), (2.2, 16, 1.)), 'rise': 7.5}                                        # until the sticks have stirred the pot a livelier, thinner steam curls up before the lantern; the pink veil takes its place while they sweep past (f12 to f16)
    fray(FX.steam(S.f0, 17, 1.6, style='curl', region=(4.2, 4.9, 2.8), seed=13, tint=cool, near=(5., 9.), quality=.7, name='STEAM_first'), 13, lambda f: 1 - A.ramp(f, 13, 16), lambda f: 1.); fray(right, 5, lambda f: A.ramp(f, 12, 16), lambda f: 1 - A.ramp(f, 14, 16))
    FX.steam(S.f0, S.f1, .9, style='billow', region=lambda f: (GRIP(max(f, 0))[0] + 3., 3.0, max(C.BROTH_Z, GRIP(max(f, 0))[2] - 5.), 2.4), speed=1.35, seed=7, tint=cool, near=(5., 9.), name='STEAM_curtain')
    sk.M['b'] = np.array([firm(sk, f) for f in sk.fr]); sk._put(sk.ob['b'], sk.fr, sk.M['b'])                  # (after the steam, which still follows the pair as first animated)
    o = S.finish(fluid=False, fx=False)
    st.place('AKACHOCHIN', (25., 48., 18.))
    st.set(KEY__W=700., FILL__W=70., KICK2__color=(.42, .74, 1.), KICK2__W=7500., LAMP__W=1200., KICK__W=4000., RIM_L__W=5000., RIM_R__W=500., KIT__W=1500., st_kitchen=.14, st_lantern=1.1, BAR__W=2000., GLINT__W=0.)
    for k in ('KEY', 'KICK', 'KICK2', 'RIM_L', 'RIM_R'):                                                       # the pond mirrors the lantern, not my lamps
        q = st.lights[k].light_linking.receiver_collection
        for x in [ram.broth] + ([o for o in L if o.type == 'MESH'] if k in ('KICK2', 'RIM_R') else []): q.objects.link(x); q.collection_objects[-1].light_linking.link_state = 'EXCLUDE'      # (and blue on yellow broth is green: the helmet has its own lamps)

    def lamp(name, pos, aim, watts, color, size=5., on=None):
        o = st._light(name, 'DISK', True); o.data.size = size; o.data.color = color; o.data.energy = watts; o.matrix_world = Matrix(C.look_at(pos, aim).tolist()); st._link(o, on or L); return o
    at = (4.4, -4.3, 7.)
    cold = lamp('HELM_COLD', (-5., 2., 15.), at, 1000., (.80, .88, 1.), 8.); warm = lamp('HELM_WARM', (13., 4., 11.), at, 900., (1., .34, .10), 8.); face = lamp('HELM_FACE', (0., -13., 12.), at, 420., (1., .90, .78))                      # (nearly neutral: cold light turns the yellow broth over him green)
    C.bake_curve(cold.data, 'energy', 0, range(S.f0 - 1, S.f1 + 2), [1000. * (1 - .9 * A.ramp(f, 18, 22, 'io') * (1 - A.ramp(f, 27, 32, 'io'))) for f in range(S.f0 - 1, S.f1 + 2)])      # f22-27 the neck guard would mirror it: a white patch in the corner, exactly when they heave
    c = bpy.data.collections.new('BL_HELM_WARM'); [c.objects.link(q) for q in sk.ob.values()]; warm.light_linking.blocker_collection = c; [setattr(q.light_linking, 'link_state', 'EXCLUDE') for q in c.collection_objects]     # the rear stick passed in front of it (f16-18, f27-28) and the crescent went out like a faulty lamp
    for f, w in ((0, 420.), (46, 420.), (56, 1900.), (66, 500.)): face.data.energy = w; face.data.keyframe_insert('energy', frame=f)                  # the last gleam of the crescent
    lamp('NOODLE_COLD', (-9., 7., 17.), (0., 1., 10.), 2400., (.55, .82, 1.), 2.5, lift.objs); lamp('NOODLE_KEY', (-16., 0., 20.), (0., 1., 10.), 6500., (1., .74, .42), 3., lift.objs); lamp('MEAT', (-15., -3., 18.), (-5.5, 2., 7.5), 1500., (1., .74, .50), 4., [ram.ob[k] for k in ('CHASHU_1', 'CHASHU_2', 'CHASHU_3')])      # golden egg noodles: about 3500 K, from the side, so that every strand is round
