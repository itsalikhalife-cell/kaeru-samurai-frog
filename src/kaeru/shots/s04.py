"""s04 Tremor (48 f). "Something enormous has just sat down." The cut from s03 is a match: the same calm face, but it hangs upside down from his own feet: a frog on the edge of his pad, and below him, in the soup, his reflection.
f0 thump: a ring leaves the pad and runs over his face; it trembles and heals. f24 thump, three times as hard: a ring from the pad and one from the bowl meet on his face and break it, the beads of fat leap, his toes grip,
the lanterns go out, and out of the sky (below, in the mirror) two long black shapes slide between him and the light. The water calms down and they are still there, left and right of his closed eye. Cut to that eye."""
import math
import numpy as np
from .. import anim as A, core as C, poses as PO, rig as R
SHOT = dict(id='s04', dur=48, mood='dread')
EVENTS = [(0, 'thump', dict(g=.7)), (24, 'thump', dict(g=1.)),
          (7, 'drip', dict(what='beads of fat fall back', gain=-7, pan=.1, pos=(.7, -6.81, 6.7))), (9, 'drip', dict(gain=-9, pan=-.3, pos=(-1.25, -7.35, 6.7))),
          (31, 'drip', dict(what='the spray falls back', gain=-3, pan=-.2, pos=(-1.57, -6.03, 6.7))), (34, 'drip', dict(gain=-2, pan=.3, pos=(.83, -6.93, 6.7))), (38, 'drip', dict(gain=-8, pan=-.4, pos=(-1.02, -7.64, 6.7)))]
Z = 6.7
PAD = np.array([0., -3.55, 7.02]); PAD_R = 2.39; DROP, TIP = .06, 3.5                        # the pad is cheated 1.5 mm towards us, and its front edge dips under his weight: almost awash
HOME = np.array([0, -4.35, 7.02]); LEAN = 42.                                                # he sits at the very edge, toes at the rim, and leans over it
EYE_L = np.array([.600, -5.485, 2 * Z - 8.660])                                              # his left eye, in the mirror


# ---- camera ---------------------------------------------------------------------------------------------------------------------------------
def kick(f, q, T, w): return math.exp(-(f - q) / T) * math.cos((f - q) * w) * min(1., (f - q + .5) / .5) if f >= q - .5 else 0.      # everything on the table jumps, and rings down
def jolt(f): return .065 * kick(f, 0, 2.4, 1.9) + .165 * kick(f, 24, 2.6, 1.9)
def creep(f): return .12 * A.ramp(f, -8, 30, 'lin') + .88 * A.ramp(f, 21, 52, 'io')
E0, T0, L0 = np.array([0., -9.4, 10.6]), np.array([0., -5.31, 5.20]), 27.8
E1, T1, L1 = EYE_L + [-.18, -3.545, 3.795], EYE_L, 46.
def eye(f, j=1.): return A.lerp(E0, E1, creep(f)) - [0, 0, j * jolt(f)]
def tgt(f, j=1.): return A.lerp(T0, T1, A.ease('io', creep(f))) - [0, 0, .45 * j * jolt(f)]
def lens(f): return A.lerp(L0, L1, creep(f))


def view(f):
    """The camera without its jolts: eye, right, up, forward, half width at distance 1. Lanterns, fat and enemies are staged on this picture."""
    E, T = eye(f, 0.), tgt(f, 0.); w = A.norm(T - E); r = A.norm(np.cross(w, [0, 0, 1.])); return E, r, np.cross(r, w), w, 18. / lens(f)
def ray(f, x, y): E, r, u, w, h = view(f); return E, w + h * (x * r + y * 1072 / 2560 * u)
def mir(f, x, y, d): E, D = ray(f, x, y); return (E + d * D) * [1, 1, -1] + [0, 0, 2 * Z]        # the world point whose mirror image stands at (x, y) of picture f, d cm deep
def wat(f, x, y): E, D = ray(f, x, y); return (E + D * (Z - E[2]) / D[2])[:2]                   # the point of the broth that is seen there
def pic(f, p): E, r, u, w, h = view(f); q = np.asarray(p, float) - E; d = q @ w; return np.array([q @ r / (d * h), q @ u / (d * h) * 2560 / 1072])


# ---- the enemy: two poles that come down along their own axes and stop left and right of the closed eye ------------------------------------------------
BIG = 1.3
def _pole(tip, foot): a, b = mir(47, *tip), mir(47, *foot); return a, A.norm(b - a)
POLE = dict(a=_pole((.47, .42, 4.9), (.74, -1.3, 4.0)), b=_pole((-.49, .56, 4.24), (-.75, -1.3, 3.62)))
SLIDE = dict(a=A.Track([(26, 2.8), (44, .07, 'out'), (47, 0., 'lin'), (52, -.10, 'lin')]), b=A.Track([(29, 3.0), (45, .06, 'out'), (47, 0., 'lin'), (52, -.12, 'lin')]))      # (never quite at rest: the slide goes on through the cut)
def sticks(f): return {k: (t + d * SLIDE[k](f), d, 0.) for k, (t, d) in POLE.items()}


# ---- light that changes: the warm side gutters with each blow and never recovers from the second, the cold side takes over ---------------------------
def warm(f): return (1 - .30 * A.pulse(f, 0, .5, 7)) * (1 - .58 * A.ramp(f, 24, 36, 'out') - .28 * A.pulse(f, 24, .5, 5) * (.6 + .4 * math.cos((f - 24) * 2.3)))
def cold(f): return .06 + .94 * A.ramp(f, 25, 41, 'io')


# ---- the water: packets of rings ---------------------------------------------------------------------------------------------------------------
# (frame, 'pad' outwards from the pad's edge | 'wall' inwards from the bowl | (x, y) from something that floats, speed cm/frame, wavelength cm, slope of the first crest, length of the train cm, decay in frames)
RINGS = [(0.3, 'pad', .30, .44, .36, .20, 11.), (1.9, 'pad', .30, .38, .17, .18, 11.), (3.4, 'pad', .30, .34, .09, .18, 11.),
         (24.2, 'pad', .34, .52, .46, .50, 10.), (25.7, 'pad', .34, .44, .28, .34, 10.), (27.1, 'pad', .34, .38, .16, .30, 10.), (24.6, 'wall', .34, .46, .34, .55, 11.), (26.2, 'wall', .34, .40, .18, .35, 11.),
         (24.4, tuple(wat(0, -.84, -.06)), .26, .40, .16, .4, 9.), (24.4, tuple(wat(0, .84, -.74)), .26, .42, .16, .4, 9.)]
# (frame, wavelength, direction deg, slope, frames per period, decay)   standing shiver behind the front
SHIVER = [(1, .62, 86, .034, 5.1, 8.), (1, .55, 35, .012, 4.0, 7.), (1, .7, 140, .014, 4.4, 7.), (24, .7, 95, .085, 4.7, 10.), (24, .55, 30, .055, 3.7, 9.), (24, .6, 150, .060, 4.1, 9.), (24, .45, 65, .04, 3.3, 7.)]


# (wavelength, direction deg, slope, frames per period)   the slow swell that never stops: soup, not glass
SWELL = [(1.55, 84, .0066, 44.), (1.02, 17, .0055, 35.), (.70, 131, .0039, 26.)]


def state(f):
    """The numbers of the wave field that change with time: per ring (radius of the front, amplitude), per shiver its amplitude, per swell its phase."""
    r = [((9.45 - c * max(f - q, 0)) if kind == 'wall' else ((PAD_R if kind == 'pad' else .3) + c * max(f - q, 0)), (s * lam / (2 * math.pi) * math.exp(-(f - q) / T)) if f > q else 0.) for q, kind, c, lam, s, L, T in RINGS]
    return r, [s * lam / (2 * math.pi) * math.exp(-max(f - q, 0) / T) * A.ramp(f, q, q + 5) * math.cos(2 * math.pi * (f - q) / per) for q, lam, an, s, per, T in SHIVER], [-2 * math.pi * f / per for lam, an, s, per in SWELL]


def water(x, y, f=None, m=np, st=None):
    """Height of the broth over rest (cm). The same formula runs in numpy (preview, floating things) and as geometry nodes (the surface itself, exact between frames, so its motion blur is true)."""
    Rg, Sh, Sw = st or state(f); h = 0. * x
    for (q, kind, c, lam, s, L, T), (S, a) in zip(RINGS, Rg):
        k = 2 * math.pi / lam; o = PAD if kind == 'pad' else ((0., 0.) if kind == 'wall' else kind); d = m.sqrt((x - o[0]) * (x - o[0]) + (y - o[1]) * (y - o[1])); u = m.maximum(d - S if kind == 'wall' else S - d, 0.)
        h = h + a * m.minimum(u / .05, 1.) * m.exp(u * (-1. / L)) * m.sin(u * k)
    for (q, lam, an, s, per, T), a in zip(SHIVER, Sh): k = 2 * math.pi / lam; h = h + a * m.sin(x * (k * math.cos(math.radians(an))) + y * (k * math.sin(math.radians(an))) + q + lam * 20)
    lee = 1. - .55 * m.minimum(m.maximum((x - .9) * (1 / 1.2), 0.), 1.)                       # calmer under the lantern: it hangs so far off that the water bends it three times as much as the face
    for (lam, an, s, per), a in zip(SWELL, Sw): k = 2 * math.pi / lam; h = h + lee * m.sin(x * (k * math.cos(math.radians(an))) + y * (k * math.sin(math.radians(an))) + a) * (s / k)
    return h


def slope(x, y, f, e=.01): return np.array([water(x + e, y, f) - water(x - e, y, f), water(x, y + e, f) - water(x, y - e, f)]) / (2 * e)


# ---- the same formula in geometry nodes --------------------------------------------------------------------------------------------------------
class _V:
    """A number in a node tree, with arithmetic."""
    def __init__(s, g, k): s.g, s.k = g, k
    def _m(s, op, a, b=None):
        n = s.g.nodes.new('ShaderNodeMath'); n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, _V): s.g.links.new(v.k, n.inputs[i])
            elif v is not None: n.inputs[i].default_value = float(v)
        return _V(s.g, n.outputs[0])
    def __add__(s, o): return s._m('ADD', s, o)
    def __radd__(s, o): return s._m('ADD', o, s)
    def __sub__(s, o): return s._m('SUBTRACT', s, o)
    def __rsub__(s, o): return s._m('SUBTRACT', o, s)
    def __mul__(s, o): return s._m('MULTIPLY', s, o)
    __rmul__ = __mul__
    def __truediv__(s, o): return s._m('DIVIDE', s, o)


class _M:
    sqrt = staticmethod(lambda a: a._m('SQRT', a)); exp = staticmethod(lambda a: a._m('EXPONENT', a)); sin = staticmethod(lambda a: a._m('SINE', a)); maximum = staticmethod(lambda a, b: a._m('MAXIMUM', a, b)); minimum = staticmethod(lambda a, b: a._m('MINIMUM', a, b))


def nodes(ob, f0, f1):
    """Put the wave field on a mesh whose vertices are in world cm."""
    import bpy
    g = bpy.data.node_groups.new('s04_water', 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); gi, go = g.nodes.new('NodeGroupInput'), g.nodes.new('NodeGroupOutput'); T = np.arange(4 * (f0 - 1), 4 * (f1 + 1) + 1) / 4.; St = [state(t) for t in T]; k = [0]

    def val(v):                                                                              # an animated number, keyed four times per frame
        n = g.nodes.new('ShaderNodeValue'); n.name = f'v{k[0]}'; k[0] += 1; C.bake_curve(g, f'nodes["{n.name}"].outputs[0].default_value', 0, T, v); return _V(g, n.outputs[0])
    p = g.nodes.new('GeometryNodeInputPosition'); sp = g.nodes.new('ShaderNodeSeparateXYZ'); g.links.new(p.outputs[0], sp.inputs[0]); x, y = _V(g, sp.outputs[0]), _V(g, sp.outputs[1])
    h = water(x, y, m=_M, st=([(val([s[0][i][0] for s in St]), val([s[0][i][1] for s in St])) for i in range(len(RINGS))], [val([s[1][i] for s in St]) for i in range(len(SHIVER))], [val([s[2][i] for s in St]) for i in range(len(SWELL))]))
    cb = g.nodes.new('ShaderNodeCombineXYZ'); g.links.new(h.k, cb.inputs[2]); s = g.nodes.new('GeometryNodeSetPosition'); g.links.new(gi.outputs[0], s.inputs['Geometry']); g.links.new(cb.outputs[0], s.inputs['Offset']); g.links.new(s.outputs[0], go.inputs[0]); m = ob.modifiers.new('Water', 'NODES'); m.node_group = g


# ---- the set ----------------------------------------------------------------------------------------------------------------------------------
X0, X1, Y0, Y1 = -4.6, 4.6, -8.7, -3.3                                                       # the part of the broth the camera ever sees


EMBER = .055


def mirror_mat(F):
    """The broth for one mirror picture: every ray that meets it goes on into the reflection (sharp, and no noise from below); the soup itself is a glow that knows clouds of fat, the shade of the pad and the relief of the waves."""
    from ..ramen import value
    m = C.Mat('s04_broth'); g = m.node('NewGeometry'); t = value(m, 'time', 0.); k = value(m, 'ember', 1.); P = g['Position']; N = m.node('SeparateXYZ', Vector=g['Normal']); p = m.node('SeparateXYZ', Vector=P)
    cl = m.maprange(m.node('TexNoise', dict(noise_dimensions='4D'), Vector=P, W=t, Scale=.62, Detail=4., Roughness=.55)['Fac'], .34, .66, 0., 1., smooth=True); d = m.math('SQRT', m.math('ADD', m.math('POWER', p['X'], 2.), m.math('POWER', m.math('SUBTRACT', p['Y'], PAD[1]), 2.)))
    shade = m.maprange(d, PAD_R - .1, PAD_R + 1.3, .25, 1., smooth=True); relief = m.math('MAXIMUM', m.math('ADD', 1., m.math('ADD', m.math('MULTIPLY', N['X'], -3.2), m.math('MULTIPLY', N['Y'], 3.6))), .12)
    body = m.node('Emission', Color=m.mix(cl, (1., .30, .045), (1., .47, .12)), Strength=m.math('MULTIPLY', m.math('MULTIPLY', k, m.maprange(cl, 0., 1., .62, 1.30)), m.math('MULTIPLY', shade, relief)))['Emission']
    f = m.math('MULTIPLY', m.math('MULTIPLY_ADD', m.math('POWER', m.node('LayerWeight', Blend=.5)['Facing'], 5.), .30, .42), m.maprange(d, PAD_R + .08, PAD_R + .74, .17, 1., smooth=True)); mir_ = m.node('BsdfGlossy', dict(distribution='GGX'), Color=m.node('CombineColor', Red=f, Green=m.math('MULTIPLY', f, .985), Blue=m.math('MULTIPLY', f, .95))[0], Roughness=.006)['BSDF']
    m.surface(m.node('AddShader', _0=body, _1=mir_)['Shader']); m.mat.cycles.emission_sampling = 'NONE'; C.bake_curve(m.nt, 'nodes["time"].outputs[0].default_value', 0, [0, 48], [0., .25]); C.bake_curve(m.nt, 'nodes["ember"].outputs[0].default_value', 0, F, [EMBER * (1 - .62 * A.ramp(f, 24, 38)) for f in F]); return m.mat


def surface(S, ram, F):
    """A fine sheet of broth where the camera looks (.0125 cm), a hole in the old one. It climbs the edge of the pad: a wet line all along the scallops."""
    import bmesh
    q = C.get_verts(ram.pad.data) @ pad_matrix(12)[:3, :3].T + pad_matrix(12)[:3, 3]; q = q[abs(q[:, 2] - Z) < .09]; a = np.arctan2(q[:, 1] - PAD[1], q[:, 0] - PAD[0]); r = np.hypot(q[:, 0] - PAD[0], q[:, 1] - PAD[1]); i = ((a + math.pi) / (2 * math.pi) * 360).astype(int) % 360; rim = np.zeros(360); np.maximum.at(rim, i, r); k = np.arange(360); rim = np.interp(k, k[rim > 0], rim[rim > 0], period=360); rim = (np.roll(rim, 1) + 2 * rim + np.roll(rim, -1)) / 4
    me = ram.broth.data; b = bmesh.new(); b.from_mesh(me); inside = lambda q: X0 + .1 < q.x < X1 - .1 and Y0 + .1 < q.y < Y1 - .1; bmesh.ops.delete(b, geom=[q for q in b.faces if inside(q.calc_center_median())], context='FACES'); b.to_mesh(me); b.free()
    c = .0125 if S.mode != 'wb' else .03; nx, ny = int((X1 - X0) / c) + 1, int((Y1 - Y0) / c) + 1; X, Y = np.meshgrid(np.linspace(X0, X1, nx), np.linspace(Y0, Y1, ny)); i, j = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing='ij'); q = (i * nx + j).ravel(); Q = np.stack([q, q + 1, q + nx + 1, q + nx], 1)
    g = np.hypot(X - PAD[0], Y - PAD[1]) - np.interp((np.arctan2(Y - PAD[1], X - PAD[0]) + math.pi) / (2 * math.pi) * 360 - .5, k, rim, period=360); o = C.mesh_obj('BROTH_NEAR', np.stack([X.ravel(), Y.ravel(), (Z + .040 * np.exp(-np.maximum(g, 0.) / .045)).ravel()], 1), Q, None, mirror_mat(F)); nodes(o, 0, S.f1); return o


def on_water(f, x, y, lag=0., k=1.):
    """4x4 of something light that floats at (x, y): it rides the wave and leans with it."""
    g = slope(x, y, f - lag, .06) * k; n = A.norm((-g[0], -g[1], 1.)); u = A.norm(np.cross([0, 1., 0], n)); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = u, np.cross(n, u), n, (x, y, Z + water(x, y, f)); return M


# scallion rings: (frame, x, y) on the picture, size, heading. Four frame it; the small one lies on the very edge of his reflection, so that nobody can take it for anything but a surface
FLOAT = {'FLOAT_6': (0, -.84, -.06, .80, 20.), 'FLOAT_8': (0, .93, .42, .80, 110.), 'FLOAT_7': (0, -.63, -.86, .80, 200.), 'FLOAT_13': (0, .84, -.74, .75, 300.), 'FLOAT_3': (12, -.375, -.20, .46, 60.)}
EYES = [(12, .315, .02, .125), (12, .255, -.235, .060), (12, -.225, .155, .070)]                  # eyes of fat across the edge of his face: (frame, x, y) on the picture, radius
DRIFT = np.array([.0050, -.0022])                                                           # cm per frame: everything on the soup moves, slowly, together


def floats(S, ram, fr):
    """The rings drift, and rock when the wave gets to them."""
    out = []
    for o in ram.floaters:
        n = o.name.split('.')[0]
        if n not in FLOAT: continue
        q, x, y, k, a = FLOAT[n]; X = wat(q, x, y); d = max(0., math.hypot(*(X - PAD[:2])) - PAD_R); R0 = np.eye(4); R0[:3, :3] = R.pyr((0, 0, 0)) @ R.axis_rot(np.array([0, 0, 1.]), a) * k; Ms = []
        for f in fr:
            t = 5. * kick(f, .3 + d / .30, 7., .95) + 13. * kick(f, 24.2 + d / .34, 7.5, .95); b = .02 * kick(f, .3 + d / .30, 6., 1.1) + .05 * kick(f, 24.2 + d / .34, 6., 1.1); w = np.eye(4); w[:3, :3] = R.axis_rot(A.norm([math.cos(a), math.sin(a), 0.]), t); M = on_water(f, *(X + DRIFT * (f - q)), 1.2, .5) @ w @ R0; M[2, 3] += b; Ms.append(M)
        o.hide_render = o.hide_viewport = False; C.bake_matrix(o, fr, np.array(Ms)); out.append(o)
    return out


def bead_mat():
    """A drop of golden broth in the air: clear amber, the lamp gathered in a bright crescent on its far side, one sharp glint."""
    from ..ramen import schlick
    m = C.Mat('s04_bead'); g = m.node('NewGeometry'); N = g['Normal']; glow = m.math('MULTIPLY', m.maprange(m.vmath('DOT_PRODUCT', N, tuple(A.norm(np.array([.50, -.80, -.12]))), out=1), .50, .98, 0., 1., smooth=True), m.math('SUBTRACT', 1., g['Backfacing'])); edge = m.math('POWER', m.node('LayerWeight', Blend=.5)['Facing'], 2.)
    body = m.mixshader(.30, m.node('BsdfTransparent', Color=(1., .66, .30))['BSDF'], m.node('Emission', Color=(1., .36, .06), Strength=m.math('MULTIPLY_ADD', edge, .30, .13))['Emission']); lit = m.node('Emission', Color=(1., .56, .17), Strength=2.1)['Emission']; m.mat.cycles.emission_sampling = 'NONE'
    m.surface(m.mixshader(m.math('MAXIMUM', schlick(m, .06), m.math('MULTIPLY', edge, .35)), m.mixshader(m.math('MULTIPLY', glow, .85), body, lit), m.node('BsdfGlossy', dict(distribution='GGX'), Color=(1., .97, .90), Roughness=.03)['BSDF'])); return m.mat


G = .075                                                                                     # cm per frame^2: a table top seen as a landscape, everything falls slowly
def flight(f, t, h):
    """Height above the water of a bead that leaps h cm high on frame t, or None."""
    u = (f - t) / math.sqrt(8 * h / G); return 4 * h * u * (1 - u) if 0 <= u < 1 else None


def spray():
    """The second blow spits a row of drops from the pad's edge: (start, height, radius, x, y, vx, vy)."""
    r = np.random.default_rng(31); out = []
    for i in range(18): a = math.radians(-90 + (i - 8.5) * 5.6 + r.uniform(-2, 2)); v = r.uniform(.07, .17); out.append((24.6 + r.uniform(0, 1.4), r.uniform(.30, .95), r.uniform(.016, .042), PAD[0] + (PAD_R + .06) * math.cos(a), PAD[1] + (PAD_R + .06) * math.sin(a), v * math.cos(a), v * math.sin(a)))
    return out


def beads(S, ram, fr):
    """Fat on the water, laid out on the picture, clear of his face but for the few EYES. With each blow the small beads leap off the surface, one after the other as the ring gets to them, and the big ones shiver."""
    from ..ramen import droplet
    from ..stage import ball
    r = np.random.default_rng(12); pl = [(*wat(q, x, y), .42 * k) for q, x, y, k, _ in FLOAT.values()]; out = []; VB, FB, _ = ball(1., 20, 14); mat = bead_mat()

    def free(x, y, R_):
        if math.hypot(x - PAD[0], y - PAD[1]) < PAD_R + R_ + .07: return False
        for f in (0, 12, 24):
            a, b = pic(f, (x, y, Z)); m = R_ / (3.5 * view(f)[4])
            if (a / (.40 + m)) ** 2 + ((b + .38) / (.74 + 2.4 * m)) ** 2 < 1: return False
        a, b = pic(47, (x, y, Z))
        if (a / .40) ** 2 + (b / 1.) ** 2 < 1: return False
        return all(math.hypot(x - u, y - v) > R_ + q + .02 for u, v, q in pl)

    def airborne(name, Ps, up, rad):
        Ms = []
        for q, v in zip(Ps, up): M = np.diag([rad, rad, rad * v, 1.]); M[:3, 3] = q; Ms.append(M)
        b = C.mesh_obj(name, VB, FB, None, mat); C.bake_matrix(b, fr, np.array(Ms)); C.bake_visible(b, fr, [v > 0 for v in up]); out.append(b)
    for lo, hi, n in ((0, 0, len(EYES)), (.09, .16, 6), (.045, .08, 16), (.016, .034, 56)):
        k = tries = 0
        while k < n and tries < 4000:
            tries += 1; x, y = wat(0, r.uniform(-1.1, 1.1), r.uniform(-1.1, 1.)); R_ = lo + (hi - lo) * r.random() ** 1.5
            if not hi: q, x, y, R_ = EYES[k]; x, y = wat(q, x, y) - DRIFT * q
            elif not (X0 + .3 < x < X1 - .3 and Y0 + .2 < y < Y1 - .2) or not free(x, y, R_): continue
            pl.append((x, y, R_)); k += 1; V, F, at = droplet((0., 0.), [(0, 0, R_)], R_, r); o = C.mesh_obj(f'S04_FAT_{len(out)}', V - (0, 0, Z), F, None, ram.mat['oil'], attrs=dict(rim=at['rim'], tone=np.full(len(V), at['tone']), size=np.full(len(V), at['size']))); out.append(o)
            d = max(0., math.hypot(x - PAD[0], y - PAD[1]) - PAD_R); hit = [.3 + d / .30, 24.2 + d / .34]; ph = r.uniform(0, 6.28); fly = [(t, h * r.uniform(.45, 1.) * min(1., .036 / R_)) for t, h in zip(hit, (.24, .85))] if R_ < .085 else []; Ms, Ps, up = [], [], []
            for f in fr:
                a = sum(w * math.exp(-(f - t) / 6.) * math.cos((f - t) * 1.7 + ph) for t, w in zip(hit, (.12, .28)) if f >= t); W = on_water(f, x + DRIFT[0] * f, y + DRIFT[1] * f, .4, .9); Ms.append(W @ np.diag([1 + a, 1 - a, 1 + .6 * a, 1.])); z = next((q for q in (flight(f, t, h) for t, h in fly) if q is not None), None); up.append(0 if z is None else 1 + .3 * math.exp(-z / .05)); Ps.append(W[:3, 3] + [0, 0, .4 * R_ + (z or 0.)])
            C.bake_matrix(o, fr, np.array(Ms))
            if any(up): C.bake_visible(o, fr, [not v for v in up]); airborne(o.name + '_UP', Ps, up, R_ * .66)
    for i, (t, h, rad, x, y, vx, vy) in enumerate(spray()):
        Z_ = [flight(f, t, h) for f in fr]; airborne(f'S04_SPRAY_{i}', [(x + vx * max(0, f - t), y + vy * max(0, f - t), Z + .02 + (z or 0.)) for f, z in zip(fr, Z_)], [0 if z is None else 1.15 for z in Z_], rad)
    return out


MOVING = ((-1, 11), (24, 40))                                                                # the shutter only opens where something travels: calm water and the last slow push cost half without it, and look the same (compared at f44)
def setup(S, mode):
    import bpy
    S.sc.render.motion_blur_shutter = .14                                                    # and only briefly: shards, not smear
    if mode == 'wb': return

    def shutter(sc, *_): sc.render.use_motion_blur = any(a <= sc.frame_current <= b for a, b in MOVING)
    bpy.app.handlers.frame_change_pre.append(shutter)


def pad_tilt(f):
    """The pad takes the blow first: it drops, bucks and rings down. (depth, pitch, roll)"""
    return DROP + .045 * kick(f, 0, 3.4, 1.5) + .085 * kick(f, 24, 3.4, 1.5), TIP - 1.3 * kick(f, 0, 5., 1.1) - 2.8 * kick(f, 24, 5., 1.1), .5 * kick(f, 0, 5., 1.1) + 1.3 * kick(f, 24, 5., 1.1)
def pad_matrix(f): d, t, r = pad_tilt(f); return R.mat4(R.pyr((t, 0, r)), PAD - [0, 0, d])


def sit(f):
    """He rides the pad and does not move. Only his toes have heard it."""
    d, t, r = pad_tilt(f); p = pad_matrix(f) @ np.linalg.inv(R.mat4(np.eye(3), PAD)) @ [*HOME, 1.]; toe = 9. * A.pulse(f, 1.5, 1., 5.) + 17. * A.pulse(f, 25.2, 1., 9.)
    return {**PO.full('meditate'), 'head': (LEAN, 0, 0), 'torso': (8, 0, 0), 'pos': p[:3], 'rot': (t, 0, r), 'toeL': toe, 'toeR': .8 * toe}


def full_skin(fr):
    """His materials answer everything but the camera with a cheap version of themselves. Here we only ever see him in the mirror: always the full skin, lacquer and gold (and no green bounce on the pad)."""
    M = [o for o in fr.coll.all_objects if o.type == 'MESH']
    for o in M: o.visible_diffuse = False; o.visible_glossy = not o.name.startswith(('KATANA', 'SAYA'))      # (the hilt would hang in front of his mirrored chin like a pipe)
    for t in {m.name: m.node_tree for o in M for m in o.data.materials if m and m.node_tree}.values():
        for l in [l for l in t.links if l.from_node.type == 'LIGHT_PATH' and l.from_socket.name == 'Is Camera Ray' and l.to_node.type == 'MIX_SHADER']: q = l.to_socket; t.links.remove(l); q.default_value = 1.


def build(S):
    st = S.stage(); ram = S.ramen(); F = list(range(-1, S.dur + 1)); fr = S.frog(sit)
    sk = S.sticks(sticks); sk.rescale(BIG)
    S.camera(eye, tgt, lens=lens, focus=lambda f: EYE_L, fstop=lambda f: .62 + .60 * A.ramp(f, 24, 27) * (1 - A.ramp(f, 36, 43)))      # deeper focus while the picture is in pieces
    if not ram.floaters: return                                                              # no Blender here
    for o in [ram.noodles, ram.bed, ram.oil, ram.pad_meniscus] + ram.floaters + ram.toppings: o.hide_render = o.hide_viewport = True         # behind and below the picture: open dark water
    near = surface(S, ram, F); C.bake_matrix(ram.pad, F, np.array([pad_matrix(f) for f in F])); wet = floats(S, ram, F) + beads(S, ram, F)
    for o in wet: o.hide_render = o.hide_render or o.name == 'S04_FAT_6'                          # beside FAT_0 it gave the red lantern a pair of eyes (f36-42); only hidden, so that all the other drops stay where they are
    full_skin(fr); S.finish(fluid=False, light=False); lamps(S, st, ram, near, fr, sk, wet, F)


def emitter(name, color, fn, fr, limb=0.):
    from ..ramen import value
    m = C.Mat(name); k = value(m, 'k', 1.); g = m.math('POWER', m.math('SUBTRACT', 1., m.node('LayerWeight', Blend=.5)['Facing']), limb) if limb else 1.; m.surface(m.node('Emission', Color=color, Strength=m.math('MULTIPLY', k, g))['Emission']); m.mat.cycles.emission_sampling = 'NONE'; C.bake_curve(m.nt, 'nodes["k"].outputs[0].default_value', 0, fr, [fn(f) for f in fr]); return m.mat


AMBER, RED = (1., .30, .045), (1., .065, .018)
BOKEH = [(-1.00, -.34, .062, AMBER), (-.80, -.58, .052, AMBER), (-.55, -.42, .034, RED), (-.40, -.90, .046, AMBER), (.36, -.86, .040, AMBER), (1.03, -.60, .056, RED), (-.66, .26, .030, RED), (-1.02, .34, .040, AMBER)]      # the few lamps of the bar, far away in the water: a hot core in a soft halo: (x, y, radius) on the picture


def paper(fn, fr, H=30., ribs=21):
    """Red paper over bamboo hoops, a bulb behind it: hot in the middle, dark towards the limb."""
    from ..ramen import value, split
    m = C.Mat('s04_paper'); k = value(m, 'k', 1.); face = m.math('SUBTRACT', 1., m.node('LayerWeight', Blend=.5)['Facing']); x, y, z = split(m, m.coord('Object')); v = m.math('MULTIPLY_ADD', z, 1. / H, .5)
    line = lambda t, w: m.maprange(m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', t), .5)), .5 - w, .5, 1., .40, smooth=True); hoop = m.math('MULTIPLY', line(m.math('MULTIPLY', v, float(ribs)), .13), line(m.math('MULTIPLY', m.math('ARCTAN2', y, x), 8. / (2 * math.pi)), .022))
    ends = m.maprange(m.math('ABSOLUTE', m.math('SUBTRACT', v, .5)), .40, .47, 1., .35, smooth=True); g = m.math('MULTIPLY', m.math('MULTIPLY', k, hoop), ends)
    red = m.node('Emission', Color=(1., .020, .009), Strength=m.math('MULTIPLY', g, m.maprange(face, 0., .8, .22, 1.05, smooth=True)))['Emission']; hot = m.node('Emission', Color=(1., .055, .013), Strength=m.math('MULTIPLY', g, m.math('MULTIPLY', m.math('POWER', face, 4.), .95)))['Emission']
    m.surface(m.node('AddShader', _0=red, _1=hot)['Shader']); m.mat.cycles.emission_sampling = 'NONE'; C.bake_curve(m.nt, 'nodes["k"].outputs[0].default_value', 0, fr, [fn(f) for f in fr]); return m.mat


def lantern(st, fn, M, fr):
    """The red lantern of the bar itself, but with plain paper and on its own dimmer (its lettering, upside down and bent by the swell, grins like a pumpkin)."""
    o = st.ob['AKACHOCHIN']; C.bake_matrix(o, fr, M)
    for c in o.children:
        c.hide_render = c.name.endswith('_glint')
        if c.name.endswith('_paper'): c.data = c.data.copy(); c.data.materials[0] = paper(fn, fr)


def card(name, V, k, n, lights, fr):
    """A soft card that only the water sees. lights = [(colour, strength(f)), ...]"""
    from ..ramen import grid_faces, value
    m = C.Mat(name); sh = None; k = k if isinstance(k, (list, tuple)) else [k] * len(lights)
    for i, (col, fn) in enumerate(lights):
        g = m.attr(f'a{i}')['Fac']; q = value(m, f'k{i}', 1.); C.bake_curve(m.nt, f'nodes["k{i}"].outputs[0].default_value', 0, fr, [fn(f) for f in fr]); e = m.node('Emission', Color=col, Strength=m.math('MULTIPLY', q, g))['Emission']; sh = e if sh is None else m.node('AddShader', _0=sh, _1=e)['Shader']
    m.surface(sh); m.mat.cycles.emission_sampling = 'NONE'; o = C.mesh_obj(name, V, grid_faces(*n, wrap=False), None, m.mat, attrs={f'a{i}': a.ravel() for i, a in enumerate(k)}); o.visible_camera = o.visible_diffuse = o.visible_shadow = o.visible_transmission = False; return o


ss = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
def around(f, d=75., margin=4., reach=105.):
    """A card all round picture f (right, below, left; not above, where the pad is): still water stays dark, but any slope looks past the edge of the picture and flashes. Two patterns: a near one, and one that starts farther out and only answers steep waves."""
    E, r, u, w, h = view(f); v, p = np.meshgrid(np.linspace(0, 1, 49) ** 1.5, np.radians(np.linspace(-25, 205, 93)), indexing='ij'); c, q = np.cos(p), np.sin(p); t0 = np.arctan(np.minimum(h / np.maximum(abs(c), 1e-6), h * 1072 / 2560 / np.maximum(abs(q), 1e-6))); t = t0 + np.radians(margin + reach * v)
    V = E + d * (np.cos(t)[..., None] * w + np.sin(t)[..., None] * (c[..., None] * r - q[..., None] * u)); lit = .22 + sum(a * np.exp(-((np.degrees(p) - q) / b) ** 2) for q, b, a in ((-6, 9, .8), (22, 7, .6), (41, 5, 1.), (66, 12, .75), (92, 5, 1.), (112, 9, .7), (139, 6, 1.), (160, 9, .6), (186, 8, .9)))      # not a flat light: the lamps and windows of a street
    v = v * reach; lit = lit * ss(np.minimum(p + math.radians(25), math.radians(205) - p) / .45); return (V * [1, 1, -1] + [0, 0, 2 * Z]).reshape(-1, 3), [lit * ss((v - a) / 5.) * np.exp(-(np.maximum(v - a, 0) / b) ** 2) for a, b in ((1., 14.), (7., 13.))], (49, 93)
def behind(f, d=100.): y, x = np.meshgrid(np.linspace(-2.8, 2.8, 25), np.linspace(-2.2, 2.2, 25), indexing='ij'); return np.array([mir(f, a, b, d) for a, b in zip(x.ravel(), y.ravel())]), ss((1 - abs(x) / 2.2) / .3) * ss((1 - abs(y) / 2.8) / .3), (25, 25)


def lamps(S, st, ram, near, fr, sk, wet, F):
    import bpy
    rings, fat = [o for o in wet if o.name.startswith('FLOAT')], [o for o in wet if not o.name.startswith('FLOAT')]
    from mathutils import Matrix
    from .. import timeline as TL
    from ..stage import ball
    st.time(TL.START['s04'] / 24.); H = np.array([0, -5.25, 8.7]); frog = [o for o in fr.coll.all_objects if o.type == 'MESH']; poles = list(sk.ob.values()); [setattr(o, 'visible_camera', False) for o in poles]; pad = [ram.pad] + list(ram.pad.children)
    for n in ('AKACHOCHIN', 'GARLAND', 'BARLAMP', 'PENDANT', 'KIT', 'HAZE', 'POT_STEAM', 'TEA_STEAM'): st.show(n, False)
    st.set(KEY__W=500., KEY__color=(1., .52, .22), LAMP__W=0., GLINT__W=0., RIM_L__W=300., RIM_R__W=0., KICK__W=0., KICK2__W=0., FILL__W=20., FILL__color=(1., .7, .5), BOUNCE__W=0., EYE__W=0., st_amb=.4)
    for n in ('KEY', 'RIM_L', 'FILL'): st._link(st.lights[n], frog + poles + [near, ram.broth, ram.bowl], 'EXCLUDE')

    def lamp(name, pos, aim, size, W, color, on, k=None, block=None):
        o = st._light(name, 'DISK'); L = o.data; L.size, L.energy, L.color = size, W, color; o.matrix_world = Matrix(C.look_at(np.asarray(pos, float), np.asarray(aim, float)).tolist()); st._link(o, on)
        if k: C.bake_curve(L, 'energy', 0, F, [W * k(f) for f in F])
        if block: c = bpy.data.collections.new('BL_' + name); [c.objects.link(q) for q in block]; o.light_linking.blocker_collection = c
        return o
    lamp('M_KEY', H + [-8, -5, 3.5], H, 4., 6000., (1., .66, .36), frog, warm); lamp('M_RED', H + [9., 2., 1.], H, 5., 3000., (1., .085, .025), frog, warm); lamp('M_RED_P', H + [9., 2., 1.], H - [0, 0, 1.6], 5., 700., (1., .085, .025), pad, warm); lamp('M_RIM', H + [8, 3, 1.], H, 4., 4200., (.16, .62, .78), frog, cold); lamp('M_FILL', H + [2, -8, -1.], H, 6., 200., (1., .7, .5), frog, warm)
    clear = [o for o in frog if not o.name.startswith(('KATANA', 'SAYA'))]
    lamp('M_SOUP', H + [-1.5, -5.5, -7.], H, 7., 700., (1., .78, .44), frog, warm, block=clear)                                  # what the bright soup throws back up into his face: green lids with one dark line, not sunglasses
    helmet = [o for o in frog if o.name == 'KABUTO']; lamp('M_MOON', H + [-2.5, -7., -6.8], H + [0, -.6, .3], 6., 2400., (1., .74, .42), helmet, warm, block=helmet)      # from under the water, where the mirrored lens is: the crescent answers with its whole face, a moon and not a wire
    lamp('P_RIM', H + [9, 1, 3.], H, 4., 2600., (.16, .62, .78), poles, cold); lamp('P_RIM_B', H + [-8., -4., 1.5], H + [-1.5, -2., 0], 2.5, 900., (.16, .62, .78), poles, cold); lamp('M_PAD', (-3., -8.2, 13.5), (0, -4.6, 7.), 1.8, 270., (1., .88, .74), pad, warm); lamp('M_PAD_C', (9., -3., 12.), (0, -5., 7.), 4., 300., (.20, .62, .80), pad, cold); lamp('M_WET', (-9., 2., 13.), (0, -7., 6.7), 3.4, 520., (1., .60, .30), fat, warm); lamp('M_RINGS', (-6., -12., 14.), (0, -7., 6.7), 5., 260., (1., .72, .42), rings, warm); lamp('M_WET_C', (10., 1., 12.), (0, -7., 6.7), 3., 260., (.20, .62, .80), wet, cold)
    # the red lantern hangs beside the reflection (leaning towards us, so that the water shows it from the side); the second blow sets it swinging, and in the last picture it stands behind the right pole
    a, b = mir(0, .69, -.12, 52.), mir(47, .58, -.16, 52.); sw = lambda f: math.exp(-(f - 24) / 15.) * math.sin((f - 24) * .42) if f > 24 else 0.
    lantern(st, lambda f: .85 * warm(f) * (1 - .42 * A.ramp(f, 30, 46)), np.array([R.mat4(R.pyr((36., 0, 5. + 7. * sw(f))) * .62, A.lerp(a, b, A.ramp(f, 20, 47, 'io')) + [5. * sw(f), 0, 0]) for f in F]), F); st.thump(0, .35); st.thump(24, .9)
    for i, (x, y, r, col) in enumerate(BOKEH):                                               # the second blow puts them out, one after the other
        out = lambda f, i=i: (1 - .35 * A.pulse(f, 0, .5, 6)) * (1 - A.ramp(f, 24.5 + (i * 5 % 7) * .6, 26 + (i * 5 % 7) * .6, 'lin')); V, Q, _ = ball(r * 60. * 18 / 28.3 * 1.2, 32, 20); o = C.mesh_obj(f'S04_BOKEH_{i}', V + mir(10, x, y, 60.), Q, None, emitter(f'S04_BOKEH_{i}', col, lambda f: 7. * out(f), F, limb=10.)); o.visible_shadow = False; C.bake_visible(o, F, [out(f) > .004 for f in F])      # (a dead lamp would stand there as a black egg)
    card('S04_SKY', *around(12), [((1., .46, .14), lambda f: 3.6 * (1 - A.ramp(f, 22, 26))), ((.16, .60, .80), lambda f: 2.0 * A.ramp(f, 23, 26))], F)
    card('S04_NIGHT', *behind(40), [((.05, .30, .40), lambda f: .16 * A.ramp(f, 26, 44))], F)
