"""s01 Golden sea (120 f). An ocean at dawn, before history: a sun in the mist, a cliff, and in front of the sun, alone, a samurai.
Everything is soup: the sun is the yolk of EGG_A, the cliff the noodle nest, the islet his own narutomaki, both shrunk to a sixth. Nobody may notice before the last second.

s01 and s02 are one flight on one clock (t = frame + 120 in s02), so the cut between them cannot be seen. This file holds what both need:
  flight(t)   the lens;  sun(t) the middle of the sun, later of the yolk;  him(t) ground point and scale of the samurai
  Dawn(S)     the illusion, and its undoing: a sky dome inside the bowl, distance haze written into every material in the colour of the sky behind it, a yolk that burns,
              fine wind waves on the broth. `flood` lets the haze swallow everything but him and the sun; when it lifts, sea has become soup."""
import math
import bpy
import numpy as np
from mathutils import Matrix
from .. import anim as A, core as C, poses as PO, rig as R, timeline as TL
from .. import fluid as FL, fx as FX
from ..ramen import group, value

SHOT = dict(id='s01', dur=120, mood='calm')
EVENTS = []
MOVING = ((112, 119),)                                   # motion blur: only when the crane pulls up

# ---- the flight -------------------------------------------------------------------------------------------------------------------------------
ASP, LENS = 2560 / 1072, 35.
HOME = np.array([0., C.PAD_POS[1] + .1, C.PAD_TOP])
SUN = np.array([5.40, .65, 7.60])                       # where the yolk stands as a sun ...
EGG = np.array([5.0, .42, 7.75])                        # ... and where it really lies (measured again from the mesh in Dawn)
HIM, SMALL = np.array([4.70, -.30, C.BROTH_Z]), .162    # where he sits on the horizon, and how small
YAW = -14.                                              # he sits turned a little towards the lens (as in s03)
RISE, GROW, TURN = (114., 174.), (130., 164.), (138., 160.)     # the crane leaves the sea; he grows (inside the haze); the egg lies down again
FLOOD, LIFT = (130., 146.), 160.                         # the haze swallows everything but him and the sun, and lets go again


def ss(x, a=0., b=1.): x = min(1., max(0., (x - a) / (b - a))); return x * x * x * (x * (6 * x - 15) + 10)


def sun_(t): return SUN + (EGG - SUN) * ss(t, *TURN) + np.array([0, 0, .55 * ss(t, 126, 142) * (1 - ss(t, 146, 168))])
def sun(t): return sun_(t) + np.array([.10, .10, 1.7]) * ss(t, 140, 156) * (1 - ss(t, 154, 176))      # inside the haze it stands high over his shoulder, then it sets into the bowl


def eye(t):
    w = ss(t, *RISE); q = (t - 60) / 60.; g = q * abs(q) * (q > 0)
    sea = np.array([-.55 - .70 * q - .10 * g, -7.92 - .17 * q - .10 * g, 7.27 + .045 * q + .05 * max(q, 0) ** 2])            # hardly moving, a hand's breadth above the swell; sideways, so that he slides in front of the sun
    u = math.exp(-max(t - 165, -60) / 36.); d = 47. - 19. * u + .02 * (t - 165); a = math.radians(238. + 7. * u); return sea * (1 - w) + np.array([d * math.cos(a), d * math.sin(a), 15. + 5. * u]) * w


def him(t):
    """His ground point (without the swell) and scale. In between he grows in the eye of the lens: the logarithm of his size in the picture moves, not his size in the bowl."""
    w = ss(t, *GROW)
    if w <= 0: return HIM + [0, 0, SMALL * (C.PAD_TOP - C.BROTH_Z)], SMALL
    if w >= 1: return HOME.copy(), 1.
    e = eye(t); P0 = HIM + [0, 0, SMALL * (C.PAD_TOP - C.BROTH_Z)]; P = P0 + (HOME - P0) * w; far = lambda p, s: np.linalg.norm(p + [0, 0, 1.6 * s] - e); s = 1.
    k = math.exp((1 - w) * math.log(SMALL / far(P0, SMALL)) + w * math.log(1. / far(HOME, 1.)))
    for _ in range(8): s = k * far(P, s)
    return P, s


def _ndc(p, e, az, el): f = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]); r = np.array([math.sin(az), -math.cos(az), 0]); q = p - e; h = 18 / LENS * (q @ f); return np.array([q @ r / h, q @ np.cross(r, f) / h * ASP])


def to_him(t): P, s = him(t); return A.norm(P + [0, 0, 1.9 * s] - eye(t))


def flight(t):
    """Eye and view direction: the lens is tied to the pair he + sun, which hardly moves in the picture while the world around it changes its size."""
    e = eye(t); P, s = him(t); S = sun_(t); c = P + [0, 0, 1.9 * s]; k = ss(t, 118, 208); tx, ty = .36 - .025 * k, -.12 - .04 * k; m = A.norm(S - e) + A.norm(c - e); az, el = math.atan2(m[1], m[0]), math.atan2(m[2], math.hypot(m[0], m[1]))
    for _ in range(12): q = (_ndc(S, e, az, el) + _ndc(c, e, az, el)) / 2; az += (tx - q[0]) * 18 / LENS * .9 / math.cos(el); el -= (ty - q[1]) * 18 / LENS / ASP * .9
    return e, e + 10. * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def breath(g):
    """His breath on s03's clock (g = 0 on its first frame, end of an exhale): in, a held moment, out, 46 frames."""
    g = (g - 3.) % 46.; return A.lerp(.05, .75, A.ramp(g, 0, 17, 'io')) - .03 * A.ramp(g, 17, 23) - .67 * A.ramp(g, 23, 46, 'io')


# ---- the illusion ------------------------------------------------------------------------------------------------------------------------------
HALO, GLOW = (1., .42, .045), (1., .36, .035)


def _dawn_group():
    """Node group DAWN. Sky / Haze = radiance of the dawn along the current ray, Air = how much of it lies in front of the shading point (AirHim, AirSun, AirCliff, AirSea: the same for him, for the sun ...). The colours depend on the ray alone, so two surfaces that are both lost in the haze look the same: things can come and go behind it. Named values are the knobs."""
    if 'DAWN' in bpy.data.node_groups: return bpy.data.node_groups['DAWN']
    def fill(m, i, o):
        X = m.math; V = lambda n, v=0.: value(m, n, v); mul = lambda *a: a[0] if len(a) == 1 else X('MULTIPLY', a[0], mul(*a[1:])); add = lambda a, b: X('ADD', a, b); sub = lambda a, b: X('SUBTRACT', a, b); vec = lambda x, y, z: m.node('CombineXYZ', X=x, Y=y, Z=z)['Vector']; scl = lambda v, k: m.vmath('SCALE', v, k); plus = lambda a, b: m.vmath('ADD', a, b)
        P = m.node('NewGeometry')['Position']; d = scl(m.node('NewGeometry')['Incoming'], -1.); x, y, z = (m.node('SeparateXYZ', Vector=d)[k] for k in 'XYZ'); sky, flow = V('sky', 1.), V('flow')
        SZ = V('sz', SUN[2]); q_sun = m.vmath('SUBTRACT', vec(V('sx', SUN[0]), V('sy', SUN[1]), SZ), P); per = m.vmath('LENGTH', m.vmath('SUBTRACT', q_sun, scl(d, m.vmath('DOT_PRODUCT', q_sun, d, out=1))), out=1)          # how far this ray misses the middle of the sun, cm
        base = m.ramp(m.maprange(z, 0., .62), [(0., (.230, .088, .012)), (.06, (.170, .064, .012)), (.15, (.080, .037, .016)), (.25, (.030, .026, .026)), (.38, (.010, .022, .034)), (.60, (.003, .015, .030)), (1., (.001, .008, .019))])
        base = m.mix(mul(m.maprange(mul(per, V('reach', 1.)), 2.2, 9.5, 0., 1., smooth=True), V('slate', .85)), base, m.ramp(m.maprange(z, -.1, .4), [(0., (.030, .038, .054)), (.5, (.024, .031, .048)), (1., (.008, .015, .030))]))                          # away from the sun the gold dies into slate
        per_ = mul(per, V('reach2', 1.)); e = lambda k: X('EXPONENT', mul(per_, -k)); glow = plus(scl(HALO, mul(e(.95), V('halo', 1.8))), scl(GLOW, mul(e(.30), V('glow', .34))))
        n = m.node('TexNoise', dict(noise_dimensions='3D'), Vector=vec(mul(X('ARCTAN2', y, x), 3.2), add(mul(z, V('bands', 34.)), flow), V('drift')), Scale=1., Detail=7., Roughness=.60, Distortion=.6)['Fac']; st = m.maprange(n, .32, .68, .45, 1.55, smooth=True)          # torn bands of cloud, for the sky
        q = m.node('SeparateXYZ', Vector=scl(m.vmath('SUBTRACT', d, vec(V('bx'), V('by', 1.), V('bz'))), V('bk', 5.))); n = m.node('TexNoise', dict(noise_dimensions='3D'), Vector=vec(q['X'], q['Y'], add(mul(q['Z'], 1.7), mul(flow, .22))), Scale=1., Detail=5., Roughness=.52, Distortion=.35)['Fac']          # soft billows, for the flood: they shrink towards him as the lens pulls back and sink as it rises
        w = V('billow'); st = add(mul(st, sub(1., w)), mul(m.maprange(n, .30, .70, .74, 1.36, smooth=True), w)); full = scl(plus(base, glow), mul(st, sky)); full = m.mix(V('steamy'), full, scl((1.62, 1.02, .60), m.vmath('DOT_PRODUCT', full, (.2126, .7152, .0722), out=1))); dim = scl(plus(base, scl(glow, V('haze_glow', .6))), mul(add(.7, mul(st, .3)), V('haze', .6), sky))
        zs = add(m.node('SeparateXYZ', Vector=P)['Z'], mul(z, m.vmath('DOT_PRODUCT', q_sun, d, out=1))); up = m.maprange(sub(zs, SZ), -1.1, 1.1); cut = V('cut', 6.83); disc = mul(m.maprange(per, 1.075, 1.125, 1., 0., smooth=True), m.maprange(zs, cut, add(cut, .16), smooth=True))
        burn = scl(m.mix(up, (1., .230, .008), (1., .600, .060)), mul(V('fire', 3.), add(1., mul(m.node('LightPath')['Is Glossy Ray'], 1.5)), m.maprange(up, 0., .55, .30, 1., smooth=True), add(.45, mul(st, .55)))); haze = m.mix(V('even'), dim, full)
        o('Disc', disc); o('Sun', burn); o('Sky', full); o('Haze', haze); o('Behind', m.mix(disc, m.mix(m.maprange(zs, add(cut, .045), add(cut, .075), smooth=True), haze, full), burn)); o('Ghost', V('ghost'))
        clear = mul(X('EXPONENT', mul(X('MAXIMUM', sub(m.node('CameraData')['View Distance'], V('air_from', 3.)), 0.), V('air', .10), -1.)), sub(1., V('flood'))); a = sub(1., clear)
        a = X('MINIMUM', X('MAXIMUM', add(a, mul(sub(st, 1.), a, clear, V('ragged'))), 0.), 1.); a = mul(a, sub(1., m.node('LightPath')['Is Diffuse Ray']))          # ragged: it thickens and lifts in streaks
        up = m.maprange(X('DIVIDE', sub(m.node('SeparateXYZ', Vector=P)['Z'], V('hz', 7.)), V('hs', 1.)), .1, 1.3, 1., 0., smooth=True); h = V('him', .25); h = add(h, mul(sub(1., h), up, V('low')))          # the mist lies low: it takes his islet and his knees first
        # mist on the water: thin above, thick below (scale height fog_h), torn into drifting banks; the feet of the cliff and the horizon drown in it. It opens around him
        D = m.node('CameraData')['View Distance']; H = V('fog_h', .35); z0, z1 = X('MAXIMUM', V('eye_z', .6), 0.), X('MAXIMUM', sub(m.node('SeparateXYZ', Vector=P)['Z'], C.BROTH_Z), 0.); lo, dh = X('MINIMUM', z0, z1), X('MAXIMUM', X('ABSOLUTE', sub(z1, z0)), .01); ex = lambda v: X('EXPONENT', X('DIVIDE', mul(v, -1.), H)); thick = X('DIVIDE', mul(sub(ex(lo), ex(add(lo, dh))), H), dh)
        MT, MU = V('mist_t'), V('mist_u')
        def bank(k, sc, w): q = m.node('SeparateXYZ', Vector=m.vmath('SUBTRACT', P, scl(d, mul(D, k)))); return m.maprange(m.node('TexNoise', dict(noise_dimensions='3D'), Vector=vec(add(mul(q['X'], sc), mul(MT, w)), add(mul(q['Y'], sc), mul(MU, w * .4)), mul(q['Z'], sc * 1.5)), Scale=1., Detail=4., Roughness=.55, Distortion=.4)['Fac'], .40, .62, 0., 1., smooth=True)
        q = m.vmath('SUBTRACT', vec(V('hx'), V('hy'), V('hz2', 7.)), P); r = m.vmath('LENGTH', m.vmath('SUBTRACT', q, scl(d, m.vmath('DOT_PRODUCT', q, d, out=1))), out=1); gap = sub(1., mul(V('open'), m.maprange(r, .25, 2.4, 1., 0., smooth=True)))
        fog = mul(V('fog'), thick, X('MAXIMUM', sub(D, 3.2), 0.), add(.14, mul(.86, add(mul(bank(.25, 1.1, 1.), .55), mul(bank(.62, 1.9, 1.7), .45)))), gap); fog = sub(1., X('EXPONENT', mul(fog, -1.))); fog = mul(fog, sub(1., m.node('LightPath')['Is Diffuse Ray'])); both = lambda v, k=1.: sub(1., mul(sub(1., mul(a, v)), sub(1., mul(fog, k))))
        for k, v, w in (('Air', 1., 1.), ('AirHim', h, .25), ('AirSun', V('sunny'), 0.), ('AirCliff', V('cliff', .75), 1.), ('AirSea', V('sea', .30), 1.)): o(k, both(v, w))
    return group('DAWN', [], [(k, 'Color', 0) for k in ('Sky', 'Haze', 'Sun', 'Behind')] + [(k, 'Float', 0) for k in ('Air', 'AirHim', 'AirSun', 'AirCliff', 'AirSea', 'Disc', 'Ghost')], fill)


def _open(mat):
    """The node DSL on an existing material, plus the closure that now feeds its output."""
    m = C.Mat.__new__(C.Mat); m.mat, m.nt = mat, mat.node_tree; m.out = next(n for n in m.nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output); l = m.out.inputs['Surface'].links; return m, l[0].from_socket if l else None


class Dawn:
    """The illusion over S._ramen (stage and ramen must exist). Every knob is a function of the global clock t."""
    KNOBS = dict(
        sx=lambda t: sun(t)[0], sy=lambda t: sun(t)[1], sz=lambda t: sun(t)[2], reach=lambda t: 10.6 / np.linalg.norm(sun(t) - eye(t)), reach2=lambda t: 1.35 * (10.6 / np.linalg.norm(sun(t) - eye(t))) ** .6,
        air=lambda t: .30 - .20 * A.ramp(t, 20, 100, 'io') if t < 150 else .22 * math.exp(-max(t - LIFT, 0.) / 9.), flood=lambda t: ss(t, *FLOOD) * (1 - ss(t, LIFT - 8, LIFT + 2)), even=lambda t: ss(t, FLOOD[0] - 6, FLOOD[1]), ragged=lambda t: .9 * ss(t, LIFT - 10, LIFT),
        sky=lambda t: 1. + .50 * ss(t, *FLOOD) - .95 * ss(t, LIFT + 6, LIFT + 44), halo=lambda t: 1.8 - 1.3 * ss(t, LIFT - 10, LIFT + 12), drift=lambda t: t * .0016, flow=lambda t: 16. * ss(t, 116, 196), billow=lambda t: ss(t, FLOOD[0] - 4, FLOOD[1]),
        bx=lambda t: to_him(t)[0], by=lambda t: to_him(t)[1], bz=lambda t: to_him(t)[2], bk=lambda t: 4.2 * math.exp(.9 * ss(t, 124, 200)), hz=lambda t: him(t)[0][2], hs=lambda t: him(t)[1],
        him=lambda t: .25 + .07 * ss(t, *FLOOD) + .68 * ss(t, LIFT + 26, LIFT + 60), low=lambda t: ss(t, FLOOD[0], FLOOD[1]) * (1 - ss(t, LIFT + 26, LIFT + 60)), sunny=lambda t: .30 * ss(t, *FLOOD) + .70 * ss(t, LIFT + 26, LIFT + 60), ghost=lambda t: .93 * (1 - A.ramp(t, 36, 52, 'io')),
        fog=lambda t: .9 * (1 - ss(t, FLOOD[0], FLOOD[1])), fog_h=lambda t: .30, eye_z=lambda t: eye(t)[2] - C.BROTH_Z, mist_t=lambda t: -t * .012, mist_u=lambda t: t * .012, hx=lambda t: him(t)[0][0], hy=lambda t: him(t)[0][1], hz2=lambda t: him(t)[0][2] + .3 * him(t)[1] / SMALL, open=lambda t: .97 * A.ramp(t, 34, 92, 'io'),
        cut=lambda t: 6.83 - 2. * ss(t, FLOOD[0], FLOOD[1]), fire=lambda t: 3. - 2.0 * ss(t, LIFT - 6, LIFT + 24),
        slate=lambda t: .9 - .45 * ss(t, FLOOD[0], FLOOD[1]),
        steamy=lambda t: .46 * ss(t, LIFT - 14, LIFT + 12),                                                              # the gold of the dawn pales into steam
        cliff=lambda t: .75 + .25 * ss(t, FLOOD[0] - 4, FLOOD[1]), sea=lambda t: .30 + .70 * ss(t, FLOOD[0] - 4, FLOOD[1]))

    def __init__(s, S, **knobs):
        s.S, s.T = S, TL.START[S.id]; s.fr = list(range(S.f0 - 1, S.f1 + 2)); s.t = [f + s.T for f in s.fr]; s.done = set(); ram = S._ramen; s.egg = ram.ob['EGG_A']
        s.measure(); s.G = _dawn_group()
        for k, fn in {**s.KNOBS, **knobs}.items(): s.key(s.G, k, fn)
        for n in ('noodle', 'chashu1', 'chashu2', 'chashu3'): s.air(ram.mat[n], 'AirCliff')
        s.sun(ram); s.sea(ram.mat['broth']); s.air(ram.mat['naruto'], 'AirHim'); s.air(ram.mat['scallion'], 'AirCliff'); s.air(ram.mat['film'], 'AirSea'); s.dome(ram)

    def measure(s):
        """Where the yolk really lies: the flight is tied to it."""
        d = s.egg.data; V = C.get_verts(d); a = np.empty(len(V), np.float32); d.attributes['s'].data.foreach_get('value', a); s.y = V[int(np.argmin(a))]; s.M0 = np.array(s.egg.matrix_basis); EGG[:] = s.M0[:3, :3] @ s.y + s.M0[:3, 3]

    def key(s, nt, name, fn): C.bake_curve(nt, f'nodes["{name}"].outputs[0].default_value', 0, s.fr, [float(fn(t)) for t in s.t])
    def g(s, m): return m.node('Group', dict(node_tree=s.G))

    def air(s, mat, which='Air', col='Haze'):
        if mat.name in s.done or not mat.use_nodes: return
        m, src = _open(mat)
        if src is None: return
        s.done.add(mat.name); g = s.g(m); em = lambda c: m.node('Emission', Color=g[c], Strength=1.)['Emission']; out = m.mixshader(g[which], src, em(col)); m.surface(m.mixshader(g['Ghost'], out, em('Behind')) if which == 'AirHim' and s.T == 0 else out); return m

    def sun(s, ram):
        """The yolk burns: a perfect disc, cut by the true horizon; white and skin of the egg are not there yet. `real` turns it back into an egg."""
        egg = s.egg; mt = egg.data.materials[0].copy(); mt.name = 'egg_sun'; egg.data = egg.data.copy(); egg.data.materials[0] = mt; m, src = _open(mt); g = s.g(m); X = m.math; em = lambda c: m.node('Emission', Color=g[c], Strength=1.)['Emission']; hz = lambda sh, k, c: m.mixshader(k, sh, em(c)); yolk = X('LESS_THAN', m.attr('s')['Fac'], 2.)
        m.surface(m.mixshader(value(m, 'real', 0.), m.mixshader(X('MULTIPLY', g['Disc'], yolk), m.node('BsdfTransparent')['BSDF'], hz(em('Sun'), g['AirSun'], 'Sky')), hz(src, m.mix(yolk, g['Air'], g['AirSun']), 'Haze'))); s.sunmat = mt; s.key(mt.node_tree, 'real', lambda t: ss(t, LIFT + 8, LIFT + 34))
        # the egg stands on its edge and faces the lens; TURN lays it back where it belongs
        y, M0 = s.y, s.M0; k = np.linalg.norm(M0[:3, 0]); e = eye(60); n = A.norm(np.array([e[0] - SUN[0], e[1] - SUN[1], 0.])); u = np.array([0, 0, 1.]); up_ = np.stack([A.norm(np.cross(u, n)), u, n], 1)
        q0, q1 = Matrix(up_.tolist()).to_quaternion(), Matrix((M0[:3, :3] / k).tolist()).to_quaternion(); q1 = -q1 if q0.dot(q1) < 0 else q1; Ms = []
        for t in s.t: w = ss(t, *TURN); Q = np.array(q0.slerp(q1, w).to_matrix()) * k; M = np.eye(4); M[:3, :3] = Q; M[:3, 3] = sun(t) - Q @ y; Ms.append(M)
        C.bake_matrix(egg, s.fr, np.array(Ms))

    def sea(s, mat):
        """Cat's-paws: a slope field far finer than the simulated swell, added to the normal of the broth: it turns the mirror of the sun into a path of glints. And no floor under the mirror (`abyss`)."""
        s.air(mat, 'AirSea'); m = _open(mat)[0]; X = m.math; nz = next(n for n in m.nt.nodes if n.type == 'BSDF_GLOSSY').inputs['Normal'].links[0].from_node; src = nz.inputs[0].links[0].from_socket; P = m.node('SeparateXYZ', Vector=m.node('NewGeometry')['Position']); T, K = value(m, 'cats', 0.), value(m, 'fine', 0.)
        e = eye(60); a = math.atan2(SUN[1] - e[1], SUN[0] - e[0]); c, q_ = math.cos(a), math.sin(a); u = X('ADD', X('MULTIPLY', P['X'], c), X('MULTIPLY', P['Y'], q_)); v = X('SUBTRACT', X('MULTIPLY', P['Y'], c), X('MULTIPLY', P['X'], q_)); out = None         # u runs away from the lens: crests lie across the view
        for f, sp, amp, w in ((3.1, .9, .62, 0.), (7.3, 1.6, .50, 3.7), (16., 2.6, .36, 9.1)):
            n = m.node('TexNoise', dict(noise_dimensions='3D', normalize=True), Vector=m.node('CombineXYZ', X=X('MULTIPLY', u, f), Y=X('MULTIPLY', v, f * .42), Z=X('ADD', X('MULTIPLY', T, sp), w))['Vector'], Scale=1., Detail=2., Roughness=.5, Distortion=.3)['Color']; q = m.vmath('SCALE', m.vmath('SUBTRACT', n, (.5, .5, .5)), amp); out = q if out is None else m.vmath('ADD', out, q)
        q = m.node('SeparateXYZ', Vector=m.vmath('SCALE', out, K)); du, dv = q['X'], X('MULTIPLY', q['Y'], .5); w = m.node('CombineXYZ', X=X('SUBTRACT', X('MULTIPLY', du, c), X('MULTIPLY', dv, q_)), Y=X('ADD', X('MULTIPLY', du, q_), X('MULTIPLY', dv, c)), Z=0.)['Vector']
        m.nt.links.new(m.vmath('ADD', src, w), nz.inputs[0]); gl = next(n for n in m.nt.nodes if n.type == 'BSDF_GLOSSY').outputs[0]; mx = next(l.to_node for l in m.nt.links if l.from_socket == gl and l.to_node.type == 'MIX_SHADER'); body = mx.inputs[1].links[0].from_socket; m.nt.links.new(m.mixshader(value(m, 'abyss', 0.), body, m.node('BsdfDiffuse', Color=(.030, .013, .004))['BSDF']), mx.inputs[1])
        s.broth = m.nt; s.key(m.nt, 'cats', lambda t: t / 24.); s.key(m.nt, 'fine', lambda t: 2. * (1 - ss(t, 144, 156))); s.key(m.nt, 'abyss', lambda t: .92 * (1 - ss(t, 144, 156))); s.key(m.nt, 'time', lambda t: .5 * t / 24.); s.key(m.nt, 'swell', lambda t: .03 - .018 * ss(t, 144, 156)); s.key(m.nt, 'haze', lambda t: .10 + .14 * ss(t, 144, 156)); s.key(s.S._ramen.knob('KAERU_DEPTH', 'density')[0], 'density', lambda t: 3. - 2. * ss(t, 144, 156))          # nobody looks through this water yet

    CARDS = ('st_haze', 'st_steam', 'st_glint', 'st_halo', 'st_moon')

    def all(s, *colls):
        """The whole set goes into the haze: solid things take its colour, cards of light and vapour simply fade."""
        for o in (o for c in colls for o in c.all_objects if o.type == 'MESH'):
            for sl in o.material_slots:
                if sl.material is None or sl.material.name in s.done or sl.material in (s.sky.data.materials[0], s.sunmat): continue
                if sl.material.name.startswith(s.CARDS): m, src = _open(sl.material); s.done.add(sl.material.name); m.surface(m.mixshader(s.g(m)['Air'], src, m.node('BsdfTransparent')['BSDF']))
                else: s.air(sl.material)

    def unseen(s, st):
        """What the dawn hides completely: the bar, and every topping that is not sun or cliff. Off as long as the dome stands (an empty set is also a fast one)."""
        r = s.S._ramen; return [o for o in st.coll.all_objects if o.type == 'MESH' and not o.hide_render] + [r.ob[n] for n in ('EGG_B', 'NORI_1', 'NORI_2', 'NORI_3', 'MENMA', 'NARUTO_2', 'SCALLIONS', 'SESAME')] + list(r.floaters) + [r.oil, r.oil_sea]

    def dome(s, ram):
        m = C.Mat('dawn_sky'); g = s.g(m); m.surface(m.mixshader(X_(m), m.node('BsdfTransparent')['BSDF'], m.node('Emission', Color=g['Sky'], Strength=1.)['Emission'])); m.mat.diffuse_color = (.5, .3, .2, .1); a = np.linspace(0, math.pi / 2, 16)
        V, F, _ = C.revolve([(9.28, 6.2), (9.28, 9.)] + [(9.28 * math.cos(q), 9. + 13 * math.sin(q)) for q in a[1:-1]] + [(.001, 22.)], 96); s.sky = o = C.mesh_obj('DAWN_SKY', V, [tuple(reversed(q)) for q in F], ram.coll, m.mat); o.visible_diffuse = o.visible_shadow = o.visible_volume_scatter = False
        for q in (m.mat, s.sunmat): q.cycles.emission_sampling = 'NONE'

    # -- he ---------------------------------------------------------------------------------------------------------------------------
    def seat(s, fr, rip):
        """Hang the (baked) frog and a copy of his narutomaki on one empty that carries him from the horizon to his real place."""
        ram = s.S._ramen; E = fr.miniature(1., (0, 0, 0), 0.); isle = ram.pad.copy(); isle.animation_data_clear(); isle.hide_render = isle.hide_viewport = False; ram.coll.objects.link(isle); isle.name = 'ISLET'; C.parent(isle, E); M0 = np.array(ram.pad.matrix_basis); pm = [rip.pad_matrix(min(max(f, rip.f0), rip.f1)) for f in s.fr]; C.bake_matrix(isle, s.fr, np.array([q @ M0 for q in pm]))
        e = eye(110); face = math.degrees(math.atan2(e[1] - HIM[1], e[0] - HIM[0])) + 90. - YAW; face = (face + 180) % 360 - 180; Ms = []
        for f, t in zip(s.fr, s.t):
            P, k = him(t); w = ss(t, *GROW); q = min(max(f, rip.f0), rip.f1); P = P + [0, 0, (1 - w) * (np.mean([rip.height(q, HIM[0] + dx, HIM[1] + dy) for dx, dy in ((0, 0), (.2, 0), (-.2, 0), (0, .2), (0, -.2))]) - C.BROTH_Z)]; Q = R.rz(face * (1 - w)) * k; M = np.eye(4); M[:3, :3] = Q; M[:3, 3] = P - Q @ HOME; Ms.append(M)
        if s.S.mode != 'check': C.bake_matrix(E, s.fr, np.array(Ms))                      # (the checker measures him at full size on his real pad: the miniature is the same thing, scaled)
        s.isle, s.E = isle, E
        for o in list(fr.coll.all_objects) + [o for o in bpy.data.objects if o.name.startswith(('SAYA', 'KATANA', 'LOOSE_'))]:
            for sl in getattr(o, 'material_slots', ()):
                if sl.material: s.air(sl.material, 'AirHim')


def X_(m): return m.math('SUBTRACT', 1., m.node('NewGeometry')['Backfacing'])


def pose(S, rip=None):
    """Meditation, breathing on s03's clock, riding his pad. On the sea a side wind plays with his ribbons."""
    T = TL.START[S.id]; end = TL.START['s03']; pt = A.PoseTrack({**PO.full('meditate'), 'pos': HOME, 'rot': (0, YAW, 0), 'smile': -.05}); a = math.radians(YAW)
    def lean(f): p, _, r = rip.tilt(min(max(f, rip.f0), rip.f1)); return p * math.cos(a) + r * math.sin(a), r * math.cos(a) - p * math.sin(a)
    def at(f):
        g = f + T - end; P = pt.at(f); b = breath(g); (p, r), (p2, r2) = (lean(f), lean(f - 1.2)) if rip else ((0., 0.), (0., 0.)); sway = .8 * math.sin(g * .043 + .4); w = 1 - ss(f + T, 110, 170); P['pos'] = rip.ride(min(max(f, rip.f0), rip.f1), HOME) if rip else HOME
        P['rot'] = (p, YAW + .6 * math.sin(g * .031), r); P['hip'] = (P['hip'][0], P['hip'][1], P['hip'][2] + .020 * b); P['torso'] = (P['torso'][0] - 3.4 * b - .55 * p2, .5 * sway, -.55 * r2); P['head'] = (P['head'][0] + 2.6 * b - .45 * p2, .5 * sway, -.45 * r2); P['shL'] = P['shR'] = (0, 0, .05 * b)
        P['throat'] = max(0., math.sin(2 * math.pi * g / 13.)) ** 2 * .22; calm = np.array([5 * math.sin(g * .06), 10., 30 + 10 * math.sin(g * .09)]); t = f + T; gust = np.array([30 + 14 * math.sin(t * .11) + 7 * math.sin(t * .27 + 1), 6., 10 + 6 * math.sin(t * .17)]); P['wind'] = tuple(calm * (1 - w) + gust * w); return P
    return at


def veil(S, o, fade):
    """Fade an effect object in or out: fade(t) = 1 there, 0 gone."""
    if o is None or o.data is None: return o
    T = TL.START[S.id]; fr = list(range(S.f0 - 1, S.f1 + 2)); v = [float(fade(f + T)) for f in fr]
    for mt in o.data.materials: m, src = _open(mt); m.surface(m.mixshader(value(m, 'veil', 1.), m.node('BsdfTransparent')['BSDF'], src)); C.bake_curve(m.nt, 'nodes["veil"].outputs[0].default_value', 0, fr, v)
    on = [x > .002 for x in v]; C.bake_visible(o, fr, on); return o


def swell(S, pad=False):
    """The sea: a choppy little swell of the round bowl's own waves, on the global clock, in slow motion: what is as big as a hill rolls like one."""
    T = TL.START[S.id]; r = FL.Ripples(S.f0, S.f1, calm=.016, waves=(.5, 2.6), pad=False, simmer=0., time=lambda f: (f + T) / 24. * .10); r.solve(); return r


SEA = dict(LAMP__pos=(9.5, 8.5, 13.5), LAMP__aim=(0., -3., 7.), LAMP__size=(6., 6.), LAMP__W=2200., LAMP__color=(1., .50, .17), KEY__pos=(-15., -15., 20.), KEY__W=60., KEY__color=(.30, .60, 1.), RIM_L__W=0., RIM_R__W=0., KICK__W=0., KICK2__W=0., FILL__W=0., BOUNCE__W=0., EYE__W=0., GLINT__W=0.)


def bank(S, D, thick=.88):
    """Why he was not there before: a bank of mist lies on the horizon, before the foot of the sun and before him. Under its cover he condenses (ghost, f36 to f52); then it tears, and he has been sitting there all the time (seen from f46, solid at f62).
    It has the colour of the sky behind it, so it only shows where something stands in it: sun, water, he."""
    if S.mode in ('check', 'wb'): return                                                      # mist is a matter of light: in Workbench the card would stand before him as a grey board
    e, P = eye(40), him(40)[0]; d = (P - e) * [1, 1, 0]; L = np.linalg.norm(d); d /= L; c = e + d * .86 * L; m = C.Mat('s01_bank'); g = D.g(m); q = m.node('SeparateXYZ', Vector=m.coord('Object')); X = m.math; mul = lambda *a: a[0] if len(a) == 1 else X('MULTIPLY', a[0], mul(*a[1:]))
    T, K, lo = value(m, 'drift', 0.), value(m, 'thick', thick), value(m, 'tear', .2); n = m.node('TexNoise', dict(noise_dimensions='3D'), Vector=m.node('CombineXYZ', X=X('ADD', mul(q['X'], .62), T), Y=mul(q['Z'], 2.7), Z=mul(T, .8))['Vector'], Scale=1., Detail=4., Roughness=.55, Distortion=.5)['Fac']; z = X('ADD', q['Z'], mul(X('SUBTRACT', n, .5), -.5))
    a = mul(K, m.maprange(z, 6.74, 6.92, smooth=True), m.maprange(z, 7.14, 7.62, 1., 0., smooth=True), m.maprange(q['X'], -2., -.9, smooth=True), m.maprange(q['X'], 1.3, 2.7, 1., 0., smooth=True), m.maprange(n, lo, X('ADD', lo, .28), smooth=True)); m.surface(m.mixshader(a, m.node('BsdfTransparent')['BSDF'], m.node('Emission', Color=g['Sky'], Strength=1.)['Emission'])); m.mat.cycles.emission_sampling = 'NONE'
    o = C.mesh_obj('MIST_BANK', np.array([(-3., 0, 6.66), (3., 0, 6.66), (3., 0, 8.), (-3., 0, 8.)]), [(0, 1, 2, 3)], S._ramen.coll, m.mat, smooth=False); o.location = (c[0], c[1], 0.); o.rotation_euler = (0, 0, math.atan2(-d[0], d[1])); o.visible_glossy = o.visible_diffuse = o.visible_shadow = o.visible_transmission = o.visible_volume_scatter = False
    s = lambda k, fn: C.bake_curve(m.nt, f'nodes["{k}"].outputs[0].default_value', 0, D.fr, [float(fn(t)) for t in D.t]); s('drift', lambda t: t * .006); s('tear', lambda t: np.interp(t, (30, 46, 66, 78), (.05, .18, .50, .80))); C.bake_visible(o, D.fr, [t < 78 for t in D.t]); return o


def lens(S):
    T = TL.START[S.id]; stop = lambda t: math.exp(A.lerp(math.log(.9), math.log(.12), ss(t, 128, 160)))
    def focus(t): P, s = him(t); return P + [0, 0, 1.9 * s]
    S.camera(lambda f: flight(f + T)[0], lambda f: flight(f + T)[1], lens=LENS, focus=lambda f: focus(f + T), fstop=lambda f: stop(f + T))


def build(S):
    st = S.stage(); ram = S.ramen(); rip = swell(S); [setattr(o, 'hide_render', S.mode != 'check') for o in [ram.pad] + list(ram.pad.children_recursive)]; rip.bake(ram)
    D = Dawn(S); [setattr(o, 'hide_render', True) for o in D.unseen(st)]; fr = S.frog(pose(S)); fr.wear_helmet(True); D.seat(fr, rip); lens(S); bank(S, D); S.finished = True; st.apply(S); st.set(**SEA)


def setup(S, mode):
    """Motion blur nearly doubles the price of a frame, whether something moves or not: the shutter only opens where it can be seen (elsewhere nothing travels more than about 3 px of a 2560 frame)."""
    def shutter(sc, *_): sc.render.use_motion_blur = any(a <= sc.frame_current <= b for a, b in MOVING)
    bpy.app.handlers.frame_change_pre.append(shutter)
