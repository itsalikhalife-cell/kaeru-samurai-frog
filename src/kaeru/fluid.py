"""KAERU fluid & noodle dynamics: ripples, splashes, noodle curtains, slurps and drips.

Physics runs at RATE = 1/4 of real time (as if photographed at 96 fps), which is what makes a 3.4 cm frog feel like a giant's
duel: film gravity G = 981 * RATE^2 = 61 cm/s^2, and surface tension / viscosity scale with it. Everything here is a function of
"film seconds" t = (f - f0) / 24, so any effect can be re-timed with time=fn(frame) -> seconds.

The short way: S.finish() (or fluid.wire(S)) adds everything fluid that a shot's EVENTS ask for. By hand, in this order, after S.camera():

    from .. import fluid as FL
    FL.PREFIX = S.id                                             # cache files are named after the shot
    rip = FL.Ripples(S.f0, S.f1, calm=.006)                      # the surface; everything below disturbs it, so solve it LAST
    FL.splash('slam', 12, (0, -3.4), kind='slam', power=2.2, radius=1.9, dirn=(0, .4, -.9), ripples=rip)
    FL.drips('tips', 16, S.f1, FL.stick_source(sticks), ripples=rip)          # also body_source(frog), or any points / fn(frame) -> points
    FL.fling('flick', 46.5, 49, frog.blade, ripples=rip); FL.spatter('land', 6, feet, ripples=rip)
    lift = FL.NoodleLift('lift', sticks, S.f0, S.f1, grip=20, floor=ramen.noodles); lift.bake(ripples=rip)       # .release(f) lets go
    FL.SlurpNoodle('slurp', FL.lips(frog, 'R', (72, 78)), 58, 116, slurp=(78, 108)).bake(ripples=rip)
    rip.solve(); rip.bake(S._ramen); rip.carry(frog)             # broth, oil, scallions and pad move; the frog rides the pad
    S.finish(fluid=False)

Solved results are remembered in build/cache for identical input and an unchanged solver, so the second build of a shot takes seconds; KAERU_FRESH=1 ignores them.
Materials, node trees, comments and the recipes at the end of this file do not count as solver (see _LOOK): work on the look costs nobody a simulation.
Every object is an ordinary mesh with modifiers (PC2 cache + geometry nodes): nothing to bake or to free before rendering, and motion blur works everywhere.
"""
import bpy, math, os, json, struct, hashlib, time as _time
import numpy as np
from kaeru import core as C, anim as A

RATE = .25
G = 981. * RATE ** 2                  # cm/s^2 in film time
GAMMA = 52. * RATE ** 2               # surface tension / density, cm^3/s^2 in film time
FPS = 24.
TAU = 2 * math.pi


PREFIX = ''                           # set to the shot id by wire(): caches get their own name and stale ones of the same shot are deleted
_LIVE, _BEAT = set(), [0.]


@bpy.app.handlers.persistent
def _heartbeat(*_):
    """Keeps the caches of this process young, so that no other process takes them for stale ones while a long render still reads them."""
    if _time.time() - _BEAT[0] > 120:
        _BEAT[0] = _time.time()
        for p in list(_LIVE):
            try: os.utime(p)
            except OSError: _LIVE.discard(p)


# ---- caches ---------------------------------------------------------------------------------------------------------------
def _hold(p):
    """This process reads file p from now on."""
    os.utime(p); _LIVE.add(p); _heartbeat not in bpy.app.handlers.frame_change_pre and bpy.app.handlers.frame_change_pre.append(_heartbeat); return p


def _sweep(tag, end, keep):
    """Delete older results of this very object in this very shot that nobody has touched for 20 minutes, and debris of interrupted writes."""
    for q in os.listdir(C.CACHE):
        if (PREFIX and q.startswith(f'fl_{tag}') and q.endswith(end) and len(q) == len(keep) and q != keep) or (q.startswith('fl_') and q.endswith('.tmp')):
            try: _time.time() - os.path.getmtime(os.path.join(C.CACHE, q)) > 1200 and os.remove(os.path.join(C.CACHE, q))
            except OSError: pass


def _store(tag, X, f0):
    """Vertices (F, N, 3) -> PC2 file in build/cache, named by content and written atomically, so that parallel render processes can share it."""
    X = np.asarray(X, '<f4'); F, N, _ = X.shape; os.makedirs(C.CACHE, exist_ok=True); h = hashlib.sha1(X[::max(1, F // 24)].tobytes() + str((F, N, f0)).encode()).hexdigest()[:10]; tag = f'{PREFIX}_{tag}' if PREFIX else tag; n = f'fl_{tag}_{h}.pc2'; p = os.path.join(C.CACHE, n); _sweep(tag + '_', '.pc2', n)
    if not (os.path.exists(p) and os.path.getsize(p) == 32 + X.nbytes):
        q = f'{p}.{os.getpid()}.tmp'
        with open(q, 'wb') as f: f.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, N, 0., 1., F)); f.write(X.tobytes())
        os.replace(q, p)
    return _hold(p)


def _play(ob, p, f0): m = ob.modifiers.get('Cache') or ob.modifiers.new('Cache', 'MESH_CACHE'); m.cache_format = 'PC2'; m.filepath = p; m.frame_start = f0; m.interpolation = 'LINEAR'; ob.modifiers.move(ob.modifiers.find('Cache'), 0); return m


def _bake(ob, tag, X, f0):
    """Like C.bake_verts, but shared between processes."""
    assert np.shape(X)[1] == len(ob.data.vertices), (np.shape(X), len(ob.data.vertices)); return _play(ob, _store(tag, X, f0), f0)


# What a stored result does not depend on: materials, node trees, everything that is built after solving, the recipes of the shots
_LOOK = {'liquid_mat', 'coat_mat', 'noodle_mat', 'hero_noodle_mat', 'mirror_card', '_GN', '_skin_tree', '_drops_tree', '_strand_tree', '_coat_tree', '_frames', '_strand_obj', '_wet_coat', '_cling', '_LOOK', '_code', 'wire', '_cue', '_demo',
         'NoodleLift.bake', 'NoodleLift._wavy', 'NoodleLift._stir', 'NoodleLift.hit', 'SlurpNoodle.bake', 'SlurpNoodle._crimp', 'Ripples.bake', 'Ripples._conform', 'Ripples._ride_on', 'Ripples._meniscus', 'Ripples._float', 'Ripples.carry', 'Ripples.tilt'}


def _code():
    """Fingerprint of the rest of this file, comments and docstrings left out, so that work on the look does not make every shot simulate again."""
    import ast, re
    t = ast.parse(open(os.path.abspath(__file__)).read()); name = lambda n: getattr(n, 'name', None) or next((q.id for q in getattr(n, 'targets', ()) if isinstance(q, ast.Name)), '')
    t.body = [n for n in t.body if name(n) not in _LOOK and not re.match(r'_w\d\d$', name(n)) and not isinstance(n, (ast.Expr, ast.If))]          # _w03, _w08, ... are the recipes
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            if isinstance(n, ast.ClassDef): n.body = [q for q in n.body if f'{n.name}.{name(q)}' not in _LOOK]
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], 'value', None), ast.Constant): n.body = n.body[1:]
    return hashlib.sha1(ast.dump(t).encode()).digest()


_SRC = _code()


def _src(fn):
    """The text of a function, so that a shot which overrides _simulate gets a new result when its code changes."""
    import inspect
    try: return inspect.getsource(fn)
    except (OSError, TypeError): return repr(getattr(fn, '__code__', fn).co_code)


def _key(*parts):
    """Fingerprint of numbers, arrays, strings and containers of them, and of the code: a result is reused only for the same input and the same solver."""
    h = hashlib.sha1(_SRC)
    def put(x):
        if isinstance(x, (list, tuple)): h.update(b'['); [put(q) for q in x]; h.update(b']')
        elif isinstance(x, (np.ndarray, np.generic)): x = np.ascontiguousarray(x); h.update(f'{x.shape}{x.dtype.str}'.encode()); h.update(x.tobytes())
        else: h.update(repr(x).encode() + b';')
    put(parts); return h.hexdigest()[:14]


def _memo(tag, key, fn):
    """The dict of arrays and plain values that fn() returns, computed once per input: later builds of the shot and other render processes read it
    from build/cache. result['files'] = cache files it refers to. KAERU_FRESH=1 in the environment ignores what is stored."""
    tag = f'{PREFIX}_{tag}' if PREFIX else tag; n = f'fl_{tag}.{key}.memo'; p = os.path.join(C.CACHE, n); os.makedirs(C.CACHE, exist_ok=True)
    try:
        if not os.environ.get('KAERU_FRESH'):
            with np.load(p, allow_pickle=False) as z: r = {**json.loads(str(z['_'])), **{k: z[k] for k in z.files if k != '_'}}
            [_hold(os.path.join(C.CACHE, q)) for q in (n, *r.get('files', ()))]; r['cached'] = True; return r
    except (OSError, ValueError, KeyError, EOFError): pass
    except Exception as e: print('[fluid] unreadable result dropped:', n, e)
    r = fn(); q = f'{p}.{os.getpid()}.tmp'
    try:
        with open(q, 'wb') as f: np.savez(f, _=json.dumps({k: v for k, v in r.items() if not isinstance(v, np.ndarray)}), **{k: v for k, v in r.items() if isinstance(v, np.ndarray)})
        os.replace(q, p); _sweep(tag + '.', '.memo', n)
    except OSError as e: print('[fluid] result not stored:', e); os.path.exists(q) and os.remove(q)      # a full disk costs time, not the build
    return r


def _points_mesh(name, N, F=None, mat=None, collection=None, attrs=None):
    me = bpy.data.meshes.new(name); me.vertices.add(N)
    if F is not None: F = np.asarray(F, np.int32); me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel()); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, F.shape[1], dtype=np.int32))
    me.update(calc_edges=True)
    for k, a in (attrs or {}).items(): C.set_attr(me, k, a)
    if mat: me.materials.append(mat)
    return C.link(bpy.data.objects.new(name, me), collection)


# ---- geometry-nodes builder ---------------------------------------------------------------------------------------------------
class _GN:
    def __init__(s, name):
        s.ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
        for d in ('INPUT', 'OUTPUT'): s.ng.interface.new_socket('Geometry', in_out=d, socket_type='NodeSocketGeometry')
        s.geo = s.ng.nodes.new('NodeGroupInput').outputs[0]; s.go = s.ng.nodes.new('NodeGroupOutput')

    def set(s, n, k, v):
        sock = n.inputs[k]
        if isinstance(v, bpy.types.NodeSocket): s.ng.links.new(v, sock)
        else: sock.default_value = v

    def n(s, kind, props=None, out=0, **inp):
        n = s.ng.nodes.new(kind if kind.startswith(('Shader', 'Function')) else 'GeometryNode' + kind)
        for k, v in (props or {}).items(): setattr(n, k, v)
        for k, v in inp.items(): s.set(n, int(k[1:]) if k[0] == '_' else k.replace('_', ' '), v)
        return n.outputs[out]

    def math(s, op, a, b=0., c=0.): return s.n('ShaderNodeMath', dict(operation=op), _0=a, _1=b, _2=c)
    def vm(s, op, a, b=(0, 0, 0)): return s.n('ShaderNodeVectorMath', dict(operation=op), _0=a, **({'Scale': b} if op == 'SCALE' else {'_1': b}))
    def index(s): return s.n('InputIndex')
    def pos(s): return s.n('InputPosition')
    def at(s, geo, val, idx, typ='FLOAT_VECTOR'): return s.n('SampleIndex', dict(data_type=typ), Geometry=geo, Value=val, Index=idx)
    def store(s, geo, name, val, typ='FLOAT'): return s.n('StoreNamedAttribute', dict(data_type=typ, domain='POINT'), Geometry=geo, Name=name, Value=val)
    def attr(s, name, typ='FLOAT'): return s.n('InputNamedAttribute', dict(data_type=typ), Name=name)
    def finish(s, geo): s.ng.links.new(geo, s.go.inputs[0]); return s.ng


def _skin_tree(name, N, voxel, mat, sub=2, mean=1, blur=2, thin=0., rmin=.012):
    """Cage (N points, N radii, N velocities as extra vertices) -> union of balls as an OpenVDB level set -> smooth liquid skin.
    The topology changes every frame, so each vertex carries a 'velocity' attribute, which Cycles uses for motion blur."""
    g = _GN(name); idx, pos = g.index(), g.pos(); r = g.n('ShaderNodeSeparateXYZ', _0=g.at(g.geo, pos, g.math('ADD', idx, N))); v = g.at(g.geo, pos, g.math('ADD', idx, 2 * N))
    geo = g.store(g.store(g.geo, 'r', r), 'vel', v, 'FLOAT_VECTOR'); geo = g.n('DeleteGeometry', dict(domain='POINT'), Geometry=geo, Selection=g.n('FunctionNodeCompare', dict(data_type='INT', operation='GREATER_EQUAL'), _2=g.index(), _3=N))
    if sub: geo = g.n('SubdivideMesh', Mesh=geo, Level=sub)
    ra = g.attr('r'); pts = g.n('MeshToPoints', Mesh=geo, Selection=g.math('GREATER_THAN', ra, rmin), Radius=ra); sdf = g.n('PointsToSDFGrid', Points=pts, Radius=ra, Voxel_Size=voxel)
    if mean: sdf = g.n('SDFGridMean', Grid=sdf, Width=1, Iterations=mean)
    me = g.n('GridToMesh', Grid=sdf); near = g.n('SampleNearest', Geometry=pts, Sample_Position=g.pos()); me = g.store(me, 'velocity', g.at(pts, g.attr('vel', 'FLOAT_VECTOR'), near), 'FLOAT_VECTOR')
    if blur: me = g.n('SetPosition', Geometry=me, Position=g.n('BlurAttribute', dict(data_type='FLOAT_VECTOR'), Value=g.pos(), Iterations=blur))
    if thin: me = g.n('SetPosition', Geometry=me, Offset=g.vm('SCALE', g.n('InputNormal'), -thin))
    return g.finish(g.n('SetMaterial', Geometry=g.n('SetShadeSmooth', Mesh=me), Material=mat))


def _drops_tree(name, mat):
    """5 cage vertices per droplet (centre, three axes, pear vector) -> deformed icospheres; constant topology, level of detail from attribute 'lod'."""
    g = _GN(name); idx, pos = g.index(), g.pos(); geo = g.geo; P = {}
    for k, a in enumerate('oabcd'): v = g.at(g.geo, pos, g.math('ADD', idx, k)); geo = g.store(geo, a, v if k == 0 else g.vm('SUBTRACT', v, pos), 'FLOAT_VECTOR')
    pts = g.n('MeshToPoints', Mesh=geo, Selection=g.n('FunctionNodeCompare', dict(data_type='INT', operation='EQUAL'), _2=g.n('FunctionNodeIntegerMath', dict(operation='MODULO'), _0=idx, _1=5), _3=0)); parts = []
    join = g.ng.nodes.new('GeometryNodeJoinGeometry')
    for lod in (1, 2, 3, 4):
        ico = g.n('MeshIcoSphere', Radius=1., Subdivisions=lod); ico = g.store(ico, 'u', g.pos(), 'FLOAT_VECTOR'); sel = g.n('FunctionNodeCompare', dict(data_type='INT', operation='EQUAL'), _2=g.n('FunctionNodeFloatToInt', _0=g.attr('lod')), _3=lod)
        g.ng.links.new(g.n('InstanceOnPoints', Points=pts, Selection=sel, Instance=ico), join.inputs[0])
    me = g.n('RealizeInstances', Geometry=join.outputs[0]); av = lambda n: g.attr(n, 'FLOAT_VECTOR'); sep = g.ng.nodes.new('ShaderNodeSeparateXYZ'); g.set(sep, 0, av('u')); p = av('o')
    for a, k in zip('abc', sep.outputs): p = g.vm('ADD', p, g.vm('SCALE', av(a), k))
    z = sep.outputs[2]; pear = g.math('SUBTRACT', g.math('MULTIPLY', g.math('MULTIPLY', z, z), 1.5), .5); p = g.vm('ADD', p, g.vm('SCALE', av('d'), pear)); me = g.n('SetPosition', Geometry=me, Position=p)
    return g.finish(g.n('SetMaterial', Geometry=g.n('SetShadeSmooth', Mesh=me), Material=mat))


# ---- materials ------------------------------------------------------------------------------------------------------------------
def liquid_mat(name='fluid_broth', tint=(.98, .72, .22), density=2.7, body=.07, rough=0., shadow=(.98, .82, .48)):
    """Clear golden broth for splashes. Absorption is Beer-Lambert on the length of the ray INSIDE the liquid (Light Path > Ray Length at
    the exit surface), so thin sheets are pale gold and thick rims deep amber without any volume shader. `body` = cloudy scattering that
    catches light. `tint` is the transmission of 1/density cm."""
    if name in bpy.data.materials: return bpy.data.materials[name]
    m = C.Mat(name); lp = m.node('LightPath'); geo = m.node('NewGeometry'); d = m.math('MULTIPLY', lp['Ray Length'], density); comb = m.node('CombineColor')
    for i, t in enumerate(tint): m.set(comb.n, i, m.math('POWER', t, d))
    glass = m.node('BsdfGlass', Color=m.mix(geo['Backfacing'], (1, 1, 1), comb['Color']), Roughness=rough, IOR=1.34)['BSDF']
    cloudy = m.mixshader(.30, m.node('BsdfTranslucent', Color=(.96, .56, .13))['BSDF'], m.node('BsdfDiffuse', Color=(.85, .42, .07))['BSDF'])
    m.surface(m.mixshader(lp['Is Shadow Ray'], m.mixshader(body, glass, cloudy), m.node('BsdfTransparent', Color=shadow)['BSDF'])); m.mat.diffuse_color = (.85, .42, .06, 1); return m.mat


# ---- ripples ------------------------------------------------------------------------------------------------------------------------
_MODES = {}


def _disc_modes(R, nr, kmax):
    """Eigenmodes of the Laplacian on a disc with a reflecting (Neumann) wall, one family per angular order m.
    Returns r (nr,), k (M, nk) wavenumbers, B (M, nr, nk) mode shapes, W (M, nk, nr) projector, ok mask."""
    key = (R, nr, kmax)
    if key in _MODES: return _MODES[key]
    dr = R / nr; r = (np.arange(nr) + .5) * dr; e = np.arange(nr + 1) * dr; e[-1] = 0.; M = int(kmax * R) + 1; m = np.arange(M)[:, None]; T = np.zeros((M, nr, nr)); i = np.arange(nr); T[:, i, i] = (e[:-1] + e[1:]) / (r * dr * dr) + m * m / (r * r); off = -e[1:-1] / (np.sqrt(r[:-1] * r[1:]) * dr * dr); T[:, i[:-1], i[1:]] = off; T[:, i[1:], i[:-1]] = off
    nk = int(kmax * R / math.pi) + 3; w = np.zeros((M, nk)); v = np.zeros((M, nr, nk))
    for a in range(0, M, 32): ww, vv = np.linalg.eigh(T[a:a + 32]); w[a:a + 32], v[a:a + 32] = ww[:, :nk], vv[:, :, :nk]
    k = np.sqrt(w.clip(0)); ok = k < kmax; sr = np.sqrt(r * dr); B = v / sr[None, :, None] * ok[:, None]; W = (v * sr[None, :, None] * ok[:, None]).transpose(0, 2, 1); _MODES[key] = (r, np.where(ok, k, 0.), B.astype(np.float32), W.astype(np.float32), ok); return _MODES[key]


class Ripples:
    """The broth surface: linear gravity-capillary waves in the round bowl, solved in the disc's own eigenmodes, so the dispersion
    omega^2 = (g k + gamma k^3) tanh(k h) is exact (only ripples too quick for 24 fps are slowed, see _omega): fine capillary ripples run ahead
    of the slower swell, everything reflects off the wall.
    The pad is a floating rigid disc coupled both ways (waves lift and tilt it, its bobbing sheds rings).

        rip = Ripples(0, 144); rip.drop(60, 3.2, -4.0, power=1, radius=.35); rip.push(lambda f: (x, y, depth) or None, .3)
        rip.solve(); rip.bake(ramen); rip.height(f, x, y); rip.pad_matrix(f)"""
    DEPTH = 3.5

    def __init__(s, f0, f1, calm=.004, waves=(1.1, 5.5), calm_speed=.55, choppy=.5, damp=1., simmer=1., pad=True, res=1., sub=8, seed=1, limit=.95, time=None):
        s.f0, s.f1, s.sub, s.choppy, s.limit, s.has_pad = int(f0), int(f1), sub, choppy, limit, pad; s.nr, s.kmax = int(150 * res), 13. * res; s.r, s.k, s.B, s.W, s.ok = _disc_modes(C.BROTH_R, s.nr, s.kmax); s.M = len(s.k); s.nt = 2 * (s.M + 6); s.nt += s.nt % 4 and 4 - s.nt % 4; s.th = np.arange(s.nt) * TAU / s.nt; s.X = s.r[:, None] * np.cos(s.th); s.Y = s.r[:, None] * np.sin(s.th); s.dA = (s.r * (C.BROTH_R / s.nr) * TAU / s.nt)[:, None]
        k = s.k; s.dl = (.0060 * k * k + .32) * damp; s.rng = np.random.default_rng(seed); s.kicks, s.thumps, s.pushers, s.loads, s.padv, s.pad_fn, s.amps = [], [], [], [], [], None, {}; s.fields = []; s.pad_move = None; s.time = time or (lambda f: f / FPS); s.H = None; s.simmer = simmer; s.damp_map = None
        # ambient surface: a frozen random spectrum of true modes, periodic in nothing, amplitude `calm` cm RMS
        rg = np.random.default_rng(seed + 5); lo, hi = TAU / waves[1], TAU / waves[0]; e = np.where(s.ok & (k > 1e-3), np.exp(-(np.log(np.maximum(k, 1e-3) / math.sqrt(lo * hi)) / (.5 * math.log(hi / lo))) ** 2) / np.maximum(k, .4) ** 1.0, 0) ; z = lambda: (rg.normal(size=k.shape) + 1j * rg.normal(size=k.shape)) * e
        w, u = s._omega(k); s.om2 = w * w; s.tk = k * np.tanh(k * s.DEPTH) * u; s.a1, s.a2 = z(), z(); s.w_amb = w * calm_speed; q = np.sqrt((np.abs(s.a1) ** 2 + np.abs(s.a2) ** 2)[1:].sum() * 4 / C.BROTH_R ** 2 + 1e-30); s.a1 *= calm / q; s.a2 *= calm / q; s.a1[0] = s.a1[0].real; s.a2[0] = 0

    # -- transforms
    def _fwd(s, h): c = np.fft.rfft(h, axis=1)[:, :s.M].T / s.nt; o = np.matmul(s.W, np.stack([c.real, c.imag], -1).astype(np.float32)); return o[..., 0] + 1j * o[..., 1]
    def _inv(s, a, nt=None):
        o = np.matmul(s.B, np.stack([a.real, a.imag], -1).astype(np.float32)); nt = nt or s.nt; c = np.zeros((s.nr, nt // 2 + 1), complex); c[:, :s.M] = (o[..., 0] + 1j * o[..., 1]).T; return np.fft.irfft(c * nt, n=nt, axis=1)

    def _omega(s, k):
        """Angular speed of waves of wavenumber k, and how much it had to be slowed: below 3.2 frames per swing 24 pictures a second cannot show which way a
        wave runs, it would only shimmer. Waves longer than 1 cm keep their true speed; in slow motion all do."""
        w = np.sqrt((G + GAMMA * k * k) * k * np.tanh(k * s.DEPTH)); step = float(np.median(np.diff([s.time(f) for f in range(s.f0, s.f1 + 2)]))); u = (1 + (w * max(step, 1e-6) * 3.2 / TAU) ** 4) ** -.25; return w * u, u

    def _gauss(s, x, y, rad): return np.exp(-((s.X - x) ** 2 + (s.Y - y) ** 2) / rad ** 2)

    # -- forcing
    def drop(s, f, x, y, power=1., radius=.4, bob=0.):
        """Something lands: a pressure impulse. power 1 punches a crater about .25 cm deep of the given radius, which rebounds and sends out rings.
        bob > 0 exaggerates the pad's answer when the first ring reaches it (bob=.25 is a gentle, readable nod)."""
        s.kicks.append((float(f), float(x), float(y), float(power), max(.16, float(radius))))
        if bob: d = np.array([x - C.PAD_POS[0], y - C.PAD_POS[1]]); l = float(np.hypot(*d)); s.padv.append((f + max(0, l - C.PAD_R) / 7.5 * FPS, 10. * bob, d[0] / l * .9, d[1] / l * .9))
        return s

    def thump(s, f, power=1., center=(0., 0.), lam=.95, extent=6., dur=9.):
        """The whole bowl jolts: concentric rings shiver into being everywhere at once around `center` (the Jurassic Park glass) and ring down
        over about 2 x dur frames. lam = ring spacing in cm."""
        q = TAU / lam; d = np.hypot(s.X - center[0], s.Y - center[1]); I = np.cos(q * d - .785 * (1 - np.exp(-q * d))) / np.sqrt(1 + 1.6 * q * d) * np.exp(-(d / extent) ** 2); s.thumps.append((float(f), float(power), s._fwd(I), float(s._omega(q)[0]), float(dur))); s.padv.append((float(f), -.5 * power, 0., 0.)); return s

    def push(s, fn, radius=.3, gain=1.):
        """A body in the surface: fn(frame) -> (x, y, depth) or None. Depth = the dent it would make at rest (cm, negative lifts). Moving it leaves a wake."""
        s.pushers.append((fn, radius, gain)); return s

    def pad_hit(s, f, power=1., at=(0., 0.)):
        """Something lands on (power > 0) or springs off the pad: an impulse of about `power` x 4 cm/s, off-centre `at` (dx, dy) tilts it."""
        s.padv.append((float(f), -4. * power, float(at[0]), float(at[1]))); return s

    def toss(s, f, height=3.4, turns=1., axis=(1., 0., 0.), power=1.6, drift=(0., 0.)):
        """The pad is knocked into the air at frame f, turns over and slaps down `drift` cm further on, where it goes on floating (s08).
        Sets pad_fn; returns the landing frame. Call ramen.pad_free(f) too: it drops the meniscus."""
        T = 2 * math.sqrt(2 * height / G) * FPS; k = A.norm(axis); c = np.array([*C.PAD_POS, C.BROTH_Z]); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); V = math.sqrt(2 * G * height)
        def fn(q):
            if not f <= q < f + T: return None
            u = (q - f) / T; t = (q - f) / FPS; a = TAU * turns * (u + .10 * math.sin(TAU * u) * (1 - u)); R = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K; M = np.eye(4); M[:3, :3] = R; M[:3, 3] = c + [drift[0] * u, drift[1] * u, V * t - .5 * G * t * t] - R @ c; return M
        s.pad_fn = fn; s.pad_move = (f + T, float(drift[0]), float(drift[1])); s.pad_hit(f + T, power, (.35, .5)); s.drop(f + T, C.PAD_POS[0] + drift[0], C.PAD_POS[1] + drift[1], power=1.3 * power, radius=1.9); return f + T

    def pad_load(s, fn):
        """Standing weight: fn(frame) -> (sink in cm, dx, dy), the load's position relative to the pad centre."""
        s.loads.append(fn); return s

    def _impulse(s, x, y, power, rad): return -s._fwd(s._gauss(x, y, rad)) * s.tk * s._amp(rad) * power

    def _amp(s, rad):
        g = s.amps.get(rad)
        if g is None:                                   # calibrate: peak depth at the centre of the bowl for a unit impulse
            c = s._fwd(np.exp(-(s.X ** 2 + s.Y ** 2) / rad ** 2))[0].real; w = np.sqrt(s.om2[0]); t = np.linspace(0, .8, 160)[:, None]; z = (s.B[0, 0][None] * c * s.tk[0] / np.maximum(w, 1e-6) * np.sin(w * t) * np.exp(-s.dl[0] * t)).sum(1); g = s.amps[rad] = .25 / z.max()
        return g

    # -- simulation
    def solve(s):
        """Run it. Everything that disturbs the surface must have been registered before."""
        t0 = _time.time(); q = s.f0 + np.arange(-12 * s.sub, (s.f1 - s.f0) * s.sub + 1) / s.sub; tab = lambda fn: [None if v is None else np.asarray(v, float) for v in map(fn, q)]
        r = _memo('waves', _key(s.f0, s.f1, s.sub, s.nr, s.kmax, s.dl, s.simmer, s.has_pad, s.kicks, s.thumps, s.padv, s.pad_move, s.damp_map, [(tab(fn), a, b) for fn, a, b in s.pushers], [tab(fn) for fn in s.loads], tab(s.pad_fn) if s.pad_fn else None, [[fn(f) for f in range(s.f0 - 1, s.f1 + 2)] for fn in s.fields], [s.time(f) for f in range(s.f0 - 13, s.f1 + 2)]), s._simulate)
        s.A, s.P = r['A'], r['P']; s._field(); print(f"[fluid] ripples {s.f0}..{s.f1}: {int(s.ok.sum())} modes, {len(s.kicks)} drops, {_time.time() - t0:.1f}s{' (stored)' if r.get('cached') else ''}", flush=True); return s

    def _simulate(s):
        F = s.f1 - s.f0 + 1; w = np.sqrt(np.maximum(s.om2 - s.dl ** 2, 1e-6)); a = np.zeros(s.k.shape, complex); v = a.copy(); kicks, mats = list(s.kicks), {}; rng = np.random.default_rng(23)
        def prop(dt):                                   # exact propagator of the damped oscillators over dt
            q = round(dt, 7)
            if q not in mats: e = np.exp(-s.dl * dt); cs, sn = np.cos(w * dt) * e, np.sin(w * dt) * e; mats[q] = cs + s.dl / w * sn, sn / w, -s.om2 / w * sn, cs - s.dl / w * sn
            return mats[q]
        if s.simmer:                                    # tiny random upwellings, as if the bowl still remembers the stove
            for _ in range(int(F / FPS * 7 * s.simmer)): rr = C.BROTH_R * math.sqrt(rng.uniform(.02, .94)); an = rng.uniform(0, TAU); kicks.append((rng.uniform(s.f0 - 12, s.f1), rr * math.cos(an), rr * math.sin(an), -.035 * s.simmer * rng.uniform(.3, 1.2), round(float(rng.uniform(.28, .5)), 1)))
        px, py = C.PAD_POS; dx, dy = s.X - px, s.Y - py; S = 1 / (1 + np.exp((np.hypot(dx, dy) - C.PAD_R) / .07)) if s.has_pad else None; pad = np.zeros(3); pv = np.zeros(3); m_p, i_p, kc, cc = 14., 40., 420., 5.; area = float((S * s.dA).sum()) if s.has_pad else 1.; s.A = np.zeros((F, *s.k.shape), complex); s.P = np.zeros((F, 3)); hits = sorted(kicks, key=lambda q: q[0]); ph = sorted(s.padv, key=lambda q: q[0]); ih = ip = 0; warm = 12; moved = False
        for L in [fn(s.f0) for fn in s.loads]:          # a standing load has been there for a while: start from its equilibrium
            if L is not None: q = .93 * L[0]; pad = pad - q * np.array([1., 4 * L[1] / C.PAD_R ** 2, 4 * L[2] / C.PAD_R ** 2])
        for n in range(-warm * s.sub, (F - 1) * s.sub + 1):
            f = s.f0 + n / s.sub; i_ = math.floor(n / s.sub); dt = max(1e-5, s.time(s.f0 + i_ + 1) - s.time(s.f0 + i_)) / s.sub
            while ih < len(hits) and hits[ih][0] <= f + 1e-9:
                if hits[ih][0] > s.f0 - warm: v += s._impulse(*hits[ih][1:]) if len(hits[ih]) == 5 else -s._fwd(hits[ih][1]) * s.tk * s._amp(.4)
                ih += 1
            while ip < len(ph) and ph[ip][0] <= f + 1e-9:
                _, j, ox, oy = ph[ip]; pv += np.array([j, j * ox * .55, j * oy * .55]) * (ph[ip][0] > s.f0 - warm); ip += 1
            if n % s.sub == 0 and n >= 0: s.A[n // s.sub], s.P[n // s.sub] = a, pad
            for tf, pw, I, w_, dur in s.thumps:
                u = s.time(f) - s.time(tf)
                if 0 <= u < 5 * dur / FPS: v += I * (pw * .10 * w_ * (1. / s.sub if u < 1 / FPS else 0) + pw * .10 * w_ * math.cos(w_ * u) * math.exp(-u * FPS / dur) * (1.6 * FPS / dur) * dt)
            D = None
            for fn, rad, gain in s.pushers:
                q = fn(f)
                if q is not None and abs(q[2]) > 1e-5: g = s._gauss(q[0], q[1], rad) * (q[2] * gain); D = g if D is None else D + g
            for fn in s.fields:
                q = fn(f)
                if q is not None: D = q if D is None else D + q
            if D is not None: v -= s.om2 * s._fwd(D) * dt
            free = s.has_pad and (s.pad_fn is None or s.pad_fn(f) is None)
            if s.has_pad and not free: pad = np.zeros(3); pv = np.zeros(3)
            if s.pad_move and f >= s.pad_move[0] and not moved: moved = True; dx, dy = dx - s.pad_move[1], dy - s.pad_move[2]; S = 1 / (1 + np.exp((np.hypot(dx, dy) - C.PAD_R) / .07))
            if free:
                h, u = s._inv(a), s._inv(v); pl = pad[0] + pad[1] * dx + pad[2] * dy; p = S * (kc * (h - pl) + cc * (u - (pv[0] + pv[1] * dx + pv[2] * dy))); v -= s.tk * s._fwd(p) * dt; q = p * s.dA; Fz = np.array([q.sum() / m_p, (q * dx).sum() / i_p, (q * dy).sum() / i_p])
                for fn in s.loads:
                    L = fn(f)
                    if L is not None: w_ = L[0] * G * area; Fz -= np.array([w_ / m_p, w_ * L[1] / i_p, w_ * L[2] / i_p])
                pv += Fz * dt; pv *= math.exp(-.9 * dt); pad = pad + pv * dt
            if s.damp_map is not None: v -= s._fwd(s.damp_map * s._inv(v)) * dt
            m11, m12, m21, m22 = prop(dt); a, v = m11 * a + m12 * v, m21 * a + m22 * v
        return dict(A=s.A.astype(np.complex64), P=s.P)

    def _field(s):
        """Heights and horizontal crest-sharpening shift on a fine polar grid, per frame."""
        F = len(s.A); s.no = 768; s.H = np.zeros((F, s.nr, s.no), np.float32); s.Dr = np.zeros_like(s.H); s.Dt = np.zeros_like(s.H); dr = s.r[1] - s.r[0]; ik = np.where(s.k > .3, 1 / np.maximum(s.k, .3), 0)
        for i in range(F):
            t = s.time(s.f0 + i); a = s.A[i] + s.a1 * np.exp(1j * s.w_amb * t) + s.a2 * np.exp(-1j * s.w_amb * t); a[0] = a[0].real; h = s._inv(a, s.no); s.H[i] = np.where(h > 0, s.limit * np.tanh(h / s.limit), 1.25 * s.limit * np.tanh(h / (1.25 * s.limit)))
            if s.choppy: q = s._inv(a * ik, s.no); s.Dr[i] = -s.choppy * np.gradient(q, dr, axis=0); s.Dt[i] = -s.choppy * (np.roll(q, -1, 1) - np.roll(q, 1, 1)) * s.no / (2 * TAU) / s.r[:, None]
        if s.choppy: lim = .12; s.Dr = lim * np.tanh(s.Dr / lim); s.Dt = lim * np.tanh(s.Dt / lim)

    # -- queries
    def _stencil(s, x, y):
        """Bicubic (Catmull-Rom) weights on the polar grid: index arrays (n,16) into H[i].ravel() and weights (n,16)."""
        x, y = np.atleast_1d(np.asarray(x, float)).ravel(), np.atleast_1d(np.asarray(y, float)).ravel(); r = np.hypot(x, y); th = np.arctan2(y, x) % TAU; u = r / (s.r[1] - s.r[0]) - .5; u = np.minimum(u, s.nr - 1.); q = th / TAU * s.no; i0, j0 = np.floor(u).astype(int), np.floor(q).astype(int)
        w = lambda t: np.stack([((-t + 2) * t - 1) * t / 2, ((3 * t - 5) * t * t + 2) / 2, ((-3 * t + 4) * t + 1) * t / 2, (t - 1) * t * t / 2], -1); wi, wj = w(u - i0), w(q - j0); I = i0[:, None] + np.arange(-1, 3); J = j0[:, None] + np.arange(-1, 3); I, J = np.broadcast_arrays(I[:, :, None], J[:, None, :]); neg = I < 0; J = np.where(neg, J + s.no // 2, J) % s.no; I = np.where(neg, -1 - I, I); I = np.where(I >= s.nr, 2 * s.nr - 1 - I, I); return (I * s.no + J).reshape(len(x), 16), (wi[:, :, None] * wj[:, None, :]).reshape(len(x), 16).astype(np.float32)

    def _at(s, X, f): i = float(np.clip(f - s.f0, 0, len(X) - 1)); k = min(int(i), len(X) - 2) if len(X) > 1 else 0; u = i - k; return X[k] if u == 0 else X[k] * (1 - u) + X[k + 1] * u

    def height(s, f, x, y):
        """World z of the broth surface at (x, y), scalars or arrays, any (fractional) frame."""
        assert s.H is not None, 'call solve() first'
        idx, w = s._stencil(x, y); z = C.BROTH_Z + (s._at(s.H, f).ravel()[idx] * w).sum(1); return float(z[0]) if np.ndim(x) == 0 else z.reshape(np.shape(x))

    def normal(s, f, x, y, e=.08): zx = (s.height(f, x + e, y) - s.height(f, x - e, y)) / (2 * e); zy = (s.height(f, x, y + e) - s.height(f, x, y - e)) / (2 * e); n = np.stack([-zx, -zy, np.ones_like(zx)], -1); return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def pad_state(s, f):
        """(heave, slope_x, slope_y) of the pad relative to rest."""
        i = float(np.clip(f - s.f0, 0, len(s.P) - 1)); k = min(int(i), max(len(s.P) - 2, 0)); u = i - k; return s.P[k] * (1 - u) + s.P[min(k + 1, len(s.P) - 1)] * u

    def pad_matrix(s, f, origin=None, w=1.):
        """4x4 motion of the pad. With origin=None it maps rest-pose WORLD points to moved world points (multiply the frog's pos by it);
        with origin=(x,y,z) it is the world matrix of an object whose rest location is there."""
        if s.pad_fn is not None and s.pad_fn(f) is not None: M = np.asarray(s.pad_fn(f), float)
        else:
            z, gx, gy = s.pad_state(f) * w; lim = .30; gx, gy = lim * math.tanh(gx / lim), lim * math.tanh(gy / lim); n = A.norm((-gx, -gy, 1.)); ax = np.cross((0, 0, 1.), n); sn = float(np.linalg.norm(ax)); R = np.eye(3)
            if sn > 1e-7: K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); R = np.eye(3) + K + K @ K * ((1 - n[2]) / sn ** 2)
            c = np.array([*C.PAD_POS, C.BROTH_Z]); M = np.eye(4); M[:3, :3] = R; M[:3, 3] = c + [0, 0, z] - R @ c
            if s.pad_move and f >= s.pad_move[0]: M[:2, 3] += s.pad_move[1:]
        if origin is None: return M
        T = np.eye(4); T[:3, 3] = origin; return M @ T

    def ride(s, f, p):
        """A world point standing on the pad (rest position p), carried along by its bobbing: use it for the frog's `pos`."""
        M = s.pad_matrix(f); return M[:3, :3] @ np.asarray(p, float) + M[:3, 3]

    def carry(s, frog, on=None):
        """Let an already baked FrogRig ride the pad wherever he stands on it: his root and the sword he wears take the pad's bob and tilt.
        The weight is automatic (1 with his ground point on the pad, 0 in the air or elsewhere) unless on(frame) -> 0..1 is given.
        Call after solve(). A bob keyed by hand in his pose adds to this one, so take that out."""
        o = getattr(frog, 'out', None)
        if not o or o.get('carried'): return frog
        fr = list(range(frog.f0, frog.f0 + len(o['M']))); up = lambda x, a, b: float(np.clip((b - x) / (b - a), 0, 1)); off = lambda f: (s.pad_fn is not None and s.pad_fn(f) is not None) or (s.pad_move and f >= s.pad_move[0])
        def w(f, p): u = up(math.hypot(p[0] - C.PAD_POS[0], p[1] - C.PAD_POS[1]), C.PAD_R, C.PAD_R + .6) * up(abs(p[2] - C.PAD_TOP), .15, .8); return 0. if off(f) else u * u * (3 - 2 * u)
        W = [float(on(f)) if on else w(f, m[:3, 3]) for f, m in zip(fr, o['M'])]
        if max(W) > 1e-3: P = np.array([s.pad_matrix(f, w=q) if q > 1e-6 else np.eye(4) for f, q in zip(fr, W)]); o['M'], o['sword'], o['carried'] = P @ o['M'], P @ o['sword'], True; C.bake_matrix(frog.arm, fr, o['M']); C.bake_matrix(frog.sword, fr, o['sword'])
        return frog

    def tilt(s, f):
        """(pitch, 0, roll) in degrees of the pad on frame f, to add to the frog's `rot`."""
        n = s.pad_matrix(f)[:3, 2]; return math.degrees(math.atan2(-n[1], n[2])), 0., math.degrees(math.atan2(n[0], n[2]))

    # -- output
    def bake(s, ramen=None, broth=None, pad=None, floaters=None, oil=None, tag='broth'):
        """Animate the broth mesh, the pad, the floaters and the oil film. Objects come from a Ramen, or one by one."""
        if s.H is None: s.solve()
        t0 = _time.time(); get = lambda k, d: d if d is not None else getattr(ramen, k, None); broth, pad, floaters, oil, men, sea = get('broth', broth), get('pad', pad), get('floaters', floaters) or [], get('oil', oil), get('pad_meniscus', None), get('oil_sea', None); fr = np.arange(s.f0, s.f1 + 1)
        if broth is not None: s._conform(broth, tag, fr, wall=True)
        for i, ob in enumerate([q for q in (list(oil) if isinstance(oil, (list, tuple)) else [oil]) + [sea] if q is not None and not q.hide_render]):
            if broth is not None: s._ride_on(ob, broth)
            else: s._conform(ob, f'{tag}_oil{i}', fr, lift=.004)
        if men is not None and pad is not None: s._meniscus(men, pad, tag, fr)
        if pad is not None: M0 = np.array(pad.matrix_basis); C.bake_matrix(pad, fr, np.array([s.pad_matrix(f) @ M0 for f in fr]))
        if floaters: s._float(list(floaters), fr)
        print(f'[fluid] ripples baked in {_time.time() - t0:.1f}s', flush=True); return s

    def _conform(s, ob, tag, fr, wall=False, lift=0.):
        V = C.get_verts(ob.data).astype(float); Mw = np.array(ob.matrix_basis); Mi = np.linalg.inv(Mw)[:3, :3]; W = V @ Mw[:3, :3].T + Mw[:3, 3]; r = np.hypot(W[:, 0], W[:, 1]); idx, w = s._stencil(W[:, 0], W[:, 1]); fall = np.clip((W[:, 2] - (C.BROTH_Z - 1.2)) / 1.0, 0, 1)[:, None]; u = W[:, :2] / np.maximum(r, 1e-6)[:, None]; edge = np.clip((r - 8.9) / .5, 0, 1) if wall else np.zeros(len(r)); X = np.zeros((len(fr), len(V), 3), np.float32)
        for i, f in enumerate(fr):
            k = int(f - s.f0); h = (s.H[k].ravel()[idx] * w).sum(1); d = np.zeros((len(V), 3)); d[:, 2] = h + lift * np.abs(h) * 4; out = .39 * h * edge * edge
            if s.choppy: dr = (s.Dr[k].ravel()[idx] * w).sum(1) * (1 - edge); dt = (s.Dt[k].ravel()[idx] * w).sum(1) * (1 - edge); d[:, 0] = u[:, 0] * (dr + out) - u[:, 1] * dt; d[:, 1] = u[:, 1] * (dr + out) + u[:, 0] * dt
            else: d[:, :2] = u * out[:, None]
            X[i] = V + (d * fall) @ Mi.T
        _bake(ob, tag, X, int(fr[0]))

    def _ride_on(s, ob, broth):
        """Dense films (the oil has 200k vertices) take the broth's displacement live in geometry nodes instead of from a huge cache."""
        ng = bpy.data.node_groups.get('fl_ride')
        if ng is None:
            g = _GN('fl_ride'); C.set_attr(broth.data, 'rest', C.get_verts(broth.data)); b = g.n('ObjectInfo', dict(transform_space='RELATIVE'), out=4, Object=broth); rest = g.attr('rest', 'FLOAT_VECTOR'); b = g.store(b, 'dlt', g.vm('SUBTRACT', g.pos(), rest), 'FLOAT_VECTOR'); b = g.n('SetPosition', Geometry=b, Position=rest)
            d = g.n('SampleNearestSurface', dict(data_type='FLOAT_VECTOR'), Mesh=b, Value=g.attr('dlt', 'FLOAT_VECTOR'), Sample_Position=g.pos()); ng = g.finish(g.n('SetPosition', Geometry=g.geo, Offset=d))
        m = ob.modifiers.get('Ride') or ob.modifiers.new('Ride', 'NODES'); m.node_group = ng

    def _meniscus(s, ob, pad, tag, fr):
        """The film climbing the pad's edge (a child of the pad): its inner rim moves with the pad, its outer rim with the broth."""
        bpy.context.view_layer.update(); Mw = np.array(ob.matrix_world); V = C.get_verts(ob.data).astype(float) @ Mw[:3, :3].T + Mw[:3, 3]; r = np.hypot(V[:, 0] - C.PAD_POS[0], V[:, 1] - C.PAD_POS[1]); w = ((r - r.min()) / (np.ptp(r) + 1e-9)).clip(0, 1); w = (w * w * (3 - 2 * w))[:, None]; idx, k = s._stencil(V[:, 0], V[:, 1]); X = np.zeros((len(fr), len(V), 3), np.float32); L = np.linalg.inv(Mw)
        for i, f in enumerate(fr): M = s.pad_matrix(f); Q = V.copy(); Q[:, 2] += (s.H[int(f - s.f0)].ravel()[idx] * k).sum(1); Q = (V @ M[:3, :3].T + M[:3, 3]) * (1 - w) + Q * w; J = L @ np.linalg.inv(M); X[i] = Q @ J[:3, :3].T + J[:3, 3]
        _bake(ob, tag + '_men', X, int(fr[0]))

    def _float(s, obs, fr):
        """Scallion rings and friends: ride the surface, tilt with it, drift with its slope, nudge each other, the pad and the wall."""
        n = len(obs); M0 = [np.array(o.matrix_basis) for o in obs]; P0 = np.array([m[:2, 3] for m in M0]); rad = np.array([max(.12, .5 * max(o.dimensions.x, o.dimensions.y)) for o in obs]); rng = np.random.default_rng(9); P = P0.copy(); V = P * 0; yaw = np.zeros(n); w0 = rng.uniform(-.25, .25, n); L = np.zeros((len(fr), n, 4)); sub = 4; dt = 1 / (FPS * sub); ov = np.maximum(rad[:, None] + rad[None] - np.linalg.norm(P0[:, None] - P0[None], axis=-1), 0) * 1.02; pw = np.array(C.PAD_POS); room = np.minimum(np.linalg.norm(P0 - pw, axis=1) - C.PAD_R, rad); wr = np.minimum(C.BROTH_R - np.linalg.norm(P0, axis=1), rad)
        for i, f in enumerate(fr):
            q = np.linspace(0, TAU, 10, endpoint=False); e = np.concatenate([np.stack([np.cos(q + a), np.sin(q + a)], 1) * b for a, b in ((0., 1.), (.31, .66), (0., .33))])[None] * rad[:, None, None]; S = P[:, None] + e; z = s.height(f, S[..., 0], S[..., 1]) - C.BROTH_Z; gx, gy = (z[..., None] * e).sum(1).T / (e ** 2).sum(1).T; L[i] = np.stack([z.mean(1), gx, gy, yaw], 1); L[i, :, 0] += 0; s_ = np.stack([gx, gy], 1); pos = P.copy(); L[i, :, 1:3] = s_; s.__dict__.setdefault('_fp', np.zeros((len(fr), n, 2)))[i] = pos
            for u in range(sub):
                acc = -G * .55 * s_ + (P0 - P) * .8 - 1.1 * V; d = P[:, None] - P[None]; l = np.linalg.norm(d, axis=-1) + 1e-6 + np.eye(n) * 9; o = (rad[:, None] + rad[None] - ov - l).clip(0); acc += (d / l[..., None] * o[..., None]).sum(1) * 160; dp = P - pw; lp = np.linalg.norm(dp, axis=1); acc += dp / lp[:, None] * ((C.PAD_R + room - lp).clip(0) * 200)[:, None]; lr = np.linalg.norm(P, axis=1); acc -= P / lr[:, None] * ((lr - C.BROTH_R + wr).clip(0) * 200)[:, None]; V += acc * dt; P += V * dt
                for fn, pr, _ in s.pushers:              # a stick or a foot shoves them out of its way
                    c = fn(f + u / sub)
                    if c is not None and abs(c[2]) > .02: d = P - np.array(c[:2], float); l = np.linalg.norm(d, axis=1) + 1e-6; d = d / l[:, None] * ((rad * .95 + pr * .8 - l).clip(0) * .5)[:, None]; P += d; V += d / dt * .15
                yaw += (w0 + (V[:, 0] * s_[:, 1] - V[:, 1] * s_[:, 0]) * 2) * dt
        fp = s.__dict__.pop('_fp'); Z = _smooth(L[:, :, 0], .9); g = _smooth(L[:, :, 1:3], 1.7); g *= np.minimum(1, .7 / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9)); GX, GY = g[..., 0], g[..., 1]      # they have mass: they follow the swell, not every ripple
        for j, o in enumerate(obs):
            Ms = []
            for i in range(len(fr)): nrm = A.norm((-GX[i, j], -GY[i, j], 1.)); c, sn = math.cos(L[i, j, 3]), math.sin(L[i, j, 3]); x = A.norm(np.array([c, sn, 0]) - nrm * (c * nrm[0] + sn * nrm[1])); R = np.stack([x, np.cross(nrm, x), nrm], 1); T = np.eye(4); T[:3, :3] = R @ M0[j][:3, :3]; T[:3, 3] = [fp[i, j, 0], fp[i, j, 1], M0[j][2, 3] + Z[i, j]]; Ms.append(T)
            C.bake_matrix(o, fr, np.array(Ms))


def mirror_card(eye, tgt, lens=50., dist=24., size=None, color=(.16, .50, 1.), strength=12., bars=2, name='MIRROR_CARD'):
    """Something for the broth to mirror. Ripples are only visible through what they reflect, and from above the broth reflects 5 %, so a macro
    shot of rings needs a glow in the right place: this puts a soft window where a camera at `eye` looking at the surface point `tgt` sees its
    mirror image, just large enough for the picture of that `lens`. Only glossy rays see it: it lights nothing and never shows directly.
    Things between it and the broth (the frog, the sticks) become silhouettes in the reflection."""
    e, t = np.asarray(eye, float), np.asarray(tgt, float); d = A.norm(t - e); r = d * [1, 1, -1]; x = A.norm(np.cross(r, (0, 0, 1.))); y = np.cross(x, r); c = t + r * dist; w, h = np.array(size or np.array([1.10, .56]) * (np.linalg.norm(t - e) + dist) * 36. / lens) / 2
    m = C.Mat(name); uv = m.node('SeparateXYZ', Vector=m.node('UVMap')['UV']); win = lambda v, k: m.math('MULTIPLY', m.maprange(v, 0., k), m.maprange(v, 1., 1. - k)); g = m.math('MULTIPLY', win(uv['X'], .30), win(uv['Y'], .22)); g = m.math('MULTIPLY', g, g)
    if bars: g = m.math('MULTIPLY', g, m.maprange(m.math('ABSOLUTE', m.math('SINE', m.math('MULTIPLY', uv['Y'], math.pi * (bars + 1)))), .02, .16))
    m.surface(m.node('Emission', Color=tuple(color), Strength=m.math('MULTIPLY', g, strength))['Emission']); ob = C.mesh_obj(name, [c - x * w - y * h, c + x * w - y * h, c + x * w + y * h, c - x * w + y * h], [(0, 1, 2, 3)], None, m.mat, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
    ob.visible_camera = ob.visible_diffuse = ob.visible_transmission = ob.visible_shadow = ob.visible_volume_scatter = False; return ob


def coat_mat(name='fluid_coat'): return liquid_mat(name, tint=(.99, .86, .56), density=3., body=0., shadow=(1., .97, .90))


# ---- one sheet of liquid -----------------------------------------------------------------------------------------------------------
def _pnoise(rng, n, ks, fall=.8):
    """Periodic noise of the azimuth, unit RMS."""
    th = np.linspace(0, TAU, n, endpoint=False); y = sum(k ** -fall * rng.uniform(.6, 1.) * np.cos(k * th + rng.uniform(0, TAU)) for k in ks); return y / (y.std() + 1e-9)


def _wrap(a, m): return (a + m) % (2 * m) - m


class _Sheet:
    """A crown: every fluid parcel leaves the surface at time tau (label s = 0..1 from the rim down) and then flies ballistically. The free
    edge retracts at the Taylor-Culick speed and collects into a rim; the rim is scalloped, and fluid drains into the cusps, which throw
    ligaments: chains of beads joined by thinning threads that pinch off into droplets."""
    NT = 48

    def __init__(s, rng, c=(0, 0), H=3., R0=.8, R1=1.8, flare=2.2, Te=.32, t0=0., nf=16, rag=.14, asym=0., az=0., drift=(0, 0), ell=(1, 1, 0), a0=.034, vtc=2.2, lig=1., beads=(2, 5), thick=1., collar=1., ks=(1, 2, 3, 5), holes=15, burst=.62, reach=2.2, NTH=256, NS=34, g=G):
        s.__dict__.update({k: v for k, v in locals().items() if k not in ('s', 'rng')}); n = NTH; s.th = np.linspace(0, TAU, n, endpoint=False); s.c = np.asarray(c, float)
        f = np.sort((np.arange(nf) + rng.uniform(-.30, .30, nf)) * TAU / nf); s.f = f; s.fs = rng.uniform(.35, 1.5, nf) ** 1.3
        k = np.searchsorted(f, s.th, side='right'); lo = np.where(k == 0, f[-1] - TAU, f[(k - 1) % nf]); hi = np.where(k == nf, f[0] + TAU, f[k % nf]); w = (s.th - lo) / (hi - lo); s.arc = (4 * w * (1 - w)).clip(0) ** .62
        str_ = np.where(w < .5, s.fs[(k - 1) % nf], s.fs[k % nf]); s.m = (1 + asym * np.cos(s.th - az)).clip(.12)
        s.nz = (1 + rag * _pnoise(rng, n, ks) + .035 * _pnoise(rng, n, (7, 9, 12)) + .05 * (1 - s.arc) ** 1.6 * (str_ - .4)).clip(.25) * s.m ** .8; lo_ = .7 * reach; s.nz = np.where(s.nz > lo_, lo_ + (reach - lo_) * (1 - np.exp(-(s.nz - lo_) / (reach - lo_))), s.nz); s.nr = (1 + rag * _pnoise(rng, n, ks)) * s.m; s.big = float(np.clip((H / 2.7) ** .8, .5, 2.4))
        s.na = (1 + .55 * (1 - s.arc) ** 2 + .16 * _pnoise(rng, n, (13, 19, 27))).clip(.72); s.wr = _pnoise(rng, n, (3, 5, 8, 11)); s.wr2 = _pnoise(rng, n, (6, 9, 14)); s.vary = 1 + .16 * np.cos(np.arange(n) * TAU / n * int(nf * 3.4) + rng.uniform(0, 6))
        q = np.linspace(0, 1, s.NT); s.tau = q ** 1.35 * Te; s.V0 = math.sqrt(2 * g * H); s.E = 1 - .94 * q ** 1.05; s.rb = R0 + (R1 - R0) * np.sqrt(s.tau / Te); s.trr = .34
        ca, sa = math.cos(ell[2]), math.sin(ell[2]); ex, ey = np.cos(s.th) * ell[0], np.sin(s.th) * ell[1]; s.ex, s.ey = ex * ca - ey * sa, ex * sa + ey * ca; s.life = 2 * s.V0 * s.nz.max() / g + .1; s.space = TAU * (R1 + flare * .5) / nf
        ta = s.V0 / g; s.hole = [((k_ + rng.uniform(.05, .95)) * TAU / max(holes, 1), rng.uniform(.10, .62), ta * (burst + 1.0 * rng.uniform(0, 1) ** 1.1) * 1.25, rng.uniform(7.5, 11.5), rng.uniform(0, 6, 3)) for k_ in range(holes)]; s.hole += [((k_ + rng.uniform(.05, .95)) * TAU / max(holes, 1), rng.uniform(.0, 1.) ** 1.3 * .8, ta * rng.uniform(1.0, 1.75), rng.uniform(9., 14.), rng.uniform(0, 6, 3)) for k_ in range(int(holes * 1.2))]; s.kwi = [(int(rng.choice([-1, 1]) * rng.integers(4, 15)), rng.uniform(2, 7), rng.uniform(0, 6)) for _ in range(7)]
        # rim history on a fine time grid, from which ligaments are launched
        s.tt = np.linspace(0, s.life, 100); R = [s.grid(t, 6) for t in s.tt]; s.rP = np.array([x[0][:, 0] for x in R]); s.rV = np.array([x[2][:, 0] for x in R]); s.rT = np.array([A_ / (np.linalg.norm(A_, axis=1, keepdims=True) + 1e-9) for A_ in (x[0][:, 0] - x[0][:, 5] for x in R)]); s._ligaments(rng)

    # -- sheet
    def _col(s, t):
        tt = np.minimum(s.tau, t)[None]; a = np.maximum(t - tt, 0); E = np.interp(tt[0], s.tau, s.E)[None]; rb = np.interp(tt[0], s.tau, s.rb)[None]; vz = s.V0 * s.nz[:, None] * E; fl = s.flare * s.nr[:, None] * E ** .6; e = np.exp(-a / s.trr)
        return rb + fl * (1 - e), vz * a - .5 * s.g * a * a, fl * e / s.trr, vz - s.g * a, a

    def grid(s, t, cols=None):
        t = max(t, 1e-4); r, z, vr, vz, a = s._col(t); dl = np.hypot(np.diff(r, axis=1), np.diff(z, axis=1)); L = np.concatenate([np.zeros((s.NTH, 1)), np.cumsum(dl, 1)], 1); tot = L[:, -1:]
        D = np.minimum(s.vtc * max(t - .02, 0) * .42 * (1 + max(0, t - .3) * 1.2) + .40 * min(s.space, 1.0) * s.arc * min(1., t / .22) ** .8, .86 * tot[:, 0]); rr = s.thick * (.052 + .050 * np.sqrt(np.minimum(D, 1.4))) * (1.28 - .42 * s.arc) * (1 + (s.vary - 1) * min(1, t / .25)); rr = np.minimum(rr, .02 + .35 * tot[:, 0])
        n = s.NS; x = np.array([0, .4, .9, 1.7]); nr_ = np.minimum(x[None] * rr[:, None], tot * np.array([0, .06, .13, .25])[None]); rest = (tot[:, 0] - D)[:, None]; nr_ = np.minimum(nr_, rest * np.array([0, .2, .45, .8])[None]); u = np.linspace(0, 1, n - 3)[1:] ** 1.1; S = (np.concatenate([nr_, nr_[:, -1:] + (rest - nr_[:, -1:]) * u[None]], 1) + D[:, None])[:, :cols]
        k = (L[:, None, :] <= S[:, :, None]).sum(-1).clip(1, s.NT - 1); l0, l1 = np.take_along_axis(L, k - 1, 1), np.take_along_axis(L, k, 1); u = ((S - l0) / (l1 - l0 + 1e-9)).clip(0, 1); at = lambda q: np.take_along_axis(q, k - 1, 1) * (1 - u) + np.take_along_axis(q, k, 1) * u
        R, Z, VR, VZ, a = at(r), at(z), at(vr), at(vz), at(np.broadcast_to(a, r.shape)); xs = S - D[:, None]; wob = (s.wr[:, None] * np.sin(a * 9. + 1.3) + s.wr2[:, None] * np.sin(a * 15.)) * .05 * np.clip(a * 5, 0, 1) * min(1., s.H / 2.) + sum(np.sin(kt * s.th[:, None] + ks * a * 3.2 + ph) for kt, ks, ph in s.kwi) * .020 * np.clip(a * 4, 0, 1.6); wob = wob * s.big + .006 * np.cos(xs * 27.) * np.exp(-xs / .35) * np.clip(xs / .15, 0, 1); R = R + wob
        h = s.a0 * s.na[:, None] * (1 + .5 * np.exp(-Z.clip(0) / .25)); h = h + (rr[:, None] - h) * np.exp(-((S - D[:, None]) / (rr[:, None] * .95 + 1e-6)) ** 2); ex, ey = s.ex[:, None], s.ey[:, None]; dx, dy = s.drift; dr = 1 - np.exp(-a / .8)
        P = np.stack([s.c[0] + R * ex + dx * .8 * dr, s.c[1] + R * ey + dy * .8 * dr, Z], -1)
        for th0, q0, t0, vh, ph in s.hole if cols is None else ():                    # ruptures: holes open at the Taylor-Culick speed, sweeping their fluid into a rim
            if t <= t0: continue
            j = int(th0 / TAU * s.NTH) % s.NTH; i = int(q0 * (n - 1)); d = np.linalg.norm(P - P[j, i], axis=-1); rad = vh * (t - t0) * (1 + .16 * np.sin(3 * s.th * s.nf / 5 + ph[0])[:, None] + .10 * np.sin(S * 6 + ph[1])); e = d - rad; w = .055 + .028 * min(1.5, vh * (t - t0)); h = np.where(e < 0, 0, h + (max(0, w) - h).clip(0) * np.exp(-(e / (w * 1.1)) ** 2))
        V = np.stack([VR * ex + dx * np.exp(-a / .8), VR * ey + dy * np.exp(-a / .8), np.where(a > 0, VZ, 0)], -1); return P, h, V

    def collar_grid(s, t):
        """The swollen foot of the crown, a ring ridge that melts into the surface."""
        k = s.collar * min(1., t / .07) * float(np.clip((s.life * .40 - t) / .16, 0, 1)); rb = np.interp(min(t, s.Te), s.tau, s.rb); q = np.array([-.20, -.11, -.05, 0, .06, .13, .23]); hz = np.array([-.115, -.080, -.05, -.02, -.05, -.080, -.115]); rad = np.array([.085, .085, .085, .085, .085, .085, .085]); m = np.clip(s.m, .3, 1.25)[:, None]
        R = rb + q[None] * m; P = np.stack([s.c[0] + R * s.ex[:, None], s.c[1] + R * s.ey[:, None], (hz[None] - .10 * (1 - k)) * np.ones_like(R)], -1); return P, rad[None] * k * m ** .5 * np.ones_like(R), np.zeros_like(P)

    # -- ligaments
    def rim(s, th, t, X):
        """Interpolate a rim history array X (T, NTH, 3) at azimuths th and times t."""
        i = np.clip(np.asarray(t) / s.tt[1], 0, len(s.tt) - 1.001); i0 = i.astype(int); u = (i - i0)[..., None]; j = (np.asarray(th) % TAU) / TAU * s.NTH; j0 = j.astype(int) % s.NTH; j1 = (j0 + 1) % s.NTH; w = (j - np.floor(j))[..., None]
        return (X[i0, j0] * (1 - w) + X[i0, j1] * w) * (1 - u) + (X[i0 + 1, j0] * (1 - w) + X[i0 + 1, j1] * w) * u

    def _ligaments(s, rng):
        B = []
        for j in range(s.nf):
            m = np.interp(s.f[j], s.th, s.m); n = int(rng.integers(*s.beads)); st = s.fs[j] * min(1.3, m); R = rng.uniform(.080, .125) * (.72 + .32 * st) * s.thick
            if m < .3: continue
            for i in range(n): B.append((s.f[j], .05 + rng.uniform(0, .03) + i * rng.uniform(.045, .075), (3.4 + 3.6 * st) * (.85 ** i) * s.lig * rng.uniform(.85, 1.15), R * (1.12 if i == 0 else rng.uniform(.62, .95)), j, i, rng.normal(0, .55), rng.normal(0, .45)))
        s.b = np.array(B).reshape(-1, 8); n = len(s.b); th, t0, w, R, j = s.b[:, :5].T; s.nxt = np.where(np.r_[j[1:], -1] == j, np.arange(n) + 1, -1); P0, V0, T = s.rim(th, t0, s.rP), s.rim(th, t0, s.rV), s.rim(th, t0, s.rT); tan = np.stack([-np.sin(th), np.cos(th), 0 * th], 1)
        s.bP = P0; s.bV = V0 + T * w[:, None] + tan * s.b[:, 6:7] + np.array([0, 0, 1.]) * s.b[:, 7:8]; s.bR = R; s.t0b = t0
        # when does the thread below each bead snap?  length criterion, evaluated on a fine grid
        tg = np.linspace(0, s.life, 160); d = np.array([np.linalg.norm(s.lower(t)[0] - s.bead_pos(t)[0], axis=1) for t in tg]); lim = R * rng.uniform(5.5, 9.5, n); hit = (d > lim[None]) & (tg[:, None] > t0[None]); s.tb = np.where(hit.any(0), tg[hit.argmax(0)], np.inf); s.lim = lim
        up = np.full(n, -np.inf); m = s.nxt >= 0; up[s.nxt[m]] = s.tb[m]; s.tdet = np.maximum(s.tb, np.where(np.isfinite(up) | (up == np.inf), up, 0)) + .012

    def bead_pos(s, t):
        a = np.maximum(t - s.t0b, 0)[:, None]; k = .35; e = np.exp(-k * a); P = s.bP + np.concatenate([s.bV[:, :2] * (1 - e) / k, s.bV[:, 2:] * a - .5 * s.g * a * a], 1); V = np.concatenate([s.bV[:, :2] * e, s.bV[:, 2:] - s.g * a], 1); live = t > s.t0b; Q = s.rim(s.b[:, 0], np.full(len(s.b), t), s.rP)
        return np.where(live[:, None], P, Q), V, live

    def lower(s, t):
        """Position / velocity / radius of whatever each bead hangs on to: the next bead of its chain once that exists, else the cusp of the rim."""
        P, V, live = s.bead_pos(t); n = len(P); th = s.b[:, 0]; tt = np.full(n, t); Q, W, r = s.rim(th, tt, s.rP), s.rim(th, tt, s.rV), np.full(n, .075 * s.thick); m = (s.nxt >= 0) & live[np.maximum(s.nxt, 0)]; k = s.nxt[m]; Q[m], W[m], r[m] = P[k], V[k], s.bR[k]; return Q, W, r

    def chain(s, t, M=14):
        P, V, live = s.bead_pos(t); Q, W, r2 = s.lower(t); grow = np.clip((t - s.t0b) / .035, 0, 1); R = np.where(live & (t < s.tdet), s.bR * grow ** .5, 0.); u = np.linspace(0, 1, M)[None]; L = np.linalg.norm(Q - P, axis=1); x = np.clip(L / s.lim, 0, 1)[:, None]
        thick = np.minimum(s.bR, r2)[:, None] * .72; nk = thick * (1 - x ** 1.8) ** .6; prof = nk + (thick - nk) * np.abs(2 * u - 1) ** 3.; ok = (live & (t < s.tb) & (L > 1e-4))[:, None]; T = s.rim(s.b[:, 0], np.full(len(P), t), s.rT); bow = (Q - P) * 0
        X = P[:, None] + (Q - P)[:, None] * u[..., None] + bow[:, None] * (u * (1 - u))[..., None]; return P, R, V, X.reshape(-1, 3), (prof * ok).reshape(-1), (V[:, None] + (W - V)[:, None] * u[..., None]).reshape(-1, 3)

    def cage(s, t):
        live = 0. if t <= 0 else 1.; P, h, V = s.grid(t); K, kr, kv = s.collar_grid(t); B, R, W, X, xr, xv = s.chain(max(t, 0)); f = lambda a: a.reshape(-1, 3); return np.concatenate([f(P), f(K), B, X]), np.concatenate([h.ravel(), kr.ravel(), R, xr]) * live, np.concatenate([f(V), f(kv), W, xv])

    def faces(s):
        o, out = 0, []
        for ns in (s.NS, 7): i, j = np.meshgrid(np.arange(s.NTH), np.arange(ns - 1), indexing='ij'); k = (i + 1) % s.NTH; out.append(np.stack([i * ns + j, i * ns + j + 1, k * ns + j + 1, k * ns + j], -1).reshape(-1, 4) + o); o += s.NTH * ns
        return np.concatenate(out), o + len(s.b) * 15

    def free_drops(s, rng):
        """Droplets released by the ligaments: (birth, position, velocity, radius, axis of the last thread)."""
        out = []; hz = s.life
        for i in range(len(s.b)):
            if s.tdet[i] < hz:
                t = s.tdet[i]; P, V, _ = s.bead_pos(t); Q, _, _ = s.lower(t); ax = Q[i] - P[i]; out.append((t, P[i], V[i], s.bR[i], ax / (np.linalg.norm(ax) + 1e-9), 1.))
            if s.tb[i] < hz and rng.random() < .75:
                t = s.tb[i]; P, V, _ = s.bead_pos(t); Q, W, _ = s.lower(t); u = rng.uniform(.35, .65); out.append((t, P[i] + (Q[i] - P[i]) * u, V[i] + (W[i] - V[i]) * u + rng.normal(0, .5, 3), s.bR[i] * rng.uniform(.28, .45), np.array([0, 0, 1.]), .6))
        for th0, q0, t0, vh, ph in s.hole:                    # where the sheet tears, its webs become droplets
            snap = [(t0 + a, s.grid(t0 + a)) for a in (rng.uniform(.02, .06), rng.uniform(.06, .11))]
            for _ in range(int(rng.integers(5, 11))):
                t, (P, h, V) = snap[int(rng.integers(2))]; j = int((th0 + rng.normal(0, .8 / (s.R1 + 1))) / TAU * s.NTH) % s.NTH; i = int(np.clip(q0 + rng.normal(0, .18), 0, .95) * (s.NS - 1)); p = P[j, i]
                if p[2] > .1: out.append((t, p, V[j, i] + rng.normal(0, 1.3, 3), float(np.clip(rng.lognormal(math.log(.042), .45), .018, .11)), A.norm(rng.normal(0, 1, 3)), 1.2))
        return out


# ---- droplets -----------------------------------------------------------------------------------------------------------------------
class _Drops:
    """Free droplets on ballistic arcs with drag. Each is an ellipsoid with a pear term: stretched along its velocity when fast, ringing
    in its Rayleigh mode after pinch-off when slow."""
    def __init__(s, rows, g=G, seed=0):
        n = len(rows); s.n = n; s.g = g; rng = np.random.default_rng(seed + 77); s.t0 = np.array([r[0] for r in rows]); s.P0 = np.array([r[1] for r in rows]).reshape(-1, 3); s.V0 = np.array([r[2] for r in rows]).reshape(-1, 3); s.R = np.array([r[3] for r in rows]); s.ax = np.array([r[4] for r in rows]).reshape(-1, 3); s.k = np.clip(.012 / s.R, .08, 1.6)
        s.w = np.sqrt(8 * GAMMA / s.R ** 3).clip(0, 60); s.ph = rng.uniform(-.5, .5, n); s.amp = rng.uniform(.14, .34, n) * np.array([r[5] for r in rows]); s.t1 = np.full(n, np.inf); s.kind = np.zeros(n, int); s.zf = np.zeros(n)

    def pos(s, t, i=slice(None)):
        a = np.maximum(t - s.t0[i], 0)[..., None]; k = s.k[i][..., None]; e = np.exp(-k * a); gk = s.g / k; V = s.V0[i] * e; V = V - np.array([0, 0, 1.]) * gk * (1 - e); P = s.P0[i] + s.V0[i] * (1 - e) / k - np.array([0, 0, 1.]) * (gk * (a - (1 - e) / k)); return P, V

    def landings(s, z0, wall=True, pad=None, tmax=6.):
        """Find when each droplet meets the broth (kind 1), the bowl wall / rim (2), the counter (3) or the pad (4). z0 = origin height."""
        tg = np.linspace(0, tmax, 1500)
        for i in range(s.n):
            t = s.t0[i] + tg; P, V = s.pos(t, np.full(len(t), i)); r = np.hypot(P[:, 0], P[:, 1]); z = P[:, 2] + z0; R = s.R[i]; inside = r < C.BROTH_R; hit = [(np.argmax(c) if c.any() else 10 ** 9, kd) for c, kd in (((z < C.BROTH_Z - R * .3) & inside & (V[:, 2] < 0), 1), ((z < R * .5) & (r > C.BROTH_R), 3))]
            if wall: w = (r > C.BROTH_R + (z - C.BROTH_Z).clip(0) * .39 - R) & (r < C.BOWL_RIM_R + .26) & (z < C.BOWL_RIM_Z + R * .5) & (z > C.BROTH_Z - .5) if r[0] < C.BROTH_R else (r < C.BOWL_RIM_R) & (z < C.BOWL_RIM_Z) & (z > 6); hit.append((np.argmax(w) if w.any() else 10 ** 9, 2))
            if pad: w = (np.hypot(P[:, 0] - pad[0], P[:, 1] - pad[1]) < pad[2]) & (z < pad[3] + R * .4) & (V[:, 2] < 0); hit.append((np.argmax(w) if w.any() else 10 ** 9, 4))
            j, kd = min(hit)
            if j < 10 ** 9: s.t1[i], s.kind[i] = t[j], kd
        return s

    def cage(s, t, rate=1.):
        """(n*5, 3) cage at time t; `rate` = splash seconds per film second (slow motion shows less streak and more wobble)."""
        tc = np.minimum(t, s.t1); P, V = s.pos(tc); a = np.maximum(tc - s.t0, 0); sp = np.linalg.norm(V, axis=1) + 1e-6; live = (t >= s.t0) & (t < s.t1); up = np.where(np.abs(V[:, 2:3]) / sp[:, None] > .95, np.array([[1., 0, 0]]), np.array([[0, 0, 1.]])); d = V / sp[:, None]
        damp = np.exp(-a / (.25 + s.R * 3)); see = 1 / (1 + (s.w * rate / 40) ** 4); ring = s.amp * damp * np.cos(s.w * a + s.ph) * see; fast = np.clip(sp * rate / 60, 0, 1) * .45 * (s.R < .2); ax = d + (s.ax - d) * np.exp(-a / .12)[:, None]; ax /= np.linalg.norm(ax, axis=1, keepdims=True) + 1e-9; k = (1 + ring) * (1 + fast)
        u = np.cross(ax, up); u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9; w = np.cross(ax, u); tri = 1 + .5 * ring * np.sin(s.w * .61 * a + 2 * s.ph); R = s.R * np.where(live, np.clip(a / .02 + .35, 0, 1), 0); q = k ** -.5; pear = R * (.30 * np.exp(-a / .07) + .06 * ring)
        flat = (s.kind == 3) & (t >= s.t1)
        if flat.any(): m = flat; b = np.clip((t - s.t1[m]) / .06, 0, 1); ax[m] = (0, 0, 1); u[m] = (1, 0, 0); w[m] = (0, 1, 0); R[m] = s.R[m]; k[m] = 1 - .62 * b; q[m] = 1 + .55 * b; pear[m] = 0; tri[m] = 1; P[m, 2] = -s.z0c + s.R[m] * .30 * k[m]
        return np.stack([P, P + u * (R * q * tri)[:, None], P + w * (R * q / tri)[:, None], P + ax * (R * k)[:, None], P + ax * pear[:, None]], 1).reshape(-1, 3)


class _Chains:
    """Dripping and pouring: each source emits beads one after another, joined by threads that thin and snap. A long interval gives a pendant
    drop that swells, sags, necks and falls; a short one gives an unbroken stream that beads up further down.
    beads: list of (source index, release time, radius, swell seconds); src(t) -> (P (S,3), V (S,3)) of all sources at time t."""
    M = 9

    def __init__(s, beads, src, rng, g=G, lim=(6., 11.), kick=1.4, zmin=-1e9, snap=57):
        beads = sorted(beads, key=lambda b: (b[0], b[1])); vel = [b[4] if len(b) > 4 else None for b in beads]; s.src, s.g, s.n, s.zmin = src, g, len(beads), zmin; B = np.array([b[:4] for b in beads], float).reshape(-1, 4); s.k = B[:, 0].astype(int); s.t0, s.R, s.sw = B[:, 1], B[:, 2], np.maximum(B[:, 3], .02); n = s.n; s.P0, s.V0 = np.zeros((n, 3)), np.zeros((n, 3))
        for i in range(n): P, V = src(s.t0[i]); s.P0[i] = P[s.k[i]] - [0, 0, s.R[i] * 1.15 * (vel[i] is None)]; s.V0[i] = V[s.k[i]] * [.8, .8, .35] + [0, 0, -kick * rng.uniform(.6, 1.4)] + rng.normal(0, .12, 3) if vel[i] is None else vel[i]
        s.nxt = np.where(np.r_[s.k[1:], -1] == s.k, np.arange(n) + 1, -1) if n else np.zeros(0, int); s.lim = s.R * rng.uniform(*lim, n) + .05; s.tb = np.full(n, np.inf); tg = np.arange(1, snap + 1) / 120.
        for i in range(n):                              # when does the thread above bead i snap?
            for a in tg:
                t = s.t0[i] + a; j = s.nxt[i]; up = s._free(j, t)[0] if j >= 0 and t > s.t0[j] else src(t)[0][s.k[i]]
                if np.linalg.norm(up - s._free(i, t)[0]) > s.lim[i]: break
            s.tb[i] = t
        prev = np.full(n, -np.inf); m = s.nxt >= 0; prev[s.nxt[m]] = s.tb[m]; s.tdet = np.maximum(s.tb, prev) + .012

    def _free(s, i, t): a = max(t - s.t0[i], 0.); return s.P0[i] + s.V0[i] * a - np.array([0, 0, .5 * s.g * a * a]), s.V0[i] - np.array([0, 0, s.g * a])

    def cage(s, t):
        """Beads still attached plus their threads: points, radii, velocities (n * (1 + M) of them)."""
        n, M = s.n, s.M; S, W = s.src(t); a = np.maximum(t - s.t0, 0)[:, None]; F = s.P0 + s.V0 * a - np.array([0, 0, .5]) * s.g * a * a; U = s.V0 - np.array([0, 0, 1.]) * s.g * a; gr = np.clip((t - s.t0 + s.sw) / s.sw, 0, 1); free = t > s.t0; top = S[s.k]; tv = W[s.k]; hang = top - np.array([0, 0, 1.]) * (s.R * (.15 + 1.0 * gr ** 1.5))[:, None]; P = np.where(free[:, None], F, hang); V = np.where(free[:, None], U, tv); R = np.where((gr > 0) & (t < s.tdet), s.R * gr ** .4, 0)
        up, uv = top.copy(), tv.copy(); m = s.nxt >= 0; j = s.nxt[m]; r = t > s.t0[j]; q = np.nonzero(m)[0][r]; up[q], uv[q] = P[s.nxt[q]], V[s.nxt[q]]; L = np.linalg.norm(up - P, axis=1); x = np.clip(L / s.lim, 0, 1)[:, None]; u = np.linspace(0, 1, M)[None]; th = (s.R * .78)[:, None]; nk = th * (1 - x ** 1.5) ** .7; prof = (nk + (th - nk) * np.abs(2 * u - 1) ** 3) * ((gr > 0) & (t < s.tb))[:, None] * np.minimum(gr * 2, 1)[:, None] ** .5; X = P[:, None] + (up - P)[:, None] * u[..., None]; Y = V[:, None] + (uv - V)[:, None] * u[..., None]
        Q, rr, vv = np.concatenate([P, X.reshape(-1, 3)]), np.concatenate([R, prof.ravel()]), np.concatenate([V, Y.reshape(-1, 3)]); return Q, np.where(Q[:, 2] > s.zmin, rr, 0), vv

    def rows(s, rng, tmax=1e9):
        out = []
        for i in range(s.n):
            if s._free(i, s.tdet[i])[0][2] < s.zmin: continue
            if s.tdet[i] < tmax: t = s.tdet[i]; P, V = s._free(i, t); out.append((t, P, V, s.R[i], np.array([0, 0, 1.]), .9))
            if s.tb[i] < tmax and s.R[i] > .04 and rng.random() < .7:
                t = s.tb[i]; P, V = s._free(i, t); T, W = s.src(t); j = s.nxt[i]; Q = s._free(j, t)[0] if j >= 0 and t > s.t0[j] else T[s.k[i]]; u = rng.uniform(.4, .7); out.append((t, P + (Q - P) * u, V * (1 - u * .5), s.R[i] * rng.uniform(.25, .42), np.array([0, 0, 1.]), .5))
        return out


def _drops_data(rows, frames, times, rates, seed=0, pad=None, wall=True, g=G, z0=0.):
    """Free droplets (rows in world space) -> (cage vertices per frame, level of detail, landings)."""
    D = _Drops(rows, g, seed); D.z0c = z0; D.landings(z0, wall=wall, pad=pad); Y = np.stack([D.cage(t, r) for t, r in zip(times, rates)]).astype(np.float32); Y[..., 2] += z0; lod = np.repeat(np.where(D.R < .03, 1, np.where(D.R < .09, 2, 3)), 5).astype(np.float32); ev = []
    for i in np.nonzero(np.isfinite(D.t1))[0]: P, V = D.pos(np.array([D.t1[i]]), np.array([i])); ev.append(dict(f=float(np.interp(D.t1[i], times, frames)), x=float(P[0, 0]), y=float(P[0, 1]), z=float(P[0, 2] + z0), kind={1: 'broth', 2: 'wall', 3: 'counter', 4: 'pad'}[int(D.kind[i])], speed=float(np.linalg.norm(V)), r=float(D.R[i])))
    return Y, lod, sorted(ev, key=lambda e: e['f'])


def _drops_make(name, path, lod, f0, mat, collection=None): ob = _points_mesh(name, len(lod), None, mat, collection, dict(lod=lod)); _play(ob, path, f0); ob.modifiers.new('Drops', 'NODES').node_group = _drops_tree(name, mat); return ob


def _drops_obj(name, rows, frames, times, rates, mat, seed=0, collection=None, pad=None, wall=True, g=G, z0=0.):
    """Bake free droplets: rows = [(t0, position, velocity, radius, axis, wobble)] in world space, seconds of `times`. Returns (object, landing events)."""
    Y, lod, ev = _drops_data(rows, frames, times, rates, seed, pad, wall, g, z0); return _drops_make(name, _store(name, Y, int(frames[0])), lod, int(frames[0]), mat, collection), ev


def _rain_on(ripples, events, gain=1.):
    """Every droplet that lands in the broth punches its own little crater."""
    if ripples is None: return
    for e in events:
        if e['kind'] == 'broth' and e['r'] > .02: ripples.drop(e['f'], e['x'], e['y'], gain * min(1.6, (e['r'] / .10) ** 1.5 * (e['speed'] / 25) ** .7), max(.18, e['r'] * 2.6))


def _pour(name, ch, rng, fr, tm, rt, mat, collection=None, ripples=None, voxel=.030, pad=None):
    """Objects for a _Chains: the attached streams (level-set skin) and the free droplets."""
    CG = [ch.cage(t) for t in tm]; N = len(CG[0][0]); X = np.stack([np.concatenate([q, np.stack([r, r * 0, r * 0], 1), v * k]) for (q, r, v), k in zip(CG, rt)]); skin = _points_mesh(name + '_stream', 3 * N, None, mat, collection); _bake(skin, name + '_stream', X, int(fr[0])); skin.modifiers.new('Skin', 'NODES').node_group = _skin_tree(name + '_stream', N, voxel, mat, sub=0, thin=.004)
    drops, ev = _drops_obj(name + '_drips', ch.rows(rng, tm[-1]) or [(1e9, np.zeros(3), np.zeros(3), .01, np.array([0, 0, 1.]), 0.)], fr, tm, rt, mat, 5, collection, pad); _rain_on(ripples, ev, .8); return skin, drops, ev


def _cling(X, V, seg, rad, inside, rng, per_cm=1.1, size=(.038, .056), speed=.8, full=.074):
    """Beads of broth on one strand X (F, M, 3). They hang on its underside, creep down by fits and starts and are born again where it leaves the lips (`inside` = cm of it already
    swallowed, per frame). At a tail that hangs free they gather to one drop, which falls when its radius reaches `full`. Returns centres (F, n, 4, 3), radii (F, n, 4) and
    velocities (the four balls of a bead make a drop with a tail), and the drops let go: [(frame index, position, velocity, radius)]."""
    F, M = X.shape[:2]; S = np.arange(M) * seg; T = np.gradient(X, axis=1); T /= np.linalg.norm(T, axis=-1, keepdims=True) + 1e-9; z = X[..., 2] - C.BROTH_Z; wet = z < .05; free = ~wet[:, -1] & (S[-1] > inside + .2); low = np.array([S[int(wet[i].argmax()) if wet[i].any() else M - 1] for i in range(F)]); low = np.maximum(_smooth(low, 1.2), inside + .1); n = max(3, int(round(per_cm * np.median((low - inside).clip(.5)))))
    pos = inside[0] + (np.arange(n) + rng.uniform(.15, .85, n)) / n * (low[0] - inside[0]); age = np.full(n, 9.); r0 = rng.uniform(*size, n); az = rng.normal(0, 1, (n, 3)); ph = rng.uniform(0, 6, (n, 2)); kk = np.arange(4); B, Br, Bv = np.zeros((F, n + 1, 4, 3)), np.zeros((F, n + 1, 4)), np.zeros((F, n + 1, 4, 3)); down = np.array([0, 0, -1.]); vol, gone, shape = 0., [], np.array([1., .80, .58, .38])
    def at(A_, q): q = np.clip(q / seg, 0, M - 1.01); j = q.astype(int); w = (q - j)[..., None]; return A_[j] * (1 - w) + A_[j + 1] * w
    for i in range(F):
        t = at(T[i], pos); go = (.10 + 1.9 * np.clip(np.sin(ph[:, 0] + i * .11) + .6 * np.sin(ph[:, 1] + i * .27), 0, 1.6) ** 2) * speed * np.clip(-t[:, 2], 0, 1) * (r0 / .05) ** 2
        if i:
            pos = pos + go / FPS; age = age + 1 / FPS; end = pos > low[i] - .05; vol += free[i] * float((r0[end] ** 3).sum()); new = end | (pos < inside[i] + .02); born = inside[i] + rng.uniform(.10, .55, n) * (low[i] - inside[i]); r1, a1 = rng.uniform(*size, n), rng.normal(0, 1, (n, 3)); pos = np.where(new, born, pos); age = np.where(new, 0., age); r0 = np.where(new, r1, r0); az = np.where(new[:, None], a1, az)
        q = (pos[:, None] - kk * .034).clip(0); P, t = at(X[i], q), at(T[i], q); d = down - t * -t[..., 2:]; e = az[:, None] - t * (az[:, None] * t).sum(-1, keepdims=True); d = d + .30 * e; d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
        g = 1 - np.exp(-age / .35); r = r0 * g * np.clip((pos - inside[i]) / .25, 0, 1) * np.clip((low[i] - pos) / .12, 0, 1); R = r[:, None] * shape; B[i, :n] = P + d * (rad * .80 + .10 * r[:, None, None]); Br[i, :n] = np.where(R > .008, R, 0.); Bv[i, :n] = at(V[i], q) + t * go[:, None, None]
        vol = (vol + .9e-4 / FPS) if free[i] else 0.; r = vol ** (1 / 3); fast = np.linalg.norm(V[i, -1]) > 14; e = X[i, -1]; u = down + .5 * T[i, -1]; u /= np.linalg.norm(u)          # the drop at the tail: fed by the beads and by the film
        if r > full or (fast and r > .03): gone.append((i, e + u * .75 * r, V[i, -1] * .9, .92 * r)); vol = (.34 * full) ** 3 if not fast else 0.; r = vol ** (1 / 3)
        c = e + u * .62 * r; B[i, n] = c - u * (kk * .60 * r)[:, None]; Br[i, n] = np.where(r > .012, r * np.array([1., .86, .66, .45]), 0.); Bv[i, n] = V[i, -1]
    return B, Br, Bv, gone


def _wet_coat(name, X, V, seg, rad, mid, f0, dry, coat, mat, voxel=.034, collection=None, beads=None):
    """Film of broth on strands X (F, N, M, 3): wet neighbours bridge with menisci, beads run down from node `mid`. dry = seconds since each node left the broth."""
    F, n, M = X.shape[:3]; z = X[..., 2] - C.BROTH_Z; rng = np.random.default_rng(17); film = .012 + .055 * np.exp(-dry / .55); nb = max(1, int(5 * n * coat)); bi = rng.integers(0, n, nb); sd = rng.choice([-1, 1], nb); sd = np.where(mid[bi] < 4, 1, sd); per = rng.uniform(.9, 2.6, nb); b0 = rng.uniform(0, 1, nb); br = rng.uniform(.035, .075, nb) * min(1., rad / .11); B = np.zeros((F, nb, 4, 3)); Br = np.zeros((F, nb, 4)); Bv = np.zeros((F, nb, 4, 3)); kk = np.arange(4)
    def dry_length(q):                                  # nodes from the grip down to the waterline, to a fraction of a node
        k = int((q > 0).argmin()) if (q <= 0).any() else len(q) - 1; return float(k) if k == 0 or q[k] > 0 else k - 1 + q[k - 1] / (q[k - 1] - q[k])
    LN = _smooth([[dry_length(z[i, a, mid[a]::g]) for a, g in zip(bi, sd)] for i in range(F)], 1.5)
    for i in range(F):                                  # beads of broth run down the strands, faster when there is more of it
        u = (b0 + i / FPS / per) % 1; ln = LN[i]; q = mid[bi] + sd * u ** 1.4 * np.maximum(ln, 1); q = np.clip(q[:, None] - sd[:, None] * kk * .055 / seg, 0, M - 1.01); j = q.astype(int); w = (q - j)[..., None]; bb = bi[:, None]; P = X[i][bb, j] * (1 - w) + X[i][bb, j + 1] * w; dr = dry[i][bb, j]; B[i] = P; Bv[i] = V[i][bb, j] + np.array([0, 0, -1.]) * (ln * seg / per)[:, None, None] * 1.2; Br[i] = np.where(P[..., 2] > C.BROTH_Z - .1, (rad + (br[:, None] * (1 - .27 * kk) * (.35 + np.exp(-dr / 1.3)) * coat) * np.sin(np.pi * u.clip(0, 1))[:, None] ** .4), 0)
    skin = rad + .006 + film * coat
    if beads is not None: B, Br, Bv = beads[:3]; nb = B.shape[1]; skin = skin - .022 * (1 - np.exp(-dry / .8)); skin = np.where(skin < rad - .006, 0., skin)          # a single hero strand drains until its bare surface shows, and keeps its own beads
    K = n * M; N = K + nb * 4; Y = np.zeros((F, 3 * N, 3), np.float32); Y[:, :K] = X.reshape(F, K, 3); Y[:, K:N] = B.reshape(F, -1, 3); Y[:, N:N + K, 0] = np.where(z > -.25, skin, 0).reshape(F, K); Y[:, N + K:2 * N, 0] = Br.reshape(F, -1); Y[:, 2 * N:2 * N + K] = V.reshape(F, K, 3); Y[:, 2 * N + K:] = Bv.reshape(F, -1, 3); i = np.arange(n)[:, None] * M + np.arange(M - 1)[None]; E = np.stack([i, i + 1], -1).reshape(-1, 2).astype(np.int32); me = bpy.data.meshes.new(name); me.vertices.add(3 * N); me.edges.add(len(E)); me.edges.foreach_set('vertices', E.ravel()); me.update(); me.materials.append(mat)
    ob = C.link(bpy.data.objects.new(name, me), collection); _bake(ob, name, Y, f0); ob.modifiers.new('Coat', 'NODES').node_group = _coat_tree(name, K, N, voxel, mat); return ob


def body_time(z, f0, f_top, g=G):
    """Slow motion that agrees with an animated leap: z = height Track / function of a body that breaks the surface at f0 and peaks at f_top.
    Returns time(frame) -> seconds such that the body's keyed path is exactly ballistic. Use it for splash(), drips(), Ripples()."""
    F = np.arange(int(f0), int(f_top) + 1); h = np.array([float(z(f)) for f in F]); top = max(h.max(), h[-1]); h = np.maximum.accumulate(h); T = math.sqrt(2 * (top - h[0]) / g); t = np.maximum.accumulate(T - np.sqrt(2 * np.maximum(top - h, 0) / g)); k = np.ones(5) / 5; t = np.convolve(np.pad(t, 2, 'edge'), k, 'valid') if len(t) > 9 else t; t = t - t[0] + np.arange(len(t)) * 2e-4; rate = max((t[-1] - t[-5]) / 4 if len(t) > 5 else 1 / FPS, .10 / FPS)
    return lambda f: float((f - F[0]) / FPS if f < F[0] else (np.interp(f, F, t) if f <= F[-1] else t[-1] + (f - F[-1]) * rate))


def _inside(P, r):
    """Liquid below the rim stays on its side of the porcelain: what would pass through the wall climbs it instead."""
    d = np.hypot(P[:, 0], P[:, 1]); z = P[:, 2]; lim = C.BROTH_R + .39 * np.maximum(z - C.BROTH_Z, 0) - .8 * r - .03; over = d - lim; u = np.clip((z - C.BOWL_RIM_Z - .05) / .5, 0, 1); w = np.maximum(u * u * (3 - 2 * u), np.clip((over - 1.) / .6, 0, 1)); q = P.copy(); m = over > 0; q[m, :2] *= ((lim + over * w) / np.maximum(d, 1e-6))[m, None]; return q


class Splash:
    """Returned by splash(). .skin / .drops objects, .events = [dict(f, x, y, z, kind, speed, r)] sorted by frame (droplet landings)."""


def _fountain(rng, bases, H, n=(4, 7), R=(.10, .18), lean=.10, out=.6, dt=(.022, .040), g=G, t0=(0., .06)):
    """Bead lists for _Chains: ropes of liquid shot upwards from `bases` (k, 2), each to a height of about H cm, fraying into blobs."""
    out_ = []
    for k, b in enumerate(np.atleast_2d(bases)):
        h = H * rng.uniform(.55, 1.15); V = math.sqrt(2 * g * h); r = rng.uniform(*R); t = rng.uniform(*t0); d = b / (np.linalg.norm(b) + .5) * out * rng.uniform(.4, 1.6) + rng.normal(0, lean, 2) * V
        m = int(rng.integers(*n))
        for i in range(m): q = i / m; v = V * (1 - .86 * q ** 1.1); out_.append((k, t, r * (.62 + .75 * q) * rng.uniform(.85, 1.15), .03, np.array([d[0] * (1 - .5 * q) + rng.normal(0, .35), d[1] * (1 - .5 * q) + rng.normal(0, .35), v]))); t += rng.uniform(*dt) * (1 + q)
    return out_


def splash(name, f, pos, power=1., dirn=(0, 0, 1), spread=1., crown=True, kind='crown', radius=None, time=None, f_end=None, ripples=None, mat=None, seed=None, voxel=None, spray=1., height=None, reach=2.2, g=G, pad=None, detail=1., collection=None):
    """Throw broth at frame f from (x, y[, z]). Sizes grow with power ** .62; power 1 is a 2.7 cm high crown.
      kind 'crown'    a body falls in: thin sheet, beaded fingers, tearing webs (default)
           'plip'     a falling drop (seen coming), a tiny crown, then the rebound jet that pinches off a bead (s03)
           'slam'     something hits at an angle: `dirn` is the direction of the BLOW; broth goes up and away along its horizontal part (s08, s09)
           'column'   a body bursts upwards: ragged tall sheet, low skirt, ropes and hundreds of droplets (s16)
                      height = how far the body rises above the broth: ropes and droplets then travel up with it. The sheet is lower on the
                      side `dirn` points away from (dirn=(0, 1, 1) keeps the front open for a camera at -Y)
           'collapse' a heavy, messy mass falls in over several frames (s18)
    reach = how far the tallest tongues of a lopsided sheet may shoot above it, as a factor of launch speed (2.2 wild, 1.4 tame).
    radius = size of whatever hits, in cm. time = fn(frame) -> seconds since the impact, for slow motion (use the same one in Ripples).
    ripples = a Ripples that has not been solved yet: the impact and every landing droplet are added to it. pad = (x, y, r, z_top) to let drops land on it."""
    T0 = _time.time(); seed = sum(map(ord, name)) if seed is None else seed; mat = mat or liquid_mat(); org = np.array([*pos, C.BROTH_Z][:3], float); kind = kind or 'crown'; tf = time or (lambda x: (x - f) / FPS); L = power ** .62

    def compute():
        rng = np.random.default_rng(seed)
        d = np.asarray(dirn, float); d = d / (np.linalg.norm(d) + 1e-9); q = float(np.hypot(d[0], d[1])); az = math.atan2(d[1], d[0]); asym = min(.92, 1.15 * q); L = power ** .62; dr = tuple(d[:2] * 9 * L); R0 = radius if radius is not None else .80 * L * spread; sheets, beads, bases, rows = [], [], [], []; lead = 0.; fine = detail * float(np.clip(L ** .5, .8, 1.5)); NTH, NS = int(256 * fine / 8) * 8, int(34 * fine)
        def sheet(t0=0., **k): o = dict(H=2.7 * L, R0=R0, R1=R0 + 1.05 * L * spread, flare=2.7 * L * spread, Te=.33 * L ** .5, nf=int(np.clip(round(16 * (L * spread) ** .8 * (.5 + .5 * R0 / (.8 * L))), 6, 44)), asym=asym, az=az, drift=dr, thick=L ** .20, a0=.034 * L ** .12, reach=reach, NTH=NTH, NS=NS, g=g); o.update(k); o['NS'] = int(np.clip(o['NS'] * o['H'] * (1 + o['rag'] if 'rag' in o else 1.14) / (3.1 * L), 20, 84)); sh = _Sheet(rng, **o); sh.t0 = t0; sheets.append(sh)
        def ropes(P, H, **k):
            for b in _fountain(rng, P, H, g=g, **k): beads.append((b[0] + len(bases), *b[1:]))
            bases.extend([[*p, -.06] for p in np.atleast_2d(P)])
        ring = lambda n, r, j=.25: np.array([[r * math.cos(a) * rng.uniform(1 - j, 1 + j), r * math.sin(a) * rng.uniform(1 - j, 1 + j)] for a in (np.arange(n) + rng.uniform(-.3, .3, n)) * TAU / n]); ns, rs, up, tsp = 70 * power ** .8, .026, (22, 78), .05
        if kind == 'plip':
            k = L; ns = 7; sheet(H=.42 * k, R0=.17 * k, R1=.40 * k, flare=.42 * k, Te=.10, nf=9, thick=.42, a0=.018, lig=.35, holes=0, collar=.4, NTH=128, NS=20); lead = math.sqrt(2 * 9. / g); rows.append((-lead, np.array([0, 0, 9.]), np.zeros(3), .105 * k ** .5, np.array([0, 0, 1.]), .8)); v = math.sqrt(2 * g * 1.25 * k); bases.append([0, 0, -.12]); beads += [(0, .13 + .016 * i, r, .02, np.array([rng.normal(0, .12), rng.normal(0, .12), v * u])) for i, (r, u) in enumerate(((.085, 1.), (.060, .86), (.072, .70), (.088, .54), (.115, .38), (.15, .22)))]
        elif kind == 'slam':
            sheet(H=2.7 * L, rag=.26, ks=(1, 2, 3, 5, 8, 13), holes=int(26 * L ** .5), burst=.36, lig=1.25, nf=int(np.clip(24 * L ** .8, 12, 48)), beads=(3, 6)) if crown else None; sheet(t0=.05, H=1.6 * L, R0=R0 * .75, R1=R0 + .7 * L, flare=3.6 * L, rag=.32, ks=(1, 2, 3, 5, 8), holes=22, burst=.36, nf=19) if crown else None; e = np.array([math.cos(az), math.sin(az)]) * q; P = ring(9, R0 * .9) + e * R0 * .35; ropes(P, 2.9 * L, out=3.2 * L, R=(.07 * L ** .4, .15 * L ** .4)); ns *= 4.2; rs = .030; tsp = .16
        elif kind == 'column':
            Hb = height or 7.5 * L; asym *= .6
            if crown: sheet(H=1.35 * L, R1=R0 + .8 * L, flare=3.0 * L, rag=.20, ks=(2, 3, 5, 7), holes=16, collar=.6); sheet(t0=.03, H=.42 * Hb, R0=R0 * .85, R1=R0 + .25 * L, flare=.16 * Hb, rag=.24, ks=(2, 3, 5, 8, 13), holes=44, nf=int(round(20 * L ** .4)), burst=.20, collar=0.)
            ropes(ring(int(10 * L ** .3), R0 * .62, .4), .52 * Hb, out=.09 * Hb, lean=.045, n=(5, 9), R=(.09 * L ** .5, .17 * L ** .5), t0=(0., .10), dt=(.026, .05)); ns = 0
            for _ in range(int(560 * spray)):               # the cloud that rises with the body
                th = rng.uniform(0, TAU); el = rng.uniform(0, 1); h = Hb * (.16 + 1.02 * el ** .62); r0 = R0 * math.sqrt(rng.uniform(.25, 1.6)); w = rng.gamma(2., 1.15) * (1 + .5 * asym * math.cos(th - az)); rows.append((rng.uniform(0, 1) ** 1.5 * .16, np.array([math.cos(th) * r0, math.sin(th) * r0, .05]), np.array([math.cos(th) * w, math.sin(th) * w, math.sqrt(2 * g * h)]), float(np.clip(rng.lognormal(math.log(.034), .62), .011, .17)), np.array([0, 0, 1.]), 1.))
        elif kind == 'collapse':
            for i in range(4 if crown else 0): a = rng.uniform(0, TAU); c = np.array([math.cos(a), math.sin(a)]) * (0 if i == 0 else R0 * rng.uniform(.6, 1.3)); w = rng.uniform(.55, .85) if i else 1.; sheet(t0=(0, .07, .13, .22)[i], c=c, H=2.5 * L * w, R0=R0 * .55 * w, R1=(R0 * .55 + .9 * L) * w, flare=2.6 * L * w, rag=.34, ks=(1, 2, 3, 5, 8, 13), holes=int(22 * L ** .5 * w), burst=.40, lig=1.2, beads=(3, 6), nf=int((10 + 10 * w) * L ** .5), ell=(rng.uniform(.8, 1.3), rng.uniform(.7, 1.), rng.uniform(0, 3)), asym=.35, az=a, thick=L ** .25 * 1.1)
            ropes(ring(7, R0 * .6, .6), 3.6 * L, out=1.6 * L, R=(.10 * L ** .5, .20 * L ** .5), t0=(.05, .30)); ns *= 4.; rs = .044; tsp = .22
        elif crown: sheet()
        for sh in sheets:
            for r in sh.free_drops(rng): rows.append((r[0] + sh.t0, *r[1:]))
        ch = None
        if beads: B = np.array(bases); Z = np.zeros_like(B); ch = _Chains(beads, lambda t: (B, Z), rng, g=g, lim=(7., 13.), zmin=-.25, snap=80); rows += ch.rows(rng)
        V0 = math.sqrt(2 * g * 2.7 * L) if kind != 'plip' else 9.
        for _ in range(int(ns * spray)):
            th = rng.uniform(0, TAU); m = max(.1, 1 + asym * math.cos(th - az))
            if rng.random() > m: continue
            el = math.radians(rng.uniform(*up)); sp = V0 * rng.uniform(.55, 1.55) * m ** .5; e = np.array([math.cos(th) * math.cos(el), math.sin(th) * math.cos(el), math.sin(el)]); t0 = rng.uniform(0, 1) ** 1.6 * tsp; rb = R0 * rng.uniform(.75, 1.1); rows.append((t0, np.array([math.cos(th) * rb, math.sin(th) * rb, .05]), e * sp, float(np.clip(rng.lognormal(math.log(rs), .52), .012, .115)) * L ** .3, np.array([0, 0, 1.]), .5))
        rows = [(r[0], r[1] + org, *r[2:]) for r in rows]; D = _Drops(rows, g, seed); D.z0c = 0; D.landings(0., pad=pad)
        for i in np.nonzero(np.isfinite(D.t1) & (D.kind != 3) & (D.R > .055))[0][:70]:      # fat drops splash again when they land
            P, V = D.pos(np.array([D.t1[i]]), np.array([i])); sp = float(np.linalg.norm(V))
            for _ in range(int(rng.integers(2, 6)) if sp > 12 else 0): a = rng.uniform(0, TAU); w = sp * rng.uniform(.16, .42); el = rng.uniform(.8, 1.35); rows.append((float(D.t1[i]) + .002, P[0] + [0, 0, .05], np.array([math.cos(a) * math.cos(el) * w, math.sin(a) * math.cos(el) * w, math.sin(el) * w]), D.R[i] * rng.uniform(.14, .32), np.array([0, 0, 1.]), .6))
        fe = f_end
        if fe is None:
            fin = [min(x, 4.) for x in D.t1 if np.isfinite(x)]; last = max([sh.life * .8 + sh.t0 for sh in sheets] + [(max(fin) if len(fin) < 120 else float(np.quantile(fin, .995))) if fin else .5]); fe = f
            while tf(fe) < last and fe < f + 400: fe += 1
        fa = f
        while lead and tf(fa) > -lead and fa > f - 200: fa -= 1
        fr = np.arange(int(math.floor(fa)) - 1, int(fe) + 2); tm = np.array([tf(x) for x in fr]); rt = np.array([(tf(x + .5) - tf(x - .5)) * FPS for x in fr]); Fq, o = [np.zeros((0, 4), int)], 0
        for sh in sheets: q_, n = sh.faces(); Fq.append(q_ + o); o += n
        def cage(t):
            c = [sh.cage(t - sh.t0) for sh in sheets] + ([ch.cage(t)] if ch else []); on = 1. if t > 0 else 0.; return np.concatenate([x[0] for x in c]), np.concatenate([x[1] for x in c]) * on, np.concatenate([x[2] for x in c])
        vis = [int(tm[i] > -lead or tm[min(i + 1, len(tm) - 1)] > -lead) for i in range(len(fr))]; N = 0; files = []; f0 = int(fr[0]); x, y = org[:2]
        if sheets or ch:
            CG = [cage(t) for t in tm]; N = len(CG[0][0]); keep = _inside if np.hypot(*org[:2]) < C.BROTH_R else (lambda P, r: P); files.append(os.path.basename(_store(name + '_skin', np.stack([np.concatenate([keep(a + org, b), np.stack([b, b * 0, b * 0], 1), v * r]) for (a, b, v), r in zip(CG, rt)]), f0)))
        Y, lod, ev = _drops_data(rows, fr, tm, rt, seed, pad, g=g); files.append(os.path.basename(_store(name + '_drops', Y, f0))); at = lambda t: float(np.interp(t, tm, fr))
        if kind == 'plip': kicks = [(f, x, y, 2.2 * L, .34, .22 * L), (at(.42), x, y, .9 * L, .26)]                # what the surface feels: (frame, x, y, power, radius, bob)
        elif kind == 'column': kicks = [(f, x, y, -2.4 * L, R0), (at(.16), x, y, 3.2 * L, R0 * 1.1)]
        elif kind == 'collapse': kicks = [(at(sh.t0), x + sh.c[0], y + sh.c[1], 2. * L * sh.H / 2.7, max(.4, sh.R0)) for sh in sheets]
        else: kicks = [(f, x + d[0] * R0 * .3, y + d[1] * R0 * .3, 2.3 * L, R0)]
        return dict(files=files, f0=f0, f1=int(fr[-1]), vis=vis, N=N, n=len(rows), Fq=np.concatenate(Fq).astype(np.int32), lod=lod, events=ev, kicks=[[float(q) for q in k] for k in kicks])
    r = _memo(name, _key('splash', kind, f, org, power, dirn, spread, crown, radius, f_end, seed, spray, height, reach, g, pad, detail, [tf(x) for x in np.arange(int(f) - 60, int(f_end or f + 400) + 3, .5)]), compute); s = Splash(); s.f0, s.f1, s.kind, s.events, s.skin = r['f0'], r['f1'], kind, r['events'], None; path = [os.path.join(C.CACHE, q) for q in r['files']]
    if r['N']: s.skin = _points_mesh(name + '_skin', 3 * r['N'], r['Fq'], mat, collection); _play(s.skin, path[0], s.f0); s.skin.modifiers.new('Skin', 'NODES').node_group = _skin_tree(name + '_skin', r['N'], voxel or .026 * L ** .15 / detail ** .5, mat, thin=.012)
    s.drops = _drops_make(name + '_drops', path[-1], r['lod'], s.f0, mat, collection); s.objs = [x for x in (s.skin, s.drops) if x is not None]
    if ripples is not None: [ripples.drop(*k) for k in r['kicks']]; _rain_on(ripples, s.events)
    for ob in s.objs: C.bake_visible(ob, [s.f0 - 1, *range(s.f0, s.f1 + 1), s.f1 + 1], [False, *map(bool, r['vis']), False])
    print(f"[fluid] splash {name} ({kind}): {r['N']} cage pts, {r['n']} drops, frames {s.f0}..{s.f1}, {_time.time() - T0:.1f}s{' (stored)' if r.get('cached') else ''}", flush=True); return s


def _source(source, f0, f1, tf):
    """Points or fn(frame) -> (S, 3), sampled over the shot: returns src(t) -> positions and velocities (per effect second) at time t."""
    F = np.arange(int(f0) - 1, int(f1) + 2); T = np.array([tf(f) for f in F]); T = np.maximum.accumulate(T + np.arange(len(T)) * 1e-7); P = np.array([np.atleast_2d(np.asarray(source(f) if callable(source) else source, float)) for f in F]); V = np.gradient(P, T, axis=0) if callable(source) else P * 0
    def src(t): i = int(np.clip(np.searchsorted(T, t) - 1, 0, len(T) - 2)); u = float(np.clip((t - T[i]) / (T[i + 1] - T[i]), 0, 1)); return P[i] * (1 - u) + P[i + 1] * u, V[i] * (1 - u) + V[i + 1] * u
    return src, P.shape[1]


def lips(frog, hand=None, pick=None):
    """mouth_fn for SlurpNoodle from a baked FrogRig: the middle of the lips and the direction out of the mouth. With hand='R' and
    pick=(f0, f1) the noodle hangs from the pinch of his thumb and finger until f0 and is handed over to the lips by f1."""
    a0, a1 = frog.f0, frog.f0 + len(frog.out['M']) - 1; P = np.array([0, -1.06, 2.40]); T = frog.solver.bone_table()
    at = lambda b, f, p: (lambda f, i: np.asarray(frog.world(b, i, p), float) * (1 - f + i) + np.asarray(frog.world(b, min(i + 1, a1), p), float) * (f - i))(max(a0, min(a1, f)), int(math.floor(max(a0, min(a1, f)))))
    def fn(f):
        a, b, h = at('jaw', f, P), at('head', f, P), at('head', f, P + [0, -1., -.12]); p, d = .5 * (a + b), A.norm(h - b)
        if hand: w = A.ramp(f, *pick); p = (at('fing2.' + hand, f, T['fing2.' + hand][1]) + at('thumb.' + hand, f, T['thumb.' + hand][1])) * .5 * (1 - w) + p * w
        return p, d
    def body(f):                                        # spheres the noodle slides off: skull, chin, cheeks, eyes, chest, lap, shins
        return [(at(b, f, q), r) for b, q, r in (('head', (0, -.10, 2.52), .96), ('jaw', (0, -.40, 2.24), .60), ('head', (.60, -.26, 2.40), .70), ('head', (-.60, -.26, 2.40), .70), ('eye.L', (.60, -.30, 2.98), .46), ('eye.R', (-.60, -.30, 2.98), .46), ('chest', (0, -.02, 1.45), .68), ('hips', (0, -.20, .95), .64), ('shin.L', T['shin.L'][0], .30), ('shin.R', T['shin.R'][0], .30), ('foot.L', T['foot.L'][0], .26), ('foot.R', T['foot.R'][0], .26))]
    fn.body = body; return fn


def body_source(frog, pts=None):
    """Where broth runs off a baked FrogRig: returns a source for drips(). pts = [(bone, offset from its joint in rest space), ...]."""
    pts = pts or [('toes.L', (.05, -.25, -.03)), ('toes.R', (-.05, -.25, -.03)), ('foot.L', (0, .05, -.12)), ('foot.R', (0, .05, -.12)), ('skirt.L', (.05, -.15, -.45)), ('skirt.R', (-.05, -.15, -.45)), ('skirt.B', (0, .05, -.45)), ('fing2.L', (.08, 0, -.05)), ('saya', (.5, 1.5, -.45)), ('tailA.7', (.1, .15, -.05)), ('tailB.7', (0, .15, -.05))]; rest = [(b, frog.solver.rest[b][:3, 3] + np.asarray(o, float)) for b, o in pts]
    return lambda f: np.array([frog.world(b, min(max(f, frog.f0), frog.f0 + len(frog.out['M']) - 1), p) for b, p in rest])


def stick_source(sticks, s=(0., .5, 1.1)):
    """Source for drips(): the underside of both chopsticks at distances s (cm) from the tips."""
    def fn(f):
        P = []
        for k in 'ab':
            u = np.asarray(sticks.axis(k, f), float); n = np.array([0, 0, -1.]) - u * -u[2]; n = n / (np.linalg.norm(n) + 1e-6)
            for q in s: P.append(np.asarray(sticks.tip(k, f), float) + u * q + n * float(sticks.radius(q)) * (.10 + .75 * min(1., q / .35)))
        return np.array(P)
    return fn


def drips(name, f0, f1, source, rate=.6, size=.085, flow=0., decay=.9, start=0., kick=.9, time=None, ripples=None, mat=None, seed=None, pad=None, voxel=.028, g=G, collection=None):
    """Broth dripping or pouring from points: source = (S, 3) points, or fn(frame) -> (S, 3) for something that moves (S must stay constant).
      rate   drops per second and source once the flow has died down      size  mean droplet radius, cm
      flow   0 = single pendant drops that swell, sag, neck and fall; 1 = unbroken streams at `start` (frames after f0) that decay over
             `decay` seconds into beads and then drips. Fast movement flings the liquid along.
    Returns a Splash: .skin (attached liquid), .drops, .events."""
    T0 = _time.time(); seed = sum(map(ord, name)) if seed is None else seed; rng = np.random.default_rng(seed); mat = mat or liquid_mat(); tf = time or (lambda f: (f - f0) / FPS); src, S = _source(source, f0, f1, tf); fr = np.arange(int(f0), int(f1) + 1); tm = np.array([tf(f) for f in fr]); rt = np.array([(tf(f + .5) - tf(f - .5)) * FPS for f in fr]); beads = []; ts, te = tf(f0 + start), tm[-1] + .1
    for k in range(S):
        if flow > 0:
            w = flow * rng.uniform(.6, 1.2); t = ts + rng.uniform(0, .05); slow = rng.uniform(.6, 1.5) / max(rate, 1e-3)
            while t < te:
                a = (t - ts) / decay; beads.append((k, t, size * rng.uniform(.75, 1.25) * (1 + .35 * w * math.exp(-a)), .05 + .25 * min(1, a))); t += (.040 + slow * (1 - math.exp(-(a / w) ** 2.2))) * rng.uniform(.6, 1.5)
        else:
            t = ts + rng.exponential(.7 / max(rate, 1e-3)) * .8
            while t < te: gap = rng.uniform(.45, 1.7) / max(rate, 1e-3); beads.append((k, t, size * rng.uniform(.8, 1.2), float(np.clip(gap * .8, .12, .9)))); t += gap
    s = Splash(); s.f0, s.f1, s.sheets, s.kind = int(f0), int(f1), [], 'drips'; ch = s.chains = _Chains(beads or [(0, 1e9, .05, .05)], src, rng, g=g, lim=(5., 9.), kick=kick, zmin=C.BROTH_Z - .15 if pad is not None or ripples is not None else -1e9)
    s.skin, s.drops, s.events = _pour(name, ch, rng, fr, tm, rt, mat, collection, ripples, voxel, pad); s.objs = [s.skin, s.drops]; print(f'[fluid] drips {name}: {S} sources, {len(beads)} beads, {_time.time() - T0:.1f}s', flush=True); return s


def _loose(name, kind, rows, f0, f_end, tf, mat, seed, ripples, pad, g, collection):
    """A Splash that is nothing but free droplets."""
    fr = np.arange(int(math.floor(f0)) - 1, int(f_end) + 1); tm = np.array([tf(f) for f in fr]); rt = np.array([(tf(f + .5) - tf(f - .5)) * FPS for f in fr]); s = Splash(); s.f0, s.f1, s.sheets, s.kind, s.skin = int(fr[0]), int(f_end), [], kind, None
    s.drops, s.events = _drops_obj(name + '_drops', rows, fr, tm, rt, mat, seed, collection, pad, g=g); s.objs = [s.drops]; _rain_on(ripples, s.events, .8); print(f'[fluid] {kind} {name}: {len(rows)} drops', flush=True); return s


def fling(name, f0, f1, path, n=170, size=.036, along=(.15, 1.), throw=.38, out=.20, scatter=.05, strings=.75, time=None, f_end=None, ripples=None, mat=None, seed=None, pad=None, g=G, collection=None):
    """Broth thrown off an edge that moves fast: a flicked blade, a shaken head. path(frame, u) -> world point, u = 0..1 along the edge (path=frog.blade for the katana).
    The film leaves between f0 and f1 where the edge is fastest and where it stops dead, with the edge's own velocity (throw), pushed out along it (out):
    curved strings of beads (their share: strings) and single drops. n drops of mean radius size. throw = 1 is the true speed, which leaves a close-up within two
    frames; at .3 to .4 the arc hangs in the air long enough to be read. Droplets only -> Splash (.drops, .events)."""
    seed = sum(map(ord, name)) if seed is None else seed; rng = np.random.default_rng(seed); tf = time or (lambda f: (f - f0) / FPS); f_end = f_end or f1 + 40; fi = np.arange(int(math.floor(f0)) - 2, int(math.ceil(f1)) + 3); U = np.linspace(*along, 17); Q = np.array([[path(int(f), u) for u in U] for f in fi], float)
    tg = np.arange(f0, f1 + 1e-6, 1 / 24); i = np.clip(np.searchsorted(fi, tg, 'right') - 1, 1, len(fi) - 3); w = (tg - fi[i])[:, None, None]; a, b, c, d = (Q[i + k] for k in (-1, 0, 1, 2)); P = .5 * (2 * b + (c - a) * w + (2 * a - 5 * b + 4 * c - d) * w ** 2 + (3 * b - a - 3 * c + d) * w ** 3); ts = np.array([tf(x) for x in tg]); V = np.gradient(P, axis=0) / np.maximum(np.gradient(ts), 1e-6)[:, None, None]; sp = np.linalg.norm(V, axis=-1)
    brake = np.maximum(0, -np.gradient(sp, axis=0)); W = ((sp / (sp.max() + 1e-9)) ** 2 + 1.6 * brake / (brake.max() + 1e-9) * (sp / (sp.max() + 1e-9)) ** .5) * (.12 + U ** 1.6); W = W.ravel() / W.sum(); E = P[:, -1] - P[:, 0]; E /= np.linalg.norm(E, axis=-1, keepdims=True) + 1e-9; rows = []; T, J = len(tg), len(U)
    while len(rows) < n:
        k, j = divmod(int(rng.choice(T * J, p=W)), J); m = int(rng.integers(4, 11)) if rng.random() < strings else 1; q = throw * (rng.uniform(.62, 1.) if m > 1 else .22 + .78 * rng.random() ** .8); R = float(np.clip(size * rng.lognormal(.25 if m > 1 else -.1, .38), .008, size * 3.2)); dk, du, side = rng.uniform(1.4, 3.6), rng.normal(0, .22), rng.normal(0, 1, 3)
        for z in range(m):                               # a thread leaves the edge as one piece: its head is big and fast, the beads behind it lag
            kk, jj = min(T - 1, int(k + z * dk)), float(np.clip(j + z * du, 0, J - 1)); j0 = int(jj); j1 = min(J - 1, j0 + 1); x = jj - j0; p, v = P[kk, j0] * (1 - x) + P[kk, j1] * x, V[kk, j0] * (1 - x) + V[kk, j1] * x; s0 = np.linalg.norm(v); v = v * q * (1 - .045 * z) + E[kk] * s0 * out * q + side * s0 * scatter + rng.normal(0, .9, 3); rows.append((ts[kk] + rng.uniform(0, .5) * (ts[1] - ts[0]), p, v, R * (1. if z == 0 else rng.uniform(.38, .72)), v / (np.linalg.norm(v) + 1e-9), 1.))
    return _loose(name, 'fling', rows, f0, f_end, tf, mat or liquid_mat(), seed, ripples, pad, g, collection)


def spatter(name, f, points, n=70, speed=13., size=.024, up=.55, time=None, f_end=None, ripples=None, mat=None, seed=None, pad=None, g=G, collection=None):
    """Drops knocked loose where something wet lands (feet on porcelain): a low ring of spray from each of the points [(x, y, z), ...]. Droplets only -> Splash."""
    seed = sum(map(ord, name)) if seed is None else seed; rng = np.random.default_rng(seed); tf = time or (lambda x: (x - f) / FPS); pts = np.asarray(points, float).reshape(-1, 3); rows = []
    for i in range(n): p = pts[i % len(pts)]; a = rng.uniform(0, TAU); e = np.array([math.cos(a), math.sin(a), 0]); v = speed * rng.lognormal(0, .42); el = up * rng.uniform(.35, 1.5); q = e * v * math.cos(el) + np.array([0, 0, v * math.sin(el)]); rows.append((tf(f) + rng.exponential(.018), p + e * rng.uniform(.10, .34) + [0, 0, .02], q, float(np.clip(size * rng.lognormal(0, .45), .008, size * 3)), q / v, 1.))
    return _loose(name, 'spatter', rows, f, f_end or f + 36, tf, mat or liquid_mat(), seed, ripples, pad, g, collection)


# ---- strands ---------------------------------------------------------------------------------------------------------------------------
def _tridiag(a, b, c, d):
    """Parallel cyclic reduction for a stack of tridiagonal systems (N, n): a_i x_{i-1} + b_i x_i + c_i x_{i+1} = d_i."""
    n = b.shape[1]; k = 1; z = np.zeros
    while k < n:
        def sh(q, fill): L = np.full_like(q, fill); L[:, k:] = q[:, :-k]; H = np.full_like(q, fill); H[:, :-k] = q[:, k:]; return L, H
        (aL, aH), (bL, bH), (cL, cH), (dL, dH) = sh(a, 0.), sh(b, 1.), sh(c, 0.), sh(d, 0.); p, q = -a / bL, -c / bH; b, d, a, c = b + p * cL + q * aH, d + p * dL + q * dH, p * aL, q * cH; k *= 2
    return d / b


def _unstretch(P, seg, w, it=2):
    """Move the nodes of strands P (N, M, 3) in place until every segment is `seg` long again. w = inverse masses (N, M), 0 = held."""
    z = np.zeros((len(P), 1))
    for _ in range(it):
        d = P[:, 1:] - P[:, :-1]; l = np.sqrt((d * d).sum(-1)) + 1e-9; n = d / l[..., None]; w0, w1 = w[:, :-1], w[:, 1:]; dot = (n[:, 1:] * n[:, :-1]).sum(-1); a = np.concatenate([z, -w0[:, 1:] * dot], 1); c = np.concatenate([-w1[:, :-1] * dot, z], 1); lam = _tridiag(a, w0 + w1 + 1e-6, c, l - seg); f = n * lam[..., None]; P[:, :-1] += f * w0[..., None]; P[:, 1:] -= f * w1[..., None]


def _smooth(X, sig, cuts=()):
    """Gaussian average of X (F, ...) over time, sig frames wide (a number, or one per frame), without lag and never across a cut."""
    X = np.asarray(X, float); F = len(X); sig = np.broadcast_to(np.maximum(sig, .05), (F,)); t = np.arange(F); Y = np.empty_like(X); E = [0, *sorted(int(c) for c in cuts if 0 < c < F), F]
    for a, b in zip(E[:-1], E[1:]):                     # one stretch of unbroken motion; beyond its ends it is continued point-symmetrically, so the average does not lag there
        n = min(b - a - 1, int(math.ceil(3 * sig[a:b].max()))); P = np.concatenate([2 * X[a] - X[a + n:a:-1], X[a:b], 2 * X[b - 1] - X[b - 2:b - 2 - n if b - 2 - n >= 0 else None:-1]]) if n > 0 else X[a:b]; u = np.arange(a - n, b + n); W = np.exp(-.5 * ((t[a:b, None] - u[None]) / sig[a:b, None]) ** 2); Y[a:b] = np.tensordot(W / W.sum(1, keepdims=True), P, 1)
    return Y


def _steady(X, seg, sig, held, cuts=()):
    """Take the last trembling out of a solved motion X (F, N, M, 3): smoothed over time (see _smooth), then every strand gets its exact length back.
    held = bool (F, N, M), nodes that stay where they are."""
    F, N, M = X.shape[:3]; Y = _smooth(X, sig, cuts)
    Y[held] = X[held]; Y = Y.reshape(F * N, M, 3); w = 1. - held.reshape(F * N, M); todo = np.arange(F * N)
    for _ in range(16):
        Q = Y[todo]; _unstretch(Q, seg, w[todo], 3); Y[todo] = Q; free = w[todo][:, 1:] + w[todo][:, :-1] > 0; todo = todo[(np.abs(np.linalg.norm(np.diff(Q, axis=1), axis=-1) / seg - 1) * free).max(1) > 1e-3]
        if not len(todo): break
    else: print(f'[fluid] {len(todo)} strand poses of {F * N} kept a length error above .1 %')
    return Y.reshape(X.shape)


class _Strands:
    """N inextensible, bendable strands of M nodes. Implicit bending (one precomputed matrix), exact length projection (direct tridiagonal
    solve, so nothing ever stretches), strand-strand contact, sticks, a viscous broth to sink into. Wet noodles: whatever pushes a strand moves it
    aside but gives it no speed (no bounce), and strands that touch drag each other along."""
    COHERE, RUB = 21., 100.             # how fast touching strands take each other's speed, and how fast the bed stops them, 1/s
    def __init__(s, X, seg, radius, sub=14, bend=.62, air=.55, broth=11., sink=.10, inner=5., surf=C.BROTH_Z, wall=True, gap=1.04):
        s.X = np.array(X, float); s.V = np.zeros_like(s.X); s.N, s.M = s.X.shape[:2]; s.seg, s.rad, s.sub = seg, radius, sub; s.w = np.ones((s.N, s.M)); s.air, s.broth, s.sink, s.surf, s.wall, s.gap = air, broth, sink, surf, wall, gap; s.dt = 1 / (FPS * sub); M = s.M; D2 = np.zeros((M, M)); i = np.arange(1, M - 1); D2[i, i - 1] = D2[i, i + 1] = 1; D2[i, i] = -2; K = D2.T @ D2
        s.Ab = np.linalg.inv(np.eye(M) + s.dt ** 2 * G * bend ** 3 / seg ** 4 * K); D1 = np.zeros((M, M)); j = np.arange(M - 1); D1[j, j] = -1; D1[j, j + 1] = 1; s.Av = np.linalg.inv(np.eye(M) + s.dt * inner / seg ** 2 * .06 * D1.T @ D1); s.colliders = []; s.floor = None; s.wind = None; s.pairs = None; s.gz = np.ones((s.N, 1)); s.group = np.repeat(np.arange(s.N), M)

    def _neighbours(s):
        """All pairs of nodes of different strands that may touch within the next frame, found on a grid of cells."""
        P = s.X.reshape(-1, 3); up = np.nonzero(P[:, 2] > s.surf - .35)[0]; r = 2 * s.rad * s.gap + .20; s.pairs = (up[:0], up[:0])
        if len(up) < 2: return
        c = np.floor((P[up] - P[up].min(0)) / r).astype(np.int64) + 1; n = c.max(0) + 2; key = (c[:, 0] * n[1] + c[:, 1]) * n[2] + c[:, 2]; o = np.argsort(key, kind='stable'); key = key[o]; up = up[o]; Q = P[up]; g = s.group[up]; m = np.arange(len(up)); I, J = [], []
        for off in (0, n[2], (n[1] - 1) * n[2], n[1] * n[2], (n[1] + 1) * n[2]):          # half of the neighbouring columns; the three cells of a column follow each other
            lo = m + 1 if off == 0 else np.searchsorted(key, key + off - 1); q = np.maximum(np.searchsorted(key, key + off + 1, 'right') - lo, 0); a = np.repeat(m, q); b = np.arange(len(a)) + np.repeat(lo - np.concatenate([[0], np.cumsum(q)[:-1]]), q); k = g[a] != g[b]; a, b = a[k], b[k]; d = Q[a] - Q[b]; k = (d * d).sum(1) < r * r; I.append(a[k]); J.append(b[k])
        s.pairs = (up[np.concatenate(I)], up[np.concatenate(J)])

    def _contact(s, P, relax=1.):
        i, j = s.pairs
        if len(i) == 0: return
        Q = P.reshape(-1, 3); d = Q[i] - Q[j]; l = np.sqrt((d * d).sum(1)) + 1e-9; o = 2 * s.rad * s.gap - l; m = o > 0
        if not m.any(): return
        i, j, d, l, o = i[m], j[m], d[m], l[m], o[m]; w = s.w.ravel(); wi, wj = w[i], w[j]; c = d / l[:, None] * (o * relax * .42 / (wi + wj + 1e-9))[:, None]; I = np.concatenate([i, j]); D = np.concatenate([c * wi[:, None], -c * wj[:, None]]); cnt = np.maximum(np.bincount(I, minlength=len(Q)), 1) ** .5; P += np.stack([np.bincount(I, D[:, a], len(Q)) / cnt for a in range(3)], 1).reshape(P.shape)

    def _cohere(s):
        """Strands in touch share their speed: a wet bundle moves as one."""
        i, j = s.pairs
        if len(i) == 0: return
        Q = s.X.reshape(-1, 3); d = Q[i] - Q[j]; m = (d * d).sum(1) < (2 * s.rad * s.gap + .05) ** 2
        if not m.any(): return
        i, j = i[m], j[m]; V = s.V.reshape(-1, 3); d = V[j] - V[i]; I = np.concatenate([i, j]); D = np.concatenate([d, -d]); cnt = np.maximum(np.bincount(I, minlength=len(Q)), 1); s.V = s.V + (1 - math.exp(-s.COHERE * s.dt)) * np.stack([np.bincount(I, D[:, a], len(Q)) / cnt for a in range(3)], 1).reshape(s.V.shape)

    def _lengths(s, P, it=2): _unstretch(P, s.seg, s.w, it)

    def _collide(s, P, f):
        for fn in s.colliders:
            for c in fn(f) or []:
                if len(c) == 2: o = np.asarray(c[0], float); e = P - o; l = np.linalg.norm(e, axis=-1, keepdims=True) + 1e-9; P += e / l * (c[1] + s.rad - l).clip(0) * s.w[..., None]                                        # sphere (centre, radius)
                else:                                                                                                                                                                                                   # tapered stick (tip, dir, r0, slope, length)
                    t, d, r0, k, L = np.asarray(c[0], float), A.norm(c[1]), c[2], c[3], c[4]; e = P - t; h = (e @ d).clip(0, L); q = e - h[..., None] * d; l = np.linalg.norm(q, axis=-1, keepdims=True) + 1e-9; P += q / l * (r0 + k * h[..., None] + s.rad - l).clip(0) * s.w[..., None]
        if s.floor is not None:                     # a held node may be buried in the bed (sticks in the nest): its neighbours rise out of it no steeper than the strand can
            z = s.floor(P[..., 0], P[..., 1]) + s.rad; z = z if s.lift is None else np.minimum(z, s.lift); s.down = P[..., 2] < z; P[..., 2] = np.maximum(P[..., 2], z)
        if s.wall: r = np.hypot(P[..., 0], P[..., 1]) + 1e-9; lim = np.where(P[..., 2] < C.BOWL_RIM_Z, C.BROTH_R + (P[..., 2] - C.BROTH_Z) * .5 - s.rad, 1e9); k = np.minimum(1, lim / r); P[..., 0] *= k; P[..., 1] *= k

    def frame(s, f0, f1, pins=None, damp=0., cap=90.):
        """Advance from frame f0 to f1. pins(f) -> (index arrays (n, m), positions) of held nodes. cap = top speed, cm/s."""
        s._neighbours(); h = s.dt
        for k in range(s.sub):
            f = f0 + (f1 - f0) * (k + 1) / s.sub; wet = np.clip((s.surf + .05 - s.X[..., 2]) / .18, 0, 1)[..., None]; acc = np.zeros_like(s.X); acc[..., 2] = -G * (1 - (1 - s.sink) * wet[..., 0]) * s.gz
            if s.wind is not None: acc += s.wind(f, s.X) * (1 - wet)
            s.V = np.matmul(s.Av, s.V); s._cohere(); s.V *= np.exp(-h * (s.air + damp + (s.broth - s.air) * wet)); P = np.matmul(s.Ab, s.X + h * s.V + h * h * acc); s.w[:] = 1; s.lift = None
            if pins is not None:
                pi, pp = pins(f); s.w[pi] = 0; P[pi] = pp
                if s.floor is not None and len(pi[0]): s.lift = np.full(P.shape[:2], 1e9); s.lift[pi[0]] = pp[:, 2, None] + .8 * s.seg * np.abs(np.arange(s.M)[None] - pi[1][:, None])
            A0 = P.copy(); s._contact(P); s._collide(P, f); A1 = P.copy(); s._lengths(P, 1); D = A1 - A0; A1 = P.copy(); s._contact(P, .6); s._collide(P, f); D += P - A1
            if pins is not None: P[pi] = pp
            s._lengths(P, 2); v = (P - s.X) / h
            l = np.linalg.norm(D, axis=-1, keepdims=True) + 1e-9; D /= l; v -= D * np.clip((v * D).sum(-1, keepdims=True), 0, l / h)      # take back the speed that the pushes gave
            if s.floor is not None: v[..., :2] *= np.where(s.down, math.exp(-s.RUB * h), 1.)[..., None]
            sp = np.linalg.norm(v, axis=-1, keepdims=True); s.V = v * np.minimum(1, cap / (sp + 1e-9)); s.X = P
        return s.X


def _strand_tree(name, mat, sides=10, res=3, K=None, cut=(1.03, .88), corner=3.4):
    """Cached centrelines -> tubes at render time (constant topology, so motion blur is exact). Radius from the vertex attribute 'rad'. K = number of centre
    nodes: behind them the cage carries K unit normals (see _frames), so that every strand keeps its own cut faces. Profile = rectangle `cut` (in radii) with soft corners."""
    g = _GN(name); nrm = g.at(g.geo, g.pos(), g.math('ADD', g.index(), K)); geo = g.store(g.geo, 'nrm_', nrm, 'FLOAT_VECTOR'); cu = g.n('MeshToCurve', Mesh=geo); cu = g.n('CurveSplineType', dict(spline_type='CATMULL_ROM'), Curve=cu); cu = g.n('SetSplineResolution', Geometry=cu, Resolution=res); cu = g.n('SetCurveRadius', Curve=cu, Radius=1.)
    cu = g.n('ResampleCurve', Curve=cu, Mode='Evaluated'); t = g.n('InputTangent'); q = g.attr('nrm_', 'FLOAT_VECTOR'); q = g.vm('NORMALIZE', g.vm('SUBTRACT', q, g.vm('SCALE', t, g.n('ShaderNodeVectorMath', dict(operation='DOT_PRODUCT'), 1, _0=q, _1=t)))); cu = g.n('SetCurveNormal', Curve=cu, Mode='Free', Normal=q)
    par = g.ng.nodes.new('GeometryNodeSplineParameter'); cu = g.store(cu, 'v_', par.outputs['Length']); ci = g.n('CurvePrimitiveCircle', Resolution=sides, Radius=1.); par2 = g.ng.nodes.new('GeometryNodeSplineParameter'); ci = g.store(ci, 'u_', par2.outputs['Factor']); xyz = g.ng.nodes.new('ShaderNodeSeparateXYZ'); g.ng.links.new(g.pos(), xyz.inputs[0]); pw = lambda a: g.math('POWER', g.math('ABSOLUTE', a), corner)
    k = g.math('POWER', g.math('ADD', pw(xyz.outputs[0]), pw(xyz.outputs[1])), -1. / corner); ci = g.n('SetPosition', Geometry=ci, Position=g.vm('MULTIPLY', g.vm('SCALE', g.pos(), k), (*cut, 1.))); end = g.n('CurveEndpointSelection', Start_Size=1, End_Size=1); me = g.n('CurveToMesh', Curve=cu, Profile_Curve=ci, Scale=g.math('MULTIPLY', g.attr('rad'), g.math('SUBTRACT', 1., g.math('MULTIPLY', end, .26))), Fill_Caps=True)
    uv = g.n('ShaderNodeCombineXYZ', _0=g.attr('u_'), _1=g.attr('v_')); me = g.store(me, 'UVMap', uv, 'FLOAT_VECTOR'); return g.finish(g.n('SetMaterial', Geometry=g.n('SetShadeSmooth', Mesh=me), Material=mat))


def _coat_tree(name, NL, N, voxel, mat, mean=1, blur=2, thin=.004, step=.05):
    """Broth clinging to strands. Cage = NL nodes of polylines (edges) + loose points, then N radii, then N velocities. The lines are resampled
    as smooth curves, everything becomes one level set, so wet neighbours bridge with menisci and running beads swell out of the film."""
    g = _GN(name); idx, pos = g.index(), g.pos(); r = g.n('ShaderNodeSeparateXYZ', _0=g.at(g.geo, pos, g.math('ADD', idx, N))); v = g.at(g.geo, pos, g.math('ADD', idx, 2 * N)); geo = g.store(g.store(g.geo, 'r', r), 'vel', v, 'FLOAT_VECTOR'); lt = lambda a, op='LESS_THAN': g.n('FunctionNodeCompare', dict(data_type='INT', operation=op), _2=g.index(), _3=a); ra = g.attr('r'); join = g.ng.nodes.new('GeometryNodeJoinGeometry')
    if NL:
        cu = g.n('MeshToCurve', Mesh=g.n('DeleteGeometry', dict(domain='POINT'), Geometry=geo, Selection=lt(NL, 'GREATER_EQUAL'))); cu = g.n('CurveSplineType', dict(spline_type='CATMULL_ROM'), Curve=cu); cu = g.n('SetSplineResolution', Geometry=cu, Resolution=5); cp = g.n('CurveToPoints', dict(mode='EVALUATED'), Curve=cu); g.ng.links.new(g.n('DeleteGeometry', dict(domain='POINT'), Geometry=cp, Selection=g.math('LESS_THAN', ra, .02)), join.inputs[0])
    loose = g.n('MeshToPoints', Mesh=geo, Selection=g.n('FunctionNodeBooleanMath', dict(operation='AND'), _0=lt(N), _1=g.n('FunctionNodeBooleanMath', dict(operation='AND'), _0=lt(NL, 'GREATER_EQUAL'), _1=g.math('GREATER_THAN', ra, .012))), Radius=ra); g.ng.links.new(loose, join.inputs[0]); pts = join.outputs[0]
    sdf = g.n('PointsToSDFGrid', Points=pts, Radius=ra, Voxel_Size=voxel); sdf = g.n('SDFGridMean', Grid=sdf, Width=1, Iterations=mean) if mean else sdf; me = g.n('GridToMesh', Grid=sdf); near = g.n('SampleNearest', Geometry=pts, Sample_Position=g.pos()); me = g.store(me, 'velocity', g.at(pts, g.attr('vel', 'FLOAT_VECTOR'), near), 'FLOAT_VECTOR')
    if blur: me = g.n('SetPosition', Geometry=me, Position=g.n('BlurAttribute', dict(data_type='FLOAT_VECTOR'), Value=g.pos(), Iterations=blur))
    if thin: me = g.n('SetPosition', Geometry=me, Offset=g.vm('SCALE', g.n('InputNormal'), -thin))
    return g.finish(g.n('SetMaterial', Geometry=g.n('SetShadeSmooth', Mesh=me), Material=mat))


def noodle_mat(name='fluid_noodle', pale=.4, tone=(1., .83, .37), glow=.12, tint=(1., .70, .24), bump=1.):
    """The ramen's own 'noodle' material, mixed towards `tone` by `pale`. glow = warm light shining through the strand (a cheap stand-in for the light that
    a real noodle passes on from its neighbours and the lantern behind it): under a cold key a noodle without it turns to grey clay. bump scales the
    ramen's surface relief: on a single hero noodle its cross ridges look like finger joints. Without a ramen in the file: a built-in pale yellow noodle."""
    if name in bpy.data.materials: return bpy.data.materials[name]
    src = bpy.data.materials.get('noodle')
    if src is not None: mt = src.copy(); mt.name = name
    else:
        m = C.Mat(name); n = m.node('TexNoise', Vector=m.vmath('MULTIPLY', m.coord('Object'), (1, 1, 1)), Scale=2.2, Detail=4, Roughness=.6); col = m.ramp(n['Fac'], [(.28, (.88, .58, .22)), (.55, (.94, .69, .32)), (.8, (.97, .78, .44))])
        m.bsdf(**{'Base Color': col, 'Roughness': .30, 'Subsurface Weight': .45, 'Subsurface Radius': (.9, .45, .14), 'Subsurface Scale': .16, 'IOR': 1.42, 'Coat Weight': 1., 'Coat Roughness': .04, 'Coat IOR': 1.4, 'Coat Tint': (1., .88, .62)}); mt = m.mat; mt.diffuse_color = (.88, .64, .30, 1)
    nt = mt.node_tree; b = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if b is None: return mt
    def mix(fac, A, B, kind='MIX'):
        x = nt.nodes.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = kind; x.inputs[0].default_value = fac; x.inputs[7].default_value = (*B, 1.)
        if hasattr(A, 'node'): nt.links.new(A, x.inputs[6])
        else: x.inputs[6].default_value = A
        return x.outputs[2]
    sock = b.inputs['Base Color']; base = sock.links[0].from_socket if sock.is_linked else tuple(sock.default_value); base = mix(pale if src is not None else 0., base, tone); nt.links.new(base, sock)
    if glow > 0: nt.links.new(mix(1., base, tint, 'MULTIPLY'), b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = glow; mt.cycles.emission_sampling = 'NONE'
    for n in nt.nodes:
        if n.type == 'BUMP': n.inputs['Strength'].default_value *= bump
    return mt


def hero_noodle_mat(name='fluid_noodle_hero', rad=.072, glow=.10, tone=(1., 1., 1.), detail=1.):
    """One noodle seen from a hand's breadth away: cooked glassy skin over a pale core, grooves of the cutter, pores, a few flecks of bran, and a wet film whose highlights
    wander a little. Everything lives in the coordinates of the strand (u_, v_), so nothing swims when it moves. rad = radius of the noodle in cm."""
    if name in bpy.data.materials: return bpy.data.materials[name]
    m = C.Mat(name); u = m.math('MULTIPLY', m.attr('u_')['Fac'], TAU); v = m.attr('v_')['Fac']; q = m.node('CombineXYZ', X=m.math('MULTIPLY', m.math('COSINE', u), rad), Y=m.math('MULTIPLY', m.math('SINE', u), rad), Z=v)['Vector']; k = .072 / rad
    groove = m.node('TexNoise', Vector=m.vmath('MULTIPLY', q, (1., 1., .055)), Scale=46. * k, Detail=3., Roughness=.6)['Fac']; mott = m.node('TexNoise', Vector=m.vmath('MULTIPLY', q, (1., 1., .5)), Scale=9. * k, Detail=4., Roughness=.62)['Fac']; wave = m.node('TexNoise', Vector=m.vmath('MULTIPLY', q, (1., 1., .4)), Scale=11. * k, Detail=1.)['Fac']
    pore = m.maprange(m.node('TexVoronoi', dict(feature='SMOOTH_F1'), Vector=m.vmath('MULTIPLY', q, (1., 1., .6)), Scale=40. * k, Smoothness=.6, Randomness=1.)['Distance'], .10, .42, smooth=True); vo = m.node('TexVoronoi', Vector=q, Scale=11. * k, Randomness=1.); rare = m.maprange(m.node('SeparateColor', Color=vo['Color'])['Red'], .80, .84); speck = m.math('MULTIPLY', m.maprange(vo['Distance'], .13, .07, smooth=True), rare)
    face = m.node('LayerWeight', Blend=.5)['Facing']; rim = m.maprange(face, .25, .95, smooth=True); col = m.ramp(mott, [(.30, (.840, .600, .130)), (.50, (.930, .760, .250)), (.70, (.985, .870, .420))]); col = m.mix(m.math('MULTIPLY', m.maprange(groove, .60, .36, smooth=True), .30 * detail), col, m.mix(1., col, (.80, .60, .36), 'MULTIPLY')); col = m.mix(m.math('MULTIPLY', rim, .62), col, m.mix(1., col, (.94, .78, .34), 'MULTIPLY')); col = m.mix(m.math('MULTIPLY', speck, .62 * detail), col, (.33, .15, .045)); col = m.mix(1., col, tone, 'MULTIPLY')
    nb = m.bump(m.math('ADD', m.math('MULTIPLY', groove, .8), m.math('ADD', m.math('MULTIPLY', pore, .30), m.math('MULTIPLY', speck, .35))), .80 * detail, .012 / k); cn = m.bump(m.math('ADD', wave, m.math('MULTIPLY', groove, .22)), .42 * detail, .012 / k)
    m.bsdf(Base_Color=col, Roughness=.40, IOR=1.42, Subsurface_Weight=1., Subsurface_Radius=(1., .76, .26), Subsurface_Scale=.045 / k, Coat_Weight=1., Coat_Roughness=.035, Coat_IOR=1.45, Coat_Tint=(1., .93, .76), Normal=nb, Coat_Normal=cn, Emission_Color=m.mix(1., col, (1., .80, .36), 'MULTIPLY'), Emission_Strength=glow); m.mat.cycles.emission_sampling = 'NONE'; m.mat.diffuse_color = (.90, .66, .28, 1); return m.mat


def _frames(X, roll, stiff=.02):
    """Unit vectors (F, N, M, 3) across the strands X that say which way their cut faces look. Every node carries its own along through time, while the twist between
    neighbours relaxes to that of `roll` (N, M). (The normals Blender finds by itself turn at once when a strand passes the vertical: the texture jumps, and motion blur pinches the tube.)"""
    F, N, M = X.shape[:3]; X = np.asarray(X, float); dot = lambda a, b: (a * b).sum(-1, keepdims=True); T = np.gradient(X, axis=2); T /= np.sqrt(dot(T, T)).max() + 1e-12
    for f in range(F): T[f] += .25 * T[max(f - 1, 0)]; T[f] /= np.linalg.norm(T[f], axis=-1, keepdims=True) + 1e-12                # in a hairpin the direction is undefined: there it stays what it was
    def turn(u, a, b): w = np.maximum(dot(a, b), -.9); c = np.cross(a, b); u = u * w + np.cross(c, u) + c * dot(c, u) / (1 + w); u = u - b * dot(u, b); return u / (np.linalg.norm(u, axis=-1, keepdims=True) + 1e-12)       # the smallest turn that takes a to b
    spin = lambda u, t, a: u * np.cos(a)[..., None] + np.cross(t, u) * np.sin(a)[..., None]; tau = np.diff(roll, axis=1); D = np.diff(np.eye(M), axis=0); K = (np.linalg.inv(D.T @ D + stiff * np.eye(M)) @ D.T).T; U = np.empty((F, N, M, 3), np.float32); u = np.eye(3)[np.abs(T[0, :, 0]).argmin(-1)]
    for m in range(M): u = turn(u, T[0, :, max(m - 1, 0)], T[0, :, m]); U[0, :, m] = u
    U[0] = spin(U[0], T[0], roll)
    for f in range(1, F): w = turn(U[f - 1], T[f - 1], T[f]); q = turn(w[:, :-1], T[f, :, :-1], T[f, :, 1:]); e = np.arctan2(dot(T[f, :, 1:], np.cross(q, w[:, 1:])), dot(q, w[:, 1:]))[..., 0] - tau; U[f] = spin(w, T[f], -((e + math.pi) % TAU - math.pi) @ K)
    return U


def _strand_obj(name, X, seg_rad, f0, mat, collection=None, sides=10, res=3, seg=.25, uneven=.03, **prof):
    """X (F, N, M, 3) baked centrelines -> one object of cut noodles, each with its own slow twist and slightly uneven thickness."""
    F, N, M, _ = X.shape; K = N * M; i = np.arange(N)[:, None] * M + np.arange(M - 1)[None]; E = np.stack([i, i + 1], -1).reshape(-1, 2).astype(np.int32); me = bpy.data.meshes.new(name); me.vertices.add(2 * K); me.edges.add(len(E)); me.edges.foreach_set('vertices', E.ravel()); me.update()
    rng = np.random.default_rng(23); L = np.arange(M) * seg; wob = lambda lam, a: sum(a * rng.normal(0, 1, (N, 1)) * np.sin(TAU * L / (lam * rng.uniform(.7, 1.5, (N, 1))) + rng.uniform(0, TAU, (N, 1))) for _ in range(3)); roll = rng.uniform(0, TAU, (N, 1)) + rng.normal(0, .55, (N, 1)) * L + wob(4.5, .30)
    r = np.broadcast_to(np.asarray(seg_rad, float), (N, M)) * (1 + uneven * np.clip(wob(1.7, .6), -2, 2))
    C.set_attr(me, 'rad', np.concatenate([r.ravel(), np.zeros(K)])); C.set_attr(me, 'strand', np.tile(np.repeat(np.arange(N) / max(N, 1), M), 2)); me.materials.append(mat); ob = C.link(bpy.data.objects.new(name, me), collection); _bake(ob, name, np.concatenate([X.reshape(F, K, 3), _frames(X, roll).reshape(F, K, 3)], 1), f0); ob.modifiers.new('Tubes', 'NODES').node_group = _strand_tree(name, mat, sides, res, K, **prof); return ob


def height_map(ob, cell=.14, smooth=2):
    """Top surface of a mesh object as a function (x, y) -> z (5.0 where there is nothing)."""
    V = C.get_verts(ob.data) if hasattr(ob, 'data') else np.asarray(ob); V = V @ np.array(ob.matrix_basis)[:3, :3].T + np.array(ob.matrix_basis)[:3, 3] if hasattr(ob, 'data') else V; n = int(2 * C.BOWL_RIM_R / cell) + 1; o = -cell * (n - 1) / 2; H = np.full((n, n), 5.); i, j = ((V[:, :2] - o) / cell).round().astype(int).clip(0, n - 1).T; np.maximum.at(H, (i, j), V[:, 2])
    for _ in range(2): H = np.maximum.reduce([H, np.roll(H, 1, 0) - .03, np.roll(H, -1, 0) - .03, np.roll(H, 1, 1) - .03, np.roll(H, -1, 1) - .03])
    for _ in range(smooth): H = (2 * H + np.roll(H, 1, 0) + np.roll(H, -1, 0) + np.roll(H, 1, 1) + np.roll(H, -1, 1)) / 6
    def at(x, y): u, v = ((np.asarray(x) - o) / cell).clip(0, n - 1.001), ((np.asarray(y) - o) / cell).clip(0, n - 1.001); i, j = u.astype(int), v.astype(int); u, v = u - i, v - j; return (H[i, j] * (1 - v) + H[i, j + 1] * v) * (1 - u) + (H[i + 1, j] * (1 - v) + H[i + 1, j + 1] * v) * u
    return at


class NoodleLift:
    """A curtain of noodles held by the chopsticks.

        lift = NoodleLift('lift', sticks, f0, f1, grip=20)              # s14: they lie in the broth, are gripped on f20 and hauled out
        lift = NoodleLift('hang', sticks, 0, 168, start='hang'); lift.release(118)     # s18: already hanging, still, then dropped
        lift.solve(); lift.bake(ripples=rip)"""
    def __init__(s, name, clamp_fn, f0, f1, n=30, radius=.112, length=(10.5, 13.), width=3.4, s0=.45, layers=2, start='nest', grip=None, nest=(0., 1.0, 4.2), seg=.25, sway=.5, seed=4, floor=None, mat=None, wave=.05, collection=None):
        s.name, s.clamp, s.f0, s.f1, s.n, s.rad, s.start, s.grip_f, s.sway, s.mat, s.wave, s.coll = name, clamp_fn, int(f0), int(f1), n, radius, start, f0 if grip is None else grip, sway, mat, wave, collection; s.rng = np.random.default_rng(seed); s.rel = None; s.width, s.s0, s.layers, s.seg, s.nest = width, s0, layers, seg, nest; s.M = int(2 * length[1] / seg) + 1; rng = s.rng; s.half = rng.uniform(*length, (n, 2)); per = int(np.ceil(n / layers)); k = np.arange(n); s.lay = k // per; s.sn = s0 + (k % per + .5 + .5 * (s.lay % 2) + rng.normal(0, .10, n)) / (per + .5) * width; s.mid = np.full(n, s.M // 2) + rng.integers(-4, 5, n); s.floor = floor; s.X = None

    def release(s, f):
        """Let go at frame f (each strand slips free within about two frames of it)."""
        s.rel = float(f); return s

    def grip(s, f):
        """(origin, axis u, pinch direction e, strand direction t, colliders) of the clamp at frame f."""
        c = s.clamp
        if hasattr(c, 'tip'):
            a, b = np.asarray(c.tip('a', f), float), np.asarray(c.tip('b', f), float); ua, ub = A.norm(c.axis('a', f)), A.norm(c.axis('b', f)); mid = s.s0 + s.width / 2; pa, pb = a + ua * mid, b + ub * mid; ra, rb = float(c.radius(mid)), float(c.radius(mid)); u = A.norm(ua + ub); e = pa - pb; r0 = float(c.radius(0.)); k = (float(c.radius(5.)) - r0) / 5; col = [(a, ua, r0, k, 30.), (b, ub, r0, k, 30.)]; o = (a + b) / 2
        else:
            q = c(f)
            if isinstance(q, dict): o, u, col, e = np.asarray(q['pos'], float), A.norm(q['axis']), q.get('sticks'), np.asarray(q.get('pinch', (0, 0, 1.)), float)
            else: o, u, col, e = np.asarray(q[0], float), A.norm(q[1]), None, np.array([0, 0, 1.])
            o = o - u * (s.s0 + s.width / 2)
            if col is None: ee = A.norm(e - u * (e @ u)); col = [(o - u * 3 - ee * (.26 + s.rad * (s.layers + .2)), u, .26, .012, 34.), (o - u * 3 + ee * (.26 + s.rad * (s.layers + .2)), u, .26, .012, 34.)]
        e = e - u * (e @ u); e = A.norm(e) if np.linalg.norm(e) > 1e-4 else A.norm(np.array([0, 0, 1.]) - u * u[2])
        if e[2] < 0: e = -e
        return o, u, e, A.norm(np.cross(u, e)), col

    def held(s, f):
        o, u, e, t, _ = s.grip(f); return o + s.sn[:, None] * u + ((s.lay - (s.layers - 1) / 2) * 2.05 * s.rad)[:, None] * e

    def _init(s):
        rng = s.rng; X = np.zeros((s.n, s.M, 3)); f = s.f0 if s.start == 'hang' else s.grip_f; o, u, e, t, col = s.grip(f); P = s.held(f); rs = .30 + s.rad
        for i in range(s.n):
            for sg in (1, -1):
                m = np.arange(s.mid[i], s.M) if sg > 0 else np.arange(s.mid[i], -1, -1); L = np.arange(len(m)) * s.seg
                if s.start == 'hang':
                    side = t * sg
                    if abs(t[2]) > .6: side = e * (1 if (i + (sg > 0)) % 2 else -1)       # sticks side by side: flop over one of them
                    h = np.minimum(L, rs + .08 + s.lay[i] * s.rad); q = P[i] + side * h[:, None] * [1, 1, .3]; z = q[:, 2] - (L - h); wet = np.maximum(C.BROTH_Z - .12 - z, 0); q[:, 2] = np.maximum(z, C.BROTH_Z - .12); a = rng.uniform(0, TAU); cur = np.cumsum(rng.normal(0, .22, len(m)) + .16 * rng.choice([-1, 1])); st = np.where(wet > 0, s.seg, 0)[:, None]; q[:, :2] += np.cumsum(np.stack([np.cos(a + cur), np.sin(a + cur)], 1) * st, 0); q[:, 2] -= np.clip(wet, 0, 6) * .10
                else:                                                                       # meander through the nest just below the surface
                    q = np.zeros((len(m), 3)); q[0] = P[i]; a = math.atan2(t[1] * sg, t[0] * sg) + rng.normal(0, .5); bias = rng.normal(0, .10); zt = rng.uniform(5.7, 6.5)
                    for k in range(1, len(m)):
                        a += rng.normal(0, .20) + bias; c = np.array([s.nest[0], s.nest[1]]) - q[k - 1, :2]; l = np.linalg.norm(c)
                        if l > s.nest[2] * .8: a += .30 * math.sin(math.atan2(c[1], c[0]) - a)
                        st = np.array([math.cos(a), math.sin(a), np.clip((zt + .15 * math.sin(k * .3 + i) - q[k - 1, 2]) / s.seg, -.6, .6)]); q[k] = q[k - 1] + st / np.linalg.norm(st) * s.seg
                X[i, m] = q
        X[..., 2] = np.maximum(X[..., 2], 5.2); return X

    def solve(s):
        t0 = _time.time(); s.bed = s._bed(); u = np.linspace(-C.BOWL_RIM_R, C.BOWL_RIM_R, 72)
        r = _memo(s.name, _key('lift', _src(type(s)._simulate), s.f0, s.f1, s.n, s.M, s.rad, s.seg, s.start, s.grip_f, s.sway, s.nest, s.half, s.sn, s.mid, s.lay, s.layers, s.s0, s.width, s.rel, s.rng.bit_generator.state, s.bed(*np.meshgrid(u, u)), [s.grip(f) for f in np.arange(s.f0, s.f1 + .01, .25)]), lambda: s._rest(s._simulate()))
        s.X = r['X'].astype(float); s.V = np.gradient(s.X, axis=0) * FPS; print(f"[fluid] {s.name}: {s.n} noodles x {s.M} nodes, frames {s.f0}..{s.f1}, solved in {_time.time() - t0:.1f}s{' (stored)' if r.get('cached') else ''}", flush=True); return s

    def _simulate(s):
        X0 = s._init(); S = _Strands(X0, s.seg, s.rad); S.floor = s.bed; idx = (np.arange(s.n), s.mid); on = lambda f: s.grip(f)[4]; out = []; fr = np.arange(s.f0, s.f1 + 1); S.colliders.append(lambda f: on(min(max(f, s.f0), s.f1)) if (s.rel is None or f < s.rel + .5) else []); relf = None if s.rel is None else s.rel + s.rng.uniform(-.2, 1.8, s.n)
        ph = s.rng.uniform(0, 6, s.n); S.wind = lambda f, X: (np.stack([np.sin(f * .061 + ph * .25) + .5 * np.sin(f * .13 + ph), .7 * np.cos(f * .053 + ph * .25), 0 * ph], 1) * 2.4 * s.sway)[:, None]
        if s.start == 'hang':
            pins = lambda f: (idx, s.held(s.f0))
            for k in range(40): S.frame(s.f0, s.f0, pins, damp=6. if k < 26 else 1.)
        else:                                           # let the coils settle into the bowl before the first frame
            for k in range(30): S.frame(s.f0, s.f0, lambda f: (idx, s.held(s.grip_f)), damp=7. if k < 20 else 2.)
        cur = {}
        for i, f in enumerate(fr):
            if i:
                def pins(g):
                    h = s.held(max(g, s.grip_f) if s.start != 'hang' else g)
                    if relf is not None: k = np.nonzero(g < relf)[0]; return (k, s.mid[k]), h[k]
                    return idx, h
                S.frame(f - 1, f, pins, cap=14. if s.start != 'hang' and f <= s.grip_f + 1 else 90.)     # sticks that plunge into the nest do not sling the noodles into the air
            out.append(S.X.copy())
        s.relf = relf; return dict(X=np.array(out))

    def _rest(s, r):
        """The solved motion without its trembling. Hanging still: a long average. Moving: just enough to take out what flips from frame to frame."""
        X = np.asarray(r['X'], float); fr = np.arange(s.f0, s.f1 + 1); let = np.full(s.n, 1e9 if s.rel is None else s.rel) if getattr(s, 'relf', None) is None else s.relf; c = 1e9 if s.rel is None else s.rel - .2; held = np.zeros(X.shape[:3], bool); held[:, np.arange(s.n), s.mid] = fr[:, None] < let[None]
        return {**r, 'X': _steady(X, s.seg, np.where(fr < c, 2.6, .8) if s.start == 'hang' else np.full(len(fr), 1.1), held, [] if s.rel is None else [int(np.ceil(c)) - s.f0]).astype(np.float32)}

    def _bed(s):
        """What the noodles rest on: a soft mound just under the surface, a function (x, y) -> z, or the nest object itself."""
        if callable(s.floor): return s.floor
        c = s.held(s.f0)[:, :2].mean(0) if s.start == 'hang' else np.array(s.nest[:2]); mound = lambda x, y: 5.88 + .64 * np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2) / (.75 * s.nest[2]) ** 2)
        if s.floor is None: return mound
        h = height_map(s.floor); return lambda x, y: np.maximum(mound(x, y), h(x, y) - s.rad)

    def _wavy(s, X):
        """The crimp of ramen noodles, added after the simulation; pulled straight near the grip."""
        rng = np.random.default_rng(12); L = np.arange(s.M) * s.seg; T = np.gradient(X, axis=2); T /= np.linalg.norm(T, axis=-1, keepdims=True) + 1e-9; lam = rng.uniform(1.0, 1.5, s.n)[:, None]; p1, p2, an = rng.uniform(0, 6, (3, s.n, 1)); env = np.clip(np.abs(np.arange(s.M)[None] - s.mid[:, None]) * s.seg / 1.2 - .2, 0, 1); e1 = np.concatenate([np.cos(an), np.sin(an), 0 * an], 1)[:, None]; e2 = np.concatenate([-np.sin(an), np.cos(an), 0 * an], 1)[:, None]
        W = e1 * (np.sin(TAU * L / lam + p1) * env)[..., None] + .6 * e2 * (np.cos(TAU * L / lam * .8 + p2) * env)[..., None]; return X + s.wave * (W[None] - T * (T * W[None]).sum(-1, keepdims=True))

    def _stir(s, rip):
        """Strands crossing the surface drag it up a little; when they fall they slap it."""
        X = s.X; F = len(X); z = X[..., 2] - C.BROTH_Z; D = []
        for i in range(F):
            a, m = np.nonzero((z[i, :, :-1] > 0) != (z[i, :, 1:] > 0)); u = (z[i][a, m] / (z[i][a, m] - z[i][a, m + 1]))[:, None]; c = X[i][a, m] * (1 - u) + X[i][a, m + 1] * u; vz = s.V[i][a, m, 2]; D.append(sum((rip._gauss(p[0], p[1], .26) * (-.035 - .012 * np.clip(v, -6, 14)) for p, v in zip(c, vz)), np.zeros_like(rip.X)))
            if i:
                hit = (z[i - 1] > .05) & (z[i] <= .05) & (s.V[i, ..., 2] < -7); a, m = np.nonzero(hit)
                if len(a): I = sum(rip._gauss(X[i, u, v, 0], X[i, u, v, 1], .34) * min(1.5, -s.V[i, u, v, 2] / 22) for u, v in zip(a[::2], m[::2])); rip.kicks.append((s.f0 + i - .5, 1.6 * I / max(1., I.max() / 2.2)))
        D = np.array(D); rip.fields.append(lambda f: None if not s.f0 <= f <= s.f1 else (lambda k, u: D[k] * (1 - u) + D[min(k + 1, F - 1)] * u)(int(f - s.f0), (f - s.f0) % 1))

    @property
    def hit(s):
        """When and where the released noodles crash into the broth: dict(f, pos, speed), for timing splash(kind='collapse')."""
        i0 = 0 if s.rel is None else int(s.rel - s.f0); near = np.abs(np.arange(s.M)[None] - s.mid[:, None]) < s.M * .26; v = np.array([-x[near][:, 2].mean() for x in s.V]); k = i0 + int(np.argmax(v[i0:])); q = s.X[k][near]; q = q[q[:, 2] < np.quantile(q[:, 2], .5)]
        return dict(f=s.f0 + k, pos=(float(q[:, 0].mean()), float(q[:, 1].mean()), C.BROTH_Z), speed=float(v[k]))

    def bake(s, ripples=None, coat=1., drips=1., liquid=None, voxel=.034, sides=12):
        """Build the objects. coat = thickness of the clinging broth (0 = none), drips = how much falls off. Give ripples BEFORE ripples.solve()
        so that strands crossing the surface and falling drops disturb it."""
        if s.X is None: s.solve()
        t0 = _time.time(); film_mat = liquid or coat_mat(); liquid = liquid or liquid_mat(); mat = s.mat or noodle_mat(); X = s._wavy(s.X); s.obj = _strand_obj(s.name, X, s.rad, s.f0, mat, s.coll, sides, seg=s.seg); F = len(X); rng = np.random.default_rng(31); fr = np.arange(s.f0, s.f1 + 1); z = X[..., 2] - C.BROTH_Z; dry = np.zeros(z.shape, np.float32)
        for i in range(F): dry[i] = 0 if i == 0 else np.where(z[i] > 0, dry[i - 1] + 1 / FPS, 0)
        if s.start == 'hang': dry += np.where(z > 0, 2.5, 0)
        s.film = .012 + .055 * np.exp(-dry / .55); V = np.gradient(X, axis=0) * FPS; s.objs = [s.obj]; s.events = []
        ch = None
        if drips:                                       # broth pours off the bundle, then the streams break into drips
            beads, sk, outw = [], [], []; tt = (fr - s.f0) / FPS
            nq = int(58 * drips)
            for q in range(nq):                         # stratified along the hanging length; of seven strands take the outermost, so the pour is seen
                off = int((.7 + 8.3 * ((q + rng.random()) / nq) ** 1.3) / s.seg); I, sd = rng.integers(0, s.n, 7), rng.choice([-1, 1], 7); aa = np.clip(s.mid[I] + sd * off, 1, s.M - 2); up = [np.nonzero(z[:, i_, a_] > .35)[0] for i_, a_ in zip(I, aa)]; ok = [len(u) > 0 for u in up]
                if not any(ok): continue
                ku = min(F - 1, int(np.median([u[0] for u in up if len(u)])) + 8); cen = X[ku][:, s.mid[0] - 10:s.mid[0] + 11].mean((0, 1)); b = int(np.argmax(np.linalg.norm(X[ku][I, aa, :2] - cen[:2], axis=1) * ok)); i, a = I[b], aa[b]; k0 = up[b][0]; o_ = X[ku, i, a, :2] - cen[:2]; outw.append(np.append(o_ / (np.linalg.norm(o_) + .3) * rng.uniform(2.2, 7.0) + rng.normal(0, .8, 2), 0))
                t = tt[k0] + rng.uniform(0, .08); base = 0. if s.start == 'nest' else 3.; sk.append((i, a)); m = len(sk) - 1
                while t < tt[-1]:
                    age = t - tt[k0] + base; k = min(int(t * FPS), F - 1); gap = (.042 + .075 * age ** 1.5) * rng.uniform(.6, 1.6) if age < 1.4 else rng.exponential(1.8) + .4
                    if z[k, i, a] > .3: beads.append((m, t, rng.uniform(.060, .115) * (1.25 - .3 * min(age, 1.3)), min(gap * .9, .5)))
                    t += gap
            if beads:
                ii, aa = np.array(sk).T; outw = np.array(outw)
                def src(t): q = float(np.clip(t * FPS, 0, F - 1.001)); k = int(q); w = q - k; k2 = min(k + 1, F - 1); return X[k][ii, aa] * (1 - w) + X[k2][ii, aa] * w + outw * [.035, .035, 0] - [0, 0, s.rad * .4], V[k][ii, aa] + outw
                ch = _Chains(beads, src, rng, zmin=C.BROTH_Z - .15); s.stream, s.drops, s.events = _pour(s.name, ch, rng, fr, tt, np.ones(F), liquid, s.coll, ripples); s.objs += [s.stream, s.drops]
        if coat: s.coat = _wet_coat(s.name + '_coat', X, V, s.seg, s.rad, s.mid, s.f0, dry, coat, film_mat, voxel, s.coll); s.objs.append(s.coat)
        if ripples is not None: s._stir(ripples)
        print(f'[fluid] {s.name} baked in {_time.time() - t0:.1f}s', flush=True); return s


class SlurpNoodle:
    """One long noodle from the broth to the frog's mouth. It hangs, drips, and is then sucked in: waves run up the strand, the tail leaves the
    broth, flicks, slaps past his chin and vanishes with a spray of droplets.

        n = SlurpNoodle('slurp', lambda f: frog.world('head', f, (0, -.95, .35)), 60, 116, slurp=(78, 108)); n.bake(ripples=rip)

    mouth_fn(f) -> (x, y, z) of the lips, or (pos, dir) with dir pointing OUT of the mouth (default (0, -1, -.15)). Before he slurps it may just as
    well return his hand: the noodle hangs from whatever point you give. slurp = (first, last) frame, or give feed = fn(f) -> 0..1.
    colliders = fn(f) -> [(centre, radius), ...] spheres for chin and chest (a sensible pair is built in; pass [] for none).
    .end = frame at which the tail is gone."""
    def __init__(s, name, mouth_fn, f0, f1, slurp=None, length=11., radius=.072, away=(-.35, -1.), feed=None, whip=1., flick=1., colliders=None, pad=True, floor=None, mat=None, seed=3, seg=.14, collection=None):
        s.name, s.mouth_fn, s.f0, s.f1, s.L, s.rad, s.seg, s.mat, s.coll, s.whip, s.flick = name, mouth_fn, int(f0), int(f1), length, radius, seg, mat, collection, whip, flick; s.slurp = slurp or (f0, f1); s.M = int(round(length / seg)) + 1; s.rng = np.random.default_rng(seed); s.away = A.norm([*away, 0.]); s.X = None; s.col, s.pad, s.fl = colliders, pad, floor; a, b = s.slurp; s.end = b
        def default(f):                                  # a bite, two happy pulls, then the long final one
            u = float(np.clip((f - a) / max(b - a, 1e-6), 0, 1)); return (u - .055 * math.sin(3 * TAU * u) / 3 * 1.6) * .62 + .38 * u ** 2.6 if b - a > 14 else u ** 1.35
        s.feed = feed or default

    def mouth(s, f):
        q = s.mouth_fn(f); p, d = (q if len(q) == 2 else (q, (0, -1., -.15))); return np.asarray(p, float), A.norm(d)

    def solve(s):
        t0 = _time.time(); u = np.linspace(-C.BOWL_RIM_R, C.BOWL_RIM_R, 72); q = np.arange(s.f0, s.f1 + .01, .25); body = s.col if s.col is not None else getattr(s.mouth_fn, 'body', None)
        r = _memo(s.name, _key('slurp', _src(type(s)._simulate), s.f0, s.f1, s.M, s.seg, s.L, s.rad, s.away, s.whip, s.flick, s.pad, s.slurp, s.rng.bit_generator.state, [s.mouth(f) for f in range(s.f0 - 1, s.f1 + 2)], [s.feed(f) for f in np.arange(s.f0 - 1, s.f1 + 1.01, .25)], [body(f) for f in q] if body else s.col, s.fl(*np.meshgrid(u, u)) if s.fl else None), lambda: s._rest(s._simulate()))
        s.X = r['X'].astype(float); s.V = np.gradient(s.X, axis=0) * FPS; s.end, s.tail_free = r['end'], r['tail_free']; print(f"[fluid] {s.name}: {s.M} nodes, frames {s.f0}..{s.f1}, tail free at {s.tail_free}, gone at {s.end}, solved in {_time.time() - t0:.1f}s{' (stored)' if r.get('cached') else ''}", flush=True); return s

    def _simulate(s):
        M, seg = s.M, s.seg; m0, d0 = s.mouth(s.f0); rng = s.rng; n_up = 0; X = np.zeros((1, M, 3)); X[0, 0] = m0; land = np.array([m0[0], m0[1], 0]) + s.away * max(1.2, .55 * (m0[2] - C.BROTH_Z)); ang = math.atan2(s.away[1], s.away[0])
        side = 1. if s.away[0] * m0[1] < 0 or s.away[0] == 0 else -1.; pc = np.array(C.PAD_POS); lane = .5 * (C.BROTH_R - .8 + np.linalg.norm(pc) + C.PAD_R + .4) if s.pad else 6.
        for k in range(1, M):                            # out of the mouth, down in front of him, then lazily round the pad through the open broth
            p = X[0, k - 1]
            if p[2] > C.BROTH_Z - .15: d = np.array([*(land[:2] - p[:2]) * .5, C.BROTH_Z - .4 - p[2]]) / 1.6 + d0 * max(0, 1 - k * seg / .7) * 2; ang = math.atan2(d[1], d[0])
            else: r = float(np.hypot(p[0], p[1])) + 1e-6; rd = p[:2] / r; g = np.array([-rd[1], rd[0]]) * side + rd * np.clip((lane - r) * 1.1, -1.5, 1.5) + .75 * math.sin(k * seg * 1.15) * rd; q = (math.atan2(g[1], g[0]) - ang + math.pi) % TAU - math.pi; ang += float(np.clip(q, -.24, .24)); d = np.array([math.cos(ang), math.sin(ang), np.clip(C.BROTH_Z - .32 - p[2], -.4, .4)])
            X[0, k] = p + d / np.linalg.norm(d) * seg
        S = _Strands(X, seg, s.rad, sub=36, bend=.55, air=.9, broth=8., sink=.06, inner=3.); px, py = C.PAD_POS; S.floor = s.fl or ((lambda x, y: np.where(np.hypot(x - px, y - py) < C.PAD_R, C.PAD_TOP, 6.05)) if s.pad else (lambda x, y: np.full_like(x, 6.05))); mo = {}
        def mouth(f):
            i = int(math.floor(f)); u = f - i
            for q in (i, i + 1):
                if q not in mo: mo[q] = s.mouth(q)
            return mo[i][0] * (1 - u) + mo[i + 1][0] * u, A.norm(mo[i][1] * (1 - u) + mo[i + 1][1] * u)
        if s.col is None and hasattr(s.mouth_fn, 'body'): S.colliders.append(s.mouth_fn.body)
        elif s.col is None:
            def body(f):                                # chin, two cheeks, brow and belly, hung from the lips
                p, d = mouth(f); h = A.norm([d[0], d[1], 0.]); l = np.array([-h[1], h[0], 0.]); z = np.array([0, 0, 1.]); return [(p - h * .92 - z * .40, .90), (p - h * 1.05 + l * .62 + z * .10, .98), (p - h * 1.05 - l * .62 + z * .10, .98), (p - h * 1.20 + z * .80, 1.18), (p - h * 1.05 - z * 1.75, .86)]
            S.colliders.append(body)
        elif s.col: S.colliders.append(s.col)
        sl = np.arange(M) * seg; tot = (M - 1) * seg + .45; ph = rng.uniform(0, 6); st = dict(gone=None, done=False)
        def pins(f):
            p, d = mouth(f); c = float(np.clip(s.feed(f), 0, 1)) * tot + 1e-6; j = np.nonzero(sl <= c)[0]; deep = c - sl[j]; q = p - d * (.42 * (1 - np.exp(-deep / .42)) + 1e-3 * deep)[:, None]; return (np.zeros(len(j), int), j), q
        def wind(f, X):
            c0, c1 = s.feed(f - .5) * tot, s.feed(f + .5) * tot; v = (c1 - c0) * FPS; p, d = mouth(f); lat = A.norm(np.cross(d, (0, 0, 1.))); x = sl - .5 * (c0 + c1); amp = s.whip * 185 * np.clip(v / 9, 0, 1.6) * np.clip(x / .8, 0, 1) * np.exp(-np.clip(x - 3.5, 0, 9) / 2); t = f / FPS; return (np.sin(3.1 * x + 25 * t + ph) * amp)[None, :, None] * lat + (np.sin(2.3 * x + 17 * t) * amp * .35)[None, :, None] * d
        S.wind = wind; out = []; fr = np.arange(s.f0, s.f1 + 1)
        for k in range(84): S.frame(s.f0, s.f0, pins, damp=7. if k < 60 else 1.5)
        for i, f in enumerate(fr):
            if i: S.frame(f - 1, f, pins)
            tail = S.X[0, -1]; c = s.feed(f) * tot
            if st['gone'] is None and c > .15 * tot and tail[2] > C.BROTH_Z + .02 and c < tot: st['gone'] = f; p, d = mouth(f); lat = A.norm(np.cross(d, (0, 0, 1.))); w = np.exp(-(sl[-1] - sl) / 1.0)[None, :, None]; S.V += s.flick * w * (lat * 26 * rng.choice([-1, 1]) + d * 12 + np.array([0, 0, 24.]))      # the tail breaks free of the surface and flicks
            if c >= tot - 1e-6 and not st['done']: st['done'] = True; s.end = int(f)
            out.append(S.X.copy())
        return dict(X=np.array(out), end=s.end, tail_free=st['gone'] if st['gone'] is None else int(st['gone']))

    def _rest(s, r):
        """Quiet noodle, quiet picture: a long average while nothing pulls at it, almost none while he slurps or carries it."""
        fr = np.arange(s.f0, s.f1 + 1); tot = (s.M - 1) * s.seg + .45; g = [s.mouth(f)[0] for f in range(s.f0 - 1, s.f1 + 2)]; pull = np.array([abs(s.feed(f + .5) - s.feed(f - .5)) * tot + .25 * np.linalg.norm(g[i + 2] - g[i]) for i, f in enumerate(fr)]); pull = np.max([np.roll(np.pad(pull, 3, 'edge'), k)[3:-3] for k in (-2, -1, 0, 1, 2)], 0)
        held = np.array([np.arange(s.M) * s.seg <= float(np.clip(s.feed(f), 0, 1)) * tot + 1e-6 for f in fr])[:, None]; return {**r, 'X': _steady(np.asarray(r['X'], float), s.seg, .5 + 2. * np.exp(-pull / .05), held).astype(np.float32)}

    def _crimp(s, X, amp=.035):
        L = np.arange(s.M) * s.seg; T = np.gradient(X, axis=2); T /= np.linalg.norm(T, axis=-1, keepdims=True) + 1e-9; W = np.stack([np.sin(TAU * L / 1.25), .7 * np.cos(TAU * L / 1.02 + 1), .5 * np.sin(TAU * L / 1.6 + 2)], -1); inside = np.array([s.feed(f) * ((s.M - 1) * s.seg + .45) for f in range(s.f0, s.f1 + 1)])[:, None]; k = np.clip((L[None] - inside) / .5, 0, 1)[:, None, :, None]; return X + amp * k * (W - T * (T * W).sum(-1, keepdims=True))

    def bake(s, ripples=None, coat=.35, drops=1., liquid=None, voxel=.016, sides=24):
        if s.X is None: s.solve()
        X0 = s.X; s.X = s._crimp(X0); film = liquid or coat_mat(); liquid = liquid or liquid_mat(); mat = s.mat or hero_noodle_mat(rad=s.rad); X, V, F = s.X, s.V, len(s.X); fr = np.arange(s.f0, s.f1 + 1); z = X[..., 2] - C.BROTH_Z; rng = np.random.default_rng(8); s.obj = _strand_obj(s.name, X, s.rad, s.f0, mat, s.coll, sides, 4, seg=s.seg, uneven=.035); s.objs = [s.obj]; inside = np.array([s.feed(f) for f in fr]).clip(0, 1) * ((s.M - 1) * s.seg + .45); dry = np.zeros(z.shape, np.float32)
        for i in range(F): dry[i] = np.where(z[i] > 0, (dry[i - 1] if i else 1.2) + 1 / FPS, 0)
        rows = []; beads = _cling(X[:, 0], V[:, 0], s.seg, s.rad, inside, np.random.default_rng(41), size=(.48 * s.rad, .74 * s.rad), full=1.05 * s.rad)
        if coat: s.coat = _wet_coat(s.name + '_coat', X, V, s.seg, s.rad, np.zeros(1, int), s.f0, dry, coat, film, voxel, s.coll, beads); s.objs.append(s.coat); rows += [(i / FPS, p, v, r, np.array([0, 0, 1.]), .6) for i, p, v, r in beads[3]]
        tt = (fr - s.f0) / FPS; feed = lambda f: s.feed(f) * ((s.M - 1) * s.seg + .45)
        if drops:
            for i in range(1, F):
                f = fr[i]; c = feed(f); free = np.nonzero((np.arange(s.M) * s.seg > c + .15) & (z[i, 0] > .1))[0]; v = (c - feed(f - 1)) * FPS
                if s.tail_free is not None and s.tail_free <= f <= s.end and len(free):       # flung off the whipping tail
                    for _ in range(rng.poisson(5 * drops)): k = free[-1 - int(rng.integers(0, min(5, len(free))))]; rows.append((tt[i] - rng.uniform(0, 1) / FPS, X[i, 0, k] + rng.normal(0, .03, 3), V[i, 0, k] * rng.uniform(.5, 1.) + rng.normal(0, 2.5, 3), float(np.clip(rng.lognormal(math.log(.030), .45), .012, .07)), np.array([0, 0, 1.]), 1.))
                elif v > 2 and rng.random() < .5 * drops: p, d = s.mouth(f); rows.append((tt[i], p + d * .12 + rng.normal(0, .05, 3), d * rng.uniform(1, 5) + rng.normal(0, 1.5, 3), float(rng.uniform(.014, .034)), np.array([0, 0, 1.]), 1.))   # stripped off by the lips
            if s.end < s.f1:
                p, d = s.mouth(s.end); t = (s.end - s.f0) / FPS
                for _ in range(int(9 * drops)): rows.append((t + rng.uniform(-.03, .02), p + d * .08, d * rng.uniform(3, 13) + rng.normal(0, 4., 3) + [0, 0, 5.], float(np.clip(rng.lognormal(math.log(.024), .4), .012, .05)), np.array([0, 0, 1.]), 1.))
        s.events = []
        if rows: s.drops, s.events = _drops_obj(s.name + '_drops', rows, fr, tt, np.ones(F), liquid, 4, s.coll, pad=(*C.PAD_POS, C.PAD_R, C.PAD_TOP) if s.pad else None); s.objs.append(s.drops); _rain_on(ripples, s.events)
        if s.end < s.f1:
            for ob in s.objs[:2]: C.bake_visible(ob, [s.f0 - 1, s.end + 1], [True, False])
        if ripples is not None:
            cross = [next((X[i, 0, k] for k in range(s.M - 1) if z[i, 0, k] > 0 >= z[i, 0, k + 1]), None) for i in range(F)]
            def at(f): i = int(np.clip(f - s.f0, 0, F - 1)); a, b = cross[i], cross[min(i + 1, F - 1)]; u = (f - s.f0) % 1; return None if a is None or b is None or not s.f0 <= f <= s.f1 else (*(a * (1 - u) + b * u)[:2], -.05)
            ripples.push(at, .20)
            if s.tail_free is not None: q = X[s.tail_free - s.f0, 0, -1]; ripples.drop(s.tail_free, q[0], q[1], .7, .25)
        return s


# ---- a standard recipe per shot (the film uses _w03 and _w13 of them; the other shots build their water and noodles in shots/sNN.py) -------------------------------------------------------------------------------------------------------------
def _cue(S, name, default):
    """First frame (or all frames) of a cue in the shot module's EVENTS, so the effects follow the edit."""
    import importlib
    try: q = [(e[0], (e[2] if len(e) > 2 else {}) or {}) for e in importlib.import_module('kaeru.shots.' + S.id).EVENTS if e[1] == name]
    except Exception: q = []
    return q or [(f, {}) for f in np.atleast_1d(default)]


def _open_water(S, x, y, r=1.1, clear=.55):
    """The spot nearest to (x, y) that no scallion ring floats on."""
    F = np.array([(*o.matrix_basis.translation[:2], .5 * max(o.dimensions[:2])) for o in getattr(S._ramen, 'floaters', None) or []] + [(*C.PAD_POS, C.PAD_R)]); q, a = np.meshgrid(np.linspace(0, r, 12), np.linspace(0, TAU, 25)[:-1]); X, Y = x + (q * np.cos(a)).ravel(), y + (q * np.sin(a)).ravel(); d = (np.hypot(X[:, None] - F[:, 0], Y[:, None] - F[:, 1]) - F[:, 2]).min(1); i = int(np.argmax(np.minimum(d, clear) - .25 * q.ravel() - 9 * (np.hypot(X, Y) > C.BROTH_R - 1.))); return float(X[i]), float(Y[i])


def _w03(S, rip, k): f, p = _cue(S, 'drip', 60)[0]; return dict(drop=splash('drop', f, _open_water(S, *p.get('pos', (3.4, -4.6))[:2]), kind='plip', ripples=rip, **k))
def _w04(S, rip, k):
    for (f, _), p in zip(_cue(S, 'thump', (0, 24)), (1., 1.6)): rip.thump(f, p * k.get('power', 1.5), center=(.15, -7.2), lam=k.get('lam', .66), extent=5.)
    M = getattr(S, 'cam_M', None); f = (S.f0 + S.f1) // 2; eye, d, lens = (M[f][:3, 3], -M[f][:3, 2], S.cam_lens[f]) if M else (np.array([.8, -9.75, 8.7]), np.array([-.19, .85, -.5]), 50.); return dict(card=mirror_card(eye, eye + d * (C.BROTH_Z - eye[2]) / d[2], lens, color=k.get('color', (.16, .50, 1.)), strength=k.get('glow', 12.)))


def _w08(S, rip, k):
    f = _cue(S, 'slam', 12)[0][0]; tip = lambda x: np.asarray(S._sticks.tip('a', x), float); d = -np.asarray(S._sticks.axis('a', f), float); land = rip.toss(f, height=3.6, turns=1., drift=(-1.6, .9)); getattr(S._ramen, 'pad_free', lambda f: None)(f)
    rip.push(lambda x: (*tip(x)[:2], .5) if x >= f - 1 and tip(x)[2] < C.BROTH_Z else None, .5); o = dict(splash=splash('slam', f, C.PAD_POS, **{**dict(kind='slam', power=2.2, radius=1.9, dirn=d, ripples=rip), **k}), pad_lands=land)
    o['flop'] = splash('flop', land, (C.PAD_POS[0] - 1.6, C.PAD_POS[1] + .9), power=.7, radius=2.45, spread=.75, spray=.6, ripples=rip); out = next((x for x in range(f + 4, S.f1) if tip(x)[2] > C.BROTH_Z), None)      # the pad smacks down
    if out: o['tips'] = drips('tips', out, S.f1, stick_source(S._sticks), flow=1., size=.10, rate=2.5, decay=.35, ripples=rip)                                                    # broth runs off the retreating sticks
    return o


def _w09(S, rip, k):
    """Every blow makes the broth leap at the wall next to it, whichever stick strikes and whether it hits the lip or the soup."""
    o = {}
    for i, (f, p) in enumerate(_cue(S, 'stab', (12, 36, 60, 84))):
        t = np.asarray(p['pos'] if 'pos' in p else min((S._sticks.tip(q, f) for q in 'ab'), key=lambda v: v[2]), float)[:2]; e = t / (np.linalg.norm(t) + 1e-9)
        o[i] = splash(f'stab{i}', f, e * min(8.8, max(np.linalg.norm(t), 5.)), **{**dict(kind='slam', power=1.2, radius=.62, reach=1.45, dirn=(-.55 * e[0], -.55 * e[1], -.8), ripples=rip), **k})
    return o


def _w13(S, rip, k):
    """The katana goes in first (where its blade really is on that frame), then the frog, then his helmet."""
    f, p = _cue(S, 'splash', 84)[0]; g = _cue(S, 'plop', 48)[0][0]; mat = liquid_mat('fluid_crown', body=.30); q = np.array([-2.3, -7.0])
    if S._frog is not None: b = np.mean([S._frog.blade(g, u) for u in (.1, .5, .9)], 0)[:2]; q = b if np.hypot(*b) < 8.8 else q
    o = dict(plop=splash('plop', g, _open_water(S, *q), power=.8, radius=.42, ripples=rip, mat=mat), splash=splash('fall', f, p.get('pos', (4.3, -4.9)), **{**dict(power=1.9, radius=1.1, ripples=rip, mat=mat), **k}))
    for h, p in _cue(S, 'helmet_plop', []): o['helmet'] = splash('helmet', h, p['pos'], power=1.0, radius=.62, ripples=rip, mat=mat)
    return o


def _w14(S, rip, k):
    t = lambda f: np.asarray(S._sticks.tip('a', f), float); f, h = _cue(S, 'plunge', 8)[0][0], _cue(S, 'heave', 24)[0][0]; rip.push(lambda x: (*t(x)[:2], .35) if t(x)[2] < C.BROTH_Z + .3 else None, .35, .5); rip.drop(f, *t(f)[:2], 1.8, .8); return dict(lift=NoodleLift('lift', S._sticks, S.f0, S.f1, grip=h - 5, nest=(0., .9, 4.), floor=S._ramen.noodles, **{**dict(mat=noodle_mat('fluid_noodle_cold', .9, (1., .55, .16), .26, (1., .46, .13))), **k}).bake(ripples=rip))


def _w16(S, rip, k):
    f = _cue(S, 'breach', 6)[0][0] - 1; p = S._frog.world('hips', f); T = rip.time; o = dict(column=splash('breach', f, p[:2], **{**dict(kind='column', power=1.8, radius=1.2, height=13.5, dirn=(0, 1, 1), time=T, f_end=S.f1, ripples=rip), **k})); o['runoff'] = drips('runoff', f + 1, S.f1, body_source(S._frog), flow=1., rate=3., decay=.30, kick=2., time=T, ripples=rip, mat=k.get('mat')); return o


def _w18(S, rip, k):
    c = _cue(S, 'crash', 120)[0][0]; n = NoodleLift('hang', S._sticks, S.f0, S.f1, start='hang', floor=S._ramen.noodles).release(c - 8).solve(); h = n.hit; n.bake(ripples=rip, coat=0); fr = S._frog; o = {}
    if getattr(fr, 'out', None):                     # he comes out of the broth: spray where his feet hit the rim, water running off him, and an arc of drops off the flicked blade
        g, f = _cue(S, 'land', 6)[0][0], _cue(S, 'flick', 48)[0][0]; o = dict(land=spatter('land', g, [fr.world(b, g) - [0, 0, .1] for b in ('toes.L', 'toes.R', 'foot.L', 'foot.R')], ripples=rip), runoff=drips('runoff', g - 4, S.f1, body_source(fr), flow=1., rate=.35, size=.055, decay=.32, kick=1.4, ripples=rip), flick=fling('flick', f - 2.5, f + 2., fr.blade, ripples=rip))
    return dict(**o, lift=n, splash=splash('crash', c, (min(h['pos'][0], 2.9), -1.2), **{**dict(kind='collapse', power=2.6, radius=1.9, ripples=rip), **k}))


def _w19(S, rip, k): f, p = _cue(S, 'slurp', 78)[0]; return dict(slurp=SlurpNoodle('slurp', lips(S._frog, 'R', (f - 6, f)), f - 20, f + 38, **{**dict(slurp=(f, p.get('until', f + 30))), **k}).bake(ripples=rip))


def _w20(S, rip, k):
    f, r = _cue(S, 'thp', 96)[0][0], _cue(S, 'metal_ring', 18)[0][0]; feed = A.Track([(0, 0.), (r - 2, .16, 'lin'), (r + 2, .17, 'out'), (f - 2, .17), (f + 2, 1., 'in')]); return dict(slurp=SlurpNoodle('thp', lips(S._frog), S.f0, f + 8, **{**dict(length=7.5, slurp=(f - 2, f + 2), feed=feed), **k}).bake(ripples=rip))


def wire(S, calm=.006, bake=True, ripples=None, carry=True, **k):
    """Everything fluid in one of the film's shots: call at the end of build(S), after S.ramen(), S.frog() and S.sticks(). Frames come from the shot's
    EVENTS. Extra keywords go to the shot's main effect (power=, seed=, mat= ...). Returns a dict of the effects, plus 'ripples'.
    The pad belongs to the ripples from then on, and with carry=True the frog rides it (see Ripples.carry): remove any bob keyed by hand."""
    globals()['PREFIX'] = os.environ.get('FL_TAG', '') + S.id; fn = globals().get('_w' + S.id[1:]); need = dict(s08='sticks', s09='sticks', s14='sticks', s16='frog', s18='sticks', s19='frog', s20='frog').get(S.id)
    if need and getattr(S, '_' + need, None) is None: print(f'[fluid] {S.id}: no {need} in this shot yet, so its splashes and noodles are left out', flush=True); fn = None
    z = getattr(__import__('importlib').import_module('kaeru.shots.' + S.id), 'Z', None) if S.id == 's16' else None
    rip = ripples or Ripples(S.f0, S.f1, calm=calm, pad=not getattr(getattr(S._ramen, 'pad', None), 'hide_render', False), time=body_time(z, _cue(S, 'breach', 6)[0][0] - 1, S.f1) if z else None); o = fn(S, rip, k) if fn else {}
    if bake:
        rip.solve(); rip.bake(S._ramen)
        if carry and S._frog is not None: rip.carry(S._frog)
    o['ripples'] = rip; return o


# ---- previews ----------------------------------------------------------------------------------------------------------------------------------
def _demo(a):
    """tools/bl src/kaeru/fluid.py s16 cy 14,24,44 [res=1280x536] [spp=64] [frog=frog_B] [out=name] [cam="((eye),(target))" lens=50 fstop=.12 focus="(x,y,z)"]
    [fx=False] [key=value for wire()] -> build/preview/fluid/<out>_<frame>.jpg. The shot exactly as the film builds it; wb instead of cy = Workbench."""
    import importlib
    from kaeru.shot import Shot
    F = importlib.import_module('kaeru.fluid'); sid, eng, frames = a[0], (a[1:] or ['wb'])[0], [int(x) for x in (a[2:] or ['0,24,48'])[0].split(',')]; kw = dict(x.split('=', 1) for x in a[3:]); res = tuple(map(int, kw.pop('res', '1280x536' if eng == 'cy' else '640x268').split('x'))); spp = int(kw.pop('spp', 64)); who = kw.pop('frog', None); out = kw.pop('out', f'{sid}_{eng}'); cam = eval(kw.pop('cam', 'None')); lens, stop = float(kw.pop('lens', 50)), float(kw.pop('fstop', .12)); focus = eval(kw.pop('focus', 'None')); kw = {k: eval(v) for k, v in kw.items()}
    C.reset(); S = Shot(sid); fg = S.frog
    if who or not S.have('frog'): S.frog = lambda pose=None, wind=None, asset='frog': fg(pose, wind, who or next((q for q in ('frog', 'frog_B', 'frog_A') if S.have(q)), 'frog'))
    importlib.import_module('kaeru.shots.' + sid).build(S); t = _time.time()
    if cam: S.camera(*cam, lens=lens, fstop=stop, focus=focus)
    if not getattr(S, 'finished', False): S.finish(**kw) if hasattr(S, 'finish') else F.wire(S, **kw)
    print(f'[fluid] {sid} finished in {_time.time() - t:.1f}s', flush=True); C.setup_cycles(res, spp) if eng == 'cy' else C.setup_workbench(res)
    for f in frames: t = _time.time(); C.render_still(os.path.join(C.BUILD, 'preview', 'fluid', f'{out}_{f:03d}.jpg'), f)


if __name__ == '__main__':
    import sys
    _demo(sys.argv[sys.argv.index('--') + 1:])
