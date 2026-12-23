"""KAERU atmosphere and energy: steam, sparks, sword trail, porcelain chips, glints, speed lines, bubbles, embers, god rays, the under-broth world.

Everything is plain meshes with cheap shaders: no volumes, no hair, no point clouds. Deterministic (every call takes a seed).
Per-vertex animation lives in small PC2 caches (build/cache/fx_*.pc2) that are keyed by content, so rebuilding a shot reuses them.

    from kaeru import fx
    fx.steam(S.f0, S.f1, frog=fr, sticks=st)                       # soft lit sheets rising from the bowl
    fx.sparks('hit', 12, st.tip('a', 12), (0, -1, .4), 60)         # steel on lacquer
Times: `f` arguments are shot frames. `time=fn(f)` maps a shot frame to simulated time IN FRAMES (S.time fits), for slow motion.
    fx.dress(S)                                                    # or: everything this shot needs, already tuned (last line of build)
Previews: tools/bl src/kaeru/fx.py [s08:13,24 s15:78 ...] [--res look|half|WxH] [--spp N] [--gain G]
"""
if __name__ == '__main__':                                          # run through the package, so that relative imports work
    import sys; from kaeru import fx; fx.demo(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []); sys.exit(0)
import bpy, math, os, sys, struct, hashlib, time as _clock
import numpy as np
from mathutils import Matrix, Vector
from . import core as C, anim as A
from .rig import SWORD as R_SW

PREVIEW = None                    # None = detect; True skips the expensive simulations (Workbench blocking), False forces them


# ======================================================================================================================
# plumbing
# ======================================================================================================================
def _preview():
    """True when a shot is only being blocked in Workbench (src/render.py --mode wb, its default): simulated steam is skipped then."""
    if PREVIEW is not None: return PREVIEW
    a = sys.argv
    return any(x.endswith('render.py') for x in a) and (a[a.index('--mode') + 1] if '--mode' in a else 'wb') == 'wb'


def _coll(c=None, name='FX'):
    """Accepts None, a collection, or a Shot context."""
    if isinstance(c, bpy.types.Collection): return c
    return C.coll(name)


def smooth(x, a, b):
    u = np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)


def _fn(x): return x if callable(x) else (lambda f: x)


def _rays(ob, camera=True, glossy=False, shadow=False, diffuse=False, transmission=False, blur=False):
    """FX geometry only costs what the camera sees: hidden from shadow and bounce rays unless asked for."""
    ob.visible_camera, ob.visible_glossy, ob.visible_shadow, ob.visible_diffuse, ob.visible_transmission, ob.visible_volume_scatter = camera, glossy, shadow, diffuse, transmission, False
    ob.cycles.use_deform_motion = blur; ob.cycles.use_motion_blur = blur; return ob


def _clean_cache(days=3.0, cap_gb=4.0):
    try: L = sorted((os.path.getmtime(p), os.path.getsize(p), p) for p in (os.path.join(C.CACHE, x) for x in os.listdir(C.CACHE) if x.startswith('fx_')))
    except OSError: return
    tot = sum(x[1] for x in L); now = _clock.time()
    for t, z, p in L:
        if now - t > days * 86400 or (tot > cap_gb * 1e9 and now - t > 6 * 3600):                 # never one that a running render may still be reading
            try: os.remove(p); tot -= z
            except OSError: pass


def _pc2(A3, tag='x', key=None):
    """Write (F,N,3) once, atomically, named by content (or by the key of the inputs that produced it)."""
    A3 = np.ascontiguousarray(A3, dtype='<f4'); F, N, _ = A3.shape; h = key or hashlib.blake2b(A3.tobytes(), digest_size=8).hexdigest(); os.makedirs(C.CACHE, exist_ok=True); p = os.path.join(C.CACHE, f'fx_{tag}_{h}.pc2')
    if not (os.path.exists(p) and os.path.getsize(p) == 32 + A3.nbytes):
        q = f'{p}.{os.getpid()}.tmp'
        with open(q, 'wb') as f: f.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, N, 0.0, 1.0, F)); f.write(A3.tobytes())
        os.replace(q, p)
    else: os.utime(p)
    return p


def _gn_attr(cull):
    """Modifier that turns the second half of the cached points into a per-vertex vector attribute 'fx', then drops them (and, if asked, everything whose fx.x is ~0)."""
    name = f'fx_attr_{int(cull)}'; ng = bpy.data.node_groups.get(name)
    if ng: return ng
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree'); ng.is_modifier = True; I = ng.interface.new_socket
    I('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); I('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); I('N', in_out='INPUT', socket_type='NodeSocketInt')
    N, L = ng.nodes.new, ng.links.new; en = lambda c, nm=None: [i for i in c if i.enabled and (nm is None or i.name == nm)]
    gi, go, ix, ad, ps, sa, st, cm, dl = (N(k) for k in ('NodeGroupInput', 'NodeGroupOutput', 'GeometryNodeInputIndex', 'FunctionNodeIntegerMath', 'GeometryNodeInputPosition', 'GeometryNodeSampleIndex', 'GeometryNodeStoreNamedAttribute', 'FunctionNodeCompare', 'GeometryNodeDeleteGeometry'))
    ad.operation = 'ADD'; sa.data_type = 'FLOAT_VECTOR'; sa.domain = 'POINT'; st.data_type = 'FLOAT_VECTOR'; st.domain = 'POINT'; st.inputs['Name'].default_value = 'fx'; cm.data_type = 'INT'; cm.operation = 'GREATER_EQUAL'; dl.domain = 'POINT'
    L(ix.outputs[0], ad.inputs[0]); L(gi.outputs['N'], ad.inputs[1]); L(gi.outputs['Geometry'], sa.inputs['Geometry']); L(ps.outputs[0], en(sa.inputs, 'Value')[0]); L(ad.outputs[0], sa.inputs['Index'])
    L(gi.outputs['Geometry'], st.inputs['Geometry']); L(en(sa.outputs)[0], en(st.inputs, 'Value')[0]); L(ix.outputs[0], en(cm.inputs)[0]); L(gi.outputs['N'], en(cm.inputs)[1]); sel = cm.outputs[0]
    if cull:
        sx, c2, orr = N('ShaderNodeSeparateXYZ'), N('FunctionNodeCompare'), N('FunctionNodeBooleanMath'); c2.data_type = 'FLOAT'; c2.operation = 'LESS_THAN'; orr.operation = 'OR'
        L(en(sa.outputs)[0], sx.inputs[0]); L(sx.outputs[0], en(c2.inputs)[0]); en(c2.inputs)[1].default_value = .0005; L(sel, orr.inputs[0]); L(c2.outputs[0], orr.inputs[1]); sel = orr.outputs[0]
    L(st.outputs[0], dl.inputs['Geometry']); L(sel, dl.inputs['Selection']); L(dl.outputs[0], go.inputs[0]); return ng


def anim_mesh(name, P, D, faces, mat, f0, coll=None, cull=False, subdiv=0, blur=True, static=None):
    """Mesh with per-frame positions P (F,N,3) and a per-frame vector attribute D (F,N,3) read in shaders as attribute 'fx'. First cached frame = f0."""
    if isinstance(P, str): path = P; V0 = np.fromfile(path, '<f4', struct.unpack('<i', open(path, 'rb').read(20)[16:])[0] * 3, offset=32).reshape(-1, 3); N = len(V0) // 2                 # a finished cache file
    else: P, D = np.asarray(P, np.float32), np.asarray(D, np.float32); N = P.shape[1]; V = np.concatenate([P, D], 1); V0 = V[0]; path = _pc2(V, name.lower().replace(' ', '_'))
    ob = C.mesh_obj(name, V0, np.asarray(faces, np.int32), _coll(coll), mat, attrs={k: np.concatenate([x, x]) for k, x in static.items()} if static else None)
    m = ob.modifiers.new('Cache', 'MESH_CACHE'); m.cache_format = 'PC2'; m.filepath = path; m.frame_start = f0; m.interpolation = 'LINEAR'
    ng = _gn_attr(cull); g = ob.modifiers.new('attr', 'NODES'); g.node_group = ng; g[next(i.identifier for i in ng.interface.items_tree if i.name == 'N')] = N
    if subdiv: s = ob.modifiers.new('ss', 'SUBSURF'); s.levels = s.render_levels = subdiv
    return _rays(ob, blur=blur)


def _grid_faces(nr, nc, closed=False):
    i, j = np.meshgrid(np.arange(nr - 1), np.arange(nc if closed else nc - 1), indexing='ij'); k = (j + 1) % nc; return np.stack([i * nc + j, i * nc + k, (i + 1) * nc + k, (i + 1) * nc + j], -1).reshape(-1, 4)


def _repeat_faces(q, n, stride): return np.concatenate([q + s * stride for s in range(n)])


def _value(m, name, frames, values):
    """Animated scalar in a shader."""
    n = m.node('Value'); n.n.name = name; C.bake_curve(m.nt, f'nodes["{name}"].outputs[0].default_value', 0, frames, values); return n[0]


def _follows(m, name, ob, what):
    """Shader value driven by an object's own transform ('LOC_X', 'SCALE_X', ...): stays right even if that object is only placed after the effect was built."""
    n = m.node('Value'); n.n.name = name; d = n[0].driver_add('default_value').driver; d.type = 'AVERAGE'; v = d.variables.new(); v.type = 'TRANSFORMS'; t = v.targets[0]; t.id = ob; t.transform_type = what; t.transform_space = 'WORLD_SPACE'; return n[0]


def _layers(n):
    """Overlapping transparent sheets need more straight-through bounces than the default 24 or they render black. Free unless used."""
    sc = bpy.context.scene; sc['fx_layers'] = n = max(n, sc.get('fx_layers', 0)); sc.cycles.transparent_max_bounces = max(sc.cycles.transparent_max_bounces, n)
    if _keep_layers not in bpy.app.handlers.frame_change_pre: bpy.app.handlers.frame_change_pre.append(_keep_layers)


def _keep_layers(sc, *_):
    """setup_cycles() runs after the shot is built and puts the limit back to 24, so it is raised again whenever a frame is set."""
    n = sc.get('fx_layers', 0)
    if sc.cycles.transparent_max_bounces < n: sc.cycles.transparent_max_bounces = n


# ======================================================================================================================
# 1. steam
# ======================================================================================================================
# Steam is made of STREAK SURFACES: a line on the broth releases a row of particles every frame, the rows are carried by a simulated draught and the
# mesh between them is the sheet of vapour. Sheets therefore rise, stretch, fold and roll over because the air does, in true 3D, from any camera angle.
_SIM_VERSION = '4'               # bump when the simulation code changes: old caches are then ignored
CULL = .035                       # sheet density below which nothing is drawn: every see-through layer costs a bounce


class _Air:
    """Velocity field in cm/s: buoyant plume + divergence-free eddies (random Fourier modes that ride up with the steam) + optional coarse fluid grid for wakes and gusts."""
    def __init__(s, seed, rise, turb, scale, z0, axis, bands):
        r = np.random.default_rng(seed); K, Am, Ph, W = [], [], [], []
        for lam, n, u in bands:
            lam = lam * scale; d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); L = lam * r.uniform(.75, 1.35, n); a = np.cross(d, r.normal(size=(n, 3))); a /= np.linalg.norm(a, axis=1, keepdims=True)
            K.append(d * (2 * np.pi / L)[:, None]); Am.append(a * u * math.sqrt(2. / n) * 1.2); Ph.append(r.uniform(0, 2 * np.pi, n)); W.append(r.normal(size=n) * .35 * u * 2 * np.pi / L)
        s.K, s.A, s.Ph, s.W = (np.concatenate(x).astype(np.float32) for x in (K, Am, Ph, W)); s.rise, s.turb, s.scale, s.z0, s.axis = rise, turb, scale, z0, np.asarray(axis, np.float32); s.X = np.zeros(3); s.wind = np.zeros(3, np.float32); s.grid = None
        k = r.normal(size=(14, 3)); k *= (2 * np.pi / (np.linalg.norm(k, axis=1) * scale * r.uniform(1.7, 4.2, 14)))[:, None]; s.CK, s.CP = k.astype(np.float32), r.uniform(0, 6.283, 14).astype(np.float32)

    def base(s, P):
        k = 1 / s.scale; h = (P[:, 2] - s.z0) * k; v = np.empty_like(P); q = P[:, :2] - s.axis; r = np.hypot(q[:, 0], q[:, 1]) * k; g = -.10 * s.rise * smooth(r, 2., 9.) * (1 - smooth(h, 2., 9.)) / (r * s.scale + 1e-3)
        w = smooth(h, .0, 5.); v[:, 0] = q[:, 0] * g + s.wind[0] * w; v[:, 1] = q[:, 1] * g + s.wind[1] * w; v[:, 2] = s.rise * (.35 + .65 * smooth(h, -.2, 3.)) * (1 + .5 * smooth(h, 3, 16)) + s.wind[2] * w; return v

    def vel(s, P, t):
        h = (P[:, 2] - s.z0) / s.scale; amp = s.turb * (.12 + .88 * smooth(h, .3, 5.5) + .35 * smooth(h, 5, 14)); v = s.base(P)
        if s.grid is not None: v += s.grid.sample(s.grid.U, P); amp = amp * (1 + s.grid.sample(s.grid.E[..., None], P)[:, 0])
        q = (P - s.X.astype(np.float32)) @ s.K.T + s.Ph + s.W * np.float32(t); v += (np.cos(q) @ s.A) * amp[:, None]; return v

    def cloud(s, P):
        """Soft 3D density variation shared by all sheets, drifting with the air: gives the plume volume."""
        return np.cos((P - s.X.astype(np.float32)) @ s.CK.T + s.CP).sum(1) / math.sqrt(7.)

    def step(s, P, t, dt):
        k1 = s.vel(P, t); return P + s.vel(P + k1 * np.float32(.5 * dt), t + .5 * dt) * np.float32(dt)

    def drift(s, dt): s.X += (np.array([0, 0, s.rise * .85]) + s.wind * .8) * dt


class _Grid:
    """Small incompressible solver (semi-Lagrangian + FFT projection) for momentum the scripted plume cannot know about: chopstick wakes, bodies, blasts."""
    def __init__(s, lo, hi, dx):
        s.lo, s.dx = np.asarray(lo, np.float32), dx; s.n = tuple(2 * int(math.ceil((h - l) / dx / 2)) for l, h in zip(lo, hi)); ax = [s.lo[i] + (np.arange(s.n[i], dtype=np.float32) + .5) * dx for i in range(3)]
        s.P = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); s.U = np.zeros((*s.n, 3), np.float32); s.E = np.zeros(s.n, np.float32)      # E = extra turbulence, 0 = none
        k = [2 * np.pi * np.fft.fftfreq(s.n[0], dx), 2 * np.pi * np.fft.fftfreq(s.n[1], dx), 2 * np.pi * np.fft.rfftfreq(s.n[2], dx)]; s.K = np.stack(np.meshgrid(*k, indexing='ij'), -1).astype(np.float32); s.K2 = (s.K ** 2).sum(-1); s.K2[0, 0, 0] = 1.
        e = [np.minimum(np.arange(n) + .5, n - np.arange(n) - .5) for n in s.n]; m = np.minimum(np.minimum(e[0][:, None, None], e[1][None, :, None]), e[2][None, None]); s.sponge = (.55 + .45 * smooth(m, 0, 5)).astype(np.float32)[..., None]

    def sample(s, F, P):
        q = np.clip((P - s.lo) / s.dx - .5, 0, np.array(s.n, np.float32) - 1.001); i = q.astype(np.int32); w = q - i; c = F.shape[-1]; G = F.reshape(-1, c); a, b = s.n[1] * s.n[2], s.n[2]; k = i[:, 0] * a + i[:, 1] * b + i[:, 2]; wx, wy, wz = w[:, :1], w[:, 1:2], w[:, 2:]
        z0 = (G[k] * (1 - wz) + G[k + 1] * wz) * (1 - wy) + (G[k + b] * (1 - wz) + G[k + b + 1] * wz) * wy; k = k + a
        return z0 * (1 - wx) + ((G[k] * (1 - wz) + G[k + 1] * wz) * (1 - wy) + (G[k + b] * (1 - wz) + G[k + b + 1] * wz) * wy) * wx

    def step(s, air, dt, bodies, source):
        """bodies: list of (weight (N,), velocity (N,3)); source: volume rate per cell volume (1/s) or None."""
        B = air.base(s.P); V = B + s.U.reshape(-1, 3); Q = s.P - V * np.float32(dt); U = s.sample(s.U, Q) * np.float32(math.exp(-.35 * dt)); s.E = s.sample(s.E[..., None], Q)[:, 0].reshape(s.n) * np.float32(math.exp(-1.7 * dt))
        for w, u in bodies: U += w[:, None] * (u - U - B)
        U = U.reshape(*s.n, 3) * s.sponge; H = np.fft.rfftn(U, axes=(0, 1, 2)); D = 1j * (s.K * H).sum(-1)
        if source is not None: D = D - np.fft.rfftn(source.reshape(s.n), axes=(0, 1, 2))
        H += 1j * s.K * (D / s.K2)[..., None]; s.U = np.fft.irfftn(H, s.n, axes=(0, 1, 2)).astype(np.float32)


def _blur(x, it=2):
    """Small tent blur over the rows and columns of (sheet, row, column) fields."""
    for _ in range(it):
        for ax in (1, 2): p = np.concatenate([np.take(x, [0], ax), x, np.take(x, [-1], ax)], ax); n = x.shape[ax]; x = .25 * np.take(p, range(0, n), ax) + .5 * x + .25 * np.take(p, range(2, n + 2), ax)
    return x


def _ring(x):
    """3x3 maximum over rows and columns: keeps one zero-density ring around visible vapour so culling never leaves a cut edge."""
    for ax in (1, 2): p = np.concatenate([np.take(x, [0], ax), x, np.take(x, [-1], ax)], ax); n = x.shape[ax]; x = np.maximum(np.maximum(np.take(p, range(0, n), ax), x), np.take(p, range(2, n + 2), ax))
    return x


def _seg_dist(P, a, b):
    """Distance to segment and the parameter along it."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32); ab = b - a; h = np.clip(((P - a) @ ab) / (ab @ ab + 1e-9), 0, 1); return np.linalg.norm(P - a - h[:, None] * ab, axis=1), h


STEAM = {   # rise cm/s, turb, scale of lengths, sheets, columns, life in s, density, eddies ((wavelength, modes, speed), ...), sheet length range, shader look
    'gentle': dict(rise=3.5, turb=1.45, scale=1., ns=14, nu=40, life=3.4, dens=.66, bands=((10., 8, 1.), (4.8, 11, .95), (2.3, 16, .72)), L=(3., 9.), rows=1),
    'swirl': dict(rise=3.5, turb=1.55, scale=1., ns=17, nu=42, life=3.6, dens=.62, bands=((10., 8, 1.), (4.6, 11, .95), (2.2, 16, .72)), L=(3., 9.), rows=1, grid=True),
    'billow': dict(rise=8.5, turb=2.9, scale=1.15, ns=18, nu=44, life=2.1, dens=.95, bands=((9., 8, 1.1), (4.4, 12, 1.05), (2.2, 16, .85)), L=(3., 8.), rows=2),
    'blast': dict(rise=4.2, turb=1.6, scale=1., ns=18, nu=46, life=3.0, dens=.75, bands=((9., 8, 1.), (4.4, 12, .95), (2.2, 16, .72)), L=(3., 9.), rows=1, grid=True),
    'mist': dict(rise=.42, turb=.34, scale=.24, ns=15, nu=36, life=4.2, dens=.42, bands=((10., 8, 1.), (4.6, 12, .9), (2.2, 14, .65)), L=(3., 9.), rows=1),
}


def _steam_mat(name, frames, secs, dens, tint, near, look):
    k = dict(U=4.6, V=1.35, lo=.33, hi=.69, floor=.07, erode=.05, limb=.80, cosmin=.45, silk=.06, front=.32, back=1.9, flat=.45, detail=4., glow=0., cap=1.7); k.update(look or {}); m = C.Mat(name); a = m.node('SeparateXYZ', Vector=m.attr('fx')['Vector']); g = m.node('NewGeometry')
    rel = m.math('SUBTRACT', _value(m, 'Time', frames, secs), a['Y']); vec = m.node('CombineXYZ', X=m.math('MULTIPLY', a['Z'], k['U']), Y=m.math('MULTIPLY', rel, k['V']), Z=m.math('MULTIPLY', a['Y'], .25))   # streaks live in the vapour's own coordinates
    n = m.node('TexNoise', dict(noise_dimensions='3D', normalize=True), Vector=vec[0], Scale=1., Detail=k['detail'], Roughness=.5)['Fac']; e = m.math('MULTIPLY', a['Y'], k['erode']); w = m.maprange(n, m.math('ADD', e, k['lo']), m.math('ADD', e, k['hi']), k['floor'], 1., smooth=True)
    d = m.math('ABSOLUTE', m.vmath('DOT_PRODUCT', g['Incoming'], g['Normal'], out=1)); f = m.math('DIVIDE', m.maprange(d, 0., k['limb'], k['silk'], 1., smooth=True), m.math('MAXIMUM', d, k['cosmin']))     # a sheet seen edge-on is deeper, but its limb is soft: vapour, not silk
    tau = m.math('MULTIPLY', m.math('MULTIPLY', a['X'], f), m.math('MULTIPLY', w, dens)); tau = m.math('MULTIPLY', tau, m.maprange(m.node('CameraData')['View Distance'], near[0], near[1], 0., 1., smooth=True)); tau = m.math('MULTIPLY', m.math('SUBTRACT', 1., m.math('EXPONENT', m.math('DIVIDE', tau, -k['cap']))), k['cap']); al = m.math('SUBTRACT', 1., m.math('EXPONENT', m.math('MULTIPLY', tau, -1.)))          # one sheet never closes completely (that would be satin)
    nr = m.vmath('NORMALIZE', m.vmath('ADD', m.vmath('SCALE', g['Incoming'], k['flat']), m.vmath('SCALE', g['Normal'], 1 - k['flat'])))        # half volume, half sheet; droplets scatter forwards, so light from behind counts double
    lit = _add(m, m.node('BsdfTranslucent', Color=[c * k['back'] for c in tint], Normal=nr)[0], m.node('BsdfDiffuse', Color=[c * k['front'] for c in tint], Normal=nr)[0])
    if k['glow'] > 0: lit = _add(m, lit, m.node('Emission', Color=tint, Strength=k['glow'])[0])
    m.surface(m.mixshader(al, m.node('BsdfTransparent')[0], lit)); m.mat.diffuse_color = (.8, .85, .9, .04); return m.mat


def _add(m, a, b): n = m.nt.nodes.new('ShaderNodeAddShader'); m.nt.links.new(a, n.inputs[0]); m.nt.links.new(b, n.inputs[1]); return n.outputs[0]


def _bodies(frog, avoid, f):
    """Spheres (centre, radius, velocity cm/s) that steam flows around and fades against."""
    out = []
    if frog is not None and frog.out is not None:
        i0, i1 = frog.f0, frog.f0 + len(frog.out['M']) - 1; g = lambda q: int(min(max(q, i0), i1))
        for b, p, r in (('head', (0, -.10, 2.60 + .22 * getattr(frog, 'helmeted', False)), 1.12 + .30 * getattr(frog, 'helmeted', False)), ('chest', (0, 0, 1.50), .74), ('hips', (0, .05, .85), .72)): p0, p1 = frog.world(b, g(f), p), frog.world(b, g(f + 1), p); out.append((p0, r, (p1 - p0) * 24.))
    for x in avoid:
        a, b = (x(f), x(f + 1)) if callable(x) else (x, x); out.append((np.asarray(a[:3], float), float(a[3]), (np.asarray(b[:3], float) - np.asarray(a[:3], float)) * 24.))
    return out


def _bowl_field(z0):
    """Unsigned distance (0.45 cm grid) to the static things standing in the bowl, from whichever of them are in the scene (found by name). Lets sheets melt away before they touch them."""
    from mathutils.bvhtree import BVHTree
    obs = [o for o in bpy.data.objects if o.type == 'MESH' and o.name.split('.')[0].startswith(('EGG', 'CHASHU', 'NARUTO', 'NORI', 'MENMA', 'SCALLIONS', 'NOODLES')) and not o.hide_render]
    dx = .45; lo = np.array([-11, -11, z0 - .4]); n = (49, 49, 24); D = np.full(n, 9., np.float32)
    if not obs: return None
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); ax = [lo[i] + dx * np.arange(n[i]) for i in range(3)]
    for o in obs:
        try: t = BVHTree.FromObject(o, dg)
        except (RuntimeError, ValueError): continue
        Mi = o.matrix_world.inverted(); W = np.array(o.matrix_world); bb = C.get_verts(o.data) @ W[:3, :3].T + W[:3, 3]; b0, b1 = bb.min(0) - 1.4, bb.max(0) + 1.4; sc = o.matrix_world.to_scale().x
        for i in np.nonzero((ax[0] >= b0[0]) & (ax[0] <= b1[0]))[0]:
            for j in np.nonzero((ax[1] >= b0[1]) & (ax[1] <= b1[1]))[0]:
                for k in np.nonzero((ax[2] >= b0[2]) & (ax[2] <= b1[2]))[0]:
                    h = t.find_nearest(Mi @ Vector((ax[0][i], ax[1][j], ax[2][k])), 1.6 / sc)
                    if h[3] is not None: D[i, j, k] = min(D[i, j, k], h[3] * sc)
    return D, lo.astype(np.float32), dx


def _tri(field, P, fill=9.):
    D, lo, dx = field; q = (P - lo) / dx; n = np.array(D.shape); ok = np.all((q >= 0) & (q <= n - 1.001), axis=1); out = np.full(len(P), fill, np.float32); q = q[ok]; i = q.astype(np.int32); w = q - i; r = 0.
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): r = r + D[i[:, 0] + a, i[:, 1] + b, i[:, 2] + c] * (w[:, 0] if a else 1 - w[:, 0]) * (w[:, 1] if b else 1 - w[:, 1]) * (w[:, 2] if c else 1 - w[:, 2])
    out[ok] = r; return out


def steam(f0, f1, amount=1., wind=(0., 0.), region='bowl', style='gentle', seed=1, frog=None, sticks=None, avoid=(), gusts=(), clear=None, height=1., speed=1., time=None, near=(1.0, 4.0), tint=(.93, .95, .97), look=None, quality=1., glossy=False, shot=None, name=None, coll=None):
    """Lit steam that rises, stretches, rolls over and thins out. Returns the mesh object.
    style   'gentle' | 'swirl' (sticks push wakes through it) | 'billow' | 'blast' (radial gust) | 'mist' (low banks on the broth)
    region  'bowl', or (x, y, radius), or (x, y, z, radius), or fn(f) -> (x, y, z, radius) for a moving source
    wind    (x, y[, z]) cm/s, or fn(f)
    frog    FrogRig (already baked): steam parts around him and never cuts through him.   avoid = [(x,y,z,r) or fn(f)->(x,y,z,r), ...] more soft spheres
    sticks  props.Sticks / ProxySticks (already baked): wakes, and soft contact
    gusts   [(frame, (x,y,z), power)]: blasts; power 1 = a chopstick slam, 2 = the breach. From .5 up a ring of soft vapour also races out over the broth.
            style 'blast' without gusts fires one at f0 from the pad
    clear   fn(f) -> (a, b, radius, strength 0..1): thin the steam inside the capsule a-b, e.g. between lens and face
    shot    pass S (after S.camera): the sight line from the lens to his head stays clean, so steam never veils the face
    amount  density, height / speed multipliers, near = camera distances (cm) over which steam fades in, look = shader overrides (see _steam_mat)"""
    p = STEAM[style]; name = name or f'STEAM_{style}_{seed}'
    if _preview(): return C.empty(name, _coll(coll))
    if shot is not None and clear is None and getattr(shot, 'cam_M', None):
        frog = frog or shot._frog; cm = shot.cam_M; ks = sorted(cm); last = frog.f0 + len(frog.out['M']) - 1
        def clear(f): g = int(min(max(f, ks[0]), ks[-1])); return np.asarray(cm[g])[:3, 3], frog.world('head', min(max(f, frog.f0), last), (0, -.3, 2.7)), 2.1, .88
    t0 = _clock.time(); rng = np.random.default_rng(seed * 7919 + 13); sc = p['scale']; ns, nu = max(3, int(round(p['ns'] * quality))), p['nu']; rise = p['rise'] * speed * height ** .5; life = p['life'] * height ** .5 / speed; rows = p['rows']; tf = time or (lambda f: float(f))
    reg = _fn((0., -.6, C.BROTH_Z, 7.0) if region == 'bowl' else region); R3 = lambda f: (lambda r: np.array([r[0], r[1], C.BROTH_Z, r[2]] if len(r) == 3 else r, float))(reg(f)); c0 = R3(f0); wfn = _fn(wind); wv = lambda f: np.resize(np.append(np.asarray(wfn(f), float), 0.), 3).astype(np.float32) if len(np.atleast_1d(wfn(f))) == 2 else np.asarray(wfn(f), np.float32)
    air = _Air(seed, rise, p['turb'] * speed, sc, c0[2], c0[:2] * .4, p['bands']); step = 1. / (24. * rows); na = int(round(life / step)); nw = int(math.ceil(life * 24)) + 6
    if style == 'mist':
        if np.ndim(wind) and not np.any(np.asarray(wind, float)): wv = lambda f: np.array([.9, .28, 0], np.float32)          # never quite still
        _banks(name + '_banks', f0, f1, amount, wv, R3, seed, quality, tf, tint, height, lambda f: _bodies(frog, avoid, f), coll)
    if style == 'blast' and not gusts: gusts = [(f0, (*C.PAD_POS, C.BROTH_Z), 1.)]
    gusts = [(float(a), np.asarray(b, np.float32), float(c)) for a, b, c in gusts]
    if gusts or sticks is not None or p.get('grid'): air.grid = _Grid((c0[0] - 14, c0[1] - 14, c0[2] - 2.), (c0[0] + 14, c0[1] + 14, c0[2] + 22.), .62)
    for i, (gf, gc, gp) in enumerate(gusts): _burst(f'{name}_burst{i}', gc, gf, gp, f0, f1, max(amount, 1.), tf, tint, seed + i, lambda f: _bodies(frog, avoid, f), clear, coll) if gp >= .5 and gf <= f1 else None
    # seed lines: a few broad veils, more narrow wisps, spread over the region like sunflower seeds
    u = np.linspace(0, 1, nu); S0, st = [], []
    for i in range(ns):
        big = i % 3 == 0; l = sc * (rng.uniform(.62, 1.) * p['L'][1] if big else rng.uniform(p['L'][0], p['L'][0] * 1.7)); a = 2.39996 * i + rng.uniform(-.3, .3); rr = math.sqrt((i + .5) / ns) * .92; th = rng.uniform(0, np.pi); w = (u - .5) * l; ang = th + rng.uniform(-.45, .45) / sc * w + .55 * np.sin(w * 1.2 / sc + rng.uniform(0, 6)); q = np.cumsum(np.stack([np.cos(ang), np.sin(ang)], 1) * l / nu, axis=0); S0.append((q - q.mean(0), rr * np.array([math.cos(a), math.sin(a)]))); st.append((.62 if big else 1.) * rng.lognormal(0, .28))
    sid, wob, st = np.arange(ns) * 7.31 + seed, rng.uniform(0, 100, (ns, 3)), np.array(st, np.float32); u32 = u.astype(np.float32); edge = smooth(u32, 0, .36) * smooth(1 - u32, 0, .36)
    def seeds(f, t):
        c = R3(f); o = np.array([[A.noise1(t * .22 + wob[i, 0], 3), A.noise1(t * .22 + wob[i, 1], 5)] for i in range(ns)]) * .9 * sc; Q = np.array([q + ce * c[3] for q, ce in S0]) + c[:2] + o[:, None]
        if region == 'bowl' or style == 'mist': r = np.linalg.norm(Q, axis=-1, keepdims=True); Q *= np.minimum(1, 8.9 / np.maximum(r, 1e-6))
        return np.concatenate([Q, np.full((ns, nu, 1), c[2] + .04)], -1).astype(np.float32)
    field = _bowl_field(C.BROTH_Z) if style != 'mist' and abs(c0[2] - C.BROTH_Z) < 1.5 else None; Pp = np.repeat(seeds(f0 - nw, 0.)[:, None], na, 1); birth = np.full(na, -1e6); T0 = tf(f0 - 1); tt = lambda f: (tf(f) if f >= f0 - 1 else T0 + (f - f0 + 1)) / 24.
    birth[0] = tt(f0 - nw); dose = np.zeros((ns, na, nu), np.float32); bst = np.ones((ns, na, nu), np.float32); sr = (sticks.radius(0.), sticks.radius(30.)) if sticks is not None else None; keep = slice(None, None, 2) if na > 60 and time is None else slice(None); out_P, out_D = [], []; FR = range(int(f0) - nw, int(f1) + 2); nk = len(range(na)[keep]); fr = list(range(int(f0) - 1, int(f1) + 2))
    H = hashlib.blake2b(digest_size=8); put = lambda *x: [H.update(np.asarray(v, np.float32).tobytes() if not isinstance(v, str) else v.encode()) for v in x]; put(_SIM_VERSION + ('c' if air.grid is not None else ''), repr((sorted(p.items()), style, seed, region if not callable(region) else 0, height, speed, quality, CULL, f0, f1)), c0); put(*(field[:2] if field is not None else ()))          # everything the simulation looks at
    for f in FR:
        put(tt(f), wv(max(f, f0)), R3(f)); g = max(f, f0); [put(c, r, v) for c, r, v in _bodies(frog, avoid, g)]
        if sticks is not None and f >= f0 - 2: [put(sticks.tip(k, f), sticks.point(k, f, 30.), sr) for k in 'ab']
        if clear is not None and f >= f0 - 1: put(*clear(f))
    for a_, b_, c_ in gusts: put(a_, b_, c_)
    key = H.hexdigest(); path = os.path.join(C.CACHE, f'fx_steam_{key}.pc2'); hit = os.path.exists(path) and os.path.getsize(path) == 32 + len(fr) * 2 * ns * nk * nu * 12
    for f in FR if not hit else ():
        if f >= f0 - 1:                                                          # ---- record frame f
            ta = np.maximum(tt(f) - birth, 0).astype(np.float32); X = Pp; du = np.gradient(X, axis=2); da = np.gradient(X, axis=1); nn = np.cross(du, da); ar = np.linalg.norm(nn, axis=-1) + 1e-6; nn /= ar[..., None]; c1, c2 = (nn[:, 1:] * nn[:, :-1]).sum(-1), (nn[:, :, 1:] * nn[:, :, :-1]).sum(-1); cz = np.minimum(np.minimum(np.pad(c1, ((0, 0), (1, 0), (0, 0)), mode='edge'), np.pad(c1, ((0, 0), (0, 1), (0, 0)), mode='edge')), np.minimum(np.pad(c2, ((0, 0), (0, 0), (1, 0)), mode='edge'), np.pad(c2, ((0, 0), (0, 0), (0, 1)), mode='edge'))); ref = np.linalg.norm(du[:, :1], axis=-1) * (rise * step * .9); de = _blur(np.clip(ref / ar, 0, 1.7))
            ln = np.maximum(np.linalg.norm(da, axis=-1) / (rise * step), np.linalg.norm(du, axis=-1) / (np.linalg.norm(du[:, :1], axis=-1) + 1e-6)); de = de * _blur(1 - smooth(ln, 3., 7.)) * _blur(.12 + .88 * smooth(cz, .15, .80), 3)          # torn vapour and tight creases melt away instead of reading as cloth
            em = np.stack([.72 + .55 * A.noise1(birth * .8 / max(sc, .5) + wob[i, 2], 7) for i in range(ns)]).astype(np.float32)[:, :, None]; al = st[:, None, None] * np.clip(em, .05, 2) * edge * de * smooth(ta, .02 * life, .24 * life)[:, None] * (1 - smooth(ta, .38 * life, .97 * life))[:, None]; fl = X.reshape(-1, 3); al = al.reshape(-1)
            al = al * (.38 + .62 * smooth(air.cloud(fl), -.9, 1.1)) * smooth(np.repeat(np.repeat(ta[None, :, None], ns, 0), nu, 2).reshape(-1), -1, 0)
            if air.grid is not None: al = al * bst.reshape(-1) / (1 + (1.15 * dose.reshape(-1)) ** 2)                                                      # vapour that went through a blast is mixed into the air: it thins instead of staying a crisp sheet
            if field is not None: al = al * smooth(_tri(field, fl), .05, .85)
            if style != 'mist': r = np.hypot(np.hypot(fl[:, 0], fl[:, 1]) - C.BOWL_RIM_R, fl[:, 2] - C.BOWL_RIM_Z + .2); al = al * smooth(r, .35, 1.3) * np.where((np.hypot(fl[:, 0], fl[:, 1]) > 9.6) & (fl[:, 2] < C.BOWL_RIM_Z), 0, 1)
            for c, r, _ in _bodies(frog, avoid, f): al = al * smooth(np.linalg.norm(fl - c.astype(np.float32), axis=1) - r, -.05, .7)
            if sticks is not None:
                for k in 'ab': d, h = _seg_dist(fl, sticks.tip(k, f), sticks.point(k, f, 30.)); al = al * smooth(d - sr[0] - (sr[1] - sr[0]) * h, .0, .55)
            if clear is not None: a_, b_, r_, s_ = clear(f); al = al * (1 - s_ * (1 - smooth(_seg_dist(fl, a_, b_)[0], r_ * .45, r_ * 1.35)))
            al = al.reshape(ns, na, nu)[:, keep]; al = np.maximum(al - CULL, 0); al[:, -1] = 0; al = np.maximum(al, .001 * (_ring(al) > 0)); out_P.append(X[:, keep].reshape(-1, 3).copy()); uu = np.broadcast_to(u32[None, None] + sid[:, None, None].astype(np.float32), al.shape); out_D.append(np.stack([al, np.broadcast_to(ta[keep][None, :, None], al.shape), uu], -1).reshape(-1, 3).astype(np.float32))
        # ---- advance to f + 1
        t, dt = tt(f), max(tt(f + 1) - tt(f), 1e-5); air.wind = wv(max(f, f0)); bod = _bodies(frog, avoid, max(f, f0))
        if air.grid is not None: _drive(air, f, f0, dt, sticks, bod, gusts, tf)
        n = rows if dt >= .75 / 24 else 1
        for k in range(n):
            h = dt / n; tk = t + k * h; X = Pp.reshape(-1, 3); Y = air.step(X, tk, h)
            for c, r, v in bod:                                                  # slide around bodies
                e = Y - (c + v * h * (k + 1)).astype(np.float32); d = np.linalg.norm(e, axis=1); q = d < r + .35; Y[q] += e[q] / (d[q, None] + 1e-6) * ((r + .35 - d[q]) * .35)[:, None]
            if air.grid is not None: dose += air.grid.sample(air.grid.E[..., None], X)[:, 0].reshape(dose.shape) * np.float32(h)
            Pp = Y.reshape(Pp.shape); air.drift(h)
            new = tk + h - birth[0] >= step * .999
            if new: Pp = np.concatenate([Pp[:, :1], Pp[:, :-1]], 1); birth = np.concatenate([[tk + h], birth[:-1]]); dose = np.concatenate([dose[:, :1] * 0, dose[:, :-1]], 1); bst = np.concatenate([bst[:, :1] * 0 + 1, bst[:, :-1]], 1)
            for gf, gc, pw in gusts if new and f >= f0 - 1 else ():
                a_ = (tk + h) * 24. - tf(gf)
                if a_ >= 0: bst[:, 0] += 1.5 * min(pw, 1.6) * math.exp(-a_ / 4.) * np.exp(-((seeds(f + (k + 1) / n, tk + h)[..., :2] - gc[:2]) ** 2).sum(-1) / 24.)
            Pp[:, 0] = seeds(f + (k + 1) / n, tk + h)
    if hit: os.utime(path)
    else: _pc2(np.concatenate([np.array(out_P), np.array(out_D)], 1), 'steam', key); _clean_cache()
    _layers(56)
    mat = _steam_mat(name, fr, [tt(f) for f in fr], p['dens'] * amount, tint, near, look); ob = anim_mesh(name, path, None, _repeat_faces(_grid_faces(nk, nu), ns, nk * nu), mat, int(f0) - 1, coll, cull=True, subdiv=1, blur=False); ob.visible_glossy = glossy
    print(f'[fx] {name}: {ns} sheets, {ns * nk * nu} verts, {len(fr)} frames, ' + ('cached' if hit else f'simulated in {_clock.time() - t0:.1f}s'), flush=True); return ob


def _banks(name, f0, f1, amount, wv, reg, seed, quality, tf, tint, height, bod, coll):
    """Low drifting banks of mist lying on the broth: flat fog balls that are born, slide with the wind, spread and dissolve."""
    rng = np.random.default_rng(seed * 101 + 7); n = max(4, int(38 * quality)); fr = list(range(int(f0) - 1, int(f1) + 2)); t = np.array([tf(f) / 24. for f in fr]); L = rng.uniform(5., 10., n); ph = rng.uniform(0, 1, n); a = 2.39996 * np.arange(n) + rng.uniform(-.3, .3, n); rr = np.sqrt((np.arange(n) + .5) / n); hw = np.exp(rng.uniform(math.log(1.1), math.log(3.2), n)); hw = hw[np.argsort(-rr * .4 + rng.uniform(0, 1, n))]; z = rng.uniform(.02, .30, n) * height; de = rng.uniform(.35, 1.0, n)
    cen, rad, den = [], [], []
    for f, tt in zip(fr, t):
        c = reg(f); u = (tt / L + ph) % 1.; w = wv(f); k = (u - .5) * L; x = c[0] + rr * c[3] * np.cos(a) + w[0] * k + .25 * np.sin(tt * .5 + a); y = c[1] + rr * c[3] * np.sin(a) + w[1] * k + .25 * np.cos(tt * .43 + 2 * a); r = hw * (.8 + .45 * u); e = np.sin(np.pi * u) ** 1.2; d = np.hypot(x, y); q = np.stack([x, y, C.BROTH_Z + z + .05 * np.sin(tt * .6 + a)], 1); o = de * e * smooth(9.3 - d - .55 * r, 0, 1.6)
        for p, br, _ in bod(f): o = o * smooth(np.linalg.norm(q - p, axis=1) - br - r * .55, -.2, .9)
        cen.append(q); rad.append(np.minimum(r, np.maximum(9.3 - d, .4))); den.append(o * amount)
    w = wv(f0); return puffs(name, fr, cen, rad, den, color=tint, squash=.20 * height, noise=.95, lo=.36, hi=.70, floor=.02, soft=2.0, front=.40, back=1.9, wind=(w[0] * .8, w[1] * .8, .10), plane=C.BROTH_Z, time=tf, coll=coll, seed=seed, sub=2, fast=True)


def _burst(name, c, gf, pw, f0, f1, amount, tf, tint, seed, bod, clear, coll, n=22):
    """The ring of vapour a hit throws out: soft balls that race outwards over the broth, climb, swell and are gone in about a second."""
    rng = np.random.default_rng(seed * 31 + 3); fr = [f for f in range(int(max(f0 - 1, math.floor(gf))), int(f1) + 2) if tf(f) - tf(gf) < 30.]
    if len(fr) < 2: return None
    t = np.array([(tf(f) - tf(gf)) / 24. for f in fr])[:, None]; a = 2 * np.pi * (np.arange(n) + rng.uniform(-.4, .4, n)) / n; core = np.arange(n) % 4 == 0; sp = np.where(core, rng.uniform(.10, .45, n), rng.uniform(.70, 1.2, n)); up = np.where(core, rng.uniform(1.3, 2.6, n), rng.uniform(.25, 1.1, n)); p = pw ** .5; go = 1 - np.exp(-np.maximum(t, 0) * 4.4)
    R = .8 + 6.0 * p * go * sp; z = c[2] + .15 + 1.9 * p * up * (1 - np.exp(-np.maximum(t, 0) * 3.2)) + 1.1 * np.maximum(t, 0); r = (.45 + (.9 + .8 * rng.uniform(size=n)) * (1 - np.exp(-np.maximum(t, 0) * 4.8)) * pw ** .4 + .5 * np.maximum(t, 0)); x, y = c[0] + R * np.cos(a), c[1] + R * np.sin(a); h = np.hypot(x, y)
    d = .88 * amount * rng.uniform(.55, 1.15, n) * smooth(t, -.01, .045) * np.exp(-np.maximum(t, 0) * 3.4) * np.where(z - .4 * r > C.BOWL_RIM_Z + .2, 1., smooth(9.7 - h - .35 * r, -.3, 1.)); cen = np.stack([x, y, np.broadcast_to(z, x.shape)], -1)
    for i, f in enumerate(fr):
        for q, br, _ in bod(f): d[i] *= smooth(np.linalg.norm(cen[i] - q, axis=1) - br - r[i] * .5, -.2, 1.0)
        if clear is not None: a_, b_, r_, s_ = clear(max(f, f0)); d[i] *= 1 - s_ * (1 - smooth(_seg_dist(cen[i], a_, b_)[0] - .4 * r[i], r_ * .4, r_ * 1.4))
    return puffs(name, fr, cen, r, d, color=tint, squash=.86, noise=.85, lo=.38, hi=.68, floor=0., soft=2.3, front=.34, back=1.8, wind=(0., 0., 3.), plane=C.BROTH_Z, time=tf, coll=coll, seed=seed, sub=2, fast=True)


def _drive(air, f, f0, dt, sticks, bod, gusts, tf):
    """Push stick, body and blast momentum into the air grid and advance it by one frame."""
    g = air.grid; B = []; src = None
    if sticks is not None and f >= f0 - 2:
        r0, r1 = sticks.radius(0.), sticks.radius(30.)
        for k in 'ab':
            a0, a1 = sticks.tip(k, f), sticks.tip(k, f + 1); b0, b1 = sticks.point(k, f, 30.), sticks.point(k, f + 1, 30.); w = 0.
            for q in ((.25, .75) if np.linalg.norm(a1 - a0) > .5 else (.5,)): d, h = _seg_dist(g.P, a0 + (a1 - a0) * q, b0 + (b1 - b0) * q); w = np.maximum(w, np.exp(-(np.maximum(d - r0 - (r1 - r0) * h, 0) / .75) ** 2))
            v = ((a1 - a0)[None] * (1 - h[:, None]) + (b1 - b0)[None] * h[:, None]) / dt; v = v.astype(np.float32); sp = np.linalg.norm(v, axis=1); B.append((w * np.float32(.9), v)); g.E = np.maximum(g.E, (w * np.clip(sp / 14, 0, 1.6)).reshape(g.n))
    for c, r, v in bod: d = np.linalg.norm(g.P - c.astype(np.float32), axis=1); B.append((np.exp(-(np.maximum(d - r, 0) / .5) ** 2) * np.float32(.8), np.broadcast_to(v.astype(np.float32), g.P.shape)))
    for gf, c, pw in gusts:
        a = tf(f) - tf(gf) if f >= f0 - 1 else -1.
        if 0 <= a < 9:
            d2 = ((g.P - c) ** 2).sum(1); s = np.exp(-d2 / (2 * 1.5 ** 2)); q = pw * 2600. * (a + .6) / 1.6 * math.exp(-a / 1.7); src = (0. if src is None else src) + s * np.float32(q / (15.75 * 1.5 ** 3)); w = np.exp(-d2 / (2 * 2.0 ** 2)) * np.float32(min(1, .55 * math.exp(-a / 3.)))
            B.append((w, np.broadcast_to(np.array([0, 0, 34. * pw], np.float32), g.P.shape))); g.E = np.maximum(g.E, (np.exp(-d2 / (2 * 5.0 ** 2)) * np.float32(1.5 * pw)).reshape(g.n))
    g.step(air, np.float32(dt), B, None if src is None else src.astype(np.float32))


# ======================================================================================================================
# 2. sparks   3. sword trail   4. porcelain   5. glint   6. speed lines   8. embers and shafts
# ======================================================================================================================
def _emissive(m, sock_color, strength, add=True):
    """Additive light: glows over whatever is behind it, never darkens it, casts no light rays of its own (use the light= arguments for that)."""
    e = m.node('Emission', Color=sock_color, Strength=strength)[0]; return _quiet(m, _add(m, e, m.node('BsdfTransparent')[0]) if add else e)


def _quiet(m, shader):
    """Hook up a glowing surface without making Cycles sample it as a light source."""
    m.surface(shader)
    try: m.mat.cycles.emission_sampling = 'NONE'
    except (AttributeError, TypeError): pass
    return m.mat


def _defocus(m, frames, width):
    """How thinly depth of field spreads something `width` cm thick at this point: 1 = in focus, towards 0 = a wide smear. Reads the scene camera (focus, lens, f-stop, keyed or not)."""
    cam = bpy.context.scene.camera
    if cam is None or not cam.data.dof.use_dof: return 1.
    cd = cam.data; bag = C._bag(cd) if cd.animation_data and cd.animation_data.action else None
    def val(path, x): c = bag.fcurves.find(path) if bag else None; return np.array([c.evaluate(f) if c else x for f in frames], float)
    foc, ap = np.maximum(val('dof.focus_distance', cd.dof.focus_distance), .1), val('lens', cd.lens) * 1e-3 / np.maximum(2 * val('dof.aperture_fstop', cd.dof.aperture_fstop), 1e-4); z = _value(m, 'Focus', frames, foc)
    coc = m.math('MULTIPLY', m.math('ABSOLUTE', m.math('SUBTRACT', m.math('DIVIDE', m.node('CameraData')['View Z Depth'], z), 1.)), _value(m, 'Aperture', frames, 2 * ap)); return m.math('DIVIDE', width, m.math('ADD', coc, width))


def _span(f): return (float(f[0]), float(f[1])) if hasattr(f, '__len__') else (float(f), float(f))


def _flash(name, frames, pos, watts, color, coll):
    """Keyframed point light: watts (F,), pos (F,3)."""
    l = bpy.data.lights.new(name, 'POINT'); l.color = color; l.shadow_soft_size = .12; o = C.link(bpy.data.objects.new(name, l), _coll(coll)); C.bake_curve(l, 'energy', 0, frames, watts); C.bake_vec(o, 'location', frames, pos); C.bake_visible(o, frames, np.asarray(watts) > .05); return o


def sparks(name, f, pos, dirn=(0, 0, 1), n=60, power=1., floor=None, time=None, spread=34., life=.34, gravity=-520., drag=3.2, bounce=.45, fork=.16, embers=.10, light=1., size=1., color='steel', inherit=None, near=(1.2, 4.5), seed=0, coll=None):
    """Steel-on-lacquer sparks: white-hot streaks that arc, cool through orange to red, fork, bounce and die, plus a few embers that hang in the air.
    f       frame of the hit, or (fa, fb) for continuous grinding.   pos, dirn: constants or fn(f) (contact point, mean direction)
    n       sparks (total), power: speed and heat (1 = parry, 2 = finishing blow), spread: cone half-angle in degrees
    floor   z of a plane, or fn(x, y) -> z, to bounce on; None = fall for ever.   time: fn(f) -> simulated frames (slow motion): streaks shorten to hanging beads
    light   strength of the light the burst throws on frog and sticks (0 = none).   inherit: fn(f) -> velocity (cm/s) added to every spark"""
    rng = np.random.default_rng(seed + sum(map(ord, name))); fa, fb = _span(f); tf = time or (lambda q: float(q)); pf, df = _fn(pos), _fn(dirn); n = int(n); ts = lambda q: tf(q) / 24.; burst = fb <= fa; dt = 1 / 720.
    nf = int(n * fork) * 3; N = n + nf; bt = np.empty(N); P0, V0 = np.empty((N, 3)), np.empty((N, 3)); heat = rng.uniform(.75, 1.15, N); lf = life * np.exp(rng.normal(0, .42, N)); g = np.full(N, gravity) * rng.uniform(.7, 1.2, N); dr = drag * rng.uniform(.6, 1.5, N); wd = rng.uniform(.6, 1.25, N) * size
    fem = np.linspace(fa, fb, n) + (rng.uniform(-.5, .5, n) * (fb - fa) / max(n, 1) if not burst else 0); tem = np.array([ts(min(max(q, fa), fb)) for q in fem]) + (rng.uniform(0, .014, n) if burst else 0)
    for i in range(n):
        d = A.norm(df(fem[i])); e = A.norm(np.cross(d, [.3, .5, .81])); k = np.cross(d, e); th = math.radians(spread) * math.sqrt(rng.uniform()) * (1.7 if rng.uniform() < .18 else 1.); ph = rng.uniform(0, 6.283); v = 74. * power ** .8 * math.exp(rng.normal(-.12, .52)); em = rng.uniform() < embers
        if em: lf[i] *= 4.2; g[i] *= .10; dr[i] = 5.5; v *= .55; wd[i] *= .72; heat[i] *= .8
        V0[i] = (d * math.cos(th) + (e * math.cos(ph) + k * math.sin(ph)) * math.sin(th)) * v; P0[i] = np.asarray(pf(fem[i]), float) + rng.normal(size=3) * .02
        if inherit is not None: V0[i] += np.asarray(inherit(fem[i]), float)
    bt[:n] = tem; f_last = fb + 1
    # integrate everything on its own clock (age), so slow motion only changes where we look
    amax = float(lf.max()) * 1.25 + .1; steps = int(amax / dt) + 1; H = np.empty((steps, N, 3), np.float32); act = np.arange(N) < n; P, V = P0.copy(), V0.copy(); par = rng.integers(0, n, nf) if nf else np.zeros(0, int); sp_a = lf[par] * rng.uniform(.25, .6, nf) if nf else par
    if nf: par = par[np.argsort(sp_a)]; sp_a = np.sort(sp_a); lf[n:] = lf[par] * .45; wd[n:] = wd[par] * .62; heat[n:] = heat[par] * .85; bt[n:] = bt[par] + sp_a; g[n:] = gravity * .7
    zf = (lambda X: np.array([floor(x, y) for x, y in X[:, :2]])) if callable(floor) else (lambda X: np.full(len(X), -1e9 if floor is None else floor)); cz = None
    def run(P, V, g, dr, out):
        for s in range(steps):
            out[s] = P; V *= np.exp(-dr * dt)[:, None]; V[:, 2] += g * dt; P = P + V * dt
            if floor is not None:
                z = zf(P) if (callable(floor) and s % 6 == 0) or not callable(floor) else run.z; run.z = z; h = (P[:, 2] < z + .012) & (V[:, 2] < 0)
                if h.any(): P[h, 2] = z[h] + .012; V[h, 2] *= -bounce * rng.uniform(.5, 1.2, h.sum()); V[h, :2] *= .72
    run.z = None; run(P0[:n].copy(), V0[:n].copy(), g[:n], dr[:n], H[:, :n])
    if nf: si = np.minimum((sp_a / dt).astype(int), steps - 2); Pp = H[si, par].astype(float); Vp = (H[si + 1, par] - H[si, par]) / dt; run(Pp, Vp * .65 + rng.normal(size=(nf, 3)) * 26. * power ** .5, g[n:], dr[n:], H[:, n:])
    # frames in which anything is alive
    end = float((bt + lf * 1.1).max()); fr = [int(math.floor(fa)) - 1]
    while fr[-1] < fb + 400 and (ts(fr[-1]) <= end or fr[-1] <= fa + 1): fr.append(fr[-1] + 1)
    fr.append(fr[-1] + 1); K, S = 7, 4; a_ = np.linspace(0, 1, K); prof = np.array([.16, .42, .64, .82, .96, 1.0, .40]); Ps, Ds = [], []
    for q in fr:
        t = ts(q); rate = max(ts(q + .5) - ts(q - .5), 0) * 24; ex = np.maximum(.030 * rate, .0035) * (.8 + .4 * wd / size); age = t - bt; a1 = np.clip(age, 0, lf); a0 = np.clip(age - ex, 0, lf); al = (a0[:, None] + (a1 - a0)[:, None] * a_) / dt; i0 = np.clip(al.astype(int), 0, steps - 2); w = (al - i0)[..., None]; ii = np.arange(N)[:, None]; X = H[i0, ii] * (1 - w) + H[i0 + 1, ii] * w
        k = np.clip(a1 / lf, 0, 1); ht = heat * (1 - k) ** .8 * (.82 + .18 * np.sin(age * 90 + np.arange(N))); on = (age > 0) & (age < lf + ex); L = np.linalg.norm(X[:, -1] - X[:, 0], axis=1); X[:, -1] += (X[:, -1] - X[:, -2]) * 0 + 1e-5; bead = np.clip(1 - L / .12, 0, 1); T0 = X[:, -1] - X[:, 0]; T0 = np.where(L[:, None] > 1e-4, T0 / (L[:, None] + 1e-9), [0, 0, 1.])
        X = X + (T0 * (bead * .020 * wd)[:, None])[:, None] * (a_ - .5)[None, :, None]; r = .0072 * wd[:, None] * prof[None] * (.45 + .55 * np.clip(ht, 0, 1))[:, None] * on[:, None]; Ps.append(_sweep(X, r, S).reshape(-1, 3)); Ds.append(np.stack([np.repeat(np.where(on, ht, 0), K * S), (.5 + (a_[None] - .5) * (1 - .72 * bead[:, None])).repeat(S, 1).ravel(), np.repeat(k, K * S)], -1))
    m = C.Mat('fx_' + name); a = m.node('SeparateXYZ', Vector=m.attr('fx')['Vector']); ge = m.node('NewGeometry'); fc = m.math('ABSOLUTE', m.vmath('DOT_PRODUCT', ge['Incoming'], ge['Normal'], out=1)); hot = m.math('MULTIPLY', m.math('MULTIPLY', a['X'], m.maprange(a['Y'], 0., .80, .26, 1.)), m.maprange(fc, .1, .9, .70, 1.)); tint = dict(steel=[(0., (.55, .020, .001)), (.30, (1., .14, .004)), (.58, (1., .36, .030)), (.85, (1., .66, .22)), (1., (1., .88, .62))], blue=[(0., (.02, .06, .5)), (.4, (.12, .4, 1.)), (1., (.8, .93, 1.))], gold=[(0., (.5, .06, .002)), (.4, (1., .36, .02)), (1., (1., .78, .30))])[color]
    dim = _defocus(m, fr, .022 * size); hot = m.math('MULTIPLY', hot, m.math('POWER', dim, .16)) if not isinstance(dim, float) else hot; fade = m.math('POWER', dim, .55) if not isinstance(dim, float) else 1.           # smeared streaks must stay glowing orange light, not pale straw
    ends = m.math('MULTIPLY', m.maprange(a['Y'], 1., .84, 0., 1., smooth=True), m.maprange(a['Y'], 0., .10, 0., 1., smooth=True)); seen = m.math('MULTIPLY', m.math('MULTIPLY', ends, m.maprange(m.node('CameraData')['View Distance'], near[0], near[1], 0., 1., smooth=True)), m.math('SUBTRACT', 1., ge['Backfacing']))
    mat = _emissive(m, m.ramp(hot, tint), m.math('MULTIPLY', m.math('MULTIPLY', m.math('ADD', m.math('MULTIPLY', m.math('POWER', hot, 4.), 34.), m.math('MULTIPLY', hot, 2.2)), power ** .5), m.math('MULTIPLY', seen, fade))); _layers(48)          # light adds: a streak out of focus is a veil of glow, never a stick
    m.mat.diffuse_color = (1, .7, .3, 1)
    q = _grid_faces(K, S, True); ob = anim_mesh('SPARKS_' + name, np.array(Ps), np.array(Ds), _repeat_faces(q, N, K * S), mat, fr[0], coll, blur=False); ob.visible_glossy = True; C.bake_visible(ob, [fr[0] - 1, fr[0], fr[-1], fr[-1] + 1], [False, True, True, False])
    if light > 0:
        F = list(range(fr[0], int(fb) + 14)); e = []
        for x in F: lev = 1. if fa <= x <= fb and not burst else math.exp(-max(0., (ts(x) - ts(fb)) * 24) / 1.7) * (x >= fa); e.append(lev * (.75 + .25 * math.sin(x * 2.7 + seed)) * (.55 if not burst else 1.) * 260. * light * power * (n / 60.) ** .5)
        _flash('SPARKLIGHT_' + name, F, [np.asarray(pf(min(max(x, fa), fb)), float) + A.norm(df(min(max(x, fa), fb))) * .35 for x in F], e, (1., .62, .28), coll)
    return ob


class _Blade:
    """Sub-frame blade: smooth base and direction through the baked sword matrices."""
    def __init__(s, frog): s.f0 = frog.f0; M = frog.out['sword']; s.B = M[:, :3, 3] + M[:, :3, 2] * R_SW['half']; s.D = M[:, :3, 2]; s.n = len(M)

    @staticmethod
    def _cr(X, x):
        i = int(math.floor(x)); u = x - i; g = lambda k: X[min(max(k, 0), len(X) - 1)]; a, b, c, d = g(i - 1), g(i), g(i + 1), g(i + 2); return .5 * ((2 * b) + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3)

    def __call__(s, f, u):
        x = min(max(f - s.f0, 0.), s.n - 1.); i = int(math.floor(x)); w = x - i; b = s._cr(s.B, x); d0, d1 = s.D[i], s.D[min(i + 1, s.n - 1)]; dc = A.norm(s._cr(s.D, x)); ds = A.slerp_dir(d0, d1, w); d = A.norm(dc * .5 + ds * .5) if d0 @ d1 > .2 else ds; return b + d * (np.asarray(u)[..., None] * R_SW['blade'] if np.ndim(u) else u * R_SW['blade'])



def sword_trail(frog, f0, f1, color=(.62, .84, 1.), width=.62, length=5., gain=1., v0=.55, v1=2.2, name=None, coll=None):
    """Anime crescent: the surface the blade sweeps, bright as a razor at the blade and along the arc of the tip, thinning to nothing over `length` frames.
    Only shows where the tip really moves fast (v0..v1 cm per frame), so it can cover a whole fight: sword_trail(frog, 0, 119).
    width = share of the blade (from the tip) that glows at the front, colour is the cool body; the core is always near white."""
    b = _Blade(frog); fr = list(range(int(f0), int(f1) + int(math.ceil(length)) + 2)); nr, nu = int(length * 12) + 1, 15; age = length * np.linspace(0, 1, nr) ** 1.35; uu = np.linspace(0, 1, nu); cache = {}; H = 24
    grid = np.arange(int(round((f0 - 1) * H)), int(round((f1 + 1) * H)) + 1) / H; tip = np.array([b(q, 1.015) for q in grid]); low = np.array([b(q, 0.) for q in grid]); st = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(tip, axis=0), axis=1))]); sp = np.gradient(st, grid); sp = np.convolve(np.pad(sp, 6, 'edge'), np.ones(13) / 13, 'valid'); at = lambda X, t: np.stack([np.interp(t, grid, X[:, i]) for i in range(3)], -1)
    Ps, Ds = [], []
    for f in fr:
        t = f - age; tc = np.clip(t, f0, f1 + .3); lo, hi = at(low, tc), at(tip, tc); k = age / length; w = width * (1 - k) ** .9; u = 1 - w[:, None] * (1 - uu); P = lo[:, None] + (hi - lo)[:, None] * u[..., None]; live = (1 - k) ** 1.7 * smooth(np.interp(tc, grid, sp), v0, v1) * (t >= f0) * (t <= f1 + .3); D = np.stack([np.broadcast_to(live[:, None], u.shape), np.broadcast_to(uu, u.shape), np.broadcast_to((np.interp(f, grid, st) - np.interp(t, grid, st))[:, None], u.shape)], -1); Ps.append(P.reshape(-1, 3)); Ds.append(D.reshape(-1, 3))
    nm = name or f'TRAIL_{int(f0)}'; m = C.Mat('fx_' + nm); a = m.node('SeparateXYZ', Vector=m.attr('fx')['Vector']); u = a['Y']; S = _value(m, 'Path', fr, np.interp(fr, grid, st))
    v = m.node('CombineXYZ', X=m.math('MULTIPLY', u, 17.), Y=m.math('MULTIPLY', m.math('SUBTRACT', S, a['Z']), .10)); n = m.node('TexNoise', dict(noise_dimensions='2D', normalize=True), Vector=v[0], Scale=1., Detail=2.5, Roughness=.6)['Fac']; sk = m.maprange(n, .40, .70, .06, 1., smooth=True)          # hair-fine streaks, fixed in space, running along the sweep
    lead = m.math('MULTIPLY', m.math('EXPONENT', m.math('MULTIPLY', a['Z'], -1. / .16)), m.math('POWER', u, .5)); veil = m.math('MULTIPLY', m.math('EXPONENT', m.math('MULTIPLY', a['Z'], -.55)), m.math('MULTIPLY', m.math('POWER', u, 1.6), sk)); rim = m.math('ADD', m.math('MULTIPLY', m.math('POWER', u, 46.), 2.4), m.math('MULTIPLY', m.math('POWER', u, 9.), .30))
    k = m.math('ADD', m.math('ADD', m.math('MULTIPLY', lead, 1.7), m.math('MULTIPLY', veil, .42)), m.math('MULTIPLY', rim, m.math('ADD', .35, m.math('MULTIPLY', sk, .65)))); k = m.math('MULTIPLY', m.math('MULTIPLY', k, a['X']), gain); k = m.math('MULTIPLY', k, m.maprange(u, 0., .22, 0., 1., smooth=True))
    mat = _emissive(m, m.mix(m.math('MULTIPLY', k, .55), color, (1., .98, .94)), m.math('MULTIPLY', k, 1.6)); m.mat.diffuse_color = (.8, .9, 1, .35)
    ob = anim_mesh(nm, np.array(Ps), np.array(Ds), _grid_faces(nr, nu), mat, fr[0], coll, blur=False); _layers(40); C.bake_visible(ob, [fr[0] - 1, fr[0], fr[-1], fr[-1] + 1], [False, True, True, False]); return ob


def puffs(name, frames, cen, rad, dens, color=(.95, .94, .92), squash=1., noise=1.6, lo=.34, hi=.70, floor=0., soft=1.6, front=.55, back=1.5, wind=(0., 0., 0.), plane=None, near=(.6, 2.5), contact=False, time=None, coll=None, seed=0, sub=3, fast=False):
    """Soft 3D clouds with no cards to give away: balls (or flat banks, squash < 1 = height / width) whose opacity is the true path length of the view ray through them, stopped by
    whatever solid stands inside, with drifting noise read in the middle of that path. cen (F,n,3), rad (F,n) half width, dens (F,n) optical depth through the middle. plane = z the cloud lies on.
    For dust, breath, poofs, low mist. contact=True melts them around any solid inside (ray cast in the shader; a one-off kernel compile, and other effects count as solids). fast=True: simpler noise, a fifth of the cost, for short-lived clouds."""
    cen, rad, dens = np.asarray(cen, np.float32), np.asarray(rad, np.float32), np.asarray(dens, np.float32); F, n = rad.shape; sv, sf = _icosphere(sub); k = len(sv); ax = np.array([1, 1, squash], np.float32); P = (cen[:, :, None] + sv[None, None] * ax * rad[:, :, None, None]).reshape(F, -1, 3); D = np.stack([np.repeat(dens, k, 1), np.repeat(rad, k, 1), np.broadcast_to(np.repeat(np.arange(n), k) * 3.71 + seed, (F, n * k))], -1); fr = [int(x) for x in frames]
    m = C.Mat('fx_' + name); a = m.node('SeparateXYZ', Vector=m.attr('fx')['Vector']); g = m.node('NewGeometry'); V = m.vmath('SCALE', g['Incoming'], -1.); T = _value(m, 'Time', fr, [(time(x) if time else x) / 24. for x in fr]); q = m.vmath('NORMALIZE', m.attr('ball')['Vector'])                       # q = point on the unit ball
    iv = m.vmath('MULTIPLY', V, (1., 1., 1. / squash)); vv = m.vmath('DOT_PRODUCT', iv, iv, out=1); b = m.math('MAXIMUM', m.math('MULTIPLY', m.vmath('DOT_PRODUCT', q, iv, out=1), -1.), 0.); full = m.math('DIVIDE', m.math('MULTIPLY', m.math('MULTIPLY', b, 2.), a['Y']), vv); t = full     # way through the whole ball, cm
    if plane is not None: t = m.math('MINIMUM', t, m.math('DIVIDE', m.math('MAXIMUM', m.math('SUBTRACT', m.node('SeparateXYZ', Vector=g['Position'])['Z'], plane), 0.), m.math('MAXIMUM', m.math('MULTIPLY', m.node('SeparateXYZ', Vector=V)['Z'], -1.), 1e-4)))
    if contact:
        r = m.node('Raycast', Position=g['Position'], Direction=V, Length=full); h = r['Is Hit']; t = m.math('MINIMUM', t, m.math('ADD', m.math('MULTIPLY', h, r['Hit Distance']), m.math('MULTIPLY', m.math('SUBTRACT', 1., h), full)))
    mid = m.vmath('ADD', g['Position'], m.vmath('SCALE', V, m.math('MULTIPLY', t, .5))); of = m.node('CombineXYZ', X=a['Z'], Y=m.math('MULTIPLY', a['Z'], .37), Z=0.); pn = m.vmath('ADD', m.vmath('SUBTRACT', mid, m.vmath('SCALE', tuple(float(x) for x in wind), T)), of[0]); pn = m.vmath('MULTIPLY', pn, (1., 1., .6 / max(squash, .3)))
    no = m.node('TexNoise', dict(noise_dimensions='3D', normalize=True), Vector=pn, Scale=noise, Detail=2., Roughness=.52) if fast else m.node('TexNoise', dict(noise_dimensions='4D', normalize=True), Vector=pn, W=m.math('MULTIPLY', T, .28), Scale=noise, Detail=3., Roughness=.52, Distortion=.5); w = m.maprange(no['Fac'], lo, hi, floor, 1., smooth=True); chord = m.math('SQRT', m.math('MULTIPLY', vv, 1.)); prof = m.math('POWER', m.math('DIVIDE', b, chord), soft)                  # softer than a true ball at the limb
    tau = m.math('MULTIPLY', m.math('MULTIPLY', a['X'], m.math('MULTIPLY', prof, w)), m.math('DIVIDE', t, m.math('MAXIMUM', full, 1e-5))); tau = m.math('MULTIPLY', tau, m.maprange(m.node('CameraData')['View Distance'], near[0], near[1], 0., 1., smooth=True)); al = m.math('SUBTRACT', 1., m.math('EXPONENT', m.math('MULTIPLY', tau, -1.))); al = m.maprange(al, .012, 1., 0., 1.); al = m.math('MULTIPLY', al, m.math('SUBTRACT', 1., g['Backfacing']))          # truly empty where nearly empty: no light is sampled there
    nr = m.vmath('NORMALIZE', m.vmath('ADD', m.vmath('SCALE', g['Incoming'], .6), m.vmath('SCALE', g['Normal'], .4))); lit = _add(m, m.node('BsdfTranslucent', Color=[c * back for c in color], Normal=nr)[0], m.node('BsdfDiffuse', Color=[c * front for c in color], Normal=nr)[0])
    m.surface(m.mixshader(al, m.node('BsdfTransparent')[0], lit)); m.mat.diffuse_color = (.9, .9, .88, .10); _layers(48); ob = anim_mesh(name, P, D, np.concatenate([sf + k * i for i in range(n)]), m.mat, fr[0], coll, blur=False, static=dict(ball=np.tile(sv, (n, 1)))); C.bake_visible(ob, [fr[0] - 1, fr[0], fr[-1], fr[-1] + 1], [False, True, True, False]); return ob


def breath(frog, f, size=1., amount=1., dirn=(0, -1., -.22), n=16, dur=26, time=None, seed=0, name=None, coll=None):
    """One small puff of warm breath from his mouth: it rolls out along dirn (in head space), slows, swells, lifts and is gone after about `dur` frames."""
    rng = np.random.default_rng(seed + int(f)); tf = time or (lambda q: float(q)); hi = frog.f0 + len(frog.out['M']) - 1; at = lambda q, p: np.asarray(frog.world('head', int(min(max(q, frog.f0), hi)), p), float); F = [q for q in range(int(f), int(f) + int(dur) + 1) if q <= hi]; t = np.array([(tf(q) - tf(f)) / 24. for q in F])[:, None]
    p0 = at(f, (0, -1.10, 2.12)); d = A.norm(at(f, np.array([0, -1.10, 2.12]) + A.norm(dirn)) - p0); q = rng.normal(size=(n, 3)); q /= np.linalg.norm(q, axis=1)[:, None]; lag = np.sort(rng.uniform(0, .10, n)); a = np.maximum(t - lag, 0); go = (1 - np.exp(-a * 4.2)) * rng.uniform(.75, 1.25, n)
    r = size * (.06 + .30 * (1 - np.exp(-a * 3.4)) * rng.uniform(.6, 1.35, n)); side = q - d * (q @ d)[:, None]; cen = p0 + d * (go * 1.7 * size)[..., None] + (q * .30 + side * .55) * (size * (.05 + .62 * (1 - np.exp(-a * 2.6))))[..., None] + np.array([0, 0, 1.]) * (.50 * a ** 1.5 * size)[..., None]
    den = .42 * amount * smooth(a, 0., .05) * (1 - smooth(a, .15, dur / 24. - .06)) * np.exp(-a * 1.7); return puffs(name or f'BREATH_{int(f)}', F, cen, r, den, color=(.90, .95, 1.), noise=3.4, lo=.42, hi=.70, floor=0., soft=2.8, front=.45, back=1.6, near=(1., 3.), time=time, seed=seed, coll=coll)


def chips(name, f, pos, dirn=(0, 0, 1), n=26, power=1., floor=0., time=None, spread=48., size=1., dust=1., gravity=-300., life=60, seed=0, coll=None):
    """Porcelain rim hit: curved glazed shards with raw white edges, grit, and a breath of dust. Ballistic, tumbling, bouncing on z=floor (or fn(x,y)->z).
    A third of the shards are heroes: bigger, slower, floatier, so the eye can follow them. gravity is a third of the real 981 on purpose (reads as weight at this scale)."""
    rng = np.random.default_rng(seed + sum(map(ord, name))); tf = time or (lambda q: float(q)); fr = list(range(int(f) - 1, int(f) + int(life) + 1)); d = A.norm(dirn); e = A.norm(np.cross(d, [.3, .5, .81])); k_ = np.cross(d, e); ft = floor if callable(floor) else (lambda x, y: floor); pos = np.asarray(pos, float); grit = int(n * 2.2); N = n + grit; Vs, Fs, gl, own, off = [], [], [], [], 0
    for i in range(N):                                                   # each shard: an irregular curved plate (grit: tiny lumps)
        big = i < n; s = size * ((math.exp(rng.normal(-1.55, .25)) if i < n // 3 else math.exp(rng.normal(-2.1, .38))) if big else math.exp(rng.normal(-3.5, .38))); c = rng.integers(4, 7); a = np.sort(rng.uniform(0, 6.283, c) * .35 + np.linspace(0, 6.283, c, endpoint=False)); r = s * rng.uniform(.55, 1.15, c); el = rng.uniform(.5, 1.); x, y = r * np.cos(a), r * np.sin(a) * el; t = (.055 * size * rng.uniform(.7, 1.1)) if big else s * .7; z = -(x ** 2 + y ** 2) / .9
        V = np.concatenate([np.stack([x, y, z + t / 2], 1), np.stack([x * .92, y * .92, z - t / 2], 1), np.stack([x, y, z + t / 2], 1), np.stack([x * .92, y * .92, z - t / 2], 1)]); Vs.append(V); own += [i] * len(V); gl += [1.] * (2 * c) + [0.] * (2 * c); Fs.append(tuple(off + q for q in range(c))); Fs.append(tuple(off + c + q for q in reversed(range(c)))); Fs += [(off + 2 * c + q, off + 3 * c + q, off + 3 * c + (q + 1) % c, off + 2 * c + (q + 1) % c) for q in range(c)]; off += len(V)
    th = np.radians(spread) * np.sqrt(rng.uniform(size=N)); ph = rng.uniform(0, 6.283, N); v = 27. * power ** .7 * np.exp(rng.normal(-.15, .48, N)); v[:n // 3] = rng.uniform(13., 24., n // 3) * power ** .5; th[:n // 3] *= .75; gv = np.full(N, float(gravity)); gv[:n // 3] *= .6; vel = ((d[None] * np.cos(th)[:, None]) + (e[None] * np.cos(ph)[:, None] + k_[None] * np.sin(ph)[:, None]) * np.sin(th)[:, None]) * v[:, None]; P = pos + rng.normal(size=(N, 3)) * .06 + vel * .012; ax = rng.normal(size=(N, 3)); ax /= np.linalg.norm(ax, axis=1, keepdims=True); sp = rng.uniform(300, 1500, N) * rng.choice([-1, 1], N); an = rng.uniform(0, 360, N)
    own = np.array(own); Q = np.concatenate(Vs); out = []; t = tf(f) / 24.; start = t; dt = 1 / 480.
    for q in fr:
        tq = tf(q) / 24.
        while t < tq:
            h = min(dt, tq - t); vel[:, 2] += gv * h; P = P + vel * h; an = an + sp * h; zf = np.array([ft(x, y) for x, y in P[:, :2]]) if callable(floor) else np.full(N, floor); hit = (P[:, 2] < zf + .03) & (vel[:, 2] < 0); P[hit, 2] = zf[hit] + .03; vel[hit, 2] *= -.34; vel[hit, :2] *= .62; sp[hit] *= .5; rest = hit & (np.abs(vel[:, 2]) < 9); vel[rest] *= [.3, .3, 0]; sp[rest] = 0; t += h
        R_ = np.stack([_axis(ax[i], an[i]) for i in range(N)]); out.append((np.einsum('nij,nj->ni', R_[own], Q) + P[own]) if q >= f else np.zeros_like(Q) - 500)
    m = C.Mat('fx_' + name); gz = m.attr('glaze')['Fac']; m.bsdf(**{'Base Color': m.mix(gz, (.93, .91, .86), (.86, .78, .62)), 'Emission Color': (1, .97, .92), 'Emission Strength': .035, 'Roughness': m.maprange(gz, 0., 1., .75, .16), 'Coat Weight': m.math('MULTIPLY', gz, .6), 'Coat Roughness': .05}); m.mat.diffuse_color = (.9, .85, .75, 1)
    ob = C.mesh_obj('CHIPS_' + name, Q, Fs, _coll(coll), m.mat, smooth=False, attrs=dict(glaze=gl)); _bake(ob, np.array(out, np.float32), fr[0], 'chips'); ob.cycles.use_deform_motion = True; C.bake_visible(ob, [fr[0], fr[1], fr[-1], fr[-1] + 1], [False, True, True, False])
    if dust > 0:
        k = 26; F = list(range(int(f), int(f) + 30)); a = np.array([(tf(q) - tf(f)) / 24. for q in F])[:, None]; D = d[None] * rng.uniform(.3, 2.1, (k, 1)) + rng.normal(size=(k, 3)) * .62; go = (1 - np.exp(-a * 7.)) * .85 * power ** .5; cen = pos + D[None] * go[..., None] + np.array([0, 0, 1.])[None, None] * (a * .9)[..., None]
        rad = (.10 + (.22 + .50 * rng.uniform(size=k) ** 2)[None] * (1 - np.exp(-a * 5.)) + .35 * a) * size * power ** .4; den = 1.9 * dust * rng.uniform(.4, 1.3, k)[None] * smooth(a, -.03, .03) * np.exp(-a * rng.uniform(4., 8., k)[None]); puffs('DUST_' + name, F, cen, rad, den, noise=2.8, lo=.34, hi=.70, floor=.10, soft=4.2, time=time, seed=seed, coll=coll)
    return ob


def glint(f, pos, size=1., dur=9, color=(1., .97, .90), streak=1., angle=14., spin=10., power=1., name=None, coll=None):
    """Star sparkle with an anamorphic streak, readable from any angle (the pattern is drawn in camera space on a small invisible sphere).
    f    peak frame (it swells and dies over `dur` frames), or (fa, fb): fades in at fa, travels, fades out at fb.   pos: point or fn(frame) -> point.   size: overall radius in cm"""
    fa, fb = _span(f); tr = fb > fa; pf = _fn(pos); a0, a1 = (fa, fb) if tr else (fa - dur * .35, fa + dur * .65); fr = list(range(int(math.floor(a0)) - 1, int(math.ceil(a1)) + 2)); nm = name or f'GLINT_{int(fa)}'
    def env(q):
        if tr: return A.ease('out', (q - fa + 1) / 2.5) * A.ease('io', (fb - q + 1) / 3.5) * (.82 + .18 * math.sin(q * 2.3))
        return A.ease('out3', (q - a0) / (fa - a0)) if q < fa else A.ease('in', 1 - (q - fa) / (a1 - fa))
    e = np.array([max(0., env(q)) for q in fr]); V, Fc = _icosphere(3); m = C.Mat('fx_' + nm); sc = _value(m, 'Size', fr, np.maximum(e, 1e-3) * size)
    def cam(p): vt = m.node('VectorTransform', dict(vector_type='POINT', convert_from='WORLD', convert_to='CAMERA')); m.set(vt.n, 0, p); return m.node('SeparateXYZ', Vector=vt[0])
    pc, cc = cam(m.node('NewGeometry')['Position']), cam(m.node('ObjectInfo')['Location']); zc = m.math('ABSOLUTE', cc['Z']); zp = m.math('ABSOLUTE', pc['Z'])            # drawn around the point's PROJECTED centre: exact on the steel at any distance
    x, y = (m.math('DIVIDE', m.math('SUBTRACT', m.math('MULTIPLY', m.math('DIVIDE', pc[k], zp), zc), cc[k]), sc) for k in 'XY')
    r2 = m.math('ADD', m.math('MULTIPLY', x, x), m.math('MULTIPLY', y, y)); r = m.math('SQRT', r2); win = m.math('POWER', m.math('MAXIMUM', m.math('SUBTRACT', 1., r2), 0.), 2.)
    def ray(ang, wid, ln): c, s = m.math('COSINE', ang), m.math('SINE', ang); u = m.math('ADD', m.math('MULTIPLY', x, c), m.math('MULTIPLY', y, s)); w = m.math('SUBTRACT', m.math('MULTIPLY', y, c), m.math('MULTIPLY', x, s)); th = m.math('MULTIPLY', wid, m.math('MAXIMUM', m.math('SUBTRACT', 1., m.math('MULTIPLY', m.math('ABSOLUTE', u), 1.02)), .02)); return m.math('MULTIPLY', m.math('EXPONENT', m.math('MULTIPLY', m.math('POWER', m.math('DIVIDE', w, th), 2.), -1.)), m.math('EXPONENT', m.math('DIVIDE', m.math('ABSOLUTE', u), -ln)))
    an = _value(m, 'Spin', fr, [math.radians(angle + spin * (q - a0) / max(a1 - a0, 1)) for q in fr]); an2 = m.math('ADD', an, math.pi / 2); star = m.math('ADD', ray(an, .020, .24), m.math('MULTIPLY', ray(an2, .020, .24), .8)); star = m.math('ADD', star, m.math('MULTIPLY', m.math('ADD', ray(m.math('ADD', an, math.pi / 4), .012, .09), ray(m.math('ADD', an2, math.pi / 4), .012, .09)), .5)); star = m.math('ADD', star, m.math('MULTIPLY', ray(0., .010, .50), .75 * streak))
    core = m.math('ADD', m.math('MULTIPLY', m.math('EXPONENT', m.math('MULTIPLY', r2, -520.)), 3.), m.math('MULTIPLY', m.math('EXPONENT', m.math('MULTIPLY', r, -9.)), .10)); k = m.math('MULTIPLY', m.math('MULTIPLY', m.math('ADD', star, core), win), m.math('MULTIPLY', _value(m, 'Power', fr, e), 7. * power)); k = m.math('MULTIPLY', k, m.math('SUBTRACT', 1., m.node('NewGeometry')['Backfacing']))
    mat = _emissive(m, m.mix(m.math('MULTIPLY', k, .5), [c * d for c, d in zip(color, (.86, .93, 1.12))], color), k); m.mat.diffuse_color = (1, 1, 1, .1); ob = _rays(C.mesh_obj(nm, V, Fc, _coll(coll), mat)); C.bake_vec(ob, 'location', fr, [np.asarray(pf(min(max(q, a0), a1)), float) for q in fr]); C.bake_vec(ob, 'scale', fr, np.repeat(np.maximum(e, 1e-3)[:, None] * size, 3, 1)); C.bake_visible(ob, [fr[0] - 1] + fr + [fr[-1] + 1], [False] + [x > .004 for x in e] + [False]); return ob


def blade_glint(frog, f0, f1, size=1.1, u0=.02, u1=1., ease='io', **kw):
    """The sparkle that runs up the katana from guard to tip between f0 and f1 (s07: 40, 52)."""
    b = _Blade(frog); return glint((f0, f1), lambda f: b(f, A.lerp(u0, u1, A.ramp(f, f0, f1, ease))), size=size, **kw)


def speed_lines(f0, f1, center, dirn, n=60, radius=(2.6, 9.), span=26., length=5., speed=5., alpha=.30, width=.009, color=(1., .96, .90), fade=4, near=(4., 9.), clear=(1.6, 4.), seed=0, name=None, coll=None):
    """Thin 3D streaks of air rushing past along -dirn (dirn = the runner's direction of travel). center, dirn: constants or fn(f). They live in a hollow tube
    radius[0]..radius[1] cm around the runner, `span` long, slide by `speed` cm per frame, and stay subtle: alpha .2-.4. near = camera distances over which they
    fade in; clear = they also fade within clear[0]..clear[1] cm of the sight line from the lens to `center`, so none ever crosses his face."""
    rng = np.random.default_rng(seed + 11); cf, df = _fn(center), _fn(dirn); fr = list(range(int(f0) - 1, int(f1) + 2)); a = rng.uniform(0, 6.283, n); r = np.sqrt(rng.uniform(radius[0] ** 2, radius[1] ** 2, n)); s0 = rng.uniform(0, span, n); L = length * np.exp(rng.normal(-.1, .4, n)); w = width * rng.uniform(.5, 1.5, n) * (.6 + .5 * r / radius[1]); v = speed * rng.uniform(.8, 1.25, n); br = rng.uniform(.35, 1., n); K, S = 7, 3; a_ = np.linspace(0, 1, K); prof = np.sin(np.pi * np.clip(a_ * .98 + .01, 0, 1)) ** .7; Ps, Ds = [], []; U = None
    for f in fr:
        d = A.norm(df(f)); c = np.asarray(cf(f), float); u = np.cross(d, [0, 0, 1.]) if U is None else U - d * (U @ d); U = A.norm(u); W = np.cross(d, U); q = np.mod(s0 - v * (f - f0), span); al = br * smooth(q, 0, 5) * smooth(span - q, 0, 5) * A.ease('io', (f - f0 + 1) / fade) * A.ease('io', (f1 - f + 1) / fade); base = c + (U[None] * np.cos(a)[:, None] + W[None] * np.sin(a)[:, None]) * r[:, None] + d[None] * (q - span / 2)[:, None]; X = base[:, None] + d[None, None] * (L[:, None] * (a_ - .5))[..., None]; Ps.append(_sweep(X, w[:, None] * prof[None], S).reshape(-1, 3)); Ds.append(np.stack([np.repeat(al, K * S), np.tile(np.repeat(a_, S), n), np.zeros(n * K * S)], -1))
    nm = name or f'SPEED_{int(f0)}'; m = C.Mat('fx_' + nm); at = m.node('SeparateXYZ', Vector=m.attr('fx')['Vector']); tp = m.math('SINE', m.math('MULTIPLY', at['Y'], math.pi)); k = m.math('MULTIPLY', m.math('MULTIPLY', at['X'], m.math('POWER', m.math('MAXIMUM', tp, 0.), 1.4)), m.maprange(m.node('CameraData')['View Distance'], near[0], near[1], 0., 1., smooth=True)); g = m.node('NewGeometry'); vd = m.node('CameraData')['View Distance']; cc = np.array([np.asarray(cf(f), float) for f in fr]); ce = m.node('CombineXYZ', X=_value(m, 'CX', fr, cc[:, 0]), Y=_value(m, 'CY', fr, cc[:, 1]), Z=_value(m, 'CZ', fr, cc[:, 2]))[0]
    cam = m.vmath('ADD', g['Position'], m.vmath('SCALE', g['Incoming'], vd)); ab = m.vmath('SUBTRACT', ce, cam); pa = m.vmath('SUBTRACT', g['Position'], cam); h = m.math('DIVIDE', m.vmath('DOT_PRODUCT', pa, ab, out=1), m.vmath('DOT_PRODUCT', ab, ab, out=1)); h = m.math('MINIMUM', m.math('MAXIMUM', h, 0.), 1.2); off = m.vmath('LENGTH', m.vmath('SUBTRACT', pa, m.vmath('SCALE', ab, h)), out=1)
    k = m.math('MULTIPLY', k, m.maprange(off, clear[0], clear[1], 0., 1., smooth=True)); mat = _emissive(m, color, m.math('MULTIPLY', k, alpha)); m.mat.diffuse_color = (1, 1, 1, .15)
    ob = anim_mesh(nm, np.array(Ps), np.array(Ds), _repeat_faces(_grid_faces(K, S, True), n, K * S), mat, fr[0], coll, blur=False); _layers(32); return ob


def embers(f0, f1, n=140, region=((-14, -10, 7), (14, 12, 24)), kind='dust', rise=.5, size=(.008, .024), color=None, gain=1., time=None, seed=0, near=(3., 8.), name=None, coll=None):
    """Drifting motes. kind 'dust': specks lit by the scene, they only show where light crosses them; 'ember': self-glowing sparks of charcoal that breathe and rise. region = box."""
    rng = np.random.default_rng(seed + 31); fr, sec = _seconds(f0, f1, time); ts = np.array(sec, np.float32)[:, None, None]; lo, hi = np.array(region[0], float), np.array(region[1], float); P0 = rng.uniform(size=(n, 3)) * (hi - lo); ph = rng.uniform(0, 6.283, (n, 3)); w1 = rng.uniform(.4, 1.3, (n, 3)); sz = np.exp(rng.uniform(math.log(size[0]), math.log(size[1]), n)); vz = rise * rng.uniform(.4, 1.6, n)
    P = P0[None] + np.stack([.15 * np.ones(n), .08 * np.ones(n), vz], -1)[None] * ts + .55 * np.sin(ts * w1 + ph) + .16 * np.sin(ts * w1 * 3.1 + ph[:, ::-1]); Q = np.mod(P, hi - lo); ed = np.prod(smooth(np.minimum(Q, hi - lo - Q), 0, .8), axis=2); P = Q + lo; tw = .6 + .4 * np.sin(ts[:, :, 0] * rng.uniform(2, 7, n) + ph[:, 0]); V = P[:, :, None] + OCTA_V[None, None] * (sz[None] * (.3 + .7 * ed))[:, :, None, None]; D = np.stack([np.repeat(tw * ed, 6, 1), np.zeros((len(fr), n * 6)), np.zeros((len(fr), n * 6))], -1)
    nm = name or f'MOTES_{kind}_{seed}'; m = C.Mat('fx_' + nm); a = m.node('SeparateXYZ', Vector=m.attr('fx')['Vector']); k = m.math('MULTIPLY', a['X'], m.maprange(m.node('CameraData')['View Distance'], near[0], near[1], 0., 1., smooth=True))
    if kind == 'ember': mat = _emissive(m, color or (1., .30, .03), m.math('MULTIPLY', m.math('POWER', k, 1.5), 9. * gain), add=False); m.mat.diffuse_color = (1, .5, .1, 1)
    else: c = color or (1., .95, .86); lit = _add(m, m.node('BsdfTranslucent', Color=[x * 2.2 * gain for x in c])[0], m.node('BsdfDiffuse', Color=[x * .8 * gain for x in c])[0]); m.surface(m.mixshader(m.math('MULTIPLY', k, .8), m.node('BsdfTransparent')[0], lit)); m.mat.diffuse_color = (1, .95, .85, .5); mat = m.mat
    return anim_mesh(nm, V.reshape(len(fr), -1, 3), D, np.concatenate([OCTA_F + 6 * i for i in range(n)]), mat, fr[0], coll, blur=False)


def god_rays(src, aim, f0=0, f1=240, strength=1., color=(1., .56, .16), angle=13., length=60., n=6, streaks=9., drift=.10, seed=0, name=None, coll=None):
    """Shafts of light fanning from src towards aim through hazy air: planes through the axis, faded when edge-on, streaked and slowly drifting. Additive, cheap, any camera angle except straight down the axis."""
    rng = np.random.default_rng(seed + 5); src, aim = np.asarray(src, float), np.asarray(aim, float); d = A.norm(aim - src); e = A.norm(np.cross(d, [.21, .33, .92])); k = np.cross(d, e); t = math.tan(math.radians(angle)); Vs, uv, ids = [], [], []; fr = [int(f0) - 1, int(f1) + 1]; rows = 7
    for i in range(n):
        ph = math.pi * (i + rng.uniform(-.25, .25)) / n; s = e * math.cos(ph) + k * math.sin(ph)
        for j in range(rows):
            l = length * (j / (rows - 1)); 
            for q in (-1., 1.): Vs.append(src + d * l + s * q * (l * t + .02)); uv.append((q, l / length)); ids.append(i * 5.3)
    m = C.Mat('fx_godrays'); u = m.attr('ray')['Vector']; s = m.node('SeparateXYZ', Vector=u); T = _value(m, 'Time', fr, [x / 24. for x in fr]); g = m.node('NewGeometry'); fc = m.math('ABSOLUTE', m.vmath('DOT_PRODUCT', g['Incoming'], g['Normal'], out=1)); ac = m.math('DIVIDE', s['X'], m.math('MAXIMUM', s['Y'], .001)); v = m.node('CombineXYZ', X=m.math('MULTIPLY', ac, streaks * .5), Y=m.math('ADD', s['Z'], m.math('MULTIPLY', T, drift)), Z=m.math('MULTIPLY', s['Y'], .6)); no = m.maprange(m.node('TexNoise', dict(noise_dimensions='3D', normalize=True), Vector=v[0], Scale=1., Detail=2.)['Fac'], .42, .68, .04, 1., smooth=True)
    kx = m.math('MULTIPLY', no, m.math('POWER', m.math('MAXIMUM', m.math('SUBTRACT', 1., m.math('MULTIPLY', ac, ac)), 0.), 2.)); kx = m.math('MULTIPLY', kx, m.math('MULTIPLY', m.maprange(s['Y'], .02, .16, 0., 1., smooth=True), m.math('POWER', m.math('SUBTRACT', 1., m.math('MINIMUM', s['Y'], 1.)), 1.6))); kx = m.math('MULTIPLY', kx, m.maprange(fc, .12, .7, 0., 1., smooth=True)); mat = _emissive(m, color, m.math('MULTIPLY', kx, .55 * strength / n * 4)); m.mat.diffuse_color = (1, .8, .5, 0)
    q = np.array([(2 * (i * rows + j), 2 * (i * rows + j) + 1, 2 * (i * rows + j) + 3, 2 * (i * rows + j) + 2) for i in range(n) for j in range(rows - 1)]); uv = np.array(uv); at = np.stack([uv[:, 0] * uv[:, 1], uv[:, 1], ids], -1); _layers(40); return _rays(C.mesh_obj(name or 'GOD_RAYS', np.array(Vs), q, _coll(coll), mat, smooth=False, attrs=dict(ray=at)))


def back_haze(src, f0, f1, frog=None, strength=1., color=(1., .115, .016), radius=0., streaks=3.4, drift=.05, falloff=.020, phase=.72, near=(3., 9.), seed=0, name=None, coll=None):
    """Hazy air in front of a lamp that stands BEHIND the subject: beams fan out of the lamp and his body cuts a moving shadow through them. For shots that look into the light
    (s16 against the red moon); god_rays() is for shafts seen from the side. src: point, fn(f), or an object of unit radius such as RED_MOON: then place and size are read from it at
    render time, so it may be hung later (stage.apply). radius: size of a visible lamp disc in cm, its face stays clean.
    frog: FrogRig: head and body cast the shadow. Two cards only (behind him, in front of him): each adds up the light along the view ray inside the shader."""
    ob = src if isinstance(src, bpy.types.Object) else None; fr = list(range(int(f0) - 1, int(f1) + 2)); s3 = None if ob else np.array([np.asarray(_fn(src)(f), float) for f in fr]); nm = name or 'BACK_HAZE'; rng = np.random.default_rng(seed + 9); ph0 = rng.uniform(0, 40)
    if frog is not None and frog.out is not None: g = lambda f: int(min(max(f, frog.f0), frog.f0 + len(frog.out['M']) - 1)); B = [(np.array([frog.world(b, g(f), p) for f in fr]), r) for b, p, r in (('head', (0, -.10, 2.55), 1.15), ('chest', (0, 0, 1.15), .86))]; c3 = B[1][0]
    else: B, c3 = [], np.repeat([[0., 0., 11.]], len(fr), 0)
    lens = _where(bpy.context.scene.camera) if ob and bpy.context.scene.camera else None; to = np.array([np.asarray(_fn(lens)(f), float) for f in fr]) - c3 if lens is not None else c3 - (s3 if ob is None else np.array(ob.location)); d = A.norm(np.array([1, 1, 0]) * to.mean(0)); ex = np.cross(d, [0, 0, 1.]); w = 90.          # d = lamp -> him -> lens
    def card(tag, off, steps):
        m = C.Mat(f'fx_{nm}{tag}'); T = _value(m, 'Time', fr, [f / 24. for f in fr]); vec = lambda k, X: m.node('CombineXYZ', X=_value(m, k + 'x', fr, X[:, 0]), Y=_value(m, k + 'y', fr, X[:, 1]), Z=_value(m, k + 'z', fr, X[:, 2]))[0]; dot = lambda a, b: m.vmath('DOT_PRODUCT', a, b, out=1); mul = lambda *q: q[0] if len(q) == 1 else m.math('MULTIPLY', q[0], mul(*q[1:]))
        ge = m.node('NewGeometry'); vd = m.node('CameraData')['View Distance']; cam = m.vmath('ADD', ge['Position'], m.vmath('SCALE', ge['Incoming'], vd)); V = m.vmath('SCALE', ge['Incoming'], -1.); S_ = vec('S', s3) if ob is None else m.node('CombineXYZ', X=_follows(m, 'Sx', ob, 'LOC_X'), Y=_follows(m, 'Sy', ob, 'LOC_Y'), Z=_follows(m, 'Sz', ob, 'LOC_Z'))[0]; Bv = [vec(f'B{i}', X) for i, (X, _) in enumerate(B)]; Df = m.vmath('LENGTH', m.vmath('SUBTRACT', vec('F', c3), cam), out=1)
        # every point of a view ray has the same bearing around the lens-lamp axis, so the streaks are read once per pixel
        ax = m.vmath('NORMALIZE', m.vmath('SUBTRACT', cam, S_)); u = m.vmath('NORMALIZE', m.vmath('CROSS_PRODUCT', ax, (0, 0, 1))); v = m.vmath('CROSS_PRODUCT', u, ax); x, y = dot(V, u), dot(V, v); rad = m.math('SQRT', m.math('ADD', m.math('ADD', mul(x, x), mul(y, y)), 1e-6)); q = m.math('DIVIDE', streaks, rad)
        def lay(k, sp, a, b): return m.maprange(m.node('TexNoise', dict(noise_dimensions='3D', normalize=True), Vector=m.node('CombineXYZ', X=mul(x, q, k), Y=mul(y, q, k), Z=m.math('ADD', m.math('MULTIPLY', rad, .9), m.math('ADD', m.math('MULTIPLY', T, drift * sp), ph0)))[0], Scale=1., Detail=1., Roughness=.55)['Fac'], a, b, 0., 1., smooth=True)
        beam = m.math('ADD', .24, mul(lay(.42, .7, .44, .66), m.math('ADD', .25, mul(lay(1.15, 1., .36, .72), m.math('ADD', .45, mul(lay(3.1, 1.7, .32, .72), .55)))))); tot = 0.          # uneven on purpose: a few soft shafts, never a regular fan (a red disc with even rays reads as a flag)
        for s, wt in steps:                                                             # s = depth along the view ray, 1 = where he is
            P = m.vmath('ADD', cam, m.vmath('SCALE', V, m.math('MULTIPLY', Df, s))); L = m.vmath('SUBTRACT', S_, P); ld = m.vmath('LENGTH', L, out=1); tl = m.vmath('NORMALIZE', L); k = mul(m.math('EXPONENT', m.math('MULTIPLY', ld, -falloff)), _phase(m, V, tl, phase, .02), wt)
            for bv, (_, r) in zip(Bv, B): e_ = m.vmath('SUBTRACT', bv, P); al = dot(e_, tl); off_ = m.vmath('LENGTH', m.vmath('SUBTRACT', e_, m.vmath('SCALE', tl, al)), out=1); k = mul(k, m.math('SUBTRACT', 1., mul(m.math('SUBTRACT', 1., m.maprange(off_, r * .7, r * 1.55, 0., 1., smooth=True)), m.maprange(al, -.4, .9, 0., .93, smooth=True))))
            tot = m.math('ADD', tot, k)
        k = mul(tot, beam)
        if radius > 0 or ob is not None: tv = m.vmath('SUBTRACT', S_, cam); k = mul(k, m.maprange(m.math('DIVIDE', m.vmath('LENGTH', m.vmath('SUBTRACT', tv, m.vmath('SCALE', V, dot(tv, V))), out=1), radius if ob is None else m.math('MAXIMUM', _follows(m, 'R', ob, 'SCALE_X'), .01)), .80, 1.10, .18, 1., smooth=True))
        k = mul(k, m.maprange(vd, near[0], near[1], 0., 1., smooth=True)); mat = _emissive(m, m.mix(mul(k, 2.), color, tuple(min(1., c * 1.7 + .01) for c in color)), mul(k, 2.2 * strength)); m.mat.diffuse_color = (1, .5, .3, 0)
        o = _rays(C.mesh_obj(nm + tag, np.array([d * off + ex * a * w + np.array([0, 0, b * w]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), [(0, 1, 2, 3)], _coll(coll), mat, smooth=False)); C.bake_vec(o, 'location', fr, c3); return o
    _layers(40); o = card('', -2.4, [(1.18, .20), (1.5, .24), (1.95, .22), (2.5, .16)]); card('_front', 4.2, [(.55, .10), (.82, .11)]); return o


# ======================================================================================================================
# 7. the deep: everything under the broth (s15)
# ======================================================================================================================
# No volume. The golden murk is an exact homogeneous fog written into the shaders (camera distance -> in-scattered colour), and the light shafts are the
# caustic pattern of the surface projected along the light onto a stack of additive slices, so shafts, surface glitter and the ripples of light on the frog all agree.
DEEP = dict(sun=(2.5, 25., 20.), surface=7.6, fog=.032, glow=(1.6, 30., 9.5), top=(.108, .035, .0026), mid=(.022, .0062, .0005), low=(.0020, .00050, .00005), halo=(1.0, .42, .017), haze=1.12, shafts=1.3, caustic=.36, phase=.65, dapple=.75)


def _murk(m, d, w, gain=1.):
    """Colour of endless broth in direction d (unit vector away from the eye): black-brown below, amber ahead, a gold heart high in the middle."""
    gd = A.norm(w['glow']); z = m.node('SeparateXYZ', Vector=d)['Z']; lo, mi, to = (np.array(w[k]) for k in ('low', 'mid', 'top'))
    col = m.ramp(m.maprange(z, -.45, .85), [(0., tuple(lo * .3)), (.24, tuple(lo)), (.36, tuple(lo * .5 + mi * .30)), (.50, tuple(mi)), (.70, tuple(mi * .5 + to * .5)), (1., tuple(to))])
    c = m.math('SUBTRACT', m.vmath('DOT_PRODUCT', d, tuple(gd), out=1), 1.); h = np.array(w['halo']); g = lambda k, a, tint: m.vmath('SCALE', tuple(h * tint), m.math('MULTIPLY', m.math('EXPONENT', m.math('MULTIPLY', c, k)), a * w['haze']))
    v = m.vmath('ADD', col, m.vmath('ADD', g(13., .20, (1, .76, .7)), g(60., .75, (1, 1.05, 1.6)))); return m.vmath('SCALE', v, gain) if gain != 1. else v


def _caustic(m, P, T, w):
    """Light arriving at world point P through the rippling surface: a network of bright filaments that crawls and flickers. ~0 dark .. 1 on a filament."""
    S = np.array(w['sun'], float); d = m.vmath('SUBTRACT', P, tuple(S)); k = m.math('DIVIDE', w['surface'] - S[2], m.node('SeparateXYZ', Vector=d)['Z']); Q = m.vmath('ADD', m.vmath('SCALE', d, k), tuple(S)); q = m.node('SeparateXYZ', Vector=Q)
    def nz(fq, sp, dt, ds): v = m.node('CombineXYZ', X=m.math('MULTIPLY', q['X'], fq), Y=m.math('MULTIPLY', q['Y'], fq * .8), Z=m.math('MULTIPLY', T, sp)); return m.node('TexNoise', dict(noise_dimensions='3D', normalize=True), Vector=v[0], Scale=1., Detail=dt, Roughness=.42, Distortion=ds)['Fac']
    a = m.math('SUBTRACT', 1., m.math('MULTIPLY', m.math('ABSOLUTE', m.math('SUBTRACT', nz(w['caustic'] * 2.7, .22, 1., .7), .5)), 6.5)); a = m.math('POWER', m.math('MAXIMUM', a, 0.), 2.2); b = m.maprange(nz(w['caustic'], .14, 1., 0.), .48, .64, 0., 1., smooth=True)
    return m.math('MULTIPLY', m.math('ADD', b, .03), m.math('ADD', .26, a))                             # broad beams with bright filaments inside


def _net(m, Q, T, f):
    """Crisp caustic network on the surface plane (cells ~1/f cm): bright threads that merge, split and drift. 0..~1.6"""
    q = m.node('SeparateXYZ', Vector=Q); wp = m.node('TexNoise', dict(noise_dimensions='3D', normalize=True), Vector=m.node('CombineXYZ', X=m.math('MULTIPLY', q['X'], f * .8), Y=m.math('MULTIPLY', q['Y'], f * .8), Z=m.math('MULTIPLY', T, .25))[0], Scale=1., Detail=1., Roughness=.5)['Color']; w = m.node('SeparateXYZ', Vector=m.vmath('SCALE', m.vmath('SUBTRACT', wp, (.5, .5, .5)), 1.9))
    def lay(k, ox, sp, sharp): v = m.node('CombineXYZ', X=m.math('ADD', m.math('ADD', m.math('MULTIPLY', q['X'], f * k), w['X']), ox), Y=m.math('ADD', m.math('MULTIPLY', q['Y'], f * k * .85), w['Y']), Z=m.math('ADD', m.math('MULTIPLY', T, sp), ox)); d = m.node('TexVoronoi', dict(voronoi_dimensions='3D', feature='DISTANCE_TO_EDGE'), Vector=v[0], Scale=1., Randomness=1.)['Distance']; return m.math('EXPONENT', m.math('MULTIPLY', d, -sharp))
    a, b = lay(1., 0., .34, 11.), lay(1.7, 7.3, .46, 9.); return m.math('ADD', m.math('MULTIPLY', a, m.math('ADD', .55, m.math('MULTIPLY', b, .9))), m.math('MULTIPLY', b, .16))


def _phase(m, V, L, g, floor=.10):
    """Forward scattering, 1 looking straight into the light: this is what gives the murk its radiant heart and its dark aisles."""
    c = m.vmath('DOT_PRODUCT', V, L, out=1); q = m.math('POWER', m.math('DIVIDE', (1 - g) ** 2, m.math('SUBTRACT', 1 + g * g, m.math('MULTIPLY', c, 2 * g))), 1.5); return m.math('ADD', floor, m.math('MULTIPLY', q, 1 - floor))


class _LightMat(C.Mat):
    """The Mat DSL on a light's node tree."""
    def __init__(s, light):
        light.use_nodes = True; s.mat, s.nt = light, light.node_tree; s.nt.nodes.clear(); s.out = s.nt.nodes.new('ShaderNodeOutputLight')


def _fogged(m, shader, w, gain=1.):
    """Mix a closure towards the murk with camera distance; only what the camera sees, so bounce light stays clean."""
    d = m.vmath('SCALE', m.node('NewGeometry')['Incoming'], -1.); f = m.math('SUBTRACT', 1., m.math('EXPONENT', m.math('MULTIPLY', m.node('CameraData')['View Distance'], -w['fog'] * gain))); f = m.math('MULTIPLY', f, m.node('LightPath')['Is Camera Ray'])
    return m.mixshader(f, shader, m.node('Emission', Color=_murk(m, d, w), Strength=1.)[0])


def submerge(objs, w=None, gain=1.):
    """Give existing materials the under-broth fog (frog, katana, anything). objs: collection, object or list. Call after deep_world()."""
    w = w or DEEP; objs = list(objs.all_objects) if isinstance(objs, bpy.types.Collection) else (objs if isinstance(objs, (list, tuple)) else [objs]); done = set()
    for o in objs:
        for sl in getattr(o, 'material_slots', ()):
            mt = sl.material
            if mt is None or mt.name in done or mt.get('submerged'): continue
            done.add(mt.name); nt = mt.node_tree; out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
            if out is None or not out.inputs['Surface'].links: continue
            m = C.Mat.__new__(C.Mat); m.mat, m.nt, m.out = mt, nt, out; src = out.inputs['Surface'].links[0].from_socket; m.surface(_fogged(m, src, w, gain)); mt['submerged'] = 1
    return len(done)


def _sweep(P, r, sides=8, squash=1.):
    """Tubes along many animated paths at once. P (..., K, 3), r (..., K) -> verts (..., K*sides, 3)."""
    P = np.asarray(P, np.float32); T = np.gradient(P, axis=-2); T /= np.linalg.norm(T, axis=-1, keepdims=True) + 1e-9; ref = np.array([.31, .95, .05], np.float32); U = np.cross(T, ref); U /= np.linalg.norm(U, axis=-1, keepdims=True) + 1e-9; W = np.cross(T, U); a = np.linspace(0, 2 * np.pi, sides, endpoint=False, dtype=np.float32)
    r = np.asarray(r, np.float32)[..., None, None]; V = P[..., None, :] + (U[..., None, :] * np.cos(a)[:, None] + W[..., None, :] * np.sin(a)[:, None] * squash) * r; return V.reshape(*V.shape[:-3], -1, 3)


def _bake(ob, V, f0, tag, step=1):
    """Per-frame vertices; step > 1 = one cached pose every `step` frames, interpolated (slow motion only)."""
    m = ob.modifiers.new('Cache', 'MESH_CACHE'); m.cache_format = 'PC2'; m.filepath = _pc2(V, tag); m.frame_start = f0; m.frame_scale = 1. / step; m.interpolation = 'LINEAR'; return ob


def _seconds(f0, f1, tf=None):
    fr = list(range(int(f0) - 1, int(f1) + 2)); return fr, [(tf(f) if tf else f) / 24. for f in fr]


def deep_world(S=None, f0=None, f1=None, frog=None, seed=3, time=None, lights=True, coll=None, slices=11, kelp=1., motes=900, rings=9, bubbles_n=26, **over):
    """The whole under-broth cathedral. S: Shot context (frames, frog are taken from it) or None/collection with explicit f0, f1.
    World is centred on (0,0), the frog hangs around z -3..5, the camera looks roughly +Y towards the glow. over: any key of DEEP (sun, surface, fog, colours).
    Returns the settings dict (pass it to submerge / bubbles)."""
    w = {**DEEP, **over}
    if hasattr(S, 'f0'): f0, f1, frog = S.f0 if f0 is None else f0, S.f1 if f1 is None else f1, frog or S._frog; time = time or None
    co = _coll(coll if coll is not None else (S if isinstance(S, bpy.types.Collection) else None), 'DEEP'); rng = np.random.default_rng(seed); fr, sec = _seconds(f0, f1, time); F = len(fr); ts = np.array(sec, np.float32); sun, zs = np.array(w['sun'], float), w['surface']
    # -- endless murk ------------------------------------------------------------------------------------------------------
    m = C.Mat('deep_murk', 'world'); d = m.node('TexCoord')['Generated']; b = m.nt.nodes.new('ShaderNodeBackground'); m.nt.links.new(_murk(m, d, w), b.inputs[0]); m.set(b, 1, m.math('ADD', .55, m.math('MULTIPLY', m.node('LightPath')['Is Camera Ray'], .45))); m.surface(b.outputs[0]); bpy.context.scene.world = m.mat
    # -- the surface from below: Snell's window, broken up by ripples ------------------------------------------------------
    m = C.Mat('deep_surface'); T = _value(m, 'Time', fr, sec); g = m.node('NewGeometry'); P = g['Position']; I = m.vmath('SCALE', g['Incoming'], -1.); q = m.node('SeparateXYZ', Vector=P)
    def slope(fq, sp, amp): v = m.node('CombineXYZ', X=m.math('MULTIPLY', q['X'], fq), Y=m.math('MULTIPLY', q['Y'], fq * .8), Z=m.math('MULTIPLY', T, sp)); n = m.node('TexNoise', dict(noise_dimensions='3D', normalize=True), Vector=v[0], Scale=1., Detail=1., Roughness=.4)['Color']; return m.vmath('SCALE', m.vmath('SUBTRACT', n, (.5, .5, .5)), amp)
    sl = m.node('SeparateXYZ', Vector=m.vmath('ADD', m.vmath('ADD', slope(.34, .30, 2.0), slope(1.25, .65, 1.3)), slope(3.3, 1.15, 1.0))); N = m.vmath('NORMALIZE', m.node('CombineXYZ', X=sl['X'], Y=sl['Y'], Z=-1.)[0]); rf = m.node('VectorMath', dict(operation='REFRACT')); m.set(rf.n, 0, I); m.set(rf.n, 1, N); m.set(rf.n, 'Scale', 1.33); R = rf[0]; ln = m.vmath('LENGTH', R, out=1)
    L = m.vmath('NORMALIZE', m.vmath('SUBTRACT', tuple(sun), P)); c = m.math('SUBTRACT', m.vmath('DOT_PRODUCT', R, L, out=1), 1.); glow = m.math('ADD', m.math('ADD', m.math('MULTIPLY', m.math('EXPONENT', m.math('MULTIPLY', c, 16.)), 3.2), m.math('MULTIPLY', m.math('EXPONENT', m.math('MULTIPLY', c, 80.)), 9.)), m.math('ADD', m.math('MULTIPLY', m.math('EXPONENT', m.math('MULTIPLY', c, 3.)), .42), .03)); sky = m.vmath('SCALE', tuple(np.array(w['halo'])), glow)
    ci = m.vmath('DOT_PRODUCT', I, N, out=1); kk = m.math('SUBTRACT', 1., m.math('MULTIPLY', 1.77, m.math('SUBTRACT', 1., m.math('MULTIPLY', ci, ci)))); tir = m.vmath('SCALE', _murk(m, m.vmath('REFLECT', I, N), w), .7); col = m.mix(m.maprange(kk, 0., .42, 0., 1., smooth=True), tir, sky); m.surface(_fogged(m, m.node('Emission', Color=col, Strength=1.)[0], w, .8)); m.mat.diffuse_color = (.9, .6, .2, .15)
    V, Fc, _ = C.revolve([(r, zs) for r in (.001, 6, 16, 40, 90, 170)], 48); o = _rays(C.mesh_obj('DEEP_surface', V, Fc, co, m.mat))
    # -- shafts: caustics projected along the light onto additive slices ---------------------------------------------------
    m = C.Mat('deep_shafts'); T = _value(m, 'Time', fr, sec); P = m.node('NewGeometry')['Position']; q = m.node('SeparateXYZ', Vector=P); ca = _caustic(m, P, T, w); dep = m.math('SUBTRACT', zs, q['Z']); fade = m.math('EXPONENT', m.math('MULTIPLY', dep, -.115)); dist = m.node('CameraData')['View Distance']
    k = m.math('MULTIPLY', m.math('MULTIPLY', ca, fade), m.math('EXPONENT', m.math('MULTIPLY', dist, -w['fog'] * 1.5))); Vd = m.vmath('SCALE', m.node('NewGeometry')['Incoming'], -1.); k = m.math('MULTIPLY', k, _phase(m, Vd, m.vmath('NORMALIZE', m.vmath('SUBTRACT', tuple(sun), P)), w['phase'])); k = m.math('MULTIPLY', k, m.maprange(dep, 0., 1.6, 0., 1., smooth=True)); k = m.math('MULTIPLY', k, m.maprange(dist, 3., 16., 0., 1., smooth=True))
    if frog is not None and frog.out is not None:                                                                       # his shadow falls through the light
        c3 = np.array([frog.world('chest', min(max(f, frog.f0), frog.f0 + len(frog.out['M']) - 1), (0, 0, 1.7)) for f in fr]); cv = m.node('CombineXYZ', X=_value(m, 'FX', fr, c3[:, 0]), Y=_value(m, 'FY', fr, c3[:, 1]), Z=_value(m, 'FZ', fr, c3[:, 2])); dl = m.vmath('NORMALIZE', m.vmath('SUBTRACT', tuple(sun), P)); e = m.vmath('SUBTRACT', cv[0], P); al = m.vmath('DOT_PRODUCT', e, dl, out=1); off = m.vmath('LENGTH', m.vmath('SUBTRACT', e, m.vmath('SCALE', dl, al)), out=1)
        k = m.math('MULTIPLY', k, m.math('SUBTRACT', 1., m.math('MULTIPLY', m.math('SUBTRACT', 1., m.maprange(off, .7, 1.9, 0., 1., smooth=True)), m.maprange(al, -.5, 1., 0., .85))))
    m.surface(_add(m, m.node('Emission', Color=m.mix(m.math('MULTIPLY', k, 3.), (1., .30, .012), (1., .47, .034)), Strength=m.math('MULTIPLY', k, 22. * w['shafts'] / slices))[0], m.node('BsdfTransparent')[0])); m.mat.diffuse_color = (1, .7, .3, 0)
    ys = np.concatenate([[4.6, 7.4], np.linspace(10.6, sun[1] - 1.5, slices - 2)]); lam = (sun[2] + 40.) / (sun[2] - zs); quads = np.concatenate([np.array([(x, y, zs) if t else tuple(sun + (np.array([x, y, zs]) - sun) * lam) for x, t in ((-70, 0), (70, 0), (70, 1), (-70, 1))], float) for y in ys])   # every slice holds whole rays: long clean beams that meet at the lantern
    _rays(C.mesh_obj('DEEP_shafts', quads, np.arange(4 * len(ys)).reshape(-1, 4), co, m.mat, smooth=False)); _layers(56)
    w.update(coll=co, frames=(f0, f1), seed=seed)
    # -- light: one spot through the same ripples, so shafts and ripples on his skin match ---------------------------------
    if lights:
        l = bpy.data.lights.new('deep_sun', 'SPOT'); l.energy = 190000; l.color = (1, .77, .41); l.spot_size = math.radians(80); l.spot_blend = .6; l.shadow_soft_size = .9; o = C.link(bpy.data.objects.new('deep_sun', l), co); o.matrix_world = Matrix(C.look_at(sun, (0, 0, 0)).tolist())
        m = _LightMat(l); T = _value(m, 'Time', fr, sec); I = m.node('NewGeometry')['Incoming']; Q = m.vmath('ADD', tuple(sun), m.vmath('SCALE', I, 20.)); m.surface(m.node('Emission', Color=(1, 1, 1), Strength=m.math('ADD', .45, m.math('MULTIPLY', _caustic(m, Q, T, w), 2.6)))[0])
        if w['dapple'] > 0:                                                                                              # a second sun from the front: the ripple network crawls over his face and the noodles
            q0 = np.array([-5., -15., 23.]); l = bpy.data.lights.new('deep_dapple', 'SPOT'); l.energy = 62000 * w['dapple']; l.color = (1, .75, .36); l.spot_size = math.radians(75); l.spot_blend = .8; l.shadow_soft_size = .05; o = C.link(bpy.data.objects.new('deep_dapple', l), co); o.matrix_world = Matrix(C.look_at(q0, (0, 3, 0)).tolist())
            m = _LightMat(l); T = _value(m, 'Time', fr, sec); I = m.node('NewGeometry')['Incoming']; Q = m.vmath('ADD', tuple(q0), m.vmath('SCALE', I, m.math('DIVIDE', zs - q0[2], m.node('SeparateXYZ', Vector=I)['Z']))); m.surface(m.node('Emission', Color=(1, 1, 1), Strength=m.math('ADD', .10, m.math('MULTIPLY', _net(m, Q, T, 1.15), 2.3)))[0])
        for n, p, e, c, z in (('deep_fill', (-8, -12, 5), 520, (1, .66, .34), 7), ('deep_rim', (-15, 6, 5), 1500, (.50, .82, .90), 6)):
            l = bpy.data.lights.new(n, 'AREA'); l.energy = e; l.color = c; l.size = z; C.link(bpy.data.objects.new(n, l), co).matrix_world = Matrix(C.look_at(p, (0, 0, 1)).tolist())
    # -- noodles like kelp: pillars left and right of a nave -------------------------------------------------------------------
    K = 104; st = 3; tk = np.interp(np.arange(0, F + st, st), np.arange(F), ts, right=None).astype(np.float32); tk[-1] = max(tk[-1], ts[-1]); paths, rad = [], []
    def strand(x, y, lean, r, z0=-13., top=None, ph0=None):
        top = zs - .25 if top is None else top; sp = np.linspace(0, 1, K); L = top - z0; z = sp * L; ph = rng.uniform(0, 6.283, 12); ph[:4] = ph0 + rng.normal(size=4) * .45 if ph0 is not None else ph[:4]; th = math.radians(rng.uniform(20, 150) if rng.uniform() < .7 else 8) * smooth(sp, rng.uniform(.38, .70), 1.06) ** 1.2; az = rng.uniform(0, 6.283); X = np.cumsum(np.stack([np.sin(th) * math.cos(az), np.sin(th) * math.sin(az), np.cos(th)], -1), 0) * L / (K - 1) + [x, y, z0]; X[:, :2] += np.outer(sp ** 1.5, lean); X[:, 0] = x + (np.abs(X[:, 0] - x) * math.copysign(1, x) if y < 4 else X[:, 0] - x); cr = .5 + .5 * np.sin(z * .55 + ph[8]) * np.sin(z * .23 + ph[9])
        for j, (lam, am) in enumerate(((10.5, .55), (5.4, .20), (2.9, .095), (1.75, .058))): lam *= rng.uniform(.9, 1.12) if j < 2 else rng.uniform(.8, 1.25); g = am * (1. if j < 2 else .35 + 1.1 * cr); X[:, 0] += g * np.sin(z * 6.283 / lam + ph[2 * j]); X[:, 1] += g * np.sin(z * 6.283 / (lam * 1.09) + ph[2 * j + 1])
        amp = (sp ** 1.2)[None]; w1, w2 = 6.283 / rng.uniform(5.4, 7.2), 6.283 / rng.uniform(3.0, 4.2); tt = tk[:, None]; dx = amp * (1.25 * np.sin(w1 * tt - sp * 3.0 + x * .16 + y * .1) + .36 * np.sin(w2 * tt - sp * 6.5 + ph[10])); dy = amp * (.75 * np.sin(w1 * .83 * tt - sp * 2.6 + y * .2 + 1.3) + .25 * np.sin(w2 * tt - sp * 5.7 + ph[11])); Q = np.repeat(X[None], len(tk), 0); Q[..., 0] += dx; Q[..., 1] += dy; Q[..., 2] -= .05 * (dx ** 2 + dy ** 2); add(Q, r)
    def add(Q, r): Q[:, -1] = Q[:, -2] + (Q[:, -1] - Q[:, -2]) * .30; Q[:, 0] = Q[:, 1] + (Q[:, 0] - Q[:, 1]) * .30; e = np.full(K, r, float); e[[0, -1]] *= .42; e[[1, -2]] *= .93; paths.append(Q); rad.append(e)
    def garland(a, b, sag, r=.12):                                                                                        # a long noodle hanging across the nave like a vault rib
        sp = np.linspace(0, 1, K); a, b = np.array(a, float), np.array(b, float); X = a + (b - a) * sp[:, None]; X[:, 2] -= sag * np.sin(np.pi * sp) ** 1.3; ph = rng.uniform(0, 6.283, 9); Ls = np.linalg.norm(b - a); tt = tk[:, None]
        for q, am in ((3.3, .20), (2.0, .12), (1.3, .05)): X[:, 2] += am * np.sin(sp * Ls * 6.283 / q + ph[int(q)]); X[:, 1] += am * 1.2 * np.sin(sp * Ls * 6.283 / (q * 1.13) + ph[int(q) + 3])
        Q = np.repeat(X[None], len(tk), 0); e = np.sin(np.pi * sp)[None]; Q[..., 0] += .5 * np.sin(tt * .9 + a[1] * .2 - sp * 2); Q[..., 1] += e * .9 * np.sin(tt * .8 + a[1] * .3 - sp * 2.5); Q[..., 2] += e * .40 * np.sin(tt * .7 + a[1] * .5 - sp * 3.1); add(Q, r)
    def clump(x, y, n, spread, r=.125, **k):                                                                              # strands of one clump bend together
        p0, l0 = rng.uniform(0, 6.283, 4), rng.normal(size=2) * .9
        for _ in range(max(1, int(round(n * kelp)))): strand(x + rng.normal() * spread, y + rng.normal() * spread, l0 + rng.normal(size=2) * .5, ph0=p0, r=r * rng.uniform(.85, 1.15), top=zs - .3 - abs(rng.normal()) * 3.2, **k)
    for x, y, n, sp in ((-7.0, 5.5, 5, .55), (-4.9, 11., 5, .6), (6.9, 4.4, 5, .55), (5.9, 10.5, 5, .6), (-12.5, 9., 7, 1.1), (12.6, 9.5, 7, 1.1), (-9., 19., 7, 1.2), (9.8, 18., 7, 1.2), (-4.2, 27., 5, .9), (5.6, 28., 5, .9), (-18., 22., 7, 1.7), (18., 24., 7, 1.7), (-11.5, 34., 6, 1.6), (12., 35., 6, 1.6)): clump(x, y, n, sp)
    clump(-4.6, -5.4, 2, .22, .12); clump(4.7, -4.6, 2, .25, .12)
    for y, x0, x1, sag in ((11., -10.5, 7.5, 1.1), (12.5, -6., 12., 1.6), (20., -12., 12., 1.5), (30., -14., 15., 1.8)) if kelp > 0 else (): garland((x0, y, zs + .1), (x1, y + rng.uniform(-2, 2), zs + .2), sag)
    if paths:
        Pn = np.stack(paths, 1); V = _sweep(Pn, np.stack(rad)[None], 6, .80); n = V.shape[1]; m = C.Mat('deep_noodle'); ge = m.node('NewGeometry'); fc = m.math('ABSOLUTE', m.vmath('DOT_PRODUCT', ge['Incoming'], ge['Normal'], out=1)); tone = m.maprange(m.node('TexNoise', Vector=ge['Position'], Scale=.45, Detail=1.)['Fac'], .35, .65)
        cc = m.mix(tone, (.90, .72, .30), (.96, .84, .46)); base = m.mixshader(.66, m.node('BsdfDiffuse', Color=cc)[0], m.node('BsdfTranslucent', Color=m.mix(tone, (1.0, .74, .20), (1., .86, .36)))[0]); gl = m.node('BsdfGlossy', Color=(1, .90, .7), Roughness=.16); base = m.mixshader(m.math('ADD', .04, m.math('MULTIPLY', m.math('POWER', m.math('SUBTRACT', 1., fc), 4.), .5)), base, gl[0]); m.surface(_fogged(m, base, w)); m.mat.diffuse_color = (.9, .7, .3, 1)
        o = C.mesh_obj('DEEP_noodles', V[0].reshape(-1, 3), _repeat_faces(_grid_faces(K, 6, True), n, K * 6), co, m.mat); _bake(o, V.reshape(len(tk), -1, 3), fr[0], 'deep_noodles', st); o.visible_diffuse = False
    # -- scallion rings turning over as they sink ------------------------------------------------------------------------------
    if rings:
        m = C.Mat('deep_scallion'); at = m.attr('leaf')['Fac']; ge = m.node('NewGeometry'); cc = m.ramp(at, [(0., (.80, .84, .42)), (.45, (.50, .72, .16)), (.8, (.15, .44, .045)), (1., (.06, .27, .025))]); fib = m.maprange(m.node('TexNoise', Vector=m.coord('Object'), Scale=9., Detail=2.)['Fac'], .3, .7, .82, 1.1); cc = m.vmath('SCALE', cc, fib)
        m.surface(_fogged(m, m.mixshader(.58, m.bsdf(False, **{'Base Color': cc, 'Roughness': .2, 'Coat Weight': .5, 'Coat Roughness': .08}), m.node('BsdfTranslucent', Color=m.vmath('SCALE', cc, 1.5))[0]), w)); m.mat.diffuse_color = (.3, .6, .1, 1)
        spots = [(-3.1, -5.2, 3.9, .36), (3.5, 2.2, 4.4, .52), (-4.0, 3.2, .4, .58), (2.4, 7.5, 6.4, .62), (6.4, 1.4, -1.4, .50), (-7.6, 8., 4.6, .62), (-1.8, 13., 2.4, .7), (9.5, 14., 3.2, .75), (3.7, -6.0, -3.2, .34)][:rings]
        for i, (x, y, z, r) in enumerate(spots):
            VF, leaf = [], []
            for j, (rr, wl, gr) in enumerate(((1., .070, 1.), (.80, .055, .62), (.60, .045, .30), (.36, .05, .05)) if i % 3 != 1 else ((1., .080, 1.), (.76, .06, .45))):       # nested leaves
                nn = 48; a = np.linspace(0, 6.283, nn, endpoint=False); R1 = r * rr * (1 + .06 * np.sin(a * 2 + i + j) + .03 * np.sin(a * 3 + 2 * i + 1.7 * j)); wall = r * wl; h = r * (.62 - .05 * j); prof = [(-wall, -h / 2), (-wall * .4, -h * .54), (wall * .4, -h * .54), (wall, -h / 2), (wall, 0), (wall, h / 2), (wall * .4, h * .54), (-wall * .4, h * .54), (-wall, h / 2), (-wall, 0)]; nf = len(prof)
                ox, oy = r * .05 * j * math.cos(i * 2.1), r * .05 * j * math.sin(i * 2.1); VF.append((np.array([[ox + (R1[q] + dr) * math.cos(a[q]), oy + (R1[q] + dr) * math.sin(a[q]) * .95, dz + .07 * r * math.sin(2 * a[q] + i)] for q in range(nn) for dr, dz in prof]), [(p_ * nf + q, ((p_ + 1) % nn) * nf + q, ((p_ + 1) % nn) * nf + (q + 1) % nf, p_ * nf + (q + 1) % nf) for p_ in range(nn) for q in range(nf)])); leaf += [gr - (.22 if dr < 0 else 0.) for _ in range(nn) for dr, dz in prof]
            V, Fc = C.merge(VF); o = C.mesh_obj(f'DEEP_ring_{i}', V, np.array(Fc), co, m.mat, attrs=dict(leaf=leaf)); ax = A.norm(rng.normal(size=3)); sp = rng.uniform(9, 20) * rng.choice([-1, 1]); a0 = rng.uniform(0, 360); from_ = np.array([x, y, z]); M = []
            for t in ts: M.append(_m4(_axis(ax, a0 + sp * t) @ _axis((1, 0, 0), 60 + 25 * i), from_ + [.35 * math.sin(t * .7 + i), .25 * math.sin(t * .5 + 2 * i), -.16 * t + .12 * math.sin(t * 1.1 + i)]))
            C.bake_matrix(o, fr, np.array(M))
    # -- suspended specks that light up inside the shafts, and golden oil pearls -------------------------------------------------
    if motes: _motes('DEEP_motes', fr, sec, motes, ((-15, -9.5, -9), (15, 30, zs - .5)), (.012, .045), (.10, .05, .02), rng, w, co)
    if bubbles_n: bubbles(f0, f1, n=bubbles_n, region=((-6, -4, -8), (6, 9, -2)), rise=2.6, size=(.05, .17), top=zs, cling=frog, time=time, seed=seed + 5, deep=w, name='DEEP_bubbles', coll=co)
    if frog is not None: submerge(frog.coll, w)
    return w


def _axis(ax, deg):
    x, y, z = A.norm(ax); c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); k = 1 - c; return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s], [y * x * k + z * s, c + y * y * k, y * z * k - x * s], [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


def _m4(R, p, s=1.): M = np.eye(4); M[:3, :3] = np.asarray(R) * s; M[:3, 3] = p; return M


OCTA_V = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], np.float32); OCTA_F = np.array([(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)], np.int32)


def _motes(name, fr, sec, n, box, size, drift, rng, deep, co):
    lo, hi = np.array(box[0], float), np.array(box[1], float); ts = np.array(sec, np.float32)[:, None, None]; P0 = rng.uniform(size=(n, 3)) * (hi - lo); ph = rng.uniform(0, 6.283, (n, 3)); w1 = rng.uniform(.3, .9, (n, 3)); sz = np.exp(rng.uniform(math.log(size[0]), math.log(size[1]), n))
    P = P0[None] + ts * np.array(drift) + .35 * np.sin(ts * w1 + ph) + .12 * np.sin(ts * w1 * 2.7 + ph[:, ::-1]); P = np.mod(P, hi - lo) + lo; iv, ic = _icosphere(0); V = P[:, :, None] + iv[None, None] * sz[None, :, None, None] * 1.15; m = C.Mat('deep_mote'); T = _value(m, 'Time', fr, sec); g = m.node('NewGeometry'); pos = g['Position']
    k = m.math('ADD', .16, m.math('MULTIPLY', _caustic(m, pos, T, deep), 7.)); fc = m.maprange(m.math('ABSOLUTE', m.vmath('DOT_PRODUCT', g['Incoming'], g['Normal'], out=1)), .1, .8, 0., 1., smooth=True); fc = m.math('MULTIPLY', fc, m.maprange(m.node('CameraData')['View Distance'], 3.2, 6.5, 0., 1., smooth=True)); m.surface(m.mixshader(fc, m.node('BsdfTransparent')[0], _fogged(m, m.node('Emission', Color=(1., .52, .03), Strength=k)[0], deep))); m.mat.diffuse_color = (1, .8, .4, 1)      # soft round specks
    o = C.mesh_obj(name, V[0].reshape(-1, 3), np.concatenate([ic + len(iv) * i for i in range(n)]), co, m.mat); _bake(o, V.reshape(len(fr), -1, 3), fr[0], 'motes'); return _rays(o)


def bubbles(f0, f1, n=30, region=((-3, -3, -4), (3, 3, -1)), rise=3., size=(.03, .12), top=C.BROTH_Z, cling=None, cling_n=26, emit=None, time=None, seed=0, deep=None, name='BUBBLES', coll=None):
    """Air bubbles in broth: wobbling, pulsing, spiralling up to `top`. region = box they are born in, or fn(f)->(x,y,z,r) for a moving source (his mouth); emit=(fa,fb) limits birth.
    cling = FrogRig: small bubbles sit on his body and let go one by one. deep = settings from deep_world() for matching fog."""
    rng = np.random.default_rng(seed + 77); fr, sec = _seconds(f0, f1, time); ts = np.array(sec); F = len(fr); sv, sf = _icosphere(2); Vs = []; D = []
    def add(P, r, ph, on):
        k = 1 + .10 * np.sin(ts * 15. * (.08 / max(r, .03)) ** .5 + ph); s3 = np.stack([1 / np.sqrt(k), 1 / np.sqrt(k), k * .93], -1) * (r * on)[:, None]; Vs.append(P[:, None] + sv[None] * s3[:, None])
    mv = callable(region); lo, hi = (None, None) if mv else (np.array(region[0], float), np.array(region[1], float)); ea, eb = (emit or (f0 - 60, f1))
    for i in range(n):
        r = math.exp(rng.uniform(math.log(size[0]), math.log(size[1]))); v = rise * (r / .1) ** .35 * rng.uniform(.85, 1.15); fb = rng.uniform(ea, eb); tb = (time(fb) if time and fb >= f0 else fb) / 24.; ph = rng.uniform(0, 6.283, 4)
        if mv: q = np.asarray(region(fb), float); b = q[:3] + A.norm(rng.normal(size=3)) * q[3] * rng.uniform(0, 1)
        else: b = lo + rng.uniform(size=3) * (hi - lo)
        a = np.maximum(ts - tb, 0); L = (top - b[2]) / v; per = (a % (L + .6)) if not mv and emit is None else a; amp = min(.30, r * 2.2) * smooth(per, 0, .8); P = np.stack([b[0] + amp * np.cos(per * 7.5 + ph[0]) + .25 * np.sin(per * .9 + ph[1]) * smooth(per, 0, 2), b[1] + amp * np.sin(per * 7.5 + ph[0]) + .25 * np.sin(per * .8 + ph[2]) * smooth(per, 0, 2), b[2] + v * per * (.45 + .55 * smooth(per, 0, .5))], -1); P += np.outer(np.sqrt(per + .01) - .1, A.norm(rng.normal(size=3) * [1, 1, .55]) * rng.uniform(.15, .75)) if mv else 0.; on = smooth(per, 0, .25) * (P[:, 2] < top - r) * (ts >= tb); add(P, r, ph[3], on)
    if cling is not None and cling.out is not None:
        g = lambda f: int(min(max(f, cling.f0), cling.f0 + len(cling.out['M']) - 1)); spots = [('head', (0, -.10, 2.55), (1.0, .88, .60)), ('chest', (0, 0, 1.55), (.62, .52, .42)), ('hips', (0, .05, .95), (.56, .48, .32))]
        for i in range(cling_n):
            b, c, e = spots[i % 3 if i % 2 else 0]; q = A.norm(rng.normal(size=3)); r = math.exp(rng.uniform(math.log(.018), math.log(.055))); rest = np.array(c) + q * np.array(e) * 1.02; go = rng.uniform(f0 + 6, f1 + 90); P = []; p0 = None; ph = rng.uniform(0, 6.283, 2); v = rise * (r / .1) ** .35
            for f, t in zip(fr, sec):
                if f <= go: P.append(cling.world(b, g(f), rest)); p0, t0 = P[-1], t
                else: a = t - t0; P.append(p0 + np.array([.10 * math.sin(a * 8 + ph[0]), .10 * math.cos(a * 8 + ph[0]) - .10 * math.cos(ph[0]), v * a * float(.35 + .65 * smooth(a, 0, .5))]))
            P = np.array(P); add(P, r, ph[1], (P[:, 2] < top - r).astype(float))
    V = np.stack(Vs, 1).reshape(F, -1, 3); m = C.Mat(name.lower()); g = m.node('NewGeometry'); fc = m.math('ABSOLUTE', m.vmath('DOT_PRODUCT', g['Incoming'], g['Normal'], out=1)); z = m.node('SeparateXYZ', Vector=g['Normal'])['Z']
    # total internal reflection: a silver-gold rim, a clear eye, a bright cap where the surface shines in
    rim = m.maprange(fc, .62, .12, 0., 1., smooth=True); cap = m.math('MULTIPLY', m.maprange(z, .55, .95, 0., 1., smooth=True), .8); lit = _add(m, m.node('BsdfGlossy', Color=(1, .92, .78), Roughness=.05)[0], m.node('Emission', Color=(1., .62, .24), Strength=m.math('ADD', m.math('MULTIPLY', rim, .22), m.math('MULTIPLY', cap, 1.1)))[0])
    sh = m.mixshader(m.math('MAXIMUM', m.math('MULTIPLY', rim, .85), m.math('MULTIPLY', cap, .9)), m.node('BsdfTransparent', Color=(.97, .95, .92))[0], lit); m.surface(_fogged(m, sh, deep, .7) if deep else sh); m.mat.diffuse_color = (1, .95, .85, .35)
    k = len(sv); nb = V.shape[1] // k; o = C.mesh_obj(name, V[0], np.concatenate([sf + k * i for i in range(nb)]), _coll(coll), m.mat); _bake(o, V, fr[0], 'bubbles'); return _rays(o, blur=True)


def _icosphere(sub=2):
    t = (1 + 5 ** .5) / 2; V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]; V = [A.norm(v) for v in V]; F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(sub):
        mid, G = {}, []
        def h(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid: mid[k] = len(V); V.append(A.norm(V[a] + V[b]))
            return mid[k]
        for a, b, c in F: x, y, z = h(a, b), h(b, c), h(c, a); G += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        F = G
    return np.array(V, np.float32), np.array(F, np.int32)


# ======================================================================================================================
# 9. dressing: a standard set of effects for every shot (many shots place their own in shots/sNN.py and take little or nothing from here)
# ======================================================================================================================
def _events(M, kind): return [f for f, k, _ in getattr(M, 'EVENTS', ()) if k == kind]


def _where(ob):
    """Location of an object: a point, or a function of the frame when it is keyed."""
    bag = C._bag(ob) if ob.animation_data and ob.animation_data.action else None; fc = [bag.fcurves.find('location', index=i) for i in range(3)] if bag else [None]; return (lambda f: np.array([c.evaluate(f) for c in fc])) if all(c is not None for c in fc) else tuple(ob.location)


def _bowl_floor(x, y): return C.BROTH_Z if math.hypot(x, y) < 9.6 else 0.


def dress(S, gain=1., only=None):
    """All recommended effects for shot S in one call, as the last line of build(S), after S.frog / S.sticks / S.camera. gain scales the steam. only = subset of
    {'steam', 'sparks', 'trail', 'glint', 'speed', 'chips', 'motes', 'deep', 'rays'}. Reads frames and paths from the shot module, so it follows retimes. Returns {name: object}."""
    import importlib, traceback
    M = importlib.import_module('kaeru.shots.' + S.id); fr, st, a, b = S._frog, S._sticks, S.f0, S.f1; out = {}; ev = lambda k: _events(M, k); hold = lambda f: min(max(f, a), b); chest = lambda f: fr.world('chest', hold(f), (0, 0, 1.7)); n3 = lambda *v: A.norm(np.array(v, float))
    def put(family, key, fn, *args, **kw):
        if only is not None and family not in only: return None
        try: out[key] = fn(*args, **kw)
        except Exception: traceback.print_exc(); print(f'[fx] {S.id}: {key} skipped', flush=True)
        return out.get(key)
    loose = [_fn(_where(o)) for o in bpy.data.objects if o.name.startswith('LOOSE_KABUTO')][:1]; avoid = [lambda f, w=w: (*w(f), 1.25) for w in loose]                       # steam also parts around the helmet he lost
    vapour = lambda amount=1., **kw: put('steam', 'steam', steam, a, b, amount * gain, **{**dict(frog=fr, avoid=avoid, shot=S if fr is not None and fr.out is not None else None), **kw}); dust = lambda n=90, box=((-13, -13, 8), (13, 10, 20)), **kw: put('motes', 'motes', embers, a, b, n, box, **kw)
    def nr(f, p):                                                                                                              # sparks that fly at the lens fade out instead of smearing over it
        d = float(np.linalg.norm(np.asarray(p, float) - np.asarray(S.cam_M[int(f)])[:3, 3])) if getattr(S, 'cam_M', None) else 12.; return .45 * d, .88 * d
    try:
        if S.id == 's01': vapour(1.35, style='mist')
        elif S.id == 's02': vapour(1.25); dust(150, ((-16, -26, 7), (14, 8, 22)))
        elif S.id == 's03': vapour(1.0); dust(70, ((-6, -12, 7), (6, 4, 13)), size=(.006, .016))
        elif S.id == 's06':
            cl = ev('clack'); vapour(1.45, style='swirl', sticks=st, near=(2., 7.5), gusts=[(f, tuple((st.tip('a', f) + st.tip('b', f)) / 2), .10) for f in cl]); dust(90, ((-9, -16, 8), (9, 0, 22)))
        elif S.id == 's07': vapour(.8, wind=(-3., 7.)); put('trail', 'trail', sword_trail, fr, 33, 50); put('glint', 'glint', blade_glint, fr, 44, 56); [put('steam', f'breath{f}', breath, fr, f) for f in ev('kero')]
        elif S.id == 's08':
            f = (ev('slam') or [12])[0]; vapour(1.0, style='blast', sticks=st, gusts=[(f, (*C.PAD_POS, C.BROTH_Z), 1.3)]); put('trail', 'trail', sword_trail, fr, f, (ev('land') or [47])[0], gain=.7)
        elif S.id == 's09':
            put('speed', 'speed', speed_lines, a, 100, chest, lambda f: (-math.sin(math.radians(M.angle(f))), math.cos(math.radians(M.angle(f))), 0.)); vapour(.6); put('trail', 'trail', sword_trail, fr, 88, b, gain=.6)
            for i, f in enumerate(ev('stab')): h = min((st.tip(k, f) for k in 'ab'), key=lambda q: q[2]); o = n3(h[0], h[1], 0); put('chips', f'chips{i}', chips, f'stab{i}', f, h, n3(o[0] * .5, o[1] * .5, 1), 26, floor=_bowl_floor, seed=i); put('sparks', f'sparks{i}', sparks, f'stab{i}', f, h, n3(o[0] * .4, o[1] * .4, 1), 34, power=.8, floor=_bowl_floor, seed=i, near=nr(f, h))
        elif S.id == 's10':
            for i, f in enumerate(ev('parry')): put('sparks', f'parry{i}', sparks, f'parry{i}', f, fr.blade(f, .55), [(.1, -.7, .8), (.4, -.9, .15), (.0, -.8, .5)][i % 3], 64, power=1. + .2 * i, floor=_bowl_floor, seed=i, near=nr(f, fr.blade(f, .55)), light=.4)
            for f in ev('lock'): put('sparks', 'grind', sparks, 'grind', (f, b), lambda q: fr.blade(hold(q), .42), lambda q: (.15, -.75, .30), 17 * int(b - f), power=.75, floor=_bowl_floor, spread=30., life=.30, near=nr(b, fr.blade(b, .42)), light=.4)
            put('trail', 'trail', sword_trail, fr, a, (ev('lock') or [48])[0]); vapour(.6)
        elif S.id == 's11': d = n3(*M.DIR); put('speed', 'speed', speed_lines, a, b, chest, d, n=54); put('trail', 'trail', sword_trail, fr, 94, b); vapour(1.0)
        elif S.id == 's12':
            sn = (ev('snap') or [100])[0]; r0 = (ev('ring') or [48])[0]; slow = lambda f: f * .10 if f < sn else sn * .10 + (f - sn)
            put('trail', 'trail', sword_trail, fr, 8, sn - 2, length=30, v0=.03, v1=.14, width=.30, gain=.5); put('sparks', 'ring', sparks, 'ring', (r0, sn - 14), lambda f: fr.blade(hold(f), .88), lambda f: n3(*(fr.blade(hold(f) + 1, 1.) - fr.blade(hold(f), 1.))) * .8 + np.array([0, 0, .3]), 170, power=1.1, time=slow, spread=42., life=.55, gravity=-240., near=nr(r0 + 20, fr.blade(r0 + 20, .88)), light=.4)
            put('sparks', 'snap', sparks, 'snap', sn, lambda f: (st.point('a', sn, 4.5) + st.point('b', sn, 4.5)) / 2, (0, -.6, .8), 90, power=1.7, spread=80., near=nr(sn, st.point('a', sn, 4.5))); dust(130, ((-10, -17, 18), (10, 3, 33)), time=slow)
        elif S.id == 's13': vapour(.8)
        elif S.id == 's14': vapour(1.0, style='billow', sticks=st); put('steam', 'curtain', steam, a, b, .85 * gain, style='gentle', region=lambda f: (lambda g: (g[0], g[1], max(C.BROTH_Z, g[2] - 5.), 1.5))(np.asarray(M.GRIP(max(f, a)), float)), speed=1.35, height=.8, quality=.7, seed=7, avoid=avoid, name='STEAM_curtain')
        elif S.id == 's15':
            for o in [o for o in bpy.data.objects if o.type == 'LIGHT']: o.hide_render = True                  # blocking lamps: the deep brings its own sun
            w = put('deep', 'deep', deep_world, S)
            if w:
                mouth = lambda f: (*fr.world('head', hold(f), (0, -1.15, 2.15)), .10); o, g = (ev('eyes_open') or [72])[0], (ev('grab') or [96])[0]; air = dict(top=w['surface'], deep=w)
                put('deep', 'breath', bubbles, a, b, 14, mouth, rise=3.4, size=(.03, .10), emit=(6, 56), seed=2, name='BREATH', **air); put('deep', 'wake', bubbles, a, b, 34, mouth, rise=4.2, size=(.025, .13), emit=(o, o + 9), seed=3, name='WAKE', **air); put('deep', 'steel', bubbles, a, b, 22, lambda f: (*fr.blade(hold(f), .55), .5), rise=2.8, size=(.02, .06), emit=(a - 30, g - 20), seed=4, name='STEEL', **air)
                seen = next((f for f in range(a, b) if np.abs(S.ndc(fr.blade(f, .15), f)[:2]).max() < .92), None) if getattr(S, 'cam_M', None) else 40                # the steel flashes as it sinks into the picture
                if seen is not None: put('glint', 'sink', blade_glint, fr, seen + 3, seen + 18, size=1.0, color=(1., .90, .66), u0=.7, u1=.05)
                put('glint', 'grab', glint, g + 3, lambda q: fr.blade(hold(q), .12), size=.9, color=(1., .90, .66), dur=10)
        elif S.id == 's16':
            f = (ev('breach') or [6])[0]; slow = lambda q: q if q < f else f + (q - f) * .45; vapour(.9, style='blast', gusts=[(f, (-.2, -4.2, C.BROTH_Z), 1.6)], time=slow); dust(200, ((-12, -13, 7), (12, 6, 26)), time=slow); put('motes', 'embers', embers, a, b, 50, ((-9, -9, 8), (9, 4, 24)), kind='ember', time=slow, seed=4); moon = bpy.data.objects.get('RED_MOON')
            if moon is not None: put('rays', 'haze', back_haze, moon, a, b, fr, .55)                                           # follows the moon wherever stage.apply(S) hangs it; no moon, no haze
        elif S.id == 's18':
            cr = (ev('crash') or [120])[0]; vapour(.5, style='blast', gusts=[(cr, (.5, .5, C.BROTH_Z), 2.2)]); f = (ev('flick') or [48])[0]; put('trail', 'trail', sword_trail, fr, f - 5, f + 4); c = (ev('click') or [96])[0]; put('glint', 'click', glint, c, lambda q: fr.blade(hold(q), 0.), size=.6, dur=11); dust(120, ((-10, -17, 8), (12, 2, 17)))
        elif S.id == 's19': vapour(1.1); dust(80, ((-7, -13, 7), (7, 4, 14)), size=(.006, .016))
        elif S.id == 's20': put('glint', 'fork', _fork_glint, S, M); vapour(.8)
    except Exception: traceback.print_exc(); print(f'[fx] {S.id}: dress() stopped half way, the shot module no longer has something it reads', flush=True)
    S._dressed = {**getattr(S, '_dressed', {}), **out}; return out


def _fork_glint(S, M):
    """A cold star that slides down the outer tine as the fork enters the picture (s20)."""
    ob = next(o for o in bpy.data.objects if o.name.startswith('FORK')); sc = bpy.context.scene; keep = sc.frame_current; W = {}
    for f in range(S.f0, S.f1 + 1): sc.frame_set(f); W[f] = np.array(ob.matrix_world)
    sc.frame_set(keep); at = lambda f, z: W[int(min(max(round(f), S.f0), S.f1))] @ np.array([-1.08, 0, z, 1.]); on = [f for f in W if abs(S.ndc(at(f, .4)[:3], f)[1]) < .85 and S.ndc(at(f, .4)[:3], f)[2] > 0]; f = (on[0] if on else 84) + 1
    return glint((f, f + 15), lambda q: at(q, A.lerp(4.2, .15, A.ramp(q, f, f + 13, 'io')))[:3], size=1.9, color=(.86, .95, 1.), angle=8.)


# ======================================================================================================================
# 10. previews
# ======================================================================================================================
HEROES = 's01:60 s02:110 s03:80 s06:75 s07:43,51 s08:17 s09:14 s10:56 s12:102 s14:50 s15:8,78 s16:30 s18:97 s20:90'


def demo(argv=()):
    """tools/bl src/kaeru/fx.py [sid:f,f,...] [--res look|half|WxH] [--spp N] [--gain G]: real shots dressed with dress(S) -> build/preview/fx/<sid>_<frame>.jpg"""
    import importlib; from .shot import Shot; global PREVIEW; PREVIEW = False; a = list(argv); opt = lambda k, d: a.pop(a.index(k) + 1) if k in a else d; res, spp, gain = opt('--res', 'look'), int(opt('--spp', 40)), float(opt('--gain', 1.)); res = tuple(map(int, res.split('x'))) if 'x' in res else res
    for j in [x for x in a if not x.startswith('--')] or HEROES.split():
        sid, _, fr = j.partition(':'); C.reset(); S = Shot(sid); S.mode = 'look'; importlib.import_module('kaeru.shots.' + sid).build(S); t = _clock.time(); d = getattr(S, '_dressed', None) or dress(S, gain); S._stage.apply(S) if hasattr(S._stage, 'apply') and sid != 's15' else None; print(f'[fx] {sid}: {", ".join(d)} in {_clock.time() - t:.1f}s', flush=True); C.setup_cycles(res, spp)
        for f in fr.split(',') if fr else [str(S.dur // 2)]: C.render_still(f'{C.BUILD}/preview/fx/{sid}_{int(f):04d}.jpg', int(f))
