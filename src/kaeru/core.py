"""KAERU shared foundation: world constants, scene/render setup, geometry, SDF sculpting, node DSL, baking.

Units: 1 Blender unit = 1 cm. +Z up. World origin = centre of the ramen bowl, on the counter top (z=0).
-Y is the diner's side (the enemy comes from there; cool rainy window), +Y is the kitchen side (warm lanterns).
"""
import bpy, math, os, struct, time, hashlib
import numpy as np
from mathutils import Matrix, Vector, Quaternion, Euler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
BUILD = os.path.join(ROOT, 'build'); ASSETS = os.path.join(BUILD, 'assets'); CACHE = os.path.join(BUILD, 'cache')
FPS = 24
# ---- world constants (cm) -------------------------------------------------------------------------------------------
BOWL_RIM_R, BOWL_RIM_Z, BOWL_LIP_R = 10.3, 8.2, 0.26   # lip centre-line radius, height of the lip TOP, lip tube radius
BROTH_Z, BROTH_R = 6.7, 9.45                           # broth surface height and radius where it meets the wall
PAD_POS, PAD_R, PAD_TOP = (0.0, -3.4), 2.35, 7.02      # hero narutomaki "lily pad": centre xy, radius, top height
FROG_H = 3.4                                           # frog height to the top of his eyes


# ---- scene ----------------------------------------------------------------------------------------------------------
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene; sc.render.fps = FPS
    bpy.context.preferences.edit.keyframe_new_interpolation_type = 'LINEAR'
    sc.world = sc.world or bpy.data.worlds.new('World')
    return sc


def setup_gpu(opt='OFF'):
    """One fixed kernel configuration everywhere: every other combination costs a ~90 s one-off shader compile."""
    p = bpy.context.preferences.addons['cycles'].preferences
    p.compute_device_type = 'METAL'; p.get_devices()
    for d in p.devices: d.use = (d.type == 'METAL')
    p.kernel_optimization_level = opt; p.metalrt = 'ON'


RES = {'final': (2560, 1072), 'hd': (1920, 804), 'look': (1280, 536), 'half': (960, 402), 'anim': (640, 268)}


def setup_cycles(res='half', spp=32, denoise=True, motion_blur=True, bounces=8):
    sc = bpy.context.scene; setup_gpu(); r, c = sc.render, sc.cycles
    r.engine = 'CYCLES'; c.device = 'GPU'
    r.resolution_x, r.resolution_y = RES[res] if isinstance(res, str) else res; r.resolution_percentage = 100
    c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = 0.015
    c.use_denoising = denoise
    if denoise:
        c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_use_gpu = True; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    c.max_bounces = bounces; c.diffuse_bounces = 3; c.glossy_bounces = 4; c.transmission_bounces = 8; c.volume_bounces = 0
    c.transparent_max_bounces = 24; c.caustics_reflective = False; c.caustics_refractive = False
    c.sample_clamp_indirect = 6.0; c.sample_clamp_direct = 0.0; c.blur_glossy = 0.6
    r.use_persistent_data = True; r.use_motion_blur = motion_blur; r.motion_blur_shutter = 0.5
    sc.view_settings.view_transform = 'AgX'
    try: sc.view_settings.look = 'AgX - Medium High Contrast'
    except TypeError: pass
    return sc


def setup_eevee(res='anim', spp=8, motion_blur=False):
    sc = bpy.context.scene; r = sc.render; r.engine = 'BLENDER_EEVEE'; sc.eevee.taa_render_samples = spp
    r.resolution_x, r.resolution_y = RES[res] if isinstance(res, str) else res; r.resolution_percentage = 100
    r.use_motion_blur = motion_blur; sc.view_settings.view_transform = 'AgX'
    return sc


def setup_workbench(res='anim'):
    sc = bpy.context.scene; r = sc.render; r.engine = 'BLENDER_WORKBENCH'
    r.resolution_x, r.resolution_y = RES[res] if isinstance(res, str) else res; r.resolution_percentage = 100
    s = sc.display.shading; s.light = 'STUDIO'; s.color_type = 'MATERIAL'; s.show_cavity = True; s.show_shadows = True
    sc.view_settings.view_transform = 'Standard'
    return sc


def render_still(path, frame=None):
    sc = bpy.context.scene
    if frame is not None: sc.frame_set(int(frame))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    s = sc.render.image_settings; ext = os.path.splitext(path)[1].lower()
    if ext == '.exr': s.file_format = 'OPEN_EXR'; s.color_mode = 'RGB'; s.color_depth = '16'; s.exr_codec = 'DWAA'
    elif ext == '.png': s.file_format = 'PNG'; s.color_mode = 'RGB'; s.color_depth = '8'
    else: s.file_format = 'JPEG'; s.color_mode = 'RGB'; s.quality = 92
    sc.render.use_file_extension = False; sc.render.filepath = os.path.abspath(path); t = time.time()
    bpy.ops.render.render(write_still=True); dt = time.time() - t; print(f'[render] {os.path.basename(path)} {dt:.2f}s', flush=True)
    return dt


def coll(name, parent=None):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name); (parent or bpy.context.scene.collection).children.link(c)
    return c


def link(ob, collection=None):
    (collection or bpy.context.scene.collection).objects.link(ob); return ob


def empty(name, collection=None, loc=(0, 0, 0)):
    o = bpy.data.objects.new(name, None); o.location = loc; return link(o, collection)


def parent(child, par):
    """Parent keeping the child's own transform as a LOCAL transform (identity inverse)."""
    child.parent = par; child.matrix_parent_inverse = Matrix.Identity(4); return child


def save_asset(name, collection):
    """Write a collection (with everything it uses) to build/assets/<name>.blend for shots to append."""
    os.makedirs(ASSETS, exist_ok=True); p = os.path.join(ASSETS, name + '.blend')
    for im in bpy.data.images:
        if im.users and im.source in {'GENERATED', 'FILE'} and not im.packed_file and im.name != 'Render Result':
            try: im.pack()
            except RuntimeError: pass
    bpy.data.libraries.write(p, {collection}, fake_user=False, compress=True); print('[asset] wrote', p, os.path.getsize(p) // 1024, 'KB'); return p


def load_asset(name, link_to_scene=True):
    """Append the collection stored by save_asset. Returns the collection."""
    p = os.path.join(ASSETS, name + '.blend')
    with bpy.data.libraries.load(p, link=False) as (src, dst): dst.collections = list(src.collections)
    c = dst.collections[0]
    if link_to_scene: bpy.context.scene.collection.children.link(c)
    return c


# ---- meshes ---------------------------------------------------------------------------------------------------------
def mesh_obj(name, V, F, collection=None, mat=None, smooth=True, uv=None, attrs=None):
    """V (N,3); F = (M,3|4) array or list of tuples; uv = per-VERTEX (N,2); attrs = {name: (N,) or (N,3)/(N,4) floats}."""
    me = bpy.data.meshes.new(name); V = np.asarray(V, dtype=np.float32)
    if isinstance(F, np.ndarray) and F.ndim == 2:
        m, k = F.shape; me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
        me.loops.add(m * k); me.loops.foreach_set('vertex_index', F.astype(np.int32).ravel())
        me.polygons.add(m); me.polygons.foreach_set('loop_start', np.arange(0, m * k, k, dtype=np.int32))
        me.update(calc_edges=True)
    else: me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F])
    me.validate()
    if smooth: me.shade_smooth()
    if uv is not None:
        l = me.uv_layers.new(name='UVMap'); idx = np.zeros(len(me.loops), dtype=np.int32); me.loops.foreach_get('vertex_index', idx)
        l.uv.foreach_set('vector', np.asarray(uv, dtype=np.float32)[idx].ravel())
    for k, a in (attrs or {}).items(): set_attr(me, k, a)
    if mat is not None: me.materials.append(mat)
    return link(bpy.data.objects.new(name, me), collection)


def set_attr(me, name, a):
    a = np.asarray(a, dtype=np.float32); kind = 'FLOAT' if a.ndim == 1 else ('FLOAT_VECTOR' if a.shape[1] == 3 else 'FLOAT_COLOR')
    at = me.attributes.get(name) or me.attributes.new(name, kind, 'POINT')
    at.data.foreach_set({'FLOAT': 'value', 'FLOAT_VECTOR': 'vector', 'FLOAT_COLOR': 'color'}[kind], a.ravel())


def get_verts(me):
    a = np.zeros(len(me.vertices) * 3, dtype=np.float32); me.vertices.foreach_get('co', a); return a.reshape(-1, 3)


def subsurf(ob, levels=1, render=2):
    m = ob.modifiers.new('Subsurf', 'SUBSURF'); m.levels = levels; m.render_levels = render; return m


def bevel(ob, width=.02, segs=2, angle=40):
    m = ob.modifiers.new('Bevel', 'BEVEL'); m.width = width; m.segments = segs; m.limit_method = 'ANGLE'; m.angle_limit = math.radians(angle); return m


def tube(P, r, sides=10, caps=True, up=None):
    """Sweep a circle along P (N,3) with radius r (scalar or (N,)). r may be (N,2) for an elliptical section.
    Returns V, F(quads+cap fans as list), uv. Uses rotation-minimising frames, so it never twists."""
    P = np.asarray(P, float); n = len(P); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    u = np.array(up if up is not None else ((0, 0, 1) if abs(T[0][2]) < .9 else (1, 0, 0)), float); u -= T[0] * u.dot(T[0]); u /= np.linalg.norm(u)
    U = [u]
    for i in range(1, n):
        v = U[-1] - T[i] * U[-1].dot(T[i]); U.append(v / (np.linalg.norm(v) + 1e-12))
    U = np.array(U); W = np.cross(T, U); R = np.asarray(r, float)
    R = np.broadcast_to(R[..., None] if R.ndim < 2 else R, (n, 2)) if R.ndim != 1 else np.repeat(R[:, None], 2, 1)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False); C, S = np.cos(a), np.sin(a)
    V = P[:, None] + U[:, None] * C[None, :, None] * R[:, None, :1] + W[:, None] * S[None, :, None] * R[:, None, 1:]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); uv = np.stack(np.broadcast_arrays(a[None] / (2 * np.pi), s[:, None]), -1)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(sides), indexing='ij'); k = (j + 1) % sides
    F = np.stack([i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j], -1).reshape(-1, 4)
    V = V.reshape(-1, 3); uv = uv.reshape(-1, 2)
    if caps:
        F = [tuple(f) for f in F]; F.append(tuple(range(sides - 1, -1, -1))); F.append(tuple(range((n - 1) * sides, n * sides)))
    return V, F, uv


def revolve(profile, segs=96):
    """Lathe a (r,z) polyline around Z. Returns V, F(quads), uv. Points with r==0 collapse to a pole (fine with smooth shading)."""
    p = np.asarray(profile, float); n = len(p); a = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    V = np.stack([p[:, None, 0] * np.cos(a), p[:, None, 0] * np.sin(a), np.broadcast_to(p[:, None, 1], (n, segs))], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(segs), indexing='ij'); k = (j + 1) % segs
    F = np.stack([i * segs + j, i * segs + k, (i + 1) * segs + k, (i + 1) * segs + j], -1).reshape(-1, 4)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); uv = np.stack(np.broadcast_arrays(a[None] / (2 * np.pi), (s / s[-1])[:, None]), -1).reshape(-1, 2)
    return V, F, uv


def merge(parts):
    """Join [(V,F),...] into one (V, list-of-faces)."""
    Vs, Fs, o = [], [], 0
    for V, F in parts:
        Vs.append(np.asarray(V, float)); Fs += [tuple(int(i) + o for i in f) for f in F]; o += len(V)
    return np.concatenate(Vs), Fs


# ---- SDF sculpting (numpy fields -> OpenVDB -> quads) -----------------------------------------------------------------
def smin(a, b, k):
    """Smooth union of two distance fields, blend radius k."""
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k): return -smin(-a, -b, k)


def sd_ellipsoid(P, c, r, R=None):
    q = P - np.asarray(c, np.float32)
    if R is not None: q = q @ np.asarray(R, np.float32)
    r = np.asarray(r, np.float32); k0 = np.linalg.norm(q / r, axis=-1); k1 = np.linalg.norm(q / (r * r), axis=-1); return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def sd_capsule(P, a, b, ra, rb=None):
    """Tapered capsule."""
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32); rb = ra if rb is None else rb; ab = b - a
    h = np.clip(((P - a) @ ab) / (ab @ ab + 1e-12), 0, 1); return np.linalg.norm(P - a - h[..., None] * ab, axis=-1) - (ra + (rb - ra) * h)


def sd_box(P, c, half, r=0., R=None):
    q = P - np.asarray(c, np.float32)
    if R is not None: q = q @ np.asarray(R, np.float32)
    q = np.abs(q) - (np.asarray(half, np.float32) - r); return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r


def sdf_mesh(fn, lo, hi, voxel):
    """Polygonise fn(P)->distance, P shape (nx,ny,nz,3), over the box lo..hi. Returns V, F(quads)."""
    import openvdb
    lo = np.asarray(lo, float); n = np.ceil((np.asarray(hi, float) - lo) / voxel).astype(int) + 1
    ax = [lo[i] + voxel * np.arange(n[i]) for i in range(3)]; P = np.stack(np.meshgrid(*ax, indexing='ij'), -1).astype(np.float32)
    D = np.asarray(fn(P), np.float32); g = openvdb.FloatGrid(3 * voxel); g.copyFromArray(np.clip(D, -3 * voxel, 3 * voxel)); g.gridClass = openvdb.GridClass.LEVEL_SET
    V, Q = g.convertToQuads(isovalue=0.0); return np.asarray(V, float) * voxel + lo, np.asarray(Q)[:, ::-1].astype(np.int32)


def smooth_mesh(V, F, it=6, lam=.5, mu=-.53):
    """Taubin smoothing (no shrink)."""
    F = np.asarray(F); n = len(V); k = F.shape[1]; E = np.concatenate([F[:, [i, (i + 1) % k]] for i in range(k)]); E = np.concatenate([E, E[:, ::-1]])
    deg = np.bincount(E[:, 0], minlength=n).astype(float); V = V.copy()
    for i in range(2 * it):
        A = np.stack([np.bincount(E[:, 0], V[E[:, 1], c], n) for c in range(3)], 1) / np.maximum(deg, 1)[:, None]; V += (lam if i % 2 == 0 else mu) * (A - V)
    return V


# ---- node materials ---------------------------------------------------------------------------------------------------
class Mat:
    """Tiny DSL for shader graphs.
        m = Mat('skin'); n = m.node('TexNoise', Scale=6, Detail=4); r = m.ramp(n['Fac'], [(.3,(0,.2,0)),(.7,(.1,.5,0))])
        m.bsdf(**{'Base Color': r, 'Roughness': .3}); ob.data.materials.append(m.mat)
    Any input accepts a constant or an output socket. m.math('ADD', a, b), m.mix(fac, a, b) return sockets."""
    def __init__(s, name, kind='material'):
        if kind == 'world': s.mat = bpy.data.worlds.new(name);
        else: s.mat = bpy.data.materials.new(name)
        s.mat.use_nodes = True; s.nt = s.mat.node_tree; s.nt.nodes.clear()
        s.out = s.nt.nodes.new('ShaderNodeOutputWorld' if kind == 'world' else 'ShaderNodeOutputMaterial')

    def set(s, node, key, v):
        sock = node.inputs[key]
        if isinstance(v, bpy.types.NodeSocket): s.nt.links.new(v, sock)
        else:
            if hasattr(sock.default_value, '__len__') and not isinstance(v, str):
                n = len(sock.default_value); v = (v,) * n if not hasattr(v, '__len__') else tuple(v)
                if n == 4 and len(v) == 3: v = (*v, 1.0)
            sock.default_value = v

    def node(s, kind, props=None, **inputs):
        n = s.nt.nodes.new(kind if kind.startswith('ShaderNode') else 'ShaderNode' + kind)
        for k, v in (props or {}).items(): setattr(n, k, v)
        for k, v in inputs.items(): s.set(n, int(k[1:]) if k[0] == '_' and k[1:].isdigit() else k.replace('_', ' '), v)
        return _N(n)

    def math(s, op, a, b=0., c=0., clamp=False):
        n = s.nt.nodes.new('ShaderNodeMath'); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b, c)): s.set(n, i, v)
        return n.outputs[0]

    def vmath(s, op, a, b=(0, 0, 0), out=0):
        n = s.nt.nodes.new('ShaderNodeVectorMath'); n.operation = op; s.set(n, 0, a)
        if op == 'SCALE': s.set(n, 'Scale', b)
        else: s.set(n, 1, b)
        return n.outputs[out]

    def mix(s, fac, a, b, mode='MIX'):
        n = s.nt.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'; n.blend_type = mode; n.clamp_factor = True
        s.set(n, 0, fac); s.set(n, 6, a); s.set(n, 7, b); return n.outputs[2]

    def ramp(s, fac, stops, interp='LINEAR'):
        n = s.nt.nodes.new('ShaderNodeValToRGB'); s.set(n, 0, fac); cr = n.color_ramp; cr.interpolation = interp
        while len(cr.elements) > len(stops): cr.elements.remove(cr.elements[-1])
        while len(cr.elements) < len(stops): cr.elements.new(1.0)
        for e, (p, c) in zip(cr.elements, stops): e.position = p; e.color = (*c, 1) if hasattr(c, '__len__') and len(c) == 3 else ((c, c, c, 1) if not hasattr(c, '__len__') else c)
        return n.outputs[0]

    def maprange(s, v, a, b, c=0., d=1., smooth=False):
        n = s.nt.nodes.new('ShaderNodeMapRange'); n.interpolation_type = 'SMOOTHSTEP' if smooth else 'LINEAR'
        for i, x in enumerate((v, a, b, c, d)): s.set(n, i, x)
        return n.outputs[0]

    def attr(s, name): return s.node('Attribute', dict(attribute_name=name))
    def coord(s, which='Object'): return s.node('TexCoord')[which]
    def bump(s, height, strength=.3, distance=.02, normal=None):
        n = s.node('Bump', Strength=strength, Distance=distance, Height=height)
        if normal is not None: s.set(n.n, 'Normal', normal)
        return n['Normal']

    def bsdf(s, connect=True, **inputs):
        n = s.nt.nodes.new('ShaderNodeBsdfPrincipled'); n.subsurface_method = 'RANDOM_WALK'
        for k, v in inputs.items(): s.set(n, k.replace('_', ' '), v)
        if connect: s.surface(n.outputs[0])
        return n.outputs[0]

    def mixshader(s, fac, a, b):
        n = s.nt.nodes.new('ShaderNodeMixShader'); s.set(n, 0, fac); s.nt.links.new(a, n.inputs[1]); s.nt.links.new(b, n.inputs[2]); return n.outputs[0]

    def surface(s, sock): s.nt.links.new(sock, s.out.inputs['Surface'])
    def volume(s, sock): s.nt.links.new(sock, s.out.inputs['Volume'])


class _N:
    def __init__(s, n): s.n = n
    def __getitem__(s, k): return s.n.outputs[k]


def simple_mat(name, color, rough=.5, metal=0., **kw):
    m = Mat(name); m.bsdf(**{'Base Color': color, 'Roughness': rough, 'Metallic': metal, **kw}); m.mat.diffuse_color = (*color[:3], 1); return m.mat


def np_image(name, arr, colorspace='sRGB'):
    """numpy (H,W,3|4) float 0..1, row 0 = TOP -> packed bpy image."""
    a = np.asarray(arr, np.float32); h, w = a.shape[:2]
    if a.ndim == 2: a = np.repeat(a[..., None], 3, -1)
    if a.shape[2] == 3: a = np.concatenate([a, np.ones((h, w, 1), np.float32)], -1)
    im = bpy.data.images.new(name, w, h, alpha=True, float_buffer=False); im.colorspace_settings.name = colorspace
    im.pixels.foreach_set(a[::-1].ravel()); im.update(); im.pack(); return im


# ---- baking animation ---------------------------------------------------------------------------------------------------
def _bag(idb, slot_name=None):
    from bpy_extras import anim_utils
    ad = idb.animation_data_create()
    if ad.action is None:
        ac = bpy.data.actions.new((slot_name or idb.name) + '_act'); ad.action = ac; ad.action_slot = ac.slots.new(id_type=idb.id_type, name=idb.name)
    return anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot)


def bake_curve(idb, path, index, frames, values, interp='LINEAR'):
    """Write one fcurve fast. idb = any ID (object, camera data, material.node_tree, light...)."""
    bag = _bag(idb); fc = bag.fcurves.find(path, index=index)
    if fc is not None: bag.fcurves.remove(fc)
    fc = bag.fcurves.new(path, index=index); n = len(frames); fc.keyframe_points.add(n)
    co = np.empty(2 * n, np.float32); co[0::2] = frames; co[1::2] = values; fc.keyframe_points.foreach_set('co', co)
    ip = bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items[interp].value
    fc.keyframe_points.foreach_set('interpolation', np.full(n, ip, np.int32)); fc.update(); return fc


def bake_vec(idb, path, frames, A):
    A = np.asarray(A, float)
    for i in range(A.shape[1]): bake_curve(idb, path, i, frames, A[:, i])


def _decomp(M):
    L, Q, S = [], [], []; prev = None
    for m in M:
        l, q, s = Matrix(m.tolist()).decompose()
        if prev is not None and prev.dot(q) < 0: q.negate()
        prev = q; L.append(l); Q.append(q); S.append(s)
    return np.array(L), np.array(Q), np.array(S)


def bake_matrix(ob, frames, M):
    """Animate ob.matrix (relative to its parent, if any) from an (F,4,4) array."""
    L, Q, S = _decomp(M); ob.rotation_mode = 'QUATERNION'
    bake_vec(ob, 'location', frames, L); bake_vec(ob, 'rotation_quaternion', frames, Q); bake_vec(ob, 'scale', frames, S)


def bake_bone(arm, bone, frames, B):
    """Animate a pose bone's matrix_basis from (F,4,4)."""
    pb = arm.pose.bones[bone]; pb.rotation_mode = 'QUATERNION'; L, Q, S = _decomp(B); p = f'pose.bones["{bone}"].'
    bake_vec(arm, p + 'location', frames, L); bake_vec(arm, p + 'rotation_quaternion', frames, Q); bake_vec(arm, p + 'scale', frames, S)


def bake_visible(ob, frames, vis):
    """Step-visibility from a boolean per frame (also hides children only if you call it on them)."""
    v = [0. if x else 1. for x in vis]; bake_curve(ob, 'hide_render', 0, frames, v, 'CONSTANT'); bake_curve(ob, 'hide_viewport', 0, frames, v, 'CONSTANT')


def bake_verts(ob, name, frames_xyz, frame_start=0):
    """Per-frame vertex animation (constant topology): (F,N,3) in object space -> PC2 + Mesh Cache modifier, placed FIRST in the stack."""
    A = np.asarray(frames_xyz, dtype='<f4'); F, N, _ = A.shape; assert N == len(ob.data.vertices), (N, len(ob.data.vertices))
    os.makedirs(CACHE, exist_ok=True); raw = A.tobytes(); p = os.path.join(CACHE, f'{name}_{hashlib.blake2b(raw, digest_size=6).hexdigest()}.pc2')      # named by content and swapped in whole: several renders of one shot share it safely
    if not (os.path.exists(p) and os.path.getsize(p) == 32 + len(raw)):
        q = f'{p}.{os.getpid()}.tmp'
        with open(q, 'wb') as f: f.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, N, 0.0, 1.0, F)); f.write(raw)
        os.replace(q, p)
    m = ob.modifiers.get('Cache') or ob.modifiers.new('Cache', 'MESH_CACHE'); m.cache_format = 'PC2'; m.filepath = p; m.frame_start = frame_start; m.interpolation = 'LINEAR'
    ob.modifiers.move(ob.modifiers.find('Cache'), 0); return m


def look_at(eye, target, roll=0., up=(0, 0, 1)):
    """Camera matrix (4x4 numpy): -Z looks at the target. roll in degrees."""
    e = np.asarray(eye, float); f = np.asarray(target, float) - e; f /= np.linalg.norm(f); u = np.asarray(up, float)
    r = np.cross(f, u); n = np.linalg.norm(r); r = np.array([1., 0, 0]) if n < 1e-6 else r / n; u = np.cross(r, f)
    if roll: a = math.radians(roll); r, u = r * math.cos(a) + u * math.sin(a), -r * math.sin(a) + u * math.cos(a)
    M = np.eye(4); M[:3, 0] = r; M[:3, 1] = u; M[:3, 2] = -f; M[:3, 3] = e; return M
