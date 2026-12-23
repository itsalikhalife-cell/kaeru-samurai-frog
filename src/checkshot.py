"""Automatic animation checks for a shot: finds what the eye misses in a contact sheet.

    tools/bl src/checkshot.py s10 [--step 2] [--frames 0-71] [--asset frog] [--v]

Prints one line per problem with its frame range and the worst frame:
  STICK IN FROG     a chopstick passes through him (cm, body part, stick, distance s from its tip)
  STICK IN BOWL     a chopstick passes through porcelain or an egg
  FOOD IN FROG      he is inside a topping, the pad or the bowl
  HIDDEN            food, set or a stick stands between the lens and the frog (percentage hidden, by what)
  EYES HIDDEN       an eye that faces the lens is covered
  CROPPED           his head leaves the picture          OUT OF FRAME  he is not in the picture at all
  LENS TOO CLOSE    something is nearly touching (or inside) the camera
  SOFT              his head is out of focus (blur circle in pixels at 2560 wide)
  SKATING           a planted foot slides (cm per frame)  FLOATING  both feet hover just above what he should stand on
  POP               something jumps for a single frame, against the motion around it (cm; the camera in degrees). Checked on every frame, not near EVENTS
and a table of the EVENTS frames with the distance from the blade to each stick, and from each stick tip to the nearest surface.
Not every line is a mistake (a pinch IS a stick touching the frog): read them, look at the frame, decide."""
import sys, importlib, math, time
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from kaeru import core as C, rig as R
from kaeru.shot import Shot

a = sys.argv[sys.argv.index('--') + 1:]


def opt(n, d=None, flag=False):
    if n not in a: return d
    i = a.index(n)
    if flag: a.pop(i); return True
    v = a[i + 1]; del a[i:i + 2]; return v


step = int(opt('--step', 2)); frames = opt('--frames'); asset = opt('--asset'); verbose = opt('--v', False, True); sid = a[0]; t0 = time.time()
mod = importlib.import_module('kaeru.shots.' + sid); C.reset(); S = Shot(sid); S.mode = 'check'
if asset: _f = S.frog; S.frog = lambda *p, **k: _f(*p, **{**k, 'asset': asset})
mod.build(S); S.finished or S.finish(fx=False, light=False); sc = bpy.context.scene; fr = range(0, S.dur, step)
if frames: lo, _, hi = frames.partition('-'); fr = range(int(lo), int(hi or lo) + 1, step)
rng = np.random.default_rng(1); frog, st, ram, stage = S._frog, S._sticks, S._ramen, S._stage; print(f'[{sid}] built in {time.time() - t0:.0f}s', flush=True)


def shown(o):
    c = o
    if o.hide_render: return False
    return any(not L.exclude for L in [sc.view_layers[0].layer_collection]) and o.name in sc.objects


# -- who is who ------------------------------------------------------------------------------------------------------------------------
fobs = [o for o in frog.coll.all_objects if o.type == 'MESH' and o is not frog.sword and shown(o)] if frog else []
body = [o for o in fobs if not any(k in o.name.upper() for k in ('SAYA', 'RIBBON', 'TAIL', 'HACHI', 'CAPE', 'SASH', 'DEW', 'TEAR', 'WET', 'LOOSE'))]
solid, moving = {}, []
if ram:
    for o in [ram.bowl, ram.pad, getattr(ram, 'noodles', None)] + list(ram.toppings.values() if isinstance(ram.toppings, dict) else ram.toppings):
        if o is not None and o.type == 'MESH' and shown(o): solid[o.name] = o
sticks_ob = [o for o in sc.objects if o.type == 'MESH' and (o.name.startswith('STICK_') or o.name.startswith('FORK')) and shown(o)]
setobs = [o for o in (stage.coll.all_objects if stage else []) if o.type == 'MESH' and shown(o) and not any(k in o.name.upper() for k in ('HAZE', 'STEAM', 'GLOW', 'CARD', 'WINDOW'))]
keep = set(solid.values()) | set(sticks_ob) | set(setobs)
for o in sc.objects: o.hide_viewport = o.type == 'MESH' and o not in keep and o not in fobs and o is not (frog.sword if frog else None)
fr0 = fr[0]; sc.frame_set(fr0); dg = bpy.context.evaluated_depsgraph_get(); bvh = {}


def tree(o):
    k = o.name
    if k not in bvh: bvh[k] = BVHTree.FromObject(o, dg)
    return bvh[k]


# -- points on the frog, each with the bone that moves it --------------------------------------------------------------------------------
pts = {}
for o in body:
    n = len(o.data.vertices); m = min(n, max(60, int(2600 * n / max(1, sum(len(q.data.vertices) for q in body))))); idx = np.sort(rng.choice(n, m, replace=False)); nm = []
    for i in idx: g = sorted(((w.weight, o.vertex_groups[w.group].name) for w in o.data.vertices[int(i)].groups), reverse=True) if o.vertex_groups else []; nm.append(g[0][1] if g else o.name)
    pts[o.name] = (o, idx, nm)


def cloud():
    P, B = [], []
    for o, idx, nm in pts.values():
        if o.hide_viewport: continue
        e = o.evaluated_get(dg); me = e.to_mesh(); co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        if len(me.vertices) != len(o.data.vertices): ii = np.minimum(idx, len(me.vertices) - 1)
        else: ii = idx
        M = np.array(e.matrix_world); P.append(co[ii] @ M[:3, :3].T + M[:3, 3]); B += nm; e.to_mesh_clear()
    return np.concatenate(P), np.array(B)


def signed(o, P, reach=.7):
    """Signed distance (negative = inside) of points to object o, only where |d| < reach."""
    if o.hide_viewport: return np.full(len(P), 9.)                                    # switched off on this frame (C.bake_visible): it is not there
    T = tree(o); M = o.evaluated_get(dg).matrix_world; Mi = np.array(M.inverted()); q = P @ Mi[:3, :3].T + Mi[:3, 3]; bb = np.array(o.bound_box); lo, hi = bb.min(0) - reach, bb.max(0) + reach; D = np.full(len(P), 9.); near = np.nonzero(((q > lo) & (q < hi)).all(1))[0]
    for i in near:
        l, n, _, d = T.find_nearest(Vector(q[i]), reach)
        if l is not None: D[i] = d if (Vector(q[i]) - l).dot(n) >= 0 or not within(T, q[i]) else -d
    return D


def within(T, p):
    """Really inside a closed mesh? Two rays, both must cross the skin an odd number of times (open sheets fail this)."""
    for d in (Vector((.013, .021, 1.)), Vector((.71, -.69, .12))):
        d = d.normalized(); o = Vector(p); n = 0
        while n < 40:
            l, _, _, t = T.ray_cast(o, d)
            if l is None: break
            n += 1; o = l + d * 1e-4
        if n % 2 == 0: return False
    return True


ns = 60; Sax = np.linspace(0, 29.5, ns); prob = {}; hist = []; ev = {}; evs = sorted({(int(round(e[0])), e[1]) for e in getattr(mod, 'EVENTS', [])})          # events may fall between two frames (footsteps): look at the nearest one
have = lambda f: st is not None and getattr(st, 'M', True) is not None


def stick_axes(f):
    try: return {k: (np.array(st.tip(k, f), float), np.array(st.axis(k, f), float)) for k in 'ab'}
    except Exception: return {}


scale = getattr(st, 'scale', 1.) or 1. if st else 1.
if st and hasattr(st, 'ob'): scale = max(scale, float(max(o.delta_scale[0] for o in st.ob.values())))
rad = lambda s: np.array([float(st.radius(x)) for x in np.atleast_1d(s)]) * (1. if hasattr(st, 'rescale') else scale)
_rs = np.linspace(0, 30 * scale, 90); _rr = rad(_rs) if st else None


def log(kind, f, amount, what): prob.setdefault((kind, what), []).append((f, amount))


prev = None
for f in fr:
    sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
    if ram and ram.pad: bvh.pop(ram.pad.name, None)
    cam = sc.camera.evaluated_get(dg); CM = np.array(cam.matrix_world); eye = CM[:3, 3]; lens = cam.data.lens; h = 18. / lens; ax = stick_axes(f) if st else {}; P = B = None
    if frog and frog.out is not None:
        P, B = cloud(); q = (P - eye) @ CM[:3, :3]; w = -q[:, 2]; X, Y = q[:, 0] / (np.maximum(w, 1e-3) * h), q[:, 1] / (np.maximum(w, 1e-3) * h) * (2560 / 1072); inside = (w > 0) & (abs(X) < 1) & (abs(Y) < 1)
        for k, (t, d) in ax.items():
            s = (P - t) @ d; r = np.linalg.norm(P - t - s[:, None] * d, axis=1); pen = np.where((s > 0) & (s < _rs[-1]), np.interp(s, _rs, _rr) * .93 - r, -9)
            i = int(pen.argmax())
            if pen[i] > .04: log('STICK IN FROG', f, pen[i], f'stick {k} through {B[i]} (s={s[i]:.1f})' if verbose else f'stick {k}')
        for n, o in solid.items():
            if n.startswith(('NOOD', 'SCALL')): continue
            D = signed(o, P); i = int(D.argmin())
            if D[i] < -.05: log('FOOD IN FROG', f, -D[i], f'{n} in {B[i]}' if verbose else n)
        head = np.array(frog.world('head', f, (0, -.3, 2.7))); hq = CM[:3, :3].T @ (head - eye); hw = -hq[2]
        if inside.mean() < .02: log('OUT OF FRAME', f, 0, '')
        else:
            H = np.isin(B, ('head', 'jaw', 'eye.L', 'eye.R', 'lid.L', 'lid.R'))
            if H.any() and (~inside[H]).mean() > .12: log('CROPPED', f, 100 * (~inside[H]).mean(), '% of his head')
            # what stands between the lens and him
            for o in fobs + [frog.sword]: o.hide_viewport = True
            vl = bpy.context.view_layer; vl.update(); dg = bpy.context.evaluated_depsgraph_get(); sel = rng.choice(np.nonzero(inside)[0], min(160, int(inside.sum())), replace=False); by = {}; hid = 0
            for i in sel:
                v = Vector(P[i] - eye); L = v.length; ok, loc, _, _, ob, _ = sc.ray_cast(dg, Vector(eye), v / L, distance=max(.01, L - .12))
                if ok: hid += 1; by[ob.name] = by.get(ob.name, 0) + 1
            if hid / len(sel) > .30: log('HIDDEN', f, 100 * hid / len(sel), 'by ' + max(by, key=by.get))
            for sd in 'LR':
                b = f'eye.{sd}'
                if b in frog.solver.rest:
                    e = np.array(frog.world(b, f)); fw = np.array(frog.world(b, f, frog.solver.rest[b][:3, 3] + np.array([0, -1., 0]))) - e; v = eye - e
                    if fw @ v / np.linalg.norm(v) > .45:
                        p = e + fw * .55; g = Vector(p - eye); ok, loc, _, _, ob, _ = sc.ray_cast(dg, Vector(eye), g.normalized(), distance=max(.01, g.length - .1))
                        if ok: log('EYES HIDDEN', f, 0, f'{b} by {ob.name}')
            for o in fobs + [frog.sword]: o.hide_viewport = False
        if cam.data.dof.use_dof and hw > 0:
            fd = cam.data.dof.focus_distance; Rr = lens / (2000 * max(1e-3, cam.data.dof.aperture_fstop)); px = 2 * Rr * abs(hw - fd) / hw / (2 * fd * h) * 2560
            if px > 9 and inside.mean() > .05: log('SOFT', f, px, 'px blur on his head')
        # feet
        feet = {}
        for sd in 'LR':
            m = np.char.startswith(B.astype(str), f'foot.{sd}') | np.char.startswith(B.astype(str), f'toe') & np.char.endswith(B.astype(str), f'.{sd}')
            if not m.any(): continue
            Q = P[m]; gap = 9.
            for n in (ram.bowl, ram.pad) if ram else (): gap = min(gap, float(signed(n, Q, .5).min()))
            for k, (t, d) in ax.items(): s = (Q - t) @ d; r = np.linalg.norm(Q - t - s[:, None] * d, axis=1); gap = min(gap, float((r - np.interp(s, _rs, _rr)).min())) if ((s > 0) & (s < _rs[-1])).any() else gap
            feet[sd] = (Q.mean(0), gap)
        if prev is not None and prev[0] == f - step:
            for sd in feet:
                if sd in prev[1] and feet[sd][1] < .05 and prev[1][sd][1] < .05:
                    v = np.linalg.norm(feet[sd][0] - prev[1][sd][0]) / step
                    if v > .06: log('SKATING', f, v, f'foot {sd}')
        if feet and .06 < min(g for _, g in feet.values()) < .45: log('FLOATING', f, min(g for _, g in feet.values()), 'cm above the ground')
        prev = (f, feet)
    for o in solid.values():
        if (Vector(eye) - o.matrix_world.translation).length > 40: continue
        d = float(signed(o, eye[None], .5)[0])
        if d < .35: log('LENS TOO CLOSE', f, d, o.name)
    for k, (t, d) in ax.items():
        Q = np.concatenate([t + d * Sax[:, None] * scale]); Q = Q[np.linalg.norm(Q, axis=1) < 24]
        if len(Q) == 0: continue
        for n, o in solid.items():
            if n.startswith(('BOWL', 'EGG', 'NARU')):
                D = signed(o, Q, .6); i = int(D.argmin())
                if D[i] < 0: log('STICK IN BOWL', f, -D[i], f'stick {k} in {n}')
        s = float((eye - t) @ d); r = np.linalg.norm(eye - t - s * d)
        if 0 < s < _rs[-1] and r - np.interp(s, _rs, _rr) < .5: log('LENS TOO CLOSE', f, r - np.interp(s, _rs, _rr), f'stick {k}')
for e, name in evs:
    if e not in range(0, S.dur): continue
    sc.frame_set(e); dg = bpy.context.evaluated_depsgraph_get(); ax = stick_axes(e) if st else {}; L = []
    if ram and ram.pad: bvh.pop(ram.pad.name, None)
    for k, (t, d) in ax.items():
        if frog and frog.out is not None:
            W = np.array([frog.blade(e, u) for u in np.linspace(0, 1, 60)]); s = (W - t) @ d; r = np.linalg.norm(W - t - s[:, None] * d, axis=1) - np.interp(s, _rs, _rr); r = np.where((s > -.1) & (s < _rs[-1]), r, 99.); i = int(r.argmin()); L.append(f'blade-{k} {r[i]:+.2f} (u={i / 59:.2f}, s={s[i]:.1f})' if r[i] < 20 else f'blade-{k} far')
        near = sorted((abs(float(signed(o, t[None], .7)[0])), n) for n, o in solid.items()); L.append(f'tip {k} {near[0][0]:.2f} from {near[0][1]}' if near and near[0][0] < 9 else f'tip {k} free')
    ev[e, name] = L
# -- single-frame jumps: every point against the smooth path through its neighbours ----------------------------------------------------------
quiet = {e + d for e, _ in evs for d in (-1, 0, 1, 2)}; full = list(range(fr[0], fr[-1] + 1)); tr = {}
if frog and frog.out is not None:
    for n, b, p in (('head', 'head', (0, -.3, 2.7)), ('chest', 'chest', None), ('hips', 'hips', None), ('hand L', 'hand.L', None), ('hand R', 'hand.R', None), ('foot L', 'foot.L', None), ('foot R', 'foot.R', None)):
        if b in frog.solver.rest: tr[n] = np.array([frog.world(b, f, p) for f in full], float)
    tr['sword hilt'] = np.array([frog.blade(f, 0.) for f in full], float); tr['sword tip'] = np.array([frog.blade(f, 1.) for f in full], float)
if st:
    for k in 'ab':
        try: tr['stick ' + k + ' tip'] = np.array([st.tip(k, f) for f in full], float); tr['stick ' + k + ' high'] = np.array([st.point(k, f, 14.) for f in full], float)
        except Exception: pass
if getattr(S, 'cam_M', None): E0 = np.array([S.cam_M[f] for f in full], float); tr['camera'] = E0[:, :3, 3]; tr['camera aim'] = -E0[:, :3, 2] * 57.3
for n, X in tr.items():
    if len(X) < 7: continue
    V = np.linalg.norm(np.diff(X, axis=0), axis=1); lo = .5 if n.startswith('camera') else .12
    for i in range(2, len(X) - 2):
        if full[i] in quiet: continue
        r = float(np.linalg.norm(X[i] - (4 * (X[i - 1] + X[i + 1]) - X[i - 2] - X[i + 2]) / 6)); m = float(np.median(V[max(0, i - 3):i + 3]))
        if r > max(lo, 1.3 * m): log('POP', full[i], r, n)
print(f'[{sid}] checked {len(fr)} frames in {time.time() - t0:.0f}s\n')
order = ['STICK IN FROG', 'FOOD IN FROG', 'STICK IN BOWL', 'EYES HIDDEN', 'HIDDEN', 'OUT OF FRAME', 'CROPPED', 'LENS TOO CLOSE', 'SOFT', 'POP', 'SKATING', 'FLOATING']
for (kind, what), L in sorted(prob.items(), key=lambda t: (order.index(t[0][0]), -max(x for _, x in t[1]))):
    L.sort(); runs = [[L[0][0], L[0][0]]]
    for f, _ in L[1:]:
        if f - runs[-1][1] <= 2 * step: runs[-1][1] = f
        else: runs.append([f, f])
    w = max(L, key=lambda t: t[1]); print(f'{kind:15s} f{", ".join(f"{p}-{q}" if q > p else str(p) for p, q in runs)}   worst {w[1]:.2f} at f{w[0]}   {what}')
if not prob: print('no problems found')
if evs: print('\nEVENTS'); [print(f'  f{e:<4d}{n:12s} ' + '   '.join(L)) for (e, n), L in ev.items()]
