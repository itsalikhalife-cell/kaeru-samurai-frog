"""FROG B: THE WARLORD.  A 3.4 cm tree frog inside a full o-yoroi, sculpted, painted and laced entirely in code.
Run: tools/bl src/kaeru/frog_B.py            -> build/assets/frog_B.blend

Everything is modelled around the rest pose of rig.SKEL (root space, faces -Y, +X = his left). Left-side parts are built once and mirrored.
Names that rig.FrogRig knows: KABUTO*, BROW* = everything that comes off with the helmet (KABUTO bowl, neck guard and crest, KABUTO_band = red band and knot, KABUTO_dew, BROW).
The skull under the bowl is cut away, so bare-headed shots belong to the film's hero (hero.py), which is built from the parts in this file.
"""
import sys, json, math, time
import numpy as np
from kaeru import core as C, rig as R, anim as A

D2 = math.pi / 180
K = R.SKEL
EYE = np.array(K['eye'], float)                      # left eye centre
RE = R.rz(K['eye_yaw'])                              # left eye frame: columns = eye axes in root space, -Y looks out
R_BALL, R_CORNEA, R_LID_I, R_LID_O, R_SOCKET, R_MOUND = .382, .414, .418, .447, .453, .493
R_IRIS = .340                                        # radius of the iris disc


# ---- small maths ------------------------------------------------------------------------------------------------------------
def sstep(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def gauss(d, s): return np.exp(-(np.asarray(d) / s) ** 2)
def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def curve(xs, ys, n=1500):
    """Smooth monotone-ish cubic through the points, returned as a fast lookup."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float); h = np.diff(xs); d = np.diff(ys) / h; m = np.zeros(len(xs)); m[1:-1] = np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-12), 0.)
    g = np.linspace(xs[0], xs[-1], n); i = np.clip(np.searchsorted(xs, g, 'right') - 1, 0, len(h) - 1); u = (g - xs[i]) / h[i]
    v = (2 * u ** 3 - 3 * u ** 2 + 1) * ys[i] + (u ** 3 - 2 * u ** 2 + u) * h[i] * m[i] + (-2 * u ** 3 + 3 * u ** 2) * ys[i + 1] + (u ** 3 - u ** 2) * h[i] * m[i + 1]
    return lambda x: np.interp(x, g, v)


def spline(P, n, closed=False):
    """Centripetal-ish Catmull-Rom through control points, resampled to n points of equal arc length."""
    P = np.asarray(P, float); Q = np.concatenate([P[-2:], P, P[:3]]) if closed else np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]]); out = []
    lo, hi = (2, 2 + len(P)) if closed else (1, len(P))
    for i in range(lo, hi):
        a, b, c, d = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]; u = np.linspace(0, 1, 24, endpoint=False)[:, None]; out.append(.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (-a + 3 * b - 3 * c + d) * u ** 3))
    if not closed: out.append(P[-1:])
    X = np.concatenate(out); Y = np.concatenate([X, X[:1]]) if closed else X; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]); g = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(g, s, Y[:, k]) for k in range(Y.shape[1])], 1)


# ---- mesh accumulation ----------------------------------------------------------------------------------------------------------
class Part:
    """Verts + faces (list of arrays/tuples of any size) + per-vertex uv/attributes/weights + one material name per face block."""
    def __init__(s): s.V, s.F, s.M, s.UV, s.A, s.W, s.n = [], [], [], [], {}, {}, 0

    def add(s, V, F, mat, w=None, uv=None, **attrs):
        V = np.asarray(V, float).reshape(-1, 3); n = len(V); F = [F] if isinstance(F, np.ndarray) else ([np.asarray(f)[None] for f in F] if isinstance(F, list) and (not F or not isinstance(F[0], np.ndarray)) else F)
        for f in F:
            if len(f): s.F.append(np.asarray(f, int) + s.n); s.M.append(mat)
        s.V.append(V); s.UV.append(np.zeros((n, 2)) if uv is None else np.asarray(uv, float))
        w = {} if w is None else ({w: np.ones(n)} if isinstance(w, str) else w)
        for D, src in ((s.W, w), (s.A, attrs)):
            for k in set(D) | set(src):
                v = src.get(k); old = D.get(k)
                if v is None: v = np.zeros((n,) + np.asarray(old[0]).shape[1:])
                v = np.asarray(v, float); v = np.broadcast_to(v, (n,)) if v.ndim == 0 else v
                if old is None: D[k] = [np.zeros((s.n,) + v.shape[1:])] if s.n else []
                D[k].append(v)
        s.n += n; return s

    def flat(s): return np.concatenate(s.V), np.concatenate(s.UV), {k: np.concatenate(v) for k, v in s.A.items()}, {k: np.concatenate(v) for k, v in s.W.items()}

    def mirror(s):
        """The right-hand twin: x -> -x, faces flipped, bones .L -> .R"""
        o = Part(); o.n = s.n; V, UV, A_, W = s.flat(); o.V = [V * [-1, 1, 1]]; o.UV = [UV]; o.F = [f[:, ::-1] for f in s.F]; o.M = list(s.M); o.A = {k: [v * [-1, 1, 1] if k == 'rest' else v] for k, v in A_.items()}
        o.W = {(k[:-2] + '.R' if k.endswith('.L') else k): [v] for k, v in W.items()}; return o

    def tris(s): return sum(len(f) * (f.shape[1] - 2) for f in s.F)

    def build(s, name, B, bone=None, sharp=None, smooth=True, rest=True):
        import bpy
        V, UV, AT, W = s.flat(); me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel()); mats = list(dict.fromkeys(s.M)); mi = np.concatenate([np.full(len(f), mats.index(m)) for f, m in zip(s.F, s.M)])
        L = np.concatenate([f.ravel() for f in s.F]).astype(np.int32); sz = np.concatenate([np.full(len(f), f.shape[1]) for f in s.F]); me.loops.add(len(L)); me.loops.foreach_set('vertex_index', L); me.polygons.add(len(sz)); me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(sz)[:-1]]).astype(np.int32))
        for m in mats: me.materials.append(B.mats[m])
        me.polygons.foreach_set('material_index', mi.astype(np.int32)); me.update(calc_edges=True)
        l = me.uv_layers.new(name='UVMap'); l.uv.foreach_set('vector', UV[L].astype(np.float32).ravel())
        if rest and 'rest' not in AT: AT['rest'] = V
        for k, v in AT.items(): C.set_attr(me, k, v)
        if me.validate(): print('  [warn] mesh fixed by validate:', name)
        if smooth: me.shade_smooth()
        if sharp: me.set_sharp_from_angle(angle=math.radians(sharp))
        ob = C.link(bpy.data.objects.new(name, me), B.coll); B.bind(ob, bone if bone else W); B.tris[name] = s.tris(); return ob


def grid(nu, nv, cu=False, cv=False, o=0):
    """Quads of an (nu,nv) vertex grid stored row-major as [u*nv+v]; cu/cv close the grid."""
    i, j = np.meshgrid(np.arange(nu if cu else nu - 1), np.arange(nv if cv else nv - 1), indexing='ij'); i, j = i.ravel(), j.ravel(); a, b = (i + 1) % nu, (j + 1) % nv
    return np.stack([i * nv + j, a * nv + j, a * nv + b, i * nv + b], 1) + o


def compact(V, F, keep, *arrs):
    """Drop faces whose vertices are not all in `keep` and squeeze out unused vertices."""
    F = [f[keep[f].any(1)] for f in F]; used = np.zeros(len(V), bool)
    for f in F: used[f.ravel()] = True
    m = np.cumsum(used) - 1; return (V[used], [m[f] for f in F]) + tuple(a[used] for a in arrs)


# ---- SDF helpers ----------------------------------------------------------------------------------------------------------------
def grad(fn, P, e=.004):
    G = np.stack([fn(P + np.eye(3, dtype=np.float32)[k] * e) - fn(P - np.eye(3, dtype=np.float32)[k] * e) for k in range(3)], -1); return G / (2 * e)


def project(fn, V, it=3, mx=.02):
    """Newton steps onto the zero set, so refined vertices sit on the true sculpt instead of the voxel facets."""
    V = V.astype(np.float32)
    for _ in range(it): d = fn(V); g = grad(fn, V); s = -(d / ((g * g).sum(-1) + 1e-3))[:, None] * g; l = np.linalg.norm(s, axis=1, keepdims=True); V = V + s * np.minimum(1, mx / (l + 1e-9))
    return V.astype(float)


def refine(V, Q, mask, rest=()):
    """Split masked quads 1->4. Neighbours receive the edge midpoints in their loop (n-gons), so there are no T-junctions."""
    Q = np.asarray(Q, np.int64); n = len(V); S_, U = Q[mask], Q[~mask]; E = np.sort(np.stack([S_, np.roll(S_, -1, 1)], -1).reshape(-1, 2), 1); uk, inv = np.unique(E[:, 0] * n + E[:, 1], return_inverse=True)
    mid = .5 * (V[uk // n] + V[uk % n]); cen = V[S_].mean(1); mi = n + inv.reshape(-1, 4); ci = n + len(uk) + np.arange(len(S_)); V2 = np.concatenate([V, mid, cen])
    new = np.concatenate([np.stack([S_[:, k], mi[:, k], ci, mi[:, (k + 3) % 4]], 1) for k in range(4)])
    e = np.sort(np.stack([U, np.roll(U, -1, 1)], -1), -1); kk = e[..., 0] * n + e[..., 1]; pos = np.searchsorted(uk, kk).clip(0, len(uk) - 1); hit = uk[pos] == kk; plain = U[~hit.any(1)]; ng = {}
    for f, h, p in zip(U[hit.any(1)], hit[hit.any(1)], pos[hit.any(1)]):
        l = []
        for k in range(4):
            l.append(f[k])
            if h[k]: l.append(n + p[k])
        ng.setdefault(len(l), []).append(l)
    return V2, np.concatenate([new, plain]), [np.array(v) for v in ng.values()] + list(rest)


# ---- HEAD ------------------------------------------------------------------------------------------------------------------------
PHC, AXY = 51 * D2, .15                              # azimuth of the mouth corners, y of the vertical axis azimuths are measured around
_mz = curve([0, .3, .6, .82, 1., 1.18, 1.5, 5.], [2.408, 2.398, 2.400, 2.444, 2.522, 2.570, 2.580, 2.580])
_bz = curve([0, .3, .6, .82, 1., 1.15, 1.45, 1.9, 2.5, 5.], [2.408, 2.398, 2.400, 2.444, 2.522, 2.535, 2.40, 2.02, 1.62, 1.50])     # where green meets cream: the lip line, then down behind the jaw
H0, MAG, BB, EPS = .045, 2.4, .10, .0010; AA = BB * (1 - 1 / MAG)


def mouth_t(P): return np.arctan2(np.abs(P[..., 0]), -(P[..., 1] - AXY)) / PHC     # 0 = centre of the mouth, 1 = its corner
def mouth_z(t): return _mz(t)


def unwarp(Ps):
    """Sculpt space -> rest space. In sculpt space the lips are held apart and the mouth line is magnified; undoing it closes the lips exactly."""
    t = mouth_t(Ps); zm = mouth_z(t).astype(np.float32); h = (H0 * np.sqrt(np.clip(1 - t * t, 0, 1))).astype(np.float32); d = Ps[..., 2] - zm; a = np.abs(d); q = np.maximum(a - h, 0); q = q - AA * (1 - np.exp(-q / BB))
    dr = np.sign(d) * (q + EPS * np.clip(a / (h + 1e-5), 0, 1)); return np.stack([Ps[..., 0], Ps[..., 1], zm + dr], -1), t, d, h


def eye_local(P):
    """Coordinates in the (left, mirrored) eye frame."""
    Q = np.stack([np.abs(P[..., 0]), P[..., 1], P[..., 2]], -1) - EYE.astype(np.float32); return Q @ RE.astype(np.float32)


def eye_open(l):
    """Signed angular distance (radians) to the skin opening around the eye; negative inside the opening."""
    r = np.linalg.norm(l, axis=-1) + 1e-6; ang = np.arccos(np.clip(-l[..., 1] / r, -1, 1)); psi = np.arctan2(l[..., 2], l[..., 0]); s = np.sin(psi); c = np.cos(psi)
    lim = np.where(s > 0, 1 / np.sqrt((c / 73) ** 2 + (s / 70) ** 2), 1 / np.sqrt((c / 73) ** 2 + (s / 41) ** 2)) * D2; return ang - lim, r


def head_base(P):
    Q = np.stack([np.abs(P[..., 0]), P[..., 1], P[..., 2]], -1); E = C.sd_ellipsoid
    d = E(P, (0, -.03, 2.49), (1.07, .87, .41))
    d = C.smin(d, E(P, (0, -.42, 2.50), (.80, .63, .245)), .16)
    d = C.smin(d, E(P, (0, -.12, 2.31), (1.00, .82, .25)), .12)
    d = C.smin(d, E(Q, (.79, -.35, 2.42), (.33, .38, .27)), .13)
    d = C.smin(d, E(P, (0, -.26, 2.12), (.66, .54, .23)), .16)
    d = C.smin(d, E(Q, (.595, -.225, 2.960), (R_MOUND, .56, R_MOUND + .020)), .13)
    return C.smin(d, C.sd_capsule(P, (0, .02, 2.10), (0, .03, 1.60), .46, .40), .16)


class Head:
    """Sculpts, paints and weights the head skin."""
    def __init__(s, vox=.0305):
        t0 = time.time(); g = np.linspace(0, 1.6, 200); s.tab_t = g; lo, hi = np.full(200, .5), np.full(200, 1.5)      # radius of the un-lipped head along the mouth line
        for _ in range(26): m = (lo + hi) / 2; a = g * PHC; d = head_base(np.stack([m * np.sin(a), AXY - m * np.cos(a), mouth_z(g)], -1).astype(np.float32)); hi = np.where(d > 0, m, hi); lo = np.where(d > 0, lo, m)
        s.tab_r = (lo + hi) / 2; V, Q = C.sdf_mesh(s.sculpt, (-1.2, -1.24, 1.60), (1.2, .92, 3.68), vox); V = C.smooth_mesh(V, Q, 2); V = project(s.sculpt, V, 2)
        cen = V[Q].mean(1); Lc = eye_local(cen); op, rr = eye_open(Lc); _, tt, dd, hh = unwarp(cen.astype(np.float32)); near_eye = (rr < .60) & (op > -.10) & (op < .24); near_lip = (np.abs(dd) < .105) & (tt < 1.15) & (s.skin_depth(cen) < .085); near_nos = np.linalg.norm(np.abs(cen * [1, 0, 0]) + cen * [0, 1, 1] - s.sculpt_pt(NOSTRIL), axis=1) < .13
        V, Q, N = refine(V, Q, near_eye | near_lip | near_nos); V = project(s.sculpt, V, 3); cen = V[Q].mean(1); V, Q, N = refine(V, Q, np.linalg.norm(np.abs(cen * [1, 0, 0]) + cen * [0, 1, 1] - s.sculpt_pt(NOSTRIL), axis=1) < .075, N); V = project(s.sculpt, V, 3)
        s.Vs = V; P, t, d, h = unwarp(V.astype(np.float32)); keep = (np.linalg.norm(eye_local(P), axis=1) > .395) & (P[:, 2] > 1.70) & ~(((P[:, 0] / .80) ** 2 + ((P[:, 1] - .62) / .20) ** 2 < 1) & (P[:, 2] > 2.80)); dep = s.skin_depth(P.astype(np.float32), rest=True)
        s.V, s.F, s.t, s.d, s.dep = compact(P.astype(float), [Q] + N, keep, t, d, dep); s.nv = len(s.V); print(f'  head: {s.nv} verts, {sum(len(f) * (f.shape[1] - 2) for f in s.F)} tris, {time.time() - t0:.1f}s')

    def sculpt_pt(s, p):
        """Rest point (away from the mouth) -> sculpt space."""
        p = np.asarray(p, float); z = p[2] - mouth_z(mouth_t(p)); return np.array([p[0], p[1], p[2] + np.sign(z) * (AA * (1 - math.exp(-abs(z) / BB)))])

    def skin_depth(s, P, rest=False):
        """How far under the un-carved head surface a point lies."""
        P = P.astype(np.float32); return -head_base(P if rest else unwarp(P)[0])

    def sculpt(s, Ps):
        P, t, d, h = unwarp(Ps); D = head_base(P); a = np.abs(d); dz = P[..., 2] - mouth_z(t); rho = np.hypot(P[..., 0], P[..., 1] - AXY); rs = np.interp(t, s.tab_t, s.tab_r); f = np.clip(1.08 - t, 0, 1) ** .35
        for c, r_, sink in ((.046, .052, .024), (-.050, .054, .036)): D = C.smin(D, np.hypot(rho - (rs - sink), dz - c) - r_ * f, .035)     # upper and lower lip rolls
        D = C.smin(D, s.rim(P), .07); l = eye_local(P); op, r = eye_open(l)
        cav = np.maximum(r - R_SOCKET, np.arccos(np.clip(-l[..., 1] / (r + 1e-6), -1, 1)) * r - 87 * D2 * r); D = C.smax(D, -cav, .030); D = C.smax(D, -np.where(r > .25, C.smax(op * r, r - .565, .06), 1.), .050)
        slit = np.where(t < 1, a - h, np.hypot(a, (t - 1) * PHC)); slit = np.maximum(slit, P[..., 1] + .10); D = C.smax(D, -slit, .050)
        D = C.smax(D, -C.sd_ellipsoid(P, (0, -.40, 2.395), (.70, .46, .115)), .02)
        q = np.stack([np.abs(P[..., 0]), P[..., 1], P[..., 2]], -1); D = C.smin(D, C.sd_ellipsoid(q, NOSTRIL, (.062, .036, .040)), .075); D = C.smax(D, -C.sd_ellipsoid(nos_local(q), (0, 0, 0), (.032, .062, .0145)), .012)
        return D

    def rim(s, P):
        """Fleshy orbital fold around the eye opening."""
        l = eye_local(P); op, r = eye_open(l); return np.where(r > .25, np.hypot((op - .15) * r, r - .462) - .034, 1.)

    def paint(s):
        """Vertex paint: R belly coordinate (.5 = the green/cream border), G dark markings, B mouth lining, A blush."""
        V = s.V; X = np.abs(V[:, 0]); dz = V[:, 2] - _bz(s.t); w = .035 + .13 * sstep(.95, 1.5, s.t); belly = np.clip(.5 - .17 * np.tanh(dz / .002) * (1 - sstep(.98, 1.25, s.t)) - .5 * dz / w, 0, 1); q = np.stack([X, V[:, 1], V[:, 2]], 1)
        def cap(a, b, r0, r1): a, b = np.array(a), np.array(b); h = np.clip(((q - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1); return 1 - sstep(.35, 1.0, np.linalg.norm(q - a - h[:, None] * (b - a), axis=1) / (r0 + (r1 - r0) * h))
        mark = np.maximum.reduce([cap((1.06, -.40, 2.68), (1.04, .30, 2.56), .10, .20), .85 * cap((0, -.74, 2.76), (0, -.30, 2.92), .05, .17), .8 * cap((.62, .02, 3.42), (.60, .30, 3.1), .14, .2)])
        lining = sstep(.028, .085, s.dep) * (s.t < 1.1) * (np.abs(s.d) < .5) * sstep(.52, .60, np.linalg.norm(eye_local(V), axis=1)); nl = nos_local(q); lining = np.maximum(lining, 1.6 * sstep(3.4, 1.8, (nl[:, 0] / .032) ** 2 + (nl[:, 2] / .0145) ** 2) * (np.abs(nl[:, 1]) < .11) * sstep(-.004, .006, s.dep)); blush = gauss(np.linalg.norm((q - [.90, -.56, 2.345]) / [1, 1, .72], axis=1), .165) * (dz < 0)
        return np.stack([belly, mark, lining, blush], 1)

    def weights(s):
        V, t, d = s.V, s.t, s.d; X = np.abs(V[:, 0]); sg = V[:, 0]; low = (d < 0).astype(float); below = np.maximum(mouth_z(t) - V[:, 2], 0); te = np.clip(t * (1 - .22 * sstep(0, .30, below)), 0, 1)
        jaw = low * (1 - te ** 2.6) ** 1.15 * sstep(.12, -.25, V[:, 1]) * (.25 + .75 * sstep(1.84, 2.12, V[:, 2])); inner = sstep(.10, .2, s.dep); back = sstep(-.22, .06, V[:, 1]); jaw = jaw * (1 - inner * back)
        s.surf_in = inner; W = {}; rem = np.ones(len(V)); mc = np.array([.83, -.56, 2.50])
        for q, g in R.SIDES:
            side = sstep(-.12, .12, sg * g); p = V * [g, 1, 1]
            W['mcorner.' + q] = .92 * gauss(np.linalg.norm((p - mc) / [1, 1.1, .85], axis=1), .235) * side; W['cheek.' + q] = .80 * gauss(np.linalg.norm(p - np.array(K['cheek']) - [.06, .02, .02], axis=1), .27) * side * (1 - W['mcorner.' + q])
        W['throat'] = .92 * gauss(np.linalg.norm((V - np.array(K['throat']) - [0, 0, .04]) / [1.25, 1, .9], axis=1), .34) * low * (1 - .6 * inner); tot = sum(W.values()); k = np.where(tot > .95, .95 / np.maximum(tot, 1e-9), 1.)
        for b in W: W[b] = W[b] * k
        rem = 1 - sum(W.values()); ch = sstep(2.04, 1.80, V[:, 2]) * (1 - inner); W['chest'] = rem * ch; W['jaw'] = rem * (1 - ch) * jaw; W['head'] = rem * (1 - ch) * (1 - jaw); return W


NOSTRIL = (.168, -.925, 2.650)


def nos_local(q):
    """Nostril slit coordinates (q already mirrored to x>0): x along the slit, y into the head, z across."""
    return (np.asarray(q) - np.array([.172, -.935, 2.664], np.float32)) @ (R.rz(-16) @ R.rx(-34) @ R.ry(30)).astype(np.float32)


def eye2rest(p): return p @ RE.T + EYE


def eyeball(B):
    """Sclera + recessed iris dish. The painter is the shader, driven by 'eyeco' (eye-local coordinates)."""
    fl = math.asin(R_IRIS / R_BALL); ph = np.concatenate([np.linspace(100 * D2, fl + .03, 12), [fl + .008]]); pr = [(R_BALL * math.sin(a), -R_BALL * math.cos(a)) for a in ph]; yl = -R_BALL * math.cos(fl)
    pr += [(R_IRIS * k, yl + .004 + .052 * (1 - k ** 2.0) ** .9) for k in (.995, .97, .93, .87, .79, .70, .60, .50, .40, .30, .20, .10, .001)]
    pr = np.array(pr); n = 72; a = np.linspace(0, 2 * np.pi, n, endpoint=False); p = np.stack([pr[:, None, 0] * np.cos(a), np.broadcast_to(pr[:, None, 1], (len(pr), n)), pr[:, None, 0] * np.sin(a)], -1).reshape(-1, 3)
    P = Part(); P.add(eye2rest(p), grid(len(pr), n, cv=True)[:, ::-1], 'eye', 'eye.L', eyeco=p); return P


def cornea(B):
    ph = np.linspace(96 * D2, 1e-3, 24); r = R_BALL + .006 + (R_CORNEA - R_BALL - .006) * (1 - sstep(20 * D2, 60 * D2, ph)); n = 60; a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.stack([(r * np.sin(ph))[:, None] * np.cos(a), np.repeat((-r * np.cos(ph))[:, None], n, 1), (r * np.sin(ph))[:, None] * np.sin(a)], -1).reshape(-1, 3); P = Part(); P.add(eye2rest(p), grid(len(ph), n, cv=True)[:, ::-1], 'cornea', 'eye.L'); return P


def lid(edge, span, sg, bone, Ro=R_LID_O, Ri=R_LID_I, nu=50, fold=14., crease=.010, lip=.0075, lash=1.7, tone=1., rows=6):
    """Thick spherical skin shell that slides over the eyeball about the eye's X axis. edge(u) = elevation (deg) of its free edge, u 0..1 across from the outer pole to the inner."""
    u = np.linspace(.012, .988, nu); a = u * np.pi; rr = (Ro - Ri) / 2; Rm = (Ro + Ri) / 2; bc = rr / Rm / D2; prof = []
    for b in np.concatenate([30 + (span - 30) * np.linspace(1, 0, rows) ** (1.35 if rows > 6 else 1.), np.linspace(26, bc + 5.5, 9), bc + np.array([3.8, 2.6, 1.3, 0.])]): prof.append((b, Ro, .30 * float(sstep(lash + 1.0, 0., b - bc))))
    for s_ in np.linspace(15, 165, 8): prof.append((bc - bc * math.sin(s_ * D2), Rm + rr * math.cos(s_ * D2), .30 + .60 * s_ / 180))
    for b in (bc, 8., 24.): prof.append((b, Ri, 1.))
    pf = np.array(prof); be = pf[:, 0][None]; Rr = np.repeat(pf[:, 1][None], nu, 0).copy(); f = fold * (.80 + .25 * np.sin(a))[:, None]
    sa = np.sin(a)[:, None]; bump = lip * gauss(be - 5.0, 4.0) * sa ** (1.5 if sg < 0 else .5) + crease * (.6 * gauss(be - f - 6., 4.5) - gauss(be - f, 2.2)) * sa ** 2; Rr += np.where(pf[:, 1] > Rm, bump, 0.)      # the crease dies out toward the corners, where the lip of the lower lid passes under it
    th = (edge(u)[:, None] + sg * be) * D2
    p = np.stack([Rr * np.cos(a)[:, None], -Rr * np.sin(a)[:, None] * np.cos(th), Rr * np.sin(a)[:, None] * np.sin(th)], -1); F = grid(nu, len(pf)); F = F if sg < 0 else F[:, ::-1]
    V = eye2rest(p.reshape(-1, 3)); rim = np.repeat(pf[:, 2][None], nu, 0).ravel(); uv = np.stack([np.repeat(a[:, None], len(pf), 1), np.repeat(be, nu, 0) * D2], -1).reshape(-1, 2) * Ro
    P = Part(); P.add(V, F, 'lid', bone, uv, paint=np.stack([np.zeros(len(V)), np.full(len(V), .16) + .14 * sstep(26, 4, np.repeat(be, nu, 0).ravel()), rim * .0, np.zeros(len(V))], 1), rim=rim * tone); return P


def meniscus(edge):
    """The bead of tears along the lower lid."""
    u = np.linspace(.10, .90, 56); a = u * np.pi; th = (edge(u) + 1.2) * D2; r = R_LID_I + .001; c = np.stack([r * np.cos(a), -r * np.sin(a) * np.cos(th), r * np.sin(a) * np.sin(th)], 1); V, F, _ = C.tube(c, .0105 * np.sin(a) ** .6, 8, caps=False); P = Part(); P.add(eye2rest(V), F, 'cornea', 'lidL.L'); return P


def tongue(B):
    n, m = 56, 30; u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(.02, np.pi - .02, m), indexing='ij'); x, y, z = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)
    k = (np.abs(x) ** 3 + np.abs(y) ** 3 + 1e-9) ** (1 / 3) / np.maximum(np.hypot(x, y), 1e-6); X, Y = x / np.maximum(k, .8), y / np.maximum(k, .8); up = (z > 0) * z; tz = .062 * np.sign(z) * np.abs(z) ** .75 - .030 * gauss(X, .13) * up * sstep(.9, .2, np.abs(Y)) + .022 * gauss(np.hypot(X, Y) - .82, .16) * up
    P = np.stack([.45 * X, -.44 + .37 * Y, 2.372 + tz + .035 * sstep(-.45, -1, Y)], -1).reshape(-1, 3); w = sstep(.05, -.28, P[:, 1]); p = Part(); p.add(P, grid(n, m, cu=True), 'tongue', {'jaw': w, 'head': 1 - w}); return p


# ---- LIMBS ------------------------------------------------------------------------------------------------------------------------
FING = [(.082, 13.), (.0, 0.), (-.082, -13.)]         # lateral offset at the knuckle (towards the thumb +), fan angle
TOES = [(-36., .40, .068), (-12., .50, .074), (11., .50, .074), (35., .41, .068)]     # fan angle, length past the ball, pad radius


class Limbs:
    """Arms, hands, legs, feet and the torso skin (the torso is hidden by the armour, it only closes the joints). Left half is modelled, right is the mirror."""
    def __init__(s, S):
        r = S.rest; j = lambda b: r[b][:3, 3]; s.S = S; s.sh, s.el, s.wr = j('uparm.L'), j('loarm.L'), j('hand.L'); H = r['hand.L'][:3, :3]; s.hF, s.hP, s.hT = H[:, 1], H[:, 2], -H[:, 0]; s.Hm = np.stack([s.hT, s.hF, s.hP], 1)
        s.hj, s.kn, s.an = j('thigh.L'), j('shin.L'), j('foot.L'); s.Fm = r['foot.L'][:3, :3]; s.ball = j('toes.L').copy(); s.ball[2] = 0; s.sole = np.array(K['foot'], float)

    def arm(s, P):
        E, cap = C.sd_ellipsoid, C.sd_capsule; u = unit(s.el - s.sh); l = unit(s.wr - s.el)
        d = cap(P, s.sh - u * .06, s.el, .148, .108); d = C.smin(d, E(P, s.sh + u * .22, (.135, .135, .22), frame(u)), .06); d = C.smin(d, cap(P, s.el, s.wr, .102, .076), .07); return C.smin(d, E(P, s.el + l * .20, (.128, .122, .20), frame(l)), .06)

    def hand(s, P):
        E, cap = C.sd_ellipsoid, C.sd_capsule; h = (P - s.wr.astype(np.float32)) @ s.Hm.astype(np.float32); d = E(h, (.0, .125, .0), (.132, .165, .068)); d = C.smin(d, cap(h, (0, -.06, 0), (0, .10, 0), .076, .080), .06); d = C.smin(d, E(h, (.085, .085, .022), (.062, .095, .055)), .05)
        for a, fan in FING:
            dr = np.array([math.sin(fan * D2), math.cos(fan * D2), 0]); k = np.array([a, .205, .0]); L = .345 if a == 0 else .315; tip = k + dr * L; f = cap(h, k - dr * .03, tip, .050, .038); f = C.smin(f, E(h, k + dr * .195, (.052, .05, .050)), .03)
            f = C.smin(f, E(h, tip + dr * .015 + np.array([0, 0, .004]), (.074, .068, .046), R.rz(-fan)), .030); d = C.smin(d, f, .038)
        web = np.maximum(np.abs(h[..., 2]) - .011, np.maximum(np.hypot(h[..., 0], h[..., 1] - .10) - .235, .12 - h[..., 1])); d = C.smin(d, C.smax(web, np.abs(h[..., 0]) - .15, .03), .035)
        tb = np.array([.085, .075, .012]); td = unit([.66, .75, .10]); tt = tb + td * .265; f = cap(h, tb, tt, .052, .040); f = C.smin(f, E(h, tt + td * .012, (.066, .062, .045), R.rz(-41)), .03); return C.smin(d, f, .05)

    def leg(s, P):
        E, cap = C.sd_ellipsoid, C.sd_capsule; u = unit(s.kn - s.hj); l = unit(s.an - s.kn); back = unit(np.cross(np.cross(l, u), l))
        d = cap(P, s.hj - u * .02, s.kn, .215, .128); d = C.smin(d, E(P, s.hj + u * .24 + np.array([.03, 0, .02]), (.215, .200, .30), frame(u)), .08); d = C.smin(d, cap(P, s.kn, s.an, .122, .078), .06); return C.smin(d, E(P, s.kn + l * .20 - back * .03, (.128, .125, .20), frame(l)), .06)

    def foot(s, P):
        E, cap = C.sd_ellipsoid, C.sd_capsule; q = (P - s.sole.astype(np.float32)) @ s.Fm.astype(np.float32); B_ = -K['ball']     # foot frame: -y towards the toes
        d = cap(q, (0, .01, .155), (0, -.05, .085), .080, .078); d = C.smin(d, E(q, (0, .035, .075), (.078, .090, .074)), .05); d = C.smin(d, E(q, (0, -.21, .066), (.108, .25, .062)), .05); d = C.smin(d, E(q, (0, B_ + .02, .052), (.150, .115, .050)), .05)
        for fan, L, pr in TOES:
            dr = np.array([math.sin(fan * D2), -math.cos(fan * D2), 0.]); k = np.array([fan / 36 * .085, B_ - .005, .050]); tip = k + dr * L * .88 + np.array([0, 0, -.006]); f = cap(q, k, tip, .044, .033); f = C.smin(f, E(q, k + dr * L * .46, (.042, .06, .040), R.rz(fan)), .03)
            f = C.smin(f, E(q, tip + dr * .015 + np.array([0, 0, -.002]), (pr, pr * .96, .043), R.rz(fan)), .028); d = C.smin(d, f, .035)
        x, y = q[..., 0], -(q[..., 1] - B_); rr = np.hypot(x, y); ang = np.arctan2(x, y) / D2; lim = .235 + .055 * np.cos(ang * 2 * math.pi / 23.5); web = np.maximum(np.maximum(np.abs(q[..., 2] - .034) - .010, rr - lim), np.maximum(np.abs(ang) - 37, 0) * D2 * rr); web = np.where(y > -.02, web, 1.); d = C.smin(d, web, .030)
        return C.smax(d, -q[..., 2] + .002, .012)

    def torso(s, P): return C.smin(C.smin(C.sd_ellipsoid(P, (0, .02, 1.42), (.46, .36, .42)), C.sd_ellipsoid(P, (0, .05, 1.00), (.43, .36, .30)), .12), C.sd_capsule(P, (0, 0, 1.6), (0, 0, 1.9), .36, .34), .1)
    def upper(s, P): return C.smin(s.arm(P), s.hand(P), .045)
    def lower(s, P): return C.smin(s.leg(P), s.foot(P), .055)

    def mesh(s, fn, lo, hi, vox, fine):
        V, Q = C.sdf_mesh(fn, lo, hi, vox); V = C.smooth_mesh(V, Q, 2); V = project(fn, V, 2); m = fine(V[Q].mean(1)); V, Q, N = refine(V, Q, m); return project(fn, V, 3), [Q] + N

    def build(s, B):
        # ---- arm
        V, F = s.mesh(s.upper, (.25, -.75, .45), (2.15, .42, 2.0), .0315, lambda c: ((c - s.wr) @ s.hF) > -.03); h = (V - s.wr) @ s.Hm; W = {}
        sd = lambda p, a, b, w: sstep(-w, w, (p - a) @ b); u, l = unit(s.el - s.sh), unit(s.wr - s.el); we = sd(V, s.el, unit(u + l), .105); wh = sd(V, s.wr + s.hF * .02, s.hF, .075); wc = 1 - sstep(-.10, .16, (V - s.sh) @ u)
        tb = np.array([.085, .075, .012]); td = unit([.66, .75, .10]); al = (h - tb) @ td; off = np.linalg.norm(h - tb - np.clip(al, 0, .3)[:, None] * td, axis=1); dF = np.min([np.linalg.norm(h - [a, .205, 0] - np.clip((h - [a, .205, 0]) @ [math.sin(f * D2), math.cos(f * D2), 0], 0, .4)[:, None] * [math.sin(f * D2), math.cos(f * D2), 0], axis=1) for a, f in FING], axis=0)
        wt = sstep(.02, .10, al) * sstep(.012, -.012, off - dF - .01) * (h[:, 0] > .05); f1 = sstep(.185, .255, h[:, 1]) * (1 - wt); f2 = sstep(.375, .465, h[:, 1]) * (1 - wt)
        W['chest'] = wc; W['uparm.L'] = (1 - wc) * (1 - we); W['loarm.L'] = (1 - wc) * we * (1 - wh); r = (1 - wc) * we * wh; W['thumb.L'] = r * wt; W['fing2.L'] = r * f2; W['fing1.L'] = r * (f1 - f2); W['hand.L'] = r * (1 - wt - f1)
        pad = np.maximum.reduce([gauss(np.linalg.norm(h - ([a, .205, 0] + np.array([math.sin(f * D2), math.cos(f * D2), 0]) * (.36 if a == 0 else .33)), axis=1), .085) for a, f in FING] + [gauss(np.linalg.norm(h - tb - td * .28, axis=1), .08)])
        belly = np.clip(.5 + .55 * (h[:, 2] / .05) * sstep(-.1, .05, h[:, 1]) + (1 - sstep(-.1, .05, h[:, 1])) * (-(V - s.sh - np.clip((V - s.sh) @ u, 0, .6)[:, None] * u) @ np.array([.45, -.25, 1.]) / .19 - .42), 0, 1); mark = bars((V - s.sh) @ u + .6 * sstep(0, .1, (V - s.el) @ l) * np.maximum((V - s.el) @ l, 0), .26) * (1 - sstep(.0, .2, h[:, 1])); pa = np.stack([belly * .95, mark, np.zeros(len(V)), pad * .55], 1)
        lq = (V - s.el) @ l; keep = ~((lq > .20) & (lq < .46) & (we > .5)); nw = list(W); V, F, pa, *ws = compact(V, F, keep, pa, *[W[k] for k in nw]); p = Part(); p.add(V, F, 'skin', dict(zip(nw, ws)), paint=pa); q = Part(); s.join(q, p); s.join(q, p.mirror()); ob = q.build('FROG_arms', B); C_smooth(ob, 6)
        # ---- leg
        V, F = s.mesh(s.lower, (.02, -1.0, -.03), (1.12, .52, 1.20), .0335, lambda c: (c[:, 2] < .13) & (((c - s.sole) @ s.Fm)[:, 1] < -.18)); q_ = (V - s.sole) @ s.Fm; u, l = unit(s.kn - s.hj), unit(s.an - s.kn); W = {}
        wk = sd(V, s.kn, unit(u + l), .115); wf = sd(V, s.an + np.array([0, 0, .015]), unit(l + s.Fm @ np.array([0, -1.1, 0])), .085) * (V[:, 2] < .32); ks = (V - s.kn) @ l; da = np.linalg.norm(V - s.kn - ks[:, None] * l, axis=1); onsh = (ks < .44) & (da < .170); wf = np.where(da < .185, wf * sstep(.36, .56, ks + .5 * np.maximum(da - .10, 0)), wf); wt = sstep(-K['ball'] + .055, -K['ball'] - .045, q_[:, 1]); wp = 1 - sstep(-.06, .20, (V - s.hj) @ u); low = V[:, 2] < .60; wk = np.where(low | (((V - s.kn) @ l) > -.2), wk, 0.)
        W['hips'] = wp; W['thigh.L'] = (1 - wp) * (1 - wk); W['shin.L'] = (1 - wp) * wk * (1 - wf); r = (1 - wp) * wk * wf; W['toes.L'] = r * wt; W['foot.L'] = r * (1 - wt)
        pads = np.maximum.reduce([gauss(np.linalg.norm(q_ - (np.array([f / 36 * .085, -K['ball'] - .005, .044]) + np.array([math.sin(f * D2), -math.cos(f * D2), 0]) * (L * .88 + .015)), axis=1), .085) for f, L, _ in TOES])
        wq = wk[:, None]; ax = wq * ((V - s.kn) - ((V - s.kn) @ l)[:, None] * l) + (1 - wq) * ((V - s.hj) - ((V - s.hj) @ u)[:, None] * u); belly = np.clip(.22 - .5 * (ax @ unit([-.15, -.45, .9]) / .13) * (1 - wf) - .5 * wf * (q_[:, 2] - .03) / .03, 0, .95); mark = (bars(.64 + (V - s.kn) @ l, .235) * wk + bars((V - s.hj) @ u, .235) * (1 - wk)) * (1 - wf)
        pa = np.stack([belly, mark, np.zeros(len(V)), pads * .55], 1); al = (V - s.hj) @ u; keep = ((al > HEM - .13) | (wk > .5)) & ~((ks > .17) & onsh & (V[:, 2] > .16)); nw = list(W); V, F, pa, *ws = compact(V, F, keep, pa, *[W[k] for k in nw]); p = Part(); p.add(V, F, 'skin', dict(zip(nw, ws)), paint=pa); q = Part(); s.join(q, p); s.join(q, p.mirror()); ob = q.build('FROG_legs', B); C_smooth(ob, 6)
        V, Q = C.sdf_mesh(s.torso, (-.6, -.55, .6), (.6, .55, 2.0), .05); V = project(s.torso, C.smooth_mesh(V, Q, 2), 2); V, F, = compact(V, [Q.astype(int)], (V[:, 2] > 1.66) | (V[:, 2] < .90)); z = V[:, 2]; a, b = sstep(1.02, 1.24, z), sstep(1.26, 1.52, z); p = Part(); p.add(V, F, 'skin', {'hips': 1 - a, 'spine': a * (1 - b), 'chest': a * b}, paint=np.stack([np.ones(len(V))] + [np.zeros(len(V))] * 3, 1)); p.build('FROG_torso', B)

    @staticmethod
    def join(dst, src):
        V, UV, AT, W = src.flat(); o = dst.n; mats = src.M
        dst.add(V, [src.F[0]], mats[0], W, UV, **AT)
        for f, m in zip(src.F[1:], mats[1:]): dst.F.append(f + o); dst.M.append(m)


def frame(d):
    """Rotation whose local z axis is d (for elongated ellipsoids)."""
    d = unit(d); x = unit(np.cross([0, 0, 1.] if abs(d[2]) < .9 else [1., 0, 0], d)); return np.stack([x, np.cross(d, x), d], 1)


def bars(t, period): t = np.asarray(t) / period; return .80 * sstep(.50, 1.0, .5 + .5 * np.cos(2 * np.pi * (t + .12 * np.sin(2.3 * t))))


def C_smooth(ob, it=5, f=.5):
    m = ob.modifiers.new('Fix', 'CORRECTIVE_SMOOTH'); m.factor = f; m.iterations = it; m.smooth_type = 'LENGTH_WEIGHTED'; m.use_only_smooth = False; return m


# ---- MATERIALS ----------------------------------------------------------------------------------------------------------------------
def smooth(m, v, a, b): return m.maprange(v, a, b, smooth=True)


def lod(m, **cheap):
    """Camera rays evaluate the full material, every indirect ray a cheap stand-in of the same average colour (Cycles jumps over the unused branch, so this halves the shading cost)."""
    full = m.out.inputs['Surface'].links[0].from_socket; lp = m.node('LightPath'); m.surface(m.mixshader(lp['Is Camera Ray'], m.bsdf(connect=False, **cheap), full))


def mat_skin(name='fb_skin', lid=False):
    """Damp, translucent tree-frog skin. Pattern lives in rest coordinates so it sticks."""
    m = C.Mat(name); P = m.attr('rest')['Vector']; pa = m.attr('paint'); s = m.node('SeparateColor', Color=pa['Color']); belly, mark, mouth, blush = s['Red'], s['Green'], s['Blue'], pa['Alpha']
    big = m.node('TexNoise', Vector=P, Scale=2.6, Detail=3, Roughness=.55, Distortion=.4)['Fac']; mid = m.node('TexNoise', Vector=P, Scale=9., Detail=3, Roughness=.6)['Fac']; fine = m.node('TexNoise', Vector=P, Scale=46., Detail=2, Roughness=.6)['Fac']
    vo = m.node('TexVoronoi', dict(feature='F1'), Vector=P, Scale=9.5, Randomness=1.); gran = m.math('POWER', m.node('TexNoise', Vector=P, Scale=36., Detail=0.)['Fac'] if lid else m.node('TexVoronoi', dict(feature='F1'), Vector=P, Scale=27., Randomness=1.)['Distance'], 2.)      # the lids are seen in macro (s05): soft pebbles, no hard cell borders that would mirror the neon like a cut gem
    green = m.ramp(m.math('ADD', m.math('MULTIPLY', big, .75), m.math('MULTIPLY', mid, .25)), [(.30, (.018, .125, .012)), (.48, (.050, .260, .018)), (.66, (.150, .430, .030))])
    b2 = m.math('ADD', belly, m.math('MULTIPLY', m.math('SUBTRACT', mid, .5), .30)); green = m.mix(smooth(m, b2, .18, .48), green, (.34, .52, .055))                         # yellow-green towards the belly
    mk = m.math('ADD', mark, m.math('MULTIPLY', m.math('SUBTRACT', mid, .5), 1.1)); green = m.mix(m.math('MULTIPLY', smooth(m, mk, .37, .68), .80), green, (.010, .052, .014))    # dark war-paint markings
    rnd = m.node('SeparateColor', Color=vo['Color']); rad = m.math('MULTIPLY', rnd['Red'], .20); sp = m.math('MULTIPLY', smooth(m, m.math('SUBTRACT', rad, vo['Distance']), -.012, .03), m.math('GREATER_THAN', rnd['Green'], .52)); green = m.mix(m.math('MULTIPLY', sp, .75), green, (.50, .66, .16))      # pale speckles
    cream = m.mix(smooth(m, big, .30, .70), (.90, .81, .57), (.84, .69, .42)); col = m.mix(smooth(m, b2, .44, .56), green, cream)
    col = m.mix(m.math('MULTIPLY', blush, .62), col, (.93, .30, .16)); inside = m.mix(smooth(m, mouth, 1.05, 1.5), m.mix(smooth(m, mouth, .35, 1.), (.56, .16, .10), (.16, .018, .018)), (.012, .010, .004)); col = m.mix(smooth(m, mouth, .02, .5), col, inside)
    if not lid:
        q = m.node('SeparateXYZ', Vector=P); q = m.node('CombineXYZ', X=m.math('ABSOLUTE', q['X']), Y=q['Y'], Z=q['Z'])['Vector']; er = m.vmath('LENGTH', m.vmath('SUBTRACT', q, tuple(K['eye'])), out=1); col = m.mix(smooth(m, m.math('ADD', er, m.math('MULTIPLY', m.math('SUBTRACT', fine, .5), .004)), .4590, .4535), col, m.mix(mid, (.115, .026, .017), (.050, .013, .008)))
    if lid: rim = m.attr('rim')['Fac']; rj = m.math('ADD', rim, m.math('ADD', m.math('MULTIPLY', m.math('SUBTRACT', mid, .5), .26), m.math('MULTIPLY', m.math('SUBTRACT', fine, .5), .16))); col = m.mix(smooth(m, rj, .06, .30), col, m.ramp(rj, [(.18, (.012, .034, .006)), (.34, (.020, .016, .005)), (.50, (.105, .090, .024)), (.68, (.215, .110, .048)), (.88, (.110, .030, .018)), (1., (.04, .010, .007))]))
    ao = m.node('AmbientOcclusion', dict(samples=4, only_local=True), Distance=.10)['AO']; col = m.mix(1., col, m.mix(smooth(m, ao, .15, .85), (.42, .30, .22), (1, 1, 1)), 'MULTIPLY') if False else col
    wet = m.node('TexNoise', Vector=P, Scale=5.5, Detail=4, Roughness=.65)['Fac']; cob = m.math('POWER', m.node('TexVoronoi', dict(feature='F1'), Vector=P, Scale=58., Randomness=.9)['Distance'], 2.); bm = smooth(m, belly, .45, .75); bn = m.math('SUBTRACT', 1., bm); h = m.math('ADD', m.math('MULTIPLY', bn, m.math('ADD', m.math('MULTIPLY', gran, -.34 if lid else -.44), m.math('MULTIPLY', fine, .30))), m.math('MULTIPLY', bm, m.math('MULTIPLY', cob, -.24))); h = m.math('ADD', h, m.math('MULTIPLY', mid, .35)); nb = m.bump(h, .34, .016); ng = m.node('NewGeometry')['Normal']; nb2 = m.vmath('NORMALIZE', m.vmath('ADD', m.vmath('SCALE', ng, .68), m.vmath('SCALE', nb, .32)))
    if lid: wr = m.node('TexNoise', Vector=m.node('Mapping', Vector=m.node('UVMap')['UV'], Scale=(4., 26., 1.))['Vector'], Scale=1.6, Detail=3)['Fac']; nb = m.bump(wr, .16, .010, nb)
    m.bsdf(**{'Base Color': col, 'Roughness': m.math('ADD', m.math('ADD', .36, m.math('MULTIPLY', smooth(m, mouth, .1, .7), .18)), m.math('MULTIPLY', fine, .16)), 'Normal': nb, 'Subsurface Weight': .34, 'Subsurface Radius': (.9, .55, .18), 'Subsurface Scale': .075, 'Specular IOR Level': .5,
              'Coat Weight': m.math('MULTIPLY', m.maprange(wet, .32, .62, .35, 1.), m.math('SUBTRACT', 1., m.math('MULTIPLY', smooth(m, mouth, .1, .7), .75))), 'Coat Roughness': m.maprange(wet, .35, .70, .26, .045), 'Coat IOR': 1.36, 'Coat Normal': nb2})
    c0 = m.mix(m.math('MULTIPLY', smooth(m, mark, .30, .75), .8), (.055, .255, .020), (.010, .052, .014)); c0 = m.mix(smooth(m, belly, .44, .56), c0, (.87, .75, .50)); c0 = m.mix(smooth(m, mouth, .02, .5), c0, (.22, .045, .035))
    if lid: c0 = m.mix(smooth(m, rim, .10, .34), c0, (.085, .055, .022))
    lod(m, **{'Base Color': c0, 'Roughness': .42, 'Coat Weight': .7, 'Coat Roughness': .12, 'Coat IOR': 1.36})
    m.mat.diffuse_color = (.07, .30, .03, 1); return m.mat


def mat_eye():
    """Molten gold iris: radial fibres, dark reticulation, bright flecks, limbal ring, soft horizontal pupil scaled by the object property 'pupil'."""
    m = C.Mat('fb_eye'); co = m.node('SeparateXYZ', Vector=m.attr('eyeco')['Vector']); x, z = m.math('DIVIDE', co['X'], R_IRIS), m.math('DIVIDE', co['Z'], R_IRIS); r = m.math('SQRT', m.math('ADD', m.math('MULTIPLY', x, x), m.math('MULTIPLY', z, z))); ri = m.math('DIVIDE', 1., m.math('MAXIMUM', r, .02)); cx, cz = m.math('MULTIPLY', x, ri), m.math('MULTIPLY', z, ri)
    flat = m.node('CombineXYZ', X=x, Y=z, Z=0.)['Vector']; wob = m.node('TexNoise', Vector=flat, Scale=3.2, Detail=3)['Color']; wv = m.vmath('SCALE', m.vmath('SUBTRACT', wob, (.5, .5, .5)), .55)
    def rays(k, rs, det, seed): v = m.node('CombineXYZ', X=m.math('MULTIPLY', cx, k), Y=m.math('MULTIPLY', cz, k), Z=m.math('ADD', m.math('MULTIPLY', r, rs), seed))['Vector']; return m.node('TexNoise', Vector=m.vmath('ADD', v, wv), Scale=1., Detail=det, Roughness=.62)['Fac']
    f1, f2 = rays(7., 1.2, 4, 3.1), rays(34., 1.6, 4, 9.7); fib = m.math('ADD', m.math('MULTIPLY', f1, .42), m.math('MULTIPLY', f2, .58)); fs = smooth(m, fib, .36, .66)
    gold = m.ramp(m.math('ADD', r, m.math('MULTIPLY', m.math('SUBTRACT', f1, .5), .34)), [(.10, (.30, .070, .006)), (.34, (.92, .36, .024)), (.56, (1.0, .60, .080)), (.74, (.96, .45, .036)), (.87, (.50, .165, .012)), (.965, (.045, .014, .004))])
    col = m.mix(fs, m.mix(1., gold, (.30, .20, .12), 'MULTIPLY'), gold); wf = m.vmath('ADD', flat, m.vmath('SCALE', wv, .16)); rv = m.vmath('ADD', m.node('CombineXYZ', X=m.math('MULTIPLY', cx, 5.2), Y=m.math('MULTIPLY', cz, 5.2), Z=m.math('MULTIPLY', r, 7.5))['Vector'], m.vmath('SCALE', wv, 2.2))
    rn = m.node('TexNoise', Vector=rv, Scale=1.55, Detail=4, Roughness=.58, Distortion=.5)['Fac']; rg = m.math('ABSOLUTE', m.math('SUBTRACT', rn, .5)); wd = m.math('ADD', .010, m.math('MULTIPLY', smooth(m, m.node('TexNoise', Vector=flat, Scale=5.5, Detail=2)['Fac'], .40, .70), .030))
    ret = m.math('MULTIPLY', smooth(m, m.math('DIVIDE', rg, wd), 1., .15), m.math('MULTIPLY', smooth(m, f1, .36, .58), smooth(m, r, .46, .80))); col = m.mix(m.math('MULTIPLY', ret, .72), col, (.075, .022, .004))
    fl = m.node('TexVoronoi', dict(feature='F1'), Vector=wf, Scale=17.); fr = m.node('SeparateColor', Color=fl['Color']); fk = m.math('MULTIPLY', smooth(m, fl['Distance'], .26, .10), m.math('GREATER_THAN', fr['Red'], .66)); col = m.mix(m.math('MULTIPLY', fk, .75), col, (1., .80, .30))
    pu = m.node('Attribute', dict(attribute_type='OBJECT', attribute_name='pupil'))['Fac']; a = m.math('MULTIPLY', m.math('ADD', .40, m.math('MULTIPLY', pu, .60)), .640); b = m.math('MULTIPLY', m.math('MAXIMUM', pu, .05), .370); e = m.math('MULTIPLY', m.math('SUBTRACT', m.node('TexNoise', Vector=flat, Scale=9., Detail=2)['Fac'], .5), .10)
    px, pz = m.math('ABSOLUTE', m.math('DIVIDE', x, a)), m.math('ABSOLUTE', m.math('DIVIDE', z, b)); pd = m.math('ADD', m.math('POWER', m.math('ADD', m.math('POWER', px, 2.3), m.math('POWER', pz, 1.9)), .48), e); pm = smooth(m, pd, 1.07, .93)
    ring = m.math('MULTIPLY', smooth(m, pd, 1.34, 1.10), smooth(m, pd, .98, 1.08)); col = m.mix(m.math('MULTIPLY', ring, .72), col, (1., .70, .16)); vein = m.node('TexNoise', Vector=m.attr('eyeco')['Vector'], Scale=11., Detail=5, Distortion=1.5)['Fac']
    scl = m.mix(m.math('MULTIPLY', smooth(m, vein, .54, .74), .35), (.80, .70, .52), (.66, .33, .17)); scl = m.mix(smooth(m, r, 1.00, 1.10), (.055, .020, .007), scl); out = smooth(m, r, .985, 1.02); col = m.mix(out, m.mix(pm, col, (.0012, .001, .001)), scl)
    ip = m.math('MULTIPLY', m.math('SUBTRACT', 1., out), m.math('SUBTRACT', 1., pm)); hgt = m.math('MULTIPLY', m.math('SUBTRACT', fib, m.math('MULTIPLY', ret, .16)), ip); em = m.mix(ip, (0, 0, 0), col)
    m.bsdf(**{'Base Color': col, 'Metallic': m.math('MULTIPLY', ip, .52), 'Roughness': m.mix(ip, (.55,) * 3, (.33,) * 3), 'Specular IOR Level': m.math('MULTIPLY', m.math('SUBTRACT', 1., pm), .5), 'Normal': m.bump(hgt, .75, .030), 'Subsurface Weight': m.math('MULTIPLY', out, .25), 'Subsurface Radius': (.8, .4, .25), 'Subsurface Scale': .04, 'Emission Color': em, 'Emission Strength': m.math('MULTIPLY', ip, .10)})      # a linked socket: s05 multiplies a curve into it
    m.mat.diffuse_color = (.85, .5, .06, 1); return m.mat


def mat_wetglass(name, ior=1.376, rough=0.):
    """Clear water/cornea: refracts for camera and mirror rays, invisible to shadow and diffuse rays, so whatever is under it stays lit without caustics."""
    m = C.Mat(name); g = m.bsdf(connect=False, **{'Base Color': (1, 1, 1), 'Roughness': rough, 'IOR': ior, 'Transmission Weight': 1.}); t = m.node('BsdfTransparent')['BSDF']; lp = m.node('LightPath'); m.surface(m.mixshader(m.math('MAXIMUM', lp['Is Shadow Ray'], lp['Is Diffuse Ray']), g, t)); m.mat.diffuse_color = (1, 1, 1, .1); return m.mat


def mat_tongue():
    m = C.Mat('fb_tongue'); P = m.attr('rest')['Vector']; n = m.node('TexNoise', Vector=P, Scale=16., Detail=3)['Fac']; v = m.node('TexVoronoi', dict(feature='SMOOTH_F1'), Vector=P, Scale=36.)['Distance']
    m.bsdf(**{'Base Color': m.mix(n, (.78, .16, .15), (.88, .30, .24)), 'Roughness': .30, 'Subsurface Weight': .45, 'Subsurface Radius': (1., .3, .2), 'Subsurface Scale': .08, 'Coat Weight': 1., 'Coat Roughness': .06, 'Normal': m.bump(v, .3, .012)}); m.mat.diffuse_color = (.8, .2, .18, 1); return m.mat


def shape_keys(ob, H, B):
    """Corrective mouth shapes on the head skin, driven by the rig's own channels: bigger smile, frown, and a small round 'kero' mouth at mouth=.25."""
    V, t, d = H.V, H.t, H.d; W = H.weights(); jaw = W['jaw']; X = np.abs(V[:, 0]); sg = np.sign(V[:, 0]); low = d < 0; ob.shape_key_add(name='Basis'); c = np.array([.83, -.56, 2.52]); p = np.stack([X, V[:, 1], V[:, 2]], 1)
    def key(name, D, expr):
        k = ob.shape_key_add(name=name, from_mix=False); k.slider_min, k.slider_max = 0, 1; k.data.foreach_set('co', (V + D).astype(np.float32).ravel()); B.drive(k, 'value', None, expr)
    near = gauss(np.linalg.norm((p - c) / [1, 1.2, 1], axis=1), .24); ck = gauss(np.linalg.norm((p - [.80, -.66, 2.60]) / [1, 1, .8], axis=1), .22) * (~low); mid = gauss(np.linalg.norm(p - [0, -.95, 2.40], axis=1), .40); z = np.zeros(len(V))
    key('smile', np.stack([sg * (.055 * near + .02 * ck), .03 * near - .035 * ck, .085 * near + .045 * ck - .018 * mid], 1), 'clamp((c+.0016*degrees(j)*sign_j)/.13)'.replace('*sign_j', ''))
    key('frown', np.stack([sg * .02 * near, z, -.105 * near + .026 * mid], 1), 'sqrt(clamp(-(c+.0016*degrees(j))/.13))')
    # open: a dropping jaw drags the corners down and in and arches the upper lip, so a cry is a roar and not a grin; the smile channel lifts them back
    lipline = gauss(d, .16) * (np.abs(d) < .6); arch = (~low) * gauss(X, .50) * lipline; wide = gauss(np.linalg.norm((p - [.55, -.80, 2.30]) / [1, 1.2, .8], axis=1), .26) * low
    key('open', np.stack([sg * (-.045 * near + .035 * wide), .02 * near - .012 * arch, -.115 * near + .040 * arch - .012 * wide], 1), 'clamp((degrees(j)-5)/18)*clamp(1-1.1*(c+.0016*degrees(j))/.13)')
    ctr = np.array([0, -.10, 2.42]); rad = unit(V - ctr); pf = gauss(np.linalg.norm((p - [.86, -.58, 2.36]) / [1, 1.05, .82], axis=1), .36) * (1 - H.surf_in); key('puff', rad * (.17 * pf)[:, None] * [1.15, 1, .8] + np.stack([-sg * .05 * near, z, z], 1), 'clamp((k-1)/.5)')
    sac = gauss(np.linalg.norm((V - [0, -.70, 2.06]) / [1.30, 1.05, .85], axis=1), .36) * low * (1 - H.surf_in); key('sac', unit(V - [0, -.12, 2.36]) * (.19 * sac)[:, None] * [1.2, 1, 1.05], 'clamp((t-1)/.9)')
    # kero: undo most of the jaw opening away from the centre, purse the lips
    a = 7.5 * D2; piv = np.array(K['jaw'], float); rel = V - piv; op = np.stack([z, rel[:, 1] * (math.cos(a) - 1) - rel[:, 2] * math.sin(a), rel[:, 1] * math.sin(a) + rel[:, 2] * (math.cos(a) - 1)], 1); keep = 1.20 * np.clip(1 - np.abs(V[:, 0] / .335) ** 2.7, 0, 1) ** 1.6; purse = gauss(np.linalg.norm((V - [0, -1.03, 2.405]) / [1.25, 1, .55], axis=1), .24)
    key('kero', op * (jaw * (keep - 1))[:, None] + np.stack([-V[:, 0] * np.where(low, .10, .26) * purse, -.045 * purse, (.034 * (~low) - .010 * low) * purse], 1), 'clamp(degrees(j)/7.5)*clamp(1-(degrees(j)-7.5)/9)*(1-clamp(-degrees(b)*BS/18))'.replace('BS', BROW_SIGN))
    # gasp: raised brows and an open mouth make a round "o"
    a = 13.5 * D2; op = np.stack([z, rel[:, 1] * (math.cos(a) - 1) - rel[:, 2] * math.sin(a), rel[:, 1] * math.sin(a) + rel[:, 2] * (math.cos(a) - 1)], 1); keep = 1.14 * np.clip(1 - np.abs(V[:, 0] / .54) ** 2.7, 0, 1) ** 1.6; purse = gauss(np.linalg.norm((V - [0, -1.03, 2.36]) / [1.35, 1, .75], axis=1), .34)
    key('gasp', op * (jaw * (keep - 1))[:, None] + np.stack([-V[:, 0] * np.where(low, .10, .24) * purse, -.050 * purse, (.052 * (~low) - .006 * low) * purse], 1) + np.stack([-sg * .05 * near, z, -.05 * near], 1), 'clamp(-degrees(b)*BS/18)*clamp(degrees(j)/13.5)'.replace('BS', BROW_SIGN))


def mat_lacquer(name='fb_lacquer', col=(.0085, .0095, .0085), worn=(.120, .036, .012), gold_dust=0.):
    """Urushi: deep, glossy, with the brown undercoat showing through on rubbed edges."""
    m = C.Mat(name); P = m.attr('rest')['Vector']; ed = m.attr('edge')['Fac']; n = m.node('TexNoise', Vector=P, Scale=26., Detail=3, Roughness=.7)['Fac']; big = m.node('TexNoise', Vector=P, Scale=4., Detail=3)['Fac']; w = smooth(m, m.math('ADD', m.math('MULTIPLY', ed, .34), m.math('MULTIPLY', n, .62)), .705, .80); c = m.mix(w, col, worn); met = 0.
    if gold_dust: v = m.node('TexVoronoi', dict(feature='F1'), Vector=P, Scale=34.); r = m.node('SeparateColor', Color=v['Color']); g = m.math('MULTIPLY', m.math('MULTIPLY', smooth(m, v['Distance'], .22, .14), m.math('GREATER_THAN', r['Red'], .60)), smooth(m, big, .48, .66)); c = m.mix(g, c, (1., .66, .20)); met = g
    m.bsdf(**{'Base Color': c, 'Metallic': met, 'Roughness': m.math('ADD', m.maprange(n, .3, .7, .20, .32), m.math('MULTIPLY', w, .25)), 'Coat Weight': m.math('SUBTRACT', 1., m.math('MULTIPLY', w, .8)), 'Coat Roughness': m.maprange(big, .3, .7, .03, .10), 'Normal': m.bump(n, .06, .01)}); lod(m, **{'Base Color': col, 'Roughness': .28, 'Coat Weight': .9, 'Coat Roughness': .06}); m.mat.diffuse_color = (*[min(1, x + .02) for x in col], 1); return m.mat


def mat_gold(name='fb_gold', rough=(.20, .36), col=(1.0, .62, .19), hammer=.10):
    m = C.Mat(name); P = m.attr('rest')['Vector']; n = m.node('TexNoise', Vector=P, Scale=22., Detail=3, Roughness=.65)['Fac']; b = m.node('TexNoise', Vector=P, Scale=9., Detail=2)['Fac']; m.bsdf(**{'Base Color': m.mix(smooth(m, n, .34, .62), (.62, .27, .055), col), 'Metallic': 1., 'Roughness': m.maprange(n, .3, .7, rough[1], rough[0]), 'Normal': m.bump(b, hammer, .02)}); lod(m, **{'Base Color': [.92 * x for x in col], 'Metallic': 1., 'Roughness': sum(rough) / 2}); m.mat.diffuse_color = (.9, .6, .15, 1); return m.mat


def mat_cord():
    """Silk braid: colour from the 'tint' attribute, herringbone relief from the UVs (across -1..1, along in cm)."""
    m = C.Mat('fb_cord'); t = m.attr('tint')['Vector']; uv = m.node('SeparateXYZ', Vector=m.node('UVMap')['UV']); ac, al = uv['X'], uv['Y']; h = m.math('SINE', m.math('MULTIPLY', m.math('ADD', al, m.math('MULTIPLY', m.math('ABSOLUTE', ac), .014)), 390.)); n = m.node('TexNoise', Vector=m.attr('rest')['Vector'], Scale=20., Detail=3)['Fac']; k = m.math('ADD', .5, m.math('MULTIPLY', h, .5))
    c = m.mix(k, m.mix(1., t, (.42, .40, .42), 'MULTIPLY'), t); c = m.mix(smooth(m, n, .35, .75), c, m.mix(1., c, (1.35, 1.25, 1.1), 'MULTIPLY')); m.bsdf(**{'Base Color': c, 'Roughness': .48, 'Sheen Weight': .25, 'Sheen Roughness': .35, 'Normal': m.bump(k, .55, .005), 'Specular IOR Level': .45}); lod(m, **{'Base Color': m.mix(1., t, (.76, .75, .74), 'MULTIPLY'), 'Roughness': .6}); m.mat.diffuse_color = (.62, .06, .03, 1); return m.mat


def mat_cloth(name, col, col2, trans=.35, sheen=.35, stripe=None, scale=1.):
    """Woven cotton/silk that glows when it is backlit."""
    m = C.Mat(name); P = m.attr('rest')['Vector']; uv = m.node('UVMap')['UV']; s = m.node('SeparateXYZ', Vector=uv); n = m.node('TexNoise', Vector=P, Scale=7., Detail=5, Roughness=.6)['Fac']; f = 420. * scale; wa, wb = m.math('SINE', m.math('MULTIPLY', s['X'], f)), m.math('SINE', m.math('MULTIPLY', s['Y'], f)); weave = m.math('MULTIPLY', wa, wb); c = m.mix(smooth(m, n, .30, .72), col2, col)
    if stripe: k = smooth(m, m.math('SINE', m.math('MULTIPLY', s['Y'], stripe[1])), .90, .97); c = m.mix(k, c, stripe[0])
    fr = m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (60, 60, 60)), Scale=1., Detail=2)['Fac']; nb = m.bump(m.math('ADD', m.math('MULTIPLY', weave, .5), fr), .28, .006); d = m.bsdf(connect=False, **{'Base Color': c, 'Roughness': .78, 'Sheen Weight': sheen, 'Sheen Roughness': .4, 'Normal': nb, 'Specular IOR Level': .25})
    tr = m.node('BsdfTranslucent', Color=m.mix(1., c, (1.5, 1.25, 1.1), 'MULTIPLY'), Normal=nb)['BSDF']; m.surface(m.mixshader(trans, d, tr)); lod(m, **{'Base Color': [(x + y) / 2 for x, y in zip(col, col2)], 'Roughness': .8}); m.mat.diffuse_color = (*col, 1); return m.mat


def spiral_mask(m, co, noise, turns=2.55, r1=.80, wd=.21, soft=.025):
    """0/1 narutomaki swirl in unit-disc coordinates."""
    x, y = co['X'], co['Y']; r = m.math('SQRT', m.math('ADD', m.math('MULTIPLY', x, x), m.math('MULTIPLY', y, y))); a = m.math('DIVIDE', m.math('ARCTAN2', y, x), 2 * math.pi); f = m.math('FRACT', m.math('ADD', m.math('SUBTRACT', m.math('MULTIPLY', r, turns), a), m.math('MULTIPLY', m.math('SUBTRACT', noise, .5), .10))); d = m.math('ABSOLUTE', m.math('SUBTRACT', f, .5)); return m.math('MULTIPLY', smooth(m, d, wd + soft, wd - soft), m.math('MULTIPLY', smooth(m, r, r1, r1 - .05), smooth(m, r, .02, .06))), r, a


def mat_cape():
    """Vermilion brocade with the clan swirl woven in ivory, gold ground pattern near the hem, indigo lining."""
    m = C.Mat('fb_cape'); P = m.attr('rest')['Vector']; uv = m.node('SeparateXYZ', Vector=m.node('UVMap')['UV']); co = m.node('SeparateXYZ', Vector=m.attr('monco')['Vector']); n = m.node('TexNoise', Vector=P, Scale=8., Detail=5, Roughness=.6)['Fac']; s, r, a = spiral_mask(m, co, n, 2.55, .78, .22); lob = m.math('ADD', .96, m.math('MULTIPLY', m.math('COSINE', m.math('MULTIPLY', a, 2 * math.pi * 14)), .035)); ringm = smooth(m, m.math('ABSOLUTE', m.math('SUBTRACT', r, lob)), .060, .040); mk = m.math('MAXIMUM', s, ringm)
    wx, wy = m.math('SINE', m.math('MULTIPLY', uv['X'], 420.)), m.math('SINE', m.math('MULTIPLY', uv['Y'], 420.)); red = m.mix(smooth(m, n, .3, .7), (.34, .010, .007), (.62, .024, .010)); hem = smooth(m, uv['Y'], .70, .72); wv = m.math('SUBTRACT', uv['Y'], m.math('MULTIPLY', m.math('ABSOLUTE', m.math('SINE', m.math('MULTIPLY', uv['X'], 46.))), .020)); st_ = smooth(m, m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', m.math('MULTIPLY', wv, 34.)), .5)), .22, .16); gd = m.math('MULTIPLY', hem, st_); col = m.mix(mk, red, (.86, .78, .58)); inn = m.attr('inner')['Fac']; met = m.math('MULTIPLY', gd, m.math('SUBTRACT', 1., inn)); col = m.mix(met, col, (1., .60, .17)); col = m.mix(inn, col, (.020, .034, .125))
    fr = m.node('TexNoise', Vector=P, Scale=70., Detail=2)['Fac']; nb = m.bump(m.math('ADD', m.math('MULTIPLY', m.math('MULTIPLY', wx, wy), .5), m.math('ADD', fr, m.math('MULTIPLY', mk, .8))), .30, .006); d = m.bsdf(connect=False, **{'Base Color': col, 'Metallic': m.math('MULTIPLY', met, .9), 'Roughness': m.mix(met, (.72,) * 3, (.34,) * 3), 'Sheen Weight': .5, 'Sheen Roughness': .4, 'Sheen Tint': (1., .55, .4), 'Normal': nb, 'Specular IOR Level': .3}); tr = m.node('BsdfTranslucent', Color=m.mix(mk, (.70, .035, .012), (.85, .45, .25)), Normal=nb)['BSDF']; m.surface(m.mixshader(m.math('MULTIPLY', .22, m.math('SUBTRACT', 1., met)), d, tr)); lod(m, **{'Base Color': m.mix(inn, (.52, .06, .03), (.020, .034, .125)), 'Roughness': .7}); m.mat.diffuse_color = (.45, .02, .01, 1); return m.mat


def mat_komon():
    """Indigo with a fine grid of gold dots."""
    m = C.Mat('fb_komon'); P = m.attr('rest')['Vector']; n = m.node('TexNoise', Vector=P, Scale=9., Detail=5)['Fac']; v = m.node('TexVoronoi', dict(feature='F1', voronoi_dimensions='2D'), Vector=m.node('Mapping', Vector=m.node('UVMap')['UV'], Rotation=(0, 0, math.pi / 4))['Vector'], Scale=17., Randomness=.0)['Distance']; k = smooth(m, v, .20, .14); c = m.mix(k, m.mix(smooth(m, n, .3, .7), (.018, .032, .115), (.040, .070, .225)), (.80, .47, .13)); fr = m.node('TexNoise', Vector=P, Scale=70., Detail=2)['Fac']; m.bsdf(**{'Base Color': c, 'Metallic': m.math('MULTIPLY', k, .6), 'Roughness': .72, 'Sheen Weight': .3, 'Normal': m.bump(fr, .25, .006)}); lod(m, **{'Base Color': (.055, .068, .150), 'Roughness': .75}); m.mat.diffuse_color = (.03, .05, .18, 1); return m.mat


def mat_naruto():
    """Fish-cake enamel: ivory with the pink swirl, painted from 'monco' (unit disc coordinates)."""
    m = C.Mat('fb_naruto'); co = m.node('SeparateXYZ', Vector=m.attr('monco')['Vector']); n = m.node('TexNoise', Vector=m.attr('rest')['Vector'], Scale=18., Detail=3)['Fac']; s, _, _ = spiral_mask(m, co, n)
    m.bsdf(**{'Base Color': m.mix(s, (.90, .84, .72), (.90, .10, .16)), 'Roughness': .24, 'Coat Weight': 1., 'Coat Roughness': .03, 'Subsurface Weight': .25, 'Subsurface Radius': (.6, .4, .3), 'Subsurface Scale': .03, 'Normal': m.bump(s, .25, .01)}); m.mat.diffuse_color = (.9, .82, .7, 1); return m.mat


def mat_steel():
    """Folded steel with a misty hamon. UV x: 0 spine .. 1 edge, y: position along the sword."""
    m = C.Mat('fb_steel'); s = m.node('SeparateXYZ', Vector=m.node('UVMap')['UV']); u, z = s['X'], s['Y']; w = m.node('TexNoise', dict(noise_dimensions='1D'), W=m.math('MULTIPLY', z, 7.), Scale=1., Detail=3)['Fac']; w2 = m.math('SINE', m.math('MULTIPLY', z, 26.)); line = m.math('ADD', .66, m.math('ADD', m.math('MULTIPLY', m.math('SUBTRACT', w, .5), .16), m.math('MULTIPLY', w2, .020))); hz = smooth(m, m.math('SUBTRACT', u, line), -.06, .10); g = m.node('TexNoise', Vector=m.node('CombineXYZ', X=m.math('MULTIPLY', u, 5.), Y=m.math('MULTIPLY', z, 2.5), Z=0.)['Vector'], Scale=9., Detail=6, Distortion=1.2)['Fac']
    m.bsdf(**{'Base Color': m.mix(hz, m.mix(g, (.46, .49, .54), (.60, .63, .68)), (.90, .92, .95)), 'Metallic': 1., 'Roughness': m.mix(hz, (.10,) * 3, (.24,) * 3), 'Anisotropic': .4, 'Normal': m.bump(g, .02, .004)}); m.mat.diffuse_color = (.8, .82, .85, 1); return m.mat


def mat_ray():
    m = C.Mat('fb_ray'); v = m.node('TexVoronoi', dict(feature='SMOOTH_F1'), Vector=m.attr('rest')['Vector'], Scale=62.)['Distance']; m.bsdf(**{'Base Color': m.mix(smooth(m, v, .2, .6), (.86, .80, .66), (.42, .35, .24)), 'Roughness': .35, 'Coat Weight': .5, 'Normal': m.bump(v, -.6, .008)}); m.mat.diffuse_color = (.85, .8, .66, 1); return m.mat


# ---- COSTUME: generators ---------------------------------------------------------------------------------------------------------------
RED, CREAM, INDIGO, GOLD = (.62, .030, .012), (.78, .66, .42), (.022, .040, .150), (.80, .45, .08)


class Surf:
    """A parametric sheet fn(u,v)->(...,3) with u across, v down; S(u,v,o) offsets along the outward normal."""
    def __init__(s, fn, flip=1.): s.fn, s.flip = fn, flip
    def __call__(s, u, v, o=0.):
        u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float)); e = 1e-3; n = np.cross(s.fn(u + e, v) - s.fn(u - e, v), s.fn(u, v + e) - s.fn(u, v - e)); return s.fn(u, v) + unit(n) * s.flip * np.broadcast_to(np.asarray(o, float), u.shape)[..., None]
    def arc(s, v, n=200, closed=False): p = s.fn(np.linspace(0, 1, n), np.full(n, float(v))); return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def orient(V, F):
    """Flip a closed mesh whose signed volume is negative."""
    V = np.asarray(V, float); F = [np.asarray(f) for f in F]; vol = 0.
    for f in F:
        for k in range(1, f.shape[1] - 1): vol += np.einsum('ij,ij->', V[f[:, 0]], np.cross(V[f[:, k]], V[f[:, k + 1]]))
    return F if vol > 0 else [f[:, ::-1] for f in F]


def tube(P, r, sides=8, closed=False, up=None, squash=1.):
    """Swept tube (closed loop or capped). Returns V, [faces], uv; squash flattens it along its second axis."""
    P = np.asarray(P, float); n = len(P); r = np.broadcast_to(np.asarray(r, float), (n,))
    T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else unit(np.gradient(P, axis=0)); u = np.array(up if up is not None else ((0, 0, 1) if abs(T[0][2]) < .9 else (1, 0, 0)), float); U = []
    for i in range(n): u = u - T[i] * (u @ T[i]); u = u / (np.linalg.norm(u) + 1e-12); U.append(u)
    U = np.array(U)
    if closed:       # spread the residual twist so the loop meets itself
        e = U[-1] - T[0] * (U[-1] @ T[0]); e /= np.linalg.norm(e); tw = math.atan2(np.cross(e, U[0]) @ T[0], e @ U[0]); W = np.cross(T, U); a = tw * np.arange(n) / n; U = U * np.cos(a)[:, None] + W * np.sin(a)[:, None]
    W = np.cross(T, U); a = np.linspace(0, 2 * np.pi, sides, endpoint=False); V = P[:, None] + (U[:, None] * np.cos(a)[None, :, None] + W[:, None] * np.sin(a)[None, :, None] * squash) * r[:, None, None]
    s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); uv = np.stack(np.broadcast_arrays(np.linspace(-1, 1, sides)[None], s_[:, None]), -1).reshape(-1, 2); F = [grid(n, sides, cu=closed, cv=True)[:, ::-1]]
    if not closed: F += [np.arange(sides)[None], np.arange((n - 1) * sides, n * sides)[None, ::-1]]
    return V.reshape(-1, 3), F, uv


def add_tube(P, pts, r, mat, w, sides=8, closed=False, up=None, squash=1., **attrs): V, F, uv = tube(pts, r, sides, closed, up, squash); P.add(V, F, mat, w(V) if callable(w) else w, uv, **attrs); return P


LAME = [(0., 0.), (0., 1.), (.55, 1.), (.875, 1.), (.895, 1.5), (.955, 1.75), (1.0, 1.2), (.99, -.1), (.55, 0.)]     # profile: fraction down the lame, offset in thicknesses


def lame(P, S, v0, v1, o0, o1, w, nu=20, th=.020, closed=False, trim='gold', body='lacquer', edge_u=.045):
    """One lacquered row: thin plate with a rolled gold lower edge."""
    u = np.linspace(0, 1, nu, endpoint=not closed); pr = np.array(LAME); t = pr[:, 0][None]; cor = np.zeros(nu) if closed else sstep(1 - edge_u * 1.6, 1, np.abs(2 * u - 1)) ** 2
    vv = v0 + (v1 - v0) * t * (1 - .10 * cor[:, None] * t); off = o0 + (o1 - o0) * t + th * pr[:, 1][None]; V = S(np.repeat(u[:, None], len(pr), 1), vv, off).reshape(-1, 3); n = len(pr); g = grid(nu, n, cu=closed, cv=True); k = np.tile(np.arange(n), nu if closed else nu - 1); gold = (k >= 3) & (k <= 6)
    s_ = np.interp(u, np.linspace(0, 1, 200), S.arc((v0 + v1) / 2)); uv = np.stack([np.repeat(s_[:, None], n, 1), np.repeat(t, nu, 0)], -1).reshape(-1, 2); ed = np.maximum(np.tile(sstep(.6, .84, pr[:, 0]) * (pr[:, 1] > .9), nu), 0 if closed else np.repeat(sstep(.90, 1., np.abs(2 * u - 1)), n))
    F = [g[~gold], g[gold]]; M = [body, trim]
    if not closed: F += [np.arange(n)[None, ::-1], np.arange((nu - 1) * n, nu * n)[None]]; M += [body, body]
    F = orient(V, F); o = P.n; P.add(V, [F[0]], M[0], w(V) if callable(w) else w, uv, edge=ed)
    for f, m in zip(F[1:], M[1:]): P.F.append(f + o); P.M.append(m)
    return P


CORD = np.array([(-1., -.35), (-.62, .92), (.62, .92), (1., -.35)])


def cords(P, S, us, v0, v1, o0, o1, w, hw=.014, ht=.011, tint=RED, rings=((0., -.6), (.10, .9), (.84, .95), (1., -.8)), mat='cord'):
    """A row of flat silk braids lying on the sheet between v0 and v1. us (K,), tint (3,) or (K,3)."""
    us = np.asarray(us, float); K_, R_, c = len(us), len(rings), CORD; t = np.array([r[0] for r in rings]); h = np.array([r[1] for r in rings]); L = S.arc((v0 + v1) / 2)[-1]
    Q_ = len(c)
    U = np.broadcast_to(us[:, None, None] + (c[:, 0] * hw / L)[None, None], (K_, R_, Q_)); Vv = np.broadcast_to((v0 + (v1 - v0) * t)[None, :, None], (K_, R_, Q_)); O = np.broadcast_to((o0 + (o1 - o0) * t)[None, :, None] + ht * (c[:, 1][None, None] + (h - 1)[None, :, None]), (K_, R_, Q_))
    V = S(U, Vv, O).reshape(-1, 3); base = np.arange(K_)[:, None, None] * R_ * Q_; g = grid(R_, Q_); F = (base + g[None]).reshape(-1, 4); q = V[F[Q_]]; n = np.cross(q[1] - q[0], q[2] - q[0]); F = [F if n @ (S(us[0], v0 + (v1 - v0) * .5, 1.) - S(us[0], v0 + (v1 - v0) * .5, 0.)) > 0 else F[:, ::-1]]
    ln = np.linalg.norm(S(.5, v1) - S(.5, v0)); uv = np.stack([np.broadcast_to(c[:, 0], (K_, R_, Q_)), np.broadcast_to((t * ln)[None, :, None], (K_, R_, Q_))], -1).reshape(-1, 2); P.add(V, F, mat, w(V) if callable(w) else w, uv, tint=np.repeat(np.broadcast_to(np.asarray(tint, float), (K_, 3)), R_ * Q_, 0)); return P


def lamellar(P, S, rows, w, nu=20, th=.018, tilt=.026, sp=.036, closed=False, v0=0., v1=1., edge_cords=True, xk=True, hw=.0145, reach=.56):
    """Rows of laced lames down a sheet, like kebiki-odoshi: braids drop from under each row onto the next, cream and indigo at the edges, crossed knots on the last row."""
    h = (v1 - v0) / rows
    for r in range(rows):
        a, b = v0 + h * r, v0 + h * (r + 1); lame(P, S, a - .20 * h, b + .06 * h, -.004, tilt, w, nu, th, closed, trim='gold' if r == rows - 1 else 'lacquer'); L = S.arc((a + b) / 2)[-1]; m = .030 / L; n = max(3, int(round(L * (1 if closed else 1 - 2 * m) / sp))); us = (np.arange(n) + .5) / n if closed else np.linspace(m, 1 - m, n)
        tint = np.tile(np.array(RED), (n, 1)) * (1 + .10 * np.sin(np.arange(n) * 2.4 + r))[:, None]
        if edge_cords and not closed: tint[[0, -1]] = CREAM; tint[[1, -2]] = INDIGO
        f = lambda t: -.004 + (tilt + .004) * (.20 + t) / 1.26 + th
        cords(P, S, us, a - .03 * h, a + reach * h, f(-.03), f(reach), w, hw, .010, tint)
        if xk and r == rows - 1:      # hishi-nui: red cross stitches on the last lame
            m_ = max(2, int(L / .075)); c = (np.arange(m_) + .5) / m_; hs = .020 / L
            for sg in (-1, 1):
                Sx = Surf(lambda u, v, S=S, sg=sg, a=a, h=h, hs=hs: S.fn(u + sg * hs * (2 * (v - (a + .64 * h)) / (.19 * h) - 1), v), S.flip); cords(P, Sx, c, a + .64 * h, a + .83 * h, f(.64) - .001, f(.83) - .001, w, .0065, .006, RED, rings=((0., -.4), (.2, .9), (.8, .9), (1., -.4)))
    return P


def round_rect(a, b, c):
    """Map points of the square [-1,1]^2 onto a rectangle with truly rounded corners (corner size c in both parameters), concentric all the way in."""
    a, b = np.asarray(a, float), np.asarray(b, float); m = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-9); x, y = np.abs(a) / m, np.abs(b) / m; side = x >= y; t = np.where(side, y, x); k = np.clip((t - (1 - c)) / c, 0, 1); an = np.where(side, k * np.pi / 4, np.pi / 2 - k * np.pi / 4); hit = t > 1 - c
    X = np.where(hit, 1 - c + c * np.cos(an), x); Y = np.where(hit, 1 - c + c * np.sin(an), y); f = m ** 3; return np.sign(a) * m * (X * f + x * (1 - f)), np.sign(b) * m * (Y * f + y * (1 - f))


def rim_tube(P, S, w, r=.013, n=24, m=8, o=.008, u0=0., u1=1., v0=0., v1=1., mat='gold', sides=6, round_=.10):
    """Gold fukurin around the border of a sheet, corners rounded."""
    e = lambda k: np.linspace(-1, 1, k, endpoint=False); a = np.concatenate([e(2 * n), np.ones(4 * m), -e(2 * n), -np.ones(4 * m)]); b = np.concatenate([-np.ones(2 * n), e(4 * m), np.ones(2 * n), -e(4 * m)]); a, b = round_rect(a, b, round_ * 2); q = spline(np.stack([(a + 1) / 2, (b + 1) / 2], 1), 2 * (n + m) + 8, closed=True); add_tube(P, S(u0 + (u1 - u0) * q[:, 0], v0 + (v1 - v0) * q[:, 1], o), r, mat, w, sides, closed=True); return q


def plate(P, S, w, nu=20, nv=8, th=.022, u0=0., u1=1., v0=0., v1=1., body='lacquer', trim=.013, round_=.10, trim_mat='gold', ts=6, dens=1.):
    """Solid plate over a sheet with rounded corners and a gold rim."""
    a, b = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(-1, 1, nv), indexing='ij'); a2, b2 = round_rect(a, b, round_ * 2); U, Vv = u0 + (u1 - u0) * (a2 + 1) / 2, v0 + (v1 - v0) * (b2 + 1) / 2; ed = np.maximum(sstep(.86, 1, np.abs(a)), sstep(.80, 1, np.abs(b))).ravel()
    X = np.concatenate([S(U, Vv, th).reshape(-1, 3), S(U, Vv, 0.).reshape(-1, 3)]); g = grid(nu, nv); n = nu * nv; bd = np.concatenate([np.arange(nv), np.arange(1, nu) * nv + nv - 1, (nu - 1) * nv + np.arange(nv - 2, -1, -1), np.arange(nu - 2, 0, -1) * nv]); bn = np.roll(bd, -1)
    F = orient(X, [np.concatenate([g, g[:, ::-1] + n]), np.stack([bn, bd, bd + n, bn + n], 1)]); s_ = np.stack([U * S.arc(.5)[-1], Vv], -1).reshape(-1, 2); P.add(X, F, body, w(X) if callable(w) else w, np.concatenate([s_, s_]), edge=np.concatenate([ed, ed]))
    if trim: rim_tube(P, S, w, trim, max(5, int(nu * dens)), max(5, int(nv * dens)), th * .5, u0, u1, v0, v1, trim_mat, ts, round_)
    return P


def spiral(turns=2.6, r0=.06, r1=.80, n=90, phase=0.):
    """The narutomaki swirl as a unit curve in the plane; also returns a taper."""
    t = np.linspace(0, 1, n); r = r0 + (r1 - r0) * t ** .92; a = phase + turns * 2 * np.pi * t; return np.stack([r * np.cos(a), r * np.sin(a)], 1), .35 + .65 * np.sin(np.pi * np.clip(t * .93 + .07, 0, 1)) ** .5


def mon(P, c, n, up, R_, w, relief=.10, mat='gold', turns=2.4, seg=70, ring=True, mirror=False):
    """Raised gold naruto spiral with a scalloped ring, centred at c facing n."""
    n = unit(n); y = unit(np.asarray(up, float) - n * (np.asarray(up, float) @ n)); x = np.cross(y, n) * (-1 if mirror else 1); q, tp = spiral(turns, n=seg); add_tube(P, np.asarray(c) + (q[:, :1] * x + q[:, 1:] * y) * R_ * .92, R_ * relief * tp, mat, w, 5, up=n)
    if ring: a = np.linspace(0, 2 * np.pi, 60, endpoint=False); rr = R_ * (1.06 + .055 * np.cos(12 * a)); add_tube(P, np.asarray(c) + (np.cos(a) * rr)[:, None] * x + (np.sin(a) * rr)[:, None] * y, R_ * relief * .85, mat, w, 5, closed=True, up=n)
    return P


# ---- COSTUME: pieces -------------------------------------------------------------------------------------------------------------------
def surf(fn, out, u=.5, v=.5): S = Surf(fn); S.flip = 1. if (S(u, v, 1.) - S(u, v, 0.)) @ np.asarray(out, float) > 0 else -1.; return S
def st(*a): return np.stack(np.broadcast_arrays(*a), -1)


def snap(P, off=0., it=8):
    """Drop points onto the (un-carved) head surface, `off` above it."""
    P = np.asarray(P, np.float32); sh = P.shape; P = P.reshape(-1, 3); o = np.broadcast_to(np.asarray(off, np.float32), sh[:-1]).reshape(-1)
    for _ in range(it): d = head_base(P) - o; g = grad(head_base, P); P = P - (d / ((g * g).sum(-1) + 1e-3))[:, None] * g
    return P.reshape(sh).astype(float)


def w_torso(V): z = V[:, 2]; a, b = sstep(1.00, 1.20, z), sstep(1.22, 1.46, z); return {'hips': 1 - a, 'spine': a * (1 - b), 'chest': a * b}


_rx = curve([.95, 1.06, 1.2, 1.4, 1.6, 1.76, 1.92], [.54, .532, .548, .590, .612, .585, .50]); _ry = curve([.95, 1.06, 1.2, 1.4, 1.6, 1.76, 1.92], [.462, .458, .475, .505, .515, .485, .41])


def cuirass(B):
    P = Part(); f = lambda z0, z1: (lambda u, v: (lambda z: st(_rx(z) * np.sin(2 * np.pi * u), .03 - _ry(z) * np.cos(2 * np.pi * u), z))(z0 + (z1 - z0) * v)); S = surf(f(1.66, 1.02), (0, -1, 0), 0., .5); lamellar(P, S, 5, w_torso, nu=60, closed=True, sp=.0425, hw=.0172, xk=False)
    for c, hw in ((0., .150), (.5, .165)):          # breast plate and back plate
        g = lambda u, v, c=c, hw=hw: (lambda a: (lambda z: st(_rx(z) * np.sin(a), .03 - _ry(z) * np.cos(a), z))(1.862 - .035 * np.cos((u - .5) * 3.) - (.175 - .02 * np.cos((u - .5) * 3.)) * v))(2 * np.pi * (c + (u - .5) * 2 * hw)); T = surf(g, (0, -1 if c == 0 else 1, 0)); T0 = Surf(lambda u, v, T=T: T(u, v, .030), T.flip); plate(P, T0, 'chest', nu=26, nv=7, th=.022, trim=.0135, round_=.16)
        n = T0(.5, .52, 1.) - T0(.5, .52, 0.); mon(P, T0(.5, .52, .026), n, (0, 0, 1), .064, 'chest', relief=.15)
        for u in (.10, .90): stud(P, T0(u, .5, .022), n * [1, 1, 1], .020, 'chest')
    for g in (1, -1):                                  # shoulder straps with a gold buckle
        c = spline([(.27, -.44, 1.80), (.315, -.36, 1.90), (.36, -.16, 1.955), (.375, .05, 1.965), (.36, .25, 1.945), (.32, .40, 1.88), (.28, .47, 1.80)], 22); wd = unit(np.array([.90, 0, -.42])); S = surf(lambda u, v, c=c, g=g: st(*[np.interp(u, np.linspace(0, 1, 22), c[:, k]) for k in range(3)]) * [g, 1, 1] + (v - .5)[..., None] * .17 * wd * [g, 1, 1], (g * .3, 0, 1)); plate(P, S, 'chest', nu=22, nv=7, th=.024, trim=.010, round_=.22)
        for u in (.14, .86): stud(P, S(u, .5, .024), S(u, .5, 1.) - S(u, .5, 0.), .026, 'chest')
    ob = P.build('ARMOR_do', B, sharp=50); return ob


def stud(P, c, n, r, w, mat='gold', seg=8):
    """Domed rivet."""
    n = unit(n); x = unit(np.cross(n, [.31, .2, .93])); y = np.cross(n, x); a = np.linspace(0, 2 * np.pi, seg, endpoint=False); V = np.concatenate([[np.asarray(c) + (np.cos(t) * x + np.sin(t) * y) * r * k + n * r * h for t in a] for k, h in ((1.12, -.2), (1., .28), (.62, .66))] + [[np.asarray(c) + n * r * .80]]); F = [grid(3, seg, cv=True), np.stack([2 * seg + np.arange(seg), 2 * seg + (np.arange(seg) + 1) % seg, np.full(seg, 3 * seg)], 1)]
    if (np.cross(V[seg] - V[0], V[1] - V[0]) @ (V[0] - np.asarray(c))) > 0: F = [f[:, ::-1] for f in F]
    P.add(V, F, mat, w); return P


def sode(B):
    """Broad shoulder guard: rest slope ~30 degrees off the arm so it clears the sleeve; hinges on sode.L"""
    P = Part(); L = .70; n = 60; s_ = np.linspace(0, 1, n); a = (66 - 50 * s_ ** .8) * D2; X = np.concatenate([[0], np.cumsum(np.sin(a))])[:-1] * L / n; Z = -np.concatenate([[0], np.cumsum(np.cos(a))])[:-1] * L / n
    fn = lambda u, v: (lambda q, v_: st(.575 + np.interp(v_, s_, X) + (v_ - np.clip(v_, 0, 1)) * L * .3 - np.where(q < 0, .125 + .125 * v_, .055 + .09 * v_) * q ** 2, .00 + q * (.355 + .125 * np.clip(v_, 0, 1) ** .8), 1.915 + np.interp(v_, s_, Z) - (v_ - np.clip(v_, 0, 1)) * L * .95 - .035 * q ** 2 * (1 - v_)))(2 * u - 1, v)
    S = surf(fn, (1, 0, .4)); plate(P, S, 'sode.L', nu=22, nv=5, th=.026, v0=0., v1=.155, trim=.0135, round_=.12); lamellar(P, S, 5, 'sode.L', nu=22, v0=.165, v1=1., tilt=.028, sp=.040, hw=.0160)
    for u in (.12, .5, .88): stud(P, S(u, .075, .024), S(u, .075, 1.) - S(u, .075, 0.), .022, 'sode.L')
    for u in (.30, .70): add_tube(P, S(np.array([u, u, u + .012, u + .03]), np.array([-.05, .02, .07, .10]), np.array([.0, .035, .045, .03])), .014, 'cord', 'sode.L', 6, tint=np.tile(RED, (24, 1)))
    return P


def skirt(k, w0, w1, c0, c1, rows=4, L=.47, bone=None):
    h = R.HINGES[k]; p, o = np.array(h['p'], float), np.array(h['out'], float); lat = np.cross(o, [0, 0, 1.]); P = Part()
    def fn(u, v): q = 2 * u - 1; w = w0 + (w1 - w0) * v; d = .050 + .085 * v + .05 * v * v - (c0 + (c1 - c0) * v) * q ** 2; return p + st(q * w) * lat + st(d) * o + st(0 * q, 0 * q, -.005 - L * v)
    return lamellar(P, surf(fn, o), rows, bone or k, nu=16, sp=.040, tilt=.024, hw=.0158)


def sash(B):
    P = Part(); n, m = 72, 13; a = np.linspace(0, 2 * np.pi, n, endpoint=False); t = np.linspace(0, 2 * np.pi, m, endpoint=False); A_, T = np.meshgrid(a, t, indexing='ij'); zz = 1.045 + .028 * np.cos(A_) + .074 * np.sin(T) * (1 + .10 * np.sin(3 * A_)); fold = .010 * np.sin(5 * T + 2 * np.sin(2 * A_)) + .006 * np.sin(9 * T + 3 * A_); r = .030 + .026 * np.cos(T) + fold * (np.cos(T) > -.2)
    V = st((_rx(zz) + .022 + r) * np.sin(A_), .03 - (_ry(zz) + .022 + r) * np.cos(A_), zz).reshape(-1, 3); P.add(V, orient(V, [grid(n, m, cu=True, cv=True)]), 'cloth_indigo', 'hips', np.stack([A_.ravel() * .5, T.ravel() * .08], 1))
    S = Surf(lambda u, v: st((_rx(1.05) + .078) * np.sin(2 * np.pi * u), .03 - (_ry(1.05) + .078) * np.cos(2 * np.pi * u), 1.045 + .028 * np.cos(2 * np.pi * u) + v)); u = np.linspace(0, 1, 64, endpoint=False)
    for dz in (.020, -.020): add_tube(P, S(u, dz), .0085, 'gold', 'hips', 5, closed=True)
    fn = lambda q: knot_sdf(q, np.array([-.435, -.375, 1.035]), R.rz(-48)); V, Q = C.sdf_mesh(fn, (-.62, -.55, .88), (-.25, -.20, 1.20), .014); P.add(V, orient(V, [Q.astype(int)]), 'cloth_indigo', 'hips', V[:, [0, 2]]); return P


def knot_sdf(P, c, Rm, k=1.):
    """A small folded cloth knot."""
    q = (P - np.asarray(c, np.float32)) @ np.asarray(Rm, np.float32) / k; E = C.sd_ellipsoid; r = np.hypot(q[..., 0], q[..., 2]) + 1e-6; an = np.arctan2(q[..., 2], q[..., 0]); d = E(q, (0, -.012, 0), (.052, .050, .058)); d = C.smin(d, E(q, (.066, .0, .012), (.062, .034, .046), R.ry(18)), .018); d = C.smin(d, E(q, (-.066, .0, .006), (.062, .034, .044), R.ry(-14)), .018)
    return (d + .0045 * np.sin(an * 2 + r * 95 + 3 * np.sin(an))) * k


def chain_frame(B, k):
    c = B.S.CH[k]; r = B.S.rest[f'{k}.0']; return np.array(c['root'], float), r[:3, 1], r[:3, 0], r[:3, 2], c['n'], c['seg']


def chain_w(k, t, n):
    """Linear weights between neighbouring ribbon bones; t in segments."""
    c = np.clip(np.asarray(t) - .5, 0, n - 1 - 1e-6); i = np.floor(c).astype(int); f = c - i; W = {}
    for j in range(n): W[f'{k}.{j}'] = np.where(i == j, 1 - f, 0) + np.where(i + 1 == j, f, 0)
    return W


def ribbon(B, k, width, mat, seed, th=.010, nw=9, ns=40, tip=.55, t0=-.25, gather=.35, wave=.030, fray=18):
    """Cloth streamer skinned along a verlet chain: gathered at the knot, rippled, with a torn diagonal end and loose threads."""
    p0, d, x, nrm, n, seg = chain_frame(B, k); rng = np.random.default_rng(seed); P = Part(); s_ = np.linspace(-1, 1, nw); cut = tip * (.5 * (s_ + 1)) + .10 * rng.uniform(-1, 1, nw); u = np.linspace(0, 1, ns)[:, None]; T = t0 + (n - t0 - cut[None]) * u; ph = rng.uniform(0, 6)
    w = width * (gather + (1 - gather) * sstep(-.1, 1.3, T)) * (1 + .05 * np.sin(T * 1.2 + ph)); rip = wave * sstep(0, 1.5, T) * (np.sin(T * 1.55 + ph + .9 * s_) + .35 * np.sin(T * 3.1 + 2 * ph - 1.1 * s_)) + w * (.16 * np.cos(s_ * 2.2 + T * .5) + .10 * np.cos(s_ * 6.5 + ph)) * (.30 + 1.1 * np.exp(-T * .9))
    X = p0 + d * (T * seg)[..., None] + x * (w * s_)[..., None] + nrm * rip[..., None]; e = 1e-9; nn = np.cross(np.gradient(X, axis=0), np.gradient(X, axis=1)); nn = unit(nn + e); V = np.concatenate([(X + nn * th / 2).reshape(-1, 3), (X - nn * th / 2).reshape(-1, 3)]); g = grid(ns, nw); N = ns * nw
    bd = np.concatenate([np.arange(ns) * nw, (ns - 1) * nw + np.arange(1, nw), np.arange(ns - 2, -1, -1) * nw + nw - 1, np.arange(nw - 2, 0, -1)]); bn = np.roll(bd, -1); uv = np.stack([(w * s_), T * seg], -1).reshape(-1, 2); P.add(V, orient(V, [np.concatenate([g, g[:, ::-1] + N]), np.stack([bn, bd, bd + N, bn + N], 1)]), mat, chain_w(k, np.tile(T.ravel(), 2), n), np.tile(uv, (2, 1)))
    for i in range(fray):    # frayed threads
        q = rng.uniform(-.97, .97); a = np.array([np.interp(q, s_, X[-1, :, c]) for c in range(3)]); tt = float(np.interp(q, s_, T[-1])); L = rng.uniform(.03, .11); v = unit(d + x * rng.normal(0, .35) + nrm * rng.normal(0, .35)); pts = a - d * .01 + np.outer(np.linspace(0, 1, 5), v) * L + np.outer(np.linspace(0, 1, 5) ** 2, x * rng.normal(0, .02) + nrm * rng.normal(0, .02)); add_tube(P, pts, np.linspace(.0030, .0012, 5), mat, chain_w(k, np.full(20, min(tt, n)), n), 4)
    return P


def kote(B):
    """Forearm guard: indigo sleeve, five lacquered splints, gold bands, silk ties, and a domed plate on the back of the hand."""
    r = B.S.rest; el, wr = r['loarm.L'][:3, 3], r['hand.L'][:3, 3]; H = r['hand.L'][:3, :3]; l = unit(wr - el); n0 = unit(-H[:, 2] - l * (-H[:, 2] @ l)); t0 = np.cross(l, n0); P = Part(); rad = curve([.0, .10, .22, .40, .56, .62], [.128, .143, .147, .122, .100, .098]); L0, L1 = .115, .545
    S = surf(lambda u, v: (lambda a, q: el + st(q) * l + st(rad(q)) * (st(np.cos(a)) * n0 + st(np.sin(a)) * t0))(2 * np.pi * u, L0 + (L1 - L0) * v), n0, 0.); u = np.linspace(0, 1, 30, endpoint=False); v = np.linspace(0, 1, 10); Up, Vp = np.meshgrid(u, v, indexing='ij'); X = S(Up, Vp, .004 + .004 * np.sin(Vp * 40)).reshape(-1, 3); g = grid(30, 10, cu=True); c = X[g[0]]; g = g if np.cross(c[1] - c[0], c[2] - c[0]) @ (c[0] - el - l * ((c[0] - el) @ l)) > 0 else g[:, ::-1]; P.add(X, g, 'cloth_indigo', 'loarm.L', np.stack([Up.ravel() * .8, Vp.ravel() * .43], 1))
    for q, rr in ((.0, .016), (1., .015)): add_tube(P, S(u, q, .006), rr, 'gold', 'loarm.L', 7, closed=True)
    for i in range(5): c = (i - 2) * .092; T = Surf(lambda u, v, c=c: S.fn(c + (u - .5) * .078 * (1 - .10 * v), v), S.flip); T = Surf(lambda u, v, T=T: T(u, v, .010), T.flip); plate(P, T, 'loarm.L', nu=5, nv=8, th=.016, v0=.07, v1=.93, trim=.0065, round_=.22, ts=4, dens=.9)
    for q in (.20, .80): add_tube(P, S(u, q, .028 * np.clip(np.cos(2 * np.pi * u) + .45, 0, 1) + .008), .0125, 'cord', 'loarm.L', 6, closed=True, tint=np.tile(RED, (180, 1)))
    hm = np.stack([-H[:, 0], H[:, 1], H[:, 2]], 1); D = Surf(lambda u, v: wr + st(.100 * (2 * u - 1) * (1 - .25 * v), .005 + .195 * v, -(.026 + .062 * np.sqrt(np.clip(1.08 - (2 * u - 1) ** 2 * .95, .02, 2)) * (1 - .55 * (2 * v - 1) ** 2))) @ hm.T); D.flip = 1. if (D(.5, .5, 1.) - D(.5, .5, 0.)) @ -H[:, 2] > 0 else -1.; plate(P, D, 'hand.L', nu=11, nv=9, th=.012, trim=.009, round_=.45); mon(P, D(.5, .5, .014), -H[:, 2], H[:, 1], .040, 'hand.L', relief=.17, seg=44, turns=2., ring=False)
    return P


def suneate(B):
    """Shin guard: three curved plates over indigo gaiters, silk ties and a flared knee plate."""
    r = B.S.rest; kn, an = r['shin.L'][:3, 3], r['foot.L'][:3, 3]; l = unit(an - kn); n0 = r['shin.L'][:3, 2]; n0 = unit(n0 - l * (n0 @ l)); t0 = np.cross(l, n0); P = Part(); rad = curve([-.12, -.04, .05, .20, .40, .56, .62], [.205, .172, .150, .151, .124, .104, .102]); L0, L1 = .075, .535
    S = surf(lambda u, v: (lambda a, q: kn + st(q) * l + st(rad(q)) * (st(np.cos(a)) * n0 + st(np.sin(a)) * t0))(2 * np.pi * u, L0 + (L1 - L0) * v), n0, 0.); u = np.linspace(0, 1, 32, endpoint=False); v = np.linspace(0, 1, 10); Up, Vp = np.meshgrid(u, v, indexing='ij'); X = S(Up, Vp, .003 + .004 * np.sin(Vp * 44)).reshape(-1, 3); g = grid(32, 10, cu=True); c = X[g[0]]; g = g if np.cross(c[1] - c[0], c[2] - c[0]) @ (c[0] - kn - l * ((c[0] - kn) @ l)) > 0 else g[:, ::-1]; P.add(X, g, 'cloth_indigo', 'shin.L', np.stack([Up.ravel() * .9, Vp.ravel() * .46], 1))
    for q, rr in ((.0, .014), (1., .014)): add_tube(P, S(u, q, .006), rr, 'gold', 'shin.L', 7, closed=True)
    for c, hw in ((0., .076), (.155, .066), (-.155, .066)): T = Surf(lambda u, v, c=c, hw=hw: S(c + (u - .5) * 2 * hw, v, .010 + .016 * (1 - (2 * u - 1) ** 2)), S.flip); plate(P, T, 'shin.L', nu=8, nv=9, th=.018, v0=.10, v1=.95, trim=.0085, round_=.18, ts=5, dens=.9)
    K_ = surf(lambda u, v: (lambda a, q: kn + st(q) * l + st(np.minimum(rad(q), .158) + .020) * (st(np.cos(a)) * n0 + st(np.sin(a)) * t0))(2 * np.pi * (u - .5) * .33, -.062 + .145 * v + .045 * (2 * u - 1) ** 2), n0); plate(P, K_, 'shin.L', nu=14, nv=7, th=.018, trim=.011, round_=.32); mon(P, K_(.5, .46, .020), K_(.5, .46, 1.) - K_(.5, .46, 0.), -l,   .040, 'shin.L', relief=.16, seg=40, turns=2.1, ring=False)
    for q in (.30, .78): add_tube(P, S(u, q, .036 * np.clip(np.cos(2 * np.pi * u) * 1.6 + .55, 0, 1) + .008), .0125, 'cord', 'shin.L', 6, closed=True, tint=np.tile(RED, (192, 1)))
    return P


def both(pts): """Mirror a half outline (front centre -> back centre) into a closed loop."""; p = np.asarray(pts, float); return np.concatenate([p, (p * [-1, 1, 1])[-2:0:-1]])


DOME = both([(0, .275, 2.955), (.20, .28, 2.965), (.42, .325, 2.975), (.62, .375, 2.92), (.82, .41, 2.84), (.95, .49, 2.79), (.90, .645, 2.765), (.63, .79, 2.755), (.31, .858, 2.75), (0, .872, 2.75)]); CROWN = np.array([0, .53, 3.43])


class Dome:
    """Helmet bowl as a function (u around, r 0 crown .. 1 rim, offset)."""
    def __init__(s): s.B = spline(DOME, 90, closed=True); s.t = np.linspace(0, 1, 90, endpoint=False)
    def __call__(s, u, r, o=0.):
        u, r = np.broadcast_arrays(np.asarray(u, float) % 1., np.asarray(r, float)); b = np.stack([np.interp(u, np.append(s.t, 1.), np.append(s.B[:, k], s.B[0, k])) for k in range(3)], -1); a = np.clip(r, 0, 1.) * np.pi / 2; f = np.sin(a) ** .80; g = np.clip(np.cos(a), 0, 1) ** .86; p = st(CROWN[0] + (b[..., 0] - CROWN[0]) * f, CROWN[1] + (b[..., 1] - CROWN[1]) * f, b[..., 2] + (CROWN[2] - b[..., 2]) * g); c = unit((p - np.array([0, .53, 2.70])) / [.9, .42, .72] / [.9, .42, .72]); return p + c * np.broadcast_to(o, u.shape)[..., None]


def kabuto(B):
    """Half helmet: ribbed bowl behind the eyes, flared laced neck guard, turned-back wings, crescent crest with the narutomaki. All on 'head'."""
    P = Part(); w = 'head'; n = 90; dome = Dome(); th = dome.t
    rr = np.concatenate([np.linspace(.04, .90, 11), [.95, .985, 1.]]); U, Rr = np.meshgrid(th, rr, indexing='ij'); X = dome(U, Rr, .0); inn = dome(th[:, None], np.array([[1., .96, .86]]), np.array([[-.030, -.034, -.05]])); X = np.concatenate([X, inn], 1); m = X.shape[1]; ed = np.zeros((n, m)); ed[:, 12:14] = .75; g = grid(n, m, cu=True); v = X.reshape(-1, 3); c = v[g[5]]; g = g if np.cross(c[1] - c[0], c[2] - c[0]) @ (c[0] - [0, .5, 2.7]) > 0 else g[:, ::-1]; P.add(v, g, 'lacquer', w, np.stack([U[:, :1].repeat(m, 1).ravel() * 4, np.tile(np.arange(m) / m, n)], 1), edge=ed.ravel())
    us = np.linspace(0, 1, 19)[:-1]
    for i, u in enumerate(us): big = i == 0; add_tube(P, dome(u, np.linspace(.13, .965, 12), .004), (.020 if big else .0115), 'gold' if big or i % 3 == 0 else 'lacquer', w, 5, up=(0, 0, 1))
    for i, u in enumerate(us):       # rows of star rivets between the ribs
        for q in (.34, .48, .62): uu = u + .5 / 18; c = dome(uu, q); stud(P, c, dome(uu, q, 1.) - c, .0135, w, seg=6)
    V, F, uv = C.revolve([(.0, .085), (.022, .080), (.030, .058), (.052, .054), (.060, .038), (.050, .030), (.078, .024), (.100, .010), (.112, -.010), (.108, -.03)], 30); V = V + CROWN + [0, 0, -.012]; P.add(V, orient_out(V, F, CROWN - [0, 0, .1]), 'gold', w, uv)
    for a in np.arange(8) / 8 * 2 * np.pi: stud(P, CROWN + [.088 * math.cos(a), .088 * math.sin(a), .008], (math.cos(a) * .5, math.sin(a) * .5, 1), .016, w, seg=6)
    add_tube(P, dome(th, 1., .006), .0165, 'gold', w, 8, closed=True)
    # neck guard: three laced rows, tight at the back (the tails drape over it), flaring wide at the sides
    ring = lambda b, v_: st((1.050 + .40 * v_) * np.sin(b), .035 + (.850 + .030 * np.sin(np.pi * np.clip(v_, 0, 1))) * np.cos(b), 2.765 - .560 * v_ - .02 * np.cos(2 * b) + .07 * v_ * np.sin(b) ** 2)
    S = surf(lambda u, v: ring((u - .5) * 2 * 84 * D2, np.clip(v, -.1, 1.1)), (0, 1, 0)); lamellar(P, S, 3, w, nu=48, tilt=.030, sp=.045, hw=.0180, th=.020)
    # fukigaeshi: the first two rows turn back into wings that carry the crest
    for g in (1, -1):
        def E_(u, v, g=g): ln = .50 - .24 * v; return st(g * (1.030 + .13 * v + u * ln), .125 - .125 * np.sin(np.clip(u, -.1, 1.1) * np.pi * .78) + .13 * u ** 2, 2.865 - .430 * v + u * (.235 - .115 * v) + .06 * u ** 2)
        E = surf(E_, (0, -1, 0)); plate(P, E, w, nu=18, nv=16, th=.024, trim=.0165, round_=.17, body='lacquer_red'); mon(P, E(.47, .47, .028), E(.47, .47, 1.) - E(.47, .47, 0.), (g * .30, 0, 1), .108, w, relief=.12, mirror=g < 0)
    crescent(P, w); return P


def headtop(x, y, z0=3.45, n=26):
    """Height of the head skin seen from above."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); z = np.linspace(z0, 2.35, 90); d = head_base(np.stack(np.broadcast_arrays(x[..., None], y[..., None], z), -1).astype(np.float32)); i = np.clip((d < 0).argmax(-1), 1, 89); lo, hi = z[i], z[i - 1]
    for _ in range(n): m = (lo + hi) / 2; k = head_base(np.stack([x, y, m], -1).astype(np.float32)) < 0; lo = np.where(k, m, lo); hi = np.where(k, hi, m)
    return lo


def brow(P, w):
    """Lacquered brow guard with the gold swirl, filling the valley between the eyes, on a red padded cloth."""
    q_ = np.array([(.36, 2.985), (.15, 3.035), (-.10, 3.085), (-.30, 3.075), (-.47, 3.005), (-.61, 2.915), (-.745, 2.812)]); c = spline(q_, 60); sv = np.linspace(0, 1, 60); cy, cz = (lambda v: np.interp(v, sv, c[:, 0])), (lambda v: np.interp(v, sv, c[:, 1])); hw = curve([0, .30, .50, .68, .84, 1.], [.108, .098, .108, .148, .168, .140])
    def fn(grow, sink):
        def f(u, v): q = 2 * u - 1; g = grow * sstep(.30, .75, v); v2 = v * (1 - .20 * np.abs(q) ** 1.9) * (1 + g * 1.05); e = np.clip(v2 - 1, 0, 1); return st(q * (hw(v) + g), cy(v2) - e * .55, cz(v2) - e * .42 - sink - .022 * q ** 2 + .012 * np.clip(1 - np.abs(q) * 5, 0, 1) * sstep(.75, .5, v))
        return f
    pad = fn(.029, .020); a, b = np.meshgrid(np.linspace(-1, 1, 17), np.linspace(-.1, 1, 34), indexing='ij'); a, b = round_rect(a, b, .42); X = pad((a + 1) / 2, (b + 1) / 2); ht = headtop(X[..., 0], X[..., 1]); fr = sstep(.62, .80, (b + 1) / 2); edge = np.maximum(sstep(.66, 1., np.abs(a)), sstep(.80, 1., b)) * fr; X[..., 2] = X[..., 2] * (1 - edge) + np.minimum(ht + .018, X[..., 2] + .05) * edge
    n0, m0 = X.shape[:2]; g = grid(n0, m0); v = X.reshape(-1, 3); c4 = v[g[m0 * 4 + 5]]; g = g if np.cross(c4[1] - c4[0], c4[2] - c4[0])[2] > 0 else g[:, ::-1]; P.add(v, g, 'cloth_red', w, np.stack([v[:, 0], v[:, 1]], 1)); sd = np.concatenate([np.arange(m0 - 1), np.arange(n0) * m0 + m0 - 1, (n0 - 1) * m0 + np.arange(m0 - 2, -1, -1)]); add_tube(P, spline(v[sd] + [0, 0, .002], 90), .0115, 'cloth_red', w, 6, up=(0, 0, 1))
    S = surf(fn(0., 0.), (0, 0, 1)); plate(P, S, w, nu=17, nv=28, th=.022, trim=.0145, round_=.21); add_tube(P, S(np.full(22, .5), np.linspace(.02, .56, 22), .020), .0105, 'gold', w, 6, up=(0, 0, 1)); mon(P, S(.5, .775, .028), S(.5, .775, 1.) - S(.5, .775, 0.), (0, 0, 1), .098, w, relief=.135, seg=60, turns=2.3, ring=False)
    clear_eyes(P, .478)          # it may nestle into the eye mounds but never into the sockets


def clear_eyes(P, r):
    """Push every vertex of a part out of the two eyeball spheres (radius r)."""
    for V in P.V:
        for sg in (1, -1): c = np.array(K['eye']) * [sg, 1, 1]; d = V - c; n = np.linalg.norm(d, axis=1); m = n < r; V[m] = c + d[m] * (r / np.maximum(n[m], 1e-6))[:, None]


def orient_out(V, F, c):
    """Orient an open cap away from an inner point."""
    f = F[len(F) // 2]; n = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]); return F if n @ (V[f].mean(0) - c) > 0 else F[:, ::-1]


def badge(P, c, n, R_, w):
    n = unit(n); y = unit(np.array([0, 0, 1.]) - n * n[2]); x = np.cross(y, n); prof = np.array([(1.0, -.32), (1.0, .10), (.97, .20), (.90, .265), (.80, .29), (.6, .30), (.4, .305), (.2, .31), (.02, .31)]); m = 70; a = np.linspace(0, 2 * np.pi, m, endpoint=False); lob = 1 + .050 * np.cos(14 * a); V = []; co = []
    for r, h in prof: k = r * (1 + (lob - 1) * sstep(.45, 1, r)); V.append(c + (np.cos(a) * k * R_)[:, None] * x + (np.sin(a) * k * R_)[:, None] * y + n * h * R_ * .62); co.append(np.stack([np.cos(a) * k, np.sin(a) * k, 0 * a], 1))
    V, co = np.concatenate(V), np.concatenate(co); g = grid(len(prof), m, cv=True); c4 = V[g[m * 4]]; g = g if np.cross(c4[1] - c4[0], c4[2] - c4[0]) @ n > 0 else g[:, ::-1]; P.add(V, g, 'naruto', w, monco=co)
    add_tube(P, c + n * R_ * .02 + ((np.cos(a) * lob * 1.05 * R_)[:, None] * x + (np.sin(a) * lob * 1.05 * R_)[:, None] * y), R_ * .105, 'gold', w, 8, closed=True, up=n)


def crescent(P, w, Ro=.80, zo=4.075, Ri=.745, zi=4.285, y0=.215, lean=8.):
    """The golden moon with the narutomaki at its centre. It stands on a stem behind the eyes and in front of the bowl, open at the top, so an overhead blade passes through the notch."""
    k = (Ro ** 2 - Ri ** 2 - zo ** 2 + zi ** 2) / (2 * (zi - zo)); x = math.sqrt(max(Ro ** 2 - (k - zo) ** 2, 1e-6)); to, ti = math.atan2(x, -(k - zo)), math.atan2(x, -(k - zi)); m = 64; t = np.linspace(-1, 1, m); s_ = np.linspace(-1, 1, 9); L = lambda X: (np.asarray(X, float) - [0, 0, 3.0]) @ R.rx(-lean).T + [0, y0, 3.0]
    A_ = np.stack([Ro * np.sin(t * to), zo - Ro * np.cos(t * to)], 1); B_ = np.stack([Ri * np.sin(t * ti), zi - Ri * np.cos(t * ti)], 1); w_ = np.linalg.norm(A_ - B_, axis=1); q = A_[:, None] + (B_ - A_)[:, None] * ((s_ + 1) / 2)[None, :, None]; h = .11 * np.minimum(w_, .20)[:, None] * np.sqrt(np.clip(1 - np.abs(s_) ** 2.4, 0, 1)) + .006 + .012 * gauss(s_, .15)[None] * np.clip(w_ / .1, 0, 1)[:, None]
    f = lambda sg: st(q[..., 0], sg * h, q[..., 1]); X = L(np.concatenate([f(-1).reshape(-1, 3), f(1).reshape(-1, 3)])); g = grid(m, 9); N = m * 9; bd = np.concatenate([np.arange(m) * 9, (m - 1) * 9 + np.arange(1, 9), np.arange(m - 2, -1, -1) * 9 + 8, np.arange(7, 0, -1)]); bn = np.roll(bd, -1); P.add(X, orient(X, [np.concatenate([g, g[:, ::-1] + N]), np.stack([bn, bd, bd + N, bn + N], 1)]), 'gold_polished', w, np.zeros((len(X), 2)))
    zb = zo - Ro + (zi - Ri - zo + Ro) * .52; add_tube(P, L(st(np.zeros(9), np.zeros(9) + .010, np.linspace(2.93, zb, 9))), [.050, .046, .036, .030, .030, .034, .046, .05, .05], 'gold', w, 8, up=(0, 1, 0), squash=1.6); badge(P, L([0, -.034, zb]), unit([0, -1, .16]), .172, w)


def hachimaki(B, dome):
    """Red band tied round the helmet bowl, knotted at the back."""
    P = Part(); n = 110; u = np.linspace(0, 1, n, endpoint=False); s_ = np.linspace(-1, 1, 9); U, S_ = np.meshgrid(u, s_, indexing='ij'); mid = .845 - .012 * np.cos(4 * np.pi * U); off = .024 + .007 * np.cos(S_ * 6 + 3 * np.sin(U * 40)) + .004 * np.sin(U * 330 + S_ * 4) - .016 * np.abs(S_) ** 6
    A_ = dome(U, mid + S_ * .078, off); B_ = dome(U, mid + S_ * .078, -.004); V = np.concatenate([A_, B_[:, ::-1]], 1).reshape(-1, 3); g = grid(n, 18, cu=True, cv=True); g = g[np.tile((np.arange(18) < 8) | (np.arange(18) == 17) | (np.arange(18) == 8), n)]; c = V[g[4]]; g = g if np.cross(c[1] - c[0], c[2] - c[0]) @ (c[0] - [0, .5, 2.8]) > 0 else g[:, ::-1]; P.add(V, g, 'cloth_red', 'head', np.stack([np.repeat(u * 5.0, 18), np.tile(np.concatenate([s_, s_[::-1]]) * .066, n)], 1))
    k = dome(.5, .845, .055); fn = lambda q: knot_sdf(q, k, R.rz(180) @ R.rx(-6), 1.45); V, Q = C.sdf_mesh(fn, k - [.24, .15, .16], k + [.24, .15, .16], .0145); P.add(V, orient(V, [Q.astype(int)]), 'cloth_red', 'head', V[:, [0, 2]]); return P


def dew(B, H, n=74, seed=11):
    """Condensation: tiny clear beads on the rigid part of the head skin, the eye mounds and the bowl. Returns (beads on the skin, beads on the helmet): the second set leaves with the helmet."""
    rng = np.random.default_rng(seed); W = H.weights(); V = H.V; N = unit(grad(head_base, V.astype(np.float32))); op, r = eye_open(eye_local(V.astype(np.float32))); ok = (W['head'] > .97) & (H.dep < .015) & (V[:, 2] > 2.60) & ((op > .30) | (r > .62)) & ~((V[:, 1] > .16) & (V[:, 2] < 3.3)) & ((np.abs(V[:, 0]) > .24) | (V[:, 1] < -.80)) & (np.linalg.norm(np.stack([np.abs(V[:, 0]), V[:, 1], V[:, 2]], 1) - NOSTRIL, axis=1) > .09); I = np.nonzero(ok)[0]; pts = []
    for i in rng.permutation(I):
        rad = float(np.clip(.0065 * math.exp(rng.normal(0, .55)), .0042, .0190))
        if all(np.linalg.norm(V[i] - q) > 1.6 * (rad + b) + .012 for q, _, b in pts): pts.append((V[i], N[i], rad))
        if len(pts) >= n: break
    nh = len(pts); dm = Dome()
    for _ in range(26): u, q, rad = rng.uniform(.02, .98), rng.uniform(.25, .72), float(np.clip(.0065 * math.exp(rng.normal(0, .5)), .0045, .0170)); a, b = dm(u, q), dm(u, q, 1.); pts.append((a, unit(b - a), rad))
    P, Q = Part(), Part(); k = 8; t = np.array([1.62, 1.25, .80, .38]); a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    for i, (c, nn, rad) in enumerate(pts):
        dn = np.array([0, 0, -1.]) - nn * -nn[2]; sag = np.linalg.norm(dn); y = unit(dn + 1e-6 * np.array([1, 0, 0])); x = np.cross(y, nn); st_ = 1 + .45 * sag * min(1, rad / .012); X = []
        for v in t: w = np.sin(v) * rad; hh = (np.cos(v) + .10) * rad * .52; X.append(c + (np.cos(a) * w)[:, None] * x + (np.where(np.sin(a) > 0, st_, 1.) * np.sin(a) * w)[:, None] * y + nn * hh)
        X = np.concatenate(X + [(c + nn * rad * .575 + y * rad * .12 * sag)[None]]); F = [grid(4, k, cv=True), np.stack([3 * k + np.arange(k), 3 * k + (np.arange(k) + 1) % k, np.full(k, 4 * k)], 1)]
        if np.cross(X[k] - X[0], X[1] - X[0]) @ (X[0] - c) > 0: F = [f[:, ::-1] for f in F]
        (P if i < nh else Q).add(X, F, 'dew', 'head')
    return P, Q


def collar(B):
    """Two layers of kimono collar in the neck opening."""
    P = Part(); a = np.linspace(0, 2 * np.pi, 56, endpoint=False)
    for rx, ry, z, r, mat in ((.440, .400, 1.940, .050, 'cloth_cream'), (.490, .442, 1.905, .050, 'cloth_indigo')): add_tube(P, np.stack([rx * np.sin(a), .02 - ry * np.cos(a), z - .055 * np.cos(a) ** 3 * (np.cos(a) > 0)], 1), r, mat, 'chest', 8, closed=True, up=(0, 0, 1), squash=.62)
    return P


def saya(B):
    """Scabbard: black urushi with drifting gold, vermilion tail third, horn mouth, silk sageo."""
    P = Part(); w = 'saya'; Y = B.S.rest['saya']; M = lambda q: q @ Y[:3, :3].T + Y[:3, 3]; L = 2.52; n, m = 60, 20; z = np.linspace(0, L, n); a = np.linspace(0, 2 * np.pi, m, endpoint=False); cx = lambda z: -.10 * ((np.asarray(z) + .05) / 2.45) ** 2 + .008; k = np.interp(z, [0, .03, L - .05, L - .015, L], [.94, 1, .92, .80, .45])
    V = st(cx(z)[:, None] + .083 * k[:, None] * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .85, .050 * k[:, None] * np.sin(a), np.repeat(z[:, None], m, 1)).reshape(-1, 3); g = grid(n, m, cv=True); red = np.repeat(z[:-1], m) > 1.70; V = M(V); P.add(V, orient(V, [g[~red], g[red], np.arange(m)[None, ::-1], np.arange((n - 1) * m, n * m)[None]]), 'lacquer', w, np.stack([np.tile(a, n) * .07, np.repeat(z, m)], 1)); P.M[-3] = 'lacquer_red'
    ring = lambda z0, h, r, mat, f=1.: add_tube(P, M(st(cx(z0) + .083 * f * np.cos(a), .050 * f * np.sin(a), z0 + 0 * a)), r, mat, w, 7, closed=True)
    for z0, r in ((.012, .016), (.07, .010), (1.70, .013), (1.735, .008)): ring(z0, 0, r, 'gold')
    for z0 in (L - .20, L - .02): ring(z0, 0, .014, 'gold', .93)
    b = np.linspace(0, 1, 150); t = b * 2 * np.pi * 7; add_tube(P, M(st(cx(.42 + .30 * b) + .096 * np.cos(t), .063 * np.sin(t), .42 + .30 * b)), .0150, 'cord', w, 6, tint=np.tile(INDIGO, (900, 1))); stud(P, M(np.array([[.0, -.058, .36]]))[0], -Y[:3, 1], .034, w, 'gold'); return P


HEM = .36                                            # breeches end this far down the thigh


def shorts(B, L):
    """Baggy breeches grown out of the leg sculpt (so the thigh can never poke through), pleated, gathered above the knee."""
    u = unit(L.kn - L.hj); x = unit(np.cross([0, 0, 1.], u)); y = np.cross(u, x); f32 = lambda a: np.asarray(a, np.float32)
    def fn(P):
        Q = f32(np.stack([np.abs(P[..., 0]), P[..., 1], P[..., 2]], -1)); q = Q - f32(L.hj); al = q @ f32(u); an = np.arctan2(q @ f32(y), q @ f32(x)); puff = .050 + .030 * np.abs(np.sin(np.clip((al + .05) / (HEM + .05), 0, 1) * np.pi)) ** 1.5 - .028 * sstep(HEM - .09, HEM - .01, al) + .012 * np.sin(an * 11 + 7 * al) * sstep(-.02, .2, al)
        leg = C.smax(L.leg(Q) - f32(puff), al - HEM, .022); return C.smin(leg, C.sd_ellipsoid(P, (0, .045, .965), (.500, .415, .235)), .08)
    V, Q = C.sdf_mesh(fn, (-1., -.80, .30), (1., .75, 1.25), .036); V = project(fn, C.smooth_mesh(V, Q, 2), 2); W = {'hips': 0.}; P = Part()
    for q, g in R.SIDES:
        al = (V * [g, 1, 1] - L.hj) @ u; w = sstep(-.06, .20, al) * sstep(.02, .14, V[:, 0] * g + .06); W['thigh.' + q] = w; W['hips'] = W['hips'] + w
    W['hips'] = 1 - W['hips']; P.add(V, orient(V, [Q.astype(int)]), 'cloth_komon', W, V[:, [0, 2]]); a = np.linspace(0, 2 * np.pi, 40, endpoint=False)      # silk tie at the hem
    c = L.hj + u * (HEM - .018); d = np.cos(a)[:, None] * x + np.sin(a)[:, None] * y; lo, hi = np.full(40, .05), np.full(40, .45)
    for _ in range(24): m = (lo + hi) / 2; k = fn(f32(c + d * m[:, None])) > 0; hi = np.where(k, m, hi); lo = np.where(k, lo, m)
    ring = c + d * (lo + .004)[:, None]
    for g, q in ((1, 'L'), (-1, 'R')): add_tube(P, ring * [g, 1, 1], .0135, 'cord', 'thigh.' + q, 6, closed=True, tint=np.tile(RED, (240, 1)))
    return P


def cape(B):
    """Short vermilion jinbaori on four verlet chains (their names share one noise seed, so it moves as a single cloth). Bilinear weights between chains."""
    ks = ('capeAD', 'capeBC', 'capeCB', 'capeDA'); ax = np.array([-1., -1 / 3, 1 / 3, 1.]); fr = [chain_frame(B, k) for k in ks]; n, seg = fr[0][4], fr[0][5]; nu, nv = 45, 26; a = np.linspace(-1.10, 1.10, nu); t = np.linspace(-.16, n - .02, nv); A_, T = np.meshgrid(a, t, indexing='ij'); X = np.zeros(A_.shape + (3,)); W = {}
    for i, k in enumerate(ks):
        h = np.interp(A_, ax, np.eye(4)[i]); lo = A_ < -1; hi = A_ > 1; h = np.where(lo, [(1 - (A_ + 1) * 1.5), (A_ + 1) * 1.5, 0 * A_, 0 * A_][i], np.where(hi, [0 * A_, 0 * A_, -(A_ - 1) * 1.5, 1 + (A_ - 1) * 1.5][i], h)); X += h[..., None] * (fr[i][0] + fr[i][1] * (T * seg)[..., None]); hw = np.clip(np.interp(np.clip(A_, -1, 1), ax, np.eye(4)[i]), 0, 1)
        for b, w in chain_w(k, T.ravel(), n).items(): W[b] = w * hw.ravel()
    out = unit(np.array([0, .92, .35])); q = T / n; X += out * (.015 + .078 * q * np.cos(A_ * 9.2) * sstep(-.05, .6, q) + .016 * np.cos(A_ * 21 + 2) * q)[..., None]; X[..., 1] -= .125 * sstep(.62, -.16, T); X[..., 1] -= .10 * np.abs(A_) ** 3 * (1 - .4 * q); X[..., 2] += (.050 * A_ ** 2 - .020) * sstep(.4, 1., q) + .035 * (1 - A_ ** 2) * sstep(.12, -.05, q)
    nn = unit(np.cross(np.gradient(X, axis=0), np.gradient(X, axis=1))); nn *= np.sign((nn * out).sum(-1).mean()); O = (X + nn * .009).reshape(-1, 3); I = (X - nn * .009).reshape(-1, 3); g = grid(nu, nv); N = nu * nv; bd = np.concatenate([np.arange(nu) * nv, (nu - 1) * nv + np.arange(1, nv), np.arange(nu - 2, -1, -1) * nv + nv - 1, np.arange(nv - 2, 0, -1)]); bn = np.roll(bd, -1); V = np.concatenate([O, I]); F = orient(V, [np.concatenate([g, g[:, ::-1] + N]), np.stack([bn, bd, bd + N, bn + N], 1)]); W2 = {k: np.tile(w, 2) for k, w in W.items()}; P = Part(); uv = np.stack([A_ * .52, T * seg], -1).reshape(-1, 2)
    co = np.stack([A_ * .52 / .27, (T * seg - .46) / -.27, 0 * A_], -1).reshape(-1, 3); inn = np.concatenate([np.zeros(N), np.ones(N)]); P.add(V, F, 'cape', W2, np.tile(uv, (2, 1)), monco=np.tile(co, (2, 1)), inner=inn)
    wt = lambda idx, sides: {k: np.repeat(w[idx], sides) for k, w in W.items()}
    add_tube(P, X.reshape(-1, 3)[bd[::1]], .0145, 'gold', wt(bd, 6), 6, closed=True)
    for i in (3, nu - 4): c = X[i, 2] + nn[i, 2] * .02; stud(P, c, nn[i, 2], .050, {k: np.full(25, w[i * nv + 2]) for k, w in W.items()}); mon(P, c + nn[i, 2] * .036, nn[i, 2], (0, 0, 1), .062, lambda V, i=i: {k: np.full(len(V), w[i * nv + 2]) for k, w in W.items()}, relief=.16, seg=44, turns=2.)
    return P


def katana(B):
    """The sword. Object KATANA: origin mid-handle, +Z to the tip, +X = edge, blade z .43..2.88, handle radius ~.055, guard at z .43."""
    import bpy
    W = R.SWORD; h, L = W['half'], W['blade']; P = Part(); n = 72; t = np.linspace(0, 1, n); z = h + L * t; cx = -.10 * t ** 2; tip = sstep(.955, 1., t); wd = .118 * (1 - .20 * t)
    xe = cx + wd * .56 - (wd * 1.0) * tip ** 1.6 * .98; xs = cx - wd * .44; xr = xs + (np.maximum(xe - xs, .002)) * .40; thk = .0185 * (1 - .30 * t) * (1 - .85 * tip ** 2); c = np.stack([st(xe, 0 * z, z), st(xr, thk, z), st(xs, thk * .55, z), st(xs - .004 * (1 - tip), 0 * z, z), st(xs, -thk * .55, z), st(xr, -thk, z)], 1); V = c.reshape(-1, 3); u = np.tile([1., .40, .0, -.05, 0., .40], n); P.add(V, orient(V, [grid(n, 6, cv=True), np.arange(6)[None, ::-1], np.arange((n - 1) * 6, n * 6)[None]]), 'steel', None, np.stack([u, np.repeat(z, 6)], 1))
    def loft(zz, ax, ay, mat, m=28, p=1.): a = np.linspace(0, 2 * np.pi, m, endpoint=False); V = st(np.outer(ax, np.sign(np.cos(a)) * np.abs(np.cos(a)) ** p) , np.outer(ay, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** p), np.repeat(np.asarray(zz, float)[:, None], m, 1)).reshape(-1, 3); k = len(zz); P.add(V, orient(V, [grid(k, m, cv=True), np.arange(m)[None, ::-1], np.arange((k - 1) * m, k * m)[None]]), mat, None, np.stack([np.tile(a / 6.283, k), np.repeat(zz, m)], 1))
    loft([h + .02, h + .024, h + .095, h + .10], [.066, .070, .068, .062], [.021, .025, .024, .020], 'gold'); loft([-h + .03, -h + .05, 0, h - .05, h - .03], [.052, .055, .051, .055, .055], [.043, .046, .042, .046, .046], 'ray', p=.9); loft([-h - .012, -h - .004, -h + .015, -h + .058, -h + .062], [.030, .052, .062, .062, .056], [.024, .042, .052, .052, .047], 'gold'); loft([h - .062, h - .058, h - .012, h - .010], [.057, .062, .063, .058], [.048, .053, .054, .050], 'gold')
    for sg in (1, -1):          # crossing silk braid of the grip
        for ph in (0., np.pi):
            q = np.linspace(0, 1, 120); a = sg * q * 2 * np.pi * 5.5 + ph; lift = .0085 + .0040 * np.cos(2 * a) * sg; add_tube(P, st((.0545 + lift) * np.cos(a), (.0455 + lift) * np.sin(a), -h + .062 + (2 * h - .124) * q), .0165, 'cord', None, 4, up=(1, 0, 0), squash=.42, tint=np.tile(INDIGO, (480, 1)))
    a = np.linspace(0, 2 * np.pi, 96, endpoint=False); rg = .188 * (1 + .055 * np.cos(4 * a)); V = np.concatenate([st(rg * k * np.cos(a), rg * k * np.sin(a), 0 * a + zz) for k, zz in ((.30, h + .020), (.88, h + .020), (.97, h + .014), (1., h + .005), (.97, h - .006), (.88, h - .012), (.30, h - .012))]); P.add(V, orient(V, [grid(7, 96, cv=True), ]), 'lacquer', None, edge=np.repeat([0, 0, 1, 1, 1, 0, 0], 96)); add_tube(P, st(rg * np.cos(a), rg * np.sin(a), 0 * a + h + .004), .0125, 'gold', None, 7, closed=True)
    for zz, nn in ((h + .021, 1), (h - .013, -1)):
        for b in (0, 1): mon(P, np.array([0., (.105 if b else -.105), zz]), (0, 0, nn), (1, 0, 0), .048, None, relief=.13, seg=40, turns=2., ring=False)
    V, UV, AT, _ = P.flat(); ob = P.build('KATANA', NoRig(B), sharp=32); return ob


class NoRig:
    """Builder stand-in for objects that must not be bound to the armature."""
    def __init__(s, B): s.mats, s.coll, s.tris = B.mats, B.coll, B.tris
    def bind(s, ob, W): return ob


# rig facts used by the drivers: lidU pitch = 78*up, lidL pitch = 34*lo degrees; lo-up = .19*squint when the brow is not angry
BROW_SIGN = '1'                                      # sign that makes h.lidU.L ROT_Y positive for an angry brow
HAPPY = 'H*clamp((l*1.68517+min(u,0)*.73456)/.142)'          # only a CLOSING upper lid counts (u > 0 = eye wider than rest: the smile lid must stay down)

# ---- ASSEMBLY --------------------------------------------------------------------------------------------------------------------------
class Builder:
    def __init__(s):
        C.reset(); s.coll = C.coll('FROG'); s.over = dict(skel=None, chains=CHAINS, hinges=None); s.S = R.Solver(**s.over); s.arm = R.FrogRig.make_armature(s.S, s.coll); s.arm['solver'] = json.dumps(s.over); s.mats = {}; s.tris = {}; s.helpers()

    def helpers(s):
        """Bones 'h.*' (children of the head) mirror the rig's face bones, so their LOCAL transform is the pure expression; drivers read them. 'x.*' bones add motion the rig has no channel for."""
        import bpy
        arm = s.arm; bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT'); eb = arm.data.edit_bones; H = ['jaw', 'throat'] + [b + q for b in ('lidU.', 'lidL.', 'mcorner.', 'cheek.') for q in 'LR']
        def twin(n, b, par, deform): e = eb.new(n); e.head, e.tail, e.roll = eb[b].head, eb[b].tail, eb[b].roll; e.parent = eb[par]; e.use_deform = deform
        for b in H: twin('h.' + b, b, 'head', False)
        for q in 'LR': twin('x.lidL.' + q, 'lidL.' + q, 'lidL.' + q, True); twin('x.lidU.' + q, 'lidU.' + q, 'lidU.' + q, True)
        twin('x.skirt.F', 'skirt.F', 'skirt.F', True)
        for q in 'LR': e = eb.new('h.knee.' + q); m = eb['mcorner.' + q]; e.head = eb['shin.' + q].head; e.tail = e.head + (m.tail - m.head); e.roll = m.roll; e.parent = eb['hips']; e.use_deform = False
        bpy.ops.object.mode_set(mode='OBJECT')
        for b in H: c = arm.pose.bones['h.' + b].constraints.new('COPY_TRANSFORMS'); c.target = arm; c.subtarget = b
        for q in 'LR': c = arm.pose.bones['h.knee.' + q].constraints.new('COPY_LOCATION'); c.target = arm; c.subtarget = 'shin.' + q
        # both knees up against the belly (meditating, crouching): the front apron hangs between the shins instead of springing up through them
        pb = arm.pose.bones['x.skirt.F']; pb.rotation_mode = 'XYZ'; m = np.array(arm.data.bones['x.skirt.F'].matrix_local.to_3x3()); ax = int(np.abs(m[0]).argmax()); s.drive(pb, 'rotation_euler', ax, f'{"-" if m[0, ax] < 0 else ""}radians(56)*clamp((min(p,q)-.50)/.14)')
        for q in 'LR':     # happy crescents: the squint that is not brow-driven pushes a second, arched lower lid up
            pb = arm.pose.bones['x.lidL.' + q]; pb.rotation_mode = 'XYZ'; s.drive(pb, 'rotation_euler', 0, HAPPY.replace('H*', 'radians(67)*'), q); pb = arm.pose.bones['x.lidU.' + q]; pb.rotation_mode = 'XYZ'; s.drive(pb, 'rotation_euler', 0, HAPPY.replace('H*', 'radians(-6)*'), q)

    def drive(s, owner, path, idx, expr, q='L'):
        """Scripted driver using only Blender's built-in simple expressions. Variables: u,b lidU pitch/roll, l lidL pitch, j jaw, c mouth corner height, k cheek scale."""
        d = (owner.driver_add(path, idx) if idx is not None else owner.driver_add(path)).driver; d.type = 'SCRIPTED'
        for v, (bone, ch) in dict(u=('h.lidU.' + q, 'ROT_X'), b=('h.lidU.' + q, 'ROT_Y'), l=('h.lidL.' + q, 'ROT_X'), j=('h.jaw', 'ROT_X'), c=('h.mcorner.' + q, 'LOC_Z'), k=('h.cheek.' + q, 'SCALE_X'), t=('h.throat', 'SCALE_X'), p=('h.knee.L', 'LOC_Z'), q=('h.knee.R', 'LOC_Z')).items():
            import re
            if not re.search(rf'\b{v}\b', expr): continue
            x = d.variables.new(); x.name = v; x.type = 'TRANSFORMS'; t = x.targets[0]; t.id = s.arm; t.bone_target = bone; t.transform_type = ch; t.transform_space = 'LOCAL_SPACE'; t.rotation_mode = 'XYZ'
        d.expression = expr; return d

    def bind(s, ob, W):
        """Fast vertex-group fill + Armature modifier (same result as FrogRig.bind)."""
        n = len(ob.data.vertices); W = {W: np.ones(n)} if isinstance(W, str) else W
        for b, w in W.items():
            q = np.round(np.asarray(w) * 250).astype(int); i = np.nonzero(q > 0)[0]
            if not len(i): continue
            i = i[np.argsort(q[i], kind='stable')]; g = ob.vertex_groups.new(name=b)
            for p in np.split(i, np.nonzero(np.diff(q[i]))[0] + 1): g.add(p.tolist(), q[p[0]] / 250, 'REPLACE')
        C.parent(ob, s.arm); m = ob.modifiers.new('Armature', 'ARMATURE'); m.object = s.arm; m.use_deform_preserve_volume = False; return ob


CHAINS = {**{k: dict(v) for k, v in R.CHAINS.items()}}
CHAINS['tailA'].update(root=(.055, .985, 2.925), dir=(.30, .90, -.20)); CHAINS['tailB'].update(root=(-.055, .985, 2.905), dir=(-.16, .92, -.34))


for _k, _x in (('capeAD', -.44), ('capeBC', -.147), ('capeCB', .147), ('capeDA', .44)): CHAINS[_k] = dict(parent='chest', root=(_x, .610 - .34 * _x * _x, 1.885), dir=(_x * .50, .30, -.92), n=5, seg=.190)


def pair(p, name, B, **kw):
    """Left part + mirrored right part in one object."""
    q = Part()
    for o in (p, p.mirror()): merge_part(q, o)
    return q.build(name, B, **kw)


def merge_part(dst, src):
    V, UV, AT, W = src.flat(); o = dst.n; dst.add(V, [np.zeros((0, 4), int)], src.M[0], W, UV, **AT)
    for f, m in zip(src.F, src.M): dst.F.append(np.asarray(f) + o); dst.M.append(m)
    return dst


def costume(B, L):
    M = B.mats; M['lacquer'] = mat_lacquer(gold_dust=0.); M['lacquer_red'] = mat_lacquer('fb_lacquer_red', (.40, .018, .008), (.05, .010, .006)); M['gold'] = mat_gold(); M['gold_polished'] = mat_gold('fb_gold_polished', (.10, .22), (1., .66, .22), .05); M['cord'] = mat_cord(); M['naruto'] = mat_naruto(); M['steel'] = mat_steel(); M['ray'] = mat_ray()
    M['cloth_red'] = mat_cloth('fb_cloth_red', (.70, .032, .012), (.46, .014, .008), .38); M['cloth_indigo'] = mat_cloth('fb_cloth_indigo', (.026, .046, .165), (.012, .022, .090), .10); M['cape'] = mat_cape(); M['cloth_komon'] = mat_komon(); M['cloth_cream'] = mat_cloth('fb_cloth_cream', (.80, .70, .50), (.66, .54, .34), .2)
    cuirass(B); pair(sode(B), 'ARMOR_sode', B, sharp=50); q = Part(); merge_part(q, skirt('skirt.F', .250, .295, .055, .035, 3, .345, 'x.skirt.F')); merge_part(q, skirt('skirt.B', .275, .350, .060, .040)); p = skirt('skirt.L', .240, .330, .080, .050); merge_part(q, p); merge_part(q, p.mirror()); q.build('ARMOR_skirt', B, sharp=50)
    pair(kote(B), 'ARMOR_kote', B, sharp=50); pair(suneate(B), 'ARMOR_suneate', B, sharp=50); kabuto(B).build('KABUTO', B, sharp=50); q = Part(); brow(q, 'head'); q.build('BROW', B, sharp=50); hachimaki(B, Dome()).build('KABUTO_band', B); sash(B).build('SASH', B); collar(B).build('COLLAR', B); saya(B).build('SAYA', B, sharp=50); katana(B); C_smooth(shorts(B, L).build('SHORTS', B), 4); cape(B).build('CAPE', B, sharp=60)
    q = ribbon(B, 'tailA', .118, 'cloth_red', 3); merge_part(q, ribbon(B, 'tailB', .108, 'cloth_red', 8)); q.build('TAILS', B); q = ribbon(B, 'sashA', .078, 'cloth_indigo', 5, ns=24, nw=7, tip=.20, wave=.012, fray=0); merge_part(q, ribbon(B, 'sashB', .068, 'cloth_indigo', 6, ns=24, nw=7, tip=.20, wave=.012, fray=0)); q.build('SASH_ends', B)


def build(name='frog_B'):
    t0 = time.time(); B = Builder(); M = B.mats; M['skin'] = mat_skin(); M['lid'] = mat_skin('fb_lid', True); M['eye'] = mat_eye(); M['cornea'] = mat_wetglass('fb_cornea'); M['tongue'] = mat_tongue(); M['dew'] = mat_wetglass('fb_dew', 1.333)
    H = Head(); p = Part(); p.add(H.V, H.F, 'skin', H.weights(), paint=H.paint()); ob = p.build('FROG_head', B); shape_keys(ob, H, B); L = Limbs(B.S); L.build(B)
    eU = lambda u: 54. - 26. * (1 - np.sin(np.pi * u) ** 1.2); eL = lambda u: -40. + 20. * (1 - np.sin(np.pi * u) ** 1.2); eH = lambda u: -55. - 14. * (1 - np.sin(np.pi * u))
    for nm, fn in (('EYE', lambda: eyeball(B)), ('CORNEA', lambda: cornea(B)), ('LIDU', lambda: lid(eU, 112, 1, 'x.lidU.L', fold=27., crease=.0045, lash=2.6, rows=9)), ('LIDL', lambda: lid(eL, 80, -1, 'lidL.L', Ro=R_LID_O - .007, fold=17., crease=.002, lip=.004, lash=.6)), ('LIDH', lambda: lid(eH, 80, -1, 'x.lidL.L', Ro=R_LID_O + .003, Ri=R_LID_I + .002, fold=20., crease=.003, lip=.006, lash=3.0, tone=0.)), ('TEAR', lambda: meniscus(eL))):
        p = fn()
        for q, o in (('L', p), ('R', p.mirror())):
            ob = o.build(f'{nm}_{q}', B)
            if nm == 'EYE': ob['pupil'] = 1.0
    tongue(B).build('TONGUE', B)
    costume(B, L); p, q = dew(B, H); p.build('DEW', B); q.build('KABUTO_dew', B)
    print('[frog_B] tris', B.tris, 'total', sum(B.tris.values()), f'{time.time() - t0:.1f}s'); C.save_asset(name, B.coll)


if __name__ == '__main__': build()
