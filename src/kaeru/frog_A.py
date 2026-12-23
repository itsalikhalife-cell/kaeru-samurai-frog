"""FROG A, "THE STOIC".  build() sculpts, shades, dresses and rigs the hero and saves build/assets/frog_A.blend.

    tools/bl src/kaeru/frog_A.py            rebuild the asset
    tools/bl src/kaeru/frog_A.py show ...   beauty renders (see show())

How he is made: every organic surface is the zero level of a signed distance field built from a few big soft forms, polygonised on a voxel grid,
relaxed and projected back onto the exact field. Where the camera goes close (lips, eye sockets, lids) hand-laid ring patches replace the voxels
and are zipped in, so the lip line and the lid rims are clean curves at any distance.
"""
import sys, json, math
import numpy as np
from kaeru import core as C, rig as R, anim as A

SKEL = {}                                   # the shared skeleton is used unchanged
S = R.Solver(); K = S.K; REST = S.rest
norm = A.norm
def vec(*a): return np.array(a, float)
def smin(a, b, k): return C.smin(a, b, k)
def smax(a, b, k): return C.smax(a, b, k)
def step(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def gauss(x, s): return np.exp(-(np.asarray(x, float) / s) ** 2)
def lerp(a, b, t): return a + (b - a) * t
def absx(P): Q = np.array(P); Q[..., 0] = np.abs(Q[..., 0]); return Q


# ======================================================================================================================
#  mesh helpers
# ======================================================================================================================
def grad(fn, P, h=2e-3):
    P = np.asarray(P, np.float64); G = np.zeros(P.shape)
    for i in range(3):
        d = np.zeros(3); d[i] = h; G[..., i] = (fn(P + d) - fn(P - d)) / (2 * h)
    return G


def project(fn, V, it=3, h=2e-3, limit=.05):
    """Newton steps onto fn = 0."""
    V = np.array(V, float)
    for _ in range(it):
        d = fn(V); G = grad(fn, V, h); g2 = (G * G).sum(1); s = d / np.maximum(g2, .05); s = np.clip(s, -limit, limit); V -= G * s[:, None]
    return V


def edges_of(F):
    F = np.asarray(F); k = F.shape[1]; return np.concatenate([F[:, [i, (i + 1) % k]] for i in range(k)])


def relax(V, E, mask, it=8, lam=.5):
    """Laplacian relaxation of the masked vertices (used together with project(), so only tangential motion survives)."""
    n = len(V); E = np.concatenate([E, E[:, ::-1]]); deg = np.maximum(np.bincount(E[:, 0], minlength=n), 1)[:, None]; V = V.copy(); m = np.asarray(mask, float)[:, None]
    for _ in range(it): V += lam * m * (np.stack([np.bincount(E[:, 0], V[E[:, 1], c], n) for c in range(3)], 1) / deg - V)
    return V


def sculpt(fn, lo, hi, voxel, smooth=4, rounds=2):
    """Field -> clean quad mesh lying exactly on fn = 0."""
    V, F = C.sdf_mesh(fn, lo, hi, voxel); V = C.smooth_mesh(V, F, smooth); E = edges_of(F)
    for _ in range(rounds): V = relax(project(fn, V), E, np.ones(len(V)), 2, .35)
    return project(fn, V), F


def ray_exit(fn, O, D, far=1.6, n=220):
    """First exit of rays O + t D (from inside the field) through fn = 0. O (3,) or (N,3), D (N,3)."""
    D = np.asarray(D, float); O = np.broadcast_to(np.asarray(O, float), D.shape); t = np.linspace(0, far, n); prev = fn(O); hit = np.full(len(D), far); done = np.zeros(len(D), bool)
    for i in range(1, n):
        d = fn(O + D * t[i]); c = (~done) & (prev < 0) & (d >= 0); u = prev[c] / (prev[c] - d[c]); hit[c] = t[i - 1] + (t[i] - t[i - 1]) * u; done |= c; prev = d
    return O + D * hit[:, None]


def grid_faces(rows, cols, closed=True, flip=False, base=0):
    j = np.arange(cols if closed else cols - 1); i = np.arange(rows - 1); I, J = np.meshgrid(i, j, indexing='ij'); k = (J + 1) % cols
    F = np.stack([I * cols + J, I * cols + k, (I + 1) * cols + k, (I + 1) * cols + J], -1).reshape(-1, 4) + base
    return F[:, ::-1] if flip else F


def boundary_loops(F):
    """Ordered boundary vertex loops of a consistently oriented polygon list."""
    seen = {}
    for f in F:
        k = len(f)
        for i in range(k): seen[(f[i], f[(i + 1) % k])] = 1
    nxt = {a: b for (a, b) in seen if (b, a) not in seen}; loops = []
    while nxt:
        s = next(iter(nxt)); L = [s]; c = nxt.pop(s)
        while c != s and c in nxt: L.append(c); c = nxt.pop(c)
        loops.append(L)
    return loops


def cut(V, F, kill):
    """Remove the faces touching `kill` vertices; widen the holes until every hole is one clean loop, drop islands and unused vertices."""
    F = np.asarray(F); n = len(V); kill = kill.copy()
    for _ in range(12):
        G = F[~kill[F].any(1)]; E = edges_of(G); key = E[:, 0].astype(np.int64) * n + E[:, 1]; rev = E[:, 1].astype(np.int64) * n + E[:, 0]; B = E[~np.isin(rev, key)]; c = np.bincount(B[:, 0], minlength=n)
        if (c < 2).all(): break
        kill |= c > 1
    lab = np.arange(n); E = edges_of(G)                                            # connected components by label propagation
    for _ in range(4000):
        l2 = lab.copy(); np.minimum.at(l2, E[:, 0], lab[E[:, 1]]); np.minimum.at(l2, E[:, 1], lab[E[:, 0]]); l2 = l2[l2]
        if (l2 == lab).all(): break
        lab = l2
    fl = lab[G[:, 0]]; G = G[fl == np.bincount(fl).argmax()]; used = np.unique(G); re = -np.ones(n, int); re[used] = np.arange(len(used)); return V[used], re[G]


def zipper(V, A_, B_):
    """Triangulate the ring between two closed vertex loops (index lists)."""
    A_, B_ = list(A_), list(B_); a0 = V[A_[0]]; k = int(np.argmin(np.linalg.norm(V[B_] - a0, axis=1))); B_ = B_[k:] + B_[:k]
    # same direction of travel
    n = len(A_); m = len(B_); sa = V[A_[(n // 6) % n]] - a0; sb = V[B_[(m // 6) % m]] - V[B_[0]]; sb2 = V[B_[-(m // 6)]] - V[B_[0]]
    if sa @ sb < sa @ sb2: B_ = [B_[0]] + B_[1:][::-1]
    T = []; i = j = 0
    while i < n or j < m:
        a, b, an, bn = A_[i % n], B_[j % m], A_[(i + 1) % n], B_[(j + 1) % m]
        da = np.linalg.norm(V[an] - V[b]) if i < n else 1e9; db = np.linalg.norm(V[bn] - V[a]) if j < m else 1e9
        # keep the two walks in step so that no long slivers appear on straight runs
        if da + .3 * max(0, i / n - j / m) <= db + .3 * max(0, j / m - i / n): T.append((a, an, b)); i += 1
        else: T.append((a, bn, b)); j += 1
    return T


def orient(V, F, ref):
    """Flip faces whose normal disagrees with ref(points)->direction."""
    out = []
    for f in F:
        p = V[list(f)]; nrm = np.cross(p[1] - p[0], p[2] - p[0]) if len(f) == 3 else np.cross(p[2] - p[0], p[3] - p[1]); out.append(tuple(f) if nrm @ ref(p.mean(0)) >= 0 else tuple(f)[::-1])
    return out


def cg_diffuse(n, E, fixed, value, eps=1e-6, it=600):
    """Harmonic interpolation of `value` over the mesh graph, holding the `fixed` vertices."""
    E = np.concatenate([E, E[:, ::-1]]); free = ~fixed; deg = np.bincount(E[:, 0], minlength=n).astype(float); x = np.where(fixed, value, 0.)
    def L(v): return deg * v - np.bincount(E[:, 0], v[E[:, 1]], n)
    r = -L(x) * free; p = r / np.maximum(deg, 1); z = p.copy(); rz = r @ z
    for _ in range(it):
        Ap = L(p) * free; a = rz / max(p @ Ap, 1e-30); x += a * p; r -= a * Ap
        if np.abs(r).max() < eps: break
        z = r / np.maximum(deg, 1); q = r @ z; p = z + (q / max(rz, 1e-30)) * p; rz = q
    return x


# ======================================================================================================================
#  the head: field
# ======================================================================================================================
EYE, ER, EYAW = vec(*K['eye']), .42, K['eye_yaw']                 # eyeball: a touch larger than the rig's nominal radius
R_CORNEA, R_LL, R_LU, R_SOCK = .433, .4365, .4590, .4900          # inner radii: cornea apex, lower lid, upper lid, socket wall
T_LL, T_LU = .020, .028                                            # lid thicknesses
FWD = R.rz(EYAW) @ vec(0, -1, 0)                                   # left eye's rest gaze
SOCK_AX = norm(FWD * .985 + vec(-.02, 0, .10))                     # axis of the socket opening


def head_field(P):
    P = np.asarray(P); Q = absx(P)
    d = C.sd_ellipsoid(P, (0, -.04, 2.37), (1.18, .92, .41))                       # the bun
    d = smin(d, C.sd_ellipsoid(P, (0, .26, 2.50), (.94, .66, .43)), .20)           # crown and back of the skull
    d = smin(d, C.sd_ellipsoid(P, (0, -.55, 2.40), (.66, .47, .25)), .18)          # muzzle
    d = smin(d, C.sd_ellipsoid(P, (0, -.18, 2.17), (1.04, .77, .31)), .16)         # jaw
    d = smin(d, C.sd_ellipsoid(Q, (.86, -.32, 2.27), (.34, .37, .25)), .18)        # cheeks
    d = smin(d, C.sd_ellipsoid(P, (0, -.46, 2.04), (.44, .34, .20)), .18)          # throat pouch
    d = smin(d, C.sd_capsule(P, (0, .04, 1.62), (0, .02, 2.08), .30, .40), .14)    # neck, disappears into the collar
    d = smin(d, C.sd_ellipsoid(P, (0, .36, 2.70), (.50, .48, .34)), .22)           # crown, sloping down to the nape
    d = smin(d, C.sd_ellipsoid(P, (0, .06, 2.88), (.35, .38, .35)), .16)           # forehead between the eyes
    m = C.sd_ellipsoid(Q, EYE + vec(0, .03, -.02), (.550, .545, .545)); d = smin(d, m, .13)                       # eye mounds
    return d


# ---- mouth seam: a curve on the face, addressed by azimuth phi around the axis (0, Y0) ---------------------------------
Y0, PHIC = -.10, math.radians(63)


def seam_z(phi):
    s = np.clip(np.abs(phi) / PHIC, 0, 1.6)
    return 2.262 - .010 * gauss(s, .16) + .026 * s ** 2 + .050 * step(.62, 1.04, s)


def lip_field(fn):
    """fn with soft lips swelling out along the seam, a dimple at each corner."""
    pc = PHIC; Zc = float(seam_z(np.array(pc))); c = ray_exit(fn, vec(0, Y0, Zc), vec(math.sin(pc), -math.cos(pc), 0)[None])[0]
    def f(P):
        P = np.asarray(P); d = fn(P); x, y = P[..., 0], P[..., 1] - Y0; phi = np.arctan2(x, -y); s = np.abs(phi) / pc; B = P[..., 2] - seam_z(phi); w = 1 - step(.70, 1.06, s)
        d = d - w * (.016 * gauss(B - .050, .045) + .022 * gauss(B + .055, .055)) + .010 * w * gauss(B + .150, .05)
        Q = absx(P); d = d + .030 * gauss(np.linalg.norm(Q - (c + vec(.030, .015, .004)), axis=-1), .075)
        d = d - .020 * gauss(np.linalg.norm((Q - NOS_AT) * [1., 1., 1.25], axis=-1), .085)                                      # the nostrils sit on two little mounds
        e = np.linalg.norm(Q - ear, axis=-1); return d - .011 * gauss(e - .150, .040) + .013 * gauss(e, .105)                  # eardrum: a shallow disc in a soft ring
    ear = project(fn, vec(1.02, .20, 2.60)[None], 4)[0]; f.corner = c; f.base = fn; f.ear = ear; return f


def mouth_patch(fn, cols=84, fan=8, rho=.078):
    """Closed loops running round the mouth: throat bag -> lips -> face. Returns V, F, outer loop, info."""
    u = np.linspace(-1, 1, cols + 1); t = np.sin(u * np.pi / 2) * .55 + u * .45; phi = t * PHIC                    # denser near the corners
    O = np.stack([0 * phi, 0 * phi + Y0, seam_z(phi)], 1); D = np.stack([np.sin(phi), -np.cos(phi), 0 * phi], 1); Sm = project(fn.base, ray_exit(fn.base, O, D), 2)
    N = grad(fn.base, Sm); N /= np.linalg.norm(N, axis=1, keepdims=True); T = np.gradient(Sm, axis=0); T -= N * (T * N).sum(1, keepdims=True); T /= np.linalg.norm(T, axis=1, keepdims=True); Bn = np.cross(N, T); Bn *= np.sign(Bn[:, 2:])
    # columns: upper lip (his right to left), fan round the left corner, lower lip back again, fan round the right corner
    k = np.arange(1, fan) / fan; idx = np.concatenate([np.arange(cols + 1), np.full(fan - 1, cols), np.arange(cols, -1, -1), np.zeros(fan - 1, int)]); beta = np.radians(np.concatenate([np.full(cols + 1, 90.), 90 - 180 * k, np.full(cols + 1, -90.), -90 - 180 * k])); n = len(idx)
    s0, n0, b0, t0 = Sm[idx], N[idx], Bn[idx], T[idx]; tt = np.abs(t[idx]); sb = np.sin(beta); dirs = b0 * sb[:, None] + t0 * np.cos(beta)[:, None]; lam = lerp(1., .38, step(.66, 1., tt)); up = (1 + sb) / 2; rows, kind = [], []
    # bag, from the back of the throat to just behind the lips
    c0 = np.stack([0 * tt, 0 * tt - .16, 0 * tt + 2.34], 1)
    for s, h in ((.88, .05), (.78, .095), (.64, .125), (.50, .135), (.36, .120), (.24, .090), (.16, .055), (.11, .022)):
        p = s0 + (c0 - s0) * s; p[:, 2] += h * sb * np.where(sb < 0, lerp(1.05, 1.18, float(step(.14, .40, s))), 1.) * (1 - .75 * step(.75, 1., tt)); rows.append(p); kind.append(1.)
    # contact: the lips press together (a hair of overlap keeps the closed line tight), then roll outwards
    rl = lerp(.036, .030, up) * lam
    for dn, db, kd in ((-.085, .004, 1.), (-.066, -.0022, .9), (-.048, -.0028, .7), (-.036, -.0014, .45)): rows.append(s0 + n0 * (dn * lam)[:, None] + dirs * (db * lam)[:, None]); kind.append(kd)
    q0 = rl * 1.12; ext = [project(fn, s0 + dirs * (q0 * (1 - q) + rho * q)[:, None], 4) for q in np.linspace(0, 1, 8)]; off = ext[0] - (s0 + dirs * q0[:, None])
    for a, w in ((22, .30), (44, .60), (64, .84), (80, .97)):
        a = math.radians(a); rows.append(s0 - n0 * (.030 * lam * (1 - math.sin(a)))[:, None] + dirs * (rl * (1 - math.cos(a)) ** .85 + .001)[:, None] + off * w); kind.append(.45 * (1 - math.sin(a)))
    m0 = len(rows); rows += ext; kind += [0.] * 8
    V = np.concatenate(rows); m = len(rows); F = [tuple(f) for f in grid_faces(m, n)]; c = len(V); V = np.concatenate([V, V[:n].mean(0)[None]]); F += [((i + 1) % n, i, c) for i in range(n)]
    ex = lambda a, z=0.: np.concatenate([np.tile(a, m), [z]])
    return V, F, list(range((m - 1) * n, m * n)), dict(t=ex(t[idx]), sb=ex(sb), row=np.append(np.repeat(np.arange(m), n), 0), kind=np.append(np.repeat(kind, n), 1.), rows=m, n=n, m0=m0, seam=Sm)


def ring_frame(ax): w = norm(vec(0, 0, 1) - ax * ax[2]); return np.cross(ax, w), w


def polar(V, O, ax):
    q = V - O; r = np.linalg.norm(q, axis=1) + 1e-9; s, w = ring_frame(ax); return np.degrees(np.arccos(np.clip(q @ ax / r, -1, 1))), np.arctan2(q @ w, q @ s), r


def ring_patch(fn, O, ax, g0, inner, steps, wall, reach=None, rim=(-90, -62, -34, -8, 18, 44, 70)):
    """Polar patch around an opening seen from O along ax. g0 (cols,) = polar angle of the rim (deg); reach = largest allowed distance of the rim from O (the rim shrinks to obey).
    inner = wall loops [(extra angle, radius)], steps = lengths of the loops marched outwards along the skin. Returns V, F, outer loop, row index."""
    cols = len(g0); s, w = ring_frame(ax); psi = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    def dirs(g): g = np.radians(np.broadcast_to(g, (cols,)))[:, None]; return ax * np.cos(g) + (s * np.cos(psi)[:, None] + w * np.sin(psi)[:, None]) * np.sin(g)
    if reach:                                            # largest angle at which the skin is still within reach, smoothed round the ring
        G = np.arange(24., g0.max() + 2, 1.); R_ = np.array([np.linalg.norm(ray_exit(fn, O, dirs(g), 1.2, 120) - O, axis=1) for g in G]); lim = np.full(cols, G[-1])
        for j in range(cols):
            k = np.nonzero(R_[:, j] > reach)[0]
            if len(k) and k[0] > 0: i = k[0]; u = (reach - R_[i - 1, j]) / (R_[i, j] - R_[i - 1, j]); lim[j] = G[i - 1] + min(1., u)
        g0 = np.minimum(g0, lim - 4.6); g0 = np.min([np.roll(g0, q) for q in range(-3, 4)], axis=0)
        for _ in range(30): g0 = (np.roll(g0, 1) + 2 * g0 + np.roll(g0, -1)) / 4
    p = project(fn, ray_exit(fn, O, dirs(g0 + 3.2)), 2); ext = [p]
    for h in steps:
        for _ in range(2):
            n = grad(fn, p); n /= np.linalg.norm(n, axis=1, keepdims=True); L = np.roll(p, -1, 0) - np.roll(p, 1, 0); o = np.cross(L, n); o /= np.linalg.norm(o, axis=1, keepdims=True); o *= np.sign((o * (p - p.mean(0))).sum(1).mean()); p = project(fn, p + o * h / 2, 2); p = lerp(p, (np.roll(p, 1, 0) + np.roll(p, -1, 0)) / 2, .25)
        p = project(fn, p, 1); ext.append(p)
    Ro = np.linalg.norm(ext[0] - O, axis=1); ga = polar(ext[0], O, ax)[0]; Ri = np.full(cols, wall); rows = [O + dirs(g0 + d) * r for d, r in inner]; mid = (Ro + Ri) / 2; half = (Ro - Ri) / 2; wdeg = np.degrees(half / mid)
    for a in rim: a = math.radians(a); rows.append(O + dirs(ga - wdeg * math.cos(a) * 1.05) * (mid + half * math.sin(a))[:, None])
    rows += ext; V = np.concatenate(rows); m = len(rows); return V, [tuple(f) for f in grid_faces(m, cols)], list(range((m - 1) * cols, m * cols)), np.repeat(np.arange(m), cols)


def sock_gam(cols=112): p = np.linspace(0, 2 * np.pi, cols, endpoint=False); s = np.sin(p); return 66.5 + 1.5 * np.cos(2 * p) - 3. * s * (s > 0) + 1.5 * s * (s < 0)
def nos_gam(cols=28): p = np.linspace(0, 2 * np.pi, cols, endpoint=False) - .50; return 12.0 - 5.6 * np.sin(p) ** 2 + .9 * np.cos(p)
NOS_O, NOS_AX = vec(.150, -.80, 2.545), norm(vec(.34, -1.0, .30))
NOS_AT = vec(.205, -.985, 2.605)


def near_curve(V, Cv, lim):
    """Distance from each vertex to a dense point curve (9 where farther than lim)."""
    d = np.full(len(V), 9.); q = np.nonzero(((V > Cv.min(0) - lim) & (V < Cv.max(0) + lim)).all(1))[0]
    for i in range(0, len(q), 4000): j = q[i:i + 4000]; d[j] = np.sqrt(((V[j][:, None] - Cv[None]) ** 2).sum(-1)).min(1)
    return d


def under_patch(V, O, ax, rim, width):
    """Mask of the voxel vertices covered by a ring patch: inside its rim loop, or within `width` of it."""
    g, p, r = polar(V, O, ax); lg, lp, lr = polar(rim, O, ax); o = np.argsort(lp); lp, lg, lr = lp[o], lg[o], lr[o]; lp = np.concatenate([lp - 2 * np.pi, lp, lp + 2 * np.pi]); lg = np.tile(lg, 3); lr = np.tile(lr, 3)
    return ((g < np.interp(p, lp, lg)) & (r < np.interp(p, lp, lr) + .03)) | (near_curve(V, rim, width) < width)


def mirror_mesh(V, F): W = np.array(V, float); W[:, 0] *= -1; return W, [tuple(f)[::-1] for f in F]


def head_mesh(voxel=.0285):
    fn = lip_field(head_field); V, F = sculpt(fn, (-1.3, -1.25, 1.62), (1.3, 1.05, 3.70), voxel); F = np.asarray(F)
    Vm, Fm, Lm, im = mouth_patch(fn)
    Vs, Fs, Ls, rs = ring_patch(fn, EYE, SOCK_AX, sock_gam(), ((17, .4346), (14.5, .4362), (12.5, .4420), (10.5, .4530), (8, .4680), (5, .4815)), (.009, .012, .015, .018), .4915, reach=.585)
    Vn, Fn, Ln, rn = ring_patch(fn, NOS_O, NOS_AX, nos_gam(), ((-7, .085), (-3, .11), (1.5, .135)), (.010, .014, .018), .150)
    Q = absx(V); rim = lambda v, r, n: v[r == r.max() - n]; m_ = .45 * voxel
    kill = (near_curve(V, im['seam'], .2) < .078 + m_) | under_patch(Q, EYE, SOCK_AX, rim(Vs, rs, 4), .054 + m_) | under_patch(Q, NOS_O, NOS_AX, rim(Vn, rn, 3), .042 + m_)
    V, F = cut(V, F, kill); loops = [l for l in boundary_loops(F) if len(l) > 10]; F = [tuple(int(i) for i in f) for f in F]
    parts = [(Vm, Fm, Lm, im['row']), (Vs, Fs, Ls, rs), (*mirror_mesh(Vs, Fs), Ls, rs), (Vn, Fn, Ln, rn), (*mirror_mesh(Vn, Fn), Ln, rn)]
    tag, row, allV, allF, jobs, o = [np.zeros(len(V), int)], [np.zeros(len(V), int)], [V], list(F), [], len(V)
    for i, (v, f, l, r) in enumerate(parts): allV.append(v); allF += [tuple(int(a) + o for a in q) for q in f]; jobs.append([a + o for a in l]); tag.append(np.full(len(v), i + 1)); row.append(r); o += len(v)
    V, F, tag, row = np.concatenate(allV), allF, np.concatenate(tag), np.concatenate(row); n0 = len(F); zips = []
    if len(loops) != len(jobs): print('[head] WARNING hole loops', [len(l) for l in loops])
    for l in jobs:
        c, e = V[l].mean(0), np.ptp(V[l], axis=0); b = min(loops, key=lambda L: np.linalg.norm(V[L].mean(0) - c) + np.linalg.norm(np.ptp(V[L], axis=0) - e)); loops = [x for x in loops if x is not b] or loops; z = zipper(V, l, b); zips.append((len(F), len(F) + len(z))); F += z
    # consistent orientation: decided per patch on its face-side loops, and per zip
    tri = np.array([f[:3] for f in F]); s = (np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]) * grad(fn, V[tri].mean(1))).sum(1); ft = tag[tri[:, 0]]; fr = row[tri].max(1); sg = np.ones(len(F))
    for k in range(6): m = (ft == k) & (np.arange(len(F)) < n0); sg[m] = np.sign(np.median(s[m & (fr >= (row[tag == k].max() - 2 if k else 0))]))
    for i, j in zips: sg[i:j] = np.sign(np.median(s[i:j]))
    F = [f if g > 0 else f[::-1] for f, g in zip(F, sg)]
    # relax a belt around the zips, staying on the field
    E = np.concatenate([np.array([(f[i], f[(i + 1) % len(f)]) for i in range(len(f))]) for f in F]); belt = np.zeros(len(V)); belt[sorted(set(sum(jobs, [])))] = 1.
    for _ in range(3): b2 = belt.copy(); np.maximum.at(b2, E[:, 0], belt[E[:, 1]] * .8); np.maximum.at(b2, E[:, 1], belt[E[:, 0]] * .8); belt = b2
    belt *= (tag == 0) | ((tag == 1) & (row >= im['rows'] - 5)) | ((tag > 1) & (tag < 4) & (row >= rs.max() - 3)) | ((tag >= 4) & (row >= rn.max() - 2))
    for _ in range(4): V2 = relax(V, E, belt, 2, .5); m = belt > 0; V2[m] = project(fn, V2[m], 2); V = V2
    return dict(V=V, F=F, E=E, tag=tag, row=row, mouth=im, fn=fn, n_sock=rs.max(), n_nos=rn.max())


# ---- lids -----------------------------------------------------------------------------------------------------------------
XC = .945                                                                   # corners of the eye, in eye radii from the middle
def rim_corner(x): return -.075 + .050 * x                                   # x = -1 (nose) .. 1 (temple): the inner corner sits a little lower
def rim_upper(x): x = np.asarray(x, float); q = np.abs(x) / XC; c = rim_corner(x); return c + (.415 + .035 * x - c) * (1 - q ** 4.4)      # height of the lid edge in eye radii
def rim_lower(x): x = np.asarray(x, float); q = np.abs(x) / XC; c = rim_corner(x); return c + (-.545 - .01 * x - c) * (1 - q ** 5.0)      # beyond the corners the two edges cross and overlap


LID_HOLD = .26                                                              # share of the upper lid's rotation held back: blink = 1 closes on a visible curve, not behind the socket


def lid_hold(V, upper):
    """Share of each lid vertex that stays with the head. The lower lid is held at its ends, so a squint pushes it up into a smiling crescent."""
    x = ((V * np.where(V[:, :1] < 0, [-1, 1, 1], 1) - EYE) @ R.rz(EYAW))[:, 0] / R_LL; return np.full(len(V), LID_HOLD) if upper else np.where(x < 0, .58, .16) * step(.22, .80, np.abs(x))


def lid_mesh(upper=True, cols=72):
    """Thick skin shell for the LEFT eye in rest space. Returns V, F, attrs(dict): edge = distance (deg) from the rim, wet = moist margin."""
    x = np.linspace(.99, -.99, 4001); su = np.sqrt(1 - x * x); z = rim_upper(x) if upper else rim_lower(x); y = np.sqrt(np.maximum(su * su - z * z, 0)); l = np.concatenate([[0], np.cumsum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2))])            # columns evenly spaced along the edge
    x = np.interp(np.linspace(0, l[-1], cols), l, x); u = np.arccos(x); su = np.sin(u); c = rim_upper(x) if upper else rim_lower(x); th0 = np.degrees(np.arcsin(np.clip(c / su, -.985, .985))); sg = 1. if upper else -1.
    Ri, T = (R_LU, T_LU) if upper else (R_LL, T_LL); Rm = Ri + T / 2; m = 1.22 if upper else 1.25                  # the margin is a little fuller than the shell
    rows, dist, wet = [], [], []
    def add(d, r, w): th = np.radians(th0 + sg * d); D = np.stack([x, -su * np.cos(th), su * np.sin(th)], 1); rows.append(D * (np.broadcast_to(r, th.shape))[:, None]); dist.append(np.full(cols, d)); wet.append(np.full(cols, w))
    for d in (60, 34, 18, 9, 4.8): add(d, Ri, 1.)
    hd = np.degrees(T * m / 2 / Rm)
    for a in (-90, -60, -32, -8, 16, 40, 64, 90): ar = math.radians(a); add(hd * (1 - math.cos(ar)) + .0 + 0.6, Ri + T * m / 2 + T * m / 2 * math.sin(ar), float(step(30, -20, a)))
    ex = T * (m - 1)
    def Ro(d): return Ri + T + ex * float(gauss(max(0, d - 4.5), 4.)) - (.0065 if upper else .004) * float(gauss(d - 14.0, 2.6)) + (.004 if upper else .003) * float(gauss(d - 20., 5.))
    top = 188. if upper else 120.
    for d in (3.6, 5.2, 7, 9, 11, 12.6, 14, 15.4, 17, 19.5, 23, 28, 35, 44, 56, 70, 86, 104, 124, 146, 168, 188) if upper else (3.6, 5.2, 7, 9, 11, 12.6, 14, 15.4, 17, 20, 25, 32, 42, 55, 72, 92, 115): add(min(d, top), Ro(d), 0.)
    V = np.concatenate(rows); F = grid_faces(len(rows), cols, closed=False, flip=not upper); Re = R.rz(EYAW)
    return V @ Re.T + EYE, F, dict(rim=np.concatenate(dist), wet=np.concatenate(wet))


# ---- eyeball ------------------------------------------------------------------------------------------------------------------
LIMB = 49.                                                                  # angular radius of the iris


def eye_meshes(seg=96):
    """(inner globe with a recessed iris dish, cornea shell) for the LEFT eye, rest space. Attribute ip = (x, z, r) in iris radii."""
    Re = R.rz(EYAW); a = np.linspace(0, 2 * np.pi, seg, endpoint=False); rs = ER - .010; rl = rs * math.sin(math.radians(LIMB)); yl = rs * math.cos(math.radians(LIMB)); prof, ip = [], []
    for r in np.concatenate([[1e-4], np.linspace(.045, .96, 22)]): prof.append((r * rl, yl + .052 * (1 - r ** 2) ** 1.0 * 1.0 - .0 + .012 * step(.88, 1., r) * 0)); ip.append(r)
    for q in (.98, 1.0): prof.append((q * rl, yl + .0025 * (1 - q) / .02)); ip.append(q)
    for g in np.concatenate([[LIMB + 1.0, LIMB + 2.4], np.linspace(LIMB + 5, 116, 10)]): prof.append((rs * math.sin(math.radians(g)), rs * math.cos(math.radians(g)))); ip.append(g / LIMB)
    p = np.array(prof); ip = np.array(ip); V = np.stack([p[:, None, 0] * np.cos(a), -np.broadcast_to(p[:, None, 1], (len(p), seg)), p[:, None, 0] * np.sin(a)], -1).reshape(-1, 3); I = np.stack([ip[:, None] * np.cos(a), ip[:, None] * np.sin(a), np.broadcast_to(ip[:, None], (len(p), seg))], -1).reshape(-1, 3)
    F = grid_faces(len(p), seg, flip=True); inner = (V @ Re.T + EYE, F, I)
    g = np.concatenate([[.05], np.linspace(2.5, 60, 26), np.linspace(65, 114, 9)]); Rr = ER + (R_CORNEA - ER) * (1 - step(20, 56, g)); q = np.radians(g)
    V = np.stack([(Rr * np.sin(q))[:, None] * np.cos(a), -np.broadcast_to((Rr * np.cos(q))[:, None], (len(g), seg)), (Rr * np.sin(q))[:, None] * np.sin(a)], -1).reshape(-1, 3); return inner, (V @ Re.T + EYE, grid_faces(len(g), seg, flip=True))


# ======================================================================================================================
#  colour fields (rest space): evaluated on vertices, sharpened and broken up in the shader
# ======================================================================================================================
# markings: centre, radius [, axis, stretch]. Two loose rows of bars down the back of the head, a stripe from the eye over the eardrum, freckles on the brows
SPOTS = [((.27, .72, 2.76), .115, (.35, .2, -1), 1.7), ((-.23, .76, 2.72), .105, (-.3, .2, -1), 1.9), ((.40, .92, 2.42), .095, (.5, .1, -1), 1.6), ((-.44, .90, 2.40), .110, (-.5, .1, -1), 1.35), ((.02, .98, 2.30), .075, (0, 0, 1), 1.5),
         ((.76, .66, 2.52), .100, (.6, -.6, -.7), 1.7), ((-.74, .68, 2.54), .090, (-.6, -.6, -.7), 1.9), ((.10, .34, 3.06), .085, (.6, 1, 0), 1.6), ((-.16, .22, 3.10), .060, (-.4, 1, 0), 1.5),
         ((1.02, .16, 2.80), .060, (.1, .75, -.7), 3.0), ((-1.02, .16, 2.80), .060, (-.1, .75, -.7), 3.0), ((1.10, .38, 2.50), .060, (0, .6, -.8), 1.6), ((-1.10, .38, 2.50), .060, (0, .6, -.8), 1.6),
         ((.66, .10, 3.36), .062, (.0, 1, -.7), 2.3), ((-.65, .12, 3.35), .058, (0, 1, -.7), 2.5), ((.54, .40, 3.02), .058, (-.15, 1, -.6), 1.9), ((-.52, .42, 3.00), .066, (.15, 1, -.6), 1.7), ((.95, .02, 3.24), .045, (0, 1, -.6), 1.5), ((-.96, .04, 3.20), .050, (0, 1, -.6), 1.4), ((.06, .06, 3.22), .055, (.2, 1, 0), 2.2),
         ((.50, -.34, 3.50), .026), ((.76, -.20, 3.46), .021), ((.60, -.10, 3.50), .017), ((-.70, -.30, 3.50), .025), ((-.50, -.14, 3.48), .020), ((-.82, -.08, 3.40), .023), ((.38, .02, 3.36), .024), ((.36, .60, 2.86), .030), ((-.34, .24, 3.14), .028), ((.52, .74, 2.62), .035), ((-.55, .72, 2.68), .030), ((.10, .84, 2.56), .035), ((-.62, .84, 2.26), .04), ((.70, .80, 2.28), .035)]


def cream_head(P):
    P = np.asarray(P); phi = np.abs(np.arctan2(P[:, 0], -(P[:, 1] - Y0))); zc = seam_z(np.minimum(phi, PHIC)) - .055 - .30 * step(.95, 2.1, phi); return step(.085, -.10, P[:, 2] - zc)


def spot_field(P, spots=SPOTS, fn=None):
    """Signed distance (cm) to the nearest marking, negative inside. fn: field whose surface the centres are first dropped onto."""
    d = np.full(len(P), .5)
    if fn: spots = [(tuple(c), *q[1:]) for c, q in zip(project(fn, [q[0] for q in spots], 6), spots)]
    for c, r, *k in spots:
        q = P - vec(*c)
        if k: a = norm(vec(*k[0])); q = q - np.outer(q @ a, a) * (1 - 1 / k[1])
        d = np.minimum(d, np.linalg.norm(q, axis=1) - r)
    return np.clip(d, -.5, .5)


# ======================================================================================================================
#  materials
# ======================================================================================================================
def skin_mat(name='frogA_skin'):
    m = C.Mat(name); P = m.attr('rest')['Vector']; at = lambda k: m.attr(k)['Factor']; cream, spot, wet, dark = at('cream'), at('spot'), at('wet'), at('dark')
    n = lambda sc, det=3., ro=.55, v=P: m.node('TexNoise', Vector=v, Scale=sc, Detail=det, Roughness=ro)['Factor']
    # greens: deep on the crown, yellower where the light gets through on the flanks
    z = m.node('SeparateXYZ', Vector=P)['Z']; mott = m.maprange(n(2.6, 4), .32, .68, 0, 1, True); fine = m.maprange(n(11, 4, .6), .3, .7, 0, 1, True)
    col = m.mix(mott, (.045, .215, .012), (.125, .385, .022)); col = m.mix(m.math('MULTIPLY', fine, .38), col, (.24, .50, .045))
    # dorsal markings: a soft field broken into an organic edge, with a paler halo
    n9, n34 = n(9, 3), n(34, 2); e = m.math('ADD', spot, m.math('MULTIPLY', m.math('SUBTRACT', n9, .5), .11)); e = m.math('ADD', e, m.math('MULTIPLY', m.math('SUBTRACT', n34, .5), .022))
    halo = m.math('MULTIPLY', m.maprange(e, .075, .012, 0, 1, True), .45); inside = m.maprange(e, .012, -.014, 0, 1, True); col = m.mix(halo, col, (.27, .52, .06)); col = m.mix(m.math('MULTIPLY', inside, .86), col, m.mix(fine, (.010, .050, .006), (.022, .095, .010)))
    # pale speckles
    vo = m.node('TexVoronoi', Vector=P, Scale=8.5, Randomness=1.); rnd = m.node('SeparateColor', Color=vo['Color'])['Red']; sp = m.math('MULTIPLY', m.maprange(vo['Distance'], .17, .10, 0, 1, True), m.math('GREATER_THAN', rnd, .60)); vo2 = m.node('TexVoronoi', Vector=P, Scale=19., Randomness=1.); r2 = m.node('SeparateColor', Color=vo2['Color'])['Red']; sp2 = m.math('MULTIPLY', m.maprange(vo2['Distance'], .20, .11, 0, 1, True), m.math('GREATER_THAN', r2, .72))
    sp = m.math('MULTIPLY', m.math('MAXIMUM', sp, m.math('MULTIPLY', sp2, .7)), m.math('SUBTRACT', 1., cream)); col = m.mix(m.math('MULTIPLY', sp, .55), col, (.55, .66, .16))
    # cream belly and throat with a warm blush where it meets the green
    cb = m.math('ADD', cream, m.math('MULTIPLY', m.math('SUBTRACT', n(7, 4), .5), .30)); cr = m.maprange(cb, .30, .72, 0, 1, True); ccol = m.mix(mott, (.86, .74, .44), (.92, .83, .56)); ccol = m.mix(m.maprange(n9, .44, .66, 0, .42, True), ccol, (.80, .53, .27)); ccol = m.mix(m.maprange(n34, .54, .70, 0, .38, True), ccol, (.58, .50, .22)); ccol = m.mix(m.maprange(cb, .95, .35, 0, .60, True), ccol, (.66, .66, .17)); col = m.mix(cr, col, ccol)
    col = m.mix(m.math('MULTIPLY', at('tip'), m.maprange(n(8, 3), .25, .75, .50, .85, True)), col, m.mix(fine, (.70, .33, .035), (.80, .47, .075)))          # pads: warm, like a tree frog's
    # skin cells and creases
    cell = m.node('TexVoronoi', dict(feature='F1'), Vector=P, Scale=43., Randomness=.92)['Distance']; smooth_ = m.math('SUBTRACT', 1., m.math('MULTIPLY', cr, .25)); col = m.mix(m.math('MULTIPLY', smooth_, m.maprange(cell, .15, .62, 0, .22, True)), col, m.mix(.5, col, (0, 0, 0))); col = m.mix(m.math('MULTIPLY', dark, .75), col, (.035, .055, .010))
    col = m.mix(m.maprange(wet, .25, .9, 0, 1, True), col, m.mix(fine, (.44, .085, .070), (.55, .13, .105)))                                           # moist inner skin: lips, lid margins, mouth
    col = m.mix(m.attr('deep')['Factor'], col, (.075, .008, .011))
    # relief: granules, wrinkles, slow undulation. Finest octave fades with distance so it never sparkles in the wide shots
    far = m.maprange(m.node('CameraData')['View Distance'], 5., 22., 1., .30); soft = m.math('SUBTRACT', 1., m.math('MULTIPLY', wet, .8)); gr = m.math('COSINE', m.maprange(cell, 0, .68, 0, math.pi)); gr = m.math('MULTIPLY_ADD', gr, .5, .5)          # low round domes in soft valleys
    soft = m.math('MULTIPLY', soft, smooth_); xyz = m.node('SeparateXYZ', Vector=P); ed = m.vmath('DISTANCE', m.node('CombineXYZ', X=m.math('ABSOLUTE', xyz['X']), Y=xyz['Y'], Z=xyz['Z'])['Vector'], tuple(EYE), 'Value'); soft = m.math('MULTIPLY', soft, m.maprange(ed, .49, .70, .22, 1., True)); coat = m.math('MULTIPLY_ADD', m.math('MULTIPLY', m.node('LightPath')['Is Glossy Ray'], m.maprange(ed, .66, .56, 0, 1)), -.85, .85); h = m.math('MULTIPLY', gr, m.math('MULTIPLY', soft, m.maprange(n(4.5, 2), .35, .65, .25, 1.))); nb = m.bump(h, .30, .0050); micro = m.math('ADD', n(150, 4, .65), m.math('MULTIPLY', cell, -.55)); nb = m.bump(micro, m.math('MULTIPLY', far, .28), .0030, nb); nb = m.bump(n(6.5, 3), .24, .011, nb)
    wetn = n(5.2, 5, .62); rough = m.maprange(wetn, .32, .68, .30, .52); coatr = m.maprange(wetn, .36, .66, .055, .30); coatr = m.mix(wet, coatr, .045)
    cn = m.bump(m.math('ADD', m.math('MULTIPLY', h, .7), m.math('MULTIPLY', micro, .16)), m.math('MULTIPLY', far, .30), .0060)
    m.bsdf(**{'Base Color': col, 'Roughness': rough, 'IOR': 1.42, 'Subsurface Weight': .42, 'Subsurface Radius': (.55, 1., .18), 'Subsurface Scale': .075, 'Subsurface Anisotropy': .5, 'Coat Weight': coat, 'Coat Roughness': coatr, 'Coat IOR': 1.40, 'Normal': nb, 'Coat Normal': cn})
    m.mat.diffuse_color = (.13, .40, .04, 1); return m.mat


def tongue_mat():
    m = C.Mat('frogA_tongue'); P = m.attr('rest')['Vector']; n1 = m.node('TexNoise', Vector=P, Scale=7., Detail=4.)['Factor']; v = m.node('TexVoronoi', dict(feature='SMOOTH_F1'), Vector=P, Scale=34., Smoothness=.3)['Distance']; col = m.mix(m.maprange(n1, .3, .7, 0, 1, True), (.70, .17, .17), (.84, .30, .27)); col = m.mix(m.attr('deep')['Factor'], col, (.10, .012, .016))
    nb = m.bump(m.math('SUBTRACT', 1., v), .30, .005); nb = m.bump(n1, .2, .015, nb); m.bsdf(**{'Base Color': col, 'Roughness': .42, 'Subsurface Weight': .5, 'Subsurface Radius': (1., .25, .15), 'Subsurface Scale': .08, 'Coat Weight': 1., 'Coat Roughness': .06, 'Coat IOR': 1.38, 'Normal': nb}); m.mat.diffuse_color = (.8, .3, .3, 1); return m.mat


def iris_mat(name='frogA_eye'):
    m = C.Mat(name); ip = m.node('SeparateXYZ', Vector=m.attr('ip')['Vector']); u, v, r = ip['X'], ip['Y'], ip['Z']; pup = m.node('Attribute', dict(attribute_type='OBJECT', attribute_name='pupil'))['Factor']; M_ = m.math
    inv = M_('DIVIDE', 1., M_('MAXIMUM', r, .02)); cs, sn = M_('MULTIPLY', u, inv), M_('MULTIPLY', v, inv)
    def pol(k, q, off=0.): return m.node('CombineXYZ', X=M_('MULTIPLY', cs, k), Y=M_('MULTIPLY', sn, k), Z=M_('MULTIPLY_ADD', r, q, off))['Vector']
    n = lambda vec_, sc=1., det=4., ro=.6, dist=0.: m.node('TexNoise', Vector=vec_, Scale=sc, Detail=det, Roughness=ro, Distortion=dist)['Factor']
    warp = M_('MULTIPLY', M_('SUBTRACT', n(pol(2.2, 2.0), 1., 3), .5), .22); f1 = n(pol(7.5, .9, 3.1), 1., 5, .62, .25); f2 = n(pol(23., 1.6, 7.7), 1., 4, .62, .15); f3 = n(pol(64., 3.0, 1.3), 1., 3, .6)
    fib = M_('ADD', M_('ADD', M_('MULTIPLY', f1, .46), M_('MULTIPLY', f2, .36)), M_('MULTIPLY', f3, .18)); fb = m.maprange(fib, .36, .64, 0, 1, True); rr = M_('ADD', r, M_('MULTIPLY', warp, .55))
    # molten gold: pale and hot round the pupil, amber in the middle, burnt bronze at the edge
    base = m.ramp(rr, [(.20, (1., .80, .30)), (.42, (1., .68, .13)), (.66, (.98, .48, .038)), (.85, (.70, .235, .012)), (.975, (.12, .028, .003))]); low = m.ramp(rr, [(.20, (.86, .46, .08)), (.50, (.58, .205, .018)), (.82, (.26, .066, .006)), (1., (.03, .007, .001))]); col = m.mix(fb, low, base)
    col = m.mix(m.maprange(fib, .60, .72, 0, .75, True), col, (1., .82, .34))
    # collarette, crypts, flecks
    cw = M_('ABSOLUTE', M_('SUBTRACT', M_('ADD', rr, M_('MULTIPLY', M_('SUBTRACT', f1, .5), .22)), .60)); col = m.mix(M_('MULTIPLY', m.maprange(cw, .11, 0, 0, 1, True), .30), col, (1., .66, .14))
    cr = m.node('TexVoronoi', Vector=pol(5.5, 6.5), Scale=1., Randomness=1.); cv = M_('MULTIPLY', m.maprange(cr['Distance'], .34, .14, 0, 1, True), M_('GREATER_THAN', m.node('SeparateColor', Color=cr['Color'])['Red'], .62)); col = m.mix(M_('MULTIPLY', cv, .55), col, (.10, .022, .002))
    fk = m.node('TexVoronoi', Vector=pol(15., 6.5), Scale=1., Randomness=1.); fv = M_('MULTIPLY', m.maprange(M_('ADD', fk['Distance'], M_('MULTIPLY', M_('SUBTRACT', f3, .5), .5)), .30, .10, 0, 1, True), M_('GREATER_THAN', m.node('SeparateColor', Color=fk['Color'])['Green'], .80)); col = m.mix(M_('MULTIPLY', fv, .80), col, (1., .74, .26))
    limb = m.maprange(M_('ADD', r, M_('MULTIPLY', M_('SUBTRACT', f1, .5), .05)), .865, .985, 0, 1, True); col = m.mix(limb, col, (.012, .004, .0015))
    # horizontal pupil, scaled by the rig: it narrows faster than it shortens
    a = M_('MULTIPLY', M_('POWER', M_('MAXIMUM', pup, .05), .45), .520); b = M_('MULTIPLY', M_('POWER', M_('MAXIMUM', pup, .05), 1.0), .300); pu = M_('POWER', M_('DIVIDE', M_('ABSOLUTE', u), a), 2.25); pv = M_('POWER', M_('DIVIDE', M_('ABSOLUTE', v), b), 2.0); pd = M_('POWER', M_('ADD', pu, pv), .47); pd = M_('ADD', pd, M_('MULTIPLY', M_('SUBTRACT', f2, .5), .10))
    ring = M_('MULTIPLY', m.maprange(pd, 1.34, 1.05, 0, 1, True), .80); col = m.mix(ring, col, m.mix(fb, (.85, .42, .05), (1., .80, .30))); pm = m.maprange(pd, 1.085, .93, 0, 1, True); col = m.mix(pm, col, (.0012, .0010, .0012))
    # globe beyond the iris
    vein = m.maprange(n(m.attr('rest')['Vector'], 13., 6, .7, 1.2), .52, .62, 0, .35, True); scl = m.mix(vein, (.78, .64, .38), (.50, .17, .06)); scl = m.mix(m.maprange(r, .99, 1.24, 1, 0, True), scl, (.018, .007, .002)); out = m.maprange(r, .985, 1.015, 0, 1, True); col = m.mix(out, col, scl)
    irm = M_('MULTIPLY', M_('SUBTRACT', 1., out), M_('SUBTRACT', 1., pm)); dish = M_('MULTIPLY', M_('MULTIPLY', r, r), -.115); fall = M_('MULTIPLY', M_('SUBTRACT', 1., out), m.maprange(pd, .96, 1.36, 0, 1, True)); hg = M_('ADD', M_('MULTIPLY', dish, M_('SUBTRACT', 1., out)), M_('MULTIPLY', M_('MULTIPLY', M_('SUBTRACT', fib, .5), .034), fall)); nb = m.bump(hg, 1., 1.)
    glow = m.node('Value'); glow.n.name = 'EYE_GLOW'; glow.n.outputs[0].default_value = .22
    m.bsdf(**{'Base Color': col, 'Metallic': M_('MULTIPLY', irm, .42), 'Roughness': m.mix(pm, m.mix(fb, .46, .30), .9), 'Specular IOR Level': m.mix(M_('MAXIMUM', pm, m.maprange(M_('ABSOLUTE', M_('SUBTRACT', r, 1.01)), .10, .05, 0, 1, True)), .5, 0.), 'Normal': nb, 'Emission Color': col, 'Emission Strength': M_('MULTIPLY', glow['Value'], irm), 'Subsurface Weight': M_('MULTIPLY', out, .25), 'Subsurface Scale': .03})
    m.mat.diffuse_color = (.8, .45, .05, 1); return m.mat


def cornea_mat(name='frogA_cornea', ior=1.34, shy=False):
    """Refracts for the eye that looks at it, vanishes for light travelling to the iris (so no caustics are needed). shy: not seen in reflections either."""
    m = C.Mat(name); lp = m.node('LightPath'); fr = m.node('Fresnel', IOR=1.52)['Factor']; refr = m.node('BsdfRefraction', Color=(1, 1, 1), Roughness=0., IOR=ior)['BSDF']; gl = m.node('BsdfAnisotropic', Color=(1, 1, 1), Roughness=.012)['BSDF']
    body = m.mixshader(fr, refr, gl); skip = m.math('MAXIMUM', lp['Is Shadow Ray'], lp['Is Diffuse Ray']); skip = m.math('MAXIMUM', skip, lp['Is Glossy Ray']) if shy else skip; m.surface(m.mixshader(skip, body, m.node('BsdfTransparent')['BSDF'])); m.mat.diffuse_color = (.9, .9, .9, .15); return m.mat


# ======================================================================================================================
#  limbs (LEFT side; the right side is the mirror image)
# ======================================================================================================================
SH, EL, WR = REST['uparm.L'][:3, 3], REST['loarm.L'][:3, 3], REST['hand.L'][:3, 3]; HF = REST['hand.L'][:3, :3]           # hand frame: +X away from the thumb, +Y fingers, +Z palm normal
HJ, KN, AN = REST['thigh.L'][:3, 3], REST['shin.L'][:3, 3], REST['foot.L'][:3, 3]; FF = REST['foot.L'][:3, :3]              # foot frame: -Y forwards
def hloc(P): return (np.asarray(P) - WR.astype(np.float32)) @ HF.astype(np.float32)
def floc(P): return (np.asarray(P) - vec(AN[0], AN[1], 0).astype(np.float32)) @ FF.astype(np.float32)                        # origin on the sole under the ankle
def fwld(q): return np.asarray(q, float) @ FF.T + vec(AN[0], AN[1], 0)


def chain_field(P, pts, rad, k=.03):
    """Smooth union of tapered capsules through pts."""
    d = None
    for i in range(len(pts) - 1): c = C.sd_capsule(P, pts[i], pts[i + 1], rad[i], rad[i + 1]); d = c if d is None else smin(d, c, k)
    return d


def thumb_rest():
    """The thumb is modelled closed round the handle and then un-posed, so that a full grip lands exactly on the wrap."""
    b = vec(-K['thumb'][1], K['thumb'][0], 0); Rg = R.axis_rot((0, 1, 0), 65) @ R.axis_rot((1, 0, 0), 25)
    grip = np.array([(-.085, .055, .010), (-.128, .035, .070), (-.126, .045, .160), (-.112, .105, .222), (-.092, .165, .236)]); return (grip - b) @ Rg + b


FINGERS = [(-.066, -.020, .585), (0., 0., .625), (.066, .022, .570)]                   # x at the knuckle, extra splay, reach
THUMB = thumb_rest()


def finger_pts(x0, sp, reach): return [(x0 * .92, .13, .004), (x0 + sp * .35, .235, -.004), (x0 + sp + x0 * .45, .42, -.018), (x0 + sp * 1.9 + x0 * .95, reach - .03, -.022)]


def hand_field(q):
    palm = C.sd_ellipsoid(q, (0, .108, .012), (.112, .150, .064)); palm = smin(palm, C.sd_capsule(q, (0, -.03, 0), (0, .09, .004), .074, .066), .04); d = palm
    for x0, sp, reach in FINGERS:
        p = finger_pts(x0, sp, reach); f = chain_field(q, p, (.047, .046, .0425, .036), .015); f = smin(f, C.sd_ellipsoid(q, p[2], (.046, .046, .044)), .02)
        f = smin(f, C.sd_ellipsoid(q, (p[3][0], reach - .012, -.020), (.066, .068, .040)), .022); d = smin(d, smin(palm, f, .045), .016)
    for (xa, sa, _), (xb, sb, _) in zip(FINGERS[:-1], FINGERS[1:]):                                                   # little webs in the forks
        a, b = finger_pts(xa, sa, .6)[1], finger_pts(xb, sb, .6)[1]; m = (vec(*a) + vec(*b)) / 2 + vec((xa + xb) * .22, .035, 0); d = smin(d, C.sd_ellipsoid(q, m, (.050, .062, .024)), .035)
    t = chain_field(q, THUMB, (.052, .046, .043, .040, .038), .02); t = smin(t, C.sd_ellipsoid(q, THUMB[-1] + (THUMB[-1] - THUMB[-2]) * .25, (.052, .060, .046)), .025)
    return smin(d, smin(palm, t, .045), .012)


def arm_field(P):
    P = np.asarray(P); u = norm(EL - SH); m = lerp(EL, WR, .36); d = chain_field(P, [SH - u * .16, SH, lerp(SH, EL, .55), EL], (.150, .150, .118, .104), .05); d = smin(d, chain_field(P, [EL, m, lerp(EL, WR, .8), WR], (.102, .122, .088, .076), .05), .06)
    h = np.full(P.shape[:-1], 9., np.float32); near = np.linalg.norm(P - (WR + HF @ vec(-.05, .3, 0)).astype(np.float32), axis=-1) < .75; h[near] = hand_field(hloc(P[near])); return smin(d, h, .035)


TOES = [(-24., .800), (0., .900), (23., .780)]                                             # splay (deg), reach from the ankle
def toe_dir(a): a = math.radians(a); return vec(math.sin(a), -math.cos(a), 0)


def foot_field(q):
    base = C.sd_ellipsoid(q, (0, -.20, .055), (.118, .27, .052)); base = smin(base, C.sd_ellipsoid(q, (0, .012, .070), (.080, .095, .070)), .05); base = smin(base, C.sd_ellipsoid(q, (0, -.37, .046), (.150, .11, .042)), .05); d = base; o = vec(0, -.30, .046)
    for a, reach in TOES:
        u = toe_dir(a); r = reach - .30; f = chain_field(q, [o + u * .02, o + u * .16, o + u * r * .62 + vec(0, 0, .006), o + u * (r - .04) - vec(0, 0, .004)], (.052, .047, .040, .035), .015); f = smin(f, C.sd_ellipsoid(q, o + u * (r - .015) - vec(0, 0, .006), (.084, .086, .042)), .025); d = smin(d, smin(base, f, .05), .012)
    # webbing: a thin sheet with a scalloped edge hanging between the toes
    v = q - o.astype(np.float32); rho = np.hypot(v[..., 0], v[..., 1]); psi = np.degrees(np.arctan2(v[..., 0], -v[..., 1])); g = np.abs(np.abs(psi) - 11.8) / 11.8; edge = .335 + .13 * np.clip(g, 0, 1.2) ** 2.2
    w = smax(np.abs(v[..., 2] + .008) - .0170, rho - edge, .02); w = smax(w, (np.abs(psi) - 23.) * .006, .01); return smin(d, w, .022)


def leg_field(P):
    P = np.asarray(P); u = norm(KN - HJ); d = chain_field(P, [HJ - u * .06, lerp(HJ, KN, .35), lerp(HJ, KN, .8), KN], (.190, .200, .150, .122), .06); n = REST['shin.L'][:3, 2]
    d = smin(d, chain_field(P, [KN, lerp(KN, AN, .34) - n * .022, lerp(KN, AN, .78), AN], (.114, .124, .082, .072), .05), .05); near = P[..., 2] < .34; h = np.full(P.shape[:-1], 9., np.float32); h[near] = foot_field(floc(P[near])); return smin(d, h, .045)


def seg_param(P, pts):
    """Arc length along a polyline of the closest point on it (clamped), extended linearly past the ends; and the distance."""
    P = np.asarray(P, float); best = np.full(len(P), 1e9); s = np.zeros(len(P)); a0 = 0.; n = len(pts) - 1
    for i in range(n):
        a, b = np.asarray(pts[i], float), np.asarray(pts[i + 1], float); ab = b - a; L = np.linalg.norm(ab); h = (P - a) @ ab / (L * L); h = np.clip(h, -9 if i == 0 else 0, 9 if i == n - 1 else 1); d = np.linalg.norm(P - a - h[:, None] * ab, axis=1); m = d < best; best[m] = d[m]; s[m] = a0 + h[m] * L; a0 += L
    return s, best


def blend_chain(s, bones, joints, widths):
    """Partition of unity along a limb: bone i ends at joints[i] with a smooth hand-over of half-width widths[i]."""
    W = {}; prev = np.ones(len(s))
    for b, j, w in zip(bones, joints, widths): t = step(j - w, j + w, s); W[b] = prev * (1 - t); prev = prev * t
    W[bones[-1]] = prev; return W


def limb_meshes(voxel=.0222):
    """-> {'arm': (V, F, weights), 'leg': (V, F, weights)} for the left side."""
    out = {}
    lo, hi = vec(.30, -.62, .52), vec(2.12, .34, 1.98); V, F = sculpt(arm_field, lo, hi, voxel, 3)
    s, _ = seg_param(V, [SH, EL, WR]); L1 = np.linalg.norm(EL - SH); L2 = np.linalg.norm(WR - EL); q = hloc(V).astype(float); W = blend_chain(s, ['chest', 'uparm.L', 'loarm.L', 'hand.L'], [-.02, L1, L1 + L2 + .01], [.10, .13, .075])
    tt, dt = seg_param(q, THUMB); dp = hand_palm_dist(q); own = (dt - .043 < dp) & (dt < .075); one = own & (tt > .115); zero = (dt > .078) | (~own & (dt > .062)) | (tt < -.03); th = np.clip(cg_diffuse(len(V), edges_of(F), one | zero, one.astype(float)), 0, 1)
    inh = W['hand.L'].copy(); f1 = step(.175, .270, q[:, 1]) * inh * (1 - th); f2 = step(.375, .465, q[:, 1]); W['fing1.L'] = f1 * (1 - f2); W['fing2.L'] = f1 * f2; W['thumb.L'] = th * inh; W['hand.L'] = inh * (1 - th) - f1; out['arm'] = (V, F, W)
    V, F = sculpt(leg_field, vec(.10, -1.02, -.03), vec(1.12, .42, 1.14), voxel, 3); out['leg'] = (V, F, leg_weights(V)); return out


def leg_weights(V):
    s, _ = seg_param(V, [HJ, KN, AN]); L1 = np.linalg.norm(KN - HJ); L2 = np.linalg.norm(AN - KN); q = floc(V).astype(float)
    W = blend_chain(s, ['hips', 'thigh.L', 'shin.L', 'foot.L'], [-.03, L1, L1 + L2 - .02], [.09, .14, .07]); fw = step(.12, .02, V[:, 2] - .055) * (np.linalg.norm(q[:, :2], axis=1) > .09); foot = np.maximum(W['foot.L'], fw * step(.30, .20, V[:, 2])); k = (1 - foot) / np.maximum(1 - W['foot.L'], 1e-6)
    for b in ('hips', 'thigh.L', 'shin.L'): W[b] = W[b] * k
    t = step(.335, .455, -q[:, 1]); W['toes.L'] = foot * t; W['foot.L'] = foot * (1 - t); return W


def hand_palm_dist(q):
    d = C.sd_ellipsoid(q, (0, .108, .012), (.112, .150, .064)); d = np.minimum(d, C.sd_capsule(q, (0, -.03, 0), (0, .09, .004), .074, .066))
    for x0, sp, reach in FINGERS: d = np.minimum(d, chain_field(q, finger_pts(x0, sp, reach), (.047, .046, .0425, .036), .015))
    return np.asarray(d, float)


def mirror_w(W): return {(b[:-1] + ('R' if b[-1] == 'L' else 'L') if b[-2:] in ('.L', '.R') else b): w for b, w in W.items()}


# ======================================================================================================================
#  hard surface and cloth builders
# ======================================================================================================================
class Bag:
    """Collects parts and writes one object per material. A part = V, F, weights (bone name or {bone: array}), attributes."""
    def __init__(s): s.P = {}
    def add(s, key, V, F, w, **at):
        V = np.asarray(V, float); n = len(V); w = {w: np.ones(n)} if isinstance(w, str) else w; s.P.setdefault(key, []).append((V, [tuple(int(i) for i in f) for f in F], w, at)); return s

    def build(s, coll, arm, mats, names, defaults):
        obs = {}
        for key, parts in s.P.items():
            Vs, Fs, o = [], [], 0; keys = sorted({k for p in parts for k in p[3]} | set(defaults.get(key, {}))); bones = sorted({b for p in parts for b in p[2]}); at = {k: [] for k in keys}; W = {b: [] for b in bones}
            for V, F, w, a in parts:
                n = len(V); Vs.append(V); Fs += [tuple(i + o for i in f) for f in F]; o += n
                for k in keys:
                    v = a.get(k, defaults.get(key, {}).get(k, 0.)); v = V if isinstance(v, str) else np.asarray(v, float)
                    if v.ndim == 0: v = np.full((n, 3) if k in ('rest', 'cu') else n, float(v))
                    elif v.ndim == 2 and v.shape[1] == 2: v = np.column_stack([v, np.zeros(n)])
                    at[k].append(v)
                for b in bones: W[b].append(np.asarray(w.get(b, np.zeros(n)), float))
            ob = C.mesh_obj(names[key], np.concatenate(Vs), Fs, coll, mats[key], attrs={k: np.concatenate(v) for k, v in at.items()}); R.FrogRig.bind(ob, arm, {b: np.concatenate(v) for b, v in W.items()}); obs[key] = ob
        return obs


def fnormals(G):
    """Normals of a (rows, cols, 3) grid."""
    a = np.gradient(G, axis=0); b = np.gradient(G, axis=1); n = np.cross(b, a); return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)


def plate(G, th=.018, bev=.006, N=None, arc=(0, 30, 60, 90)):
    """Thick plate with rounded edges on a (rows, cols, 3) grid. Returns V, F, edge (1 on the bevels), uv."""
    G = np.asarray(G, float); m, n, _ = G.shape; N = fnormals(G) if N is None else N; ds, dt = np.gradient(G, axis=0), np.gradient(G, axis=1); ds /= np.linalg.norm(ds, axis=-1, keepdims=True); dt /= np.linalg.norm(dt, axis=-1, keepdims=True)
    per = [(0, j) for j in range(n)] + [(i, n - 1) for i in range(1, m)] + [(m - 1, j) for j in range(n - 2, -1, -1)] + [(i, 0) for i in range(m - 2, 0, -1)]; e = np.zeros((m, n, 3)); e[0] -= ds[0]; e[-1] += ds[-1]; e[:, 0] -= dt[:, 0]; e[:, -1] += dt[:, -1]
    I = np.array(per); pi, pn, pe = G[I[:, 0], I[:, 1]], N[I[:, 0], I[:, 1]], e[I[:, 0], I[:, 1]]; k = len(per); h = th / 2; U = np.stack(np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing='ij'), -1); up = U[I[:, 0], I[:, 1]]
    # pull the flat faces in by the bevel so that the outline keeps its size
    ins = G - np.clip(np.linalg.norm(e, axis=-1, keepdims=True), 0, 1) * 0 - e * bev; Vf = ins + N * h; Vb = ins - N * h; pi = pi - pe * bev; V = [Vf.reshape(-1, 3)]; ed = [np.zeros(m * n)]; uv = [U.reshape(-1, 2)]; F = [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1) for i in range(m - 1) for j in range(n - 1)]
    ring = np.array([a * n + b for a, b in per]); prev = ring; o = m * n
    for sg, angs in ((1, arc[1:]), (-1, arc[::-1][:-1])):
        for a in angs: a = math.radians(a); V.append(pi + pe * bev * math.sin(a) + pn * sg * (h - bev + bev * math.cos(a))); ed.append(np.ones(k)); uv.append(up); cur = np.arange(k) + o; o += k; F += [(prev[i], prev[(i + 1) % k], cur[(i + 1) % k], cur[i]) for i in range(k)]; prev = cur
    V.append(Vb.reshape(-1, 3)); ed.append(np.zeros(m * n)); uv.append(U.reshape(-1, 2)); back = ring + o; F += [(prev[i], prev[(i + 1) % k], back[(i + 1) % k], back[i]) for i in range(k)]; F += [(o + i * n + j, o + i * n + j + 1, o + (i + 1) * n + j + 1, o + (i + 1) * n + j) for i in range(m - 1) for j in range(n - 1)]
    V = np.concatenate(V); F = outward(V, F, N, G); return V, F, np.concatenate(ed), np.concatenate(uv)


def outward(V, F, N, G):
    """Global orientation test: front faces must follow N."""
    f = F[0]; p = V[list(f)]; s = np.cross(p[2] - p[0], p[3] - p[1]) @ N[0, 0]; return F if s > 0 else [q[::-1] for q in F]


def ring_shell(sec, wrap_cols):
    """Closed sweep: sec (cols, k, 3) = closed cross-sections around a loop."""
    n, k, _ = sec.shape; V = sec.reshape(-1, 3); F = [(i * k + j, ((i + 1) % n) * k + j, ((i + 1) % n) * k + (j + 1) % k, i * k + (j + 1) % k) for i in range(n if wrap_cols else n - 1) for j in range(k)]; return V, F


def ribbon(P, r, flat=.6, sides=5, up=None): V, F, uv = C.tube(P, np.stack([np.broadcast_to(r, len(P)), np.broadcast_to(np.asarray(r) * flat, len(P))], 1), sides, up=up); return V, F, uv


def catmull(P, n):
    P = np.asarray(P, float); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); t = np.linspace(0, len(P) - 1, n); i = np.minimum(t.astype(int), len(P) - 2); u = (t - i)[:, None]; a, b, c, d = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
    return .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)


def spiral_mon(r, turns=2.35, n=64):
    """The narutomaki crest in its own plane: scalloped rim polygon and the spiral centre line."""
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False); rim = r * (1 + .055 * np.cos(12 * a)); t = np.linspace(0, 1, n); th = t * turns * 2 * np.pi; rr = r * (.05 + .66 * t); return np.stack([rim * np.cos(a), rim * np.sin(a)], 1), np.stack([rr * np.cos(th), rr * np.sin(th)], 1)


# ======================================================================================================================
#  head weights
# ======================================================================================================================
def head_weights(H):
    """Analytic + harmonic: the jaw drops, corners stretch, cheeks and throat balloon, the neck base stays with the chest."""
    V, E, im = H['V'], H['E'], H['mouth']; n = len(V); m = H['tag'] == 1; t = np.zeros(n); sb = np.zeros(n); row = H['row']; t[m] = np.abs(im['t']); sb[m] = im['sb']; low = (1 - sb) / 2
    wc = .30; lowlip = wc + (1 - wc) * np.clip(1 - np.clip(t, 0, 1) ** 2.4, 0, 1) ** .62; uplip = wc * np.clip(t, 0, 1) ** 7; lipw = lerp(uplip, lowlip, step(.0, 1., low))
    lips = m & (row >= 8) & (row <= im['m0'] + 1); fixed = lips.copy(); val = np.where(lips, lipw, 0.); Q = absx(V); phi = np.arctan2(Q[:, 0], -(V[:, 1] - Y0)); B = V[:, 2] - seam_z(np.minimum(phi, PHIC)); out = ~m
    top = out & (B > .16 + .10 * step(.9, 1.5, phi)); back = out & (V[:, 1] > .42); neck = out & (V[:, 2] < 1.93) & (V[:, 1] > -.30); chin = out & (B < -.05) & (B > -.33) & (phi < .80) & (V[:, 1] < -.55)
    for mk, v in ((top, 0.), (back, 0.), (neck, 0.), (chin, 1.)): fixed |= mk; val[mk & ~lips] = v
    j = np.clip(cg_diffuse(n, E, fixed, val, it=900), 0, 1); bag = m & (row < 8); j[bag] = lerp(lerp(.12, .42, step(5., 0., row[bag])), lerp(1., .50, step(6.6, 1.6, row[bag])) * lowlip[bag], step(0, 1, low[bag])); im['jaw'] = None
    j = np.where((H['tag'] >= 2), 0., j)
    ch = step(2.02, 1.74, V[:, 2]) * step(-.44, -.26, V[:, 1]) * out; thr = .86 * np.exp(-(((V - vec(0, -.40, 1.93)) / vec(.42, .27, .20)) ** 2).sum(1)) * out * step(2.14, 2.02, V[:, 2]) ** .5
    c0 = H['fn'].corner; ck = .92 * np.exp(-(((Q - vec(.98, -.46, 2.26)) / vec(.36, .34, .26)) ** 2).sum(1)) * (H['tag'] < 2) * np.where(m, step(im['m0'] - 6, im['m0'] + 3, row), 1.); mc = .86 * np.exp(-(((Q - c0) / vec(.17, .19, .13)) ** 2).sum(1)) * (H['tag'] < 2)
    rest = 1 - ch; w = {'chest': ch}; wt = rest * thr; rest = rest - wt; wm = rest * mc; rest = rest - wm; wk = rest * ck; rest = rest - wk; w['throat'] = wt; w['jaw'] = rest * j; w['head'] = rest * (1 - j); L = V[:, 0] >= 0
    for g, mk in (('L', L), ('R', ~L)): w['mcorner.' + g] = wm * mk; w['cheek.' + g] = wk * mk
    return w


# ======================================================================================================================
#  costume geometry
# ======================================================================================================================
BZ = [.86, 1.00, 1.10, 1.25, 1.40, 1.55, 1.70, 1.85, 1.95]; BX = [.49, .520, .540, .560, .560, .532, .472, .390, .33]; BY = [.42, .450, .466, .480, .480, .462, .425, .370, .32]; BC = [.045, .035, .030, .020, .010, .005, 0, 0, 0]


def body_pt(az, z, off=0.):
    """Point of the torso profile at azimuth az (rad, 0 = front, + = his left), height z, pushed out by off."""
    az, z, off = np.broadcast_arrays(np.asarray(az, float), np.asarray(z, float), np.asarray(off, float)); rx, ry, cy = np.interp(z, BZ, BX), np.interp(z, BZ, BY), np.interp(z, BZ, BC); p = 2 / 2.35; sn, cs = np.sin(az), np.cos(az); x = rx * np.sign(sn) * np.abs(sn) ** p; y = -ry * np.sign(cs) * np.abs(cs) ** p
    nx, ny = np.sign(sn) * np.abs(x / rx) ** 1.35 / rx, np.sign(y) * np.abs(y / ry) ** 1.35 / ry; l = np.hypot(nx, ny) + 1e-9; return np.stack([x + nx / l * off, cy + y + ny / l * off, z], -1)


def torso_w(z):
    """Weights hips / spine / chest for a height (scalar or array)."""
    z = np.asarray(z, float); a, b = step(1.06, 1.26, z), step(1.28, 1.48, z); return {'hips': 1 - a, 'spine': a * (1 - b), 'chest': a * b}


def cuirass(bag):
    az = np.linspace(-np.pi, np.pi, 80, endpoint=False); zs = [(1.045, 1.185), (1.160, 1.305), (1.280, 1.425), (1.400, 1.560)]
    for i, (z0, z1) in enumerate(zs):
        # section, anticlockwise: outer face from the flared lower edge to the tucked upper edge, then back down inside
        sec = [(.010, z0), (.022, z0 + .001), (.031, z0 + .006), (.034, z0 + .016), (.032, z0 + .05), (.026, z1 - .04), (.021, z1 - .012), (.016, z1 - .002), (.008, z1), (.002, z1 - .006), (.004, z1 - .05), (.008, z0 + .05), (.008, z0 + .008)]
        P = np.stack([body_pt(az, z, o) for o, z in sec], 1); V, F = ring_shell(P, True); w = {b: np.full(len(V), float(v)) for b, v in torso_w((z0 + z1) / 2).items()}; ed = np.tile([.6, 1, 1, .7, 0, 0, 0, .5, .5, 0, 0, 0, 0], len(az)); bag.add('lacquer', V, F, w, edge=ed)
        G = np.stack([body_pt(az, z0 + .004, .034 + .0), ], 0)[0]; V, F, _ = C.tube(np.vstack([G, G[:1]]), .0062, 6, caps=False); bag.add('gold', V, F, {b: np.full(len(V), float(v)) for b, v in torso_w((z0 + z1) / 2).items()})
        # sugake lacing: pairs of cords from one lame to the next
        n = 15; k = np.arange(n) * 2 * np.pi / n + (np.pi / n if i % 2 else 0.)
        for a in k:
            for sd in (-1, 1):
                zz = np.array([z1 - .030, z1 - .038, z1 - .060, (z0 + z1) / 2, z0 + .035, z0 + .010, z0 - .008, z0 - .020]); of = np.array([.016, .031, .034, .037, .0405, .0415, .032, .012]); sp = np.array([.012, .013, .019, .021, .020, .019, .017, .014]) / .5
                V, F, uv = ribbon(body_pt(a + sd * sp, zz, of), .0125, .55, 5, up=(1, 0, 0) if abs(math.cos(a)) > .7 else (0, 1, 0)); bag.add('cord', V, F, {b: np.full(len(V), float(v)) for b, v in torso_w((z0 + z1) / 2).items()}, cu=uv)
    # chest and back plates
    for sg, (zt, dip, A0, A1, A2) in ((1, (1.800, .050, 60, 55, 36)), (-1, (1.865, .030, 62, 58, 38))):
        s = np.linspace(0, 1, 12)[:, None]; t = np.linspace(-1, 1, 26)[None]; top = zt - dip * np.cos(t * np.pi / 2) ** 2; z = 1.525 + (top - 1.525) * s; hw = np.radians(np.where(s < .35, A0 + (A1 - A0) * s / .35, A1 + (A2 - A1) * step(.35, 1., s))); a = t * hw + (0 if sg > 0 else np.pi); G = body_pt(a, z, .034 - .006 * s); N = body_pt(a, z, .1) - body_pt(a, z, 0.); N /= np.linalg.norm(N, axis=-1, keepdims=True); V, F, ed, uv = plate(G, .020, .007, N); bag.add('lacquer', V, F, 'chest', edge=ed)
        rim = np.concatenate([G[1:, 0], G[-1, 1:-1], G[1:, -1][::-1]]) + np.concatenate([N[1:, 0], N[-1, 1:-1], N[1:, -1][::-1]]) * .004; V, F, _ = C.tube(catmull(rim, 90), .0115, 8); bag.add('gold', V, F, 'chest')
    # shoulder straps
    for g in (1, -1):
        s = np.linspace(0, 1, 16); path = catmull([body_pt(g * math.radians(33), 1.74, .030), body_pt(g * math.radians(38), 1.83, .038), vec(g * .315, -.13, 1.885), vec(g * .325, .06, 1.905), vec(g * .305, .22, 1.890), body_pt(np.pi - g * math.radians(36), 1.80, .034)], 16); T = np.gradient(path, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); up = path - vec(0, .03, 1.62); up -= T * (up * T).sum(1, keepdims=True); up /= np.linalg.norm(up, axis=1, keepdims=True); L = np.cross(T, up); G = np.stack([path + L * w for w in np.linspace(-.060, .060, 5)], 1); V, F, ed, _ = plate(G, .020, .007, np.repeat(up[:, None], 5, 1)); bag.add('lacquer', V, F, 'chest', edge=ed)
        for w in (-.060, .060): V, F, _ = C.tube(path + L * w + up * .004, .0075, 6); bag.add('gold', V, F, 'chest')
    # the crest: gold spiral on black, in a scalloped gold ring
    rim, sp = spiral_mon(.098); f = lambda q, o: body_pt(q[:, 0] / .44, 1.635 + q[:, 1], .046 + o)
    V, F, _ = C.tube(np.vstack([f(rim, .002), f(rim[:1], .002)]), .0078, 6, caps=False); bag.add('gold', V, F, 'chest'); V, F, _ = C.tube(f(sp, .002), np.interp(np.linspace(0, 1, 64), [0, .06, .85, 1], [.006, .0115, .0115, .005]), 8); bag.add('gold', V, F, 'chest')


def hung_panel(bag, bone, pivot, out, tilt, off, W0, W1, L, n, curv, cap=False, pairs=3, side_curve=0.):
    """Laced plates hanging from a hinge: shingled lames, cord pairs, cross stitches and a gold hem on the last one."""
    o = np.asarray(out, float); up = vec(0, 0, 1); lat = np.cross(up, o); tl = math.radians(tilt); dn = -up * math.cos(tl) + o * math.sin(tl); nr = o * math.cos(tl) + up * math.sin(tl); p0 = np.asarray(pivot, float) + nr * off; h = L / n; t = np.linspace(-1, 1, 14)
    def pt(l, tt, k=0.): l, tt, k = np.broadcast_arrays(np.asarray(l, float), np.asarray(tt, float), np.asarray(k, float)); w = (W0 + (W1 - W0) * np.clip(l / L, 0, 1)) / 2; return p0 + l[..., None] * dn + (tt * w)[..., None] * lat + (k - curv * tt ** 2 * (1 + .25 * l / L) + side_curve * (l / L) ** 2)[..., None] * nr
    for i in range(n):
        l0, l1 = i * h - (.0 if i == 0 else .030), (i + 1) * h; s = np.linspace(0, 1, 5)[:, None]; last = i == n - 1; bow = .014 * (t[None] ** 2) * s * (1 if last else .3); G = pt(l0 + (l1 - l0) * s - bow, t[None], .004 + .020 * s); N = nr + lat * (2 * curv * t / (W0 / 2 + 1e-6))[None, :, None]; N = np.broadcast_to(N / np.linalg.norm(N, axis=-1, keepdims=True), G.shape); V, F, ed, uv = plate(G, .018, .0065, N); bag.add('lacquer', V, F, bone, edge=ed)
        rim = G[-1] + nr * .003; V, F, _ = C.tube(rim, .0085 if last else .0058, 5); bag.add('gold', V, F, bone)
        for a in np.linspace(-.72, .72, pairs):
            for sd in (-1, 1):
                if not last:
                    ll = np.array([l0 + .034, l0 + .040, l0 + .060, l1 - .040, l1 - .010, l1 + .006, l1 + .016]); kk = np.array([.006, .022, .026, .034, .038, .030, .014]); xx = a + sd * np.array([.010, .012, .020, .021, .020, .018, .015]) / (W0 / 2); V, F, uv = ribbon(pt(ll, xx, kk), .0125, .55, 5, up=lat); bag.add('cord', V, F, bone, cu=uv)
                else:                                                                                                        # hishinui: a row of crosses
                    q = np.linspace(-1, 1, 7); V, F, uv = ribbon(pt(l0 + (l1 - l0) * .60 + q * .026, a + sd * q * .026 / (W1 / 2), .024 + .0085 * np.sqrt(np.clip(1 - q ** 4, 0, 1)) + .003 * sd), .0095, .6, 5, up=nr); bag.add('cord', V, F, bone, cu=uv)
    if cap: G = pt(np.linspace(-.045, .010, 4)[:, None], t[None], .012); V, F, ed, uv = plate(G, .024, .009, np.broadcast_to(nr, G.shape)); bag.add('lacquer', V, F, bone, edge=ed); V, F, _ = C.tube(np.concatenate([G[1:, 0][::-1], G[0], G[1:, -1]]) + nr * .004, .009, 6); bag.add('gold', V, F, bone)


def cloth_strip(P, X, N, w, th=.012, cols=9, ripple=None, u0=0.):
    """Cloth band along P (n,3) with across-vectors X, normals N, half widths w (n,). Returns closed V, F, uv(cm)."""
    n = len(P); t = np.linspace(-1, 1, cols); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); off = np.zeros((n, cols)) if ripple is None else ripple(s[:, None], t[None]); G = P[:, None] + X[:, None] * (t[None, :, None] * w[:, None, None]) + N[:, None] * off[..., None]
    V, F, ed, uv = plate(G, th, th * .42, None, (0, 45, 90)); return V, F, np.stack([uv[:, 1] * 2 * np.interp(uv[:, 0], np.linspace(0, 1, n), w) + u0, uv[:, 0] * s[-1], 0 * ed], 1)


def undersuit(bag, voxel=.040):
    """Indigo under-robe: trunk, short sleeves and breeches, as one soft cloth form."""
    ua, ta = norm(EL - SH), norm(KN - HJ); hem = HJ + ta * .37; cuff = SH + ua * .175
    def f(P):
        P = np.asarray(P); Q = absx(P); z = P[..., 2]; rx, ry, cy = np.interp(z, BZ, BX) - .012, np.interp(z, BZ, BY) - .012, np.interp(z, BZ, BC); k = np.sqrt((P[..., 0] / rx) ** 2 + ((P[..., 1] - cy) / ry) ** 2); d = (k - 1) * np.minimum(rx, ry); d = smax(d, np.abs(z - 1.36) - .555, .05); d = smin(d, C.sd_ellipsoid(P, (0, .05, .90), (.47, .42, .23)), .08)
        sl = C.sd_capsule(Q, SH - ua * .30, SH + ua * .16, .185, .200); sl = smax(sl, (Q - cuff) @ ua.astype(np.float32), .02); d = smin(d, sl, .06); th = C.sd_capsule(Q, HJ, HJ + ta * .36, .232, .262); th = smax(th, (Q - hem) @ ta.astype(np.float32), .025); d = smin(d, th, .07)
        q = Q - HJ.astype(np.float32); a = np.arctan2(q[..., 0], q[..., 1]); return d + .010 * np.sin(a * 9 + 2.2 * np.sin(z * 9)) * step(.02, .30, q @ ta) * (Q[..., 0] > .02) + .004 * np.sin(z * 34 + 3 * P[..., 0])
    V, F = sculpt(f, (-1., -.75, .42), (1., .75, 2.02), voxel, 3); Q = absx(V); L = V[:, 0] >= 0; w = torso_w(V[:, 2]); s, d = seg_param(Q, [SH, EL, WR]); arm = step(-.12, .10, s) * step(.33, .25, d) * (Q[:, 2] > 1.30); s, d = seg_param(Q, [HJ, KN, AN]); leg = step(-.06, .15, s) * step(.02, .12, Q[:, 0]) * (Q[:, 2] < 1.08)
    w = {b: v * (1 - arm) * (1 - leg) for b, v in w.items()}
    for g, m in (('L', L), ('R', ~L)): w['uparm.' + g] = arm * m; w['thigh.' + g] = leg * (1 - arm) * m
    # five pattern pieces, each with its own cloth coordinates, meeting in seams like sewn sleeves
    def tube_uv(P, a, b, r): ax = norm(b - a); n = norm(np.cross(ax, vec(0, 1, 0))); m = np.cross(ax, n); q = absx(P) - a; return np.stack([np.arctan2(q @ n, q @ m) * r, q @ ax, 0 * q[:, 0]], 1)
    fa, fl, fs = arm[F].mean(1) > .5, leg[F].mean(1) > .5, V[F][:, :, 0].mean(1) >= 0; piece = np.where(fa, 1 + fs, np.where(fl, 3 + fs, 0))
    for k in range(5):
        G = F[piece == k]; u = np.unique(G); re = np.zeros(len(V), int); re[u] = np.arange(len(u)); P = V[u]; uv = np.stack([np.arctan2(P[:, 0], -P[:, 1]) * .5, P[:, 2], 0 * P[:, 0]], 1) if k == 0 else tube_uv(P, SH, EL, .19) if k < 3 else tube_uv(P, HJ, KN, .25); bag.add('indigo', P, re[G], {b: v[u] for b, v in w.items()}, cu=uv)


def collar(bag):
    """Crossed kimono collar: cream inside, indigo outside."""
    for key, off, zz in (('cream', 0., .022), ('indigo', .018, -.022)):
        c = [(-.150, -.418, 1.60), (-.05, -.412, 1.70), (.10, -.385, 1.80), (.255, -.25, 1.885), (.335, -.02, 1.925), (.26, .24, 1.955), (0, .365, 1.965), (-.26, .24, 1.955), (-.335, -.02, 1.925), (-.255, -.25, 1.885), (-.10, -.395, 1.80), (.05, -.428, 1.70), (.150, -.436, 1.60)]; P = catmull(c, 70); ax = vec(0, 0, 0); r = P * [1, 1, 0]; r /= np.linalg.norm(r, axis=1, keepdims=True); P = P + r * off + [0, 0, zz]
        T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = r + vec(0, 0, .25); N -= T * (N * T).sum(1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True); X = np.cross(T, N); V, F, uv = cloth_strip(P, X, N, np.full(70, .066), .020, 7, lambda s, t: -.012 * t ** 2); bag.add(key, V, F, 'chest', cu=uv)


def obi(bag):
    """Sash wound twice round the waist, knotted over his right hip, two free ends on the sash chains."""
    az = np.linspace(-np.pi, np.pi, 96, endpoint=False); k = 22; a = np.linspace(np.pi, 3 * np.pi, k, endpoint=False); prof = []
    for q in a: prof.append((.040 + .026 * math.cos(q), 1.040 + .066 * math.sin(q)))
    wob = lambda az, i: .0035 * np.sin(az * 5 + i * .9) + .0025 * np.sin(az * 11 + i * 1.7)
    P = np.stack([body_pt(az, z + .010 * np.sin(az + 1.) + wob(az, i) * 1.2, o + (.0075 * abs(math.sin(a[i] * 3))) * (o > .04) + wob(az, i)) for i, (o, z) in enumerate(prof)], 1); P = np.concatenate([P, P[:1]]); V, F = ring_shell(P, False); uv = np.stack([np.tile(a, len(P)) * .05, np.repeat(np.append(az, np.pi), k) * (190 * .0165 / (2 * np.pi)), 0 * V[:, 0]], 1); bag.add('cream', V, F, {'hips': np.full(len(V), .8), 'spine': np.full(len(V), .2)}, cu=uv)
    c = body_pt(math.radians(-50), 1.035, .085)
    def kn(P):
        d = C.sd_ellipsoid(P, c, (.066, .050, .058))
        for sx, sz, r in ((1, .5, .04), (-1, -.4, .036), (.2, -1, .034)): d = smin(d, C.sd_capsule(P, c + vec(-.02 * sx, 0, 0), c + vec(.055 * sx, -.028, .050 * sz), r * .9, r), .012)
        return d + .0035 * np.sin((P[..., 0] * .6 + P[..., 2]) * 95)
    V, F = sculpt(kn, c - .16, c + .16, .0125, 2); bag.add('cream', V, F, {'hips': np.full(len(V), .85), 'spine': np.full(len(V), .15)}, cu=V)
    for ch, w0, w1 in (('sashA', .050, .078), ('sashB', .044, .066)): hanging(bag, 'cream', ch, w0, w1, .05, frayed=False, ext=.02)


def chain_info(ch): c = S.CH[ch]; return vec(*c['root']), norm(c['dir']), c['n'], c['seg'], REST[ch + '.0'][:3, 0], REST[ch + '.0'][:3, 2]


def hanging(bag, key, ch, w0, w1, bulge, frayed=True, ext=.03, seed=3, rows=None):
    """Free cloth end skinned along a ribbon chain: gathered at the knot, opening out, cut on a slant, threads coming loose."""
    p, d, n, seg, X, N = chain_info(ch); L = n * seg + ext; rows = rows or int(L / .034); s = np.linspace(-.10 if frayed else -.045, L, rows); P = p + d * s[:, None]; w = lerp(w0 * .62, w0, step(-.03, .16, s)); w = lerp(w, w1, step(.05, L * .75, s)); w *= 1 - .10 * step(L * .86, L, s); cols = 11
    def rip(sv, t): sv = sv - .045; g = step(.42, .0, sv); return g * .020 * np.cos(t * 7.) + bulge * .32 * (t ** 2 - .4) * (1 - .5 * g) + .0085 * np.sin(sv * 9.5 + t * 1.6 + seed) * step(.05, .4, sv) + .0035 * np.sin(sv * 27 + t * 4 + seed * 2)
    V, F, uv = cloth_strip(P, np.tile(X, (rows, 1)), np.tile(N, (rows, 1)), w, .0105, cols, rip); lc = (V - p) @ d; la = (V - p) @ X; slant = .55 * la * step(L * .80, L, lc); V = V + d * slant[:, None]; uv[:, 1] += slant
    def wts(V):
        sv = np.clip((V - p) @ d, 0, n * seg - 1e-6) / seg - .5; W = {}
        for i in range(n):
            t = np.clip(1 - np.abs(sv - i), 0, 1)
            if i == 0: t = np.where(sv < 0, 1, t)
            if i == n - 1: t = np.where(sv > n - 1, 1, t)
            W[f'{ch}.{i}'] = t
        root = step(.06, -.03, (V - p) @ d); par = S.CH[ch]['parent']; W = {b: v * (1 - root) for b, v in W.items()}; W[par] = root; return W
    bag.add(key, V, F, wts(V), cu=uv, thin=1.)
    if frayed:
        rng = np.random.default_rng(seed); e = p + d * L
        for i in range(17):
            t = -1 + 2 * (i + .5 + rng.uniform(-.25, .25)) / 17; a = e + X * (t * w[-1]) + d * (.55 * t * w[-1] - .006) + N * float(rip(np.array(L + .045), np.array(t))); l = rng.uniform(.022, .070); q = np.linspace(0, 1, 5)[:, None]; c = rng.normal(0, .016, 3); th = a + d * l * q + (X * c[0] + N * c[1]) * q ** 2 + N * c[2] * .5 * np.sin(q * 5); V, F, uv = C.tube(th, np.linspace(.0036, .0022, 5), 5); bag.add(key, V, F, wts(V), cu=np.stack([uv[:, 0], uv[:, 1], 0 * uv[:, 0]], 1), thin=1.)


def shin_wraps(bag, side):
    """Kyahan: cream cloth wound up the shin with overlapping turns, tied with vermilion cord."""
    rows, cols = 58, 28; ax = norm(AN - KN); n = REST['shin.L'][:3, 2]; b = np.cross(ax, n); L = np.linalg.norm(AN - KN); t = np.linspace(.15, .885, rows); a = np.linspace(0, 2 * np.pi, cols, endpoint=False); bk = vec(-.35, 1, 0); a0 = math.atan2(b @ bk, n @ bk); D = n * np.cos(a + a0)[:, None] + b * np.sin(a + a0)[:, None]
    O = (KN + ax * (t[:, None] * L))[:, None] + 0 * D[None]; H_ = ray_exit(leg_field, O.reshape(-1, 3), np.broadcast_to(D, O.shape).reshape(-1, 3), .3, 80).reshape(rows, cols, 3); H_ = (np.roll(H_, 1, 1) + 2 * H_ + np.roll(H_, -1, 1)) / 4; turn = (t[:, None] - .15) / .735 * 5.6 + a[None] / (2 * np.pi); fr = turn - np.floor(turn); step_ = .0105 * np.where(fr < .90, fr / .90, (1 - fr) / .10); hem = np.exp(-((t - .16) / .02) ** 2)[:, None] * .006
    G = H_ + D[None] * (.014 + step_ + hem + .0022 * np.sin(a * 3 + t[:, None] * 40))[..., None]; Gi = H_ - D[None] * .004; P = np.concatenate([Gi[:1], G, Gi[-1:]]); P = np.concatenate([P, P[:, :1]], 1); c1 = cols + 1; a1 = np.append(a, 2 * np.pi); F = grid_faces(rows + 2, c1, closed=False); V = P.reshape(-1, 3); F = orient(V, F, lambda p: p - KN - ax * ((p - KN) @ ax)); tt = np.concatenate([t[:1], t, t[-1:]]); uv = np.stack([np.tile(a1, rows + 2) * (38 * .0165 / (2 * np.pi)), np.repeat(tt * L, c1) + np.tile(a1, rows + 2) * (4 * .0165 / (2 * np.pi)), 0 * V[:, 0]], 1); W = leg_weights(V)
    def put(key, V, F, W, **k): bag.add(key, V if side > 0 else V * [-1, 1, 1], F if side > 0 else [f[::-1] for f in F], W if side > 0 else mirror_w(W), **k)
    put('cream', V, F, W, cu=uv)
    for t0 in (.185, .215, .80, .83):
        i = int(np.argmin(np.abs(t - t0))); loop = G[i] + D * .006 + ax * (.006 * np.sin(a + t0 * 60))[:, None]; V, F, uv = ribbon(np.vstack([loop, loop[:1]]), .0125, .75, 6); put('cord', V, F, leg_weights(V), cu=uv)


# ---- headband ---------------------------------------------------------------------------------------------------------------
BAND_Z, BAND_K, BAND_W = 3.040, -.500, .185                                       # plane z = BAND_Z + BAND_K y: over both brows, down to the root of the tails


def hull2(P):
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    def half(P):
        h = []
        for p in P:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0: h.pop()
            h.append(p)
        return h
    return np.array(half(P)[:-1] + half(P[::-1])[:-1])


def band_sheet(fn, t, n=240, c=.10):
    """Taut cloth: the centre line is the convex hull of a tilted section of the head; the other rows lie flat on the skin and bridge the hollows.
    Returns points (rows, n, 3), across X, outward N."""
    ey = norm(vec(0, 1, BAND_K)); o = vec(0, c, BAND_Z + BAND_K * c); ph = np.linspace(-np.pi, np.pi, n, endpoint=False); D = np.sin(ph)[:, None] * vec(1, 0, 0) - np.cos(ph)[:, None] * ey
    r = np.zeros(n); done = np.zeros(n, bool); T = np.linspace(1.7, .2, 260); prev = fn(o + D * T[0])
    for t0, t1 in zip(T[:-1], T[1:]): d = fn(o + D * t1); h = (~done) & (d < 0); r[h] = t1 + (t0 - t1) * (d[h] / (d[h] - prev[h])); done |= h; prev = d
    H = hull2(np.stack([np.sin(ph) * r, -np.cos(ph) * r], 1)); a, b = H, np.roll(H, -1, 0); e = b - a; R_ = r.copy()
    for i in range(n):
        d = vec(math.sin(ph[i]), -math.cos(ph[i])); den = d[0] * e[:, 1] - d[1] * e[:, 0]; den = np.where(np.abs(den) < 1e-9, 1e-9, den); tt = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den; uu = (a[:, 0] * d[1] - a[:, 1] * d[0]) / den; ok = (tt > 0) & (uu > -1e-6) & (uu < 1 + 1e-6); R_[i] = tt[ok].max() if ok.any() else r[i]
    ro = lambda x: (np.roll(x, 1, 0) + 2 * x + np.roll(x, -1, 0)) / 4
    for _ in range(3): R_ = np.maximum(R_, ro(R_))
    P0 = o + D * R_[:, None]; br = (R_ - r > .006).astype(float); N = grad(fn, P0); N /= np.linalg.norm(N, axis=1, keepdims=True); free = br > 0
    N[free] = 0
    for _ in range(1500): N[free] = ((np.roll(N, 1, 0) + np.roll(N, -1, 0)) / 2)[free]
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    for _ in range(12): N = ro(N); br = ro(br)
    Tn = np.roll(P0, -1, 0) - np.roll(P0, 1, 0); Tn /= np.linalg.norm(Tn, axis=1, keepdims=True); N -= Tn * (N * Tn).sum(1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True); X = np.cross(N, Tn); X *= np.sign(X[:, 2:].mean()); g = 1 - .45 * step(2.62, 3.12, np.abs(ph)); rows = []
    for q in t:
        p = P0 + X * (q * g * BAND_W / 2)[:, None]
        for _ in range(5): d = fn(p); G = (grad(fn, p) * N).sum(1); mv = -d / np.maximum(G, .35); p = p + N * np.where(mv > 0, mv, np.maximum(mv, -.05) * np.clip(1 - 1.6 * br, 0, 1))[:, None]
        rows.append(p)
    return np.array(rows), X, N


def hachimaki(bag, fn):
    n = 200; t = np.linspace(-1, 1, 9); P, X, N = band_sheet(fn, t, n); ph = np.linspace(-np.pi, np.pi, n, endpoint=False); T = t[:, None]; g = step(2.45, 3.10, np.abs(ph))
    fold = .0040 * np.sin(T * 5 + 1.3 * np.sin(ph * 2)) + .0030 * np.sin(ph * 17 + T * 6) * step(1.4, 2.6, np.abs(ph)) + .0035 * np.exp(-((np.abs(T) - .93) / .10) ** 2) + g * .011 * (np.cos(T * 8.5) + .6)
    P = P + N[None] * (.013 + fold)[..., None]; inn = P - N[None] * .013; e0, e1 = (P[0] + inn[0]) / 2 - X * .005, (P[-1] + inn[-1]) / 2 + X * .005; sec = np.transpose(np.concatenate([e0[None], P, e1[None], inn[::-1]]), (1, 0, 2)); V, F = ring_shell(sec, True); k = sec.shape[1]
    f = F[6]; q = V[list(f)]; F = F if np.cross(q[2] - q[0], q[3] - q[1]) @ N[0] > 0 else [x[::-1] for x in F]; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[4], axis=0), axis=1))]); tv = np.concatenate([[-1.], t, [1.], t[::-1]]) * BAND_W / 2
    bag.add('red', V, F, 'head', cu=np.stack([np.tile(tv, n), np.repeat(s, k), 0 * V[:, 0]], 1), thin=.25); return P, X, N


def head_knot(bag, c, N):
    """The knot sits where the band's ends meet, on the back of the head: two folded bights pulled through a tight collar of cloth."""
    X = vec(1, 0, 0); U = norm(np.cross(N, X)); U = U * np.sign(U[2]); at = lambda x, u, n: c + X * x + U * u + N * n
    def f(P):
        P = np.asarray(P); q = P - c.astype(np.float32); x, u, h = q @ X.astype(np.float32), q @ U.astype(np.float32), q @ N.astype(np.float32)
        d = C.sd_ellipsoid(np.stack([x, h - .040, u], -1), (0, 0, 0), (.062, .052, .074)) + .0045 * np.sin(x * 105 + 1.5 * np.sin(u * 30))                      # the collar, creased along its length
        for g, rx in ((1, .105), (-1, .095)):
            w = np.stack([x * g - rx * .92, h - .022, u - .006 * g], -1); b = C.sd_ellipsoid(w, (0, 0, 0), (rx, .036, .062)); b = b + .0055 * np.sin(u * 88 + g) * step(.02, .06, x * g); d = smin(d, b, .007)
        return d
    V, F = sculpt(f, c - .30, c + .30, .0125, 2, 1); q = V - c; bag.add('red', V, F, 'head', cu=np.stack([q @ U, q @ X, 0 * V[:, 0]], 1))


def band_mon(bag, P, X, N):
    """A slice of narutomaki as his crest, stitched to the front of the headband."""
    n = P.shape[1]; c = P[4, n // 2]; e = N[n // 2]; up = X[n // 2]; lat = np.cross(up, e); r = .122; rim, sp = spiral_mon(r, 2.2, 72); f = lambda q, o: c + lat * q[:, :1] + up * q[:, 1:] + e * np.asarray(o, float).reshape(-1, 1)
    k = len(rim); V = np.concatenate([f(rim * .0, .040)[:1]] + [f(rim * a, o) for a, o in ((.30, .040), (.60, .040), (.82, .0395), (.92, .037), (.975, .030), (1., .020), (.985, .006), (.93, .000))]); F = [(0, 1 + (i + 1) % k, 1 + i) for i in range(k)] + [(1 + j * k + i, 1 + j * k + (i + 1) % k, 1 + (j + 1) * k + (i + 1) % k, 1 + (j + 1) * k + i) for j in range(7) for i in range(k)]; F = orient(V, F, lambda p: e + (p - c) * .8); bag.add('mon', V, F, 'head', cu=V)
    V, F, uv = ribbon(f(sp, .0405), np.interp(np.linspace(0, 1, 72), [0, .08, .9, 1], [.010, .0175, .0175, .008]), .40, 8, up=e); bag.add('monred', V, F, 'head', cu=np.stack([uv[:, 0], uv[:, 1], 0 * uv[:, 0]], 1))


# ---- mouth furniture, tear lines -----------------------------------------------------------------------------------------------
def tongue(bag):
    """Broad, plump, lying in the lower jaw, tip behind the lip. A warped ellipsoid, weighted like the floor of the mouth under it."""
    rows, cols = 18, 44; th = np.linspace(.03, np.pi - .03, rows); ph = np.linspace(0, 2 * np.pi, cols, endpoint=False); X, Y, Z = np.outer(np.sin(th), np.cos(ph)).ravel(), np.outer(np.sin(th), np.sin(ph)).ravel(), np.repeat(np.cos(th), cols); f = np.clip(-Y, 0, 1)
    V = np.stack([.43 * X * (1 - .20 * f ** 2), -.43 + .425 * Y, 2.200 + .080 * np.sign(Z) * np.abs(Z) ** .85 * (1 - .30 * f) + .050 * f ** 1.6], 1); V[:, 2] -= .020 * gauss(V[:, 0], .050) * step(.1, .8, Z) * step(-.86, -.62, V[:, 1]); F = [tuple(q) for q in grid_faces(rows, cols)] + [tuple(range(cols)), tuple(range((rows - 1) * cols, rows * cols))]; F = orient(V, F, lambda q: q - vec(0, -.43, 2.2))
    t = np.abs(np.arctan2(V[:, 0], -(V[:, 1] - Y0))) / PHIC; sr = 1 - np.linalg.norm(V[:, :2] - [0, -.16], axis=1) / .84; row = np.interp(sr, [.11, .16, .24, .36, .50, .64, .78, .88], [7, 6, 5, 4, 3, 2, 1, 0]); j = lerp(1., .50, step(6.6, 1.6, row)) * (.30 + .70 * np.clip(1 - np.clip(t, 0, 1) ** 2.4, 0, 1) ** .62) * step(.12, -.10, V[:, 1]); bag.add('tongue', V, F, {'jaw': j, 'head': 1 - j}, deep=step(-.45, .05, V[:, 1]))


def dew(bag, fn, HV, HW, count=36, seed=5):
    """Condensation: he lives next to a steaming bowl. A few flattened beads of water that ride on the skin of the head."""
    rng = np.random.default_rng(seed); P = []; nz = norm(vec(0, -BAND_K, 1)); rows, cols = 5, 12
    while len(P) < count:
        d = rng.normal(size=3); d[2] = abs(d[2]) * .8 - .12; d /= np.linalg.norm(d); p = project(fn, ray_exit(fn, vec(0, .05, 2.55), d[None], 1.8, 150), 3)[0]; q = absx(p); g = math.degrees(math.acos(np.clip(norm(q - EYE) @ SOCK_AX, -1, 1))); r = .007 + .021 * rng.random() ** 2.4
        if g < 74 or p[2] < 2.30 or p[2] > 3.12 or np.linalg.norm(q - NOS_AT) < .14 or abs((p - vec(0, 0, BAND_Z)) @ nz) < BAND_W * .5 + .03 or (abs(p[0]) < .34 and p[1] < -.4) or np.linalg.norm(q - fn.corner) < .24 or any(np.linalg.norm(p - o[0]) < .05 + r + o[1] for o in P): continue
        P.append((p, r))
    for p, r in P:
        n = grad(fn, p[None])[0]; n /= np.linalg.norm(n); dn = -vec(0, 0, 1) + n * n[2]; sl = np.linalg.norm(dn); t = dn / (sl + 1e-9); b = np.cross(n, t); a = np.linspace(0, 2 * np.pi, cols, endpoint=False); th = np.linspace(.06, 1.32, rows); run = 1 + .55 * sl * np.clip(r / .02, 0, 1.4) * (np.cos(a) < 0)              # heavier beads trail a little uphill
        V = p + (np.sin(th)[:, None, None] * (np.cos(a) * run)[None, :, None] * t + np.sin(th)[:, None, None] * np.sin(a)[None, :, None] * b) * r + ((np.cos(th) - .28) * .72 * r)[:, None, None] * n; V = V.reshape(-1, 3); F = [tuple(f) for f in grid_faces(rows, cols)] + [tuple(range(cols))]; F = orient(V, F, lambda x: (x - p) + n * r * .4)
        i = int(np.argmin(((HV - p) ** 2).sum(1))); bag.add('dew', V, F, {k: np.full(len(V), float(w[i])) for k, w in HW.items() if w[i] > .004})


def tear_lines(bag):
    """A bead of moisture along both lid margins: the crisp little highlight that makes an eye look alive."""
    Re = R.rz(EYAW); u = np.linspace(math.radians(24), math.radians(156), 60); x, su = np.cos(u), np.sin(u)
    for up, bone, r in ((True, 'lidU.', R_LU - .0065), (False, 'lidL.', R_LL - .0010)):
        th = np.arcsin(np.clip((rim_upper(x) if up else rim_lower(x)) / su, -.985, .985)) + math.radians(1.5 if up else .2); D = np.stack([x, -su * np.cos(th), su * np.sin(th)], 1); P = D * r @ Re.T + EYE; V, F, _ = C.tube(P, .0085 * np.sin(np.linspace(0, np.pi, 60)) ** .35 + 1e-4, 8, caps=False)
        k = lid_hold(V, up); bag.add('tear', V, F, {bone + 'L': 1 - k, 'head': k}); bag.add('tear', V * [-1, 1, 1], [f[::-1] for f in F], {bone + 'R': 1 - k, 'head': k})


# ======================================================================================================================
#  sword and scabbard
# ======================================================================================================================
SORI = .115                                                                  # how far the tip leans back
def sori(u): return -SORI * np.asarray(u, float) ** 2


def multi(name, coll, parts, mats):
    """One object, several materials. parts = [(V, F, material key, attrs)]."""
    Vs, Fs, mi, o = [], [], [], 0; keys = list(dict.fromkeys(p[2] for p in parts)); an = sorted({k for p in parts for k in p[3]}); at = {k: [] for k in an}
    for V, F, k, a in parts:
        n = len(V); Vs.append(np.asarray(V, float)); Fs += [tuple(int(i) + o for i in f) for f in F]; mi += [keys.index(k)] * len(F); o += n
        for q in an: v = a.get(q, 0.); at[q].append(np.asarray(v, float) if np.ndim(v) else np.full((n, 3) if q in ('cu', 'rest') else n, float(v)))
    ob = C.mesh_obj(name, np.concatenate(Vs), Fs, coll, attrs={k: np.concatenate(v) for k, v in at.items()}); [ob.data.materials.append(mats[k]) for k in keys]; ob.data.polygons.foreach_set('material_index', np.array(mi, np.int32)); return ob


def katana_parts():
    h, BL = R.SWORD['half'], R.SWORD['blade']; parts = []; n = 90; u = np.linspace(0, 1, n) ** .9; z = h + .02 + u * (BL - .02); kis = step(.925, 1., u); w = lerp(.118, .088, u); xs = sori(u) - w * .5; xe = sori(u) + w * .5 - w * kis ** 1.6 * .97; th = lerp(.0135, .0100, u) * (1 - .55 * kis); sh = lerp(xs, xe, .34)
    ring = [(xe, 0 * z, 1.), (lerp(xe, sh, .30), .30 * th, .72), (lerp(xe, sh, .62), .66 * th, .40), (sh, th, .02), (lerp(sh, xs, .8), .78 * th, .0), (xs, 0 * z, 0.), (lerp(sh, xs, .8), -.78 * th, .0), (sh, -th, .02), (lerp(xe, sh, .62), -.66 * th, .40), (lerp(xe, sh, .30), -.30 * th, .72)]
    # every facet gets its own vertices so that the ridge line stays crisp
    V, F, E, UV = [], [], [], []; k = len(ring)
    for i in range(k):
        a, b = ring[i], ring[(i + 1) % k]; o = len(V) * 2 * n
        V.append(np.stack([np.stack([a[0], a[1], z], 1), np.stack([b[0], b[1], z], 1)], 1).reshape(-1, 3)); E.append(np.tile([a[2], b[2]], n)); UV.append(np.stack([np.tile([a[2], b[2]], n), np.repeat(u, 2), np.zeros(2 * n)], 1)); F += [(o + 2 * j, o + 2 * j + 1, o + 2 * j + 3, o + 2 * j + 2) for j in range(n - 1)]
    parts.append((np.concatenate(V), F, 'steel', dict(cu=np.concatenate(UV))))
    # habaki, tsuba, washers
    def lobes(r, amp, n=96, k=4): a = np.linspace(0, 2 * np.pi, n, endpoint=False); q = r * (1 - amp * np.abs(np.cos(k * a / 2)) ** 6); return np.stack([q * np.cos(a), q * np.sin(a)], 1)
    def disc(out, prof, key, **a): m = len(out); V = np.concatenate([np.column_stack([out * f, np.full(m, z)]) for f, z in prof]); F = grid_faces(len(prof), m); parts.append((V, orient(V, F, lambda p: vec(p[0], p[1], 0) * 3 + vec(0, 0, (p[2] - h) * 60)), key, a))
    ov = lambda rx, ry, n=48: np.stack([rx * np.cos(np.linspace(0, 2 * np.pi, n, endpoint=False)), ry * np.sin(np.linspace(0, 2 * np.pi, n, endpoint=False))], 1)
    disc(ov(.066, .022) - [0, 0], [(.2, h + .016), (.96, h + .016), (1.03, h + .024), (1.0, h + .095), (.93, h + .100), (.2, h + .100)], 'gold'); G = lobes(.190, .085)
    disc(G, [(.2, h - .014), (.93, h - .014), (.99, h - .010), (1., h - .003), (1., h + .003), (.99, h + .010), (.93, h + .014), (.2, h + .014)], 'iron'); V, F, _ = C.tube(np.column_stack([np.vstack([G, G[:1]]) * 1.0, np.full(97, h)]), .0135, 8, caps=False); parts.append((V, F, 'gold', {}))
    for sg in (1, -1): V, F, _ = C.tube(np.column_stack([np.vstack([ov(.10, .10)[:40]]) * .0 + spiral_mon(.055, 1.9, 40)[1] + [0, sg * .115], np.full(40, h + .0145)]), .0045, 5); parts.append((V, F, 'gold', {}))
    for zc in (h - .020, h + .018): disc(ov(.078, .060), [(.2, zc - .004), (1., zc - .004), (1., zc + .004), (.2, zc + .004)], 'gold')
    # handle: ray skin, silk wrap crossing over and under, collar and pommel
    rx, ry = .0475, .0385; zz = np.linspace(-h + .02, h - .026, 40); V, F, uv = C.tube(np.column_stack([0 * zz, 0 * zz, zz]), np.tile([rx, ry], (40, 1)), 28, up=(1, 0, 0)); parts.append((V, F, 'ray', dict(cu=np.column_stack([uv, 0 * uv[:, 0]]))))
    turns, z0, z1 = 5.0, -h + .055, h - .055; q = np.linspace(0, 1, 160)
    for sg in (1, -1):
        a = sg * 2 * np.pi * turns * q + math.pi / 2; lift = .0055 + .0045 * np.sin(2 * a) * sg; c = np.column_stack([(rx + lift) * np.cos(a), (ry + lift) * np.sin(a), lerp(z0, z1, q)]); V, F, uv = C.tube(c, np.tile([.0060, .0205], (160, 1)), 6, up=(0, 1, 0)); T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.column_stack([np.cos(a) / rx, np.sin(a) / ry, 0 * a]); N -= T * (N * T).sum(1, keepdims=True); N /= np.linalg.norm(N, axis=1, keepdims=True); B = np.cross(T, N)
        b = np.linspace(0, 2 * np.pi, 6, endpoint=False); V = (c[:, None] + N[:, None] * (np.cos(b) * .0062)[None, :, None] + B[:, None] * (np.sin(b) * .0215)[None, :, None]).reshape(-1, 3); F = grid_faces(160, 6); F = [tuple(f) for f in F]; parts.append((V, F, 'wrap', dict(cu=np.column_stack([np.tile(np.sin(b) * .0215, 160), np.repeat(np.linspace(0, 1, 160) * np.linalg.norm(np.diff(c, axis=0), axis=1).sum(), 6), np.zeros(160 * 6)]))))
    disc(ov(.058, .049), [(.2, h - .070), (.97, h - .070), (1., h - .064), (1., h - .030), (.97, h - .024), (.2, h - .024)], 'gold'); disc(ov(.060, .051), [(.0, -h - .012), (.55, -h - .010), (.88, -h - .002), (1., -h + .014), (1.02, -h + .040), (.98, -h + .066), (.2, -h + .066)], 'gold')
    return parts


def saya_parts():
    """Scabbard in its own frame (origin at the mouth, +Z down its length, +X = edge side), then placed by the rest matrix."""
    Y = REST['saya']; L = 2.50; n = 44; z = np.linspace(0, L, n); u = (z + .05) / R.SWORD['blade']; k = 24; a = np.linspace(0, 2 * np.pi, k, endpoint=False); parts = []
    c = np.column_stack([sori(u), 0 * z, z]); r1 = lerp(.078, .066, z / L) * (1 - .10 * step(.94, 1., z / L)); r2 = lerp(.050, .044, z / L) * (1 - .10 * step(.94, 1., z / L)); T = np.gradient(c, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); Nx = np.column_stack([T[:, 2], 0 * z, -T[:, 0]])
    def sw(c, r1, r2, Nx, cap=True):
        m = len(c); V = (c[:, None] + Nx[:, None] * (np.cos(a)[None] * r1[:, None])[..., None] + vec(0, 1, 0) * (np.sin(a)[None] * r2[:, None])[..., None]).reshape(-1, 3); F = [tuple(f) for f in grid_faces(m, k)]
        if cap: F += [tuple(range(k - 1, -1, -1)), tuple(range((m - 1) * k, m * k))]
        return V, F
    V, F = sw(c, r1, r2, Nx); parts.append((V, F, 'lacquer', dict(edge=0.)))
    def collar_(z0, z1, g, key):
        zz = np.linspace(z0, z1, 7); q = np.array([.96, 1.03, 1.05, 1.05, 1.05, 1.03, .96]); uu = (zz + .05) / R.SWORD['blade']; cc = np.column_stack([sori(uu), 0 * zz, zz]); V, F = sw(cc, np.interp(zz, z, r1) * q + g, np.interp(zz, z, r2) * q + g, np.tile([1., 0, 0], (7, 1))); parts.append((V, F, key, dict(edge=0.)))
    collar_(-.012, .055, .004, 'gold'); collar_(L - .10, L + .012, .004, 'gold'); collar_(.36, .385, .004, 'gold')
    # cord wound under the mouth, with a flat knot
    q = np.linspace(0, 1, 150); aa = q * 7 * 2 * np.pi; zz = .20 + q * .125; uu = (zz + .05) / R.SWORD['blade']; P = np.column_stack([sori(uu) + (np.interp(zz, z, r1) + .009) * np.cos(aa), (np.interp(zz, z, r2) + .009) * np.sin(aa), zz]); V, F, uv = C.tube(P, .0125, 6); parts.append((V, F, 'cord', dict(cu=np.column_stack([uv, 0 * uv[:, 0]]))))
    out = []
    for V, F, key, at in parts: V = V @ Y[:3, :3].T + Y[:3, 3]; out.append((V, F, key, at))
    return out


# ---- costume materials -----------------------------------------------------------------------------------------------------------
def weave(m, pitch):
    """Plain weave in cloth coordinates (cm): height and a per-thread random value."""
    c = m.node('SeparateXYZ', Vector=m.attr('cu')['Vector']); M_ = m.math; U, V = M_('DIVIDE', c['X'], pitch), M_('DIVIDE', c['Y'], pitch); a, b = M_('FRACT', U), M_('FRACT', V); par = M_('MODULO', M_('ABSOLUTE', M_('ADD', M_('FLOOR', U), M_('FLOOR', V))), 2.)
    sa, sb = M_('SINE', M_('MULTIPLY', a, math.pi)), M_('SINE', M_('MULTIPLY', b, math.pi)); w1 = M_('MULTIPLY', sa, M_('MULTIPLY_ADD', sb, .5, .5)); w2 = M_('MULTIPLY', sb, M_('MULTIPLY_ADD', sa, .5, .5)); h = M_('ADD', M_('MULTIPLY', w1, M_('SUBTRACT', 1., par)), M_('MULTIPLY', w2, par))
    tu, tv = m.node('TexWhiteNoise', dict(noise_dimensions='1D'), W=M_('FLOOR', U))['Value'], m.node('TexWhiteNoise', dict(noise_dimensions='1D'), W=M_('ADD', M_('FLOOR', V), 71.3))['Value']; return h, M_('ADD', M_('MULTIPLY', tu, M_('SUBTRACT', 1., par)), M_('MULTIPLY', tv, par))


def cloth_mat(name, c0, c1, pitch=.0145, thin=0., sheen=.35, rough=.85, depth=.0036, thread=.16):
    m = C.Mat(name); h, rnd = weave(m, pitch); near = m.maprange(m.node('CameraData')['View Distance'], 11., 30., 1., .12); P = m.attr('rest')['Vector']; big = m.node('TexNoise', Vector=P, Scale=5., Detail=4.)['Factor']; col = m.mix(m.maprange(big, .3, .7, 0, 1, True), c0, c1); col = m.mix(m.math('MULTIPLY', rnd, thread), col, m.mix(.5, col, (1, .9, .8)), 'MIX'); col = m.mix(m.math('MULTIPLY', near, m.maprange(h, .50, .08, 0, .50, True)), col, m.mix(.80, col, (0, 0, 0)))
    nb = m.bump(h, m.math('MULTIPLY', near, .8), depth); nb = m.bump(m.node('TexNoise', Vector=P, Scale=11., Detail=3.)['Factor'], .25, .012, nb)
    b = m.bsdf(connect=False, **{'Base Color': col, 'Roughness': rough, 'Specular IOR Level': .25, 'Sheen Weight': sheen, 'Sheen Roughness': .45, 'Sheen Tint': m.mix(.5, col, (1, 1, 1)), 'Normal': nb})
    if thin: tr = m.node('BsdfTranslucent', Color=m.mix(.35, col, c1), Normal=nb)['BSDF']; b = m.mixshader(m.math('MULTIPLY', m.attr('thin')['Factor'], thin), b, tr)
    m.surface(b); m.mat.diffuse_color = (*c1, 1); return m.mat


def cord_mat(name, c0, c1, k=175.):
    """Braided silk: a herringbone of strands, u round the cord, v along it (cm)."""
    m = C.Mat(name); c = m.node('SeparateXYZ', Vector=m.attr('cu')['Vector']); M_ = m.math; u = M_('ABSOLUTE', M_('SUBTRACT', M_('FRACT', M_('MULTIPLY', c['X'], 2.)), .5)); ph = M_('ADD', M_('MULTIPLY', c['Y'], k), M_('MULTIPLY', u, 11.)); st = M_('ABSOLUTE', M_('SINE', ph)); col = m.mix(m.maprange(st, .05, .7, 0, 1, True), c0, c1)
    m.bsdf(**{'Base Color': col, 'Roughness': .62, 'Specular IOR Level': .35, 'Sheen Weight': .3, 'Sheen Roughness': .4, 'Normal': m.bump(st, .8, .0035)}); m.mat.diffuse_color = (*c1, 1); return m.mat


def costume_mats():
    M = {}; m = C.Mat('frogA_lacquer'); P = m.attr('rest')['Vector']; e = m.attr('edge')['Factor']; n1 = m.node('TexNoise', Vector=P, Scale=16., Detail=5., Roughness=.7)['Factor']; n2 = m.node('TexNoise', Vector=P, Scale=4., Detail=3.)['Factor']; wear = m.math('MULTIPLY', m.maprange(e, .35, .95, 0, 1, True), m.maprange(n1, .47, .60, 0, 1, True)); spk = m.maprange(m.node('TexNoise', Vector=P, Scale=70., Detail=2.)['Factor'], .70, .76, 0, .5, True)
    col = m.mix(m.maprange(n2, .3, .7, 0, 1), (.0050, .0045, .0055), (.012, .010, .011)); col = m.mix(wear, col, (.135, .030, .010)); scr = m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (9., 9., 95.)), Scale=1., Detail=2.)['Factor']; rough = m.maprange(m.math('ADD', m.math('MULTIPLY', scr, .15), m.math('MULTIPLY', n1, .85)), .35, .65, .14, .27); m.bsdf(**{'Base Color': m.mix(spk, col, (.05, .045, .04)), 'Roughness': m.mix(wear, rough, .5), 'Coat Weight': m.math('SUBTRACT', 1., m.math('MULTIPLY', wear, .7)), 'Coat Roughness': m.maprange(n1, .3, .7, .045, .14), 'Coat IOR': 1.55, 'Coat Normal': m.bump(n2, .10, .02), 'Normal': m.bump(n1, .12, .003)}); m.mat.diffuse_color = (.02, .018, .02, 1); M['lacquer'] = m.mat
    m = C.Mat('frogA_gold'); P = m.attr('rest')['Vector']; n1 = m.node('TexNoise', Vector=P, Scale=22., Detail=4., Roughness=.65)['Factor']; col = m.mix(m.maprange(n1, .35, .70, 0, 1, True), (1., .66, .22), (.62, .33, .08)); m.bsdf(**{'Base Color': col, 'Metallic': 1., 'Roughness': m.maprange(n1, .3, .7, .20, .42), 'Normal': m.bump(n1, .25, .003)}); m.mat.diffuse_color = (.9, .6, .2, 1); M['gold'] = m.mat
    M['cord'] = cord_mat('frogA_cord', (.20, .010, .004), (.72, .060, .018)); M['red'] = cloth_mat('frogA_hachimaki', (.52, .026, .010), (.70, .050, .016), thin=.42); M['cream'] = cloth_mat('frogA_cream', (.62, .50, .32), (.74, .64, .45), pitch=.0165, thin=.2); M['indigo'] = cloth_mat('frogA_indigo', (.012, .020, .070), (.024, .040, .125), pitch=.0125, depth=.0020, thread=.04)
    m = C.Mat('frogA_mon'); m.bsdf(**{'Base Color': (.86, .80, .66), 'Roughness': .55, 'Subsurface Weight': .2, 'Subsurface Scale': .03, 'Normal': m.bump(m.node('TexNoise', Vector=m.attr('rest')['Vector'], Scale=60., Detail=3.)['Factor'], .3, .003)}); M['mon'] = m.mat; M['monred'] = cord_mat('frogA_monred', (.42, .012, .030), (.80, .060, .110), 230.)
    m = C.Mat('frogA_steel'); c = m.node('SeparateXYZ', Vector=m.attr('cu')['Vector']); wv = m.node('TexNoise', dict(noise_dimensions='1D'), W=m.math('MULTIPLY', c['Y'], 8.), Detail=1.)['Factor']; ham = m.maprange(m.math('ADD', c['X'], m.math('MULTIPLY', m.math('SUBTRACT', wv, .5), .45)), .34, .62, 0, 1, True); m.bsdf(**{'Base Color': m.mix(ham, (.46, .49, .54), (.86, .88, .90)), 'Metallic': 1., 'Roughness': m.mix(ham, .10, .27)}); m.mat.diffuse_color = (.8, .82, .85, 1); M['steel'] = m.mat
    m = C.Mat('frogA_iron'); n1 = m.node('TexNoise', Vector=m.coord('Object'), Scale=30., Detail=4.)['Factor']; m.bsdf(**{'Base Color': (.030, .026, .025), 'Metallic': .8, 'Roughness': m.maprange(n1, .3, .7, .30, .55), 'Normal': m.bump(n1, .4, .004)}); M['iron'] = m.mat
    m = C.Mat('frogA_ray'); v = m.node('TexVoronoi', Vector=m.coord('Object'), Scale=95.)['Distance']; m.bsdf(**{'Base Color': m.mix(m.maprange(v, .2, .6, 0, 1), (.80, .74, .60), (.34, .28, .20)), 'Roughness': .38, 'Normal': m.bump(m.math('SUBTRACT', 1., v), .7, .004)}); M['ray'] = m.mat
    M['wrap'] = cloth_mat('frogA_wrap', (.010, .009, .014), (.024, .021, .030), pitch=.0070, sheen=.5, rough=.6, depth=.002); M['tear'] = cornea_mat('frogA_tear', 1.33, True); M['dew'] = cornea_mat('frogA_dew', 1.33, True); return M


# ======================================================================================================================
#  assembly
# ======================================================================================================================
def both(V, F): return [(V, [tuple(f) for f in F], 1), (V * [-1, 1, 1], [tuple(f)[::-1] for f in F], -1)]


def build(save=True, only=None):
    C.reset(); co = C.coll('FROG_A'); arm = R.FrogRig.make_armature(S, co); arm['solver'] = json.dumps(dict(skel=SKEL or None, chains=None, hinges=None)); bag = Bag(); H = head_mesh(); fn = H['fn']; V = H['V']; n = len(V); im = H['mouth']
    # head
    m = H['tag'] == 1; wet = np.zeros(n); wet[m] = im['kind']; deep = np.zeros(n); r = H['row']; deep[m] = step(9.5, 3., r[m]); dark = np.zeros(n); dark[m] = np.interp(r[m], [im['m0'] - 6, im['m0'] - 4, im['m0'] - 1, im['m0'] + 2], [1., 1., .55, 0.]) * (1 - .4 * wet[m]); k = H['tag'] > 1; dark[k] = np.interp(H['n_sock'] - r[k], [4, 6, 9], [0, .35, 1.]); k = H['tag'] > 3; dark[k] = np.interp(H['n_nos'] - r[k], [5, 8, 11], [0, .6, 1.])
    HW = head_weights(H); HV = V; bag.add('skin', V, H['F'], HW, rest=V, cream=cream_head(V) * (1 - step(.0, .3, wet)), spot=spot_field(V, fn=fn), wet=np.clip(wet * 1.0, 0, 1), dark=dark, deep=deep)
    for up in (True, False):
        V, F, at = lid_mesh(up)
        for v, f, g in both(V, F): t = 'L' if g > 0 else 'R'; k = lid_hold(v, up); bag.add('lids', v, f, {('lidU.' if up else 'lidL.') + t: 1 - k, 'head': k}, rest=v, wet=at['wet'] * .9, spot=spot_field(v) if up else .5, dark=.45 * gauss(at['rim'] - 14., 2.2) + (.70 if up else .30) * step(4.4, 2.4, at['rim']) * (1 - at['wet']))
    tongue(bag); tear_lines(bag); dew(bag, fn, HV, HW)
    # limbs
    LM = limb_meshes(); V, F, W = LM['arm']; q = hloc(V).astype(float); s, _ = seg_param(V, [SH, EL, WR]); nrm = np.array(grad(arm_field, V)); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True); inner = step(.10, -.65, nrm @ norm(vec(.35, .25, .9))); pal = step(.25, .85, nrm @ HF[:, 2]) * step(1.05, 1.25, s); cr = np.clip(np.maximum(inner * .75 * step(1.25, 1.05, s), pal * .8), 0, 1)
    af, au = norm(WR - EL), norm(EL - SH); o = norm(vec(.55, .35, .75)); across = lambda ax: np.cross(ax, o)
    sp = spot_field(V, [(lerp(SH, EL, .80) + o * .13, .050, across(au), 1.9), (lerp(EL, WR, .30) + o * .125, .048, across(af), 2.0), (lerp(EL, WR, .56) + o * .11, .040, across(af), 2.0), (lerp(EL, WR, .78) + o * .10, .028, across(af), 1.8), (lerp(EL, WR, .05) + o * .14, .030)])
    tip = np.max([step(.115, .045, np.linalg.norm(q - vec(*finger_pts(*fg)[3]), axis=1)) for fg in FINGERS] + [step(.115, .045, np.linalg.norm(q - THUMB[-1], axis=1))], axis=0)
    for v, f, g in both(V, F): bag.add('limbs', v, f, W if g > 0 else mirror_w(W), rest=v, cream=cr, spot=sp, tip=tip)
    V, F, W = LM['leg']; nrm = np.array(grad(leg_field, V)); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True); s, _ = seg_param(V, [HJ, KN, AN]); cr = np.clip(np.maximum(step(.0, -.7, nrm @ norm(vec(.55, -.35, .6))) * .8 * step(.35, .5, V[:, 2]), step(-.35, -.85, nrm[:, 2]) * step(.2, .1, V[:, 2]) * .9), 0, 1)
    tl = norm(KN - HJ); o = norm(vec(.55, -.35, .75) - tl * (vec(.55, -.35, .75) @ tl)); acr = np.cross(tl, o)
    sp = spot_field(V, [(lerp(HJ, KN, .52) + o * .20, .062, acr, 1.9), (lerp(HJ, KN, .80) + o * .17, .050, acr, 1.9), (KN + o * .13 + tl * .06, .030), (fwld((-.03, -.12, .10)), .040, fwld((1, 0, 0)) - fwld((0, 0, 0)), 1.6), (fwld((.03, -.25, .08)), .030, fwld((1, 0, 0)) - fwld((0, 0, 0)), 1.6)])
    q = floc(V).astype(float); tip = np.max([step(.155, .06, np.linalg.norm(q - (vec(0, -.30, .046) + toe_dir(a_) * (r_ - .315)), axis=1)) for a_, r_ in TOES], axis=0)
    for v, f, g in both(V, F): bag.add('limbs', v, f, W if g > 0 else mirror_w(W), rest=v, cream=cr, spot=sp, tip=tip)
    # costume
    undersuit(bag); collar(bag); cuirass(bag); obi(bag)
    for g, t in ((1, 'L'), (-1, 'R')):
        hung_panel(bag, 'sode.' + t, (.585 * g, .02, 1.885), (g, 0, 0), 36, .034, .46, .54, .47, 4, .125, cap=True, pairs=4); shin_wraps(bag, g); hung_panel(bag, 'skirt.' + t, (.52 * g, .03, 1.02), (g, 0, 0), 20, .012, .36, .46, .40, 3, .060, pairs=3)
    hung_panel(bag, 'skirt.F', (0, -.44, 1.02), (0, -1, 0), 22, .018, .42, .54, .42, 3, .070, pairs=4); hung_panel(bag, 'skirt.B', (0, .50, 1.02), (0, 1, 0), 22, .000, .44, .58, .42, 3, .070, pairs=4)
    P, X, N = hachimaki(bag, fn); band_mon(bag, P, X, N); head_knot(bag, P[4, 0], N[0])
    for ch, w0, w1, sd in (('tailA', .062, .098, 3), ('tailB', .056, .088, 8)): hanging(bag, 'red', ch, w0, w1, .055, True, .035, sd)
    # eyes
    (Vi, Fi, I), (Vc, Fc) = eye_meshes()
    mats = costume_mats(); mats['skin'] = mats['limbs'] = mats['lids'] = skin_mat(); mats['tongue'] = tongue_mat(); mats['eye'] = iris_mat(); mats['cornea'] = cornea_mat()
    names = dict(skin='FROG_head', lids='FROG_lids', limbs='FROG_limbs', indigo='FROG_robe', cream='FROG_linen', lacquer='FROG_armour', gold='FROG_gold', cord='FROG_cords', red='FROG_hachimaki', mon='FROG_mon', tongue='FROG_tongue', monred='FROG_monred', tear='FROG_tears', dew='FROG_dew'); sk = dict(rest='V', cream=0., spot=.5, wet=0., dark=0., deep=0., tip=0.); cl = dict(rest='V', thin=0.); defaults = dict(skin=sk, lids=sk, limbs=sk, indigo=cl, cream=cl, red=cl, mon=cl, tongue=dict(rest='V', deep=0.), monred=cl, lacquer=dict(rest='V', edge=0.), gold=dict(rest='V'), cord=dict(rest='V')); ob = bag.build(co, arm, mats, names, defaults)
    for k in ('lids', 'tear'): next(m for m in ob[k].modifiers if m.type == 'ARMATURE').use_deform_preserve_volume = True
    cs = ob['limbs'].modifiers.new('Soften', 'CORRECTIVE_SMOOTH'); cs.factor = .5; cs.iterations = 8
    for (v, f, g), (vc, fc, _) in zip(both(Vi, Fi), both(Vc, Fc)):
        t = 'L' if g > 0 else 'R'; e = C.mesh_obj('EYE_' + t, v, f, co, mats['eye'], attrs=dict(rest=v, ip=I * [g, 1, 1])); e['pupil'] = 1.0; R.FrogRig.bind(e, arm, 'eye.' + t); c = C.mesh_obj('CORNEA_' + t, vc, fc, co, mats['cornea']); R.FrogRig.bind(c, arm, 'eye.' + t)
    sy = multi('SAYA', co, saya_parts(), mats); R.FrogRig.bind(sy, arm, 'saya'); sw = multi('KATANA', co, katana_parts(), mats); tris = {o.name: sum(len(p.vertices) - 2 for p in o.data.polygons) for o in co.objects if o.type == 'MESH'}; print('[frog_A] triangles', sum(tris.values()), tris)
    if save: C.save_asset('frog_A', co)
    return co, arm, sw


# ======================================================================================================================
#  beauty renders:  tools/bl src/kaeru/frog_A.py show [name ...]      (kamae face meditate eye back cry iai film, exprs, poses)
# ======================================================================================================================
def show(names=(), out=None, spp=None, scale=1.):
    import os
    from mathutils import Matrix
    from kaeru import poses as PO
    import bpy
    out = out or os.path.join(C.ROOT if hasattr(C, 'ROOT') else os.getcwd(), 'build', 'preview', 'frog_A'); os.makedirs(out, exist_ok=True); C.reset(); sc = C.setup_cycles((1280, 900), 64, motion_blur=False); fr = R.FrogRig.load('frog_A'); PP, FF = PO.POSE, PO.FACE
    def area(loc, tgt, w, size, col, glossy=True): l = bpy.data.lights.new('l', 'AREA'); l.energy = w; l.size = size; l.color = col; o = C.link(bpy.data.objects.new('l', l)); o.matrix_world = Matrix(C.look_at(loc, tgt).tolist()); o.visible_glossy = glossy; return o
    def lattice(o, nx=3, ny=4, bar=.045):                                                                                         # a shoji window: what his eyes reflect
        l = o.data; l.use_nodes = True; nt = l.node_tree; em = next(n for n in nt.nodes if n.type == 'EMISSION'); g = nt.nodes.new('ShaderNodeNewGeometry'); sx = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(g.outputs['Parametric'], sx.inputs[0]); acc = None
        def M_(op, a, b, c=0.):
            n = nt.nodes.new('ShaderNodeMath'); n.operation = op
            for i, v in enumerate((a, b, c)): nt.links.new(v, n.inputs[i]) if hasattr(v, 'is_linked') else setattr(n.inputs[i], 'default_value', v)
            return n.outputs[0]
        for q, k in ((sx.outputs[0], nx), (sx.outputs[1], ny)): f = M_('FRACT', M_('MULTIPLY', q, k), 0.); d = M_('LESS_THAN', M_('ABSOLUTE', M_('SUBTRACT', f, .5), 0.), .5 - bar * k / 2); acc = d if acc is None else M_('MULTIPLY', acc, d)
        nt.links.new(M_('MULTIPLY', acc, 1.22), em.inputs['Strength']); return o
    a = np.linspace(0, np.pi / 2, 24); y = np.concatenate([[-30., 0], 5 + 6 * np.sin(a), [11.]]); z = np.concatenate([[0, 0.], 6 - 6 * np.cos(a), [44.]]); n = len(y); V = np.concatenate([np.stack([np.full(n, x), y, z], 1) for x in (-60., 60.)]); m = C.Mat('sweep'); nz = m.node('TexNoise', Vector=m.coord('Object'), Scale=1.3, Detail=6.)['Factor']; m.bsdf(**{'Base Color': m.mix(nz, (.016, .014, .015), (.034, .028, .027)), 'Roughness': m.maprange(nz, .3, .7, .22, .45)}); C.mesh_obj('sweep', V, [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], None, m.mat)
    lattice(area((-5.6, -6.2, 5.0), (0, -.2, 1.9), 800, 2.2, (1, .74, .46))); area((-5.8, 5.2, 4.6), (0, 0, 2.2), 750, 1.6, (1, .50, .22)); area((6.4, 4.6, 5.0), (0, 0, 2.0), 1500, 2.0, (.40, .66, 1.)); area((3.5, -9.5, 2.0), (0, 0, 1.8), 170, 6, (.80, .84, 1.), False); sc.world.node_tree.nodes['Background'].inputs[0].default_value = (.012, .014, .022, 1); back = area((1.5, 1.5, 9.), (1.8, 11, 2.4), 420, 3., (.34, .50, 1.), False); card = area((0, 0, -50), (0, 0, 0), 260, 3.2, (.80, .88, 1.)); card.visible_diffuse = False
    rng = np.random.default_rng(4); bok = []                                                                                 # out-of-focus lamps for the film frame
    cam = bpy.data.cameras.new('c'); co = C.link(bpy.data.objects.new('c', cam)); sc.camera = co
    def shot(name, pose, eye, tgt, lens, res=(1280, 900), s=128, f=None, focus=None):
        P = {**PP['stand'], **pose}; eye, tgt = np.asarray(eye, float), np.asarray(tgt, float)
        if P.get('gaze') == 'cam': P['gaze'] = tuple(eye); P['gaze_w'] = 1.
        fr.bake(lambda _: P, 0, 0); cam.lens = lens; p, N = fr.blade(0, .62), fr.out['sword'][1][:3, 1]; v = norm(eye - p); card.matrix_world = Matrix(C.look_at(p + (2 * (N @ v) * N - v) * 9., p).tolist()) if P.get('sheathed', 1.) < .5 else Matrix(C.look_at((0, 0, -50), (0, 0, 0.)).tolist()); co.matrix_world = Matrix(C.look_at(eye, tgt).tolist()); cam.dof.use_dof = f is not None
        if f: cam.dof.aperture_fstop = f; cam.dof.aperture_ratio = 1.6; cam.dof.focus_distance = float(np.linalg.norm((np.asarray(focus) if focus is not None else tgt) - eye))
        sc.cycles.samples = spp or s; sc.render.resolution_x, sc.render.resolution_y = int(res[0] * scale), int(res[1] * scale); C.render_still(f'{out}/{name}.jpg', 0)
    def eye_():
        P = dict(PP['stand'], gaze=(1.0, -12, 3.0), gaze_w=1.); fr.bake(lambda _: P, 0, 0); e = fr.world('eye.L', 0); shot('4_eye', P, e + vec(.35, -6.5, .10), e + vec(.02, -.3, -.005), 246, (2560, 1072), 96)
    def film():
        for i in range(34): x, h, r = rng.uniform(-24, 24), rng.uniform(-2, 14), rng.uniform(.25, .8); bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=(x, 44, h), segments=16, ring_count=8); o = bpy.context.object; o.data.materials.append(C.emission_mat(f'b{i}', (1., .30, .05) if i % 4 else (1., .04, .015), 2.4) if hasattr(C, 'emission_mat') else bokeh(i)); bok.append(o)
        sw = bpy.data.objects.get('sweep'); sw.data.vertices.foreach_set('co', np.array([(x, y_, 0.) for x in (-60., 60.) for y_ in np.linspace(-30, 60, n)]).ravel()); sw.data.update(); shot('8_film_frame', dict(PP['kamae'], rot=(0, -10, 0), gaze='cam'), (.6, -8.4, 1.55), (-1.0, -.3, 2.24), 45, (1920, 804), 128, .9, (0, -.9, 2.6)); [bpy.data.objects.remove(o) for o in bok]
    def bokeh(i): m = C.Mat(f'b{i}'); m.surface(m.node('Emission', Color=(1., .30, .05) if i % 4 else (1., .04, .015), Strength=2.4)['Emission']); return m.mat
    S_ = {'kamae': lambda: shot('1_kamae', dict(PP['kamae'], rot=(0, -14, 0), gaze='cam'), (1.57, -11.2, 1.8), (-.42, -.45, 1.72), 64), 'face': lambda: shot('2_face', dict(PP['stand'], rot=(0, -6, 0), gaze='cam'), (-1.7, -8.6, 2.95), (0, -.3, 2.68), 109), 'face34': lambda: shot('2b_face_34', dict(PP['stand'], gaze=(-9, -20, 2.6), gaze_w=1.), (-7.2, -5.6, 3.0), (0, .05, 2.72), 118),
          'meditate': lambda: shot('3_meditate', dict(PP['meditate'], rot=(0, -12, 0)), (-2.6, -10.2, 2.0), (.05, -.30, 1.40), 74), 'eye': eye_, 'back': lambda: shot('5_back', dict(PP['kamae'], rot=(0, 146, 0)), (-2.4, -10.4, 2.9), (.0, .1, 1.80), 70), 'cry': lambda: shot('9_battle_cry', dict(PP['hasso'], **FF['cry'], rot=(0, -4, 0), gaze='cam'), (-1.6, -9.2, 1.9), (.0, -.4, 2.35), 92), 'iai': lambda: shot('10_iai', dict(PP['iai'], rot=(0, -10, 0), gaze='cam'), (-1.2, -10.4, 1.7), (.1, -.35, 1.56), 68), 'film': film}
    def exprs(): [shot(f'x{i}_{k}', dict(PP['stand'], **v, rot=(0, -10, 0), gaze='cam'), (-1.5, -9., 2.9), (0, -.3, 2.62), 108, (640, 560), 64) for i, (k, v) in enumerate(FF.items())]
    def poses():
        for i, k in enumerate(list(PP) + ['run0', 'run1', 'run2', 'run3', 'run4', 'run5']): P = PO.run(int(k[3:]) / 6) if k not in PP else PP[k]; shot(f'p{i:02d}_{k}', dict(P, rot=P.get('rot', (0, -12, 0))), (-3.4, -10., 3.0), (0, -.2, 1.78), 60, (480, 440), 32)
    S_['exprs'], S_['poses'] = exprs, poses
    for k in names or S_: S_[k]()


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    if 'show' not in argv or 'build' in argv: build()
    if 'show' in argv: kw = dict(q.split('=') for q in argv if '=' in q); show([q for q in argv if q not in ('show', 'build') and '=' not in q], kw.get('out'), int(kw['spp']) if 'spp' in kw else None, float(kw.get('scale', 1)))
