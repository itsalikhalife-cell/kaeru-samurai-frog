"""KAERU hero, design C: THE NATURALIST RONIN.
A real tree frog (Hyla japonica: gold eyes, dark war-paint stripe, cream belly) that somebody dressed in hand-made armour.
Run: tools/bl src/kaeru/frog_C.py      -> build/assets/frog_C.blend

Everything is modelled around the rest pose of rig.Solver (faces -Y, +X = his left) and bound with analytic weights.
"""
import sys, json, math
import numpy as np
import bpy
from kaeru import core as C, rig as R

# ---- proportions ----------------------------------------------------------------------------------------------------------
SK = dict(eye=(.645, -.30, 2.97), eye_yaw=17., eye_r=.42, mcorner=(.80, -.54, 2.43), cheek=(.78, -.50, 2.32))
HG = {k: {**h, 'p': list(h['p']), 'out': list(h['out'])} for k, h in R.HINGES.items()}
for _g, _t in ((1, 'L'), (-1, 'R')): HG['skirt.' + _t].update(p=[.47 * _g, .16, 1.02], out=[.78 * _g, .625, 0.])       # side plates sit towards the back: a thigh swinging forward passes in front of them
S = R.Solver(SK, None, HG)
ER = .42                                        # eyeball radius
LID_IN, LID_OUT, MOUND = .4235, .454, .491      # lid shell radii and the skin mound around it
IRIS = 58.                                      # angular radius of the iris (deg)
JOY = 35.                                       # extra lift of the lower lid in a happy squint (deg)
LID_U, LID_L = 55., 46.                         # resting elevation (deg) of the upper / lower lid edges; the rig closes them by 78 and 34
SO = dict(a=68., b=9., c=3.)                    # socket opening (see rim_angle): 74 up, 56 down, 71 sideways
EYE = np.array(S.K['eye'], float); RE = S.rest['eye.L'][:3, :3]
VOX = .0225
TH_C = 55.                                      # the lips part up to this azimuth (deg); a crease runs on behind it
f32 = np.float32


def ss(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def gauss(d, s): return np.exp(-(d / s) ** 2)
def dist(P, c): return np.linalg.norm(P - np.asarray(c, f32), axis=-1)
def nrm(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def mirx(P): return np.stack([np.abs(P[..., 0]), P[..., 1], P[..., 2]], -1)
def smirx(P, e): return np.stack([np.sqrt(P[..., 0] ** 2 + e * e), P[..., 1], P[..., 2]], -1)       # |x| without a crease on the centre line


# ---- head field -------------------------------------------------------------------------------------------------------------
def mouth_h(x, y):
    """Height of the lip line. A calm, long line whose ends turn up: the hint of a smile."""
    s = np.abs(x) / .80
    return 2.350 + .012 * gauss(x, .13) + .082 * s ** 2.8 + .055 * ss(y, -.58, -.20)


def mouth_theta(x, y): return np.degrees(np.arctan2(np.abs(x), -y))


def head_base(P):
    """Skin field before lips, sockets and nostrils."""
    Q = mirx(P); k = C.smin
    d = C.sd_ellipsoid(Q, (0, .04, 2.60), (.97, .82, .45))                         # skull
    d = k(d, C.sd_ellipsoid(Q, (0, -.36, 2.50), (.80, .63, .33)), .25)             # snout
    d = k(d, C.sd_ellipsoid(Q, (0, -.10, 2.315), (.92, .795, .265)), .22)          # lower jaw
    d = k(d, C.sd_ellipsoid(Q, (.66, -.26, 2.38), (.32, .42, .24)), .22)           # cheek
    d = k(d, C.sd_ellipsoid(Q, (0, -.24, 2.135), (.62, .52, .20)), .25)            # throat
    d = k(d, C.sd_ellipsoid(Q, (0, .03, 1.90), (.45, .39, .42)), .26)              # neck
    d = k(d, dist(Q, EYE) - MOUND, .17)                                            # eye mounds
    d = k(d, C.sd_ellipsoid(smirx(P, .10), (.24, -.70, 2.60), (.24, .26, .14)), .22)   # soft canthus: eye corner to nostril
    return d


def eye_local(P, g=1):
    """Point(s) in the eye's own frame: x lateral (+ = outwards for the left eye), -y forward, z up."""
    E = EYE * [g, 1, 1]; r = RE if g > 0 else R.rz(-S.K['eye_yaw']); return (P - E.astype(f32)) @ r.astype(f32)


def rim_angle(x, z):
    """Socket opening: polar angle (deg) from the gaze axis of the skin rim, as a function of direction around it."""
    n = np.sqrt(x * x + z * z) + 1e-9; sb = z / n; return SO['a'] + SO['b'] * sb + SO['c'] * (1 - 2 * sb * sb)


_nos = None
def nostril():
    """Nostril centre, solved onto the finished snout surface."""
    global _nos
    if _nos is None: _nos = project(lambda p: head_skin(p, False), np.array([[.150, -.97, 2.61]]), 20, .05)[0].astype(float)
    return _nos


def head_skin(P, nostrils=True):
    """Skin with sockets and nostrils, mouth not yet drawn."""
    D = head_base(P); Q = mirx(P); L0 = eye_local(Q); r = np.linalg.norm(L0, axis=-1) + 1e-6
    # socket: a cone around the gaze axis close to the eye that softens into a shallow scoop further out, so the lower lids clear the snout
    far = ss(r, .52, .78)[..., None]; L = L0 * (1 - far) + eye_local(smirx(P, .34)) * far; rr = np.linalg.norm(L, axis=-1) + 1e-6
    al = np.arccos(np.clip(-L[..., 1] / rr, -1, 1)); a = (al - np.radians(rim_angle(L[..., 0], L[..., 2]) - 9 * far[..., 0])) * r
    D = C.smax(D, -C.smax(a, .34 - r, .02), .058 + .126 * far[..., 0])
    if not nostrils: return D
    N = nostril(); D = C.smin(D, dist(Q, N + [.006, .016, .002]) - .040, .080)                  # raised rim
    return C.smax(D, -C.sd_capsule(Q, N + [-.004, -.040, -.002], N + [.028, -.026, .012], .024, .018), .034)


LK = .062                                        # lip roll radius
def lip_soft(th): return ss(th, TH_C - 7, TH_C + 3)
def lip_depth(th): return .046 * (1 - lip_soft(th)) + .024 * lip_soft(th) * (1 - ss(th, TH_C + 6, TH_C + 24))
def lip_inset(dz, th): return .014 * gauss(dz, .10) * (1 - ss(th, TH_C - 12, TH_C + 8))      # the upper lip overhangs a little


def head_sdf(P, side=0):
    """side 0 = closed solid with a lip groove; +1 / -1 = the upper / lower part alone (smooth across the groove, for exact projection)."""
    D = head_skin(P); dz = P[..., 2] - mouth_h(P[..., 0], P[..., 1]); th = mouth_theta(P[..., 0], P[..., 1]); Dl = D + lip_inset(dz, th); q = lip_soft(th); soft = np.where(dz > 0, D, Dl) + lip_depth(th) * np.exp(-(np.abs(dz) / .026) ** 1.7)
    up, lo = C.smax(D, -dz, LK), C.smax(Dl, dz, LK); return (np.where(dz > 0, up, lo) if side == 0 else (up if side > 0 else lo)) * (1 - q) + soft * q


def grad(fn, P, e=.004):
    P = P.astype(f32); return np.stack([(fn(P + np.eye(3, dtype=f32)[i] * e) - fn(P - np.eye(3, dtype=f32)[i] * e)) / (2 * e) for i in range(3)], -1)


def project(fn, V, it=4, maxstep=.02, mask=None):
    """Newton iterations onto fn == 0: removes every trace of the voxel grid."""
    V = V.astype(f32).copy()
    for _ in range(it):
        g = grad(fn, V); d = fn(V); st = -(d / np.maximum((g * g).sum(-1), .05))[:, None] * g; l = np.linalg.norm(st, axis=1, keepdims=True); st *= np.minimum(1, maxstep / (l + 1e-9))
        V += st if mask is None else st * mask[:, None]
    return V


# ---- lips: a real cut ----------------------------------------------------------------------------------------------------------
def lip_point(th, sgn):
    """Points of the lip line at azimuth th (deg, >=0) on side sgn: on the mouth sheet, tucked into the groove."""
    a = np.radians(th); d = np.stack([np.sin(a) * sgn, -np.cos(a)], -1); lo, hi = np.full(len(th), .3), np.full(len(th), 1.3); tgt = -lip_depth(th)
    def at(r): xy = d * r[:, None]; return np.stack([xy[:, 0], xy[:, 1], mouth_h(xy[:, 0], xy[:, 1])], -1)
    for _ in range(40):
        m = (lo + hi) / 2; v = head_skin(at(m).astype(f32)) - tgt; lo = np.where(v < 0, m, lo); hi = np.where(v < 0, hi, m)
    return at((lo + hi) / 2)


def cut_mouth(V, Q):
    """Split the closed skin along the lip line. Returns V, faces, label (+1 upper, -1 lower lip), upper line and lower line (ordered from his right corner to his left)."""
    V = V.astype(float); TE = TH_C + 12; th = mouth_theta(V[:, 0], V[:, 1]); dz = V[:, 2] - mouth_h(V[:, 0], V[:, 1]); reg = (th < TE) & (np.abs(dz) < .3) & (V[:, 1] < -.1)
    on = reg & (np.abs(dz) < .22 * VOX); V[on] = lip_point(th[on], np.sign(V[on, 0] + 1e-9)); dz[on] = 0; sg = list(np.sign(dz).astype(int)); V = list(V); reg = list(reg); new = {}
    def ev(a, b):
        k = (min(a, b), max(a, b))
        if k not in new:
            t = dz[a] / (dz[a] - dz[b]); p = V[a] + (V[b] - V[a]) * t; V.append(lip_point(np.array([mouth_theta(p[0], p[1])]), np.array([1. if p[0] >= 0 else -1.]))[0]); sg.append(0); new[k] = len(V) - 1
        return new[k]
    far, faces, side = [], [], []
    for f in Q.tolist():
        if not all(reg[i] for i in f): far.append(f); continue
        s_ = [sg[i] for i in f]
        if min(s_) >= 0 or max(s_) <= 0: faces.append(f); side.append(1 if sum(s_) > 0 else -1); continue
        d = 0 if np.linalg.norm(V[f[0]] - V[f[2]]) <= np.linalg.norm(V[f[1]] - V[f[3]]) else 1
        for t in ((f[d], f[d + 1], f[(d + 2) % 4]), (f[d], f[(d + 2) % 4], f[(d + 3) % 4])):
            q = [sg[i] for i in t]
            if min(q) >= 0 or max(q) <= 0: faces.append(list(t)); side.append(1 if sum(q) > 0 else -1); continue
            g = []
            for i in range(3):
                g.append(t[i])
                if q[i] * q[(i + 1) % 3] < 0: g.append(ev(t[i], t[(i + 1) % 3]))
            z = [j for j in range(len(g)) if sg[g[j]] == 0]; a_, b_ = z
            for p in (g[a_:b_ + 1], g[b_:] + g[:a_ + 1]): faces.append(p); side.append(1 if max(sg[i] for i in p) > 0 else -1)
    for f in far:                                              # neighbours outside the region share the new edge points
        h = []
        for j in range(len(f)): h.append(f[j]); k = (min(f[j], f[(j + 1) % len(f)]), max(f[j], f[(j + 1) % len(f)])); h += [new[k]] if k in new else []
        faces.append(h); side.append(1 if sum(sg[i] for i in f) > 0 else -1)
    V = np.array(V); zero = np.array(sg) == 0; E = {}
    for f, s_ in zip(faces, side):
        for i in range(len(f)):
            a_, b_ = f[i], f[(i + 1) % len(f)]
            if zero[a_] and zero[b_]: E.setdefault((min(a_, b_), max(a_, b_)), set()).add(s_)
    adj = {}
    for (a_, b_), s_ in E.items():
        if len(s_) == 2: adj.setdefault(a_, []).append(b_); adj.setdefault(b_, []).append(a_)
    st = min(adj, key=lambda i: mouth_theta(V[i, 0], V[i, 1])); arms = []
    for n0 in adj[st][:2]:
        path = [st, n0]
        while True:
            nx = [k for k in adj[path[-1]] if k != path[-2] and k not in path[-4:]]
            if not nx or mouth_theta(*V[path[-1], :2]) >= TH_C: break
            path.append(nx[0])
        arms.append(path)
    arms.sort(key=lambda p: V[p[-1], 0]); up = np.array(arms[0][::-1] + arms[1][1:]); dup = {int(i): len(V) + k for k, i in enumerate(up[1:-1])}; V = np.concatenate([V, V[up[1:-1]]])
    faces = [[dup.get(i, i) for i in f] if s_ < 0 else f for f, s_ in zip(faces, side)]; lab = np.zeros(len(V), int)
    for f, s_ in zip(faces, side):
        for i in f: lab[i] = s_
    lo = np.array([up[0]] + [dup[int(i)] for i in up[1:-1]] + [up[-1]]); lab[[up[0], up[-1]]] = 0; return V, faces, lab, up, lo


def mouth_bag(Pl, sgn):
    """Inner lip, gum and palate (sgn +1) or floor (-1) hanging from the ordered lip line Pl. Returns rings (r, m, 3) and the depth 0..1 of each ring."""
    m = len(Pl); c = np.array([0, -.12]); n = nrm(c - Pl[:, :2]); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Pl, axis=0), axis=1))]); e = np.minimum(s, s[-1] - s); w = ss(e, 0, .30)
    prof = [(0, 0), (.018, -.004), (.040, -.002), (.062, .014), (.076, .042), (.092, .072), (.125, .090)] if sgn > 0 else [(0, 0), (.016, -.004), (.036, -.001), (.056, .016), (.068, .044), (.084, .076), (.115, .100)]
    rings, dep = [], []
    for a, b in prof: rings.append(np.column_stack([Pl[:, :2] + n * a * (.35 + .65 * w)[:, None], Pl[:, 2] + sgn * b * w])); dep.append(a * 1.6)
    last = rings[-1]; back = np.array([0, .10, 2.40]); K = 9
    for i in range(1, K + 1):
        t = i / K; p = last + (back - last) * t; p[:, 2] = (last[:, 2] * (1 - t ** 2) + back[2] * t ** 2) + sgn * (.075 if sgn > 0 else .02) * math.sin(math.pi * min(1, t * 1.05)) * w; rings.append(p); dep.append(.2 + .8 * t)
    return np.array(rings), np.array(dep)


# ---- weights ---------------------------------------------------------------------------------------------------------------------
def head_weights(V, lab, e):
    """Analytic skinning. lab = +1/-1 lip side; e = distance along the lips in front of the corner (0 behind it)."""
    x, y, z = V.T; g = np.where(x >= 0, 1, -1); ax = np.abs(x); h = mouth_h(x, y); dz = z - h; K = S.K; W = {}
    s = np.where(lab != 0, lab, np.sign(dz)); open_ = ss(.5 + .5 * (-s) * (np.abs(dz) / .24 + e / .46), 0, 1)
    jaw = open_ * (1 - ss(y, -.42, .20)) * ss(z, 1.83, 2.02)
    # neck to chest
    chest = 1 - ss(z, 1.70, 2.02)
    cor = gauss(np.linalg.norm((np.stack([ax, y, z], 1) - np.array(K['mcorner'])) / [1, 1.25, 1], axis=1), .24) * .92 * (1 - .75 * ss(y, -.52, -.28))
    chk = gauss(np.linalg.norm((np.stack([ax, y, z], 1) - np.array([.80, -.34, 2.35])) / [1, 1.2, .9], axis=1), .34) * .97
    thr = gauss(np.linalg.norm((np.stack([ax * .8, y, z], 1) - np.array([0, -.56, 2.06])) / [1, 1, .75], axis=1), .34) * .95
    L = eye_local(np.stack([ax, y, z], 1).astype(f32)).astype(float); r = np.linalg.norm(L, axis=1); al = np.degrees(np.arccos(np.clip(-L[:, 1] / r, -1, 1))); rim = rim_angle(L[:, 0], L[:, 2]); near = gauss(np.maximum(al - rim, 0), 34) * ss(r, .68, .50); el = L[:, 2] / r
    lu = near * ss(el, .05, .6) * .20; ll = near * ss(-el, .10, .7) * .45
    face = np.ones(len(V)); W_ = [('chest', chest)]; rem = 1 - chest
    for nm, w, sided in (('lidU', lu, 1), ('lidL', ll, 1), ('mcJ', cor, 1), ('thJ', thr * ss(z, 1.86, 2.03), 0), ('throat', thr, 0), ('cheek', chk, 1)):
        w = np.clip(w, 0, 1) * rem; rem = rem - w
        if sided: W_ += [(nm + '.L', w * (g > 0)), (nm + '.R', w * (g < 0))]
        else: W_.append((nm, w))
    W_ += [('jaw', jaw * rem), ('head', (1 - jaw) * rem)]
    for b, w in W_: W[b] = w
    return W


# ---- Blender's Perlin fBm, bit-exact in numpy: slow patterns are baked per vertex instead of being evaluated by every ray --------------------
def _hash(*k):
    u = lambda v: np.asarray(v, np.int64).astype(np.uint32); n = len(k); i = np.uint32((0xdeadbeef + (n << 2) + 13) & 0xffffffff); shp = np.broadcast(*k).shape; a, b, c = (np.full(shp, i, np.uint32) for _ in range(3)); rot = lambda x, r: (x << np.uint32(r)) | (x >> np.uint32(32 - r))
    with np.errstate(over='ignore'):
        a = a + u(k[0]); b = b + u(k[1]) if n > 1 else b; c = c + u(k[2]) if n > 2 else c
        c = (c ^ b) - rot(b, 14); a = (a ^ c) - rot(c, 11); b = (b ^ a) - rot(a, 25); c = (c ^ b) - rot(b, 16); a = (a ^ c) - rot(c, 4); b = (b ^ a) - rot(a, 14); c = (c ^ b) - rot(b, 24)
    return c


def perlin(P):
    I = np.floor(P); F = P - I; I = I.astype(np.int64); U = F * F * F * (F * (F * 6 - 15) + 10); out = 0.
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = _hash(I[:, 0] + dx, I[:, 1] + dy, I[:, 2] + dz) & 15; x, y, z = F[:, 0] - dx, F[:, 1] - dy, F[:, 2] - dz; u = np.where(h < 8, x, y); v = np.where(h < 4, y, np.where((h == 12) | (h == 14), x, z)); g = np.where(h & 1, -u, u) + np.where(h & 2, -v, v)
                out = out + g * (U[:, 0] if dx else 1 - U[:, 0]) * (U[:, 1] if dy else 1 - U[:, 1]) * (U[:, 2] if dz else 1 - U[:, 2])
    return out * .9820


def bnoise(P, scale, detail=2, rough=.5, dist=0.):
    """Same values as the Noise Texture node (3D, normalised, lacunarity 2, integer detail)."""
    P = np.asarray(P, float) * scale
    if dist:
        bits = lambda q: int(np.float32(q).view(np.uint32)); off = lambda sd: np.array([100. + 100. * float(_hash(np.array([bits(sd)]), np.array([bits(i)]))[0]) / 0xffffffff for i in (0., 1., 2.)]); P = P + dist * np.stack([perlin(P + off(float(i))) for i in range(3)], 1)
    s_, a, m, f = 0., 1., 0., 1.
    for _ in range(int(detail) + 1): s_ = s_ + perlin(P * f) * a; m += a; a *= rough; f *= 2.
    return .5 * s_ / m + .5


def skin_noise(V):
    """Per-vertex slow patterns: na = (broad tone, medium tone, dorsal islands), nb = (wet film, undulation, veins)."""
    V = np.asarray(V, float); big, mid = bnoise(V, 2.1, 3, .55, .6), bnoise(V, 6.5, 2, .6); isl = bnoise(V + [3.7, 1.3, 8.2], 1.55, 3, .55, .7); film, und = bnoise(V, 4.2, 2, .6), bnoise(V, 7.5, 1)
    Q = (V + .22 * np.stack([bnoise(V + o, 5., 1) for o in (0., 9.1, 17.3)], 1)) * 4.2; I = np.floor(Q).astype(np.int64); f1, f2 = np.full(len(V), 9.), np.full(len(V), 9.)
    for d in np.ndindex(3, 3, 3): c = I + np.array(d) - 1; j = np.stack([_hash(c[:, 0] + 97 * k, c[:, 1], c[:, 2]) / 0xffffffff for k in range(3)], 1); r = np.linalg.norm(c + j - Q, axis=1); f2 = np.where(r < f1, f1, np.minimum(f2, r)); f1 = np.minimum(f1, r)
    return np.stack([big, mid, isl], 1), np.stack([film, und, ss(f2 - f1, .16, .0) * ss(big, .42, .60)], 1)


# ---- pigment maps: smooth signed fields per vertex, thresholded with noise in the shader so their edges stay crisp at any distance ------
def seg_dist(P, pts, snap=True):
    """Distance to a 3D polyline (snapped onto the skin) and the parameter (0..1) of the nearest point."""
    pts = np.asarray(pts, float)
    if snap: t = np.linspace(0, len(pts) - 1, 4 * (len(pts) - 1) + 1); pts = project(lambda p: head_skin(p, False), np.stack([np.interp(t, np.arange(len(pts)), pts[:, i]) for i in range(3)], 1), 12, .06).astype(float)
    best = np.full(len(P), 9.); par = np.zeros(len(P)); n = len(pts) - 1
    for i in range(n):
        a, b = pts[i], pts[i + 1]; ab = b - a; h = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1); d = np.linalg.norm(P - a - h[:, None] * ab, axis=1); m = d < best; best[m] = d[m]; par[m] = (i + h[m]) / n
    return best, par


def head_pigment(V, lipd=None):
    x, y, z = V.T; ax = np.abs(x); h = mouth_h(x, y); Q = np.stack([ax, y, z], 1)
    side = ss(y, -.35, .45); az = ss(mouth_theta(x, y), 8, 62); line = h - .048 - .085 * az - .17 * side                                          # green/cream border: along the lips, then sweeping down to the shoulder
    belly = np.clip((line - z) / .16, -2, 2); asym = np.where(x > 0, 1., 1.12)
    w1 = np.full(len(V), -.3)
    d, t = seg_dist(Q, [(1.06, -.10, 2.80), (1.04, .10, 2.62), (.98, .32, 2.44), (.86, .48, 2.22), (.66, .52, 2.0)]); w2 = (.075 + .050 * np.sin(np.pi * np.clip(t * 1.1, 0, 1)) - .03 * t) * asym - d    # eye to shoulder, over the ear drum
    w3 = np.full(len(V), -.3)
    stripe = np.maximum(np.maximum(w1, w2), w3); dorsal = ss(z, 2.55, 2.95)
    return dict(belly=belly, belly01=np.clip(belly, 0, 1), stripe=np.clip(stripe, -.3, .3), dorsal=dorsal, blush=np.clip(gauss(np.linalg.norm(Q - [.0, -.55, 2.08], axis=1), .40) * .55 + gauss(np.linalg.norm(Q - [.74, -.45, 2.30], axis=1), .20) * .35, 0, 1), lip=np.full(len(V), .5) if lipd is None else lipd, pad=np.zeros(len(V)))


def scar_path(ph): return 4. + .46 * ph + 2.4 * np.sin(np.radians(ph * 2.6 + 30))       # lateral angle (deg) of the old cut as a function of elevation, eye closed


def scar_attr(lam, ph, mask): return np.stack([lam - scar_path(ph), ph, mask], -1)


# ---- parts --------------------------------------------------------------------------------------------------------------------------
class Kit:
    """Collects what the build functions share: collection, armature, materials."""
    def __init__(s, co, arm, mats): s.co, s.arm, s.m, s.tris = co, arm, mats, {}

    def add(s, name, V, F, mat, bone, attrs=None, smooth=True, uv=None, fmat=None, rest=True, group='misc'):
        mats = mat if isinstance(mat, (list, tuple)) else [mat]; V = np.asarray(V, float); at = {'rest': V} if rest else {}; at.update(attrs or {})
        ob = C.mesh_obj(name, V, F, s.co, s.m[mats[0]], smooth=smooth, uv=uv, attrs=at)
        for m in mats[1:]: ob.data.materials.append(s.m[m])
        if fmat is not None: ob.data.polygons.foreach_set('material_index', np.asarray(fmat, np.int32))
        if attrs and 'belly' in attrs:                       # skin: triplanar weights from the REST normals, so the micro texture never swims
            n = np.zeros(len(V) * 3, f32); ob.data.vertices.foreach_get('normal', n); w = np.abs(n.reshape(-1, 3)) ** 5; w /= w.sum(1, keepdims=True) + 1e-9
            for nm, q in zip(('tw', 'na', 'nb'), (w, *skin_noise(V))): ob.data.attributes.new(nm, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', q.astype(f32).ravel())
        if bone is not None: R.FrogRig.bind(ob, s.arm, bone)
        ob.data.calc_loop_triangles(); s.tris[group] = s.tris.get(group, 0) + len(ob.data.loop_triangles); return ob


def grid_faces(n, m, close=False, off=0, flip=False):
    """Quads of an (n rows, m columns) vertex grid."""
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if close else m - 1), indexing='ij'); k = (j + 1) % m; F = np.stack([i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j], -1).reshape(-1, 4) + off
    return F[:, ::-1] if flip else F


def warp(P):
    """Graded sampling: full density on the face, coarser at the back of the skull and in the neck, which the collar hides."""
    y, z = P[..., 1], P[..., 2] - 2.2; return np.stack([P[..., 0], y + .75 * np.maximum(y, 0) ** 2, 2.2 + z - .9 * np.minimum(z, 0) ** 2], -1)


def build_head(kit):
    V, Q = C.sdf_mesh(lambda P: head_sdf(warp(P)), (-1.3, -1.12, 1.80), (1.3, .72, 3.55), VOX); V = warp(C.smooth_mesh(V, Q, 2)); V = project(head_sdf, V, 2, .015); V = C.smooth_mesh(V, Q, 1)
    dz = V[:, 2] - mouth_h(V[:, 0], V[:, 1]); th = mouth_theta(V[:, 0], V[:, 1]); u = (dz > 0) | (th > TH_C + 20); Vp = project(head_sdf, V, 3)
    near = (np.abs(dz) < .14) & (th < TH_C + 18); Vu = project(lambda p: head_sdf(p, 1), V, 5); Vl = project(lambda p: head_sdf(p, -1), V, 5); V = np.where(near[:, None], np.where((dz > 0)[:, None], Vu, Vl), Vp)
    V = V + vnormals(V, Q) * (.0075 * (bnoise(V, 7.5, 1) - .5) * ss(np.abs(V[:, 2] - mouth_h(V[:, 0], V[:, 1])), .05, .16))[:, None]
    V, F, lab, iu, il = cut_mouth(V, Q)
    line = V[iu]; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]); el = np.minimum(s, s[-1] - s)
    # distance of every skin vertex in front of the corner, measured along the lips through its azimuth
    thl = np.sign(line[:, 0] + 1e-12) * mouth_theta(line[:, 0], line[:, 1]); tv = np.sign(V[:, 0] + 1e-12) * mouth_theta(V[:, 0], V[:, 1]); e = np.interp(tv, thl, el, left=0, right=0); e[V[:, 1] > -.05] = 0
    W = head_weights(V, lab, e); nv = len(V)
    # mouth bag, sharing the lip vertices with the skin so the lips can never come apart
    parts_V, faces, fm, dep = [V], list(F), [0] * len(F), [np.zeros(nv)]; off = nv; Wb = {k: [v] for k, v in W.items()}
    for idx, sg in ((iu, 1), (il, -1)):
        G, d = mouth_bag(V[idx], sg); r, m = G.shape[:2]; parts_V.append(G[1:].reshape(-1, 3)); ids = np.vstack([idx, off + np.arange((r - 1) * m).reshape(r - 1, m)]); off += (r - 1) * m
        f = np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], -1).reshape(-1, 4); f = f if sg > 0 else f[:, ::-1]; faces += [list(map(int, q)) for q in f]; fm += [1] * len(f); dep.append(np.repeat(d[1:], m))
        t = np.repeat(np.linspace(0, 1, r)[1:], m); fade = 1 - ss(t, .1, .9)
        for k in Wb:
            w0 = np.tile(W[k][idx], r - 1)
            if k in ('jaw', 'head'): continue
            Wb[k].append(w0 * fade)
        rest = 1 - sum(Wb[k][-1] for k in Wb if k not in ('jaw', 'head')); j0 = np.tile(W['jaw'][idx] / np.maximum(W['jaw'][idx] + W['head'][idx], 1e-6), r - 1); jj = j0 * (1 - ss(t, .55, 1.) * .5) if sg < 0 else j0
        Wb['jaw'].append(rest * jj); Wb['head'].append(rest * (1 - jj))
    V2 = np.concatenate(parts_V); W2 = {k: np.concatenate(v) for k, v in Wb.items()}; lipd = np.full(len(V2), 0.); lipd[:nv] = np.where(lab >= 0, 1, 1.6) * (np.abs(V[:, 2] - mouth_h(V[:, 0], V[:, 1])) + np.maximum(mouth_theta(V[:, 0], V[:, 1]) - TH_C, 0) * .006 + (V[:, 1] > -.1))
    at = head_pigment(V2, np.minimum(lipd, 1)); at['depth'] = np.concatenate(dep)
    L = eye_local(V2.astype(f32), -1).astype(float); r = np.linalg.norm(L, axis=1); at['scar'] = scar_attr(np.degrees(np.arcsin(np.clip(L[:, 0] / r, -1, 1))), np.degrees(np.arctan2(L[:, 2], -L[:, 1])), ((V2[:, 0] < 0) & (r < .80) & (L[:, 1] < .25)) * 1.)
    ob = kit.add('frogC_head', V2, faces, ['skin', 'mouth'], W2, at, fmat=fm, group='head'); return ob


J = {k: np.asarray(v[0], float) for k, v in S.bone_table().items()}; JT = {k: np.asarray(v[1], float) for k, v in S.bone_table().items()}
HF, HP = S.rest['hand.L'][:3, 1], S.rest['hand.L'][:3, 2]; HT = -S.rest['hand.L'][:3, 0]                  # left hand: fingers, palm normal, thumb side
FE = nrm(S.rest['foot.L'][:3, :3] @ np.array([0, -1., 0])); FS = np.array([-FE[1], FE[0], 0.]) * 1.      # left foot: forward, outward
def hp(f, t, p=0.): return J['hand.L'] + HF * f + HT * t + HP * p


def fields(P):
    """Separate distance fields of the left body half (|x|): torso, arm, palm+fingers, thumb, leg, foot+toes. P must already be mirrored to x>=0."""
    k = C.smin; cap = C.sd_capsule; el = C.sd_ellipsoid; o = {}
    t = el(P, (0, .05, .97), (.40, .36, .27)); t = k(t, el(P, (0, -.01, 1.22), (.42, .385, .34)), .16); t = k(t, el(P, (0, .01, 1.56), (.44, .345, .32)), .16); o['torso'] = k(t, cap(P, (0, .02, 1.70), (.40, .02, 1.70), .17), .12)
    sh, eb, wr = J['uparm.L'], J['loarm.L'], J['hand.L']; ax = nrm(wr - eb)
    a = cap(P, sh, eb, .118, .078); a = k(a, el(P, sh + (eb - sh) * .10, (.15, .14, .14)), .08); a = k(a, el(P, sh + (eb - sh) * .52, (.105, .105, .16), S.rest['uparm.L'][:3, [0, 2, 1]]), .06)
    a = k(a, cap(P, eb, wr, .078, .055), .05); a = k(a, el(P, eb + (wr - eb) * .30, (.092, .100, .20), S.rest['loarm.L'][:3, [0, 2, 1]]), .06); o['arm'] = k(a, dist(P, eb + np.array([.01, .045, -.01])) - .058, .06)
    Rh = np.stack([HF, HT, HP], 1); h = el(P, hp(.115, -.005, -.006), (.135, .118, .052), Rh); h = k(h, cap(P, wr, hp(.10, 0, -.004), .054, .05), .05); h = k(h, el(P, hp(.10, .085, .022), (.075, .055, .042), Rh), .04)
    for i, (t0, l) in enumerate(((.082, .96), (-.004, 1.06), (-.088, .92))):
        q0, q1, q2, q3 = hp(.17, t0 * .9, -.010), hp(.22 + .20 * l * .5, t0 * 1.12, -.018), hp(.22 + .20 * l, t0 * 1.30, -.016), hp(.23 + .37 * l, t0 * 1.62, -.012)
        f = k(cap(P, q0, q1, .038, .034), cap(P, q1, q2, .034, .036), .02); f = k(f, cap(P, q2, q3, .034, .030), .02); f = k(f, el(P, q3 + HF * .012 + HP * .006, (.062, .058, .040), Rh), .035); h = k(h, f, .035)
    o['hand'] = h; tb = J['thumb.L']; td = nrm(JT['thumb.L'] - tb); n = np.array(HF * .494 + HT * -.658 + HP * -.569) * .022; te = JT['thumb.L'] + n
    f = k(cap(P, hp(.03, .06), tb + n, .046, .040), cap(P, tb + n, te - td * .03, .038, .031), .03); o['thumb'] = k(f, el(P, te, (.060, .055, .040), np.stack([td, nrm(np.cross(HP, td)), HP], 1)), .035)
    hj, kn, an = J['thigh.L'], J['shin.L'], J['foot.L']; g = cap(P, hj, kn, .185, .092); g = k(g, el(P, hj + (kn - hj) * .42 + [.03, .02, .02], (.165, .175, .30), S.rest['thigh.L'][:3, [0, 2, 1]]), .08)
    g = k(g, cap(P, kn, an, .084, .056), .05); g = k(g, el(P, kn + (an - kn) * .40 + np.array([0, .030, 0]), (.098, .112, .22), S.rest['shin.L'][:3, [0, 2, 1]]), .08); o['leg'] = k(g, dist(P, kn + np.array([.005, -.012, .008])) - .076, .10)
    b = J['toes.L']; f = k(dist(P, an + [0, .015, -.035]) - .078, cap(P, an + [0, 0, -.04], b + [0, 0, .012], .062, .052), .05); z0 = .036; rho = P - (b - FE * .04).astype(f32); u, v = rho @ FE.astype(f32), rho @ FS.astype(f32); ph = np.degrees(np.arctan2(v, u)); pl = np.sqrt(u * u + v * v)
    for a0, l, w in TOES:
        d = FE * math.cos(math.radians(a0)) + FS * math.sin(math.radians(a0)); q0, q1, q2 = b + FS * w + [0, 0, .002], b + d * l * .52 + FS * w * .7, b + d * l; q1 = np.array([*q1[:2], z0 + .014]); q2 = np.array([*q2[:2], z0 - .004])
        t = k(cap(P, q0, q1, .042, .034), cap(P, q1, q2, .034, .029), .02); t = k(t, el(P, q2 + d * .012, (.066, .066, .034), np.stack([d, np.cross([0, 0, 1], d), [0, 0, 1]], 1)), .035); f = k(f, t, .030)
    web = .365 - .105 * np.abs(np.sin(np.radians((ph + 32) * 180 / 21.4))) ** .8 ; o['foot'] = k(f, np.maximum(np.maximum(np.abs(P[..., 2] - z0 + .004) - .0095, pl - web), np.abs(ph) * .004 - .133), .022); return o


TOES = ((-32, .33, -.030), (-10.5, .455, -.010), (11, .475, .012), (32, .36, .032))      # hind foot: angle, length, base offset


def body_sdf(P):
    Q = mirx(P); o = fields(Q); k = C.smin; d = k(o['torso'], o['arm'], .10); d = k(d, k(o['hand'], o['thumb'], .035), .04); return np.minimum(k(o['torso'], k(o['leg'], o['foot'], .05), .09), d)


def after(V, p, n, w):
    """0 -> 1 across the joint plane through p with normal n, over +-w."""
    return ss((V - p) @ nrm(n), -w, w)


def body_weights(V):
    x = V[:, 0]; Q = mirx(V); o = fields(Q.astype(f32)); o = {k: v.astype(float) for k, v in o.items()}; d_ = lambda b: nrm(JT[b] - J[b]); W = {}
    limb = np.minimum(np.minimum(o['arm'], o['hand']), o['thumb']); ma = ss(o['torso'] - limb, -.05, .10); ma = np.maximum(ma, Q[:, 0] > .75); ml = ss(o['torso'] - np.minimum(o['leg'], o['foot']), -.05, .10); ml = np.where(Q[:, 2] < .62, 1., ml); arm_side = np.minimum(o['arm'], np.minimum(o['hand'], o['thumb'])) < np.minimum(o['leg'], o['foot'])
    ma, ml = ma * arm_side, ml * ~arm_side
    e = after(Q, J['loarm.L'], d_('uparm.L') + d_('loarm.L'), .085); w = after(Q, J['hand.L'] - HF * .05, HF, .11); f1 = after(Q, hp(.215, 0), HF, .085); f2 = after(Q, hp(.42, 0), HF, .102); th = ss(np.minimum(o['hand'], .3) - o['thumb'], -.012, .020) * after(Q, J['thumb.L'], d_('thumb.L'), .05)
    kn = after(Q, J['shin.L'], d_('thigh.L') + d_('shin.L'), .10); an = after(Q, J['foot.L'], d_('shin.L') + d_('foot.L'), .06); to = after(Q, J['toes.L'], FE, .055)
    L = {'uparm': ma * (1 - e), 'loarm': ma * e * (1 - w), 'hand': ma * e * w * (1 - th) * (1 - f1), 'fing1': ma * e * w * (1 - th) * f1 * (1 - f2), 'fing2': ma * e * w * (1 - th) * f1 * f2, 'thumb': ma * e * w * th,
         'thigh': ml * (1 - kn), 'shin': ml * kn * (1 - an), 'foot': ml * kn * an * (1 - to), 'toes': ml * kn * an * to}
    for b, w_ in L.items(): W[b + '.L'] = w_ * (x >= 0); W[b + '.R'] = w_ * (x < 0)
    r = 1 - ma - ml; c = ss(V[:, 2], 1.24, 1.48); h = 1 - ss(V[:, 2], 1.00, 1.24); W['chest'] = r * c; W['hips'] = r * h; W['spine'] = r * (1 - c - h); return W


def body_pigment(V, N):
    Q = mirx(V); M_ = N * np.where(V[:, :1] >= 0, [1., 1, 1], [-1., 1, 1]); o = fields(Q.astype(f32)); lab = np.argmin(np.stack([o['torso'], o['arm'], np.minimum(o['hand'], o['thumb']), o['leg'], o['foot']]), 0); f = lambda v, a: (M_ @ nrm(v) - a) / .55
    b = np.select([lab == 0, lab == 1, lab == 2, lab == 3], [f((0, -1, -.15), -.1), f(HP, .15), f(HP, .15), f((-.55, .55, -.6), .25)], f((0, 0, -1), .1)); b = np.clip(b, -2, 2)
    pad = np.min([dist(Q, hp(.23 + .37 * l + .012, t0 * 1.62)) for t0, l in ((.082, .96), (-.004, 1.06), (-.088, .92))] + [dist(Q, JT['thumb.L'])] + [dist(Q, J['toes.L'] * [1, 1, 0] + [0, 0, .03] + (FE * math.cos(math.radians(a)) + FS * math.sin(math.radians(a))) * l) for a, l, w in TOES], 0)
    rho = Q - (J['toes.L'] - FE * .04); pl = np.hypot(rho @ FE, rho @ FS); ph = np.degrees(np.arctan2(rho @ FS, rho @ FE)); web = (lab == 4) * ss(pl, .11, .21) * (1 - ss(pl, .34, .40)) * ss(np.min([np.abs(ph - a) for a, _, _ in TOES], 0), 4.5, 9.) * (np.abs(ph) < 34)
    thigh = gauss(np.linalg.norm(Q - (J['thigh.L'] * .45 + J['shin.L'] * .55), axis=1), .30) * np.clip(b, 0, 1); bl = np.clip(thigh * .8, 0, 1); pd = np.maximum(ss(pad, .115, .050), .62 * web)
    n = len(V); return dict(belly=b, belly01=np.clip(b, 0, 1) * .5, stripe=np.full(n, -.3), dorsal=np.full(n, .75), blush=bl, lip=np.full(n, .5), pad=pd)


def vnormals(V, F):
    F = np.asarray(F); a = V[F[:, 2]] - V[F[:, 0]]; b = V[F[:, 3]] - V[F[:, 1]]; fn = np.cross(a, b); n = np.zeros_like(V)
    for i in range(4): np.add.at(n, F[:, i], fn)
    return nrm(n)


def build_body(kit):
    V, Q = C.sdf_mesh(body_sdf, (-2.12, -.95, -.03), (2.12, .60, 2.0), .0200); V = C.smooth_mesh(V, Q, 1); V = project(body_sdf, V, 3)
    keep = ~((V[:, 2] > 1.20) & (V[:, 2] < 1.66) & (np.abs(V[:, 0]) < .27) & (fields(mirx(V).astype(f32))['arm'] > .10)); Fk = Q[keep[Q].all(1)]; used = np.zeros(len(V), bool); used[Fk.ravel()] = True; ix = np.cumsum(used) - 1      # the cuirass hides the chest
    N = vnormals(V, Q)[used]; V = V[used]; F = ix[Fk]; ob = kit.add('frogC_body', V, F, 'skin', body_weights(V), body_pigment(V, N), group='body'); m = ob.modifiers.new('Relax', 'CORRECTIVE_SMOOTH'); m.factor = .5; m.iterations = 6; m.smooth_type = 'LENGTH_WEIGHTED'; m.use_only_smooth = False; return ob


def build_tongue(kit):
    def f(P):
        Q = mirx(P); d = C.sd_ellipsoid(Q, (0, -.32, 2.228), (.40, .44, .070)); d = C.smin(d, C.sd_ellipsoid(Q, (0, -.55, 2.262), (.27, .20, .058)), .10); return C.smax(d, -C.sd_capsule(P, (0, -.86, 2.345), (0, -.25, 2.330), .028), .055)
    V, Q = C.sdf_mesh(f, (-.55, -.9, 2.1), (.55, .2, 2.42), .022); kit.add('frogC_tongue', C.smooth_mesh(V, Q, 4), Q, 'tongue', 'jaw', group='head')


def lid_dir(lam, ph): lam, ph = np.broadcast_arrays(lam, ph); return np.stack([np.sin(lam), -np.cos(lam) * np.cos(ph), np.cos(lam) * np.sin(ph)], -1)


def build_lids(kit):
    """Lids are thick spherical shells spanning pole to pole of the eye's lateral axis: any rotation about that axis slides on the eyeball."""
    n = 39; lam = np.radians(np.linspace(-85, 85, n)); th = LID_OUT - LID_IN
    for up in (True, False):
        sg = 1 if up else -1; E0 = LID_U if up else LID_L; ro, ri = (LID_OUT, LID_IN) if up else (LID_OUT - .007, LID_IN); rm, hr = (ro + ri) / 2, (ro - ri) / 2
        # profile from deep behind (outer side) over the rounded rim to the inner side: (angle beyond the edge in degrees, radius)
        back = 150. if up else 95.; outer = [(a, ro + (1 if up else .5) * (-.0048 * gauss(a - 13., 2.0) - .0014 * gauss(a - 21, 2.4) + .0030 * gauss(a - 6., 4.0))) for a in np.concatenate([np.linspace(back, 34, 10), np.linspace(30, 5, 15)])]
        d2 = math.degrees(hr / rm); rim = [(d2 * (1 - math.sin(t)) + .2, rm + hr * math.cos(t)) for t in np.linspace(.0, math.pi, 11)]; inner = [(a, ri) for a in (4, 9, 18, 34)]
        prof = outer + rim + inner; m = len(prof); a = np.array([p[0] for p in prof]); r = np.array([p[1] for p in prof])
        edge = E0 + 2 * np.cos(lam) ** 2 if up else E0 + 1 - 9 * np.cos(lam) ** 2                      # the lower lid arches up in the middle: it smiles when it rises
        ph = np.radians(sg * (edge[None, :] + a[:, None])); D = lid_dir(lam[None, :], ph)
        P0 = D * r[:, None, None]; k = np.repeat(np.concatenate([.30 * ss(np.array([q[0] for q in outer]), 8, 4.5), np.linspace(.35, 1., len(rim)), np.ones(len(inner))]), n)
        cl = edge - 78 + a[:, None] if up else -edge + 34 - a[:, None]; sc = scar_attr(np.broadcast_to(np.degrees(lam), cl.shape), cl, np.ones(cl.shape)).reshape(-1, 3)
        for g, t in ((1, 'L'), (-1, 'R')):
            Re = R.rz(S.K['eye_yaw'] * g); V = (P0 * [1, 1, 1]).reshape(-1, 3) @ Re.T + EYE * [g, 1, 1]; F = grid_faces(m, n, flip=up)
            kit.add(f'frogC_lid{"U" if up else "L"}.{t}', V, F, 'lid', f'lid{"U" if up else "J"}.{t}', {**head_pigment(V), 'rim': k, 'lp': np.repeat(a, n) / 30., 'scar': sc if g < 0 else sc * [1, 1, 0], 'stripe': np.full(len(V), -.3), 'belly': np.full(len(V), -1.), 'belly01': np.zeros(len(V)), 'blush': np.zeros(len(V)), 'dorsal': head_pigment(V)['dorsal'] if up else np.full(len(V), .85)}, group='lids')


def build_tears(kit):
    """A meniscus of tear film along each lower lid; only its reflections are visible."""
    lam = np.radians(np.linspace(-66, 66, 40)); e = np.radians(-(LID_L + 1 - 9 * np.cos(lam) ** 2) + .4); D = lid_dir(lam, e)
    for g, t in ((1, 'L'), (-1, 'R')): Re = R.rz(S.K['eye_yaw'] * g); V, F, uv = tb((D * .4375) @ Re.T + EYE * [g, 1, 1], np.stack([.0085 * np.cos(lam) ** .4, .0060 * np.cos(lam) ** .4], 1), 8, up=(0, -1, 0)); kit.add('frogC_tear.' + t, V, F, 'tear', 'lidJ.' + t, group='eyes')


def add_joy_bones(arm):
    """Happy crescents. The rig's squint moves the lower lid relatively further than a blink does; bones lidJ.L/R (children of lidL.*) measure that
    difference with plain-math drivers and push the lower lid up by another JOY degrees. Blinks, glares and deadpan leave them at rest.
    mcJ.L/R (children of mcorner.*) pull the mouth corners in and down as the jaw opens, so an open mouth is round, not a grin.
    thJ (child of jaw) repeats the throat bulge while following the jaw. Nothing to key."""
    bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT'); eb = arm.data.edit_bones
    def new(n, par, head, tail, z=None): e = eb.new(n); e.head, e.tail = tuple(head), tuple(tail); e.parent = eb[par]; e.use_deform = n[0] != 'z'; z and e.align_roll(z); return e
    new('zh', 'head', (0, 0, 2.9), (0, 0, 3.0)); new('zj', 'jaw', (0, 0, 2.9), (0, 0, 3.0)).roll = eb['zh'].roll
    tr = np.array(S.K['throat'], float); new('thJ', 'jaw', tr, tr + [0, 0, .1], (0, -1, 0))
    for g, t in ((1, 'L'), (-1, 'R')):
        E = EYE * [g, 1, 1]
        for q in 'UL': new(f'z{q}.{t}', f'lid{q}.{t}', E, E + [0, 0, .1])
        new('lidJ.' + t, 'lidL.' + t, E, E + R.rz(S.K['eye_yaw'] * g) @ np.array([0, -.2, 0]), (0, 0, 1))
        mc = np.array(S.K['mcorner'], float) * [g, 1, 1]; new('mcJ.' + t, 'mcorner.' + t, mc, mc + [0, 0, .1], (0, -1, 0))        # axes: x = world x, y = up, z = forward
    for n in ('zU.L', 'zU.R', 'zL.L', 'zL.R'): eb[n].roll = eb['zh'].roll
    bpy.ops.object.mode_set(mode='OBJECT')
    for ch, ax, b0, k in (('scale', 0, 1, .9), ('scale', 1, 1, .8), ('scale', 2, 1, 1.1), ('location', 1, 0, -.06), ('location', 2, 0, .10)):
        d = arm.pose.bones['thJ'].driver_add(ch, ax).driver; d.type = 'SCRIPTED'; v = d.variables.new(); v.name = 's'; v.type = 'TRANSFORMS'; tg = v.targets[0]; tg.id = arm; tg.bone_target = 'throat'; tg.transform_type = 'SCALE_AVG'; tg.transform_space = 'LOCAL_SPACE'; d.expression = f'{b0} + {k} * (s - 1) / .93'
    for t in 'LR':
        pb = arm.pose.bones['lidJ.' + t]; pb.rotation_mode = 'XYZ'; d = pb.driver_add('rotation_euler', 0).driver; d.type = 'SCRIPTED'
        for nm, q in (('u', 'zU.'), ('l', 'zL.')):
            v = d.variables.new(); v.name = nm; v.type = 'ROTATION_DIFF'
            for tg, bn in zip(v.targets, (q + t, 'zh')): tg.id = arm; tg.bone_target = bn
        d.expression = f'radians({JOY}) * smoothstep(radians(1.0), radians(4.4), l - .436 * u)'
        for ax, k in ((0, -.115 if t == 'L' else .115), (1, -.085)):
            d = arm.pose.bones['mcJ.' + t].driver_add('location', ax).driver; d.type = 'SCRIPTED'; v = d.variables.new(); v.name = 'j'; v.type = 'ROTATION_DIFF'
            for tg, bn in zip(v.targets, ('zj', 'zh')): tg.id = arm; tg.bone_target = bn
            d.expression = f'{k} * smoothstep(0., .26, j)'


def eye_shape(al, inner):
    """Radius of the eye at polar angle al (rad) from the gaze axis: clear shell with a corneal bulge, or the opaque iris/sclera inside it."""
    d = np.degrees(al); shell = ER + .020 * ss(d, 60, 8)
    if not inner: return shell
    return np.where(d > IRIS + 5, ER * .986, ER * (.986 - .012 * gauss(d - IRIS - 2, 3.) - .115 * ss(d, IRIS + 4, 14)))


def build_eyes(kit):
    for g, t in ((1, 'L'), (-1, 'R')):
        Re = R.rz(S.K['eye_yaw'] * g); E = EYE * [g, 1, 1]
        for nm, inner, rings, seg, amax in (('eye', True, 34, 72, 100), ('cornea', False, 26, 64, 104)):
            al = np.radians(np.linspace(0, 1, rings) ** .95 * amax); b = np.linspace(0, 2 * np.pi, seg, endpoint=False); al[0] = 1e-3; r = eye_shape(al, inner)
            D = np.stack([np.sin(al)[:, None] * np.cos(b), np.broadcast_to(-np.cos(al)[:, None], (rings, seg)), np.sin(al)[:, None] * np.sin(b)], -1); L = D * r[:, None, None]
            F = grid_faces(rings, seg, close=True, flip=True); loc = np.stack([D[..., 0], np.broadcast_to(np.degrees(al)[:, None] / 90, (rings, seg)), D[..., 2]], -1)
            ob = kit.add(f'frogC_{nm}.{t}', L.reshape(-1, 3) @ Re.T + E, F, 'eye' if inner else 'cornea', 'eye.' + t, dict(ep=loc.reshape(-1, 3)), group='eyes')
            if inner: ob['pupil'] = 1.0


def tb(P, r, sides=8, up=None, caps=True):
    """Tube along P with a duplicated seam column (continuous uv: u = 0..1 around, v = arc length). r: scalar, (n,), (n,2) or one (thickness along up, width) pair."""
    P = np.asarray(P, float); n = len(P); r = np.tile(np.asarray(r, float), (n, 1)) if isinstance(r, (list, tuple)) and len(r) == 2 else np.asarray(r, float); r = np.broadcast_to(r[..., None] if r.ndim == 1 else r, (n, 2))
    T = nrm(np.gradient(P, axis=0)); u = np.asarray(up if up is not None else ((0, 0, 1) if abs(T[0][2]) < .9 else (1, 0, 0)), float); U = [nrm(u - T[0] * (u @ T[0]))]
    for i in range(1, n): U.append(nrm(U[-1] - T[i] * (U[-1] @ T[i])))
    U = np.array(U); W = np.cross(T, U); a = np.linspace(0, 2 * np.pi, sides + 1); V = (P[:, None] + U[:, None] * (np.cos(a)[None] * r[:, :1])[..., None] + W[:, None] * (np.sin(a)[None] * r[:, 1:])[..., None]).reshape(-1, 3)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); uv = np.stack([np.tile(a / (2 * np.pi), n), np.repeat(d, sides + 1)], 1); F = [tuple(f) for f in grid_faces(n, sides + 1)]
    if caps: F += [tuple(range(sides - 1, -1, -1)), tuple(range((n - 1) * (sides + 1), n * (sides + 1) - 1))]
    return V, F, uv


class Batch:
    """Accumulates small rigid pieces into one mesh with several materials and vertex groups."""
    def __init__(s): s.V, s.F, s.fm, s.W, s.at, s.uv, s.mats, s.n = [], [], [], {}, {'edge': [], 'rnd': []}, [], [], 0

    def add(s, V, F, mat, w, edge=0., rnd=.5, uv=None):
        V = np.asarray(V, float); n = len(V); mi = s.mats.index(mat) if mat in s.mats else (s.mats.append(mat) or len(s.mats) - 1); s.V.append(V); F = F.tolist() if isinstance(F, np.ndarray) else F
        s.F += [[int(i) + s.n for i in f] for f in F]; s.fm += [mi] * len(F); s.at['edge'].append(np.broadcast_to(np.asarray(edge, float), (n,))); s.at['rnd'].append(np.broadcast_to(np.asarray(rnd, float), (n,))); s.uv.append(np.zeros((n, 2)) if uv is None else np.asarray(uv, float))
        for b, q in ({w: 1.} if isinstance(w, str) else w).items(): s.W.setdefault(b, []).append((s.n, np.broadcast_to(np.asarray(q, float), (n,))))
        s.n += n

    def build(s, kit, name, group, smooth=True):
        W = {}
        for b, L in s.W.items():
            w = np.zeros(s.n)
            for o, q in L: w[o:o + len(q)] = q
            W[b] = w
        return kit.add(name, np.concatenate(s.V), s.F, s.mats, W, {k: np.concatenate(v) for k, v in s.at.items()}, uv=np.concatenate(s.uv), fmat=s.fm, group=group, smooth=smooth)


def plate(w, h, th, rng, top=.45, bot=.16, n=16, dome=.012, chip=.35):
    """One hand-cut lamella in its own plane: rounded shoulders, soft bevel, the odd chipped corner. Returns (u,v,offset) points, faces, edge mask, uv. v=0 is the bottom."""
    c = []
    for cx, cy, r, a0 in ((1, 1, top, 0), (-1, 1, top, 90), (-1, -1, bot, 180), (1, -1, bot, 270)):
        for a in np.linspace(a0, a0 + 90, n // 4): R_ = r * w * .5; c.append((cx * (w / 2 - R_) + R_ * math.cos(math.radians(a)), cy * (h / 2 - R_) + R_ * math.sin(math.radians(a))))
    O = np.array(c); m = len(O)
    if rng.random() < chip: i = rng.integers(m); O[i] *= rng.uniform(.84, .93); O[(i + 1) % m] *= rng.uniform(.90, .98)
    rings = [(.0, dome), (.55, dome * .72), (.90, dome * .20 + .001), (1., -.004), (1., -th)]; V = [[0, 0, dome]]; e = [0.]
    for k, z in rings[1:]: V += [[*q, z] for q in O * k]; e += [{.55: .0, .90: .55, 1.: 1.}[k]] * m
    F = [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)]; F += [(1 + r * m + i, 1 + (r + 1) * m + i, 1 + (r + 1) * m + (i + 1) % m, 1 + r * m + (i + 1) % m) for r in range(3) for i in range(m)]
    V = np.array(V); V[:, 1] += h / 2; return V, F, np.array(e), V[:, :2].copy()


class Shell:
    """A gently curved sheet to mount plates on: pos(u, v) with u = width (cm, + = towards his left seen from outside front), v = height."""
    def __init__(s, pos): s.pos = pos
    def frame(s, u, v, e=.004):
        p = s.pos(u, v); du = s.pos(u + e, v) - s.pos(u - e, v); dv = s.pos(u, v + e) - s.pos(u, v - e); n = np.cross(du, dv); return p, n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)
    def place(s, L, u0, v0, off=0., yaw=0., roll=0.):
        """Map plate-local points (u, v, offset) onto the sheet, turned by yaw about the vertical axis so neighbours overlap."""
        cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll)); lu, lv = L[:, 0] * cr - L[:, 1] * sr, L[:, 0] * sr + L[:, 1] * cr; p, n = s.frame(u0 + lu, v0 + lv); return p + n * (off + L[:, 2] + lu * math.tan(math.radians(yaw)))[:, None]


def lame_rows(B, sh, rows, pitch, width, w, h, rng, bone, off=.0, step=.010, cords=True, xrow=True, hemp=(), every=1):
    """Rows of laced lamellae on a Shell. rows = [(v_bottom, half width)] from the bottom up; upper rows overlap the lower ones."""
    for r, (v0, hw) in enumerate(rows):
        n = max(2, int(round(2 * hw / width))); us = (np.arange(n) - (n - 1) / 2) * (2 * hw / n); bn = bone(r) if callable(bone) else bone; o = off + step * r; pw = 2 * hw / n * 1.24
        for i, u in enumerate(us):
            L, F, e, uv = plate(pw, h, .016, rng); rnd = rng.random(); B.add(sh.place(L, u + rng.normal(0, .0015), v0 + rng.normal(0, .0025), o + rng.normal(0, .0012), 5.5, rng.normal(0, 1.1)), F, 'lacquer', bn, e, rnd, uv + [rnd * 7, i * .37 + r * 1.7])
            if cords and r > 0 and (i + r) % every == 0:               # the lacing: paired cords climb over each lower edge into the plate
                for k in (-1, 1):
                    uu = u + k * pw * .13; pts = [(uu, -.012, -.006), (uu, -.010, .012), (uu, .012, .019), (uu + k * .002, .042, .021), (uu + k * .003, .064, .017), (uu + k * .003, .074, .0)]; q = np.concatenate([sh.place(np.array([[0, y, z]]), x, v0, o) for x, y, z in pts])
                    V, Fc, uvc = tb(smooth_path(q, 8), (.0075, .0108), 5, up=sh.frame(u, v0 + .03)[1].reshape(-1)); B.add(V, Fc, 'hemp' if (r, i) in hemp else 'cord', bn, 0, rng.random(), uvc)
            if xrow and r == 0:                                        # cross stitches along the lowest row
                for k in (-1, 1): q = np.concatenate([sh.place(np.array([[x * k * pw * .27, .045 + .030 * x, z]]), u, v0, o) for x, z in ((-1, .000), (-.8, .016), (0, .021 + .006 * k), (.8, .016), (1, .000))]); V, Fc, uvc = tb(smooth_path(q, 6), (.0060, .0092), 5, up=sh.frame(u, v0 + .03)[1].reshape(-1)); B.add(V, Fc, 'cord', bn, 0, rng.random(), uvc)


def smooth_path(P, n):
    """Catmull-Rom resample of a polyline to n points."""
    P = np.asarray(P, float); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); t = np.linspace(0, len(P) - 1, n); i = np.minimum(t.astype(int), len(P) - 2); u = (t - i)[:, None]; a, b, c, d = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
    return .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)


def loop_path(P, n):
    """Closed Catmull-Rom loop, resampled evenly."""
    P = np.asarray(P, float); m = len(P); t = np.linspace(0, m, 12 * m, endpoint=False); i = t.astype(int); u = (t - i)[:, None]; a, b, c, d = P[(i - 1) % m], P[i % m], P[(i + 1) % m], P[(i + 2) % m]
    X = .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3); X = np.vstack([X, X[:1]]); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]); return np.stack([np.interp(np.linspace(0, s[-1], n, endpoint=False), s, X[:, k]) for k in range(3)], 1)


def loop_tube(P, sec, twist=0., up=(0, 0, 1)):
    """Sweep a section fn(angles, s, twist angle) -> (radius, x scale, y scale) around a closed loop P (n,3). `twist` = whole turns over the loop. Seams are duplicated so uv runs on. Returns V, F, uv."""
    n = len(P); T = nrm(np.roll(P, -1, 0) - np.roll(P, 1, 0)); up = np.broadcast_to(np.asarray(up, float), (n, 3)); X = nrm(np.cross(up, T)); Y = np.cross(T, X); m = sec['m']; a = np.linspace(0, 2 * np.pi, m + 1); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1))]); V, uv = [], []
    for i in range(n + 1): k = i % n; r, sx, sy = sec['fn'](a, s[i] if i < n else 0., 2 * np.pi * twist * i / n); V.append(P[k] + X[k] * (np.cos(a) * r * sx)[:, None] + Y[k] * (np.sin(a) * r * sy)[:, None]); uv.append(np.stack([a / (2 * np.pi), np.full(m + 1, s[i])], 1))
    return np.concatenate(V), grid_faces(n + 1, m + 1, flip=True), np.concatenate(uv)


def rope_sec(r, lobes=3, m=20, k=.24, pw=.62, flat=1.):
    return dict(m=m, fn=lambda a, s, tw: (r * (1 - k + k * np.abs(np.sin(lobes / 2 * (a - tw))) ** pw), 1., flat))


# ---- the cuirass
def do_section(z): zz = [1.08, 1.18, 1.32, 1.46, 1.60, 1.72, 1.82, 1.90]; return np.interp(z, zz, [.452, .466, .490, .502, .498, .474, .436, .415]), np.interp(z, zz, [.412, .426, .440, .440, .425, .398, .364, .35])
_th = np.linspace(-np.pi, np.pi, 1441)
def do_pos(u, z):
    """u = arc length around the cuirass from the front centre (+ = his left)."""
    u, z = np.broadcast_arrays(np.asarray(u, float), np.asarray(z, float)); a, b = do_section(1.45); s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(a * np.sin(_th)), np.diff(b * np.cos(_th))))]); s -= s[720]; th = np.interp(u, s, _th); A_, B_ = do_section(z); return np.stack([A_ * np.sin(th), .02 - B_ * np.cos(th), z], -1)


DO = Shell(do_pos); DO_L = 2.96                         # full circumference
SPIN = {0: {'spine': .85, 'chest': .15}, 1: {'spine': .4, 'chest': .6}}


def build_do(kit):
    rng = np.random.default_rng(11); B = Batch(); hw = DO_L / 2
    lame_rows(B, DO, [(1.115, hw), (1.245, hw), (1.375, hw)], .13, .118, None, .172, rng, lambda r: SPIN.get(r, 'chest'), off=.012, step=.011, hemp={(1, 9), (1, 11), (2, 20)}, every=2)
    for c, sg in ((0., 1), (DO_L / 2, -1)):              # breast and back rise between the arms
        sh = Shell(lambda u, v, c=c: do_pos(u + c - DO_L * (np.asarray(u) + c > DO_L / 2), v)); lame_rows(B, sh, [(1.375, .01), (1.505, .47), (1.635, .40)], .13, .118, None, .172, rng, 'chest', off=.012 + .022, step=.011, xrow=False, every=2)
        # top plate, gold-rimmed
        n = 25; us = np.linspace(-.37, .37, n); top = 1.845 - .055 * np.abs(us / .37) ** 2.2 * 1.3; vs = np.linspace(0, 1, 5); G = np.stack([sh.place(np.stack([us, 1.735 + (top - 1.735) * v, np.full(n, .050)], 1), 0, 0) for v in vs]); Gi = np.stack([sh.place(np.stack([us, 1.735 + (top - 1.735) * v, np.full(n, .028)], 1), 0, 0) for v in vs]); V = np.concatenate([G.reshape(-1, 3), Gi.reshape(-1, 3)]); F = np.concatenate([grid_faces(5, n), grid_faces(5, n, off=5 * n, flip=True)])
        e = np.tile((np.maximum(np.abs(us[None]) / .37, np.abs(vs[:, None] * 2 - 1)) ** 6).ravel(), 2); B.add(V, F, 'lacquer', 'chest', e, .4, np.tile(np.stack([np.tile(us, 5), np.repeat(vs * .1, n)], 1), (2, 1)))
        rim = np.concatenate([(G[0] + Gi[0]) / 2, ((G[:, -1] + Gi[:, -1]) / 2)[1:], ((G[-1] + Gi[-1]) / 2)[::-1][1:], ((G[:, 0] + Gi[:, 0]) / 2)[::-1][1:-1]]); P = loop_path(rim[::2], 110); V, F, uv = loop_tube(P, dict(m=8, fn=lambda a, s, tw: (.0175, 1., 1.)), up=nrm(P - [0, .02, 0]) * [1, 1, 0]); B.add(V, F, 'gold', 'chest', 0, .5, uv)
    # the crest: a slice of narutomaki in gold on a lacquered disc
    sh = DO; zc, R0 = 1.575, .128; m = 40; a = np.linspace(0, 2 * np.pi, m, endpoint=False); L = [[0, 0, .078]]; e = [0.]
    for k, o in ((.5, .076), (.9, .070), (1., .060), (1.0, .030)): L += [[k * R0 * math.cos(t), k * R0 * math.sin(t), o] for t in a]; e += [.9 if k >= .9 else 0] * m
    F = [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)] + [(1 + r * m + i, 1 + (r + 1) * m + i, 1 + (r + 1) * m + (i + 1) % m, 1 + r * m + (i + 1) % m) for r in range(3) for i in range(m)]; L = np.array(L); B.add(sh.place(L, 0, zc), F, 'lacquer', 'chest', np.array(e) * .7, .7, L[:, :2])
    for V, F, uv in mon(R0): B.add(sh.place(V, 0, zc, .072), F, 'gold', 'chest', 0, .5, uv)
    # shoulder straps with cord toggles
    for g in (1, -1):
        q = smooth_path([(.25 * g, -.402, 1.80), (.285 * g, -.335, 1.885), (.31 * g, -.16, 1.925), (.315 * g, .06, 1.93), (.29 * g, .27, 1.895), (.25 * g, .405, 1.80)], 18); V, F, e, uv = strap(q, .062, .016, (g * .25, 0, 1)); B.add(V, F, 'leather', 'chest', e, .3 + .2 * g, uv)
        for y, z in ((-.409, 1.79),): V, F, uv = tb(smooth_path([(.21 * g, y - .012, z - .012), (.23 * g, y - .035, z), (.27 * g, y - .035, z + .004), (.292 * g, y - .008, z - .008)], 9), .013, 8); B.add(V, F, 'cord', 'chest', 0, .6, uv)
    B.build(kit, 'frogC_do', 'armour')
    # rolled cloth collar: the head sits in it like an egg in a cup
    K = Batch(); P = loop_path([(.455 * math.sin(t), .02 - .395 * math.cos(t), 1.872 + .018 * math.cos(2 * t) - .022 * math.cos(t)) for t in np.linspace(0, 2 * np.pi, 14, endpoint=False)], 90); V, F, uv = loop_tube(P, dict(m=14, fn=lambda a, s, tw: (.058 * (1 + .10 * np.sin(a * 3 + s * 5.2) + .05 * np.sin(s * 23 + a * 2)), .85, 1.15)), up=(0, 0, 1)); K.add(V, F, 'indigo', 'chest', 0, .4, uv * [.36, 1]); K.build(kit, 'frogC_collar', 'cloth')


def mon(R0):
    """The narutomaki crest as flat raised wire: a scalloped ring and a spiral. Local (u, v, offset)."""
    out = []; t = np.linspace(0, 2 * np.pi, 64, endpoint=False); r = R0 * (.84 + .035 * np.cos(12 * t)); V, F, uv = loop_tube(np.stack([r * np.cos(t), r * np.sin(t), 0 * t], 1), dict(m=8, fn=lambda a, s, tw: (.0095, 1., 1.)), up=(0, 0, 1)); out.append((V, F, uv))
    t = np.linspace(0, 1, 60); a = -.6 + t * 2 * np.pi * 1.95; r = R0 * (.03 + .60 * t); w = .0125 * np.minimum(1, np.minimum(t, 1 - t) * 9 + .35); V, F, uv = tb(np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1), np.stack([w, w * .8], 1), 8, up=(0, 0, 1)); out.append((V, F, uv)); return out


def strap(P, hw, th, up):
    """Flat strap along P: half width hw, thickness th; `up` = outward face direction."""
    n = len(P); T = nrm(np.gradient(P, axis=0)); up = np.broadcast_to(np.asarray(up, float), (n, 3)); X = nrm(np.cross(T, up)); N = np.cross(X, T); sec = [(-1, 0), (-.93, .5), (0, .62), (.93, .5), (1, 0), (.93, -.5), (0, -.5), (-.93, -.5)]; m = len(sec); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); hw = np.broadcast_to(hw, (n,))
    V = np.stack([P + X * (a * hw)[:, None] + N * b * th for a, b in sec], 1).reshape(-1, 3); F = [tuple(f) for f in grid_faces(n, m, close=True, flip=True)] + [tuple(range(m)), tuple(range(n * m - 1, (n - 1) * m - 1, -1))]; return V, F, np.tile([1., .6, 0, .6, 1., .6, 0, .6], n), np.stack([np.tile([a for a, _ in sec], n) * np.repeat(hw, m), np.repeat(s, m)], 1)


# ---- hinged plates
def build_sode(kit):
    rng = np.random.default_rng(5); B = Batch(); tilt = math.radians(27)
    for g, t in ((1, 'L'), (-1, 'R')):
        h = S.HG['sode.' + t]; p = np.array(h['p'], float) + [.012 * g, 0, .015]
        def pos(u, v, g=g, p=p):                        # wraps round the arm like a roof tile; u runs along -y*g so that normals point out
            u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float)); c = .055 * (u / .26) ** 2; d = -v; return np.stack([p[0] + g * (d * math.sin(tilt) - c * 1.5 + .030 * np.sin(np.clip(d / .46, 0, 1) * np.pi)), p[1] + u * g, p[2] - d * math.cos(tilt) - c * .4], -1)
        sh = Shell(pos); k = 'sode.' + t; hw = .235; lame_rows(B, sh, [(-.475, hw * 1.10), (-.36, hw * 1.06), (-.245, hw * 1.02), (-.13, hw)], .115, .118, None, .150, rng, k, off=.012, step=.009, hemp={(2, 1), (2, 2), (3, 2)} if t == 'R' else set())
        n = 17; us = np.linspace(-hw * 1.06, hw * 1.06, n); vs = np.linspace(-.035, .035, 4); G = np.stack([sh.place(np.stack([us, np.full(n, v), np.full(n, .058)], 1), 0, 0) for v in vs]); Gi = np.stack([sh.place(np.stack([us, np.full(n, v), np.full(n, .034)], 1), 0, 0) for v in vs]); V = np.concatenate([G.reshape(-1, 3), Gi.reshape(-1, 3)]); B.add(V, np.concatenate([grid_faces(4, n), grid_faces(4, n, off=4 * n, flip=True)]), 'lacquer', k, .2, .6, np.tile(np.stack([np.tile(us, 4), np.repeat(vs, n)], 1), (2, 1)))
        rim = np.concatenate([(G[0] + Gi[0]) / 2, ((G[-1] + Gi[-1]) / 2)[::-1]]); P = loop_path(rim[::2], 80); V, F, uv = loop_tube(P, dict(m=8, fn=lambda a, s, tw: (.0165, 1., 1.)), up=(g, 0, .4)); B.add(V, F, 'gold', k, 0, .5, uv)
        for u in (-.10, .10):                            # hanging cords to the shoulder strap
            q = sh.place(np.array([[0, .02, .062]]), u, 0)[0]; e = np.array([.33 * g, q[1] * .8, 1.93]); V, F, uv = tb(smooth_path([q, q + [-.02 * g, 0, .045], (q + e) / 2 + [0, 0, .045], e], 10), .012, 6); f = np.linspace(1, 0, 10).repeat(7); B.add(V, F, 'cord', {k: f, 'chest': 1 - f}, 0, .5, uv)
    B.build(kit, 'frogC_sode', 'armour')


def build_skirt(kit):
    rng = np.random.default_rng(8); B = Batch()
    for k, w0, w1, H, tl, cv in (('skirt.F', .150, .175, .345, 5, .02), ('skirt.B', .215, .27, .44, 12, .04), ('skirt.L', .200, .250, .40, 16, .05), ('skirt.R', .200, .250, .42, 16, .05)):
        h = S.HG[k]; o = np.array(h['out'], float); p = np.array(h['p'], float) + o * .035 + [0, 0, .02]; side = np.cross([0, 0, 1.], o); tn = math.radians(tl)
        def pos(u, v, o=o, p=p, side=side, tn=tn, cv=cv, H=H): u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float)); d = -v; c = cv * (u / .22) ** 2; return p + side * u[..., None] + o * (d * math.sin(tn) - c + .02 * np.sin(np.clip(d / H, 0, 1) * np.pi))[..., None] + np.array([0, 0, 1.]) * (-d * math.cos(tn))[..., None]
        n = 2 if k == 'skirt.F' else 3; pc = (H - .15) / n; rows = [(-H + pc * i, w1 + (w0 - w1) * i / (n - 1)) for i in range(n)]; lame_rows(B, Shell(pos), rows, pc, .115, None, .155, rng, k, off=.010, step=.010, hemp={(1, 0), (2, 1)} if k == 'skirt.R' else ({(1, 1)} if k == 'skirt.F' else set()))
        for u in np.linspace(-w0 * .7, w0 * .7, 4):      # suspension cords from the belt
            q = Shell(pos).place(np.array([[0, 0, .034]]), u, -H + pc * (n - 1) + .10)[0]; e = p + side * u * .92 - o * .02 + [0, 0, .055]; V, F, uv = tb(smooth_path([q, (q + e) / 2 + o * .018, e], 8), .0125, 6); f = np.linspace(1, 0, 8).repeat(7); B.add(V, F, 'cord', {k: f, 'hips': 1 - f}, 0, rng.random(), uv)
    B.build(kit, 'frogC_skirt', 'armour')


# ---- belt, wraps, ribbons
def ring_xy(a, b, z, n, cy=.03, wob=None): t = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.stack([a * np.sin(t), cy - b * np.cos(t), z + (0 * t if wob is None else wob(t))], 1)


def ribbon(chain, hw, th, tip=.0, lead=.0, seed=0, ns=5, wrinkle=.012):
    """Cloth strip along a bone chain with thickness, soft folds and smooth weights. Returns V, F, W, uv, edge."""
    c = S.CH[chain]; n, L = c['n'], c['seg']; rng = np.random.default_rng(seed); rows = n * ns + 1; m = 9; s = np.linspace(-lead, n * L, rows + (2 if lead else 0)); rows = len(s); ph = rng.uniform(0, 6, 4); P0, X, N = [], [], []
    for q in s:
        i = int(np.clip(q / L, 0, n - 1)); f = S.rest[f'{chain}.{i}']; P0.append(R.ap(f, (0, q - i * L, 0))); X.append(f[:3, 0]); N.append(f[:3, 2])
    P0, X, N = map(np.array, (P0, X, N)); u = np.linspace(-1, 1, m); t = np.clip(s / (n * L), 0, 1); w = hw(t); V, uv = [], []
    for side in (1, -1):
        for i in range(rows): fold = wrinkle * (np.sin(u * 2.6 + s[i] * 5.5 + ph[0]) + .6 * np.sin(u * 4.4 - s[i] * 8. + ph[1])) * min(1, .3 + t[i]); V.append(P0[i] + X[i] * (u * w[i] + .010 * math.sin(s[i] * 7 + ph[2]))[:, None] + N[i] * (fold + side * th / 2 * (1 - .55 * np.abs(u) ** 6))[:, None]); uv.append(np.stack([u * w[i], np.full(m, s[i])], 1))
    V, uv = np.concatenate(V), np.concatenate(uv); F = [*grid_faces(rows, m), *grid_faces(rows, m, off=rows * m, flip=True)]
    for a, b in ((0, 1),):
        for i in range(rows - 1): o = rows * m; F += [(i * m, (i + 1) * m, o + (i + 1) * m, o + i * m), (i * m + m - 1, o + i * m + m - 1, o + (i + 1) * m + m - 1, (i + 1) * m + m - 1)]
        for j in range(m - 1): o = rows * m; k = (rows - 1) * m; F += [(k + j, k + j + 1, o + k + j + 1, o + k + j), (j, o + j, o + j + 1, j + 1)]
    q = np.tile(np.repeat(s, m), 2) / L - .5; W = {f'{chain}.{i}': np.clip(1 - np.abs(np.clip(q, 0, n - 1) - i), 0, 1) for i in range(n)}; return V, [tuple(map(int, f)) for f in F], W, uv, np.tile(np.abs(u) ** 4, rows * 2)


def fray(B, chain, hw, mat, seed, uv0=0.):
    """Loose threads at the end of a ribbon."""
    c = S.CH[chain]; i = c['n'] - 1; f = S.rest[f'{chain}.{i}']; rng = np.random.default_rng(seed + 50)
    for u in np.linspace(-.92, .92, 13):
        l = rng.uniform(.05, .15); a = np.array([u * hw, c['seg'] - .02, 0]); d = np.array([u * .25 + rng.normal(0, .25), 1., rng.normal(0, .3)]); P = np.array([R.ap(f, a + d * l * t + np.array([rng.normal(0, .012), 0, rng.normal(0, .012)]) * t * 2) for t in (0, .33, .66, 1.)]); V, F, uv = tb(P, np.linspace(.0062, .0025, 4), 4); B.add(V, F, mat, f'{chain}.{i}', .3, rng.random(), uv * [.02, 1])


def head_snap(P, off): Q = project(lambda p: head_skin(p, False), np.asarray(P, float), 14, .06); return Q.astype(float) + nrm(grad(lambda p: head_skin(p, False), Q)) * off


def crest(B, c, r, R0=.120, tilt=19.):
    """The one good thing he owns: a hammered iron narutomaki crest, bound to the headband with hemp."""
    t = math.radians(tilt); N = np.array([0, -math.cos(t), math.sin(t)]); Y = np.array([0, math.sin(t), math.cos(t)]); X = np.array([1., 0, 0]); o = np.array([0, c[1], c[2]]) + N * (r + .022) + Y * .052; put = lambda V: o + X * V[:, :1] + Y * V[:, 1:2] + N * V[:, 2:3]; seg = 96; a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    prof = np.array([(.002, .0230), (.25, .0222), (.50, .0190), (.72, .0140), (.86, .0100), (.95, .0050), (.995, -.0020), (1., -.0100), (.97, -.0170), (.88, -.0200), (.4, -.0200), (.002, -.0200)]); rr = R0 * prof[:, :1] * (1 + .055 * np.cos(12 * a) * ss(prof[:, :1], .45, 1.)); dent = .0016 * np.sin(rr * 95 + 3 * a) * np.sin(5 * a + rr * 60) * (prof[:, 1:] > .008)
    V = np.stack([rr * np.cos(a), rr * np.sin(a), prof[:, 1:] + dent + 0 * a], -1).reshape(-1, 3); edge = np.repeat(ss(prof[:, 0], .80, .98) * (prof[:, 1] > -.015), seg); B.add(put(V), grid_faces(len(prof), seg, close=True, flip=True), 'iron', 'head', edge, .5, V[:, :2])
    for k, (V, F, uv) in enumerate(mon(R0 * (1.10 if CREST else 1.))): V = V * [1, 1, 1.15]; q = np.hypot(V[:, 0], V[:, 1]) / R0; V[:, 2] += np.interp(q, prof[:7, 0], prof[:7, 1]) + .001; B.add(put(V), F, 'gold', 'head', .3, .4, uv)
    for g in (1, -1):                                       # two turns of cord on either side, round the rope and over the edge of the disc
        for j, x in enumerate((.074, .099)):
            u = np.linspace(0, 2 * np.pi, 40, endpoint=False); q = np.stack([g * (x + .006 * np.sin(u + j)), c[1] - .012 + (r + .024) * np.cos(u) * 1.02, c[2] + .020 + (r + .012) * np.sin(u) * 1.02], 1); V, F, uv = loop_tube(q, rope_sec(.0125, 2, 12, .28), twist=9, up=(1, 0, 0)); B.add(V, F, 'hemp', 'head', .2, .5, uv)


CREST = 1


def build_hachimaki(kit):
    B = Batch(); r = .078; tw, nr, m = 14, 180, 22; half = [(0, -.20, 3.03), (.15, -.16, 3.03), (.30, .05, 3.05), (.50, .24, 3.02), (.76, .29, 2.90), (.96, .32, 2.68), (.96, .52, 2.52), (.70, .75, 2.49), (.36, .87, 2.53)]
    ctl = half + [(0, .90, 2.55)] + [(-x, y, z) for x, y, z in half[:0:-1]]; P = head_snap(loop_path(head_snap(ctl, 0), 56), r * .60)
    for _ in range(3): P = (np.roll(P, 1, 0) + 2 * P + np.roll(P, -1, 0)) / 4
    P = loop_path(P, nr); N = nrm(grad(lambda p: head_skin(p, False), P)).astype(float); V, F, uv = loop_tube(P, rope_sec(r, 2, m, .30, .70, .96), twist=tw, up=N); ang = np.tile(np.linspace(0, 2 * np.pi, m + 1), nr + 1); tws = 2 * np.pi * tw * np.repeat(np.arange(nr + 1), m + 1) / nr; g = np.abs(np.sin(ang - tws)); uv[:, 0] = (uv[:, 0] - tws / (2 * np.pi)) * .46
    B.add(V, F, 'cloth', 'head', ss(g, .72, 1.) * .8, .45, uv)
    crest(B, P[np.argmin(np.where(P[:, 1] < .1, np.abs(P[:, 0]), 9))], r)
    # knot: a fat overhand turn with two stubs
    k = np.array([.02, .905, 2.575]); t = np.linspace(0, 2 * np.pi, 44, endpoint=False); q = np.stack([.095 * np.cos(t) * (1 + .15 * np.sin(2 * t)), .055 + .050 * np.sin(2 * t), .085 * np.sin(t)], 1) + k; V, F, uv = loop_tube(q, dict(m=16, fn=lambda a, s, tw: (.052 * (1 + .10 * np.sin(3 * a + s * 14) + .05 * np.sin(a * 5 - s * 9)), 1., 1.)), up=(0, 1, .2)); B.add(V, F, 'cloth', 'head', .35, .55, uv * [.33, 1])
    q = smooth_path(k + np.array([(-.06, .02, .07), (-.02, .09, .055), (.03, .115, .0), (.01, .08, -.06), (-.03, .02, -.075)]), 14); V, F, uv = tb(q, (.050, .038), 14); B.add(V, F, 'cloth', 'head', .4, .6, uv * [.3, 1])
    for ch, hw, sd in (('tailA', .092, 3), ('tailB', .084, 9)):
        f = lambda t, hw=hw: hw * (.42 + .58 * ss(t, .0, .16)) * (1 - .16 * ss(t, .55, 1.)); V, F, W, uv, e = ribbon(ch, f, .017, seed=sd, lead=.06); w0 = ss(uv[:, 1], .05, -.05); W = {b: w * (1 - w0) for b, w in W.items()}; W['head'] = w0; B.add(V, F, 'cloth', W, e * .8, .4, uv); fray(B, ch, hw * .84, 'cloth', sd)
    B.build(kit, 'frogC_hachimaki', 'cloth')


def build_belt(kit):
    B = Batch(); folds = lambda a, s, tw: (.105 * (np.abs(np.cos(a)) ** 1.0 * .32 + np.abs(np.sin(a)) ** .8 * .86 + .06), 1., 1.)
    P = ring_xy(.455, .418, 1.055, 90); V, F, uv = loop_tube(P, dict(m=22, fn=lambda a, s, tw: (.040 + .055 * np.abs(np.sin(a)) ** 1.4 + .006 * np.sin(a * 9 + 3 * np.sin(s * 2.2)) + .003 * np.sin(s * 11 + a * 4), .95, 1.12)), up=(0, 0, 1)); B.add(V, F, 'indigo', 'hips', 0, .5, uv * [.42, 1])
    for z, a, b, tw, r in ((1.085, .505, .466, 25, .034), (1.018, .510, .471, 26, .034)):      # hemp rope, twice round
        P = ring_xy(a, b, z, 230, wob=lambda t, z=z: .010 * np.sin(2 * t + z * 40) - .012 * np.cos(t - 5.4) * (z < 1.05)); V, F, uv = loop_tube(P, rope_sec(r, 3, 15, .30, .75), twist=tw, up=(0, 0, 1)); B.add(V, F, 'hemp', 'hips', 0, .5, uv)
    k = np.array([-.400, -.355, 1.045]); d = nrm([-.66, -.75, 0]); T = np.array([-d[1], d[0], 0]); up = np.array([0, 0, 1.])
    for sgn in (1, -1): t = np.linspace(0, 1, 40); q = k + d * (.045 + .035 * np.sin(np.pi * t))[:, None] + T * (sgn * .085 * np.cos(np.pi * t))[:, None] + up * (.055 * np.cos(np.pi * t))[:, None]; V, F, uv = tb(q, .034 * (1 + .12 * np.sin(np.linspace(0, 40, 40))), 10); B.add(V, F, 'hemp', 'hips', 0, .5, uv)
    for ch, hw, sd in (('sashA', .080, 21), ('sashB', .070, 33)): f = lambda t, hw=hw: hw * (.55 + .45 * ss(t, 0, .2)); V, F, W, uv, e = ribbon(ch, f, .018, seed=sd, ns=6, lead=.05, wrinkle=.008); w0 = ss(uv[:, 1], .04, -.04); W = {b: w * (1 - w0) for b, w in W.items()}; W['hips'] = w0; B.add(V, F, 'indigo', W, e, .5, uv + [.3 * sd, 0]); fray(B, ch, hw, 'indigo', sd)
    # wrist wraps: cloth strip wound over the lower forearm, tied off with hemp
    for g, t in ((1, 'L'), (-1, 'R')):
        a, b = J['loarm.L'] * [g, 1, 1], J['hand.L'] * [g, 1, 1]; ax = b - a; turns = 5.2 if g > 0 else 4.2; n = 120; s_ = np.linspace(.50, .93, n); ang = np.linspace(0, 2 * np.pi * turns, n) * g; e1 = nrm(np.cross(ax, [0, 1, .2])); e2 = np.cross(nrm(ax), e1); rad = np.interp(s_, [.45, .7, .95], [.092, .078, .070]) + .0035 * (ang * g / (2 * np.pi) % 1); q = a + ax * s_[:, None] + (e1 * np.cos(ang)[:, None] + e2 * np.sin(ang)[:, None]) * rad[:, None]; V, F, e, uv = strap(q, .032, .011, q - a - ax * s_[:, None]); B.add(V, F, 'bandage', 'loarm.' + t, e * .6, .3 + .2 * g, uv)
        for s0 in (.56, .88): V, F, uv = loop_tube(a + ax * s0 + (np.cos(np.linspace(0, 2 * np.pi, 26, endpoint=False))[:, None] * e1 + np.sin(np.linspace(0, 2 * np.pi, 26, endpoint=False))[:, None] * e2) * np.interp(s0, [.45, .95], [.103, .084]), dict(m=8, fn=lambda a_, s, tw: (.0115, 1., 1.)), up=nrm(ax)); B.add(V, F, 'hemp' if g > 0 else 'cord', 'loarm.' + t, 0, .4, uv)
    B.build(kit, 'frogC_belt', 'cloth')


def sori(z): return -.10 * np.clip((np.asarray(z, float) - R.SWORD['half']) / R.SWORD['blade'], 0, 1.05) ** 2      # the curve of blade and scabbard


def build_katana(kit):
    h, L = R.SWORD['half'], R.SWORD['blade']; B = Batch(); kb = None
    # blade: edge, bevel line, ridge, back; ground down to a point over the last bit
    n = 56; z = np.concatenate([np.linspace(h - .02, h + L - .20, n - 16), h + L - .20 + .20 * np.linspace(0, 1, 17)[1:] ** .85]); u = (z - h) / L; k = np.clip((z - (h + L - .20)) / .20, 0, 1); w = 1 - .16 * u; xe = .072 * w - (.130 * w) * k ** 2.3; xb = -.056 * w + .0 * k; xr = (xb + (xe - xb) * .36); t = .0185 * (1 - .22 * u) * (1 - k ** 3 * .92)
    sec = [(xe, 0 * t, 0.), (xe - (xe - xr) * .30, t * .42, .30), (xr, t, .64), (xb + .004, t * .70, .97), (xb, 0 * t, 1.), (xb + .004, -t * .70, .97), (xr, -t, .64), (xe - (xe - xr) * .30, -t * .42, .30)]; m = len(sec)
    V = np.stack([np.stack([x + sori(z), y, z], 1) for x, y, _ in sec], 1); V[-1] = V[-1].mean(0) * .02 + V[-1, 4] * .98; e = np.tile([q for *_, q in sec], n); F = []
    Vv, Ff, Ee, UU = [], [], [], []                       # split along the ridges so the facets stay crisp
    for j in range(m): a_, b_ = V[:, j], V[:, (j + 1) % m]; o = sum(len(q) for q in Vv); Vv.append(np.stack([a_, b_], 1).reshape(-1, 3)); Ff += (grid_faces(n, 2, flip=False) + o).tolist(); Ee.append(np.tile([sec[j][2], sec[(j + 1) % m][2]], n)); UU.append(np.stack([Ee[-1], np.repeat(z, 2)], 1))
    B.add(np.concatenate(Vv), Ff, 'blade', 'x', np.concatenate(Ee), .5, np.concatenate(UU))
    ov = lambda z0, z1, a_, b_, n_=2, m_=20, prof=None: tb(np.stack([0 * np.linspace(0, 1, n_), 0 * np.linspace(0, 1, n_), np.linspace(z0, z1, n_)], 1), np.stack([np.full(n_, a_), np.full(n_, b_)], 1) * (1 if prof is None else np.asarray(prof)[:, None]), m_, up=(1, 0, 0))
    for z0, z1, a_, b_, mt, prof in ((h + .008, h + .085, .080, .030, 'gold', [1.02, 1.0, .97, .93]), (-h, h - .02, .0560, .0460, 'same', [1, .97, .95, .95, .96, .98, 1.0, 1.0]), (h - .085, h - .015, .0665, .0565, 'gold', [.96, 1.02, 1.02, .98]), (-h - .012, -h + .062, .066, .056, 'gold', [.55, .93, 1.03, 1.02, .98])): V, F, uv = ov(z0, z1, a_, b_, len(prof), 20, prof); B.add(V, F, mt, 'x', 0, .5, uv * [.35, 1])
    # wrap: two pairs of flat cords crossing into diamonds
    for d in (1, -1):
        for st in (0, 1): z = np.linspace(-h + .055, h - .080, 66); ph = d * 2 * np.pi * z / .205 + st * np.pi; lift = 1 + .055 * np.cos(2 * ph + d * 1.5708); q = np.stack([.0590 * np.cos(ph) * lift, .0490 * np.sin(ph) * lift, z], 1); V, F, e, uv = strap(q, .0215, .0085, np.stack([np.cos(ph), np.sin(ph), 0 * z], 1)); B.add(V, F, 'ito', 'x', e, .5, uv)
    # guard: blackened iron, gold rim, the crest inlaid on both faces
    m = 48; a_ = np.linspace(0, 2 * np.pi, m, endpoint=False); rr = .188 * (1 + .030 * np.cos(4 * a_)); pr = [(.0, .020), (.80, .020), (.93, .017), (.985, .010), (1., 0.), (.985, -.010), (.93, -.017), (.80, -.020), (.0, -.020)]; V = np.concatenate([np.stack([rr * r_ * np.cos(a_), rr * r_ * .93 * np.sin(a_), np.full(m, h - .002 + o)], 1) for r_, o in pr]); B.add(V, grid_faces(len(pr), m, close=True, flip=True), 'iron', 'x', np.repeat([0, .1, .6, 1, 1, 1, .6, .1, 0], m), .5, V[:, :2])
    V, F, uv = loop_tube(np.stack([rr * .985 * np.cos(a_), rr * .985 * .93 * np.sin(a_), np.full(m, h - .002)], 1), dict(m=8, fn=lambda a, s, tw: (.0135, 1., 1.)), up=(0, 0, 1)); B.add(V, F, 'gold', 'x', 0, .5, uv)
    for sg in (1, -1):
        t = np.linspace(0, 1, 44); an = .8 + t * 2 * np.pi * 1.25; r_ = .088 + .070 * t; q = np.stack([r_ * np.cos(an), .93 * r_ * np.sin(an) * sg, np.full(44, h - .002 + sg * .021)], 1); V, F, uv = tb(q, np.stack([np.full(44, .0045), .0075 * np.minimum(1, np.minimum(t, 1 - t) * 8 + .3)], 1), 6, up=(0, 0, 1)); B.add(V, F, 'gold', 'x', 0, .5, uv)
    V, F, _ = B.V, B.F, 0; ob = kit.add('KATANA', np.concatenate(B.V), B.F, B.mats, None, {k_: np.concatenate(v) for k_, v in B.at.items()}, uv=np.concatenate(B.uv), fmat=B.fm, group='sword'); return ob


def build_saya(kit):
    Y = S.rest['saya']; B = Batch(); W = lambda q: q @ Y[:3, :3].T + Y[:3, 3]; cen = lambda s_: np.stack([sori(s_ + .05 + R.SWORD['half']), 0 * s_, s_], 1); xo = lambda q: q[:, 0]
    s_ = np.concatenate([[0, .012], np.linspace(.03, 2.46, 34), [2.485, 2.50]]); rad = np.stack([np.full(len(s_), .0800), np.full(len(s_), .0560)], 1) * np.concatenate([[.93, 1.0], np.linspace(1.0, .86, 34), [.80, .62]])[:, None]
    V, F, uv = tb(cen(s_), rad, 24, up=(1, 0, 0)); B.add(W(V), F, 'saya', 'saya', np.tile(np.abs(np.cos(np.linspace(0, 2 * np.pi, 25))) ** 6, len(s_)) * .55 + np.repeat(ss(s_, .10, .0) + ss(s_, 2.2, 2.5), 25) * .45, .5, uv * [.42, 1])
    for a, b, k, mt in ((-.004, .055, 1.10, 'horn'), (.055, .075, 1.13, 'gold'), (2.30, 2.505, 1.06, 'gold')):
        z = np.linspace(a, b, 5); pr = np.array([.97, 1, 1, 1, .97]) if mt != 'gold' or b < 1 else np.array([1, 1, 1.0, .96, .70]); q = np.interp(z, s_, rad[:, 0]), np.interp(z, s_, rad[:, 1]); q = (np.maximum(q[0], .064), np.maximum(q[1], .045)); V, F, uv = tb(cen(z), np.stack([q[0] * k * pr, q[1] * k * pr], 1), 22, up=(1, 0, 0)); B.add(W(V), F, mt, 'saya', .3, .5, uv * [.4, 1])
    # sageo: vermilion cord bound round the scabbard, its loop hanging free
    n = 96; t = np.linspace(0, 1, n); an = t * 2 * np.pi * 5; z = .30 + .115 * t; q = np.stack([.090 * np.cos(an) + sori(z + .48), .066 * np.sin(an), z], 1); V, F, uv = tb(q, .0125, 7); B.add(W(V), F, 'cord', 'saya', 0, .5, uv)
    dn = Y[:3, :3].T @ np.array([0, 0, -1.]); out = Y[:3, :3].T @ np.array([1., 0, 0]); k0 = np.array([0, 0, .36]) + out * .075
    for sg, l in ((1, .34), (-1, .27)): q = np.array([k0, k0 + out * .035 + dn * .03 + [0, 0, .02 * sg], k0 + out * .035 + dn * l * .5 + [0, 0, .055 * sg], k0 + out * .02 + dn * l + [0, 0, .035 * sg], k0 + out * .01 + dn * (l + .06) + [0, 0, .03 * sg]]); V, F, uv = tb(smooth_path(q, 22), .0125, 7); B.add(W(V), F, 'cord', 'saya', 0, .4, uv)
    V, F, uv = loop_tube(k0 + out * .012 + np.stack([.026 * np.cos(np.linspace(0, 2 * np.pi, 18, endpoint=False)), 0 * np.zeros(18), .026 * np.sin(np.linspace(0, 2 * np.pi, 18, endpoint=False))], 1), dict(m=8, fn=lambda a, s, tw: (.016, 1., 1.)), up=(0, 1, 0)); B.add(W(V), F, 'cord', 'saya', 0, .5, uv)
    B.build(kit, 'SAYA', 'sword')


# ---- materials ----------------------------------------------------------------------------------------------------------------------
def materials(simple=False):
    m = {}
    if simple:
        for k, c, r in (('skin', (.16, .42, .08), .4), ('mouth', (.35, .05, .05), .3), ('tongue', (.75, .25, .25), .3), ('lid', (.13, .36, .07), .35), ('eye', (.8, .5, .08), .2), ('cornea', (.8, .5, .08), .1), ('steel', (.6, .6, .6), .2), ('tear', (.8, .5, .08), .1), ('lacquer', (.02, .024, .022), .25), ('gold', (.85, .55, .15), .3), ('cord', (.62, .07, .03), .7), ('hemp', (.45, .33, .18), .8), ('cloth', (.60, .07, .035), .8), ('indigo', (.05, .08, .19), .8), ('leather', (.10, .05, .03), .5), ('bandage', (.50, .44, .32), .9), ('blade', (.75, .77, .8), .12), ('ito', (.02, .02, .03), .8), ('same', (.75, .70, .58), .4), ('iron', (.03, .03, .032), .4), ('horn', (.05, .03, .02), .3), ('saya', (.012, .01, .01), .15)): m[k] = C.simple_mat('fC_' + k, c, r)
        return m
    m.update(costume_mats()); m['skin'] = skin_mat('fC_skin'); m['lid'] = skin_mat('fC_lid', lid=True); m['mouth'] = mouth_mat(); m['tongue'] = tongue_mat(); m['eye'] = eye_mat(); m['cornea'] = cornea_mat(); m['tear'] = tear_mat()
    return m


SKT = .62                                        # size (cm) of the micro-skin tile


def worley(n, k, rng, jit=.85, wrap=True):
    """Tileable cellular field on n x n pixels, k x k cells: F1, F2 (in cell units) and the id of the nearest cell."""
    y, x = (np.mgrid[0:n, 0:n] + .5) / n * k; ix, iy = np.floor(x).astype(int), np.floor(y).astype(int); ox, oy = .5 + (rng.random((2, k, k)) - .5) * jit; f1, f2, idn = np.full((n, n), 9., f32), np.full((n, n), 9., f32), np.zeros((n, n), int)
    for dy in range(-2, 3):
        for dx in range(-2, 3): cx, cy = ix + dx, iy + dy; a, b = cy % k, cx % k; d = np.hypot(cx + ox[a, b] - x, cy + oy[a, b] - y).astype(f32); c = d < f1; f2 = np.where(c, f1, np.minimum(f2, d)); idn = np.where(c, a * k + b, idn); f1 = np.where(c, d, f1)
    return f1, f2, idn


def skin_img(name='fC_skinmicro', n=1024, seed=12):
    """Macro photograph of tree-frog skin, painted in numpy. R = relief (fine granules, pores, crease net), G = pigment tone, B = gold flecks, A unused."""
    rng = np.random.default_rng(seed); f1, f2, i = worley(n, 30, rng); r = rng.random(900); e = f2 - f1; dome = np.clip(e / .55, 0, 1) ** .75 * (.62 + .38 * r[i]); g1, g2, j = worley(n, 74, rng); q = rng.random(74 * 74); fine = np.clip((g2 - g1) / .5, 0, 1) ** .8 * (.5 + .5 * q[j])
    net = 1 - np.abs(2 * fnoise(n, 5, 20, rng) - 1); net = np.clip((net - .80) / .2, 0, 1); pore = np.clip(1 - f1 / .16, 0, 1) * (r[i] > .72); h = .62 * dome + .30 * fine - .30 * net - .42 * pore; h = (h - h.min()) / np.ptp(h)
    # pigment: every granule its own green, darker between them; melanophores = tiny dark stars; xanthophores = pale net
    m1, _, k_ = worley(n, 46, rng); u = rng.random(46 * 46); star = np.clip(1 - m1 / (.10 + .22 * u[k_]), 0, 1) * (u[k_] > .45) * np.clip(.4 + 1.2 * fnoise(n, 40, 150, rng), 0, 1); tone = .50 + .34 * (r[i] - .5) + .20 * (dome - .6) + .10 * (fine - .5) + .22 * (fnoise(n, 3, 12, rng) - .5) - .50 * star - .18 * pore
    c1, _, l = worley(n, 13, rng); v = rng.random(169); warp_ = .16 * (fnoise(n, 20, 70, rng) - .5); fl = np.clip((.04 + .24 * v[l] - c1 + warp_) / .06, 0, 1) * (v[l] > .66); d1, _, o = worley(n, 58, rng); w = rng.random(58 * 58); fl = np.maximum(fl, np.clip((.24 - d1) / .1, 0, 1) * (w[o] > .90) * .8)
    a = np.clip(np.stack([h, tone, fl, np.ones((n, n))], -1), 0, 1).astype(np.float32); im = bpy.data.images.new(name, n, n, alpha=True, float_buffer=True); im.colorspace_settings.name = 'Non-Color'; im.pixels.foreach_set(a[::-1].ravel()); im.update(); im.pack(); return im


def belly_img(name='fC_bellymicro', n=512, seed=31):
    """Cobbled belly skin: round granules of mixed size, slick on top. R = relief, G = tone, B = cell distance that breaks up pigment borders into dots."""
    rng = np.random.default_rng(seed); f1, f2, i = worley(n, 30, rng, .75); r = rng.random(900); d = np.clip((f2 - f1) / .62, 0, 1); dome = np.sqrt(np.clip(1 - (1 - d) ** 2, 0, 1)) * (.55 + .45 * r[i]); g1, g2, j = worley(n, 58, rng); fine = np.clip((g2 - g1) / .6, 0, 1); h = .84 * dome + .16 * fine; tone = .5 + .5 * (dome - .62) + .25 * (r[i] - .5) + .25 * (fnoise(n, 3, 10, rng) - .5)
    dot, _, _ = worley(n, 29, rng); a = np.clip(np.stack([h, tone, dot, np.ones((n, n))], -1), 0, 1).astype(np.float32); im = bpy.data.images.new(name, n, n, alpha=True, float_buffer=True); im.colorspace_settings.name = 'Non-Color'; im.pixels.foreach_set(a[::-1].ravel()); im.update(); im.pack(); return im


def triplanar(m, im, size, off=(0., 0., 0.)):
    """Three rest-space projections of a tile, blended with the stored rest-normal weights. Returns the three channels."""
    P = m.vmath('ADD', m.vmath('SCALE', m.attr('rest')['Vector'], 1 / size), off); p = m.node('SeparateXYZ', Vector=P); w = m.node('SeparateXYZ', Vector=m.attr('tw')['Vector']); acc = None
    for ax, (u, v) in (('X', ('Y', 'Z')), ('Y', ('X', 'Z')), ('Z', ('X', 'Y'))): t = m.vmath('SCALE', m.node('TexImage', dict(image=im, interpolation='Cubic'), Vector=m.node('CombineXYZ', X=p[u], Y=p[v])['Vector'])['Color'], w[ax]); acc = t if acc is None else m.vmath('ADD', acc, t)
    q = m.node('SeparateXYZ', Vector=acc); return q['X'], q['Y'], q['Z']


def skin_mat(name, lid=False):
    """Tree-frog skin. Pigment is laid down in REST space, its borders break up into pigment cells; a wet film lies over fine granules."""
    im = bpy.data.images.get('fC_skinmicro') or skin_img(); m = C.Mat(name); P = m.attr('rest')['Vector']; f = lambda n: m.attr(n)['Fac']; M = m.math; na, nb = m.node('SeparateXYZ', Vector=m.attr('na')['Vector']), m.node('SeparateXYZ', Vector=m.attr('nb')['Vector'])
    big, mid, h_isl, wfilm, und, vm = na['X'], na['Y'], na['Z'], nb['X'], nb['Y'], nb['Z']; h, tone, gold = triplanar(m, im, SKT); bh, bt, bd = triplanar(m, bpy.data.images.get('fC_bellymicro') or belly_img(), .86, (.37, .11, .53)); b01 = f('belly01')
    dots = bd; tn = M('SUBTRACT', tone, .5)
    # the greens: yellow-green flanks, deep leaf green above, every granule a little different
    g = m.ramp(M('ADD', M('MULTIPLY', big, .62), M('ADD', M('MULTIPLY', mid, .38), M('MULTIPLY', tn, .30))), [(.26, (.016, .070, .008)), (.44, (.046, .180, .012)), (.60, (.110, .310, .018)), (.78, (.270, .450, .036))])
    # dorsal islands: olive-bronze, their coast dissolving into dark pigment cells
    isl = M('ADD', M('ADD', h_isl, M('MULTIPLY', f('dorsal'), .22)), M('ADD', M('MULTIPLY', tn, -.050), M('MULTIPLY', M('SUBTRACT', dots, .34), .045))); im_ = m.maprange(isl, .636, .676, 0, 1, True); coast = M('MULTIPLY', im_, m.maprange(isl, .715, .665, 0, 1, True))
    g = m.mix(M('MULTIPLY', im_, .60), g, m.mix(m.maprange(mid, .4, .65), (.018, .056, .009), (.052, .075, .012))); g = m.mix(M('MULTIPLY', coast, .38), g, (.008, .026, .006)); g = m.mix(m.maprange(tone, .30, .06, 0, .62), g, (.006, .020, .005))
    # iridophores: pale gold flecks, thicker on the brow and back
    g = m.mix(M('MULTIPLY', gold, m.maprange(M('ADD', mid, M('MULTIPLY', f('dorsal'), .06)), .46, .70, .05, .80)), g, (.70, .62, .17))
    # cream underside; the border dissolves into dots of green pigment
    br = M('ADD', f('belly'), M('ADD', M('MULTIPLY', M('SUBTRACT', dots, .34), .70), M('ADD', M('MULTIPLY', M('SUBTRACT', mid, .5), .75), M('MULTIPLY', tn, -.35)))); bm = m.maprange(br, -.08, .20, 0, 1, True)
    cr = m.mix(m.maprange(big, .35, .7), (.86, .78, .59), (.80, .73, .46)); cr = m.mix(m.maprange(bt, .46, .10, 0, .20), cr, (.66, .48, .33)); cr = m.mix(M('MULTIPLY', f('blush'), m.maprange(mid, .3, .7, .35, 1.)), cr, (.80, .36, .24))
    cr = m.mix(M('MULTIPLY', vm, .22), cr, (.50, .30, .30)); g = m.mix(M('MULTIPLY', vm, .14), g, (.02, .06, .04)); col = m.mix(bm, g, cr)
    # toe pads: thin skin over blood, olive-peach
    pd = f('pad'); col = m.mix(M('MULTIPLY', pd, .72), col, m.mix(m.maprange(M('ADD', mid, tn), .3, .7), (.40, .43, .13), (.60, .37, .20)))
    # the Japanese tree frog's dark stripe behind the eye, with its thin pale border
    st = M('ADD', f('stripe'), M('ADD', M('MULTIPLY', M('SUBTRACT', mid, .5), .045), M('ADD', M('MULTIPLY', M('SUBTRACT', dots, .34), .030), M('MULTIPLY', tn, -.022)))); sm = m.maprange(st, -.010, .014, 0, 1, True); hal = M('MULTIPLY', m.maprange(st, -.040, -.010, 0, 1, True), M('SUBTRACT', 1., sm))
    col = m.mix(M('MULTIPLY', hal, .30), col, (.36, .42, .09)); col = m.mix(M('MULTIPLY', sm, .88), col, m.mix(m.maprange(st, .02, .10), (.014, .020, .007), (.042, .034, .013)))
    # lips: a pale edge along the upper lip, moist and rosy where they fold in
    col = m.mix(M('MULTIPLY', m.maprange(f('lip'), .060, .018, 0, 1, True), .50), col, (.42, .46, .13)); col = m.mix(m.maprange(f('lip'), .018, .003, 0, 1, True), col, (.085, .028, .020))
    relief = M('ADD', M('MULTIPLY', h, M('SUBTRACT', .0033, M('MULTIPLY', b01, .0026))), M('MULTIPLY', bh, M('MULTIPLY', M('ADD', b01, .05), .0040)))
    if lid:
        r = f('rim'); lp = f('lp'); wr = M('SINE', M('ADD', M('MULTIPLY', M('POWER', M('MAXIMUM', lp, .001), .72), 64.), M('ADD', M('MULTIPLY', big, 34.), M('MULTIPLY', tone, 3.4)))); wr = M('MULTIPLY', M('POWER', M('ADD', M('MULTIPLY', wr, .5), .5), 4.), M('MULTIPLY', m.maprange(lp, 1.5, .10, .08, 1.), m.maprange(und, .36, .62, .15, 1.))); relief = M('SUBTRACT', relief, M('MULTIPLY', wr, .0024)); col = m.mix(M('MULTIPLY', wr, .28), col, (.012, .032, .006))
        col = m.mix(M('MULTIPLY', M('MULTIPLY', m.maprange(lp, .52, .26, 0, 1, True), m.maprange(lp, .16, .24, 0, 1, True)), .42), col, (.40, .40, .08)); col = m.mix(M('MULTIPLY', m.maprange(M('ADD', lp, M('MULTIPLY', tn, .05)), .215, .090, 0, 1, True), .94), col, (.012, .016, .005)); col = m.mix(m.maprange(r, .25, .70, 0, 1, True), col, (.17, .085, .038)); col = m.mix(m.maprange(r, .72, .98, 0, 1, True), col, (.022, .010, .006))
    else:                                                 # nostrils: exact at any distance because they are a function, not geometry
        N = nostril() + [.012, -.022, .004]; q = m.vmath('SUBTRACT', m.vmath('ABSOLUTE', P), tuple(N * [1, 1, 1]) if False else (float(N[0]), 0., float(N[2]))); sp = m.node('SeparateXYZ', Vector=q); u, v = M('ADD', M('MULTIPLY', sp['X'], .88), M('MULTIPLY', sp['Z'], .47)), M('SUBTRACT', M('MULTIPLY', sp['Z'], .88), M('MULTIPLY', sp['X'], .47)); v = M('ADD', v, M('MULTIPLY', M('MULTIPLY', u, u), 9.)); front = m.maprange(m.node('SeparateXYZ', Vector=P)['Y'], float(N[1]) + .16, float(N[1]) + .10); nd = M('SQRT', M('ADD', M('POWER', M('DIVIDE', u, .0300), 2.), M('POWER', M('DIVIDE', v, .0125), 2.)))
        hole = M('MULTIPLY', m.maprange(nd, 1.12, .72, 0, 1, True), front); col = m.mix(M('MULTIPLY', m.maprange(nd, 2.6, 1.1, 0, .55, True), front), col, (.030, .060, .010)); col = m.mix(hole, col, (.004, .003, .002)); relief = M('SUBTRACT', relief, M('MULTIPLY', M('MULTIPLY', m.maprange(nd, 1.6, .5, 0, 1, True), front), .016))
    sc = m.node('SeparateXYZ', Vector=m.attr('scar')['Vector']); wd = M('MULTIPLY', M('MULTIPLY', m.maprange(sc['Y'], 46., 8., 0, 1, True), m.maprange(sc['Y'], -64., -30., 0, 1, True)), M('ADD', 1.0, M('MULTIPLY', M('SUBTRACT', mid, .5), 2.6))); dd = M('ABSOLUTE', M('ADD', sc['X'], M('ADD', M('MULTIPLY', tn, .35), M('MULTIPLY', M('SUBTRACT', und, .5), 3.0)))); sk = M('MULTIPLY', m.maprange(M('SUBTRACT', dd, M('MULTIPLY', wd, .95)), .70, -.55, 0, 1, True), M('MULTIPLY', m.maprange(wd, .05, .40), sc['Z']))
    halo = M('MULTIPLY', m.maprange(dd, 3.0, .7, 0, 1, True), M('MULTIPLY', m.maprange(wd, .05, .5), sc['Z'])); col = m.mix(M('MULTIPLY', halo, .40), col, (.040, .075, .016)); col = m.mix(M('MULTIPLY', sk, .80), col, m.mix(m.maprange(tone, .3, .7), (.36, .27, .13), (.56, .44, .24))); relief = M('ADD', M('MULTIPLY', relief, M('SUBTRACT', 1., M('MULTIPLY', sk, .60))), M('MULTIPLY', M('SUBTRACT', M('MULTIPLY', sk, .5), M('MULTIPLY', halo, .7)), .0042))
    n1 = m.bump(relief, 1., 1.); nc = m.vmath('NORMALIZE', m.vmath('ADD', m.vmath('SCALE', m.node('NewGeometry')['Normal'], .58), m.vmath('SCALE', n1, .42)))
    film = m.maprange(wfilm, .34, .64, 0, 1); cr_ = M('ADD', M('ADD', .040, M('MULTIPLY', M('SUBTRACT', 1., film), .17)), M('MULTIPLY', M('SUBTRACT', 1., h), .05)); wet = M('ADD', .50, M('MULTIPLY', film, .50))
    m.bsdf(**{'Base Color': col, 'Roughness': m.maprange(tone, .2, .8, .52, .38), 'IOR': 1.42, 'Subsurface Weight': M('ADD', .46, M('MULTIPLY', pd, .30)), 'Subsurface Radius': (1.0, .62, .22), 'Subsurface Scale': .080, 'Subsurface Anisotropy': .3, 'Normal': n1,
              'Coat Weight': wet, 'Coat Roughness': cr_, 'Coat IOR': 1.42, 'Coat Normal': nc}); m.mat.diffuse_color = (.16, .42, .08, 1); return m.mat


def mouth_mat():
    m = C.Mat('fC_mouth'); P = m.attr('rest')['Vector']; d = m.attr('depth')['Fac']; n = m.node('TexNoise', Vector=P, Scale=14., Detail=3.)['Fac']; c = m.ramp(d, [(0., (.30, .10, .07)), (.10, (.46, .115, .095)), (.35, (.26, .035, .032)), (.75, (.030, .004, .004))]); c = m.mix(m.maprange(n, .4, .7, 0, .35), c, (.16, .02, .03))
    m.bsdf(**{'Base Color': c, 'Roughness': .35, 'Subsurface Weight': .35, 'Subsurface Radius': (1., .3, .2), 'Subsurface Scale': .06, 'Coat Weight': 1., 'Coat Roughness': .07, 'Normal': m.bump(n, .5, .02)}); return m.mat


def tongue_mat():
    m = C.Mat('fC_tongue'); P = m.attr('rest')['Vector']; v = m.node('TexVoronoi', dict(feature='SMOOTH_F1'), Vector=P, Scale=38.)['Distance']; n = m.node('TexNoise', Vector=P, Scale=7., Detail=3.)['Fac']
    m.bsdf(**{'Base Color': m.mix(m.maprange(n, .35, .7), (.62, .21, .19), (.50, .12, .13)), 'Roughness': .4, 'Subsurface Weight': .5, 'Subsurface Radius': (1., .35, .25), 'Subsurface Scale': .08, 'Coat Weight': 1., 'Coat Roughness': .09, 'Normal': m.bump(v, .6, .012)}); return m.mat


def eye_mat():
    """Iris painted in polar coordinates of the eye: molten gold fibres, dark vermiculation, flecks, limbal ring; the pupil follows ob['pupil']."""
    m = C.Mat('fC_eye'); M = m.math; e = m.node('SeparateXYZ', Vector=m.attr('ep')['Vector']); s = M('MULTIPLY', e['Y'], 90.); ln = M('MAXIMUM', M('SQRT', M('ADD', M('MULTIPLY', e['X'], e['X']), M('MULTIPLY', e['Z'], e['Z']))), 1e-4); cx, cz = M('DIVIDE', e['X'], ln), M('DIVIDE', e['Z'], ln); r = M('DIVIDE', s, IRIS)
    def V(k, q, o=0.): return m.node('CombineXYZ', X=M('MULTIPLY', cx, k), Y=M('MULTIPLY', cz, k), Z=M('ADD', M('MULTIPLY', r, q), o))['Vector']
    def N(k, q, det=2., o=0., dist=0., rough=.55): return m.node('TexNoise', Vector=V(k, q, o), Scale=1., Detail=det, Distortion=dist, Roughness=rough)['Fac']
    f1, f2, f3 = N(6., 1.6, 3., 0, .5), N(19., 2.6, 3., 7.), N(46., 5., 2., 3.); fib = M('ADD', M('MULTIPLY', f1, .35), M('ADD', M('MULTIPLY', f2, .40), M('MULTIPLY', f3, .25)))
    X, Z = M('MULTIPLY', s, cx), M('MULTIPLY', s, cz); p = m.node('Attribute', dict(attribute_name='pupil', attribute_type='OBJECT'))['Fac']
    w, h = M('ADD', 9., M('MULTIPLY', p, 24.)), M('ADD', 2.5, M('MULTIPLY', p, 20.)); d = M('SQRT', M('ADD', M('POWER', M('ABSOLUTE', M('DIVIDE', X, w)), 2.35), M('POWER', M('ABSOLUTE', M('DIVIDE', Z, h)), 2.0))); d = M('ADD', d, M('MULTIPLY', M('SUBTRACT', f3, .5), .10)); pup = m.maprange(d, 1.05, .93, 0, 1, True)
    col = m.ramp(M('ADD', M('MULTIPLY', r, .72), M('MULTIPLY', fib, .30)), [(.20, (1.0, .70, .12)), (.42, (.98, .58, .060)), (.62, (.88, .43, .028)), (.80, (.56, .225, .012)), (.95, (.16, .055, .006))])
    col = m.mix(m.maprange(fib, .50, .64, 0, .8, True), col, (1.0, .66, .13)); col = m.mix(m.maprange(f3, .46, .34, 0, .38, True), col, (.42, .170, .012)); verm = M('ABSOLUTE', M('SUBTRACT', N(7., 5., 4., 2., 1.6), .5)); col = m.mix(M('MULTIPLY', m.maprange(verm, .050, .010, 0, 1, True), m.maprange(r, .48, .80, .03, .88)), col, (.050, .018, .004)); v2 = M('ABSOLUTE', M('SUBTRACT', N(15., 9., 3., 9., 1.), .5)); col = m.mix(M('MULTIPLY', m.maprange(v2, .040, .006, 0, 1, True), m.maprange(r, .56, .92, .0, .70)), col, (.07, .026, .005))
    fk = m.node('TexVoronoi', Vector=V(17., 9.5, 5.), Scale=1.); fr = m.node('SeparateColor', Color=fk['Color']); fleck = M('MULTIPLY', m.maprange(fk['Distance'], .30, .12, 0, 1, True), m.maprange(fr['Red'], .70, .74)); col = m.mix(M('MULTIPLY', fleck, .85), col, (1., .80, .34))
    col = m.mix(M('MULTIPLY', M('MULTIPLY', m.maprange(M('ABSOLUTE', cz), .26, .04, 0, 1, True), m.maprange(r, .45, .85)), .55), col, (.045, .016, .005))   # the dark bar that carries the eye stripe through the iris
    col = m.mix(M('MULTIPLY', m.maprange(d, 1.26, 1.10, 0, 1, True), .75), col, (1., .70, .17)); limb = m.maprange(r, .80, .97, 0, 1, True); col = m.mix(limb, col, (.010, .006, .003))
    scl = m.mix(m.maprange(N(9., 6., 3., 1.), .32, .68), (.085, .044, .010), (.330, .185, .036)); scl = m.mix(M('MULTIPLY', m.maprange(verm, .070, .015, 0, 1, True), .85), scl, (.026, .012, .004)); scl = m.mix(M('MULTIPLY', m.maprange(v2, .055, .010, 0, 1, True), .6), scl, (.030, .014, .004)); col = m.mix(m.maprange(r, 1.05, 1.24, 0, 1, True), col, scl); col = m.mix(pup, col, (.0015, .0012, .001))
    iris = M('MULTIPLY', M('SUBTRACT', 1., pup), m.maprange(r, 1.0, .85)); ht = M('ADD', fib, M('MULTIPLY', fleck, .25))
    m.bsdf(**{'Base Color': col, 'Metallic': M('MULTIPLY', iris, .40), 'Roughness': m.mix(iris, .55, .36), 'Specular IOR Level': .25, 'Normal': m.bump(ht, M('MULTIPLY', iris, .55), .035), 'Emission Color': col, 'Emission Strength': M('MULTIPLY', iris, .10)}); return m.mat


def cornea_mat():
    """Clear wet shell: real refraction for what the camera sees, invisible to shadow and diffuse rays so the iris is lit without caustics."""
    m = C.Mat('fC_cornea'); lp = m.node('LightPath'); g = m.node('BsdfGlass', Color=(1, 1, 1), Roughness=.0, IOR=1.36)['BSDF']; gl = m.node('BsdfGlossy', Color=(1, 1, 1), Roughness=.012)['BSDF']; fr = m.node('Fresnel', IOR=1.45)['Fac']
    wet = m.mixshader(m.math('MULTIPLY', fr, .55), g, gl); m.surface(m.mixshader(m.math('MAXIMUM', lp['Is Shadow Ray'], lp['Is Diffuse Ray']), wet, m.node('BsdfTransparent', Color=(1, 1, 1))['BSDF'])); return m.mat


def tear_mat():
    m = C.Mat('fC_tear'); lw = m.node('LayerWeight', Blend=.35)['Fresnel']; m.surface(m.mixshader(m.math('ADD', .10, m.math('MULTIPLY', lw, .8)), m.node('BsdfTransparent', Color=(1, 1, 1))['BSDF'], m.node('BsdfGlossy', Color=(1, 1, 1), Roughness=.02)['BSDF'])); return m.mat


# small tileable textures, made in numpy: cheaper to render than node noise and with real thread structure
def fnoise(n, lo, hi, rng, aniso=1.):
    """Periodic band-passed noise, 0..1."""
    f = np.fft.fftfreq(n) * n; fx, fy = np.meshgrid(f, f); r = np.hypot(fx, fy * aniso); H = np.exp(-(r / hi) ** 2) * (1 - np.exp(-(r / lo) ** 2)); v = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * H).real; return np.clip(.5 + v / v.std() * .18, 0, 1)


def weave_img(name='fC_weave', n=1024, k=24, seed=2):
    """Plain weave of k x k yarns. R = height, G = yarn tone, B = fibre grain."""
    rng = np.random.default_rng(seed); y, x = np.mgrid[0:n, 0:n] / n; wob = lambda s_: (fnoise(n, 2, 7, np.random.default_rng(seed + s_)) - .5) * .9; U, V = x * k + wob(1), y * k + wob(2); iu, iv = np.floor(U).astype(int), np.floor(V).astype(int); fu, fv = U - iu, V - iv; sg = np.where((iu + iv) % 2 == 0, 1., -1.); ru, rv = rng.uniform(.78, 1.0, k), rng.uniform(.78, 1.0, k); tu, tv = rng.normal(.5, .16, k), rng.normal(.5, .16, k)
    p = lambda q, w: np.sqrt(np.clip(1 - ((2 * q - 1) / w) ** 2, 0, 1)); a = p(fu, ru[iu % k]) * (.56 + .44 * sg * np.cos(np.pi * (fv - .5))); b = p(fv, rv[iv % k]) * (.56 - .44 * sg * np.cos(np.pi * (fu - .5))); top = a >= b; ply = np.where(top, np.sin(2 * np.pi * (fu * 1.2 + V * 3.)), np.sin(2 * np.pi * (fv * 1.2 + U * 3.))); g = fnoise(n, 60, 220, rng); h = np.maximum(a, b) * (.92 + .05 * ply) + .06 * (g - .5); tone = np.where(top, tu[iu % k], tv[iv % k]) + .5 * (fnoise(n, 3, 14, rng) - .5); return C.np_image(name, np.clip(np.stack([h, tone, g], -1), 0, 1), 'Non-Color')


def nori_img(name='fC_nori', n=1024, seed=6):
    """Pressed seaweed under lacquer. R = fibrous relief, G = blotches, B = scuffs and pinholes."""
    rng = np.random.default_rng(seed); a, b = fnoise(n, 5, 26, rng), fnoise(n, 14, 60, rng, 2.2); ridg = 1 - np.abs(2 * a - 1); r = .45 * ridg ** 2 + .35 * (1 - np.abs(2 * b - 1)) ** 3 + .2 * fnoise(n, 40, 160, rng); g = fnoise(n, 1.5, 7, rng) * .7 + .3 * fnoise(n, 8, 30, rng); sc = np.zeros((n, n))
    for _ in range(170):
        x0, y0 = rng.uniform(0, n, 2); an = rng.normal(.4, .6); l = int(rng.uniform(20, 170)); t = np.arange(l); c = rng.normal(0, .0016); xs = (x0 + t * np.cos(an + c * t)).astype(int) % n; ys = (y0 + t * np.sin(an + c * t)).astype(int) % n; v = rng.uniform(.25, 1.); sc[ys, xs] = np.maximum(sc[ys, xs], v); sc[(ys + 1) % n, xs] = np.maximum(sc[(ys + 1) % n, xs], v * .5)
    return C.np_image(name, np.clip(np.stack([r, g, np.maximum(sc, np.clip((fnoise(n, 30, 90, rng) - .86) * 6, 0, 1))], -1), 0, 1), 'Non-Color')


def costume_mats():
    o = {}; wv, nr = weave_img(), nori_img()
    def tex(m, im, sc, off=(0, 0, 0)): t = m.node('TexImage', dict(image=im), Vector=m.vmath('ADD', m.vmath('SCALE', m.node('UVMap')['UV'], sc), off)); q = m.node('SeparateColor', Color=t['Color']); return q['Red'], q['Green'], q['Blue']
    def cloth(name, pitch, dye, faded, dark, extra=None, trans=.0, sheen=.25, bump=.010):
        m = C.Mat('fC_' + name); M = m.math; h, tone, g = tex(m, wv, 1 / (24 * pitch)); e = m.attr('edge')['Fac']; P = m.attr('rest')['Vector']; n = m.node('TexNoise', Vector=P, Scale=3.2, Detail=4.)['Fac']; w = M('ADD', M('MULTIPLY', e, .55), M('ADD', M('MULTIPLY', M('SUBTRACT', n, .5), 1.6), M('MULTIPLY', M('SUBTRACT', tone, .5), .75)))
        c = m.mix(m.maprange(w, -.10, .70), dye, faded); c = m.mix(m.maprange(h, .52, .22, 0, .85), c, dark); c = m.mix(m.maprange(g, .62, .85, 0, .30), c, faded); hh = h
        if extra: c, hh = extra(m, c, h)
        b = m.bsdf(connect=False, **{'Base Color': c, 'Roughness': .88, 'Specular IOR Level': .25, 'Sheen Weight': sheen, 'Sheen Roughness': .45, 'Sheen Tint': (*faded, 1), 'Normal': m.bump(hh, 1., bump)}); b = m.mixshader(trans, b, m.node('BsdfTranslucent', Color=m.mix(.5, c, faded))['BSDF']) if trans else b; m.surface(b); o[name] = m.mat
    cloth('cloth', .0205, (.50, .036, .014), (.66, .185, .105), (.16, .010, .006), trans=.22)
    def sashiko(m, c, h):                                                      # mended: patches of other blues, rows of white running stitch
        M = m.math; u = m.node('SeparateXYZ', Vector=m.node('UVMap')['UV']); pa = m.node('TexWhiteNoise', dict(noise_dimensions='2D'), Vector=m.vmath('FLOOR', m.vmath('MULTIPLY', m.node('UVMap')['UV'], (9., 4.6, 1.))))['Value']; c = m.mix(m.maprange(pa, .45, .55, 0, .55), c, (.085, .125, .235)); c = m.mix(m.maprange(pa, .86, .88, 0, .7), c, (.16, .15, .13))
        ro = M('ABSOLUTE', M('SUBTRACT', M('FRACT', M('DIVIDE', u['X'], .036)), .5)); li = M('FLOOR', M('DIVIDE', u['X'], .036)); da = M('ABSOLUTE', M('SUBTRACT', M('FRACT', M('ADD', M('DIVIDE', u['Y'], .064), M('MULTIPLY', li, .5))), .5)); st = M('MULTIPLY', m.maprange(ro, .20, .12, 0, 1, True), m.maprange(da, .33, .27, 0, 1, True)); return m.mix(st, c, (.66, .60, .47)), M('ADD', h, M('MULTIPLY', st, 1.3))
    cloth('indigo', .0170, (.016, .028, .085), (.075, .115, .225), (.004, .007, .020), sashiko, trans=.08, sheen=.2, bump=.008)
    cloth('bandage', .0118, (.44, .35, .215), (.60, .51, .36), (.15, .10, .05), sheen=.2, bump=.0062)
    # lacquered seaweed plates
    m = C.Mat('fC_lacquer'); M = m.math; r_, g_, b_ = tex(m, nr, 1.55); e = m.attr('edge')['Fac']; rnd = m.attr('rnd')['Fac']; n = m.node('TexNoise', Vector=m.attr('rest')['Vector'], Scale=17., Detail=4., Roughness=.62)['Fac']; wear = m.maprange(M('ADD', M('MULTIPLY', e, .42), M('ADD', M('MULTIPLY', n, .85), M('MULTIPLY', rnd, .10))), .86, .92, 0, 1, True); wear = M('MAXIMUM', wear, M('MULTIPLY', m.maprange(b_, .62, .95), .5))
    c = m.mix(m.maprange(M('ADD', g_, M('MULTIPLY', M('SUBTRACT', rnd, .5), .5)), .35, .80), (.0030, .0040, .0036), (.0080, .0150, .0070)); c = m.mix(m.maprange(r_, .34, .64, 0, .45), c, (.012, .021, .009)); c = m.mix(wear, c, m.mix(m.maprange(n, .4, .65), (.115, .085, .035), (.045, .050, .020)))
    m.bsdf(**{'Base Color': c, 'Roughness': m.mix(wear, .38, .72), 'IOR': 1.5, 'Normal': m.bump(M('ADD', r_, M('MULTIPLY', wear, -.45)), .8, .0055), 'Coat Weight': m.maprange(wear, 0, .7, 1., .0), 'Coat Roughness': M('ADD', m.maprange(g_, .3, .75, .05, .20), M('MULTIPLY', b_, .20)), 'Coat Normal': m.bump(r_, .45, .0030)}); o['lacquer'] = m.mat
    def metal(name, c0, c1, r0, r1, sc=24., bump=.0035): m = C.Mat('fC_' + name); n = m.node('TexNoise', Vector=m.attr('rest')['Vector'], Scale=sc, Detail=4., Roughness=.6)['Fac']; f = m.maprange(n, .38, .66, 0, 1, True); m.bsdf(**{'Base Color': m.mix(f, c0, c1), 'Metallic': 1., 'Roughness': m.mix(f, r0, r1), 'Normal': m.bump(n, .6, bump)}); o[name] = m.mat
    metal('gold', (.88, .58, .19), (.42, .22, .06), .20, .46); metal('iron', (.060, .055, .052), (.14, .075, .045), .34, .62, 30., .005)
    # cords: plied fibres from the uv of each tube
    def cord(name, c0, c1, c2, strands, pitch, sheen=.3, bump=.004, fuzz=60.):
        m = C.Mat('fC_' + name); M = m.math; u = m.node('SeparateXYZ', Vector=m.node('UVMap')['UV']); ph = M('ADD', M('MULTIPLY', u['X'], strands), M('DIVIDE', u['Y'], pitch)); w = M('ABSOLUTE', M('SINE', M('MULTIPLY', ph, math.pi))); f = m.node('TexNoise', Vector=m.node('CombineXYZ', X=M('MULTIPLY', M('SUBTRACT', M('MULTIPLY', u['X'], strands), M('DIVIDE', u['Y'], pitch)), 6.), Y=M('MULTIPLY', ph, 1.2), Z=m.attr('rnd')['Fac'])['Vector'], Scale=1., Detail=3.)['Fac']; n = m.node('TexNoise', Vector=m.attr('rest')['Vector'], Scale=6., Detail=3.)['Fac']
        c = m.mix(m.maprange(M('ADD', M('MULTIPLY', n, .7), M('MULTIPLY', m.attr('rnd')['Fac'], .4)), .35, .8), c0, c1); c = m.mix(m.maprange(w, .55, .10, 0, .85), c, c2); c = m.mix(m.maprange(f, .55, .75, 0, .35), c, c1); m.bsdf(**{'Base Color': c, 'Roughness': .82, 'Specular IOR Level': .3, 'Sheen Weight': sheen, 'Sheen Roughness': .4, 'Normal': m.bump(M('ADD', w, M('MULTIPLY', f, .5)), 1., bump)}); o[name] = m.mat
    cord('cord', (.52, .030, .010), (.66, .125, .055), (.13, .006, .004), 4., .030); cord('hemp', (.40, .265, .120), (.58, .44, .24), (.13, .075, .030), 9., .045, .25, .006); cord('ito', (.012, .012, .016), (.050, .047, .055), (.003, .003, .004), 5., .020, .2, .004)
    m = C.Mat('fC_leather'); n = m.node('TexNoise', Vector=m.attr('rest')['Vector'], Scale=22., Detail=5.)['Fac']; e = m.attr('edge')['Fac']; m.bsdf(**{'Base Color': m.mix(m.maprange(m.math('ADD', m.math('MULTIPLY', e, .4), n), .5, .95), (.040, .018, .009), (.17, .085, .040)), 'Roughness': .48, 'Normal': m.bump(n, .7, .008)}); o['leather'] = m.mat
    m = C.Mat('fC_horn'); m.bsdf(**{'Base Color': (.030, .017, .010), 'Roughness': .28, 'Coat Weight': .6, 'Coat Roughness': .1}); o['horn'] = m.mat
    m = C.Mat('fC_same'); v = m.node('TexVoronoi', dict(feature='SMOOTH_F1'), Vector=m.attr('rest')['Vector'], Scale=62.)['Distance']; m.bsdf(**{'Base Color': m.mix(m.maprange(v, .25, .6), (.80, .73, .58), (.33, .26, .16)), 'Roughness': .35, 'Normal': m.bump(v, .9, -.010)}); o['same'] = m.mat
    # scabbard: black over vermilion lacquer, rubbed through where a hand and a belt have been
    m = C.Mat('fC_saya'); M = m.math; P = m.attr('rest')['Vector']; n = m.node('TexNoise', Vector=P, Scale=7., Detail=6., Roughness=.66)['Fac']; e = m.attr('edge')['Fac']; w = m.maprange(M('ADD', M('MULTIPLY', e, .36), n), .70, .78, 0, 1, True); w2 = m.maprange(M('ADD', M('MULTIPLY', e, .30), n), .84, .90, 0, 1, True); c = m.mix(w, (.0055, .0045, .0045), (.42, .030, .010)); c = m.mix(w2, c, (.24, .13, .06)); m.bsdf(**{'Base Color': c, 'Roughness': .35, 'Coat Weight': M('SUBTRACT', 1., w2), 'Coat Roughness': m.maprange(n, .3, .7, .04, .20), 'Normal': m.bump(M('MULTIPLY', w, -1.), .8, .004)}); o['saya'] = m.mat
    # blade: polished steel, misty temper line
    m = C.Mat('fC_blade'); M = m.math; e = m.attr('edge')['Fac']; P = m.attr('rest')['Vector']; z = m.node('SeparateXYZ', Vector=P)['Z']; wav = m.node('TexNoise', dict(noise_dimensions='1D'), W=M('MULTIPLY', z, 7.), Detail=3., Roughness=.55)['Fac']; hz = m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (40., 40., 9.)), Scale=1., Detail=3.)['Fac']; d = M('SUBTRACT', e, M('ADD', .20, M('MULTIPLY', M('SUBTRACT', wav, .5), .55))); ha = m.maprange(M('ADD', d, M('MULTIPLY', M('SUBTRACT', hz, .5), .10)), .05, -.05, 0, 1, True); line = m.maprange(M('ABSOLUTE', d), .05, .0, 0, 1, True)
    m.bsdf(**{'Base Color': m.mix(ha, (.50, .52, .56), (.86, .88, .90)), 'Metallic': 1., 'Roughness': M('ADD', m.mix(ha, .10, .27), M('MULTIPLY', line, .08)), 'Anisotropic': .35, 'Normal': m.bump(m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (260., 260., 6.)), Scale=1., Detail=2.)['Fac'], .10, .0010)}); o['blade'] = m.mat; return o


def build(simple=False, parts=('head', 'tongue', 'lids', 'eyes', 'tears', 'body', 'do', 'sode', 'skirt', 'hachimaki', 'belt', 'saya', 'katana'), name='frog_C'):
    C.reset(); co = C.coll('FROG'); arm = R.FrogRig.make_armature(S, co); arm['solver'] = json.dumps(dict(skel=SK, chains=None, hinges=HG)); add_joy_bones(arm); kit = Kit(co, arm, materials(simple))
    for p in parts: globals()['build_' + p](kit)
    print('[frog_C] tris', kit.tris, 'total', sum(kit.tris.values())); C.save_asset(name, co); return kit


if __name__ == '__main__': build()
