"""THE HERO: frog B (the warlord) finished as the star of the film, with frog A's headband and stare and frog C's skin and wet eye.

Run: tools/bl src/kaeru/hero.py             -> build/assets/frog.blend (written next to it first, then swapped in, so a running render never meets half a file)
     tools/bl src/kaeru/hero.py _hero_dev   -> build/assets/_hero_dev.blend (try it in a real shot with FROG=_hero_dev tools/bl src/render.py ...)

Same skeleton, size, pose channels and object names as before. What the names mean to rig.FrogRig:
  KABUTO*, BROW*  the helmet, comes off as one (KABUTO bowl, KABUTO_lining, KABUTO_cords, KABUTO_bow, KABUTO_dew, BROW)
  BADGE*          only on the bare head (BADGE = slice of narutomaki on the headband, BADGE_knot = the knot at the back)
  WET*            only when he is wetter than .25 (WET_drops)
Everything reads the object property 'wet' (0 dry .. 1 just out of the broth), see FrogRig.wet().
"""
import sys, os, json, math, time
import numpy as np
from kaeru import core as C, rig as R, frog_B as B

D2 = math.pi / 180
EYE, RE, K = B.EYE, B.RE, B.K
Part, grid, sstep, gauss, unit, st = B.Part, B.grid, B.sstep, B.gauss, B.unit, B.st
f32 = np.float32
def vec(*a): return np.array(a, float)


# ======================================================================================================================
#  pictures, painted in numpy: cheaper to render than node noise, and richer
# ======================================================================================================================
def picture(name, paint, space='Non-Color', deep=True):
    """paint() -> (H, W, 4) numbers 0..1, first row = top. Packed into the file; alpha is simply a fourth channel. deep = float, for relief that must not show steps."""
    import bpy
    im = bpy.data.images.get(name)
    if im: return im
    a = paint(); h, w = a.shape[:2]; im = bpy.data.images.new(name, w, h, alpha=True, float_buffer=deep); im.colorspace_settings.name = space; im.alpha_mode = 'CHANNEL_PACKED'; im.pixels.foreach_set(np.asarray(a, f32)[::-1].ravel()); im.update(); im.pack(); return im


def fnoise(n, lo, hi, rng, aniso=1.):
    """Periodic band-passed noise, 0..1 around .5; n = size or (rows, columns), lo .. hi cycles per tile, aniso > 1 stretches it along the rows."""
    m, k = (n, n) if np.isscalar(n) else n; fy, fx = np.meshgrid(np.fft.fftfreq(m) * m, np.fft.rfftfreq(k) * k, indexing='ij'); r = np.hypot(fx, fy * aniso); H = np.exp(-(r / hi) ** 2) * (1 - np.exp(-(r / lo) ** 2)); v = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((m, k))) * H, s=(m, k)); return np.clip(.5 + v / v.std() * .18, 0, 1).astype(f32)


def worley(n, k, rng, jit=.85):
    """Tileable cellular field on n x n pixels, k x k cells: F1, F2 (in cells) and the id of the nearest cell."""
    y, x = (np.mgrid[0:n, 0:n] + .5) / n * k; ix, iy = np.floor(x).astype(int), np.floor(y).astype(int); ox, oy = .5 + (rng.random((2, k, k)) - .5) * jit; f1, f2, idn = np.full((n, n), 9., f32), np.full((n, n), 9., f32), np.zeros((n, n), int)
    for dy in range(-2, 3):
        for dx in range(-2, 3): cx, cy = ix + dx, iy + dy; a, b = cy % k, cx % k; d = np.hypot(cx + ox[a, b] - x, cy + oy[a, b] - y).astype(f32); c = d < f1; f2 = np.where(c, f1, np.minimum(f2, d)); idn = np.where(c, a * k + b, idn); f1 = np.where(c, d, f1)
    return f1, f2, idn


def lin2srgb(c): c = np.clip(c, 0, 1); return np.where(c < .0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - .055)
def ramp(x, stops): p = [s[0] for s in stops]; return np.stack([np.interp(x, p, [s[1][k] for s in stops]) for k in range(3)], -1)


IRIS_W, IRIS_H = 2048, 1024


def fibres(rng, lo, hi, reach, skew=0., wob=0., wf=3):
    """Radial threads in polar space (rows = from the pupil out, columns = angle): noise with lo..hi threads per tile that changes only slowly along the rows, sheared and swayed."""
    H, W = IRIS_H, IRIS_W; fx = np.fft.rfftfreq(W) * W; fy = np.fft.fftfreq(H) * H; F = np.fft.rfft2(rng.standard_normal((H, W))); F *= (np.exp(-(fx / hi) ** 2) * (1 - np.exp(-(fx / lo) ** 2)))[None] * np.exp(-(fy / reach) ** 2)[:, None]
    t = np.arange(H) / H; sh = skew * t + wob * sum(np.sin(2 * np.pi * (k + 1) * t + rng.uniform(0, 6.3)) / (k + 1.5) for k in range(wf)); G = np.fft.ifft(F, axis=0) * np.exp(-2j * np.pi * fx[None] * sh[:, None]); v = np.fft.irfft(G, n=W, axis=1); return (v / v.std()).astype(f32)


def sway(img, dx):
    """Shift every pixel sideways by dx (in tiles), wrapping round."""
    H, W = img.shape; x = (np.arange(W)[None] + dx * W) % W; i = np.floor(x).astype(int) % W; f = (x - np.floor(x)).astype(f32); r = np.arange(H)[:, None]; return img[r, i] * (1 - f) + img[r, (i + 1) % W] * f


def iris_img(seed=4):
    """Half an iris unrolled: columns = angle (180 degrees, tileable), rows = 0 at the edge of the pupil .. 1 at the limbus. RGB colour (linear), A relief."""
    rng = np.random.default_rng(seed); H, W = IRIS_H, IRIS_W; t = ((np.arange(H) + .5) / H)[:, None]; u = ((np.arange(W) + .5) / W)[None]; ang = np.minimum(u, 1 - u) * 2                       # 0 at the corners of the eye, 1 at the top
    warp = (fnoise((H, W), 3, 12, rng, 1.6) - .5) * .011; low = fnoise((H, W), 2, 7, rng)
    A = fibres(rng, 8, 24, 2.2, .008, .0016); B1 = fibres(rng, 42, 100, 1.8, .016, .0018); B2 = fibres(rng, 40, 95, 1.8, -.018, .0018); C1 = fibres(rng, 170, 430, 2.4, .010, .0012); C2 = fibres(rng, 150, 400, 2.4, -.013, .0012)
    A, B1, B2, C1, C2 = [sway(x, warp * k) for x, k in ((A, 1.), (B1, 1.), (B2, 1.), (C1, .9), (C2, .9))]
    ridge = lambda x, p=1.6: np.clip(1 - np.abs(x) / 1.05, 0, 1) ** p                                                     # a thread wherever the noise crosses zero
    th = np.maximum(ridge(B1), ridge(B2) * .92); fine = np.maximum(ridge(C1, 1.3), ridge(C2, 1.3)); body = .5 + .5 * np.tanh(A * .75)
    # crypts: lens shaped gaps between the bundles, deepest half way out
    q = sway(fnoise((H, W), 15, 40, rng, 11.), warp); e = q + .16 * (.5 - body) - .60; zone = sstep(.16, .34, t) * sstep(.94, .62, t); gap = sstep(.0, .20, e) * zone; lip = np.clip(1 - np.abs(e) / .045, 0, 1) * zone; th2 = np.maximum(th * (1 - .55 * gap), .8 * lip)
    # collarette: the wavy crest a third of the way out
    c0 = .215 + .055 * (fnoise((1, W), 9, 34, rng) - .5) * 2 + .040 * (fnoise((1, W), 3, 8, rng) - .5) * 2; coll = np.exp(-((t - c0) / .026) ** 2); inner = sstep(c0 + .02, c0 - .03, t)
    f = np.clip(.06 + .30 * body + .46 * th2 + .22 * fine * (1 - .6 * gap) + .10 * (low - .5), 0, 1.2); f = f * (1 - .30 * inner) + inner * .30 * (.35 + fine)
    hot = ramp(t[:, 0], [(.0, (1., .72, .17)), (.07, (1., .66, .115)), (.24, (1., .565, .062)), (.50, (1., .445, .030)), (.74, (.92, .300, .014)), (.89, (.60, .150, .007)), (.97, (.16, .036, .003)), (1., (.040, .010, .001))])[:, None]
    deep = ramp(t[:, 0], [(.0, (.82, .36, .040)), (.10, (.70, .25, .016)), (.30, (.54, .160, .008)), (.60, (.36, .088, .004)), (.85, (.180, .040, .002)), (.96, (.050, .012, .001)), (1., (.012, .003, .0005))])[:, None]
    k = sstep(.14, .84, f)[..., None]; col = deep * (1 - k) + hot * k
    col = col + (np.array([1., .80, .24]) - col) * (sstep(.78, 1.04, f + .12 * coll) * sstep(.96, .66, t) * .62)[..., None]                       # threads that catch the light
    col = col * (1 - .52 * gap * (1 - .45 * th - .25 * fine))[..., None]; col = col + (np.array([1., .68, .13]) - col) * (.38 * coll * (.35 + .65 * th))[..., None]
    # dark reticulation, a frog's signature, thicker towards the rim and in the corners
    n1 = np.abs(sway(fnoise((H, W), 9, 34, rng, 4.5), warp * 1.5) - .5); v = sstep(.060, .008, n1) * sstep(.52, .96, t + .20 * (1 - ang) + .5 * (low - .5)); col = col * (1 - .55 * v * (1 - .4 * th))[..., None]
    # flecks of gold leaf
    for _ in range(120):
        a, b = rng.random(), rng.beta(2.6, 2.2); rx, ry = rng.uniform(.0005, .0011), rng.uniform(.008, .026); i = np.arange(max(int((b - 2.5 * ry) * H), 0), min(int((b + 2.5 * ry) * H) + 2, H)); j = np.arange(int((a - 3 * rx) * W) - 1, int((a + 3 * rx) * W) + 2)
        if not len(i): continue
        g = np.exp(-((((j + .5) / W - a) / rx)[None] ** 2 + (((i + .5) / H - b) / ry)[:, None] ** 2) ** 1.5) * rng.uniform(.25, .65); jj = j % W; col[i[:, None], jj[None]] = col[i[:, None], jj[None]] * (1 - g[..., None]) + np.array([1., .76, .20]) * g[..., None]
    col = col * (1 - .30 * sstep(.30, .0, ang) * sstep(.30, .9, t))[..., None]; col = col * (.90 + .20 * low)[..., None]
    h = .30 * body + .42 * th2 + .20 * fine + .22 * coll - .34 * gap - .12 * v; h = (h - h.min()) / np.ptp(h); return np.concatenate([np.clip(col, 0, 1), h[..., None]], -1).astype(f32)


SKT, SKT_LID = .62, .40                              # cm of skin on one tile; the lids are finer


def skin_img(n=1024, seed=12):
    """Tree frog skin as a macro lens would show it, painted in numpy (after frog C). R relief of the green skin (granules, pores, creases), G pigment, B relief of the belly (cobbles), A gold flecks."""
    rng = np.random.default_rng(seed); f1, f2, i = worley(n, 30, rng); r = rng.random(900); e = f2 - f1; dome = np.clip(e / .55, 0, 1) ** .75 * (.62 + .38 * r[i]); g1, g2, j = worley(n, 74, rng); q = rng.random(74 * 74); fine = np.clip((g2 - g1) / .5, 0, 1) ** .8 * (.5 + .5 * q[j])
    net = np.clip((1 - np.abs(2 * fnoise(n, 5, 20, rng) - 1) - .80) / .2, 0, 1); pore = np.clip(1 - f1 / .16, 0, 1) * (r[i] > .72); h = .62 * dome + .30 * fine - .30 * net - .42 * pore; h = (h - h.min()) / np.ptp(h)
    m1, _, k = worley(n, 46, rng); u = rng.random(46 * 46); star = np.clip(1 - m1 / (.10 + .22 * u[k]), 0, 1) * (u[k] > .45) * np.clip(.4 + 1.2 * fnoise(n, 40, 150, rng), 0, 1); tone = .50 + .34 * (r[i] - .5) + .20 * (dome - .6) + .10 * (fine - .5) + .22 * (fnoise(n, 3, 12, rng) - .5) - .50 * star - .18 * pore
    warp = .16 * (fnoise(n, 20, 70, rng) - .5); fl = np.zeros((n, n), f32)
    for k, a, b, cut, amp in ((7, .04, .15, .70, .9), (13, .02, .20, .74, .85), (52, .10, .14, .88, .7)): c, _, l = worley(n, k, rng); v = rng.random(k * k); fl = np.maximum(fl, np.clip((a + b * v[l] - c + warp * (k < 50)) / .07, 0, 1) * (v[l] > cut) * amp)
    b1, b2, i = worley(n, 21, rng, .75); r = rng.random(441); d = np.clip((b2 - b1) / .62, 0, 1); cob = np.clip(1 - (b1 / .66) ** 2, 0, 1) ** .8 * sstep(0, .45, d) * (.45 + .55 * r[i]); g1, g2, j = worley(n, 44, rng); cob = .84 * cob + .16 * np.clip(1 - (g1 / .7) ** 2, 0, 1)
    return np.clip(np.stack([h, tone, cob, fl], -1), 0, 1)


DT, DH = 1.30, .034                                   # cm on one tile, cm of relief at value 1


def drops_img(n=1024, seed=5):
    """R beads, G rivulets (run down the picture), both as height / DH; B = how wet he has to be before this one is there; A = light caught inside the drop (.5 = none)."""
    rng = np.random.default_rng(seed); px = DT / n; H, G, T, K = np.zeros((n, n), f32), np.zeros((n, n), f32), np.full((n, n), 1.2, f32), np.full((n, n), .5, f32); al = 52 * math.pi / 180; Rs = 1 / math.sin(al); cz = Rs * math.cos(al)
    cap = lambda e: np.sqrt(np.maximum(Rs ** 2 - np.minimum(e, 1) ** 2, 0)) - cz                                         # spherical cap of radius 1
    taken = np.zeros((n, n), bool)
    def stamp(img, cx, cy, r, long_, when, soft=0.):
        k = int(r * long_ / px) + 3; a = np.arange(-k, k + 1); i, j = (int(cy / px) + a) % n, (int(cx / px) + a) % n; dx = a[None] * px; dy = a[:, None] * px; e = np.hypot(dx, np.where(dy > 0, dy / long_, dy)) / r; ins = e < 1; ix = np.ix_(i, j); h = np.where(ins, cap(e) * r / DH, 0)
        new = h > img[ix]; img[ix] = np.where(new, h, img[ix]); T[ix] = np.where(new, when, T[ix]); l = .5 + .50 * np.exp(-((dx / r) ** 2 + (dy / r - .46 * long_) ** 2 * 1.3) / .13) - .34 * float(sstep(.005, .016, r)) * sstep(.70, 1., e) * np.where(dy < 0, 1, .35); K[ix] = np.where(new, l, K[ix]); return ix, ins
    # rivulets: a thread of broth with a heavy head, leaving a broken trail
    for q in range(12):
        x0, y0 = (q + rng.uniform(.15, .85)) / 12 * DT, rng.uniform(0, DT); L = rng.uniform(.45, 1.05) * DT; w = rng.uniform(.0125, .0225); when = rng.uniform(.38, .92); s = np.arange(0, L, px * .8); ph = rng.uniform(0, 6.3, 4); amp = rng.uniform(.4, 1.) * .020
        x = x0 + amp * (np.sin(s / DT * 9 + ph[0]) + .55 * np.sin(s / DT * 21 + ph[1]) + .22 * np.sin(s / DT * 47 + ph[2])); wd = w * (.50 + .22 * np.sin(s / DT * 31 + ph[3]) + .28 * sstep(L * .55, L, s)) * np.clip(1.25 * sstep(0, .10, s), 0, 1); wd = wd * np.where((np.sin(s / DT * 26 + ph[1]) > .72) & (s < L * .72), .25, 1.)
        for a, b, c in zip(x[::3], (y0 + s)[::3], wd[::3]):
            if c > .0025: stamp(G, a % DT, b % DT, c, 1.15, when)
        stamp(G, x[-1] % DT, (y0 + L) % DT, w * 1.75, 1.45, when); stamp(H, x[-1] % DT, (y0 + L) % DT, w * 1.5, 1.2, when)
    # beads, big ones first, no two in the same place
    for num, lo, hi in ((16, .026, .040), (110, .013, .024), (520, .0062, .0125), (1900, .0024, .0058)):
        for _ in range(num):
            for _ in range(12):
                cx, cy, r = rng.uniform(0, DT), rng.uniform(0, DT), rng.uniform(lo, hi); k = int(r * 1.5 / px) + 1; ix = np.ix_((int(cy / px) + np.arange(-k, k + 1)) % n, (int(cx / px) + np.arange(-k, k + 1)) % n)
                if not taken[ix].any(): break
            else: continue
            stamp(H, cx, cy, r, 1 + 5.5 * min(r, .05), float(np.clip(.10 + .80 * rng.random() + 4. * r, .1, .97))); taken[ix] = True
    return np.clip(np.stack([H, G, np.clip(T, 0, 1), K], -1), 0, 1).astype(f32)


class Lattice:
    """Smooth value noise for vertex attributes: slow patterns cost nothing at render time."""
    def __init__(s, seed): s.g = np.random.default_rng(seed).random((32, 32, 32)).astype(f32)
    def one(s, P):
        i = np.floor(P).astype(int); f = P - i; f = f * f * f * (f * (f * 6 - 15) + 10); v = 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1): v = v + s.g[(i[:, 0] + a) % 32, (i[:, 1] + b) % 32, (i[:, 2] + c) % 32] * np.abs(1 - a - f[:, 0]) * np.abs(1 - b - f[:, 1]) * np.abs(1 - c - f[:, 2])
        return v
    def __call__(s, P, scale, octaves=2, rough=.5):
        P = np.asarray(P, float) * scale + 11.3; M = R.pyr((31, 47, 23)); v = 0; w = 0
        for o in range(octaves): v = v + s.one(P) * rough ** o; w += rough ** o; P = P @ M.T * 2.03 + 5.1
        return np.clip(.5 + (v / w - .5) * 1.35, 0, 1)


def finish(b):
    """Every mesh gets what the materials need: tw = weights of the three texture projections, na = slow noise (big, middle, how readily the water film breaks)."""
    big, mid, film = Lattice(3), Lattice(8), Lattice(21)
    for ob in b.coll.objects:
        if ob.type != 'MESH' or 'rest' not in ob.data.attributes: continue
        me = ob.data; n = len(me.vertices)
        if 'paint' in me.attributes and 'bl' not in me.attributes: a = np.empty(n * 4, f32); me.attributes['paint'].data.foreach_get('color', a); C.set_attr(me, 'bl', (a.reshape(-1, 4)[:, 0] - .5) * 2.4); C.set_attr(me, 'soft', np.ones(n)); C.set_attr(me, 'lipd', np.full(n, 9.))
        N = np.empty(n * 3, f32); me.vertex_normals.foreach_get('vector', N); P = np.empty(n * 3, f32); me.attributes['rest'].data.foreach_get('vector', P); P = P.reshape(-1, 3); w = np.abs(N.reshape(-1, 3)) ** 4 + 1e-4
        C.set_attr(me, 'tw', w / w.sum(1, keepdims=True)); C.set_attr(me, 'na', np.stack([big(P, 2.6), mid(P, 8.), film(P, 3.1, 3)], 1))


# ======================================================================================================================
#  materials of the skin and the eye
# ======================================================================================================================
def triplanar(m, im, size, off=(0., 0., 0.), interp='Cubic'):
    """A tile projected along the three axes in rest space, blended with 'tw'. Returns its four channels."""
    P = m.vmath('ADD', m.vmath('SCALE', m.attr('rest')['Vector'], 1 / size), off); p = m.node('SeparateXYZ', Vector=P); w = m.node('SeparateXYZ', Vector=m.attr('tw')['Vector']); col = al = None
    for ax, (u, v) in (('X', ('Y', 'Z')), ('Y', ('X', 'Z')), ('Z', ('X', 'Y'))): t = m.node('TexImage', dict(image=im, interpolation=interp), Vector=m.node('CombineXYZ', X=p[u], Y=p[v])['Vector']); c, a = m.vmath('SCALE', t['Color'], w[ax]), m.math('MULTIPLY', t['Alpha'], w[ax]); col, al = (c, a) if col is None else (m.vmath('ADD', col, c), m.math('ADD', al, a))
    q = m.node('SeparateXYZ', Vector=col); return q['X'], q['Y'], q['Z'], al


def wetness(m): return m.node('Attribute', dict(attribute_type='OBJECT', attribute_name='wet'))['Fac']


def drops(m, W, run=.010):
    """Broth standing on a surface and running down it (along rest -Z). Returns its relief in cm and the light caught inside the drops (-.5 .. .5). Beads stay, rivulets creep down by `run` cm a frame."""
    im = picture('hero_drops', drops_img); M = m.math; P = m.node('SeparateXYZ', Vector=m.vmath('ADD', m.vmath('SCALE', m.attr('rest')['Vector'], 1 / DT), (.31, .17, .43))); w = m.node('SeparateXYZ', Vector=m.attr('tw')['Vector']); w = [M('POWER', w[a], 3.) for a in 'XYZ']; tot = M('ADD', w[0], M('ADD', w[1], w[2]))
    clock = m.node('Value'); clock.n.label = 'frame'; clock.n.outputs[0].driver_add('default_value').driver.expression = 'frame'; fall = M('ADD', P['Z'], M('MULTIPLY', clock['Value'], run / DT)); hs = ks = None
    def layer(u, v, ch, wt):
        nonlocal hs, ks
        t = m.node('TexImage', dict(image=im, interpolation='Cubic'), Vector=m.node('CombineXYZ', X=u, Y=v)['Vector']); c = m.node('SeparateColor', Color=t['Color']); on = M('MULTIPLY', m.maprange(M('SUBTRACT', W, c['Blue']), -.03, .05, 0, 1, True), wt); h = M('MULTIPLY', c[ch], on); k = M('MULTIPLY', M('SUBTRACT', t['Alpha'], .5), M('MULTIPLY', on, M('MINIMUM', M('MULTIPLY', c[ch], 12.), 1.)))
        hs, ks = (h, k) if hs is None else (M('MAXIMUM', hs, h) if ch == 'Green' else M('ADD', hs, h), M('ADD', ks, k))
    w = [M('DIVIDE', a, tot) for a in w]; layer(P['Y'], P['Z'], 'Red', w[0]); layer(P['X'], P['Z'], 'Red', w[1]); layer(P['X'], P['Y'], 'Red', w[2]); layer(P['Y'], fall, 'Green', w[0]); layer(P['X'], fall, 'Green', w[1]); return M('MULTIPLY', hs, DH), ks


BROTH = (1., .82, .50)                               # the colour a thin film of broth gives to what lies under it


def soak(mat, kind, glow=0.):
    """Give a finished material its wet self: a second BSDF, evaluated only while the object property 'wet' is above zero (a dry frog costs nothing extra).
    cloth: darker, glossy, clinging. hard: lacquer with beads and streaks. metal: the same on bare metal."""
    m = C.Mat.__new__(C.Mat); m.mat, m.nt = mat, mat.node_tree; m.out = next(n for n in m.nt.nodes if n.type == 'OUTPUT_MATERIAL'); M = m.math; src = next(n for n in m.nt.nodes if n.type == 'BSDF_PRINCIPLED'); ends = [l.to_socket for l in src.outputs[0].links]; new = m.nt.nodes.new('ShaderNodeBsdfPrincipled'); W = wetness(m); cur = {}
    for a, b in zip(src.inputs, new.inputs):
        if a.is_linked: cur[a.name] = a.links[0].from_socket; m.nt.links.new(cur[a.name], b)
        elif hasattr(a, 'default_value'): cur[a.name] = tuple(a.default_value) if hasattr(a.default_value, '__len__') else a.default_value; b.default_value = a.default_value
    put = lambda k, v: m.set(new, k, v); col = cur['Base Color'][:3] if isinstance(cur['Base Color'], tuple) else cur['Base Color']; rough = cur['Roughness']; na = m.node('SeparateXYZ', Vector=m.attr('na')['Vector'])
    if kind == 'cloth':
        D = m.maprange(M('SUBTRACT', M('MULTIPLY', W, 1.7), M('MULTIPLY', na['Z'], .7)), -.10, .55, 0, 1, True); put('Base Color', m.mix(D, col, m.mix(1., col, (1.34, .95, .70) if glow else (.56, .44, .40), 'MULTIPLY'))); put('Roughness', M('ADD', M('MULTIPLY', rough, M('SUBTRACT', 1., D)), M('MULTIPLY', D, .40))); put('Sheen Weight', M('MULTIPLY', M('SUBTRACT', 1., D), .3)); put('Coat Weight', M('MULTIPLY', D, .50 if glow else .70)); put('Coat Roughness', m.maprange(na['Y'], .3, .7, .10, .26)); put('Coat IOR', 1.30)
        g = m.node('NewGeometry')['Normal']; nm = cur['Normal'] if not isinstance(cur['Normal'], (tuple, float)) else g; put('Coat Normal', m.vmath('NORMALIZE', m.vmath('ADD', m.vmath('SCALE', g, .55), m.vmath('SCALE', nm, .45))))
    else:
        h, k = drops(m, W); film = m.maprange(M('SUBTRACT', M('MULTIPLY', W, 1.05), na['Z']), -.12, .16, 0, 1, True); n = m.bump(M('ADD', h, M('MULTIPLY', M('MULTIPLY', na['Y'], film), .004)), 1., 1.); put('Base Color', m.vmath('SCALE', m.mix(M('MULTIPLY', film, .5), col, m.mix(1., col, BROTH, 'MULTIPLY')), M('ADD', 1., M('MULTIPLY', k, 1.3)))); put('Coat Weight', 1.); put('Coat Normal', n); put('Coat IOR', 1.38); put('Coat Roughness', M('ADD', .015, M('MULTIPLY', M('SUBTRACT', 1., film), .05)))
        if kind == 'metal': put('Normal', m.bump(h, .8, 1., None if isinstance(cur['Normal'], (tuple, float)) else cur['Normal'])); put('Roughness', M('MULTIPLY', rough, M('SUBTRACT', 1., M('MULTIPLY', film, .35))))
    out = new.outputs[0]
    if glow: out = m.mixshader(M('MULTIPLY', D, glow), out, m.node('BsdfTranslucent', Color=m.mix(1., col, (1.5, .95, .8), 'MULTIPLY'))['BSDF'])
    x = m.mixshader(M('GREATER_THAN', W, .001), src.outputs[0], out)
    for e in ends: m.nt.links.new(x, e)
    return mat


SOAK = dict(cloth=('cloth_red', 'cloth_indigo', 'cloth_cream', 'cloth_komon', 'cape', 'cord', 'cloth_lining', 'leather'), hard=('lacquer', 'lacquer_red', 'naruto', 'ray'), metal=('gold', 'gold_polished', 'steel'))


def mat_shade():
    m = C.Mat('hero_shade'); s = m.attr('shade')['Fac']; lp = m.node('LightPath'); m.surface(m.node('BsdfTransparent', Color=m.mix(m.math('MULTIPLY', s, m.math('SUBTRACT', 1., m.math('MAXIMUM', lp['Is Shadow Ray'], lp['Is Diffuse Ray']))), (1, 1, 1), (.20, .085, .035)))['BSDF']); m.mat.diffuse_color = (.1, .05, .02, .1); return m.mat


def mat_broth():
    """Drops of clear golden broth. The eye sees refraction; a little of the light from behind stays in them, so they glow against a lamp. For shadow rays the drop is a lens: brighter than full light below its middle, dark towards its edge."""
    m = C.Mat('hero_broth'); g = m.bsdf(connect=False, **{'Base Color': (1., .91, .68), 'Roughness': 0., 'IOR': 1.34, 'Transmission Weight': 1.}); lp = m.node('LightPath'); body = m.mixshader(.13, g, m.node('BsdfTranslucent', Color=(1., .62, .20))['BSDF'])
    f = m.node('LayerWeight', Blend=.5)['Facing']; lens = m.mix(m.node('NewGeometry')['Backfacing'], (1., .95, .85), m.vmath('SCALE', (1., .84, .56), m.maprange(f, .04, .72, 1.75, .35, True))); m.surface(m.mixshader(m.math('MAXIMUM', lp['Is Shadow Ray'], lp['Is Diffuse Ray']), body, m.node('BsdfTransparent', Color=lens)['BSDF'])); m.mat.diffuse_color = (1, .9, .6, .3); return m.mat


def mat_skin(lid=False):
    """Damp tree frog skin: fresh leaf green with dark war paint, cream below, gold leaf flecks, fine granules under a moist film. Everything is laid down in rest space.
    Attributes: paint (G markings, B mouth lining, A blush), bl (< 0 green .. > 0 cream), soft (0 clean border .. 1 dissolving), lipd (distance to the lip line), rim (lids: round their edge)."""
    m = C.Mat('hero_lid' if lid else 'hero_skin'); M = m.math; rng_ = lambda v, a, b, c=0., d=1.: m.maprange(v, a, b, c, d, True); im = picture('hero_skin', skin_img); pa = m.attr('paint'); s = m.node('SeparateColor', Color=pa['Color']); mark, mouth, blush = s['Green'], s['Blue'], pa['Alpha']
    na = m.node('SeparateXYZ', Vector=m.attr('na')['Vector']); big, mid, slow = na['X'], na['Y'], na['Z']; h, tone, cob, gold = triplanar(m, im, SKT_LID if lid else SKT); tn = M('SUBTRACT', tone, .5); mn = M('SUBTRACT', mid, .5); bl, soft = m.attr('bl')['Fac'], m.attr('soft')['Fac']
    # greens
    col = m.ramp(M('ADD', M('MULTIPLY', big, .66), M('ADD', M('MULTIPLY', mid, .34), M('MULTIPLY', tn, .30))), [(.20, (.014, .098, .009)), (.44, (.046, .245, .016)), (.62, (.115, .385, .026)), (.84, (.240, .500, .044))]); col = m.mix(rng_(tone, .30, .06, 0, .55), col, (.006, .030, .006))
    b = M('ADD', bl, M('MULTIPLY', soft, M('ADD', M('MULTIPLY', mn, .9), M('ADD', M('MULTIPLY', M('SUBTRACT', cob, .5), .34), M('MULTIPLY', tn, .3))))); col = m.mix(rng_(b, -1.5, -.12, 0, .92), col, (.330, .520, .060))
    # war paint: crisp organic islands with a pale coast
    mk = M('ADD', mark, M('ADD', M('MULTIPLY', mn, .17), M('ADD', M('MULTIPLY', M('SUBTRACT', cob, .5), .07), M('MULTIPLY', tn, .10)))); isl = rng_(mk, .455, .525); col = m.mix(M('MULTIPLY', rng_(mk, .30, .455), M('MULTIPLY', M('SUBTRACT', 1., isl), .42)), col, (.250, .470, .055)); col = m.mix(M('MULTIPLY', isl, .86), col, m.mix(rng_(tone, .3, .7), (.006, .034, .010), (.014, .068, .018)))
    col = m.mix(M('MULTIPLY', gold, m.maprange(M('ADD', slow, M('MULTIPLY', mn, .3)), .38, .70, .06, .80)), col, (.62, .62, .13))
    # cream underside
    cr = m.mix(rng_(big, .30, .70), (.88, .80, .57), (.83, .70, .43)); cr = m.mix(rng_(cob, .40, .02, 0, .10), cr, (.66, .48, .30)); bm = rng_(M('DIVIDE', b, M('ADD', .16, M('MULTIPLY', soft, .50))), -1., 1.); col = m.mix(bm, col, cr); col = m.mix(M('MULTIPLY', blush, .62), col, (.93, .30, .16))
    # lips and mouth
    if not lid: lip = m.attr('lipd')['Fac']; col = m.mix(rng_(lip, .034, .006, 0, .72), col, (.225, .070, .040))
    inside = m.mix(rng_(mouth, 1.05, 1.5), m.mix(rng_(mouth, .35, 1.), (.56, .16, .10), (.16, .018, .018)), (.012, .010, .004)); wetm = rng_(mouth, .02, .5); col = m.mix(wetm, col, inside)
    relief = M('MULTIPLY', M('ADD', M('MULTIPLY', M('MULTIPLY', h, .0027), M('SUBTRACT', 1., M('MULTIPLY', bm, .85))), M('MULTIPLY', M('MULTIPLY', cob, .0030), M('ADD', bm, .06))), .62 if lid else 1.)
    if lid:       # fine wrinkles that run along the edge, then the edge itself: dark, wet, pinkish inside
        uv = m.node('SeparateXYZ', Vector=m.node('UVMap')['UV']); v = uv['Y']; wr = M('SINE', M('ADD', M('MULTIPLY', v, 150.), M('ADD', M('MULTIPLY', mid, 9.), M('MULTIPLY', tone, 3.2)))); wr = M('MULTIPLY', M('POWER', M('ADD', M('MULTIPLY', wr, .5), .5), 3.), M('MULTIPLY', rng_(v, .34, .03), rng_(slow, .25, .6, .25, 1.))); relief = M('SUBTRACT', relief, M('MULTIPLY', wr, .0016)); col = m.mix(M('MULTIPLY', wr, .30), col, (.012, .050, .008))
        rim = m.attr('rim')['Fac']; rj = M('ADD', rim, M('ADD', M('MULTIPLY', mn, .10), M('MULTIPLY', tn, .10))); col = m.mix(rng_(rj, .03, .24), col, m.ramp(rj, [(.14, (.010, .026, .005)), (.30, (.008, .008, .003)), (.48, (.030, .016, .006)), (.66, (.130, .060, .030)), (.86, (.090, .024, .015)), (1., (.03, .008, .006))]))
    else:         # the socket under the lids
        q = m.node('SeparateXYZ', Vector=m.attr('rest')['Vector']); q = m.node('CombineXYZ', X=M('ABSOLUTE', q['X']), Y=q['Y'], Z=q['Z'])['Vector']; er = m.vmath('LENGTH', m.vmath('SUBTRACT', q, tuple(K['eye'])), out=1); col = m.mix(rng_(M('ADD', er, M('MULTIPLY', tn, .004)), .4595, .4535), col, (.055, .015, .010))
    n1 = m.bump(relief, 1., 1.); ng = m.node('NewGeometry')['Normal']; nc = m.vmath('NORMALIZE', m.vmath('ADD', m.vmath('SCALE', ng, .60), m.vmath('SCALE', n1, .40))); film = rng_(slow, .30, .62); moist = rim if lid else rng_(lip, .060, .012)
    m.bsdf(**{'Base Color': col, 'Roughness': M('ADD', m.maprange(tone, .2, .8, .50, .38), M('MULTIPLY', wetm, .08)), 'IOR': 1.42, 'Normal': n1, 'Subsurface Weight': .40, 'Subsurface Radius': (.95, .66, .20), 'Subsurface Scale': .082, 'Subsurface Anisotropy': .2,
              'Coat Weight': M('MULTIPLY', M('MAXIMUM', M('ADD', .42, M('MULTIPLY', film, .50)), moist), M('SUBTRACT', 1., M('MULTIPLY', wetm, .5))), 'Coat Roughness': M('ADD', .045, M('MULTIPLY', M('SUBTRACT', 1., M('MAXIMUM', film, moist)), .19)), 'Coat IOR': 1.40, 'Coat Normal': nc})
    dry = m.out.inputs['Surface'].links[0].from_socket; W = wetness(m); hd, kd = drops(m, W); F = rng_(M('SUBTRACT', M('ADD', M('MULTIPLY', W, 1.30), -.12), slow), -.16, .16)          # F: where the film of broth is closed
    cw = m.mix(M('MULTIPLY', F, .72), col, m.mix(1., col, BROTH, 'MULTIPLY')); cw = m.vmath('SCALE', cw, M('ADD', M('SUBTRACT', 1., M('MULTIPLY', F, .10)), M('MULTIPLY', kd, 1.5))); nw = m.bump(M('ADD', hd, M('ADD', M('MULTIPLY', relief, m.maprange(F, 0, 1, .40, .16)), M('MULTIPLY', M('MULTIPLY', mid, F), .0045))), 1., 1.)
    wet = m.bsdf(connect=False, **{'Base Color': cw, 'Roughness': .36, 'IOR': 1.42, 'Normal': nc, 'Subsurface Weight': .44, 'Subsurface Radius': (.95, .66, .20), 'Subsurface Scale': .092, 'Subsurface Anisotropy': .2, 'Coat Weight': m.maprange(F, 0, 1, .75, 1.), 'Coat Roughness': M('ADD', .014, M('MULTIPLY', M('SUBTRACT', 1., F), .10)), 'Coat IOR': 1.48, 'Coat Tint': m.mix(F, (1, 1, 1), (1., .93, .78)), 'Coat Normal': nw}); m.surface(m.mixshader(M('GREATER_THAN', W, .001), dry, wet))
    c0 = m.mix(M('MULTIPLY', rng_(mark, .42, .54), .8), (.060, .265, .020), (.010, .052, .014)); c0 = m.mix(rng_(bl, -.4, .4), c0, (.86, .75, .50)); c0 = m.mix(wetm, c0, (.22, .045, .035)); c0 = m.mix(rng_(rim, .10, .34), c0, (.030, .018, .008)) if lid else c0
    B.lod(m, **{'Base Color': c0, 'Roughness': .42, 'Coat Weight': .7, 'Coat Roughness': .12, 'Coat IOR': 1.36}); m.mat.diffuse_color = (.07, .30, .03, 1); return m.mat


PUP_W, PUP_H, HONEY = .59, .325, .50                 # half axes of the pupil at 1.0 in radii of the iris; the glow inside the iris


def mat_eye():
    """Honey with the sun behind it. The iris is a painting in polar space stretched between the pupil and the rim: its threads flow round the oval pupil and move with ob['pupil'] (.3 slit .. 1.5 wide)."""
    def paint(): a = iris_img(); a[..., :3] = lin2srgb(a[..., :3]); return a
    m = C.Mat('hero_eye'); M = m.math; im = picture('hero_iris', paint, 'sRGB', False); co = m.node('SeparateXYZ', Vector=m.attr('eyeco')['Vector']); x, z = M('DIVIDE', co['X'], B.R_IRIS), M('DIVIDE', co['Z'], B.R_IRIS); r = M('SQRT', M('ADD', M('MULTIPLY', x, x), M('MULTIPLY', z, z))); ri = M('DIVIDE', 1., M('MAXIMUM', r, .01))
    pu = m.node('Attribute', dict(attribute_type='OBJECT', attribute_name='pupil'))['Fac']; pa = M('MULTIPLY', M('ADD', .40, M('MULTIPLY', pu, .60)), PUP_W); pb = M('MULTIPLY', M('MAXIMUM', pu, .05), PUP_H); q = lambda c, h: M('POWER', M('ABSOLUTE', M('DIVIDE', M('MULTIPLY', c, ri), h)), 2.15); rp = M('POWER', M('ADD', q(x, pa), q(z, pb)), -1 / 2.15); t = M('DIVIDE', M('SUBTRACT', r, rp), M('MAXIMUM', M('SUBTRACT', 1., rp), .05))
    tx = m.node('TexImage', dict(image=im, interpolation='Cubic'), Vector=m.node('CombineXYZ', X=M('DIVIDE', M('ARCTAN2', z, x), math.pi), Y=M('SUBTRACT', 1., M('MINIMUM', M('MAXIMUM', t, .002), .998)))['Vector']); col, hg = tx['Color'], tx['Alpha']; out = m.maprange(r, .985, 1.02, 0, 1, True); pm = m.maprange(M('ADD', t, M('MULTIPLY', M('SUBTRACT', hg, .5), .022)), .016, -.010, 0, 1, True)
    vein = m.node('TexNoise', Vector=m.attr('eyeco')['Vector'], Scale=11., Detail=4, Distortion=1.5)['Fac']; scl = m.mix(m.maprange(vein, .52, .72, 0, .5, True), (.235, .130, .052), (.150, .045, .016)); scl = m.mix(m.maprange(r, 1.00, 1.09, 0, 1, True), (.040, .014, .004), scl)
    ip = M('MULTIPLY', M('SUBTRACT', 1., out), M('SUBTRACT', 1., pm)); col = m.mix(pm, m.mix(out, col, scl), (.0012, .001, .001)); bowl = M('MULTIPLY', M('MULTIPLY', r, r), -.060); nb = m.bump(M('MULTIPLY', M('ADD', M('MULTIPLY', hg, .0110), bowl), ip), 1., 1.)
    glow = M('MULTIPLY', ip, M('MULTIPLY', HONEY, m.maprange(t, .0, .85, 1.25, .45)))
    m.bsdf(**{'Base Color': col, 'Metallic': M('MULTIPLY', ip, .15), 'Roughness': m.mix(ip, (.55,) * 3, (.36,) * 3), 'Specular IOR Level': M('MULTIPLY', M('SUBTRACT', 1., pm), .4), 'Normal': nb, 'Subsurface Weight': M('MULTIPLY', out, .25), 'Subsurface Radius': (.8, .4, .25), 'Subsurface Scale': .04, 'Emission Color': m.mix(ip, (0, 0, 0), col), 'Emission Strength': glow}); m.mat.diffuse_color = (.85, .5, .06, 1); return m.mat


# ======================================================================================================================
#  the bare head
# ======================================================================================================================
def orbit(P):
    """Fleshy ring around the eye opening (rest space)."""
    l = B.eye_local(P); op, r = B.eye_open(l); return np.where(r > .25, np.hypot((op - .15) * r, r - .462) - .034, 1.)


def skull(P): P = np.asarray(P, f32); return C.smin(B.head_base(P), orbit(P), .07)          # outside of the head: what cloth and metal rest on


class Head(B.Head):
    """Frog B's head with the crown closed: he takes the helmet off."""
    def __init__(s, vox=.0305):
        t0 = time.time(); g = np.linspace(0, 1.6, 200); s.tab_t = g; lo, hi = np.full(200, .5), np.full(200, 1.5)
        for _ in range(26): m = (lo + hi) / 2; a = g * B.PHC; d = B.head_base(np.stack([m * np.sin(a), B.AXY - m * np.cos(a), B.mouth_z(g)], -1).astype(f32)); hi = np.where(d > 0, m, hi); lo = np.where(d > 0, lo, m)
        s.tab_r = (lo + hi) / 2; V, Q = C.sdf_mesh(s.sculpt, (-1.2, -1.24, 1.60), (1.2, .92, 3.68), vox); V = C.smooth_mesh(V, Q, 2); V = B.project(s.sculpt, V, 2); nos = s.sculpt_pt(B.NOSTRIL); ax = lambda c: np.linalg.norm(np.abs(c * [1, 0, 0]) + c * [0, 1, 1] - nos, axis=1)
        cen = V[Q].mean(1); op, rr = B.eye_open(B.eye_local(cen)); _, tt, dd, _ = B.unwarp(cen.astype(f32)); near = (rr < .60) & (op > -.10) & (op < .24) | (np.abs(dd) < .105) & (tt < 1.15) & (s.skin_depth(cen) < .085) | (ax(cen) < .13)
        V, Q, N = B.refine(V, Q, near); V = B.project(s.sculpt, V, 3); V, Q, N = B.refine(V, Q, ax(V[Q].mean(1)) < .075, N); V = B.project(s.sculpt, V, 3)
        s.Vs = V; P, t, d, h = B.unwarp(V.astype(f32)); keep = (np.linalg.norm(B.eye_local(P), axis=1) > .395) & (P[:, 2] > 1.70); dep = s.skin_depth(P.astype(f32), rest=True)
        s.V, s.F, s.t, s.d, s.dep = B.compact(P.astype(float), [Q] + N, keep, t, d, dep); s.nv = len(s.V); print(f'  head: {s.nv} verts, {sum(len(f) for f in s.F)} faces, {time.time() - t0:.1f}s')

    def paint(s):
        """Frog B's paint with new markings: G is .5 on the coast of an island and falls evenly to both sides, so the shader can draw it crisp."""
        p = super().paint(); q = np.stack([np.abs(s.V[:, 0]), s.V[:, 1], s.V[:, 2]], 1); out = np.zeros(len(q))
        for P, r in ((((.99, -.40, 2.845), (1.07, -.12, 2.80), (1.03, .22, 2.70), (.80, .60, 2.56)), (.030, .078, .092, .030)), (((0, -.86, 2.72), (0, -.62, 2.82), (0, -.34, 2.90)), (.012, .085, .030)), (((.56, -.02, 3.46), (.60, .20, 3.28), (.55, .33, 3.02)), (.060, .105, .040))):
            L = B.spline(np.array(P), 40); L = L - ngrad(skull, L) * skull(L)[:, None]; R_ = np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, len(r)), r); d = np.linalg.norm(q[:, None] - L[None], axis=2) - R_[None]; out = np.maximum(out, np.clip(.5 - 4 * d.min(1), 0, 1))
        p[:, 1] = out; return p

    def borders(s):
        """Fields that change evenly from vertex to vertex, so the borders drawn from them are clean at any distance: green/cream, how much it dissolves, distance to the lip line."""
        dz = s.V[:, 2] - B._bz(s.t); w = .035 + .13 * sstep(.95, 1.5, s.t); return dict(bl=np.clip(-dz / w, -4, 4), soft=sstep(1.10, 1.70, s.t), lipd=np.hypot(s.d, np.maximum(s.t - 1., 0) * B.PHC) + 9. * (s.dep > .05))


# ======================================================================================================================
#  eyelids.  Three shells per eye that turn about the eye's own axis: a lid that slides, the heavy fold it slides under, a lower lid (plus frog B's second one for the smile)
#  Elevations in degrees above the eye's equator, u = 0..1 from corner to corner. The rig's lidU / lidL bones only say how far; helper bones shape the motion (Builder.helpers).
# ======================================================================================================================
R_IN, R_LID, R_FOLD = .418, .4465, .4515                             # inside of the lids, outside of the sliding lid, inside of the fold
_arc = lambda u: 1 - np.sin(np.pi * np.asarray(u)) ** 1.2
def lid_seam(u): return -20. + 16. * _arc(u)                         # where the lids meet: a calm downward curve, lower than the middle of the eye
def lid_open(u): return 25. - 12. * _arc(u)                          # the upper lid when no channel is touched: noble, a little heavy
def fold_open(u): return 36. - 16. * _arc(u)
LID_TURN, LOW_TURN = 45., 17.                                        # what is left of the rig's 78 and 34 degrees at blink = 1
LID_A = .805; LID_K, LOW_K = (78 * LID_A - LID_TURN) / 78 ** 2 / D2, (34 - LOW_TURN) / 34 ** 2 / D2      # edge of the lid: rest 25, brow .9 squint .4 (steel) 6.5, blink .5 -2, shut -20, blink -.25 (shock) 58 degrees


def lid_profile(span, Ro, Ri, no, lash, swell=(), thin=None):
    """Section of a lid from its hidden top, over the outside and round the free edge to the inside: degrees from the edge, radius, rim (0 skin, .3 .. .9 round the edge, 1 inside)."""
    mid, hw = (Ro + Ri) / 2, (Ro - Ri) / 2; bc = hw / mid / D2; b = bc + (span - bc) * np.linspace(1, 0, no) ** 1.8; r = Ro + sum(a * gauss(b - c, w) * (1 - .0 * b) for a, c, w in swell)
    if thin: r = Ri + (r - Ri) * (1 - (1 - thin[2]) * sstep(thin[0], thin[1], b))
    a = np.linspace(12, 168, 10) * D2; e = sum(q * gauss(bc - c, w) for q, c, w in swell); rr = np.where(a < np.pi / 2, hw + e / 2, hw); m2 = mid + np.where(a < np.pi / 2, e / 2, 0.)
    return np.concatenate([b, bc - bc * np.sin(a), [bc, 7., 26.]]), np.concatenate([r, m2 + rr * np.cos(a), [Ri] * 3]), np.concatenate([.30 * sstep(max(lash, .01), 0., b - bc), .30 + .60 * a / np.pi, [1.] * 3])


def lid_shell(edge, sg, bone, prof, nu=96, shut=None, mat='lid'):
    """edge(u) = elevation of the free edge; sg +1 = the lid hangs from above. Returns the Part and, if shut(u) is given, the vertex offsets that bend the edge onto that line."""
    be, rad, rim = prof; u = np.linspace(.010, .990, nu); a = u * np.pi; sa = np.sin(a)[:, None]; m = len(be); rest = rad[-1] + (R_LID - R_IN) * .6; Rr = np.where(rad[None] > rest, rest + (rad[None] - rest) * sa ** .45, rad[None])
    def pos(e): th = e * D2; return B.eye2rest(np.stack([Rr * np.cos(a)[:, None], -Rr * sa * np.cos(th), Rr * sa * np.sin(th)], -1).reshape(-1, 3))
    e0 = edge(u)[:, None] + sg * be[None]; V = pos(e0); F = grid(nu, m); F = F if sg < 0 else F[:, ::-1]; tile = lambda x: np.tile(x, nu); P = Part()
    P.add(V, F, mat, bone, np.stack([np.repeat(a, m), tile(be) * D2], 1) * R_LID, paint=np.stack([np.zeros(len(V)), .16 + .14 * sstep(26, 4, tile(be)), np.zeros(len(V)), np.zeros(len(V))], 1), rim=tile(rim)); return P, None if shut is None else pos(e0 + (shut(u) - edge(u))[:, None] * (1 - sstep(10, 70, be))[None]) - V


def tear_line(edge, bone, sg, r=.0095):
    """The bead of tears that stands along a lid margin."""
    u = np.linspace(.09, .91, 64); a = u * np.pi; e = edge(u) + sg * 1.4; th = e * D2; q = R_IN + .001; c = np.stack([q * np.cos(a), -q * np.sin(a) * np.cos(th), q * np.sin(a) * np.sin(th)], 1); V, F, _ = C.tube(c, r * np.sin(a) ** .6, 8, caps=False); P = Part(); P.add(B.eye2rest(V), F, 'cornea', bone); return P


def lid_shade(edge, bone, n=44, m=8, wide=24.):
    """The soft shadow of the upper lid on the eyeball: a strip of darkening film just under the cornea, travelling with the lid."""
    u = np.linspace(.03, .97, n); a = u * np.pi; k = np.linspace(0, 1, m); e = edge(u)[:, None] + 6 - k[None] * (6 + wide * np.sin(a)[:, None] ** .7); th = e * D2; q = .3985; sa = np.sin(a)[:, None]; P = Part()
    P.add(B.eye2rest(np.stack([np.broadcast_to(q * np.cos(a)[:, None], e.shape), -q * sa * np.cos(th), q * sa * np.sin(th)], -1).reshape(-1, 3)), grid(n, m), 'shade', bone, shade=np.tile(sstep(1., .12, k), n)); return P


def lids(b):
    up = lid_profile(112, R_LID, R_IN, 26, 4.2, [(.0060, 3.2, 3.0), (-.0035, 9.5, 1.8), (.0020, 14., 4.)]); fold = lid_profile(78, .4745, R_FOLD, 22, .0, [(.0060, 9., 6.)], thin=(12, 44, .15)); low = lid_profile(80, R_LID - .003, R_IN, 22, 3.4, [(.0050, 3., 3.), (-.0030, 9., 2.), (.0040, 16., 5.)]); joy = lid_profile(74, R_LID + .0085, R_IN + .003, 18, 3.4, [(.0050, 6., 5.)])
    shut = lambda u: lid_seam(u) + LID_TURN - .6; U, dU = lid_shell(lid_open, 1, 'x.lidU.L', up, 104, shut); L_, _ = lid_shell(lambda u: lid_seam(u) - LOW_TURN, -1, 'x.lidM.L', low, 104); Fd, _ = lid_shell(fold_open, 1, 'x.lidF.L', fold, 88); J, _ = lid_shell(lambda u: -62. - 14. * (1 - np.sin(np.pi * u)), -1, 'x.lidL.L', joy, 64)
    T = tear_line(lambda u: lid_seam(u) - LOW_TURN, 'x.lidM.L', -1); T.F = [f[:, ::-1] for f in T.F]
    for nm, p in (('LIDU', U), ('LIDF', Fd), ('LIDL', L_), ('LIDH', J), ('TEAR', T), ('TEAR_shade', lid_shade(lid_open, 'x.lidU.L'))):
        for q, o, g in (('L', p, 1), ('R', p.mirror(), -1)):
            ob = o.build(f'{nm}_{q}', b)
            if nm == 'LIDU': ob.shape_key_add(name='Basis'); k = ob.shape_key_add(name='shut', from_mix=False); k.data.foreach_set('co', ((o.V[0]) + dU * [g, 1, 1]).astype(f32).ravel()); b.drive(k, 'value', None, 'smoothstep(.75,1.30,-u)', q)


# ======================================================================================================================
#  headband: a folded strip of cotton over both brows, a slice of narutomaki in front, the knot at the back of the skull
# ======================================================================================================================
BAND_Z, BAND_K, BAND_W = 3.050, -.535, .205                          # it lies in the plane z = BAND_Z + BAND_K y
R_CLEAR = .500                                                       # the band passes this far from the middle of the eye: the lids (.45) slide under it


def band_field(P): P = np.asarray(P, f32); return C.smin(skull(P), np.linalg.norm(np.stack([np.abs(P[..., 0]), P[..., 1], P[..., 2]], -1) - EYE.astype(f32), axis=-1) - R_CLEAR, .02)


def hull2(P):
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    def half(P):
        h = []
        for p in P:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0: h.pop()
            h.append(p)
        return h
    return np.array(half(P)[:-1] + half(P[::-1])[:-1])


def ngrad(fn, P): return unit(B.grad(fn, np.asarray(P, f32)))


class Band:
    """The path of the headband: convex hull of a tilted section through the head, so the cloth lies on the brows and is taut across the hollows.
    C (n,3) centre line from the back round his right side, the front, his left side; T along, N out, X up; bridge = 1 where it hangs free; f = 0..1, .5 = front."""
    def __init__(s, n=300, c=.10):
        ey = unit(vec(0, 1, BAND_K)); o = vec(0, c, BAND_Z + BAND_K * c); ph = np.linspace(-np.pi, np.pi, 900, endpoint=False); D = np.sin(ph)[:, None] * vec(1, 0, 0) - np.cos(ph)[:, None] * ey; tt = np.linspace(1.35, .10, 500); r = np.zeros(len(ph)); done = np.zeros(len(ph), bool); prev = band_field(o + D * tt[0])
        for a, b in zip(tt[:-1], tt[1:]): d = band_field(o + D * b); h = ~done & (d < 0); r[h] = b + (a - b) * (d[h] / (d[h] - prev[h])); done |= h; prev = d
        H = hull2(np.stack([np.sin(ph) * r, -np.cos(ph) * r], 1)[done]); H = np.concatenate([H, H[:1]]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(H, axis=0), axis=1))]); a = np.arctan2(H[:-1, 0], H[:-1, 1]); k = int(np.argmin(np.abs(np.abs(a)) + (H[:-1, 1] < 0) * 9))
        H = np.roll(H[:-1], -k, 0); H = np.concatenate([H, H[:1]]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(H, axis=0), axis=1))]); g = np.linspace(0, L[-1], n, endpoint=False); q = np.stack([np.interp(g, L, H[:, i]) for i in (0, 1)], 1); s.len = L[-1]; s.s = g
        ro = lambda x, it=1: x if it == 0 else ro((np.roll(x, 1, 0) + 2 * x + np.roll(x, -1, 0)) / 4, it - 1); q = ro(q, 6)
        if q[n // 4, 0] > 0: q = np.roll(q[::-1], 1, 0)                    # start at the back, then his right side
        s.C = o + q[:, :1] * vec(1, 0, 0) + q[:, 1:] * ey; s.bridge = np.clip((band_field(s.C) - .006) / .02, 0, 1); T = unit(np.roll(s.C, -1, 0) - np.roll(s.C, 1, 0)); N = ngrad(band_field, s.C); free = s.bridge > 0; N[free] = 0
        for _ in range(4000): N[free] = ((np.roll(N, 1, 0) + np.roll(N, -1, 0)) / 2)[free]
        N = ro(unit(N), 10); N -= T * (N * T).sum(1, keepdims=True); N = unit(N); X = unit(np.cross(N, T)); X *= np.sign(X[:, 2].mean()); s.bridge = ro(s.bridge, 8); s.T, s.f = T, np.arange(n) / n; s.n = n
        fr = gauss(s.f - .5, .17); a = -13 * D2 * fr; s.N, s.X = N * np.cos(a)[:, None] + X * np.sin(a)[:, None], X * np.cos(a)[:, None] - N * np.sin(a)[:, None]      # over the eyes the lower edge stands away like the peak of a cap
        s.N *= np.sign((s.N * N).sum(1))[:, None]

    def sheet(s, t, off=0.):
        """Rows t (-1..1 across) of the cloth, pushed out of the skin and lying on it where it is not taut. (n, len(t), 3)"""
        narrow = 1 - .42 * sstep(.13, .015, np.minimum(s.f, 1 - s.f)); out = []
        for q in t:
            p = s.C + s.X * (q * narrow * BAND_W / 2)[:, None]
            for _ in range(6): d = band_field(p); G = (ngrad(band_field, p) * s.N).sum(1); mv = -d / np.maximum(G, .35); p = p + s.N * np.where(mv > 0, mv, np.maximum(mv, -.05) * np.clip(1 - 1.6 * np.maximum(s.bridge, .9 * gauss(s.f - .5, .19)), 0, 1))[:, None]
            out.append(p)
        return np.stack(out, 1) + s.N[:, None] * off


def band(bd):
    """The strip itself: a towel folded lengthwise, its folds wandering a little, drawn into gathers where it runs into the knot."""
    P = Part(); m = 19; t = np.linspace(-1, 1, m); S = bd.sheet(t); f = bd.f[:, None]; back = np.minimum(f, 1 - f); g = sstep(.12, .015, back); T = t[None]; L = bd.s[:, None]
    w1 = T + .10 * np.sin(L * 1.7 + .6) + .05 * np.sin(L * 4.1); saw = lambda x, k=9.: (lambda u: u * sstep(1.0, 1 - 1 / k, u))(np.mod(x, 1.)); fold = .011 * saw(w1 * .88 + .43) + .007 * saw(-w1 * 1.45 + .15 + .2 * np.sin(L * 1.1))
    soft = .0045 * np.sin(L * 9 + T * 3.2 + 2 * np.sin(L * 2.3)) * (.35 + .65 * sstep(.33, .15, back)) + .0025 * np.sin(L * 23 + 5 * T); hem = .0035 * np.exp(-((np.abs(T) - .93) / .07) ** 2) - .010 * np.abs(T) ** 14; gath = g * .013 * (np.cos(T * 8.6 + 1.2 * np.sin(L * 6)) + .5)
    O = S + bd.N[:, None] * (.012 + fold * (1 - .6 * g) + soft + hem + gath)[..., None]; j = np.array([18, 14, 9, 4, 0]); I = (S + bd.N[:, None] * .001)[:, j]; k = m + len(j); V = np.concatenate([O, I], 1).reshape(-1, 3); F = B.orient(V, [grid(bd.n, k, cu=True, cv=True)]); uv = np.stack([np.repeat(bd.s, k), np.tile(np.concatenate([t, t[j]]) * BAND_W / 2, bd.n)], 1); P.add(V, F, 'cloth_red', 'head', uv, thin=np.repeat(bd.bridge, k)); return P


def knot(bd):
    """Bare head only: the ends of the band pass through a tight collar of cloth, two short bights stick out."""
    c = bd.C[0]; N = bd.N[0]; X = vec(1, 0, 0); U = unit(np.cross(N, X)); U = U * np.sign(U[2]); f3 = lambda a: np.asarray(a, f32)
    def fn(Q):
        q = np.asarray(Q, f32) - f3(c); x, u, h = q @ f3(X), q @ f3(U), q @ f3(N); r = np.hypot(x, u); d = C.sd_ellipsoid(np.stack([x, h - .062, u], -1), (0, 0, 0), (.060, .064, .080)) + .0050 * np.sin(x * 100 + 1.6 * np.sin(u * 30)) * sstep(.0, .05, h)
        for g, rx, up in ((1, .125, .030), (-1, .112, .012)):
            w = np.stack([x * g - rx * .98, h - .040 - .22 * np.maximum(x * g, 0) ** 1.0, u - up * (x * g / .2)], -1); b = C.sd_ellipsoid(w, (0, 0, 0), (rx, .040, .068)); e = np.arctan2(u, x * g + .02); b = b + .0062 * np.sin(e * 9 + 14 * r + g) * sstep(.03, .08, x * g); d = C.smin(d, b, .008)
        return d
    V, Q = C.sdf_mesh(fn, c - [.32, .22, .24], c + [.32, .30, .24], .0125); V = B.project(fn, C.smooth_mesh(V, Q, 1), 2); q = V - c; P = Part(); P.add(V, B.orient(V, [Q.astype(int)]), 'cloth_red', 'head', np.stack([q @ U, q @ X], 1)); return P


def badge(bd):
    """The slice of fish cake he wears as his crest, sewn to the band with two stitches of indigo thread."""
    i = bd.n // 2; m = 84; a = np.linspace(0, 2 * np.pi, m, endpoint=False); e, up = bd.N[i], bd.X[i]; lat = np.cross(up, e); r = .128; c = bd.sheet([0.])[i, 0] + e * .030; lob = np.abs(np.cos(a * 7)) ** .75; P = Part(); V, co = [], []
    for k, h in ((1., -.10), (1.02, .05), (1.02, .14), (.985, .235), (.93, .275), (.80, .288), (.6, .290), (.4, .290), (.2, .290), (.02, .290)): q = k * (1 - (.105 - .105 * lob) * sstep(.55, 1, k)); V.append(c + (np.cos(a) * q * r)[:, None] * lat + (np.sin(a) * q * r)[:, None] * up + e * h * r); co.append(np.stack([np.cos(a) * q, np.sin(a) * q, 0 * a], 1))
    V, co = np.concatenate(V), np.concatenate(co); g = grid(10, m, cv=True); q = V[g[m * 4]]; g = g if np.cross(q[1] - q[0], q[2] - q[0]) @ e > 0 else g[:, ::-1]; P.add(V, [g, np.arange(m)[None, ::-1]], 'naruto', 'head', monco=co)
    for sg in (1, -1):
        for d in (-.13, .13): q = np.linspace(-1, 1, 9); B.add_tube(P, c + lat * r * (sg * .80 + .16 * q)[:, None] + up * r * (d + .22 * q * sg)[:, None] + e * (r * .29 + .010 * np.sqrt(np.clip(1.02 - q ** 2, 0, 1)) - .006)[:, None], .0062, 'cord', 'head', 6, tint=np.tile(B.INDIGO, (54, 1)))
    return P


# ======================================================================================================================
#  helmet: what frog B's kabuto lacked when it is seen from below
# ======================================================================================================================
CREST_UP, CREST_R = .225, .150


def kabuto(b):
    """Frog B's helmet; its slice of narutomaki moves up into the lap of the golden moon, where the headband does not cover it."""
    keep = B.badge; B.badge = lambda P, c, n, r, w: keep(P, c + R.rx(-8).T.T @ vec(0, .012, CREST_UP), n, CREST_R, w)
    try: return B.kabuto(b)
    finally: B.badge = keep


def helmet_lining(dome):
    """Quilted linen cap inside the bowl, with a padded leather roll along the rim."""
    P = Part(); n, m = 120, 26; u = np.linspace(0, 1, n, endpoint=False); r = np.concatenate([[.985, .975, .95], np.linspace(.91, .03, m - 3)]); U, Q = np.meshgrid(u, r, indexing='ij'); puff = np.abs(np.sin(np.pi * U * 12)) ** .55 * np.abs(np.sin(np.pi * (Q * 5.2 - .1))) ** .55
    off = -.052 - .030 * puff * sstep(.10, .25, Q) * sstep(.96, .90, Q); X = dome(U, Q, off); V = X.reshape(-1, 3); F = B.orient(V, [grid(n, m, cu=True)]); c = V[F[0][len(F[0]) // 2]]; nn = np.cross(c[1] - c[0], c[2] - c[0]); F = F if nn @ (vec(0, .5, 2.9) - c.mean(0)) > 0 else [f[:, ::-1] for f in F]; P.add(V, F, 'cloth_lining', 'head', np.stack([U.ravel() * 4.2, Q.ravel() * 1.0], 1))
    B.add_tube(P, dome(u, .972, -.052), .030, 'leather', 'head', 8, closed=True)
    for k in range(48): a = (k + .5) / 48; B.add_tube(P, np.stack([dome(a + d, q, o) for d, q, o in ((-.0035, .945, -.056), (-.001, .952, -.082), (.001, .972, -.086), (.0035, .990, -.066))]), .0055, 'cord', 'head', 4, tint=np.tile(B.CREAM, (16, 1)))
    return P


def helmet_cords(dome):
    """Red silk inside the bowl: eight cords from the rim to a ring under the crown, and the chin cords tied up in a bow, the way a helmet is put away."""
    P = Part(); red = lambda n: np.tile(B.RED, (n, 1)); top = dome(0., 0.02, -.23)
    for k in range(8): u = (k + .5) / 8; q = np.array([.93, .86, .70, .50, .30, .14]); p = dome(u, q, np.array([-.075, -.110, -.120, -.130, -.150, -.185])); B.add_tube(P, B.spline(np.concatenate([p, [top + .07 * unit(p[-1] - top)]]), 22), .0145, 'cord', 'head', 7, tint=red(154)); B.stud(P, dome(u, .93, -.080), unit(vec(0, .5, 2.8) - p[0]), .026, 'head')
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False); B.add_tube(P, top + np.stack([.075 * np.cos(a), .075 * np.sin(a), 0 * a], 1), .020, 'gold', 'head', 8, closed=True)
    k0 = top + vec(0, 0, -.05)                                     # the bow: two loops, two ends with tassels
    for g in (1, -1):
        L = B.spline(k0 + np.array([(0, 0, 0), (g * .10, -.06, -.02), (g * .22, -.12, -.03), (g * .29, -.08, -.05), (g * .20, .00, -.05), (g * .07, .00, -.03), (0, 0, -.01)]), 30); B.add_tube(P, L, .0165, 'cord', 'head', 8, tint=red(240))
        E = B.spline(k0 + np.array([(0, 0, 0), (g * .07, .05, -.04), (g * .17, .09, -.07), (g * .26, .10, -.11)]), 16); B.add_tube(P, E, .0165, 'cord', 'head', 8, tint=red(128)); tassel(P, E[-1], unit(E[-1] - E[-3]), .10, 'head', r=.026)
    B.add_tube(P, k0 + np.stack([.028 * np.cos(a), .022 * np.sin(a) - .005, .016 * np.sin(2 * a) - .012], 1), .021, 'cord', 'head', 8, closed=True, tint=red(224)); return P


def tassel(P, p, d, L, w, tint=B.RED, r=.030):
    """Silk tassel: bound head, a skirt of threads."""
    d = unit(d); x = unit(np.cross(d, [.3, .2, .9])); y = np.cross(d, x); n = 18; a = np.linspace(0, 2 * np.pi, n, endpoint=False); pr = [(0, .3), (.06, .75), (.14, .95), (.22, .70), (.30, .95), (.55, 1.15), (.85, 1.25), (1., 1.22), (1., .4)]
    V = np.concatenate([p + d * q * L + (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y) * r * k * (1 + (.10 * np.cos(a * 9)[:, None] if q > .25 else 0)) for q, k in pr]); P.add(V, B.orient(V, [grid(len(pr), n, cv=True), np.arange(n)[None], np.arange((len(pr) - 1) * n, len(pr) * n)[None]]), 'cord', w, np.stack([np.tile(np.linspace(-1, 1, n), len(pr)), np.repeat([q[0] * L for q in pr], n)], 1), tint=np.tile(tint, (len(V), 1)))
    B.add_tube(P, p + d * .22 * L + (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y) * r * .80, .006, 'gold', w, 5, closed=True); return P


def helmet_bow(at, n):
    """Agemaki: the red bow at the back of every general's helmet. The tails of the headband come out from under it."""
    P = Part(); n = unit(n); x = vec(1, 0, 0); z = unit(np.cross(x, n)); z = z * np.sign(z[2]); red = lambda k: np.tile(B.RED, (k, 1)); W = lambda q: at + np.asarray(q, float) @ np.stack([x, n, z])
    for g in (1, -1):
        for o in (0., .030): L = B.spline(W([(0, .045, 0), (g * .07, .055, .035), (g * (.185 + o), .050, .070 + o * .5), (g * (.225 + o), .040, .0), (g * (.165 + o * .6), .045, -.055 - o), (g * .06, .055, -.025), (0, .045, 0)]), 30); B.add_tube(P, L, .0155, 'cord', 'head', 7, tint=red(210))
        E = B.spline(W([(0, .050, 0), (g * .035, .060, -.07), (g * .070, .062, -.16), (g * .085, .070, -.25)]), 16); B.add_tube(P, E, .0155, 'cord', 'head', 7, tint=red(112)); tassel(P, E[-1], unit(E[-1] - E[-3]), .15, 'head', r=.034)
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for q in (-.014, .014): B.add_tube(P, W(np.stack([.036 * np.cos(a), .052 + .030 * np.sin(a), q + .010 * np.cos(a)], 1)), .0165, 'cord', 'head', 7, closed=True, tint=red(168))
    b = W([(0, .004, 0)])[0]; B.stud(P, b, n, .055, 'head'); return P


# ======================================================================================================================
#  condensation
# ======================================================================================================================
def bead(P, c, n, rad, mat, w, down=(0, 0, -1.), k=8, flat=.52, run=.45):
    """A drop of water sitting on a surface: contact edge a little under it, belly sagging downhill."""
    t = np.array([1.62, 1.25, .80, .38]); a = np.linspace(0, 2 * np.pi, k, endpoint=False); dn = np.asarray(down, float); dn = dn - n * (dn @ n); sag = np.linalg.norm(dn); y = unit(dn + 1e-6 * vec(1, 0, 0)); x = np.cross(y, n); st_ = 1 + run * sag * min(1, rad / .012); X = []
    for v in t: q = np.sin(v) * rad; X.append(c + (np.cos(a) * q)[:, None] * x + (np.where(np.sin(a) > 0, st_, 1.) * np.sin(a) * q)[:, None] * y + n * (np.cos(v) + .10) * rad * flat)
    X = np.concatenate(X + [(c + n * rad * 1.1 * flat + y * rad * .12 * sag)[None]]); F = [grid(4, k, cv=True), np.stack([3 * k + np.arange(k), 3 * k + (np.arange(k) + 1) % k, np.full(k, 4 * k)], 1)]
    if np.cross(X[k] - X[0], X[1] - X[0]) @ (X[0] - c) > 0: F = [f[:, ::-1] for f in F]
    P.add(X, F, mat, w(X) if callable(w) else w); return P


def dew(H, bd, moved, n=74, seed=11):
    """Condensation from the steam. Two parts: beads on the skin of the head, and beads on the bowl, which leave with the helmet."""
    rng = np.random.default_rng(seed); W = H.weights(); V = H.V; N = ngrad(B.head_base, V); op, r = B.eye_open(B.eye_local(V.astype(f32))); q = np.stack([np.abs(V[:, 0]), V[:, 1], V[:, 2]], 1); near = np.min(np.linalg.norm(V[:, None] - bd.C[None, ::6], axis=2), 1)
    ok = (moved < .002) & (W['head'] > .97) & (H.dep < .015) & (V[:, 2] > 2.60) & ((op > .30) | (r > .62)) & ~((V[:, 1] > .16) & (V[:, 2] < 3.3)) & ((q[:, 0] > .24) | (V[:, 1] < -.80)) & (np.linalg.norm(q - B.NOSTRIL, axis=1) > .09) & (near > .15); pts = []; P, Q = Part(), Part()
    for i in rng.permutation(np.nonzero(ok)[0]):
        rad = float(np.clip(.0065 * math.exp(rng.normal(0, .55)), .0042, .0190))
        if all(np.linalg.norm(V[i] - q_) > 1.6 * (rad + b) + .012 for q_, b in pts): pts.append((V[i], rad)); bead(P, V[i], N[i], rad, 'dew', 'head')
        if len(pts) >= n: break
    dm = B.Dome()
    for _ in range(26): u, v, rad = rng.uniform(.02, .98), rng.uniform(.25, .72), float(np.clip(.0065 * math.exp(rng.normal(0, .5)), .0045, .0170)); a, b = dm(u, v), dm(u, v, 1.); bead(Q, a, unit(b - a), rad, 'dew', 'head')
    return P, Q


def surface(b, name):
    """Rest positions, normals, bone names and weights of a finished part."""
    ob = b.coll.objects[name]; me = ob.data; n = len(me.vertices); V, N = np.empty(n * 3, f32), np.empty(n * 3, f32); me.vertices.foreach_get('co', V); me.vertex_normals.foreach_get('vector', N); W = np.zeros((n, len(ob.vertex_groups)), f32)
    for i, v in enumerate(me.vertices):
        for g in v.groups: W[i, g.group] = g.weight
    return V.reshape(-1, 3).astype(float), N.reshape(-1, 3).astype(float), [g.name for g in ob.vertex_groups], W


def pendant(r, k=12):
    """A drop about to fall: (radius, height) from where it hangs down to its belly, about 2.4 r long. Returns vertices around the origin (hanging along -Z) and faces."""
    pr = np.array([(.60, .16), (.50, -.10), (.46, -.34), (.60, -.72), (.84, -1.10), (.98, -1.46), (.96, -1.80), (.76, -2.12), (.40, -2.33)]) * r; a = np.linspace(0, 2 * np.pi, k, endpoint=False); V = np.concatenate([np.stack([q * np.cos(a), q * np.sin(a), np.full(k, z)], 1) for q, z in pr] + [[[0, 0, -2.40 * r]]]); n = len(pr); e = (n - 1) * k
    return V, [grid(n, k, cv=True), np.stack([e + np.arange(k), e + (np.arange(k) + 1) % k, np.full(k, n * k)], 1)]


def blob(c, n, rad, k, m):
    """A fat drop sitting on a surface (contact angle about 100 degrees), its belly sagging downhill."""
    dn = vec(0, 0, -1.); dn = dn - n * (dn @ n); sag = np.linalg.norm(dn); y = unit(dn + 1e-6 * vec(1, 0, 0)); x = np.cross(y, n); a = np.linspace(0, 2 * np.pi, k, endpoint=False); flat = .74 + .36 * max(0., -n[2]); low = np.maximum(np.sin(a), 0) * sag; X = []
    for v in np.linspace(1.85, 0, m + 1)[:-1]: q = np.sin(v) * rad; h = (np.cos(v) + .10) * rad * flat; X.append(c + (np.cos(a) * q)[:, None] * x + ((1 + .55 * low) * np.sin(a) * q)[:, None] * y + (h * (1 + .22 * low * np.sin(v)))[:, None] * n)
    X = np.concatenate(X + [(c + n * rad * 1.10 * flat + y * rad * .10 * sag)[None]]); return X, B.orient(X - c, [grid(m, k, cv=True), np.stack([(m - 1) * k + np.arange(k), (m - 1) * k + (np.arange(k) + 1) % k, np.full(k, m * k)], 1)])


def thread(tree, p, n, rng, length, wd, step=.045):
    """Broth running down a surface: a path that follows it downhill, a flat thread along it and a heavy head at its end. Returns (points on the path, vertices, faces) or None."""
    P_, N_, ph = [p], [n], rng.uniform(0, 6.3); go = vec(0, 0, -1.)
    for i in range(int(length / step)):
        n = N_[-1]; g = vec(0, 0, -1.) - n * -n[2]; f = np.linalg.norm(g)
        if f < .30: break
        go = unit(.45 * go + .55 * unit(g) + .30 * np.sin(i * .9 + ph) * unit(np.cross(n, g))); go = unit(go - n * (go @ n)); q, m, _, d = tree.find_nearest((P_[-1] + go * step).tolist())
        if q is None or d > .03 or np.dot(m, n) < .55: break
        P_.append(np.array(q)); N_.append(np.array(m))
    if len(P_) < 6: return None
    X, N = np.array(P_), np.array(N_); k = len(X); s = np.linspace(0, 1, k); T = np.gradient(X, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); S = np.cross(N, T); S /= np.linalg.norm(S, axis=1, keepdims=True); w = wd * (np.clip(s / .15, .12, 1) * (.62 + .16 * np.sin(s * 11 + ph)) + 1.15 * np.exp(-((s - .93) / .055) ** 2)) * np.where(s > .985, .35, 1); a = np.linspace(0, np.pi, 6)
    V = X[:, None] + (np.cos(a)[None] * w[:, None])[..., None] * S[:, None] + ((np.sin(a) * .74 - .10)[None] * w[:, None])[..., None] * N[:, None]; V = V.reshape(-1, 3); return X, V, B.orient(V - np.repeat(X, 6, axis=0) + 1e-9, [grid(k, 6)])


def wet_drops(b, seed=29):
    """WET_drops: the big water. He is 3.4 cm tall, so a drop is as large as his nostril: fat beads on skin and armour, threads running down, and drops hanging from chin, elbows, fingers, plates and ribbon ends.
    The hanging ones have a bone each ('x.drip.N') that always points down in the world. Shape keys g1, g2, g3 let the water grow with the object property 'wet' (.25 .. .5, .5 .. .75, .75 .. 1), so at .35 only a little is there."""
    import bpy
    from mathutils.bvhtree import BVHTree
    rng = np.random.default_rng(seed); parts = ('FROG_head', 'FROG_arms', 'FROG_legs', 'ARMOR_do', 'ARMOR_sode', 'ARMOR_skirt', 'ARMOR_kote', 'ARMOR_suneate', 'TAILS', 'SASH_ends'); body = {n: surface(b, n) for n in parts}; off, VV, FF, trees = 0, [], [], {}
    for o in b.coll.objects:
        if o.type != 'MESH' or o.name.startswith(('KABUTO', 'BROW', 'KATANA', 'DEW', 'CORNEA', 'TEAR', 'CAPE')): continue
        me = o.data; v = np.empty(len(me.vertices) * 3, f32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); f = [list(q.vertices) for q in me.polygons]; VV.append(v); FF += [[off + i for i in q] for q in f]; off += len(v)
        if o.name in parts: trees[o.name] = BVHTree.FromPolygons(v.tolist(), f)
    tree = BVHTree.FromPolygons(np.concatenate(VV).tolist(), FF); free = lambda p, n, d=.16: tree.ray_cast((p + n * .008).tolist(), n.tolist(), d)[0] is None
    head = b.coll.objects['FROG_head'].data; ks = [np.array([d.co for d in k.data]) for k in head.shape_keys.key_blocks]; moved = np.max([np.linalg.norm(k - ks[0], axis=1) for k in ks[1:]], axis=0); X, C0, G, F, own = [], [], [], [], []; nv = 0
    def add(V, Fs, c, grp, names, w):
        nonlocal nv
        X.append(V); C0.append(np.broadcast_to(c, V.shape)); G.append(np.full(len(V), grp)); own.append((len(V), names, np.broadcast_to(w, (len(V), len(names))))); F.extend(f + nv for f in Fs); nv += len(V)
    pts, runs = [], 0
    def allowed(name):
        V, N, names, w = body[name]; ok = np.ones(len(V), bool)
        if name == 'FROG_head': op, r = B.eye_open(B.eye_local(V.astype(f32))); ok = (moved < .004) & (V[:, 2] > 2.02) & ((op > .20) | (r > .64)) & (np.linalg.norm(np.stack([np.abs(V[:, 0]), V[:, 1], V[:, 2]], 1) - B.NOSTRIL, axis=1) > .11) & (V[:, 1] < .70)
        return ok
    # threads first, the beads keep clear of them
    for name, num, wd in (('FROG_head', 13, .021), ('FROG_arms', 5, .015), ('FROG_legs', 6, .016), ('ARMOR_do', 5, .015), ('ARMOR_sode', 5, .014)):
        V, N, names, w = body[name]; ok = allowed(name); got = 0
        for i in rng.permutation(np.nonzero(ok & (N[:, 2] > -.1) & (N[:, 2] < .85) & ((np.abs(N[:, 1]) > .45) | (name != 'FROG_head')))[0]):
            if any(np.linalg.norm(V[i] - q) < .10 + k for q, k in pts) or not free(V[i], N[i]): continue
            t = thread(trees[name], V[i], N[i], rng, rng.uniform(.35, .85), wd * rng.uniform(.75, 1.25))
            if t is None: continue
            P_, v, f = t; near = [int(np.argmin(((V - q) ** 2).sum(1))) for q in P_]
            if not ok[near].all() or any(np.linalg.norm(q - c) < .05 + k for q in P_[::3] for c, k in pts): continue
            add(v, f, np.repeat(P_, 6, axis=0), int(rng.integers(2, 4)), names, np.repeat(w[near], 6, axis=0)); pts += [(q, .02) for q in P_[::2]]; got += 1; runs += 1
            if got >= num: break
    # beads, the fat ones first
    for name, sizes in (('FROG_head', ((7, .058, .080), (22, .030, .046), (62, .013, .025))), ('FROG_arms', ((4, .034, .044), (14, .018, .028), (26, .010, .015))), ('FROG_legs', ((4, .034, .046), (12, .018, .028), (20, .010, .015))), ('ARMOR_do', ((4, .034, .046), (12, .018, .028), (22, .010, .015))), ('ARMOR_sode', ((6, .032, .044), (12, .018, .026), (20, .010, .015))), ('ARMOR_skirt', ((3, .030, .038), (10, .014, .022))), ('ARMOR_kote', ((3, .024, .030), (8, .011, .017))), ('ARMOR_suneate', ((3, .026, .032), (8, .011, .017)))):
        V, N, names, w = body[name]; ok = allowed(name)
        for num, lo, hi in sizes:
            got = 0; edge = (np.abs(N[:, 1]) < (.50 if hi > .03 else .34)) & (V[:, 2] > (2.7 if hi < .03 else 0)) if name == 'FROG_head' else np.zeros(len(V), bool)          # on the outline of the eye domes a drop would look like a wart
            for i in rng.permutation(np.nonzero(ok & ~edge & ((N[:, 2] > -.35) | (hi < .03)))[0]):
                rad = float(rng.uniform(lo, hi))
                if any(np.linalg.norm(V[i] - q) < 1.35 * (rad + k) for q, k in pts) or not free(V[i], N[i]) or (hi > .03 and name == 'FROG_head' and moved[np.linalg.norm(V - V[i], axis=1) < rad].max() > .01): continue
                v, f = blob(V[i], N[i], rad, *((16, 7) if rad > .045 else (12, 5) if rad > .025 else (8, 4))); add(v, f, V[i], int(rng.integers(1, 4)), names, w[i]); pts.append((V[i], rad)); got += 1
                if got >= num: break
    # hanging drops
    hang = []; H = body['FROG_head'][0]; j = lambda q: b.S.rest[q][:3, 3]
    def hook(name, i, r, grp): V, N, names, w = body[name]; hang.append((V[i] + [0, 0, .10 * r], r, grp, names[int(w[i].argmax())]))
    for x, y, r, g in ((.05, -.78, .074, 1), (-.30, -.70, .050, 2), (.42, -.62, .042, 3)): d = np.hypot(H[:, 0] - x, H[:, 1] - y) + 9 * (H[:, 2] > 2.32); i = np.nonzero(d < .06)[0]; hook('FROG_head', int(i[np.argmin(H[i, 2])]), r, g)
    for q, g in R.SIDES:
        A_, S_ = body['FROG_arms'][0], body['ARMOR_sode'][0]; e = j('loarm.' + q); u = unit(unit(e - j('uparm.' + q)) - unit(j('hand.' + q) - e)); hook('FROG_arms', int(np.argmin(np.linalg.norm(A_ - e - u * .13, axis=1))), .050, 1 if g > 0 else 2); f = b.S.rest['hand.' + q][:3, :3]; wr = j('hand.' + q)
        for along, side, r, k in ((.55, .15, .036, 1), (.62, .0, .044, 3), (.52, -.16, .034, 2)): hook('FROG_arms', int(np.argmin(np.linalg.norm(A_ - wr - f[:, 1] * along - f[:, 0] * side, axis=1))), r, k)
        z = S_[:, 0] * g > 0; edge = S_[z][:, 2].min()
        for y, r, k in ((-.20, .036, 2), (.10, .046, 3)): sel = np.nonzero(z & (S_[:, 2] < edge + .10))[0]; hook('ARMOR_sode', int(sel[np.argmin(np.abs(S_[sel, 1] - y) + 2 * (S_[sel, 2] - edge))]), r, k)
    K_ = body['ARMOR_skirt'][0]
    for x, y, r, k in ((-.12, -.62, .042, 1), (.16, -.62, .032, 3), (.70, -.05, .042, 2), (-.70, .05, .038, 3), (.05, .66, .038, 2)): d = np.hypot(K_[:, 0] - x, K_[:, 1] - y) + 1.6 * K_[:, 2]; hook('ARMOR_skirt', int(d.argmin()), r, k)
    for name, k in (('TAILS', 1), ('SASH_ends', 2)):
        V, N, names, w = body[name]
        for t in dict.fromkeys(n.rstrip('0123456789.') for n in names): last = sorted(n for n in names if n.startswith(t))[-1]; c = np.nonzero(w[:, names.index(last)] > .6)[0]; root = V[np.nonzero(w[:, names.index(sorted(n for n in names if n.startswith(t))[0])] > .6)[0][0]]; hook(name, int(c[np.argmax(np.linalg.norm(V[c] - root, axis=1))]), .046, k); k += 1
    arm = b.arm; bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT'); eb = arm.data.edit_bones
    for n, (p, r, g, bone) in enumerate(hang): e = eb.new(f'x.drip.{n:02d}'); e.head = p; e.tail = p + [0, .1, 0]; e.roll = 0.; e.parent = eb[bone]
    bpy.ops.object.mode_set(mode='OBJECT')
    for n, (p, r, g, bone) in enumerate(hang):
        c = arm.pose.bones[f'x.drip.{n:02d}'].constraints.new('LIMIT_ROTATION'); c.owner_space = 'WORLD'; c.use_limit_x = c.use_limit_y = c.use_limit_z = True; v, f = pendant(r); add(v + p, f, p, g, [f'x.drip.{n:02d}'], np.ones(1))
    X, C0, G = np.concatenate(X), np.concatenate(C0), np.concatenate(G); names = list(dict.fromkeys(n for _, ns, w in own for n, q in zip(ns, w.max(0)) if q > .01)); W = {n: np.zeros(len(X)) for n in names}; o = 0
    for n, ns, w in own:
        for a, q in zip(ns, w.T):
            if a in W: W[a][o:o + n] = q
        o += n
    small = C0 + (X - C0) * .02; P = Part(); P.add(small, [np.asarray(f, int) for f in F], 'broth', W, rest=X); ob = P.build('WET_drops', b); ob['wet'] = 0.; ob.shape_key_add(name='Basis')
    for g, (a, c) in enumerate(((.25, .45), (.50, .75), (.75, .98)), 1):
        k = ob.shape_key_add(name=f'g{g}', from_mix=False); k.data.foreach_set('co', np.where((G == g)[:, None], X, small).astype(f32).ravel()); d = k.driver_add('value').driver; d.type = 'SCRIPTED'; v = d.variables.new(); v.name = 'w'; v.type = 'SINGLE_PROP'; v.targets[0].id = ob; v.targets[0].data_path = '["wet"]'; d.expression = f'smoothstep({a},{c},w)'
    ob.hide_render = ob.hide_viewport = True; print(f'  water: {sum(k != .02 for _, k in pts)} beads, {runs} threads, {len(hang)} hanging drops, {sum(len(f) for f in F)} faces'); return ob


# ======================================================================================================================
#  assembly
# ======================================================================================================================
CHAINS = {**{k: dict(v) for k, v in B.CHAINS.items()}}
CHAINS['tailA'].update(root=(.050, .888, 2.690), dir=(.30, .90, -.20)); CHAINS['tailB'].update(root=(-.050, .888, 2.672), dir=(-.16, .92, -.34))


class Builder(B.Builder):
    def __init__(s): C.reset(); s.coll = C.coll('FROG'); s.over = dict(skel=None, chains=CHAINS, hinges=None); s.S = R.Solver(**s.over); s.arm = R.FrogRig.make_armature(s.S, s.coll); s.arm['solver'] = json.dumps(s.over); s.mats = {}; s.tris = {}; s.helpers()

    def helpers(s):
        """Bones 'h.*' mirror the rig's face bones, so that drivers can read the pure expression; bones 'x.*' carry the motion the rig has no channel for. u, b = pitch and roll of the rig's
        upper lid (u < 0 closes), l = pitch of its lower lid, all in radians; HAPPY = 0..1 for the squint that does not come from an angry brow."""
        import bpy
        arm = s.arm; bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT'); eb = arm.data.edit_bones; H = ['jaw', 'throat'] + [b + q for b in ('lidU.', 'lidL.', 'mcorner.', 'cheek.') for q in 'LR']
        def twin(n, b, par, deform): e = eb.new(n); e.head, e.tail, e.roll = eb[b].head, eb[b].tail, eb[b].roll; e.parent = eb[par]; e.use_deform = deform
        for b in H: twin('h.' + b, b, 'head', False)
        for q in 'LR':
            for n, b, par in (('x.lidU.', 'lidU.', 'head'), ('x.lidF.', 'lidU.', 'head'), ('x.lidM.', 'lidL.', 'head'), ('x.lidL.', 'lidL.', 'head')): twin(n + q, b + q, par, True)
            e = eb.new('h.knee.' + q); m = eb['mcorner.' + q]; e.head = eb['shin.' + q].head; e.tail = e.head + (m.tail - m.head); e.roll = m.roll; e.parent = eb['hips']; e.use_deform = False
        twin('x.skirt.F', 'skirt.F', 'skirt.F', True); bpy.ops.object.mode_set(mode='OBJECT'); B_ = arm.pose.bones
        for b in H: c = B_['h.' + b].constraints.new('COPY_TRANSFORMS'); c.target = arm; c.subtarget = b
        for q in 'LR': c = B_['h.knee.' + q].constraints.new('COPY_LOCATION'); c.target = arm; c.subtarget = 'shin.' + q
        def turn(bone, i, expr, q='L'): B_[bone].rotation_mode = 'XYZ'; s.drive(B_[bone], 'rotation_euler', i, expr, q)
        m = np.array(arm.data.bones['x.skirt.F'].matrix_local.to_3x3()); ax = int(np.abs(m[0]).argmax()); turn('x.skirt.F', ax, f'{"-" if m[0, ax] < 0 else ""}radians(56)*clamp((min(p,q)-.50)/.14)')      # both knees up: the apron hangs between the shins
        for q, g in (('L', ''), ('R', '-')):
            joy = lambda deg: B.HAPPY.replace('H*', f'radians({deg})*'); S = 'smoothstep(.8,1.25,-u)*clamp((c+.0016*degrees(j))*10-.35)'          # S: shut and smiling, the line between the lids turns from a calm bowl into an arch
            turn('x.lidU.' + q, 0, f'{LID_A}*min(u,0)+{LID_K:.5f}*min(u,0)*min(u,0)+1.69*max(u,0)+' + joy(12), q); turn('x.lidU.' + q, 1, 'b*(1-smoothstep(.80,1.25,-u))', q)          # heavy: falls fast, closes softly on the seam and square to it, whatever the brow does
            turn('x.lidF.' + q, 0, f'.34*min(u,0)+1.28*max(u,0)-.16*max({g}b,0)+' + joy(5) + f'+.14*{S}', q); turn('x.lidF.' + q, 1, '1.05*b', q)                                            # the fold follows a third of the way and leans with the brow
            turn('x.lidM.' + q, 0, f'l-{LOW_K:.5f}*l*l', q); turn('x.lidL.' + q, 0, f'l*.3*(1-{S})+radians(78)*max({B.HAPPY[2:]},.93*{S})', q)                                                                             # lower lid; second lower lid for the smile


def mat_leather():
    m = C.Mat('hero_leather'); n = m.node('TexNoise', Vector=m.attr('rest')['Vector'], Scale=24., Detail=4)['Fac']; m.bsdf(**{'Base Color': m.mix(n, (.050, .016, .007), (.150, .055, .022)), 'Roughness': .42, 'Normal': m.bump(n, .4, .006)}); m.mat.diffuse_color = (.12, .05, .02, 1); return m.mat


def costume(b, L, H):
    M, Bd, dome = b.mats, Band(), B.Dome(); merge, rib, skirt, pair = B.merge_part, B.ribbon, B.skirt, B.pair
    M['lacquer'] = B.mat_lacquer(gold_dust=0.); M['lacquer_red'] = B.mat_lacquer('fb_lacquer_red', (.40, .018, .008), (.05, .010, .006)); M['gold'] = B.mat_gold(); M['gold_polished'] = B.mat_gold('fb_gold_polished', (.10, .22), (1., .66, .22), .05); M['cord'] = B.mat_cord(); M['naruto'] = B.mat_naruto(); M['steel'] = B.mat_steel(); M['ray'] = B.mat_ray()
    M['cloth_red'] = B.mat_cloth('fb_cloth_red', (.70, .032, .012), (.46, .014, .008), .38); M['cloth_indigo'] = B.mat_cloth('fb_cloth_indigo', (.026, .046, .165), (.012, .022, .090), .10); M['cape'] = B.mat_cape(); M['cloth_komon'] = B.mat_komon(); M['cloth_cream'] = B.mat_cloth('fb_cloth_cream', (.80, .70, .50), (.66, .54, .34), .2); M['cloth_lining'] = B.mat_cloth('hero_lining', (.62, .50, .31), (.46, .34, .19), 0.); M['leather'] = mat_leather()
    B.cuirass(b); pair(B.sode(b), 'ARMOR_sode', b, sharp=50); q = Part(); merge(q, skirt('skirt.F', .250, .295, .055, .035, 3, .345, 'x.skirt.F')); merge(q, skirt('skirt.B', .275, .350, .060, .040)); p = skirt('skirt.L', .240, .330, .080, .050); merge(q, p); merge(q, p.mirror()); q.build('ARMOR_skirt', b, sharp=50); pair(B.kote(b), 'ARMOR_kote', b, sharp=50); pair(B.suneate(b), 'ARMOR_suneate', b, sharp=50)
    # helmet
    kabuto(b).build('KABUTO', b, sharp=50); q = Part(); B.brow(q, 'head'); q.build('BROW', b, sharp=50); helmet_lining(dome).build('KABUTO_lining', b); helmet_cords(dome).build('KABUTO_cords', b); helmet_bow(vec(0, .930, 2.700), vec(0, 1, .10)).build('KABUTO_bow', b)
    # headband
    band(Bd).build('HACHIMAKI', b); knot(Bd).build('BADGE_knot', b); badge(Bd).build('BADGE', b); q = rib(b, 'tailA', .118, 'cloth_red', 3); merge(q, rib(b, 'tailB', .108, 'cloth_red', 8)); q.build('TAILS', b)
    B.sash(b).build('SASH', b); B.collar(b).build('COLLAR', b); B.saya(b).build('SAYA', b, sharp=50); B.katana(b); B.C_smooth(B.shorts(b, L).build('SHORTS', b), 4); B.cape(b).build('CAPE', b, sharp=60)
    q = rib(b, 'sashA', .078, 'cloth_indigo', 5, ns=24, nw=7, tip=.20, wave=.012, fray=0); merge(q, rib(b, 'sashB', .068, 'cloth_indigo', 6, ns=24, nw=7, tip=.20, wave=.012, fray=0)); q.build('SASH_ends', b)
    me = b.coll.objects['FROG_head'].data; ks = [np.array([d.co for d in k.data]) for k in me.shape_keys.key_blocks]; p, q = dew(H, Bd, np.max([np.linalg.norm(k - ks[0], axis=1) for k in ks[1:]], axis=0)); p.build('DEW', b); q.build('KABUTO_dew', b); return Bd


def build(name='frog'):
    import bpy
    t0 = time.time(); b = Builder(); M = b.mats; M['skin'] = mat_skin(); M['lid'] = mat_skin(True); M['eye'] = mat_eye(); M['cornea'] = B.mat_wetglass('fb_cornea'); M['tongue'] = B.mat_tongue(); M['dew'] = B.mat_wetglass('fb_dew', 1.333); M['broth'] = mat_broth(); M['shade'] = mat_shade()
    H = Head(); p = Part(); p.add(H.V, H.F, 'skin', H.weights(), paint=H.paint(), **H.borders()); ob = p.build('FROG_head', b); B.shape_keys(ob, H, b); L = B.Limbs(b.S); L.build(b)
    lids(b)
    for nm, p in (('EYE', B.eyeball(b)), ('CORNEA', B.cornea(b))):
        for q, o in (('L', p), ('R', p.mirror())):
            ob = o.build(f'{nm}_{q}', b)
            if nm == 'EYE': ob['pupil'] = 1.0
            else: one_pole(ob)
    B.tongue(b).build('TONGUE', b); costume(b, L, H); wet_drops(b)
    for kind, names in SOAK.items():
        for n in names: soak(M[n], kind, .34 if n == 'cloth_red' else 0.)
    finish(b)
    faces = {o.name: len(o.data.polygons) for o in b.coll.objects if o.type == 'MESH'}; print('[hero] faces', faces, 'total', sum(faces.values()), 'triangles', sum(b.tris.values()), f'{time.time() - t0:.1f}s'); ship(name, b.coll)


def one_pole(ob):
    """The middle of the cornea is a ring of 60 coincident points with 60 different normals: it tears the mirror image right in the pupil. One point, one normal."""
    import bmesh
    b = bmesh.new(); b.from_mesh(ob.data); n = len(b.verts); bmesh.ops.remove_doubles(b, verts=b.verts[:], dist=.0012); assert n - len(b.verts) == 59, (n, len(b.verts)); b.to_mesh(ob.data); b.free()
    for q in ob.data.polygons: q.use_smooth = True


def ship(name, coll):
    """Write beside the live file and swap it in with one atomic rename."""
    tmp = f'_{name}_{os.getpid()}'; p = C.save_asset(tmp, coll); q = os.path.join(C.ASSETS, name + '.blend'); os.replace(p, q); print('[hero] shipped', q)


if __name__ == '__main__': build(*[a for a in sys.argv[sys.argv.index('--') + 1:]][:1] if '--' in sys.argv else [])
