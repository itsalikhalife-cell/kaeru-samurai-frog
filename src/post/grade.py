#!/usr/bin/env python3
"""KAERU colour: scene-linear Rec.709 EXR -> a photographed film.

  scene-linear  clean (NaN, fireflies) > temporal denoise (optional) > lens: distortion + lateral CA, corner softness,
                bloom, halation, anamorphic streak, vignette > printer lights (exposure and balance)
  display       ONE 3D LUT per mood, log2 shaper, tetrahedral: Blender's AgX Medium High Contrast (baked from Blender's own
                OCIO config) > creative grade in Oklab > print stock (dye coupling, toe, shoulder, crossover)
  film          grain that lives in the midtones, dither, packing to YUV 4:2:0 (8/10 bit) or RGB

CLI (from the project root, .venv/bin/python):
  src/post/grade.py develop IN.exr OUT.png [--mood calm | --shot s08 --frame 12] [--neutral] [--size 2560x1072] [--ev 0] [--set bloom=.1,grain=0]
  src/post/grade.py compare OUT.jpg IN.exr[:mood] ...      before | after pairs (before = plain Blender AgX)
  src/post/grade.py moods OUT.jpg IN.exr                   one frame through every mood
  src/post/grade.py board OUT.jpg DIR [--pairs]            colour script: one graded frame per shot folder of DIR, in film order (--pairs: next to plain AgX)
  src/post/grade.py prove IN.exr REF.png [...]             AgX match against PNGs saved by Blender
  src/post/grade.py bench IN.exr [--mood calm]             seconds per frame, single process, as in a conform
Library:  g = Grader((2560, 1072)); d = g.develop(load_exr(p), 'fight'); rgb = g.finish(d, frame=12, fmt='rgb24')
Tweak MOODS (colour), LENS (glass), PRINT (stock), TRIM (stops per shot). LUTs and grain plates rebuild themselves in build/cache.
"""
import hashlib, json, math, os, subprocess, sys, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); CACHE = os.path.join(ROOT, 'build', 'cache')
OCIO_CFG = '/Applications/Blender.app/Contents/Resources/5.1/datafiles/colormanagement/config.ocio'
LOOK, VIEW, DISPLAY = 'AgX - Medium High Contrast', 'AgX', 'sRGB'
LUT_N, LG0, LG1 = 97, -11., 7.                              # grid, and the shaper range in log2(scene-linear): black below, paper white above
AGX = os.path.join(CACHE, f'agx_mhc_{LUT_N}.npy')


# ---- Blender side: runs under tools/bl, only needs PyOpenColorIO ----------------------------------------------------------
def _bake_ocio(path):
    """The exact transform Blender builds for display: LookTransform into the look's process space, then the display view."""
    import PyOpenColorIO as O
    cfg = O.Config.CreateFromFile(OCIO_CFG); mid = cfg.getLook(LOOK).getProcessSpace(); g = O.GroupTransform()
    a = O.LookTransform(); a.setSrc(O.ROLE_SCENE_LINEAR); a.setDst(mid); a.setLooks(LOOK); g.appendTransform(a)
    b = O.DisplayViewTransform(); b.setSrc(mid); b.setLooksBypass(True); b.setView(VIEW); b.setDisplay(DISPLAY); g.appendTransform(b)
    p = cfg.getProcessor(g).getOptimizedCPUProcessor(O.OPTIMIZATION_NONE); v = np.exp2(np.linspace(LG0, LG1, LUT_N)).astype(np.float32)
    x = np.ascontiguousarray(np.stack(np.meshgrid(v, v, v, indexing='ij'), -1).reshape(-1, 3)); p.applyRGB(x); x = np.clip(x, 0, 1).reshape(LUT_N, LUT_N, LUT_N, 3)
    np.save(path + '.tmp.npy', x); os.replace(path + '.tmp.npy', path); print('[agx] baked', path, x.shape, 'mid grey ->', float(np.interp(math.log2(.18), np.linspace(LG0, LG1, LUT_N), x[range(LUT_N), range(LUT_N), range(LUT_N), 1])) * 255)


if 'bpy' in sys.modules:
    if __name__ != '__main__': raise ImportError('grade.py runs in the project .venv; inside Blender it only bakes the AgX LUT')
    _bake_ocio(sys.argv[sys.argv.index('--') + 1]); raise SystemExit(0)

import cv2, numba as nb
from numba import njit
sys.path.insert(0, os.path.join(ROOT, 'src'))
from kaeru import timeline as TL

F = np.float32
J = dict(cache=True, fastmath=True, nogil=True, boundscheck=False, error_model='numpy')

# ---- the look ------------------------------------------------------------------------------------------------------------
# Colours are Oklab polar: (hue degrees, amount). Hue landmarks: vermilion 32, amber 65, gold 85, frog green 138, teal 205, steel 235, indigo 270, magenta 350.
# ev stops | temp + warm / - cool, tint + magenta / - green (stops) | con contrast about mid grey | sat | keep: how much of any
# desaturation the hero colours (frog green, broth amber, lantern vermilion) are spared | sh, mi, hi: tint of shadows, mids, highlights
# pull: (hue, strength) drags every unprotected hue towards one colour | dens: saturated colours get deeper, like dye, instead of brighter
# amber (hue, strength, start), green (hue, strength): magnets that hold broth and frog where they belong after everything else has pushed them around. The print stage
#   turns amber about 3 degrees back towards red, so aim 4 degrees past the hue you want. start: lowest hue the amber magnet touches (28 keeps yolks even, 34 keeps lanterns red)
MOODS = {
    'calm':    dict(ev=.00, temp=.03, tint=.00, con=1.03, sat=1.05, keep=1.0, sh=(218, .012), mi=(68, .002), hi=(76, .007), pull=(65, .04), dens=.035, amber=(68, .58, 28), green=(129, .50), cross=(74, 92, 82, 100)),
    'dread':   dict(ev=-.06, temp=-.05, tint=-.02, con=1.07, sat=.62, keep=.80, sh=(208, .024), mi=(205, .013), hi=(195, .010), pull=(205, .20), dens=.050, amber=(68, .60, 34), green=(139, .50)),
    'threat':  dict(ev=-.02, temp=-.04, tint=.00, con=1.07, sat=.94, keep=.90, sh=(222, .020), mi=(215, .005), hi=(60, .006), pull=(215, .06), dens=.050, amber=(65, .5, 34), green=(131, .55)),
    'fight':   dict(ev=.02, temp=.01, tint=.00, con=1.12, sat=1.12, keep=1.0, sh=(214, .022), mi=(60, .000), hi=(72, .009), pull=(0, .0), dens=.060, amber=(67, .55, 34), green=(130, .52)),
    'deep':    dict(ev=.04, temp=.08, tint=-.01, con=1.02, sat=1.00, keep=.9, sh=(56, .036), mi=(66, .042), hi=(84, .034), pull=(69, .28), dens=.050, amber=(72, .5, 28), green=(126, .38), cross=(74, 92, 82, 100)),
    'heroic':  dict(ev=.05, temp=.05, tint=.01, con=1.11, sat=1.12, keep=1.0, sh=(262, .020), mi=(55, .003), hi=(70, .012), pull=(45, .05), dens=.055, amber=(68, .55, 34), green=(130, .45)),
    'victory': dict(ev=.05, temp=.02, tint=.00, con=1.04, sat=1.08, keep=1.0, sh=(232, .014), mi=(70, .000), hi=(78, .004), pull=(65, .03), dens=.035, amber=(69, .6, 34), green=(130, .50)),
    'fork':    dict(ev=-.02, temp=-.07, tint=-.01, con=1.10, sat=.74, keep=.82, sh=(240, .022), mi=(230, .012), hi=(222, .016), pull=(232, .16), dens=.040, amber=(65, .6, 34), green=(134, .45), cross=(74, 92, 82, 100)),
    'ink':     dict(ev=.00, temp=.00, tint=.00, con=1.00, sat=1.00, keep=1.0, sh=(0, .0), mi=(0, .0), hi=(0, .0), pull=(0, .0), dens=.0, amber=(65, .0, 34), green=(132, .0)),
}
LIGHTS = .20                                                # printer lights: stops added to the whole film, pays for what vignette and print contrast take away (0 for ink)
# Glass and emulsion, in scene-linear light. bloom: share of light the lens scatters | spread 0 wide veil .. 1 tight glow | halo: red-orange
# halation | streak: anamorphic flare | soft: overall softness, corner: extra towards the corners | vig: stops lost in the corners
# ca: lateral colour, fraction of the radius | dist: barrel | grain: luma RMS at mid grey, in 8-bit code values (1072-line frame)
# temporal: weight of motion-compensated neighbour frames (0 off), reach: how many on each side, tol: relative difference beyond which a pixel is left alone
BASE = dict(bloom=.085, spread=.06, halo=.060, streak=.35, soft=.08, corner=.42, vig=.42, ca=.00045, dist=.006, grain=1.9, temporal=.8, reach=2., tol=.12)
LENS = {
    'calm': dict(bloom=.105, halo=.065), 'dread': dict(bloom=.070, streak=.2, grain=2.2), 'threat': dict(bloom=.085), 'fight': dict(bloom=.080, streak=.5, grain=2.1, reach=1., tol=.10),
    'deep': dict(bloom=.170, spread=.0, halo=.040, streak=.1, corner=.6, vig=.60), 'heroic': dict(bloom=.125, halo=.085, streak=.55), 'victory': dict(bloom=.095),
    'fork': dict(bloom=.080, halo=.035, streak=.6), 'ink': dict(bloom=.0, halo=.0, streak=.0, soft=.0, corner=.0, vig=.0, ca=.0, dist=.0, grain=1.2, temporal=.0)}
PRINT = dict(couple=.10, toe=(.000, .004, .007), shoulder=(.003, .000, -.008), black=(.0080, .0090, .0110), white=(1., .994, .980), curve=.10)
TRIM = {}                                                   # {'s06': +.15} exposure trims in stops, for matching neighbours (see qc.py --match)
# Grade changes inside a shot: [(local frame, mood), ...], eased. Without an entry a shot keeps the mood of the timeline.
ARC = {'s04': [(0, {'calm': .5, 'dread': .5}), (24, 'dread')], 's05': [(20, 'dread'), (26, {'dread': .25, 'heroic': .75})], 's06': [(0, {'dread': .5, 'threat': .5}), (72, 'threat')], 's13': [(0, 'fight'), (60, {'fight': .5, 'threat': .5})],
       's16': [(0, {'deep': .4, 'heroic': .6}), (20, 'heroic')], 's20': [(0, 'calm'), (18, 'calm'), (46, 'fork')]}


# ---- colour maths (numpy, only used to build LUTs) ----------------------------------------------------------------------------
def srgb_enc(x): x = np.maximum(x, 0); return np.where(x <= .0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-12), 1 / 2.4) - .055)
def srgb_dec(v): return np.where(v <= .04045, v / 12.92, np.power((np.maximum(v, 0) + .055) / 1.055, 2.4))


_M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]])
_M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])
_I1, _I2 = np.linalg.inv(_M1), np.linalg.inv(_M2)
def oklab(lin): return np.cbrt(np.maximum(lin @ _M1.T, 0)) @ _M2.T
def oklab_inv(lab): return (lab @ _I2.T) ** 3 @ _I1.T
def smooth(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def hue_w(h, c, width): d = (np.degrees(h) - c + 180) % 360 - 180; return np.exp(-(d / width) ** 2)


def creative(code, p):
    """Display-referred grade on AgX output (code values, any shape (...,3)). Works in Oklab so hue, depth and brightness stay independent."""
    lab = oklab(srgb_dec(code)); L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]; C, h = np.hypot(a, b), np.arctan2(b, a); h0 = h; q = .565    # q = Oklab L of mid grey after AgX
    col = smooth(C, .025, .075); green, amber, red = hue_w(h, 136, 27) * col, hue_w(h, 66, 23) * col, hue_w(h, 32, 16) * col; hero = np.clip(np.maximum(np.maximum(green, .92 * amber), .85 * red), 0, 1) * p['keep']
    # tone: S-curve pinned at black, mid grey and white
    g = p['con']; L = np.where(L < q, q * (np.maximum(L, 0) / q) ** g, 1 - (1 - q) * (np.maximum(1 - L, 0) / (1 - q)) ** g)
    # hue pull towards the key colour of the mood; hero colours resist
    ph, ps = p['pull']; d = (np.radians(ph) - h + np.pi) % (2 * np.pi) - np.pi; h = h + d * np.cos(d / 2) ** 2 * ps * (1 - .85 * hero)
    # saturation: vibrance shape (pale colours move most), hero colours spared from any loss, neon kept inside the gamut
    s = p['sat']; s = s + (max(s, 1.) - s) * hero; C = C * (1 + (s - 1) * (1.15 - .9 * np.clip(C / .26, 0, 1)) if p['sat'] >= 1 else s)
    # density: dye images get deeper as they get more saturated
    L = L * (1 - p['dens'] * np.clip(C / .16, 0, 1.4) ** 1.35 * smooth(L, .02, .35))
    a, b = C * np.cos(h), C * np.sin(h); free = (1 - .75 * hero) / (1 + (C / .10) ** 2)
    # split toning, fading out at pure black and pure white
    for (th, amt), w in ((p['sh'], smooth(L, .02, .20) * (1 - smooth(L, .26, .62))), (p['mi'], smooth(L, .22, .5) * (1 - smooth(L, .62, .9))), (p['hi'], smooth(L, .55, .85) * (1 - .65 * smooth(L, .93, 1.)))):
        a = a + amt * w * free * math.cos(math.radians(th)); b = b + amt * w * free * math.sin(math.radians(th))
    # the two heroes come home: broth never turns olive or salmon, the frog never turns yellow or cyan (amber window: flat from 52 to 80 degrees; its third number is where it starts: 28 keeps an egg yolk in one hue, 34 leaves lantern vermilion alone; green: flat from 106 to 152, so warm light cannot turn him olive)
    c2, h2 = np.hypot(a, b), np.arctan2(b, a); deg = np.degrees(h0); x = p.get('cross', (80, 104, 92, 106)); wide = smooth(deg, p['amber'][2], 52) * (1 - smooth(deg, x[0], x[1])); leaf = smooth(deg, x[2], x[3]) * (1 - smooth(deg, 152, 174))
    for (th, amt, *_), w in ((p['amber'], wide * col), (p['green'], leaf * col)): h2 = h2 + ((np.radians(th) - h2 + np.pi) % (2 * np.pi) - np.pi) * amt * w
    return srgb_enc(np.clip(oklab_inv(_gamut(np.stack([L, c2 * np.cos(h2), c2 * np.sin(h2)], -1))), 0, 1))


def _gamut(lab):
    """Pull chroma in along constant hue and lightness, with a soft knee, instead of clipping channels."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]; C = np.hypot(a, b) + 1e-9; u = np.stack([a / C, b / C], -1); lo, hi = np.zeros_like(C), np.full_like(C, .5)
    for _ in range(13):
        m = (lo + hi) / 2; r = oklab_inv(np.concatenate([L[..., None], u * m[..., None]], -1)); ok = (r.min(-1) >= -1e-4) & (r.max(-1) <= 1.0001); lo = np.where(ok, m, lo); hi = np.where(ok, hi, m)
    x = C / np.maximum(lo, 1e-6); k = .94; y = np.where(x < k, x, k + (1 - k) * (1 - np.exp(-(x - k) / (1 - k)))); c = np.where(lo < 1e-5, 0, y * lo); return np.concatenate([L[..., None], u * c[..., None]], -1)


def print_stock(code, p):
    """Release print: interlayer coupling (saturation by absorption), a soft S, cool toe, creamy shoulder, a black that is not quite zero."""
    D = -np.log10(np.clip(srgb_dec(code), 1e-5, 1)); lo_, hi_ = D.min(-1, keepdims=True), D.max(-1, keepdims=True); D = D + p['couple'] * (D - lo_) * np.exp(-D / 1.0) * smooth(hi_ - lo_, .10, .60); v = srgb_enc(10 ** -D); m = .461
    S = np.where(v < m, m * (v / m) ** (1 + p['curve']), 1 - (1 - m) * ((1 - np.minimum(v, 1)) / (1 - m)) ** (1 + p['curve'] * .6)); lo = smooth(v, .02, .16) * (1 - smooth(v, .16, .46)); hi = smooth(v, .55, .88)
    v = S + lo * np.array(p['toe']) + hi * np.array(p['shoulder']); k, w = np.array(p['black']), np.array(p['white']); return np.clip(k + (w - k) * v, 0, 1)


# ---- LUTs --------------------------------------------------------------------------------------------------------------------
def agx_lut():
    if not os.path.exists(AGX):
        os.makedirs(CACHE, exist_ok=True)
        for i in range(4):                                  # headless Blender occasionally aborts under GPU load: try again
            r = subprocess.run([os.path.join(ROOT, 'tools', 'bl'), os.path.abspath(__file__), AGX], capture_output=True, text=True)
            if os.path.exists(AGX): break
        else: raise RuntimeError('AgX bake failed:\n' + r.stdout + r.stderr)
    return np.load(AGX)


def _src_key(*fns):
    import inspect
    return ''.join(inspect.getsource(f) for f in fns)


def mood_lut(mood, neutral=False):
    """(N,N,N,4) float32. Cached on disk by content, so editing a mood rebuilds only that mood."""
    base = agx_lut()
    if neutral: x = base
    else:
        p = MOODS[mood]; key = hashlib.sha1((json.dumps([p, PRINT, LUT_N, LG0, LG1], sort_keys=True) + _src_key(creative, _gamut, print_stock)).encode()).hexdigest()[:12]; f = os.path.join(CACHE, f'lut_{mood}_{key}.npy')
        if os.path.exists(f): x = np.load(f)
        else:
            x = print_stock(creative(base.astype(np.float64), p), PRINT).astype(F); t = f'{f}.{os.getpid()}.npy'; np.save(t, x); os.replace(t, f)
            for o in os.listdir(CACHE):
                if o.startswith(f'lut_{mood}_') and key not in o:
                    try: os.remove(os.path.join(CACHE, o))
                    except OSError: pass
    y = np.zeros((*x.shape[:3], 4), F); y[..., :3] = x; return y


# ---- pixel kernels -----------------------------------------------------------------------------------------------------------
@njit(**J)
def _ingest(S, B, P, ratio, floor):
    """interleaved float32 S (B = its int32 view) -> planar P. Non-finite and negative values go, isolated single-pixel fireflies are pulled down to their surroundings."""
    H, W, _ = S.shape; bad = 0; hot = 0
    for y in range(H):
        for c in range(3):
            p = P[c, y]; s = S[y]; b = B[y]
            for x in range(W):
                v = min(max(s[x, c], F(0.)), F(20000.)); k = (b[x, c] & 0x7f800000) == 0x7f800000; bad += k; p[x] = F(0.) if k else v
    if bad:                                                  # rare: holes close from their rim inwards, one ring of pixels per pass
        M = np.zeros((H, W), np.uint8)
        for y in range(H):
            for x in range(W): M[y, x] = (B[y, x, 0] & 0x7f800000) == 0x7f800000 or (B[y, x, 1] & 0x7f800000) == 0x7f800000 or (B[y, x, 2] & 0x7f800000) == 0x7f800000
        for _ in range(200):
            N = M.copy(); left = 0
            for y in range(H):
                for x in range(W):
                    if not M[y, x]: continue
                    n = 0; r = g = b_ = F(0.)
                    for j in range(max(0, y - 1), min(H, y + 2)):
                        for i in range(max(0, x - 1), min(W, x + 2)):
                            if not M[j, i]: n += 1; r += P[0, j, i]; g += P[1, j, i]; b_ += P[2, j, i]
                    if n: P[0, y, x] = r / n; P[1, y, x] = g / n; P[2, y, x] = b_ / n; N[y, x] = 0
                    else: left += 1
            M = N
            if not left: break
    for y in range(1, H - 1):
        r, g, b_ = P[0, y], P[1, y], P[2, y]
        for x in range(1, W - 1):
            m = max(r[x], g[x], b_[x])
            if m > floor:
                n = F(0.)
                for j in range(y - 1, y + 2):
                    for i in range(x - 1, x + 2):
                        if j != y or i != x: n = max(n, P[0, j, i], P[1, j, i], P[2, j, i])
                if m > ratio * n + floor: k = (ratio * n + floor) / m; r[x] *= k; g[x] *= k; b_[x] *= k; hot += 1
    return bad, hot


@njit(**J)
def _half(P, G, cap):
    """2x2 mean to half size, interleaved, highlights above cap compressed logarithmically so one spark cannot fog the frame."""
    h, w, _ = G.shape
    for y in range(h):
        a, b = 2 * y, 2 * y + 1
        for c in range(3):
            p, q, g = P[c, a], P[c, b], G[y]
            for x in range(w): g[x, c] = F(.25) * (p[2 * x] + p[2 * x + 1] + q[2 * x] + q[2 * x + 1])
        g = G[y]
        for x in range(w):
            m = max(g[x, 0], g[x, 1], g[x, 2])
            if m > cap: k = cap * (F(1.) + math.log(m / cap)) / m; g[x, 0] *= k; g[x, 1] *= k; g[x, 2] *= k


@njit(**J)
def _tfuse(G, N, V, acc, wsum, strength, tau):
    """Add one motion-compensated neighbour (half size) to the running average, where it agrees with the current frame. V = flow at quarter size, in quarter pixels."""
    h, w, _ = G.shape; vh, vw, _ = V.shape; it = F(1.) / tau
    for y in range(h):
        fy = min(max((F(y) + F(.5)) * F(.5) - F(.5), F(0.)), F(vh - 1.001)); j = int(fy); ty = fy - F(j)
        for x in range(w):
            fx = min(max((F(x) + F(.5)) * F(.5) - F(.5), F(0.)), F(vw - 1.001)); i = int(fx); tx = fx - F(i); a, b, c, d = (F(1.) - tx) * (F(1.) - ty), tx * (F(1.) - ty), (F(1.) - tx) * ty, tx * ty
            u = F(x) + F(2.) * (V[j, i, 0] * a + V[j, i + 1, 0] * b + V[j + 1, i, 0] * c + V[j + 1, i + 1, 0] * d); v = F(y) + F(2.) * (V[j, i, 1] * a + V[j, i + 1, 1] * b + V[j + 1, i, 1] * c + V[j + 1, i + 1, 1] * d)
            if u < 0 or v < 0 or u > w - 1.001 or v > h - 1.001: continue
            iu, iv = int(u), int(v); tu, tv = u - F(iu), v - F(iv); a, b, c, d = (F(1.) - tu) * (F(1.) - tv), tu * (F(1.) - tv), (F(1.) - tu) * tv, tu * tv; p, q = N[iv], N[iv + 1]
            r = p[iu, 0] * a + p[iu + 1, 0] * b + q[iu, 0] * c + q[iu + 1, 0] * d; g = p[iu, 1] * a + p[iu + 1, 1] * b + q[iu, 1] * c + q[iu + 1, 1] * d; k = p[iu, 2] * a + p[iu + 1, 2] * b + q[iu, 2] * c + q[iu + 1, 2] * d
            z = G[y, x]; m = z[0] + z[1] + z[2] + F(.006); e = (abs(r - z[0]) + abs(g - z[1]) + abs(k - z[2])) / m * it; f = max(F(0.), F(1.) - e * e); f = strength * f * f
            acc[y, x, 0] += r * f; acc[y, x, 1] += g * f; acc[y, x, 2] += k * f; wsum[y, x] += f


@njit(**J)
def _tapply(P, G, acc, wsum):
    """The average becomes a gentle per-channel gain, upsampled onto the full-size picture: low-frequency boiling goes, every pixel of detail stays."""
    h, w, _ = G.shape; _, H, W = P.shape; Q = np.empty((h, w, 3), F)
    for y in range(h):
        for x in range(w):
            k = F(1.) / (F(1.) + wsum[y, x])
            for c in range(3): v = G[y, x, c]; n = (v + acc[y, x, c]) * k; Q[y, x, c] = (n + F(.0004)) / (v + F(.0004)); G[y, x, c] = n
    for y in range(H):
        j = y >> 1; j2 = min(max(j + (1 if y & 1 else -1), 0), h - 1); a, b = Q[j], Q[j2]
        for c in range(3):
            p = P[c, y]
            for x in range(W): i = x >> 1; i2 = min(max(i + (1 if x & 1 else -1), 0), w - 1); p[x] *= F(.5625) * a[i, c] + F(.1875) * (a[i2, c] + b[i, c]) + F(.0625) * b[i2, c]


@njit(**J)
def _hot(G, O, t0, t1):
    """What reaches the film base: highlights only (soft knee t0..t1 on the brightest channel), weighted like the layers above the red one let it through."""
    h, w, _ = G.shape; s = F(1.) / (t1 - t0)
    for y in range(h):
        g, o = G[y], O[y]
        for x in range(w): k = min(max((max(g[x, 0], g[x, 1], g[x, 2]) - t0) * s, F(0.)), F(1.)); o[x] = (F(.62) * g[x, 0] + F(.30) * g[x, 1] + F(.08) * g[x, 2]) * k * k * (F(3.) - F(2.) * k)


@njit(**J)
def _flare_src(G, O, X, t0, t1, r):
    """Sources of the anamorphic streak, squeezed r times horizontally into O; X = coverage map (how much bright area surrounds a pixel), half of the light takes the blue of the coating."""
    h, w, _ = G.shape; s = F(1.) / (t1 - t0); n = O.shape[1]; q = F(1. / r); top = F(0.); O[:] = 0
    for y in range(h):
        g = G[y]; o = O[y]; a = X[y]
        for x in range(n * r):
            m = max(g[x, 0], g[x, 1], g[x, 2])
            if m <= t0: continue
            k = min((m - t0) * s, F(1.)); k = k * k * (F(3.) - F(2.) * k) * q / (F(1.) + (F(9.) * a[x]) ** 2); l = (F(.3) * g[x, 0] + F(.5) * g[x, 1] + F(.2) * g[x, 2]) * F(.55); i = x // r; o[i, 0] += k * (F(.45) * g[x, 0] + F(.62) * l); o[i, 1] += k * (F(.45) * g[x, 1] + F(.86) * l); o[i, 2] += k * (F(.45) * g[x, 2] + F(1.12) * l); top = max(top, k)
    return top


@njit(**J)
def _add(A, H, S, hr, hg, hb, sk):
    """A += halation (single channel, coloured) + streak (saturating: a shower of sparks must not fog the frame)."""
    h, w, _ = A.shape; col = (hr, hg, hb)
    for y in range(h):
        for x in range(w):
            for c in range(3): t = S[y, x, c] * sk; A[y, x, c] += H[y, x] * col[c] + t / (F(1.) + F(6.) * t)


@njit(**J)
def _cr(t):
    """Four cubic weights (Keys a=-.6, a touch crisper than Catmull-Rom)."""
    a = F(-.6); u = F(1.) - t; return a * t * u * u, F(1.) + t * t * ((a + F(2.)) * t - (a + F(3.))), F(1.) + u * u * ((a + F(2.)) * u - (a + F(3.))), a * u * t * t


@njit(**J)
def _end(d, x, W, i):
    """First sample after x whose whole-pixel offset is no longer i. d drifts by thousandths of a pixel per sample, so 32-sample strides are safe."""
    e = x + 1
    while e + 32 < W and int(math.floor(d[e + 32])) == i: e += 32
    while e < W and int(math.floor(d[e])) == i: e += 1
    return e


@njit(**J)
def _run(p, d, t, W):
    x = 0
    while x < W:
        i = int(math.floor(d[x])); e = _end(d, x, W, i); a, b = min(max(x, 1 - i), e), max(min(e, W - 2 - i), x); fi = F(i)
        if b > a:                                            # no clamping needed here: contiguous, vectorised
            p0, p1, p2, p3, dd, tt = p[a + i - 1:b + i - 1], p[a + i:b + i], p[a + i + 1:b + i + 1], p[a + i + 2:b + i + 2], d[a:b], t[a:b]
            for k in range(b - a): w0, w1, w2, w3 = _cr(dd[k] - fi); tt[k] = p0[k] * w0 + p1[k] * w1 + p2[k] * w2 + p3[k] * w3
        for k in range(x, e):
            if a <= k < b: continue
            w0, w1, w2, w3 = _cr(d[k] - fi); t[k] = p[min(max(k + i - 1, 0), W - 1)] * w0 + p[min(max(k + i, 0), W - 1)] * w1 + p[min(max(k + i + 1, 0), W - 1)] * w2 + p[min(max(k + i + 2, 0), W - 1)] * w3
        x = e


@njit(**J)
def _warp(P, T, O, dist, ca):
    """Barrel distortion and lateral chromatic aberration in two 1-D cubic passes (T is scratch). The corners map to themselves: no edges are lost."""
    _, H, W = P.shape; cx, cy = F((W - 1) * .5), F((H - 1) * .5); R2 = F(1.) / (cx * cx + cy * cy); d = np.empty(W, F)
    for c in range(3):
        s = (F(1.) + ca * F(1 - c)) / (F(1.) + dist + abs(ca))   # red is magnified, blue shrunk, everything normalised so no sample leaves the frame
        for y in range(H):                                   # horizontal: tmp(x, ys) = src(X(x, ys), ys)
            v = (F(y) - cy); v2 = v * v * R2
            for x in range(W): u = F(x) - cx; d[x] = u * (s * (F(1.) + dist * (u * u * R2 + v2)) - F(1.))
            _run(P[c, y], d, T[c, y], W)
        for y in range(H):                                   # vertical: out(x, y) = tmp(x, Y(x, y))
            v = (F(y) - cy); v2 = v * v * R2; o = O[c, y]
            for x in range(W): u = F(x) - cx; d[x] = v * (s * (F(1.) + dist * (u * u * R2 + v2)) - F(1.))
            x = 0
            while x < W:
                i = int(math.floor(d[x])); e = _end(d, x, W, i); fi = F(i); n = e - x
                p0, p1, p2, p3, dd, oo = T[c, min(max(y + i - 1, 0), H - 1)][x:e], T[c, min(max(y + i, 0), H - 1)][x:e], T[c, min(max(y + i + 1, 0), H - 1)][x:e], T[c, min(max(y + i + 2, 0), H - 1)][x:e], d[x:e], o[x:e]
                for k in range(n): w0, w1, w2, w3 = _cr(dd[k] - fi); oo[k] = max(F(0.), p0[k] * w0 + p1[k] * w1 + p2[k] * w2 + p3[k] * w3)
                x = e


@njit(**J)
def _expand(A, ja, jb, ty, c, o, w):
    """One full-size row of channel c from a half-size interleaved image, bilinear."""
    p, q = A[ja], A[jb]; l = p[0, c] + (q[0, c] - p[0, c]) * ty; m = l
    for i in range(w - 1):
        n = p[i + 1, c] + (q[i + 1, c] - p[i + 1, c]) * ty; m = p[i, c] + (q[i, c] - p[i, c]) * ty; k = p[max(i - 1, 0), c] + (q[max(i - 1, 0), c] - p[max(i - 1, 0), c]) * ty; o[2 * i] = F(.75) * m + F(.25) * k; o[2 * i + 1] = F(.75) * m + F(.25) * n
    i = w - 1; m = p[i, c] + (q[i, c] - p[i, c]) * ty; k = p[i - 1, c] + (q[i - 1, c] - p[i - 1, c]) * ty; o[2 * i] = F(.75) * m + F(.25) * k; o[2 * i + 1] = m


@njit(**J)
def _develop(P, G, S, L, D, gain, keep, soft, corner, vig):
    """sharp planar P + half-size interleaved glare G + half-size image S (for softness) -> vignette, printer lights, log2 shaper, tetrahedral LUT -> planar display D."""
    _, H, W = P.shape; h, w, _ = G.shape; N = L.shape[0]; T = L.ravel(); s0, s1, s2 = 4 * N * N, 4 * N, 4; kk, oo, hi = F((N - 1) / (LG1 - LG0)), F(-LG0), F(N - 1.001)
    R = np.empty(W, F); RI = R.view(np.int32); M = np.empty(W, F); MI = M.view(np.int32); E = np.empty((3, W), F); gx = np.zeros(W, F); sx = np.zeros(W, F); mm = np.empty(W, F); vv = np.empty(W, F); eps = F(1e-9)
    cx, cy = F((W - 1) * .5), F((H - 1) * .5); R2 = F(1.) / (cx * cx + cy * cy); blur = soft > 0 or corner > 0
    for y in range(H):
        j = y >> 1; ty = F(.25) if y & 1 else F(.75); ja, jb = (j, min(j + 1, h - 1)) if y & 1 else (max(j - 1, 0), j); v = F(y) - cy; v2 = v * v * R2
        for x in range(W): u = F(x) - cx; r2 = u * u * R2 + v2; mm[x] = min(soft + corner * r2 * r2, F(.9)); q = F(1.) / (F(1.) + vig * r2); vv[x] = q * q
        for c in range(3):
            p, lg, gn = P[c, y], E[c], gain[c]; _expand(G, ja, jb, ty, c, gx, w)
            if blur: _expand(S, ja, jb, ty, c, sx, w)
            for x in range(W): m = mm[x]; R[x] = ((p[x] * (F(1.) - m) + m * sx[x]) * keep + gx[x]) * gn * vv[x] + eps
            for x in range(W): b = RI[x]; lg[x] = F((b >> 23) - 127); MI[x] = (b & 0x7fffff) | 0x3f800000
            for x in range(W): m = M[x] - F(1.); lg[x] = min(max((lg[x] + oo + m * (F(1.4418) + m * (F(-.7096) + m * (F(.4148) + m * (F(-.1928) + m * F(.0458)))))) * kk, F(0.)), hi)
        r_, g_, b_ = E[0], E[1], E[2]; o0, o1, o2 = D[0, y], D[1, y], D[2, y]
        for x in range(W):
            r, g, b = r_[x], g_[x], b_[x]; ir, ig, ib = int(r), int(g), int(b); r -= F(ir); g -= F(ig); b -= F(ib); p0 = ir * s0 + ig * s1 + ib * s2; q1 = p0 + s0 + s1 + s2
            if r >= g:
                if g >= b: a1, a2, w1, w2, w3 = p0 + s0, p0 + s0 + s1, r, g, b
                elif r >= b: a1, a2, w1, w2, w3 = p0 + s0, p0 + s0 + s2, r, b, g
                else: a1, a2, w1, w2, w3 = p0 + s2, p0 + s2 + s0, b, r, g
            elif r >= b: a1, a2, w1, w2, w3 = p0 + s1, p0 + s1 + s0, g, r, b
            elif g >= b: a1, a2, w1, w2, w3 = p0 + s1, p0 + s1 + s2, g, b, r
            else: a1, a2, w1, w2, w3 = p0 + s2, p0 + s2 + s1, b, g, r
            k0, k1, k2 = F(1.) - w1, w1 - w2, w2 - w3
            o0[x] = T[p0] * k0 + T[a1] * k1 + T[a2] * k2 + T[q1] * w3; o1[x] = T[p0 + 1] * k0 + T[a1 + 1] * k1 + T[a2 + 1] * k2 + T[q1 + 1] * w3; o2[x] = T[p0 + 2] * k0 + T[a1 + 2] * k1 + T[a2 + 2] * k2 + T[q1 + 2] * w3


@njit(**J)
def _grain_row(D, y, A, ax, ay, bx, by, amp, O, W):
    """O (3,W) = display row + grain. Two plates at unrelated offsets are summed, so the pattern never repeats. Amplitude follows density: strongest at mid grey."""
    r, g, b = D[0, y], D[1, y], D[2, y]; pa, pb = A[(y + ay) % A.shape[0]], A[(y + by) % A.shape[0]]; o0, o1, o2 = O[0], O[1], O[2]; k = F(1. / (32. * 1.41421356 * .675))    # .675 = envelope at mid grey x luma share of the plates, so amp is luma RMS
    for x in range(W):
        l = min(max(F(.2126) * r[x] + F(.7152) * g[x] + F(.0722) * b[x], F(0.)), F(1.)); u = F(1.) - l
        m = amp * k * (F(.10) + l * u * (F(1.75) + F(3.6) * u * u * (F(1.) - l * F(.35))) * min(l * F(9.) + F(.12), F(1.))); i, j = 3 * (x + ax), 3 * (x + bx)
        o0[x] = r[x] + m * (F(pa[i]) + F(pb[j])); o1[x] = g[x] + m * (F(pa[i + 1]) + F(pb[j + 1])); o2[x] = b[x] + m * (F(pa[i + 2]) + F(pb[j + 2]))


@njit(**J)
def _pack_yuv(D, A, off, amp, dith, Y, U, V, scale):
    """Display RGB -> limited range BT.709 YCbCr 4:2:0 (left-sited chroma), grain and triangular dither applied once, straight from float: one quantisation only."""
    _, H, W = D.shape; O = np.empty((2, 3, W), F); ax, ay, bx, by, dx, dy = off; q = F(1. / 127.)
    for y in range(0, H, 2):
        for k in range(2):
            _grain_row(D, y + k, A, ax, ay, bx, by, amp, O[k], W); r, g, b = O[k, 0], O[k, 1], O[k, 2]; o = Y[y + k]; d = dith[(y + k + dy) % dith.shape[0]]
            for x in range(W): o[x] = min(max((F(16.) + F(219.) * (F(.2126) * r[x] + F(.7152) * g[x] + F(.0722) * b[x])) * scale + F(d[x + dx]) * q + F(.5), F(16.) * scale), F(235.) * scale)
        cu, cv = U[y >> 1], V[y >> 1]; du, dv = dith[(y * 3 + dy + 211) % dith.shape[0]], dith[(y * 5 + dy + 97) % dith.shape[0]]
        r, g, b = O[0], O[1], O[0]
        for i in range(W >> 1):
            x = 2 * i; a = x - 1 if x else 0; e = x + 1
            rr = F(.125) * (O[0, 0, a] + F(2.) * O[0, 0, x] + O[0, 0, e] + O[1, 0, a] + F(2.) * O[1, 0, x] + O[1, 0, e]); gg = F(.125) * (O[0, 1, a] + F(2.) * O[0, 1, x] + O[0, 1, e] + O[1, 1, a] + F(2.) * O[1, 1, x] + O[1, 1, e]); bb = F(.125) * (O[0, 2, a] + F(2.) * O[0, 2, x] + O[0, 2, e] + O[1, 2, a] + F(2.) * O[1, 2, x] + O[1, 2, e])
            l = F(.2126) * rr + F(.7152) * gg + F(.0722) * bb; cu[i] = min(max((F(128.) + F(224. / 1.8556) * (bb - l)) * scale + F(du[i + dx]) * q + F(.5), F(16.) * scale), F(240.) * scale); cv[i] = min(max((F(128.) + F(224. / 1.5748) * (rr - l)) * scale + F(dv[i + dx]) * q + F(.5), F(16.) * scale), F(240.) * scale)


@njit(**J)
def _pack_rgb(D, A, off, amp, dith, Q, top):
    _, H, W = D.shape; O = np.empty((3, W), F); ax, ay, bx, by, dx, dy = off; q = F(1. / 127.)
    for y in range(H):
        _grain_row(D, y, A, ax, ay, bx, by, amp, O, W); o = Q[y]; n = dith.shape[0]; d0, d1, d2 = dith[(y + dy) % n], dith[(y + dy + 331) % n], dith[(y + dy + 617) % n]
        for x in range(W): o[x, 0] = min(max(O[0, x] * top + F(d0[x + dx]) * q + F(.5), F(0.)), top); o[x, 1] = min(max(O[1, x] * top + F(d1[x + dx]) * q + F(.5), F(0.)), top); o[x, 2] = min(max(O[2, x] * top + F(d2[x + dx]) * q + F(.5), F(0.)), top)


# ---- film stock: grain plates -----------------------------------------------------------------------------------------------------
def grain_plates(W, H, scale):
    """(1200, W+512, 3) int8, sigma 32: band-limited like scanned 35 mm negative (fine crystals plus soft clumps, no low-frequency mottle), dye layers partly independent. Plus a dither plate."""
    f = os.path.join(CACHE, f'grain4_{W}x{H}.npz')
    if not os.path.exists(f):
        r = np.random.default_rng(1967); h, w = 1200, W + 512; fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]; q = np.hypot(fx, fy) * scale; q1 = np.hypot(np.fft.fftfreq(512)[:, None], np.fft.fftfreq(512)[None])    # cycles per pixel of a 1072-line frame: smaller frames see the same emulsion from further away
        def band(s_fine, s_clump, mix):
            m = lambda s, q: np.exp(-2 * (math.pi * q * s) ** 2) * (1 - np.exp(-(q / .012) ** 2)); S = lambda q: np.sqrt((1 - mix) * m(s_fine, q) ** 2 / (m(s_fine, q1) ** 2).mean() + mix * m(s_clump, q) ** 2 / (m(s_clump, q1) ** 2).mean()); return S(q), scale * math.sqrt((S(q) ** 2)[:, :w // 2].mean() / (S(q1) ** 2).mean())
        def field(B): S, a = B; x = np.fft.irfft2(np.fft.rfft2(r.standard_normal((h, w)).astype(F)) * S, s=(h, w)); return (x * (a / x.std())).astype(F)
        com = field(band(.52, 1.15, .32)); P = np.empty((h, w, 3), np.int8)
        for c, (sf, sc, mx, a) in enumerate(((.55, 1.2, .35, 1.0), (.50, 1.1, .30, .92), (.68, 1.5, .42, 1.25))): x = math.sqrt(.62) * com + math.sqrt(.38) * field(band(sf, sc, mx)) * a; P[..., c] = np.clip(np.round(x * 32), -127, 127)
        t = r.random((h, w)) - r.random((h, w)); T = np.clip(np.round(t * 127), -127, 127).astype(np.int8); os.makedirs(CACHE, exist_ok=True); g = f'{f}.{os.getpid()}.npz'; np.savez(g, P=P, T=T); os.replace(g, f)
    z = np.load(f); return z['P'].reshape(z['P'].shape[0], -1), z['T']


# ---- the grader -------------------------------------------------------------------------------------------------------------------
def load_exr(path):
    """(H,W,3) float32 scene-linear, whatever the channel naming."""
    import OpenEXR
    ch = OpenEXR.File(path).parts[0].channels
    for k in ('RGB', 'RGBA'):
        if k in ch: return np.ascontiguousarray(ch[k].pixels[..., :3], F)
    for k, v in ch.items():
        if getattr(v.pixels, 'ndim', 2) == 3: return np.ascontiguousarray(v.pixels[..., :3], F)
    n = {k.split('.')[-1]: v.pixels for k, v in ch.items()}; return np.stack([n['R'], n['G'], n['B']], -1).astype(F)


def _resize_log(img, size):
    """Lanczos resize on a log curve: no dark rings around lamps and sparks."""
    k = F(64.); x = np.log1p(np.minimum(np.maximum(np.nan_to_num(img, nan=0., posinf=0., neginf=0.), 0), 2e4) * k); up = size[0] >= img.shape[1]; return np.maximum(np.expm1(cv2.resize(x, size, interpolation=cv2.INTER_LANCZOS4 if up else cv2.INTER_AREA)) / k, 0)


def mix_of(mood):
    """'calm' or {'calm': .3, 'dread': .7} -> normalised list of (name, weight)."""
    if isinstance(mood, str): return [(mood, 1.)]
    s = sum(mood.values()); return [(k, v / s) for k, v in mood.items() if v > 1e-4]


def mood_at(shot, f):
    """Mood mix of a shot at a local frame, following ARC."""
    keys = ARC.get(shot)
    if not keys: return {TL.MOOD[shot]: 1.}
    K = [(g, dict(mix_of(m))) for g, m in keys]
    if f <= K[0][0]: return K[0][1]
    for (g0, a), (g1, b) in zip(K, K[1:]):
        if f < g1: t = (f - g0) / (g1 - g0); t = t * t * (3 - 2 * t); return {k: a.get(k, 0) * (1 - t) + b.get(k, 0) * t for k in {**a, **b} if a.get(k, 0) * (1 - t) + b.get(k, 0) * t > 1e-4}
    return K[-1][1]


def lens_of(mood, over=None):
    o = {k: 0. for k in BASE}
    for m, w in mix_of(mood):
        d = {**BASE, **LENS.get(m, {})}
        for k in o: o[k] += w * d[k]
    o.update({k: v for k, v in (over or {}).items() if k in o}); return o


class Grader:
    """One per process. size = (W, H) of the master, both even."""
    def __init__(s, size=(2560, 1072), threads=1):
        s.W, s.H = size; assert s.W % 2 == 0 and s.H % 2 == 0, size; s.k = s.W / 2560.; cv2.setNumThreads(threads); s.luts = {}; s.stats = {}
        s.P = s.T = None; W, H = s.W, s.H; s.a, s.b, s.c, s.D = (np.empty((3, H, W), F) for _ in range(4)); s.G = np.empty((H // 2, W // 2, 3), F)
        s.memo = {}; s.zero = np.zeros((H // 2, W // 2, 3), F); s.zero1 = np.zeros((H // 2, W // 2), F); s.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def lut(s, mood, neutral=False):
        if neutral:
            if None not in s.luts: s.luts[None] = mood_lut(None, True)
            return s.luts[None]
        mx = mix_of(mood)
        for m, _ in mx:
            if m not in s.luts: s.luts[m] = mood_lut(m)
        if len(mx) == 1: return s.luts[mx[0][0]]
        return sum(s.luts[m] * F(w) for m, w in mx)

    # -- glass ------------------------------------------------------------------------------------------------------------------------
    def glare(s, G, q):
        """All light that did not go where it should: scatter in the glass, reflection off the film base, flare from the anamorphic cylinder. Half size, interleaved, additive."""
        n = 8; L = [G]
        for i in range(n - 1): L.append(cv2.pyrDown(L[-1]))
        w = np.array([2. ** (-q['spread'] * i) for i in range(n)]); w[0] *= .6; w /= w.sum(); A = L[-1] * F(w[-1])
        for i in range(n - 2, -1, -1): A = cv2.addWeighted(cv2.pyrUp(A, dstsize=(L[i].shape[1], L[i].shape[0])), 1., L[i], float(w[i]), 0.)
        A *= F(q['bloom'])
        size = (A.shape[1], A.shape[0]); k = s.k; hz, st = s.zero1, s.zero
        if q['halo'] > 0:                                    # light that crosses all layers, bounces off the base and re-exposes mostly the red one, a few tens of microns away
            e = np.empty(L[1].shape[:2], F); _hot(L[1], e, F(.9), F(5.)); hz = cv2.resize(cv2.addWeighted(cv2.GaussianBlur(e, (0, 0), 2.6 * k), .62, cv2.GaussianBlur(e, (0, 0), 8. * k), .38, 0.), size, interpolation=cv2.INTER_LINEAR)
        if q['streak'] > 0:
            r = 8; e = L[2].max(-1); X = cv2.resize(cv2.blur(np.minimum(e, F(1.)), (int(17 * k) | 1, int(17 * k) | 1)), size, interpolation=cv2.INTER_LINEAR); B = np.empty((size[1], size[0] // r, 3), F)    # broad sources scatter into a haze, small ones into a line
            if _flare_src(G, B, X, F(7.), F(45.), r) > 0:
                t = 0
                for sx, a in ((2.5, .62), (8., .28), (22., .10)): t = t + cv2.GaussianBlur(B, (0, 0), sigmaX=sx * k, sigmaY=.62 * k + .05, borderType=cv2.BORDER_REFLECT) * F(a)
                st = cv2.resize(t, size, interpolation=cv2.INTER_LINEAR)
        if hz is not s.zero1 or st is not s.zero: _add(A, hz, st, F(q['halo']), F(q['halo'] * .20), F(q['halo'] * .035), F(q['streak'] * .16))
        return A

    # -- time ----------------------------------------------------------------------------------------------------------------------------
    def small(s, lin):
        """(half-size image, 8-bit log-luma proxy for optical flow) of a neighbour frame, remembered for the next call."""
        k = id(lin)
        if k not in s.memo:
            if len(s.memo) > 5: s.memo.pop(next(iter(s.memo)))
            G = np.empty_like(s.G); x = s.fit(lin); _ingest(x, x.view(np.int32), s.b, F(6.), F(3.)); _half(s.b, G, F(30.)); s.memo[k] = (lin, G, s.proxy(G))
        return s.memo[k][1:]

    def fit(s, lin):
        """Any size -> master size. Cleaned at its own size first, so a NaN never smears into its neighbours."""
        if lin.shape[:2] == (s.H, s.W): return np.ascontiguousarray(lin, F)
        lin = np.ascontiguousarray(lin, F); P = np.empty((3, *lin.shape[:2]), F); s.stats['bad'], s.stats['fireflies'] = _ingest(lin, lin.view(np.int32), P, F(6.), F(3.)); return np.ascontiguousarray(_resize_log(np.moveaxis(P, 0, -1), (s.W, s.H)), F)

    def proxy(s, G): q = cv2.resize(G, (s.W // 4, s.H // 4), interpolation=cv2.INTER_AREA) @ np.array([.2126, .7152, .0722], F); return np.clip((np.log2(q + F(.002)) + 9) * 18, 0, 255).astype(np.uint8)

    def steady(s, prev, nxt, amount, tol):
        """Motion-compensated average with the neighbour frames (nearest first on each side), applied to s.a and s.G. Takes the boiling out of denoised renders; whatever really changes is left alone."""
        acc = np.zeros_like(s.G); w = np.zeros(s.G.shape[:2], F); me = s.proxy(s.G)
        for side in (prev, nxt):
            for i, lin in enumerate(side):
                if lin is None: break
                N, q = s.small(lin); _tfuse(s.G, N, s.dis.calc(me, q, None), acc, w, F(amount * .85 ** i), F(tol))
        _tapply(s.a, s.G, acc, w)

    # -- negative and print ---------------------------------------------------------------------------------------------------------------
    def develop(s, lin, mood='calm', ev=0., neutral=False, over=None, balance=(0., 0., 0.), prev=None, next=None):
        """Scene-linear (h,w,3) -> planar display image (3,H,W) float32, sRGB code values 0..1, no grain yet.
        prev, next: neighbour frame(s), nearest first, for the temporal filter. neutral=True is Blender's AgX and nothing else. The result is a view of an internal buffer."""
        same = lin.shape[:2] == (s.H, s.W); lin = s.fit(lin); q = lens_of(mood, over); st = _ingest(lin, lin.view(np.int32), s.a, F(6.), F(3.) if not neutral else F(1e9))
        if same: s.stats['bad'], s.stats['fireflies'] = st
        if neutral: _develop(s.a, s.zero, s.zero, s.lut(None, True), s.D, np.ones(3, F), F(1.), F(0.), F(0.), F(0.)); return s.D
        _half(s.a, s.G, F(30.))
        prev, next = ([] if z is None else list(z) if isinstance(z, (list, tuple)) else [z] for z in (prev, next))
        if q['temporal'] > 0 and (prev or next): k = int(round(q['reach'])); s.steady(prev[:k], next[:k], q['temporal'], q['tol'])
        A = s.glare(s.G, q); img = s.a
        if q['dist'] or q['ca']: _warp(s.a, s.b, s.c, F(q['dist']), F(q['ca'])); img = s.c
        g = np.zeros(3)
        for m, w in mix_of(mood): p = MOODS[m]; g += w * (p['ev'] + (LIGHTS if m != 'ink' else 0.) + np.array([p['temp'], -p['tint'], -p['temp']]))
        gain = np.exp2(g + ev + np.asarray(balance)).astype(F); vg = 2 ** (q['vig'] / 2) - 1
        _develop(img, A, s.G, s.lut(mood), s.D, gain, F(1 - q['bloom']), F(q['soft']), F(q['corner']), F(vg)); return s.D

    def finish(s, D, frame=0, grain=None, fmt='rgb24', mood='calm'):
        """Planar display float -> packed bytes. fmt: rgb24 (H,W,3), rgb48, yuv420p, yuv420p10 (flat buffer, planes concatenated). grain=None takes the mood's amount."""
        if s.P is None: s.P, s.T = grain_plates(s.W, s.H, s.H / 1072.)
        W, H = s.W, s.H; amp = F((lens_of(mood)['grain'] if grain is None else grain) / 255.); r = np.random.default_rng([frame, 24]); n = s.P.shape[0]; off = tuple(int(r.integers(0, m)) for m in (512, n) * 3)
        if fmt in ('rgb24', 'rgb48'): Q = np.empty((H, W, 3), np.uint8 if fmt == 'rgb24' else np.uint16); _pack_rgb(D, s.P, off, amp, s.T, Q, F(255. if fmt == 'rgb24' else 65535.)); return Q
        t, sc = (np.uint8, 1.) if fmt == 'yuv420p' else (np.uint16, 4.); buf = np.empty(W * H * 3 // 2, t); y = buf[:W * H].reshape(H, W); u = buf[W * H:W * H * 5 // 4].reshape(H // 2, W // 2); v = buf[W * H * 5 // 4:].reshape(H // 2, W // 2)
        _pack_yuv(D, s.P, off, amp, s.T, y, u, v, F(sc)); return buf


# ---- command line --------------------------------------------------------------------------------------------------------------------
def _opt(a, n, d=None, flag=False):
    if n not in a: return False if flag else d
    i = a.index(n)
    if flag: a.pop(i); return True
    v = a[i + 1]; del a[i:i + 2]; return v


def _u8(D): return np.clip(np.moveaxis(D, 0, -1) * 255 + .5, 0, 255).astype(np.uint8)
def _save(p, rgb): os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True); cv2.imwrite(p, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])


def _label(im, t): cv2.putText(im, t, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 0, 0), 5, cv2.LINE_AA); cv2.putText(im, t, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 214, 90), 2, cv2.LINE_AA); return im


def main():
    a = sys.argv[1:]; cmd = a.pop(0) if a else ''; size = _opt(a, '--size'); size = tuple(map(int, size.split('x'))) if size else None; over = _opt(a, '--set'); over = {k: float(v) for k, v in (x.split('=') for x in over.split(','))} if over else None
    if cmd == 'develop':
        mood, shot, fr, ev, neu = _opt(a, '--mood', 'calm'), _opt(a, '--shot'), int(_opt(a, '--frame', '0')), float(_opt(a, '--ev', '0')), _opt(a, '--neutral', flag=True); lin = load_exr(a[0]); g = Grader(size or (lin.shape[1] // 2 * 2, lin.shape[0] // 2 * 2), 4)
        if shot: mood = mood_at(shot, fr); ev += TRIM.get(shot, 0.)
        D = g.develop(lin, mood, ev, neu, over); _save(a[1], g.finish(D, fr, 0. if neu else (over or {}).get('grain'), mood=mood)); print(a[1], g.stats)
    elif cmd == 'compare':
        rows = []
        for spec in a[1:]:
            p, _, m = spec.partition(':'); lin = load_exr(p); g = Grader(size or (lin.shape[1] // 2 * 2, lin.shape[0] // 2 * 2), 4); m = m or 'calm'; x = _u8(g.develop(lin, neutral=True)); y = g.finish(g.develop(lin, m, over=over), 7, (over or {}).get('grain'), mood=m); w = 1280; h = round(w * x.shape[0] / x.shape[1])
            rows.append(np.hstack([_label(cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA), 'AgX'), _label(cv2.resize(y, (w, h), interpolation=cv2.INTER_AREA), m)]))
        _save(a[0], np.vstack(rows)); print(a[0])
    elif cmd == 'moods':
        lin = load_exr(a[1]); g = Grader(size or (lin.shape[1] // 2 * 2, lin.shape[0] // 2 * 2), 4); w = 960; h = round(w * g.H / g.W); T = [_label(cv2.resize(_u8(g.develop(lin, neutral=True)), (w, h), interpolation=cv2.INTER_AREA), 'AgX')]
        for m in MOODS: T.append(_label(cv2.resize(g.finish(g.develop(lin, m, over=over), 3, mood=m), (w, h), interpolation=cv2.INTER_AREA), m))
        while len(T) % 2: T.append(np.zeros_like(T[0]))
        _save(a[0], np.vstack([np.hstack(T[i:i + 2]) for i in range(0, len(T), 2)])); print(a[0])
    elif cmd == 'board':
        pairs = _opt(a, '--pairs', flag=True); T = []; w = 853 if not pairs else 960; ev = float(_opt(a, '--ev', '0'))
        for s in TL.START:
            L = sorted(x for x in os.listdir(f'{a[1]}/{s}') if x.endswith('.exr') and x[:-4].isdigit()) if os.path.isdir(f'{a[1]}/{s}') else []
            for n in (L if len(L) < 4 else [L[len(L) // 2]]):
                lin = load_exr(f'{a[1]}/{s}/{n}'); f = int(n[:-4]); m = mood_at(s, f); g = Grader(size or (lin.shape[1] // 2 * 2, lin.shape[0] // 2 * 2), 4); h = round(w * g.H / g.W); t = lambda x, l: T.append(_label(cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA), l))
                if pairs: t(_u8(g.develop(lin, neutral=True)), 'AgX')
                t(g.finish(g.develop(lin, m, ev + TRIM.get(s, 0.), over=over), f, mood=m), f'{s} {f:03d} ' + '/'.join(k for k in m))
        c = 2 if pairs else 3
        while len(T) % c: T.append(np.zeros_like(T[0]))
        _save(a[0], np.vstack([np.hstack(T[i:i + c]) for i in range(0, len(T), c)])); print(a[0])
    elif cmd == 'prove':
        d = os.path.join(ROOT, 'build', 'preview', 'post', 'exr'); pairs = list(zip(a[0::2], a[1::2])) or [(f'{d}/{n}.exr', f'{d}/{n}.png') for n in sorted(x[:-4] for x in os.listdir(d) if x.endswith('.exr')) if os.path.exists(f'{d}/{n}.png')]; worst = 0
        for e, p in pairs:
            lin = load_exr(e); g = Grader((lin.shape[1], lin.shape[0]), 4); x = np.moveaxis(g.develop(lin, neutral=True), 0, -1) * 255; r = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(F); q = np.abs(np.round(x) - r); worst = max(worst, float(q.mean()))
            print(f'{os.path.basename(e):16s} mean |error| {q.mean():.4f}/255   float {np.abs(x - r).mean():.4f}   p99 {np.percentile(q, 99):.0f}   max {q.max():.0f}   exact pixels {(q.max(-1) == 0).mean() * 100:.2f}%')
        print('PASS' if worst < 1 else 'FAIL', f'worst mean error {worst:.4f}/255')
    elif cmd == 'bench':
        mood = _opt(a, '--mood', 'calm'); p = a[0] if a else os.path.join(ROOT, 'build', 'preview', 'post', 'exr', 'neon.exr'); g = Grader(size or (2560, 1072)); T = {}
        q = [load_exr(p) for _ in range(4)]
        for i in range(8):                                   # like a conform: one new neighbour is read and prepared per frame
            t0 = time.perf_counter(); q.append(load_exr(p)); t1 = time.perf_counter(); D = g.develop(q[-3], mood, over=over, prev=[q[-4], q[-5]], next=[q[-2], q[-1]]); t2 = time.perf_counter(); g.finish(D, i, fmt='yuv420p', mood=mood); t3 = time.perf_counter()
            if i > 1: [T.setdefault(k, []).append(v * 1000) for k, v in (('read', t1 - t0), ('develop', t2 - t1), ('finish', t3 - t2), ('total', t3 - t0))]
        print({k: f'{np.mean(v):.1f} ms' for k, v in T.items()}, f'{g.W}x{g.H}')
    else: print(__doc__)


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import grade; grade.main()    # always run as the module 'grade': numba files its disk cache under the module name, and '__main__' would not exist for the workers of edit.py
