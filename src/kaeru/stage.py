"""KAERU stage: the ramen bar "Kaeru-ya" on a stormy night, and the light rigs for every mood.

    tools/bl src/kaeru/stage.py            build build/assets/stage.blend (paints the textures first if they are missing)
    tools/bl src/kaeru/stage.py fresh      the same, repainting every texture
    .venv/bin/python src/kaeru/stage.py    paint the textures only (numpy / PIL / OpenCV, no Blender)

In a shot (S is the kaeru.shot.Shot):

    st = S.stage()                         # the set, lit in the shot's own mood (timeline.MOOD)
    ...                                    # frog, camera, sticks
    st.apply(S)                            # LAST: the lights travel with him, the clock runs on from the previous shot, and PLAN[S.id] adds this shot's own
                                           # events (lightning, sparks, the red moon, the gleam). Whatever you call after it wins.

Knobs, all optional, all animatable with f=(f0, f1):
    st.mood('fight', f=(40, 60), key=1.2, rim=.8, fill=1, kitchen=1, window=1, lamp=1)      cross-fade to a mood, scaled
    st.set(KEY__W=900, st_kitchen=.4, f=(10, 30))                                          any raw channel ('__' for '.'), see rig() for the list
    st.move_key(pos=, aim=, size=, watts=, color=, f=, light='KEY')                         re-place one lamp
    st.flash(f, pos, color, watts, decay)   st.lightning(f, power, side)   st.thump(f, power)   st.gleam(f0, f1, target, cam)   st.red_moon(cam, frog, size, hold)
    st.mirror(cam, frog, [sticks.coll])                                                     s04: his upside-down reflection in the broth against a red lantern
    st.show('GARLAND', False)   st.place('AKACHOCHIN', (14, 48, 18))   st.rain(.3)   st.time(start, speed)   st.flicker(.5)
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TEX = os.path.join(ROOT, 'build', 'cache', 'stage')
try: import bpy
except ImportError: bpy = None

# ======================================================================================================================
# 1.  TEXTURES (runs in .venv)
# ======================================================================================================================
WOOD_W, WOOD_H, WOOD_CM = 2048, 1304, 88.0            # the counter texture covers x -44..44, y -28..28 cm, mirrored beyond
SEAM_Y = 19.4                                          # joint between the two planks
FONT = '/System/Library/Fonts/'
GOTHIC, MINCHO, MARU, SANS = 'ヒラギノ角ゴシック W8.ttc', 'ヒラギノ明朝 ProN.ttc', 'ヒラギノ丸ゴ ProN W4.ttc', 'Hiragino Sans GB.ttc'


def ss(a, b, x): t = np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def gn(shape, sx, sy, seed, wrap=False):
    """Unit-variance gaussian noise with feature size (sx, sy) px. Big features are computed small and enlarged. wrap=True tiles."""
    import cv2
    from scipy import ndimage as ndi
    r = np.random.default_rng(seed); h, w = shape
    if wrap: n = ndi.gaussian_filter(r.standard_normal((h, w)).astype(np.float32), (sy, sx), mode='wrap')
    else:
        kx, ky = max(1, int(sx // 3)), max(1, int(sy // 3)); hh, ww = max(4, h // ky + 8), max(4, w // kx + 8)
        n = ndi.gaussian_filter(r.standard_normal((hh, ww)).astype(np.float32), (sy / ky, sx / kx), mode='wrap')
        n = cv2.resize(n, (ww * kx, hh * ky), interpolation=cv2.INTER_CUBIC)[2 * ky:2 * ky + h, 2 * kx:2 * kx + w]
    return (n - n.mean()) / (n.std() + 1e-9)


def save(name, a, bits=8):
    import cv2
    a = np.clip(np.asarray(a, np.float32), 0, 1); a = np.repeat(a[..., None], 3, -1) if a.ndim == 2 else a
    a = a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1]
    os.makedirs(TEX, exist_ok=True); k = 65535 if bits == 16 else 255
    cv2.imwrite(os.path.join(TEX, name + '.png'), (a * k + .5).astype(np.uint16 if bits == 16 else np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 6])


def srgb(lin): lin = np.clip(lin, 0, 1); return np.where(lin <= .0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 1e-9), 1 / 2.4) - .055)


# ---- lettering ---------------------------------------------------------------------------------------------------------------
def glyph(ch, px, font=GOTHIC, vertical=True):
    from PIL import Image, ImageDraw, ImageFont
    p = FONT + font; p = p if os.path.exists(p) else FONT + SANS; f = ImageFont.truetype(p, px); S = int(px * 1.5); im = Image.new('L', (S, S)); ImageDraw.Draw(im).text((S / 2, S / 2), ch, 255, f, anchor='mm')
    if vertical and ch in 'ー〜…': im = im.rotate(90).transpose(Image.FLIP_LEFT_RIGHT)
    a = np.asarray(im, np.float32) / 255; ys, xs = np.nonzero(a > .1)
    if len(ys) == 0: return np.zeros((px, px), np.float32)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2; h = int(px * .56); a = np.pad(a, h); return a[cy + h - h:cy + h + h, cx + h - h:cx + h + h]


def brushify(m, seed=0, wob=.018, swell=.10, dry=.0, weight=0.):
    """Turn a crisp glyph mask into something painted by hand: wandering edges, swelling strokes, rounded corners, dry-brush streaks."""
    import cv2
    from scipy import ndimage as ndi
    h, w = m.shape; s = min(h, w); y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (gn((h, w), s * .16, s * .16, seed) + .35 * gn((h, w), s * .05, s * .05, seed + 1)) * wob * s; dy = (gn((h, w), s * .16, s * .16, seed + 2) + .35 * gn((h, w), s * .05, s * .05, seed + 3)) * wob * s
    m = cv2.remap(m.astype(np.float32), x + dx, y + dy, cv2.INTER_LINEAR); d = ndi.distance_transform_edt(m > .5) - ndi.distance_transform_edt(m <= .5); d = ndi.gaussian_filter(d, s * .008)
    d += s * (weight + .018 * swell * 10 * gn((h, w), s * .10, s * .10, seed + 4) * .35); o = np.clip(d / max(1., s * .006) + .5, 0, 1)
    if dry > 0:
        b = ndi.gaussian_filter(m, s * .03); gy, gx = np.gradient(b); J = [ndi.gaussian_filter(v, s * .05) for v in (gx * gx, gx * gy, gy * gy)]; th = .5 * np.arctan2(2 * J[1], J[0] - J[2]) + np.pi / 2
        c, q = np.cos(th), np.sin(th); n = gn((h, w), .9, .9, seed + 5); acc = np.zeros_like(n)
        for t in np.linspace(-s * .10, s * .10, 25): acc += cv2.remap(n, x + c.astype(np.float32) * np.float32(t), y + q.astype(np.float32) * np.float32(t), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        acc /= acc.std(); wear = gn((h, w), s * .22, s * .22, seed + 6); o = o * (1 - np.clip((acc * .8 + wear * .8 - 1.9 + dry * 1.4) * 2.5, 0, 1) * min(1., dry * 1.6))
    return o


def lettering(text, px, font=GOTHIC, vertical=True, gap=.96, seed=0, brush=True, **kw):
    """Column (or row) of brushed characters -> mask."""
    g = [glyph(c, px, font, vertical) if c != ' ' else np.zeros((int(px * .5),) * 2, np.float32) for c in text]; k = g[0].shape[0] if text[0] != ' ' else int(px * 1.12); st = int(px * gap); n = len(text)
    H, W = (st * (n - 1) + k, k) if vertical else (k, st * (n - 1) + k); a = np.zeros((H, W), np.float32)
    for i, m in enumerate(g):
        if text[i] == ' ': continue
        m = brushify(m, seed + 17 * i, **kw) if brush else m; o = i * st
        if vertical: a[o:o + m.shape[0], :m.shape[1]] = np.maximum(a[o:o + m.shape[0], :m.shape[1]], m[:max(0, H - o)])
        else: a[:m.shape[0], o:o + m.shape[1]] = np.maximum(a[:m.shape[0], o:o + m.shape[1]], m[:, :max(0, W - o)])
    return a


def put(canvas, mask, cx, cy, color, scale=1., rot=0., alpha=1.):
    """Composite a mask onto an RGB canvas, centred at (cx, cy) px."""
    import cv2
    h, w = mask.shape
    if scale != 1 or rot:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, scale); c, s = abs(M[0, 0]), abs(M[0, 1]); W, H = int(h * s + w * c) + 2, int(h * c + w * s) + 2; M[0, 2] += W / 2 - w / 2; M[1, 2] += H / 2 - h / 2
        mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR); h, w = mask.shape
    x0, y0 = int(cx - w / 2), int(cy - h / 2); X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(canvas.shape[1], x0 + w), min(canvas.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0: return canvas
    m = (mask[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] * alpha)[..., None]; canvas[Y0:Y1, X0:X1] = canvas[Y0:Y1, X0:X1] * (1 - m) + np.asarray(color, np.float32) * m; return canvas


def spiral_mon(px, turns=2.35, width=.105, ring=True, seed=5, brush=True):
    """The clan crest: a narutomaki slice (scalloped rim + spiral)."""
    from scipy import ndimage as ndi
    if px < 240: import cv2; return np.clip(cv2.resize(ndi.binary_dilation(spiral_mon(300, turns, width, ring, seed, brush) > .5, iterations=max(1, int(230 / px))).astype(np.float32), (px, px), interpolation=cv2.INTER_AREA), 0, 1)
    y, x = np.mgrid[0:px, 0:px].astype(np.float32); x = (x - px / 2) / (px * .47); y = (y - px / 2) / (px * .47); r = np.hypot(x, y); a = np.arctan2(y, x); m = np.zeros((px, px), np.float32); w = .055 + .02 * np.cos(a)
    for k in range(int(turns) + 2):
        t = a + 2 * np.pi * k; rr = .07 + .60 * t / (2 * np.pi * turns); ok = (t > -.6) & (t < 2 * np.pi * turns - .2); taper = np.clip((2 * np.pi * turns - .2 - t) * 1.2, 0, 1) ** .5; m = np.maximum(m, ok * np.clip((w * taper + .012 - np.abs(r - rr)) * px * .3, 0, 1))
    if ring: s = .90 + .045 * np.cos(a * 14); m = np.maximum(m, np.clip((.042 - np.abs(r - s)) * px * .3, 0, 1))
    return brushify(ndi.gaussian_filter(m, 1), seed, wob=.006, swell=.03) if brush else m


# ---- the counter ---------------------------------------------------------------------------------------------------------------
def tex_wood():
    from scipy import ndimage as ndi
    W, H = WOOD_W, WOOD_H; cm = WOOD_CM / W; sh = (H, W); y, x = np.mgrid[0:H, 0:W].astype(np.float32); X = x * cm - WOOD_CM / 2; Y = H * cm / 2 - y * cm

    def board(seed, yc, depth, slope, spacing, contrast=1.):
        wob = gn(sh, 520, 150, seed) * .9 + gn(sh, 170, 60, seed + 1) * .22 + gn(sh, 60, 18, seed + 2) * .05; d = depth + slope * X + gn(sh, 700, 500, seed + 3) * .7 + gn(sh, 160, 70, seed + 4) * .10
        r = np.sqrt((Y - yc + wob + .6 * np.sin(X * .045 + seed)) ** 2 + d ** 2); k = np.linspace(0, 90, 9000); g = ndi.gaussian_filter1d(np.random.default_rng(seed + 9).standard_normal(9000), 45); g /= g.std()
        q = np.cumsum((1 + .42 * np.clip(g, -1.6, 1.6)) / spacing) * (k[1] - k[0]); Q = np.interp(r, k, q); f = Q - np.floor(Q); yr = np.floor(Q); amp = .72 + .28 * np.sin(yr * 12.9898 + seed) * np.cos(yr * 4.1)
        dr = np.maximum(np.hypot(*np.gradient(Q)), 1e-4); aa = np.clip(dr * 1.2, .03, .3); early = np.exp(-(f / .22) ** 2) + np.exp(-((1 - f) / .05) ** 2) * .5; late = ss(.25, .95, f) ** 1.4 * (1 - ss(1 - aa, 1., f))
        fib = gn(sh, 120, .9, seed + 5) * .55 + gn(sh, 34, .75, seed + 6) * .45; por = gn(sh, 11, .55, seed + 7) + .25 * gn(sh, 40, 40, seed + 12); pores = ss(1.15, 2.2, por) * np.clip(early * 1.25, .08, 1)
        fig = gn(sh, 26, 90, seed + 8) * .6 + gn(sh, 90, 200, seed + 10) * .4; return .50 + contrast * (.30 * amp * late - .10 * early * amp) + .055 * fib + .03 * fig, pores, late * amp, fib, fig

    A, B = board(11, -8.5, 2.2, .055, .34), board(47, -14.0, 9.0, .02, .30, .8); seam = SEAM_Y + .03 * np.sin(X * .3); b = Y > seam; v, pores, late, fib, fig = [np.where(b, q, p) for p, q in zip(A, B)]; v = np.where(b, v + .05, v)
    stops = np.array([0, .34, .50, .66, .82, 1.0]); cols = np.array([[182, 121, 70], [160, 100, 55], [128, 75, 41], [92, 51, 29], [62, 34, 21], [41, 23, 15]]) / 255.
    big = gn(sh, 420, 170, 91) * .5 + gn(sh, 120, 60, 92) * .3; ht = .5 + .16 * late + .03 * fib - .5 * pores; rgh = .10 + .035 * late

    # butterfly key across the joint: paler wood, its own grain
    kx, ky = 25.5, SEAM_Y; u, w = X - kx, Y - ky; hw = .95 + .62 * np.abs(w) / 2.7; key = ss(.06, -.06, np.maximum(np.abs(u) - hw, np.abs(w) - 2.7)); gap = np.exp(-((np.maximum(np.abs(u) - hw, np.abs(w) - 2.7)) / .06) ** 2)
    kg = .30 + .10 * np.sin((u + .15 * gn(sh, 20, 200, 77)) * 19) + .05 * gn(sh, .8, 60, 78); v = v * (1 - key) + kg * key; ht = ht * (1 - key) + (.58 + .05 * kg) * key; pores = pores * (1 - key)
    sg = np.exp(-((Y - seam) / .055) ** 2) * (1 - key); dirt = np.exp(-np.abs(Y - seam) / .5) * .30 * (1 - key)

    # age: darker with oil towards the kitchen and in patches, polished pale where forearms rest
    age = .045 * big + .05 * ss(6, 28, Y) - .05 * ss(-12, -26, Y) + .10 * dirt; v = np.clip(v + age, 0, 1); col = np.stack([np.interp(v, stops, cols[:, i]) for i in range(3)], -1)
    red = ss(-1.6, 1.6, gn(sh, 300, 60, 95))[..., None]; col = col * (np.array([1.02, .96, .94]) * (1 - red) + np.array([1.12, .90, .80]) * red) * (1 - .5 * pores)[..., None] * (1 - .75 * np.maximum(sg, gap * .8))[..., None]; ht -= .5 * np.maximum(sg, gap)

    # rings left by thousands of cups and bowls
    rng = np.random.default_rng(23); stain = np.zeros(sh, np.float32); dull = np.zeros(sh, np.float32)
    rings = [(-21.5, 6.5, 3.5, .9), (-23.6, 4.7, 3.5, .5), (19.5, -7.5, 3.3, .8), (15.8, -12.8, 4.9, .55), (-17.0, -15.5, 4.9, .7), (-14.0, -18.0, 4.9, .35), (28, 6, 3.6, .75), (33.5, -14, 3.3, .6), (-34, -10, 3.7, .7), (-31.5, 14, 4.9, .6), (12.6, -21.5, 3.3, .6), (37, 13, 3.6, .5), (3.5, 23.2, 4.9, .5), (-8.5, 21.0, 3.5, .55), (-39, 3, 3.3, .5), (6, -24, 3.6, .4)]
    for i, (cx, cy, r, s) in enumerate(rings):
        d = np.hypot(X - cx, Y - cy); a = np.arctan2(Y - cy, X - cx); q = .55 + .45 * np.sin(a * 1.0 + i * 2.1) * np.cos(a * 2.0 + i); w_ = .10 + .05 * np.sin(a * 3 + i); rr = r * (1 + .006 * np.sin(5 * a + i))
        stain += s * q * (np.exp(-((d - rr) / w_) ** 2) * .85 + .16 * (d < rr) + np.exp(-((d - rr * .965) / .05) ** 2) * .3); dull += s * q * (np.exp(-((d - rr) / (w_ * 1.8)) ** 2) * .8 + .15 * (d < rr))
    for _ in range(90):                                           # splashes: soy, broth, tea
        cx, cy = rng.uniform(-43, 43), rng.uniform(-27, 27); r = rng.lognormal(-1.75, .55); d = np.hypot(X - cx, (Y - cy) * rng.uniform(.8, 1.25)); k = rng.uniform(.25, .9); stain += k * (.45 * ss(r, r * .8, d) + .6 * np.exp(-((d - r) / .035) ** 2)); dull += .5 * k * ss(r, r * .7, d)
    stain *= .75 + .25 * gn(sh, 6, 5, 31); col *= (1 - np.clip(stain * 1.35, 0, 1.4)[..., None] * np.array([.44, .50, .52]))

    # scratches, dents and the arcs of ten thousand wipes
    import cv2
    scr = np.zeros(sh, np.float32); dent = np.zeros(sh, np.float32)
    for _ in range(620):
        cx, cy = rng.uniform(0, W), rng.uniform(0, H); a = rng.normal(0, .55); L = rng.lognormal(3.9, .8); bend = rng.normal(0, .12) * L; t = np.linspace(-.5, .5, 14); px = np.stack([cx + np.cos(a) * L * t - np.sin(a) * bend * (t * t - .25), cy + np.sin(a) * L * t + np.cos(a) * bend * (t * t - .25)], 1)
        tmp = (px * 16).astype(np.int32).reshape(-1, 1, 2); cv2.polylines(scr, [tmp], False, float(rng.uniform(.15, .8)), 1, cv2.LINE_AA, 4)
    for _ in range(70): cx, cy, r = rng.uniform(-43, 43), rng.uniform(-27, 27), rng.uniform(.08, .3); dent += rng.uniform(.3, 1) * np.exp(-(((X - cx) / r) ** 2 + ((Y - cy) / (r * rng.uniform(.4, 1))) ** 2))
    scr = ndi.gaussian_filter(scr, .55); wipe = np.zeros(sh, np.float32)
    for i in range(11):
        cx, cy, R, wd = rng.uniform(-50, 50), rng.uniform(-75, -35), rng.uniform(28, 72), rng.uniform(3, 7); d = np.hypot(X - cx, Y - cy) - R; streak = np.interp(d, np.linspace(-9, 9, 700), ndi.gaussian_filter1d(rng.standard_normal(700), 1.6) * 1.9); wipe += np.exp(-(d / wd) ** 2) * (streak * .5 + .25) * (.6 + .4 * gn(sh, 200, 200, 200 + i))
    bow = np.exp(-(np.hypot(X, Y) / 9.) ** 4); smud = ss(.2, 1.8, gn(sh, 60, 45, 61)) * .5 + ss(.6, 2., gn(sh, 18, 15, 62)) * .35
    rough = np.clip(rgh * .55 + .045 + .055 * np.clip(wipe, -.7, 2.) + .10 * smud + .20 * np.clip(dull, 0, 1.2) + .30 * scr + .10 * pores + .05 * ss(-14, -27, Y) + .06 * bow, .03, .6)
    col *= (1 + .10 * scr[..., None]); ht = ht - .20 * scr - .12 * dent + .06 * np.clip(dull, 0, 1); save('wood_col', col); save('wood_dat', np.stack([rough, np.clip(ht, 0, 1), np.clip(stain, 0, 1)], -1))

    n = 1024; s2 = (n, n); f = gn(s2, 90, 1.1, 301, True) * .5 + gn(s2, 30, .8, 302, True) * .4; p = ss(1.5, 2.6, gn(s2, 22, 1.5, 303, True) + .3 * gn(s2, 60, 60, 304, True)); g = np.clip(.62 + .085 * f + .03 * gn(s2, 2, 1, 305, True) - .42 * p, 0, 1); save('wood_fine', g)


# ---- paper lanterns --------------------------------------------------------------------------------------------------------------
def tex_lanterns():
    W, H = 2048, 1024; sh = (H, W); y, x = np.mgrid[0:H, 0:W].astype(np.float32); u, v = x / W, 1 - y / H            # v: 0 bottom .. 1 top
    fib = gn(sh, 26, 1.2, 401) * .4 + gn(sh, 1.2, 22, 402) * .3 + gn(sh, 60, 50, 403) * .5; blot = gn(sh, 160, 110, 404); gore = np.abs(((u * 8) % 1) - .5) * 2; seam = ss(.955, .975, gore)
    c = np.ones((H, W, 3), np.float32) * np.array([.93, .155, .075]); c *= (1 + .055 * fib + .05 * blot)[..., None]; c *= (1 - .22 * seam)[..., None]; edge = ss(.05, 0, v) + ss(.95, 1, v); c *= (1 - .5 * edge)[..., None]
    ink = np.zeros(sh, np.float32); m = lettering('ラーメン', 236, GOTHIC, True, .985, seed=3, wob=.020, swell=.16, dry=.30, weight=.012); m = np.pad(m, 4)
    import cv2
    m = cv2.resize(m, (int(m.shape[1] * 1.72), int(m.shape[0] * .985)), interpolation=cv2.INTER_AREA); h, w = m.shape; h0 = (H - h) // 2
    for cx in (W // 4, 3 * W // 4): ink[max(0, h0):max(0, h0) + min(h, H), cx - w // 2:cx - w // 2 + w] = np.maximum(ink[max(0, h0):max(0, h0) + min(h, H), cx - w // 2:cx - w // 2 + w], m[max(0, -h0):max(0, -h0) + H])
    c = c * (1 - .94 * ink[..., None]) + np.array([.10, .012, .006]) * .5 * ink[..., None]
    for z0, z1, k in ((.035, .052, 1), (.948, .965, 1)): b = ((v > z0) & (v < z1)); c[b] = c[b] * .15
    save('lantern_red', c)
    W, H = 1024, 512; sh = (H, W); y, x = np.mgrid[0:H, 0:W].astype(np.float32); u, v = x / W, 1 - y / H; fib = gn(sh, 14, 1., 411) * .4 + gn(sh, 1., 12, 412) * .3 + gn(sh, 40, 30, 413) * .5; seam = ss(.94, .97, np.abs(((u * 6) % 1) - .5) * 2)
    c = np.ones((H, W, 3), np.float32) * np.array([.97, .80, .50]); c *= (1 + .05 * fib)[..., None]; c *= (1 - .15 * seam)[..., None]; mon = spiral_mon(250)
    for cx in (W // 4, 3 * W // 4): c = put(c, cv2.resize(mon, (330, 262)), cx, H // 2, (.72, .05, .03), alpha=.95)
    b = (v < .07) | (v > .93); c[b] = c[b] * np.array([.75, .08, .05]); save('lantern_cream', c)


# ---- printed matter: one atlas ---------------------------------------------------------------------------------------------------
def paper(h, w, seed, tone=(.93, .87, .72), age=1.):
    e = np.minimum(np.minimum(np.arange(w), np.arange(w)[::-1])[None], np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]).astype(np.float32); c = np.ones((h, w, 3), np.float32) * np.array(tone, np.float32); s = min(h, w)
    n = gn((h, w), s * .3, s * .3, seed) * .5 + gn((h, w), s * .06, s * .06, seed + 1) * .3 + gn((h, w), 1.2, 1.2, seed + 2) * .25; c *= (1 + .035 * age * n)[..., None]; c *= (1 - np.array([.10, .18, .30]) * age * np.exp(-e / (s * .07))[..., None]); o = ss(1.5, 2.4, gn((h, w), s * .09, s * .09, seed + 3))[..., None]; return c * (1 - o * np.array([.06, .12, .22]) * age)


INK, SUMI_RED = (.07, .05, .045), (.70, .07, .04)
MENU = [('醤油ラーメン', '八百円'), ('味噌ラーメン', '九百円'), ('塩ラーメン', '八百円'), ('チャーシュー麺', '千百円'), ('焼き餃子', '四百円'), ('半チャーハン', '三百円'), ('味付玉子', '百円'), ('替え玉', '百円'), ('生ビール', '五百円'), ('冷酒', '六百円'), ('つけ麺', '九百円'), ('杏仁豆腐', '三百円')]


def tex_atlas():
    S = 2048; at = np.ones((S, S, 3), np.float32) * .8; rects = {}; cur = [0, 0, 0]

    def add(name, im, pad=6):
        h, w = im.shape[:2]
        if cur[0] + w + pad > S: cur[0] = 0; cur[1] += cur[2] + pad; cur[2] = 0
        x0, y0 = cur[0], cur[1]; assert y0 + h <= S, ('atlas full', name, y0 + h); at[y0:y0 + h, x0:x0 + w] = im; cur[0] += w + pad; cur[2] = max(cur[2], h); rects[name] = ((x0 + 1.5) / S, 1 - (y0 + h - 1.5) / S, (x0 + w - 1.5) / S, 1 - (y0 + 1.5) / S)     # u0 v0 u1 v1

    tones = [(.95, .90, .76), (.96, .93, .84), (.95, .80, .46), (.94, .88, .74), (.93, .66, .60), (.96, .92, .80)]
    for i, (t, p) in enumerate(MENU):
        w, h = 132, 520; c = paper(h, w, 500 + 7 * i, tones[i % 6]); n = len(t); px = min(78, int((h - 60 - len(p) * 40) / (n * .93 + .1)))
        ink = INK if i % 4 != 2 else SUMI_RED; put(c, lettering(t, px, MINCHO if i % 3 else GOTHIC, True, .93, seed=40 * i, wob=.022, swell=.16, weight=.020 if i % 3 else 0), w / 2, 26 + (n * px * .93 + px * .1) / 2, ink); put(c, lettering(p, 38, MINCHO, True, .95, seed=40 * i + 5, wob=.02, swell=.14, weight=.02), w / 2, h - 22 - len(p) * 18, SUMI_RED)
        add(f'strip{i}', c)
    for i, t in enumerate(['中', '華', '*', 'そ', 'ば']):                 # noren: indigo-dyed hemp, resist-dyed characters
        w, h = 330, 370; r = gn((h, w), 1.1, 1.1, 700 + i) * .5 + gn((h, w), 60, 5, 710 + i) * .3 + gn((h, w), 5, 60, 720 + i) * .3; c = np.ones((h, w, 3), np.float32) * np.array([.085, .125, .30]); c *= (1 + .10 * r + .10 * gn((h, w), 90, 90, 730 + i))[..., None]
        m = spiral_mon(270, seed=9) if t == '*' else brushify(glyph(t, 230, MINCHO), 60 + i, wob=.018, swell=.14, weight=.022, dry=.12); put(c, m, w / 2, h / 2 + 6, (.90, .88, .80), alpha=.95); add(f'noren{i}', c)
    labels = [('大吟醸', (.95, .93, .86), INK), ('純米酒', (.88, .83, .68), INK), ('芋焼酎', (.10, .09, .09), (.93, .80, .45)), ('麦', (.93, .74, .30), INK), ('梅酒', (.93, .55, .42), SUMI_RED), ('泡盛', (.75, .10, .06), (.96, .90, .75)), ('鬼ころし', (.95, .93, .88), SUMI_RED), ('蛙正宗', (.90, .89, .80), (.05, .20, .10))]
    for i, (t, bg, ink) in enumerate(labels):
        w, h = 200, 260; c = paper(h, w, 800 + 5 * i, bg, .7); px = min(120, int(215 / len(t))); put(c, lettering(t, px, MINCHO, True, .92, seed=90 * i, wob=.02, swell=.15, weight=.028), w * .5, h * .47, ink); c[8:11, 8:-8] = ink; c[-11:-8, 8:-8] = ink; c[8:-8, 8:11] = ink; c[8:-8, -11:-8] = ink; c[h - 44:h - 18, w - 44:w - 18] = SUMI_RED; add(f'label{i}', c)
    CR, GD = (.80, .70, .50), (.70, .46, .16); c = np.ones((700, 500, 3), np.float32) * np.array([.030, .040, .085]) * (1 + .14 * gn((700, 500), 1.1, 1.1, 900) + .10 * gn((700, 500), 60, 60, 901))[..., None]; put(c, lettering('お品書き', 74, MINCHO, True, .95, seed=7, weight=.022), 425, 200, CR); put(c, spiral_mon(84), 425, 430, (.66, .09, .05)); c[24:27, 24:-24] = GD; c[-27:-24, 24:-24] = GD; c[24:-24, 24:27] = GD; c[24:-24, -27:-24] = GD
    for i, (t, p) in enumerate(MENU[:8]): px = min(33, int(330 / len(t))); m = lettering(t, px, MINCHO, True, .97, seed=300 + i, wob=.012, weight=.012); put(c, m, 352 - i * 42, 60 + m.shape[0] / 2, CR); m = lettering(p, 30, MINCHO, True, .97, seed=350 + i, wob=.012, weight=.012); put(c, m, 352 - i * 42, 650 - m.shape[0] / 2, GD)
    add('menu', c)
    c = np.ones((300, 300, 3), np.float32); put(c, spiral_mon(170), 150, 105, (.05, .03, .02)); put(c, lettering('蛙屋', 84, MINCHO, False, .96, seed=4, weight=.02), 150, 236, (.05, .03, .02)); add('brand', c)
    c = paper(230, 200, 930, (.95, .92, .84), .6); put(c, lettering('醤油', 98, MINCHO, True, .92, seed=2, weight=.028), 100, 112, (.55, .04, .03)); add('soy', c)
    c = np.ones((260, 620, 3), np.float32) * np.array([.66, .05, .03]); c[:34] = c[-34:] = np.array([.05, .04, .04]); c[34:40] = c[-40:-34] = np.array([.88, .66, .25])
    for cx in (155, 465): put(c, lettering('胡椒', 92, MINCHO, True, .92, seed=cx, weight=.03), cx, 130, (.96, .88, .70)); put(c, spiral_mon(60), cx + 95, 130, (.90, .70, .30))
    add('pepper', c)
    h, w = 436, 330; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); c = np.ones((h, w, 3), np.float32) * np.array([.86, .76, .55]); c *= (1 - .30 * ss(.2, 1., yy / h))[..., None]; r = np.hypot(xx - w * .5, yy - h * .38); c = np.where((r < 104)[..., None], np.array([.72, .07, .035]), c)      # festival poster: sun, waves, a frog leaping over them
    for q in range(7):
        y0 = h * .62 + q * 26
        for j in range(-1, 7): d = np.hypot(xx - (j * 58 + (q % 2) * 29), yy - y0 - 24); ring = (d < 33) & (yy < y0 + 26); c = np.where(ring[..., None], np.where((((d / 6.6) % 1) < .34)[..., None], np.array([.84, .80, .68]), np.array([.05, .10, .26])), c)
    frog = np.zeros((h, w), np.float32)
    for ex, ey, a, b, t in ((165, 150, 40, 24, -.3), (134, 128, 13, 13, 0), (150, 122, 13, 13, 0), (208, 176, 30, 10, .5), (240, 206, 26, 7, 1.0), (118, 176, 24, 7, -.9), (186, 116, 34, 5, -.9)): u, v = (xx - ex) * math.cos(t) + (yy - ey) * math.sin(t), -(xx - ex) * math.sin(t) + (yy - ey) * math.cos(t); frog = np.maximum(frog, ((u / a) ** 2 + (v / b) ** 2 < 1).astype(np.float32))
    put(c, brushify(frog, 77, wob=.01, swell=.05), w / 2, h / 2, (.05, .13, .05)); put(c, lettering('蛙祭', 62, MINCHO, True, .95, seed=71, weight=.03), 292, 84, INK); c *= (1 + .05 * gn((h, w), 1.2, 1.2, 955))[..., None]; add('poster', c)
    c = paper(170, 290, 940, (.93, .90, .82), .5); put(c, lettering('食券', 26, GOTHIC, False, 1, brush=False), 58, 28, INK); put(c, lettering('ラーメン', 50, GOTHIC, False, .96, brush=False), 145, 84, INK); put(c, lettering('850円', 30, GOTHIC, False, .62, brush=False), 215, 140, INK); put(c, lettering('No.0317', 17, GOTHIC, False, .6, brush=False), 70, 142, INK); add('ticket', c)
    c = np.ones((190, 620, 3), np.float32) * np.array([.20, .11, .055]); c *= (1 + .10 * gn((190, 620), 70, 1.4, 950) + .08 * gn((190, 620), 200, 8, 951))[..., None]; put(c, lettering('蛙屋', 128, MINCHO, False, 1.25, seed=12, weight=.03, dry=.2), 330, 95, (.92, .74, .34)); put(c, spiral_mon(110), 90, 95, (.85, .16, .08)); add('sign', c)
    m = np.zeros((64, 128), np.float32)                                    # raimon key-fret for the stacked bowls
    for x0, f in ((0, 1), (64, -1)):
        t = np.zeros((64, 64), np.float32); t[6:12, 4:60] = 1; t[6:56, 54:60] = 1; t[50:56, 14:60] = 1; t[20:56, 14:20] = 1; t[20:26, 14:46] = 1; t[20:42, 40:46] = 1; t[36:42, 27:46] = 1; m[:, x0:x0 + 64] = t[:, ::f]
    save('raimon', m); save('atlas', at); json.dump(rects, open(os.path.join(TEX, 'atlas.json'), 'w')); print('atlas used', (cur[1] + cur[2]) / S)


# ---- outside the window ------------------------------------------------------------------------------------------------------------
CITY = dict(w=2048, h=872, x0=-540., x1=540., z0=-120., z1=340.)          # cm on a virtual plane across the street


def tex_city():
    import cv2
    from scipy import ndimage as ndi
    W, H = CITY['w'], CITY['h']; k = W / (CITY['x1'] - CITY['x0']); px = lambda x: (x - CITY['x0']) * k; pz = lambda z: (CITY['z1'] - z) * k; sh = (H, W); rng = np.random.default_rng(66)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32); Z = CITY['z1'] - y / k; img = np.zeros((H, W, 3), np.float32)
    skyline = np.full(W, -60., np.float32); img += np.array([.010, .016, .030]) * (1 + .5 * ss(100, 340, Z))[..., None]                                    # wet night air
    for i in range(16):                                                    # facades: slightly different darks, a few sleepy windows
        a = -560 + i * 72 + rng.uniform(-14, 14); w = rng.uniform(56, 92); top = rng.uniform(150, 330) if i not in (6, 7) else 172. + 14 * (i - 6); c0, c1 = int(max(0, px(a))), int(max(0, min(W, px(a + w)))); skyline[c0:c1] = np.maximum(skyline[c0:c1], top); s = (slice(int(max(0, pz(top))), H), slice(int(max(0, px(a))), int(max(0, min(W, px(a + w)))))); img[s] *= rng.uniform(.35, .85)
        for _ in range(rng.integers(1, 5)):
            wx, wz = a + rng.uniform(6, max(8, w - 18)), rng.uniform(20, max(30, top - 25)); c = np.array([(1, .62, .28), (1, .75, .45), (.45, .75, .8), (.9, .5, .3)][rng.integers(4)]) * rng.uniform(.03, .16); cv2.rectangle(img, (int(px(wx)), int(pz(wz + rng.uniform(10, 20)))), (int(px(wx + rng.uniform(8, 16))), int(pz(wz))), c.tolist(), -1)
    glow = np.zeros_like(img); core = np.zeros_like(img)

    # the street is seen from inside, where +x of the picture is screen LEFT: only the glyphs are painted mirrored, each sign keeps its place
    def neon(text, cx, cz, size, color, vertical=True, box=None, font=GOTHIC, power=1., fill=.25, seed=0):
        p = int(size * k * 1.0); m = lettering(text, max(24, p), font, vertical, 1.02, brush=False)[:, ::-1]; m = np.pad(m, 6); d = ndi.distance_transform_edt(m > .5); t = max(1.2, p * .030); tube = np.exp(-((d - t * 1.7) / t) ** 2) * (d > 0); f = m * fill
        a = np.clip(tube + f, 0, 1); h, w = a.shape; x0, y0 = int(px(cx) - w / 2), int(pz(cz) - h / 2); X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if X1 > X0 and Y1 > Y0: core[Y0:Y1, X0:X1] += a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * np.array(color, np.float32) * power
        if box: bw, bh, bc = box; q = np.zeros(sh, np.float32); cv2.rectangle(q, (int(px(cx - bw / 2)), int(pz(cz + bh / 2))), (int(px(cx + bw / 2)), int(pz(cz - bh / 2))), 1., max(2, int(1.4 * k)), cv2.LINE_AA); core[:] += q[..., None] * np.array(bc, np.float32) * power
    TEAL, MAG, YEL, RED, BLU = (.05, .85, .80), (1., .06, .42), (1., .62, .08), (1., .10, .04), (.12, .35, 1.)
    neon('居酒屋', -178, 178, 50, TEAL, box=(66, 186, TEAL), power=1.0); neon('カラオケ', 196, 196, 46, MAG, box=(60, 214, (1., .15, .5)), power=1.0); neon('酒', 44, 128, 40, YEL, power=.9, box=(56, 56, RED)); neon('ホテル', -372, 236, 40, MAG, power=.7); neon('スナック蛍', 372, 150, 34, TEAL, power=.7); neon('薬', -40, 262, 44, BLU, power=.5, box=(60, 60, BLU))
    neon('BAR', 300, 60, 34, YEL, False, power=.6); neon('営業中', -300, 66, 26, RED, False, power=.8); neon('寿司', 450, 250, 48, BLU, power=.6); neon('焼鳥', -470, 120, 42, RED, power=.8)
    for i in range(9): cx = -120 + i * 17.; z = 72 - 6 * math.sin(i / 8 * math.pi); cv2.circle(core, (int(px(cx)), int(pz(z))), int(4.2 * k), (1.0, .22, .05), -1, cv2.LINE_AA)       # a neighbour's lanterns
    cv2.rectangle(core, (int(px(108)), int(pz(52))), (int(px(140)), int(pz(-22))), (.16, .26, .34), -1); cv2.rectangle(core, (int(px(111)), int(pz(12))), (int(px(137)), int(pz(-19))), (.10, .16, .30), -1)                       # vending machine
    for _ in range(26): cv2.circle(core, (int(px(rng.uniform(-520, 520))), int(pz(rng.uniform(-10, 300)))), int(rng.uniform(.8, 2.0) * k), (np.array([(1, .7, .35), (1, .3, .12), (.5, .8, 1), (.2, .9, .7)][rng.integers(4)]) * rng.uniform(.4, 1.)).tolist(), -1, cv2.LINE_AA)
    sky = np.clip((Z - skyline[None]) * 1.2 + .5, 0, 1) * np.clip(.62 + .20 * gn((H, W), 150, 60, 91) + .10 * gn((H, W), 40, 18, 92), .15, 1.) * (.55 + .45 * ss(120, 330, Z)); bolt = np.zeros(sh, np.float32)     # what lightning shows
    for ax in range(20, W, 190): u = int(ax + rng.uniform(-50, 50)); cv2.line(sky, (u, int(pz(skyline[min(W - 1, max(0, u))]))), (u, int(pz(skyline[min(W - 1, max(0, u))] + rng.uniform(10, 24)))), 0., 2)
    def strike(P, w, depth):
        P = np.array(P, float)
        for _ in range(6): M = (P[:-1] + P[1:]) / 2 + rng.normal(0, .085, (len(P) - 1, 2)) * np.linalg.norm(P[1:] - P[:-1], axis=1)[:, None]; Q = np.empty((2 * len(P) - 1, 2)); Q[0::2] = P; Q[1::2] = M; P = Q
        for q, (a_, b_) in enumerate(zip(P[:-1], P[1:])): cv2.line(bolt, (int(px(a_[0]) * 16), int(pz(a_[1]) * 16)), (int(px(b_[0]) * 16), int(pz(b_[1]) * 16)), float(w), max(1, int(round(w * 3 * (1 - .6 * q / len(P))))), cv2.LINE_AA, 4)
        for _ in range(depth * 2): i = rng.integers(len(P) // 6, len(P) - 8); d = P[-1] - P[0]; a_ = rng.choice([-1, 1]) * rng.uniform(.45, .95); d = np.array([d[0] * math.cos(a_) - d[1] * math.sin(a_), d[0] * math.sin(a_) + d[1] * math.cos(a_)]) * rng.uniform(.22, .42); strike([P[i], P[i] + d], w * .5, depth - 1)
    strike([(-88, 350), (-60, 275), (-78, 215), (-62, 150)], 1., 2); bolt = np.clip(bolt, 0, 1); bolt = np.clip(bolt + ndi.gaussian_filter(bolt, 5) * .9 + ndi.gaussian_filter(bolt, 26) * 1.4, 0, 1) * np.clip((Z - skyline[None]) * .5 + .5, 0, 1); save('city_sky', np.stack([sky, bolt, bolt * 0], -1))
    street = -58                                                            # wet asphalt mirrors everything below this line
    for s, g in ((3, .50), (10, .42), (34, .42), (90, .34)): glow += ndi.gaussian_filter(core, (s, s, 0)) * g * (1 if s < 30 else 1.6)
    img = img + core * .9 + glow; ys = int(pz(street)); refl = ndi.gaussian_filter(img[max(0, 2 * ys - H):ys][::-1], (26, 5, 0)) * .8; n = H - ys; rip = (1 + .35 * gn((n, W), 60, 2.2, 88))[..., None]; img[ys:] = refl[:n] * rip * .8 + .002
    rain = np.zeros(sh, np.float32)
    for _ in range(1500): rx, ry, L = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(16, 60); cv2.line(rain, (int(rx), int(ry)), (int(rx - L * .10), int(ry + L)), float(rng.uniform(.2, 1)), 1, cv2.LINE_AA)
    img += rain[..., None] * (ndi.gaussian_filter(img, (30, 30, 0)) * .55 + .003); save('city', srgb(img / 1.25)); b = ndi.gaussian_filter(img, (17, 13, 0)) * .55 + ndi.gaussian_filter(img, (52, 40, 0)) * .45; save('city_blur', srgb(cv2.resize(b, (W // 4, H // 4), interpolation=cv2.INTER_AREA) / 1.25))


def tex_rain():
    """drops: tile of beads (24 cm).  rivulets: 16 columns x 2.5 cm (40 cm) by 80 cm, one runner or two per column.  RG = refraction offset, B = coverage."""
    rng = np.random.default_rng(12); n = 1024; cm = 24 / n; h = np.zeros((n, n), np.float32)

    def bead(h, cx, cy, r, ky=1.12, wrapx=True):
        N0, N1 = h.shape; R = int(r * 1.5) + 2; yy, xx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32); d2 = (xx / r) ** 2 + ((yy / ky - .10 * np.abs(xx) ** 1.0 * .3) / r) ** 2; z = np.sqrt(np.clip(1 - d2, 0, 1)) * r; iy, ix = (int(cy) + np.arange(-R, R + 1)) % N0, (int(cx) + np.arange(-R, R + 1)) % N1; s = np.ix_(iy, ix); h[s] = np.maximum(h[s], z)
    for _ in range(2600): bead(h, rng.uniform(0, n), rng.uniform(0, n), float(np.clip(rng.lognormal(.75, .55), 1.0, 11)))
    for _ in range(60): bead(h, rng.uniform(0, n), rng.uniform(0, n), rng.uniform(9, 15), 1.25)
    from scipy import ndimage as ndi
    def pack(h, amp): h = ndi.gaussian_filter(h, .7, mode='wrap'); gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2; gy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) / 2; return np.stack([np.clip(.5 + gx * amp, 0, 1), np.clip(.5 + gy * amp, 0, 1), np.clip(h * 1.2, 0, 1)], -1)
    save('drops', pack(h, .30)); W, H = 1024, 2048; h = np.zeros((H, W), np.float32); pc = W / 40
    for c in range(16):
        x0 = (c + .5) * 2.5 * pc; k = 1 + (c % 3 == 0); ys = (rng.uniform(0, H) + np.arange(k) * H / k + rng.uniform(-100, 100, k)) % H
        for y0 in ys:
            r = rng.uniform(.26, .46) * pc; L = int(rng.uniform(16, 46) * H / 80 * (1 if k == 1 else .6))
            for j in range(0, L, 2):                                          # trail above the head, thinning, with breaks
                t = j / L; yy = (y0 - r - j) % H; ww = r * (.42 - .30 * t) * (.85 + .15 * math.sin(j * .11 + c))
                if (j // 31) % 5 == 4 and t > .35: continue
                bead(h, x0 + .10 * pc * math.sin(j * .02 + c), yy, max(1.1, ww), 1.4)
            for _ in range(int(L / 26)): bead(h, x0 + rng.normal(0, .35) * pc, (y0 - rng.uniform(.1, 1) * L) % H, rng.uniform(1.2, 3.6))
            bead(h, x0, y0, r, 1.35); bead(h, x0, (y0 - r * .5) % H, r * .8, 1.3)
    save('rivulets', pack(h, .26))


def paint(force=True):
    import time
    for fn in (tex_wood, tex_lanterns, tex_atlas, tex_city, tex_rain): t = time.time(); fn(); print(f'[paint] {fn.__name__} {time.time()-t:.1f}s', flush=True)


if bpy is None and __name__ == '__main__': a = sys.argv[1:]; [globals()['tex_' + n]() for n in a] if a else paint(); sys.exit(0)

# ======================================================================================================================
# 2.  THE SET (runs in Blender)
# ======================================================================================================================
if bpy is not None:
    from mathutils import Matrix
    from kaeru import core as C, anim as A

# Scene properties that drive the set's shaders (class Stage animates them): time in seconds, practicals, window, flash...
CTL = dict(st_time=0., st_kitchen=1., st_lantern=1., st_window=1., st_flash=0., st_moon=1., st_rain=1., st_haze=1.)


def ctl(m, name): return m.node('Attribute', dict(attribute_type='VIEW_LAYER', attribute_name=name))['Fac']


def img(name, colorspace='sRGB'):
    im = bpy.data.images.get(name + '.png') or bpy.data.images.load(os.path.join(TEX, name + '.png')); im.colorspace_settings.name = colorspace; return im


def tex(m, name, vec, cs='sRGB', ext='REPEAT', interp='Linear'): return m.node('TexImage', dict(image=img(name, cs), extension=ext, interpolation=interp), Vector=vec)
def xyz(m, v): n = m.node('SeparateXYZ', Vector=v); return n['X'], n['Y'], n['Z']
def vec(m, x=0., y=0., z=0.): return m.node('CombineXYZ', X=x, Y=y, Z=z)['Vector']


def flick(m, amount=.10, rate=3., phase=None):
    """Per-object flame flicker, 1 +- amount."""
    ph = m.math('MULTIPLY', m.node('ObjectInfo')['Random'] if phase is None else phase, 91.)
    n = m.node('TexNoise', dict(noise_dimensions='1D'), W=m.math('MULTIPLY_ADD', ctl(m, 'st_time'), rate, ph), Scale=1., Detail=2., Roughness=.6)['Fac']; return m.math('MULTIPLY_ADD', m.math('SUBTRACT', n, .5), amount * 3.2, 1.)


def no_nee(m): m.mat.cycles.emission_sampling = 'NONE'; return m.mat


# ---- materials ----------------------------------------------------------------------------------------------------------------------
def counter_mat(name='st_counter', wet=False):
    m = Mat_(name); P = m.node('NewGeometry')['Position']; x, y, z = xyz(m, P); uv = vec(m, m.math('MULTIPLY_ADD', x, 1 / 88., .5), m.math('MULTIPLY_ADD', y, 1 / 56., .5))
    col = tex(m, 'wood_col', uv, ext='MIRROR')['Color']; dat = m.node('SeparateColor', Color=tex(m, 'wood_dat', uv, 'Non-Color', 'MIRROR')['Color']); fine = tex(m, 'wood_fine', vec(m, m.math('MULTIPLY', x, 1 / 12.), m.math('MULTIPLY', y, 1 / 12.)), 'Non-Color')['Color']; fv = m.node('RGBToBW', Color=fine)['Val']
    k = m.math('MULTIPLY_ADD', fv, 1.9, -.17); col = m.mix(1., col, m.node('CombineColor', Red=k, Green=k, Blue=k)['Color'], 'MULTIPLY')
    if wet: m.bsdf(**{'Base Color': m.mix(1., col, (.60, .56, .52), 'MULTIPLY'), 'Roughness': .3, 'Coat Weight': 1., 'Coat Roughness': .012, 'Coat IOR': 1.4}); return m.mat
    h = m.math('ADD', dat['Green'], m.math('MULTIPLY', fv, .35)); nb = m.bump(h, .45, .035)
    big = m.node('TexNoise', Vector=P, Scale=.16, Detail=1.5, Roughness=.45)['Fac']; mid = m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (.35, 1.2, 1.)), Scale=1.3, Detail=2., Roughness=.5)['Fac']
    und = m.math('ADD', m.math('MULTIPLY', big, 1.0), m.math('ADD', m.math('MULTIPLY', mid, .055), m.math('MULTIPLY', dat['Green'], .012))); nc = m.bump(und, 1., .11)
    m.bsdf(**{'Base Color': col, 'Roughness': m.math('MULTIPLY_ADD', dat['Red'], .7, .30), 'Specular IOR Level': .35, 'Normal': nb, 'Coat Weight': 1., 'Coat Roughness': m.math('MULTIPLY_ADD', dat['Red'], .55, .0), 'Coat IOR': 1.60, 'Coat Normal': nc, 'Coat Tint': (1., .94, .84)}); return m.mat


def Mat_(name): return C.Mat(name)


def lantern_mat(name, texture, H, ribs, prop='st_lantern', hot=(1., .17, .018), base=.60, hotk=.95, text=True):
    """Glowing paper: darker hoops, a hot spot where the bulb hangs, limb darkening. Object space: z along the axis, height H."""
    m = Mat_(name); x, y, z = xyz(m, m.coord('Object')); v = m.math('MULTIPLY_ADD', z, 1 / H, .5); u = m.math('MULTIPLY_ADD', m.math('ARCTAN2', y, x), 1 / (2 * math.pi), .5)
    T = tex(m, texture, vec(m, u, v))['Color'] if texture else m.node('RGB')['Color']
    p = m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', m.math('MULTIPLY', v, ribs)), .5)); hoop = m.maprange(p, .40, .485, 1., .50, True)
    hs = m.math('SUBTRACT', v, .40); hs = m.math('POWER', 2.718, m.math('MULTIPLY', m.math('MULTIPLY', hs, hs), -9.5)); f = m.node('LayerWeight', Blend=.5)['Facing']; limb = m.maprange(f, .15, 1., 1., .34, True)
    glow = m.math('MULTIPLY', m.math('MULTIPLY', hoop, limb), m.math('MULTIPLY_ADD', hs, .75, .30)); r = m.node('SeparateColor', Color=T)['Red']
    core = m.math('MULTIPLY', m.math('MULTIPLY', r, r), m.math('MULTIPLY', m.math('POWER', limb, 3.), m.math('MULTIPLY', hs, hs))); E = m.vmath('ADD', m.vmath('SCALE', T, m.math('MULTIPLY', glow, base)), m.vmath('SCALE', hot, m.math('MULTIPLY', m.math('MULTIPLY', core, hoop), hotk)))
    m.bsdf(**{'Base Color': m.mix(.5, T, (0, 0, 0)), 'Roughness': .62, 'Specular IOR Level': .25, 'Emission Color': E, 'Emission Strength': m.math('MULTIPLY', ctl(m, prop), flick(m, .05, 2.2))}); return no_nee(m)


def glow_mat():
    """Bulbs, flames, light strips: colour * intensity in the vertex attribute 'glow' (alpha = flicker phase)."""
    m = Mat_('st_glow'); a = m.attr('glow'); e = m.node('Emission', Color=a['Color'], Strength=m.math('MULTIPLY', ctl(m, 'st_kitchen'), flick(m, .10, 4., a['Alpha']))); m.surface(e['Emission']); return no_nee(m)


def atlas_mat():
    """Printed paper and cloth; vertex attribute 'glow' red = how much lamp light comes through from behind."""
    m = Mat_('st_print'); T = tex(m, 'atlas', m.coord('UV'))['Color']; a = m.node('SeparateColor', Color=m.attr('glow')['Color'])['Red']; m.bsdf(**{'Base Color': T, 'Roughness': .72, 'Specular IOR Level': .25, 'Emission Color': m.mix(1., T, (1., .66, .34), 'MULTIPLY'), 'Emission Strength': m.math('MULTIPLY', a, ctl(m, 'st_kitchen'))}); return no_nee(m)


def bottle_mat():
    """Back-lit glass without transmission: tint in 'glow' rgb, back-light in alpha. Bright through the middle, dark at the rim, wet highlights on top."""
    m = Mat_('st_bottle'); a = m.attr('glow'); f = m.node('LayerWeight', Blend=.35)['Facing']; k = m.ramp(f, [(0, .55), (.35, 1.), (.62, .35), (.85, .10), (1., .5)]); e = m.math('MULTIPLY', m.math('MULTIPLY', a['Alpha'], ctl(m, 'st_kitchen')), k)
    m.bsdf(**{'Base Color': m.vmath('SCALE', a['Color'], .10), 'Roughness': .07, 'Coat Weight': .6, 'Coat Roughness': .03, 'Emission Color': a['Color'], 'Emission Strength': e}); return no_nee(m)


def tint_mat(name, rough=.35, metal=0., coat=0., bump=0.):
    """Anything opaque whose colour comes from the vertex attribute 'glow' rgb."""
    m = Mat_(name); a = m.attr('glow')['Color']; kw = {'Base Color': a, 'Roughness': rough, 'Metallic': metal, 'Coat Weight': coat, 'Coat Roughness': .06}
    if bump: kw['Normal'] = m.bump(m.node('TexNoise', Vector=m.vmath('MULTIPLY', m.coord('Object'), (1., 1., .06)), Scale=2.2, Detail=4)['Fac'], bump, .05)
    m.bsdf(**kw); return m.mat


def dark_wood_mat():
    m = Mat_('st_darkwood'); P = m.coord('Object'); n = m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (.05, .05, .05)), Scale=1., Detail=3)['Fac']; w = m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (.9, .06, .9)), Scale=1., Detail=4, Roughness=.6)['Fac']
    m.bsdf(**{'Base Color': m.mix(m.math('MULTIPLY', w, m.math('MULTIPLY_ADD', n, 1.2, .3)), (.012, .007, .005), (.085, .042, .022)), 'Roughness': .42, 'Specular IOR Level': .4, 'Normal': m.bump(w, .4, .3)}); return m.mat


def window_mat(name='st_window', yfar=320.):
    """Rainy neon street seen through wet glass on a single plane: view rays are bent by the drops, then intersected with a painted
    street `yfar` cm outside, so parallax and defocus are right and there is nothing to denoise. Local axes: pane = XZ, outside = -Y."""
    m = Mat_(name); g = m.node('NewGeometry'); P = m.coord('Object'); x, y, z = xyz(m, P); T = ctl(m, 'st_time'); d = m.node('VectorTransform', dict(vector_type='VECTOR', convert_from='WORLD', convert_to='OBJECT'), Vector=m.vmath('SCALE', g['Incoming'], -1.))['Vector']; dx, dy, dz = xyz(m, d)
    dr = m.node('SeparateColor', Color=tex(m, 'drops', vec(m, m.math('MULTIPLY', x, 1 / 24.), m.math('MULTIPLY', z, 1 / 24.)), 'Non-Color')['Color'])
    # rivulets: 2.5 cm columns, each sliding at its own stop-and-go speed along its own fixed, wandering path
    def layer(sx, seed, speed):
        cx = m.math('MULTIPLY', x, sx / 2.5); col = m.math('FLOOR', cx); rn = m.node('SeparateColor', Color=m.node('TexWhiteNoise', dict(noise_dimensions='2D'), Vector=vec(m, col, seed))['Color']); wig = m.math('MULTIPLY', m.math('SINE', m.math('MULTIPLY_ADD', z, .31 * sx, m.math('MULTIPLY', rn['Red'], 40.))), .07); wig2 = m.math('MULTIPLY', m.math('SINE', m.math('MULTIPLY_ADD', z, .083 * sx, m.math('MULTIPLY', rn['Green'], 40.))), .13)
        fu = m.math('MINIMUM', m.math('MAXIMUM', m.math('ADD', m.math('FRACT', cx), m.math('ADD', wig, wig2)), .02), .98); u = m.math('MULTIPLY', m.math('ADD', m.math('FLOOR', m.math('MULTIPLY', rn['Blue'], 15.99)), fu), 1 / 16.)
        t = m.math('ADD', T, m.math('MULTIPLY', m.math('SINE', m.math('MULTIPLY_ADD', T, m.math('MULTIPLY_ADD', rn['Green'], 1.6, .7), m.math('MULTIPLY', rn['Red'], 30.))), .55)); v = m.math('ADD', m.math('MULTIPLY', z, sx / 80.), m.math('MULTIPLY_ADD', t, m.math('MULTIPLY', m.math('MULTIPLY_ADD', rn['Red'], 1.2, .35), speed / 80.), m.math('MULTIPLY', rn['Green'], 7.)))
        return m.node('SeparateColor', Color=tex(m, 'rivulets', vec(m, u, v), 'Non-Color')['Color'])
    r1, r2 = layer(1., 3., 11.), layer(.52, 8., 17.)
    add = lambda a, b: m.math('ADD', a, b); off = lambda c: add(add(m.math('SUBTRACT', dr[c], .5), m.math('SUBTRACT', r1[c], .5)), m.math('SUBTRACT', r2[c], .5)); wetm = m.math('MAXIMUM', m.math('MAXIMUM', r1['Blue'], r2['Blue']), dr['Blue']); wetm = m.maprange(wetm, .02, .35, 0., 1., True)
    def street(ox, oz, image, k):
        ex, ez = add(dx, m.math('MULTIPLY', ox, k)), add(dz, m.math('MULTIPLY', oz, k)); t = m.math('DIVIDE', -yfar, m.math('MINIMUM', dy, -.05)); hx, hz = add(x, m.math('MULTIPLY', ex, t)), add(m.node('SeparateXYZ', Vector=g['Position'])['Z'], m.math('MULTIPLY', ez, t))
        return tex(m, image, vec(m, m.math('MULTIPLY_ADD', hx, 1 / (CITY['x1'] - CITY['x0']), -CITY['x0'] / (CITY['x1'] - CITY['x0'])), m.math('MULTIPLY_ADD', hz, 1 / (CITY['z1'] - CITY['z0']), -CITY['z0'] / (CITY['z1'] - CITY['z0']))), ext='EXTEND')['Color'], hx, hz
    ox, oz = off('Red'), off('Green'); sharp, hx, hz = street(ox, oz, 'city', 1.5); clear, _, _ = street(ox, oz, 'city', 0.); mist, _, _ = street(ox, oz, 'city_blur', 0.)
    fog = m.maprange(m.node('SeparateXYZ', Vector=g['Position'])['Z'], 0., 60., .92, .40); fog = m.math('MULTIPLY', fog, m.maprange(m.node('TexNoise', Vector=P, Scale=.035, Detail=2)['Fac'], .30, .70, .75, 1.)); dry = m.mix(fog, clear, m.vmath('SCALE', mist, .95))
    rain = m.maprange(m.node('TexNoise', dict(noise_dimensions='2D'), Vector=vec(m, m.math('MULTIPLY_ADD', hx, .33, m.math('MULTIPLY', hz, .03)), m.math('MULTIPLY_ADD', hz, .012, m.math('MULTIPLY', T, 13.))), Scale=1., Detail=2., Roughness=.7)['Fac'], .60, .80, 0., 1.); dry = m.vmath('ADD', dry, m.vmath('SCALE', m.vmath('MULTIPLY', mist, (.72, .90, 1.15)), m.math('MULTIPLY', rain, m.math('MULTIPLY', ctl(m, 'st_rain'), 1.6))))
    c = m.mix(wetm, dry, m.vmath('SCALE', sharp, 1.7)); c = m.vmath('SCALE', c, m.maprange(m.node('SeparateXYZ', Vector=g['Position'])['Z'], 34., 96., 1., .50, True)); sk = m.node('SeparateColor', Color=street(ox, oz, 'city_sky', m.math('MULTIPLY', wetm, 1.5))[0]); F_ = m.vmath('ADD', m.vmath('SCALE', (.42, .62, 1.), m.math('MULTIPLY_ADD', sk['Red'], .95, m.math('MULTIPLY_ADD', wetm, .10, .035))), m.vmath('SCALE', (3.2, 3.8, 5.0), sk['Green'])); E = m.vmath('ADD', m.vmath('SCALE', c, m.math('MULTIPLY', ctl(m, 'st_window'), 1.7)), m.vmath('SCALE', F_, ctl(m, 'st_flash')))
    m.bsdf(**{'Base Color': (.004, .005, .006), 'Roughness': .05, 'Specular IOR Level': .5, 'Emission Color': E, 'Emission Strength': 1.}); return no_nee(m)


def haze_mat(name, color, k, axis_z=(40., 60.), axis_x=(0., 150.)):
    """Additive veil of lit air; soft in every direction, camera only."""
    m = Mat_(name); x, y, z = xyz(m, m.coord('Object')); gz = m.math('MULTIPLY', m.math('SUBTRACT', z, axis_z[0]), 1 / axis_z[1]); gx = m.math('MULTIPLY', m.math('SUBTRACT', x, axis_x[0]), 1 / axis_x[1]); fall = m.math('POWER', 2.718, m.math('MULTIPLY', m.math('ADD', m.math('MULTIPLY', gz, gz), m.math('MULTIPLY', gx, gx)), -1.))
    n = m.node('TexNoise', Vector=m.vmath('ADD', m.vmath('MULTIPLY', m.coord('Object'), (.012, .012, .02)), vec(m, m.math('MULTIPLY', ctl(m, 'st_time'), .02), 0., m.math('MULTIPLY', ctl(m, 'st_time'), -.05))), Scale=1., Detail=3)['Fac']; s = m.math('MULTIPLY', m.math('MULTIPLY', fall, m.maprange(n, .25, .75, .35, 1.3)), m.math('MULTIPLY', ctl(m, 'st_haze'), k))
    a = m.nt.nodes.new('ShaderNodeAddShader'); m.nt.links.new(m.node('BsdfTransparent')['BSDF'], a.inputs[0]); m.nt.links.new(m.node('Emission', Color=color, Strength=s)['Emission'], a.inputs[1]); m.surface(a.outputs[0]); return no_nee(m)


def steam_mat():
    """Rising wisp on a card (object space x -1..1, z 0..1), additive, soft at every edge."""
    m = Mat_('st_steam'); x, y, z = xyz(m, m.coord('UV')); T = ctl(m, 'st_time'); rn = m.math('MULTIPLY', m.node('ObjectInfo')['Random'], 50.); q = vec(m, m.math('MULTIPLY_ADD', x, 1.6, rn), m.math('MULTIPLY_ADD', y, 1.5, m.math('MULTIPLY', T, -.42)), m.math('MULTIPLY', T, .10)); w = m.node('TexNoise', Vector=q, Scale=1.6, Detail=2)['Color']; q2 = m.vmath('ADD', q, m.vmath('SCALE', m.vmath('SUBTRACT', w, (.5, .5, .5)), 1.5)); n = m.node('TexNoise', Vector=q2, Scale=2.1, Detail=4, Roughness=.55)['Fac']
    cx = m.math('MULTIPLY', m.math('SUBTRACT', x, .5), m.math('MULTIPLY_ADD', y, -1.2, 3.2)); edge = m.math('MULTIPLY', m.math('POWER', 2.718, m.math('MULTIPLY', m.math('MULTIPLY', cx, cx), -2.2)), m.math('MULTIPLY', m.maprange(y, .0, .16, 0., 1., True), m.maprange(y, .35, 1., 1., 0., True))); edge = m.math('MULTIPLY', edge, m.math('MULTIPLY', m.maprange(x, 0., .15, 0., 1., True), m.maprange(x, .85, 1., 1., 0., True)))
    s = m.math('MULTIPLY', m.math('MULTIPLY', m.maprange(n, .42, .75, 0., 1.), edge), m.math('MULTIPLY', ctl(m, 'st_kitchen'), m.attr('glow')['Fac'])); a = m.nt.nodes.new('ShaderNodeAddShader'); m.nt.links.new(m.node('BsdfTransparent')['BSDF'], a.inputs[0]); m.nt.links.new(m.node('Emission', Color=m.attr('glow')['Color'], Strength=s)['Emission'], a.inputs[1]); m.surface(a.outputs[0]); return no_nee(m)


# ---- geometry helpers ------------------------------------------------------------------------------------------------------------------
class Batch:
    """Collects small pieces, then emits one mesh per material: few objects, fast sync."""
    def __init__(s, co, prefix, at=None): s.co, s.prefix, s.d, s.at = co, prefix, {}, at; s.fr = None if at is None else (np.eye(3), -np.array([at[0], at[1], 0.]))      # at: build in place, then hang everything on a movable empty

    def add(s, mat, V, F, uv=None, glow=(1, 1, 1, 1), loc=(0, 0, 0), rz=0., scale=1., rot=None, smooth=True):
        V = np.asarray(V, float) * scale; a = math.radians(rz); R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]])
        if rot is not None: R = R @ np.asarray(rot, float)
        V = V @ R.T + np.asarray(loc, float); V = V if s.fr is None else V @ s.fr[0].T + s.fr[1]; g = np.asarray(glow, float); g = np.concatenate([g, [1.]]) if g.ndim == 1 and len(g) == 3 else (np.concatenate([g, np.ones((len(g), 1))], 1) if g.ndim == 2 and g.shape[1] == 3 else g); g = np.tile(g, (len(V), 1)) if g.ndim == 1 else g
        s.d.setdefault(mat, []).append((V, [tuple(map(int, f)) for f in F], np.zeros((len(V), 2)) if uv is None else np.asarray(uv, float), g, smooth)); return s

    def flush(s, mats, diffuse=True, shadow=True, glossy=True):
        out = []
        for k, L in s.d.items():
            V, F, o, sm = [], [], 0, []
            for v, f, u, g, q in L: V.append(v); F += [tuple(i + o for i in t) for t in f]; o += len(v); sm += [q] * len(f)
            ob = C.mesh_obj(f'{s.prefix}_{k}', np.concatenate(V), F, s.co, mats[k], uv=np.concatenate([l[2] for l in L]), attrs=dict(glow=np.concatenate([l[3] for l in L])))
            if len(ob.data.polygons) == len(sm): ob.data.polygons.foreach_set('use_smooth', np.array(sm, bool))
            ob.visible_diffuse = diffuse; ob.visible_shadow = shadow; ob.visible_glossy = glossy; out.append(ob)
        if s.at is not None: ex = C.empty(s.prefix, s.co, (s.at[0], s.at[1], 0.)); [C.parent(ob, ex) for ob in out]
        s.d = {}; return out


BOXF = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
def box(sx, sy, sz, z0=0.): x, y = sx / 2, sy / 2; return [(-x, -y, z0), (x, -y, z0), (x, y, z0), (-x, y, z0), (-x, -y, z0 + sz), (x, -y, z0 + sz), (x, y, z0 + sz), (-x, y, z0 + sz)], BOXF
def turn(deg, x=0., y=0.): a = math.radians(deg); return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.]]), np.array([x, y, 0.])
def rev(profile, segs=28, k=1.): p = np.asarray(profile, float) * k; return C.revolve(p, segs)
def patch(r, h, z0, a0, a1, n=12):
    """Curved label: part of a cylinder, uv 0..1."""
    a = np.linspace(a0, a1, n + 1); V = [(r * math.cos(t), r * math.sin(t), z0 + q * h) for q in (0, 1) for t in a]; uv = [(i / n, q) for q in (0, 1) for i in range(n + 1)]; return V, [(i, i + 1, i + n + 2, i + n + 1) for i in range(n)], uv
def label(profile, z0, z1, half, off=.015, n=16, k=8):
    """Curved label that hugs a lathe profile between z0 and z1 (centred on -Y, +-half degrees)."""
    p = np.asarray(profile, float); p = p[np.argsort(p[:, 1], kind='stable')]; a = np.radians(np.linspace(-90 - half, -90 + half, n + 1)); V, uv = [], []
    for q in np.linspace(0, 1, k + 1): z = z0 + (z1 - z0) * q; r = float(np.interp(z, p[:, 1], p[:, 0])) + off; V += [(r * math.cos(t), r * math.sin(t), z) for t in a]; uv += [(i / n, q) for i in range(n + 1)]
    return V, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(k) for i in range(n)], uv
def ball(r=1., n=12, m=8): V, F, uv = C.revolve([(math.sin(t) * r, -math.cos(t) * r) for t in np.linspace(0, math.pi, m + 1)], n); return V, F, uv
def grid(nx, ny): u, v = np.meshgrid(np.linspace(0, 1, nx + 1), np.linspace(0, 1, ny + 1)); i, j = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij'); a = (i * (nx + 1) + j).ravel(); return np.stack([u.ravel(), v.ravel()], 1), np.stack([a, a + 1, a + nx + 2, a + nx + 1], 1)
def atlas_uv(uv, r): uv = np.asarray(uv, float); return np.stack([r[0] + uv[:, 0] * (r[2] - r[0]), r[1] + uv[:, 1] * (r[3] - r[1])], 1)
def fillet(p, r=.12, n=3):
    """Round the corners of a lathe profile."""
    p = np.asarray(p, float); o = [p[0]]
    for a, b, c in zip(p[:-2], p[1:-1], p[2:]):
        u, w = a - b, c - b; lu, lw = np.linalg.norm(u), np.linalg.norm(w)
        if lu < 1e-6 or lw < 1e-6: o.append(b); continue
        q = min(r, lu * .45, lw * .45); s, e = b + u / lu * q, b + w / lw * q; o += [(1 - t) ** 2 * s + 2 * t * (1 - t) * b + t * t * e for t in np.linspace(0, 1, n + 1)]
    o.append(p[-1]); return np.array(o)


BOTTLES = dict(sake=[(0, 0), (.150, 0), (.155, .012), (.155, .56), (.146, .63), (.10, .745), (.056, .82), (.048, .955), (.057, .96), (.057, 1.), (0, 1.)], beer=[(0, 0), (.13, 0), (.14, .015), (.14, .50), (.125, .60), (.07, .76), (.052, .86), (.052, .965), (.062, .97), (.062, 1.), (0, 1.)],
    stub=[(0, 0), (.20, 0), (.21, .02), (.21, .55), (.19, .645), (.09, .74), (.07, .80), (.07, .92), (.088, .925), (.088, 1.), (0, 1.)], jar=[(0, 0), (.30, 0), (.33, .03), (.33, .74), (.28, .81), (.28, .83), (.315, .83), (.315, .98), (.30, 1.), (0, 1.)],
    flask=[(0, 0), (.19, 0), (.26, .10), (.285, .34), (.21, .60), (.09, .78), (.08, .90), (.13, 1.), (.11, 1.), (.06, .9), (0, .88)])


def lantern_profile(H, Rm, r0, ribs, k=3, power=2.5, rnd=.58, sag=.030):
    t = np.linspace(0, 1, ribs * k + 1); r = r0 + (Rm - r0) * np.maximum(1 - np.abs(2 * t - 1) ** power, 0) ** rnd; p = (t * ribs) % 1.; return np.stack([r - sag * Rm * 4 * p * (1 - p), (t - .5) * H], 1)


# ---- the counter and everything standing on it ---------------------------------------------------------------------------------------------
KEEP_OUT = (13., 16.)                                      # props stay outside |x| < 13, |y| < 16
def build_counter(co, mats, rects):
    n = 260; X = np.linspace(-172, 172, n); live = .35 * A.fbm1(X * .05, 3) + .12 * A.fbm1(X * .3, 5); prof = []
    for a in np.linspace(-90, 90, 9): prof.append((-27 - 1.3 * math.cos(math.radians(a)), -2.6 + 2.6 * math.sin(math.radians(a))))
    V, F = [], []; back = [(27 + .5 * math.cos(math.radians(a)), -.5 + .5 * math.sin(math.radians(a))) for a in np.linspace(90, 0, 5)] + [(27.5, -7.), (-26., -7.)]
    sec = prof + [(-20, 0), (-10, 0), (0, 0), (10, 0), (20, 0)] + back; k = len(sec)
    for i, x in enumerate(X):
        for y, z in sec: V.append((x, y + (live[i] * 2.2 if y < -26.5 else 0), z))
    for i in range(n - 1):
        for j in range(k): F.append((i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j))
    C.mesh_obj('COUNTER', V, F, co, mats['counter'])
    # standing water, a few spots of broth, all sharing the plank's own texture
    rng = np.random.default_rng(5); b = Batch(co, 'WATER')
    def drop(x, y, r, h, sq=1.):
        ph = rng.uniform(0, 6.28, 3); V, F, _ = C.revolve([(r * q, h * math.sqrt(max(0, 1 - q ** 2.4)) + .004) for q in (1., .95, .8, .5, 0.)], 14); a = np.arctan2(V[:, 1], V[:, 0]); k = 1 + .10 * np.sin(2 * a + ph[0]) + .05 * np.sin(3 * a + ph[1]); V[:, 0] *= k; V[:, 1] *= k * sq; b.add('wet', V, F[:, ::-1], loc=(x, y, 0), rz=rng.uniform(0, 360))
    for cx, cy, s, m in ((17.5, -3.0, 2.6, 26), (-16.5, 11.5, 2.2, 20), (13.5, 20.5, 2.4, 22), (-15.5, -10.5, 2.6, 22), (25, -16, 3.2, 20), (-28, 2, 3.5, 18), (0, -21.5, 3.6, 18), (4.5, 20.0, 2.5, 14)):
        for _ in range(m):
            x, y = cx + rng.normal(0, s), cy + rng.normal(0, s * .7); r = min(.55, float(rng.lognormal(-2.2, .62)))
            if abs(x) < 10.8 and math.hypot(x, y) < 11.2: continue
            drop(x, y, r, r * (.42 if r < .25 else .26), rng.uniform(.8, 1.))
    a = np.linspace(.5, 5.4, 60); P = np.stack([-19.5 + 3.42 * np.cos(a), 13.5 + 3.42 * np.sin(a), np.full(60, .0)], 1); w = .13 + .05 * np.sin(a * 7) + .03 * np.sin(a * 17); V, F, _ = C.tube(P, np.stack([np.full(60, .055) * (w / .13), w], 1), 8, True, up=(0, 0, 1)); b.add('wet', V, F); b.flush(mats)

    # tray of condiments, right back
    tx, ty = 21.4, 20.6; b = Batch(co, 'TRAY', (tx, ty)); b.add('lacquer', *rev(fillet([(0, .25), (5.9, .25), (6.35, .95), (6.6, .95), (6.35, .1), (5.6, 0), (0, 0)], .12), 72)[:2], glow=(.05, .010, .007), loc=(tx, ty, 0))
    soy = fillet([(0, 0), (2.35, 0), (2.62, .35), (2.70, 1.2), (2.55, 3.2), (1.95, 5.6), (1.25, 7.4), (1.02, 8.3), (1.02, 8.8), (0, 8.8)], .35, 4); b.add('soyglass', *rev(soy, 48)[:2], loc=(tx + 2.9, ty + 1.3, .3))
    cap = fillet([(1.18, 8.2), (1.42, 8.3), (1.50, 9.5), (1.18, 10.5), (.65, 10.95), (0, 11.0)], .22, 4); b.add('plastic', *rev(cap, 40)[:2], glow=(.60, .018, .010), loc=(tx + 2.9, ty + 1.3, .3))
    for s in (-1, 1): b.add('plastic', *C.tube([(s * 1.1, 0, 9.5), (s * 1.75, 0, 9.85), (s * 2.0, 0, 10.05)], [.34, .24, .20], 12)[:2], glow=(.60, .018, .010), loc=(tx + 2.9, ty + 1.3, .3), rz=28)
    V, F, uv = label(soy[1:-1], 1.25, 4.35, 40); b.add('print', V, F, atlas_uv(uv, rects['soy']), (0, 0, 0), loc=(tx + 2.9, ty + 1.3, .3), rz=-14)
    jx, jy = tx - 2.7, ty - 1.9; b.add('oil', *rev(fillet([(0, .45), (1.62, .45), (1.74, .7), (1.74, 3.75), (0, 3.75)], .16, 3), 48)[:2], loc=(jx, jy, .28)); b.add('chili', *rev([(0, .47), (1.60, .47), (1.69, .75), (1.69, 1.25), (1.2, 1.45), (.5, 1.38), (0, 1.5)], 32)[:2], loc=(jx, jy, .28))
    b.add('clear', *rev(fillet([(0, 0), (1.72, 0), (1.95, .3), (1.95, 4.3), (1.72, 4.75), (1.72, 5.0)], .2, 3), 48)[:2], loc=(jx, jy, .28)); b.add('steel', *rev(fillet([(1.80, 4.7), (1.88, 4.75), (1.88, 5.35), (1.5, 5.62), (0, 5.7)], .1), 40)[:2], glow=(.72, .70, .66), loc=(jx, jy, .28)); b.add('steel', *C.tube([(.5, .1, 5.5), (.9, .3, 6.6), (1.5, .6, 7.9)], [.09, .08, .11], 10)[:2], glow=(.75, .72, .66), loc=(jx, jy, .28), rz=200)
    V, F, uv = patch(1.55, 5.2, 0, -math.pi, math.pi, 40); b.add('print', V, F, atlas_uv(uv, rects['pepper']), (0, 0, 0), loc=(tx - .3, ty + 3.4, .55), rz=-20); b.add('steel', *rev(fillet([(1.50, 0), (1.66, 0), (1.66, .2), (1.52, .25)], .05), 40)[:2], glow=(.6, .5, .3), loc=(tx - .3, ty + 3.4, .28)); b.add('steel', *rev(fillet([(1.53, 5.1), (1.66, 5.2), (1.66, 5.8), (1.35, 6.5), (.6, 6.85), (0, 6.9)], .16, 3), 40)[:2], glow=(.72, .70, .66), loc=(tx - .3, ty + 3.4, .55))
    b.flush(mats)
    # tea cup, right front
    cx, cy = 18.6, -14.6; b = Batch(co, 'TEACUP', (cx, cy)); cup = fillet([(0, .45), (1.7, .45), (2.0, .1), (2.25, 0), (2.45, .15), (2.75, 1.0), (3.15, 3.6), (3.30, 6.6), (3.32, 6.9), (3.12, 6.95), (3.02, 6.6), (2.88, 3.6), (2.45, 1.2), (0, .9)], .12, 3); V, F, uv = rev(cup, 64); V[:, :2] *= (1 + .012 * np.sin(3 * np.arctan2(V[:, 1], V[:, 0]) + V[:, 2]))[:, None]; b.add('glaze', V, F, loc=(cx, cy, 0)); V, F, _ = C.revolve([(0, 0), (2.98, 0)], 48); b.add('tea', V, F, loc=(cx, cy, 5.75))
    b.flush(mats)
    # bowls, nested and waiting, left back
    bx, by = -66., 24.; b = Batch(co, 'BOWLSTACK', (bx, by)); bowl = .82 * fillet([(0, .55), (3.0, .55), (3.15, 0), (3.6, 0), (3.75, .9), (6.0, 2.2), (8.6, 5.0), (9.9, 7.6), (10.0, 7.9), (9.75, 7.95), (8.4, 5.4), (5.9, 2.75), (3.2, 1.4), (0, 1.2)], .15, 3)
    for i in range(4): V, F, uv = rev(bowl if i == 3 else bowl[:-14], 64); b.add('bowlware', V, F, uv, (.70, .62, .49, .8), loc=(bx + .15 * math.sin(i * 2), by + .15 * math.cos(i * 3), i * 1.95), rz=i * 37)
    b.flush(mats)
    # the menu: a folded card, open like a tent
    mx, my = 60., 19.; b = Batch(co, 'MENU', (mx, my))
    for s in (-1, 1):
        u, F = grid(6, 8); V = np.stack([(u[:, 0] - .5) * 12.5, s * (2.9 * (1 - u[:, 1]) + .12) + .25 * np.sin(u[:, 0] * 3.1) * s * (1 - u[:, 1]), u[:, 1] * 17.2 * .985 + .02], 1); V[:, 2] -= .15 * np.cos(u[:, 0] * 6.28) * (1 - u[:, 1]) * 0
        uv = u if s < 0 else np.stack([1 - u[:, 0], u[:, 1]], 1); b.add('print', V, F if s < 0 else F[:, ::-1], atlas_uv(uv, rects['menu']), (0, 0, 0), loc=(mx, my, 0), rz=-26)
    b.flush(mats); b = Batch(co, 'TICKET', (16.2, -7.2)); V, F = box(4.6, 2.7, .03); uv = [(0, 0), (1, 0), (1, 1), (0, 1)] * 2; b.add('print', V, F, atlas_uv(uv, rects['ticket']), (0, 0, 0), loc=(16.2, -7.2, 0), rz=-13, smooth=False)
    b.flush(mats)
    # hot towel on its bamboo boat
    b = Batch(co, 'TOWEL', (17.6, .6))
    b.add('bamboo', *rev([(0, .12), (.9, .16), (1.25, .5), (1.32, .5), (1.0, .0), (0, 0)], 24)[:2], loc=(17.6, .6, 0), rz=74, scale=np.array([4.6, 1.5, 1.]), smooth=True)
    nx, na, nc = 54, 56, 26; x, a = np.meshgrid(np.linspace(-4.5, 4.5, nx + 1), np.linspace(0, 2 * math.pi, na, endpoint=False), indexing='ij'); lap = .75 + .10 * np.sin(x * .7); q = np.mod(a - lap + math.pi, 2 * math.pi) - math.pi
    r = 1.0 + .030 * np.sin(2 * a + x * .8) + .018 * np.sin(5 * a - x * 1.3) + .020 * np.sin(x * 2.1 + a) + .11 * np.exp(-np.maximum(q, 0) / .9) * (q > 0) - .10 * np.exp(-(q / .10) ** 2); r *= 1 - .10 * (np.abs(x) / 4.5) ** 16; pt = lambda X, R, A: np.stack([X, R * np.cos(A), 1.28 + np.maximum(R * np.sin(A), -.86)], -1)      # rolled: the free edge of the cloth runs along the top
    V = [pt(x, r, a).reshape(-1, 3)]; U = [np.stack([x / 9 + .5, a / 6.283], -1).reshape(-1, 2)]; ring = lambda i, j, n0: n0 + i * na + j % na; F = [(ring(i, j, 0), ring(i, j + 1, 0), ring(i + 1, j + 1, 0), ring(i + 1, j, 0)) for i in range(nx) for j in range(na)]; n0 = V[0].shape[0]
    for sd in (-1, 1):                                                                       # the ends show the roll, like a snail
        k, aa = np.meshgrid(np.linspace(1, .02, nc + 1), np.linspace(0, 2 * math.pi, na, endpoint=False), indexing='ij'); X = sd * (4.5 + .15 * (1 - k ** 8) * np.cos(2 * math.pi * k / .27 - sd * aa) + .06 * (1 - k)); V.append(pt(X, k * r[0 if sd < 0 else -1][None], aa).reshape(-1, 3)); U.append(np.full((X.size, 2), .5)); F += [(ring(i, j, n0), ring(i + 1, j, n0), ring(i + 1, j + 1, n0), ring(i, j + 1, n0)) if sd < 0 else (ring(i, j, n0), ring(i, j + 1, n0), ring(i + 1, j + 1, n0), ring(i + 1, j, n0)) for i in range(nc) for j in range(na)]; n0 += X.size
    b.add('towel', np.concatenate(V), F, np.concatenate(U), loc=(17.6, .6, 0), rz=74)
    b.flush(mats)
    # chopstick rest: a glazed pillow, empty
    u, F = grid(24, 10); a, c = (u[:, 0] - .5) * 2, (u[:, 1] - .5) * 2; h = np.maximum(1 - np.abs(a) ** 6, 0) ** .4 * np.maximum(1 - np.abs(c) ** 4, 0) ** .5; V = np.stack([a * 2.3, c * .85, h * (.72 - .26 * np.cos(a * 3.0) * (np.abs(a) < 1.05))], 1); r = C.mesh_obj('HASHI_REST', V, F, co, mats['indigo'], uv=u); r.location = (-12.4, -19.4, 0); r.rotation_euler = (0, 0, math.radians(86))
    # the army: a box of ordinary chopsticks, standing by
    ex = C.empty('HASHI_BOX', co, (-25.0, -26.5, 0)); ex.rotation_euler = (0, 0, math.radians(17)); b = Batch(co, 'ARMY'); s, h, w = 7.4, 11.5, .75
    for (px, py, sx, sy) in ((0, -s / 2, s + w, w), (0, s / 2, s + w, w), (-s / 2, 0, w, s - w), (s / 2, 0, w, s - w)): b.add('boxwood', *box(sx, sy, h), loc=(px, py, 0), smooth=False)
    b.add('boxwood', *box(s, s, .5), smooth=False); b.add('boxwood', *box(s + w + .9, s + w + .9, .8), loc=(0, 0, 0), smooth=False)
    u = np.array([(0, 0), (1, 0), (1, 1), (0, 1)]); q = 4.6; V = np.array([(-q / 2, 0, 0), (q / 2, 0, 0), (q / 2, 0, q), (-q / 2, 0, q)]); b.add('brand', V, [(0, 1, 2, 3)], atlas_uv(u, rects['brand']), loc=(0, -s / 2 - w / 2 - .012, 4.2), smooth=False); b.add('brand', V, [(0, 1, 2, 3)], atlas_uv(u, rects['brand']), loc=(0, s / 2 + w / 2 + .012, 4.2), rz=180, smooth=False)
    rng = np.random.default_rng(41)
    for i in range(46):
        gx, gy = rng.uniform(-3.0, 3.0, 2); L = 22.5 + rng.normal(0, .25); lean = np.array([gx * .045 + rng.normal(0, .05), gy * .045 + rng.normal(0, .05)]); p0 = np.array([gx * .55, gy * .55, .6]); d = np.array([lean[0], lean[1], 1.]); d /= np.linalg.norm(d); e = np.cross(d, [math.cos(i), math.sin(i), 0]); e /= np.linalg.norm(e); g = np.cross(d, e); V = []
        for z, r in ((0, .20), (L * .6, .30), (L - .10, .36), (L, .31)): V += [p0 + d * z + (e * a + g * c * .85) * r for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        F = [(j * 4 + k, j * 4 + (k + 1) % 4, j * 4 + 4 + (k + 1) % 4, j * 4 + 4 + k) for j in range(3) for k in range(4)] + [(12, 13, 14, 15)]; tone = rng.uniform(.8, 1.15); b.add('sticks', V, F, np.array([(rng.uniform(0, 9), z) for z in (0, L * .6, L - .1, L) for _ in range(4)]), (.62 * tone, .40 * tone, .19 * tone), smooth=False)
    for ob in b.flush(mats): C.parent(ob, ex); (C.bevel(ob, .10, 2, 50) if 'boxwood' in ob.name else None)
    # tea steam
    steam_card(co, mats, 'TEA_STEAM', (cx, cy, 5.9), 5.6, 11., (1., .80, .62, 1.), .16, turns=2)


def steam_card(co, mats, name, loc, w, h, color, k, turns=1, rz=0.):
    u, F = grid(1, 1); V, FF, U, o = [], [], [], 0
    for i in range(turns): a = math.pi * i / turns + rz; V.append(np.stack([(u[:, 0] - .5) * w * math.cos(a), (u[:, 0] - .5) * w * math.sin(a), u[:, 1] * h], 1)); FF.append(F + o); U.append(u); o += len(u)
    ob = C.mesh_obj(name, np.concatenate(V), np.concatenate(FF), co, mats['steam'], uv=np.concatenate(U), attrs=dict(glow=np.tile(np.array([color[0] * k, color[1] * k, color[2] * k, 1.]), (o, 1)))); ob.location = loc; ob.visible_diffuse = ob.visible_shadow = ob.visible_glossy = False; return ob


# ---- the kitchen side: warm, crowded, mostly seen as bokeh -----------------------------------------------------------------------------------
AMBER, GOLD, EMBER, CREAM, ROSE, JADE = (1., .30, .045), (1., .42, .10), (1., .13, .014), (1., .58, .26), (1., .045, .018), (.03, .70, .36)     # purer than real life: AgX bleaches anything above ~0.8
SHELF_Y, SHELF_Z, BAY = 150., (-14., 10., 34., 58., 82.), 44.


def build_kitchen(co, mats, rects):
    rng = np.random.default_rng(99); b = Batch(co, 'KIT'); L = Batch(co, 'KITGLOW'); pick = lambda *a: a[rng.integers(len(a))]
    def bulb(x, y, z, r, c, k, ph=None): L.add('glow', *ball(r, 12, 8)[:2], glow=(c[0] * k, c[1] * k, c[2] * k, rng.uniform() if ph is None else ph), loc=(x, y, z))
    # steel worktop, stove, their fronts
    b.add('steel', *box(344, 24, 1.2, -7.2), glow=(.42, .40, .38), loc=(0, 46, 0), smooth=False); b.add('darkwood', *box(344, 22, 70, -77.2), loc=(0, 46.5, 0), smooth=False); b.add('steel', *box(190, 40, 3., -11.), glow=(.34, .32, .31), loc=(2, 85, 0), smooth=False); b.add('steel', *box(190, 1., 40, -51.), glow=(.30, .28, .27), loc=(2, 65, 0), smooth=False)
    # trays of toppings: little heaps of colour
    def heap(n, sx=3.7, sy=3.2, h=1.9): p = rng.uniform(-1, 1, (n, 2)); return np.stack([p[:, 0] * sx, p[:, 1] * sy, -2.6 + h * (1 - p[:, 0] ** 2) * (1 - p[:, 1] ** 2) + rng.uniform(0, .5, n)], 1)
    def rot3(): a, e = rng.uniform(0, 6.28), rng.normal(0, .5); c, q, c2, q2 = math.cos(a), math.sin(a), math.cos(e), math.sin(e); return np.array([[c, -q, 0], [q, c, 0], [0, 0, 1.]]) @ np.array([[1, 0, 0], [0, c2, -q2], [0, q2, c2]])
    ringV, ringF, _ = C.revolve([(.30, 0), (.42, 0), (.42, .28), (.30, .28)], 8); ringF = np.concatenate([ringF, [(24 + i, 24 + (i + 1) % 8, (i + 1) % 8, i) for i in range(8)]])
    for i, kind in enumerate(('menma', 'egg', 'scallion', 'naruto', 'corn', 'chashu', 'ginger', 'nori')):
        x = -37 + i * 10.6; b.add('steel', *box(9.6, 8.8, .3, -6.), glow=(.55, .53, .5), loc=(x, 42.5, 0), smooth=False)
        for q in (-1, 1): b.add('steel', *box(.25, 8.8, 4.2, -6.), glow=(.6, .58, .55), loc=(x + q * 4.7, 42.5, 0), smooth=False); b.add('steel', *box(9.6, .25, 4.2, -6.), glow=(.6, .58, .55), loc=(x, 42.5 + q * 4.3, 0), smooth=False)
        c0 = dict(menma=(.52, .30, .10), egg=(.86, .74, .55), scallion=(.14, .40, .035), naruto=(.90, .82, .74), corn=(.92, .56, .05), chashu=(.42, .16, .08), ginger=(.62, .035, .03), nori=(.012, .022, .014))[kind]; b.add('tint', *box(9.2, 8.4, 3.0, -6.), glow=np.array(c0) * .55, loc=(x, 42.5, 0), smooth=False)
        if kind == 'scallion': [b.add('tint', ringV * rng.uniform(.8, 1.3), ringF, glow=np.array(c0) * rng.uniform(.7, 1.9) + [.05, .03, .01], loc=p + [x, 42.5, 0], rot=rot3()) for p in heap(110)]
        elif kind == 'corn': [b.add('tint', *ball(.42, 6, 4)[:2], glow=np.array(c0) * rng.uniform(.75, 1.1), loc=p + [x, 42.5, 0]) for p in heap(120)]
        elif kind in ('menma', 'ginger'): w = (.55, 3.4, .32) if kind == 'menma' else (.16, 2.6, .16); [b.add('tint', *box(*w), glow=np.array(c0) * rng.uniform(.65, 1.25), loc=p + [x, 42.5, 0], rot=rot3(), smooth=False) for p in heap(46 if kind == 'menma' else 90)]
        elif kind == 'egg':
            for u in range(3):
                for v in range(3): B, F, _ = ball(1., 14, 8); q = np.array([x - 3. + u * 3., 39.7 + v * 2.8, -2.7]); b.add('tint', B * [1.25, 1.05, .8], F, glow=c0, loc=q); b.add('tint', B * [.72, .66, .35], F, glow=(.95, .26, .02), loc=q + [0, 0, .62])
        elif kind in ('naruto', 'chashu'): R = 1.5 if kind == 'naruto' else 2.1; [b.add('tint', *rev([(0, 0), (R, 0), (R, .35), (R * .55, .36), (0, .36)], 14)[:2], glow=np.array([c0] * 28 + [c0] * 14 + [(.72, .10, .16) if kind == 'naruto' else (.60, .28, .16)] * 28).reshape(-1, 3)[:70] @ np.eye(3), loc=(x - 3 + (k % 5) * 1.5, 40.2 + (k // 5) * 2.3, -3.0 + .1 * (k % 5)), rot=[[1, 0, 0], [0, .75, -.66], [0, .66, .75]]) for k in range(15)]
        else: [b.add('tint', *box(8.2, .10, 5.6), glow=np.array(c0) * rng.uniform(.8, 1.6), loc=(x, 39.6 + k * .62, -5.6), rot=[[1, 0, 0], [0, .985, -.17], [0, .17, .985]], smooth=False) for k in range(10)]
    # bowls and cups on the pass
    bowl = np.array([(0, .4), (2.6, 0), (3.0, 0), (3.1, .7), (5.2, 2.0), (7.3, 4.4), (8.1, 6.6), (7.85, 6.7), (6.9, 4.6), (4.0, 2.0), (0, 1.2)]); WARE = [(.72, .63, .48, .8), (.70, .60, .45, 0.), (.16, .27, .20, 0.), (.035, .055, .13, 0.), (.09, .035, .018, 0.), (.46, .09, .05, 0.)]
    def stack(B, x, y, z, m, k=1., dz=1.9, segs=26):
        w = WARE[rng.choice(6, p=[.26, .22, .16, .14, .14, .08])]
        for i in range(m): V, F, uv = rev((bowl if i == m - 1 else bowl[:8]) * k, segs); B.add('bowlware', V, F, uv, w, loc=(x + rng.normal(0, .1), y, z + i * dz * k), rz=rng.uniform(0, 360))
    for x, y, m in ((-74, 45, 6), (-55, 47, 4), (-95, 46, 5), (62, 46, 5), (80, 45, 7), (104, 47, 4), (-122, 46, 5), (128, 46, 6)): stack(b, x, y, -6, m)
    for i in range(14): b.add('tint', *rev([(0, .3), (1.6, 0), (2.0, .2), (2.5, 5.6), (2.35, 5.6), (1.8, .8), (0, .7)], 18)[:2], glow=pick((.75, .70, .58), (.10, .20, .24), (.42, .10, .05), (.60, .52, .36)), loc=(rng.choice([-1, 1]) * rng.uniform(44, 140), 38 + rng.uniform(0, 3), -6))
    # stock pots on fire
    def pot(x, y, r, h, flames=30):
        p = fillet([(0, 0), (r * .96, 0), (r, .8), (r, h - 1.), (r + .9, h - .5), (r + .9, h), (r - .2, h), (r - .5, h - 2.), (r - .5, h * .75), (0, h * .75)], .25, 2); b.add('steel', *rev(p, 64)[:2], glow=(.62, .60, .57), loc=(x, y, -4))
        for q in (.28, .72): b.add('steel', *rev([(r + .02, h * q), (r + .16, h * q + .15), (r + .02, h * q + .5)], 64)[:2], glow=(.7, .68, .64), loc=(x, y, -4))
        for s in (-1, 1): t = np.linspace(0, math.pi, 12); b.add('steel', *C.tube(np.stack([s * (r + 2.8 * np.sin(t)), 3.2 * np.cos(t), np.full(12, h * .80)], 1), .55, 8)[:2], glow=(.6, .58, .55), loc=(x, y, -4), rz=-28)
        L.add('glow', *C.revolve([(0, 0), (r - .6, 0)], 40)[:2], glow=(.55, .22, .05, .3), loc=(x, y, -4 + h * .76))
        for i in range(flames):
            a = 2 * math.pi * (i + rng.uniform(-.12, .12)) / flames; rr = r * .62; hh = 1.05 + 1.5 * rng.uniform() ** 1.6
            for w, h_, c0, c1 in ((.21, hh, (.010, .17, .62), (.012, .11, .46)), (.10, hh * .48, (.20, .75, 1.3), (.05, .40, 1.1))): V, F, _ = C.revolve([(0, 0), (w * .8, .12 * h_), (w, .32 * h_), (w * .62, .66 * h_), (0, h_)], 6); q = np.clip(V[:, 2] / h_, 0, 1)[:, None]; L.add('glow', V, F, glow=np.concatenate([np.array(c0) * (1 - q) + np.array(c1) * q, np.full((len(V), 1), rng.uniform())], 1), loc=(x + rr * math.cos(a), y + rr * math.sin(a), -7.2))
            if rng.uniform() < .16: V, F, _ = C.revolve([(0, 0), (.16, .5), (0, 1.3)], 5); L.add('glow', V, F, glow=(1.6, .42, .05, rng.uniform()), loc=(x + rr * math.cos(a), y + rr * math.sin(a), -7.2 + hh * .8))
        L.add('glow', *C.revolve([(r * .40, 0), (r * .92, 0)], 40)[:2], glow=(.42, .10, .02, .5), loc=(x, y, -4.05))
    pot(-34, 84, 15, 27, 40); pot(38, 88, 17, 29, 46); pot(4, 78, 8, 8.5, 24); t = np.linspace(0, 1, 6); b.add('tint', *C.tube(np.stack([4 + 8 + 13 * t, np.full(6, 74.), 1.5 + 2 * t], 1), [.6, .7, .8, .85, .85, .6], 10)[:2], glow=(.30, .15, .06)); b.add('tint', *ball(6.0, 20, 10)[:2], glow=(.03, .03, .035), loc=(-72, 80, 0)); b.add('tint', *C.tube([(-72, 80, 5.5), (-72, 80, 7.6)], [.5, .9], 10)[:2], glow=(.3, .15, .06))
    # a rail of ladles, skimmers and noodle strainers
    b.add('steel', *C.tube([(-46, 62, 37), (52, 62, 37)], .55, 10)[:2], glow=(.5, .48, .46))
    for i, x in enumerate((-40, -31, -24, -13, -4, 6, 14, 24, 33, 43)):
        h = rng.uniform(13, 21); z0 = 36.4; tilt = rng.normal(0, 1.2); b.add('steel', *C.tube([(x, 62.6, z0 + .9), (x, 61.6, z0 + 1.0), (x, 61.2, z0 - .5), (x + tilt * .5, 61.4, z0 - h * .5), (x + tilt, 61.6, z0 - h)], [.22, .24, .28, .30, .34], 8)[:2], glow=(.66, .64, .60)); k = i % 3
        if k == 0: V, F, _ = C.revolve([(math.sin(t) * 3.3, -math.cos(t) * 3.0) for t in np.linspace(0, math.pi / 2, 7)] + [(3.1, .1), (2.9, -.4), (0, -2.7)], 26); b.add('steel', V, F, glow=(.70, .67, .62), loc=(x + tilt, 60.6, z0 - h - 1.6), rot=[[1, 0, 0], [0, .4, -.92], [0, .92, .4]])
        elif k == 1: b.add('tint', *rev(fillet([(0, 0), (2.4, .2), (3.0, 2.5), (3.3, 7.0), (3.1, 7.0), (2.7, 2.6), (0, .5)], .2, 2), 24)[:2], glow=(.40, .30, .16), loc=(x + tilt, 61.6, z0 - h - 6.5))
        else: b.add('steel', *rev([(0, 0), (4.2, .5), (4.5, .9), (4.2, .8), (0, .3)], 30)[:2], glow=(.66, .63, .58), loc=(x + tilt, 61., z0 - h - 4.), rot=[[1, 0, 0], [0, .1, -.99], [0, .99, .1]])
    # the wall of shelves: every bay different, some glowing, some asleep. It turns the corner on both sides (b.fr / L.fr hold the wall's frame)
    tints = [(1., .28, .03), (.80, .14, .012), (.12, .50, .05), (.95, .55, .18), (.22, .70, .36), (1., .09, .015), (.90, .66, .36), (.05, .40, .24), (1., .40, .05)]
    def shelves(xs, nb, lit, rows=4):
        for z in SHELF_Z[:rows + 1]: b.add('darkwood', *box(nb * BAY + 4, 15, 1.8, z - 1.8), loc=(xs + nb * BAY / 2, SHELF_Y - 7.5, 0), smooth=False)
        for i in range(nb + 1): b.add('darkwood', *box(2.6, 15.5, 112, -16.), loc=(xs + i * BAY, SHELF_Y - 7.7, 0), smooth=False)
        for i in range(nb):
            for j in range(rows):
                x0 = xs + i * BAY; k = lit.get((i, j), .05); u, F = grid(22, 12); X, Z = u[:, 0], u[:, 1]; s1, s2, s3 = [.17 + .33 * q for q in range(3)]
                g = sum(np.exp(-((X - s) / .13) ** 2 - ((1 - Z) / .62) ** 1.4) for s in (s1, s2, s3)) * .95 + .13 * (1 - Z) + .06; hue = np.array([1., .15 + .23 * k + rng.uniform(-.02, .04), .015 + .06 * k]); slat = .80 + .20 * np.cos(X * 2 * np.pi * 11)      # the dimmer a lamp, the redder: dark yellow would turn olive
                b2 = np.concatenate([(g * slat * k)[:, None] * hue, np.full((len(u), 1), (i * 7 + j * 3) % 10 / 10.)], 1); L.add('glow', np.stack([x0 + X * BAY, np.full(len(u), SHELF_Y - .4), SHELF_Z[j] + Z * 22.2], 1), F, glow=b2)
                if k > .3:
                    for s in (s1, s2, s3): bulb(x0 + s * BAY, SHELF_Y - 9.5, SHELF_Z[j] + 21.0, 1.15, hue, (3 + 11 * k) * rng.uniform(.5, 1.3))
                kind = pick('bottles', 'bottles', 'mixed', 'bowls') if j < 3 else 'mixed'; x = x0 + 4.; kind = 'bottles' if k > .5 else kind
                while x < x0 + BAY - 5:
                    if kind == 'bottles' or (kind == 'mixed' and rng.uniform() < .55):
                        n = pick('sake', 'sake', 'beer', 'stub', 'jar', 'flask'); h = dict(sake=20.5, beer=17, stub=16, jar=12, flask=12.5)[n] * rng.uniform(.93, 1.03); r = max(p[0] for p in BOTTLES[n]) * h * (1.12 if n == 'sake' else 1.); x += r; y = SHELF_Y - 6.5 + rng.uniform(-1.5, 1.5); pr = np.array(BOTTLES[n], float) * [1.12 if n == 'sake' else 1., 1.]; c = np.array(pick(*tints))
                        if n == 'flask': b.add('tint', *rev(pr * h, 18)[:2], glow=pick((.80, .74, .62), (.16, .24, .30), (.45, .30, .18)), loc=(x, y, SHELF_Z[j]))
                        else:
                            L.add('bottle', *rev(pr * h, 16)[:2], glow=(*c, .08 + .95 * k * rng.uniform(.5, 1.25)), loc=(x, y, SHELF_Z[j]))
                            if rng.uniform() < .75: q = rng.integers(8); lh = h * (.30 if n != 'jar' else .42); V, F, uv = patch(r * 1.012, lh, h * .14, math.radians(-90 - 50), math.radians(-90 + 50), 6); b.add('print', V, F, atlas_uv(uv, rects[f'label{q}']), (.015 + .12 * k, 0, 0), loc=(x, y, SHELF_Z[j]), rz=rng.normal(0, 14))
                            b.add('tint', *rev([(0, h * 1.02), (r * .36, h * 1.02), (r * .38, h * .955), (r * .35, h * .95)], 12)[:2], glow=pick((.55, .05, .03), (.65, .45, .15), (.08, .08, .08), (.75, .72, .65)), loc=(x, y, SHELF_Z[j]))
                        x += r + rng.uniform(.25, 1.6)
                    elif kind == 'bowls' or rng.uniform() < .5:
                        x += 7.6 * .8
                        if x > x0 + BAY - 7: break
                        stack(b, x, SHELF_Y - 7.5, SHELF_Z[j], rng.integers(3, 7), .86, 2.0, 20); x += 7.6 * .8 + rng.uniform(.6, 2.5)
                    else:                                                               # daruma, for luck
                        r = rng.uniform(2.6, 4.2); x += r
                        if x > x0 + BAY - r - 1: break
                        V, F, _ = ball(1., 20, 14); V = V * [r, r * .95, r * 1.05]; face = (V[:, 1] < -.45 * r) & (np.abs(V[:, 0]) < .62 * r) & (np.abs(V[:, 2] - .22 * r) < .46 * r); col = np.where(face[:, None], [.86, .78, .62, 1.], [.62, .03, .018, 1.]); eye = face & (np.abs(np.abs(V[:, 0]) - .28 * r) < .15 * r) & (np.abs(V[:, 2] - .30 * r) < .15 * r); col[eye] = [.02, .02, .02, 1.]; b.add('tint', V, F, glow=col, loc=(x, SHELF_Y - 9., SHELF_Z[j] + r), rz=rng.normal(0, 16)); x += r + 1.
    shelves(-176, 8, {(3, 0): .62, (4, 0): .20, (5, 0): .78, (6, 0): .12, (2, 0): .46, (1, 0): .16, (4, 1): .88, (5, 1): .14, (3, 1): .12, (2, 1): .68, (6, 1): .52, (1, 1): .50, (3, 2): .56, (4, 2): .10, (5, 2): .50, (0, 1): .36, (7, 1): .38, (2, 2): .10, (6, 2): .22, (4, 3): .24, (2, 3): .30, (7, 0): .28, (0, 0): .22})
    # left wall (-X): one bay beside the street door.  right wall (+X): three bays, then the curtain to the back room
    def warmdoor(x, w, z0, z1, k):                                                      # a doorway with a lit room behind it
        u, F = grid(10, 14); X, Z = u[:, 0] * 2 - 1, u[:, 1]; g = (.30 + .70 * np.exp(-((Z - .62) / .36) ** 2)) * (1 - .35 * X ** 2); L.add('glow', np.stack([x + X * w / 2, np.full(len(u), SHELF_Y - .5), z0 + Z * (z1 - z0)], 1), F, glow=np.concatenate([g[:, None] * np.array([1., .34, .06]) * k, np.full((len(u), 1), .7)], 1)); bulb(x - w * .16, SHELF_Y - 3, z0 + (z1 - z0) * .66, 2.6, CREAM, 9.)
        for q in (-1, 1): b.add('darkwood', *box(4.5, 7, z1 - z0 + 8, z0), loc=(x + q * (w / 2 + 2), SHELF_Y - 3, 0), smooth=False)
        b.add('darkwood', *box(w + 13, 8, 6, z1), loc=(x, SHELF_Y - 3.4, 0), smooth=False); hang(x, SHELF_Y - 7.5, z1 - 1., w, .34 * (z1 - z0), (0, 4), .20)
    def hang(x, y, z, w, h, pics, k, flip=False):                                       # short split curtain
        n = len(pics); w1 = w / n
        for i, pic in enumerate(pics): u, F = grid(10, 8); D = 1 - u[:, 1]; X = (u[:, 0] - .5) * w1 * .97; fold = np.sin(u[:, 0] * 6.28 * 1.7 + i * 1.9); V = np.stack([x - w / 2 + (i + .5) * w1 + X * (1 - .05 * D), y + fold * (.2 + .8 * D), z - D * h + .5 * np.cos(X * .3 + i) * D], 1); uu = u.copy(); uu[:, 0] = 1 - uu[:, 0] if flip else uu[:, 0]; b.add('print', V, F, atlas_uv(uu, rects[f'noren{pic}']), (k, 0, 0))
    def poster(x, z, w, name, k, tilt=0.): h = w * (rects[name][3] - rects[name][1]) / (rects[name][2] - rects[name][0]); u, F = grid(1, 1); a = math.radians(tilt); V = np.stack([(u[:, 0] - .5) * w, np.zeros(4), (u[:, 1] - .5) * h], 1); b.add('print', V, F, atlas_uv(u, rects[name]), (k, 0, 0), loc=(x, SHELF_Y - 1.2, z), rot=[[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]], smooth=False)
    def pool(x, z, r, k): u, F = grid(10, 10); d = np.hypot(u[:, 0] - .5, (u[:, 1] - .62) * .8) * 2; g = np.exp(-(d / .42) ** 2) * (1 - ss(.6, 1., d)); L.add('glow', np.stack([x + (u[:, 0] - .5) * 2 * r, np.full(len(u), SHELF_Y - .9), z + (u[:, 1] - .62) * 2.6 * r], 1), F, glow=np.concatenate([g[:, None] * np.array([1., .27, .045]) * k, np.full((len(u), 1), .4)], 1)); bulb(x, SHELF_Y - 5., z + r * .16, 1.7, GOLD, 9.)       # wall lamp and the light it throws on the plaster
    b.fr = L.fr = turn(90, -20.); shelves(94, 1, {(0, 0): .60, (0, 1): .30, (0, 2): .66, (0, 3): .2}); hang(30, 144., 86., 66, 30, (0, 1, 2), .17, True); pool(80., 46., 17., .50); poster(80., 6., 20., 'poster', .22, 1.5)
    b.add('tint', *C.tube([(-4, 144., 85.6), (64, 144., 85.6)], .9, 10)[:2], glow=(.16, .08, .035)); b.add('darkwood', *box(84, 7, 9, 88), loc=(30, 147, 0), smooth=False)
    for x in (-6, 30, 66): b.add('darkwood', *box(4.4, 5, 186, -95), loc=(x, 148, 0), smooth=False)
    for q in range(8): b.add('darkwood', *box(.9, 2., 118, -30), loc=(1.4 + q * 7.2 + (q > 3) * 2.6, 148.4, 0), smooth=False)
    for z in (-12, 10, 32, 54): b.add('darkwood', *box(70, 2., 1.1, z), loc=(30, 148.2, 0), smooth=False)
    b.add('darkwood', *box(72, 4, 66, -95), loc=(30, 148, 0), smooth=False)
    b.fr = L.fr = turn(-90, 20.); shelves(-136, 3, {(0, 0): .50, (0, 1): .16, (0, 2): .56, (1, 0): .14, (1, 1): .74, (1, 2): .10, (2, 0): .60, (2, 1): .12, (2, 2): .42, (1, 3): .2}); warmdoor(20., 34., -95., 74., .62); pool(48., 40., 13., .45); poster(-1.5, 20, 13., 'menu', .20)
    b.fr = L.fr = None
    # menu strips: on the beam in front, and on the shelves' posts lower down
    def strip(i, x, y, z, w, tilt, k):
        u, F = grid(2, 10); h = w * 520 / 132.; V = np.stack([(u[:, 0] - .5) * w, .5 * np.sin(u[:, 1] * 3 + i) * (1 - u[:, 1]) - .9 * (1 - u[:, 1]) ** 3 * (i % 3 - 1), (u[:, 1] - 1) * h], 1); a = math.radians(tilt); b.add('print', V, F, atlas_uv(u, rects[f'strip{i % 12}']), (k, 0, 0), loc=(x, y, z), rot=[[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    b.add('darkwood', *box(344, 3., 4.5, 68.), loc=(0, 59.5, 0), smooth=False)
    for i in range(16): strip(i, -87 + i * 11.6 + rng.normal(0, .5), 57.6, 69.5, 7.2, rng.normal(0, 1.6), .16)
    for i, (x, z) in enumerate(((-133, 30), (-88, 8.5), (-45.5, 31), (-43.5, 56), (0, 8.5), (43.5, 32.5), (88, 9), (86, 33), (131, 32), (1.5, 57))): strip(i * 5 + 2, x, SHELF_Y - 16.2, z, 5.6, rng.normal(0, 2.), .10)
    # noren and shop sign
    b.add('darkwood', *box(344, 6, 9, 86.), loc=(0, 39, 0), smooth=False); b.add('tint', *C.tube([(-92, 36.5, 83.5), (92, 36.5, 83.5)], 1.1, 12)[:2], glow=(.20, .10, .045))
    for i in range(5):
        u, F = grid(16, 14); w, h = 33., 34.; X, D = (u[:, 0] - .5) * w, 1 - u[:, 1]; fold = np.sin(u[:, 0] * 2 * np.pi * 2.0 + i * 1.7) * 1.0 + np.sin(u[:, 0] * 2 * np.pi * 3.3 + i) * .5; V = np.stack([-70 + i * 35. + X * (1 - .035 * D), 36.5 + fold * (.25 + .9 * D) + .8 * np.sin(D * 3 + i) * D, 83. - D * h + .5 * np.cos(X * .25 + i) * D], 1); b.add('print', V, F, atlas_uv(u, rects[f'noren{i}']), (.22, 0, 0))
    V = [(-31, 0, 0), (31, 0, 0), (31, 0, 19), (-31, 0, 19)]; b.add('print', V, [(0, 1, 2, 3)], atlas_uv([(0, 0), (1, 0), (1, 1), (0, 1)], rects['sign']), (.03, 0, 0), loc=(0, 34.0, 97), smooth=False); b.add('darkwood', *box(64, 3, 21, 96), loc=(0, 36, 0), smooth=False)
    # pendant lamps over the stove, a string of bulbs, candle glasses, one green exit sign
    B = Batch(co, 'PENDANT')
    for x in (-48, 4, 56): B.add('enamel', *rev(fillet([(1.4, 12), (2.0, 8.5), (9.5, 2.0), (10.0, 0), (9.7, 0), (9.0, 1.8), (1.8, 8.0)], .4, 2), 40)[:2], loc=(x, 74, 47)); B.add('tint', *C.tube([(x, 74, 58), (x, 74, 150)], .3, 6)[:2], glow=(.02, .02, .02)); B.add('glow', *ball(3.1, 14, 9)[:2], glow=(CREAM[0] * 9, CREAM[1] * 9, CREAM[2] * 9, rng.uniform()), loc=(x, 74, 49.0)); B.add('glow', *C.revolve([(9.3, 1.5), (2.2, 7.6)], 30)[:2], glow=(1.6, 1.0, .45, .2), loc=(x, 74, 47))
    B.flush(mats, diffuse=False, shadow=False)
    pts = np.array([(-150, 118, 47), (-100, 118, 36), (-55, 118, 44), (-8, 118, 33), (44, 118, 43), (92, 118, 35), (150, 118, 47)], float); t = np.linspace(0, 6, 160); line = np.stack([np.interp(t, range(7), pts[:, 0]), np.full(160, 118.), np.interp(t, range(7), pts[:, 2]) - 7 * np.sin((t % 1) * np.pi) * 1.], 1); b.add('tint', *C.tube(line, .18, 5)[:2], glow=(.015, .012, .01))
    for i in range(19): p = line[int(4 + i * 8.4)]; c, k = [(AMBER, rng.uniform(4, 7)), (GOLD, rng.uniform(9, 15)), (EMBER, rng.uniform(4, 6)), (AMBER, rng.uniform(5, 9)), (GOLD, rng.uniform(6, 10)), (ROSE, 5.), (AMBER, rng.uniform(3, 5)), (CREAM, 13.)][i % 8]; bulb(p[0], 118, p[2] - 1.8, 1.3 + .7 * rng.uniform(), c, k)
    for x, y, z, r, c, k in ((-14, 50, -3.2, 1.3, GOLD, 13), (13.5, 51.5, -2.6, 1.2, AMBER, 15), (24, 50.5, -3.6, 1.1, EMBER, 14), (48, 49, -3., 1.4, GOLD, 12), (-42, 51, -3., 1.3, AMBER, 14), (-24, 66, 2., 1.2, AMBER, 9), (19, 104, 4.5, 1.6, GOLD, 12), (9, 108, 12., 1.5, AMBER, 9), (-8, 106, 8., 1.4, EMBER, 12), (60, 108, 7., 1.7, GOLD, 10), (-58, 106, 9., 1.6, AMBER, 12), (-70, 104, 3., 1.5, EMBER, 12), (-86, 102, 12., 1.6, GOLD, 10), (28, 112, 20., 1.4, AMBER, 9), (-20, 112, 17., 1.5, GOLD, 9), (74, 112, 18, 1.5, AMBER, 9), (-98, 110, 5, 1.6, AMBER, 12), (90, 104, 4, 1.6, EMBER, 12), (50, 110, 26, 1.3, JADE, 5), (-37, 112, 27, 1.2, ROSE, 9)): bulb(x, y, z, r, c, k); b.add('tint', *rev([(r * 1.35, -r * 1.8), (r * 1.5, r * 1.4), (r * 1.4, r * 1.4), (r * 1.25, -r * 1.6)], 16)[:2], glow=(.05, .02, .01), loc=(x, y, z)) if y < 55 else None
    b.add('darkwood', *box(200, 12, 1.6, -5.), loc=(0, 107, 0), smooth=False); L.add('glow', *box(13, 1.2, 5.6), glow=(.05, 1.5, .55, .1), loc=(-118, SHELF_Y - 16.5, 70), smooth=False)
    B = Batch(co, 'BARLAMP')
    for x in (-132, -88, -44, 0, 44, 88, 132): B.add('enamel', *rev([(1.2, 11), (2.0, 7.5), (8.6, 1.6), (9.2, 0), (8.8, 0), (1.8, 7.0)], 28)[:2], loc=(x, 24, 82)); B.add('glow', *C.revolve([(0, .6), (8.6, .6)], 24)[:2], glow=(1., .40, .10, x % 7 / 7.), loc=(x, 24, 82)); B.add('glow', *ball(2.7, 14, 9)[:2], glow=(10., 4.2, 1., .3), loc=(x, 24, 82.4)); B.add('tint', *C.tube([(x, 24, 93), (x, 24, 150)], .3, 6)[:2], glow=(.02, .02, .02))
    B.flush(mats, diffuse=False, shadow=False)
    # lamps along the counter at the other seats: they run away down the varnish
    for x, y in ((-62, 20.5), (64, 21), (-108, 19), (112, 20), (-150, 20), (152, 19)): bulb(x, y, 4.2, 1.25, AMBER, 11); b.add('tint', *rev([(2.3, 0), (2.5, .5), (1.1, 1.2), (1.0, 2.4), (0, 2.4)], 24)[:2], glow=(.35, .20, .06), loc=(x, y, 0)); L.add('bottle', *rev([(1.6, 2.3), (2.4, 4.0), (1.7, 6.4), (1.2, 9.2), (1.1, 9.2)], 22)[:2], glow=(1., .55, .22, .35), loc=(x, y, 0))
    for x, y in ((-80, 18), (82, 17), (-128, 18), (130, 18)):
        for q in range(2): n = pick('sake', 'beer', 'stub'); h = 16; L.add('bottle', *rev(fillet(np.array(BOTTLES[n]) * h, .5, 1), 22)[:2], glow=(*pick(*tints), .30), loc=(x + q * 6, y + q * 2, 0))
        V = []; F = []; s = 6.4; b.add('darkwood', *box(s, s, 9.5), loc=(x - 9, y - 32, 0), rz=11, smooth=False)
        for q in range(22): p = rng.uniform(-2.2, 2.2, 2); d = np.array([p[0] * .5 + rng.normal(0, .8), p[1] * .5 + rng.normal(0, .8), 20.5]); V, F, _ = C.tube([(p[0], p[1], 1.), (p[0] + d[0], p[1] + d[1], 1. + d[2])], [.22, .33], 5); b.add('sticks', V, F, glow=(.60, .38, .18), loc=(x - 9, y - 32, 0), rz=11)
    kit = b.flush(mats, diffuse=False); lamps = L.flush(mats, diffuse=False, shadow=False)
    # lanterns
    def lantern(name, H, R, r0, ribs, mat, segs=72, sag=.03):
        root = C.empty(name, co); V, F, _ = C.revolve(lantern_profile(H, R, r0, ribs, sag=sag), segs); o = C.mesh_obj(name + '_paper', V, F, co, mats[mat]); C.parent(o, root); B = Batch(co, name)
        for s in (-1, 1): z = s * H / 2; B.add('lacquer', *rev(fillet([(r0 * .72, z), (r0 + .35 * R / 11, z - s * .1), (r0 + .5 * R / 11, z + s * 1.7 * R / 11), (r0 * .72, z + s * 1.7 * R / 11), (r0 * .70, z)], .12, 2), 56)[:2], glow=(.012, .009, .009))
        B.add('gold', *C.tube(np.stack([(r0 + .55 * R / 11) * np.cos(np.linspace(0, 2 * np.pi, 49)), (r0 + .55 * R / 11) * np.sin(np.linspace(0, 2 * np.pi, 49)), np.full(49, H / 2 + .85 * R / 11)], 1), .14 * R / 11, 6, False)[:2], glow=(.80, .52, .16)); B.add('tint', *C.tube([(0, 0, H / 2 + 1.7 * R / 11), (0, 0, H / 2 + 120 * R / 11)], .16, 6)[:2], glow=(.02, .016, .014))
        for q in B.flush(mats, diffuse=False, shadow=False): C.parent(q, root)
        o.visible_diffuse = o.visible_shadow = False; return root
    lantern('AKACHOCHIN', 30, 11.5, 5.6, 21, 'lred').location = (31, 55, 26.5); bpy.context.view_layer.update(); red = bpy.data.objects['AKACHOCHIN']; small = None
    V, F, _ = C.revolve(lantern_profile(28, 11.2, 4., 21, k=1, sag=0.) * [1.045, 1.0], 28); q = C.mesh_obj('AKACHOCHIN_glint', V, F, co, mats['glint']); C.parent(q, red); q.visible_camera = q.visible_diffuse = q.visible_shadow = q.visible_transmission = False
    for i, (x, y, z, k, rz) in enumerate(((-56, 72, 25, .72, 24), (-57, 116, 39, .60, 6), (100, 114, 37, .56, -30), (-146, 73, 36, .62, 80), (148, -52, 40, .60, -80))):
        r = C.empty(f'AKACHOCHIN_{i + 2}', co); r.location = (x, y, z); r.scale = (k,) * 3; r.rotation_euler = (0, 0, math.radians(rz))
        for ch in red.children: q = ch.copy(); co.objects.link(q); C.parent(q, r); [setattr(q, a_, getattr(ch, a_)) for a_ in ('visible_camera', 'visible_diffuse', 'visible_shadow', 'visible_glossy', 'visible_transmission')]
    for i in range(13):
        x = -156 + i * 26; z = 46.5 + 4.0 * abs(math.sin((i / 12 * 3) * math.pi)) * -1 + 3
        if small is None: small = lantern('GARLAND', 9.5, 4.5, 2.1, 9, 'lcream', 40, .04); r = small
        else:
            r = C.empty(f'GARLAND_{i}', co)
            for ch in small.children: q = ch.copy(); co.objects.link(q); C.parent(q, r)
        r.location = (x, 46., z); r.rotation_euler = (0, 0, math.radians(rng.normal(0, 25)))
    for i, (x, y, z, w, h, k) in enumerate(((-34, 84, 18, 34, 46, .55), (38, 88, 19, 40, 50, .60), (4, 78, 2, 20, 34, .45))): steam_card(co, mats, f'POT_STEAM_{i}', (x, y, z), w, h, (1., .62, .30, 1.), k)
    o = C.mesh_obj('HAZE_WARM', np.array([(-172, 0, -8), (172, 0, -8), (172, 0, 130), (-172, 0, 130)], float), [(0, 1, 2, 3)], co, mats['haze_k'], smooth=False); o.location = (0, 60.6, 0); o.visible_diffuse = o.visible_shadow = o.visible_glossy = o.visible_transmission = False
    # the red moon for the breach: a perfectly round lantern, unit radius, parked out of sight until Stage.red_moon() places it
    V, F, _ = C.revolve(np.stack([np.sin(np.linspace(0, np.pi, 90)) * (1 - .010 * np.abs(np.sin(np.linspace(0, np.pi, 90) * 15))), -np.cos(np.linspace(0, np.pi, 90))], 1), 96); o = C.mesh_obj('RED_MOON', V, F, co, mats['moon']); o.visible_diffuse = o.visible_shadow = False; o.hide_render = True; o.location = (0, 400, -300)
    V, F, _ = ball(2.1, 56, 34); o = C.mesh_obj('RED_HALO', V, F, co, mats['halo']); o.visible_diffuse = o.visible_shadow = o.visible_glossy = False; o.hide_render = True; o.location = (0, 400, -300)


# ---- the window side: cold, deep, mostly dark ---------------------------------------------------------------------------------------------------
def build_window(co, mats, rects):
    b = Batch(co, 'WIN'); wy = -105.; hide = lambda o: (setattr(o, 'visible_diffuse', False), setattr(o, 'visible_shadow', False))
    p = C.mesh_obj('WINDOW', np.array([(-126, 0, -58), (126, 0, -58), (126, 0, 58), (-126, 0, 58)], float), [(3, 2, 1, 0)], co, mats['window'], smooth=False); p.location = (0, wy, 36); hide(p)
    q = C.mesh_obj('WINDOW_SIDE', np.array([(-42, 0, -90), (42, 0, -90), (42, 0, 90), (-42, 0, 90)], float), [(3, 2, 1, 0)], co, mats['window'], smooth=False); q.location = (-170, -54, 0); q.rotation_euler = (0, 0, math.radians(-90)); hide(q)
    q = C.mesh_obj('WINDOW_DOOR', np.array([(206, 0, -30), (274, 0, -30), (274, 0, 88), (206, 0, 88)], float), [(3, 2, 1, 0)], co, mats['window'], smooth=False); q.location = (-171, 270, 0); q.rotation_euler = (0, 0, math.radians(-90)); hide(q)
    for x, w in ((-126, 6), (-76, 3.4), (-25.5, 4.6), (25.5, 4.6), (76, 3.4), (126, 6)): b.add('darkwood', *box(w, 6, 118, -23), loc=(x, wy + 2, 0), smooth=False)
    for z, h in ((-24, 5), (61, 2.8), (93, 13)): b.add('darkwood', *box(256, 7.5, h, z), loc=(0, wy + 2, 0), smooth=False)
    for i in range(5):
        for k in range(1, 3): b.add('darkwood', *box(1.2, 2.6, 30), loc=(-101 + i * 50.4 + (k - 1.5) * 16.6, wy + 1.5, 62.5), smooth=False)      # transom lattice
    for y in (-96, -54, -12): b.add('darkwood', *box(6, 4, 190, -95), loc=(-168, y, 0), smooth=False)
    b.add('darkwood', *box(6, 88, 3, 40), loc=(-168, -54, 0), smooth=False); b.add('darkwood', *box(8, 90, 9, 90), loc=(-168, -54, 0), smooth=False)
    # things on the sill, in silhouette
    for x, n, h in ((-92, 'sake', 27), (-84, 'beer', 20), (-60, 'jar', 14), (44, 'sake', 26), (52, 'stub', 17), (60, 'flask', 12), (98, 'beer', 21)): b.add('tint', *rev(fillet(np.array(BOTTLES[n]) * h, .5, 2), 24)[:2], glow=(.02, .035, .03), loc=(x, wy + 6, -19))
    # sleeping lanterns on the crossbeam, a dark noren outside the door side
    b.flush(mats, diffuse=False, shadow=False)
    o = C.mesh_obj('HAZE_COLD', np.array([(-165, 0, -30), (165, 0, -30), (165, 0, 148), (-165, 0, 148)], float), [(3, 2, 1, 0)], co, mats['haze_w'], smooth=False); o.location = (0, -70, 0); o.visible_diffuse = o.visible_shadow = o.visible_glossy = o.visible_transmission = False


def build_room(co, mats):
    b = Batch(co, 'ROOM'); quad = [(0, 1, 2, 3)]
    b.add('plaster', [(-172, -108, -95), (172, -108, -95), (172, -108, -20), (-172, -108, -20)], quad, smooth=False); b.add('plaster', [(-172, -108, 100), (172, -108, 100), (172, -108, 152), (-172, -108, 152)], quad, smooth=False)
    for s in (-1, 1): b.add('plaster', *box(48, 3, 250, -96), loc=(s * 151, -107, 0), smooth=False)
    b.add('plaster', [(-172, 152, -95), (172, 152, -95), (172, 152, 152), (-172, 152, 152)], quad, smooth=False); b.add('plaster', [(172, -108, -95), (172, 152, -95), (172, 152, 152), (172, -108, 152)], quad, smooth=False); b.add('plaster', [(-173, -108, -95), (-173, 152, -95), (-173, 152, 152), (-173, -108, 152)], quad, smooth=False)
    b.add('plaster', [(-174, -110, 151), (174, -110, 151), (174, 154, 151), (-174, 154, 151)], quad, smooth=False); b.add('floor', [(-174, -110, -95), (174, -110, -95), (174, 154, -95), (-174, 154, -95)], quad, smooth=False)
    for i in range(9): b.add('darkwood', *box(7.5, 262, 10, 140), loc=(-160 + i * 40, 22, 0), smooth=False)
    for y, z in ((-52, 126), (58, 126)): b.add('darkwood', *box(344, 13, 15, z), loc=(0, y, 0), smooth=False)
    for x in (-104, -52, 0, 52, 104): b.add('tint', *rev(fillet([(0, 4), (12, 4), (14.5, 2.5), (14.5, 0), (13, -1.5), (0, -1.5)], .9, 3), 40)[:2], glow=(.20, .022, .014), loc=(x, -50, -44)); b.add('steel', *C.tube([(x, -50, -94), (x, -50, -45)], 2.2, 14)[:2], glow=(.35, .34, .33))
    # drinks fridge in the far corner: the one cold white light in the room
    b.add('tint', *box(3, 46, 120, -95), loc=(170, -70, 0), glow=(.03, .035, .04), smooth=False); L = Batch(co, 'FRIDGE'); u, F = grid(8, 16); g = .25 + .75 * np.abs(np.cos(u[:, 1] * np.pi * 4)) ** 3; L.add('glow', np.stack([np.full(len(u), 168.), -52 - u[:, 0] * 36, -80 + u[:, 1] * 98], 1), F, glow=np.concatenate([g[:, None] * np.array([.42, .62, .72]) * .9, np.full((len(u), 1), .05)], 1)); rng = np.random.default_rng(4)
    for k in range(4):
        for i in range(9): h = 17; L.add('bottle', *rev(np.array(BOTTLES['beer']) * h, 12)[:2], glow=(*[(.35, .16, .03), (.08, .35, .12), (.5, .55, .5)][rng.integers(3)], .25), loc=(165, -54 - i * 4, -78 + k * 24.4))
    b.flush(mats, diffuse=False, shadow=False); L.flush(mats, diffuse=False, shadow=False)


def make_mats():
    S = C.simple_mat; M = {}
    M['counter'] = counter_mat(); M['wet'] = counter_mat('st_wet', True); M['print'] = atlas_mat(); M['glow'] = glow_mat(); M['bottle'] = bottle_mat(); M['steam'] = steam_mat(); M['darkwood'] = dark_wood_mat(); M['window'] = window_mat()
    M['tint'] = tint_mat('st_tint', .38); M['steel'] = tint_mat('st_steel', .27, 1.); M['lacquer'] = tint_mat('st_lacquer', .30, 0., 1.); M['gold'] = tint_mat('st_gold', .25, 1.); M['plastic'] = tint_mat('st_plastic', .25, 0., .5); M['boxwood'] = None
    M['lred'] = lantern_mat('st_lantern_red', 'lantern_red', 30, 21); M['lcream'] = lantern_mat('st_lantern_cream', 'lantern_cream', 9.5, 9, hot=(1., .40, .10), base=.55, hotk=.8)
    M['haze_k'] = haze_mat('st_haze_k', (1., .27, .05), .040, (16., 40.), (8., 120.)); M['haze_w'] = haze_mat('st_haze_w', (.10, .42, .62), .010, (48., 46.), (-20., 130.))
    m = Mat_('st_moon'); x, y, z = xyz(m, m.coord('Object')); f = m.node('LayerWeight', Blend=.5)['Facing']; p = m.math('ABSOLUTE', m.math('SUBTRACT', m.math('FRACT', m.math('MULTIPLY', m.math('ARCCOSINE', m.math('MULTIPLY', z, .9999)), 15 / math.pi)), .5)); hoop = m.maprange(p, .38, .49, 1., .62, True); n = m.node('TexNoise', Vector=m.coord('Object'), Scale=1.6, Detail=5)['Fac']
    e = m.ramp(f, [(0, (1., .060, .012)), (.36, (1., .024, .009)), (.72, (.72, .007, .007)), (1., (.24, .002, .004))]); m.surface(m.node('Emission', Color=e, Strength=m.math('MULTIPLY', m.math('MULTIPLY', hoop, m.math('MULTIPLY_ADD', n, .5, .75)), ctl(m, 'st_moon')))['Emission']); M['moon'] = no_nee(m)
    m = Mat_('st_glint'); z = xyz(m, m.coord('Object'))[2]; h = m.math('MULTIPLY', m.math('ADD', z, 2.), 1 / 9.); e = m.math('POWER', 2.718, m.math('MULTIPLY', m.math('MULTIPLY', h, h), -1.)); f = m.maprange(m.node('LayerWeight', Blend=.5)['Facing'], .1, .9, 1., .1, True); m.surface(m.node('Emission', Color=(1., .15, .022), Strength=m.math('MULTIPLY', m.math('MULTIPLY', e, f), m.math('MULTIPLY', ctl(m, 'st_lantern'), 3.6)))['Emission']); M['glint'] = no_nee(m)
    m = Mat_('st_halo'); g = m.node('NewGeometry'); f = m.node('LayerWeight', Blend=.5)['Facing']; k = m.math('POWER', m.math('SUBTRACT', 1., f), 3.4); k = m.math('MULTIPLY', k, m.math('SUBTRACT', 1., g['Backfacing'])); a = m.nt.nodes.new('ShaderNodeAddShader'); m.nt.links.new(m.node('BsdfTransparent')['BSDF'], a.inputs[0]); m.nt.links.new(m.node('Emission', Color=(1., .040, .010), Strength=m.math('MULTIPLY', m.math('MULTIPLY', k, ctl(m, 'st_moon')), .30))['Emission'], a.inputs[1]); m.surface(a.outputs[0]); M['halo'] = no_nee(m)
    m = Mat_('st_porcelain'); uv = m.coord('UV'); u, v, _ = xyz(m, uv); k = tex(m, 'raimon', vec(m, m.math('MULTIPLY', u, 14.), m.math('MULTIPLY', m.math('SUBTRACT', v, .445), 14.)), 'Non-Color')['Color']; band = m.math('MULTIPLY', m.math('GREATER_THAN', v, .452), m.math('LESS_THAN', v, .508)); ln = m.math('ADD', m.math('LESS_THAN', m.math('ABSOLUTE', m.math('SUBTRACT', v, .440)), .0045), m.math('LESS_THAN', m.math('ABSOLUTE', m.math('SUBTRACT', v, .519)), .0045)); f = m.math('MINIMUM', m.math('ADD', m.math('MULTIPLY', band, m.node('RGBToBW', Color=k)['Val']), ln), 1.)
    a = m.attr('glow'); m.bsdf(**{'Base Color': m.mix(m.math('MULTIPLY', f, a['Alpha']), a['Color'], (.44, .05, .03)), 'Roughness': .22, 'Coat Weight': 1., 'Coat Roughness': .05}); M['bowlware'] = m.mat
    m = Mat_('st_soyglass'); f = m.node('LayerWeight', Blend=.42)['Facing']; m.bsdf(**{'Base Color': (.012, .004, .002), 'Roughness': .04, 'Coat Weight': 1., 'Coat Roughness': .015, 'Emission Color': m.ramp(f, [(0, (0, 0, 0)), (.55, (.02, .004, .001)), (.82, (.35, .07, .010)), (1., (.15, .03, .005))]), 'Emission Strength': m.math('MULTIPLY', ctl(m, 'st_kitchen'), .55)}); M['soyglass'] = no_nee(m)
    m = Mat_('st_oil'); z = xyz(m, m.coord('Object'))[2]; m.bsdf(**{'Base Color': m.ramp(m.maprange(z, .4, 3.9), [(0, (.55, .012, .001)), (.45, (.90, .055, .004)), (1., (1., .15, .012))]), 'Roughness': .0, 'IOR': 1.30, 'Transmission Weight': 1., 'Specular IOR Level': .5, 'Emission Color': m.ramp(m.maprange(z, .4, 3.9), [(0, (.10, .002, .0)), (.35, (.55, .020, .001)), (1., (1., .10, .008))]), 'Emission Strength': m.math('MULTIPLY', ctl(m, 'st_kitchen'), .045)}); M['oil'] = no_nee(m)
    m = Mat_('st_chili'); n = m.node('TexVoronoi', Vector=m.coord('Object'), Scale=5.)['Color']; m.bsdf(**{'Base Color': m.mix(m.node('RGBToBW', Color=n)['Val'], (.20, .008, .003), (.75, .09, .015)), 'Roughness': .4, 'Emission Color': (.8, .03, .003), 'Emission Strength': .015}); M['chili'] = no_nee(m)
    m = Mat_('st_clearglass'); f = m.node('Fresnel', IOR=1.45)['Fac']; g = m.node('BsdfGlossy', Color=(1, 1, 1), Roughness=.02)['BSDF']; t = m.node('BsdfTransparent', Color=(.97, .97, .96))['BSDF']; m.surface(m.mixshader(f, t, g)); M['clear'] = m.mat
    m = Mat_('st_glaze'); P = m.coord('Object'); z = xyz(m, P)[2]; n = m.node('TexNoise', Vector=P, Scale=1.6, Detail=5, Roughness=.6)['Fac']; drip = m.math('ADD', z, m.math('MULTIPLY', m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (1., 1., .15)), Scale=1.1, Detail=3)['Fac'], 3.4)); body = m.mix(n, (.085, .15, .155), (.22, .31, .29)); m.bsdf(**{'Base Color': m.mix(m.maprange(drip, 6.6, 7.6, 0., 1., True), m.mix(n, (.17, .085, .045), (.30, .17, .10)), body), 'Roughness': .30, 'Coat Weight': .9, 'Coat Roughness': .07, 'Normal': m.bump(n, .25, .06)}); M['glaze'] = m.mat
    M['tea'] = S('st_tea', (.16, .20, .03), .03, **{'Coat Weight': 1., 'Coat Roughness': .01}); M['enamel'] = S('st_enamel', (.018, .05, .045), .25, **{'Coat Weight': 1.}); M['plaster'] = S('st_plaster', (.030, .024, .020), .8); M['floor'] = S('st_floor', (.022, .018, .017), .28)
    m = Mat_('st_indigo'); uv = m.coord('UV'); u, v, _ = xyz(m, uv); a = m.math('MULTIPLY', u, 9.); r = m.math('FLOOR', m.math('MULTIPLY', v, 7.)); cx = m.math('SUBTRACT', m.math('FRACT', m.math('ADD', a, m.math('MULTIPLY', m.math('FRACT', m.math('MULTIPLY', r, .5)), 1.))), .5); cy = m.math('FRACT', m.math('MULTIPLY', v, 7.)); d = m.math('SQRT', m.math('ADD', m.math('MULTIPLY', cx, cx), m.math('MULTIPLY', m.math('MULTIPLY', cy, cy), .30))); w = m.math('GREATER_THAN', m.math('SINE', m.math('MULTIPLY', d, 42.)), .25); m.bsdf(**{'Base Color': m.mix(w, (.012, .025, .11), (.42, .50, .58)), 'Roughness': .2, 'Coat Weight': 1., 'Coat Roughness': .04}); M['indigo'] = m.mat
    m = Mat_('st_boxwood'); P = m.coord('Object'); w = m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (3.2, 3.2, .16)), Scale=1., Detail=5, Roughness=.62)['Fac']; e = m.node('TexNoise', Vector=P, Scale=.5, Detail=3)['Fac']; m.bsdf(**{'Base Color': m.mix(m.math('MULTIPLY', w, m.math('MULTIPLY_ADD', e, 1.4, .2)), (.055, .022, .010), (.25, .115, .048)), 'Roughness': .42, 'Coat Weight': .35, 'Coat Roughness': .2, 'Normal': m.bump(w, .35, .05)}); M['boxwood'] = m.mat
    m = Mat_('st_brand'); T = tex(m, 'atlas', m.coord('UV'))['Color']; bw = m.math('MULTIPLY', m.node('RGBToBW', Color=T)['Val'], 1.05); m.surface(m.mixshader(m.maprange(bw, .30, .75, .88, 0.), m.node('BsdfTransparent')['BSDF'], m.node('BsdfDiffuse', Color=(.014, .006, .003))['BSDF'])); M['brand'] = m.mat
    m = Mat_('st_sticks'); a = m.attr('glow')['Color']; u, v, _ = xyz(m, m.coord('UV')); n = m.node('TexNoise', dict(noise_dimensions='2D'), Vector=vec(m, m.math('MULTIPLY', u, 1.), m.math('MULTIPLY', v, .16)), Scale=1.3, Detail=5, Roughness=.65)['Fac']; m.bsdf(**{'Base Color': m.mix(m.maprange(n, .35, .7, 0., 1.), a, m.vmath('SCALE', a, .62)), 'Roughness': .55}); M['sticks'] = m.mat
    m = Mat_('st_bamboo'); P = m.coord('Object'); n = m.node('TexNoise', Vector=m.vmath('MULTIPLY', P, (2., .15, 2.)), Scale=2., Detail=4)['Fac']; m.bsdf(**{'Base Color': m.mix(n, (.17, .085, .025), (.42, .25, .09)), 'Roughness': .35, 'Coat Weight': .5}); M['bamboo'] = m.mat
    m = Mat_('st_towel'); P = m.coord('Object'); n = m.math('ADD', m.math('MULTIPLY', m.node('TexNoise', Vector=P, Scale=7., Detail=3)['Fac'], .6), m.node('TexVoronoi', Vector=P, Scale=13.)['Distance']); u = m.math('ABSOLUTE', m.math('SUBTRACT', m.node('SeparateXYZ', Vector=m.coord('UV'))['X'], .5)); w = m.math('ADD', m.math('COMPARE', u, .345, .017), m.math('COMPARE', u, .392, .008)); m.bsdf(**{'Base Color': m.mix(w, (.56, .53, .47), (.035, .065, .20)), 'Roughness': .95, 'Normal': m.bump(n, .8, .09), 'Sheen Weight': .3}); M['towel'] = m.mat; return M


def build():
    """Paint the textures, model the set, write build/assets/stage.blend."""
    import subprocess, time
    if not os.path.exists(os.path.join(TEX, 'rivulets.png')) or 'fresh' in sys.argv: subprocess.run([os.path.join(ROOT, '.venv', 'bin', 'python'), os.path.abspath(__file__)], check=True)
    t = time.time(); C.reset(); rects = json.load(open(os.path.join(TEX, 'atlas.json'))); root = C.coll('STAGE'); sub = {k: C.coll('STAGE_' + k, root) for k in ('counter', 'kitchen', 'window', 'room')}; M = make_mats()
    build_counter(sub['counter'], M, rects); build_kitchen(sub['kitchen'], M, rects); build_window(sub['window'], M, rects); build_room(sub['room'], M)
    tris = {k: sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in c.objects if o.type == 'MESH') for k, c in sub.items()}; print('[stage] triangles', tris, 'total', sum(tris.values()), 'objects', len(root.all_objects)); C.save_asset('stage', root); print(f'[stage] built in {time.time()-t:.1f}s')


# ======================================================================================================================
# 3.  LIGHT
# ======================================================================================================================
FOCUS = np.array([0., -3.3, 8.6])                       # the rigs are drawn around the frog on his pad; Stage.follow() moves them
# name: (shape, visible in reflections, travels with the subject)
LIGHTS = dict(KEY=('DISK', True, True), LAMP=('DISK', False, False), GLINT=('ELLIPSE', True, False), RIM_L=('ELLIPSE', True, True), RIM_R=('ELLIPSE', True, True), KICK=('DISK', True, True), KICK2=('DISK', True, True), FILL=('DISK', False, True), BOUNCE=('DISK', False, True), KIT=('DISK', False, False), SLASH_L=('ELLIPSE', True, False), SLASH_R=('ELLIPSE', True, False), COLD=('DISK', False, False), EYE=('DISK', True, True), BAR=('DISK', False, False))
WARM, TUNG, TEAL, ICE, MAGENTA, BROTH, MOONRED = (1., .60, .30), (1., .50, .19), (.15, .50, .96), (.42, .68, 1.), (1., .12, .46), (1., .50, .13), (1., .10, .03)


def rig(**o):
    """A mood = a value for every channel. pos/aim in world cm, size = diameter (or (w, h)), W = watts (irradiance ~ W / (pi d^2))."""
    r = {'KEY.pos': (-16., -9., 24.), 'KEY.aim': (0., -3., 8.), 'KEY.size': (13., 13.), 'KEY.color': WARM, 'KEY.W': 5400.,
         'LAMP.pos': (12., 36., 25.), 'LAMP.aim': (0., 0., 7.), 'LAMP.size': (24., 24.), 'LAMP.color': TUNG, 'LAMP.W': 5200.,
         'GLINT.pos': (13., 40., 25.), 'GLINT.aim': (0., -4., 7.), 'GLINT.size': (11., 15.), 'GLINT.color': (1., .40, .12), 'GLINT.W': 1500.,
         'RIM_L.pos': (-32., -14., 19.), 'RIM_L.aim': (0., -3., 8.), 'RIM_L.size': (7., 26.), 'RIM_L.color': TEAL, 'RIM_L.W': 2600.,
         'RIM_R.pos': (34., -18., 21.), 'RIM_R.aim': (0., -3., 8.), 'RIM_R.size': (7., 26.), 'RIM_R.color': MAGENTA, 'RIM_R.W': 500.,
         'KICK.pos': (23., 13., 16.), 'KICK.aim': (0., -3., 8.6), 'KICK.size': (8., 8.), 'KICK.color': ICE, 'KICK.W': 2400.,
         'KICK2.pos': (-23., 14., 15.), 'KICK2.aim': (0., -3., 8.8), 'KICK2.size': (8., 8.), 'KICK2.color': (1., .52, .22), 'KICK2.W': 2400.,
         'FILL.pos': (8., -34., 24.), 'FILL.aim': (0., -2., 7.), 'FILL.size': (40., 40.), 'FILL.color': (1., .82, .66), 'FILL.W': 300.,
         'BOUNCE.pos': (0., -7.4, 6.9), 'BOUNCE.aim': (0., -2.6, 10.4), 'BOUNCE.size': (6., 6.), 'BOUNCE.color': BROTH, 'BOUNCE.W': 36.,
         'KIT.pos': (0., 66., 92.), 'KIT.aim': (0., 84., 0.), 'KIT.size': (90., 90.), 'KIT.color': WARM, 'KIT.W': 16000.,
         'SLASH_L.pos': (-52., -84., 128.), 'SLASH_L.aim': (0., -14., 22.), 'SLASH_L.size': (44., 80.), 'SLASH_L.color': TEAL, 'SLASH_L.W': 5000.,
         'SLASH_R.pos': (56., -82., 128.), 'SLASH_R.aim': (0., -14., 22.), 'SLASH_R.size': (40., 80.), 'SLASH_R.color': MAGENTA, 'SLASH_R.W': 2500.,
         'COLD.pos': (-20., -98., 96.), 'COLD.aim': (10., 10., 150.), 'COLD.size': (60., 60.), 'COLD.color': (.16, .52, .72), 'COLD.W': 40000.,
         'EYE.pos': (-9., -34., 17.), 'EYE.aim': (0., -3.3, 9.6), 'EYE.size': (5., 5.), 'EYE.color': (1., .86, .70), 'EYE.W': 900.,
         'BAR.pos': (0., 8., 82.), 'BAR.aim': (4., -4., 0.), 'BAR.size': (70., 70.), 'BAR.color': WARM, 'BAR.W': 26000.,
         'st_kitchen': .85, 'st_lantern': 1., 'st_window': .8, 'st_haze': 1., 'st_moon': 0., 'st_rain': 1.,
         'st_amb_warm': (.050, .024, .010), 'st_amb_cool': (.012, .020, .036), 'st_amb_top': (.007, .008, .012), 'st_amb': 1.}
    bad = [k for k in o if k.replace('__', '.') not in r]; assert not bad, bad; r.update({k.replace('__', '.'): v for k, v in o.items()}); return r


STEEL, HOT = (.80, .90, 1.), (1., .24, .05)
MOODS = dict(
    # home: amber pool of light, one cool edge to remind us of the rain
    calm=rig(),
    # the lamp gutters, the cold side wins
    dread=rig(GLINT__W=700., BAR__W=5000., KEY__W=1100., KEY__color=(1., .66, .38), LAMP__W=1500., RIM_L__W=4600., RIM_R__W=600., KICK__W=3000., KICK2__W=1500., KICK2__color=TEAL, FILL__W=220., FILL__color=(.55, .72, 1.), SLASH_L__W=16000., SLASH_R__W=5000., COLD__W=90000., BOUNCE__W=12.,
              st_kitchen=.28, KIT__W=4000., st_lantern=.50, st_window=1.0, st_amb_warm=(.012, .009, .008), st_amb_cool=(.012, .028, .044)),
    # neon against night. Facing the enemy: teal and magenta edges. Facing him: cold light on his face, the hot lantern burning round his outline
    threat=rig(GLINT__W=900., BAR__W=9000., KEY__pos=(-15., -22., 20.), KEY__W=2000., KEY__color=(.92, .82, 1.), LAMP__W=2400., RIM_L__W=7200., RIM_R__W=1800., KICK__W=9000., KICK__color=HOT, KICK2__W=5200., KICK2__color=(1., .34, .10), FILL__W=170., FILL__color=(.64, .66, 1.), SLASH_L__W=24000., SLASH_R__W=17000., COLD__W=110000., BOUNCE__W=14.,
               st_kitchen=.42, KIT__W=6000., st_lantern=.80, st_window=.9, st_haze=1.4, st_amb_warm=(.018, .010, .009), st_amb_cool=(.015, .024, .048)),
    # the same clash with the key back up so every pose reads at speed
    fight=rig(BAR__W=26000., KEY__pos=(-13., -13., 24.), KEY__W=6000., LAMP__W=5200., RIM_L__W=6000., RIM_R__W=1500., KICK__W=8000., KICK__color=(1., .36, .10), KICK2__W=5200., KICK2__color=ICE, FILL__W=300., FILL__color=(.60, .74, 1.), SLASH_L__W=20000., SLASH_R__W=13000., COLD__W=80000.,
              st_kitchen=.80, KIT__W=15000., st_lantern=1., st_window=1.0, st_haze=1.2, st_amb_warm=(.036, .019, .012), st_amb_cool=(.014, .028, .046)),
    # under the broth: one shaft from above, amber everywhere else
    deep=rig(KEY__pos=(-2., -1., 30.), KEY__aim=(0., -3., 2.), KEY__size=(9., 9.), KEY__color=(1., .52, .15), KEY__W=5200., LAMP__W=1500., RIM_L__W=500., RIM_L__color=(1., .60, .22), RIM_R__W=300., RIM_R__color=(1., .40, .10), KICK__W=900., KICK__color=(1., .62, .25), KICK2__W=600., FILL__W=120., FILL__color=(1., .5, .2), BOUNCE__W=0.,
             st_kitchen=.3, st_lantern=.4, st_window=.3, st_amb_warm=(.22, .085, .016), st_amb_cool=(.13, .048, .008), st_amb_top=(.60, .27, .06)),
    # out of the soup, the moon behind him: silhouette first, then the wet edges, then the face
    heroic=rig(GLINT__W=0., BAR__W=4000., KEY__W=1600., LAMP__pos=(0., 26., 15.), LAMP__aim=(0., -3., 10.), LAMP__color=(1., .14, .045), LAMP__W=11000., RIM_L__W=5200., RIM_R__W=1000., RIM_R__color=(1., .30, .10), KICK__W=8000., KICK__color=(1., .30, .08), KICK2__W=9500., KICK2__color=(.34, .74, 1.), FILL__W=300., FILL__color=(.45, .68, 1.), BOUNCE__W=30.,
               st_kitchen=.15, KIT__W=500., st_lantern=.35, st_moon=.62, st_window=.7, st_haze=1.6, st_amb_warm=(.050, .012, .006), st_amb_cool=(.010, .022, .040)),
    # it is over: gold from behind, clean cool air on his face
    victory=rig(BAR__W=30000., KEY__W=5400., KEY__color=(1., .70, .44), LAMP__pos=(-8., 36., 24.), LAMP__W=9500., LAMP__color=(1., .52, .19), RIM_L__W=3800., RIM_L__color=(.30, .66, 1.), RIM_R__W=900., RIM_R__color=(1., .42, .22), KICK__W=8000., KICK__color=(1., .50, .18), KICK2__W=7000., KICK2__color=(1., .58, .24), FILL__W=760., FILL__color=(.74, .85, 1.),
                st_kitchen=.95, st_lantern=1.05, st_window=.6, st_amb_warm=(.055, .026, .010), st_amb_cool=(.013, .021, .034)),
    # steel in the air
    fork=rig(GLINT__W=1000., BAR__W=16000., KEY__W=2300., LAMP__W=3000., RIM_L__W=4600., RIM_L__color=STEEL, RIM_R__W=2600., RIM_R__color=STEEL, KICK__W=6200., KICK__color=STEEL, KICK2__W=5200., KICK2__color=STEEL, FILL__W=360., FILL__color=(.70, .82, 1.),
             st_kitchen=.50, KIT__W=8000., st_lantern=.75, st_window=.8, st_amb_warm=(.024, .015, .012), st_amb_cool=(.017, .025, .037)))


# The film's light plan: one entry per shot, run by Stage.apply(shot) after the shot is built. st = Stage, S = kaeru.shot.Shot (S.cam, S._frog, S._sticks, S.dur).
PLAN = {}
def plan(*ids):
    def deco(fn): [PLAN.__setitem__(i, fn) for i in ids]; return fn
    return deco


@plan('s01')
def _(st, S): st.set(LAMP__W=8200., KEY__W=3200.)                                # macro in the soup: light it from behind so every bead of fat has a rim


@plan('s03')
def _(st, S): st.set(KEY__pos=(-20., -4.5, 21.), KEY__W=6800., FILL__W=130., BOUNCE__W=16., RIM_L__W=4200., KICK2__W=8500.)      # his portrait: half the face in lantern light, half in shadow, a hot edge from behind


@plan('s04')
def _(st, S):                                                                             # the broth is a black mirror: a red lantern hangs exactly behind his upside-down reflection, and the rings break it
    st.set(KEY__W=800., KEY__color=(1., .50, .20), BOUNCE__W=0., FILL__W=50., FILL__color=(1., .7, .5), GLINT__W=0., RIM_L__W=1500., RIM_R__W=250., KICK2__W=500.); st.mirror(S.cam, S._frog, [S._sticks.coll] if S._sticks is not None and hasattr(S._sticks, 'coll') else (), hold=24)
    st.set(f=(0, 40), KEY__W=260., FILL__W=30.); st.thump(0, .5); st.thump(24, .9)      # the lamps stutter with each footfall and never quite recover


@plan('s09')
def _(st, S): st.show('TEA_STEAM', False)                                                  # the tracking camera flies through it


@plan('s05')
def _(st, S): st.set(st_window=9., EYE__W=0.); st.lightning(23, .4)                                 # the camera has its back to the window: turn it up and the whole neon street, with the two sticks in it, lies in his cornea


@plan('s06')
def _(st, S): st.lightning(119, .8, side=1)                                                  # the jaws open against a white sky


@plan('s10')
def _(st, S):
    fr = S._frog; at = lambda f: fr.blade(int(min(max(f, 0), S.dur - 1)), .55)
    for i, f in enumerate((12, 24, 36)): st.flash(f, at(f), (1., .62, .28), 520. + 160 * i, 5, size=.25)
    r = np.random.default_rng(3); [st.flash(int(f), at(f), (1., .55, .22), float(r.uniform(90, 380)), 3, size=.25) for f in range(48, 72, 3)]


@plan('s11')
def _(st, S): st.lightning(100, .7)


@plan('s12')
def _(st, S):
    st.time(0., .25); fr = S._frog; at = lambda f: fr.blade(int(min(max(f, 0), S.dur - 1)), .7); r = np.random.default_rng(5)
    for f in range(48, 84, 3): st.flash(f, at(f), (1., .60, .26), float(r.uniform(120, 420)), 4, size=.25)


@plan('s14')
def _(st, S): st.set(LAMP__W=6500.); st.show('MENU', False)                             # noodles and steam against the light; the menu card would be a black notch at the edge of frame


@plan('s16')
def _(st, S):                                                                             # silhouette first, then the wet edges, then the face
    st.red_moon(S.cam, S._frog, size=1.05, hold=64); k = MOODS['heroic']; st.set(KEY__W=120., FILL__W=60.); st.set(f=(34, 74), KEY__W=3400., FILL__W=k['FILL.W'])
    st.flash(72, lambda f: S._frog.blade(int(min(max(f, 0), S.dur - 1)), .9), (1., .85, .7), 420., 9, attack=3, size=.2)


@plan('s20')
def _(st, S): st.gleam(34, 62, S._frog.world('head', 40, (0, -.8, 2.4)), cam=S.cam_M[40][:3, 3])


class Stage:
    """The set and its lights.

        S = Stage.load('calm')                       # append the set, light it
        S.mood('threat', f=(60, 96), rim=1.2)        # cross-fade to another mood, with knobs
    Every call takes effect at once (channels are re-baked over S.frames)."""

    # -- setup ---------------------------------------------------------------------------------------------------------------------
    def __init__(s, coll, frames=None):
        q = bpy.context.scene; frames = frames or ((q.frame_start - 3, q.frame_end + 3) if q.frame_end - q.frame_start < 2000 else (-4, 260)); s.coll = coll; s.frames = (int(frames[0]), int(frames[1])); s.ob = {o.name: o for o in coll.all_objects}; s.sc = bpy.context.scene; s.T = {}; s.mul, s.add = {}, {}; s.dirty = set(); s.offset = A.Track([(-1e6, (0., 0., 0.), 'hold')]); s.name = None; s.nflash = 0; s.hold = False; s.lights = {}
        s.co = C.coll('STAGE_LIGHTS', coll)
        for k, v in CTL.items(): s.sc['' + k] = float(v)
        s.time()
        for k, (shape, gloss, _) in LIGHTS.items(): s.lights[k] = s._light(k, shape, gloss)
        s._world(); [setattr(s.lights[k], 'visible_diffuse', False) for k in ('SLASH_L', 'SLASH_R', 'EYE', 'GLINT')]
        # who receives what. The varnish takes the key's light but never mirrors a studio lamp; the box of chopsticks stands in the dark
        table = [o for o in s._sub('counter').objects if o.name.startswith(('COUNTER', 'WATER'))]; army = [o for o in s._sub('counter').objects if o.name.startswith('ARMY')]
        o = bpy.data.objects.new('L_KEY_TABLE', s.lights['KEY'].data); s.co.objects.link(o); C.parent(o, s.lights['KEY']); o.visible_camera = o.visible_glossy = o.visible_transmission = False; s._link(o, table)
        s._link(s.lights['KIT'], [q for q in s._sub('kitchen').objects if q.type == 'MESH']); s._link(s.lights['COLD'], [q for n in ('room', 'window') for q in s._sub(n).objects if q.type == 'MESH' and not q.name.startswith(('WINDOW', 'HAZE'))])
        kit = [q for n in ('kitchen', 'room') for q in s._sub(n).objects if q.type == 'MESH']
        for k in ('KEY', 'RIM_L', 'RIM_R', 'KICK', 'KICK2'): s._link(s.lights[k], table + army + (kit if k == 'KEY' else []), 'EXCLUDE')
        s._link(s.lights['FILL'], kit, 'EXCLUDE')
        s._link(s.lights['BAR'], [q for q in s._sub('counter').objects if q.type == 'MESH' and q not in army])
        s._link(s.lights['EYE'], [s.ob['RED_MOON']])                                # until follow(frog) hands it the frog
        s._link(s.lights['LAMP'], army, 'EXCLUDE'); s._link(s.lights['GLINT'], table + army, 'EXCLUDE'); [s._link(s.lights[k], table, 'EXCLUDE') for k in ('SLASH_L', 'SLASH_R')]

    @staticmethod
    def _link(light, objs, state='INCLUDE'):
        c = bpy.data.collections.new('LL_' + light.name); [c.objects.link(o) for o in objs]; light.light_linking.receiver_collection = c
        for q in c.collection_objects: q.light_linking.link_state = state

    def _sub(s, name): return next(c for c in s.coll.children_recursive if c.name.startswith('STAGE_' + name))

    @classmethod
    def load(cls, mood='calm', frames=None, **knobs):
        with bpy.data.libraries.load(os.path.join(C.ASSETS, 'stage.blend'), link=False) as (src, dst): dst.collections = ['STAGE']      # (its child collections come along)
        c = dst.collections[0]; bpy.context.scene.collection.children.link(c); s = cls(c, frames); s.mood(mood, **knobs); s.flicker(); return s

    def _light(s, name, shape='DISK', gloss=True, soft=True):
        L = bpy.data.lights.new('L_' + name, 'AREA'); L.shape = shape; L.use_shadow = True; o = bpy.data.objects.new('L_' + name, L); s.co.objects.link(o); o.visible_camera = False; o.visible_glossy = gloss; o.visible_transmission = False
        if soft:                                         # falls off towards its edge: reflections read as a lamp or a wet window, never as a hard card
            nt = L.node_tree if L.node_tree else None
            if nt is None: L.use_nodes = True; nt = L.node_tree
            em = next(n for n in nt.nodes if n.type == 'EMISSION'); tc = nt.nodes.new('ShaderNodeTexCoord'); sub = nt.nodes.new('ShaderNodeVectorMath'); sub.operation = 'SUBTRACT'; sub.inputs[1].default_value = (.5, .5, 0); ln = nt.nodes.new('ShaderNodeVectorMath'); ln.operation = 'LENGTH'; mr = nt.nodes.new('ShaderNodeMapRange'); mr.interpolation_type = 'SMOOTHSTEP'
            for i, v in enumerate((0, .12, .5, 2.2, .0)): mr.inputs[i].default_value = v
            nt.links.new(tc.outputs['UV'], sub.inputs[0]); nt.links.new(sub.outputs[0], ln.inputs[0]); nt.links.new(ln.outputs['Value'], mr.inputs[0]); nt.links.new(mr.outputs[0], em.inputs['Strength'])
        return o

    def _world(s):
        """Ambient light the camera never sees directly (the room hides it): warm from the kitchen, cool from the window, dark from above."""
        m = C.Mat('st_world', kind='world'); d = m.coord('Generated'); x, y, z = xyz(m, d); w = m.maprange(y, -.75, .75, 0., 1., True); at = lambda n: m.node('Attribute', dict(attribute_type='VIEW_LAYER', attribute_name=n))['Color']
        for k in ('st_amb_warm', 'st_amb_cool', 'st_amb_top'): s.sc[k] = [0., 0., 0.]
        s.sc['st_amb'] = 1.; c = m.mix(w, at('st_amb_cool'), at('st_amb_warm')); c = m.mix(m.maprange(z, .15, .9, 0., 1., True), c, at('st_amb_top')); m.surface(m.node('Background', Color=c, Strength=m.math('MULTIPLY', ctl(m, 'st_amb'), 1.))['Background']); s.sc.world = m.mat
        try: m.mat.cycles.sampling_method = 'MANUAL'; m.mat.cycles.sample_map_resolution = 64
        except Exception: pass

    def time(s, start=0., speed=1.):
        """Clock of everything that lives (rain, steam, flicker): starts at `start` seconds, runs at `speed` (.25 = slow motion)."""
        C.bake_curve(s.sc, '["st_time"]', 0, [-2400, 24000], [start - 100. * speed, start + 1000. * speed]); return s

    # -- channels --------------------------------------------------------------------------------------------------------------------
    def set(s, f=None, ease='io', **ch):
        """Set raw channels, now or as a move over f=(f0, f1): S.set(KEY__W=900, st_kitchen=.4, f=(10, 30)). '__' stands for '.'."""
        for k, v in ch.items():
            k = k.replace('__', '.'); v = tuple(map(float, v)) if hasattr(v, '__len__') else float(v)
            if f is None or k not in s.T: s.T[k] = A.Track([(-1e6, v, 'hold')])
            else: s.T[k].move(f[0], f[1], v, ease)
            s.dirty.add(k)
        s._bake(); return s

    def get(s, k, f=0.): return s.T[k.replace('__', '.')](f)

    def mood(s, name, f=None, key=1., rim=1., fill=1., kitchen=1., window=1., lamp=1., ease='io', **over):
        """calm dread threat fight deep heroic victory fork. Knobs multiply: key (KEY), rim (RIM_L, RIM_R, KICK), fill (FILL, BOUNCE, ambient), lamp (warm back light),
        kitchen / window (how bright the backgrounds are). f=(f0,f1) cross-fades from whatever is on. Extra keywords are raw channels, e.g. KEY__pos=(..)."""
        r = dict(MOODS[name]); K = {'KEY.W': key, 'RIM_L.W': rim, 'RIM_R.W': rim, 'KICK.W': rim, 'KICK2.W': rim, 'FILL.W': fill, 'BOUNCE.W': fill, 'st_amb': fill, 'LAMP.W': lamp, 'GLINT.W': lamp, 'EYE.W': key, 'BAR.W': kitchen, 'st_kitchen': kitchen, 'KIT.W': kitchen, 'st_lantern': kitchen, 'st_window': window}
        for k, m in K.items(): r[k] *= m
        r.update({k.replace('__', '.'): v for k, v in over.items()}); s.name = name; [setattr(c, 'hide_render', name == 'deep') for c in s.coll.children if c.name.startswith('STAGE_') and not c.name.startswith('STAGE_LIGHTS')]; h, s.hold = s.hold, True; s.set(f, ease, **r); s.hold = h; s._bake(); return s

    def move_key(s, pos=None, aim=None, size=None, watts=None, color=None, f=None, light='KEY', ease='io'):
        """Re-place the key (or any light by name), optionally as a move over f=(f0,f1)."""
        ch = dict(pos=pos, aim=aim, size=None if size is None else (size if hasattr(size, '__len__') else (size, size)), color=color, W=watts); return s.set(f, ease, **{f'{light}.{k}': v for k, v in ch.items() if v is not None})

    def _path(s, x, bone='chest'):
        """A point, a function of the frame, an animated object (the camera) or a FrogRig -> function of the frame giving a world position, safe outside the shot."""
        lo, hi = s.sc.frame_start, s.sc.frame_end; cl = lambda f: min(max(f, lo), hi)
        if isinstance(x, bpy.types.Object):
            bag = C._bag(x) if x.animation_data and x.animation_data.action else None; fc = [bag.fcurves.find('location', index=i) if bag else None for i in range(3)]; p0 = tuple(x.location); return lambda f: np.array([c.evaluate(cl(f)) if c else p0[i] for i, c in enumerate(fc)])
        if hasattr(x, 'world'): return lambda f: x.world(bone, int(cl(f)))
        if callable(x): return lambda f: np.asarray(x(int(cl(f))), float)
        return lambda f: np.asarray(x, float)

    def follow(s, point, f=None, ease='io'):
        """Carry the subject lights (KEY, RIMs, KICKs, FILL, BOUNCE) along with the frog. `point` = his FrogRig (best: S.follow(frog) after baking him), or where his chest is, or a function f -> point.
        Without it they stay aimed at the pad."""
        if getattr(point, 'coll', None) is not None: s._link(s.lights['EYE'], [o for o in list(point.coll.all_objects) if o.type == 'MESH'])      # the catch light belongs to his eyes alone
        if callable(point) or hasattr(point, 'world'): F = s._path(point); fr = np.arange(s.frames[0], s.frames[1] + 1); s.offset = A.Track([(float(q), tuple(np.asarray(F(q), float) - FOCUS), 'lin') for q in fr])
        else:
            v = tuple(np.asarray(point, float) - FOCUS)
            if f is None: s.offset = A.Track([(-1e6, v, 'hold')])
            else: s.offset.move(f[0], f[1], v, ease)
        s.dirty |= {f'{k}.pos' for k in LIGHTS}; s._bake(); return s

    # -- evaluation ---------------------------------------------------------------------------------------------------------------------
    def value(s, k, f):
        v = s.T[k](f)
        for fn in s.mul.get(k, []): v = v * fn(f)
        for fn in s.add.get(k, []): v = v + fn(f)
        return v

    def _bake(s):
        if s.hold or not s.dirty: return
        fr = np.arange(s.frames[0], s.frames[1] + 1); D, s.dirty = s.dirty, set(); moved = set()
        for k in sorted(D):
            if k.split('.')[0] in LIGHTS and k.endswith(('.pos', '.aim')): moved.add(k.split('.')[0]); continue
            if k not in s.T: continue
            anim = len(s.T[k].K) > 1 or s.mul.get(k) or s.add.get(k); vals = [s.value(k, f) for f in fr] if anim else [s.value(k, 0)]; A_ = np.atleast_2d(np.asarray(vals, float)); A_ = A_.T if A_.shape[0] == 1 and len(vals) > 1 else A_
            if k.startswith('st_'): idb, paths = s.sc, [(f'["{k}"]', i if np.ndim(vals[0]) else 0) for i in range(A_.shape[1])]
            else:
                n, c = k.split('.'); idb = s.lights[n].data; paths = {'W': [('energy', 0)], 'color': [('color', i) for i in range(3)], 'size': [('size', 0), ('size_y', 0)]}[c]
            for i, (p, idx) in enumerate(paths):
                v = A_[:, i]
                if k.startswith('st_'):
                    if np.ndim(vals[0]): a = list(s.sc[k]); a[idx] = float(v[0]); s.sc[k] = a
                    else: s.sc[k] = float(v[0])
                elif p == 'color': c_ = list(idb.color); c_[idx] = float(v[0]); idb.color = c_
                elif p != 'size_y' or idb.shape in ('ELLIPSE', 'RECTANGLE'): setattr(idb, p, float(v[0]))
                else: continue
                s._unkey(idb, p, idx)
                if anim and np.ptp(v) > 1e-9: C.bake_curve(idb, p, idx, fr, v)
        for n in moved:
            tr = LIGHTS[n][2]; kp, ka = s.T.get(n + '.pos'), s.T.get(n + '.aim')
            if kp is None or ka is None: continue
            anim = len(kp.K) > 1 or len(ka.K) > 1 or s.add.get(n + '.pos') or (tr and len(s.offset.K) > 1); M = []
            for f in (fr if anim else fr[:1]):
                o = np.asarray(s.offset(f)) if tr else 0.; p, a = np.asarray(s.value(n + '.pos', f), float) + o, np.asarray(s.value(n + '.aim', f), float) + o; M.append(C.look_at(p, a))
            ob = s.lights[n]
            for path in ('location', 'rotation_quaternion', 'scale'):
                for i in range(4): s._unkey(ob, path, i)
            if anim: C.bake_matrix(ob, fr, np.array(M))
            else: ob.matrix_world = Matrix(M[0].tolist())

    @staticmethod
    def _unkey(idb, path, idx):
        if not idb.animation_data or not idb.animation_data.action: return
        bag = C._bag(idb); fc = bag.fcurves.find(path, index=idx)
        if fc is not None: bag.fcurves.remove(fc)

    # -- living light --------------------------------------------------------------------------------------------------------------------
    def flicker(s, amount=1.):
        """Practicals breathe a little. Called by load(); call again to change the amount (0 = steady)."""
        lamp = lambda f, sd=3: 1 + amount * (.045 * float(A.fbm1(f * .11, sd)) + .035 * float(A.noise1(f * .53, sd + 4)) - .10 * max(0., float(A.noise1(f * .071, sd + 9)) - .62)); a, b = lamp, (lambda f: lamp(f, 21))
        for k, fn in (('st_lantern', a), ('LAMP.W', a), ('GLINT.W', a), ('KEY.W', b), ('st_kitchen', lambda f: 1 + .3 * (b(f) - 1))): s.mul[k] = [q for q in s.mul.get(k, []) if not getattr(q, 'flk', 0)] + [s._tag(fn)]; s.dirty.add(k)
        s._bake(); return s

    @staticmethod
    def _tag(fn): g = lambda f: fn(f); g.flk = 1; return g

    # -- events -------------------------------------------------------------------------------------------------------------------------------
    def _layer(s, table, k, fn): table.setdefault(k, []).append(fn); s.dirty.add(k); return s

    def flash(s, f, pos, color=(1., .72, .42), watts=2500., decay=5., attack=0., size=.6, gloss=True, name=None):
        """A burst of light on frame f (sparks, impacts, the glint of a clash). `watts` at the peak, `decay` frames to die away. Returns the light object."""
        s.nflash += 1; L = bpy.data.lights.new(name or f'L_FLASH_{s.nflash}', 'POINT'); L.color = color; L.shadow_soft_size = size; o = bpy.data.objects.new(L.name, L); s.co.objects.link(o); o.visible_camera = False; o.visible_glossy = gloss; o.visible_transmission = False
        pts = pos if callable(pos) else (lambda _: pos); n = int(math.ceil(attack + decay * 1.6)) + 1; fr = [f - attack - 1] + list(np.arange(f - attack, f + n + 1.)); W = [0.] + [0. if q < f - attack else (watts * (q - f + attack) / attack if q < f and attack > 0 else watts * math.exp(-3. * (q - f) / max(decay, .1))) for q in fr[1:]]; W[-1] = 0.
        C.bake_curve(L, 'energy', 0, fr, W); L.energy = 0.
        if callable(pos): C.bake_vec(o, 'location', fr, [pts(q) for q in fr])
        else: o.location = tuple(map(float, pos))
        return o

    def lightning(s, f, power=1., side=-1, seed=0):
        """Distant lightning on frame f: a double stutter over ~12 frames. The street and every drop on the glass go white-blue and a hard cold light rakes in from the window."""
        r = np.random.default_rng(seed + int(f)); beats = [(0, 1.), (2 + r.integers(0, 2), .35), (4 + r.integers(0, 2), .85), (7 + r.integers(0, 3), .25)]
        def env(q): return sum(a * (0 if q < f + d else math.exp(-(q - f - d) / 1.15)) for d, a in beats)
        if 'BOLT' not in s.lights: o = s._light('BOLT', 'DISK', True); o.visible_glossy = False; o.data.color = (.62, .78, 1.); o.data.size = 16; o.matrix_world = Matrix(C.look_at((side * 34., -78., 58.), (0, -3, 8)).tolist()); o.data.energy = 0; s.lights['BOLT'] = o; s.T['BOLT.W'] = A.Track([(-1e6, 0., 'hold')])
        s.T.setdefault('st_flash', A.Track([(-1e6, 0., 'hold')])); s._layer(s.add, 'st_flash', lambda q: 1.5 * power * env(q)); s._layer(s.add, 'BOLT.W', lambda q: 62000. * power * env(q)); s._bake(); return s

    def thump(s, f, power=1.):
        """A far, heavy impact: the practicals dip and stutter and the hanging key swings, so every shadow on the table moves."""
        dip = lambda q: 1. if q < f else 1 - min(.85, .55 * power) * math.exp(-(q - f) / 3.2) * (1 + .5 * math.sin((q - f) * 2.4))
        for k in ('st_lantern', 'st_kitchen', 'st_moon', 'LAMP.W', 'GLINT.W', 'BAR.W', 'KEY.W'): s._layer(s.mul, k, dip)
        sw = lambda q: np.zeros(3) if q < f else power * np.array([3.4 * math.sin((q - f) * .42), 1.3 * math.sin((q - f) * .36), 0.]) * math.exp(-(q - f) / 20.) * min(1., (q - f) / 3.); s._layer(s.add, 'KEY.pos', sw); s._bake(); return s

    def red_moon(s, cam, frog, size=.95, hold=None, dist=46., drop=0., level=None, light=True, lens=50., mirror=False):
        """Hang the big soft red lantern-moon exactly behind the frog as seen from the camera (s16).
        cam: the camera object (its lens is read too), or an eye point / function of the frame (then give lens). frog: FrogRig, point or function.
        size = diameter as a fraction of the picture HEIGHT. hold=None: it stays behind him on every frame. hold=72: it hangs still where it is exactly behind him on frame 72, so he rises into it.
        dist = cm behind him (further = softer). drop lowers it (fraction of its radius). level = emission (.4-.7 stays red in AgX). light=True also moves LAMP there as a red back light.
        mirror=True: hang it behind his upside-down REFLECTION in the broth instead (s04); the broth returns about 6%, so level defaults to 9."""
        o, h = s.ob['RED_MOON'], s.ob.get('RED_HALO'); E, F = s._path(cam), s._path(frog); L = lens
        if isinstance(cam, bpy.types.Object): L = cam.data.lens; bag = C._bag(cam.data) if cam.data.animation_data and cam.data.animation_data.action else None; fc = bag.fcurves.find('lens') if bag else None; L = (lambda f, c=fc: c.evaluate(f)) if fc else L
        lens_ = L if callable(L) else (lambda f: L); k = 18. / (2560 / 1072)
        def at(q):
            c, p = np.array(E(q), float), F(q)
            if mirror: c[2] = 2 * C.BROTH_Z - c[2]
            d = A.norm(p - c); D = np.linalg.norm(p - c) + dist; r = D * size * k / lens_(q); e = c + d * D; e[2] -= drop * r; return e, r, d, p
        fr = [hold] if hold is not None else list(range(s.sc.frame_start - 1, s.sc.frame_end + 2)); X = [at(q) for q in fr]
        for q in (o, h):
            if q is None: continue
            q.hide_render = q.hide_viewport = False; q.rotation_euler = (0, 0, 0)
            if len(fr) > 1: C.bake_vec(q, 'location', fr, [x[0] for x in X]); C.bake_vec(q, 'scale', fr, [(x[1],) * 3 for x in X])
            else: q.location = tuple(X[0][0]); q.scale = (X[0][1],) * 3
        for n in ('AKACHOCHIN', 'GARLAND', 'BARLAMP', 'PENDANT', 'KIT_print'): s.show(n, False)
        if level is not None: s.set(st_moon=level)
        elif s.get('st_moon') <= 0: s.set(st_moon=9. if mirror else .6)
        if light:
            P = [tuple(x[3] + x[2] * 22. + [0, 0, 9.]) for x in X]; s.T['LAMP.pos'] = A.Track([(float(q), v, 'lin') for q, v in zip(fr, P)]) if len(fr) > 1 else A.Track([(-1e6, P[0], 'hold')]); s.T['LAMP.aim'] = A.Track([(float(q), tuple(x[3]), 'lin') for q, x in zip(fr, X)]) if len(fr) > 1 else A.Track([(-1e6, tuple(X[0][3]), 'hold')]); s.set(LAMP__size=(15., 15.)); s.dirty |= {'LAMP.pos', 'LAMP.aim'}; s._bake()
        return o

    def mirror(s, cam, frog, others=(), size=1.7, hold=None, level=5., face=21000., color=(1., .84, .66)):
        """The broth as a black mirror (s04): his upside-down reflection, in full colour, against a red lantern disc. The broth gives back only ~6%, so he (and `others`, e.g. S._sticks.coll) is lit some
        fifteen times too bright by a lamp that touches nothing else. Use it ONLY while he himself is out of frame. Call it after S.camera(...): it reads the camera at frame `hold` (default: mid-shot)."""
        o = s.red_moon(cam, frog, size, hold, level=level, mirror=True); q = hold if hold is not None else (s.sc.frame_start + s.sc.frame_end) / 2; c, h = np.array(s._path(cam)(q), float), s._path(frog, 'head')(q); c[2] = 2 * C.BROTH_Z - c[2]; d = A.norm(h - c); r = A.norm(np.cross(d, [0, 0, 1.]))
        M = [x for x in getattr(frog, 'coll', s.coll).all_objects if x.type == 'MESH'] if hasattr(frog, 'coll') else []; X = [x for c_ in others for x in (c_.all_objects if hasattr(c_, 'all_objects') else [c_]) if x.type == 'MESH']
        for x in M + X: x.visible_diffuse = False                                             # no green bounce on the pad
        for n, ob, w, k in (('MIRROR', M, face, -1.), ('MIRROR_X', X, face * .5, 1.)):
            if not ob: continue
            L = s._light(n, 'DISK', True); L.data.size = 6.; L.data.color = color; L.data.energy = w; L.matrix_world = Matrix(C.look_at(h - A.norm(d * [1, 1, 0]) * 8.5 + r * k * 4.5 + np.array([0, 0, 2.2]), h).tolist()); s._link(L, ob)          # just over the bowl's rim
        return o

    def gleam(s, f0, f1, target, cam=None, watts=100., width=.5, travel=3.2, dist=13., tilt=20., color=(.74, .88, 1.)):
        """A blade of cold light sweeps across the face from f0 to f1, screen left to right (the fork's reflection, s20). target = the face; cam = eye position or camera object (default: the diner's side).
        width = thickness of the bar in cm; tilt = its lean in degrees; travel = how far either side of the face it starts and ends."""
        t = np.asarray(target, float); e = s._path(cam)((f0 + f1) / 2) if cam is not None else t + [0, -12., 1.]; d = A.norm((e - t) * [1, 1, .2]); r = A.norm(np.cross(d, [0, 0, 1.])) * -1.; L = bpy.data.lights.new('L_GLEAM', 'AREA'); L.shape = 'RECTANGLE'; L.size = width; L.size_y = 7.; L.spread = math.radians(2.6); L.color = color; o = bpy.data.objects.new('L_GLEAM', L); s.co.objects.link(o); o.visible_camera = False; o.visible_transmission = False
        fr = list(range(int(f0) - 2, int(f1) + 3)); M, W = [], []
        for q in fr: u = A.clamp((q - f0) / (f1 - f0)); x = (u * 2 - 1) * travel; b = t + r * x; p = b + d * dist + np.array([0, 0, 2.2]); M.append(C.look_at(p, b, roll=tilt)); W.append(watts * min(1., 5 * u, 5 * (1 - u)))
        C.bake_matrix(o, fr, np.array(M)); C.bake_curve(L, 'energy', 0, fr, W); return o

    # -- the whole shot in one line -------------------------------------------------------------------------------------------------------------------
    def apply(s, shot):
        """Light a built kaeru.shot.Shot the way it was designed: the lights travel with the frog, then PLAN[shot.id] adds its events (lightning, sparks, moon, gleam...).
        Call it last in build(S), or once for every shot right after mod.build(S). Anything you set afterwards wins."""
        from kaeru import timeline as TL
        s.hold = True; s.time(TL.START.get(shot.id, 0) / 24.)
        try:
            if getattr(shot, '_frog', None) is not None: s.follow(shot._frog)
            if shot.id in PLAN: PLAN[shot.id](s, shot)
        finally: s.hold = False; s._bake()
        return s

    # -- dressing ------------------------------------------------------------------------------------------------------------------------------------
    def show(s, name, on=True):
        """Hide or show any part of the set by name prefix: 'HASHI_BOX', 'AKACHOCHIN', 'GARLAND', 'TEA_STEAM', 'HAZE', 'KIT', 'WIN', 'PROP'..."""
        for o in list(s.coll.all_objects):                                    # (a copy: touching visibility re-sorts the live list)
            q = o
            while q is not None:
                if q.name.startswith(name): o.hide_render = not on; break
                q = q.parent
        return s

    def place(s, name, pos=None, rz=None, scale=None):
        """Cheat a prop: S.place('AKACHOCHIN', (14, 48, 18)). Movable: AKACHOCHIN, AKACHOCHIN_2, HASHI_BOX, HASHI_REST, GARLAND_n, TEA_STEAM, POT_STEAM_n."""
        o = s.ob[name]
        if pos is not None: o.location = tuple(map(float, pos))
        if rz is not None: o.rotation_euler = (0, 0, math.radians(rz))
        if scale is not None: o.scale = (scale,) * 3
        return o

    def rain(s, amount=1.):
        """How hard it rains outside (0 = the storm has passed)."""
        return s.set(st_rain=amount)


if bpy is not None and __name__ == '__main__': build()
