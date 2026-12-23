#!/usr/bin/env python3
"""KAERU conform: timeline + graded frames + ink + sound -> the master.   (project root, .venv/bin/python)

  src/post/edit.py                                 full film -> out/kaeru.mp4   (H.264 High 8 bit, CRF 14, BT.709, AAC 320k)
  src/post/edit.py --hevc                          10-bit HEVC alternative -> out/kaeru_hevc.mp4   (--both writes the two from one grading pass)
  src/post/edit.py --web                           1920x804, CRF 19 copy for sharing -> out/kaeru_web.mp4
  src/post/edit.py --shots s08,s09 --draft         part of the film (s08-s13 works too), half size, fast preset -> build/preview/post/cut_s08-s09.mp4
  src/post/edit.py --still s08:12 OUT.png          one finished frame, exactly as in the master
  src/post/edit.py --status                        which frames exist, shot by shot
  src/post/edit.py --animatic build/preview/shots  JPG previews <shot>/%04d.jpg, any size or stride, held, burnt-in, with the mix -> build/animatic.mp4
Options: --out FILE  --size 2560x1072  --procs 6  --crf 14  --preset slow  --range 0-499  --frames DIR  --ink DIR  --audio WAV | --no-audio  --guide (cue ticks when there is no mix)
         --trc srgb   tag the transfer curve as sRGB: QuickTime and Safari then show the exact grade (with the default bt709 tag macOS lifts the mids by about 10/255)
         --fill slate|hold|preview   what stands in for a missing frame (default slate; preview = best JPG available, labelled)
Per-shot, frame-accurate adjustments live in ADJ below. Colour lives in grade.py.
"""
import collections, math, multiprocessing as mp, os, queue, subprocess, sys, tempfile, threading, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.dirname(os.path.abspath(__file__))]
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import cv2
from kaeru import timeline as TL

FFMPEG = os.environ.get('FFMPEG', 'ffmpeg'); INK = [s for s in TL.START if TL.MOOD[s] == 'ink']
SIZE = (2560, 1072)

# ---- the edit table: all frames are LOCAL to the shot ----------------------------------------------------------------------------------
#   fade_in (f0, f1)      picture grows out of black like an opening iris: highlights first
#   black   [(f0, f1)]    pure black, f1 exclusive
#   flash   [(f, n, tail)] n frames of white, then `tail` frames of afterglow
#   ev      [(f, stops), ...]            exposure curve, eased between keys, added to the grade
#   impact  [(f, 'neg'|'pos', (cx, cy), seed, reach)]  this one frame becomes ink on paper with strokes bursting from the hit (anime impact frame); at most two in a row
#   shake   [(f, pixels, decay frames)]  extra gate kick, in pixels of a 2560 frame (shots already carry their own camera shake: keep it rare)
#   speed   [(film f, source f), ...]    retime: straight lines between keys, nearest source frame
#   grade   {lens or grain overrides}    e.g. dict(bloom=.12, streak=.8)
#   mood    [(f, mood), ...]             replaces grade.ARC for this shot
ADJ = {
    's01': dict(fade_in=(0, 30)),
    's05': dict(ev=[(22, 0.), (26, .45)]),                   # the eye opens: molten gold
    's08': dict(impact=[(12, 'pos', (.42, .86), 3, .20)]),    # the sticks slam into the fish cake
    's12': dict(impact=[(100, 'neg', (.50, .55), 5, .18), (101, 'pos', (.50, .55), 5, .18)]),      # SNAP: they have him
    's16': dict(ev=[(70, 0.), (95, .35)]),                  # light swells with the raised blade and tips over into the white of the cut
    's17': dict(flash=[(0, 2, 0)]),                         # two frames of white; the ink art carries its own afterglow, so no tail here
    's21': dict(black=[(0, 8), (182, 192)]),                            # smash to black at the end of s20; the ink card itself opens on black until the brush lands at f8
}


SLATE = (1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1)                                   # printed as small bars on every slate, preview or held frame, so that qc.py finds stand-ins inside a finished movie
def slate_cells(W, H): return [(int((88 + 12 * (i + .5)) * W / 2560), int(100 * H / 1072)) for i in range(16)]


def ease(t): t = min(1., max(0., t)); return t * t * (3 - 2 * t)


def keyed(K, f, smooth=True):
    if f <= K[0][0]: return K[0][1]
    for (a, x), (b, y) in zip(K, K[1:]):
        if f < b: t = (f - a) / (b - a); return x + (y - x) * (ease(t) if smooth else t)
    return K[-1][1]


class Conform:
    """Turns a film frame number into pixels. One per process."""
    def __init__(s, cfg):
        import grade as G
        s.G, s.c = G, cfg; s.g = G.Grader(cfg['size'], 1); s.W, s.H = cfg['size']; s.cache = collections.OrderedDict(); s.font = {}

    # -- sources ---------------------------------------------------------------------------------------------------------------------------
    def exr(s, p):
        if p in s.cache: s.cache.move_to_end(p); return s.cache[p]
        for _ in range(3):
            try: a = s.G.load_exr(p); break
            except Exception as e: err = e; time.sleep(.3)   # a frame may be replaced while we read it
        else: print(f'[edit] unreadable {p}: {err}', flush=True); return None
        s.cache[p] = a
        while len(s.cache) > 6: s.cache.popitem(last=False)
        return a

    def ink(s, d, f):
        """Ink art as float RGB(A), code values, master size. The last painted frame holds."""
        p = f'{d}/{f:04d}.png'
        if not os.path.exists(p): return None
        a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if a is None: return None
        a = a.astype(np.float32) / (65535. if a.dtype == np.uint16 else 255.); a = np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a
        if a.shape[2] == 4: a = np.concatenate([a[..., :3] * a[..., 3:], a[..., 3:]], 2)      # premultiply before any filtering
        if a.shape[1::-1] != (s.W, s.H): a = cv2.resize(a, (s.W, s.H), interpolation=cv2.INTER_AREA if a.shape[1] > s.W else cv2.INTER_CUBIC)
        a[..., :3] = a[..., 2::-1]; return a

    def display(s, bgr):
        a = bgr if bgr.shape[1::-1] == (s.W, s.H) else cv2.resize(bgr, (s.W, s.H), interpolation=cv2.INTER_CUBIC); return np.ascontiguousarray(np.moveaxis(a[..., ::-1], -1, 0), np.float32) / np.float32(255.)

    def text(s, im, xy, t, size, col, anchor='la'):
        from PIL import ImageDraw, ImageFont
        if size not in s.font: s.font[size] = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', size)
        ImageDraw.Draw(im).text(xy, t, font=s.font[size], fill=col, anchor=anchor)

    def slate(s, shot, f, why='MISSING'):
        from PIL import Image, ImageDraw
        W, H = s.W, s.H; k = H / 1072.; n = TL.START[shot] + f; col = dict(calm=(200, 121, 30), dread=(15, 90, 105), threat=(30, 42, 85), fight=(216, 57, 27), deep=(217, 164, 65), heroic=(235, 90, 40), victory=(230, 170, 70), fork=(120, 145, 165), ink=(239, 227, 203))[TL.MOOD[shot]]
        im = Image.new('RGB', (W, H), (17, 16, 18)); d = ImageDraw.Draw(im); m = int(64 * k); d.rectangle([m, m, W - m, H - m], outline=(70, 68, 66), width=max(1, int(2 * k))); d.rectangle([m, H - m - int(14 * k), m + (W - 2 * m) * (f + 1) / TL.DUR[shot], H - m], fill=col)
        for b, (x, y) in zip(SLATE, slate_cells(W, H)): d.rectangle([x - int(6 * k), y - int(12 * k), x + int(6 * k) - 1, y + int(12 * k)], fill=(214, 208, 198) if b else (17, 16, 18))
        s.text(im, (W / 2, H * .36), shot, int(230 * k), col, 'mm'); s.text(im, (W / 2, H * .60), f'{f:03d} / {TL.DUR[shot]:03d}', int(92 * k), (232, 226, 214), 'mm'); s.text(im, (W / 2, H * .73), f'{why}    {TL.MOOD[shot]}    film {n:04d}    {tc(n)}', int(34 * k), (150, 146, 140), 'mm')
        return s.display(np.asarray(im)[..., ::-1])

    def preview(s, shot, f):
        for sub in ('look', 'shots'):
            r = nearest(f'{ROOT}/build/preview/{sub}/{shot}', f, '.jpg')
            if r: return r
        return None

    # -- one frame -----------------------------------------------------------------------------------------------------------------------------
    def frame(s, n, fmt='yuv420p'):
        shot, f = locate(n); a = ADJ.get(shot, {}); c = s.c; G = s.G
        if any(x <= f < y for x, y in a.get('black', [])): return s.black(fmt)
        mood = G.mood_at(shot, f) if 'mood' not in a else blend_mood(G, a['mood'], f); over = dict(a.get('grade', {})); src = int(round(keyed(a['speed'], f, False))) if 'speed' in a else f; amt = over.get('grain'); ev = G.TRIM.get(shot, 0.) + (keyed(a['ev'], f) if 'ev' in a else 0.); mul = 1.
        if 'fade_in' in a:
            f0, f1 = a['fade_in']; t = (f - f0) / (f1 - f0)
            if t <= 0: return s.black(fmt)
            if t < 1: ev += -7.5 * (1 - t) ** 1.7; mul = ease(t) if shot in INK else ease(t * 3.)
        if shot in INK:
            I = s.ink(f'{c["ink"]}/{shot}', src); D = np.ascontiguousarray(np.moveaxis(I[..., :3], -1, 0)) if I is not None else s.slate(shot, f, 'INK MISSING'); mood = 'ink'
        else:
            p = f'{c["frames"]}/{shot}/{src:04d}.exr'; lin = s.exr(p) if os.path.exists(p) else None
            held = nearest(f'{c["frames"]}/{shot}', src, '.exr') if lin is None and c['fill'] == 'hold' else None
            if held: lin = s.exr(held)
            if lin is not None:
                D = s.develop(lin, shot, src, mood, ev, over)
                if held: s.stamp(D, f'{shot} {f:03d}  held from {os.path.basename(held)[:4]}')
            else:
                r = s.preview(shot, src) if c['fill'] == 'preview' else None
                if r: D = s.display(cv2.imread(r)); s.stamp(D, f'{shot} {f:03d}  preview {os.path.basename(os.path.dirname(os.path.dirname(r)))}')
                else: D = s.slate(shot, f)
        if shot == 's02': D = s.title(D, f)
        if mul < 1: D = D * np.float32(mul)
        for f0, k, tail in a.get('flash', []):
            w = 1. if f0 <= f < f0 + k else (.62 * (1 - (f - f0 - k + 1) / (tail + 1)) ** 2 if f0 + k <= f < f0 + k + tail else 0.)
            if w: D = D + (np.array([1., .985, .955], np.float32)[:, None, None] - D) * np.float32(w)
        for f0, kind, *q in a.get('impact', []):
            if f == f0: D = s.impact(D, kind, *q)
        D = s.shake(D, a.get('shake', []), f); return s.g.finish(D, n, amt, fmt, mood)

    def develop(s, lin, shot, src, mood, ev, over):
        nb = [[], []]; q = s.G.lens_of(mood, over)                # neighbours for the temporal filter: nearest first, never across a cut or a gap
        for side, d in zip(nb, (-1, 1)):
            for k in range(1, int(round(q['reach'])) + 1 if q['temporal'] > 0 else 0):
                p = f'{s.c["frames"]}/{shot}/{src + d * k:04d}.exr'; a = s.exr(p) if 0 <= src + d * k < TL.DUR[shot] and os.path.exists(p) else None
                if a is None: break
                side.append(a)
        return s.g.develop(lin, mood, ev, over=over, prev=nb[0], next=nb[1])

    def title(s, D, f):
        """The brushed title lives in display space, on top of the grade and under the grain: straight-alpha art, premultiplied here, with a breath of glow."""
        T = s.ink(f'{s.c["ink"]}/title', f)
        if T is None: return D
        a = T[..., 3]; ys, xs = np.nonzero(cv2.resize(a, (s.W // 16, s.H // 16), interpolation=cv2.INTER_AREA) > 1e-4)
        if not len(xs): return D
        m = int(140 * s.W / 2560); x0, x1, y0, y1 = max(0, xs.min() * 16 - m), min(s.W, xs.max() * 16 + 16 + m), max(0, ys.min() * 16 - m), min(s.H, ys.max() * 16 + 16 + m); T = T[y0:y1, x0:x1]; k = s.W / 2560.
        lit = T[..., :3] * np.clip((T[..., :3].max(-1, keepdims=True) - .25) / .5, 0, 1); q = cv2.resize(lit, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); glow = cv2.GaussianBlur(q, (0, 0), 2.6 * k) * .55 + cv2.GaussianBlur(q, (0, 0), 11. * k) * .45; glow = cv2.resize(glow, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) * np.array([.34, .27, .18], np.float32)
        for c in range(3): d = D[c, y0:y1, x0:x1]; d *= 1 - T[..., 3]; d += T[..., c]; d += (1 - np.clip(d, 0, 1)) * glow[..., c]
        return D

    def impact(s, D, kind, c=(.5, .5), seed=1, reach=.16):
        """One anime impact frame made from the real picture: shapes split into ink black and paper, vermilion stays, strokes burst from the hit.
        kind 'pos' = black on paper, 'neg' = white on black. c = the hit, as a fraction of the frame. reach = radius the strokes leave free."""
        W, H = s.W, s.H; k = W / 2560.; L = cv2.GaussianBlur(.2126 * D[0] + .7152 * D[1] + .0722 * D[2], (0, 0), max(.6, 1.6 * k)); q = cv2.resize(L, (W // 8, H // 8), interpolation=cv2.INTER_AREA)
        loc = cv2.resize(cv2.GaussianBlur(q, (0, 0), 26. * k), (W, H), interpolation=cv2.INTER_LINEAR); N = L - .62 * loc; flat = np.clip(1 - np.abs(N - .38 * loc) / .05, 0, 1); t = float(np.percentile(N[::8, ::8], 58)); N = N + flat * np.where(loc < float(np.median(q)), -.08, .02); lit = np.clip((N - t) / .035 + .5, 0, 1)                       # local threshold: dark shots split too
        red = np.clip((cv2.GaussianBlur(D[0] - np.maximum(D[1] * 1.25, D[2]), (0, 0), max(.8, 2.2 * k)) - .16) / .05, 0, 1)
        r = np.random.default_rng(seed); n = 4096; rin = np.full(n, 9., np.float32)                                                          # strokes: inner radius per angle, many thin ones and a few fat wedges
        for _ in range(150):
            w = int(r.choice([3, 5, 8, 14, 26], p=[.34, .30, .20, .12, .04])); i = int(r.integers(n)); x = np.arange(-w, w + 1); v = reach * r.uniform(1., 3.4) + .55 * (np.abs(x) / w) ** 1.6; rin[(i + x) % n] = np.minimum(rin[(i + x) % n], v)
        X, Y = np.meshgrid((np.arange(W, dtype=np.float32) - c[0] * W) / W, (np.arange(H, dtype=np.float32) - c[1] * H) / W); R = np.hypot(X, Y); th = (np.arctan2(Y, X) / (2 * np.pi) % 1.) * n
        ri = cv2.remap(np.concatenate([rin, rin[:2]])[None], th.astype(np.float32), np.zeros_like(R), cv2.INTER_LINEAR); burst = np.clip((R - ri) * W / 14. / k, 0, 1)
        ink, paper, verm = (np.array(v, np.float32) / 255. for v in ((11, 10, 12), (243, 233, 212), (222, 52, 24)))
        if kind == 'neg': lit = 1 - lit; m = lit + (1 - lit) * burst                                                                  # not max(): that left dotted hairlines where a stroke crosses paper
        else: m = lit * (1 - burst)
        o = ink[:, None, None] + (paper - ink)[:, None, None] * m; return o + (verm[:, None, None] - o) * (red * (1 - burst) * .95)

    def shake(s, D, K, f):
        x = y = r = 0.; A = 0.
        for f0, px, dec in K:
            t = f - f0
            if t >= 0: e = px * s.W / 2560. * math.exp(-3. * t / dec); rg = np.random.default_rng([f0, t]); th = 2.4 * t + f0; x += e * math.cos(th * 1.7) * rg.uniform(.6, 1.); y += e * math.sin(th * 2.3 + 1.) * rg.uniform(.6, 1.); r += e * .012 * math.sin(th * 1.9); A += e
        if A < .15: return D
        z = 1 + 1.6 * A / s.W; M = cv2.getRotationMatrix2D((s.W / 2, s.H / 2), r, z); M[:, 2] += (x, y); return np.stack([cv2.warpAffine(c, M, (s.W, s.H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT) for c in D])

    def stamp(s, D, t):
        """Marks a stand-in: a label for people, the slate code for qc.py."""
        k = s.H / 1072.; w, h = max(2, int(6 * k)), int(12 * k)
        for b, (x, y) in zip(SLATE, slate_cells(s.W, s.H)): D[:, y - h:y + h, x - w:x + w] = .84 if b else .07
        h, w = int(44 * k), int(26 * k * len(t) * .62 + 40 * k); im = np.zeros((h, w), np.uint8); cv2.putText(im, t, (int(14 * k), int(31 * k)), cv2.FONT_HERSHEY_SIMPLEX, .85 * k, 255, max(1, int(2 * k)), cv2.LINE_AA); m = im.astype(np.float32) / 255; y = s.H - h - int(20 * k); x = int(20 * k)
        for c, v in enumerate((1., .8, .35)): d = D[c, y:y + h, x:x + w]; d *= .35; d += (v - d) * m[:, :d.shape[1]]

    def black(s, fmt):
        W, H = s.W, s.H
        if fmt in ('rgb24', 'rgb48'): return np.zeros((H, W, 3), np.uint8 if fmt == 'rgb24' else np.uint16)
        t, k = (np.uint8, 1) if fmt == 'yuv420p' else (np.uint16, 4); b = np.full(W * H * 3 // 2, 128 * k, t); b[:W * H] = 16 * k; return b


# ---- helpers ------------------------------------------------------------------------------------------------------------------------------------
def tc(n): return f'{n // (24 * 60):02d}:{n // 24 % 60:02d}:{n % 24:02d}'


def locate(n):
    for s, d, _ in TL.SHOTS:
        if TL.START[s] <= n < TL.START[s] + d: return s, n - TL.START[s]
    raise IndexError(n)


_dirs = {}
def listing(d, ext):
    k = (d, ext)
    if k not in _dirs: _dirs[k] = sorted(int(x[:-len(ext)]) for x in os.listdir(d) if x.endswith(ext) and x[:-len(ext)].isdigit()) if os.path.isdir(d) else []
    return _dirs[k]


def nearest(d, f, ext):
    """Newest frame at or before f (or the first one there is): a hold, for strides and gaps."""
    L = listing(d, ext)
    if not L: return None
    p = [x for x in L if x <= f]; return f'{d}/{(p[-1] if p else L[0]):04d}{ext}'


def blend_mood(G, keys, f):
    o = G.ARC.get('_'); G.ARC['_'] = keys
    try: return G.mood_at('_', f)
    finally:
        if o is None: G.ARC.pop('_')
        else: G.ARC['_'] = o


def known(names):
    bad = [s for s in dict.fromkeys(names) if s not in TL.START]
    if bad: sys.exit(f'no such shot: {", ".join(bad)}\nshots are {" ".join(TL.START)}')
    return names


def segments(sel):
    """'s08,s09' or 's08-s10' or '100-240' or None -> list of film frames."""
    if not sel: return list(range(TL.TOTAL))
    if sel[0] == 's':
        L = list(TL.START); pick = []
        for t in sel.split(','): a, _, b = t.partition('-'); known([a, b or a]); pick += L[L.index(a):L.index(b or a) + 1]
        return [TL.START[s] + f for s in pick for f in range(TL.DUR[s])]
    a, _, b = sel.partition('-'); return list(range(int(a), min(int(b or a), TL.TOTAL - 1) + 1))


def runs(fr):
    """Consecutive runs [(first, count), ...]"""
    o = []
    for n in fr:
        if o and o[-1][0] + o[-1][1] == n: o[-1][1] += 1
        else: o.append([n, 1])
    return o


def soundtrack(path, fr, guide=False):
    """The exact stretch of the mix that belongs to these frames, as a temporary float WAV. None if there is nothing to play."""
    import soundfile as sf
    SR = 48000
    if path and os.path.exists(path): x, sr = sf.read(path, dtype='float32', always_2d=True); assert sr == SR, f'{path} is {sr} Hz, expected {SR}'
    elif guide:
        x = np.zeros((TL.TOTAL * SR // 24, 1), np.float32); hz = dict(clack=1600, slam=90, thump=60, stab=220, parry=2400, cut=3000, click=4000, kero=520)
        for n, name, _, _ in TL.cues(): t = np.arange(SR // 12) / SR; i = n * SR // 24; w = (np.sin(2 * np.pi * hz.get(name, 880) * t) * np.exp(-t * 45) * .5)[:len(x) - i]; x[i:i + len(w), 0] += w
    else: return None
    x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]; out = []
    for a, k in runs(fr): i0, i1 = a * SR // 24, (a + k) * SR // 24; seg = x[i0:i1]; out.append(np.pad(seg, ((0, i1 - i0 - len(seg)), (0, 0))))
    t = tempfile.NamedTemporaryFile(prefix='kaeru_', suffix='.wav', delete=False); t.close(); sf.write(t.name, np.concatenate(out), SR, subtype='FLOAT'); return t.name


def true_peak(x):
    """(sample peak, true peak) of an (n, 2) float signal: 4x oversampled around the 40 loudest spots, edges of each excerpt ignored."""
    from scipy.signal import resample_poly
    m = np.abs(x).max(1); pk = tp = float(m.max()); e = m[:max(len(m) // 2000, 1) * 2000]; e = e[:len(e) // 2000 * 2000].reshape(-1, 2000).max(1)
    for i in np.argsort(-e)[:40] * 2000: a = max(0, i - 256); u = np.abs(resample_poly(x[a:i + 2256], 4, 1, axis=0)); tp = max(tp, float(u[512 if a else 0:max(len(u) - 512, 1)].max()))
    return pk, tp


def aac(wav, rate='320k', ceiling=-1.):
    """Codes the sound ahead of the picture so the result can be measured: lossy coding overshoots, a mix sitting at -1 dBTP came back at -0.2. Where the CODED sound is above the ceiling
    the source is dipped for 10 ms (raised cosine, at most a decibel or two) and coded again, so the level of the film stays as it was mixed.
    Apple's encoder where there is one (closer to the source), else ffmpeg's own. Eats the wav, returns an m4a to be muxed as it is."""
    import soundfile as sf
    from scipy.signal import resample_poly
    x, sr = sf.read(wav, dtype='float32', always_2d=True); out = wav[:-4] + '.m4a'; codec = 'aac_at' if ' aac_at ' in subprocess.run([FFMPEG, '-hide_banner', '-encoders'], capture_output=True, text=True).stdout else 'aac'; dB = lambda v: 20 * math.log10(max(v, 1e-9))
    lim = 10 ** (ceiling / 20); g = np.ones(len(x), np.float32); k = np.arange(-240, 241); w = .5 + .5 * np.cos(np.pi * k / 240); tp = 0.
    for n in range(8):
        sf.write(wav, x * g[:, None], sr, subtype='FLOAT'); r = subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', '-i', wav, '-c:a', codec, '-b:a', rate, out], capture_output=True, text=True)
        if r.returncode and codec != 'aac': codec = 'aac'; continue
        assert not r.returncode, r.stderr
        y = np.frombuffer(subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', out, '-f', 'f32le', '-'], capture_output=True).stdout, np.float32).reshape(-1, 2)[:len(x)]; hot = []; tp = 0.
        for a in range(0, len(y), 2400):
            if np.abs(y[a:a + 2400]).max() < .7 * lim: continue                                    # nothing near the ceiling here
            b = max(0, a - 256); u = np.abs(resample_poly(y[b:a + 2656].astype(np.float64), 4, 1, axis=0)).max(1)[(a - b) * 4:][:9600]; tp = max(tp, float(u.max())); h = np.nonzero(u > lim)[0]
            if len(h): hot += [(a + int(q[u[q].argmax()]) // 4, float(u[q].max())) for q in np.split(h, np.nonzero(np.diff(h) > 384)[0] + 1)]
        if tp <= lim * 1.006: break
        for c, p in hot: i = np.clip(c + k, 0, len(x) - 1); g[i] *= (1 - (1 - lim * .95 / p) * w).astype(np.float32)
    os.unlink(wav); print(f'  sound: {codec} {rate}, after coding true peak {dB(tp):+.2f} dBTP, {n} rounds of dips, deepest {dB(float(g.min())):+.2f} dB, {(g < .9999).sum() / sr * 1000:.0f} ms of the film touched', flush=True); return out


TAGS = ['-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
def encoder(out, size, pix, wav, fr, kind='h264', crf=14., preset='slow', trc='bt709'):
    """ffmpeg reading raw frames on stdin. Frames are already limited-range BT.709 4:2:0, so nothing is converted again."""
    tags = [trc if x == 'bt709' and TAGS[i - 1] == '-color_trc' else x for i, x in enumerate(TAGS)]; cuts = ','.join(f'{i / 24:.4f}' for i, n in enumerate(fr) if i == 0 or locate(n)[1] == 0 or fr[i - 1] != n - 1)
    c = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', pix, '-s', f'{size[0]}x{size[1]}', '-r', '24', *tags, '-i', '-']
    if wav: c += ['-i', wav]
    if kind == 'h264': c += ['-c:v', 'libx264', '-profile:v', 'high', '-preset', preset, '-crf', str(crf), '-pix_fmt', 'yuv420p', '-x264-params', 'aq-mode=3:aq-strength=0.9:psy-rd=1.0,0.15:deblock=-2,-2:keyint=96:bframes=5:' + ('vbv-maxrate=25000:vbv-bufsize=31250' if size[0] <= 1920 else 'vbv-maxrate=90000:vbv-bufsize=120000')]      # the small copy fits H.264 level 4.0, which older sets and tablets accept
    elif kind == 'hevc': c += ['-c:v', 'libx265', '-profile:v', 'main10', '-preset', preset, '-crf', str(crf), '-pix_fmt', 'yuv420p10le', '-tag:v', 'hvc1', '-x265-params', 'log-level=error:aq-mode=3:psy-rd=2.0:psy-rdoq=1.5:deblock=-2,-2:sao=0:keyint=96']
    elif kind == 'hw': c += ['-c:v', 'hevc_videotoolbox', '-profile:v', 'main10', '-q:v', '72', '-pix_fmt', 'p010le', '-tag:v', 'hvc1']
    c += ['-force_key_frames', cuts, *tags]
    if wav: c += ['-map', '0:v', '-map', '1:a', '-c:a', 'copy']
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); c += ['-metadata', 'title=KAERU 蛙侍', '-metadata', 'comment=Every frame and every sound made with code', '-movflags', '+faststart', out]
    return subprocess.Popen(c, stdin=subprocess.PIPE)


# ---- parallel conform ----------------------------------------------------------------------------------------------------------------------------
_C = None
def _init(cfg):
    global _C
    _C = Conform(cfg)


def warm(cfg, fr, fmts):
    """Everything that is built once (AgX bake, mood LUTs, grain plates, compiled kernels) is built here, before the workers start, not by six of them at once."""
    import grade as G
    names = {m for n in fr[::4] + fr[-1:] for m in G.mood_at(*locate(n))} | {m for s in ADJ for _, k in ADJ[s].get('mood', []) for m, _ in G.mix_of(k)}; [G.mood_lut(m) for m in sorted(names)]
    W, H = cfg['size']; g = G.Grader(cfg['size'], 1); z = np.full((H, W, 3), .2, np.float32); z[H // 2, W // 2] = 90.; D = g.develop(z, 'fight', prev=z, next=z); [g.finish(D, 0, fmt=f) for f in fmts]


def _job(a): frames, fmts = a; return [tuple(_C.frame(n, f).tobytes() for f in fmts) if len(fmts) > 1 else (_C.frame(n, fmts[0]).tobytes(),) for n in frames]


def status(cfg, verbose=True):
    miss = {}
    for s, d, m in TL.SHOTS:
        ink = s in INK; L = set(listing(f'{cfg["ink"] if ink else cfg["frames"]}/{s}', '.png' if ink else '.exr')); gap = [f for f in range(d) if f not in L]
        if gap: miss[s] = gap
        if verbose: print(f'  {s}  {m:8s} {d - len(gap):3d}/{d:3d}  ' + ('complete' if not gap else 'missing ' + ', '.join(f'{a}-{a + k - 1}' if k > 1 else str(a) for a, k in runs(gap)[:8]) + (' ...' if len(runs(gap)) > 8 else '')))
    t = listing(f'{cfg["ink"]}/title', '.png')
    if verbose: print(f'  title over s02: {len(t)} frames' + (f' ({t[0]}-{t[-1]})' if t else '')); print(f'  mix: {"present" if cfg["audio"] and os.path.exists(cfg["audio"]) else "MISSING"}  {cfg["audio"]}')
    return miss


class Feeder(threading.Thread):
    """Hands frames to one encoder from its own small queue, so a slow encoder never starves a fast one."""
    def __init__(s, p): super().__init__(daemon=True); s.p, s.q, s.err = p, queue.Queue(16), None; s.start()
    def run(s):
        while (b := s.q.get()) is not None:
            if s.err is None:
                try: s.p.stdin.write(b)
                except OSError as e: s.err = e               # ffmpeg died: keep draining so nobody hangs, close() reports it
    def put(s, b):
        if s.err: raise RuntimeError(f'encoder stopped: {s.err}')
        s.q.put(b)
    def close(s):
        s.q.put(None); s.join()
        try: s.p.stdin.close()
        except OSError: pass
        return s.p.wait()


def conform(cfg, fr, outs, procs=6, block=12):
    """outs: list of dict(path, kind, crf, preset). Grades once, feeds every encoder."""
    fmt = {'h264': 'yuv420p', 'hevc': 'yuv420p10', 'hw': 'yuv420p10'}; fmts = [fmt[o['kind']] for o in outs]; uniq = sorted(set(fmts)); warm(cfg, fr, uniq); wav = soundtrack(cfg['audio'], fr, cfg.get('guide')) if cfg['audio'] else None; wav = aac(wav) if wav else None
    enc = [encoder(o['path'], cfg['size'], {'yuv420p': 'yuv420p', 'yuv420p10': 'yuv420p10le'}[k], wav, fr, o['kind'], o['crf'], o['preset'], cfg.get('trc', 'bt709')) for o, k in zip(outs, fmts)]
    jobs = []
    for a, k in runs(fr):                                        # blocks never straddle a cut, so neighbours for temporal work are local
        b = []
        for n in range(a, a + k):
            if b and (len(b) >= block or locate(n)[1] == 0): jobs.append(b); b = []
            b.append(n)
        jobs.append(b)
    t0 = time.time(); done = 0; last = t0; feed = [Feeder(e) for e in enc]
    try:
        with mp.get_context('spawn').Pool(min(procs, len(jobs)), _init, (cfg,)) as pool:
            q = collections.deque(); it = iter(jobs)
            while True:                                          # bounded look-ahead: the encoder sets the pace, memory stays flat
                while len(q) < procs + 3:
                    j = next(it, None)
                    if j is None: break
                    q.append(pool.apply_async(_job, ((j, uniq),)))
                if not q: break
                for bufs in q.popleft().get():
                    for e, k in zip(feed, fmts): e.put(bufs[uniq.index(k)])
                    done += 1
                if time.time() - last > 5: last = time.time(); print(f'  {done:4d}/{len(fr)}  {locate(fr[done - 1])[0]}  {done / (last - t0):.1f} fps', flush=True)
    finally:
        rc = [e.close() for e in feed]
        if wav: os.unlink(wav)
    assert not any(rc), f'ffmpeg failed {rc}'; print(f'{len(fr)} frames in {time.time() - t0:.0f}s'); [print(f'  {o["path"]}  {os.path.getsize(o["path"]) / 1e6:.1f} MB  {os.path.getsize(o["path"]) * 8 / (len(fr) / 24) / 1e6:.1f} Mbit/s') for o in outs]


# ---- animatic --------------------------------------------------------------------------------------------------------------------------------------
def animatic(src, out, size, cfg, fr):
    """Whatever exists, held and burnt in: shot, local frame, mood, timecode, cue names on their frames."""
    W, H = size; wav = soundtrack(cfg['audio'], fr, cfg.get('guide')) if cfg['audio'] else None; wav = aac(wav, '192k') if wav else None; cue = {}; k = H / 536.; t0 = time.time(); real = set()
    for n, name, s, note in TL.cues(): [cue.setdefault(n + i, []).append((name, i)) for i in range(10)]
    c = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', '24', '-i', '-'] + (['-i', wav] if wav else []) + ['-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', *TAGS] + (['-map', '0:v', '-map', '1:a', '-c:a', 'copy'] if wav else []) + ['-movflags', '+faststart', out]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); p = subprocess.Popen(c, stdin=subprocess.PIPE); C = Conform.__new__(Conform); C.W, C.H, C.font = W, H, {}; hold = (None, None); T = {}
    def put(im, t, x, y, s, col, right=False):
        s *= k; th = max(1, round(1.6 * k * (s / k) / .6)); (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, th); x = x - w if right else x; cv2.putText(im, t, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), th + max(2, round(3 * k)), cv2.LINE_AA); cv2.putText(im, t, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)
    for n in fr:
        s, f = locate(n); r = nearest(f'{src}/{s}', f, '.jpg') or nearest(f'{src}/{s}', f, '.png') or (nearest(f'{cfg["ink"]}/{s}', f, '.png') if s in INK else None)
        if r != hold[0] or r is None:
            if r: a = cv2.imread(r); q = min(W / a.shape[1], H / a.shape[0]); a = cv2.resize(a, (round(a.shape[1] * q), round(a.shape[0] * q)), interpolation=cv2.INTER_AREA if q < 1 else cv2.INTER_CUBIC); im = np.zeros((H, W, 3), np.uint8); y, x = (H - a.shape[0]) // 2, (W - a.shape[1]) // 2; im[y:y + a.shape[0], x:x + a.shape[1]] = a
            else: im = (np.moveaxis(C.slate(s, f, 'NO PREVIEW'), 0, -1)[..., ::-1] * 255).astype(np.uint8)
            hold = (r, im)
        im = hold[1].copy(); real.add(s) if r else None; m = 16 * k
        if s == 's02' and os.path.exists(f'{cfg["ink"]}/title/{f:04d}.png'):
            t = cv2.resize(cv2.imread(f'{cfg["ink"]}/title/{f:04d}.png', cv2.IMREAD_UNCHANGED).astype(np.float32) / 255, (W, H), interpolation=cv2.INTER_AREA); im = (im * (1 - t[..., 3:]) + t[..., :3] * t[..., 3:] * 255).clip(0, 255).astype(np.uint8)
        if s in ADJ and 'fade_in' in ADJ[s]: g = ease((f - ADJ[s]['fade_in'][0]) / (ADJ[s]['fade_in'][1] - ADJ[s]['fade_in'][0])); im = (im * g).astype(np.uint8)
        put(im, f'{s}  {f:03d}/{TL.DUR[s]:03d}  {TL.MOOD[s]}', m, H - m, .62, (110, 220, 255)); put(im, f'{tc(n)}  {n:04d}', W - m, H - m, .62, (225, 225, 225), True)
        for i, (name, age) in enumerate(cue.get(n, [])): v = 1 - age / 10; put(im, name, W - m, (34 + 26 * i) * k, .8, (int(60 + 60 * v), int(90 + 110 * v), int(120 + 135 * v)), True)
        cv2.rectangle(im, (0, H - max(2, int(3 * k))), (int(W * (n + 1) / TL.TOTAL), H), (90, 190, 235), -1); p.stdin.write(im.tobytes())
    p.stdin.close(); rc = p.wait(); assert rc == 0, 'ffmpeg failed'
    if wav: os.unlink(wav)
    print(f'{out}  {len(fr)} frames, {len(real)}/{len({locate(n)[0] for n in fr})} shots with picture, {"with sound" if wav else "silent (no mix yet)"}, {os.path.getsize(out) / 1e6:.1f} MB, {time.time() - t0:.1f}s')


# ---- command line -----------------------------------------------------------------------------------------------------------------------------------
def main():
    a = sys.argv[1:]
    if '-h' in a or '--help' in a: print(__doc__); return
    def opt(n, d=None, flag=False):
        if n not in a: return False if flag else d
        i = a.index(n)
        if flag: a.pop(i); return True
        v = a[i + 1]; del a[i:i + 2]; return v
    rel = lambda p: p if p is None or os.path.isabs(p) else os.path.join(ROOT, p); draft, web = opt('--draft', flag=True), opt('--web', flag=True); size = opt('--size'); size = tuple(map(int, size.split('x'))) if size else ((1280, 536) if draft else (1920, 804) if web else SIZE)
    cfg = dict(size=size, frames=rel(opt('--frames', 'build/frames')), ink=rel(opt('--ink', 'build/ink')), audio=rel(opt('--audio', 'build/audio/mix.wav')), fill=opt('--fill', 'slate'), guide=opt('--guide', flag=True), trc={'srgb': 'iec61966-2-1'}.get(t := opt('--trc', 'bt709'), t))
    if opt('--no-audio', flag=True): cfg['audio'] = None
    if cfg['guide'] and not cfg['audio']: cfg['audio'] = 'guide'
    sel = opt('--shots') or opt('--range'); fr = segments(sel); out = rel(opt('--out')); procs = int(opt('--procs', '6')); crf = float(opt('--crf', '20' if draft else '19' if web else '14')); preset = opt('--preset', 'veryfast' if draft else 'slow'); still = opt('--still')
    if opt('--status', flag=True): miss = status(cfg); print('READY' if not miss else f'{sum(map(len, miss.values()))} frames missing in {len(miss)} shots'); return
    an = opt('--animatic')
    if an: animatic(rel(an), out or f'{ROOT}/build/animatic.mp4', size if size != SIZE else (1280, 536), cfg, fr); return
    if still:
        s, _, f = still.partition(':'); known([s]); f = min(int(f or 0), TL.DUR[s] - 1); C = Conform(cfg); rgb = C.frame(TL.START[s] + f, 'rgb24'); p = rel(a[0]) if a else f'{ROOT}/build/preview/post/{s}_{f:04d}.png'; os.makedirs(os.path.dirname(p), exist_ok=True); cv2.imwrite(p, rgb[..., ::-1]); print(p); return
    hevc, hw, both = opt('--hevc', flag=True), opt('--hw', flag=True), opt('--both', flag=True); want = set(fr); bad = {s: g for s, L in status(cfg, False).items() if (g := [f for f in L if TL.START[s] + f in want])}
    if bad: print(f'WARNING: {sum(map(len, bad.values()))} frames missing in {", ".join(bad)}; standing in with "{cfg["fill"]}"', flush=True)
    base = f'{ROOT}/out/kaeru' if not sel else f'{ROOT}/build/preview/post/cut_{sel.replace(",", "-")}'; outs = []
    if not (hevc or hw) or both: outs.append(dict(path=out or base + ('_web' if web else '') + '.mp4', kind='h264', crf=crf, preset=preset))
    if hevc or hw or both: outs.append(dict(path=(out if out and not both else (os.path.splitext(out)[0] if out else base) + '_hevc.mp4'), kind='hw' if hw else 'hevc', crf=crf + 1, preset=preset))
    conform(cfg, fr, outs, procs)


if __name__ == '__main__': main()
