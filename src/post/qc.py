#!/usr/bin/env python3
"""KAERU quality control: measures a movie or folders of frames, draws labelled contact sheets and a film barcode.   (project root, .venv/bin/python)

  src/post/qc.py out/kaeru.mp4                 full report, contact sheets, barcode -> build/preview/post/qc_kaeru*.jpg
  src/post/qc.py build/frames                  every rendered shot (EXR, PNG or JPG named %04d): also missing numbers, NaNs, fireflies, odd sizes
  src/post/qc.py build/frames/s08              one shot
Options: --every N  contact sheet step in frames (default 24, cue frames are always added)   --cols N (6)   --w PX tile width (420)   --sheet FILE.jpg
         --no-sheet   --shots s08,s09   --procs N (4)   --json FILE  every number, per shot and per frame
         --graded  EXR frames go through their mood first (default: plain AgX, what lighting sees)   --match  suggest exposure trims for grade.TRIM
Columns: Y mean luma 0-255 | EV log-average exposure in stops against mid grey | dEV jump over the incoming cut | hi% lo% clipped, crushed pixels
         flick  low-frequency flicker left after motion compensation, in code values: under .30 clean, over .60 visible on a calm shot | p95 its worst frames
         pump   whole-frame exposure flutter, 1/100 stop, upper quartile: under 1 clean, over 3 visible | mot mean motion per frame, % of the frame width | sat mean colour spread
Planned blacks, fades and flashes (edit.ADJ) are recognised and left out of the exposure numbers. Exit code 1 if something is broken.
"""
import json, math, multiprocessing as mp, os, re, subprocess, sys
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(ROOT, 'src'), HERE]
import cv2
from numba import njit
from kaeru import timeline as TL

FFMPEG = os.environ.get('FFMPEG', 'ffmpeg'); SMALL = (320, 134); _v = np.arange(256) / 255.
LIN = np.where(_v <= .04045, _v / 12.92, ((_v + .055) / 1.055) ** 2.4).astype(np.float32)


# ---- reading ----------------------------------------------------------------------------------------------------------------------------
def probe(path):
    """What ffmpeg says about a file (there is no ffprobe here), plus the true number of coded frames."""
    t = subprocess.run([FFMPEG, '-hide_banner', '-i', path], capture_output=True, text=True).stderr; d = dict(video=None, audio=None, size=(0, 0), fps=24.)
    m = re.search(r'Duration: (\d+):(\d+):([\d.]+)', t); d['duration'] = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.; m = re.search(r'bitrate: (\d+) kb/s', t); d['kbps'] = int(m[1]) if m else 0
    for l in t.splitlines():
        if ' Video: ' in l and not d['video']: d['video'] = l.split(' Video: ')[1].strip(); m = re.search(r'(\d{2,5})x(\d{2,5})', l); d['size'] = (int(m[1]), int(m[2])); m = re.search(r'([\d.]+) fps', l); d['fps'] = float(m[1]) if m else 24.
        if ' Audio: ' in l and not d['audio']: d['audio'] = l.split(' Audio: ')[1].strip()
    if d['video']: r = re.findall(r'frame=\s*(\d+)', subprocess.run([FFMPEG, '-hide_banner', '-i', path, '-map', '0:v:0', '-c', 'copy', '-f', 'null', '-'], capture_output=True, text=True).stderr); d['frames'] = int(r[-1]) if r else 0
    return d


def movie_frames(path, size, fps, start, n):
    """n decoded frames from `start`, point-sampled to at most 1280 wide: every sample is a true pixel, so clipping statistics are honest."""
    W, H = size; w = min(W, 1280) // 2 * 2; h = round(H * w / W / 2) * 2; seek = ['-ss', f'{(start - .5) / fps:.6f}'] if start else []
    p = subprocess.Popen([FFMPEG, '-hide_banner', '-loglevel', 'error', *seek, '-i', path, '-map', '0:v:0', '-frames:v', str(n), '-fps_mode', 'passthrough', '-vf', f'scale={w}:{h}:flags=neighbor+accurate_rnd+full_chroma_inp:in_color_matrix=bt709:in_range=tv:out_range=pc', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE, bufsize=w * h * 12)
    for f in range(n):
        b = p.stdout.read(w * h * 3)
        if len(b) < w * h * 3: break
        yield f, np.frombuffer(b, np.uint8).reshape(h, w, 3), {}
    p.stdout.close(); p.wait()


class Stills:
    """Reads EXR / PNG / JPG as display RGB. EXR goes through plain AgX, or through the mood of its shot."""
    def __init__(s, graded=False): s.graded, s.g = graded, {}
    def read(s, path, shot, f):
        if not path.endswith('.exr'):
            a = cv2.imread(path); return (None, {}) if a is None else (a[..., ::-1], dict(size=f'{a.shape[1]}x{a.shape[0]}'))
        import grade as G
        keep, null = os.dup(2), os.open(os.devnull, os.O_WRONLY); os.dup2(null, 2)    # a truncated EXR makes the library print dozens of lines
        try: a = G.load_exr(path)
        except Exception as e: return None, dict(error=str(e)[:80])
        finally: os.dup2(keep, 2); os.close(keep); os.close(null)
        b = np.nan_to_num(a, nan=0., posinf=0., neginf=0.); note = dict(size=f'{a.shape[1]}x{a.shape[0]}', nan=int((~np.isfinite(a)).any(-1).sum()), neg=int((b < -1e-4).any(-1).sum()), peak=float(b.max())); P = np.empty((3, *a.shape[:2]), np.float32); a = np.ascontiguousarray(a); note['hot'] = int(G._ingest(a, a.view(np.int32), P, np.float32(6.), np.float32(3.))[1])
        k = 2 if a.shape[1] >= 1600 else 1; b = b[::k, ::k]; h, w = b.shape[0] // 2 * 2, b.shape[1] // 2 * 2
        if (w, h) not in s.g: s.g[(w, h)] = G.Grader((w, h), 1)
        D = s.g[(w, h)].develop(np.ascontiguousarray(b[:h, :w]), G.mood_at(shot, f) if s.graded and shot in TL.MOOD else 'calm', G.TRIM.get(shot, 0.), neutral=not s.graded); return (np.clip(np.moveaxis(D, 0, -1), 0, 1) * 255 + .5).astype(np.uint8), note


def folder_shots(path):
    """{shot: (dir, extension, sorted frame numbers)} for a shot folder or a folder of shot folders, in film order."""
    def scan(d):
        for e in ('.exr', '.png', '.jpg', '.jpeg'):
            n = sorted(int(x[:-len(e)]) for x in os.listdir(d) if x.endswith(e) and x[:-len(e)].isdigit())
            if n: return d, e, n
    r = scan(path)
    if r: return {os.path.basename(os.path.abspath(path)): r}
    o = {s: r for s in sorted(os.listdir(path)) if os.path.isdir(f'{path}/{s}') and (r := scan(f'{path}/{s}'))}; return dict(sorted(o.items(), key=lambda kv: (TL.START.get(kv[0], 1e9), kv[0])))


def planned(shot, f):
    """True where the edit table itself blackens, fades or flashes the picture."""
    import edit as E
    a = E.ADJ.get(shot, {}); return any(x <= f < y for x, y in a.get('black', [])) or ('fade_in' in a and a['fade_in'][0] <= f < a['fade_in'][1]) or any(x <= f < x + n + t for x, n, t in a.get('flash', []))


# ---- measuring --------------------------------------------------------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _stats(im, lin):
    H, W, _ = im.shape; y = 0.; e = 0.; n = 0; hi = 0; lo = 0; top = 0; sat = 0
    for j in range(H):
        for i in range(W):
            r, g, b = int(im[j, i, 0]), int(im[j, i, 1]), int(im[j, i, 2]); mx = max(r, g, b); y += .2126 * r + .7152 * g + .0722 * b; hi += mx >= 254; lo += mx <= 1; top = max(top, mx); sat += mx - min(r, g, b)
            if not (i | j) & 1: e += math.log2(max(.2126 * lin[r] + .7152 * lin[g] + .0722 * lin[b], 5e-4)); n += 1
    N = H * W; return y / N, e / n, 100. * hi / N, 100. * lo / N, top, sat / N


def is_slate(im):
    """Reads the little bar code that edit.py prints on slates, previews and held frames."""
    import edit as E
    v = [int(im[y, x].mean()) for x, y in E.slate_cells(im.shape[1], im.shape[0])]; a, b = [q for q, k in zip(v, E.SLATE) if k], [q for q, k in zip(v, E.SLATE) if not k]; return min(a) - max(b) > 50


class Meter:
    """Streaming statistics of one shot. Flicker = what is left of a frame after subtracting its two motion-aligned neighbours, blurred so that grain does not count."""
    def __init__(s): s.rows, s.win, s.last = [], [], None; s.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST); s.grid = np.mgrid[:SMALL[1], :SMALL[0]].astype(np.float32)

    def add(s, f, im, note, stride=1):
        im = np.ascontiguousarray(im); y, e, hi, lo, top, sat = _stats(im, LIN); q = cv2.resize(im, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32) @ np.array([.2126, .7152, .0722], np.float32); r = dict(f=f, y=y, ev=e - math.log2(.18), hi=hi, lo=lo, top=top, sat=sat, **note)
        if s.win: r['d'] = float(np.abs(cv2.GaussianBlur(q, (0, 0), 1.2) - cv2.GaussianBlur(s.win[-1][1], (0, 0), 1.2)).mean())
        r['dup'] = s.last is not None and s.last.shape == im.shape and bool((s.last[::3, ::3] == im[::3, ::3]).all()); r['blk'] = y < 1.5 and top < 14; r['slate'] = is_slate(im); s.last = im; s.rows.append(r); s.win = s.win[-2:] + [(f, q)]
        if len(s.win) == 3 and s.win[2][0] - s.win[0][0] == 2 * stride and stride == 1: s.flicker(s.rows[-2])

    def flicker(s, r):
        a, b, c = (w[1] for w in s.win); u8 = lambda x: np.clip(x, 0, 255).astype(np.uint8); acc = 0; mo = 0.; yy, xx = s.grid
        for q in (a, c): v = s.dis.calc(u8(b), u8(q), None); acc = acc + cv2.remap(q, xx + v[..., 0], yy + v[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); mo += np.hypot(v[..., 0], v[..., 1]).mean() / 2
        d = cv2.GaussianBlur(b - acc / 2, (0, 0), 2.2) ** 2; r['flick'] = float(np.sqrt(d[d <= np.percentile(d, 75)].mean() * 1.9)); r['mot'] = float(mo / SMALL[0] * 100); r['pump'] = float(abs(np.log2(b.mean() + 1) - .5 * (np.log2(a.mean() + 1) + np.log2(c.mean() + 1))) * 100)


def work(j):
    """One shot, start to finish, in its own process: numbers, contact sheet tiles, barcode columns."""
    cv2.setNumThreads(1); M = Meter(); tiles, bars = [], []; s = j['shot']; st = j['stride']; pick = set(j['pick'])
    if j['kind'] == 'movie': src = movie_frames(j['path'], j['size'], j['fps'], j['start'], j['n'])
    else: R = Stills(j['graded']); src = ((f, *R.read(f'{j["path"]}/{f:04d}{j["ext"]}', s, f)) for f in j['frames'])
    bad = []
    for f, im, note in src:
        if im is None: bad.append(f); continue
        M.add(f, im, note, st); bars.append(cv2.resize(im, (1, 120), interpolation=cv2.INTER_AREA)[:, 0])
        if f in pick or not tiles: tiles.append((f, cv2.resize(im, (j['w'], round(j['w'] * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)))
    return s, M.rows, tiles, bars, bad


# ---- reporting --------------------------------------------------------------------------------------------------------------------------
def summary(shot, rows, want, stride, bad):
    ok = [r for r in rows if not (shot in TL.MOOD and planned(shot, r['f']))] or rows; v = lambda k, R=ok: np.array([r[k] for r in R if k in r] or [0.]); live = [r for r in ok if not r['dup'] and 'flick' in r]; slow = [r for r in live if r['mot'] < 1.5] or live; have = {r['f'] for r in rows} | set(bad); k = max(1, min(6, len(ok))); D = [r.get('d', 9.) for r in rows]
    stut = [rows[i]['f'] for i in range(1, len(rows) - 1) if stride == 1 and not (shot in TL.MOOD and planned(shot, rows[i]['f'])) and min(D[i - 1] if i > 1 else D[i + 1], D[i + 1]) > .6 and D[i] < .15 + .22 * min(D[i - 1] if i > 1 else D[i + 1], D[i + 1])]    # the picture stops for one frame while its neighbours keep moving
    return dict(shot=shot, n=len(rows), want=want, stride=stride, missing=[f for f in range(0, TL.DUR[shot], stride) if f not in have] if shot in TL.DUR and want else [], bad=bad, slates=[r['f'] for r in rows if r['slate']], y=float(v('y').mean()), ev=float(v('ev').mean()), ev_in=float(np.mean([r['ev'] for r in ok[:k]])), ev_out=float(np.mean([r['ev'] for r in ok[-k:]])),
                hi=float(v('hi').mean()), lo=float(v('lo').mean()), flick=float(np.median(v('flick', slow))), flick95=float(np.percentile(v('flick', live), 95)), pump=float(np.percentile(v('pump', slow), 75)), mot=float(v('mot').mean()), sat=float(v('sat').mean()), dup=[r['f'] for r in rows if r['dup']], stutter=[f for f in stut if f not in {r['f'] for r in rows if r['dup']}],
                black=[r['f'] for r in rows if r['blk'] and not (shot in TL.MOOD and planned(shot, r['f']))], black_planned=sum(r['blk'] for r in rows) - len([r for r in rows if r['blk'] and not (shot in TL.MOOD and planned(shot, r['f']))]), nan=int(v('nan', rows).sum()), neg=int(v('neg', rows).sum()), hot=float(v('hot', rows).mean()), peak=float(v('peak', rows).max()), sizes=sorted({r['size'] for r in rows if 'size' in r}))


def spans(L, st=1):
    o = []
    for f in L:
        if o and f - o[-1][1] == st: o[-1][1] = f
        else: o.append([f, f])
    return ', '.join(f'{a}-{b}' if b > a else str(a) for a, b in o[:6]) + (' ...' if len(o) > 6 else '')


def report(S):
    print(f'{"shot":5s}{"mood":9s}{"frames":>9s} {"Y":>6s} {"EV":>6s} {"dEV":>6s} {"hi%":>6s} {"lo%":>6s} {"flick":>6s} {"p95":>6s} {"pump":>6s} {"mot":>5s} {"sat":>4s}  notes'); prev = None; hard, soft = 0, 0
    for q in S:
        s = q['shot']; m = TL.MOOD.get(s, '-'); near = prev and s in TL.START and prev['shot'] in TL.START and TL.START[prev['shot']] + TL.DUR[prev['shot']] == TL.START[s]; d = q['ev_in'] - prev['ev_out'] if near else None; H, N = [], []; st = q['stride']
        if q['missing']: H.append(f'MISSING {len(q["missing"])}: {spans(q["missing"], st)}')
        if q['slates']: H.append(f'STAND-INS {len(q["slates"])}: {spans(q["slates"], st)}')
        if q['bad']: H.append(f'UNREADABLE {spans(q["bad"], st)}')
        if q['nan']: H.append(f'{q["nan"]} NaN pixels')
        if q['black']: (N if m == 'ink' else H).append(f'{len(q["black"])} black in the card' if m == 'ink' else f'BLACK {spans(q["black"], st)}')
        if q['dup'] and m != 'ink': (H if st == 1 else N).append(f'{len(q["dup"])} REPEATED: {spans(q["dup"], st)}')
        if q['stutter']: (N if m == 'ink' or len(q['stutter']) > .35 * q['n'] else H).append(f'picture animated on twos' if len(q['stutter']) > .35 * q['n'] else f'STUTTER {spans(q["stutter"])}')
        if len(q['sizes']) > 1: H.append('MIXED SIZES ' + ' '.join(q['sizes']))
        if q['black_planned']: N.append(f'{q["black_planned"]} planned black')
        if q['hi'] > 2. and m != 'ink': N.append('highlights clip')
        if q['lo'] > 25 and m != 'ink': N.append('shadows crushed')
        if m != 'ink' and st == 1 and (q['flick'] > .6 or q['pump'] > 3.) and q['mot'] < 1.5: N.append('FLICKER')
        if near and TL.MOOD[prev['shot']] == m and m != 'ink' and abs(d) > 1.1: N.append(f'{d:+.1f} stops at the cut, same mood')
        if q['hot'] > 40: N.append(f'{q["hot"]:.0f} fireflies a frame (the grade removes them)')
        if q['neg']: N.append(f'{q["neg"]} negative pixels')
        if q['peak']: N.append(f'peak {q["peak"]:.0f}')
        if st > 1: N.append(f'every {st} frames')
        want = len(range(0, TL.DUR[s], st)) if s in TL.DUR and q['want'] else q['n']; hard += len(H); soft += sum(not x.startswith(('peak', 'every', 'picture')) and 'planned' not in x and 'card' not in x for x in N)
        print(f'{s[:5]:5s}{m:9s}{q["n"]:5d}/{want:<3d} {q["y"]:6.1f} {q["ev"]:+6.2f} ' + (f'{d:+6.2f} ' if d is not None else '       ') + f'{q["hi"]:6.2f} {q["lo"]:6.2f} {q["flick"]:6.2f} {q["flick95"]:6.2f} {q["pump"]:6.2f} {q["mot"]:5.2f} {q["sat"]:4.0f}  {"; ".join(H + N)}'); prev = q
    return hard, soft


def match(S):
    """Trims that pull each shot half way to the median exposure of its mood, in stops, at most .35."""
    g = {}; t = {}
    for q in S: g.setdefault(TL.MOOD.get(q['shot'], '-'), []).append(q)
    for m, L in g.items():
        if m in ('ink', '-') or len(L) < 2: continue
        c = float(np.median([q['ev'] for q in L])); t.update({q['shot']: round(d, 2) for q in L if abs(d := float(np.clip((c - q['ev']) * .5, -.35, .35))) >= .08})
    print('suggested grade.TRIM =', dict(sorted(t.items())) or '{}  (already matched)')


def audio(path, info):
    """Duration, sample peak, true peak (4x oversampled around the loudest spots), loudness; and the peak envelope per film frame."""
    if not info['audio']: return ['audio   none'], None, None, 0
    b = subprocess.run([FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', path, '-map', '0:a:0', '-f', 'f32le', '-ac', '2', '-ar', '48000', '-'], capture_output=True).stdout; x = np.frombuffer(b, np.float32).reshape(-1, 2)
    if not len(x): return ['audio   empty'], None, None, 1
    import edit as E
    m = np.abs(x).max(1); pk, tp = E.true_peak(x); i = int(m.argmax()); n = len(m) // 2000 * 2000; env = m[:n].reshape(-1, 2000).max(1); db = lambda v: 20 * math.log10(max(v, 1e-9))
    t = subprocess.run([FFMPEG, '-hide_banner', '-nostats', '-i', path, '-map', '0:a:0', '-af', 'ebur128', '-f', 'null', '-'], capture_output=True, text=True).stderr; I = re.findall(r'I:\s+(-?[\d.]+) LUFS', t); R = re.findall(r'LRA:\s+(-?[\d.]+) LU', t); over = int((m >= .9999).sum())
    return [f'audio   {info["audio"]}', f'        {len(x) / 48000:.3f} s, peak {db(pk):+.2f} dBFS at {i / 48000:.2f} s, true peak {db(tp):+.2f} dBTP, {I[-1] if I else "?"} LUFS, range {R[-1] if R else "?"} LU, first sound {(m > 1e-3).argmax() / 48000:.2f} s' + (f'   CLIPS on {over} samples' if over else '')], len(x) / 48000, env, int(over > 0)


# ---- pictures ------------------------------------------------------------------------------------------------------------------------------
def put(im, t, x, y, s, col, right=False):
    th = max(1, round(s * 2.2)); (w, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, s, th); x = int(x - w if right else x); cv2.putText(im, t, (x, int(y)), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), th + 2, cv2.LINE_AA); cv2.putText(im, t, (x, int(y)), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


def sheets(base, tiles, cols, rows=11):
    """tiles: [(rgb, label, tag)]. Several pages if needed."""
    out = []; pages = [tiles[i:i + cols * rows] for i in range(0, len(tiles), cols * rows)]
    for n, P in enumerate(pages):
        h, w = max(t[0].shape[0] for t in P), max(t[0].shape[1] for t in P); S = np.full((-(-len(P) // cols) * (h + 3), cols * (w + 3), 3), 14, np.uint8); k = w / 420.
        for i, (im, a, b) in enumerate(P):
            t = np.ascontiguousarray(im).copy(); put(t, a, 7 * k, 18 * k, .46 * k, (255, 214, 96)); b and put(t, b, w - 7 * k, 18 * k, .46 * k, (120, 230, 255), True); y, x = i // cols * (h + 3), i % cols * (w + 3); S[y:y + t.shape[0], x:x + t.shape[1]] = t
        p = base if len(pages) == 1 else f'{os.path.splitext(base)[0]}_{n + 1}.jpg'; os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True); cv2.imwrite(p, S[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]); out.append(p)
    return out


def barcode(path, res, env=None):
    """The whole film on one strip: every frame squeezed to one column, then luma, flicker and motion, and sound, with cuts and cues."""
    X, n = {}, 0
    if all(s in TL.START for s, *_ in res) and len(res) > 1: X = {s: TL.START[s] for s, *_ in res}; n = TL.TOTAL
    else:
        for s, rows, *_ in res: X[s] = n; n += rows[-1]['f'] + 1 if rows else 0
    k = max(1, 1400 // max(n, 1)); L = 58; W = L + n * k + 12; im = np.full((470, W, 3), 16, np.uint8); amber, cyan, red, grey = (255, 190, 80), (90, 205, 235), (255, 80, 60), (72, 70, 68)
    for y, h, t in ((26, 150, 'film'), (186, 120, 'luma'), (316, 64, 'flick'), (390, 60, 'sound')): cv2.rectangle(im, (L - 1, y - 1), (L + n * k, y + h), (34, 33, 32), 1); put(im, t, 6, y + h / 2 + 4, .42, (160, 156, 150))
    for s, rows, _, bars, _ in res:
        if not rows: continue
        x0 = L + X[s] * k; F = [r['f'] for r in rows]; nx = F[1:] + [F[-1] + (F[-1] - F[-2] if len(F) > 1 else 1)]
        for r, b, e in zip(rows, bars, nx):
            a, z = x0 + r['f'] * k, min(x0 + e * k, W - 1); im[26:176, a:z] = cv2.resize(b[:, None], (1, 150), interpolation=cv2.INTER_LINEAR)
            if 'flick' in r: h = int(min(r['flick'] / 1.2, 1.) * 62); im[379 - h:379, a:z] = red if r['flick'] > .6 else (150, 120, 90)
        P = np.array([[x0 + r['f'] * k, 305 - r['y'] / 255 * 118] for r in rows], np.int32); cv2.polylines(im, [P], False, amber, 1, cv2.LINE_AA)
        if any('mot' in r for r in rows): cv2.polylines(im, [np.array([[x0 + r['f'] * k, 379 - min(r['mot'] / 6., 1.) * 62] for r in rows if 'mot' in r], np.int32)], False, cyan, 1, cv2.LINE_AA)
        cv2.line(im, (x0, 20), (x0, 452), grey, 1); put(im, s, x0 + 3, 16, .4, (225, 220, 210))
        for q, f, *_ in TL.CUES: q == s and cv2.line(im, (x0 + f * k, 177), (x0 + f * k, 183), cyan, 1)
    if env is not None and n:
        for i, v in enumerate(env[:n]): h = int(max(0., 1 + 20 * math.log10(max(v, 1e-4)) / 54.) * 58); im[449 - h:449, L + i * k:L + (i + 1) * k] = (120, 150, 120) if v < .9999 else red
    cv2.imwrite(path, im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93]); return path


def main():
    a = sys.argv[1:]
    def opt(n, d=None, flag=False):
        if n not in a: return False if flag else d
        i = a.index(n)
        if flag: a.pop(i); return True
        v = a[i + 1]; del a[i:i + 2]; return v
    if not a or '-h' in a or '--help' in a: print(__doc__); return 0
    ev, cols, w, sheet, only, js, procs = int(opt('--every', '24')), int(opt('--cols', '6')), int(opt('--w', '420')), opt('--sheet'), opt('--shots'), opt('--json'), int(opt('--procs', '4')); nosheet, mt, graded = (opt(x, flag=True) for x in ('--no-sheet', '--match', '--graded')); path = a[0].rstrip('/'); only = only.split(',') if only else None
    pick = lambda s, n: [f for f in range(n) if f % ev == 0] + ([f for q, f, *_ in TL.CUES if q == s] if ev <= 48 else []); jobs, tail, hard, env, al = [], [], 0, None, []; movie = os.path.isfile(path)
    if not os.path.exists(path): print(f'no such file or folder: {path}'); return 2
    if movie:
        info = probe(path); N = info['frames']; print(f'{path}\nvideo   {info["video"]}\n        {info["duration"]:.3f} s, {info["kbps"] / 1000:.1f} Mbit/s, {os.path.getsize(path) / 1e6:.1f} MB'); al, ad, env, clip = audio(path, info); print('\n'.join(al)); hard += clip
        if abs(N - TL.TOTAL) < 12: cut = [(s, TL.START[s], min(TL.DUR[s], N - TL.START[s])) for s in TL.START if not only or s in only]; want = TL.TOTAL
        elif only and all(s in TL.DUR for s in only) and sum(TL.DUR[s] for s in only) == N: cut = [(s, sum(TL.DUR[q] for q in only[:i]), TL.DUR[s]) for i, s in enumerate(only)]; want = N
        else: cut = [(os.path.splitext(os.path.basename(path))[0], 0, N)]; want = N
        jobs = [dict(kind='movie', path=path, size=info['size'], fps=info['fps'], shot=s, start=b, n=n, stride=1, pick=pick(s, n), w=w) for s, b, n in cut if n > 0]; dur = N / info['fps']; hard += N != want
        tail.append(f'total   {N} frames = {dur:.3f} s' + ('  (timeline: exact)' if N == want == TL.TOTAL else f'  (timeline {want}: {N - want:+d} frames)' if N != want else '') + (f', audio minus video {(ad - dur) * 1000:+.1f} ms' if ad else ''))
        if ad and abs(ad - dur) > .06: hard += 1; tail.append('        SOUND AND PICTURE DIFFER IN LENGTH')
    else:
        for s, (d, e, F) in folder_shots(path).items():
            if only and s not in only: continue
            jobs.append(dict(kind='stills', path=d, ext=e, shot=s, frames=F, stride=int(min(np.diff(F))) if len(F) > 1 else 1, pick=pick(s, F[-1] + 1), w=w, graded=graded))
    if not jobs: print(f'nothing to measure in {path}'); return 1
    if len(jobs) == 1 or procs == 1: res = [work(j) for j in jobs]
    else:
        with mp.get_context('spawn').Pool(min(procs, len(jobs))) as pool: got = {r[0]: r for r in pool.imap_unordered(work, sorted(jobs, key=lambda j: -j.get('n', len(j.get('frames', []))))) }; res = [got[j['shot']] for j in jobs]
    S = [summary(s, rows, True, j['stride'], bad) for (s, rows, _, _, bad), j in zip(res, jobs) if rows or bad]; h, soft = report(S); hard += h; print('\n'.join(tail) or f'total   {sum(q["n"] for q in S)} frames in {len(S)} shots')
    if not movie and not only and any(q['shot'] in TL.START for q in S): gone = [s for s in TL.START if TL.MOOD[s] != 'ink' and s not in {q['shot'] for q in S}]; gone and print('no frames yet:', ' '.join(gone))
    if mt: match(S)
    base = sheet or f'{ROOT}/build/preview/post/qc_{os.path.splitext(os.path.basename(os.path.abspath(path)))[0]}.jpg'
    if not nosheet:
        cues = {(s, f): n for s, f, n, _ in TL.CUES}; T = [(im, f'{s[:12]} {f:03d}' + (f'  {TL.START[s] + f:04d}' if s in TL.START else ''), cues.get((s, f), '')) for s, _, tiles, _, _ in res for f, im in tiles]; print('sheets ', *sheets(base, T, cols), barcode(f'{os.path.splitext(base)[0]}_barcode.jpg', res, env))
    if js: json.dump(dict(shots=S, frames={s: rows for s, rows, *_ in res}), open(js, 'w'), default=float); print(js)
    print('VERDICT ' + ('clean' if not hard and not soft else f'{hard} broken, {soft} worth a look')); return int(hard > 0)


if __name__ == '__main__': sys.path.insert(0, HERE); import qc; sys.exit(qc.main())    # run as module 'qc' so the numba cache and the workers agree on its name
