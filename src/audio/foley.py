#!/usr/bin/env python3
"""KAERU foley: every sound of the film, placed.

    .venv/bin/python src/audio/foley.py              -> build/audio/stem_sfx.wav, stem_amb.wav (as long as timeline.py says: 98.0 s; 48 kHz stereo float), foley/<group>.wav and foley_log.json
    .venv/bin/python src/audio/foley.py --watch      only look at the shots again -> build/audio/seen/sNN.json (done by every run, but only for shots that changed)
    .venv/bin/python src/audio/foley.py --blind      do not start Blender: use what was seen last time, else the defaults on this page

TIMING comes from timeline.CUES, refined by build/events.json ([{shot, frame, name, params}]) if it exists, else by the EVENTS list inside each shot module: an event
overrides the nearest locked cue of the same name in its shot (within 12 frames), everything placed relative to that cue moves with it, and names without a cue are
added by themselves (table EXTRA; params understood there: gain dB, pan -1..1, power, pos (x, y[, z]) = where it is, the pan then follows from the camera).
STAGING comes from the shots themselves. look() builds every shot in the real Blender (light lane, nothing is rendered, 5 to 30 s a shot, only when its source changed) and
writes down what matters to the ear: footfalls (a foot is down when it stands still, on the rim or on a moving stick), his mouth, eyes and throat, the wind at his headband,
where he, his blade, the sticks and the fork sit on the screen, when a stick passes his head or the lens. Move a foot and the step follows. If Blender cannot be had, the last
good look is used, and failing that the numbers on this page.

How to read a placement:   P('clack', t(f), -11, pan=-.1, room='hall.5', wet=-9, power=1.2)
    -11       loudness of its loudest 100 ms in LUFS as it leaves this desk; the finished mix is about 4 dB louder (master gain, see mix_report.txt)
    pan       -1..1;  hi/lo  low-/high-pass in Hz (distance, walls, water);  rate  playback speed (<1 = bigger and slower)
    room/wet  reverb and send level in dB. 'hall.5' is the hall with half a second of extra damping: the fight is played dry, the lonely scenes ring
    key by span   this sound LEADS for `span` seconds: mix.py pushes everything else out of its critical bands until it stands `by` dB above them, by at most `key` dB
    grp       voice, hit, feet, move: the stem it goes to (by itself from the name, see GROUP)
    through   the dead stops do not touch it: what the picture shows moving on through the stop
    seed      which variant of the sound; by itself the act and a running number. An addition gets a seed with a plus ('+pierce'): it is not counted, so nothing that was there before changes its voice
D.hole(t, frames, dB) is a dead stop of the whole world, music and reverb included, for the last frames before t. The hole makes the hit: it is worth more than any fader. A foot or a drop that falls
just in front of it is led round it (tidy, below): a stop that chops the head off a sound is not silence, it is a tick. And silence is money: complete (still=True) only before the eight great blows of the
fight and before the breach. In every other stop everybody stops playing, but the hall rings on, 13 dB down (ring_on in mix.py).
foley_log.json holds {info, log}: what was seen, moved, unknown or left silent on purpose, every contact with the sound that answers it, every hole, and every sound with its place, its attack and its
spectrum, for the audits in mix.py.
The film is rendered as seven acts with hard walls between them: a reverb tail never leaks into the silence of s17, the dry click of s18 or the smash to black.
"""
import os, sys, json, math, re, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); SEEN = os.path.join(ROOT, 'build', 'audio', 'seen'); READER = 4
try: import bpy
except ImportError: bpy = None


# ======================================================================================================================
#  watching the picture (this first part also runs inside Blender's own Python)
# ======================================================================================================================
def sources(sid):
    """The files a look at this shot depends on: the shot, the shots it borrows from, and the machinery that moves things (not the fluids, the light or the sets)."""
    d = os.path.join(ROOT, 'src', 'kaeru'); o, todo = [], [sid]
    while todo:
        q = todo.pop(); f = os.path.join(d, 'shots', q + '.py')
        if q in o or not os.path.exists(f): continue
        o.append(q); todo += re.findall(r'(?:from \.|from kaeru\.shots\.|shots\.)(s\d\d)\b', open(f).read())
    return [os.path.join(d, 'shots', q + '.py') for q in sorted(o)] + [os.path.join(d, q + '.py') for q in ('anim', 'poses', 'rig', 'shot', 'timeline')]


def stamp_of(sid):
    h = hashlib.md5(str(READER).encode())
    for f in sources(sid): os.path.exists(f) and h.update(open(f, 'rb').read())
    return h.hexdigest()


def see(sid, out):
    """Inside Blender: build the shot up to the point where it would be rendered, then ask it questions, frame by frame."""
    import importlib, time, numpy as np
    from kaeru import core as C, props as PR, shot as SH
    class Enough(BaseException): pass
    def enough(*a, **k): raise Enough()
    key = stamp_of(sid); t0 = time.time(); m = importlib.import_module('kaeru.shots.' + sid); C.reset(); S = SH.Shot(sid); S.mode = 'check'; S.finish = enough; forks = []; load = PR.Fork.load.__func__; err = None
    def caught(cls, *a, **k): o = load(cls, *a, **k); forks.append(o); return o
    PR.Fork.load = classmethod(caught)
    try: m.build(S)
    except Enough: pass
    except Exception as e: err = repr(e)[:300]
    PR.Fork.load = classmethod(load); F = range(S.dur); lens = bool(getattr(S, 'cam_M', None)); r3 = lambda v: [round(float(c), 3) for c in v]; q = dict(key=key, err=err, dur=S.dur)
    q['events'] = [(float(e[0]), e[1], {k: v for k, v in ((e[2] if len(e) > 2 else {}) or {}).items() if isinstance(v, (int, float, str, list, tuple))}) for e in m.EVENTS]
    def xd(p, f): v = S.ndc(np.asarray(p, float), f); return [round(float(v[0]), 3), round(float(v[2]), 2)]      # screen x -1..1, distance from the lens
    fr, sk = S._frog, S._sticks; fr = fr if fr is not None and fr.out is not None else None; L = {}
    if sk is not None:
        for k in 'ab':
            T = np.array([np.asarray(sk.tip(k, f), float) for f in F]); A = np.array([np.asarray(sk.axis(k, f), float) for f in F]); A /= np.linalg.norm(A, axis=1)[:, None]; L[k] = (T, A)
            if lens: q[k] = [xd(t, f) for t, f in zip(T, F)]; q[k + '_mid'] = [xd(t + a * 8., f) for t, a, f in zip(T, A, F)]; c = np.array([S.cam_M[f][:3, 3] for f in F]); u = np.clip(((c - T) * A).sum(1), 0, 90); q[k + '_lens'] = r3(np.linalg.norm(c - T - A * u[:, None], axis=1))
    if fr is not None:
        H = np.array([fr.world('head', f, (0, -.3, 2.7)) for f in F]); P = [fr.out['raw'][int(np.clip(f - fr.f0, 0, len(fr.out['raw']) - 1))]['pose'] for f in F]
        if lens: q['frog'] = [xd(h, f) for h, f in zip(H, F)]; q['blade'] = [xd(fr.blade(f, .5), f) for f in F]
        for k in ('mouth', 'throat', 'blink'): q[k] = r3([float(np.max(p.get(k, 0))) for p in P])
        q['wind'] = r3([np.linalg.norm(p.get('wind', (0, 0, 0))) for p in P])
        for k, (T, A) in L.items(): u = np.clip(((H - T) * A).sum(1), 0, 90); q[k + '_gap'] = r3(np.linalg.norm(H - T - A * u[:, None], axis=1))
        q['steps'] = []
        for g in 'LR':       # a foot is down when it does not move: against the room, or against the stick he runs on
            X_ = np.array([fr.world('toes.' + g, f) for f in F]); v = np.linalg.norm(np.diff(X_, axis=0), axis=1); free = v.copy()
            for T, A in L.values(): s_ = ((X_ - T) * A).sum(1); rr = X_ - T - s_[:, None] * A; w = np.hypot(np.diff(s_), np.linalg.norm(np.diff(rr, axis=0), axis=1)); v = np.where(np.linalg.norm(rr, axis=1)[1:] < 2.2, np.minimum(v, w), v)
            for i in range(1, len(v)):
                if v[i] < .13 <= v[i - 1] and max(v[max(0, i - 3):i]) > .35: q['steps'].append((round(i - 1 + float(np.clip(v[i - 1] / max(v[max(0, i - 3):i].max(), 1e-6), 0, 1)), 2), g))      # it came to rest somewhere inside the last frame: as late as it still travelled
        q['steps'].sort()
    if forks and lens: q['fork'] = [xd(forks[0].matrix(f)[:3, 3], f) for f in F]
    if lens:
        q['spots'] = {}
        for f, n, p in reversed(q['events']):
            if len(p.get('pos', ())) >= 2: q['spots'][n] = q['spots'][f'{n}@{f:g}'] = xd((*p['pos'][:2], p['pos'][2] if len(p['pos']) > 2 else C.BROTH_Z), int(np.clip(f, 0, S.dur - 1)))
    os.makedirs(out, exist_ok=True); f = os.path.join(out, sid + '.json'); json.dump(q, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f); print(f'[seen] {sid} {time.time() - t0:.1f} s' + (f'  (stopped early: {err})' if err else ''), flush=True)


if bpy is not None and __name__ == '__main__':
    _a = sys.argv[sys.argv.index('--') + 1:]
    for _s in _a[2:]:
        try: see(_s, _a[1])
        except Exception as e: print(f'[seen] {_s} FAILED {e!r}'[:400], flush=True)
    sys.exit(0)

sys.path[:0] = [HERE, os.path.join(ROOT, 'src')]
import numpy as np
from functools import lru_cache
from scipy import signal as sg
from scipy.ndimage import map_coordinates
import sfx as X
from sfx import SR, N, db
from kaeru import timeline as TL

FPS = TL.FPS; LEN = TL.TOTAL * SR // FPS; AUD = os.path.join(ROOT, 'build', 'audio'); EVJ = os.path.join(ROOT, 'build', 'events.json'); STORE = os.path.join(ROOT, 'build', 'cache', 'foley')
T = lambda shot, f=0.: (TL.START[shot] + f) / FPS


def look(lanes=3, patience=420.):
    """Send Blender to every shot whose source changed since the last look."""
    import subprocess, time, signal
    shots = [s for s in TL.START if os.path.exists(os.path.join(ROOT, 'src', 'kaeru', 'shots', s + '.py'))]
    def fresh(s):
        try: return json.load(open(os.path.join(SEEN, s + '.json')))['key'] == stamp_of(s)
        except Exception: return False
    todo = [s for s in shots if not fresh(s)]
    if not todo: print(f'  picture: all {len(shots)} shots as last seen'); return
    tool = os.path.realpath(os.path.join(ROOT, 'tools', 'bl')); print(f'  picture: looking again at {" ".join(todo)}', flush=True); t0 = time.time(); J = []
    if not os.path.exists(tool): print('  (tools/bl is missing, cannot look)'); return
    for i in range(min(lanes, len(todo))): J.append(subprocess.Popen(['nice', '-n', '10', sys.executable, tool, os.path.abspath(__file__), '--see', SEEN, *todo[i::lanes]], env={**os.environ, 'BL_LIGHT': '1', 'BL_TIMEOUT': str(int(patience))}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace'))
    for j in J:
        try: o, _ = j.communicate(timeout=max(5., patience + 60 - (time.time() - t0)))
        except subprocess.TimeoutExpired: j.send_signal(signal.SIGINT); o, _ = j.communicate()
        for l in o.splitlines(): l.startswith('[seen]') and ('FAILED' in l or 'stopped' in l) and print('  ' + l)
    print(f'  picture: {sum(map(fresh, todo))} of {len(todo)} read in {time.time() - t0:.0f} s')


class Picture:
    """What the shots look like to the ear. Every question takes a default, so the desk works just as well with no picture at all."""
    def __init__(s, blind=False):
        if not blind:
            try: look()
            except Exception as e: print('  (cannot look at the shots:', repr(e)[:200], ')')
        s.S, s.how = {}, {}
        for sh in TL.START:
            try: q = json.load(open(os.path.join(SEEN, sh + '.json'))); s.S[sh] = q; s.how[sh] = ('seen' if q['key'] == stamp_of(sh) else 'old look') + (' (partly)' if q.get('err') else '')
            except Exception: s.how[sh] = 'by the page' if os.path.exists(os.path.join(ROOT, 'src', 'kaeru', 'shots', sh + '.py')) else 'ink'
    def _q(s, sh, who): v = s.S.get(sh, {}).get(who); return v if v else None
    def x(s, sh, f, who='frog', default=None):
        """Screen position -1..1 (beyond = outside the frame), or the default."""
        v = s._q(sh, who)
        if v is None: return default
        x, z = (np.interp(f, np.arange(len(v)), [q[i] for q in v]) for i in (0, 1)); return float(np.clip(x, -2, 2)) if z > .3 else default
    def pan(s, sh, f, who='frog', default=0., k=.62, most=.8): x = s.x(sh, f, who); return default if x is None else float(np.clip(k * x, -most, most))
    def spot(s, sh, name, default=0., f=None):
        """Pan of the place an event happens at (its `pos`); f: which one, if there are several of that name."""
        v = s._q(sh, 'spots') or {}; p = (v.get(f'{name}@{f:g}') if f is not None else None) or v.get(name); return float(np.clip(.62 * p[0], -.8, .8)) if p and p[1] > .3 else default
    def steps(s, sh, f0, f1, default):
        """(frame, foot 0|1) of every footfall between f0 and f1."""
        v = s._q(sh, 'steps'); return [(float(f), 'LR'.index(g)) for f, g in v if f0 <= f <= f1] if v is not None and s._q(sh, 'frog') else [(float(f), i % 2) for i, f in enumerate(default) if f0 <= f <= f1]
    def swing(s, sh, f0, f1, who, default):
        """(frame, side) of a stick's closest pass by his head between two frames; side = +1 when it crosses the screen left to right."""
        return s._dip(sh, f0, f1, who + '_gap', who + '_mid', default)
    def near(s, sh, who, f0, f1, default):
        """(frame, side) of the moment a stick, or his blade, is closest to the lens."""
        return s._dip(sh, f0, f1, who + '_lens', who + '_mid', default)
    def _dip(s, sh, f0, f1, gap, mid, default):
        who = gap.split('_')[0]; g, x = s._q(sh, gap) or (gap.endswith('_lens') and [q[1] if q[1] > .5 else 99. for q in s._q(sh, who) or []]) or None, s._q(sh, mid) or s._q(sh, who); a, b = int(f0), int(f1)
        if g is None or x is None or b >= len(g): return default
        i = a + int(np.argmin(g[a:b + 1])); y = np.array(g[max(0, i - 1):i + 2], float); d = (y[0] - y[2]) / (2 * (y[0] - 2 * y[1] + y[2]) + 1e-9) if len(y) == 3 else 0.; return i + float(np.clip(d, -.5, .5)), 1 if x[min(b, i + 3)][0] > x[max(a, i - 3)][0] else -1
    def way(s, sh, f0, f1, who, default=1):
        """+1 when it moves to the right between two frames, -1 to the left."""
        a, b = s.x(sh, f0, who), s.x(sh, f1, who); return default if a is None or b is None or abs(a - b) < .02 else (1 if b > a else -1)
    def opens(s, sh, f0, f1, default, what='mouth', part=.45, least=.08):
        """The frame in which his mouth (or throat) passes `part` of the widest it gets between f0 and f1: where a voice may start."""
        v = s._q(sh, what)
        if v is None: return default
        w = np.array(v[max(0, int(f0)):int(f1) + 1], float); lo = float(w[0]) if len(w) else 0.
        if not len(w) or w.max() - lo < least: return default
        h = lo + part * (w.max() - lo); i = int(np.argmax(w > h)); return float(f0) + i - (w[i] - h) / (w[i] - w[i - 1]) if i else float(f0)
    def wind(s, sh, f, default=60.): v = s._q(sh, 'wind'); return default if v is None else float(np.interp(f, np.arange(len(v)), v))


# ======================================================================================================================
#  cues
# ======================================================================================================================
ALIAS = {'footstep': 'step', 'foot': 'step', 'run_step': 'step', 'steps': 'step', 'splash_big': 'splash', 'eye': 'eye_open', 'click_final': 'click', 'noodle_slurp': 'slurp', 'guard': 'tsuba', 'spark': 'sparks', 'chip': 'chips', 'tail': 'flap', 'tails': 'flap', 'cloth': 'rustle',
         'land_rim': 'land', 'water_drop': 'drip', 'drop': 'drip', 'eruption': 'breach', 'glint_run': 'glint', 'swing': 'swish', 'steel_glint': 'glint', 'heel': 'step', 'lightning': 'thunder'}


class Cues:
    """Locked cues, refined by the shots' own event lists when they exist."""
    def __init__(s, picture):
        s.L = {}; s.P = {}; s.extra = []; s.moved = []; s.mute = []; s.seen = []; s.V = picture; ev = {}
        for sh, f, nm, _ in TL.CUES: s.L.setdefault((sh, nm), []).append(float(f))
        E = json.load(open(EVJ)) if os.path.exists(EVJ) else [dict(shot=sh, frame=f, name=n, params=p) for sh, q in picture.S.items() for f, n, p in q.get('events', [])]
        for e in E:
            nm = ALIAS.get(e['name'], e['name'])
            if nm == 'run': continue                                    # a stretch of running, not a sound: the feet themselves are heard through Picture.steps
            if e.get('shot') in TL.START and -24 <= e['frame'] <= TL.DUR[e['shot']] + 24: p = dict(e.get('params') or {}, _raw=e['name'], _f=float(e['frame'])); ev.setdefault((e['shot'], nm), []).append((float(p.get('at', e['frame'])), p)); s.seen.append((e['shot'], float(p.get('at', e['frame'])), nm))            # `at`: the exact moment between two frames, if the animator knows it
        for k, lst in ev.items():
            free = sorted(lst, key=lambda q: q[0])
            for i, f in enumerate(s.L.get(k, [])):
                near = [q for q in free if abs(q[0] - f) <= 12]
                if near: q = min(near, key=lambda q: abs(q[0] - f)); free.remove(q); s.L[k][i] = q[0]; s.P[(*k, i)] = q[1]; s.moved += [(k[0], k[1], f, q[0])] if q[0] != f else []
            s.extra += [(k[0], f, k[1], p) for f, p in free]
    def __call__(s, shot, name, k=0): return s.L[(shot, name)][k]
    def many(s, shot, name): return s.L.get((shot, name), [])
    def par(s, shot, name, what, default, k=0): v = s.P.get((shot, name, k), {}).get(what); return default if v is None else type(default)(v)
    def sort(s, shot, name, f0, f1): return [f for sh, f, nm, _ in s.extra if sh == shot and nm == name and f0 <= f <= f1]
    def take(s, shot, *names, f0=-99., f1=999.):
        """[(frame, params)] of the un-cued events the shot exported itself. Claimed here, so EXTRA does not play them as well."""
        mine = lambda e: e[0] == shot and e[2] in names and f0 <= e[1] <= f1; r = sorted(((e[1], e[3]) for e in s.extra if mine(e)), key=lambda q: q[0]); s.extra = [e for e in s.extra if not mine(e)]; return r
    def own(s, shot, *names): return [f for f, _ in s.take(shot, *names)]
    def feet(s, shot, f0, f1, default):
        """[(frame, foot 0|1)] of a run: the animator's own list if he exported one, else his feet as seen, else the numbers on the page."""
        v = s.take(shot, 'step', f0=f0, f1=f1); return [(f, max(0, 'LR'.find(str(p.get('foot') or 'LR'[i % 2])[0]))) for i, (f, p) in enumerate(v)] if len(v) > 2 else s.V.steps(shot, f0, f1, default)
    def at(s, shot, name, default): r = s.own(shot, *([name] if isinstance(name, str) else name)); return r[0] if r else default
    def silent(s, shot, *names):
        """Events the shot exports and this page leaves silent on purpose."""
        s.mute += [f'{shot} f{f:g} {"/".join(names)}' for f in s.own(shot, *names)]


# ======================================================================================================================
#  the desk
# ======================================================================================================================
def tame(x, top):
    """Round the sub-millisecond spikes that stick out above `top` (oversampled shoulder): a footstep keeps its snap without owning the master bus."""
    if np.abs(x).max() <= top: return x
    k = .5 * top; y = sg.resample_poly(x, 4, 1, axis=0); a = np.abs(y); return x + sg.resample_poly(np.where(a > k, np.sign(y) * (k + (top - k) * np.tanh((a - k) / (top - k))) - y, 0.), 1, 4, axis=0)[:len(x)]


def shape(x, sync, lv, pan=0., hi=None, lo=None, rate=1., rev=False, width=1., order=2, crest=15., eq=None, flip=False):
    """Speed, filters, level, position, polarity. Returns stereo float32 and the moved sync point."""
    if rate != 1.: pad = N(.02); z = np.zeros((pad,) + x.shape[1:]); x = np.concatenate([z, x, z]); x = sg.resample(x, max(8, int(len(x) / rate)), axis=0); sync = (sync + .02) / rate
    if rev: x = x[::-1]; sync = len(x) / SR - sync
    if hi: x = X.lp(x, hi, order)
    if lo: x = X.hp(x, lo, 2)
    if eq: x = X.eq(x, *eq)
    if x.ndim == 1: q = (pan + 1) * math.pi / 4; x = np.stack([x * math.cos(q), x * math.sin(q)], 1)
    else: m, d = (x[:, :1] + x[:, 1:]) / 2, (x[:, :1] - x[:, 1:]) / 2 * width; q = (pan + 1) * math.pi / 4; x = np.concatenate([m + d, m - d], 1) * [math.cos(q) * math.sqrt(2), math.sin(q) * math.sqrt(2)]
    x = x * db(lv - X.loud(x))
    if crest:
        for _ in range(2): x = tame(x, float(db(lv + crest))); x = x * db(lv - X.loud(x))
    return (-x if flip else x).astype(np.float32), sync


_SRC = None
def _job(s):
    """One placement, rendered; kept on disk (build/cache/foley) until the library or the placement changes."""
    global _SRC
    if _SRC is None: _SRC = hashlib.md5(open(os.path.join(HERE, 'sfx.py'), 'rb').read()).hexdigest()
    h = hashlib.md5(repr((_SRC, 1, s['name'], str(s['seed']), sorted((k, str(v)) for k, v in s['p'].items()), sorted((k, str(v)) for k, v in s['shape'].items()))).encode()).hexdigest(); f = os.path.join(STORE, h + '.npy')
    try: y = np.load(f); return y[1:], float(y[0, 0]), h
    except Exception: pass
    x, sync = X.make(s['name'], s['seed'], **s['p']); y, sync = shape(x, sync, **s['shape'])
    try: os.makedirs(STORE, exist_ok=True); g = f'{f}.{os.getpid()}.tmp.npy'; np.save(g, np.concatenate([np.array([[sync, 0]], np.float32), y])); os.replace(g, f)
    except OSError: pass
    return y, sync, h


@lru_cache(32)
def space(kind):
    """A room of the library, or 'hall.5': the same room with an extra damping of .5 s (RT60): shorter and, on purpose, quieter."""
    k, _, q = kind.partition('.'); h = X.ir(k)
    if not q: return h
    t = np.arange(len(h)) / SR; h = h * (10 ** (-3 * t / float('.' + q)))[:, None]; e = np.cumsum((h[::-1] ** 2).sum(1))[::-1]; return h[:max(64, int(np.argmax(e < 1e-7 * e[0])) or len(h))]


def gate(d, depth, pre, fade):
    """A dead stop as a gain in dB; d = seconds from the blow (negative: before it). It closes softly, so that the tail of a drum does not tick, and is open again just before the blow. mix.py cuts the score
    with the same curve."""
    return -depth * np.minimum(np.clip((d + pre + fade) / fade, 0, 1) ** 1.6, np.clip((-.0025 - d) / .0035, 0, 1))


GROUPS = ('voice', 'hit', 'feet', 'move', 'amb')
GROUP = {**{k: 'voice' for k in 'kero cry effort sigh slurp gulp thp breath squeeze pop blink'.split()}, **{k: 'feet' for k in 'step skid pat'.split()},
         **{k: 'hit' for k in 'thump clack slam stab parry tsuba click stamp grab plop blup drip splash clatter chips flop boom eruption lid spring draw glint fork heart'.split()}}      # everything else moves: whooshes, cloth, creaks, liquids


class Desk:
    """One act of the film between two walls. One stem per group, each with a dry bus and one send per room."""
    def __init__(s, name, t0, t1, tail=0., tail_hz=None, tail_db=0., fade=.003): s.name, s.t0, s.t1, s.tail, s.tail_hz, s.tail_db, s.fade = name, t0, t1, tail, tail_hz, tail_db, fade; s.S = []; s.log = []; s.holes = []; s.n = N(t1 - t0 + tail)
    def put(s, name, t, lv, pan=0., room='room', wet=-15., grp=None, seed=None, key=0., by=None, span=None, cue=None, hi=None, lo=None, rate=1., rev=False, width=1., cut=None, x=None, order=2, crest=15., eq=None, flip=False, through=False, late=0., **p):
        """See the module docstring. cut = absolute film time at which the sound is choked. flip = upside down, where the blow and the drum of the score would otherwise eat each other's bass (mix.py says so). late = seconds until it needs the room that `key` asks for (something that swells). x = (samples, sync) to place something already made."""
        g = grp or GROUP.get(name, 'move'); k = sum(1 for q in s.S if q['name'] == name and str(q['seed'])[:1] != '+'); s.S.append(dict(name=name, t=float(t), grp=g, through=through, esc={}, room=room, wet=wet, cut=cut, x=x, seed=f'{s.name}{k}' if seed is None else seed, p=p, shape=dict(lv=lv, pan=pan, hi=hi, lo=lo, rate=rate, rev=rev, width=width, order=order, crest=crest, eq=eq, **(dict(flip=True) if flip else {}))))
        s.log.append(dict(t=float(t), name=cue or name, sound=name, lv=lv, key=key, by=by, span=span, grp=g, stem='amb' if g == 'amb' else 'sfx', cue=cue is not None, **(dict(late=late) if late else {}))); s.S[-1]['log'] = s.log[-1]
    def bed(s, name, pts, x_fade=.04, hi=None, lo=None, pan=0., width=1., rate=1., seed=0, ref='med', eq=None, **p):
        """A continuous texture with its fader written as [(film time, LUFS)...]; two points closer than x_fade make a perspective cut. ref: what the number means, the median or the crests."""
        g = np.interp(np.linspace(s.t0, s.t1 + s.tail, 400), *zip(*sorted(pts)))
        if g.max() < -75: return
        s.S.append(dict(name=name, bed=sorted(pts), t=s.t0, grp='amb', through=False, esc={}, room=None, wet=-99, cut=None, x=None, seed=f'bed{seed}', p=dict(dur=round((s.t1 - s.t0 + s.tail) * rate + .1, 3), **p), shape=dict(lv=0., pan=pan, hi=hi, lo=lo, rate=rate, rev=False, width=width, order=2, crest=None, eq=eq), xf=x_fade, ref=ref))
    def hole(s, t, frames=1., depth=36., fade=.016, music=1., still=False): s.holes.append((float(t), float(depth), frames / FPS, fade, float(music), still))       # music: how much of it the score obeys (mix.py). still: real silence, for the great blows only; in all the others mix.py lets the hall ring on
    def shut(s, esc=()):
        """The dead stops of this act as one gain curve. esc: {number of the stop: its length for a sound that is led round it, None = it does not hear it at all}."""
        w = np.ones(s.n); esc = dict(esc)
        for n, (t, a, pre, fd, *_) in enumerate(s.holes):
            pre = esc.get(n, pre)
            if pre is not None: i, j = max(0, N(t - pre - fd - s.t0)), min(s.n, N(t - s.t0)); w[i:j] *= db(gate(np.arange(i, j) / SR + s.t0 - t, a, pre, fd))
        return w[:, None]
    def render(s, pool):
        todo = [q for q in s.S if q['x'] is None]; R = dict(zip(map(id, todo), pool.map(_job, [dict(name=q['name'], seed=q['seed'], p=q['p'], shape=q['shape']) for q in todo], chunksize=2))); bus = {}; used = {v[2] for v in R.values()}
        for q in s.S:
            y, sync = R[id(q)][:2] if q['x'] is None else shape(q['x'][0], q['x'][1], **q['shape'])
            if 'bed' in q:
                k = X.kweight(y.astype(float)) ** 2; b = k[:len(k) // N(.4) * N(.4)].sum(1).reshape(-1, N(.4)).mean(1); med = -.691 + 10 * math.log10((np.median(b) if q['ref'] == 'med' else b.max()) + 1e-12); p = np.array(q['bed'], float); g = np.interp(s.t0 + np.arange(len(y)) / SR, p[:, 0], p[:, 1]); m = N(q['xf']); g = np.convolve(np.pad(g, (m, m), 'edge'), np.hanning(2 * m + 1) / m, 'valid'); y = y * (db(g - med) * (g > -89))[:, None].astype(np.float32); i = 0
            else:
                i = int(round((q['t'] - sync - s.t0) * SR)); k = np.concatenate([[0.], np.cumsum((X.kweight(y.astype(float)) ** 2).sum(1))]); w = min(len(y), N(.1)); h = np.arange(0, len(y) - w + 1, 240); j = int(h[(k[h + w] - k[h]).argmax()]); e = np.convolve((X.bp(y.astype(float), 200, 9000) ** 2).sum(1), np.ones(96) / 96, 'same'); o = max(0, N(sync) - N(.04)); e = e[o:]; r_ = int(np.argmax(e > 10 ** -1.2 * e[:N(.2)].max()))
                a_ = X.attack(np.pad(y.astype(float), ((N(.1), N(.1)), (0, 0))), sync + .1)[0]; q['log']['atk'] = round(s.t0 + i / SR + a_ - .1, 5) if a_ else None
                q['log'].update(edge=round(20 * math.log10(max(np.abs(y[0]).max(), np.abs(y[-1]).max()) + 1e-12), 1), rise=round(s.t0 + (i + o + r_) / SR, 4), u=round(s.t0 + (i + j) / SR, 4), w=round(w / SR, 4), bark=[round(float(v), 1) for v in X.barks(y[j:j + w].astype(float))]); w = min(len(y), N(.03)); h = np.arange(0, len(y) - w + 1, 96); j = int(h[(k[h + w] - k[h]).argmax()]); q['log'].update(u2=round(s.t0 + (i + j) / SR, 4), w2=round(w / SR, 4), bark2=[round(float(v), 1) for v in X.barks(y[j:j + w].astype(float))])   # edge: the step at its first or last sample, dBFS; bark: its loudest 100 ms (bark2: 30 ms) as the ear sorts them, for the audibility audit in mix.py
            if q['cut'] is not None: e = int(round((q['cut'] - s.t0) * SR)) - i; y = y[:max(0, e)].copy(); m = min(len(y), N(.004)); y[len(y) - m:] *= np.linspace(1, 0, m)[:, None]
            a, b = max(0, i), min(s.n, i + len(y))
            if b <= a: continue
            if i < 0: y = y.copy(); m = min(N(.005), b - a); y[-i:-i + m] *= np.linspace(0, 1, m)[:, None]
            for r, g in ((None, 0.), (q['room'], q['wet'])):
                k = (q['grp'], r, tuple(sorted(q['esc'].items())))
                if r is None or g > -60: bus.setdefault(k, np.zeros((s.n, 2), np.float32)); bus[k][a:b] += y[a - i:b - i] * float(db(g))
        O = {k: np.zeros((s.n, 2)) for k in GROUPS}
        for (st, r, e), v in sorted(bus.items(), key=str): O[st] += (v if r is None else sg.oaconvolve(v.astype(float), space(r), axes=0)[:s.n]) * s.shut(e)
        w = np.ones(s.n); m = N(s.fade); k = N(s.t1 - s.t0)
        if s.tail: # the world goes on, muffled, on the other side of the wall
            for st in O: y = X.lp(O[st], s.tail_hz, 4) * db(s.tail_db); u = np.zeros(s.n); u[k:] = 1; u = np.convolve(np.pad(u, (N(.02), N(.02)), 'edge'), np.ones(2 * N(.02) + 1) / (2 * N(.02) + 1), 'valid'); O[st] = O[st] * (1 - u)[:, None] + y * u[:, None] * np.interp(np.arange(s.n), [k, s.n], [1, 0])[:, None]
        else: w[-m:] *= .5 + .5 * np.cos(np.pi * np.arange(m) / m)
        return {st: O[st] * w[:, None] for st in O}, used


# ======================================================================================================================
#  helpers for the page
# ======================================================================================================================
def run(D, shot, steps, on, lv, pan=lambda f: 0., room='bowl.4', wet=-14, skip=(), **p):
    """A sprint: pit, pat, pit, pat. Never two the same. lv: a number or a function of the frame; skip: stretches (f0, f1) in which something bigger covers the foot anyway."""
    for i, (f, g) in enumerate(steps):
        if any(a <= f <= b for a, b in skip): continue
        D.put('step', T(shot, f), (lv(f) if callable(lv) else lv) + 1.2 * math.sin(i * 1.9), pan(f) + (.05, -.05)[g], room, wet, on=on, foot=g, power=round(1. + .25 * math.sin(i * 1.3), 3), seed=f'{shot}{i}', **p)


def brushwork(D, S, lv, pan, wet=-20., gap=.35, **p):
    """A run of calligraphy: strokes [(film frame, frames, pressure or path)] grouped into brush sounds. The sound of a path travels across the screen with the brush."""
    G = []; w = lambda q: q[2] if isinstance(q[2], float) else max(v[0] for v in q[2]); own = any(not isinstance(q[2], float) for q in S)
    for f, n, pr in S:
        if G and f / FPS - (G[-1][-1][0] + G[-1][-1][1]) < gap: G[-1].append((f / FPS, n / FPS, pr))
        else: G.append([(f / FPS, n / FPS, pr)])
    for g in G: a = g[0][0]; D.put('brush', a, lv + 3 * (max(map(w, g)) - 1), 0. if own else pan, 'room', wet, strokes=tuple((round(q[0] - a, 4), round(q[1], 4), q[2]) for q in g), **p)


def _ink():
    """The ink department's module, if it is there: its brush strokes carry their own timing, pressure and speed."""
    try: sys.path.insert(0, os.path.join(ROOT, 'src', 'post')); import ink; return ink
    except Exception as e: print('  (ink.py not importable, using default stroke timing:', e, ')'); return None


def _strokes(I, shot, glyph, x, y, size, f0, frames):
    """One glyph laid out as the ink department lays it out -> [(film frame, frames, ((pressure, speed, ink left, pan), ...))] in stroke order."""
    o = []
    for q in I.lay(glyph, x, y, size, f0, frames):
        X_, Y_, P, V, _ = I.spline(q.pts, 2.)[0].T; V = np.maximum(V, .03); s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(X_), np.diff(Y_)))]); tm = np.concatenate([[0], np.cumsum(.5 * (1 / V[1:] + 1 / V[:-1]))]); tm /= tm[-1]; u = np.linspace(0, 1, int(np.clip(q.dur * 2, 7, 60)))
        v = np.gradient(np.interp(u, tm, s), u * q.dur) / 100; k = np.interp(u, tm, np.cumsum(.35 + .65 * P) / np.sum(.35 + .65 * P)); g = lambda a: np.interp(u, tm, a)      # speed: 1 = 100 px a frame
        o.append((TL.START[shot] + q.t0, q.dur, tuple(tuple(round(float(c), 3) for c in r) for r in zip(g(P) * q.w / 22, v, q.load[0] + (q.load[1] - q.load[0]) * k, np.clip(.62 * (g(X_) / (I.W / 2) - 1), -.8, .8)))))
    return o


def ink_title():
    """Strokes of the s02 title, the frame and place of its seal, the frames of its dissolve: from src/post/ink.py when possible."""
    try: I = _ink(); c = I.TITLE; x = c['cx'] - c['size'] * .52; n1 = c['write'] * .56; return _strokes(I, 's02', I.KAERU(), x, c['top'], c['size'], c['f0'], n1) + _strokes(I, 's02', I.SAMURAI(), x + .012 * c['size'], c['top'] + c['size'] * .985, c['size'], c['f0'] + n1 + .8, c['write'] - n1 - .8), c['stamp'], .62 * ((c['cx'] + c['size'] * .515) / (I.W / 2) - 1), c['out']
    except Exception as e: print('  (title strokes by default:', repr(e)[:120], ')'); S = [(TL.START['s02'] + 84 + 2.3 * i, 1.45, .6 + .4 * abs(math.sin(i * 1.7))) for i in range(20)]; return S, 132, -.34, (173, 190)


def ink_end(c):
    """The end card: strokes of tsu-zu-ku, pan of the seal, (frame, pan) of the tiny frog's hop, of his landing on the last stroke, and the frame in which his throat fills for the second
    syllable: from src/post/ink.py when possible."""
    try:
        I = _ink(); e = I.END; pn = lambda x: float(np.clip(.62 * (x / (I.W / 2) - 1), -.8, .8)); d = c('s21', 'stroke') - TL_STROKE; k = e.get('kero', 72); g = np.arange(k + 1, k + 8, .1); v = np.array([I.EndCard.puff(q) for q in g]); i = int(np.argmin(v[g < k + 3.4])); j = i + int(np.argmax(v[i:i + 25]))
        return _strokes(I, 's21', I.TSUDZUKU(), e['x'], e['y'], e['k'] * 1000, e['write'][0] + d, e['write'][1] - e['write'][0]), pn(e['seal'][0]), (e['hop'][0], pn(e['perch'] + 1080)), (e['hop'][1], pn(e['perch'])), float(g[j]) - k      # he jumps in from outside the right edge (EndCard.stance)
    except Exception as x: print('  (end card strokes by default:', repr(x)[:120], ')'); b = TL.START['s21'] + c('s21', 'stroke'); return [(b, 21.5, 1.), (b + 23.5, 1.6, .7), (b + 26.2, 1.6, .7), (b + 30.5, 9.5, .95)], -.13, (55, .67), (67, .15), 3.4


TL_STROKE = next(f for s, f, n, _ in TL.CUES if s == 's21' and n == 'stroke')       # the locked frame; if an event list moves the cue, the strokes move with it


def two_syllables(mood, seed, gap):
    """Dialogue editing: his KE and his RO, with `gap` seconds of air taken out between them, so that the second syllable falls on the frame in which his throat fills again. -> (samples, sync)"""
    x, sy = X.make('kero', seed, mood=mood); x = x if x.ndim == 1 else x.mean(1); e = np.convolve(X.hp(x, 150) ** 2, np.ones(N(.010)) / N(.010), 'same'); a, b = N(.09), N(.26); i = a + int(e[a:b].argmin()); n = min(N(abs(gap)), int(.6 * i)); m = N(.006)
    if gap <= 0 or n < N(.004): return x, sy
    k = np.linspace(0, 1, m); y = np.concatenate([x[:i - n // 2], np.zeros(max(0, len(x) - i - (n - n // 2)))]); z = x[i + n - n // 2:]; y[i - n // 2:i - n // 2 + len(z)] = z[:len(y) - (i - n // 2)]; j = i - n // 2; y[j:j + m] = x[j:j + m] * (1 - k) + z[:m] * k; return y, sy


def jaws(seed, dur, **k):
    """Wood that speeds up until it stands: the creak of the library with a slip rate that only climbs. -> (samples, sync)"""
    return X.make('creak', seed, dur=dur, shape=lambda q: min(1., q / .72) ** 1.25, **k)[0], 0.


def nearer(x, secs, r0=1.20, r1=.84, g0=-7., g1=3.):
    """Something that comes towards us for `secs` seconds: its pitch sinks (it is bigger than we thought), it gets louder, it gains weight, and the hall around it is left behind. Two layers to be placed one on
    the other: (far, near): the first thin and for a wet send, the second heavy and nearly dry."""
    x = x if x.ndim == 2 else x[:, None]; m = len(x); n = int(m / min(r0, r1)); u = np.clip(np.arange(n) / SR / secs, 0, 1); ph = np.cumsum(r0 * (r1 / r0) ** u); ph = ph[ph < m - 2]; u = u[:len(ph)]; y = np.stack([np.interp(ph, np.arange(m), x[:, c]) for c in range(x.shape[1])], 1); y = y * db(g0 + (g1 - g0) * u ** 1.15)[:, None]
    a, b = X.hp(y, 160, 1) * np.cos(u * math.pi / 2)[:, None], (y + 1.1 * X.lp(y, 170, 2)) * np.sin(u * math.pi / 2)[:, None]; return (a, b) if y.shape[1] > 1 else (a[:, 0], b[:, 0])


def pulls(seed, dur, runs):
    """The slurp of the library, cut the way the noodle moves: he hears himself only while it runs. runs = [(from, to)] in seconds after the start, silence between them.
    -> [(seconds after the start, (samples, sync), seconds)]"""
    x, sy = X.make('slurp', seed, dur=dur); x = x if x.ndim == 2 else x[:, None]; t = np.arange(len(x)) / SR - sy; o = []
    for a, b in runs:
        if b - a < .06: continue                                                    # no room left for this one
        g = np.ones(len(t)) if a <= 0 else np.clip((t - a) / .030, 0, 1)
        if b < dur: g = g * np.clip((b - t) / .055, 0, 1)
        g = g * g * (3 - 2 * g); i = np.where(g > 0)[0]; o.append((0. if a <= 0 else i[0] / SR - sy, ((x * g[:, None])[i[0]:i[-1] + 1], sy if a <= 0 else 0.), b - max(a, 0.)))
    return o


def warm(seed, dur, voice, rise=.11):
    """A breath with nothing in front of it: the library's, let in slowly. -> (samples, sync)"""
    x, sy = X.make('breath', seed, dur=dur, voice=voice); g = np.clip(np.arange(len(x)) / SR / rise, 0, 1); g = .5 - .5 * np.cos(np.pi * g); return x * (g if x.ndim == 1 else g[:, None]), sy


def gasp(seed, dur=.315):
    """The first air after half a minute under water, drawn IN. Anything that leaves a mouth starts hard, falls and dies away; this only grows: strength, resonances and brightness climb together for a third
    of a second, and then the lungs are full and it stops short. Nearly all of it is air (a voice with clean harmonics here was taken for a shout); of his voice there is only a trace, at the very top.
    -> (samples, sync)"""
    r = X.RNG('gasp', seed); n = N(dur + .06); t = np.arange(n) / SR; u = np.clip(t / dur, 0, 1); I = lambda *p: np.interp(u, *zip(*p)); z = lambda q: q / np.sqrt((q ** 2).mean() + 1e-12)
    pull = X.lp(I((0, 0), (.06, .10), (.30, .30), (.60, .62), (.80, .93), (.90, 1.), (.955, .55), (1., 0)), 60, 1); k = I((0, .60), (.45, .82), (.90, 1.16), (1., 1.12)); w = X.noise(n, r, (250, -16), (800, -4), (2400, 0), (7000, -4), (15000, -16))
    a = (X.svf(w, 1180 * k, 3.4) + .95 * X.svf(w, 2240 * k, 4.) + .60 * X.svf(w, 4300 * k, 3.) + .16 * X.hp(w, 1800, 1)) * pull * (1 + .22 * X.slow(n, r, 38))
    v = X.speak(dur + .06, [(0, 300), (.5 * dur, 372), (.9 * dur, 520), (dur + .06, 505)], [(0, 0), (.25 * dur, .10), (.6 * dur, .45), (.9 * dur, 1.), (.97 * dur, .2), (dur, 0), (dur + .06, 0)], [(0, 'E'), (.5 * dur, 'a'), (dur + .06, 'A')], r, croak=.05, breath=1.2, tilt=2600, jit=.05, shim=.2, sac=.05, colour=(.05, .10, .08), loose=1.5)
    m = min(n, len(v)); return z(a[:m]) + .32 * z(v[:m]), .004


def tide(seed, crests, fog, rim, bar, dur):
    """The first joke of the film, for the ear. A very wide sea: a far roar, and swells that open up as they come (crests: [(second, strength)...]), each leaving a sheet of foam behind it. Foam is a crowd of
    tiny bubbles bursting too fast to be counted. The last swell comes in out of the `fog`, and on its crest the crowd thins out: three thousand grains a second, then three hundred, then thirty; what was
    hiss a moment ago is single bubbles in a pot in front of us, and rain on a window pane to the left and right. Meanwhile the ocean shrinks: it loses its floor, its width, and is gone. Nothing is
    cross-faded from one thing to another before the ear has had time to notice that it was the same thing all along. fog, rim, bar: seconds. -> (samples, sync)"""
    r = X.RNG('tide', seed); n = N(dur); t = np.arange(n) / SR; I = lambda *p: np.interp(t, *zip(*p)); soft = lambda y, hz=3.: X.lp(np.concatenate([np.full(N(.5), y[0]), y]), hz, 1)[N(.5):]; on = np.clip((t - .10) / .8, 0, 1); on = on * on * (3 - 2 * on)
    def at(y, a, b_, lv): k_ = (X.kweight(y[N(a):N(b_)]) ** 2).sum(1).mean(); return y * db(lv + .691 - 10 * math.log10(k_ + 1e-14))      # every layer is set by its loudness in one stretch, not by guess
    b = np.zeros(n); f = np.zeros(n)
    for q, g in crests: d = t - q; b = np.maximum(b, g * np.where(d < 0, np.exp(d / .85), np.exp(-d / .80))); d = d - .18; f = np.maximum(f, g ** .9 * np.where(d < 0, np.exp(d / .28), np.exp(-d / .95)))
    gone = soft(I((0, 0), (rim - .22, 0), (rim + .12, -6), (rim + .50, -22), (bar, -50), (dur, -90)), 5.); narrow = soft(I((0, 1.), (rim - .30, 1.), (rim + .4, .2), (dur, .2)))
    far = np.stack([X.noise(n, r, (45, -14), (90, -4), (220, 0), (600, -7), (1500, -17), (5000, -32), (10000, -50), (20000, -68)) for _ in range(2)], 1); near = np.stack([X.svf(X.noise(n, r, (60, -8), (200, 0), (1200, -3), (3500, -8), (8000, -20)), 420 + 2300 * b ** 1.3, .7, 'lp') for _ in range(2)], 1)
    o = at(far * (.70 + .30 * b)[:, None], crests[-1][0] - .2, crests[-1][0] + .1, -8.) + at(near * (.53 + .80 * b)[:, None], crests[-1][0] - .2, crests[-1][0] + .1, -3.); o *= (on * db(gone))[:, None]; m, s = o.mean(1), (o[:, 0] - o[:, 1]) / 2; o = np.stack([m + 1.35 * narrow * s, m - 1.35 * narrow * s], 1)
    # the foam, and what becomes of it
    k = np.clip((t - rim + .42) / (bar - rim + .35), 0, 1); rate = 3200. * (22. / 3200.) ** k; hiss = np.stack([X.svf(X.noise(n, r) * np.clip(X.grain_env(n, np.maximum(rate, 300.), .0022, r, .9), 0, 6), 1750, .62) for _ in range(2)], 1); hiss[:, 0] -= .25 * hiss[:, 1]; c = np.clip((t - crests[-1][0] + .9) / .9, 0, 1)[:, None] ** 2; hiss = hiss * c + X.lp(hiss, 2600, 3) * (1 - c)      # out at sea the foam is far off and dull; only the last crest breaks beside us
    o += at(hiss * f[:, None], crests[-1][0] - .1, crests[-1][0] + .2, -4.) * (on * np.clip(1 - 1.7 * k, 0, 1))[:, None]; q_ = t[::480]; lv = db(np.interp(t, [0, rim - .42, rim - .20, rim, rim + .25, rim + .6, bar, bar + .5, dur], [-60, -30, -7, -2., -3.5, -5.5, -7., -10., -40])) * (k > 0)
    T_ = X.events(lambda q: np.interp(q, q_, (rate * (k > 0))[::480]) * .55, dur, r); kk = np.interp(T_, t, k); a = 1 / np.sqrt(np.interp(T_, t, rate) / 300.); R_ = .62e-3 * 4.2 ** r.random(len(T_)) * (1 + 1.6 * kk ** 2 * r.random(len(T_)) ** 2.); u = X.bubbles(n, T_, R_, a * (R_ / 1e-3) ** .35 * r.lognormal(-.1, .55, len(T_)), r.uniform(.05, .30, len(T_)), np.clip(r.normal(0, .28, len(T_)), -1, 1))          # bubbles, in the middle; the fat ones last
    o += at(u, rim - .1, bar - .2, -3.) * lv[:, None]
    # rain on glass, at the sides: the same crowd, heard through the window. It thins out no further than to the density of the rain that follows (a hundred drops a second) and has gone under in it by 8.3 s. No
    # drop is harder than the hardest of that rain: a few loud dry ticks under a held flute are not weather, they are a fault in the tape. And each of them is a drop, a soft touch with a little pane and a little
    # of the room. As the window comes out of the fog, in the back on the right, the clear ones are heard there. (It has dice of its own: whatever changes here, the sea and the bubbles stay what they were)
    p = X.RNG('tide, the pane', seed + '19'); many = np.maximum(rate * .32, 110.); T_ = X.events(lambda q: np.interp(q, q_, (many * (k > 0))[::480]), dur, p); m = len(T_); late = np.clip((T_ - rim) / (bar - rim), 0, 1)
    a = 1.51 * np.minimum(p.lognormal(-.1, .42, m), 2.) * np.sqrt(110. / np.interp(T_, t, many)) * db(np.interp(T_, [0, rim - .42, rim - .20, rim, bar - .75, bar - .45, bar - .10, bar + .15, bar + .30, bar + .60, dur], [-60, -30, -5, 0, 0, -2, -4.5, -8.5, -14, -40, -60]))      # its peak: 3.02 in here is -20 dBFS in the finished mix
    s = np.where(p.random(m) < .5 + .35 * late, 1., -1.); pan = s * p.uniform(.28, .72, m); a = a * np.where(s < 0, db(-4. * late), 1.); w = p.integers(0, 16, m); u = np.zeros((n, 2))
    for i in range(16):
        g = N(.07); c = p.uniform(1700, 5600); h = X.noise(g, p, (400, -14), (1900, -1), (4200, 0), (7500, -3.5), (13000, -13)) * X.expd(g, p.uniform(.0007, .0016), .00013) * .8 + X.ring(g, [c, c * 1.7], [.014, .008], [.5, .26], att=.0002) + X.ring(g, [p.uniform(160, 290), p.uniform(340, 650)], [.060, .035], [.05, .06], att=.0006); h /= np.abs(h).max(); j = w == i
        for ch, law in enumerate((np.cos, np.sin)): z = np.zeros(n); np.add.at(z, np.minimum((T_[j] * SR).astype(int), n - 1), a[j] * law((pan[j] + 1) * math.pi / 4)); u[:, ch] += sg.oaconvolve(z, h)[:n]
    return X.hp(o + u + sg.oaconvolve(u, space('room'), axes=0)[:n] * db(-7.), 38, 2), 0.


def pond(D, t, pan):
    """THE drop: one in the first calm of the film, and the same one, to the sample, as its last sound."""
    D.put('drip', t, -19, pan, 'plate', -4.5, key=8, by=8, span=.45, cue='drip', seed='calm0', r=3.497e-3); D.put('drip', t, -27, pan, 'plate', -3, r=1.7485e-3, second=0., seed='octave')


# ======================================================================================================================
#  acts one and two: s01 - s04, s05 - s14, above the broth
# ======================================================================================================================
def act_calm(D, c):
    P, B = D.put, D.bed; V = c.V
    # ---- s01 and the first third of s02: the sea, wide and quiet under the flute, breathing with the light on the water (it moves most at 2.5 and at 4 s). In the fog of s02 the last swell gathers, and on its
    # crest, while the rim of a bowl comes out of the fog, it turns out to have been soup (f48) in a bar (f72) on a rainy night
    P('tide', 0., -32.677, 0, 'room', -99, grp='amb', x=tide('dawn', ((1.1, .20), (2.55, .30), (4.15, .36), (T('s02', 43), 1.)), T('s02', 18), T('s02', 48), T('s02', 72), 9.), crest=0.)
    B('rain_wash', [(0, -90), (T('s02', 44), -80), (T('s02', 72), -52), (T('s02', 130), -53), (T('s02', 145), -49), (T('s02', 191), -47), (T('s03', 0), -52), (T('s03', 143), -54), (T('s04', 0), -58), (T('s04', 16), -74), (99, -80)], hi=5200)
    B('rain_glass', [(0, -90), (T('s02', 44), -80), (T('s02', 62), -52), (T('s02', 72), -48.5), (T('s02', 130), -48.5), (T('s02', 150), -46.5), (T('s02', 158), -42), (T('s02', 187), -42), (T('s03', 8), -46), (T('s03', 14), -48), (T('s03', 40), -48.5), (T('s03', 52), -52), (T('s03', 59), -62), (T('s03', 84), -60), (T('s03', 100), -51), (T('s03', 127), -48), (T('s03', 134), -43), (T('s03', 143), -44), (T('s04', 0), -57), (T('s04', 16), -78), (99, -80)], width=4.)      # nearly all of it at the sides, more of it where the flute draws breath; it steps back for the one drop
    B('rain_roof', [(0, -90), (T('s02', 44), -80), (T('s02', 90), -52), (T('s02', 145), -49), (T('s03', 0), -50), (T('s03', 143), -51), (T('s04', 0), -56), (T('s04', 16), -72), (99, -80)])
    B('simmer', [(0, -90), (T('s02', 40), -80), (T('s02', 56), -52), (T('s02', 72), -47), (T('s02', 191), -48), (T('s03', 0), -48), (T('s03', 143), -49), (T('s04', 0), -54), (T('s04', 16), -72), (99, -80)])
    B('room', [(0, -90), (T('s02', 30), -72), (T('s02', 130), -51), (T('s03', 143), -52), (T('s04', 14), -62), (99, -66)])
    # ---- s01 golden sea. One flute; then he is alone with the sun; and then the first hint: one bubble at a quarter of its speed. A whale, if you did not know better
    t = lambda f: T('s01', f); P('blup', t(97), -29, -.18, 'sky', -3, rate=.27, r=8e-3)

    # ---- s02 the bowl. The sea becomes rain, the roar becomes a room. Then nothing but the tune, the brush that follows it, and the seal
    t = lambda f: T('s02', f); P('blup', t(27), -31, .22, 'bowl', -8, rate=.55, r=8e-3)
    S, seal, ps, out = ink_title(); brushwork(D, S, -30, -.42, -18)
    P('stamp', t(seal), -18, ps, 'room', -15, key=9, by=5, span=.16, cue='seal', grp='hit'); P('stamp', t(seal), -24, ps, 'hall', -6, seed='wood', hi=1400); D.hole(t(seal), 3., 16., .06)

    # ---- s03 stillness. A frog breathing, silk, one drop. The drop is the third note of the tune (B flat), and the pond answers an octave above
    t = lambda f: T('s03', f); d = c('s03', 'drip'); pd = V.spot('s03', 'drip', .45)
    for f, o, s_, l in ((3, False, .72, -42), (26, True, .95, -41), (85, False, .80, -40), (109, True, 1.10, -38)): P('breath', t(f), l, 0, 'room', -14, dur=s_, out=o)
    P('flap', t(47), -41, -.10, 'room', -12, k=2, hz=3.2, soft=4., hi=2600)
    pond(D, t(d), pd); D.hole(t(d), 2., 10., .08)
    for f, lv, u in ((9, -36, .6), (30, -41, -.2)): P('lap', t(d + f), lv, pd * u, 'bowl', -10, size=1.4)

    # ---- s04 tremor. The room holds its breath; something very large does not
    t = lambda f: T('s04', f); f0, f1 = c.many('s04', 'thump')[:2]
    P('thump', t(f0), -18, -.12, 'hall', -6, near=.35, key=7, by=3, span=.35, cue='thump', flip=True); P('thump', t(f1), -12.5, .06, 'hall', -7, near=1., key=8, by=3, span=.35, cue='thump'); D.hole(t(f0), 2., 14., .05); D.hole(t(f1), 5., 20., .10)
    for f, lv in ((f0 + 4, -31), (f0 + 12, -36), (f1 + 3, -26), (f1 + 12, -29)): P('lap', t(f), lv, .3 * math.sin(f), 'bowl', -12, rate=1.35)


def act_fight(D, c):
    P, B = D.put, D.bed; V = c.V
    # ---- beds. The rain belongs to the shot that faces the window (s06) and to the silence after the draw (s07). In the fight there is no bed at all: what is quiet there is really quiet
    B('rain_wash', [(20, -90), (T('s06', -1), -90), (T('s06', 0), -45), (T('s06', 60), -50), (T('s06', 72), -58), (T('s06', 143), -62), (T('s07', 0), -56), (T('s07', 50), -56), (T('s07', 60), -50), (T('s07', 95), -51), (T('s08', 0), -72), (T('s08', 6), -90), (T('s13', -1), -90), (T('s13', 0), -52), (T('s13', 94), -53), (T('s14', 0), -80), (99, -90)], hi=6000)
    B('rain_glass', [(20, -90), (T('s06', -1), -90), (T('s06', 0), -42), (T('s06', 60), -46), (T('s06', 72), -56), (T('s06', 143), -64), (T('s07', 0), -57), (T('s07', 60), -50), (T('s07', 95), -51), (T('s08', 0), -72), (T('s08', 6), -90), (T('s13', -1), -90), (T('s13', 0), -53), (T('s13', 94), -53), (T('s14', 0), -80), (99, -90)], width=1.2)
    B('room', [(20, -90), (T('s05', 0), -58), (T('s06', 0), -58), (T('s07', 60), -54), (T('s07', 95), -54), (T('s08', 6), -90), (T('s13', -1), -90), (T('s13', 0), -52), (T('s13', 94), -52), (T('s14', 0), -80), (99, -90)])
    B('wind', [(20, -90), (T('s11', 24), -90), (T('s11', 27), -62), (T('s11', 34), -35), (T('s11', 40), -40), (T('s11', 47), -66), (T('s11', 50), -90), (99, -90)], f=360)                     # he looks down: for a second the depth breathes at him

    # ---- s05 the eye. Only his heart (lub, dub; lub, dub: the same four frames as the drum in the score). Then not
    t = lambda f: T('s05', f); e = c('s05', 'eye_open')
    for f, lv, g in ((0, -23, 7.), (13, -20.5, 4.5)): P('heart', t(f), lv, 0, 'room', -18, second=g / FPS, key=5, by=2, span=.3)
    P('lid', t(e), -15, 0, 'room', -12, key=6, by=4, span=.10, cue='eye_open'); P('glint', t(e + 1.2), -27, .15, 'plate', -6, f0=2349., k=4); D.hole(t(e), 2.5, 24.)
    P('creak', t(e + 13), -29.5, .1, 'hall.9', -4, dur=1.1, s0=9, s1=24, f1=150, bright=1.5, key=5, by=3, span=.9)          # the first of it, still a long way off

    # ---- s06 descent. Telegraph poles lowered through steam. The wood speaks, the brass is its shadow; then two clacks out of nothing
    t = lambda f: T('s06', f); a, b = c.many('s06', 'clack')[:2]; lm, sp = c('s06', 'loom'), c('s06', 'spread')
    x, s_ = X.make('thunder', '1', dist=4200., length=2100.); go = (a - 2.6) / FPS; fr_, nr = nearer(x, go, 1.12, .82, -5., 4.); P('thunder', t(0), -28, .1, 'hall.9', -7, x=(fr_, s_), lo=75, key=3, by=2, span=.35); P('thunder', t(0), -22, .1, 'hall.5', -18, x=(nr, s_), lo=45, cut=t(a + 6), seed='+near')
    x, _ = X.make('creak', 'pole', dur=2.75, s0=9, s1=33, f1=146, bright=1.7); fr_, nr = nearer(x, go - lm / FPS); P('creak', t(lm), -27, -.40, 'hall', -6, x=(fr_, .75), seed='+far0', key=4, by=3, span=1.2, cue='loom'); P('creak', t(lm), -20, -.22, 'hall.5', -17, x=(nr, .75), key=4, by=3, span=.01)
    x, _ = X.make('creak', 'pole2', dur=1.5, s0=11, s1=42, f1=168, bright=1.6); fr_, nr = nearer(x, go - (lm + 28) / FPS); P('creak', t(lm + 28), -27.5, .42, 'hall', -6, x=(fr_, .4), seed='+far1'); P('creak', t(lm + 28), -20.5, .30, 'hall.5', -17, x=(nr, .4))      # they come down through the steam: every second they are nearer, lower, drier and heavier, up to the last three frames before the clack
    for i, f in enumerate(c.own('s06', 'step') or (31, 40, 63, 69)): P('step', t(f), -23.5 + (i % 2), (.04, .12, .02, .14)[i % 4], 'bowl', -12, on='pad', foot=i % 2)
    P('whoosh', t(a - 7), -20, 0, 'hall', -10, v=11., miss=6.5, size=2.5, lead=.9, tail=.25, swing=.4, hiss=.3, lo=50)
    P('clack', t(a), -10, -.03, 'hall', -9, power=1., key=7, by=5, span=.12, cue='clack', flip=True); P('clack', t(b), -7.5, .03, 'hall', -8, power=1.5, gap=.060, key=9, by=5, span=.12, cue='clack', flip=True); D.hole(t(a), 2.5, 34., still=True); D.hole(t(b), 3., 34., still=True)
    for i, f in enumerate(c.own('s06', 'knock') or (a + 6, b + 6)): P('clack', t(f), -19.5 + 2 * i, (-.1, .1)[i % 2], 'hall', -8, single=True, power=.4 + .2 * i, rate=1.1)       # they are not quite still: a rebound, an answer
    for f in c.own('s06', 'grab') or [b - 9]: P('grab', t(f), -26, .05, 'room', -16)                                                                              # he takes hold of his scabbard
    P('thunder', t(b + 10), -24.5, .25, 'hall', -12, seed='2', dist=4600., length=2300., lo=60)                                                                     # the flash was at the clack; this is how far away it was
    pa, pb = V.pan('s06', sp, 'a', -.3, 1.2), V.pan('s06', sp, 'b', .3, 1.2); D.hole(t(sp), 1.5, 24.); P('creak', t(sp - 9), -18.5, pa, 'hall.6', -11, x=jaws('left', .52, s0=13, s1=120, f1=165), through=True, key=5, by=3, span=.38, cue='spread'); P('creak', t(sp - 8), -21, pb, 'hall.6', -10, x=jaws('right', .48, s0=11, s1=104, f1=182), through=True)      # the jaws part at f111 and are wide open at f121, on the drum: the wood speeds up all the way, and for the last frame and a half it is alone
    P('breath', t(sp + 9), -27, .06, 'room', -16, dur=.4, out=False)

    # ---- s07 the draw. Iai: everything small is enormous
    t = lambda f: T('s07', f); g, dr, k = c('s07', 'tsuba'), c('s07', 'draw'), c('s07', 'kero')
    for f in c.own('s07', 'step')[:1] or (4,): P('step', t(f), -27, V.spot('s07', 'foot', -.11), 'bowl', -14, on='pad', foot=1); P('creep', t(f + 1.5), -33, 0, 'room', -18, dur=.40)
    P('tsuba', t(g), -17, .02, 'room', -13, key=9, by=6, span=.14, cue='tsuba', crest=13.); D.hole(t(g), 1.5, 24.)
    P('draw', t(dr), -10, 0, 'room', -14, key=9, by=5, span=.55, cue='draw', seed='hero'); D.hole(t(dr), 1., 20.); P('swish', t(V.near('s07', 'blade', dr + 5, dr + 14, (dr + 7.5, 1))[0]), -19, -.12, 'room', -12, dur=.15, f=1900, side=-1); P('glint', t(dr + 13), -25, V.pan('s07', dr + 13, 'blade', -.24), 'plate', -16, f0=2349., k=5, dur=.60)
    for f in c.own('s07', 'grip')[:1] or (dr + 18,): P('grab', t(f), -29, V.pan('s07', f, 'blade', -.24), 'room', -17)      # the fingers settle on the hilt
    P('breath', t(k - 9), -36, V.pan('s07', k, 'frog', -.03), 'room', -16, dur=.32, out=False); P('kero', t(k), -18.5, V.pan('s07', k, 'frog', -.03), 'room', -13, mood='proud', key=14, by=12, cue='kero', seed='hero')          # ... and the only answer is one blink, on the slam of the biwa

    # ---- s08 first strike. A pole falls out of the silence; then time hangs, and the tune turns over with him
    t = lambda f: T('s08', f); w, sl, la = c('s08', 'whoosh'), c('s08', 'slam'), c('s08', 'land'); sk = c.at('s08', 'skid', la + 1); ps = V.pan('s08', sl, 'a', -.08); po = lambda f: V.pan('s08', f, 'a', ps + .02 * (f - sl)); fr = lambda f: V.pan('s08', f)
    P('whoosh', t(sl - 1), -13, ps, 'hall.4', -13, v=46., miss=3.6, size=1.9, tone=.75, lead=max(.18, (sl - 1 - w) / FPS + .12), tail=.2, swing=.15, key=4, by=3, span=.02, cue='whoosh', lo=55); D.hole(t(sl), 1., 40., .014, still=True)
    P('slam', t(sl), -5.5, ps, 'hall.5', -11, size=4.2, key=8, by=2, span=.12, cue='slam'); P('pour', t(sl) + .16, -27, po(sl + 6), 'bowl.6', -10, dur=.8, thick=1.4); P('drops', t(sl + 11), -32, po(sl + 18) * .7, 'bowl.6', -9, dur=1.1, hz=22, fall=1.4)
    for f, pn, q, sd in ((sl + 13.5, .1, 1150, 1), (sl + 22.5, -.1, 1650, -1)): P('swish', t(f), -24, fr(f) + pn, 'bowl.6', -12, dur=.14, f=q, side=sd)              # head over heels, once between every two notes
    P('flop', t(c.at('s08', 'flop', la - 2)), -19, V.spot('s08', 'flop', -.2), 'bowl.5', -11, dur=.30, k=8); D.hole(t(la), 1.2, 30., .014)                             # the coin comes down first
    pl = V.spot('s08', 'land', fr(la)); P('step', t(la), -12, pl, 'bowl.5', -11, foot=0, power=1.5, key=5, by=4, span=.05, cue='land'); P('stab', t(la) + .004, -15, pl, 'bowl.5', -10, rate=1.7)
    P('skid', t(sk) + .010, -15.5, fr(sk + 5), 'bowl.5', -12, dur=.48, key=5, by=3, span=.40); P('effort', t(la + 2.5), -20.5, fr(la), 'bowl.5', -13, kind='ngh', dur=.16)
    run(D, 's08', V.steps('s08', la + 6, 71, (60, 63.5, 67)), 'porcelain', -18, fr)

    # ---- s09 rim run. The funniest sound in the film is the seriousness of these feet. A blow the size of a house; a flute; and before the next blow nothing but pit, pat, pit
    t = lambda f: T('s09', f); st = c.many('s09', 'stab')[:4]; sw = c('s09', 'sweep'); fr = lambda f: V.pan('s09', f); ln = c.at('s09', 'land', sw - 6.6); kn, till = (c.take('s09', 'knee', 'skid') or [(sw - 5.6, {})])[0]; till = float(till.get('until', sw + 8)); stick = lambda i, d: str(c.par('s09', 'stab', 'stick', d, i))[:1]
    F = c.feet('s09', 0, ln - 1.5, [f for f in range(2, 90, 4)]); up = (c.own('s09', 'step') or [sw + 12])[-1]; gap = lambda f: any((-8.4 if q == st[0] else -4.8) <= f - q < -.4 for q in st); run(D, 's09', F, 'porcelain', lambda f: -17.5 if gap(f) else -21, fr, skip=[(q - .7, q + 2.4) for q in st])
    for i, q in enumerate(st[:3]):
        G = [f for f, _ in F if -9.6 <= f - q < -.4][-2:]
        if len(G) == 2: P('breath', t(G[0] + .34 * (G[1] - G[0])), -26, fr(G[0]), 'bowl.4', -16, dur=.12, out=i % 2 == 0)      # pit, hff, pat, blow
    for i, f in enumerate(st):
        k_ = stick(i, 'ba'[i % 2]); pn = V.pan('s09', f, k_, -.35); P('stab', t(f), (-10, -9.5, -9, -8)[i], pn, 'bowl.4', -11, key=7, by=3, span=.09, cue='stab'); D.hole(t(f), (1.2, 1.2, 1.2, 1.6)[i], 40., .014, still=i == 3)
        if i == 3: P('whoosh', t(f - 1.9), -15, pn, 'hall.4', -13, v=48., miss=3., size=1.5, tone=.8, hiss=.3, lead=.24, tail=.2, swing=.08, side=V.way('s09', f - 6, f, k_ + '_mid', -1), lo=60); P('chips', t(f) + .02, -18, pn + .12, 'bowl.5', -9, k=9)
    P('effort', t(st[2] + 4), -22.5, fr(st[2]), 'bowl.4', -14, kind='oof', dur=.12, f0=296)
    P('step', t(ln), -15, V.spot('s09', 'land', fr(ln)), 'bowl.5', -12, foot=0, power=1.4); P('skid', t(kn + .5), -18, fr(sw + 4), 'bowl.5', -12, dur=round(min(.75, max(.3, (till - kn - .5) / FPS)), 2)); fs, sd = V.swing('s09', sw - 3, sw + 9, c.par('s09', 'sweep', 'stick', 'b')[:1], (sw + 2, -1))
    P('whoosh', t(fs), -9.5, 0, 'hall.5', -11, v=52., miss=2.6, size=2.4, tone=.9, hiss=.22, lead=.20, tail=.35, swing=.12, side=sd, key=8, by=4, span=.16, cue='sweep', lo=50); P('step', t(up), -17, V.spot('s09', 'step', fr(up), up), 'bowl.5', -12, foot=1, power=1.2); P('breath', t(up + 2), -26, fr(up), 'bowl.5', -14, dur=.22, out=True)

    # ---- s10 parry, parry, parry, lock. Two notes from the shamisen, his feet, nothing, steel
    t = lambda f: T('s10', f); pr = c.many('s10', 'parry')[:3]; lk = c('s10', 'lock'); fr = lambda f: V.pan('s10', f, 'frog', -.13); bl = lambda f: V.pan('s10', f, 'blade', 0.); sx = lambda f: V.pan('s10', f, 'a', .3); ft = c.take('s10', 'step', 'land') or [(f, {}) for f in (pr[0] + 7, pr[1] + 7, pr[1] + 9, lk + 13)]; he = ([q for q in ft if q[0] > lk] or [(lk + 13, {})])[0]; ft = [q for q in ft if q[0] < lk - 1]; on = lambda q: V.spot('s10', q[1].get('_raw', 'step'), fr(q[0]), q[1].get('_f'))
    for i, f in enumerate(pr):
        if i != 1: P('whoosh', t(f - 1.3), -16.5, sx(f - 3), 'hall.4', -14, v=50., miss=2.6, size=1.1, tone=.7, hiss=.35, lead=.16, tail=.12, swing=.06, side=-1, lo=70)
        else: P('swish', t(f - 1.4), -19, fr(f), 'room', -15, dur=.10, f=2400, side=1)
        P('parry', t(f), (-10, -9, -7.5)[i], bl(f), 'hall.5', -12, power=1 + .25 * i, key=8, by=5, span=.12, cue='parry', seed=f'steel{i}'); D.hole(t(f), 1.1, 40., .014)
    for q in c.take('s10', 'skid'): f = q[0]; P('skid', t(f + .4), -21 if f < pr[0] else -19 if f < lk - 2 else -27, on(q), 'bowl.5', -13, dur=.22 if f < lk - 2 else round(min(.6, max(.25, (float(q[1].get('until', f + 11)) - f - .4) / FPS)), 2))
    for i, q in enumerate(ft): P('step', t(q[0]), -17, on(q), 'bowl.4', -13, foot=i % 2, power=1.3)
    for f, kd, lv in ((pr[0] + 2.6, 'hup', -20.5), (V.opens('s10', pr[1], pr[1] + 8, pr[1] + 2.6), 'hup', -20), (V.opens('s10', pr[2] + 3, lk - 1.5, lk - 5), 'hup', -18.5)): P('effort', t(max(f, 1.)), lv, fr(f), 'bowl.4', -14, kind=kd, dur=.13)
    hv = c.at('s10', ('whoosh', 'heave'), lk - 5); P('whoosh', t(hv + 1.5), -20, sx(hv + 2), 'hall.4', -13, v=30., miss=3.4, size=1.3, tone=.6, hiss=.4, lead=.10, tail=.2, swing=.10, side=1, lo=70)       # he heaves it off
    for q, k in c.take('s10', 'glint'):                                                                                            # one hard star leaves the lock and runs up the lacquer, out of the picture; his eyes climb after it: six small notes, each a step higher and a step further out
        for i, r in enumerate((1, 1.5, 2, 2.52, 3, 4)): P('glint', t(q + i * max(2., float(k.get('until', q + 5)) - q) / 6), (-31, -30.5, -28, -26.5, -29.5, -31)[i], .10 + .09 * i, 'plate', -12, f0=2349. * r, k=1, dur=.42, cut=T('s11'), seed=f'star{i}')
    P('parry', t(lk), -8, bl(lk), 'hall.5', -12, power=1.5, scrape=0., wood=1.1, key=8, by=5, span=.12, cue='lock', seed='steel3'); D.hole(t(lk), 1.6, 40., .014, still=True); gr = max(.4, (he[0] - lk + 1.5) / FPS); P('grind', t(lk) + .05, -17, bl(lk + 8), 'hall.5', -15, dur=round(gr, 3), key=6, by=3, span=gr - .1); th = (71.5 - lk) / FPS - .05 - gr; th > .15 and P('grind', t(lk) + .05 + gr, -25.5, bl(lk + 20), 'hall.5', -14, dur=round(th, 3), lo=700, cut=T('s11')); P('effort', t(lk + 4), -18.5, fr(lk + 6), 'bowl.5', -14, kind='ngh', dur=.62)
    P('step', t(he[0]), -16, on(he), 'bowl.5', -12, on='porcelain', foot=0, power=1.5); P('creak', t(he[0] + 1.5), -21, sx(lk + 12), 'hall.6', -11, dur=.36, s0=34, s1=70, f1=150, bright=1.4)       # the heel holds. The stick complains, the steel still bites, thinly, to the cut, and he looks along it

    # ---- s11 up the stick. Same feet, other instrument: from teacups to temple block
    t = lambda f: T('s11', f); la, r0, hu, ln = (c('s11', q) for q in ('land_wood', 'run_wood', 'hurdle', 'launch')); fr = lambda f: V.pan('s11', f); lip = c.at('s11', ('clack', 'stick_lip'), la - 3); l2 = c.par('s11', 'hurdle', 'on', hu + 4.75); off = c.par('s11', 'hurdle', 'off', hu - 4.6); sc = c.at('s11', 'scrape', hu - 10)
    P('clack', t(lip), -21.2, V.pan('s11', lip, 'a', .2), 'hall.5', -11, single=True, power=.6, rate=.92, key=3, by=2, span=.08); pl = V.spot('s11', 'land_wood', .1); P('step', t(la), -11, pl - .02, 'hall.5', -14, on='wood', power=1.6, key=6, by=4, span=.10, cue='land_wood'); P('step', t(la) + .015, -14.5, pl + .04, 'hall.5', -14, on='wood', foot=1, power=1.5); D.hole(t(la), 1., 30.)
    run(D, 's11', c.feet('s11', r0 - 1.5, ln - 4.6, [f for f in range(int(r0), int(ln) - 3, 3) if not off < f < l2]), 'wood', lambda f: -15.5 if f < r0 + 14 or ln - 22.5 < f < ln - 16 else -18.5 if f < r0 + 25 else -22.5, fr, 'sky.4', -17, skip=[(ln - 16.6, ln - 4.4), (l2 - .8, l2 + .8)])       # alone at first and once more in the hole before the end; then the hammered tune takes the feet over
    P('creak', t(r0 + 22), -21, -.2, 'sky.8', -9, dur=.55, s0=14, s1=38, f1=140, bright=1.4)                                                                        # do not look down
    P('wood_slide', t(sc), -20, V.pan('s11', sc + 4, 'b', .3), 'sky.6', -12, dur=round(max(.25, (hu - 1.8 - sc) / FPS), 3), rate=1.15); fs, sd = V.swing('s11', hu - 8, hu + 8, 'b', (hu, -1)); fs = float(np.clip(fs, hu - 2, hu + 3)); D.hole(t(hu), 1.4, 36.)
    P('whoosh', t(max(fs, hu + .6)), -10.5, 0, 'sky.6', -12, v=60., miss=2.0, size=.95, tone=.45, hiss=.8, lead=.12, tail=.4, swing=.10, side=sd, key=6, by=3, span=.12, cue='hurdle', lo=55); P('step', t(l2), -13, 0, 'sky.5', -14, on='wood', power=1.6, key=4, by=3, span=.08); P('step', t(l2) + .02, -16, .05, 'sky.5', -14, on='wood', foot=1, power=1.4); P('flap', t(l2 + 9), -23, .1, 'sky.6', -12, k=3, hz=9., lo=70)
    P('step', t(c.at('s11', ('plant', 'step'), ln - 4)), -22, 0, 'sky.4', -17, on='wood', power=1.3)      # both feet on the very end
    for i, f in enumerate(c.own('s11', 'thunder')[:2]): P('thunder', t(f), (-17, -21)[i], (.12, -.2)[i], 'sky', -14, seed=f'bolt{i}', dist=(1500., 2600.)[i], length=2000., clap=1., lo=40)
    P('clack', t(ln), -8.5, 0, 'sky.6', -13, single=True, power=1.5, rate=.75, key=5, by=2, span=.10, cue='launch'); P('spring', t(ln) + .004, -11, 0, 'sky.6', -13); D.hole(t(ln), 2.4, 60., .01, still=True)

    # ---- s12 bullet time. First the chord, then his voice: it starts when his mouth opens, and it is still in the air when time gives out under it
    t = lambda f: T('s12', f); s0, rg, sn = (c('s12', q) for q in ('slowmo', 'ring', 'snap')); t0 = min(T('s11', V.opens('s11', ln + .5, 117, ln + 4.5)), t(s0) - .50); P('cry', t0, -6.5, 0, 'sky', -11, key=9, by=6, span=round(t(s0) - t0 + .5, 3), cue='cry', seed='launch', dur=1.25, f0=318., freeze=round(t(s0) - t0, 3))
    P('boom', t(s0) + .10, -20, 0, 'hall', -10, f0=120, f1=36, dur=2.0); P('creak', t(rg - 12), -22, V.pan('s12', rg - 4, 'b', -.3), 'hall', -8, dur=1.0, s0=24, s1=70, f1=262, bright=1.2, rate=.42)
    P('slowblade', t(rg), -18.5, 0, 'plate', -9, dur=round((74 - 48) / FPS + .25, 2), key=5, by=3, span=.9, cue='ring')
    for f in c.own('s12', 'glint') or (rg + 12, rg + 24, rg + 46): f < sn - 8 and P('tsuba', t(f), -27, V.pan('s12', f, 'blade', 0.), 'plate', -5, rate=.5) if f < rg + 30 else P('glint', t(f), -28, -.2, 'plate', -4, f0=2349., k=3)      # it kisses the lacquer twice more; then a star on the point
    P('clack', t(sn), -4, 0, 'hall', -10, gap=.030, power=1.9, key=10, by=3, span=.12, cue='snap', seed='snap'); D.hole(t(sn), 3., 60., .02, still=True); P('chips', t(sn), -20, 0, 'hall', -10, k=10, spread=1.5); P('effort', t(sn + 2.2), -17, 0, 'room', -13, kind='oof', f0=335, dur=.20)

    # ---- s13 caught
    t = lambda f: T('s13', f); q, ds, k, fk, sp = (c('s13', w) for w in ('squeeze', 'drop_sword', 'kero', 'flick', 'splash')); pl = c.at('s13', 'plop', ds + 12); tg = c.at('s13', ('tighten', 'creak'), ds - 4); po = c.at('s13', 'pop', k + 7)
    P('squeeze', t(q) - .005, -16, 0, 'room', -16, dur=.46, key=6, by=4, span=.35, cue='squeeze'); P('creak', t(q + 11), -26, V.pan('s13', 11, 'b_mid', .3, .4), 'hall', -9, dur=.6, s0=9, s1=26, f1=128)
    for i, f in enumerate(c.own('s13', 'saw', 'swish') or (q + 17, q + 20, q + 23)): P('sheathe', t(f), (-26, -26, -24)[min(i, 2)], V.pan('s13', f, 'blade', -.3), 'room', -13, dur=.10, hi=7000, rate=(1., .82)[i % 2])                                                 # he saws at a telegraph pole with a toothpick
    P('creak', t(tg), -19.5, .2, 'hall', -11, dur=.30, s0=30, s1=120, f1=165, bright=1.4); P('squeeze', t(tg + 1.5), -21, 0, 'room', -16, dur=.12, f0=420., f1=760.)
    P('pop', t(ds), -21, V.pan('s13', ds, 'blade', -.3), 'room', -13); P('swish', t(ds + 5), -28, V.pan('s13', ds + 5, 'blade', -.2), 'room', -10, dur=.24, f=1500, side=0, hi=5000); P('plop', t(pl), -22, V.pan('s13', pl, 'blade', -.1), 'bowl', -8, r=11e-3, tail=0., hi=4200, key=8, by=6, span=.12, cue='plop'); D.hole(t(pl), 2., 20., .04)
    P('kero', t(k) - .048, -19, 0, 'room', -14, x=two_syllables('winded', 'fight0', .050), key=14, by=11, span=.42, cue='kero'); P('pop', t(po), -19.5, 0, 'room', -13, f=430.); P('creak', t(po + 1.5), -27, .25, 'hall', -9, dur=.20, s0=30, s1=95, f1=172)          # helmet; the chopsticks consider this
    P('clack', t(fk), -10.5, .05, 'hall', -10, single=True, power=.8, key=8, by=5, span=.12, cue='flick'); D.hole(t(fk), 2., 40., .03, still=True); P('whoosh', t(fk + 1.3), -15, .1, 'hall.7', -11, v=44., miss=2.4, size=.55, tone=.5, hiss=.6, lead=.05, tail=.3, swing=.045, lo=80); P('effort', t(fk + 2), -18.5, .05, 'room', -12, kind='oof', f0=330, dur=.2)
    P('splash', t(sp), -19.5, V.spot('s13', 'splash', .1), 'bowl', -6, size=1.1, hi=7000, key=7, by=5, span=.2, cue='splash'); hp = c.at('s13', 'helmet_plop', sp + 7); c.silent('s13', 'splash'); P('plop', t(hp), -23, V.spot('s13', 'helmet_plop', .2), 'bowl', -9, r=9e-3, tail=0., hi=5000); P('glint', t(hp) + .02, -33, V.spot('s13', 'helmet_plop', .2), 'bowl', -8, f0=1175., k=2, dur=.3)

    # ---- s14 the theft. The heaviest, wettest sound we have; then the enemy's two notes, and the small sad gulps of a helmet going down
    t = lambda f: T('s14', f); p1, h = c('s14', 'plunge'), c('s14', 'heave'); P('whoosh', t(p1 - 1.2), -16, .05, 'hall.6', -12, v=40., miss=4., size=2.1, tone=.8, hiss=.3, lead=max(.12, (p1 - 1.2) / FPS), tail=.2, swing=.14, lo=50); D.hole(t(p1), 1.1, 36., .010)
    P('slam', t(p1), -7.5, 0, 'hall.8', -12, size=2.6, key=8, by=3, span=.14, cue='plunge', flip=True); P('flop', t(p1) + .05, -16, .05, 'bowl', -12, dur=.5)
    P('heave', t(h), -18, 0, 'hall.8', -14, dur=2.0, key=5, by=2, span=.35, cue='heave')
    for nm, f0_, snd, lv, kw in (('gulp', 46, 'plop', -17.5, dict(r=13e-3, tail=0.)), ('plop', 65, 'plop', -19, dict(r=10e-3, tail=1.)), ('bubble', 68, 'blup', -21, dict(r=7e-3))): f = c.at('s14', nm, f0_); P(snd, t(f), lv, V.spot('s14', nm, .35), 'bowl', -8, key=5, by=3, span=.12, **kw)
    f = c.at('s14', 'glint', 57); P('glint', t(f), -26, V.spot('s14', 'glint', .35), 'plate', -5, f0=2349., k=3)


# ======================================================================================================================
#  act three: s15, under the broth. One koto remembers the tune; everything else is weather
# ======================================================================================================================
def act_deep(D, c):
    t = lambda f: T('s15', f); P = D.put; V = c.V; e, g = c('s15', 'eyes_open'), c('s15', 'grab'); end = T('s16'); bl = lambda f: V.pan('s15', f, 'blade', .1, 1.4)
    D.bed('under', [(t(0), -30), (t(10), -38), (t(66), -42), (t(100), -40), (t(113), -33), (end, -28)], plumes=.35, eq=((60, 0), (180, 0), (260, -10), (700, -12), (1400, -6))); D.bed('rain_roof', [(t(0), -54), (t(60), -62), (end, -58)], hi=300, seed=2)
    P('splash', t(.4), -22, 0, 'deep', -10, size=3., hi=620, rate=.62, order=3, cue='under', key=4, by=2, span=.25)
    hm = c.at('s15', 'helmet_passes', 22); P('drops', t(hm), -28, V.spot('s15', 'helmet_passes', .3), 'deep', -7, dur=.45, hz=16, r0=2.2e-3, r1=5.2e-3, pat=0., hi=2600); P('creak', t(hm + 20), -29, -.45, 'deep', -10, dur=1.0, s0=64, s1=170, f1=560, bright=1.4, rate=.72, hi=2200, lo=300)      # wood, a long way up: from down here the chopsticks sing like whales
    gl = c.at('s15', 'glint', 54); P('glint', t(gl), -31, V.spot('s15', 'steel_glint', bl(gl)), 'plate', -3, f0=1760., k=3, steps=(1, 4 / 3, 2), hi=3400)                                                                        # the katana drifts past
    P('lid', t(e), -21, V.spot('s15', 'eyes_open', 0.), 'deep', -8, hi=2400, rate=.85, key=5, by=4, span=.10, cue='eyes_open')
    P('grab', t(g), -13.5, V.spot('s15', 'grab', bl(g)), 'deep', -10, hi=3800, key=6, by=4, span=.16, cue='grab'); D.hole(t(g), 2., 20., .05); P('creep', t(g + 4), -27, 0, 'deep', -8, dur=.5, hi=1500); kc = c.at('s15', 'kick', 113); P('blup', t(kc), -17, 0, 'deep', -9, r=19e-3, rate=.8, hi=1800); P('drops', t(kc + 1), -25, 0, 'deep', -8, dur=.5, hz=30, r0=2e-3, r1=5e-3, pat=0., hi=2600)      # and all of it stops dead on the cut (mix.py lets the hall ring out)


# ======================================================================================================================
#  s16 breach: he throws the pond into the air; then it hangs there, and people sing; then only his voice; then home
# ======================================================================================================================
def act_breach(D, c):
    t = lambda f: T('s16', f); P = D.put; V = c.V; b, r = c('s16', 'breach'), c('s16', 'raise'); end = T('s17'); pc = c.at('s16', 'pierce', b - 3)
    # The held breath. The storm of s15 stops dead on the cut, music and all (the hole is as long as the still surface: six frames), its hall dies away, water licks at a slice of meat, and the point of a
    # blade comes through the surface with the sound of one drop, on the note of the steel (D7). Then the pond comes apart. The drop is the only thing in it that belongs to him
    D.hole(t(b), b, 70., .010, still=True); P('lap', t(.6), -43, -.25, 'bowl', -9, size=1.3, seed='+still', through=True); P('drip', t(pc), -37.4, V.spot('s16', 'pierce', 0.), 'bowl', -7, r=1.388e-3, second=.35, long=.8, through=True, cue='pierce', seed='+pierce')
    P('eruption', t(b), -5, 0, 'hall.8', -12, size=7., key=9, by=3, span=.30, cue='breach'); P('splash', t(b) + .10, -18, 0, 'sky', -10, size=5., rate=.46, slap=.6, seed='slow', lo=70)
    P('flap', t(b + 29), -24, V.pan('s16', b + 29), 'hall', -12, k=2, hz=6., rate=.8, lo=90)
    P('gasp', t(max(b + 9, V.opens('s16', b + 1, b + 18, b + 4))), -18.3, 0, 'hall', -20, grp='voice', x=gasp('first'), key=10, by=7, late=.13, span=.18, cue='gasp')                                                              # air! His mouth is open by f13, but the crown is roaring, and until f17 it is not told to make room (late); then his lids move, the water opens, and he fills his lungs under his opening eyes (f18 to f22). The tune starts on that breath. After it, once, the cry
    c0 = V.opens('s16', r - 22, r - 4, r - 13); P('cry', t(c0), -8, 0, 'sky', -11, dur=round((r - c0) / FPS + 1.16, 3), f0=319., top=1.841, hold=True, key=12, by=8, span=round((r - c0) / FPS, 3), cue='cry', seed='breach', cut=end)
    P('swish', t(r - 3), -19, -.1, 'hall', -10, dur=.30, f=1500); P('draw', t(r) - .10, -12, V.pan('s16', r, 'blade', -.1), 'plate', -10, dur=.10, ring_=2.2, key=5, by=2, span=.2, cue='raise', seed='raise'); P('glint', t(r + 1), -20, -.1, 'plate', -5, f0=2349., k=6, steps=(1, 1.5, 2, 2.52, 3, 4))


# ======================================================================================================================
#  s17: silence. The bell belongs to the score; foley only strikes one if there is no score to do it (mix.py asks for it)
# ======================================================================================================================
def act_cut(D, c): c.mute += [f's17 f{c("s17", n):g} {n}' for n in ('cut', 'stroke')]


# ======================================================================================================================
#  the last act: s18 - s20
# ======================================================================================================================
def act_after(D, c):
    B, P = D.bed, D.put; V = c.V; cl, cr = T('s18', c('s18', 'click')), T('s18', c('s18', 'crash')); r0 = T('s20', c('s20', 'metal_ring'))
    # ---- beds: none at all until the enemy has fallen. Then the rain is allowed back in, softly
    B('room', [(72, -90), (cr + .1, -90), (cr + .8, -56), (T('s19'), -52), (r0, -53), (r0 + 1.4, -72), (90, -80)], seed=4)
    B('rain_roof', [(72, -90), (cr + .3, -90), (cr + 1.6, -56), (T('s18', 167), -51), (T('s19'), -48), (T('s19', 110), -49), (r0, -52), (r0 + 1.2, -72), (90, -80)], seed=4); B('rain_wash', [(72, -90), (cr + .3, -90), (cr + 2., -58), (T('s19'), -53), (r0, -55), (r0 + 1.2, -74), (90, -80)], seed=4, hi=5200)
    B('simmer', [(72, -90), (cr + .6, -90), (cr + 1.8, -52), (T('s19'), -46), (T('s19', 70), -48), (r0, -49), (r0 + 1.2, -72), (90, -80)], seed=4)

    # ---- s18 sheathe. He is close and a little left; behind him, far away, the enemy has not yet noticed that it is dead
    t = lambda f: T('s18', f); la, fk, sh, sl, ct = (c('s18', q) for q in ('land', 'flick', 'sheathe', 'slide', 'clatter')); ck, cs = c('s18', 'click'), c('s18', 'crash'); c2 = (c.own('s18', 'clatter') or [ct + 4])[0]; fr = lambda f: V.pan('s18', f, 'frog', -.15)
    P('step', t(la), -29, fr(la) - .05, 'bowl', -10, foot=0, power=.6, key=2, cue='land'); P('step', t(la) + .035, -32, fr(la) + .05, 'bowl', -10, foot=1, power=.5); P('pat', t(c.at('s18', 'palm', la + 2)), -32, fr(la) + .06, 'bowl', -10); P('drip', t(la + 18), -34, .14, 'bowl', -6, r=1.35e-3, second=.5)      # one of the many that fall from the hanging noodles, on their side of the frame
    P('rustle', t(la + 14), -40, fr(30), 'room', -12, dur=.8); P('swish', t(fk), -21, V.spot('s18', 'flick', fr(fk) - .25), 'room', -11, dur=.13, f=2600, side=-1, key=2, cue='flick'); P('drops', t(c.at('s18', 'drops', fk + 1.5)), -31, V.spot('s18', 'drops', -.5), 'bowl', -8, dur=.45, hz=60, fall=1.6, r1=1.6e-3, pat=.5)
    P('sheathe', t(sh), -27, fr(sh), 'room', -16, dur=round((ck - sh) / FPS, 3), key=2, cue='sheathe'); P('click', t(ck), -16.5, V.spot('s18', 'click', -.13), 'room', -27, key=8, by=8, cue='click', seed='hero', crest=18.)
    P('wood_slide', t(sl), -22, V.spot('s18', 'slide', .32), 'hall', -10, dur=round(max(.2, (cs - 2.6 - sl) / FPS), 3), rate=.94, key=2, cue='slide'); P('creak', t(sl + 2), -27, V.spot('s18', 'slide', .32) - .1, 'hall', -9, dur=.4, s0=10, s1=40, f1=118); D.hole(t(cs), 2.4, 60., .015)
    px = V.spot('s18', 'crash', .3); P('slam', t(cs), -6.5, .7 * px, 'hall', -12, size=6., key=8, by=3, span=.2, cue='crash'); P('flop', t(cs) + .07, -13, px, 'hall', -14, dur=.9, k=34); P('pour', t(cs + 5), -20, px, 'hall', -10, dur=1.3, thick=1.6)
    P('flap', t(cs + 3.5), -21, fr(cs + 3), 'room', -14, k=3, hz=10., lo=70)                                                                                       # the blast reaches him. Only the headband looks round
    P('clatter', t(ct), -11, .45, 'hall', -11, k=10, gap=.15, key=5, by=3, span=.5, cue='clatter'); P('clatter', t(c2), -17, .65, 'hall', -10, k=7, gap=.12, f1=236); P('drops', t(cs + 18), -27, 0, 'bowl', -7, dur=1.8, hz=24, fall=1.)

    # ---- s19 itadakimasu
    t = lambda f: T('s19', f); bw, sp, gu, ha = (c('s19', q) for q in ('bow', 'slurp', 'gulp', 'content'))
    pt = c.own('s19', 'pat'); P('pat', t(([f for f in pt if f < bw] or [bw - 16])[0]), -26, 0, 'room', -12, key=4, by=3, span=.08); P('rustle', t(bw - 7), -33, 0, 'room', -14, dur=.60, key=2, cue='bow')
    P('pat', t(([f for f in pt if f > bw] or [sp - 21])[0]), -33, .02, 'room', -13); P('plop', t(c.at('s19', 'plop', sp - 17)), -29, V.spot('s19', 'plop', -.2), 'bowl', -10, r=3.2e-3, tail=0.)       # one hand on the leaf; two fingers close on the noodle
    P('slither', t(sp - 14), -31, -.03, 'bowl', -12, dur=.45); P('breath', t(sp - 8), -34, 0, 'room', -16, dur=.28, out=False)
    po = c.at('s19', 'pop', sp + 30); en = max(sp + 12, min(max(c.par('s19', 'slurp', 'until', po), sp + 14.4), po, gu - 3))                                                       # until the lips close: he stops when the noodle stops
    ft = min(max(c.at('s19', ('flap', 'slap'), sp + 24), sp + 16), en - 4); du = round((en - sp) / FPS, 3); u = lambda f: (f - sp) / FPS; m1 = sp + (en - sp) / 3                      # the noodle rests a moment after a third of the way; its end flies free, slaps him across both eyes, sticks there and goes in last
    for i, (s_, x, d_) in enumerate(pulls('hero', du, [(0., u(m1) - .034), (u(m1) + .034, u(ft - 2.4)), (u(min(ft + 2.8, en - 2)), du)])): P('slurp', t(sp) + s_, (-18, -16.8, -17)[i], .02, 'room', -15, x=x, key=9, by=8, span=round(d_, 3), cue=None if i else 'slurp')      # in the gaps the koto climbs on
    P('pat', t(ft), -19, .02, 'room', -17, key=7, by=8, span=.07, rate=1.22, seed='slap'); P('flop', t(ft), -27, .02, 'room', -17, dur=.09, k=2, lo=180, rate=1.3)                                  # one small wet slap, alone
    P('pop', t(po), -23, .02, 'room', -14, f=620.); P('gulp', t(gu), -20, 0, 'room', -15, key=8, by=6, span=.25, cue='gulp'); P('breath', t(ha), -30, -.06, 'room', -12, x=warm('content', .50, .45), key=3, by=3, span=.34, cue='content')      # not a word, not a sigh: warm air through a mouth that has just opened, a trace of his voice in it. The last kero of the film is still to come
    P('drip', t(min(gu + 5, 143)), -38, V.pan('s19', gu + 5, 'frog', -.06) + .09, 'room', -18, r=.0011, second=0., long=.5, seed='chin')      # the drop the gulp shakes off his chin lands on the fish cake: the softest tick there is, over before he breathes out

    # ---- s20 the fork
    t = lambda f: T('s20', f); mr, gl, sr, tp, dw = (c('s20', q) for q in ('metal_ring', 'gleam', 'stare', 'thp', 'draw')); end = T('s21'); fx = lambda f: V.pan('s20', f, 'fork', .2); lf, lu = (c.take('s20', 'lift', 'rustle') or [(dw - 11, {})])[0]
    x, _ = X.make('slurp', 'mid', dur=1.6, f0=760., f1=1900.); a = x[N(.32):N(.32) + N((mr + 1.5) / FPS)].copy(); m = N(.09); a[:N(.02)] *= np.linspace(0, 1, N(.02))[:, None]; a[-m:] *= (np.linspace(1, 0, m) ** 1.3)[:, None]; P('slurp', t(0), -20, .02, 'room', -15, x=(a, 0.))
    P('fork', t(mr), -14.5, fx(mr + 20), 'hall', -9, dur=2.6, swell=9., strike=8., key=8, by=5, span=.40, cue='metal_ring', cut=end); P('fork', t(gl + 13), -25, fx(sr - 10), 'hall', -8, dur=round((sr - gl - 13) / FPS + 1.2, 2), swell=round((sr - gl - 13) / FPS * .95, 2), strike=.0, cut=end)       # it rings once and dies away: the joke belongs to the strings. Then it comes nearer
    P('glint', t(gl), -31, fx(gl), 'plate', -4, f0=2489., k=4, steps=(1, 1.414, 2, 2.828), cue='gleam'); P('whoosh', t(sr - 1), -21, fx(sr - 8), 'hall', -9, v=12., miss=6., size=2.2, lead=1.0, tail=.5, swing=.5, hiss=.3, lo=45)
    P('thp', t(tp), -16.5, 0, 'room', -18, key=9, by=8, span=.12, cue='thp'); D.hole(t(tp), 3.5, 30., .16); P('rustle', t(lf), -31, 0, 'room', -16, dur=round(min(.5, max(.2, (float(lu.get('until', lf + 8.4)) - lf) / FPS)), 3)); P('tsuba', t(dw), -19, .02, 'room', -16, key=5, by=3, span=.03); D.hole(t(dw), .8, 20., .03, 0.); P('draw', t(dw) + .036, -10.5, 0, 'room', -13, dur=round((119.5 - dw) / FPS - .036, 3), ring_=.5, exit_=.2, key=6, by=4, span=.26, cue='draw', cut=end)      # the thumb, the star, and then the steel until the light goes out


# ======================================================================================================================
#  s21: paper again
# ======================================================================================================================
def act_ink(D, c):
    t = lambda f: T('s21', f); P = D.put; S, ps, (h0, p0), (h1, p1), ro = ink_end(c); brushwork(D, S, -25, 0, -17, gap=.12); sm, k = c('s21', 'stamp'), c('s21', 'kero')
    P('stamp', t(sm), -13, ps, 'room', -13, key=7, by=3, span=.12, cue='stamp'); D.hole(t(sm), 2.5, 30., .05); P('swish', t((h0 + 1 + h1) / 2), -35, 0, 'room', -10, x=flight('ink0', (h1 - h0 - 1) / FPS, p0, p1)); P('step', t(h1), -28, p1, 'room', -11, power=.5); P('rustle', t(h1 + 1.2), -36, p1 - .1, 'room', -12, dur=.12, lo=500)       # someone very small jumps in from outside the picture and lands on the last stroke, and it dips like a twig
    P('kero', t(k), -18.5, p1, 'room', -13, x=two_syllables('final', 'hero', max(0., 5.55 - max(ro + .7, 4.4)) / FPS), key=14, by=12, span=.52, cue='kero'); D.hole(t(k), 1.5, 14., .06, .7)
    dv = plunge_in(c)
    if dv: pond(D, t(dv[0]), dv[1])                                      # he leaps off the last stroke into the black, and the black is water. Old pond; a frog jumps in; the sound of water. Nothing after it


def flight(seed, secs, p0, p1):
    """The air a very small frog takes with him: one sweep across the picture, from p0 to p1 in `secs` seconds. The mark is the middle of it."""
    x, c = X.make('swish', seed, dur=.72 * secs, f=1300, side=0); q = (p0 + (p1 - p0) * np.clip(.5 + (np.arange(len(x)) / SR - c) / secs, 0, 1) + 1) * math.pi / 4; return x.mean(1)[:, None] * np.stack([np.cos(q), np.sin(q)], 1), c


def black_out():
    """The second in which the end card has gone black for good (ink.END['black']); by then the last ring has died away, too (mix.py). None if the ink department names no such frame."""
    b = (getattr(_ink(), 'END', None) or {}).get('black'); return T('s21', b) if b and 120 < b < TL.DUR['s21'] else None


def plunge_in(c):
    """(frame, pan) in which the ink frog goes under, or None while the shot still ends on the kero. Frame: the cue, else what the ink department calls it, else f120."""
    if TL.DUR['s21'] < 110: return None
    f, pan = None, .15; own = [n for n in ('drip', 'drop', 'dive', 'plop', 'splash', 'water') if c.many('s21', n)]
    if own: f = c('s21', own[0])
    try:
        I = _ink(); e = I.END; pn = lambda x: float(np.clip(.62 * (x / (I.W / 2) - 1), -.8, .8)); pan = pn(e['perch']); k = next((k for k in ('drip', 'drop', 'dive', 'plop', 'splash', 'water', 'pond') if k in e), None); q = e.get(k) if k else None
        w = next((e[k] for k in ('pond_x', 'dive_x', 'drop_x', 'water_x') if k in e), None); pan = pn(float(np.ravel(w)[0])) if w is not None else pan
        if f is None and q is not None: v = [float(x) for x in np.ravel(q) if isinstance(x, (int, float, np.number)) and 84 < x < TL.DUR['s21']]; f = v[-1] if v else None
    except Exception as x: print('  (the dive by default:', repr(x)[:120], ')')
    f = 120. if f is None else f; own or c.L.setdefault(('s21', 'drip'), [f]); return f, pan


# ======================================================================================================================
ACTS = [('calm', T('s01'), T('s05'), dict(fade=.05), act_calm), ('fight', T('s05'), T('s15'), dict(tail=1.3, tail_hz=360, tail_db=-5), act_fight), ('deep', T('s15'), T('s16'), dict(fade=.012), act_deep), ('breach', T('s16'), T('s17'), {}, act_breach), ('cut', T('s17'), T('s18'), {}, act_cut), ('after', T('s18'), T('s21'), {}, act_after), ('ink', T('s21'), TL.TOTAL / FPS, dict(fade=.4 if TL.DUR['s21'] < 110 else .8), act_ink)]
EXTRA = {  # events the shots may export beyond the locked cues -> (sound, loudness, room, wet, params)
    'step': ('step', -21, 'bowl.5', -13, {}), 'splash': ('splash', -17, 'bowl', -10, dict(size=.6)), 'drip': ('drip', -30, 'bowl', -8, dict(r=1.6e-3)), 'chips': ('chips', -22, 'bowl', -10, {}), 'sparks': ('chips', -27, 'room', -12, dict(k=5)), 'flap': ('flap', -28, 'room', -14, dict(k=2)), 'rustle': ('rustle', -34, 'room', -14, {}),
    'whoosh': ('whoosh', -15, 'hall.6', -10, {}), 'swish': ('swish', -20, 'room', -13, {}), 'clack': ('clack', -12, 'hall.8', -8, {}), 'knock': ('clack', -20, 'hall.8', -9, dict(single=True, power=.4)), 'creak': ('creak', -24, 'hall', -8, dict(dur=.6)), 'glint': ('glint', -28, 'plate', -4, dict(k=3)), 'thump': ('thump', -16, 'hall', -8, {}),
    'bubble': ('blup', -25, 'bowl', -8, {}), 'plop': ('plop', -22, 'bowl', -8, {}), 'stab': ('stab', -11, 'bowl.5', -10, {}), 'parry': ('parry', -10, 'hall.6', -11, {}), 'kiss': ('tsuba', -24, 'plate', -8, {}), 'skid': ('skid', -20, 'bowl.5', -12, dict(dur=.3)), 'land': ('step', -15, 'bowl.5', -10, dict(power=1.5)), 'grab': ('grab', -24, 'room', -15, {}), 'grip': ('grab', -24, 'room', -15, {}),
    'gulp': ('gulp', -22, 'room', -15, {}), 'pop': ('pop', -21, 'room', -14, {}), 'breath': ('breath', -34, 'room', -15, {}), 'effort': ('effort', -20, 'room', -14, {}), 'heave': ('effort', -20, 'room', -14, dict(kind='ngh')), 'heel': ('step', -17, 'bowl.5', -12, dict(power=1.4)), 'pat': ('pat', -27, 'room', -13, {}), 'flop': ('flop', -19, 'bowl.5', -11, dict(dur=.3, k=8)), 'thunder': ('thunder', -21, 'hall', -12, dict(dist=4200., length=2100., lo=60)), 'lift': ('rustle', -31, 'room', -15, {}), 'plant': ('step', -21, 'bowl.5', -13, {}), 'draw': ('draw', -16, 'room', -13, {}), 'tsuba': ('tsuba', -20, 'room', -13, {}), 'blink': ('blink', -36, 'room', -14, {}),
    'pour': ('pour', -23, 'bowl', -10, {}), 'drops': ('drops', -28, 'bowl', -9, {}), 'grind': ('grind', -18, 'hall.6', -13, dict(dur=.5)), 'scrape': ('wood_slide', -21, 'hall.6', -12, dict(dur=.5)), 'clatter': ('clatter', -17, 'hall', -10, {}), 'lap': ('lap', -34, 'bowl', -10, {}), 'palm': ('pat', -28, 'bowl', -11, {}), 'cry': ('effort', -14, 'hall', -12, dict(dur=.3)), 'slide': ('wood_slide', -22, 'hall', -10, {})}

GUESS = [(r'palm|hand|slap|thumb|finger', 'pat'), (r'foot|feet|toe|heel|land', 'step'), (r'drop|drip|bead|spray', 'drip'), (r'splash|broth|water', 'plop'), (r'cloth|sleeve|sash|band|robe|cord', 'rustle'), (r'spark|chip|splinter|crumb', 'chips'), (r'creak|groan|strain', 'creak'),
         (r'steel|blade|sword|guard|metal|katana', 'tsuba'), (r'wood|stick|pole|lacquer|rim', 'knock'), (r'swing|pass|wind|whip', 'swish'), (r'gleam|star|flash|shine', 'glint')]      # a new event with an unknown name still gets a quiet, plausible sound, and the report says that it was a guess


SHORT = {'step', 'pat', 'clack', 'stab', 'parry', 'tsuba', 'thump', 'lid', 'drip', 'plop', 'blup', 'pop', 'blink', 'flop', 'click', 'stamp', 'knock', 'grab', 'thp', 'gulp'}
def tidy(c, D):
    """No dead stop may chop the head off something that has only just begun: that is a tick, and the ear hears it as a fault. The stop stays where it is, for the music and for everybody else; a short sound
    that starts just in front of it gets a line of its own, rings for up to 60 ms and is silent again 10 ms before the blow. A breath that would start inside the stop is left out."""
    c.notes = []; name = lambda t: next(f'{s} f{t * FPS - TL.START[s]:.1f}' for s in reversed(list(TL.START)) if TL.START[s] <= t * FPS + 1e-6)
    for d in D:
        for n, (t, a, pre, fd, *_) in enumerate(d.holes):
            for q in [q for q in d.S if 'bed' not in q and not q['through'] and t - pre - fd - .035 < q['t'] < t - .0004]:
                gap = t - q['t']; ring = min(.060, gap - .010 - fd)
                if q['name'] in ('breath', 'effort', 'sigh') and not q['log']['cue']: d.S.remove(q); d.log.remove(q['log']); c.notes.append(f"{name(q['t'])} {q['log']['sound']} left out")
                elif q['name'] in SHORT: q['esc'][n] = gap - ring - fd if ring > .018 else None; c.notes.append(f"{name(q['t'])} {q['log']['sound']} " + (f'gets its {1e3 * ring:.0f} ms' if ring > .018 else 'runs into the blow'))
            for q in d.S: q['through'] and q['esc'].update({n: None})


ALSO = {'run_wood': 'step', 'stare': 'whoosh', 'slowmo': 'boom', 'glint': 'tsuba', 'swish': 'sheathe', 'drop_sword': 'pop', 'helmet_plop': 'plop', 'palm': 'pat', 'land': 'step', 'knock': 'clack', 'kick': 'blup', 'helmet_passes': 'drops', 'bubble': 'blup', 'grip': 'grab', 'content': 'breath', 'draw': 'tsuba', 'flap': 'pat'}      # which sound answers which event
LEADS = {('s16', 'raise'): .1, ('s13', 'kero'): .048}      # sounds that begin before their frame on purpose, and where their mark lies: the ring after the whisper, the voice after the tongue
def answers(c, D):
    """Every event of the picture and the sound that answers it, one for one: [dict(shot, frame, name, t, sound, at, grp, mute)]; at = where that sound was placed. No sound of that name within a quarter of a
    second (half a second for a cue) and nothing at all placed on that very frame: sound None, and the report says so."""
    L = [q for d in D for q in d.log]; gone = {m.rsplit(' (', 1)[0] for m in c.mute}; E = sorted({*c.seen, *((sh, f, n) for (sh, n), v in c.L.items() for f in v)}, key=lambda q: (T(q[0], q[1]), q[2])); C = []; won, taken = {}, set()
    for i, (sh, f, nm) in enumerate(E):
        t = T(sh, f); k = {nm, EXTRA.get(nm, (nm,))[0], ALSO.get(nm, nm)}
        for j, q in enumerate(L):
            u = abs(q['t'] - t); mine = q['cue'] and q['name'] == nm; kin = bool(k & {q['name'], q['sound']})
            if u < .010 or u < .25 and kin or u < .5 and mine: C.append((u - .5 * mine - .1 * kin - .5 * (kin and u < .002), i, j))
    for _, i, j in sorted(C):
        if i not in won and (j not in taken or E[i][2] == 'run_wood'): won[i] = L[j]; E[i][2] == 'run_wood' or taken.add(j)      # the name of a run belongs to its nearest step, whoever else has it
    return [dict(shot=sh, frame=f, name=nm, t=T(sh, f), mute=f'{sh} f{f:g} {nm}' in gone, lead=LEADS.get((sh, nm), 0.), **{b: won[i][a] if i in won else None for a, b in (('sound', 'sound'), ('t', 'at'), ('grp', 'grp'))}) for i, (sh, f, nm) in enumerate(E)]


def lay(blind=False):
    """The whole page, laid out but not rendered: (cues, acts)."""
    c = Cues(Picture(blind)); end = T('s16', c('s16', 'breach')); D = []; c.unknown = []; c.extras = []
    for nm, a, b, kw, fn in ACTS: d = Desk(nm, a, b or end, **kw); d.fn = fn; D.append(d)
    for d in D: d.fn(d, c)
    page = {d.name: [(n, q['t']) for q in d.log for n in (q['name'], q['sound'])] for d in D}
    for sh, f, nm, p in c.extra:
        g = nm if nm in EXTRA else next((k for q, k in GUESS if re.search(q, f"{nm} {p.get('what', '')}".lower())), None)
        if g is None: c.unknown.append(f'{sh} f{f:g} {nm}'); continue
        snd, lv, rm, wet, kw = EXTRA[g]; tm = T(sh, f); d = [q for q in D if q.t0 <= tm < q.t1][-1:]
        if d and any(n == nm and abs(u - tm) < .25 for n, u in page[d[0].name]): continue       # already on the page
        if not d or d[0].name == 'cut': (c.mute if d else c.unknown).append(f"{sh} f{f:g} {nm} ({'nothing sounds here but the bell' if d else 'outside the film'})"); continue
        d[0].put(snd, tm, lv - 3. * (g != nm) + float(p.get('gain', 0)) + 6 * math.log2(max(.25, min(4., float(p.get('power', 1) or 1)))) * .6, float(p.get('pan', c.V.spot(sh, p.get('_raw', nm), 0., p.get('_f')))), rm, wet, cue=None, **kw); c.extras.append(f'{sh} f{f:g} {nm}' + (f' (guessed: {g})' if g != nm else ''))
    tidy(c, D); c.table = answers(c, D); c.bare = [f"{q['shot']} f{q['frame']:g} {q['name']}" for q in c.table if not q['sound'] and not q['mute']]; return c, D


def build(only=None, blind=False):
    from multiprocessing import get_context
    c, D = lay(blind); c.moved and print('  cues refined by the shots:', ', '.join(f'{a}:{b} {x:g}->{y:g}' for a, b, x, y in c.moved)); c.extras and print('  played from the EXTRA table:', ', '.join(c.extras)); c.unknown and print('  NO SOUND for these events:', ', '.join(c.unknown)); c.notes and print('  dead stops:', ', '.join(c.notes)); c.bare and print('  seen, but nothing of that name is placed there:', ', '.join(c.bare))
    O = {k: np.zeros((LEN, 2), np.float32) for k in GROUPS}; log = []; used = set(); holes = []; cues = [(n, T(sh, f)) for (sh, n), v in c.L.items() for f in v]; was = {round(T(sh, y), 3): T(sh, x) for sh, _, x, y in c.moved}      # `score`: the score was written to the locked frame. If the picture moved, the music keeps its own hole, before its own blow
    with get_context('spawn').Pool(4) as P:
        for d in D:
            if only and d.name not in only: continue
            R, h = d.render(P); used |= h; i = N(d.t0); holes += [dict(t=t, depth=a, pre=pre, fade=f, music=m, still=st, score=was.get(round(t, 3), t)) for t, a, pre, f, m, st in d.holes]
            for k in O: m = min(LEN - i, d.n); O[k][i:i + m] += R[k][:m].astype(np.float32)
            for q in d.log:
                m = [t for n, t in cues if n == q['name'] and abs(t - q['t']) < .5] if q['cue'] else []; q.update(act=d.name, at=min(m, key=lambda t: abs(t - q['t'])) if m else q['t'])       # `at`: the frame it answers to
            log += d.log; print(f'  act {d.name:7s} {d.t0:6.2f}-{d.t1:6.2f} s  {len(d.S):4d} placements', flush=True)
    if not only and os.path.isdir(STORE):
        for f in os.listdir(STORE):                                                                                 # the shelf holds what this page uses, and nothing else
            if f.split('.')[0] not in used:
                try: os.remove(os.path.join(STORE, f))
                except OSError: pass
    info = dict(picture=c.V.how, moved=[list(q) for q in c.moved], extras=c.extras, unknown=c.unknown, mute=c.mute, notes=c.notes, bare=c.bare, contacts=c.table, holes=sorted(holes, key=lambda q: q['t']), events='build/events.json' if os.path.exists(EVJ) else 'shot modules')
    return O, sorted(log, key=lambda q: q['t']), info


def main():
    import soundfile as sf
    O, log, info = build(blind='--blind' in sys.argv); os.makedirs(os.path.join(AUD, 'foley'), exist_ok=True)
    for k, x in O.items(): sf.write(os.path.join(AUD, 'foley', f'{k}.wav'), x, SR, subtype='FLOAT')
    for k, x in (('sfx', sum(O[g] for g in GROUPS if g != 'amb')), ('amb', O['amb'])): sf.write(os.path.join(AUD, f'stem_{k}.wav'), x.astype(np.float32), SR, subtype='FLOAT'); print(f'stem_{k}.wav  {len(x)/SR:.3f} s  peak {20*math.log10(np.abs(x).max()+1e-9):+.1f} dBFS')
    json.dump(dict(info=info, log=log), open(os.path.join(AUD, 'foley_log.json'), 'w'), indent=0); print(len(log), 'sounds,', sum(q['cue'] for q in log), 'on cues ->', AUD)


if __name__ == '__main__': look() if '--watch' in sys.argv else main()
