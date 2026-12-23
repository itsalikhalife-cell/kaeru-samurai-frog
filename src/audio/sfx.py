#!/usr/bin/env python3
"""KAERU sound library: every one-shot in the film, synthesised from scratch. numpy + scipy + numba, no samples.

    .venv/bin/python src/audio/sfx.py                    render the whole library: build/audio/sfx/<name>_<seed>.wav + spectrogram sheets
    .venv/bin/python src/audio/sfx.py kero clack         only these (add --seeds 4 for more variations, --png for one big PNG per sound)
    from sfx import make;  x, sync = make('clack', seed=3, power=1.2)

A maker is  @sound def name(rng, **params) -> (x, sync).  x: float (n,) mono or (n,2) stereo at 48 kHz.  sync: seconds from the start of x to the
instant that must land on the film cue (contact, peak of a whoosh, closing of the click). `make` normalises every sound to the same short-term loudness
(REF = -20 LUFS measured over its loudest 100 ms), so foley.py can place events by *target loudness* instead of by guesswork.

Variants worth knowing:
  cry(freeze=s)          time stops s seconds after the start: the pulses slow down one by one, the mouth keeps its shape. Use this for bullet time, never a tape
  kero(mood)             proud, winded (the RO carries), content (mouth closed), final (lower, slower, the last pulses come apart). Another seed is another performance
  clack(deep=1)          a felled log instead of a chopstick;  spring() the stick letting go of someone who leaps off it
  slam(kind=)            'pad', 'nest' (noodles, gulping air), 'logs' (two cut logs first, the water 40 ms later). Chosen by size if not given
  eruption()             breathes in for .20 s before its sync, bursts on it, then rains for 2.5 s
  plop(tail=0)           nothing after the drop;  step(lift=0..1) the wet 'wip' of the sucker, by itself on one step in four and never on wood
  whoosh(size, tone, hiss)   heavy and low: size 2.4, tone .9, hiss .22;  bright and near: size .95, tone .35, hiss 1.1;  small and dry: size .55, swing .045
  draw(ring_=s)          the blade is still s seconds after the tip is free
"""
import os, sys, json, math
from functools import lru_cache
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(ROOT, 'build', 'cache', 'numba'))
for _v in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ.setdefault(_v, '2')
import numpy as np
import soundfile as sf
from numba import njit
from scipy import signal as sg
from scipy.interpolate import PchipInterpolator, CubicSpline

SR = 48000; TAU = 2 * math.pi; REF = -20.
OUT = os.path.join(ROOT, 'build', 'audio', 'sfx')

# ======================================================================================================================
#  toolkit
# ======================================================================================================================
def N(sec): return int(round(sec * SR))
def tt(n): return np.arange(n) / SR
def db(x): return 10 ** (np.asarray(x, float) / 20)
def RNG(*k): return np.random.default_rng([abs(hash_str(str(q))) for q in k])
def hash_str(s):
    h = 2166136261
    for c in s.encode(): h = ((h ^ c) * 16777619) & 0xffffffff
    return h


def lin(n, *pts):
    """Piecewise-linear envelope through (seconds, value) points."""
    p = np.array(pts, float); return np.interp(tt(n), p[:, 0], p[:, 1])


def smooth(n, *pts):
    """Monotone cubic envelope through (seconds, value) points, held flat outside."""
    p = np.array(pts, float); p[:, 0] = np.maximum.accumulate(p[:, 0] - np.arange(len(p)) * 1e-4) + np.arange(len(p)) * 1e-4; t = np.clip(tt(n), p[0, 0], p[-1, 0]); return PchipInterpolator(p[:, 0], p[:, 1])(t)


def dbenv(n, *pts): return db(lin(n, *pts))
def expd(n, tau, att=.0005): t = tt(n); return (1 - np.exp(-t / att)) * np.exp(-t / tau)
def fade(x, a=.002, b=.01):
    x = np.array(x, float); na, nb = min(len(x), N(a)), min(len(x), N(b)); sh = (slice(None),) + (None,) * (x.ndim - 1)
    if na > 1: x[:na] *= (.5 - .5 * np.cos(np.pi * np.arange(na) / na))[sh]
    if nb > 1: x[-nb:] *= (.5 + .5 * np.cos(np.pi * np.arange(nb) / nb))[sh]
    return x


def put(out, x, t, g=1.):
    """Mix x into out at t seconds (sub-sample accuracy is irrelevant at 48 kHz: 0.02 ms). Mono spreads to stereo."""
    i = N(t); a, b = max(0, i), min(len(out), i + len(x))
    if b <= a: return out
    s = x[a - i:b - i]
    if out.ndim == 2 and s.ndim == 1: s = s[:, None] * math.sqrt(.5)
    out[a:b] += s * g; return out


# ---- filters ---------------------------------------------------------------------------------------------------------
def _sos(x, o, f, kind): return sg.sosfilt(sg.butter(o, np.clip(np.asarray(f, float), 8, SR * .49), kind, fs=SR, output='sos'), x, axis=0)
def lp(x, f, o=2): return _sos(x, o, f, 'lowpass')
def hp(x, f, o=2): return _sos(x, o, f, 'highpass')
def bp(x, lo, hi, o=2): return _sos(x, o, (lo, hi), 'bandpass')


def _curve(f, pts): p = np.array(pts, float); return np.interp(np.log2(np.maximum(f, 1.)), np.log2(p[:, 0]), p[:, 1])


def noise(n, rng, *pts):
    """Gaussian noise shaped by an EQ curve given as (hz, dB) points, linear in log f. Unit RMS."""
    x = rng.standard_normal(n)
    if pts:
        m = int(2 ** math.ceil(math.log2(max(n, 64)))); X = np.fft.rfft(rng.standard_normal(m)); X *= db(_curve(np.fft.rfftfreq(m, 1 / SR), pts)); X[0] = 0; x = np.fft.irfft(X, m)[:n]
    return x / (np.sqrt(np.mean(x * x)) + 1e-12)


@lru_cache(64)
def _minphase(pts, n=4096):
    m = n * 4; f = np.fft.rfftfreq(m, 1 / SR); L = _curve(f, pts) * math.log(10) / 20
    c = np.fft.irfft(L, m); c[1:m // 2] *= 2; c[m // 2 + 1:] = 0; h = np.fft.irfft(np.exp(np.fft.rfft(c)), m)[:n]; h[n // 2:] *= np.linspace(1, 0, n - n // 2); return h


def eq(x, *pts):
    """Minimum-phase EQ through (hz, dB) points: no pre-ringing, transients stay put."""
    h = _minphase(tuple(tuple(map(float, p)) for p in pts)); h = h if x.ndim == 1 else h[:, None]; return sg.oaconvolve(x, h, axes=0)[:len(x)]


@njit(cache=True, fastmath=True)
def _svf(x, fc, q, mode):
    n = len(x); y = np.empty(n); s1 = 0.; s2 = 0.
    for i in range(n):
        f = min(max(fc[i], 5.), 23000.); g = math.tan(math.pi * f / 48000.); k = 1. / q[i]; a1 = 1. / (1. + g * (g + k)); a2 = g * a1; a3 = g * a2
        v3 = x[i] - s2; v1 = a1 * s1 + a2 * v3; v2 = s2 + a2 * s1 + a3 * v3; s1 = 2 * v1 - s1; s2 = 2 * v2 - s2
        y[i] = v2 if mode == 0 else (k * v1 if mode == 1 else x[i] - k * v1 - v2)
    return y


def svf(x, fc, q=.707, mode='bp'):
    """Time-varying state-variable filter (stable under fast modulation). fc, q: scalars or arrays. The bandpass has unit gain at fc."""
    n = len(x); return _svf(np.ascontiguousarray(x, float), np.broadcast_to(np.asarray(fc, float), n).copy(), np.broadcast_to(np.asarray(q, float), n).copy(), {'lp': 0, 'bp': 1, 'hp': 2}[mode])


def sat(x, drive=1., asym=0.):
    """Oversampled tanh saturation, unity small-signal gain."""
    y = sg.resample_poly(np.concatenate([x, np.zeros_like(x[:64])]), 4, 1, axis=0) * drive; y = np.tanh(y + asym) - math.tanh(asym); return sg.resample_poly(y, 1, 4, axis=0)[:len(x)] / drive


# ---- modal synthesis --------------------------------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _ring(out, i0, f, tau, a, ph):
    n = len(out)
    for k in range(len(f)):
        if f[k] > 21500. or f[k] <= 0.: continue
        w = 2 * math.pi * f[k] / 48000.; r = math.exp(-1. / (tau[k] * 48000.)); c = r * math.cos(w); s = r * math.sin(w)
        x = a[k] * math.cos(ph[k]); y = a[k] * math.sin(ph[k]); m = min(n, i0 + int(tau[k] * 48000. * 10.) + 8)
        for i in range(i0, m):
            out[i] += y; x, y = c * x - s * y, s * x + c * y


def ring(n, f, t60, a, t0=0., ph=None, att=.0001):
    """Sum of decaying sine partials. t60 in seconds. Phase 0 = starts from rest. att: the blow lasts this long; nothing real starts between two samples."""
    f, t60, a = np.broadcast_arrays(np.atleast_1d(np.asarray(f, float)), np.asarray(t60, float), np.asarray(a, float)); o = np.zeros(n)
    if N(t0) < n: _ring(o, N(t0), f.copy(), t60 / 6.908, a.copy(), np.zeros(len(f)) if ph is None else np.broadcast_to(np.asarray(ph, float), f.shape).copy())
    i, m = N(t0), N(att); q = o[max(0, i):i + m]; q *= np.sin(.5 * np.pi * (np.arange(len(q)) + .5) / m) ** 2 if len(q) else 1.; return o


def contact(f, tc):
    """Spectrum of a half-sine contact force lasting tc seconds: a soft or slow hit cannot excite high modes."""
    u = np.asarray(f, float) * tc; d = 1 - 4 * u * u; return np.abs(np.where(np.abs(d) < 1e-3, math.pi / 4, np.cos(np.pi * u) / np.where(np.abs(d) < 1e-3, 1, d)))


@njit(cache=True, fastmath=True)
def _bank(x, f, tau, g):
    n = len(x); y = np.zeros(n)
    for k in range(len(f)):
        if f[k] > 21500.: continue
        w = 2 * math.pi * f[k] / 48000.; r = math.exp(-1. / (tau[k] * 48000.)); a1 = 2 * r * math.cos(w); a2 = -r * r; b = g[k] * math.sin(w); y1 = 0.; y2 = 0.; x1 = 0.
        for i in range(n):
            v = b * x1 + a1 * y1 + a2 * y2; x1 = x[i]; y2 = y1; y1 = v; y[i] += v
    return y


def bank(x, f, t60, g):
    """Drive a bank of modes with an arbitrary force signal (friction, scrapes, rattles)."""
    f, t60, g = np.broadcast_arrays(np.atleast_1d(np.asarray(f, float)), np.asarray(t60, float), np.asarray(g, float)); return _bank(np.ascontiguousarray(x, float), f.copy(), t60 / 6.908, g.copy())


# ---- water ------------------------------------------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _bubbles(out, t0, r, a, xi, pan, burst, late):
    n = len(out)
    for k in range(len(t0)):
        f0 = 3.26 / r[k]
        if f0 > 19000.: continue
        d0 = .13 / r[k] + .0072 * r[k] ** -1.5; d = d0 * (1. - .35 * late[k]); i0 = int(t0[k] * 48000.); T = min(7. / d, burst[k]); m = int(T * 48000.); gl = math.cos((pan[k] + 1) * math.pi / 4) * a[k]; gr = math.sin((pan[k] + 1) * math.pi / 4) * a[k]
        ph = 0.; ta = .35 / f0; tb = .0012 + late[k] * 4. / f0
        for i in range(m):
            j = i0 + i
            if j >= n: break
            if j < 0: continue
            t = i / 48000.; q = t / T; f = min(f0 * (1. + xi[k] * d0 * (t * (1. - late[k]) + T * q * q * q * late[k])), 3.2 * f0); ph += 2 * math.pi * f / 48000.
            e = math.exp(-d * t) * (1. - math.exp(-t / ta)); u = burst[k] - t
            if u < tb: e *= max(0., u / tb)
            v = e * math.sin(ph); out[j, 0] += gl * v; out[j, 1] += gr * v


def bubbles(n, t0, r, a, xi=.1, pan=0., burst=9., late=0.):
    """Minnaert bubbles (f = 3.26/r) with van den Doel damping; pitch rises as they near the surface. All arguments broadcast. Returns stereo.
    late 0..1: a fat bubble holds its note and only runs away upwards in its last third, as real drops do; small ones climb all the way."""
    t0, r, a, xi, pan, burst, late = (q.astype(float).copy() for q in np.broadcast_arrays(*(np.atleast_1d(np.asarray(q, float)) for q in (t0, r, a, xi, pan, burst, late)))); o = np.zeros((n, 2)); _bubbles(o, t0, r, a, xi, np.clip(pan, -1, 1), burst, late); return o


def events(rate, dur, rng):
    """Poisson event times. rate: events/s, constant or fn(t array)."""
    if not callable(rate): k = rng.poisson(rate * dur); return np.sort(rng.uniform(0, dur, k))
    g = np.linspace(0, dur, 2000); c = np.concatenate([[0], np.cumsum(np.maximum(rate(g[:-1]), 0)) * (g[1] - g[0])]); k = rng.poisson(c[-1]); return np.sort(np.interp(rng.uniform(0, c[-1], k), c, g))


def slow(n, rng, hz, lim=2.):
    """Slow random drift: unit-variance band-limited noise wandering at about `hz`, for anything a living thing or the weather would do."""
    k = int(n / SR * hz * 2) + 6; return np.clip(CubicSpline(np.arange(k), rng.standard_normal(k))(tt(n) * hz * 2 + 1.5 + rng.random()), -lim, lim)


def grain_env(n, rate, tau, rng, spread=1.):
    """Shot-noise envelope: random log-normal grains with exponential tails. Multiplied into noise it turns hiss into spray, gravel, fizz."""
    x = np.zeros(n); r = np.broadcast_to(np.asarray(rate, float), n); hit = rng.random(n) < r / SR; x[hit] = rng.lognormal(0, spread, int(hit.sum())); a = math.exp(-1 / (tau * SR)); y = sg.lfilter([1], [1, -a], x)
    return y / (np.mean(y) + 1e-9) if y.any() else y


# ---- space ------------------------------------------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _vdelay(x, d):
    n = len(x); y = np.zeros(n)
    for i in range(n):
        p = i - d[i]; j = int(math.floor(p)); u = p - j
        if j < 1 or j + 2 >= n: continue
        a, b, c, e = x[j - 1], x[j], x[j + 1], x[j + 2]; y[i] = b + .5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - e + u * (3 * (b - c) + e - a)))
    return y


def fly(x, path, c=343., pan_w=1., ref=1.):
    """Doppler, 1/r level and panning for a source flying along path(t)->(x right, y forward, z up) in metres past a listener at the origin."""
    n = len(x); p = np.stack(np.broadcast_arrays(*path(tt(n))), 1).astype(float); r = np.sqrt((p * p).sum(1)) + 1e-3; y = _vdelay(np.ascontiguousarray(x, float), (r - r.min()) / c * SR) * np.minimum(ref / r, 4.)
    a = np.clip(p[:, 0] / r * pan_w, -1, 1); return np.stack([y * np.cos((a + 1) * np.pi / 4), y * np.sin((a + 1) * np.pi / 4)], 1)


ROOMS = {  # size (m), rt60 at 125 250 500 1k 2k 4k 8k 16k, early level, late level, predelay, high-pass of the return (mud lives below it)
    'room':  ((4.2, 6.4, 2.7), (.50, .50, .48, .44, .38, .31, .22, .14), 1., .55, .004, 120),       # the ramen shop: small, wooden, warm
    'bowl':  ((5.2, 5.4, 3.0), (.35, .45, .60, .74, .80, .66, .42, .22), 1.2, .50, .003, 160),      # the bowl as an amphitheatre, porcelain-bright, at frog scale
    'hall':  ((19, 31, 14), (1.7, 2.0, 2.2, 2.1, 1.7, 1.2, .7, .4), .6, .85, .018, 130),            # how big the enemy sounds
    'sky':   ((60, 80, 50), (2.2, 2.6, 2.7, 2.3, 1.6, .9, .5, .3), .25, .9, .045, 170),             # high above everything
    'plate': ((9, 11, 8), (2.4, 3.0, 3.8, 4.0, 3.6, 2.8, 1.8, .9), .25, .9, .012, 260),             # the magic one: drips, glints, the last ring
    'deep':  ((14, 18, 9), (2.4, 2.4, 1.9, 1.0, .5, .25, .15, .1), .7, .9, .006, 60)}               # under the broth


@lru_cache(16)
def ir(kind, seed=0):
    """Stereo impulse response: image-source early reflections + dense noise tail with a different decay in every octave."""
    (lx, ly, lz), rt, ge, gl, pre, cut = ROOMS[kind]; rng = RNG('ir', kind, seed); n = N(max(rt) * 1.05 + pre); h = np.zeros((n, 2)); cc = 343.
    src = np.array([.43 * lx, .62 * ly, .40 * lz]); mic = np.array([.52 * lx, .31 * ly, .45 * lz]); ab = .82
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            for iz in range(-3, 4):
                o = abs(ix) + abs(iy) + abs(iz)
                if not 0 < o <= 5: continue
                q = np.array([(ix * L + (s if ix % 2 == 0 else L - s)) for ix, L, s in ((ix, lx, src[0]), (iy, ly, src[1]), (iz, lz, src[2]))]) - mic; d = np.linalg.norm(q); i = pre + (d - np.linalg.norm(src - mic)) / cc * (1 + .02 * rng.standard_normal())
                if i <= 0: continue
                a = ab ** o / max(d / np.linalg.norm(src - mic), 1) * rng.choice([-1, 1]); pn = np.clip(q[0] / d + .15 * rng.standard_normal(), -1, 1); j = N(i)
                if j < n - 40: g = np.exp(-np.arange(32) / (1.2 + 2.2 * o)); g /= g.sum(); h[j:j + 32, 0] += a * g * math.cos((pn + 1) * math.pi / 4); h[j:j + 32, 1] += a * g * math.sin((pn + 1) * math.pi / 4)
    t = tt(n); late = np.zeros((n, 2)); w = rng.standard_normal((n, 2)); fcs = [125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    for k, fc in enumerate(fcs):
        lo, hi = fc / math.sqrt(2), min(fc * math.sqrt(2), 23000); b = lp(w, hi, 3) if k == 0 else (hp(w, lo, 3) if k == 7 else bp(w, lo, hi, 2)); late += b * np.exp(-6.908 * t / rt[k])[:, None]
    mix = pre + 2.2 * (lx * ly * lz) ** (1 / 3) / cc; late *= np.clip((t - pre) / mix, 0, 1)[:, None] ** 1.5
    e = np.sqrt((h ** 2).sum() / 2) + 1e-9; l = np.sqrt((late ** 2).sum() / 2) + 1e-9; h = h / e * ge * .6 + late / l * gl; h = fade(hp(h, cut, 2), 0, .05); return h / np.sqrt((h ** 2).sum() / 2)


def verb(x, kind, wet=1., dry=0., tail=None):
    """Convolve with a room. Returns stereo, longer than x by the tail."""
    h = ir(kind); h = h if tail is None else h[:N(tail)] * np.linspace(1, 0, min(len(h), N(tail)))[:, None] ** .5; s = x if x.ndim == 2 else np.repeat(x[:, None], 2, 1) * math.sqrt(.5)
    y = sg.oaconvolve(s, h, axes=0) * wet; y[:len(s)] += s * dry; return y


# ---- loudness (ITU-R BS.1770-4 K weighting) -----------------------------------------------------------------------------
_K1 = ([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585]); _K2 = ([1., -2., 1.], [1, -1.99004745483398, .99007225036621])
def kweight(x): return sg.lfilter(*_K2, sg.lfilter(*_K1, x, axis=0), axis=0)
BARK = np.array([20, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500.])
def barks(x):
    """Power (dB) of a short stretch in the 24 critical bands of the ear."""
    w = np.hanning(len(x)); P = np.abs(np.fft.rfft((x if x.ndim == 2 else x[:, None]) * w[:, None], axis=0)) ** 2; c = np.concatenate([[0.], np.cumsum(P.sum(1))]); i = np.round(BARK / SR * len(x)).astype(int); return 10 * np.log10((c[i[1:]] - c[i[:-1]]) / (w ** 2).sum() / len(x) * 2 + 1e-14)


def loud(x, win=.1, hop=.01):
    """Loudness (LUFS) of the loudest `win` seconds."""
    k = np.concatenate([kweight(x), np.zeros((N(win),) + x.shape[1:])]) ** 2; k = k if k.ndim == 1 else k.sum(1); c = np.concatenate([[0], np.cumsum(k)]); w = N(win); i = np.arange(0, max(1, len(c) - w), N(hop)); return -.691 + 10 * math.log10(max(((c[np.minimum(i + w, len(c) - 1)] - c[i]) / w).max(), 1e-12))


def attack(x, t, reach=.040):
    """Time of the steepest attack within `reach` of a cue. A whoosh may lead into a hit; what the eye locks to is the instant the energy jumps. For every moment
    compare the 2.5 ms after it with the 6 ms before it, keep only jumps that end near the local peak, take the biggest, then walk back to the foot of that edge."""
    a = max(0, N(t - reach - .03)); y = hp(x[a:N(t + reach + .03)], 160, 2); p = (y ** 2).sum(1)
    if not p.max() > 1e-12: return None, 0.
    c = np.concatenate([[0.], np.cumsum(p)]); i = np.arange(N(.0065), len(p) - N(.003), 6); E = lambda u, v: (c[v] - c[u]) / (v - u) + 1e-13; up = 10 * np.log10(E(i, i + N(.0025)) / E(i - N(.0065), i - N(.0005))); top = 10 * np.log10(E(i, i + N(.0025))); tm = a / SR + i / SR; w = np.abs(tm - t) <= reach; up = np.where(w & (top > top[w].max() - 12), up, -99); k = int(up.argmax()); j = i[k]; e = np.sqrt(p[j - N(.001):j + N(.003)]); q = np.where(e > .25 * e.max())[0]; return a / SR + (j - N(.001) + (q[0] if len(q) else N(.001))) / SR, float(up[k])


LIB, _MEMO = {}, {}
def sound(f): LIB[f.__name__] = f; return f
def make(name, seed=0, **p):
    """Render a one-shot, normalised to REF loudness. Same arguments -> same samples."""
    key = (name, seed, tuple(sorted((k, str(v)) for k, v in p.items())))
    if key not in _MEMO:
        x, sync = LIB[name](RNG(name, seed), **p); x = hp(np.nan_to_num(np.asarray(x, float)), 27, 2); x = fade(x, .0004, .008); _MEMO[key] = (x * db(REF - loud(x)), float(sync))
    return _MEMO[key]


# ======================================================================================================================
#  looking at sound
# ======================================================================================================================
def stats(x):
    m = x if x.ndim == 1 else x.sum(1) * math.sqrt(.5); e = np.abs(m); pk = np.abs(x).max(); i = int(e.argmax()); s = np.abs(np.fft.rfft(m)) ** 2; f = np.fft.rfftfreq(len(m), 1 / SR); c = math.exp((s[1:] * np.log(f[1:])).sum() / s[1:].sum())
    w = N(.004); v = np.sqrt(np.convolve(m * m, np.ones(w) / w, 'same')); j = int(v.argmax()); a = v[:j + 1]; b = v[j:]; att = (j - (np.where(a < .1 * v[j])[0].max(initial=0))) / SR; dec = (np.where(b < .1 * v[j])[0].min(initial=len(b))) / SR
    return dict(dur=len(m) / SR, peak=20 * math.log10(pk + 1e-9), loud=loud(x), centroid=c, attack_ms=att * 1e3, t20_ms=dec * 1e3, peak_t=i / SR)


def picture(x, title='', sync=None, w=880, h=430, fmin=30., fmax=20000., span=78., marks=(), text=True):
    """Waveform + log-frequency spectrogram (three window lengths averaged in dB: sharp in time AND pitch) as a PIL image."""
    from PIL import Image, ImageDraw, ImageFont
    import cv2
    m = (x if x.ndim == 1 else x.sum(1) * math.sqrt(.5)).astype(float); dur = len(m) / SR; top, bot = 64 if text else 44, 18; H = h - top - bot; P = 8192; y = np.concatenate([np.zeros(P), m, np.zeros(P)]); cols = (P + (np.arange(w) + .5) / w * len(m)).astype(int); fy = np.geomspace(fmax, fmin, H); D = 0
    for win in ((256, 1024, 4096) if dur < 4 else (1024, 4096, 8192)):
        W = np.hanning(win); nf = max(win, 4096); S = np.abs(np.fft.rfft(y[cols[:, None] + np.arange(win) - win // 2] * W, nf)) / math.sqrt((W ** 2).sum()); L = 20 * np.log10(S + 1e-7); b = np.clip(fy * nf / SR, 0, nf // 2 - 1); i = b.astype(int); u = (b - i)[None]; D = D + (L[:, i] * (1 - u) + L[:, i + 1] * u) / 3
    D = np.clip((D.T - D.max() + span) / span, 0, 1); im = cv2.applyColorMap((D * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]; C = np.zeros((h, w, 3), np.uint8) + 16; C[top:top + H] = im
    pk = np.abs(m).max() + 1e-9; e = np.linspace(0, len(m), w + 1).astype(int); wy = top - 22
    for c in range(w):
        s = m[e[c]:max(e[c] + 1, e[c + 1])]; a, b = s.min() / pk, s.max() / pk; C[int(wy - 20 * b):int(wy - 20 * a) + 1, c] = (120, 200, 160)
    I = Image.fromarray(C); d = ImageDraw.Draw(I); F = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', 11)
    for f in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
        if fmin < f < fmax: q = top + H * math.log(fmax / f) / math.log(fmax / fmin); d.line([0, q, 5, q], fill=(255, 255, 255)); d.text((7, q - 7), f'{f/1000:g}k' if f >= 1000 else str(f), font=F, fill=(210, 210, 210))
    st = next(s for s in (.01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 20) if dur / s <= 14)
    for k in range(int(dur / st) + 1): q = k * st / dur * w; d.line([q, h - bot, q, h - bot + 4], fill=(255, 255, 255)); d.text((q + 2, h - bot + 4), f'{k*st:g}', font=F, fill=(190, 190, 190))
    if sync is not None: q = sync / dur * w; d.line([q, top - 42, q, h - bot], fill=(90, 220, 255))
    for t, lab in marks: q = t / dur * w; d.line([q, top, q, h - bot], fill=(90, 220, 255)); d.text((q + 2, top + 2), lab, font=F, fill=(120, 235, 255))
    if text: s = stats(x); d.text((4, 3), f"{title}   {s['dur']:.2f}s  pk {s['peak']:+.1f}  loud {s['loud']:.1f}  cent {s['centroid']:.0f}Hz  att {s['attack_ms']:.1f}ms  -20dB {s['t20_ms']:.0f}ms", font=F, fill=(255, 225, 120))
    else: d.text((4, 3), title, font=F, fill=(255, 225, 120))
    return I


def sheet(ims, path, cols=2):
    from PIL import Image
    w, h = ims[0].size; r = -(-len(ims) // cols); S = Image.new('RGB', (cols * w + (cols - 1) * 6, r * h + (r - 1) * 6), (60, 60, 60))
    for k, im in enumerate(ims): S.paste(im, ((k % cols) * (w + 6), (k // cols) * (h + 6)))
    os.makedirs(os.path.dirname(path), exist_ok=True); S.save(path); return path


def write(path, x):
    os.makedirs(os.path.dirname(path), exist_ok=True); sf.write(path, x.astype(np.float32), SR, subtype='FLOAT')


# ======================================================================================================================
#  water, weather, giants
# ======================================================================================================================
@sound
def drip(rng, r=2.35e-3, second=1., long=1.35):
    """One drop into a deep pond. The splash itself is nearly silent; what we hear is the bubble it drags under, ringing up in pitch as it rises."""
    n = N(.8); j = lambda s: 1 + s * rng.standard_normal(); t0 = .001
    tick = noise(N(.012), rng, (100, -30), (900, -6), (3000, 0), (9000, -6), (16000, -20)) * np.exp(-tt(N(.012)) / .0011) * .12
    b = bubbles(n, [t0 + .0055, t0 + .0060, t0 + .082 * j(.1), t0 + .131 * j(.1), t0 + .168 * j(.1)], np.array([r, r * 1.9, r * .60 * j(.05), r * .43 * j(.05), r * .52]), np.array([1, .24, .30 * second, .13 * second, .07 * second]), [.13, .05, .2, .24, .2], [0, 0, .12, -.15, .1])
    o = b.mean(1) * math.sqrt(2); f0 = 3.26 / r; t = tt(n); o += ring(n, [f0 * 1.02, f0 * 1.0], [.16 * long, .11 * long], [.16, .10], t0 + .0062); put(o, tick, t0); o += ring(n, [410, 640], [.06, .05], [.07, .05], t0 + .003); return o, t0


@sound
def blup(rng, r=7e-3, rise=1.):
    """A lazy simmer bubble breaking the surface: it holds its note, swoops up, then bursts with a breath of steam."""
    n = N(.5); life = rng.uniform(.045, .09) * (r / 7e-3) ** .5; b = bubbles(n, [.002, .002], [r, r * .55], [1, .22], [rise * .55, rise * .7], 0, [life, life * .9], [.8, .6]).mean(1) * 1.4
    pf = noise(N(.05), rng, (200, -12), (1200, 0), (5000, -8), (14000, -26)) * expd(N(.05), .009, .001) * .05; put(b, pf, .002 + life - .002); return b, .002


@sound
def thump(rng, near=.5):
    """A footfall the size of a house, heard through a wooden counter: pressure, wood, then the crockery answers. Far away it is the counter and the crockery that carry it, close by it is the pressure."""
    n = N(2.6); t = tt(n); f = 41 + 62 * np.exp(-t / .032); body = np.sin(TAU * np.cumsum(f) / SR) * expd(n, .20, .0025); f2 = 74 + 90 * np.exp(-t / .016); body2 = np.sin(TAU * np.cumsum(f2) / SR + .3) * expd(n, .095, .002) * .8; far = min(1., max(0., 1 - near) / .65)
    wood = ring(n, [97, 131, 178, 236, 318, 409, 545, 760], [.40, .36, .30, .24, .18, .13, .10, .07], np.array([.40, .42, .40, .34, .28, .20, .13, .08]) * rng.uniform(.8, 1.2, 8) * db(far * np.array([1., 5., 8., 10., 11., 12., 12., 12.])), .002) * (1 - far * np.exp(-np.maximum(t - .002, 0) / .004))
    slap = noise(n, rng, (60, -4), (160, 0), (420, -4), (1200, -18), (4000, -42), (12000, -80)) * expd(n, .028, .0015) * .9; air = noise(n, rng, (25, -3), (70, 0), (140, -8), (400, -30), (2000, -80)) * lin(n, (0, 0), (.03, 1), (.35, .35), (1.4, 0)) ** 1.5 * .22
    x = body * .9 * db(-5. * far) + body2 * db(-3. * far) + wood * .8 + slap + air
    # cups and spoons chatter: each hops off the counter and lands again and again, faster and softer
    rat = np.zeros(n)
    for k in range(int(6 + 7 * near)):
        f0 = rng.uniform(1700, 4300); fm = f0 * np.array([1, 1.51, 2.27, 2.9]); tk = rng.uniform(.035, .15); gap = rng.uniform(.030, .062); a = rng.uniform(.3, 1) ** 2
        while gap > .007 and tk < 1.3: rat += ring(n, fm * (1 + .002 * rng.standard_normal(4)), [.09, .06, .04, .03], a * np.array([1, .5, .35, .2]) * rng.uniform(.6, 1.2), tk); tk += gap * rng.uniform(.85, 1.15); gap *= .86; a *= .80
    return sat(x * .9, 1.5) + rat * .035 * (.4 + near) * (1 + 1.6 * far), .002


@sound
def thunder(rng, dist=5200., length=2600., clap=None):
    """Far thunder after Ribner & Roy: a tortuous channel, every kink sends its own N-wave, each arrives when geometry says; air and hills eat the top. The kinks nearest to us still tear: that ragged
    crack between 200 Hz and 1.5 kHz is all a small loudspeaker will ever know of it. clap: how much of the channel's foot lies square across our line of sight, a stretch here and a
    stretch there, each arriving all at once: the thunder opens with a ragged peal and rolls away. Left alone, only strikes nearer than 5 km do."""
    clap = float(dist < 5000.) if clap is None else clap; k = 1500; d = rng.standard_normal((k, 3)) * [1.4, 1.4, .5] + [rng.uniform(-.3, .3), rng.uniform(.3, 1.1), .55]
    for i, m in zip((0, 150, 330, 470, 680, 900), (34, 26, 40, 24, 34, 28)): d[i:i + int(m * clap), 1] *= .10
    d = np.cumsum(d, 0); d *= length / np.abs(d).max(); d += [rng.uniform(-900, 900), dist, 200]
    r = np.linalg.norm(d, axis=1); seg = np.gradient(d, axis=0); los = d / r[:, None]; aim = 1 - np.abs((seg * los).sum(1)) / (np.linalg.norm(seg, axis=1) + 1e-9); t0 = (r - r.min()) / 340 + .05; dur = t0.max() + 3.5; n = N(dur); o = np.zeros((n, 2)); z = np.zeros((n, 2))
    amp = rng.lognormal(0, 1.1, k) * aim ** 2 / r * r.min(); L = rng.uniform(.004, .012, k); az = np.clip(d[:, 0] / r * 2.2, -1, 1)
    for i in range(k):
        m = N(L[i]); w = np.linspace(1, -1, m) * amp[i]; j = N(t0[i]); g = np.array([math.cos((az[i] + 1) * math.pi / 4), math.sin((az[i] + 1) * math.pi / 4)]); o[j:j + m] += w[:, None] * g; m = N(L[i] * .30); z[j:j + m] += (np.linspace(1, -1, m) * amp[i] ** 1.4)[:, None] * g * math.exp(-(r[i] - r.min()) / 900.)
    o = lp(lp(o, 340, 2), 150, 1); m = N(3.2); h = np.stack([np.cumsum(noise(m, rng)) for _ in range(2)], 1); h = hp(h, 34, 2) * np.exp(-tt(m) / .75)[:, None]; w = sg.oaconvolve(o, h, axes=0)[:n]; o = o / np.abs(o).max() + .8 * w / np.abs(w).max()
    c = lp(bp(z, 220, 1500, 2), 1100 * (4200. / dist), 1); m = N(.9); nw = max(3, int(dur / .8)); ctr = np.linspace(0, dur, nw); wd = ctr[1]; u = 0.
    for q in ctr: h = np.stack([noise(m, rng) * np.exp(-tt(m) / .13) for _ in range(2)], 1); h[0] += 6; u = u + sg.oaconvolve(c * np.clip(1 - np.abs(tt(n) - q) / wd, 0, 1)[:, None], h, axes=0)[:n]
    c = u / np.abs(u).max(); m = N(.35); p = c * c; p = np.sqrt(np.maximum(sg.oaconvolve(p.sum(1), np.ones(m) / m)[:n], 0)); c = c / (p[:, None] / p.max() + .10) ** .4      # hills give the tear back for a second or so
    k = int(dur / .45) + 2; g = sg.lfilter([.75], [1, -.45], rng.standard_normal(k)) * 6.5
    if clap: g[:6] = np.maximum(g[:6], g.max() - np.array([0, 0, 1., 2., 3.5, 5.]))
    g = np.interp(tt(n), np.linspace(0, dur, k), g); g = db(g - g.max())[:, None]; o = hp(o, 32, 2) * g; return fade(o / np.abs(o).max() + c / np.abs(c).max() * g ** .5 * (.95 + .55 * clap) * (4200. / dist), .02 if clap else .12, 3.), .05


# ======================================================================================================================
#  giant lacquered wood
# ======================================================================================================================
BAR = np.array([1., 2.71, 5.15, 8.24, 11.9, 15.9, 20.3, 25.0, 30.0, 35.2, 40.6, 46.1])   # free-free beam, bent flat by shear at the top (Timoshenko)
def stick(rng, f1=196., where=.12, ring_=1., lacquer=1.):
    """Modes of one chopstick: bending in two planes (never quite equal: urushi is laid by hand), stretch along the grain, twist. -> f, t60, a"""
    w = np.linspace(0, 1, 400); fs, ts, as_ = [], [], []
    for plane, det in ((1., 1.), (.55, 1.034)):
        f = f1 * det * BAR * (1 + .006 * rng.standard_normal(len(BAR))); k = np.array([4.730, 7.853, 10.996, 14.137, 17.279, 20.42, 23.56, 26.70, 29.85, 32.99, 36.13, 39.27]); x = where
        sh = np.cosh(k * x) + np.cos(k * x) - (np.cosh(k) - np.cos(k)) / (np.sinh(k) - np.sin(k)) * (np.sinh(k * x) + np.sin(k * x)); fs.append(f); as_.append(plane * np.abs(sh) / 2 * (1 + .25 * rng.standard_normal(len(k)))); ts.append(ring_ * .62 / (1 + (f / 640.) ** .92))
    fl = f1 * 8.7 * np.arange(1, 5) * (1 + .004 * rng.standard_normal(4)); fs.append(fl); as_.append(np.array([.5, .34, .22, .14]) * lacquer); ts.append(ring_ * np.array([.20, .13, .09, .06]))
    ft = f1 * 5.9 * np.arange(1, 5) * (1 + .01 * rng.standard_normal(4)); fs.append(ft); as_.append(np.array([.22, .18, .13, .09])); ts.append(ring_ * np.array([.17, .12, .08, .06])); return np.concatenate(fs), np.concatenate(ts), np.concatenate(as_)


def knock(n, rng, t0, f1=196., f2=211., tc=.00055, where=.12, ring_=1., crack=1., body=1., late=0., drop=0., hz=2600.):
    """One contact between two sticks. late: the air mass moves this long after the crack; drop: how much of the ring the other stick kills in the first moments; hz: where the
    crack itself is brightest (thick wood cracks lower)."""
    o = np.zeros(n)
    for f0, g in ((f1, 1.), (f2, .85)):
        f, t60, a = stick(rng, f0, where * rng.uniform(.8, 1.25), ring_); em = 1 + 1.6 * np.exp(-(np.log2(f / 1050.) / .85) ** 2); o += ring(n, f, t60, a * g * contact(f, tc) * em, t0, rng.uniform(-.35, .35, len(f)))
    if drop: q = np.maximum(tt(n) - t0, 0); o *= 1 - drop + drop * np.exp(-q / .012)
    m = N(.05); c = noise(m, rng, *[(f * hz / 2600., g) for f, g in ((300, -18), (1200, -4), (2600, 0), (6000, -5), (15000, -20))]) * expd(m, .0021, .00012) * 3.2 * crack; put(o, c, t0)
    m = N(.4); b = np.sin(TAU * np.cumsum(86 + 70 * np.exp(-tt(m) / .012)) / SR) * expd(m, .045, .0015) * 1.3 * body; put(o, b, t0 + late); return o


@sound
def clack(rng, power=1., gap=.066, single=False, deep=0.):
    """KA-KLAK. The tips touch, the shafts follow: two beams of urushi-lacquered hardwood, each with its own voice, tuned a semitone-and-a-bit apart. The crack comes first, the weight a few
    milliseconds after it. deep: 0..1, felled logs instead of chopsticks: long hollow tones under the same crack."""
    n = N(1.5); t0 = .002; f = 184 * rng.uniform(.985, 1.015); tc = .00052 / (.6 + .5 * power); o = knock(n, rng, t0, f * 1.12, f * 1.22, tc * .8, .05, .9, .55, .35, .002, .2, 2100.) * (.78 if not single else 1.)
    hollow = lambda t, k, g: ring(n, np.array([88, 131, 178, 243, 366]) * k * (1 + .01 * rng.standard_normal(5)), [.52, .46, .38, .26, .16], np.array([.9, 1.1, 1., .7, .4]) * g * deep, t, rng.uniform(-.4, .4, 5), .0008)
    if not single:
        o += knock(n, rng, t0 + gap, f, f * 1.083, tc * .8, .16, 1.15, 1.10 * power, .66 * power, .0035, .35, 1750.) * (.9 + .25 * power); o += knock(n, rng, t0 + gap * 2.42, f, f * 1.083, tc * 1.6, .16, .8, .5, .2) * .16; o += knock(n, rng, t0 + gap * 3.2, f, f * 1.083, tc * 1.9, .2, .7, .4, .1) * .06
        if deep: o += hollow(t0 + gap, 1., 1.6)
    if deep: o += hollow(t0, 1.17, 1.3)
    o /= np.abs(o).max(); return sat(o, 2.6), t0


@sound
def spring(rng, power=1., f0=180., f1=140.):
    """He leaves; the stick he stood on lets go of him. A held beam springs back: a short dry crack where the feet were, then the whole shaft swings out, its note sagging as the bend runs out of it."""
    n = N(1.1); t0 = .002; t = np.maximum(tt(n) - t0, 0); gl = f1 / f0 + (1 - f1 / f0) * np.exp(-t / .055); f, t60, a = stick(rng, f0, .30, .85); o = np.zeros(n); on = tt(n) >= t0
    for fk, tk, ak in zip(f, t60, a * contact(f, .0011)): o += np.sin(TAU * np.cumsum(fk * gl) / SR * on + rng.uniform(-.3, .3)) * ak * np.exp(-6.908 * t / tk) * on
    o *= np.clip((tt(n) - t0) / .0006, 0, 1); o *= 1.7; o += np.sin(TAU * np.cumsum(f0 * .5 * gl) / SR * on) * expd(n, .08, .004) * on * .45
    T, A = _slips(rng, .10, lambda q: 160 - 1100 * q, .1, .1); w = np.zeros(n)                                                    # the fibres straighten: five or six cracks, each later than the last
    for q, g in zip(T, A): k = N(.0016); put(w, np.hanning(k), t0 + .008 + q, g * math.exp(-q / .05))
    cr = bank(w, np.array([420, 690, 1130, 1880, 2900]), .035, np.array([.7, 1, .9, .6, .3])); o += cr / (np.abs(cr).max() + 1e-9) * 1.5; m = N(.03); put(o, noise(m, rng, (300, -8), (1100, 0), (2600, -3), (8000, -14), (15000, -26)) * expd(m, .0022, .0001), t0, 2.0 * power); o /= np.abs(o).max(); return sat(o, 1.3), t0


def _slips(rng, dur, rate, jitter=.07, drift=.22):
    """Stick-slip event times and strengths: the longer a joint sticks, the harder it lets go. The rate wanders (drift) more than it jitters."""
    t, T, A, w = .01, [], [], 0.
    while t < dur:
        r0 = max(rate(t), 1.); w += (-w * 3. / r0 + drift * math.sqrt(6. / r0) * rng.standard_normal()); g = math.exp(w) / r0 * rng.lognormal(0, jitter) * rng.choice([1, .5, 1.9], p=[.93, .04, .03]); t += g; T.append(t); A.append(g * r0)
    return np.array(T), np.array(A) ** .8


@sound
def creak(rng, dur=1.6, s0=16., s1=58., f1=150., bright=1., shape=None):
    """Wood under load: a stick-slip pulse train squeezed through the body modes of a very large beam, modes sliding a little as the load shifts."""
    n = N(dur + .5); sh = shape or (lambda q: math.sin(math.pi * min(q, 1)) ** .7 * (.72 + .28 * math.sin(8.5 * q + 1)))
    T, A = _slips(rng, dur, lambda t: s0 * (s1 / s0) ** max(0., sh(t / dur))); x = np.zeros(n)
    for t, a in zip(T, A):
        k = N(.0011); m = N(.006); w = noise(m, rng) * expd(m, .0010, .0001) * .5; w[:k] += np.sin(np.pi * np.arange(k) / k) ** 2 * 1.6; w[k:2 * k] -= .6 * np.sin(np.pi * np.arange(k) / k) ** 2; put(x, w, t, a * rng.uniform(.75, 1.1))
    f = f1 * np.array([1, 1.62, 2.41, 3.35, 4.7, 6.2, 8.4, 11.1, 14.8, 19.5, 26.]) * (1 + .03 * rng.standard_normal(11)); q = np.array([7, 10, 14, 16, 18, 18, 17, 16, 14, 12, 10]); g = np.array([.35, .7, 1., 1., .95, .85, .65, .48, .30, .18, .10]) * np.linspace(1, bright, 11)
    e = smooth(n, (0, 0), (dur * .12, .55), (dur * .45, 1), (dur * .8, .8), (dur, .25), (dur + .25, 0)); y = bank(x * e, f, 2.2 * q / f, g * f / 400.); t = tt(n); dr = 1 + .10 * np.sin(TAU * .9 * t / dur + rng.uniform(0, 6)) + .06 * np.sin(TAU * 2.3 * t / dur)
    y = y / np.abs(y).max() + sum(1.1 * svf(x * e, f0 * dr, 9.) * gg for f0, gg in ((f1 * 3.9, 1.), (f1 * 7.1, .8), (f1 * 12.7, .45))) / 1.2; return sat(hp(y, 90, 2), 1.3), dur * .35


# ======================================================================================================================
#  air
# ======================================================================================================================
@sound
def whoosh(rng, v=34., miss=3.4, size=1., side=1, lift=0., tone=.55, hiss=.5, lead=.55, tail=.5, swing=.16):
    """A pole passing the listener at v m/s, `miss` metres away: vortex tone at 0.2 v/d off the shaft, torn air above it, and off the thin tip, 12 mm across, a narrow whistle that follows the speed of the
    swing. Everything bent by Doppler. Chopsticks come in pairs: a second stick follows the first by a few hundredths. sync = closest point."""
    vr = lambda s: math.exp(s * float(np.clip(rng.standard_normal(), -1.8, 1.8))); n = N(lead + tail); t = tt(n) - lead; sw = swing * vr(.22); skew = rng.uniform(.05, .85); S = lambda t: np.exp(-(t / (sw + (t > 0) * sw * skew)) ** 2 * .5) * .85 + .15; s = S(t); d = .060 * size * vr(.16); fc = .2 * v * s / d; ft = .2 * v / (.0085 * 1.9 ** rng.random() * max(1., size) ** .35); tilt = rng.uniform(-4.5, 3.5)
    lf = lambda c, g: 1 + g * slow(n, rng, c); tb = lf(16, .10); w = noise(n, rng, (30, -6), (120, 0), (500, -4), (2000, -10), (9000, -24)); g = [vr(.30) for _ in range(4)]
    a = svf(w, fc * tb, 3.2) * tone * 2.1 * g[0]; b = svf(noise(n, rng), fc * 3.0 * tb, 1.3) * 1.5 * g[1]; c = svf(noise(n, rng), np.clip(fc * 10, 300, 7000), .8) * .55 * hiss * 2 * s ** 2 * g[2]; e = svf(noise(n, rng), fc * 1.9 * tb, 5.) * .8 * tone * g[3]
    x = (a + b + c + e) * s ** 2.6 * np.clip(lf(24, .16), .6, 1.4); q = max(1, N(.05)); rms = lambda z: math.sqrt(np.convolve(z * z, np.ones(q) / q, 'same').max() + 1e-12); y = np.zeros(n)
    for dt, gg in ((0., 1.), (rng.uniform(.020, .055), rng.uniform(.25, .75))): s2 = S(t - dt); f = ft * s2 * (1 if not dt else rng.uniform(.86, .95)); z = noise(n, rng); y += (svf(z, f * lf(11, .035), 9.) * 3. + svf(z, f * 2.02, 9.) * .7) * s2 ** 3.4 * np.clip(lf(30, .22), .4, 1.6) * gg
    y = eq(x, (150, -tilt * .4), (900, 0), (3500, tilt), (9000, tilt)) + y * rms(x) / rms(y) * .66 * vr(.22); o = fly(y, lambda q: (side * v * (q - lead), miss + 0 * q, lift * (q - lead)), ref=miss, pan_w=.85); return fade(o, .03, .08), lead


@sound
def swish(rng, dur=.16, f=2400., side=1):
    """A thin blade cutting air: high, clean, gone."""
    n = N(dur * 3); c = dur * 1.3; t = tt(n) - c; s = np.exp(-(t / (dur * .42)) ** 2); x = svf(noise(n, rng), f * (.42 + .75 * s), 2.6) + .5 * svf(noise(n, rng), f * 2.3 * (.4 + .7 * s), 3.) + .25 * svf(noise(n, rng), f * .4 * (.4 + .7 * s), 1.5)
    y = x * s ** 1.6; p = np.clip(t / dur * side, -1, 1) * .7; return np.stack([y * np.cos((p + 1) * np.pi / 4), y * np.sin((p + 1) * np.pi / 4)], 1), c


# ======================================================================================================================
#  liquid
# ======================================================================================================================
def cloud(n, rng, k, r0, r1, pw, t, a=1., xi=(.03, .16), wide=.8, ar=1.0):
    """k bubbles with radii from a power law r^-pw on [r0, r1] m at times t. Bigger bubbles are louder (r^ar)."""
    u = rng.random(k); e = 1 - pw; r = (r0 ** e + u * (r1 ** e - r0 ** e)) ** (1 / e) if abs(e) > 1e-6 else r0 * (r1 / r0) ** u
    return bubbles(n, t, r, a * (r / 1e-3) ** ar * rng.lognormal(0, .55, k), rng.uniform(*xi, k), np.clip(rng.normal(0, wide * .55, k), -1, 1))


@sound
def splash(rng, size=1., hiss=1., slap=1., drops=1., cavity=1., dur=None):
    """size .1 = a toe, 1 = a frog, 5 = an explosion of broth. Slap, crown spray, the cavity closing, a cloud of bubbles, and the droplets coming home."""
    q = size ** .4; n = N(dur or (1.1 + 1.0 * q)); t = tt(n); o = np.zeros((n, 2)); t0 = .002
    sl = noise(n, rng, (60, -3), (150, 0), (700, -2), (2500, -7), (8000, -16), (16000, -28)) * (expd(n, .010 + .016 * q, .0004) + .25 * expd(n, .05 * q, .002)) * 1.5 * slap; put(o, sl, t0)
    f = 62 / q ** .8 + 95 / q * np.exp(-t / (.018 * q)); put(o, np.sin(TAU * np.cumsum(f) / SR) * expd(n, .040 * q, .002) * 1.1 * slap * min(1, size), t0)
    for ch in range(2):   # crown: a torn sheet, not a hiss
        w = noise(n, rng, (180, -18), (700, -7), (1800, 0), (4500, -1), (9000, -7), (15000, -17)); g = grain_env(n, 2600 * q, .0021, rng, .9) * .55 + .45 * grain_env(n, 240 * q, .008, rng, .8); e = smooth(n, (0, 0), (.010 + .012 * q, .7), (.03 + .035 * q, 1), (.10 + .12 * q, .42), (.25 + .28 * q, .10), (.6 + .55 * q, .012), (.95 + .9 * q, 0)); o[:, ch] += w * g * e * .62 * hiss
    k = int(3 + 2 * q); tc = t0 + .035 * q + rng.exponential(.05 * q, k); o += bubbles(n, tc, rng.uniform(.5, 1.0, k) * 15e-3 * q, rng.uniform(.5, 1, k) * .75 * cavity, rng.uniform(.3, .75, k), rng.normal(0, .25, k), rng.uniform(.06, .16, k) * q, .8)
    k = int(420 * size ** .75); o += cloud(n, rng, k, .45e-3, 6.5e-3 * q, 1.5, t0 + .012 + rng.gamma(1.5, .075 * q, k), .080, ar=.8)
    k = int(70 * drops * size ** .7); td = t0 + .16 * q + rng.gamma(3.2, .115 * q, k); o += cloud(n, rng, k, .5e-3, 2.4e-3, 1.4, td, .13, (.08, .25), 1.3, .6)
    for x in td[::2]: m = N(.006); put(o, noise(m, rng, (800, -10), (3500, 0), (12000, -8))[:, None] * expd(m, .0009, .0001)[:, None] * _pan(rng.normal(0, .6)), x, .10 * rng.lognormal(0, .6))
    return fade(o, 0, .12), t0


def _pan(p): p = (min(1., max(-1., p)) + 1) * math.pi / 4; return np.array([math.cos(p), math.sin(p)])


@sound
def slam(rng, power=1., size=4., kind=None):
    """Something enormous arrives in the pond, and it matters what. 'pad': two telegraph poles punch through fishcake into broth (s08). 'nest': they sink into a mountain of noodles, which gulps (s14).
    'logs': two severed lengths of hardwood fall flat, one and then the other, and only then does the water close over them (s18). Left alone, it is told from the size: up to 3 a nest, from 5.5 logs."""
    kind = kind or ('nest' if size < 3 else 'logs' if size >= 5.5 else 'pad'); sy = .002
    if kind == 'logs':
        w, _ = LIB['splash'](rng, size=size * .58, slap=.75, hiss=.85, cavity=1.2); n = len(w) + N(.06); o = np.zeros((n, 2)); f = 172 * rng.uniform(.96, 1.04); gap = rng.uniform(.042, .050)
        for t1, k, g, p in ((sy, 1.16, .80, -.30), (sy + gap, .93, 1., .28)):       # a hollow tone each, long, a fourth apart; the crack of the end grain on top
            a = knock(n, rng, t1, f * k, f * k * 1.083, .0007, .22, 1.35, .62, .8, .003, .25, 1500.); h = ring(n, np.array([.52, .71, 1., 1.38, 2.04]) * f * k * (1 + .01 * rng.standard_normal(5)), [.62, .56, .44, .30, .18], [.45, .85, 1.1, 1.0, .7], t1, rng.uniform(-.4, .4, 5), .0008); o += (a / np.abs(a).max() * 1.25 + h / np.abs(h).max() * .80)[:, None] * _pan(p) * g * 1.5 * math.sqrt(2)
        o *= .62; put(o, w, sy + gap - .004, .62 / np.sqrt(np.mean(w[:N(.12)] ** 2)) / 6.); o /= np.abs(o).max(); return fade(sat(o, 1.4), 0, .1), sy
    if kind == 'nest':
        n = N(2.0); t = tt(n); f = 58 + 84 * np.exp(-t / .026); o = np.repeat((np.sin(TAU * np.cumsum(f) / SR) * expd(n, .10, .002) * 1.25 * power)[:, None], 2, 1); k = knock(n, rng, sy, 168, 181, .0011, .1, .5, .30, .7); o += k[:, None] / np.abs(k).max() * 1.5
        m = N(.05); put(o, noise(m, rng, (120, -3), (320, 0), (1100, -3), (3000, -9), (9000, -22)) * expd(m, .0075, .0003), sy, 3.2); a, _ = LIB['flop'](rng, dur=.42, k=30); put(o, a, sy, 1.15); k = 20; T = sy + .030 + np.sort(np.minimum(rng.gamma(1.6, .085, k), .36)); r = np.sort(5.5e-3 * 3.8 ** rng.random(k))[::-1] * rng.uniform(.8, 1.25, k)          # the holes close from the big one to the small ones
        g = bubbles(n, T, r, rng.lognormal(-.25, .4, k) * .66, rng.uniform(.5, .9, k), rng.normal(0, .4, k), rng.uniform(.05, .11, k), .8); o += g * (.35 + .65 * np.clip(grain_env(n, 150, .0055, rng, .7), 0, 3))[:, None]; w, _ = LIB['splash'](rng, size=size * .35, slap=.2, hiss=.55, drops=1.); put(o, w, .030, .45); return fade(sat(o * .4, 1.1), 0, .15), sy
    w, sy = LIB['splash'](rng, size=size, slap=1.0, hiss=.85); n = len(w); t = tt(n); f = 52 + 105 * np.exp(-t / .020); b = np.sin(TAU * np.cumsum(f) / SR) * expd(n, .10, .0018) * 2.6 * power
    k = knock(n, rng, sy, 168, 181, .0008, .1, 1.05, .75, .8, hz=1900.) * 1.25; k += knock(n, rng, sy + rng.uniform(.012, .019), 188, 203, .0008, .14, .9, .5, .4, hz=1900.) * .7; pad = ring(n, [148, 233, 352, 520], [.16, .11, .08, .05], [.9, .7, .45, .25], sy) + noise(n, rng, (200, -4), (700, 0), (2400, -9), (9000, -30)) * expd(n, .012, .0005) * 1.6
    o = w * .72 + (sat(b + pad, 1.2) + k)[:, None] * math.sqrt(.5); return o, sy


@sound
def plop(rng, r=8.5e-3, depth=1., tail=1.):
    """Something slim slips under: the hole it leaves closes with a round 'bloop' that holds its note and then runs away upwards. tail: the small change that comes up after it (0: nothing)."""
    n = N(.75); t0 = .001; q = (r / 8.5e-3) ** .5; o = bubbles(n, [t0 + .028, t0 + .030, t0 + .115, t0 + .19], [r, r * .52, r * .33, r * .24], [1, .30, .16 * tail, .08 * tail], [.62, .30, .2, .25], [0, 0, .1, -.1], [.13 * q, .10 * q, .1, .1], [1., .8, 0, 0]); s = noise(n, rng, (300, -8), (1500, 0), (5000, -5), (14000, -18)) * expd(n, .006, .0003) * .22; put(o, s, t0); k = 26
    if tail: o += cloud(n, rng, k, .5e-3, 1.9e-3, 1.3, t0 + .02 + rng.gamma(1.6, .06, k), .05 * depth * tail)
    return o, t0 + .022                         # what lands on the frame is the bloop, not the touch


@sound
def drops(rng, dur=1.6, hz=16., fall=1.2, r0=.6e-3, r1=2.6e-3, pat=.25):
    """Drips falling off things after a soaking: dense, then sparse, then one last one."""
    n = N(dur + .3); o = np.zeros((n, 2)); T = events(lambda t: hz * np.exp(-t / dur * 3 * fall), dur, rng); k = len(T)
    if k: o += cloud(n, rng, k, r0, r1, 1.1, T + .004, .5, (.08, .24), 1., .5)
    for x in T: m = N(.005); put(o, noise(m, rng, (700, -10), (3000, 0), (12000, -8))[:, None] * expd(m, .0008, .0001)[:, None] * _pan(rng.normal(0, .5)), x, pat * rng.lognormal(0, .5))
    return o, .004


@sound
def pour(rng, dur=2., thick=1., shape=None):
    """Broth streaming off a curtain of noodles: a rope of liquid tearing into bubbles, never the same twice."""
    n = N(dur + .25); t = tt(n); e = smooth(n, *(shape or ((0, 0), (.18, 1), (dur * .6, .7), (dur, .25), (dur + .2, 0)))); o = np.zeros((n, 2)); T = events(lambda q: 520 * thick * np.interp(q, t[::200], e[::200]) + 1, dur, rng); k = len(T)
    o += cloud(n, rng, k, .6e-3, 5.2e-3, 1.7, T, .15 * np.interp(T, t[::200], e[::200]) ** .5, (.04, .2), .9, .75)
    for ch in range(2):
        w = noise(n, rng, (150, -14), (500, -3), (1300, 0), (3500, -6), (9000, -15), (16000, -28)); fl = 1 + .42 * slow(n, rng, 7, 1.7); o[:, ch] += w * grain_env(n, 900 * thick, .004, rng, .8) * fl * e * .22
    return o, .02


# ======================================================================================================================
#  steel
# ======================================================================================================================
def blade(rng, scale=1., T=1.5, x=.3, tc=.00013, lowcut=500.):
    """Modes of a katana held in two hands: 23 bending, 11 edgewise, 13 twist. Hands kill the lows, air kills the top; 2-7 kHz sings. -> f, t60, a"""
    k = np.arange(1, 24); f1 = 64 * (2 * k + 1) ** 2 / 9 * (1 + .018 * rng.standard_normal(23)); k2 = np.arange(1, 12); f2 = 268 * (2 * k2 + 1) ** 2 / 9 * (1 + .015 * rng.standard_normal(11)); k3 = np.arange(1, 14); f3 = 1165 * k3 * (1 + .012 * rng.standard_normal(13))
    sh = lambda k: np.abs(np.sin((k + .5) * math.pi * x + .4)) * .85 + .15; f = np.concatenate([f1, f2, f3]) * scale; a = np.concatenate([sh(k), .55 * sh(k2), .75 * np.abs(np.sin(k3 * math.pi * x)) + .08]) * rng.uniform(.5, 1.3, 47)
    t60 = T * np.where(f < 2600, (f / 2600) ** 1.1, (2600 / f) ** .55) * rng.uniform(.6, 1.35, 47); a = a * contact(f, tc) / (1 + (lowcut / f) ** 3); return f, t60, a


def sing(n, f, t60, a, rng, t0=0., beat=(.6, 3.2), att=.0002):
    """Ring every mode as a slightly split pair, so the steel shimmers instead of beeping."""
    f, t60, a = (np.asarray(q, float) for q in np.broadcast_arrays(np.atleast_1d(f), t60, a)); df = rng.uniform(*beat, len(f)); r = rng.uniform(.35, .8, len(f)); return ring(n, f, t60, a, t0, rng.uniform(-.4, .4, len(f)), att) + ring(n, f + df, t60 * .93, a * r, t0, rng.uniform(-.4, .4, len(f)), att)


def sparks(n, rng, t0, dur, rate, g=1.):
    """Hot grains: a dry, very high crackle. Stereo."""
    o = np.zeros((n, 2)); T = t0 + events(lambda t: rate * np.exp(-3 * t / dur), dur, rng)
    for t in T:
        m = N(.006); f = rng.uniform(4200, 11500); w = (noise(m, rng, (2000, -14), (6500, 0), (14000, -6)) * .8 + np.sin(TAU * f * tt(m))) * expd(m, rng.uniform(.0004, .0014), .00005); put(o, w[:, None] * _pan(rng.normal(0, .5)), t, g * min(2.2, rng.lognormal(-.4, .6)) * math.exp(-1.6 * (t - t0) / dur))
    return o


@sound
def tsuba(rng):
    """Koiguchi o kiru: the thumb breaks the collar out of the scabbard's mouth. Creak of a held breath, then a small exact click."""
    n = N(.55); t0 = .030; o = np.zeros(n); m = N(.026); put(o, svf(noise(m, rng), np.linspace(1500, 2600, m), 3.) * grain_env(m, 900, .0012, rng) * np.linspace(.2, 1, m) ** 2, .003, .10)
    for dt, g, sc in ((0, 1., 1.), (.0085, .55, 1.13)):
        o += ring(n, np.array([690, 1130, 1720]) * sc, [.030, .022, .014], np.array([.55, .5, .35]) * g, t0 + dt); o += sing(n, np.array([2840, 4170, 5630, 7350, 9800]) * sc, [.16, .20, .13, .10, .05], np.array([.30, .34, .22, .16, .10]) * g, rng, t0 + dt); m = N(.01); put(o, noise(m, rng, (800, -10), (3000, 0), (9000, -3), (15000, -14)) * expd(m, .0007, .00005), t0 + dt, 1.3 * g)
    return o, t0


@sound
def draw(rng, dur=.5, ring_=.75, exit_=1.):
    """The blade leaves the scabbard: lacquered wood whispers, the whisper climbs, the tip breaks free, the steel sings out, and his hand settles it. ring_: seconds from the moment the tip is free
    until the blade is still; the last .42 s of that is his hand closing on the note."""
    tail = .25; n = N(dur + ring_ + tail); t = tt(n); u = np.clip(t / dur, 0, 1); v = np.where(t < dur, .35 + .65 * np.sin(np.pi * np.clip(u * .82 + .06, 0, 1)) ** .8, 0) * np.clip((dur - t) / .012, 0, 1) * np.clip(t / .006, 0, 1); fc = 1300 * (4.6 ** u)
    w = noise(n, rng) * (.35 + .65 * np.clip(grain_env(n, 2400, .0016, rng, .7), 0, 3)); f, t60, a = blade(rng, 1.06, 1.9, .21, .00005, 1400); wood = svf(w, 640 + 460 * u, 1.6) * v * (1 - u) ** .8 * .9 + svf(w, 2100, 1.2) * v * (1 - u) * .25
    T, A = _slips(rng, dur, lambda q: 210 - 120 * q / dur, .14, .12); x = np.zeros(n)                      # the scabbard is a wooden box: every catch of the blade knocks on it
    for q, g in zip(T, A): m = N(.003); put(x, noise(m, rng, (200, -3), (900, 0), (4000, -8)) * expd(m, .0006, .0001), q, g)
    box = bank(x * v, np.array([265, 430, 690, 1080, 1620]), .035, np.array([.8, 1., .9, .6, .35])); box /= np.abs(box).max() + 1e-9
    sl = svf(w, fc, 1.3) * v * (.35 + .65 * u); st = bank(svf(w, fc, .9) * v * u ** .7, f, np.minimum(t60, .30 + .25 * rng.random(len(f))), a * f / 3000.); st = st / (np.abs(st).max() + 1e-9)
    long = np.isin(np.arange(len(f)), np.argsort(-a * t60 * np.exp(-(np.log2(f / 3000) / 1.0) ** 2))[:11]); g = np.where(long, 1., .28); r = sing(n, f, np.where(long, 2.7 * (3900 / np.maximum(f, 3900)) ** .5, t60 * .5), a * g, rng, dur - .004, (.5, 2.6)); r = r / np.abs(r).max()
    lo = sing(n, np.array([946, 1318, 1764]) * rng.uniform(.985, 1.015), [2.9, 2.6, 2.4], [.8, 1., .9], rng, dur - .004, (.5, 1.8), .002); r = r + lo / np.abs(lo).max() * .62                     # the weight of it: a katana is seventy centimetres of steel, not a wine glass
    e = ring_ - .42; s = np.maximum(t - dur - e, 0); hand = np.exp(-np.minimum(s / .42, 1.) ** 1.35 * 5.4) * np.clip((dur + ring_ + tail - .02 - t) / .2, 0, 1); hand *= np.exp(-np.maximum(s - .42, 0) / .05)
    wob = 1 + .22 * np.exp(-np.maximum(t - dur, 0) / .9) * np.sin(TAU * 6.1 * (t - dur)) * (t > dur); tc = noise(n, rng, (1500, -14), (4000, 0), (9000, -5)) * (t > dur - .004) * np.exp(-np.maximum(t - dur + .004, 0) / .004) * .5 * exit_; r = r * hand
    x = eq(wood * .70 + box * .52 + sl * .34 + st * .42, (100, 0), (4000, 0), (6500, -4), (9000, -6), (18000, -7)) + r * wob * 1.1 + tc; pn = np.interp(t, [0, dur, dur + .3], [-.25, .35, .15]); q = (pn + 1) * np.pi / 4; o = np.stack([x * np.cos(q), x * np.sin(q)], 1); d = N(.0091); o[d:, 0] += .16 * r[:-d]; o[N(.0067):, 1] += .16 * r[:-N(.0067)]; return fade(o, .001, .02), .002


@sound
def parry(rng, power=1., wood=.7, scrape=.5):
    """Steel meets the giant's hardwood. The log answers first, with the voice it has in every clack (184 Hz and its family), and it holds the blade: a clang that is choked within 60 ms and only
    then rings on, its modes never the same twice, the edge skating off."""
    n = N(1.9); t0 = .0015; sc = rng.uniform(.88, 1.16); x = rng.uniform(.12, .46); o = np.zeros(n); f, t60, a = blade(rng, sc, 1.15, x, .00011 / power ** .5, 420); keep = np.argsort(-a * np.exp(-(np.log2(f / rng.uniform(2300, 4200)) / 1.5) ** 2))[:9]; g = np.full(len(f), .42); g[keep] = 1.; t60 = t60 * np.where(g > .9, 1.25, .42)
    for dt, gg in ((0, 1.), (rng.uniform(.007, .013), .45), (rng.uniform(.021, .034), .22)): o += sing(n, f * rng.uniform(.998, 1.002), t60, a * g * gg * rng.uniform(.75, 1.2, len(f)), rng, t0 + dt, (1., 7.)); m = N(.014); put(o, noise(m, rng, (700, -8), (2200, 0), (6000, -3), (14000, -12)) * expd(m, .0013, .00006), t0 + dt, .9 * gg)
    q = np.maximum(tt(n) - t0, 0); o *= .36 + .64 * np.exp(-q / .017); o *= .82 / np.abs(o).max(); fw = 184 * rng.uniform(.97, 1.05); up = rng.random() < .6
    k = knock(n, rng, t0, fw, fw * 1.083, .00060 / power ** .3, rng.uniform(.10, .30), 1.1, .42, .8, .003, .25, 1700.); k += knock(n, rng, t0 + rng.uniform(.010, .018), fw * 1.12, fw * 1.22, .0007, .2, .7, .25, .3, hz=1700.) * .5; k /= np.sqrt(np.mean(k[:N(.12)] ** 2)) * 5.; o += k * wood * 2.2
    m = N(rng.uniform(.10, .19)); u = np.arange(m) / m; s = svf(noise(m, rng) * grain_env(m, 2600, .0013, rng, .8), np.geomspace(2600, 7600, m)[::1 if up else -1] * sc, 2.4) * np.sin(np.pi * u ** .6) ** 1.3; put(o, s, t0 + .016, .26 * scrape); y = np.repeat(o[:, None], 2, 1) * math.sqrt(.5) + sparks(n, rng, t0 + .002, .32, 90 * power, .060); y /= np.abs(y).max(); return fade(sat(y, 1.7), 0, .3), t0


@sound
def grind(rng, dur=1.0):
    """Blade and stick locked, and a very small creature pushing. What you hear is the push: the log slips along the steel in hard slow jerks, 15 a second, 45 by the end, its groan climbing as he wins
    ground; the blade chatters over the lacquer above it; now and then a spark."""
    n = N(dur + .55); t = tt(n); u = np.clip(t / dur, 0, 1); e = smooth(n, (0, .7), (.10, .85), (.35, .62), (.62, .9), (dur * .93, 1.1), (dur, 0), (dur + .1, 0)); T, A = _slips(rng, dur, lambda q: 95 + 120 * (q / dur) ** 1.4 + 30 * math.sin(q * 21), .12, .20); T2, A2 = _slips(rng, dur, lambda q: 15 * 3. ** (q / dur), .10, .16); x, w = np.zeros(n), np.zeros(n)
    gate = .35 + .65 * np.exp(-np.min(np.abs(t[:, None] - T2[None, :]) + 4 * np.maximum(T2[None, :] - t[:, None], 0), axis=1) / .012) if len(T2) else 1.                 # steel only chatters while the wood is moving
    for q, a in zip(T, A): m = N(.004); put(x, noise(m, rng, (300, -8), (2500, 0), (9000, -8)) * expd(m, .0006, .00005), q, a)
    for q, a in zip(T2, A2): m = N(.016); put(w, np.sin(np.pi * np.clip(np.arange(m) / N(.0014), 0, 1)) * 1.6 + noise(m, rng, (150, -4), (500, 0), (1600, -5), (5000, -20)) * expd(m, .0042, .0006) * .6, q, a * rng.uniform(.6, 1.2))
    f, t60, a = blade(rng, .97, .8, .37, .00008, 600); st = bank(x * e * gate, f, np.minimum(t60, .10), a * f / 2500.); st /= np.abs(st).max(); hs = svf(noise(n, rng) * np.clip(grain_env(n, 3200, .0011, rng, .8), 0, 4), 2600 + 1300 * u + 400 * np.sin(TAU * 3.1 * t), 1.7) * e * gate
    fw = 184 * np.array([1, 1.083, 1.72, 2.71, 3.9, 5.15, 6.9]) * (1 + .01 * rng.standard_normal(7)); gr = bank(w * e, fw, .16 / (1 + fw / 900.), np.array([.9, .8, 1, 1, .85, .6, .35]) * fw / 300.); gr /= np.abs(gr).max(); sl = sum(svf(w * e, c * (.86 + .34 * u), 7.) * g for c, g in ((430, 1.), (820, .9), (1390, .55))); sl /= np.abs(sl).max()
    r = sing(n, f, t60 * 1.1, a, rng, dur - .01); r /= np.abs(r).max(); o = st * .62 + hs * .10 + gr * .85 + sl * .75 + r * .42; o = eq(o, (100, 0), (5000, 0), (7500, -7), (10000, -9), (18000, -10)); y = np.repeat(o[:, None], 2, 1) * math.sqrt(.5); return fade(y + sum(sparks(n, rng, k * dur / 5, dur / 5, 70, .055) for k in range(5)), .001, .25), .002


@sound
def sheathe(rng, dur=1.25):
    """The long way home. Not a hiss: a hundred small catches of steel on magnolia wood, close together as the tip finds the mouth, then slower, 120 a second down to 40, each one knocking on the
    scabbard. The bright edge goes dark as the blade disappears, and the air it pushes out ahead of it sings a note that climbs because the pipe is getting shorter."""
    n = N(dur + .05); t = tt(n); u = np.clip(t / dur, 0, 1); s = np.clip(u / .84, 0, 1); v = smooth(n, (0, 0), (.03, .55), (dur * .22, 1), (dur * .55, .62), (dur * .72, .30), (dur * .80, .06), (dur * .84, 0), (dur, 0))
    T, A = _slips(rng, dur * .84, lambda q: 122 * (40 / 122.) ** (q / (dur * .84)), .16, .16); x, hx = np.zeros(n), np.zeros(n)
    for q, g in zip(T, A):
        z = min(1., q / (dur * .84)); g *= rng.lognormal(0, .28); m = N(.0045); put(x, np.sin(np.pi * np.clip(np.arange(m) / N(.0005 + .0006 * z), 0, 1)) + .5 * noise(m, rng, (300, -4), (1400, 0), (5000, -9)) * expd(m, .0009, .0001), q, g); m = N(.007); put(hx, noise(m, rng, (900, -12), (2800 - 900 * z, 0), (5600 - 2400 * z, -3), (12000, -16)) * expd(m, .0011 + .0010 * z, .0001), q, g * (1 - z) ** 1.3)
    w = noise(n, rng) * (.30 + .70 * np.clip(grain_env(n, 1100, .0018, rng, .8), 0, 4)); L = .72 * (1 - u * .9) + .02; k = np.array([412, 604, 868, 1236, 1764]) * (1 + .012 * rng.standard_normal(5)); wd = bank(x * v ** 1.1, k, [.050, .045, .038, .030, .022], np.array([.55, .9, 1., 1., .8])); wd /= np.abs(wd).max()
    drive = w * .5 * v ** 1.2 + x * v ** 1.1 * 1.2; air = sum(svf(drive, np.clip(343 / (4 * L) * h, 80, 9000), 11.) / h ** .7 for h in (1, 3, 5)); air = hp(air, 190, 1); air /= np.abs(air).max(); sl = (svf(w, 3600 * (1700 / 3600.) ** s, .9) * .7 + svf(w, 5000 * .5 ** s, 1.6) * .22 * (1 - s)) * v ** 1.3; sl /= np.abs(sl).max(); hx = hx * v; hx /= np.abs(hx).max()
    f, t60, a = blade(rng, 1.0, .5, .2, .00008, 1500); st = bank((hx + .25 * sl) * (1 - s) ** 1.2, f, np.minimum(t60, .12), a * f / 3000.); st /= np.abs(st).max() + 1e-9; m = N(.03); tip = np.zeros(n); put(tip, ring(m * 6, [1310, 2950, 4420, 6900], [.10, .10, .08, .05], [.35, .5, .36, .14]), .004, .22)
    return fade(wd * .40 + air * .26 + hx * .85 + sl * .40 + st * .16 + tip, .002, .01), .004


@sound
def click(rng, warm=1.):
    """The most satisfying sound in the film. A last 40 ms of travel, the collar seats (tock), the guard closes (tick), 9 ms apart. Dry, heavy, tiny, final."""
    n = N(.60); t0 = .052; o = np.zeros(n); m = N(.044); u = np.arange(m) / m; put(o, (svf(noise(m, rng), 1500 + 1500 * u, 2.2) + .35 * svf(noise(m, rng), 5200, 2.)) * u ** 2.2 * np.clip((1 - u) / .06, 0, 1), t0 - .0455, .17)
    # 1: brass collar into wood. A round, damped knock with real weight under it
    o += ring(n, [158, 236, 412, 760, 1210, 1720], [.085, .070, .050, .036, .026, .017], np.array([.62, .60, .62, .78, .70, .42]) * [warm, warm, warm, 1, 1, 1], t0, 0.); q = N(.008); put(o, noise(q, rng, (400, -8), (1800, 0), (5000, -6), (14000, -18)) * expd(q, .00075, .00004), t0, 1.05)
    # 2: iron guard against the scabbard's horn mouth. Bright, very short, with a hair of steel left in the air
    t1 = t0 + .0092; o += ring(n, [1010, 1560, 2290, 3180], [.030, .028, .024, .021], [.62, .72, .60, .46], t1); o += sing(n, np.array([4120, 5480, 7210, 9650]), np.array([.14, .19, .10, .05]), np.array([.17, .15, .09, .05]), rng, t1, (3., 9.)); put(o, noise(q, rng, (900, -12), (3200, 0), (8000, -2), (15000, -10)) * expd(q, .00042, .00003), t1, 1.35)
    o += ring(n, [92], [.10], [.42 * warm], t0); return sat(o * .45, 1.1), t0


@sound
def glint(rng, f0=2349., up=True, k=5, dur=1.6, steps=None):
    """Light made audible: a few high partials of a very small bell, one after another. From D the steps stay inside the score's scale (D A D G Bb Eb)."""
    n = N(dur); r = np.array(steps or (1, 1.5, 2., 8 / 3, 3.175, 4.238))[:k]; r = r if up else r[::-1]; o = np.zeros((n, 2))
    for i, q in enumerate(r):
        x = sing(n, f0 * q * np.array([1, 2.76]), dur * .8 / (1 + .35 * i) * np.array([1, .4]), .6 ** i * np.array([1, .22]), rng, .004 + .028 * i, (1.5, 5.), .0016); o += x[:, None] * _pan(-.5 + i / max(k - 1, 1))
    return fade(o, .002, .3), .004


@sound
def fork(rng, dur=4.6, f0=98., swell=2.7, strike=1., cut=None):
    """THE FORK. Four tines the size of girders: every mode is a cluster of four that never agree, so it beats; it swells as if bowed by the cold itself."""
    n = N(dur); t = tt(n); o = np.zeros((n, 2)); cant = np.array([1, 6.27, 17.55, 34.4, 56.8]); free = 1.51 * np.array([1, 2.756, 5.404, 8.933, 13.34, 18.64, 24.8, 31.9]); f = np.concatenate([f0 * cant, f0 * free]); a = np.concatenate([[.55, .8, .60, .32, .13], [.55, .62, .55, .48, .36, .27, .18, .12]])
    for i, (fk, ak) in enumerate(zip(f, a)):
        for j in range(4):
            fj = fk * (1 + (j - 1.5) * rng.uniform(.0016, .0042) + .0006 * rng.standard_normal()); on = swell * (.35 + .55 * (math.log2(fk / f0) / 6)) * rng.uniform(.75, 1.2); e = np.clip(t / on, 0, 1) ** 2.3 * np.exp(-np.maximum(t - swell, 0) / (1.5 / (1 + fk / 4000))); st = np.exp(-t / (1.9 / (1 + fk / 1500))) * (1 - np.exp(-t / .0015)) * .42 * strike * (.4 + .6 * min(1, fk / 600.))
            ph = TAU * fj * (t + .0011 / TAU * np.sin(TAU * .31 * t + i)) + rng.uniform(0, TAU); x = np.sin(ph) * (e + st) * ak * .5; o += x[:, None] * _pan((j - 1.5) * .42 + rng.normal(0, .1))
    air = svf(noise(n, rng), 5200 + 1400 * np.sin(TAU * .23 * t), 3.) * np.clip(t / swell, 0, 1) ** 3 * .035; o += np.stack([air, np.roll(air, 211)], 1); m = N(.03); put(o, noise(m, rng, (1500, -10), (4500, 0), (12000, -6)) * expd(m, .0012, .0001), .002, .5 * strike); return fade(o, .001, .35 if cut is None else cut), .002


# ======================================================================================================================
#  the hero's body
# ======================================================================================================================
@sound
def step(rng, on='porcelain', foot=0, wet=1., power=1., lift=None):
    """One tiny wet foot. Pit (slap), a chip of pitch from whatever it lands on. foot 0/1 alternates: pit, pat. lift: the sucker letting go, a small wet 'wip' (0..1). Left alone it is heard on about
    one step in four, never twice the same and never on wood: at a run a sound after every step is a pair of toy shoes."""
    n = N(.26); t0 = .001; k = (1.0, 1.10)[foot % 2] * rng.uniform(.985, 1.015); m = N(.02); o = np.zeros(n); put(o, noise(m, rng, (250, -14), (900, -3), (2600, 0), (6500, -5), (14000, -18)) * (expd(m, .0019, .00012) + .22 * expd(m, .006, .001)), t0, 1.0); o += ring(n, [470 * k, 790 * k], [.026, .018], [.50, .34], t0)
    if on == 'porcelain': o += ring(n, np.array([1890, 2740, 4020, 5510, 7420]) * k * (1 + .004 * rng.standard_normal(5)), [.120, .100, .075, .050, .032], np.array([.34, .30, .20, .12, .06]) * power, t0)
    elif on == 'wood': o += ring(n, np.array([415, 905, 1540, 2380, 3300]) * k * (1 + .008 * rng.standard_normal(5)), [.060, .044, .030, .020, .014], np.array([.75, .62, .40, .22, .12]) * power, t0)
    else: o += ring(n, np.array([210, 335]) * k, [.07, .05], [.8, .4], t0)
    g = (rng.uniform(.25, 1.) if rng.random() < .26 and on != 'wood' else 0.) if lift is None else lift
    if g > 0: at = t0 + rng.uniform(.025, .110); r = 1.0e-3 * 2.8 ** rng.random(); g *= .38 * wet; o += bubbles(n, [at, at + rng.uniform(.002, .006)], [r, r * rng.uniform(.55, .75)], [g, .38 * g], [rng.uniform(.3, .7), .5], 0, np.array([.013, .010]) * rng.uniform(.7, 1.5)).mean(1) * 1.4; put(o, noise(m, rng, (1500, -10), (4000, 0), (11000, -8)) * expd(m, .0010, .0001), at + .012, .45 * g)
    return o, t0


@sound
def skid(rng, dur=.5):
    """Wet rubbery soles skating on glaze: a squeal that sags, chattering as it grips."""
    n = N(dur + .15); t = tt(n); u = np.clip(t / dur, 0, 1); T, A = _slips(rng, dur, lambda q: 1150 - 520 * (q / dur) ** .8 + 60 * math.sin(q * 55), .015, .05); x = np.zeros(n); i = (T * SR).astype(int); i = i[i < n]; x[i] += A[:len(i)]; x = hp(x, 320, 2)
    e = smooth(n, (0, 0), (.02, 1), (dur * .5, .7), (dur * .85, .35), (dur, 0)) * (1 + .35 * np.sin(TAU * 31 * t + 2 * np.sin(TAU * 5 * t))); y = bank(x * e, np.array([1240, 2380, 3560, 5200]), .012, np.array([1, .8, .4, .15])); y /= np.abs(y).max(); h = svf(noise(n, rng) * np.clip(grain_env(n, 1500, .002, rng), 0, 4), 2600 - 1200 * u, 1.4) * e
    return y * .45 + h * .35 + cloud(n, rng, 40, .6e-3, 2e-3, 1., rng.uniform(0, dur, 40), .10 * np.ones(40)).mean(1), .004


@sound
def flap(rng, k=1, hz=9., soft=1.):
    """Silk headband tails (or a sleeve) cracking in the wind: k flaps. The cloth snaps taut first, bright and very short; then the wave runs out of it and the sound closes from the top down."""
    n = N(k / hz + .3); o = np.zeros((n, 2)); t = .01
    for i in range(k):
        m = N(.16); q = tt(m); r = 1.6 ** float(np.clip(rng.standard_normal(), -1.3, 1.3)); tau = .017 * r; at = .0012 * soft ** 2; fc = 700 + 5600 / soft * np.exp(-q / (.011 * r)); w = noise(m, rng, (90, -6), (260, 0), (900, -2), (3000, -4), (9000, -9))
        e = (1 - np.exp(-q / at)) * (np.exp(-q / tau) + .30 * np.exp(-q / (tau * 3.2)) * np.clip(.55 + .45 * np.sin(TAU * rng.uniform(48, 95) * q + rng.uniform(0, 6)), 0, 1)); y = svf(w, fc, .75, 'lp') * e; b = svf(noise(m, rng), rng.uniform(170, 310), 2.2) * (1 - np.exp(-q / .003)) * np.exp(-q / (tau * 1.2)) * 1.1; z = N(.0035); y[:z] += noise(z, rng, (500, -6), (1900, 0), (5000, -5), (11000, -20)) * np.hanning(z) * .55 / soft ** 1.5
        put(o, ((y + b) * np.clip((.16 - q) / .02, 0, 1))[:, None] * _pan(rng.normal(0, .35)), t, rng.uniform(.35, 1.)); t += rng.lognormal(0, .30) / hz
    return o, .012


@sound
def rustle(rng, dur=.7):
    """Cloth and lacquered scales as he moves: bowing, rising, setting his feet."""
    n = N(dur + .1); e = smooth(n, (0, 0), (dur * .25, 1), (dur * .5, .45), (dur * .7, .8), (dur, 0)); x = noise(n, rng, (60, -40), (150, -14), (500, -4), (1600, 0), (4000, -5), (9000, -14), (15000, -26)) * (.4 + .6 * np.clip(grain_env(n, 260, .007, rng, .8), 0, 4)) * e
    for q in events(26, dur, rng): f = rng.uniform(1500, 3600); x += ring(n, [f, f * 1.7], [.018, .012], np.array([.5, .3]) * rng.lognormal(-1.2, .6) * np.interp(q, [0, dur * .3, dur], [.4, 1, .3]), q)
    return x, dur * .2


@sound
def creep(rng, dur=1.):
    """Gripping hand, stretching leather, straining rubber: used under effort."""
    x, _ = LIB['creak'](rng, dur=dur, s0=34, s1=120, f1=310, bright=.6); return x, .02


@sound
def chips(rng, k=9, power=1., spread=1.):
    """Porcelain chips: a bright crack and a handful of shards skipping away."""
    n = N(1.2); o = np.zeros((n, 2)); m = N(.012); put(o, noise(m, rng, (900, -14), (3500, 0), (9000, -1), (16000, -8)) * expd(m, .0012, .00004), .001, 1.1 * power)
    for i in range(k):
        f = rng.uniform(2900, 7800) * np.array([1, 1.53, 2.17]) ; d = rng.uniform(.03, .10); q = .001 + (rng.exponential(.03) if i else 0); gap = rng.uniform(.035, .12); a = rng.uniform(.25, .9); p = _pan(rng.normal(0, .6 * spread)); T = [.10, .07, .04] * np.array(d / .06)
        for j in range(rng.integers(2, 6)): put(o, ring(N(.16), f * (1 + .012 * rng.standard_normal(3)), T, a * np.array([.6, .4, .25]) * rng.uniform(.6, 1.1, 3))[:, None] * p, q); q += gap; gap *= rng.uniform(.55, .8); a *= rng.uniform(.5, .75)
    return o, .001


@sound
def stab(rng, power=1.):
    """A stick punches the bowl's rim beside his heels: tip of hardwood on thick porcelain, the whole bowl answers, chips fly."""
    n = N(1.5); t0 = .002; sc = rng.uniform(.94, 1.07); f = np.array([402, 958, 1640, 2475, 3420, 4530, 5790]) * sc * (1 + .006 * rng.standard_normal(7)); b = sing(n, f, np.array([.50, .62, .55, .42, .30, .20, .13]), np.array([.55, .85, .80, .55, .38, .24, .14]) * rng.uniform(.6, 1.2, 7), rng, t0, (2., 9.)); b /= np.abs(b).max()
    k = knock(n, rng, t0, 208 * sc, 226 * sc, .00042, .06, .7, 1.2, 1.4); k /= np.abs(k).max(); o = np.repeat((k * .95 + b * .62)[:, None], 2, 1) * math.sqrt(.5); c, _ = LIB['chips'](rng, k=6); put(o, c[:n], t0, .16 * power); return sat(o, 1.2), t0


@sound
def squeeze(rng, dur=.42, f0=300., f1=620., fail=None):
    """Rubber toy dignity: a wet squeak that is squeezed upward, and the skin complaining around it. Small ones (under .1 s: feet that find no hold) are never the same length or note twice, and
    one in four slips off and only rubs. fail: force that (True) or forbid it (False)."""
    small = dur < .1; bad = (small and rng.random() < .25) if fail is None else fail
    if small: q = 2 ** float(np.clip(rng.normal(0, .22), -.4, .4)); dur *= rng.uniform(.55, 1.6); f0 *= q; f1 *= q * 2 ** float(np.clip(rng.normal(0, .20), -.4, .4))
    if bad: f1 = f0 * rng.uniform(.80, .98)
    n = N(dur + .2); t = tt(n); fr = lambda q: float(np.interp(q / dur, [0, .22, .5, .8, 1], [f0, f1, f1 * .86, f1 * 1.06, f1 * .78])); T, A = _slips(rng, dur, fr, .012 if not bad else .20, .035 if not bad else .3); x = np.zeros(n)
    for q, a in zip(T, A): k = N(.0006); put(x, np.hanning(k), q, a)
    x -= lp(x, 60, 1); e = smooth(n, (0, 0), (min(.015, dur * .15), .7), (dur * .3, 1), (dur * .75, .8), (dur, 0)) * (1 + .3 * np.sin(TAU * 27 * t)); F = 1 + .35 * np.interp(t / dur, [0, .3, 1], [0, 1, .7]); y = svf(x * e, 980 * F, 5.) + .8 * svf(x * e, 1950 * F, 7.) + .4 * svf(x * e, 3300 * F, 7.); y /= np.abs(y).max(); h = svf(noise(n, rng), 1500 * F, 1.2) * e * (.10 if not bad else .55); c, _ = LIB['creak'](rng, dur=dur, s0=60, s1=170, f1=280, bright=.5); put(y, c, 0, .22 / np.abs(c).max()); return y + h, .004


@sound
def pop(rng, f=620., g=1.):
    """Lips letting go of a noodle."""
    n = N(.12); t = tt(n); ph = TAU * np.cumsum(f * (1 + 1.5 * np.clip(t / .022, 0, 1) ** 1.3)) / SR; o = np.sin(ph) * expd(n, .0085, .0005) * 1.0 + np.sin(ph * 2.02) * expd(n, .004, .0003) * .25; m = N(.01); put(o, noise(m, rng, (500, -6), (2200, 0), (8000, -8)) * expd(m, .0010, .00008), 0, .5 * g); return o, .0005


@sound
def slurp(rng, dur=1.25, f0=620., f1=2350., joy=1.):
    """Zuzuzuzuzu-- pop! Air and broth racing past a tail of noodle: turbulence through a mouth that keeps closing, fluttering as the film tears."""
    n = N(dur + .22); t = tt(n); u = np.clip(t / dur, 0, 1); e = smooth(n, (0, 0), (.035, .85), (dur * .15, .70), (dur * .55, .85), (dur * .9, 1.05), (dur - .012, 1.1), (dur, 0))
    w1 = lambda c, g: g * slow(n, rng, c, 2.5); fr = 27 + 13 * u + 3.5 * np.sin(TAU * 1.9 * t); ph = TAU * np.cumsum(fr * (1 + w1(7, .10))) / SR; fl = np.clip(.5 + .5 * np.sin(ph + .8 * np.sin(ph)), 0, 1) ** 1.5; fl = .22 + .78 * fl * (1 + w1(30, .15))
    gl = f0 * (f1 / f0) ** (u ** 1.35) * (1 + .035 * np.sin(ph + 1.2) + .05 * np.sin(TAU * 3.1 * t) * joy * (1 - u)); a = noise(n, rng, (200, -6), (800, 0), (3000, -2), (8000, -9), (15000, -20)); g = np.clip(grain_env(n, 1500, .0024, rng, .8), 0, 5)
    x = svf(a * (.45 + .55 * g), gl, 6.5) * 2.6 + svf(a * g, gl * 2.42, 5.) * 1.15 + svf(a, gl * 4.3, 2.5) * .42 + svf(a * g, 520 + 260 * u, 2.) * .55 * (1 - .6 * u); x *= fl * e; T = events(lambda q: 95 + 60 * q / dur, dur, rng); k = len(T); c = cloud(n, rng, k, .7e-3, 3.4e-3, 1.2, T, .085 * joy, (.15, .5), .5, .6)
    o = np.repeat(x[:, None], 2, 1) * math.sqrt(.5) + c * e[:, None]; tw = N(.035); q = np.arange(tw) / tw; put(o, svf(noise(tw, rng), 2600 * (2.4 ** q), 3.) * np.sin(np.pi * q ** .6), dur - .035, .9); y, _ = LIB['pop'](rng, f=720.); put(o, y, dur, 1.7); return o, .004


@sound
def thp(rng):
    """The noodle's last centimetre."""
    n = N(.2); m = N(.055); u = np.arange(m) / m; o = np.zeros(n); put(o, svf(noise(m, rng), 1300 * 3.2 ** u, 3.) * u ** 1.4 * np.clip((1 - u) / .05, 0, 1), .001, 1.2); y, _ = LIB['pop'](rng, f=880.); put(o, y, .055, .85); return o, .050


@sound
def gulp(rng, f=235.):
    """Down it goes. The throat shuts (gk), a slug of broth is pushed past it, the larynx drops back (duk) and lets one bubble go. There is no note in it: wet flesh, loose pulses and a little noise
    in a tube that first narrows and then opens."""
    n = N(.42); t0 = .003; t = tt(n); o = np.zeros(n); fr = f * np.exp(np.interp(t - t0, [0, .055, .080, .120, .185, .23], np.log([1.62, .86, .80, .98, 1.75, 1.5]))) * (1 + .05 * slow(n, rng, 22.)); T, A = _slips(rng, .20, lambda q: 118 - 420 * abs(q - .07), .16, .25); x = np.zeros(n)
    for q, a in zip(T, A): m = N(.006); put(x, np.hanning(N(.0032)), t0 + q, a * .9); put(x, noise(m, rng, (120, 0), (500, -2), (1800, -9), (6000, -26)) * expd(m, .0018, .0004), t0 + q, a * .45)
    x -= lp(x, 70, 1); w = noise(n, rng, (100, -4), (300, 0), (900, -4), (2600, -14), (8000, -34)) * np.clip(grain_env(n, 420, .004, rng, .8), 0, 4); e = smooth(n, (0, 0), (t0, .5), (t0 + .020, 1.), (t0 + .058, .32), (t0 + .078, .30), (t0 + .115, 1.), (t0 + .150, .75), (t0 + .185, .06), (t0 + .21, 0), (n / SR, 0)); s = (x * 1.6 + w * .50) * e
    y = svf(s, fr, np.clip(fr / 215., .9, 2.4)) + .42 * svf(s, fr * 2.55, np.clip(fr * 2.55 / 330., 1., 4.)) + .16 * svf(s, 1650., 3.); y /= np.abs(y).max(); o += y * .80; m = N(.02)
    put(o, noise(m, rng, (300, -6), (1300, 0), (4000, -10), (12000, -26)) * expd(m, .003, .0003), t0, .30); put(o, noise(m, rng, (300, -4), (1300, 0), (4500, -8), (12000, -24)) * expd(m, .0024, .0003), t0 + .178, .30); o += ring(n, [112, 173, 268], [.060, .045, .030], [.40, .34, .22], t0 + .180, 0., .003)
    r = rng.uniform(3.6e-3, 4.8e-3); o += bubbles(n, [t0 + .188, t0 + .217], [r, r * .62], [.26, .15], [.4, .5], 0, [.034, .02], [.7, 0.]).mean(1) * 1.4; return o, t0


@sound
def slither(rng, dur=1.8, shape=None):
    """A mountain of wet noodles hauled out of broth: suction, slipping, smacking, slapping back on itself."""
    n = N(dur + .2); t = tt(n); e = smooth(n, *(shape or ((0, 0), (min(.12, dur * .15), .8), (min(.35, dur * .35), 1), (dur * .6, .7), (dur, .15), (dur + .15, 0)))); lump = np.zeros(n)
    for q in events(17, dur, rng): m = N(rng.uniform(.04, .13)); put(lump, np.hanning(m) ** .8, q, rng.lognormal(-.1, .5))
    lump = .16 + np.clip(lump, 0, 2.3); o = np.zeros((n, 2)); drift = 1 + .30 * slow(n, rng, 6)
    for ch in range(2): a = noise(n, rng) * np.clip(grain_env(n, 1100, .0026, rng, .9), 0, 5); o[:, ch] += (svf(a, 640 * drift, 2.6) * 1.1 + svf(a, 1500 * drift, 2.4) * .9 + svf(a, 3400 * drift, 1.6) * .35) * lump * e
    T = events(lambda q: 70 * np.interp(q, t[::200], e[::200]) + 1, dur, rng); k = len(T); r = rng.lognormal(math.log(2.7e-3), .45, k); o += bubbles(n, T, r, .28 * (r / 2.7e-3) ** .8 * rng.lognormal(0, .5, k), rng.uniform(.4, 1.1, k), rng.normal(0, .45, k), rng.uniform(.008, .03, k)); return o, .03


@sound
def heave(rng, dur=1.9):
    """The nest tears free: one enormous reluctant suck, then slither and stream."""
    n = N(dur + .6); t = tt(n); o = np.zeros((n, 2)); m = N(.42); u = np.arange(m) / m; w = svf(noise(m, rng) * np.clip(grain_env(m, 700, .004, rng), 0, 4), 210 * 5.2 ** u, 3.2) * np.sin(np.pi * u ** .7) ** 1.2; put(o, w, 0, 4.6); put(o, svf(noise(m, rng), 90 * 2.6 ** u, 4.) * np.sin(np.pi * u ** .8), 0, 3.0); k = 9; o += bubbles(n, rng.uniform(.02, .36, k), rng.uniform(7e-3, 19e-3, k), rng.uniform(.4, .9, k) * 1.5, rng.uniform(.6, 1.2, k), rng.normal(0, .3, k), rng.uniform(.05, .12, k))
    a, _ = LIB['slither'](rng, dur=dur - .15); put(o, a, .12, 1.0); b, _ = LIB['pour'](rng, dur=dur - .1, thick=1.6); put(o, b, .16, 2.1); return o, .02


# ======================================================================================================================
#  paper, ink, small rituals
# ======================================================================================================================
@sound
def brush(rng, strokes=((0, .42, 1.),), wet=.6):
    """Goat hair and ink on washi, on a wooden board. A stroke is (start s, duration s, pressure): it lands softly, full of ink, dark and dense; it drags through the paper's teeth; as the ink goes it turns
    bright and falls apart into its single hairs. Instead of the number it may carry the hand's own path, ((pressure, speed, ink left, pan), ...) at even steps in time: faster is louder and brighter,
    heavier is fuller. Under the hairs the sheet and the board hum along: that low, soft body is what makes it paper and not sand."""
    d = max(a + b for a, b, _ in strokes); n = N(d + .15); o = np.zeros((n, 2)); fib = noise(n, rng, (60, -26), (200, -8), (700, -2), (1600, 0), (2600, -1), (5200, -5), (10000, -11), (16000, -22)); skin = noise(n, rng, (60, -20), (160, -3), (330, 0), (700, -4), (1500, -12), (5000, -40))
    for t1, dur, pr in strokes:
        m = N(dur); u = np.arange(m) / m; i = N(t1); w = fib[i:i + m]; b = skin[i:i + m]
        if isinstance(pr, tuple): P, V, K, pn = (np.interp(u, np.linspace(0, 1, len(pr)), c) for c in np.array(pr, float).T); q = N(min(.008, dur / 6)); g = np.interp(np.arange(m), [0, q, m - 2 * q, m], [0, 1, 1, 0]); A = P ** .75 * np.clip(V, 0, 2.2) ** .85 * g; B = P * np.clip(V, 0, 1.6) ** .6 * g; hit = .30 * P[:N(.03)].max()
        else: V = np.sin(np.pi * u ** .72) ** .75 * (1 + .25 * np.sin(TAU * rng.uniform(1.2, 2.2) * u + rng.uniform(0, 6))); A = V ** 1.4 * pr; B = V ** 1.1 * pr; K, pn = 1.05 - .70 * u ** 1.3, np.zeros(m); hit = .35 * pr
        dry = np.clip((.62 - K) / .45, 0, 1); G = lambda r, tau, sp: np.clip(grain_env(m, r, tau, rng, sp), 0, 4); br = (1 - dry) * G(1900, .0014, .8) + dry * G(330, .0016, 1.2); v = np.clip(V, 0, 2.2)
        w = w * (.35 + .65 * br); x = svf(w, 880 + 430 * v ** .8 + 420 * dry, 1.35) * A * 1.25 + svf(w, 3300, .9) * A * (.10 + .26 * dry ** 1.5) + svf(w, 8600, .7) * A * (.45 + 1.05 * dry); b = b * (.45 + .55 * lp(br, 90, 1)) * B * (1 - .45 * dry)       # the same bristles, felt from below
        y = sum(svf(b, f, q_) * g_ for f, q_, g_ in ((205, 3., .85), (318, 3.5, 1.), (468, 3.5, .7))) * .42 + .60 * svf(w, 860 + 60 * v, 2.5) * B * (1 - .5 * dry); x = x * 1.05 + y; x = svf(x, 5200 + 9000 * dry + 1200 * v, .55, 'lp')
        q = min(m, N(.024)); x[:q] += noise(q, rng, (120, 0), (400, -2), (1500, -10), (3000, -20)) * expd(q, .006, .0012) * hit * 1.3; x *= np.sin(.5 * np.pi * np.clip((m - np.arange(m)) / N(min(.018, dur / 4)), 0, 1)) ** 2; put(o, np.stack([x * np.cos((pn + 1) * np.pi / 4), x * np.sin((pn + 1) * np.pi / 4)], 1), t1)
    k = int(14 * wet * len(strokes)); st = np.array([(a, b) for a, b, _ in strokes])[rng.integers(0, len(strokes), k)] if k else None; b = cloud(n, rng, k, .6e-3, 1.7e-3, 1., st[:, 0] + .006 + st[:, 1] * .8 * rng.beta(1.1, 2.6, k), .018) if k else 0; return o + (b.mean(1)[:, None] * .7 if k else 0), max(.001, strokes[0][0])


@sound
def stamp(rng):
    """The seal: soft stone through paper into wood. Ton. Then the sticky peel of cinnabar as it lifts."""
    n = N(.75); t0 = .002; t = tt(n); f = 88 + 60 * np.exp(-t / .012); o = np.sin(TAU * np.cumsum(f) / SR) * expd(n, .036, .0012) * .9 + ring(n, [196, 318, 520, 830], [.10, .08, .05, .03], [.75, .60, .42, .24], t0); m = N(.03); put(o, noise(m, rng, (200, -3), (800, 0), (2600, -6), (9000, -22)) * expd(m, .0045, .0003), t0, .75)
    q = N(.09); u = np.arange(q) / q; put(o, svf(noise(q, rng) * np.clip(grain_env(q, 700, .002, rng), 0, 4), 900 * 3. ** u, 2.) * u ** 2, .33, .22); return o, t0


@sound
def heart(rng, f=52., second=.17, knock=1.5):
    """A very small heart, very close. knock: the ribs around it, so that it still beats on a loudspeaker with no bass."""
    n = N(.7); t = tt(n); o = np.zeros(n)
    for t1, g, k in ((.004, 1., 1.), (second, .62, 1.22)):
        m = N(.4); q = tt(m); ph = TAU * np.cumsum(f * k * (1 + .9 * np.exp(-q / .018))) / SR; put(o, (np.sin(ph) + .30 * np.sin(2 * ph) + .12 * np.sin(3 * ph)) * expd(m, .055, .006), t1, g); put(o, noise(m, rng, (60, 0), (160, -4), (500, -26), (2000, -60)) * expd(m, .03, .006), t1, .3 * g)
        put(o, (np.sin(TAU * 232 * k * q) + .55 * np.sin(TAU * 371 * k * q + .6) + .5 * noise(m, rng, (120, -20), (240, 0), (420, -4), (900, -20), (2500, -50))) * expd(m, .020, .004), t1, .5 * knock * g)
    return o, .004


# ======================================================================================================================
#  the hero's voice
# ======================================================================================================================
VOWEL = {'e': (480, 1880, 2600, 3500, 4500), 'E': (560, 1750, 2550, 3500, 4500), 'o': (470, 850, 2450, 3350, 4500), 'O': (560, 900, 2450, 3350, 4500), 'A': (570, 1050, 2450, 3400, 4500), 'Q': (440, 1030, 2450, 3350, 4500), 'a': (740, 1220, 2500, 3500, 4500), 'u': (350, 1150, 2300, 3300, 4400), 'r': (360, 1500, 1950, 3200, 4400), 'k': (300, 2250, 2700, 3600, 4500), 'm': (260, 1100, 2100, 3200, 4300)}


@njit(cache=True, fastmath=True)
def _tract(x, F, B):
    """Cascade of time-varying resonators (Klatt), unit gain at DC. F, B: (formants, n)."""
    n = len(x); y = x.copy()
    for k in range(F.shape[0]):
        y1 = 0.; y2 = 0.
        for i in range(n):
            r = math.exp(-math.pi * B[k, i] / 48000.); c = -r * r; b = 2 * r * math.cos(2 * math.pi * min(F[k, i], 22000.) / 48000.); v = (1 - b - c) * y[i] + b * y1 + c * y2; y2 = y1; y1 = v; y[i] = v
    return y


@njit(cache=True, fastmath=True)
def _glottis(n4, f0, oq, sub, depth, jit, shim, loose, seed):
    """Derivative glottal flow at 4x rate. The pulses come in bunches, one strong and the next ones weaker and a little early: that bunching is the croak.
    sub: pulses in a bunch, on average; depth: how far the weak ones drop; loose 0..1: how freely both wander from one bunch to the next (0 is a clock, no animal is)."""
    np.random.seed(seed); y = np.zeros(n4); i = 0; m = 0; M = 1; D = 0.; G = 1.; fs = 192000.
    while i < n4 - 8:
        if m == 0: M = max(1, int(sub[i] + loose * (np.random.random() * 3. - 1.5) + .5)); D = min(.97, max(0., depth[i] * (1. + loose * .30 * np.random.randn()))); G = math.exp(loose * .16 * np.random.randn())
        T = fs / f0[i] * (1. + jit * np.random.randn()); w = 1. if m == 0 else 1. - D * (.55 + .45 * m / max(1., M - 1.)); T *= 1. + .05 * D * (1. if m == 0 else -1. / max(1., M - 1.)); w *= G * (1. + shim * np.random.randn()); Te = min(oq[i] * T, .0026 * fs)
        for j in range(int(Te)):
            if i + j >= n4: break
            u = j / Te; y[i + j] += w * (2 * u - 3 * u * u) if u < .97 else w * (2 * u - 3 * u * u) * (1 - u) / .03
        i += max(8, int(T)); m = (m + 1) % M
    return y


def speak(dur, f0, amp, path, rng, size=1.72, breath=.12, croak=.55, sub=4, oq=.60, tilt=4600., bursts=(), jit=.018, shim=.07, bw=1., sac=.5, loose=1., drift=.03, bw1=95., colour=(.13, .30, .28), sweet=1., low=130., chest=0.):
    """The frog. dur s; f0, amp: [(t, value)...]; path: [(t, vowel)...] formant targets; size scales the tract down from a man's to a frog's (a number or [(t, size)...]);
    croak 0..1 with sub = pulses per croak; bursts: [(t, gain, hz)] plosive releases.
    One animal, one throat: under every vowel the vocal sac sings the same three notes (chest .42, 1.62 and 2.9 kHz, the two upper ones where a Japanese tree frog has them); colour = their
    levels. sac: the sac answering the mouth. drift: no formant ever stands still. sweet: how much of the hiss of front vowels is traded for warmth. chest: every pulse also moves a ribcage
    (a level or a track): nothing at his size, a great deal when he is a giant."""
    n = N(dur); t = tt(n); g = smooth(n, *amp); fz = np.exp(np.interp(t, *zip(*[(a, math.log(b)) for a, b in f0]))); fz *= 1 + .012 * slow(n, rng, 8); track = lambda v: np.broadcast_to(np.interp(t, *zip(*v)) if isinstance(v, (list, tuple)) else v, n)
    ck, br, sz = track(croak), track(breath), track(size); up = lambda v: np.repeat(np.asarray(v, float), 4)
    s4 = _glottis(4 * n, up(fz), up(track(oq)), up(track(sub)), up(ck), jit, shim, loose, int(rng.integers(1 << 30))); src = sg.resample_poly(s4, 1, 4)[:n]; src = lp(src, tilt, 1); op = lp(np.clip(-src, 0, None), 400, 1); op /= op.max() + 1e-9
    nz = noise(n, rng, (300, -10), (1500, -2), (5000, 0), (12000, -8)) * (.35 + .65 * op); x = (src * (1 - .5 * br) + nz * br * .30) * g; xs = np.zeros(n)
    for tb, gb, fb in bursts: m = N(.040); w = noise(m, rng); put(xs, (svf(w, fb, 2.6) * 1.5 + svf(w, fb * 1.9, 2.) * .35 + svf(w, 900, 2.) * .25) * (expd(m, .0020, .0001) * 1.5 + expd(m, .012, .004) * .5), tb, gb)
    K = np.array([VOWEL[v] for _, v in path], float); T = np.array([a for a, _ in path]); F = np.stack([np.exp(PchipInterpolator(T, np.log(K[:, k]))(np.clip(t, T[0], T[-1]))) * sz * (1 + drift * slow(n, rng, 9.)) for k in range(5)] + [sz * 5500., sz * 6500.]); F[0] *= 1 + .10 * ck * op
    B = np.stack([np.full(n, b) for b in (bw1, 120, 190, 280, 380, 520, 700)]) * 1.72 ** .5 * track(bw) * (1 + .5 * br); y = _tract(x, F, B); y = np.diff(y, prepend=0.); k = sz / 1.72
    c = [svf(x * g_, f * k ** p * (1 + .04 * slow(n, rng, 7.)), q) for f, q, p, g_ in ((420., 1.6, 2.4, k ** -3.), (1620., 4.5, 1., 1.), (2900., 5.5, 1., 1.))]; y = y / (np.abs(y).max() + 1e-9); c = [lp(np.diff(q, prepend=0.), 4300, 3) for q in c]; c = sum(q / (np.abs(q).max() + 1e-12) * a for q, a in zip(c, colour)); y = y + c
    if sweet: fr = np.interp(t, T, [v in 'eEk' for _, v in path]) * sweet; y = y * (1 - fr) + eq(y, (150, 2), (420, 4), (850, -1), (1400, 0), (2600, 0), (3600, -3), (5000, -5), (12000, -8)) * fr
    y /= np.abs(y).max() + 1e-9; y += xs * .36 / (np.abs(xs).max() + 1e-9) * max([b[1] for b in bursts], default=0)
    if sac: b = svf(y, 1080 * k * (1 + .12 * np.interp(t, [0, dur], [1, -1])), 3.5) + .5 * svf(y, 560 * k, 3.); y = y + sac * b
    if np.max(chest): f = sg.lfilter([1.], [1., -.994], src * g); f = svf(f, 128 * k / .63, 2.4); y = y + f / (np.abs(f).max() + 1e-9) * track(chest)
    return hp(y, low, 2)


@sound
def kero(rng, mood='proud'):
    """KE-RO. Two syllables, one opinion. Moods: proud (s07), winded (s13), content, final (s21). No two takes are the same: tempo, pitch and the weight of the second syllable are played."""
    j = lambda s=.020: 1 + s * np.clip(rng.standard_normal(), -1.5, 1.5); w, ro = j(.035), j(.10); speak = lambda d, f0, amp, path, *a, **k: globals()['speak'](d * w, *[[(q * w, v) for q, v in L] for L in (f0, [(q, v * (ro if q > .19 else 1.)) for q, v in amp], path)], *a, **k)
    if mood == 'proud':       # chin up, clipped, falls like a full stop
        f = 246 * j(); x = speak(.44, [(0, f * .94), (.05, f * 1.05), (.10, f), (.135, f * .84), (.19, f * .90), (.27, f * .74), (.34, f * .55), (.44, f * .45)], [(0, 0), (.020, 0), (.032, .9), (.075, 1), (.110, .80), (.128, .16), (.143, .18), (.160, 1.22), (.215, 1.15), (.275, .70), (.325, .12), (.35, 0), (.44, 0)], [(0, 'k'), (.022, 'k'), (.045, 'E'), (.075, 'e'), (.105, 'e'), (.133, 'r'), (.165, 'O'), (.23, 'o'), (.34, 'u'), (.44, 'u')], rng, croak=[(0, .75), (.05, .5), (.12, .55), (.20, .55), (.30, .9), (.44, .9)], bursts=[(.002, 1., 3900.)], breath=.10)
    elif mood == 'winded':    # all the air is somewhere else
        f = 262 * j(); x = speak(.62, [(0, f * 1.08), (.10, f), (.17, f * .86), (.30, f * .78), (.42, f * .60), (.62, f * .5)], [(0, 0), (.030, .10), (.060, .55), (.11, .60), (.150, .32), (.172, .10), (.190, .12), (.215, .95), (.27, .80), (.34, .50), (.42, .18), (.50, .02), (.55, 0), (.62, 0)], [(0, 'k'), (.035, 'k'), (.075, 'E'), (.145, 'e'), (.180, 'r'), (.225, 'O'), (.36, 'o'), (.62, 'u')], rng, croak=[(0, .5), (.1, .45), (.2, .75), (.4, .95), (.62, .95)], bursts=[(.004, .55, 3500.)], breath=[(0, .9), (.06, .45), (.17, .4), (.21, .15), (.32, .25), (.42, .6), (.62, 1.)], jit=.03, shim=.14, tilt=2300, sac=.35)
    elif mood == 'content':   # fed
        f = 218 * j(); x = speak(.78, [(0, f), (.08, f * 1.10), (.16, f * .98), (.24, f * 1.06), (.40, f * .95), (.60, f * .72), (.78, f * .6)], [(0, 0), (.022, 0), (.045, .65), (.10, .8), (.150, .6), (.172, .18), (.190, .2), (.215, .8), (.32, .85), (.48, .5), (.62, .16), (.70, 0), (.78, 0)], [(0, 'k'), (.025, 'k'), (.06, 'e'), (.14, 'e'), (.178, 'r'), (.22, 'o'), (.55, 'o'), (.78, 'u')], rng, croak=[(0, .4), (.2, .35), (.45, .6), (.78, .95)], bursts=[(.002, .6, 3600.)], breath=.2, tilt=3200)
    else:                     # final: closer, lower, slower. The last word.
        f = 190 * j(); x = speak(.70, [(0, f * .96), (.045, f * 1.06), (.10, f), (.138, f * .85), (.24, f * .90), (.33, f * .76), (.42, f * .50), (.50, f * .26), (.58, f * .15), (.70, f * .11)], [(0, 0), (.018, 0), (.030, .85), (.068, 1), (.110, .78), (.130, .10), (.150, 0), (.205, 0), (.220, .16), (.238, 1.15), (.30, 1.1), (.38, .80), (.46, .60), (.54, .46), (.62, .25), (.66, 0), (.70, 0)], [(0, 'k'), (.020, 'k'), (.048, 'e'), (.106, 'e'), (.134, 'r'), (.215, 'r'), (.245, 'o'), (.34, 'o'), (.70, 'u')], rng, croak=[(0, .8), (.05, .5), (.125, .55), (.25, .45), (.36, .75), (.44, .3), (.70, .1)], bursts=[(.002, .9, 3700.)], breath=.10, tilt=4000)
    return x, .002


@sound
def cry(rng, dur=1.15, f0=300., top=1.62, grit=.85, hold=False, freeze=None):
    """The war cry: the same two syllables at the top of a very small pair of lungs, so hard that the voice breaks up. hold: the second one climbs to f0 * top, in tune, and stays there.
    freeze: seconds after which time stops under him (s12). Not a tape grinding down: his throat keeps its shape while its pulses come slower and slower, 500 a second, 60, 20, until the
    cry is a row of single enormous croaks, and he grows as it happens."""
    d = dur; f = f0 * (1 + (0 if hold else .02) * rng.standard_normal()); P = [(0, f * .9), (.05, f * 1.1), (.13 * d, f * 1.22), (.30 * d, f * 1.38), (.36 * d, f * 1.22), (.45 * d, f * 1.45)]; A = [(0, 0), (.018, 0), (.032, .8), (.10, 1), (.29 * d, .95), (.33 * d, .30), (.355 * d, .32), (.40 * d, 1.05), (.66 * d, 1.15)]
    P += [(q, f * top * (1 + .010 * math.sin(TAU * 5.6 * (q - .52 * d)) * min(1., (q - .52 * d) / .25))) for q in np.arange(.52 * d, .94 * d, .012)] + [(d, f * top * .9), (d + .1, f * top * .8)] if hold else [(.66 * d, f * top), (.86 * d, f * top * .93), (d, f * .8), (d + .1, f * .7)]
    A += ([(.94 * d, 1.2)] if hold else [(.86 * d, .85), (.97 * d, .15)]) + [(d, 0), (d + .1, 0)]; V = [(0, 'k'), (.022, 'k'), (.055, 'e'), (.28 * d, 'e'), (.34 * d, 'r'), (.41 * d, 'a'), (.54 * d, 'a'), (.68 * d, 'A'), (.84 * d, 'Q'), (d, 'Q')]; C = [(0, .8), (.10, grit), (d, grit)]; size = 1.72; D = d + .1; bw = 1.
    if freeze:
        D = freeze + 3.4; u = np.arange(0, D + .02, .01); r = .10 + .90 / (1 + np.exp((u - freeze - .15) / .070)); r = r * np.interp(u, [0, freeze + .5, freeze + 3.4], [1, 1, .22]); q = np.minimum(np.cumsum(r) * .01 - r[0] * .01, .84 * d); back = lambda t: float(np.interp(t, q[np.concatenate([[True], np.diff(q) > 0])], u[np.concatenate([[True], np.diff(q) > 0])]))      # q: how far his own time has come
        P = [(a, b * c) for a, b, c in zip(u, np.interp(q, *zip(*P)), r)]; A = [(a, b * c) for a, b, c in zip(u, np.interp(q, *zip(*A)), r ** -.45 * np.interp(u, [0, freeze, freeze + .4, freeze + 1.2, freeze + 2.4, freeze + 3.2], [1, 1, .80, .42, .13, 0]))][::4] + [(D, 0.)]; V = [(back(a), v) for a, v in V if a < q[-1]] + [(D, 'A')]; C = [(back(a), c) for a, c in C if a < q[-1]] + [(D, .8)]; size = [(a, 1.72 * b ** .20) for a, b in zip(u, r)]; bw = [(a, b ** .5) for a, b in zip(u, r)]
    x = speak(D, P, A, V, rng, size=size, croak=C, sub=4, bursts=[(.002, 1.1, 4000.)], breath=.25, tilt=4600, jit=.03, shim=.15, oq=.55, bw=bw, bw1=185., drift=.045, low=60. if freeze else 130., chest=[(0, 0), (freeze + .10, 0), (freeze + .45, .50), (freeze + 1.4, .24), (freeze + 3.2, .05)] if freeze else 0.)
    t = tt(len(x)); return sat(x * (1 + (.08 if hold else .14) * np.sin(TAU * 6.4 * t) * np.clip(t / d - .4, 0, 1) * 2 * (t < (freeze or 99))), .75), .002


@sound
def sigh(rng, dur=.95):
    """Haaa... A bowl of ramen's worth of peace."""
    x = speak(dur, [(0, 250), (.12, 268), (.35, 232), (.65, 186), (dur, 160)], [(0, 0), (.05, .10), (.16, .55), (.34, .50), (.55, .26), (.78, .07), (dur - .05, 0), (dur, 0)], [(0, 'E'), (.15, 'a'), (.45, 'a'), (.75, 'O'), (dur, 'u')], rng, croak=[(0, .1), (.5, .25), (.8, .8), (dur, .9)], breath=[(0, 1.), (.12, .55), (.4, .55), (.7, .9), (dur, 1.)], tilt=1500, sub=3, sac=.4, colour=(.26, .20, .07)); return eq(x, (300, 1.5), (900, 0), (2600, 0), (4200, -3), (8000, -9), (16000, -16)), .05


@sound
def effort(rng, dur=.24, f0=255., kind='hup'):
    """Small grunts: 'hup' for a jump, 'ngh' for strain, 'oof' for a hit."""
    P = {'hup': ([(0, f0), (.4 * dur, f0 * 1.32), (dur, f0 * .9)], [(0, 'E'), (.5 * dur, 'a'), (dur, 'u')], .35), 'ngh': ([(0, f0 * .9), (.5 * dur, f0 * 1.05), (dur, f0 * .8)], [(0, 'm'), (.3 * dur, 'u'), (dur, 'm')], .15), 'oof': ([(0, f0 * 1.25), (.3 * dur, f0), (dur, f0 * .62)], [(0, 'O'), (.5 * dur, 'u'), (dur, 'm')], .4)}[kind]
    return speak(dur + .05, P[0] + [(dur + .05, P[0][-1][1])], [(0, 0), (.02, .8), (.35 * dur, 1), (.8 * dur, .3), (dur, 0), (dur + .05, 0)], P[1] + [(dur + .05, P[1][-1][1])], rng, croak=.6, breath=P[2], tilt=2600, jit=.02), .01


@sound
def breath(rng, dur=.5, out=True, size=1.72, voice=None):
    """A nostril's worth of air. Short ones are a body at work: no two the same length or strength, and some of the outgoing ones let a trace of voice slip (voice: 0..1, None = now and then)."""
    j = lambda s: float(np.clip(rng.standard_normal(), -1.6, 1.6)) * s; g = 1.
    if dur < .3: dur *= 2 ** j(.38); size *= 1 + j(.05); g = db(j(2.2)); voice = (rng.uniform(.4, 1.) if out and rng.random() < .4 else 0.) if voice is None else voice
    n = N(dur + .05); t = tt(n); u = np.clip(t / dur, 0, 1); e = np.sin(np.pi * u ** ((.6 if out else 1.3) * 2 ** j(.25))) ** 1.6; w = noise(n, rng, (200, -14), (900, -3), (2500, 0), (7000, -7), (14000, -20)); f = (1250 - 350 * u) if out else (900 + 700 * u); x = (svf(w, f * size / 1.3, 2.4) + .6 * svf(w, f * 2.6 * size / 1.3, 3.)) * e
    if voice: y = speak(dur, [(0, 262 * (1 + j(.06))), (dur, 205)], [(0, 0), (.25 * dur, 1), (.6 * dur, .4), (dur, 0)], [(0, 'E'), (dur, 'u')], rng, croak=.8, breath=.5, tilt=1800); put(x, y / np.sqrt(np.mean(y ** 2)) * np.sqrt(np.mean(x ** 2)), 0, .55 * voice)
    return x * g, .01


@sound
def lid(rng):
    """An eyelid the size of a cinema screen snaps open: a wet peel, a tick, a held note of light."""
    n = N(.5); t0 = .006; o = np.zeros(n); m = N(.05); u = np.arange(m) / m; put(o, svf(noise(m, rng) * np.clip(grain_env(m, 1300, .0016, rng), 0, 4), 1500 * 2.6 ** u, 2.8) * np.sin(np.pi * u ** .45) ** 1.3, t0 - .004, .8); o += bubbles(n, [t0, t0 + .012, t0 + .026], [2.1e-3, 1.4e-3, 1.0e-3], [.7, .45, .25], [.7, .6, .5], 0, [.016, .012, .010]).mean(1) * 1.4
    m = N(.014); put(o, noise(m, rng, (900, -8), (3200, 0), (10000, -5)) * expd(m, .0011, .0001), t0, 1.0); f = 78 + 70 * np.exp(-tt(n) / .012); o = o * 1.5 + np.sin(TAU * np.cumsum(f) / SR) * expd(n, .035, .002) * .45; return o, t0


@sound
def blink(rng, gap=.115):
    """In a silence this complete you can hear him blink. Shut (a soft wet tick), open (a brighter one)."""
    n = N(.30); o = np.zeros(n)
    for t0, r, g, f in ((.004, 1.25e-3, .8, 2100), (.004 + gap, .92e-3, 1., 3000)):
        m = N(.014); u = np.arange(m) / m; put(o, svf(noise(m, rng) * np.clip(grain_env(m, 1500, .0012, rng), 0, 4), f * (1 + .5 * u), 2.2) * np.sin(np.pi * u ** .6), t0 - .003, .30 * g); o += bubbles(n, [t0 + .001, t0 + .009], [r, r * .7], [.62 * g, .3 * g], [.5, .4], 0, [.016, .012]).mean(1) * 1.4
    return o, .004


@sound
def pat(rng):
    """Two small wet palms meeting: itadakimasu."""
    n = N(.22); t0 = .001; m = N(.03); o = np.zeros(n); put(o, noise(m, rng, (200, -8), (700, 0), (1900, -2), (5000, -10), (12000, -26)) * expd(m, .0042, .0004), t0, 1.); o += ring(n, [330, 610], [.030, .018], [.55, .35], t0); o += bubbles(n, [t0 + .055, t0 + .062], [1.5e-3, 1.1e-3], [.16, .10], [.4, .5], 0, [.02, .02]).mean(1); return o, t0


@sound
def lap(rng, size=1.):
    """A ring of water arriving: one soft lick at the edge of the pad."""
    n = N(.9); t = tt(n); o = np.zeros((n, 2)); e = smooth(n, (0, 0), (.09, 1), (.24, .45), (.5, .1), (.8, 0))
    for ch in range(2): o[:, ch] = svf(noise(n, rng, (90, -8), (260, 0), (900, -8), (4000, -26)) * np.clip(grain_env(n, 240, .012, rng, .7), 0, 3), 330 * size ** -.4 * (1 + .5 * np.sin(np.pi * np.clip(t / .5, 0, 1))), 1.8) * e
    k = 9; return o * .8 + cloud(n, rng, k, 1.3e-3, 4.2e-3, .8, rng.uniform(.04, .42, k), .22, (.2, .6), .6, .5), .05


@sound
def grab(rng):
    """Small wet fingers close on a cord-wrapped hilt: five soft contacts, a squeeze, the steel answering through his palm."""
    n = N(1.2); t0 = .004; o = np.zeros(n)
    for i, d in enumerate((0, .009, .016, .026, .041)): m = N(.03); put(o, noise(m, rng, (120, -3), (420, 0), (1500, -6), (5000, -18)) * expd(m, .005, .0004), t0 + d, (1., .7, .6, .5, .4)[i])
    o += ring(n, [142, 255, 430], [.12, .08, .05], [.8, .5, .3], t0); f, t60, a = blade(rng, .8, 1.3, .3, .0004, 300); r = sing(n, f, t60, a, rng, t0 + .02); o += r / np.abs(r).max() * .32; c, _ = LIB['creak'](rng, dur=.32, s0=30, s1=90, f1=260, bright=.5); put(o, c, .05, .30 / np.abs(c).max()); return o, t0


# ======================================================================================================================
#  cinema: things no microphone ever heard
# ======================================================================================================================
@sound
def suck(rng, dur=.5, f=5200.):
    """Time inhales: everything rushes backwards into the next cut. sync = the end."""
    n = N(dur); u = np.arange(n) / n; e = np.exp(5.2 * (u - 1)) * np.clip((1 - u) / .006, 0, 1); x = svf(noise(n, rng, (100, -6), (900, 0), (6000, -3), (14000, -12)), 240 * (f / 240) ** u ** 1.3, 1.1) + .5 * np.sin(TAU * np.cumsum(42 + 90 * u ** 3) / SR) + .25 * svf(noise(n, rng), 900 * 4 ** u, 5.); y = svf(noise(n, rng), 240 * (f / 240) ** u ** 1.3, 1.1)
    return np.stack([x * e, (x * .55 + y * .75) * e], 1), dur


@sound
def boom(rng, f0=104., f1=39., dur=1.3, grit=1.3):
    """The bottom falling out."""
    n = N(dur); t = tt(n); f = f1 + (f0 - f1) * np.exp(-t / (.10 * dur)); x = np.sin(TAU * np.cumsum(f) / SR) * expd(n, .24 * dur, .003); x += noise(n, rng, (30, 0), (90, -4), (300, -20), (1200, -50)) * expd(n, .16 * dur, .004) * .35; return fade(sat(x * 1.3, 1.6 * grit), .001, .2), .003


@sound
def slowblade(rng, dur=1.9):
    """Bullet time: the edge scraping round both sticks at a twentieth of real speed. A bowed, glassy, revolving scream."""
    n = N(dur + 1.6); t = tt(n); u = np.clip(t / dur, 0, 1); f, t60, a = blade(rng, .52, 2.6, .27, .00012, 300); e = smooth(n, (0, 0), (.02, .9), (.12, .6), (dur * .45, 1), (dur * .9, .7), (dur, .3), (dur + .8, .02), (dur + 1.6, 0)); w = noise(n, rng) * np.clip(grain_env(n, 420, .005, rng, .7), 0, 4)
    st = bank(svf(w, 1500 + 1600 * np.sin(np.pi * u), .9) * e, f, np.minimum(t60, .5), a * f / 2000.); st /= np.abs(st).max(); r = sing(n, f, t60 * 1.2, a, rng, .004, (.3, 1.8), .014); r /= np.abs(r).max(); T, A = _slips(rng, dur, lambda q: 21 + 12 * math.sin(math.pi * q / dur), .05, .15); w2 = np.zeros(n)
    for q, g in zip(T, A): k = N(.002); put(w2, np.sin(np.pi * np.arange(k) / k), q, g)
    wd = bank(w2 * e, np.array([118, 196, 322, 540, 830]), .09, np.array([.7, 1., .9, .5, .3])); wd /= np.abs(wd).max(); x = st * .55 + r * .60 + wd * .30; p = np.sin(TAU * (t / dur * .8) - .6) * .75; o = np.stack([x * np.cos((p + 1) * np.pi / 4), x * np.sin((p + 1) * np.pi / 4)], 1); return fade(o, .001, .5), .004


@sound
def glass(rng, dur=2.2, hz=11., lo=2100., hi=7600.):
    """Droplets hanging in stopped time, touching: very small, very far-apart glass."""
    n = N(dur + .8); o = np.zeros((n, 2)); sc = np.array([0, 2, 5, 7, 9, 12, 14, 17, 19, 21, 24])
    for q in events(hz, dur, rng): f = lo * 2 ** (rng.choice(sc) / 12) * rng.uniform(.996, 1.004); f = min(f, hi); put(o, ring(N(.7), [f, f * 2.71, f * 5.1], [.55, .22, .09], np.array([.5, .16, .06]) * rng.lognormal(0, .5), att=.0006)[:, None] * _pan(rng.normal(0, .6)), q)
    return o, .002


@sound
def wood_slide(rng, dur=.66):
    """Two halves of a cut beam discover the diagonal: a whisper of end grain that gathers into a run."""
    n = N(dur + .1); t = tt(n); u = np.clip(t / dur, 0, 1); e = smooth(n, (0, 0), (.03, .30), (dur * .5, .55), (dur * .92, 1.), (dur, 0)); T, A = _slips(rng, dur, lambda q: 55 + 420 * (q / dur) ** 1.7, .10, .12); x = np.zeros(n)
    for q, a in zip(T, A): m = N(.003); put(x, noise(m, rng) * expd(m, .0006, .0001), q, a)
    y = bank(x * e, np.array([142, 233, 377, 590, 905, 1390, 2150]), np.array([.10, .09, .07, .05, .035, .025, .016]), np.array([.7, .9, 1., .9, .7, .5, .3])); y /= np.abs(y).max(); h = svf(noise(n, rng) * np.clip(grain_env(n, 2200, .0016, rng), 0, 4), 900 + 2300 * u ** 1.5, 1.1) * e; return y * .75 + h * .42, .004


@sound
def clatter(rng, k=9, gap=.135, f1=205., counter=1.):
    """Severed poles on a wooden counter: tonk, tonk, tok-tok-tokotokotoko, and the roll."""
    n = N(1.9); o = np.zeros((n, 2)); t0 = .002; q = t0; a = 1.; sc = [rng.uniform(.93, 1.02), rng.uniform(1.05, 1.16)]
    for i in range(k):
        w = i % 2; x = knock(N(.6), rng, 0, f1 * sc[w] * rng.uniform(.985, 1.015), f1 * sc[w] * 1.31, .0006, rng.uniform(.05, .4), .7, .9, 1.) ; b = ring(N(.6), [104, 171, 262, 398], [.16, .13, .10, .07], np.array([.9, .8, .5, .3]) * counter * 1.6, 0); put(o, (x + b)[:, None] * _pan((-.25, .30)[w] + rng.normal(0, .08)), q, a); q += gap * rng.uniform(.8, 1.25); gap *= .80 if i > 1 else .95; a *= rng.uniform(.62, .86)
    m = N(.5); r = np.zeros(m)
    for z in np.cumsum(.030 * (1 + .04 * np.arange(12))): put(r, knock(N(.08), rng, 0, f1 * 1.1, f1 * 1.5, .0009, .3, .4, .35, .2), z, .16)
    put(o, r * np.linspace(1, 0, m), min(q, 1.2), a * 1.8 + .12); return fade(o, 0, .1), t0


@sound
def flop(rng, dur=.9, k=26):
    """Wet noodles, by the kilo, landing: slap on slap on slap."""
    n = N(dur + .4); o = np.zeros((n, 2)); T = np.sort(np.concatenate([[.002, .006, .012], .002 + rng.gamma(1.3, dur * .16, k)]))
    for i, q in enumerate(T): m = N(.09); w = noise(m, rng, (90, -4), (260, 0), (900, -3), (2600, -8), (8000, -20)) * (expd(m, rng.uniform(.006, .016), .0006)) + np.sin(TAU * rng.uniform(120, 240) * tt(m)) * expd(m, .018, .001) * .9; put(o, w[:, None] * _pan(rng.normal(0, .5)), q, (1.2 if i < 3 else rng.lognormal(-.5, .4) * math.exp(-1.6 * q / dur)))
    a, _ = LIB['slither'](rng, dur=dur); put(o, a, .02, .5); return o, .002


@sound
def eruption(rng, size=7.):
    """The pond throws him back, and nothing in it sounds like something falling in. First it breathes in: a fifth of a second of broth drawn upward under him, a gulp that climbs. Then the surface tears
    from below: no slap, a heave of pressure and a sheet ripping open toward the light. The column roars, and from .4 s on the rain comes down, every drop with its own small slap, for two seconds."""
    pre = .20; n = N(4.0); t = tt(n) - pre; o = np.zeros((n, 2)); q = (size / 7.) ** .4; m = N(pre); u = np.arange(m) / m; hold = np.clip((.90 - u) / .16, 0, 1) ** 1.5 + .06 * np.clip((1 - u) / .05, 0, 1); on = t >= 0; tp = np.maximum(t, 0)
    for ch in range(2): o[:m, ch] += svf(noise(m, rng) * np.clip(grain_env(m, 800, .003, rng, .8), 0, 4), 150 * 9. ** u ** 1.2, 2.4) * u ** 1.8 * hold * .95
    s = np.sin(TAU * np.cumsum(58 * 4.2 ** u ** 1.4) / SR) * u ** 1.6 * hold * .55; o[:m] += s[:, None]; k = 11; o += bubbles(n, pre * np.sort(rng.beta(1.8, 1.2, k)) * .62, np.linspace(17e-3, 6e-3, k) * rng.uniform(.8, 1.2, k), np.linspace(.35, .9, k), rng.uniform(.6, 1.1, k), rng.normal(0, .3, k), rng.uniform(.030, .055, k), .8)
    g, _ = LIB['boom'](rng, 96, 35, 1.4); put(o, g, pre, 1.25 / np.abs(g).max()); up = 62 * 3.6 ** np.clip(tp / .13, 0, 1); o += (np.sin(TAU * np.cumsum(up * on) / SR) * on * np.exp(-tp / .055) * np.clip(tp / .003, 0, 1) * .85)[:, None]          # the heave: down in the floor, up in the water
    for ch in range(2):
        o[:, ch] += svf(noise(n, rng), 620 * 7. ** np.clip(tp / .045, 0, 1), .9) * on * np.clip(tp / .0012, 0, 1) * np.exp(-tp / .018) * 1.7; rip = noise(n, rng) * np.clip(grain_env(n, 900, .0035, rng, 1.), 0, 6); fc = 420 * 11. ** np.clip(tp / .11, 0, 1) ** .8; o[:, ch] += svf(rip, fc, 1.1) * on * np.clip(tp / .0015, 0, 1) * (np.exp(-tp / .06) * 1.5 + .35 * np.exp(-tp / .22)) * 1.15
        o[:, ch] += noise(n, rng, (90, -8), (300, -2), (900, 0), (3000, -4), (8000, -12), (15000, -24)) * np.clip(grain_env(n, 1300, .004, rng, .9), 0, 5) * np.interp(t, [0, .035, .14, .34, .62, 1.0, 1.7], [0, .7, 1, .55, .20, .06, 0]) * .52
    k = 9; o += bubbles(n, pre + .05 + rng.exponential(.09, k), rng.uniform(8e-3, 24e-3, k) * q, rng.uniform(.4, .9, k), rng.uniform(.4, .8, k), rng.normal(0, .3, k), rng.uniform(.07, .17, k), .8); k = int(520 * q); o += cloud(n, rng, k, .5e-3, 6e-3, 1.4, pre + .05 + rng.gamma(1.7, .13, k), .10, ar=.8)
    # the rain: this is how the ear knows it went up
    k = int(420 * q); T = pre + .34 + np.sort(np.concatenate([rng.gamma(2.6, .20, int(k * .75)), rng.uniform(.1, 2.6, k - int(k * .75))])); T = T[T < 3.5]; k = len(T); A = rng.lognormal(-.2, .75, k) * np.interp(T - pre, [.3, .55, 1.4, 2.4, 3.4], [.4, 1, .8, .30, .08]); P = np.clip(rng.normal(0, .65, k), -1, 1); r = .55e-3 * 7. ** rng.random(k) ** 1.6; o += bubbles(n, T + .004, r, .34 * A * (r / 1e-3) ** .6, rng.uniform(.05, .3, k), P)
    for x, a, p in zip(T, A, P): m = N(.012); c = rng.uniform(.6, 1.7); put(o, (noise(m, rng, (300 * c, -9), (1300 * c, 0), (4200 * c, -5), (11000, -18)) * expd(m, rng.uniform(.0010, .0032), .0002))[:, None] * _pan(p), x, .40 * a)
    for x in pre + .42 + np.sort(rng.gamma(2.4, .24, 13)): m = N(.10); w = noise(m, rng, (110, -3), (300, 0), (1100, -3), (3500, -11), (9000, -24)) * expd(m, rng.uniform(.006, .014), .0005) + np.sin(TAU * rng.uniform(110, 230) * tt(m)) * expd(m, .020, .001) * .8; put(o, w[:, None] * _pan(rng.normal(0, .5)), x, rng.uniform(.35, .95) * math.exp(-max(0, x - pre - .9) / .8))
    return fade(o, .01, .3), pre


# ======================================================================================================================
#  beds: continuous stereo textures (dur seconds, unit loudness, seamless statistics). foley.py rides their faders.
# ======================================================================================================================
def _patter(n, rng, rate, bank_, sigma, spread, base_pan=0., gust=None):
    """Poisson impacts convolved with a bank of short impulse responses, each variant at its own place in the stereo field."""
    o = np.zeros((n, 2)); m = len(bank_); T = events(rate / m * 1., n / SR, rng)
    for h in bank_:
        x = np.zeros(n); T = events((lambda t: rate / m * np.interp(t, *gust)) if gust else rate / m, n / SR, rng); i = np.minimum((T * SR).astype(int), n - 1); x[i] += np.minimum(rng.lognormal(-.5 * sigma ** 2, sigma, len(T)), 2.6); o += sg.oaconvolve(x, h)[:n, None] * _pan(np.clip(base_pan + rng.normal(0, spread), -1, 1))
    return o


def _gust(dur, rng, period=6., depth=.35):
    k = int(dur / period * 2) + 4; g = np.linspace(-period, dur + period, k); return g, np.clip(1 + depth * rng.standard_normal(k), .35, 1.9)


@sound
def rain_glass(rng, dur=8.):
    """Rain on the shop window: fine ticks with a hint of pane, and the rivulets running down."""
    n = N(dur); B = []
    for _ in range(16): m = N(.09); f = rng.uniform(1700, 6800); h = noise(m, rng, (500, -14), (2500, 0), (9000, -5)) * expd(m, rng.uniform(.0005, .0014), .00008) * .8 + ring(m, [f, f * 1.7], [.012, .007], [.55, .3]) + ring(m, [rng.uniform(150, 280), rng.uniform(330, 640)], [.060, .035], [.035, .045]); B.append(h)
    g = _gust(dur, rng); o = np.tanh(_patter(n, rng, 85., B, .75, .55, 0., g) * .8); T = events(150, dur, rng); o += cloud(n, rng, len(T), .45e-3, 1.7e-3, 1.4, T, .05, (.05, .22), 1.2, .4); return hp(o, 90, 2), 0.


@sound
def rain_roof(rng, dur=8.):
    """The same rain on a tin-and-cedar roof two metres up: a warm, dull, dense patter."""
    n = N(dur); B = []
    for _ in range(14): m = N(.16); f = rng.uniform(210, 720); h = ring(m, [f, f * 1.83, f * 2.9], [.070, .045, .028], [.55, .35, .2]) + lp(noise(m, rng) * expd(m, .0028, .0003), 1800, 1) * .8; B.append(h)
    return hp(lp(_patter(n, rng, 330., B, .85, .6, 0., _gust(dur, rng)), 2600, 1), 110, 2), 0.


@sound
def rain_wash(rng, dur=8.):
    """All the rain in the city behind a pane of glass."""
    n = N(dur); t = tt(n); g = _gust(dur, rng, 4.5, .20); e = PchipInterpolator(*g)(t); a = [noise(n, rng, (60, -26), (200, -12), (600, -4), (1500, 0), (3500, -4), (7000, -12), (13000, -26)) for _ in range(3)]; return np.stack([a[0] + .55 * a[2], a[1] + .55 * a[2]], 1) * e[:, None], 0.


@sound
def traffic(rng, dur=8., cars=.16):
    """Tokyo turning over in its sleep: a low bed and, now and then, tyres on wet asphalt."""
    n = N(dur); t = tt(n); a = [noise(n, rng, (24, -14), (45, 0), (90, -2), (220, -12), (600, -28), (2000, -50)) for _ in range(3)]; o = np.stack([a[0] + .8 * a[2], a[1] + .8 * a[2]], 1) * .8
    for q in np.concatenate([[rng.uniform(1., 4.)], events(cars, dur, rng)]):
        w = rng.uniform(1.1, 2.0); s = rng.choice([-1, 1]); u = (t - q) / w; e = np.exp(-.5 * u * u); x = svf(noise(n, rng, (150, -10), (500, -2), (1100, 0), (2600, -7), (6000, -22)), 760 * (1 - .16 * np.tanh(u * 1.6)), .7) * e; pn = np.tanh(u * .9) * s * .8; o += np.stack([x * np.cos((pn + 1) * np.pi / 4), x * np.sin((pn + 1) * np.pi / 4)], 1) * rng.uniform(.6, 1.1)
    return o, 0.


@sound
def simmer(rng, dur=8., near=1.):
    """Tonkotsu at a whisper of a boil: fizz along the rim, fat bubbles from the deep, steam."""
    n = N(dur); T = events(46 * near, dur, rng); o = cloud(n, rng, len(T), .7e-3, 2.4e-3, 1.0, T, .20, (.1, .4), 1.1, .5); T = events(7.5, dur, rng); o += cloud(n, rng, len(T), 2.4e-3, 4.6e-3, .8, T, .34, (.3, .7), .8, .35)
    for q in events(1.5 * near, dur, rng): x, _ = LIB['blup'](rng, r=rng.uniform(5e-3, 9.5e-3)); put(o, x[:, None] * _pan(rng.normal(0, .4)), q, rng.uniform(.5, 1.1))
    a = [noise(n, rng, (110, -18), (260, -3), (520, 0), (1000, -9), (2600, -15), (6000, -14), (12000, -20)) for _ in range(2)]; lump = 1 + .4 * slow(n, rng, 4); return o + np.stack(a, 1) * lump[:, None] * .055, 0.


@sound
def surf(rng, dur=8., crests=((1.7, 1.), (4.6, 1.2))):
    """Dawn on an ocean that is not an ocean. Each swell gathers low, breaks bright, and leaves a sheet of fizz that is, if you listen, soup."""
    n = N(dur); t = tt(n); o = np.zeros((n, 2)); far = [noise(n, rng, (40, -10), (90, -2), (300, 0), (900, -7), (3000, -18), (9000, -34)) for _ in range(3)]; o += np.stack([far[0] + .7 * far[2], far[1] + .7 * far[2]], 1) * .055
    for q, g in crests:
        for ch in range(2):
            d = t - q - (ch - .5) * .16; e = np.where(d < 0, np.exp(d / .62), np.exp(-d / .95)); br = np.where(d < 0, np.exp(d / .30), np.exp(-d / .60)); fz = np.where(d < 0, 0, (1 - np.exp(-np.maximum(d, 0) / .25)) * np.exp(-np.maximum(d, 0) / 1.35)); w = noise(n, rng)
            o[:, ch] += g * (svf(w, 210 + 260 * br, .8, 'lp') * e * 2.6 + svf(noise(n, rng) * np.clip(grain_env(n, 1500, .003, rng, .8), 0, 4), 700 + 2300 * br, .75) * br * .62 + hp(noise(n, rng) * np.clip(grain_env(n, 500, .0016, rng, 1.), 0, 6), 2600, 1) * fz * .11)
        T = q + rng.gamma(2., .65, 260); o += cloud(n, rng, 260, .6e-3, 2.6e-3, 1.2, T, .045 * g, (.05, .2), 1.1, .5)
    return o, 0.


@sound
def under(rng, dur=8., plumes=.8):
    """Below the surface: pressure in the ears, broth moving like slow weather, strings of bubbles climbing past."""
    n = N(dur); a = [noise(n, rng, (22, -8), (40, 0), (80, -3), (180, -14), (420, -28), (1200, -52)) for _ in range(3)]; lump = 1 + .45 * slow(n, rng, .8, 1.8); o = np.stack([a[0] + .6 * a[2], a[1] + .6 * a[2]], 1) * lump[:, None] * .62
    for q in np.concatenate([[.05], events(plumes, dur, rng)]):
        k = rng.integers(7, 26); T = q + np.cumsum(rng.exponential(.052, k)) * np.linspace(.6, 1.7, k); r = np.exp(np.linspace(math.log(rng.uniform(6e-3, 13e-3)), math.log(2.4e-3), k) + rng.normal(0, .28, k)); p = rng.normal(0, .5); o += bubbles(n, T, r, .62 * (r / 6e-3) ** .55 * rng.lognormal(0, .4, k), rng.uniform(.10, .42, k), np.clip(p + rng.normal(0, .12, k), -1, 1), rng.uniform(.04, .12, k))
    return lp(o, 1900, 1), 0.


@sound
def neon(rng, dur=8., hz=50.):
    """A tired sign across the street. 100 Hz and its teeth, stuttering."""
    n = N(dur); t = tt(n); k = np.arange(1, 26); x = np.zeros(n)
    for i in k: x += np.sin(TAU * 2 * hz * i * t + rng.uniform(0, 6)) / i ** 1.05 * (1 + .5 * (i in (3, 5, 9)))
    fl = np.ones(n)
    for q in events(.55, dur, rng):
        for d in np.cumsum(rng.uniform(.02, .09, rng.integers(2, 6))): i = N(q + d); fl[i:i + N(rng.uniform(.012, .05))] *= .12
    return svf(x, 1500, .6, 'lp') * lp(fl, 160, 1) + svf(noise(n, rng), 3800, 2.) * .05 * lp(fl, 160, 1), 0.


@sound
def room(rng, dur=8.):
    """Four metres of cedar, a hood fan two rooms away, nobody talking."""
    n = N(dur); t = tt(n); a = [noise(n, rng, (30, -12), (70, 0), (160, -3), (420, -10), (1200, -22), (4000, -38), (12000, -56)) for _ in range(3)]; h = sum(np.sin(TAU * f * t * (1 + 1e-5 * f) + i) * g for i, (f, g) in enumerate(((49.4, .5), (98.8, .42), (148.2, .16), (197.6, .10), (287., .05)))); return np.stack([a[0] + .8 * a[2] + h * .5, a[1] + .8 * a[2] + h * .5], 1), 0.


@sound
def wind(rng, dur=8., f=420., gusty=.5):
    """High air over a very small climber."""
    n = N(dur); c = lambda s, w: slow(n, rng, s) * w; g = np.clip(1 + c(.7, gusty * .75), .35, 2.2); o = np.zeros((n, 2))
    for ch in range(2): w = noise(n, rng); m = np.clip(g * (1 + c(2.6, .07)), .3, 2.4); o[:, ch] = svf(w, f * m, 1.5) * m + .60 * svf(noise(n, rng), f * 2.4 * m, 4.) * m ** 1.3 + .13 * svf(noise(n, rng), f * 7 * m, .8) * m ** 1.6
    return o, 0.


@sound
def hiss(rng, dur=2., shape=None):
    """Steam rolling off something hot."""
    n = N(dur); e = smooth(n, *(shape or ((0, 0), (dur * .25, 1), (dur * .6, .6), (dur, 0)))); o = np.stack([noise(n, rng, (300, -20), (1200, -8), (4000, 0), (9000, -3), (16000, -16)) for _ in range(2)], 1); return o * (e * (1 + .25 * slow(n, rng, 5, 1.6)))[:, None], .01


# ======================================================================================================================
_ST = ((0, .42, 1.), (.55, .25, .8))
SHOW = {'drip': [{}, dict(r=1.7e-3)], 'blup': [{}], 'thump': [dict(near=.2), dict(near=1.), dict(near=.35), dict(near=.35)], 'thunder': [{}, {}, dict(dist=4200., length=2100.)], 'creak': [{}, dict(dur=2.6, s0=11, s1=40, f1=112), dict(dur=.6, s0=30, s1=110, f1=210)],
        'clack': [{}, dict(power=1.5), dict(single=True), dict(power=1.5), dict(single=True, deep=1.)], 'spring': [{}, {}],
        'whoosh': [{}, dict(v=60, miss=2.4, size=.6, side=-1), dict(v=22, miss=5., size=1.5), dict(v=52., miss=2.6, size=2.4, tone=.9, hiss=.22, lead=.36, swing=.15), dict(v=60., miss=2., size=.95, tone=.35, hiss=1.1, lead=.42, swing=.10), dict(v=44., miss=2.4, size=.55, hiss=.6, lead=.10, tail=.4, swing=.045)],
        'swish': [{}], 'slam': [{}, dict(size=4.2), dict(size=2.6), dict(size=2.6), dict(size=6.), dict(size=6.)], 'splash': [dict(size=.15), dict(size=1.), dict(size=5.)], 'eruption': [{}, {}], 'plop': [{}, dict(r=11e-3, tail=0.)], 'drops': [{}], 'pour': [{}], 'heave': [{}], 'slither': [{}], 'flop': [{}],
        'tsuba': [{}], 'draw': [{}, {}], 'parry': [{}, {}, {}, dict(power=1.5, scrape=0., wood=1.1)], 'grind': [{}, {}], 'slowblade': [{}], 'sheathe': [{}, {}], 'click': [{}], 'glint': [{}], 'fork': [{}], 'flap': [dict(k=5), dict(k=5), dict(k=3, hz=6., soft=2.4)], 'rustle': [{}],
        'step': [dict(foot=0), dict(foot=1), dict(on='wood'), dict(lift=1.)], 'skid': [{}], 'chips': [{}], 'stab': [{}, {}], 'squeeze': [{}, dict(dur=.07, f0=520., f1=840.), dict(dur=.07, f0=610., f1=980.)], 'pop': [{}],
        'slurp': [{}], 'thp': [{}], 'gulp': [{}, {}, dict(f=290.)], 'kero': [dict(mood='proud'), dict(mood='winded'), dict(mood='content'), dict(mood='final'), dict(mood='proud'), dict(mood='winded'), dict(mood='final')],
        'cry': [{}, {}, dict(dur=1.35, f0=318., freeze=.79), dict(dur=1.70, f0=319., top=1.841, hold=True)], 'sigh': [{}], 'effort': [{}, dict(kind='ngh', dur=.5), dict(kind='oof')], 'breath': [{}, dict(dur=.16), dict(dur=.16)], 'heart': [{}], 'lid': [{}], 'brush': [dict(strokes=_ST), dict(strokes=_ST)], 'stamp': [{}],
        'suck': [{}], 'boom': [{}], 'glass': [{}], 'blink': [{}], 'pat': [{}], 'lap': [{}], 'grab': [{}], 'wood_slide': [{}], 'clatter': [{}], 'hiss': [{}], 'rain_glass': [{}], 'rain_roof': [{}], 'rain_wash': [{}], 'traffic': [{}], 'simmer': [{}], 'surf': [{}], 'under': [{}], 'neon': [{}], 'room': [{}], 'wind': [{}]}


def _job(a):
    name, seed, kw, tag = a; x, sync = make(name, seed, **kw); write(os.path.join(OUT, tag + '.wav'), x); s = stats(x); return tag, sync, s, picture(x, tag, sync, w=640, h=330)


def main():
    from multiprocessing import get_context
    a = sys.argv[1:]; extra = int(a.pop(a.index('--seeds') + 1)) if '--seeds' in a else 0; big = '--png' in a; names = [q for q in a if not q.startswith('--')] or list(SHOW); jobs = []
    for nm in names:
        V = SHOW.get(nm, [{}])
        for i, kw in enumerate(V * (1 if not extra else 1)): jobs.append((nm, i, kw, f'{nm}_{i}'))
        for i in range(len(V), extra): jobs.append((nm, i, V[0], f'{nm}_{i}'))
    with get_context('spawn').Pool(4) as P: R = P.map(_job, jobs, chunksize=2)
    idx = {t: dict(sync=round(sy, 5), **{k: round(float(v), 3) for k, v in s.items()}) for t, sy, s, _ in R}; J = os.path.join(OUT, 'index.json'); old = json.load(open(J)) if os.path.exists(J) else {}; json.dump({**old, **idx}, open(J, 'w'), indent=1)
    for t, sy, s, _ in R: print(f"{t:16s} {s['dur']:6.2f}s  peak {s['peak']:+6.1f}  centroid {s['centroid']:6.0f} Hz  attack {s['attack_ms']:6.1f} ms  -20 dB in {s['t20_ms']:6.0f} ms")
    if big: [im.save(os.path.join(OUT, t + '.png')) for t, _, _, im in R]
    P = [sheet([im for *_, im in R[i:i + 18]], os.path.join(OUT, f'sheet_{i // 18:02d}.png' if len(names) > 6 else 'sheet_pick.png'), 3) for i in range(0, len(R), 18)]; print(len(R), 'sounds ->', OUT, *map(os.path.basename, P))


if __name__ == '__main__': main()
