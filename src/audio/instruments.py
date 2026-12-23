#!/usr/bin/env python3
"""KAERU score, part 1: the orchestra. Every instrument is computed from a physical idea: no samples, no wavetables from outside.

    drums, bells, bars, gongs    modal synthesis: measured / theoretical mode ratios, contact-time spectra, tension-modulated pitch, beating doublets
    koto, pizzicato              exact modal string (pluck position, two polarisations, stiffness, oshide bends) into a modal wooden body; nail, knock of the log,
                                 and for every bend the palm landing behind the bridge
    shamisen, biwa               finite-difference stiff string colliding with the neck (sawari), bachi striking the skin
    shakuhachi                   additive bore tone + turbulence blown through a pitch-tracking waveguide, scoops, yuri, muraiki
    strings, brass, choir        bandlimited oscillators whose spectra come from bow, lip (weak-shock steepening) and glottis (LF) models, one per player; every desk of
                                 strings has a body of its own, and the brass opens a moment after it speaks
    hall                         image-source early reflections + frequency-dependent diffuse tail, true stereo

    .venv/bin/python src/audio/instruments.py koto shaku ...     audition: one WAV + one analysis PNG each in build/audio/score/audition/
Velocity is colour as much as level: a harder stroke is sharper, nearer the bridge or the rim, with more nail and more skin in it.
The curves BODY and BELL and the colour of velocity were fitted to measurements of the sampled instruments that come with GarageBand (how loud each partial is); no recorded sound is used anywhere.
Everything is deterministic: every function takes a seed. 48 kHz, float64. Mono functions return (n,), ensembles return (n,2).
"""
import math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('NUMBA_CACHE_DIR', os.path.join(ROOT, 'build', 'cache', 'numba_score'))
for _v in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'): os.environ.setdefault(_v, '2')
from functools import lru_cache
import numpy as np
from numba import njit
from scipy import signal as sg, special
from scipy.interpolate import PchipInterpolator

SR = 48000
TAU = 2 * math.pi
BLK = 16                                     # control block for rotating oscillators
SEMI = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


# ======================================================================================================================
#  small tools
# ======================================================================================================================
def midi(s):
    """'Eb4' -> 63. Numbers pass through."""
    if not isinstance(s, str): return float(s)
    p, i = SEMI[s[0]], 1
    while s[i] in '#b': p += 1 if s[i] == '#' else -1; i += 1
    return 12 * (int(s[i:]) + 1) + p


def hz(s): return 440. * 2 ** ((midi(s) - 69) / 12)
def N(sec): return max(1, int(round(sec * SR)))
def tt(n): return np.arange(n) / SR
def db(x): return 10 ** (np.asarray(x, float) / 20)
def todb(x, floor=1e-9): return 20 * np.log10(np.maximum(np.abs(x), floor))
def rms(x): return float(np.sqrt(np.mean(np.square(x)) + 1e-30))


def rng(*k):
    """Independent generator from any mix of strings and numbers."""
    h = []
    for q in k:
        v = 2166136261
        for c in str(q).encode(): v = ((v ^ c) * 16777619) & 0xffffffff
        h.append(v)
    return np.random.default_rng(h)


def curve(n, pts, kind='smooth', sr=SR):
    """Envelope through (seconds, value) points. smooth = monotone cubic, lin = linear, exp = linear in dB. Held flat outside."""
    p = np.array(pts, float); t = np.clip(np.arange(n) / sr, p[0, 0], p[-1, 0])
    if len(p) == 1: return np.full(n, p[0, 1])
    if kind == 'smooth': return PchipInterpolator(p[:, 0], p[:, 1])(t)
    if kind == 'exp': return db(np.interp(t, p[:, 0], todb(p[:, 1], 1e-5)))
    return np.interp(t, p[:, 0], p[:, 1])


@njit(cache=True, fastmath=True)
def _cubic(p, rate, off, n):
    out = np.empty(n)
    for i in range(n):
        x = off + i * rate; k = int(x); u = x - k; a, b, c, d = p[k], p[k + 1], p[k + 2], p[k + 3]
        out[i] = b + .5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))
    return out


def drift(n, rate, r, sr=SR):
    """Smooth random wander, roughly unit variance, `rate` independent values per second."""
    k = int(n / sr * rate) + 6; return _cubic(r.standard_normal(k) * 1.15, rate / sr, r.random(), n)


def fade(x, a=.002, b=.01):
    x = np.array(x, float); na, nb = min(len(x), N(a)), min(len(x), N(b)); s = (slice(None),) + (None,) * (x.ndim - 1)
    if na > 1: x[:na] *= (.5 - .5 * np.cos(np.pi * np.arange(na) / na))[s]
    if nb > 1: x[-nb:] *= (.5 + .5 * np.cos(np.pi * np.arange(nb) / nb))[s]
    return x


def _sos(x, o, f, kind): return sg.sosfilt(sg.butter(o, np.clip(np.asarray(f, float), 5, SR * .49), kind, fs=SR, output='sos'), x, axis=0)
def lp(x, f, o=2): return _sos(x, o, f, 'lowpass')
def hp(x, f, o=2): return _sos(x, o, f, 'highpass')
def bp(x, lo, hi, o=2): return _sos(x, o, (lo, hi), 'bandpass')


def peq(x, *bands):
    """Parametric EQ: (kind, hz, dB, Q) with kind bell / lo / hi (RBJ cookbook)."""
    for kind, f, g, q in bands:
        A = 10 ** (g / 40); w = TAU * f / SR; c, s = math.cos(w), math.sin(w); al = s / (2 * q)
        if kind == 'bell': b = [1 + al * A, -2 * c, 1 - al * A]; a = [1 + al / A, -2 * c, 1 - al / A]
        else:
            k = 2 * math.sqrt(A) * al; z = 1 if kind == 'lo' else -1
            b = [A * ((A + 1) - z * (A - 1) * c + k), z * 2 * A * ((A - 1) - z * (A + 1) * c), A * ((A + 1) - z * (A - 1) * c - k)]
            a = [(A + 1) + z * (A - 1) * c + k, -z * 2 * ((A - 1) + z * (A + 1) * c), (A + 1) + z * (A - 1) * c - k]
        x = sg.lfilter(np.array(b) / a[0], np.array(a) / a[0], x, axis=0)
    return x


def conv(x, h):
    """Convolution, full length. x (n,) or (n,2); h (m,) or (m,2)."""
    if x.ndim == 2 and h.ndim == 1: h = h[:, None]
    if x.ndim == 1 and h.ndim == 2: x = x[:, None]
    return sg.oaconvolve(x, h, axes=0)


@njit(cache=True, fastmath=True)
def _svf(x, fc, k, mode):
    n = len(x); y = np.empty(n); s1 = 0.; s2 = 0.
    for i in range(n):
        g = math.tan(math.pi * min(max(fc[i], 5.), 22500.) / 48000.); a1 = 1. / (1. + g * (g + k[i])); a2 = g * a1
        v3 = x[i] - s2; v1 = a1 * s1 + a2 * v3; v2 = s2 + a2 * s1 + g * a2 * v3; s1 = 2 * v1 - s1; s2 = 2 * v2 - s2
        y[i] = v2 if mode == 0 else (k[i] * v1 if mode == 1 else x[i] - k[i] * v1 - v2)
    return y


def svf(x, fc, q=.707, mode='lp'):
    """Zero-delay state-variable filter, safe under audio-rate modulation. The bandpass has unit gain at fc."""
    if x.ndim == 2: return np.stack([svf(x[:, c], fc, q, mode) for c in range(2)], 1)
    n = len(x); return _svf(np.ascontiguousarray(x), np.broadcast_to(np.asarray(fc, float), n).copy(), 1 / np.broadcast_to(np.asarray(q, float), n), dict(lp=0, bp=1, hp=2)[mode])


def sat(x, drive=1.):
    """4x oversampled tanh, unity gain for small signals."""
    p = np.zeros((64,) + x.shape[1:]); y = np.tanh(sg.resample_poly(np.concatenate([x, p]), 4, 1, axis=0) * drive); return sg.resample_poly(y, 1, 4, axis=0)[:len(x)] / drive


def shaped(n, r, *pts):
    """Gaussian noise under an EQ curve given as (hz, dB) points, unit RMS."""
    m = int(2 ** math.ceil(math.log2(max(n, 256)))); X = np.fft.rfft(r.standard_normal(m)); f = np.fft.rfftfreq(m, 1 / SR); p = np.array(pts, float)
    X *= db(np.interp(np.log2(np.maximum(f, 1)), np.log2(p[:, 0]), p[:, 1])); X[0] = 0; x = np.fft.irfft(X, m)[:n]; return x / rms(x)


def pan(x, p=0., width=.00028):
    """Mono -> stereo like a near-coincident pair: constant power gain plus up to `width` s of arrival-time difference. p = -1 (left) .. 1 (right)."""
    a = (p + 1) * math.pi / 4; d = int(round(abs(p) * width * SR)); n = len(x); o = np.zeros((n + d, 2)); L, R = (d, 0) if p > 0 else (0, d)
    o[L:L + n, 0] = x * math.cos(a) * math.sqrt(2); o[R:R + n, 1] = x * math.sin(a) * math.sqrt(2); return o


def mix(*parts):
    """Sum signals of different lengths; each part is x or (x, seconds, gain). Any stereo part makes the result stereo."""
    q = [(p, 0., 1.) if isinstance(p, np.ndarray) else tuple(p) + (1.,) * (3 - len(p)) for p in parts]; st = any(p[0].ndim == 2 for p in q); n = max(int(round(t * SR)) + len(x) for x, t, g in q)
    o = np.zeros((n, 2) if st else n)
    for x, t, g in q: i = int(round(t * SR)); o[i:i + len(x)] += (x[:, None] if st and x.ndim == 1 else x) * g
    return o


def level(x, L, amt=1., win=.4):
    """Scale so that the loudest `win` seconds sit at L LUFS. amt < 1 keeps some of the instrument's natural unevenness (as a good player would)."""
    m = N(win); y = x if len(x) >= m else np.concatenate([x, np.zeros((m - len(x),) + x.shape[1:])]); return x * db((L - float(lufs_blocks(y, win, .02).max())) * amt)


def vlev(vel, top=-15., slope=30.):
    """Loudness of a note played at velocity 0..1."""
    return top + slope * math.log10(max(vel, .02))


def contact(f, tc):
    """Spectrum of a half-sine contact force of duration tc: slow, soft hits cannot excite high modes."""
    u = np.asarray(f, float) * tc; d = 1 - 4 * u * u; s = np.abs(d) < 1e-3; return np.abs(np.where(s, math.pi / 4, np.cos(np.pi * u) / np.where(s, 1, d)))


# ======================================================================================================================
#  modal engine
# ======================================================================================================================
@njit(cache=True, fastmath=True)
def _modal(out, f, a, tau, ph, fm):
    n = len(out)
    for i in range(len(f)):
        if a[i] == 0.: continue
        d = math.exp(-1. / (tau[i] * 48000.)); re = a[i] * math.sin(ph[i]); im = a[i] * math.cos(ph[i]); m = min(n, int(tau[i] * 48000. * 11.5) + 16)
        for b in range(0, m, 16):
            fi = f[i] * fm[min(b // 16, len(fm) - 1)]
            if fi > 21000.: break
            w = 6.283185307179586 * fi / 48000.; c = math.cos(w) * d; s = math.sin(w) * d
            for j in range(b, min(b + 16, m)):
                out[j] += re; q = re * c + im * s; im = im * c - re * s; re = q


def modal(n, f, a, t60, ph=0., fm=None):
    """Sum of decaying sines. t60 in s, ph 0 = starts from rest (no click). fm: frequency multiplier per 16-sample block (tension, bends)."""
    f, a, t60, ph = (np.array(v, float) for v in np.broadcast_arrays(np.atleast_1d(f), a, t60, ph)); o = np.zeros(n)
    _modal(o, f, a, t60 / 6.9078, ph, np.ones(1) if fm is None else np.ascontiguousarray(fm, float)); return o


def blocks(n): return np.arange(0, n + BLK, BLK) / SR


# ======================================================================================================================
#  drums
# ======================================================================================================================
@lru_cache(None)
def _membrane(mmax=16, nmax=9):
    """Circular membrane modes (m, n, bessel zero, normalisation)."""
    M = [(m, k + 1, z, 1 / abs(special.jv(m + 1, z))) for m in range(mmax) for k, z in enumerate(special.jn_zeros(m, nmax))]; return np.array(sorted(M, key=lambda q: q[2]))


# Air-loaded two-headed barrel drum: the low modes measured on a real o-daiko (Obata & Tesima; Rossing) replace the ideal membrane ratios.
ODAIKO = {(0, 1): 1., (1, 1): 1.12, (2, 1): 1.65, (3, 1): 2.32, (1, 2): 2.44, (4, 1): 2.69, (0, 2): 3.07, (2, 2): 3.44}


def drum(f0, vel=.8, t60=1., dur=None, pos=.16, tc=.0045, glide=.10, gt=.045, hf=.55, top=3200., body=.10, slap=.10, slap_f=(260, 1500), slap_t=.012, stick=.10, seed=0, drive=1.3, cavity=.35, tilt=.80, deep=1., gain=.9, spot=.02):
    """One stroke on a barrel drum. f0 lowest mode; pos strike radius 0..1 (0 = dead centre, deepest); tc bachi contact time at vel 1;
    glide initial tension rise (fraction of pitch) settling over gt; hf how fast high modes die; cavity = the heads-in-opposition air mode;
    tilt: far-field pressure follows acceleration (+), high angular orders radiate poorly (-); slap = the hide flapping, stick = wood meeting it;
    deep = weight of the two lowest modes, the boom that is left when the crack is over."""
    r = rng('drum', seed, f0); n = N(dur or t60 * 1.25 + .15); M = _membrane(26, 13); m, k, z, nrm = M.T; pos = float(np.clip(pos + r.normal(0, spot), .02, .9)); tc = tc * db(r.normal(0, 40 * spot)); stick = stick * db(r.normal(0, 60 * spot))
    ratio = z / z[0] * .90; ratio = np.array([ODAIKO.get((int(a), int(b)), q) for a, b, q in zip(m, k, ratio)]) * (1 + r.normal(0, .004, len(z))); f = f0 * ratio; up = np.maximum(ratio - 1, 0)
    a = special.jv(m, z * pos) * nrm / (1 + .13 * m) * ratio ** tilt; a = np.where(m == 0, a * 1.1, a); T = tc * (1.6 - .6 * vel); a *= contact(f, T) * (f < top); a *= np.where(ratio < 1.3, deep, 1.); a /= max(abs(a[0]), .15)
    d = t60 / (1 + hf * up ** 1.12); d = np.where(m == 0, d * .85, d); d[0] = t60
    if cavity: f, a, d = np.append(f, f0 * 1.90), np.append(a, cavity * a[0]), np.append(d, t60 * .42)
    t = blocks(n); g = 1 + glide * vel ** 1.6 * (.75 * np.exp(-t / gt) + .25 * np.exp(-t / (gt * 4))); u = r.uniform(.15, .5); mm = np.append(m, 0) if cavity else m; a = a * np.where(mm == 0, 1., np.cos(mm * u) * 1.25)          # u: angle between the blow and the listener
    ph = np.where(f < 2.2 * f0, 0., r.uniform(-1, 1, len(f)) * np.minimum(1.35, .9 * f / f0 / 4) * math.pi / 1.35); x = modal(n, f, a, d, ph, g)
    if body: bf = f0 * np.array([3.7, 5.3, 7.9, 11.2, 15.1]) * (1 + r.normal(0, .02, 5)); x += modal(n, bf, body * np.array([1, .9, .7, .5, .35]) * contact(bf, T * .7), np.array([.17, .15, .12, .09, .07]))
    x /= np.abs(x[:N(.12)]).max() + 1e-9
    if slap: q = shaped(N(.16), r, (slap_f[0] * .5, -14), (slap_f[0], 0), (slap_f[1], -5), (slap_f[1] * 2.5, -14), (9000, -28), (18000, -44)); w = tt(len(q)); x[:len(q)] += (q * np.exp(-w / slap_t) * (1 - np.exp(-w / .0004)) * slap * vel ** .4)[:n]
    if stick: q = shaped(N(.05), r, (500, -24), (1300, -4), (2600, -3), (5500, 0), (10000, -7), (18000, -22)); w = tt(len(q)); x[:len(q)] += q * (np.exp(-w / .0014) + .20 * np.exp(-w / .009)) * stick * vel ** .8
    if drive: x = sat(x, drive) / math.tanh(drive) * drive                                                      # a few dB of rounding on the very first swings, like tape
    return fade(x * vel ** 1.35 * gain, .0002, .04)


def odaiko(vel=.9, f0=52., seed=0, **k):
    """The big one: a trunk of keyaki, a whole cowhide. Struck near the centre with a club."""
    q = dict(t60=1.75, pos=.10, tc=.0024, glide=.16, gt=.055, hf=.62, top=5200, body=.14, slap=.20, slap_f=(170, 1300), slap_t=.016, stick=.20, cavity=.6, drive=1.9, tilt=.10, deep=1.75, gain=1.); q.update(k); return drum(f0, vel, seed=('o', seed), **q)


def nagado(vel=.8, f0=88., seed=0, **k):
    """Mid barrel drum of the ensemble."""
    q = dict(t60=.62, pos=.17, tc=.00120, glide=.11, gt=.035, hf=.55, top=8000, body=.18, slap=.22, slap_f=(300, 2000), slap_t=.010, stick=.26, cavity=.55, drive=1.6, tilt=.40, deep=1.55, gain=.95, spot=.045); q.update(k); return drum(f0, vel, seed=('n', seed), **q)


def shime(vel=.7, f0=455., seed=0, t60=.125, tc=.00017, **k):
    """Small rope-tensioned drum: thick hide, enormous tension; a dry, pitched crack."""
    r = rng('shime', seed); n = N(.30); M = _membrane(14, 8); m, kk, z, nrm = M.T; pos = float(np.clip(.24 + r.normal(0, .075), .05, .7)); hand = r.normal(0, 1, 3); ratio = np.sqrt((z / z[0]) ** 2 * (1 + .010 * (z / z[0]) ** 2)) * (1 + r.normal(0, .006, len(z)))
    f = f0 * ratio * (1 + r.normal(0, .004)); T = tc * (3.9 - 2.9 * min(vel, 1.05)) * db(1.2 * hand[0]); a = special.jv(m, z * pos) * nrm / (1 + .10 * m) * ratio ** .30 * contact(f, T) * (f < 14000); a /= abs(a[0]) + .1
    d = t60 / (1 + .30 * (ratio - 1)); t = blocks(n); x = modal(n, f, a, d, 0., 1 + .035 * vel * np.exp(-t / .012)) * .62
    x += modal(n, [f0 * .53, 1180, 2350], np.array([.22, .12, .08]) * vel, [.06, .03, .02])                    # body of the shell, rope ring
    q = shaped(N(.035), r, (300, -20), (1500, -6), (3200, -2), (7000, 0), (11000, -4), (17000, -16)); w = tt(len(q)); x[:len(q)] += q * (np.exp(-w / .0013) * .9 * db(1.8 * hand[1]) + np.exp(-w / .006) * .22 * db(1.8 * hand[2])) * vel ** 2.3 * 1.05
    return fade(peq(x, ('hi', 1900, -11. * (1 - min(vel, 1)) ** 1.2, .6)) * vel ** 1.25 * .42, .0002, .03)


def ka(vel=.7, seed=0, f=700.):
    """Bachi on the wooden rim."""
    r = rng('ka', seed); n = N(.22); q = np.array([1, 1.53, 2.24, 3.41, 4.9, 6.6, 8.9, 11.7]) * f * (1 + r.normal(0, .015, 8)); a = np.array([1, .8, .75, .62, .52, .42, .30, .2]) * contact(q, .00010 / (.5 + .5 * vel)) * r.uniform(.8, 1.2, 8)
    x = modal(n, q, a, np.array([.065, .055, .042, .032, .025, .019, .014, .010])) + .16 * drum(92, .5, .25, .22, seed=seed, slap=0, stick=0)[:n]; w = N(.02); x[:w] += shaped(w, r, (800, -18), (3000, -3), (7000, 0), (12000, -8), (18000, -22)) * np.exp(-tt(w) / .0009) * .5; return fade(x * vel ** 1.4 * .55, .0002, .03)


def hyoshigi(vel=.8, seed=0, f=1460.):
    """Two bars of red oak clapped together on a kabuki stage: free-free bar modes, one pair for each bar."""
    r = rng('hyo', seed); n = N(.5); b = np.array([1, 2.62, 4.75, 7.1, 1.93, 3.7]); f1 = np.concatenate([f * b, f * 1.071 * b * (1 + r.normal(0, .01, 6))]); a = np.tile([1, .75, .5, .28, .3, .2], 2) * f1 ** .35 / f ** .35 * contact(f1, .000048 / (.4 + .6 * vel)) * r.uniform(.8, 1.2, 12)
    return fade(modal(n, f1, a, np.tile([.17, .10, .055, .03, .06, .04], 2)) * vel ** 1.3 * .42, .0002, .04)


def kane(vel=.6, seed=0, open_=True, f=1310.):
    """Atarigane: palm-sized bronze dish struck inside with a horn mallet. chan (open) or chi (muted)."""
    r = rng('kane', seed); n = N(1.1 if open_ else .16); q = np.array([1, 1.006, 2.18, 2.19, 3.62, 4.9, 5.33, 6.9, 8.4]) * f; a = np.array([.62, .4, 1, .6, .95, .7, .6, .5, .4]) * contact(q, .00009) * r.uniform(.7, 1.3, 9)
    d = np.array([.95, .9, .75, .7, .5, .38, .3, .22, .16]) * (1. if open_ else .085); return fade(modal(n, q, a, d, 0., 1 + 0 * blocks(n)) * vel ** 1.4 * .26, .0002, .05)


# ---- bells and gongs ---------------------------------------------------------------------------------------------------
def bonsho(vel=.8, f0=73.42, dur=12., seed=0, soft=1.):
    """Temple bell swung at by a log. Inharmonic partials, each a doublet split by casting asymmetry, so the tail breathes (unari)."""
    r = rng('bonsho', seed); n = N(dur); q = np.array([1, 1.48, 2.07, 2.76, 3.36, 4.12, 4.93, 5.78, 6.72, 7.9, 9.3, 10.9, 12.8, 15., 17.6, 20.5]); f = f0 * q * (1 + r.normal(0, .003, len(q)))
    a = np.array([.80, .50, 1., .72, .85, .74, .62, .60, .50, .46, .40, .34, .28, .24, .20, .16]) * contact(f, .0019 * soft); d = np.array([26, 15, 12, 8.5, 6.6, 5.2, 4.1, 3.2, 2.5, 1.9, 1.5, 1.15, .9, .7, .55, .42]); s = np.array([.37, .61, .83, 1.1, 1.4, 1.9, 2.3, 2.9, 3.3, 4, 5, 6, 7, 8, 9, 10])
    x = modal(n, np.concatenate([f, f + s]), np.concatenate([a, a * r.uniform(.22, .45, len(a))]), np.concatenate([d, d * .9]), np.concatenate([np.zeros(len(a)), r.uniform(-.4, .4, len(a))]))
    k = shaped(N(.12), r, (60, -10), (180, 0), (600, -8), (2000, -26), (6000, -50)); w = tt(len(k)); x[:len(k)] += k * (1 - np.exp(-w / .002)) * np.exp(-w / .022) * .5     # the log
    return fade(x * vel ** 1.2 * .36, .003, min(3., dur * .3))


def rin(vel=.7, f0=1760., dur=9., seed=0, soft=1., t60=1., split=.55, side=.26, bronze=0.):
    """Bronze bowl bell on a cushion: almost a pure tone, its two halves beating slowly (split in Hz, side = level of the second half).
    bronze > 0 for the exposed bell: the clang of the upper partials at the strike, gone within half a second, that says metal and not sine."""
    r = rng('rin', seed); n = N(dur); q = np.array([1, 2.755, 5.17, 8.12, 11.5]); f = f0 * q; a = np.array([1, .42, .20, .09, .04]) * contact(f, .00042 * soft); d = np.array([13, 5.2, 2.3, 1.1, .6]) * t60 * (1760 / f0) ** .35; s = np.array([.55, 1.3, 2.7, 4.4, 7]) * r.uniform(.8, 1.2, 5); s[0] = split if split != .55 else s[0]
    x = modal(n, np.concatenate([f, f + s]), np.concatenate([a, a * side]), np.concatenate([d, d * .93]), np.concatenate([np.zeros(5), r.uniform(-.5, .5, 5)])); x += modal(n, np.concatenate([f[1:4], f[1:4] + s[1:4]]), np.array([.251, .125, .050, .10, .05, .02]) * bronze * abs(a[0]), np.array([.85, .50, .26, .80, .48, .24]), np.concatenate([np.zeros(3), r.uniform(-.5, .5, 3)])) if bronze else 0.
    return fade(x * vel ** 1.2 * .6, .0008, min(2.5, dur * .3))


@lru_cache(None)
def _plate(count, lo, hi, seed, p=1.):
    r = rng('plate', seed); u = np.sort(r.random(count)); return lo * (hi / lo) ** (u ** p), r.rayleigh(.8, count), r.uniform(0, TAU, count)


def tamtam(vel=.9, dur=9., seed=0, bright=1., count=1100, t60=1.):
    """Large gong. Energy pours from low modes into high ones after the strike, so the wash blooms late (von Karman cascade, imitated by per-mode attack times)."""
    n = N(dur); f, w, ph = _plate(count, 48., 11000., seed, .62); a = w * (f / 200) ** -.22 / (1 + (f / (4600 * bright * (.45 + .55 * vel))) ** 2.6); d = t60 * 15 / (1 + (f / 420) ** .82); bl = .004 + .30 * (f / 3000) ** .8 / (.6 + .6 * vel); bl = np.minimum(bl, .42)
    x = modal(n, np.concatenate([f, f]), np.concatenate([a, -a]), np.concatenate([d, 1 / (1 / d + 1 / (bl * 6.9))]), np.concatenate([ph, ph]))
    lo = np.array([62., 93.5, 131, 178, 221]); x = x / 14 + modal(n, lo, np.array([1, .7, .55, .4, .3]) * .55, [9, 8, 7, 6, 5]); return fade(x * vel ** 1.2 * .42, .002, min(3, dur * .35))


def chappa(vel=.6, dur=1.6, seed=0, choke=None):
    """Hand cymbals: a small bright plate wash."""
    n = N(dur); f, w, ph = _plate(620, 380., 17000., ('c', seed), .55); a = w * np.minimum(f / 5200, 1.) ** 1.15 / (1 + (f / 13000) ** 6); d = 1.7 / (1 + (f / 5200) ** .9); bl = .0012 + .010 * (f / 9000)
    x = modal(n, np.concatenate([f, f]), np.concatenate([a, -a]), np.concatenate([d, 1 / (1 / d + 1 / (bl * 6.9))]), np.concatenate([ph, ph])) / 20; x *= vel ** 1.3
    if choke: x *= curve(n, [(0, 1), (choke, 1), (choke + .06, 0)], 'lin')
    return fade(x, .0005, .2)


def subboom(vel=.9, f0=36.7, f1=88., drop=.055, t60=1.5, seed=0, drive=1.3):
    """Sub drop: a sine falling onto the tonic, gently saturated so that small speakers can follow it."""
    n = N(t60 * 1.15); t = tt(n); f = f0 + (f1 - f0) * np.exp(-t / drop); x = np.sin(TAU * np.cumsum(f) / SR) * np.exp(-6.9 * t / t60) * (1 - np.exp(-t / .003)); return fade(sat(x * vel, drive), .001, .1)



# ======================================================================================================================
#  plucked strings
# ======================================================================================================================
BODY = dict(  # radiated response of each body as (Hz, dB) plus modal Q: what a sweep on the bridge would roughly show
    koto=(20, (50, -30), (90, -11), (150, -3), (250, 0), (900, 0), (1500, 0), (2500, 1), (4000, 0), (7000, -5), (11000, -12), (18000, -26)),
    cello=(15, (45, -32), (70, -16), (100, -5), (180, 0), (300, 1), (500, 0), (900, -4), (1400, -5), (2200, -1), (3000, -4), (4500, -11), (8000, -23), (14000, -36)),
    bass=(13, (30, -24), (50, -9), (80, 0), (160, 1), (300, -1), (600, -5), (1000, -7), (1600, -8), (2500, -12), (5000, -22), (9000, -34)),
    viola=(16, (100, -28), (180, -9), (230, 0), (400, -1), (700, -2), (1200, 0), (2000, 2), (3000, 2), (4500, -4), (8000, -13), (14000, -28)),
    violin=(17, (150, -30), (240, -12), (290, 0), (450, 1), (800, -3), (1250, -1), (2000, 6), (2700, 9), (4000, 9), (5000, 7), (6300, 3), (8000, -1), (11000, -8), (15000, -18)),
    skin=(13, (110, -22), (200, -8), (330, 0), (600, 2), (1000, 2), (1700, 3), (2600, 5), (4000, 4), (7000, -2), (12000, -11), (18000, -24)),
    biwa=(17, (50, -18), (90, -4), (200, 0), (450, 1), (900, 0), (1600, -1), (2800, -4), (5000, -10), (9000, -20), (16000, -34)))


@lru_cache(None)
def body_ir(kind, desk=0):
    """Impulse response of a resonating body: about sixty damped modes, then corrected so that its octave-smoothed response follows the BODY curve.
    desk > 0: another specimen from another workshop, its modes up to 6 % away, so that the holes of one body are filled by the next."""
    Q, *pt = BODY[kind]; pt = np.array(pt, float); r = rng('body', kind, *([desk] if desk else [])); f = np.geomspace(pt[0, 0] * 1.5, 12000, 64) * (1 + r.normal(0, .03, 64)) * (1 + .12 * (((desk * .618) % 1) - .5) * (desk > 0)); tau = np.minimum(Q / np.pi / f * (1 + (f / 2500) ** .5), .06); n = N(.45); G = lambda q: np.interp(np.log2(np.maximum(q, 10)), np.log2(pt[:, 0]), pt[:, 1])
    h = modal(n, f, r.choice([-1, 1], 64) * r.uniform(.6, 1.2, 64) * db(G(f)) * 2 / tau / SR, tau * 6.9078, r.uniform(-.3, .3, 64)); h[0] += dict(koto=.34, skin=.25, biwa=.25).get(kind, .10); m = 1 << 16; H = np.fft.rfft(h, m); q = np.fft.rfftfreq(m, 1 / SR); lf = np.log2(np.maximum(q, 10)); g = np.arange(3.3, 14.6, .05); P = np.interp(g, lf[1:], np.abs(H[1:]) ** 2)
    w = np.hanning(23); sm = np.sqrt(np.convolve(np.pad(P, 11, mode='edge'), w / w.sum(), 'valid')); H *= np.interp(lf, g, db(G(2 ** g)) / np.maximum(sm, 1e-9)); return fade(np.fft.irfft(H, m)[:n], 0, .05)


def bend_curve(n, pts=None, vib=None, r=None):
    """Pitch gesture in cents per control block. pts [(s, cents)], vib (start s, depth cents, rate Hz)."""
    t = blocks(n); c = np.zeros(len(t))
    if pts: q = np.array(pts, float); c += PchipInterpolator(q[:, 0], q[:, 1])(np.clip(t, q[0, 0], q[-1, 0])) if len(q) > 1 else q[0, 1]
    if vib: s, d, f = vib; u = np.clip((t - s) / .35, 0, 1); ph = np.cumsum(f * (1 + .05 * np.sin(1.7 * t)) * (t > s)) * BLK / SR; c += d * u * u * (3 - 2 * u) * np.sin(TAU * ph)
    return c


def string(f0, vel, dur, beta, t60, damp, fc, B=1.2e-5, pol=(.28, 2.2, .35), sharp=10., cents_=None, harm=1, seed=0, power=1.55):
    """Exact modal solution of a plucked stiff string, observed as force on the bridge. beta pluck point, t60 of the fundamental (s), damp extra
    loss at 1 kHz (1/s), fc release sharpness (Hz), pol = second polarisation (level, decay ratio, detune cents), sharp = initial tension rise in cents."""
    r = rng('str', seed, f0); n = N(dur); k = np.arange(1, min(140, int(17500 / f0)) + 1); k = k[k % harm == 0]; f = k * f0 * np.sqrt(1 + B * k * k); a = np.sin(k * np.pi * beta) / k / (np.pi * beta) ** .35 * np.exp(-(f / fc) ** 1.15) * (1 + r.normal(0, .06, len(k)))
    d = 6.91 / (6.91 / t60 + damp * (f / 1000) ** power); t = blocks(n); c = sharp * vel ** 1.6 * np.exp(-t / .07); c = c + (cents_ if cents_ is not None else 0); g, dr, dt = pol
    return modal(n, np.concatenate([f, f * 2 ** (dt * r.uniform(.6, 1.4) / 1200)]), np.concatenate([a, a * g * r.uniform(.5, 1.5, len(a))]), np.concatenate([d, np.minimum(d * dr, 9.)]), math.pi / 2, 2 ** (c / 1200))


def _press(n, bend, vel, r):
    """The left hand on the string: every oshide (a rise of more than 60 cents) is a palm landing on wood, felt as a low thump, and a faint creak of silk over the bridge."""
    x = np.zeros(n)
    for (t0, c0), (t1, c1) in zip(bend[:-1], bend[1:]):
        if c1 - c0 < 60: continue
        i = N(max(t0 - .008, 0)); w = N(.42); q = tt(w); th = shaped(w, r, (45, -20), (85, -2), (130, 0), (200, -3), (320, -14), (700, -34)) * (1 - np.exp(-q / .012)) * np.exp(-q / .055)
        l = N(max(t1 - t0, .05) + .05); q = tt(l); rate = r.uniform(70, 110); st = np.maximum(np.sin(TAU * np.cumsum(rate * (1 + .3 * drift(l, 14, r))) / SR), 0) ** 6; cr = shaped(l, r, (600, -20), (1300, -2), (2400, 0), (4200, -8), (9000, -26)) * st * np.sin(np.pi * np.clip(q / q[-1], 0, 1)) ** .7
        z = np.zeros(max(w, l)); z[:w] += th * .050; z[:l] += cr * .010; k = min(len(z), n - i); x[i:i + k] += z[:k] * (.35 + .65 * vel) if k > 0 else 0
    return x


def koto(p, vel=.7, dur=None, beta=None, bend=None, vib=None, mute=None, seed=0, bright=1., ring=1., harm=1, scrape=.5, wood=1.):
    """Koto: ivory plectrum near the right-hand bridge, movable bridges on a long hollow paulownia log. bend [(s, cents)] is oshide, pressing the string
    behind its bridge; mute (s) damps it; harm=2 is the touched harmonic. A harder stroke is a sharper one, nearer the bridge: more nail, more upper partials,
    not only more level. wood: the knock of the log and the faint floor its hollow body leaves under the note."""
    r = rng('koto', seed, midi(p)); f0 = hz(p) * 2 ** (r.normal(0, 1.2) / 1200); t60 = ring * 4.6 * (293 / f0) ** .38; dur = dur or min(t60 * 1.05, 6.) ; n = N(dur); beta = (beta or .052 * (f0 / 293) ** .35) * r.uniform(.82, 1.20) * (1.34 - .46 * min(vel, 1))
    x = string(f0, vel, dur, beta, t60, .88, (600 + 14400 * vel ** 2.1) * bright, cents_=bend_curve(n, bend, vib), harm=harm, seed=seed); x = peq(x, ('hi', 1600, -9. * (1 - min(vel, 1)) ** 1.2 + r.normal(0, 1.2), .6)); m = N(.12); q = tt(m); pk = float(np.abs(x[:m]).max()) + 1e-9
    k = shaped(m, r, (300, -26), (1800, -8), (4200, 0), (9000, -3), (18000, -16)) * (np.exp(-q / .0013) + (.09 + .22 * vel) * np.exp(-q / .024)) * .22 * vel ** 1.5 * bright
    kn = np.array([118, 172, 241, 330, 470, 705, 1040]) * (1 + r.normal(0, .02, 7)); k += modal(m, kn, np.array([.5, 1, .9, .6, .5, .35, .25]) * r.uniform(.7, 1.3, 7), [.10, .10, .085, .07, .055, .04, .03]) * .055 * wood * (.3 + .7 * vel)
    x[:min(m, n)] += k[:n] * max(1., pk / .45); x = peq(conv(x, body_ir('koto'))[:n], ('bell', 2150, 4., .8))                    # the bridge of the log
    w = min(N(1.4), n); q = tt(w); x[:w] += shaped(w, r, (50, -22), (95, -2), (170, 0), (300, -5), (600, -16), (1500, -34), (6000, -56)) * (1 - np.exp(-q / .004)) * (np.exp(-q / .045) + .10 * np.exp(-q / .30)) * .030 * wood * (.3 + .7 * vel) * max(1., pk / .45)
    if bend: x += _press(n, list(bend), vel, r) * wood * max(1., pk / .45)
    if mute: x *= curve(n, [(0, 1), (mute, 1), (mute + .05, .12), (mute + .16, 0), (mute + .2, 0)], 'lin')
    if scrape: w = N(.011); z = shaped(w, r, (900, -20), (3500, 0), (9000, -6)) * np.linspace(0, 1, w) ** 2 * .020 * scrape * vel; x = np.concatenate([z, x])[:n + w]; return level(fade(x, .001, .08), vlev(vel, -17), .85), w / SR
    return level(fade(x, .0002, .08), vlev(vel, -17), .85), 0.


def pizz(p, vel=.6, seed=0, kind='cello', t60=None, dur=1.1, bend=None):
    """Finger pizzicato: flesh rolls off the string far from the bridge, the note is short and round."""
    r = rng('pizz', seed, midi(p)); f0 = hz(p) * 2 ** (r.normal(0, 3) / 1200); n = N(dur); t60 = t60 or .62 * (147 / f0) ** .45; x = string(f0, vel, dur, r.uniform(.17, .24), t60, 9., 700 + 1900 * vel, B=6e-5, sharp=16, cents_=bend_curve(n, bend), seed=seed, pol=(.3, 1.7, 2.), power=1.2)
    m = N(.05); x[:m] += shaped(m, r, (90, 0), (400, -6), (1500, -18), (5000, -40)) * np.exp(-tt(m) / .007) * .22 * vel; return level(fade(conv(x, body_ir(kind))[:n], .001, .06), vlev(vel, -18), .85)


# ---- a string that hits things: finite differences ----------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _fdstring(n, NX, lam2, mu2, s0k, s1k, u, up, bar, nb, kc, pk, out, gate):
    """Stiff string, explicit scheme, pinned ends. bar: one-sided elastic barrier (stiffness kc) under the first nb nodes: the neck. lam2 per block of 32 steps."""
    un = np.zeros(NX + 1); C = 1. / (1. + s0k); D = 1. - s0k
    for i in range(n):
        l2 = lam2[min(i // 32, len(lam2) - 1)]; g = gate[min(i // 32, len(gate) - 1)]; Ci = 1. / (1. + s0k * g); Di = 1. - s0k * g
        for j in range(1, NX):
            a = u[j - 1]; b = u[j]; c = u[j + 1]; L = a - 2 * b + c; Lp = up[j - 1] - 2 * up[j] + up[j + 1]; e = u[j - 2] if j > 1 else -u[1]; h = u[j + 2] if j < NX - 1 else -u[NX - 1]
            un[j] = Ci * (2 * b - Di * up[j] + l2 * L - mu2 * (e - 4 * a + 6 * b - 4 * c + h) + s1k * (L - Lp))
        for j in range(1, nb):
            if u[j] < bar[j]: un[j] += kc * (bar[j] - u[j])
        out[i] = (un[NX - 1] - un[NX]) * NX * l2 * pk
        for j in range(1, NX): up[j] = u[j]; u[j] = un[j]


def fdstring(f0, dur, beta, amp, t60, t60hf, B, sawari=None, cents_=None, damp_at=None, seed=0, os_=2):
    """Bridge force of a stiff string plucked at beta (from the bridge). sawari = (length fraction of neck contact, clearance, curvature): the string
    grazes the neck once per period, which feeds energy back into its high partials: the buzz of shamisen and biwa."""
    fs = SR * os_; k = 1 / fs; n = int(dur * fs); c = 2 * f0; kap = math.sqrt(B) * c / math.pi; t = np.arange(0, n + 32, 32) / fs; ct = np.zeros(len(t)) if cents_ is None else np.interp(t, np.arange(len(cents_)) * BLK / SR, cents_); cc = c * 2 ** (ct / 1200); cm = cc.max()
    w2 = TAU * 5000; z = lambda w: (-cm ** 2 + math.sqrt(cm ** 4 + 4 * kap ** 2 * w * w)) / (2 * kap ** 2); z1, z2 = z(TAU * f0), z(w2); sg0 = 6.9078 / (z2 - z1) * (z2 / t60 - z1 / t60hf); sg1 = 6.9078 / (z2 - z1) * (1 / t60hf - 1 / t60)
    q = cm ** 2 * k * k + 4 * sg1 * k; h = math.sqrt((q + math.sqrt(q * q + 16 * kap ** 2 * k * k)) / 2) * (1.0005 if not sawari else 1.13); NX = int(1 / h); h = 1 / NX; x = np.arange(NX + 1) * h; xp = 1 - beta; tri = np.where(x < xp, x / xp, (1 - x) / beta); m = max(2, int(.004 / h)); w = np.hanning(2 * m + 1); tri = np.convolve(np.pad(tri, m, mode='edge'), w / w.sum(), 'valid'); tri[0] = tri[-1] = 0
    u = amp * tri; up = u.copy(); nb = 1; bar = np.zeros(NX + 1) - 9.
    if sawari: L, gap, cur = sawari; nb = max(2, int(L * NX)); s = x[:nb] / L; bar[:nb] = -gap * s - cur * s * s
    out = np.empty(n); g = np.ones(len(t)) if damp_at is None else np.where(t > damp_at, 40., 1.); _fdstring(n, NX, (cc * k / h) ** 2, (kap * k / h / h) ** 2, sg0 * k, 2 * sg1 * k / h / h, u, up, bar, nb, .75, 1 / (cm * k / h) ** 2, out, g); return sg.resample_poly(out, 1, os_)


@lru_cache(None)
def _fd_tune(f0, key):
    """Pitch error in cents of the finite-difference string (collisions shorten it a little), measured by correlation on the ringing part."""
    beta, amp, t60, t60hf, B, saw = key; x = fdstring(f0, .42, beta, amp, t60, t60hf, B, saw); y = lp(x, f0 * 2.6, 4)[N(.08):]; T, F = pitch_track(y, f0 * .7, f0 * 1.45, win=.06); F = F[np.isfinite(F)]; return float(cents(np.median(F), f0)) if len(F) else 0.


def shamisen(p, vel=.8, dur=.9, seed=0, bend=None, vib=None, style='bachi', open_string=None, damp=None, sawari=None, skin=1.):
    """Tsugaru shamisen: the bachi snaps the string and lands on the skin in one motion. style bachi (down, on the skin) / sukui (up-stroke) / hajiki (left-hand pull-off)."""
    r = rng('shami', seed, midi(p)); m_ = midi(p); f0 = hz(p); op = open_string if open_string is not None else m_ in (50, 57, 62); buzz = sawari if sawari is not None else (1. if m_ < 57 else .45 if m_ < 63 else .22)
    b = dict(bachi=.115, sukui=.095, hajiki=.24)[style] * r.uniform(.80, 1.25) * (1.30 - .40 * min(vel, 1)); tilt = r.normal(0, 2.); amp = .55 + .75 * vel; t60 = (1.25 if op else .72) * (147 / f0) ** .42; hf = .24 + .08 * (147 / f0) ** .5; saw = (.03, .0005, .10 / max(buzz, .05)) if buzz else None; key = (round(b, 3), round(amp, 2), t60, hf, 9e-5, saw)
    e = _fd_tune(f0, (.115, .9, t60, hf, 9e-5, saw)); n = N(dur); c = bend_curve(n, bend, vib) + 14 * vel ** 2 * np.exp(-blocks(n) / .035) - e + r.normal(0, 2.); x = fdstring(f0, dur, key[0], key[1], t60, hf, 9e-5, saw, c, damp)[:n]; x = np.pad(x, (0, n - len(x))); x = hp(x, 90, 2); x = lp(x, 2200 + 11300 * vel ** 1.5, 1) * .20; x = peq(x, ('hi', 1700, -13. * (1 - min(vel, 1)) ** 1.2 + tilt, .6))
    k = dict(bachi=.66, sukui=.17, hajiki=.03)[style] * vel ** 2.1 * skin * db(r.normal(0, 2.6)); w = N(.10); q = tt(w); M = _membrane(8, 5); z = M[:, 2]; f = 335 * z / z[0] * .93 * (1 + r.normal(0, .012, len(z))); a = special.jv(M[:, 0], z * .55) * M[:, 3] / (1 + .1 * M[:, 0]) * contact(f, .00030); hit = modal(w, f, a, .11 / (1 + .25 * (z / z[0] - 1)))
    hit = hit * .95 + shaped(w, r, (400, -18), (1400, -5), (3000, 0), (7000, -2), (12000, -8), (18000, -20)) * (np.exp(-q / .0011) + .3 * np.exp(-q / .0045)) * .85; x = conv(x, body_ir('skin'))[:n]; x[:min(w, n)] += (hit * k * .85)[:n]; return level(fade(x, .0003, .03), vlev(vel, -17), .85)


def biwa(p, vel=.9, dur=2.2, seed=0, bend=None, vib=None):
    """Satsuma-biwa-like low string: slack silk, a huge plectrum slammed on wood, and a neck shaped so that everything rattles."""
    r = rng('biwa', seed, midi(p)); f0 = hz(p); saw = (.06, .0004, .16); t60 = 2.3 * (73 / f0) ** .3; e = _fd_tune(f0, (.09, 1.2, t60, .22, 6e-5, saw)); n = N(dur); c = bend_curve(n, bend, vib) + 30 * vel ** 2 * np.exp(-blocks(n) / .05) - e; x = fdstring(f0, dur, .09, .5 + .9 * vel, t60, .22, 6e-5, saw, c)[:n]; x = np.pad(x, (0, n - len(x)))
    x = lp(hp(x, 60, 2), 3000 + 5000 * vel, 1) * .20; m = N(.09); k = modal(m, [165, 290, 455, 720, 1130, 1900, 2900], np.array([1, .8, .7, .6, .5, .35, .2]), [.09, .07, .055, .04, .03, .02, .015]) * .8 + shaped(m, r, (300, -12), (1500, 0), (5000, -8), (15000, -26)) * np.exp(-tt(m) / .004) * .4; x = conv(x, body_ir('biwa'))[:n]; x[:m] += k * vel ** 1.4 * .7; return level(fade(x, .0003, .1), vlev(vel, -16), .85)


# ======================================================================================================================
#  shakuhachi
# ======================================================================================================================
@njit(cache=True, fastmath=True)
def _harmonics(n, f, A, th, out, phase):
    """Additive tone. f (Hz) and A[h] (linear) per 16-sample block, linearly interpolated; harmonics by Chebyshev recurrence on one running phase."""
    H = A.shape[0]; ph = 0.; ct = np.cos(th); st = np.sin(th)
    for i in range(n):
        b = i >> 4; u = (i & 15) / 16.; fi = f[b] + (f[b + 1] - f[b]) * u; ph += fi / 48000.
        if ph > 1.: ph -= 1.
        phase[i] = ph; s1 = math.sin(6.283185307179586 * ph); c1 = math.cos(6.283185307179586 * ph); s = s1; c = c1; y = 0.
        for h in range(H):
            if (h + 1) * fi > 20000.: break
            y += (A[h, b] + (A[h, b + 1] - A[h, b]) * u) * (s * ct[h] + c * st[h]); q = s * c1 + c * s1; c = c * c1 - s * s1; s = q
        out[i] = y


@njit(cache=True, fastmath=True)
def _bore(x, f, g, damp, out):
    """Turbulence recirculating in a tube of moving length: a comb whose teeth follow the pitch. damp = one-pole loss at the open end."""
    M = 4096; buf = np.zeros(M); z = 0.; n = len(x)
    for i in range(n):
        b = i >> 4; u = (i & 15) / 16.; d = 48000. / (f[b] + (f[b + 1] - f[b]) * u) - damp / (1. - damp) - 0.; k = int(d); a = d - k; p = i - k
        y0 = buf[(p + 1) % M] if k > 1 else buf[p % M]; y1 = buf[p % M]; y2 = buf[(p - 1) % M]; y3 = buf[(p - 2) % M]
        v = y1 + .5 * a * (y2 - y0 + a * (2 * y0 - 5 * y1 + 4 * y2 - y3 + a * (3 * (y1 - y2) + y3 - y0))); z = v + damp * (z - v); w = x[i] + g[b] * z; buf[i % M] = w; out[i] = w


# Harmonic levels (dB) at pressure 0 / .5 / 1 in the low (otsu), middle (kan) and top (daikan) registers.
SHAKU = np.array([[[0, -13, -19, -31, -38, -46, -53, -58, -64, -70, -76, -80], [0, -3, -7, -16, -20, -27, -33, -38, -43, -48, -53, -58], [-3, 0, -2, -9, -12, -18, -22, -27, -31, -36, -40, -44]],
                  [[0, -20, -30, -43, -52, -60, -66, -72, -78, -80, -80, -80], [0, -10, -18, -27, -34, -41, -47, -53, -59, -64, -70, -76], [0, -3, -9, -15, -21, -27, -33, -38, -43, -48, -53, -58]],
                  [[0, -26, -40, -52, -60, -70, -80, -80, -80, -80, -80, -80], [0, -15, -26, -36, -45, -53, -60, -68, -76, -80, -80, -80], [0, -8, -16, -24, -32, -40, -47, -54, -60, -66, -72, -78]]], float)


def shaku(notes, end, seed=0, air=1., rough=0., tone=1., voice=0., lead=.09, tail=.30):
    """One breath on the shakuhachi. notes [(s, pitch, pressure 0..1.2, opts)], legato inside the breath; `end` (s) is where the breath gives out.
    voice (dB) trims the tone but not the breath.
    opts: yuri (cents, or (cents, where in the note it begins)): the slow wide vibrato of the last note of a phrase, straight at first, then 2.7 Hz growing to 5;
    scoop (cents below at the start), glide (s, slide into the note; default finger change), vib (depth cents), vd (vibrato delay s), vr (rate),
    atari (finger strike), bend [(s after onset, cents)], sw (pressure added by the middle of the note), mura (0..1 explosive breath), air (noise trim dB).
    Returns (x, lead): the first note sounds `lead` seconds into the buffer. Loudness is absolute: pressure .5 is about -23 LUFS."""
    r = rng('shaku', seed); T0 = lead; n = N(T0 + end + tail + .05); t = blocks(n + BLK) - T0; m = len(t); C = np.empty(m); P = np.zeros(m); X = np.zeros(m); V = np.zeros(m); M = np.zeros(m); D = np.zeros(m); Yd = np.zeros(m); Yp = np.zeros(m); K = len(notes); nt = [(a, midi(b), c, (d[0] if d else {})) for a, b, c, *d in notes]
    on = [q[0] for q in nt] + [end]; C[:] = nt[0][1] * 100; vp = 0.; vph = np.zeros(m)
    for i, (a, p, v, o) in enumerate(nt):
        b = on[i + 1]; L = b - a
        if i:
            w = o.get('glide', .030 if abs(p - nt[i - 1][1]) > 1.5 else .075); u = np.clip((t - a + w * .5) / w, 0, 1); C += (p - nt[i - 1][1]) * 100 * u * u * (3 - 2 * u); D += np.where(np.abs(t - a) < .045, -.10 * np.cos((t - a) / .045 * np.pi / 2) ** 2, 0) * (w < .1)
        if 'scoop' in o or not i: sc = o.get('scoop', 150); q = t - a; C -= sc * np.where(q < 0, 1 if not i else 0, np.exp(-np.maximum(q, 0) / (.028 + sc * .00022))) * (1 if not i else 1)
        if o.get('atari'): q = t - a; C += np.where((q > 0) & (q < .055), o['atari'] * np.sin(np.clip(q / .055, 0, 1) * np.pi) ** 1.5, 0); X += np.where((q > -.01) & (q < .05), 7 * np.exp(-np.maximum(q, 0) / .02), 0)
        if 'bend' in o: q = np.array(o['bend'], float); C += np.where((t >= a) & ((t < b) | (i == K - 1)), PchipInterpolator(q[:, 0], q[:, 1])(np.clip(t - a, q[0, 0], q[-1, 0])), 0) if len(q) > 1 else 0
        vd, vl, vr = o.get('vd', .30), o.get('vib', 0.), o.get('vr', 5.2)
        if vl: u = np.clip((t - a - vd) / max(.25, min(.9, (L - vd) * .7)), 0, 1); w = u * u * (3 - 2 * u) * np.clip((b - t) / .06, 0, 1) * (t > a); V = V + vl * w; vph += np.where((t >= a) & (t < b), (vr - .9 + 1.3 * np.clip((t - a - vd) / 1.4, 0, 1)) * BLK / SR, 0)
        if o.get('yuri'): yc, yf = (tuple(o['yuri']) if isinstance(o['yuri'], (tuple, list)) else (o['yuri'], .40)); a1 = a + L * yf; le = max(b - a1, .2); u = np.clip((t - a1) / le, 0, 1); w = np.clip(u / .75, 0, 1) ** .8 * (t > a1) * np.clip((b + .10 - t) / .12, 0, 1); Yd += yc * w; Yp += np.where((t >= a1) & (t < b + tail), (2.7 + 2.3 * u) * BLK / SR, 0)
        if o.get('mura'): u = np.clip((t - a + .02) / .02, 0, 1) * np.exp(-np.maximum(t - a, 0) / (.16 + .5 * o['mura'])); M += o['mura'] * u
        if 'air' in o: X += np.where((t >= a - (.1 if not i else 0)) & (t < b), o['air'], 0)
    # pressure line: attack, note targets with swells, breath giving out
    kn = [(-.075, 0.), (-.02, nt[0][2] * .30), (nt[0][3].get('att', .10), nt[0][2])]
    for i, (a, p, v, o) in enumerate(nt):
        b = on[i + 1]
        if i: kn += [(a + .03, v)]
        kn += [(a + (b - a) * .55 + .02, v + o.get('sw', .05)), (b - min(.05, (b - a) * .2), v + o.get('sw', .05) * .4)]
    e = nt[-1][2]; kn = [k for k in kn if k[0] < end - .06] + [(end - .06, e * nt[-1][3].get('dec', .72)), (end + tail * .35, e * .22), (end + tail, 0.)]; kn = np.array(sorted({round(a, 4): b for a, b in kn}.items())); P = PchipInterpolator(kn[:, 0], kn[:, 1])(np.clip(t, kn[0, 0], kn[-1, 0]))
    vib = np.sin(TAU * np.cumsum(vph) + r.uniform(0, 1)); sr = SR / BLK; wob = drift(m, 9, r, sr); slow = drift(m, 1.6, r, sr); turb = drift(m, 28, r, sr)
    yu = np.sin(TAU * np.cumsum(Yp)); C += Yd * (yu - .22) * (1 + .12 * slow)                                       # yuri: the head leans on the note, mostly below it; pressure and colour swing with it
    C = C + V * vib * (1 + .15 * slow) + 3.6 * wob * (1.25 - np.clip(P, 0, 1) * .5) + 5.5 * slow - 70 * np.clip((t - end + .05) / tail, 0, 1) ** 1.2 + 18 * M * turb; P = np.maximum(P + D * P * 1.6 + P * (Yd / 60 * .17 * yu + V / 40 * .11 * vib + .020 * wob + .018 * turb + .09 * M * turb), 0); f = 440 * 2 ** ((C / 100 - 69) / 12)
    # tone: harmonic balance follows pressure and register, the partials speak top-first and never sit still
    q = np.clip((np.log2(f / 293.7)) - .25, 0, 1.999); j = q.astype(int); w = (q - j)[None]; w = w * w * (3 - 2 * w); g = np.clip(P * 2, 0, 2.4); gi = np.minimum(g.astype(int), 1); gw = (g - gi)[None]; Z = lambda J: SHAKU[np.minimum(J, 2), gi].T * (1 - gw) + SHAKU[np.minimum(J, 2), gi + 1].T * gw
    HdB = Z(j) * (1 - w) + Z(j + 1) * w; h = np.arange(12)[:, None]; HdB = HdB + np.stack([drift(m, 5, r, sr) * (.5 + .22 * k) for k in range(12)]) + (tone - 1) * h * 2; ons = np.exp(-np.maximum(t, 0) / .045) * (t > -.05); HdB[1:4] += 5 * ons * P; HdB[0] -= 9 * ons * P; HdB += h * 1.1 * M * 1.3
    lev = -44 + 34 * np.minimum(P, 1.25) ** .62; lev = np.where(P < .02, lev - 60 * (1 - P / .02), lev); lag = np.clip((t + .035) / .06, 0, 1); A = db(HdB + lev[None] + voice - 3 * M[None]) * lag[None] ** 1.5 * np.clip((end + tail * .75 - t) / (tail * .6), 0, 1)[None]
    x = np.empty(n); ph = np.empty(n); _harmonics(n, f, np.ascontiguousarray(A), r.uniform(-.5, .5, 12), x, ph)
    if rough or M.max() > .3: x *= 1 + np.interp(np.arange(n), np.arange(m) * BLK, np.clip(rough + .30 * M, 0, .5) * drift(m, 60, r, sr))
    # breath: jet turbulence, pulsed by the oscillation, ringing in the bore; plus the open hiss at the lip
    nl = lev + 20 * np.log10(air + 1e-6) - 3. + 6. * np.exp(-np.maximum(t + .03, 0) / .055) * (t < .4) + X + 13 * M + 4.5 * np.clip(.75 - P, 0, .5) / .5; nl = nl + 1.3 * turb + 5 * np.clip((t - end) / tail, 0, 1); ng = np.interp(np.arange(n), np.arange(m) * BLK, db(nl) * np.clip((t + .085) / .03, 0, 1) * np.clip((end + tail - t) / .1, 0, 1)) * (1 + .55 * np.cos(TAU * ph))
    jet = shaped(n, r, (120, -24), (400, -7), (1100, 0), (2600, -2), (5200, -8), (9000, -15), (17000, -30)); y = np.empty(n); _bore(jet * ng, f, np.clip(.955 - .05 * M, .5, .97), .22, y); hiss = shaped(n, r, (300, -30), (1200, -8), (3400, -3), (6500, 0), (11000, -6), (18000, -18)) * ng
    x = x + y * .075 + hiss * .085; x = hp(peq(x, ('bell', 950, 1.8, 1.1), ('bell', 2300, 1.5, 1.3), ('hi', 7500, -2, .7)), 130, 2); return fade(x, .004, .03), T0


# ======================================================================================================================
#  ensembles: one bandlimited oscillator per player, never two alike
# ======================================================================================================================
TN = 4096                                    # table length; mip levels are half an octave apart from 27.5 Hz


@njit(cache=True, fastmath=True)
def _wt(ph, f, b, T, out, phase):
    """Table oscillator with interpolation over phase (cubic), register (alias-free half-octave mips) and brightness. f, b per 16-sample block."""
    O, B, W = T.shape
    for i in range(len(out)):
        k = i >> 4; u = (i & 15) / 16.; fi = f[k] + (f[k + 1] - f[k]) * u; bi = b[k] + (b[k + 1] - b[k]) * u; ph += fi / 48000.
        if ph >= 1.: ph -= 1.
        phase[i] = ph; o = min(max(2. * math.log2(fi / 27.5), 0.), O - 1.001); oi = int(o); ou = o - oi; ou = min(1., max(0., (ou - .6) / .4)); bi = min(max(bi, 0.), B - 1.001); b0 = int(bi); bu = bi - b0; x = ph * 4096.; j = int(x); v = x - j; y = 0.
        for a in range(2):
            wa = ou if a else 1. - ou
            if wa == 0.: continue
            for c in range(2):
                R = T[oi + a, b0 + c]; p0 = R[j]; p1 = R[j + 1]; p2 = R[j + 2]; p3 = R[j + 3]; y += wa * (bu if c else 1. - bu) * (p1 + .5 * v * (p2 - p0 + v * (2 * p0 - 5 * p1 + 4 * p2 - p3 + v * (3 * (p1 - p2) + p3 - p0))))
        out[i] = y


def _bank(spec, levels, nb):
    """Build the table set. spec(h, f0, brightness index) -> complex amplitudes of harmonics h for a note near f0."""
    T = np.zeros((levels, nb, TN + 4))
    for o in range(levels):
        f0 = 27.5 * 2 ** ((o + .5) / 2); H = min(int(19500 / (27.5 * 2 ** ((o + 1) / 2))), TN // 2 - 2); h = np.arange(1, H + 1)
        for b in range(nb): S = np.zeros(TN // 2 + 1, complex); S[1:H + 1] = spec(h, f0, b); w = np.fft.irfft(S, TN) * TN / 2; T[o, b] = np.concatenate([w[-1:], w, w[:3]])
    return T


@lru_cache(None)
def _t_bow():
    """Helmholtz motion at the bridge (sawtooth) through bow width and pressure: brightness 0 flautando .. 4 marcato."""
    def spec(h, f0, b): f = h * f0; fc = (700, 1300, 2300, 3800, 6000)[b]; return -1j / h / np.sqrt(1 + (f / fc) ** 2.6) * (1 + .25 * np.cos(np.pi * h * .11 * 2))
    return _bank(spec, 13, 5)


BELL = dict(  # what the bell lets out, (Hz, dB): the shock-wave source below subtracted from the partials of real sections playing ff, smoothed
    trombone=((55, -30), (80, -27), (105, -24), (140, -20), (185, -16), (250, -13), (330, -8), (440, -3), (580, -4), (770, -4), (1000, -3), (1350, -2), (1800, 0), (2400, -1), (3200, -3), (4200, -5), (5600, -9), (7500, -16), (12000, -30)),
    horn=((80, -26), (140, -18), (250, -9), (330, -7), (440, -2), (580, 0), (770, -1), (1000, -1), (1350, -3), (1800, -4), (2400, -2), (3200, -3), (4200, -5), (5600, -8), (7500, -11), (12000, -26)),
    tuba=((30, -20), (60, -16), (80, -14), (105, -12), (140, -10), (185, -9), (250, -6), (330, -4), (440, -2), (580, 0), (770, 0), (1000, 0), (1350, -2), (1800, -5), (2400, -9), (3200, -15), (4200, -18), (5600, -22), (12000, -40)))


@lru_cache(None)
def _t_brass(kind='trombone'):
    """Lip wave steepening on its way down the bore (weak-shock theory): the louder, the closer to a shock front, the brassier. 0 = p, 6 = cuivre."""
    F = {}; bl = np.array(BELL[kind], float)
    for b, be in enumerate((.05, .25, .45, .62, .79, .95, 1.10)):
        q = np.arange(TN * 2) * TAU / (TN * 2); y = np.zeros(len(q)); g = lambda p: (np.sin(p) + .38 * np.sin(2 * p) + .10 * np.sin(3 * p)) / 1.18
        for _ in range(400): y = .55 * y + .45 * g(q + be * .72 * y)
        F[b] = np.fft.rfft(y) / len(q) * 2
    def spec(h, f0, b): return F[b][h] * db(np.interp(np.log2(h * f0), np.log2(bl[:, 0]), bl[:, 1])) * BLOW[kind]
    return _bank(spec, 13, 7)


@lru_cache(None)
def _t_glottis():
    """Liljencrants-Fant glottal flow derivative for Rd = 2.7 (sleepy) .. .45 (shouted)."""
    F = {}
    for b, Rd in enumerate((2.7, 2.0, 1.4, 1.0, .7, .45)):
        Ra, Rk = (-1 + 4.8 * Rd) / 100, (22.4 + 11.8 * Rd) / 100; Rg = Rk / 4 * (.5 + 1.2 * Rk) / (.11 * Rd - Ra * (.5 + 1.2 * Rk)); tp = 1 / (2 * Rg); te = min(tp * (1 + Rk), .97); ta = min(Ra, 1 - te - .005); wg = np.pi / tp; e = 1 / ta
        for _ in range(60): e = (1 - math.exp(-e * (1 - te))) / ta
        t = (np.arange(TN * 4) + .5) / (TN * 4); lo, hi = -40., 120.
        def wave(a): E = -1 / (math.exp(a * te) * math.sin(wg * te)); return np.where(t < te, E * np.exp(a * t) * np.sin(wg * t), -(np.exp(-e * (t - te)) - math.exp(-e * (1 - te))) / (e * ta))
        for _ in range(70):
            a = (lo + hi) / 2; lo, hi = (a, hi) if wave(a).mean() > 0 else (lo, a)
        F[b] = np.fft.rfft(wave(a)) / (TN * 4) * 2
    return _bank(lambda h, f0, b: F[b][h] / (1 + (h * f0 / 9000) ** 2), 13, 6)


def _players(n, r, spread, jit, vib, vd, rate=(4.8, 6.1)):
    """Pitch wander in cents of one player: tuning error, slow drift, bow/breath jitter, own vibrato that starts when it feels like it."""
    m = n // BLK + 2; sr = SR / BLK; t = np.arange(m) / sr; d = r.normal(0, spread) + spread * .45 * drift(m, .8, r, sr) + jit * drift(m, 11, r, sr)
    if np.ndim(vib) or vib > 0: q = r.uniform(*rate); s = max(0, vd + r.normal(0, .12)); u = np.clip((t - s) / .6, 0, 1); d = d + np.asarray(vib) * r.uniform(.7, 1.3) * u * (1 + .2 * drift(m, 2, r, sr)) * np.sin(TAU * np.cumsum(q * (1 + .05 * drift(m, 1.5, r, sr))) / sr + r.uniform(0, TAU))
    return d


def _cents(n, pts):
    """Block-rate pitch line in cents (absolute, midi*100) from a pitch or a list of (s, pitch) glide points."""
    m = n // BLK + 2; t = np.arange(m) * BLK / SR
    if not isinstance(pts, (list, tuple)): return np.full(m, midi(pts) * 100.)
    p = np.array([(a, midi(b) * 100) for a, b in pts]); return PchipInterpolator(p[:, 0], p[:, 1])(np.clip(t, p[0, 0], p[-1, 0])) if len(p) > 1 else np.full(m, p[0, 1])


def _seat(i, k, lo, hi): return lo + (hi - lo) * ((i + .5) / k) if k > 1 else (lo + hi) / 2


def bowed(p, dur, vel=.6, players=8, env=None, bright=None, seed=0, seats=(-.7, .7), body='cello', vib=16., trem=0., spread=7., att=.10, rel=.22, noise=1., pont=0.):
    """String section. p: pitch, or [(s, pitch)] glissando, or a list of those for divisi (players are dealt round-robin). env [(s, 0..1)];
    trem = bow strokes per second (each player on his own clock); pont = sul ponticello glassiness."""
    voices = p if isinstance(p, list) and p and isinstance(p[0], (list, str, int, float)) and not isinstance(p[0], tuple) else [p]; n = N(dur + rel); m = n // BLK + 2; sr = SR / BLK; t = np.arange(m) / sr; T = _t_bow(); nv = len(voices); desks = [np.zeros((n + 64, 2)) for _ in range(min(6, -(-players // nv)))]
    e = curve(m, env, 'smooth', sr) if env else np.ones(m); base = vel
    for i in range(players):
        r = rng('bow', seed, i); c = _cents(n, voices[i % len(voices)]) + _players(n, r, spread, 2.2, vib, .15 + att); f = 440 * 2 ** ((c / 100 - 69) / 12); late = abs(r.normal(0, .018)) + .002 * i; a_ = att * r.uniform(.8, 1.3)
        g = np.clip((t - late) / a_, 0, 1); g = g * g * (3 - 2 * g) * np.clip((dur + rel * r.uniform(.75, 1.) - t) / rel, 0, 1) ** 1.5; dy = np.clip(e * base * (1 + .05 * drift(m, 3, r, sr)), 0, 1.3)
        if trem:
            ph = np.cumsum(trem * r.uniform(.90, 1.10) * (1 + .10 * drift(m, 5, r, sr))) / sr + r.random(); u = ph % 1; st = np.floor(ph).astype(int); acc = r.uniform(.72, 1.12, st.max() + 3)[st - st.min()]; s = np.minimum(u / .16, 1) * (1 - .55 * u) * acc; g = g * (.16 + .95 * s); dy = dy * (.72 + .45 * s); f = f * 2 ** (3.5 * np.sin(np.pi * st) / 1200)
        b = np.clip(.35 + 3.1 * dy + (bright or 0) + .25 * drift(m, 6, r, sr) + 1.2 * pont, 0, 4); x = np.empty(n); q = np.empty(n); _wt(r.random(), f, b, T, x, q)
        rs = shaped(n, r, (200, -30), (900, -14), (2600, -3), (5200, 0), (9000, -7), (17000, -24)) * (.35 + .65 * (q < .18)) * .022 * noise * (1 + 2.5 * pont); L = np.interp(np.arange(n), np.arange(m) * BLK, g * np.maximum(dy, .02) ** 1.25); x = (x * .30 + rs) * L; x = pan(x, _seat(i, players, *seats) + r.normal(0, .04)); o = desks[(i // nv) % len(desks)]; o[:len(x)] += x[:len(o)]
    x = sum(conv(o[:n], _pair(body, j))[:n] for j, o in enumerate(desks))                                  # every desk its own instrument
    if pont: x = peq(x, ('bell', 3300, 5 * pont, .8), ('lo', 300, -6 * pont, .7))
    return fade(hp(x / math.sqrt(players), 28, 2), .001, .02)


@lru_cache(None)
def _pair(kind, desk=0):
    """One body as two microphones hear it: left and right slightly different, partly correlated."""
    a = body_ir(kind, desk); r = rng('pair', kind, *([desk] if desk else [])); n = len(a); f = np.fft.rfftfreq(2 * n, 1 / SR); A = np.fft.rfft(a, 2 * n); w = np.interp(np.log2(np.maximum(f, 20)), np.log2(np.geomspace(20, 24000, 90)), np.convolve(r.normal(0, 1.5, 94), np.ones(5) / 2.2, 'valid')); o = []
    for k in (1, -1): o.append(np.fft.irfft(A * db(k * w) * np.exp(1j * k * w * .18), 2 * n)[:n])
    return fade(np.stack(o, 1), 0, .05)


BLOW = dict(trombone=1.75, horn=1.45, tuba=1.45)          # makes the three bells equally loud


def brass(p, dur, vel=.8, players=4, env=None, seed=0, seats=(-.35, .45), att=.045, rel=.14, spread=5., vib=0., growl=0., scoop=45., edge=0., dark=0., bell='trombone', bloom=.016):
    """Low brass / horns. Loudness and brassiness are one gesture: the wave steepens as the player leans in, and `bloom` seconds later than the note swells, so that
    every stab opens. growl = flutter tongue; edge pushes toward cuivre; dark = dB taken off above 3 kHz (x4). Below G2 every other player is a tuba."""
    voices = p if isinstance(p, list) and p and isinstance(p[0], (list, str, int, float)) and not isinstance(p[0], tuple) else [p]; n = N(dur + rel); m = n // BLK + 2; sr = SR / BLK; t = np.arange(m) / sr; out = np.zeros((n + 64, 2)); e = curve(m, env, 'smooth', sr) if env else np.ones(m); nv = len(voices)
    for i in range(players):
        r = rng('brass', seed, i); v0 = voices[i % nv]; low = midi(v0[0][1] if isinstance(v0, (list, tuple)) else v0) < 43; T = _t_brass('tuba' if low and bell == 'trombone' and (i // nv) % 2 == 0 else bell); late = abs(r.normal(0, .009)); a_ = att * r.uniform(.8, 1.25); c = _cents(n, voices[i % len(voices)]) + _players(n, r, spread, 2.6, vib, .4, (4.4, 5.4)) - scoop * r.uniform(.5, 1.3) * np.exp(-np.maximum(t - late, 0) / (.35 * a_ + .012)); f = 440 * 2 ** ((c / 100 - 69) / 12)
        g = np.clip((t - late) / a_, 0, 1); g = np.sin(g * np.pi / 2) ** 1.6 * np.clip((dur + rel * r.uniform(.7, 1) - t) / rel, 0, 1) ** 1.6; blat = 1 + .16 * np.exp(-np.maximum(t - late - a_, 0) / .05) * (t > late); dy = np.clip(e * vel * g * blat * (1 + .045 * drift(m, 7, r, sr)), 0, 1.25)
        if growl: ph = np.cumsum(r.uniform(23, 28) * (1 + .06 * drift(m, 4, r, sr))) / sr; dy = dy * (1 - growl * (.5 + .5 * np.sin(TAU * ph + r.uniform(0, 6)))); 
        x = np.empty(n); q = np.empty(n); br = np.clip(dy, 0, 1.1); br = _follow(br, math.exp(-1 / (bloom * sr)), math.exp(-1 / (.05 * sr))) if bloom else br; _wt(r.random(), f, np.clip(6.6 * br ** 1.25 + edge, 0, 6), T, x, q); L = np.interp(np.arange(n), np.arange(m) * BLK, dy ** 1.35)
        ns = shaped(n, r, (150, -14), (500, -2), (1300, 0), (3500, -8), (9000, -26)) * (.5 + .5 * np.cos(TAU * q)) * .008; x = pan((x * .42 + ns) * L, _seat(i, players, *seats) + r.normal(0, .03)); out[:len(x)] += x[:len(out)]
    return fade(peq(hp(out[:n] / math.sqrt(players), 30, 2), ('hi', 3200, -4 * dark, .7)), .001, .02)


# ---- voices --------------------------------------------------------------------------------------------------------------
VOWEL = dict(a=(730, 1150, 2560, 3350, 4000), o=(470, 800, 2550, 3250, 3900), u=(330, 720, 2350, 3150, 3900), e=(480, 1780, 2550, 3400, 4100), i=(290, 2150, 2850, 3500, 4100), m=(250, 950, 2200, 3100, 3900), ae=(660, 1500, 2500, 3400, 4100))
VBW = np.array([85., 95., 130., 190., 260., 380., 480., 600., 800.])
VHI = (4950, 6050, 7300, 9000)               # upper resonances that keep the voice from ending in a wall


def _formants(vow, m, t):
    V = np.array([[s] + list(VOWEL[v]) + list(VHI) for s, v in vow], float); return np.stack([np.interp(t, V[:, 0], V[:, k + 1]) if len(V) > 1 else np.full(m, V[0, k + 1]) for k in range(9)])


@njit(cache=True, fastmath=True)
def _tract(x, F, W):
    """Klatt resonators in cascade, unity gain at DC; F and W per 16-sample block."""
    n = len(x); y = x.copy()
    for k in range(F.shape[0]):
        y1 = 0.; y2 = 0.
        for i in range(n):
            if i % 16 == 0: j = i >> 4; C = -math.exp(-6.283185307 * W[k, j] / 48000.); B = 2 * math.exp(-3.14159265 * W[k, j] / 48000.) * math.cos(6.283185307 * F[k, j] / 48000.); A = 1. - B - C
            v = A * y[i] + B * y1 + C * y2; y2 = y1; y1 = v; y[i] = v
    return y


@lru_cache(None)
def _hpc(size=1.):
    """Higher-pole correction (Klatt): a real tract has endless formants, nine resonators do not. Minimum-phase inverse of the roll-off of a neutral tube."""
    F = 500. * (2 * np.arange(9) + 1) * size; W = VBW * 1.5; m = 4096; x = np.zeros(m); x[0] = 1; y = _tract(x, F[:, None] * np.ones(m), W[:, None] * np.ones(m)); H = todb(np.fft.rfft(y)); f = np.fft.rfftfreq(m, 1 / SR); k = np.maximum(6, (f * .22 / (SR / m)).astype(int)); c = np.concatenate([[0], np.cumsum(H)])
    i = np.arange(len(H)); lo, hi = np.maximum(i - k // 2, 0), np.minimum(i + k // 2 + 1, len(H)); sm = (c[hi] - c[lo]) / (hi - lo); g = -sm + np.interp(2500, f, sm); g = np.where(f < 2500, 0, np.minimum(g, np.interp(6800, f, g))) - 26 * np.clip((f - 8500) / 8000, 0, 1); q = np.fft.irfft(g * math.log(10) / 20, m); q[1:m // 2] *= 2; q[m // 2 + 1:] = 0
    return np.fft.irfft(np.exp(np.fft.rfft(q)), m)[:512] * np.concatenate([np.ones(384), np.linspace(1, 0, 128)])


def choir(p, dur, vel=.5, singers=8, env=None, vowel=((0, 'a'),), seed=0, seats=(-.75, .75), att=.22, rel=.45, size=1., vib=22., spread=9., breath=1., effort=0.):
    """Small wordless choir. p as in bowed(). vowel [(s, 'u'), (s, 'a')] morphs; size scales the vocal tract (1 bass .. 1.18 soprano); effort presses the voice."""
    voices = p if isinstance(p, list) and p and isinstance(p[0], (list, str, int, float)) and not isinstance(p[0], tuple) else [p]; n = N(dur + rel); m = n // BLK + 2; sr = SR / BLK; t = np.arange(m) / sr; out = np.zeros((n + 64, 2)); T = _t_glottis(); e = curve(m, env, 'smooth', sr) if env else np.ones(m)
    Fm = _formants(vowel, m, t)
    for i in range(singers):
        r = rng('choir', seed, i); late = abs(r.normal(0, .035)); a_ = att * r.uniform(.75, 1.35); c = _cents(n, voices[i % len(voices)]) + _players(n, r, spread, 5., vib, .25 + att, (4.7, 6.2)) - 45 * r.uniform(.3, 1.3) * np.exp(-np.maximum(t - late, 0) / .07); f = 440 * 2 ** ((c / 100 - 69) / 12)
        g = np.clip((t - late) / a_, 0, 1); g = g * g * (3 - 2 * g) * np.clip((dur + rel * r.uniform(.7, 1) - t) / rel, 0, 1) ** 1.4; dy = np.clip(e * vel * (1 + .06 * drift(m, 4, r, sr)), .01, 1.2); x = np.empty(n); q = np.empty(n); _wt(r.random(), f, np.clip(1.1 + 3.1 * dy + effort, 0, 5), T, x, q)
        asp = shaped(n, r, (200, -12), (900, -3), (2500, 0), (6000, -5), (12000, -16)) * (.45 + .55 * (q < .5)) * .055 * breath; L = np.interp(np.arange(n), np.arange(m) * BLK, g * dy ** 1.3); k = size * r.uniform(.955, 1.05); F = Fm * k * (1 + .012 * drift(m, 3, r, sr)); F[0] = np.maximum(F[0], f * 1.02); W = VBW[:, None] * np.ones(m) * r.uniform(.9, 1.3)
        x = _tract((x * .30 + asp) * L, F, W); x = pan(x, _seat(i, singers, *seats) + r.normal(0, .05)); out[:len(x)] += x[:len(out)]
    return fade(peq(hp(conv(out[:n] * .36 / math.sqrt(singers), _hpc())[:n], 75, 2), ('bell', 1950, 7.5, .8), ('hi', 7000, -6, .7)), .001, .03)           # real choirs carry 10 dB more around 2 kHz than one vowel does: nobody sings quite the same 'a'


SHOUT = dict(ha=('h', ((0, 'a'),), (0, 260, -180)), yo=('', ((0, 'i'), (.05, 'i'), (.12, 'o')), (-300, 240, -120)), ho=('h', ((0, 'o'),), (-60, 160, -260)), sei=('s', ((0, 'e'), (.09, 'e'), (.2, 'i')), (0, 220, -60)), ya=('', ((0, 'i'), (.04, 'i'), (.10, 'a')), (-250, 300, -200)), iyo=('', ((0, 'i'), (.25, 'i'), (.40, 'o')), (-500, 0, 500)))


def kakegoe(word='ha', vel=.8, p='D4', dur=.20, men=6, seed=0, seats=(-.6, .6)):
    """The drummers' shout: chest voices pressed hard, roughly together. Pitch jumps up into the call and falls away."""
    cons, vow, (c0, c1, c2) = SHOUT[word]; n = N(dur + .30); m = n // BLK + 2; sr = SR / BLK; t = np.arange(m) / sr; out = np.zeros((n + 64, 2)); T = _t_glottis(); Fm = _formants(vow, m, t)
    sib = np.zeros((n + 4096, 2))
    for i in range(men):
        r = rng('shout', seed, word, i); late = abs(r.normal(0, .014)); d = dur * r.uniform(.8, 1.2); q = np.array([(0, c0), (d * .30, c1), (d, c1 * .55 + c2 * .45), (d + .22, c2 - 260)], float); c = midi(p) * 100 + r.normal(0, 130) + PchipInterpolator(q[:, 0], q[:, 1])(np.clip(t - late, 0, d + .22)) + 22 * drift(m, 24, r, sr) + 9 * drift(m, 70, r, sr); f = 440 * 2 ** ((c / 100 - 69) / 12)
        g = np.clip((t - late) / .018, 0, 1) * np.exp(-np.maximum(t - late - d, 0) / .042); x = np.empty(n); q = np.empty(n); _wt(r.random(), f, np.clip(4.5 - 3 * np.maximum(t - late - d, 0) / .2, 1, 5), T, x, q); x *= 1 + .16 * np.interp(np.arange(n), np.arange(m) * BLK, drift(m, 80, r, sr))
        asp = shaped(n, r, (300, -10), (1200, 0), (3000, -2), (7000, -8), (14000, -20)); h = (1.1 * np.exp(-np.maximum(t - late, 0) / .024) if cons == 'h' else .22 * np.exp(-np.maximum(t - late, 0) / .03)) + .13 * g; L = np.interp(np.arange(n), np.arange(m) * BLK, g * vel); F = Fm * r.uniform(.95, 1.06) * (1 + np.array([.10, .04, .02, 0, 0, 0, 0, 0, 0])[:, None]); F[0] = np.maximum(F[0], f * 1.02)
        x = x * .34 * L + asp * .10 * np.interp(np.arange(n), np.arange(m) * BLK, h * (t > late * .5)) * vel; x = _tract(x, F, VBW[:, None] * np.ones(m) * 1.25)
        if cons == 's': w = N(.07); k = N(late); z = pan(shaped(w, r, (2500, -26), (5200, -3), (7500, 0), (12000, -9)) * np.hanning(w) * .006 * vel, _seat(i, men, *seats)); sib[k:k + len(z)] += z; x = np.roll(x, N(.045)) * (np.arange(n) > N(.045))
        x = pan(x, _seat(i, men, *seats) + r.normal(0, .05)); out[:len(x)] += x[:len(out)]
    return fade(hp(conv(out[:n] * .36 / math.sqrt(men), _hpc())[:n] + sib[:n] / math.sqrt(men), 110, 2), .001, .05)


# ======================================================================================================================
#  the hall
# ======================================================================================================================
HALLS = dict(  # room (width, length, height) m, listener, source spread, extra pre-delay s, early share of the energy, T60 by octave 63 Hz .. 16 kHz
    room=((9., 13., 4.8), (4.5, 4.2, 1.9), 1.5, 0., .55, (.75, .72, .66, .60, .56, .50, .42, .32, .20)),
    hall=((19., 34., 12.), (9.5, 11., 3.2), 3.6, .012, .34, (2.5, 2.65, 2.55, 2.35, 2.15, 1.85, 1.40, .90, .48)),
    temple=((30., 58., 21.), (15., 18., 4.), 5., .030, .18, (4.6, 5.4, 5.6, 5.2, 4.6, 3.6, 2.35, 1.3, .65)))
OCT = 62.5 * 2. ** np.arange(9)


@lru_cache(None)
def hall_ir(kind='hall', seed=0):
    """True-stereo impulse response: [source side][time, ear]. Early part: image sources of a shoebox through an ORTF-like pair, every bounce losing some
    treble. Late part: Gaussian noise whose every third-octave dies at its own rate, coherent between the ears at low frequency like a real diffuse field.
    Unit energy: a send of 0 dB makes the wet signal as loud as the dry one."""
    dim, ear, sp, pre, share, rt = HALLS[kind]; r = rng('hall', kind, seed); cp = os.path.join(ROOT, 'build', 'cache', f"score_ir_{kind}_{rng(str(HALLS[kind]), 'v3').integers(1 << 40):x}.npy")
    if os.path.exists(cp): return list(np.load(cp))
    n = N(max(rt) * 1.15 + .1); t = tt(n); out = []; f = np.fft.rfftfreq(2 * n, 1 / SR); lf = np.log2(np.maximum(f, 20)); edges = np.log2(np.geomspace(35, 19000, 30)); co = np.sinc(2 * f * .22 / 343); ca, cb = np.sqrt((1 + np.abs(co)) / 2), np.sqrt((1 - np.abs(co)) / 2)
    n1, n2 = (np.fft.rfft(r.standard_normal(n), 2 * n) for _ in range(2)); late = []
    for sg_ in (1, -1):
        Y = n1 * ca + sg_ * n2 * cb; y = np.zeros(n)
        for i in range(len(edges) - 1):                                     # triangular bands, sum to one
            c = edges[i]; w = edges[1] - edges[0]; M = np.clip(1 - np.abs(lf - c) / w, 0, 1); q = np.interp(c, np.log2(OCT), rt); tone = np.interp(c, np.log2([40, 90, 160, 1000, 3000, 8000, 16000]), [-14, -4, 0, 0, -2.5, -8, -15]); y += np.fft.irfft(Y * M, 2 * n)[:n] * np.exp(-6.9078 * t / q) * db(tone)
        late.append(y)
    late = np.stack(late, 1); t0 = pre + .018; late *= (np.clip((t - t0) / .06, 0, 1) ** 1.2)[:, None]
    for side in (-1, 1):
        src = np.array([dim[0] / 2 + side * sp, dim[1] * .74, 1.6]); E = np.zeros((n, 2)); d0 = np.linalg.norm(src - ear); buckets = {}; rg = range(-4, 5)
        for ix in rg:
            for iy in rg:
                for iz in rg:
                    k = abs(ix) + abs(iy) + abs(iz)
                    if k == 0 or k > 6: continue
                    q = np.array([(ix * dim[0] + (src[0] if ix % 2 == 0 else dim[0] - src[0])), (iy * dim[1] + (src[1] if iy % 2 == 0 else dim[1] - src[1])), (iz * dim[2] + (src[2] if iz % 2 == 0 else dim[2] - src[2]))]) - ear; d = np.linalg.norm(q); td = (d - d0) / 343 + pre * .5
                    if td > .13 or td <= 0: continue
                    az = math.atan2(q[0], q[1]); g = .80 ** k * d0 / d * r.uniform(.75, 1.15)
                    for e, a0 in enumerate((-.96, .96)): j = td + (.5 + .5 * math.cos(az - a0)) * 0 + (.085 * -math.sin(az) * (1 if e else -1)) / 343; B = buckets.setdefault(min(k, 6), np.zeros((n, 2))); i = max(j, 0) * SR; b = int(i); u = i - b; h = g * (.5 + .5 * math.cos(az - a0)); B[b, e] += h * (1 - u); B[b + 1, e] += h * u
        for k, B in buckets.items(): E += lp(B, 15000 * .74 ** k, 1)
        E = hp(E, 90, 1); dif = np.exp(-tt(N(.004)) / .0011) * r.standard_normal(N(.004)); dif[0] = 2.2; E = sg.lfilter(dif / np.sqrt((dif ** 2).sum()), [1.], E, axis=0); L = late if side < 0 else late[:, ::-1]; E *= math.sqrt(share / (E ** 2).sum() * 2); L = L * math.sqrt((1 - share) / (L ** 2).sum() * 2); h = E + L; h[-N(.2):] *= np.linspace(1, 0, N(.2))[:, None]; out.append(h)
    os.makedirs(os.path.dirname(cp), exist_ok=True); np.save(cp + f'.{os.getpid()}.npy', np.stack(out)); os.replace(cp + f'.{os.getpid()}.npy', cp); return out


def reverb(x, kind='hall'):
    """Wet signal only, full length."""
    if x.ndim == 1: x = np.stack([x, x], 1) * math.sqrt(.5)
    a, b = hall_ir(kind); return (sg.oaconvolve(x[:, :1], a, axes=0) + sg.oaconvolve(x[:, 1:], b, axes=0)) * math.sqrt(.5)


# ======================================================================================================================
#  tape and light: transformations and tension
# ======================================================================================================================
@njit(cache=True, fastmath=True)
def _read(x, pos):
    n = len(x); o = np.zeros(len(pos))
    for i in range(len(pos)):
        k = int(pos[i]); u = pos[i] - k
        if k < 1 or k > n - 3: continue
        a, b, c, d = x[k - 1], x[k], x[k + 1], x[k + 2]; o[i] = b + .5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))
    return o


def read_at(x, pos):
    """Play x at arbitrary (fractional) sample positions."""
    return _read(np.ascontiguousarray(x), pos) if x.ndim == 1 else np.stack([_read(np.ascontiguousarray(x[:, c]), pos) for c in range(x.shape[1])], 1)


def tape_stop(x, at, stop=.9, out=1.2):
    """From `at` seconds on, playback speed falls to nothing: pitch and time sink together. Returns a signal of the same length."""
    n = len(x); t = np.maximum(tt(n) - at, 0); v = np.where(tt(n) < at, 1., np.clip(1 - t / stop, 0, 1) ** 1.6); pos = np.cumsum(v) - v[0]; y = read_at(x, pos); g = np.clip(1 - np.maximum(t - stop * .35, 0) / (out - stop * .35), 0, 1) ** 1.5; return y * (g if x.ndim == 1 else g[:, None])


def wobble(x, cents_=10., rate=.6, seed=0):
    """Slow random pitch sway, as if heard through moving water."""
    n = len(x); r = rng('wob', seed); d = np.cumsum(drift(n, rate * 2, r) * (cents_ / 1200 * math.log(2))); return read_at(x, np.arange(n) + d - np.linspace(d[0], d[-1], n) + 4)


def freeze(x, dur, win=.18, seed=0):
    """Extreme spectral stretch: the magnitudes of x laid out over `dur` seconds with fresh random phases. A frozen instant."""
    r = rng('freeze', seed); x = x if x.ndim == 2 else np.stack([x, x], 1); w = 2 * (N(win) // 2); n = N(dur); hop = w // 4; o = np.zeros((n + 2 * w, 2)); q = np.sqrt(np.hanning(w)); p = np.concatenate([np.zeros((w // 2, 2)), x, np.zeros((w, 2))]); k = (n + w) // hop
    for i in range(k): a = int(i / k * max(len(x) - w // 4, 1)); X = np.abs(np.fft.rfft(p[a:a + w] * q[:, None], axis=0)); ph = r.uniform(0, TAU, (len(X), 1)) + r.uniform(-.9, .9, X.shape); o[i * hop:i * hop + w] += np.fft.irfft(X * np.exp(1j * ph), w, axis=0) * q[:, None]
    return fade(o[w // 2:w // 2 + n] * .5, .05, .1)


def reverse_swell(x, kind='hall', length=2., curve_=1.):
    """The reverberation of a sound, played backwards, so that it inhales into the sound itself. Starts from the moment the hall is fullest, so the swell never sags before it arrives; ends exactly at the last sample."""
    y = reverb(x, kind); w = N(.05); e = np.convolve((y[:N(.6)] ** 2).sum(1), np.ones(w) / w, 'valid'); y = y[int(np.argmax(e)):][:N(length)]; m = N(length); y = np.concatenate([y, np.zeros((m - len(y), 2))]) if len(y) < m else y; y = y[::-1] * (np.linspace(0, 1, m) ** curve_)[:, None]; return fade(y, .02, .004)


def riser(dur, lo=180., hi=5200., seed=0, q=2.2, power=2.4, air=.4):
    """Breath of the machine: noise swept upward through two resonances, swelling to its last sample."""
    n = N(dur); u = np.linspace(0, 1, n); o = []
    for c in range(2): r = rng('riser', seed, c); x = r.standard_normal(n); f = lo * (hi / lo) ** (u ** 1.35); y = svf(x, f, q, 'bp') + .6 * svf(x, f * 1.52, q * 1.6, 'bp') + air * svf(x, np.maximum(f * 2.2, 3000), .8, 'bp') * u; o.append(y)
    return fade(np.stack(o, 1) * (u ** power)[:, None] * .22, .01, .006)


def endless(dur, direction=-1, rate=.16, base=36., octaves=6, seed=0, center=3.0, width=1.25):
    """Risset glissando of soft bowed-like tones: always sinking (or rising), never arriving. rate in octaves per second."""
    n = N(dur); m = n // BLK + 3; t = np.arange(m) * BLK / SR; o = np.zeros((n, 2))
    for k in range(octaves):
        for c, det in enumerate((-4., 4.)):
            r = rng('endless', seed, k, c); p = (k + direction * rate * t + octaves * 4) % octaves; f = base * 2 ** p * 2 ** ((det + 4 * drift(m, 3, r, SR / BLK)) / 1200); a = np.exp(-.5 * ((p - center) / width) ** 2) * np.clip(np.minimum(p, octaves - p) / .3, 0, 1); h = np.arange(1, 9)[:, None]; A = a * h ** -1.4 * np.exp(-(h * f / 1500) ** 1.2); x = np.empty(n); q = np.empty(n); _harmonics(n, f, np.ascontiguousarray(A), np.zeros(8), x, q); o[:, c] += x
    return o * .16


@lru_cache(None)
def zither_halo(seed=0):
    """The other twelve strings: a resonant cloud of every open string of the koto, for convolution."""
    r = rng('halo', seed); n = N(3.2); f = []; a = []; d = []
    for p in ('D3', 'G3', 'A3', 'Bb3', 'D4', 'Eb4', 'G4', 'A4', 'Bb4', 'D5', 'Eb5', 'G5', 'A5'):
        for h in range(1, 7): q = hz(p) * h * 2 ** (r.normal(0, 2) / 1200); f.append(q); a.append(h ** -.9 * r.uniform(.6, 1.2)); d.append(3. / (1 + (q / 1700) ** 1.4))
    f, a, d = map(np.array, (f, a, d)); o = np.stack([modal(n, f, a, d, r.uniform(0, TAU, len(f))) for _ in range(2)], 1); return fade(o / np.sqrt((o ** 2).sum() / 2), .006, .3)


def limiter(x, ceiling=-1.2, look=.004, release=.09):
    """Gain curve (n,) of a look-ahead true-peak limiter."""
    n = len(x); p = np.zeros(n)
    for i in range(0, n, SR * 8): a = max(0, i - 128); b = min(n, i + SR * 8 + 128); y = np.abs(sg.resample_poly(x[a:b], 4, 1, axis=0)).max(1); y = y[:(len(y) // 4) * 4].reshape(-1, 4).max(1); e = min(b, a + len(y)) - a; p[a:a + e] = np.maximum(p[a:a + e], y[:e])
    from scipy.ndimage import minimum_filter1d
    c = float(db(ceiling)); g = np.minimum(1., c / np.maximum(p, 1e-9)); m = N(look) | 1; g = minimum_filter1d(g, 2 * m + 1); g = _release(g, math.exp(-1 / (release * SR))); w = np.hanning(m + 2); return np.minimum(1., np.convolve(np.pad(g, m // 2 + 1, mode='edge'), w / w.sum(), 'same')[m // 2 + 1:m // 2 + 1 + n])


@njit(cache=True)
def _release(g, k):
    y = np.empty(len(g)); s = 1.
    for i in range(len(g)): s = g[i] if g[i] < s else 1. - (1. - s) * k if 1. - (1. - s) * k < g[i] else g[i]; y[i] = s
    return y


def glue(x, thr=-11., ratio=1.6, att=.025, rel=.18, knee=8.):
    """Gain curve (n,) of a gentle bus compressor reading K-weighted level, so sub bass does not pump the orchestra."""
    y = (k_weight(x) ** 2).sum(1); e = _follow(y, math.exp(-1 / (att * SR)), math.exp(-1 / (rel * SR))); L = 10 * np.log10(e + 1e-12) - .69; o = L - thr; o = np.where(o < -knee / 2, 0, np.where(o > knee / 2, o, (o + knee / 2) ** 2 / (2 * knee))); return db(-o * (1 - 1 / ratio))


@njit(cache=True, fastmath=True)
def _follow(p, a, r):
    y = np.empty(len(p)); s = 0.
    for i in range(len(p)): k = a if p[i] > s else r; s = p[i] + k * (s - p[i]); y[i] = s
    return y

# ======================================================================================================================
#  measurement: the ears of someone who cannot hear
# ======================================================================================================================
def k_weight(x):
    """ITU-R BS.1770-4 K-weighting (exact 48 kHz coefficients)."""
    x = sg.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1., -1.69065929318241, .73248077421585], x, axis=0); return sg.lfilter([1., -2., 1.], [1., -1.99004745483398, .99007225036621], x, axis=0)


def lufs_blocks(x, win=.4, hop=.1):
    """Loudness of every block of `win` seconds: momentary (.4) or short-term (3.)."""
    y = k_weight(x if x.ndim == 2 else np.stack([x, x], 1) * math.sqrt(.5)); p = np.concatenate([[0.], np.cumsum((y ** 2).sum(1))]); w, h = N(win), N(hop); i = np.arange(0, max(1, len(y) - w + 1), h); return -.691 + 10 * np.log10((p[np.minimum(i + w, len(y))] - p[i]) / w + 1e-12)


def lufs(x):
    """Integrated loudness, gated at -70 LUFS absolute and -10 LU relative."""
    L = lufs_blocks(x); L = L[L > -70]
    if not len(L): return -120.
    m = lambda q: -.691 + 10 * np.log10(np.mean(10 ** ((q + .691) / 10))); return float(m(L[L > m(L) - 10]))


def true_peak(x):
    """Inter-sample peak in dBTP, 4x oversampled."""
    p = 0.
    for i in range(0, len(x), SR * 10): p = max(p, float(np.max(np.abs(sg.resample_poly(x[max(0, i - 256):i + SR * 10 + 256], 4, 1, axis=0)))))
    return 20 * math.log10(p + 1e-12)


def third_octaves(x, lo=25., hi=18000.):
    """1/3-octave band levels in dB (power sum of both channels)."""
    x = x if x.ndim == 2 else x[:, None]; f, P = sg.welch(x, SR, nperseg=min(16384, len(x)), axis=0); P = P.sum(1); c = 1000 * 2 ** (np.arange(-17, 14) / 3); c = c[(c >= lo) & (c <= hi)]; df = f[1] - f[0]
    return c, np.array([10 * np.log10(np.interp(np.linspace(q * 2 ** (-1 / 6), q * 2 ** (1 / 6), 24), f, P).mean() * (q * (2 ** (1 / 6) - 2 ** (-1 / 6))) + 1e-20) for q in c])


def pitch_track(x, lo=50., hi=2400., win=.046, hop=.005, thr=.15):
    """YIN fundamental track: times, Hz (nan where unvoiced)."""
    x = x if x.ndim == 1 else x.mean(1); w = N(max(win, 2.2 / lo)); tmax = min(int(SR / lo) + 2, w - 2); tmin = max(2, int(SR / hi)); T, F = [], []; m = int(2 ** math.ceil(math.log2(2 * w + tmax)))
    for i in range(0, max(1, len(x) - 2 * w), N(hop)):
        s = x[i:i + 2 * w]; a = s[:w]; e = np.concatenate([[0.], np.cumsum(s * s)]); c = np.fft.irfft(np.fft.rfft(s, m) * np.conj(np.fft.rfft(a, m)), m)[:tmax]; k = np.arange(tmax); d = e[w] + e[k + w] - e[k] - 2 * c; d[0] = 0
        q = np.ones(tmax); q[1:] = d[1:] * k[1:] / np.maximum(np.cumsum(d[1:]), 1e-20); T.append((i + w) / SR); b = np.where(q[tmin:] < thr)[0]
        if not len(b) or e[w] < 1e-9 * w: F.append(np.nan); continue
        j = b[0] + tmin
        while j + 1 < tmax and q[j + 1] < q[j]: j += 1
        if 1 < j < tmax - 1: A, B, C = q[j - 1:j + 2]; j = j + .5 * (A - C) / (A - 2 * B + C + 1e-20)
        F.append(SR / j)
    return np.array(T), np.array(F)


def cents(f, ref): return 1200 * np.log2(np.asarray(f, float) / ref)


def partials(x, t0=.05, dur=.5, k=12, lo=30., hi=16000.):
    """Strongest spectral peaks [(Hz, dB re strongest)] in a Hann-windowed slice, parabolic interpolation."""
    x = x if x.ndim == 1 else x.mean(1); s = x[N(t0):N(t0) + N(dur)]; m = 2 ** int(math.ceil(math.log2(len(s))) + 2); Y = todb(np.fft.rfft(s * np.hanning(len(s)), m)); f = SR / m; i = sg.find_peaks(Y, distance=max(1, int(1.5 / dur / f)))[0]; i = i[(i * f > lo) & (i * f < hi)]; i = i[np.argsort(-Y[i])][:k]
    o = [(float((j + .5 * (Y[j - 1] - Y[j + 1]) / (Y[j - 1] - 2 * Y[j] + Y[j + 1])) * f), float(Y[j])) for j in i]; top = max([q[1] for q in o] or [0]); return sorted((round(a, 2), round(b - top, 1)) for a, b in o)


def decay_time(x, f=None, bw=.12, t0=.02, span=25.):
    """T60 from the first `span` dB of decay after t0; around frequency f if given."""
    x = x if x.ndim == 1 else x.mean(1); y = bp(x, f * (1 - bw), f * (1 + bw)) if f else x; e = np.convolve(y * y, np.ones(N(.02)) / N(.02), 'same'); e = 10 * np.log10(e + 1e-14); i = N(t0); i += int(np.argmax(e[i:i + N(.1)])); j = np.where(e[i:] < e[i] - span)[0]; j = i + (j[0] if len(j) else len(e) - i - 1); t = np.arange(i, j) / SR
    if len(t) < 100: return float('nan')
    p = np.polyfit(t, e[i:j], 1); return float(-60 / p[0])


class Fig:
    """Tiny plotting kit on top of PIL."""
    INK, DIM, COL = (225, 222, 214), (74, 76, 86), [(242, 169, 59), (92, 184, 228), (231, 92, 74), (138, 206, 104), (201, 138, 230), (240, 220, 130)]

    def __init__(s, w=1500, h=900):
        from PIL import Image, ImageDraw, ImageFont
        s.im = Image.new('RGB', (w, h), (18, 19, 24)); s.d = ImageDraw.Draw(s.im); s.f = {k: ImageFont.load_default(size=k) for k in (11, 12, 13, 15, 18)}; s.Image = Image

    def axes(s, box, x, y, title='', xlog=False, ylog=False, xt=None, yt=None, xf='{:g}', yf='{:g}'):
        s.b, s.x, s.y, s.xl, s.yl = box, x, y, xlog, ylog; X, Y, W, H = box; s.d.rectangle([X, Y, X + W, Y + H], outline=s.DIM)
        for v in (xt if xt is not None else np.linspace(*x, 9)):
            if min(x) <= v <= max(x): p = s.px(v); s.d.line([p, Y, p, Y + H], fill=(44, 46, 54)); s.d.text((p, Y + H + 3), xf.format(v), font=s.f[11], fill=(150, 150, 158), anchor='ma')
        for v in (yt if yt is not None else np.linspace(*y, 7)):
            if min(y) <= v <= max(y): p = s.py(v); s.d.line([X, p, X + W, p], fill=(44, 46, 54)); s.d.text((X - 5, p), yf.format(v), font=s.f[11], fill=(150, 150, 158), anchor='rm')
        s.d.text((X + 4, Y - 18), title, font=s.f[13], fill=s.INK); return s

    def _m(s, v, r, lg): a, b = r; return (np.log(np.maximum(v, 1e-9) / a) / math.log(b / a)) if lg else (np.asarray(v, float) - a) / (b - a)
    def px(s, v): return s.b[0] + float(s._m(v, s.x, s.xl)) * s.b[2]
    def py(s, v): return s.b[1] + s.b[3] - float(s._m(v, s.y, s.yl)) * s.b[3]

    def line(s, x, y, c=0, w=1):
        X, Y, W, H = s.b; x = X + s._m(np.asarray(x), s.x, s.xl) * W; y = Y + H - np.clip(s._m(np.asarray(y), s.y, s.yl), -.01, 1.01) * H; ok = np.isfinite(x) & np.isfinite(y) & (x >= X - 1) & (x <= X + W + 1); run = []
        for a, b, o in zip(x, y, ok):
            if o: run.append((float(a), float(b)))
            if (not o or len(run) > 4000) and len(run) > 1: s.d.line(run, fill=s.COL[c % 6] if isinstance(c, int) else c, width=w); run = [run[-1]] if o else []
            if not o: run = []
        if len(run) > 1: s.d.line(run, fill=s.COL[c % 6] if isinstance(c, int) else c, width=w)

    def marks(s, xs, labels=None, c=(120, 200, 255), rows=1):
        X, Y, W, H = s.b
        for i, v in enumerate(xs):
            if min(s.x) <= v <= max(s.x): p = s.px(v); s.d.line([p, Y, p, Y + H], fill=c); labels and s.d.text((p + 2, Y + 2 + 12 * (i % rows)), str(labels[i]), font=s.f[11], fill=c)

    def text(s, x, y, t, k=13, c=None): s.d.text((x, y), t, font=s.f[k], fill=c or s.INK)

    def wave(s, box, x, title='', t0=0., t1=None, lim=None):
        x = x if x.ndim == 1 else x.mean(1); t1 = t1 or len(x) / SR; y = x[N(t0) if t0 else 0:N(t1)]; lim = lim or float(np.abs(y).max() + 1e-9); s.axes(box, (t0, t1), (-lim, lim), title, yt=[-lim, 0, lim], yf='{:.2f}', xf='{:.3g}'); X, Y, W, H = box; k = max(1, len(y) // W)
        if k < 3: s.line(t0 + np.arange(len(y)) / SR, y); return
        m = len(y) // k; q = y[:m * k].reshape(m, k)
        for i, (a, b) in enumerate(zip(q.min(1), q.max(1))): p = X + i * W / m; s.d.line([p, s.py(b), p, s.py(a)], fill=s.COL[0])

    def spec(s, box, x, title='', t0=0., t1=None, lo=40., hi=20000., rng_=(-90, 0), nfft=4096, ref=None, marks=None, labels=None, rows=1):
        """Log-frequency spectrogram, dB re its own maximum (or ref)."""
        import cv2
        x = x if x.ndim == 1 else x.mean(1); t1 = t1 or len(x) / SR; X, Y, W, H = box; hop = max(16, int((t1 - t0) * SR / W)); p = np.concatenate([np.zeros(nfft // 2), x, np.zeros(nfft)]); c = (N(t0) if t0 else 0) + (np.arange(W) + .5) * (t1 - t0) * SR / W; w = np.hanning(nfft) / nfft * 4; S = np.zeros((nfft // 2 + 1, W), np.float32)
        for i in range(0, W, 256): k = np.clip(c[i:i + 256].astype(int), 0, len(p) - nfft - 1); S[:, i:i + 256] = np.abs(np.fft.rfft(p[k[:, None] + np.arange(nfft)] * w, axis=1)).T
        f = lo * (hi / lo) ** ((np.arange(H)[::-1] + .5) / H); D = todb(np.stack([np.interp(f, np.arange(nfft // 2 + 1) * SR / nfft, S[:, i]) for i in range(W)], 1)); ref = D.max() if ref is None else ref; u = np.clip((D - ref - rng_[0]) / (rng_[1] - rng_[0]), 0, 1)
        s.im.paste(s.Image.fromarray(cv2.applyColorMap((u * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]), (X, Y)); s.b, s.x, s.y, s.xl, s.yl = box, (t0, t1), (lo, hi), False, True; s.d.rectangle([X, Y, X + W, Y + H], outline=s.DIM)
        for v in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
            if lo <= v <= hi: q = s.py(v); s.d.line([X, q, X + 6, q], fill=s.INK); s.d.text((X - 5, q), f'{v if v < 1000 else str(v // 1000) + "k"}', font=s.f[11], fill=(150, 150, 158), anchor='rm')
        for v in np.linspace(t0, t1, 11): q = s.px(v); s.d.line([q, Y + H - 5, q, Y + H], fill=s.INK); s.d.text((q, Y + H + 3), f'{v:.2f}', font=s.f[11], fill=(150, 150, 158), anchor='ma')
        s.d.text((X + 4, Y - 18), title, font=s.f[13], fill=s.INK); marks is not None and s.marks(marks, labels, rows=rows); return S

    def spectrum(s, box, xs, title='', lo=30., hi=20000., y=(-90, 0), labels=None, dur=None, t0=0.):
        s.axes(box, (lo, hi), y, title, xlog=True, xt=[50, 100, 200, 500, 1000, 2000, 5000, 10000]); top = None
        for i, x in enumerate(xs if isinstance(xs, (list, tuple)) else [xs]):
            x = x if x.ndim == 1 else x.mean(1); q = x[N(t0) if t0 else 0:][:N(dur) if dur else None]; m = 2 ** int(math.ceil(math.log2(len(q))) + 1); D = todb(np.fft.rfft(q * np.hanning(len(q)), m)); f = np.arange(len(D)) * SR / m; k = (f > lo) & (f < hi); top = D[k].max() if top is None else top
            e = np.unique(np.geomspace(1, len(D) - 1, 1600).astype(int)); s.line(f[e[:-1]], np.maximum.reduceat(D, e[:-1]) - top, i); labels and s.text(box[0] + 10 + 170 * i, box[1] + 4, labels[i], 12, s.COL[i % 6])

    def env(s, box, x, title='', t0=0., t1=None, y=(-80, 0), ref=None):
        x = x if x.ndim == 1 else x.mean(1); t1 = t1 or len(x) / SR; q = x[N(t0) if t0 else 0:N(t1)]; w = N(.004); m = len(q) // w; e = 10 * np.log10((q[:m * w].reshape(m, w) ** 2).mean(1) + 1e-14); s.axes(box, (t0, t1), y, title); s.line(t0 + (np.arange(m) + .5) * w / SR, e - (e.max() if ref is None else ref))

    def save(s, p): os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True); s.im.save(p); print(p, s.im.size)


def sheet(path, x, name='', t1=None, attack=.03, lo=40.):
    """Standard analysis sheet of one sound."""
    F = Fig(1500, 860); F.spec((60, 30, 900, 380), x, f'{name}   {len(x) / SR:.2f}s  peak {todb(np.abs(x).max()):.1f} dBFS  {lufs(x):.1f} LUFS', t1=t1, lo=lo); F.wave((1020, 30, 460, 170), x, 'waveform', t1=t1); F.wave((1020, 240, 460, 170), x, f'first {attack * 1000:.0f} ms', 0, attack)
    F.env((60, 450, 900, 170), x, 'level, dB', t1=t1); F.spectrum((60, 665, 900, 165), [x[:N(.06)], x[N(.10):N(.40)] if len(x) > N(.3) else x], 'spectrum', labels=['first 60 ms', '100-400 ms'], lo=lo); p = partials(x, .03, min(.5, len(x) / SR * .7), 14)
    for i, (f, a) in enumerate(p): F.text(1020 + 240 * (i // 7), 450 + 20 * (i % 7), f'{f:9.1f} Hz  {a:6.1f} dB', 12)
    F.text(1020, 610, 'T60 ' + '  '.join(f'{q:.0f}Hz {decay_time(x, q):.2f}s' for q, _ in sorted(sorted(p, key=lambda z: -z[1])[:5])), 11); F.save(path)


# ======================================================================================================================
#  audition:  python src/audio/instruments.py [names]      one WAV and one analysis sheet per instrument, plus a table of tuning, decay and level
# ======================================================================================================================
AUDITION = dict(
    odaiko=lambda: mix(odaiko(.95), (odaiko(.5, seed=1), 2.2), (odaiko(.75, seed=2), 3.4)), nagado=lambda: mix(nagado(.9), (nagado(.4, seed=1), .8), (nagado(.65, seed=2), 1.2)), shime=lambda: mix(shime(.9), (shime(.4, seed=1), .3), (shime(.6, seed=2), .5)), ka=lambda: mix(ka(.8), (ka(.5, 1), .4)),
    hyoshigi=lambda: hyoshigi(.9), kane=lambda: mix(kane(.6), (kane(.6, 1, False), 1.)), chappa=lambda: chappa(.7), tamtam=lambda: tamtam(.9, 8.), bonsho=lambda: bonsho(.8, dur=10.), rin=lambda: rin(.7, dur=8.), subboom=lambda: subboom(.9),
    koto=lambda: mix(*((koto(p, .6, 3., seed=i)[0], i * .5) for i, p in enumerate(('D4', 'A4', 'Bb4', 'A4', 'D5')))), shamisen=lambda: mix(*((shamisen(p, .85, .7, i), i * .375) for i, p in enumerate(('D4', 'A4', 'Bb4', 'A4', 'D5')))), biwa=lambda: biwa('D2', .9), pizz=lambda: mix(*((pizz(p, .6, i), i * .5) for i, p in enumerate(('D3', 'Eb3', 'D3', 'Ab2')))),
    shaku=lambda: shaku([(0, 'D4', .45, dict(scoop=170)), (1., 'A4', .6, dict(vib=26, vd=.5)), (2.4, 'Bb4', .7, dict(scoop=60, vib=20)), (3.6, 'A4', .5, {}), (4.2, 'D4', .45, dict(vib=30))], 6.)[0], muraiki=lambda: shaku([(0, 'A5', 1., dict(scoop=400, mura=1.))], 1.)[0],
    strings=lambda: bowed(['D2', 'A2', 'D3', 'F#3', 'A3'], 3., .6, 14, att=.5), tremolo=lambda: bowed(['D3', 'Eb3', 'A3'], 2., .9, 14, trem=13., pont=.3, body='viola', vib=0), brass=lambda: brass(['D2', 'A2', 'D3', 'A3'], 2., 1., 8, env=[(0, .2), (2., 1.1)], att=.1), stab=lambda: brass(['D2', 'A2', 'D3', 'Eb3'], .25, 1., 9, att=.013),
    choir=lambda: choir(['D3', 'A3', 'D4', 'F#4'], 3., .5, 14, vowel=((0, 'u'), (1.5, 'a'))), kakegoe=lambda: mix(*((kakegoe(w, .85, seed=i), i * .6) for i, w in enumerate(SHOUT))))


def _tuning():
    """Median pitch error (cents) and T60 of the pitched instruments across their range."""
    for nm, fn, ps in (('koto', lambda p: koto(p, .6, 2., seed=2, scrape=0)[0], ('D3', 'A3', 'D4', 'A4', 'D5', 'A5', 'D6')), ('shamisen', lambda p: shamisen(p, .85, .9, 2), ('D3', 'A3', 'D4', 'G4', 'A4', 'Bb4', 'D5', 'Eb5')), ('biwa', lambda p: biwa(p, .9, 2.), ('D2', 'A2')), ('pizz', lambda p: pizz(p, .6, 2), ('Ab2', 'D3', 'Eb3')),
                       ('shaku', lambda p: shaku([(0, p, .6, {})], 1.4, 2)[0], ('D4', 'A4', 'Bb4', 'D5', 'A5', 'D6')), ('bowed', lambda p: bowed(p, 1.2, .6, 6, vib=0), ('D2', 'A2', 'D3', 'A4')), ('brass', lambda p: brass(p, 1., .9, 4), ('D2', 'D3', 'A3', 'D4')), ('choir', lambda p: choir(p, 1.2, .5, 6, vib=0), ('D3', 'A3', 'D4', 'A4'))):
        o = []
        for p in ps: x = fn(p); f0 = hz(p); T, F = pitch_track(lp(x, f0 * 3, 4)[N(.18):N(.9)], f0 * .8, f0 * 1.25, win=.07, thr=.3); F = F[np.isfinite(F)]; o.append(f'{p} {np.median(cents(F, f0)):+.1f}c' + (f'/{decay_time(x, f0):.2f}s' if nm in ('koto', 'shamisen', 'biwa', 'pizz') else '') if len(F) else f'{p} ?')
        print(f'  {nm:9s}', '  '.join(o))


if __name__ == '__main__':
    import soundfile as sf
    d = os.path.join(ROOT, 'build', 'audio', 'score', 'audition'); os.makedirs(d, exist_ok=True); names = [a for a in sys.argv[1:] if a in AUDITION] or list(AUDITION); print('tuning'); _tuning()
    for nm in names: x = AUDITION[nm](); sf.write(os.path.join(d, nm + '.wav'), x.astype(np.float32), SR, subtype='FLOAT'); sheet(os.path.join(d, nm + '.png'), x, nm)
