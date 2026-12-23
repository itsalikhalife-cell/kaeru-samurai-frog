#!/usr/bin/env python3
"""KAERU re-recording mix: four families of the score + five groups of foley -> build/audio/mix.wav

    .venv/bin/python src/audio/mix.py                 mix, measure, report (build/audio/mix_report.txt / .json) and draw build/audio/mix.png, mix_fight.png
    .venv/bin/python src/audio/mix.py --foley         render the foley first (add --blind to keep Blender out of it, see foley.py)
    .venv/bin/python src/audio/mix.py --lufs -16      other loudness target (default -14 LUFS integrated, ceiling -1 dBTP)

THE IDEA. In every beat one thing leads: a drum, a blade, a foot, his voice, a note of the tune. Nothing is made louder to lead; the others step out of its way, and only where they
stand in it. Before the big blows the world stops for a frame or two, and what is quiet stays quiet: no bus compressor, no noise beds in the fight.

Signal flow
    faders   score matched to SCORE_REF, WEIGHT under the drums and the blows, then RIDE: shot by shot, bus by bus
    air      where it is lonely the solo instruments get the half of their hall that is missing (AIR)
    holes    the dead stops of foley.py (D.hole) are made in the score as well, each before the frame the score was written to, even if the picture has moved since. Only those before the great blows are
             complete. In all others everybody stops playing, but the hall rings on (ring_on), and of two stops before one blow only the last is deep. The crescendo of s15 breaks off on the cut and
             nothing of it is left but its hall, under the held breath of six frames before the breach (ring_out)
    carve    every leader files a claim: the tune (TUNE, below) and every foley sound with a `key`. In the 24 critical bands the claim measures how far the leader stands above everything
             else, masking across bands included, and cuts the others by what is missing, never more than its `key`. Voices outrank blows, blows outrank notes, notes outrank the rest. SACRED: where
             the composer asked not to be ducked
    chest    drums and blows below 105 Hz get their 2nd to 4th harmonic, so that a laptop that cannot move air still says "big"; the heart in s15 gets more of them (RIDE, key 'chest')
    drops    the koto notes that hang in the air in s12: one fader for each of their pitches (droplets), and a plate behind them (PLATE)
    bus      25 Hz high-pass, mono below 110 Hz, rounded peaks, look-ahead true-peak limiter; started afresh at every WALL, so nothing leaks or pumps into a silence
    s17      belongs to one bell, set to BELL in the finished mix whatever the score does to it. If the score does not ring one, a bell is struck here
The report: loudness (BS.1770-4, checked against ffmpeg's ebur128), true peak (8x), contrast inside every shot, every attack against its frame, who leads and by how much, the jump and the hole of
every blow, the silences, three listening situations (MacBook, phone in mono, headphones), clicks, which placed sounds nobody hears, and whether the small notes that tell the story stand clear (story: the drops of
s12, the heart of s15, the fate motif of the fork).
"""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, soundfile as sf
from numba import njit
from scipy import signal as sg
from scipy.ndimage import minimum_filter1d, gaussian_filter1d
import sfx as X
from sfx import SR, N, db, ROOT
from foley import gate, space, black_out
from kaeru import timeline as TL

AUD = os.path.join(ROOT, 'build', 'audio'); LEN = TL.TOTAL * SR // TL.FPS; T = lambda s, f=0.: (TL.START[s] + f) / TL.FPS
TARGET, CEIL = -14., -1.
SCORE_REF = -13.           # loudest 3 s of the score sit here before the rides and mastering
SCORE = ('percussion', 'plucked', 'winds', 'pads'); FOLEY = ('voice', 'hit', 'feet', 'move', 'amb'); BUSES = SCORE + FOLEY
# Fader rides in dB: shot -> {bus or 'score' (all four) or 'fx' (all of the foley but amb): number or [(local frame, dB), ...]}. What is not written is 0: foley.py's levels are meant as they stand
RIDE = {
    's05': dict(pads=[(6, 0), (12, -2.5), (20.8, -2.5), (22, 0)]),
    's06': dict(score=[(0, -2), (24, -3), (40, -2.5), (60, -1.5), (66, -3), (68.6, -3.6), (69.3, -8.5), (71.2, -8.5), (71.9, 0), (75, 0), (81, -4), (93, -4), (96, 0), (100, 0), (107, -4), (117, -4), (120, 0)], winds=[(8, 0), (16, 2), (56, 2), (68, 0)], pads=[(24, 0), (60, 4), (68, 4), (71, 0)], move=[(0, -5), (20, -6), (34, -6.5), (48, -6), (60, -3.8), (68.6, -4.3), (69.3, -9.3), (71.2, -9.3), (72, 0)]),                 # the enemy comes nearer, and all of it grows, up to the last three frames; a clack, and the room it leaves behind
    's08': dict(winds=[(12, 0), (15, 2), (46, 2), (48, 0)], plucked=[(12, 0), (15, -3), (46, -3), (48, 0)]),
    's09': dict(winds=-1.5), 's10': dict(plucked=[(10, 0), (13, 4), (46, 4), (48, 0)], winds=[(10, 0), (13, -1.5), (46, -1.5), (48, 0)], pads=[(10, 0), (13, -1.5), (46, -1.5), (48, 0)]),
    's11': dict(score=[(93.4, 0), (94.4, -.8), (97.5, -.8), (98.5, 0)], winds=[(101, 0), (106, -2.5), (120, -2.5)], voice=[(100, 1), (113, .5), (115.5, -1.5), (119, -3)]),
    's12': dict(percussion=[(0, 0), (8, 0), (15, -9.8), (76, -9.8), (92, -1), (96, 0)], pads=[(0, 0), (7, -1), (15, -10.8), (78, -10.8), (93, -1), (96, 0)], plucked=[(0, 0), (4, 6), (76, 6), (90, 0)], winds=[(0, -2.5), (12, -9), (98, -4), (100, 0)], voice=[(0, -3.5), (3, -4.5), (9, -8), (15, -16), (40, -21), (96, -22), (100, 0)], move=[(0, 0), (12, -13), (33, -13), (36, -6.6), (76, -7.8), (90, -3)], hit=[(0, 0), (8, 0), (16, -5.8), (76, -5.8), (90, 0)]),      # time stops, and the noise of the world with it: what is left hangs in the air, one drop at a time
    's14': dict(score=[(0, 0), (24, 0), (30, -2.5), (40, -2.5), (43, -8), (70, -8), (71.5, -4)], move=[(39, 0), (43, -7), (71, -7)]),      # the theft is over with the heave; what is left is a small helmet, going down
    's20': dict(score=[(0, 0), (37.6, 0), (38.1, -11), (39.05, -11), (39.35, 2), (41.6, 2), (42.1, -9), (43.05, -9), (43.35, 0), (45.6, 0), (46.1, -8), (47.05, -8), (47.35, 0), (69.4, 0), (70.1, -10), (71.05, -10), (71.35, 1), (73.6, 1), (74.1, -10), (75.05, -10), (75.35, 1.5), (77.6, 1.5), (78.1, -10), (79.05, -10), (79.35, 0), (81.6, 0), (82.1, -8), (83.05, -8), (83.35, 0), (88, -1.5), (96, -1.5), (112, 0)], plucked=[(31.5, 0), (33.2, -15), (84, -15), (92, 0)],            # G G G E flat: the ring of the fork and the last sagging strings make room, and two frames of air stand before the first note
                hit=[(31.5, 0), (33.2, -17), (35.2, -17), (36, -10), (47.4, -10), (49, -1.5), (66, -3), (70, -11), (83, -11), (90, 0)], move=[(67, 0), (71, -5), (82, -5), (84, 0)]),
    's15': dict(plucked=[(0, 2), (10, -1.2), (92, -1.2), (97, 2)], percussion=[(0, 0), (12, -6.2), (92, -6.2), (96, 0)], pads=[(0, 0), (10, -5), (92, -5), (97, 0), (101, -2), (110, 1), (119.5, 4)], winds=[(97, 0), (119.5, 4)],
                chest=[(0, 0), (14, 9), (25, 9), (27, 14.5), (31, 14.5), (33, 11.5), (45, 11.5), (47, 15.5), (51, 15.5), (53, 9.5), (65, 9.5), (67, 12), (71, 12), (73, 9.5), (85, 9.5), (87, 12.5), (92, 12.5), (96, 0), (104, 0), (106, 10), (109.5, 10), (110.5, 9), (114, 8), (117, 2)]),
    's16': dict(score=[(0, 0), (16, 0), (18.6, -10.5), (21.5, -10.5), (22.4, 0), (74, 0), (80, -1)], voice=[(0, 2), (63, 2), (67, -1), (71, -1), (72.5, 1.5), (76, -2.5), (86, -4)], hit=[(0, 0), (17.4, 0), (19.1, -14.5), (22.5, -14.5), (27, -10), (66, -10), (71, 0)]), 's19': dict(score=[(104, 0), (109, 3.5), (150, 3.5)], winds=[(0, 2), (30, 2), (46, 0)]), 's21': dict(plucked=[(0, 4), (52, 4), (54, 0)])
}
WEIGHT = dict(percussion=6., hit=4.5, pads=2.)     # low shelf at 95 Hz, dB. Measured in octaves the fight had 7 dB less under 180 Hz, against its middle, than real drums and finished records have: on headphones the giants were made of wood, but they did not weigh anything
# The halls in instruments.py are true stereo, but their right half is the left one mirrored: whatever sits in the middle (the flute, the bell, a lonely koto) leaves a tail that is exactly mono 200 ms after
# the note, a dot inside the head. Where it is lonely the desk adds the missing half: a long diffuse tail in the side channel only, so that headphones get the space and a phone in mono hears no difference.
# shot -> {family: level of the side against the sound itself, dB}
AIR = {'s01': dict(winds=-9.), 's02': dict(winds=-11., plucked=-12.), 's03': dict(winds=-8.5, plucked=-8.), 's15': dict(plucked=-8.), 's17': dict(percussion=-7.), 's19': dict(winds=-11.), 's21': dict(plucked=-11.)}
PLATE = {'s12': dict(plucked=-9.)}      # a long plate behind one family, send in dB: the koto notes that hang in the air like the drops
BELL = -27.                # s17: the loudest 0.4 s of its one bell. After the storm this is a silence you can lean on
WALLS = ('s17', 's18', 's21')
RINGS = ('s05', 's06', 's08', 's09', 's10', 's11', 's12', 's13', 's14', 's15')      # where the hall rings on in the small stops. The pauses of the calm shots, of the draw (s07) and of the last act are silences somebody listens to
# What the story needs to be heard although nobody placed it: single notes and beats of the score, with frame and pitch as score.py writes them. story() asks for every one of them whether it is heard
STORY = dict(
    drops=('s12', 'plucked', [(6.0, 'A6'), (11.1, 'G5'), (14.9, 'D5'), (18.0, 'G6'), (22.5, 'D5'), (24.5, 'D5'), (26.9, 'G6'), (32.0, 'D6'), (33.8, 'A6'), (35.7, 'G6'), (38.2, 'G6'), (41.3, 'G5'), (45.2, 'A6'), (49.6, 'D5'), (54.8, 'D6'), (59.8, 'D6'), (64.6, 'A5'), (66.8, 'G6'), (68.0, 'Eb6'), (69.9, 'G6'), (72.2, 'D5'), (74.2, 'D5'), (77.8, 'A5'), (79.2, 'Eb6')]),
    heart=('s15', 'percussion', [22, 27.5, 42, 47.5, 62, 67.5, 82, 87.5, 107, 111]), fate=('s20', 'pads', [36, 40, 44, 48, 72, 76, 80, 84]))
# The tune D A Bb A D and its answers, note by note: shot -> [(from frame, to frame, families that carry it)]
W, K, P, S = 'winds', 'plucked', 'percussion', 'pads'
TUNE = {
    's01': [(10, 35, W), (36, 86, W)], 's02': [(48, 67, W), (69, 88, W), (90, 109, W), (111, 129, W), (135, 150, W)], 's03': [(12, 34, W), (36, 57, W), (62.5, 76, K), (84, 106, W), (108, 128, W)],
    's08': [(14.5, 20.5, W), (21, 29.5, W), (30, 38.5, W), (39, 45.5, W)], 's09': [(15, 29, W), (39, 53, W), (63, 77, W), (87.5, 101, W)],
    's11': [(84, 87.4, SCORE), (88, 91.4, SCORE), (92, 95.4, SCORE), (96, 97.6, SCORE), (101, 118, SCORE)], 's15': [(12, 30, K), (32, 50, K), (52, 70, K), (72, 93, K), (98.5, 112, K)],
    's16': [(22.5, 38, (W, S)), (39, 55, (W, S)), (73.5, 96, SCORE)], 's19': [(14, 29, W), (30, 45, W), (46, 61, W), (62, 76, W), (110, 121, (W, S, K)), (122, 137, (W, S, K))],
    's20': [(0, 11.5, K), (12, 30, K), (36, 47.5, (S, W, K)), (48, 69, (S, W, K)), (72, 84, (S, W, K))], 's21': [(8, 19, K), (19.5, 30.5, K), (31, 42, K), (42.5, 51.5, K)]}
ANSWER = {'s09': [(24, 29.5, K), (48, 53.5, K), (72, 77.5, K)], 's10': [(15, 20, K), (27, 32, K), (39, 44, K)], 's13': [(8, 20, W), (36.6, 46, W)], 's14': [(33, 44, (W, S)), (50, 60, (W, S))]}       # the shamisen that talks back, the squeezed note, the enemy's two notes
SACRED = [('s11', 99.5, 119, 2.5), ('s16', 58, 96, 2.5)]                          # (shot, from, to, the most anybody may take from the score there)


# ======================================================================================================================
#  measuring
# ======================================================================================================================
def blocks(x, win=.4, hop=.1):
    """K-weighted mean square per block (both channels summed)."""
    k = (X.kweight(x) ** 2).sum(1); c = np.concatenate([[0.], np.cumsum(k)]); i = np.arange(0, max(1, len(k) - N(win) + 1), N(hop)); return (c[i + N(win)] - c[i]) / N(win) if len(k) >= N(win) else np.array([k.mean()])


LU = lambda ms: -.691 + 10 * np.log10(np.maximum(ms, 1e-13))
def integrated(x):
    """Integrated loudness, BS.1770-4 double gating."""
    b = blocks(x); b = b[LU(b) > -70]
    if not len(b): return -99.
    return float(LU(b[LU(b) > LU(b.mean()) - 10].mean()))


def lra(x):
    b = LU(blocks(x, 3., .1)); b = b[b > -70]; b = b[b > LU((10 ** ((b + .691) / 10)).mean()) - 20]; return float(np.percentile(b, 95) - np.percentile(b, 10)) if len(b) else 0.


class Meter:
    """K-weighted energy of a signal, integrated once: loudness of any stretch for free."""
    def __init__(s, x): s.c = np.concatenate([[0.], np.cumsum((X.kweight(x) ** 2).sum(1))])
    def __call__(s, t0, t1): i, j = np.clip([N(t0), N(t1)], 0, len(s.c) - 1); return float(LU((s.c[j] - s.c[i]) / max(1, j - i)))
    def run(s, win, hop, t0=0., t1=None): i = np.arange(N(t0), min(len(s.c) - 1, N(t1) if t1 else len(s.c)) - N(win), N(hop)); return LU((s.c[i + N(win)] - s.c[i]) / N(win))


def truepeak(x, over=8):
    p = 0.
    for i in range(0, len(x), SR * 8): y = sg.resample_poly(x[max(0, i - 256):i + SR * 8 + 256], over, 1, axis=0); p = max(p, np.abs(y).max())
    return 20 * math.log10(p + 1e-12)


@njit(cache=True)
def _whiten(x, B, p):
    """What a 32-tap predictor could not foresee (Levinson on 2B-sample Hann blocks): music and noise shrink, a splice stays."""
    n = len(x); r = np.zeros(n); w = .5 - .5 * np.cos(2 * np.pi * np.arange(2 * B) / (2 * B))
    for s in range(0, n, B):
        a0 = min(max(0, s - B // 2), n - 2 * B); y = x[a0:a0 + 2 * B] * w; R = np.zeros(p + 1)
        for k in range(p + 1): R[k] = np.dot(y[:2 * B - k], y[k:])
        R[0] = R[0] * (1 + 1e-9) + 1e-12; a = np.zeros(p + 1); a[0] = 1.; e = R[0]
        for i in range(1, p + 1):
            k = R[i]
            for j in range(1, i): k += a[j] * R[i - j]
            k = -k / e; b = a.copy()
            for j in range(1, i): b[j] = a[j] + k * a[i - j]
            b[i] = k; a = b; e *= 1 - k * k
        for i in range(max(s, p), min(n, s + B)):
            v = 0.
            for j in range(p + 1): v += a[j] * x[i - j]
            r[i] = v
    return r


def clicks(x, thr=14., floor=2e-4, alone=.55):
    """Discontinuities that are not sounds: samples that jump `thr` times further from their prediction than the 12 ms around them do, all by themselves
    (more than `alone` of the surprise within +-3 samples). -> [(time, how many times)]"""
    o = []
    for ch in range(x.shape[1]):
        r = np.abs(_whiten(np.ascontiguousarray(x[:, ch], float), 1024, 32)); g = np.arange(0, len(r), 96); sc = np.interp(np.arange(len(r)), g, [np.median(r[max(0, q - 288):q + 288]) for q in g]) + 1e-9; last = -999
        for j in np.where((r > thr * sc) & (r > floor))[0]:
            if j - last < 96: continue
            k = max(0, j - 96) + int(r[max(0, j - 96):j + 97].argmax()); last = k
            if (r[max(0, k - 3):k + 4] ** 2).sum() > alone * (r[max(0, k - 96):k + 97] ** 2).sum(): o.append((k / SR, float(r[k] / sc[k])))
    o.sort(); return [q for i, q in enumerate(o) if not i or q[0] - o[i - 1][0] > .002]


# ======================================================================================================================
#  faders and holes
# ======================================================================================================================
def ride(bus):
    """Per-shot faders of one bus -> smooth gain curve (25 ms at cuts)."""
    p = []
    for s in TL.START:
        v = [(0, 0.)]; q = RIDE.get(s, {}); L = [q[k] for k in (bus, 'score' if bus in SCORE else 'fx' if bus != 'amb' else '-') if k in q]; L = [w if isinstance(w, (list, tuple)) else [(0, w)] for w in L]
        if L: f = sorted({a for w in L for a, _ in w}); v = [(a, sum(float(np.interp(a, *zip(*w))) for w in L)) for a in f]
        p += [(T(s, f), g) for f, g in v] + [(T(s, TL.DUR[s]) - 1e-4, v[-1][1])]
    if not any(g for _, g in p): return None
    g = np.interp(np.arange(LEN) / SR, *zip(*p)); m = N(.0125); return db(np.convolve(np.pad(g, (m, m), 'edge'), np.ones(2 * m + 1) / (2 * m + 1), 'valid'))[:, None]


def shelf(x, dB, f0=95., q=.65):
    """Low shelf (RBJ biquad, minimum phase: nothing rings backwards into a hole)."""
    A = 10 ** (dB / 40); w = 2 * math.pi * f0 / SR; c, al = math.cos(w), math.sin(w) / (2 * q); r = 2 * math.sqrt(A) * al
    b = A * np.array([A + 1 - (A - 1) * c + r, 2 * (A - 1 - (A + 1) * c), A + 1 - (A - 1) * c - r]); a = np.array([A + 1 + (A - 1) * c + r, -2 * (A - 1 + (A + 1) * c), A + 1 + (A - 1) * c - r]); return sg.lfilter(b / a[0], a / a[0], x, axis=0)


def halo(x, send, seed, rt=(3.4, 4.4, 4.8, 4.6, 3.9, 2.8, 1.7, .9)):
    """The side half of a big dark room around whatever is in x (send: gain curve). Three independent noise tails whose weights wander: a held note cannot sit in a dead spot of the room."""
    rn = X.RNG('halo', seed); n = N(5.2); t = np.arange(n) / SR; m = x.mean(1) * send; o = np.zeros(len(m)); u = np.arange(len(m)) / SR
    for k in range(3):
        h = np.zeros(n); w = rn.standard_normal(n)
        for i, fc in enumerate((62.5, 125, 250, 500, 1000, 2000, 4000, 8000)): h += (X.bp(w, fc / math.sqrt(2), fc * math.sqrt(2), 2) if i < 7 else X.hp(w, fc / math.sqrt(2), 2)) * np.exp(-6.908 * t / rt[i]) * db((-14, -7, -2, 0, 0, -2.5, -7, -13)[i])
        h *= np.clip((t - .030) / .080, 0, 1) ** 1.2; h = X.fade(h, 0, .3); H = np.abs(np.fft.rfft(h)) ** 2; a, b = int(250 * n / SR), int(2000 * n / SR); o += sg.oaconvolve(m, h / math.sqrt(H[a:b].mean()))[:len(m)] * math.sqrt(2 / 3) * np.cos(2 * math.pi * (u / 7.3 + k / 3))
    return np.stack([o, -o], 1)


HZ = dict(D5=587.33, G5=783.99, A5=880., D6=1174.66, Eb6=1244.51, G6=1567.98, A6=1760.)
def droplets(x):
    """The koto in the stopped time of s12: 24 notes that all ring for three seconds, a chord like any other. One fader cannot make drops of them, for it lifts the old strings with every new one. So every
    pitch gets a fader of its own (a band as wide as the note): it comes in full with its own note and is taken back within a quarter of a second, and only the plate behind it goes on hanging in the air. The nail
    on the string (everything above 2.3 kHz) is let through a little more each time."""
    sh, _, L = STORY['drops']; i, j = N(T(sh)), N(T(sh, 97)); y = x[i:j]; t = np.arange(len(y)) / SR; o = y.copy(); L = [(f / TL.FPS - .004, p) for f, p in L if f > 10]; m = N(.0025); soft = lambda g: db(np.convolve(g, np.ones(2 * m + 1) / (2 * m + 1), 'same'))[:, None] - 1; end = np.clip((84 / TL.FPS - t) / .15, 0, 1)
    for p in HZ:
        g = np.zeros(len(t))
        for u in (u for u, q in L if q == p): k = t >= u; g[k] = dict(D6=4., G6=4., D5=3.).get(p, 1.) - 13. + 13. * np.exp(-(t[k] - u) / .150)
        o += X.bp(y, HZ[p] * .955, HZ[p] * 1.047, 2) * soft(g * end)
    g = np.zeros(len(t))
    for u, _ in L: k = t >= u; g[k] = 6. * np.exp(-(t[k] - u) / .030)
    o += X.hp(y, 2300, 2) * soft(g * end); x = x.copy(); x[i:j] = o; return x


def hole_curve(holes):
    """The dead stops of the foley page, for the score: each before the frame the score was written to."""
    w = np.ones(LEN)
    for h in holes:
        t, a, pre, fd = h.get('score', h['t']), h['depth'] * h.get('music', 1.), h['pre'], h['fade']; i, j = max(0, N(t - pre - fd)), min(LEN, N(t)); d = np.arange(i, j) / SR - t; w[i:j] *= db(gate(d, a, pre, fd))
    return w[:, None]


def _hall(x, room, lo=70.): return sg.oaconvolve(X.hp(x, lo, 2), space(room), axes=0)[:len(x)]
def _fine(x): e = np.convolve((X.kweight(x) ** 2).sum(1), np.ones(480) / 480, 'same')[::240]; return LU(e)      # loudness in windows of 10 ms, one every 5 ms


def ring_on(x, holes, full=13., comma=7.5):
    """Complete silence is for the great blows. Everywhere else in the fight and in the deep the players stop, but the hall goes on ringing: wherever the mix falls away by more than `full` dB within an
    instant (whether a dead stop or a rest in the score made the gap) the hall of everything that sounded so far is let in at that depth, and it decays by itself. A second gap close before the same blow is no
    accent, it is a stutter: of two the last one stays, the other is all but closed (`comma`; a rest of a tenth of a second may sink 2.5 dB deeper, it has the time). -> (the hall, [(from, to, dB under the sound before it, how deep it was)])"""
    P_ = 10 ** (_fine(x) / 10); wet = _hall(x, 'hall.9'); w = 10 ** (_fine(wet) / 10); u = np.arange(len(x)) / SR; tt = np.arange(len(P_)) * .005; g = np.zeros(len(x)); L = []; G = []; i = 60; med = lambda k: 10 * math.log10(np.median(P_[k - 60:k - 2]) + 1e-13); at = lambda q, a, b: (lambda s: s * s * (3 - 2 * s))(np.clip((q - a + .012) / .016, 0, 1)) * np.where(q < b, 1., np.exp(-np.maximum(q - b, 0) / .030)) * (q < b + .3)
    def gap(i):       # -> (level before, first window after the gap) if one starts here
        r = med(i)
        if r < -45 or 10 * math.log10(P_[i] + 1e-13) >= r - full - 1.5 or where(i * .005)[:3] not in RINGS: return None
        j = i
        while j < len(P_) and 10 * math.log10(P_[j] + 1e-13) < r - full - 1.5: j += 1
        return r, j
    while i < len(P_):
        q = gap(i)
        if q is None: i += 1; continue
        r, j = q; a, b = i * .005, j * .005; h = min((q for q in holes if -.03 < q['score'] - b < .5), key=lambda q: q['score'], default=None); last = h is not None and h['score'] - b < .03; again = not last and any(gap(k) for k in range(j + 3, min(len(P_), j + 24))); i = j + 1
        if b - a < .014 or last and h.get('still'): continue
        d = comma + 2.5 * float(np.clip((b - a - .06) / .05, 0, 1)) if again or h is not None and not last else full; v = float(np.clip(r - d - 10 * math.log10(w[int(round(a / .005)):j].mean() + 1e-13), -40, 9)); L.append((a, b, d, r - 10 * math.log10(P_[int(round(a / .005)):j].min() + 1e-13))); g = np.maximum(g, at(u, a, b) * db(v)); P_ += w * (at(tt, a, b) * db(v)) ** 2
    return wet * g[:, None], L


def ring_out(x, t, lv=-27.5, feed=.9, room='hall.6'):
    """A crescendo that breaks off is a mistake; one that breaks off on a cut, while the room still answers, is a decision. The hall of the last `feed` seconds before t, `lv` dB under them when it is left alone."""
    i, a = N(t), N(t - feed); y = np.zeros((min(len(x), i + N(1.2)) - a, 2)); y[:i - a] = x[a:i] * np.clip(np.arange(i - a) / N(.3), 0, 1)[:, None]; w = X.lp(_hall(y, room), 3600, 1); k = lambda z: float(LU((X.kweight(z) ** 2).sum(1).mean())); w *= db(k(y[i - a - N(.1):i - a]) + lv - k(w[i - a:i - a + N(.03)])); o = np.zeros_like(x); o[a:a + len(w)] = w * np.clip((np.arange(len(w)) - (i - a) + N(.012)) / N(.012), 0, 1)[:, None]; return o


# ======================================================================================================================
#  carving: room for whoever leads
# ======================================================================================================================
WIN, HOP = 2048, 512; NF = LEN // HOP + 2; HANN = np.sqrt(sg.get_window('hann', WIN)); _f = np.fft.rfftfreq(WIN, 1 / SR); _bk = np.interp(_f, X.BARK, np.arange(25.)); BAND = np.zeros((len(_f), 24), np.float32)
for _i in range(24): BAND[(_f >= X.BARK[_i]) & (_f < X.BARK[_i + 1]), _i] = 1.
_q = np.clip(_bk - .5, 0, 23); _j = np.minimum(_q.astype(int), 22); SPREAD = np.zeros((24, len(_f)), np.float32); SPREAD[_j, np.arange(len(_f))] = 1 - (_q - _j); SPREAD[_j + 1, np.arange(len(_f))] = _q - _j      # band gains -> a smooth curve over frequency
MASK = np.array([[-(10. if b >= a else 24.) * abs(b - a) for b in range(24)] for a in range(24)])                                                 # how much of a sound in band a is felt in band b, dB: masking reaches up, hardly down


def _frames(x, k): return x[k[:, None] * HOP + np.arange(WIN)] * HANN[None, :, None]
def energy(x):
    """K-weighted power, (frames, 24 critical bands); frame k is centred on sample k * HOP."""
    y = np.pad(X.kweight(x), ((WIN // 2, WIN), (0, 0))).astype(np.float32); P_ = np.zeros((NF, 24), np.float32)
    for a in range(0, NF, 256): k = np.arange(a, min(NF, a + 256)); S_ = np.fft.rfft(_frames(y, k), axis=1); P_[k] = (S_.real ** 2 + S_.imag ** 2).sum(2) @ BAND
    return P_ * 4 / WIN ** 2


def filtered(x, G):
    """x with the time-varying band cuts G (dB, positive = down). Frames without a cut are not touched at all."""
    idx = np.where(G.max(1) > .05)[0]
    if not len(idx): return x
    y = np.pad(x, ((WIN // 2, WIN), (0, 0))); o = np.zeros_like(y)
    for a in range(0, len(idx), 256):
        k = idx[a:a + 256]; g = db(-(G[k] @ SPREAD)) - 1; Y = np.fft.irfft(np.fft.rfft(_frames(y, k), axis=1) * g[:, :, None], WIN, axis=1) * HANN[None, :, None] / 2
        for i, f in zip(k, Y): o[i * HOP:i * HOP + WIN] += f
    return x + o[WIN // 2:WIN // 2 + len(x)]


def claims(log):
    """[(t0, t1, leading buses, by, key, buses left alone, name)]: the foley's own and those of the tune."""
    C = []
    for e in log:
        if not e.get('key'): continue
        g = e['grp']; lone = () if g == 'voice' else ('voice', 'percussion') if g == 'hit' else ('voice', 'percussion', 'hit'); by = e.get('by') or (6. if g == 'voice' else 4.); a = e['t'] + e.get('late', 0.); C.append((a, a + (e.get('span') or (.34 if g == 'voice' else .12)), (g,), by, e['key'], lone, e['name']))
    for tab, by, key, nm in ((TUNE, 4., 9., 'tune'), (ANSWER, 2., 6., 'answer')):
        for s, v in tab.items():
            for a, b, w in v: w = (w,) if isinstance(w, str) else w; C.append((T(s, a), T(s, b), w, by, key, ('voice',) + tuple(q for q in SCORE if q not in w), nm))
    return sorted(C)


def carve(B, C):
    """The cuts every bus has to take, {bus: (frames, bands) dB}, and what every claim found: [(claim, margin before, margin after)] in dB."""
    E = {k: energy(v) for k, v in B.items()}; tm = np.arange(NF) * HOP / SR; G = {k: np.zeros((NF, 24), np.float32) for k in B}; H = []; busy = {k: np.zeros(NF) for k in B}
    for t0, t1, lead, *_ in C:
        if lead[0] in FOLEY: w = np.clip((tm - t0 + .06) / .03, 0, 1) * np.clip((t1 + .10 - tm) / .06, 0, 1); busy[lead[0]] = np.maximum(busy[lead[0]], w)                     # who leads now is not pushed by a note of the music
    for t0, t1, lead, by, key, lone, nm in C:
        i, j = max(0, int((t0 - .10) * SR / HOP)), min(NF, int((t1 + .5) * SR / HOP) + 2); t = tm[i:j]; rest = [k for k in B if k not in lead and k not in lone]
        w = np.clip((t - t0 + .040) / .030, 0, 1) * np.where(t < t1, 1, np.exp(-np.maximum(t - t1, 0) / .11)); w = w * w * (3 - 2 * w); sm = lambda e: 10 * np.log10(gaussian_filter1d(e, 2.2, axis=0, mode='nearest') + 1e-11); L = sm(sum(E[k][i:j] for k in lead)); M = sm(sum(E[k][i:j] for k in rest))
        on = (t >= t0) & (t <= t1 + .02); on = on if on.any() else np.abs(t - t0) < .03; top = L[on].max(0); rho = np.clip((top - top.max() + 27) / 12, 0, 1)                      # the bands the leader lives in
        need = np.full(M.shape, -99.)
        for b in range(24):
            if rho[b] > 0: need = np.maximum(need, (M + MASK[:, b] + by - np.maximum(L[:, b], top[b] - 14)[:, None]) - 40 * (1 - rho[b]))     # band a must fall until what it does to band b leaves the leader `by` dB. A leader that has died away is not defended
        need = np.clip(need, 0, key) * w[:, None]; need = gaussian_filter1d(need, .8, axis=1, mode='nearest')
        for k in rest: G[k][i:j] = np.maximum(G[k][i:j], need * (1 - busy[k][i:j])[:, None] if lead[0] in SCORE else need)
        H.append(((t0, t1, lead, by, key, lone, nm), on, i, j, rho))
    for s, a, b, most in SACRED:
        q = (tm > T(s, a)) & (tm < T(s, b))
        for k in SCORE: G[k][q] = np.minimum(G[k][q], most)
    for k in G: G[k] = gaussian_filter1d(G[k], 1.2, axis=0, mode='nearest')
    F = {k: E[k] * 10 ** (-G[k] / 10) for k in B}; out = []
    for (c, on, i, j, rho) in H:
        others = [k for k in B if k not in c[2]]; f = lambda A: (lambda l, m: float(np.sort(np.where(rho > .5, 10 * np.log10(l / m), -99))[-3:].clip(-30, 40).mean()))(sum(A[k][i:j][on].mean(0) for k in c[2]) + 1e-12, sum(A[k][i:j][on].mean(0) for k in others) + 1e-12); out.append((c, f(E), f(F)))
    return G, out, F


def chest(x, lo=34., hi=105.):
    """Harmonics 2, 3 and 4 of everything below 105 Hz, following its loudness: the ear puts the missing bottom back by itself."""
    m = X.bp(x.mean(1), lo, hi, 2); n = 1 << 23; e = np.abs(sg.hilbert(m, n)[:len(m)]); e = np.maximum(gaussian_filter1d(e, 48), 1e-6); u = np.clip(m / e, -1, 1); y = (.9 * (2 * u ** 2 - 1) + .75 * (4 * u ** 3 - 3 * u) + .4 * (8 * u ** 4 - 8 * u ** 2 + 1)) * e; y = X.bp(y, 110, 430, 2); return np.stack([y, y], 1) * math.sqrt(.5)


# ======================================================================================================================
#  the master bus
# ======================================================================================================================
def softclip(x, knee=-9., top=-3.):
    """Oversampled shoulder: linear to `knee` dBFS, then bends towards `top`. Rounds sub-millisecond spikes, leaves everything else untouched."""
    k, m = float(db(knee)), float(db(top)); o = np.empty_like(x)
    for i in range(0, len(x), SR * 10):
        a = max(0, i - 512); y = sg.resample_poly(x[a:i + SR * 10 + 512], 4, 1, axis=0); s = np.abs(y); y = np.where(s > k, np.sign(y) * (k + (m - k) * np.tanh((s - k) / (m - k))) - y, 0.); y = sg.resample_poly(y, 1, 4, axis=0); b = min(len(x), i + SR * 10); o[i:b] = x[i:b] + y[i - a:b - a]
    return o


@njit(cache=True)
def _follow(r, a, b):
    """One-pole smoothing of a gain-reduction signal in dB: coefficient a when it grows, b when it recovers."""
    y = np.empty(len(r)); s = 0.
    for i in range(len(r)): c = a if r[i] > s else b; s = c * s + (1 - c) * r[i]; y[i] = s
    return y


def limit(x, ceil=CEIL - .08, knee=2., look=.0022, rel=.080, hold=.009):
    """Look-ahead true-peak limiter: 4x detector, soft knee, gain reaches its target before the peak does and never steps. It holds for the half period of a 55 Hz drum before it lets go, so the bottom of
    the drums is not bent."""
    p = np.zeros(len(x))
    for i in range(0, len(x), SR * 10):
        a = max(0, i - 256); y = np.abs(sg.resample_poly(x[a:i + SR * 10 + 256], 4, 1, axis=0)).max(1); m = len(y) // 4; y = y[:m * 4].reshape(m, 4).max(1); y = np.maximum(y, np.concatenate([y[1:], y[-1:]])); p[i:i + SR * 10] = y[i - a:i - a + len(p[i:i + SR * 10])]
    L = 20 * np.log10(p + 1e-12) - ceil; r = np.where(L < -knee / 2, 0, np.where(L > knee / 2, L, (L + knee / 2) ** 2 / (2 * knee))); w = N(look) | 1; r = -minimum_filter1d(-r, w); q = N(hold) | 1; r = -minimum_filter1d(-r, q, origin=q // 2); r = _follow(r, 0., math.exp(-1 / (rel * SR))); h = np.hanning(w + 2)[1:-1]; r = np.convolve(np.pad(r, (w // 2, w // 2), 'edge'), h / h.sum(), 'valid'); return x * db(-r)[:, None], r


def load(name):
    f = os.path.join(AUD, name)
    if not os.path.exists(f): return np.zeros((LEN, 2)), False
    x, sr = sf.read(f, always_2d=True); x = x[:, :2] if x.shape[1] > 1 else np.repeat(x, 2, 1)
    if sr != SR: g = math.gcd(sr, SR); x = sg.resample_poly(x, SR // g, sr // g, axis=0)
    y = np.zeros((LEN, 2)); y[:min(LEN, len(x))] = np.nan_to_num(x[:LEN]); return y, bool(np.abs(x).max() > 1e-5)


def bell(rng_seed='s17', f0=1864.66):
    """Fallback only: a small bronze bowl struck once, in case nobody scored s17."""
    n = N(1.98); q = np.array([1, 2.755, 5.17, 8.12]); x = X.sing(n, f0 * q, np.array([9., 4.5, 2.2, 1.]), np.array([1, .38, .16, .05]), X.RNG(rng_seed), .002, (.4, 1.1)); return X.fade(np.repeat(x[:, None], 2, 1), .001, .25)


def monitor(x, kind):
    """What is left of the mix in the real world. macbook: nothing under 90 Hz (24 dB/oct), a bump at 200 Hz, 2 kHz a little back. phone: one small driver, mono, 350 Hz to 12 kHz, forward at 3 kHz."""
    if kind == 'macbook': return X.eq(X.hp(x, 90, 4), (60, 0), (120, 1), (200, 4), (330, 1), (800, 0), (1500, -1.5), (2100, -2.5), (3200, -1), (5000, 0), (14000, 0), (19000, -6))
    if kind == 'phone': return X.eq(X.lp(X.hp(np.repeat(x.mean(1, keepdims=True), 2, 1), 350, 3), 12000, 2), (300, 0), (1000, 0), (2800, 4), (5000, 1), (9000, 0))
    return x


# ======================================================================================================================
#  reporting
# ======================================================================================================================
def audit(log, bus):
    """How far each placed sound stands out of everything else, dB: the mean of its three best critical bands, over its loudest 100 ms or, for the short ones, its loudest 30, whichever is
    kinder; a pure note is judged by the one band it lives in. Below about -4 nobody hears it. -> [(dB, sound, dB over the 100 ms alone, True if it is a layer: a louder sound of the page starts within 40 ms of it)]"""
    o = []
    for e in log:
        if 'bark' not in e: continue
        v = []
        for u, w, b in (('u', 'w', 'bark'), ('u2', 'w2', 'bark2')):
            if u not in e or N(e[u]) < 0 or N(e[u]) + N(e[w]) > LEN: continue
            E = np.array(e[b]) + e.get('fader', 0.); M = X.barks(bus[N(e[u]):N(e[u]) + N(e[w])]); r = 10 * np.log10(10 ** (E / 10) / np.maximum(10 ** (M / 10) - 10 ** (E / 10), .02 * 10 ** (M / 10))); q = 10 ** (E / 10); v.append(max(float(np.sort(np.where(E > E.max() - 26, r, -99))[-3:].clip(-30).mean()), float(r[E.argmax()]) if q.max() > .7 * q.sum() else -99.))
        if v: o.append((max(v), e, v[0], any(abs(q['t'] - e['t']) < .040 and q['lv'] > e['lv'] for q in log if q is not e)))
    return o


def story(B, low, y):
    """The storytellers of the score. A drop: how far it stands above everything else in its best critical band, and by how much its own pitch steps up in the finished mix. A beat of the heart, a note of
    fate: the step of the whole loudness, on headphones and on a MacBook. -> lines for the report"""
    mac = Meter(monitor(y, 'macbook')); full = Meter(y); o = []; sh, k, L = STORY['drops']; R_ = sum(v for q, v in B.items() if q != k) + low; v = []
    for f, p in L:
        t = T(sh, f); i, j = N(t), N(t + .12); E, M = X.barks(B[k][i:j]), X.barks(R_[i:j]); b = int(np.searchsorted(X.BARK, HZ[p], 'right')) - 1; z = X.bp(y[N(t - .3):N(t + .12)].mean(1), HZ[p] * .955, HZ[p] * 1.047, 3); z = 10 * np.log10(np.convolve(z ** 2, np.ones(N(.012)) / N(.012), 'same') + 1e-13); v.append((f, p, float(E[b] - M[b]), float(z[N(.3):].max() - np.median(z[N(.26):N(.292)]))))
    o.append(f"drops hanging in {sh} (margin in their own critical band / step of their own pitch, dB): " + '  '.join(f'f{f:g} {p} {a:+.0f}/{b:+.0f}' for f, p, a, b in v) + f'.  {sum(a > 0 and b > 6 for *_, a, b in v)} of {len(v)} stand clear (above everything else in their band, and a step of more than 6 dB)')
    for nm, (a0, a1, b0, b1) in (('heart', (-.080, -.010, .005, .125)), ('fate', (-.055, -.005, .015, .095))):
        sh, _, L = STORY[nm]; w = [(f, *(m(T(sh, f) + b0, T(sh, f) + b1) - m(T(sh, f) + a0, T(sh, f) + a1) for m in (full, mac))) for f in L]; o.append(f'{nm} in {sh}, step of the whole mix at every ' + ('beat' if nm == 'heart' else 'note') + ', LU (headphones, MacBook): ' + '  '.join(f'f{f:g} {a:+.1f}, {b:+.1f}' for f, a, b in w))
    return o


HARD = {'drip', 'thump', 'lid', 'clack', 'tsuba', 'slam', 'step', 'stab', 'parry', 'squeeze', 'splash', 'plop', 'grab', 'eruption', 'click', 'clatter', 'gulp', 'stamp', 'thp', 'kero'}      # sounds with an attack to measure (a whoosh or a breath has none)
EDGE = HARD | {'skid', 'pat', 'flop', 'pop', 'glint', 'blup', 'chips', 'draw', 'fork', 'spring'}      # and those whose beginning can at least be found in a stem
BLOWS = {'drip', 'seal', 'thump', 'eye_open', 'clack', 'tsuba', 'draw', 'slam', 'land', 'stab', 'sweep', 'parry', 'lock', 'land_wood', 'hurdle', 'launch', 'snap', 'plop', 'flick', 'splash', 'plunge', 'grab', 'breach', 'raise', 'click', 'crash', 'metal_ring', 'thp', 'stamp'}
TINT = dict(percussion=(150, 170, 255), plucked=(90, 210, 255), winds=(120, 255, 200), pads=(110, 130, 190), voice=(255, 120, 200), hit=(255, 170, 70), feet=(255, 230, 120), move=(190, 150, 110), amb=(110, 150, 110))


def chart(mix, S_, gr, log, path, t0=0., t1=LEN / SR, rows=4, blows=()):
    """One picture of the mix: spectrogram strips, loudness of every bus, gain reduction, shots and cues."""
    from PIL import Image, ImageDraw, ImageFont
    W_ = 1880; F = ImageFont.truetype('/System/Library/Fonts/Menlo.ttc', 11); im = Image.new('RGB', (W_, rows * 250 + 330), (14, 14, 16)); d = ImageDraw.Draw(im); Q = (t1 - t0) / rows
    for r in range(rows):
        a = t0 + r * Q; pic = X.picture(mix[N(a):N(a + Q)], '', None, w=W_, h=250, text=False, span=84, marks=()); im.paste(pic, (0, r * 250))
        for s in TL.START:
            x = (T(s) - a) / Q * W_
            if 0 <= x < W_: d.line([x, r * 250, x, r * 250 + 236], fill=(255, 210, 90)); d.text((x + 3, r * 250 + 2), s, font=F, fill=(255, 220, 110))
        for e in log:
            x = (e['t'] - a) / Q * W_
            if e['cue'] and 0 <= x < W_: d.line([x, r * 250 + 44, x, r * 250 + 52], fill=(90, 220, 255)); d.text((x + 1, r * 250 + 44 + 11 * (int(x / 30) % 3)), e['name'], font=F, fill=(120, 225, 255))
    y0 = rows * 250; h = 250; m = lambda v: y0 + h * min(1, max(0, (-v) / 60)); X_ = lambda t: (t - t0) / (t1 - t0) * W_; win = .4 if t1 - t0 > 60 else .05
    for v in range(0, 61, 10): d.line([0, m(-v), W_, m(-v)], fill=(50, 50, 55)); d.text((2, m(-v)), f'-{v}', font=F, fill=(130, 130, 130))
    for s in TL.START:
        x = X_(T(s))
        if 0 <= x < W_: d.line([x, y0, x, y0 + h], fill=(90, 80, 50)); d.text((x + 2, y0 + h - 12), s, font=F, fill=(200, 170, 90))
    for n, (nm, x, c) in enumerate(S_ + [('mix', mix, (255, 255, 255))]):
        b = LU(blocks(x[N(t0):N(t1)], win, win / 8)); t = t0 + win / 2 + win / 8 * np.arange(len(b)); d.line([(X_(u), m(v)) for u, v in zip(t, b)], fill=c, width=2 if nm == 'mix' else 1); d.text((60 + 90 * n, y0 + 3), nm, font=F, fill=c)
    y1 = y0 + h + 8; st = np.arange(N(t0), min(LEN, N(t1)), 480); g = lambda v: y1 + 60 * min(1, v / 9)
    for k, (v, c, nm) in enumerate(gr): d.line([(X_(i / SR), g(v[i])) for i in st], fill=c); d.text((60 + 300 * k, y1 + 50), nm + ' (0-9 dB down)', font=F, fill=c)
    im.save(path)


def where(t):
    f = t * TL.FPS + 1e-6
    for s in TL.START:
        if f < TL.START[s] + TL.DUR[s]: return f'{s} f{f - TL.START[s]:.0f}'
    return 'end'


def main():
    a = sys.argv[1:]; target = float(a[a.index('--lufs') + 1]) if '--lufs' in a else TARGET
    if '--foley' in a or not all(os.path.exists(os.path.join(AUD, 'foley', f'{k}.wav')) for k in FOLEY): import foley; foley.main()
    J = json.load(open(os.path.join(AUD, 'foley_log.json'))); info, log = J['info'], J['log']; R = []; say = lambda *q: (R.append(' '.join(map(str, q))), print(*q, flush=True)); B = {}; keep = '--keep' in a
    how = {}; [how.setdefault(v, []).append(k) for k, v in info['picture'].items()]; say(f"events from {info['events']}; staging: " + '; '.join(f"{k}: {' '.join(v)}" for k, v in how.items()) + (f"; moved: {', '.join(f'{s} {n} {x:g}->{y:g}' for s, n, x, y in info['moved'])}" if info['moved'] else ''))
    for k, nm in (('extras', 'played from the EXTRA table'), ('unknown', 'EVENTS WITHOUT A SOUND, foley.py does not know these names'), ('mute', 'silent on purpose'), ('bare', 'seen, but nothing of that name is placed there (something bigger covers it, or it was forgotten)'), ('notes', 'just in front of a dead stop, and led round it')): info.get(k) and say(f"{nm}: {', '.join(info[k])}")

    # ---- the buses
    whole, has = load('stem_score.wav'); fam = [load(os.path.join('score', f'score_{k}.wav'))[0] for k in SCORE]
    if has and np.abs(sum(fam) - whole).max() > 1e-3: say('the four score stems do not add up to stem_score.wav: using that one alone'); fam = [np.zeros_like(whole), np.zeros_like(whole), whole.copy(), np.zeros_like(whole)]; [TUNE.update({s: [(x, y, 'winds') for x, y, _ in v]}) for s, v in TUNE.items()]; [ANSWER.update({s: [(x, y, 'winds') for x, y, _ in v]}) for s, v in ANSWER.items()]
    if has: st = LU(blocks(whole, 3., .1)).max(); g = float(db(SCORE_REF - st)); fam = [x * g for x in fam]; say(f'score: loudest 3 s {st:.1f} LUFS -> {SCORE_REF:.1f}')
    else: say('NO SCORE')
    a17, b17 = N(T('s17')), N(T('s18')); z17 = b17 + N(1.6); hc = hole_curve(info['holes'])
    if not has or np.abs(sum(fam)[a17 + N(.1):b17]).max() < 1e-4: b = bell(); fam[0][a17:a17 + len(b)] = b * db(-34 - X.loud(b)); say('s17: no bell in the score, struck one here')
    for k, x in zip(SCORE, fam):
        x = droplets(x) if k == 'plucked' else x; r = ride(k); q = [(T(s, f), AIR.get(s, {}).get(k, -99.)) for s in TL.START for f in (0, TL.DUR[s] - .01)]; x = x if r is None else x * r
        if has and max(v for _, v in q) > -99: x = x + halo(x, X.lp(db(np.interp(np.arange(LEN) / SR, *zip(*q))), 30, 1), k)
        if has and k == 'plucked' and TL.DUR['s21'] > 110:                  # the end card with the dive: the score lets go of its last note at f96 and only the side half of the room would be left. Give the room its middle, and the note rings on into the pause
            z = np.arange(LEN) / SR; y = halo(x, X.lp(db(np.interp(z, *zip(*q))), 30, 1), k + ', the middle')[:, :1]; x = x + np.repeat(y, 2, 1) * (np.sin(np.clip((z - T('s21', 96) + 1.15) / 1.15, 0, 1) * math.pi / 2) ** 2 * np.clip((LEN / SR - z) / .8, 0, 1))[:, None]
        q = [(T(s, f), PLATE.get(s, {}).get(k, -99.)) for s in TL.START for f in (0, TL.DUR[s] - .01)]
        if has and max(v for _, v in q) > -99: x = x + sg.oaconvolve(x * db(np.interp(np.arange(LEN) / SR, *zip(*q)))[:, None], space('plate'), axes=0)[:LEN]
        B[k] = (shelf(x, WEIGHT[k]) if k in WEIGHT else x) * hc
    w = np.sqrt((B['percussion'][a17:b17] ** 2).mean(0)) + 1e-9; B['percussion'][a17:z17] *= 1 + (np.clip(w.mean() / w, .6, 1.6) - 1) * np.interp(np.arange(z17 - a17), [0, b17 - a17, z17 - a17], [1, 1, 0])[:, None]           # the one bell stands in the middle
    del whole, fam
    for k in FOLEY:
        x, _ = load(os.path.join('foley', f'{k}.wav')); r = ride(k)
        for q in info.get('contacts', []):
            if q['grp'] == k and q['sound'] in EDGE: at = q['at'] + q['lead'] if q['lead'] else next((e['atk'] for e in log if e['sound'] == q['sound'] and e['grp'] == k and abs(e['t'] - q['at']) < 1e-6 and e.get('atk')), q['at']); q['on'], q['up'] = X.attack(x, at, .020 if q['lead'] else .012)
        x = shelf(x, WEIGHT[k]) if k in WEIGHT else x; B[k] = x if r is None else x * r
        if r is not None:
            for e in log:
                if e['grp'] == k: e['fader'] = 20 * math.log10(r[min(LEN - 1, N(e['t'] + .02)), 0])

    # ---- room for the leaders
    C = claims(log); G, found, F = carve(B, C); B = {k: filtered(v, G[k]) for k, v in B.items()}; low = (chest(B['percussion'] + B['hit']) + chest(B['percussion']) * (ride('chest') - 1)) * db(-5.); score = sum(B[k] for k in SCORE); fx = sum(B[k] for k in FOLEY if k != 'amb'); x = score + fx + B['amb'] + low
    ring, stops = ring_on(x - B['amb'], info['holes']); x = x + ring + ring_out(x, T('s16'))              # the hall in the small stops; and under the last still surface
    dark = black_out()
    if dark: x = x * (.5 - .5 * np.cos(np.pi * np.clip((dark + .5 / TL.FPS - np.arange(LEN) / SR) / .75, 0, 1)))[:, None]      # the rings run dry, the picture goes black, and there is nothing more to hear
    x = X.hp(x, 25, 2); mid, sd = x.mean(1, keepdims=True), (x[:, :1] - x[:, 1:]) / 2; sd = X.hp(sd, 110, 2); x = np.concatenate([mid + sd, mid - sd], 1); del mid, sd

    # ---- the cut cuts: nothing of the storm survives the first frame of s17, and its bell gets a level of its own that glides back to normal in s18
    x[a17 - N(.0015):a17] *= np.linspace(1, 0, N(.0015))[:, None]; x[a17:a17 + N(.012)] *= (.5 - .5 * np.cos(np.pi * np.arange(N(.012)) / N(.012)))[:, None] ** 1.5; own = score[a17:z17].copy(); own[:N(.012)] = 0; L17 = float(LU(blocks(x[a17:b17], .4, .05)).max()); glide = np.interp(np.arange(z17 - a17), [0, b17 - a17, z17 - a17], [1, 1, 0]); glide = glide * glide * (3 - 2 * glide)

    # ---- mastering
    Q = [0] + [N(T(s)) for s in WALLS] + [LEN]; g = target - integrated(x) + .5; hist = []
    for it in range(8):
        bus = x.copy(); bus[a17:z17] += own * (db((BELL - g - L17) * glide) - 1)[:, None]; y, g2 = np.empty_like(bus), np.zeros(LEN)
        for i, j in zip(Q, Q[1:]): y[i:j], g2[i:j] = limit(softclip(bus[i:j] * db(g), -3.5, 3.))
        L = integrated(y); hist.append(round(L, 2))
        if abs(L - target) < .04: break
        g += (target - L) * 1.1
    tp = truepeak(y)
    if tp > CEIL: y = y * db(CEIL - tp - .005); tp = truepeak(y)
    y[:N(.01)] *= np.linspace(0, 1, N(.01))[:, None]; y[-N(.05):] *= np.linspace(1, 0, N(.05))[:, None] ** 2; sf.write(os.path.join(AUD, 'mix.wav'), y.astype(np.float32), SR, subtype='FLOAT'); gl = float(db(g))
    if keep: [sf.write(os.path.join(AUD, 'foley', f'in_{k}.wav'), (v * gl).astype(np.float32), SR, subtype='FLOAT') for k, v in {**B, 'chest': low}.items()]

    # ---- the report: loudness
    n = 1 << 23; c = np.fft.irfft(np.fft.rfft(y.mean(1), n) * np.conj(np.fft.rfft(x.mean(1), n)), n); lag = int(c.argmax()); lag -= n if lag > n // 2 else 0; mt = Meter(y)
    say(f'mix.wav  {len(y)/SR:.3f} s   integrated {integrated(y):.2f} LUFS   true peak {tp:.2f} dBTP   sample peak {20*math.log10(np.abs(y).max()):.2f} dBFS   LRA {lra(y):.1f} LU   master gain {g:+.1f} dB (converged {hist})   latency of the chain {lag} samples')
    say(f'limiter: active {100*np.mean(g2 > .1):.1f}% of the time, mean when active {g2[g2 > .1].mean() if (g2 > .1).any() else 0:.2f} dB, max {g2.max():.2f} dB.  no bus compressor'); top = []; h = g2.copy()
    while len(top) < 10 and h.max() > 1.5: i = int(h.argmax()); top.append((i / SR, h[i])); h[max(0, i - N(.4)):i + N(.4)] = 0
    top and say('limiter works hardest at: ' + ', '.join(f'{where(t)} {v:.1f} dB' for t, v in sorted(top))); c = np.corrcoef(y[:, 0], y[:, 1])[0, 1]; say(f'stereo correlation {c:+.2f}   mono fold-down {integrated(np.repeat(y.mean(1, keepdims=True), 2, 1)) - integrated(y):+.1f} LU   DC {abs(y.mean(0)).max():.1e}'); per = {}
    say('\nshot   mood      LUFS   loudest 0.4 s   quietest   peak dBFS   score    sfx    amb  (LUFS of each stem inside the mix, before mastering) | contrast: spread of 50 ms loudness (10-90%), share of time > 15 dB under the peaks, the strongest regular pulse and its depth (real drum loops: .4 to .7) | limiter, mean dB')
    ms_ = {k: Meter(v) for k, v in (('score', score), ('sfx', fx), ('amb', B['amb']))}; ff = mt.run(.05, .01); tf = .025 + .01 * np.arange(len(ff))
    for s in TL.START:
        t0, t1 = T(s), T(s, TL.DUR[s]); i, j = N(t0), N(t1); m = LU(blocks(y[i:j], .4, .05)); p = 20 * math.log10(np.abs(y[i:j]).max() + 1e-9); q = ff[(tf >= t0) & (tf < t1)]; v = 10 ** (q / 10); v = v / v.mean() - 1; mod, hz = max((2 * abs((v * np.exp(-2j * np.pi * h * np.arange(len(v)) * .01)).mean()), h) for h in (1., 4 / 3, 2., 3., 4., 6., 8.))
        per[s] = dict(lufs=mt(t0, t1), max_m=float(m.max()), min_m=float(m.min()), peak=p, limiter=float(g2[i:j].mean()), spread=float(np.percentile(q, 90) - np.percentile(q, 10)), space=float(np.mean(q < np.percentile(q, 98) - 15)), beat=float(mod), beat_hz=float(hz), **{k: max(-99., w(t0, t1)) for k, w in ms_.items()}); r = per[s]; say(f"{s}    {TL.MOOD[s]:8s} {r['lufs']:6.1f}   {r['max_m']:9.1f}   {max(r['min_m'], -99):9.1f}  {p:9.1f}     {r['score']:6.1f} {r['sfx']:6.1f} {r['amb']:6.1f}  | {r['spread']:5.1f} LU  {100*r['space']:3.0f}%  {mod:.2f} at {hz:.1f} Hz | {r['limiter']:.2f}")

    # ---- attacks
    al = []; vo = []; ms = lambda o, t: (o - t) * 1e3 if o is not None else float('nan')
    for e in log:
        if not e['cue']: continue
        t = e['at']
        if e['sound'] in ('kero', 'cry', 'gasp', 'effort', 'slurp', 'sigh', 'breath'): vo.append((t, e['name'], ms(e['rise'], t)))
        elif e['sound'] in HARD and e['name'] != 'under': q, v = X.attack(y, t, .015); al.append((t, e['name'], ms(e['atk'], t), ms(q, t), v))
    E, M = np.array([q[2] for q in al]), np.array([q[3] for q in al]); say('\nsteepest attack against its frame, ms (the sound by itself / in the finished mix, music and all; after @ how many dB the energy jumps there in the mix)'); say('   '.join(f'{n} {t:.3f}: {o:+.1f}/{q:+.1f} @{v:.0f}' for t, n, o, q, v in al)); say(f'{len(al)} attacks. By themselves: mean {np.nanmean(E):+.2f} ms, worst {np.nanmax(np.abs(E)):.2f} ms.   In the mix: mean {np.nanmean(M):+.2f} ms, worst {np.nanmax(np.abs(M)):.2f} ms, {np.mean(np.abs(M) < 10) * 100:.0f}% within 10 ms')
    say('voices have no edge; their envelope comes within 12 dB of its first peak at, ms after the frame: ' + '   '.join(f'{n} {t:.3f}: {o:+.1f}' for t, n, o in vo))

    # ---- the picture against the stems, contact by contact
    tb = ['every event of the picture and the sound that answers it. onset: the steepest attack within 12 ms of the one the sound has by itself, measured in the foley stem and in the finished mix; ~ = a sound without an edge, the moment its own envelope comes within 12 dB of its first peak', f"{'film s':>8} {'shot':4} {'frame':>7} {'event':14} {'sound':11} {'stem':5} {'onset in the stem':>18} {'ms':>7} {'frames':>7} {'mix ms':>7}"]; df = []
    for q in info.get('contacts', []):
        on = q.get('on'); e = min((e for e in log if e['sound'] == q['sound'] and abs(e['t'] - q['at']) < 1e-6), key=lambda e: e['t'], default=None) if q['sound'] else None; soft = on is None and e is not None and e.get('rise') is not None; on = e['rise'] if soft else on; mx = X.attack(y, on, .012)[0] if not soft and on is not None else None; dt = None if on is None else on - q['t']
        if dt is not None and not soft: df.append((dt * 1e3, f"{q['shot']} f{q['frame']:g} {q['name']}"))
        tb.append(f"{q['t']:8.3f} {q['shot']:4} {q['frame']:7.2f} {q['name']:14} {q['sound'] or ('(silent on purpose)' if q['mute'] else '(nothing)'):11} {q['grp'] or '':5} " + ('' if dt is None else f"{'~' if soft else ' '}{q['shot']} f{q['frame'] + dt * TL.FPS:6.2f}".rjust(18) + f" {dt * 1e3:+7.1f} {dt * TL.FPS:+7.2f} " + ('' if mx is None else f"{(mx - q['t']) * 1e3:+7.1f}")))
    open(os.path.join(AUD, 'sync.txt'), 'w').write('\n'.join(tb) + '\n')
    if df: w_ = sorted(df, key=lambda q: -abs(q[0]))[:4]; say(f"\nsync, contact by contact (sync.txt): {len(df)} contacts with an edge, onset in the stem against the picture: mean {np.mean([q[0] for q in df]):+.1f} ms, {100 * np.mean([abs(q[0]) <= 1e3 / TL.FPS for q in df]):.0f}% within one frame (41.7 ms), {100 * np.mean([abs(q[0]) <= 10 for q in df]):.0f}% within 10 ms; furthest: " + ', '.join(f'{n} {v:+.1f}' for v, n in w_))

    # ---- who leads
    say('\nwho leads: how far the leader stands above everything else together in its three best critical bands, dB, before > after the others made room'); line = {}
    for (t0, t1, lead, by, key, _, nm), u, v in found: line.setdefault(where(t0)[:3], []).append(f"{where(t0)[4:]} {nm} {u:+.0f}>{v:+.0f}")
    for s, v in line.items(): say(f'  {s}  ' + '   '.join(v))
    weak = [f'{where(c[0])} {c[-1]} {v:+.0f}' for c, _, v in found if v < 0]; say(f"  {len(found)} claims, {len(weak)} still below 0 dB" + (': ' + ', '.join(weak) if weak else '')); fr = np.arange(NF) * HOP / SR; map_ = []
    for s in TL.START:
        o = ''
        for b in range(0, TL.DUR[s], 12): w = (fr >= T(s, b)) & (fr < T(s, min(b + 12, TL.DUR[s]))); q = {k: float(F[k][w].sum(1).mean()) for k in BUSES}; k = max(q, key=q.get); v = 10 * math.log10(q[k] / max(1e-12, sum(q.values()) - q[k])); o += '.' if q[k] < 1e-6 else dict(percussion='D', plucked='K', winds='W', pads='S', voice='v', hit='h', feet='f', move='m', amb='a')[k] + ('!' if v > 6 else '' if v > 0 else '?')
        map_.append(f'{s} {o}')
    say('  beat by beat (Drums, pluCKed, Winds, Strings and choir, voice, hit, feet, moving things, ambience; ! more than 6 dB clear of the rest, ? nobody has the majority):  ' + '   '.join(map_))

    # ---- the blows, on three loudspeakers
    P_ = {'macbook': monitor(y, 'macbook'), 'phone': monitor(y, 'phone')}; mm = {k: Meter(v) for k, v in P_.items()}; bl = sorted({(e['at'], e['name']) for e in log if e['cue'] and e['name'] in BLOWS}); jump = lambda m, t: m(t, t + .125) - m(t - .25, t - .003); J_ = []
    for t, nm in bl: lowest = min(mt(q, q + .012) for q in np.arange(t - .075, t - .012, .004)); J_.append((t, nm, mt(t, t + .125), jump(mt, t), lowest, jump(mm['macbook'], t), jump(mm['phone'], t)))
    say('\nthe blows: loudness of the 125 ms after the frame, jump against the 250 ms before it (MacBook, phone), and how low it gets just before'); say('   '.join(f'{where(t)} {n} {a_:.1f} LUFS {j:+.1f} ({p1:+.1f}, {p2:+.1f}) from {l:.0f}' for t, n, a_, j, l, p1, p2 in J_)); say(f'  median jump {np.median([q[3] for q in J_]):+.1f} LU; MacBook {np.median([q[5] for q in J_]):+.1f}, phone {np.median([q[6] for q in J_]):+.1f}')
    dr, hi = (sum(B[k] for k in SCORE)).mean(1), (B['hit'] + B['feet']).mean(1); eat = []                                  # do the drum and the blow add up, or do they eat each other's bass?
    for lo_, up_ in ((30, 60), (60, 120), (120, 240)):
        u, v = X.bp(dr, lo_, up_, 2), X.bp(hi, lo_, up_, 2)
        for t, nm in bl:
            i, j = N(t), N(t + .09); p, q = (u[i:j] ** 2).sum() + 1e-12, (v[i:j] ** 2).sum() + 1e-12; w = 10 * math.log10(((u[i:j] + v[i:j]) ** 2).sum() / (p + q) + 1e-12)
            if abs(10 * math.log10(p / q)) < 9 and 10 * math.log10((p + q) / (j - i)) + g > -32 and w < -1.4: eat.append(f'{where(t)} {nm} {lo_}-{up_} Hz {w:+.1f}')
    say('  drum and blow against each other in the bass (dB lost to cancelling, flip= in foley.py turns one round): ' + (', '.join(eat) if eat else 'none by more than 1.4 dB'))
    say(f'  stops in which the hall rings on ({len(stops)}; from, to, dB under what was before; how deep it was): ' + '   '.join(f'{a:.2f}-{b:.2f} {-d:.1f} ({-q:.0f})' for a, b, d, q in stops))
    L0 = integrated(y); say(f"\nlistening: loudness against headphones: MacBook {integrated(P_['macbook']) - L0:+.1f} LU, phone in mono {integrated(P_['phone']) - L0:+.1f} LU"); kr = []; bz = {k: v * gl for k, v in B.items()}; rest = (sum(v for k, v in bz.items() if k != 'voice') + low * gl)
    V_ = {k: (Meter(monitor(bz['voice'], k)), Meter(monitor(rest, k))) for k in ('full', 'macbook', 'phone')}
    for e in log:
        if e['sound'] in ('kero', 'cry', 'gasp') and e['cue']: t0 = e['t'] + e.get('late', 0.); t1 = t0 + (e.get('span') or .34); kr.append((e['t'], e['name'], [round(V_[k][0](t0, t1) - V_[k][1](t0, t1), 1) for k in V_], V_['full'][0](t0, t1)))
    say('  his voice against everything else, LU (headphones, MacBook, phone): ' + '   '.join(f"{where(t)} {n} {v[0]:+.1f}, {v[1]:+.1f}, {v[2]:+.1f} at {l:.1f} LUFS" for t, n, v, l in kr))
    wd = X.hp(y, 110, 2); lr = [(s, 10 * math.log10(((wd[N(T(s)):N(T(s, TL.DUR[s])), 0]) ** 2).mean() / max(1e-14, (wd[N(T(s)):N(T(s, TL.DUR[s])), 1] ** 2).mean()) + 1e-12)) for s in TL.START]; say('  headphones: left minus right, dB: ' + ' '.join(f'{s} {v:+.1f}' for s, v in lr))

    q = X.bp(y, 200, 6000, 2); wide = {s: 10 * math.log10((((q[N(T(s)):N(T(s, TL.DUR[s])), 0] - q[N(T(s)):N(T(s, TL.DUR[s])), 1]) ** 2).mean() + 1e-14) / (((q[N(T(s)):N(T(s, TL.DUR[s])), 0] + q[N(T(s)):N(T(s, TL.DUR[s])), 1]) ** 2).mean() + 1e-14)) for s in TL.START}
    say('  width: side against middle, 200 Hz to 6 kHz, dB (0 = all around you, below -12 = inside the head): ' + ' '.join(f'{s} {v:+.0f}' for s, v in wide.items()))

    # ---- the silences
    ck_ = T('s18', 96); q17, q18 = mt.run(.02, .005, T('s17') + .03, T('s18') - .02), mt.run(.02, .005, ck_ - .5, ck_ - .01); after = mt.run(.02, .005, ck_ + .25, T('s18', 103)); say(f"\nsilences (20 ms loudness): s17 before the bell speaks and as it dies: quietest {q17.min():.0f}, median {np.median(q17):.0f}, loudest {q17.max():.0f} LUFS;  s18 in the last half second before the click: median {np.median(q18):.0f};  after the click: median {np.median(after):.0f}, quietest {after.min():.0f} LUFS;  " + (lambda d: f"s21 in the last half second before the drop: median {np.median(mt.run(.02, .005, d - .5, d - .01)):.0f};  " if d else '')(next((e['t'] for e in log if e['name'] == 'drip' and e['t'] > T('s21')), 0)) + f"last frame of the film {mt(LEN / SR - .04, LEN / SR - .001):.0f}")
    cg = {k: v.mean(1) for k, v in G.items()}; beat_ = {k: float(np.abs(np.diff(v)).sum() / (LEN / SR)) for k, v in cg.items()}; say('  pumping: mean broadband cut taken from each bus, dB (and dB of movement per second): ' + '  '.join(f'{k} {v.mean():.2f} ({beat_[k]:.1f})' for k, v in cg.items()))

    # ---- faults
    ck = {k: clicks(v) for k, v in (('sfx', fx), ('amb', B['amb']), ('mix', y))}; ev = np.array([e['t'] for e in log]); say('\nclicks (lonely unpredictable samples; "e" = within 5 ms of a placed attack):', ', '.join(f"{k} {len(v)}" + (f": {', '.join(f'{t:.3f}' + ('e' if np.abs(ev - t).min() < .005 else '') + f' x{a:.0f}' for t, a in v[:14])}" if v else '') for k, v in ck.items()))
    ed = sorted((e for e in log if 'edge' in e), key=lambda e: -e['edge'])[:3]; ed and say('largest steps at the first or last sample of any placed sound, dBFS:', '  '.join(f"{e['t']:.3f} {e['sound']} {e['edge']:.0f}" for e in ed))
    au = audit(log, score + fx + B['amb'] + low); lost = sorted((q for q in au if q[0] < -4), key=lambda q: q[1]['t']); ly = [q for q in lost if q[3]]; lost = [q for q in lost if not q[3]]
    say(f"\naudibility: {len(au)} placed sounds, median {np.median([q[0] for q in au]):+.1f} dB above everything else in their best bands, {len(lost)} below -4 dB" + (': ' + '  '.join(f"{where(q['t'])} {q['sound']} {v:+.0f}" for v, q, *_ in lost) if lost else '') + (f";  and {len(ly)} that only colour a louder sound of the same moment: " + '  '.join(f"{where(q['t'])} {q['sound']} {v:+.0f}" for v, q, *_ in ly) if ly else '') + f".  Measured the old way (loudest 100 ms only, layers included): {sum(q[2] < -4 for q in au)} of {len(au)} below -4 dB, median {np.median([q[2] for q in au]):+.1f}")
    say('\nthe storytellers of the score: ' + '\n   '.join(story({k: v * gl for k, v in B.items()}, low * gl, y)))
    pk = gaussian_filter1d(cg['pads'], 2) * 1.; up = lambda v: np.interp(np.arange(LEN) / SR, fr, v); lines = [(k, score if k == 'score' else fx if k == 'sfx' else B['amb'], c) for k, c in (('score', (120, 180, 255)), ('sfx', (255, 170, 80)), ('amb', (110, 200, 130)))]; gr = [(g2, (255, 120, 90), 'limiter'), (up(pk), (120, 180, 255), 'room made by the music'), (up(cg['move'] + cg['amb']) / 2, (200, 200, 110), 'room made by the noises')]
    chart(y, lines, gr, log, os.path.join(AUD, 'mix.png')); chart(y, [(k, B[k], TINT[k]) for k in BUSES if k not in ('amb',)], gr, log, os.path.join(AUD, 'mix_fight.png'), T('s06'), T('s13'), 4); open(os.path.join(AUD, 'mix_report.txt'), 'w').write('\n'.join(R) + '\n')
    json.dump(dict(lufs=integrated(y), true_peak=tp, lra=lra(y), latency_samples=lag, gain=g, limiter=float(np.mean(g2 > .1)), shots=per, onset_ms={f'{n}@{t:.3f}': [round(o, 2), round(q, 2)] for t, n, o, q, _ in al}, voice_ms={f'{n}@{t:.3f}': round(o, 1) for t, n, o in vo}, blows=[[round(t, 3), n, *(round(float(v), 1) for v in q)] for t, n, *q in J_], voice=[[round(t, 3), n, *v] for t, n, v, _ in kr], leads=[[round(c[0], 3), round(c[1], 3), '+'.join(c[2]), c[-1], round(u, 1), round(v, 1)] for c, u, v in found], clicks=ck, audibility=[[round(q['t'], 3), q['sound'], round(v, 1)] for v, q, *_ in au]), open(os.path.join(AUD, 'mix_report.json'), 'w'), indent=1)


if __name__ == '__main__': main()
