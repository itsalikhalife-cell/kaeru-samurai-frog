#!/usr/bin/env python3
"""KAERU score, part 2: the music. 98.0 s, 48 kHz stereo float, composed against the locked cues in kaeru/timeline.py.

    .venv/bin/python src/audio/score.py                     render everything -> build/audio/stem_score.wav + family stems + report
    .venv/bin/python src/audio/score.py fight bullet        re-render only these scenes (the others come from build/cache/score_parts if they are there), then remaster
    .venv/bin/python src/audio/score.py --master            only mix and master what is already rendered
    .venv/bin/python src/audio/score.py --report            only analyse the finished mix (loudness per shot, cue sync, spectra, PNG)

THE MOTIF.  Kaeru means "frog" and "to return". Five notes that leap and come home:  D  A  Bb  A  D   (squat, leap, apex, fall, land), a palindrome.
It has ONE RHYTHM, and every statement keeps it: four equal steps, and a landing that comes on time or late. Only the length of the step changes.
Everything is D in-scale (D Eb G A Bb). The third of the chord is withheld and belongs to somebody: F natural is the enemy, F sharp is home. It is first
heard when he wins. The enemy has a motto of two notes, one for each chopstick: F, D.
    s01 only the first two notes: a question, one flute out of the black.   s02 the whole tune answers; the title opens on its apex, the seal is its landing (step 21 frames).
    s03 again, but the third note is missing: the falling drop IS the third note (24).   s06 broken to pieces.   s08 five steps over the somersault, landing with his feet (9).
    s09-s10 in giant notes, one per impact (24), landing late and an octave up on the first parry.   s11 five hammered in unison, landing on the launch (4).
    s15 slow, on one koto, under water (20), landing late when the hand closes on the hilt.   s16 the step of a man standing up (16.5): blow, voices, voices, a breath, a hole; and the
    last note goes UP: he does not land, he rises.   s19 it finally lands, but only after the slurp: the whole film waits for him to swallow (16, landing at f110).
    s20 it lands a semitone wrong (6). The fork, a Western thing, brings a Western fate (four tines, four notes, G G G Eb: which happen to be in our scale; then F F F D: the enemy's own two notes).
    s21 one dry koto under the brush, and the seal is the last note (11.5).
F, D:  s04 two footfalls, s06 two clacks, s14 the F held while the floor sinks under it (and D when the water closes), s20 the fork. Home answers F sharp, D (s19 f122-137).
WHO LEADS.  The score is silent or steps aside where the picture makes the sound (s06 creaks, s13 flick and splash, s18 crash), and it is cut dead, rooms included, before every blow of the fight
(Band.holes): contrast, not level.
"""
import json, math, os, sys, time
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]
from instruments import *
from kaeru import timeline as TL
import soundfile as sf

OUT = os.path.join(ROOT, 'build', 'audio'); WORK = os.path.join(OUT, 'score'); PARTS = os.path.join(ROOT, 'build', 'cache', 'score_parts')
FAM = ('percussion', 'plucked', 'winds', 'pads'); LEN = int(round(TL.TOTAL / TL.FPS * SR)); F1 = 1 / 24.


def fr(shot, f=0.):
    """Film time in seconds of a local frame."""
    return (TL.START[shot] + f) / TL.FPS


# ======================================================================================================================
#  the band: chairs, buses, rooms
# ======================================================================================================================
CHAIR = dict(  # family, level dB, sends dB
    odaiko=('percussion', 5., dict(room=-11, hall=-10)), nagado=('percussion', 2., dict(room=-9, hall=-13)), shime=('percussion', 0., dict(room=-9, hall=-14)), ka=('percussion', -4., dict(room=-8, hall=-14)),
    hyoshigi=('percussion', -9., dict(room=-10, hall=-9)), kane=('percussion', -11., dict(room=-12, hall=-10)), chappa=('percussion', -13., dict(hall=-9)), tamtam=('percussion', -8., dict(hall=-9)), sub=('percussion', -4., {}),
    bonsho=('percussion', -8., dict(hall=-9, temple=-10)), rin=('percussion', -13., dict(temple=-5)), shout=('percussion', 5., dict(room=-7, hall=-8)),
    koto=('plucked', -6., dict(room=-13, hall=-8)), shamisen=('plucked', -2.5, dict(room=-8, hall=-13)), biwa=('plucked', -3., dict(room=-9, hall=-9)), pizz=('plucked', -2., dict(room=-7, hall=-15)),
    shaku=('winds', 0., dict(hall=-7)), brass=('winds', -5., dict(room=-11, hall=-8)), horns=('winds', -10.5, dict(room=-14, hall=-6)),
    strings=('pads', -3., dict(hall=-7)), chug=('pads', -1., dict(room=-9, hall=-13)), bass=('pads', 1.5, dict(room=-14, hall=-15)), choir=('pads', 0., dict(hall=-5)), fx=('pads', -7., dict(hall=-9)))
NAG = ((81.5, -.62), (88., -.22), (94.5, .24), (103., .62))                 # the four mid drummers: pitch, seat
SHI = ((452., -.30), (486., .34), (430., .02))


def sends(k): return {q: v for q, v in k.items() if q in ('room', 'hall', 'temple', 'dry')}, {q: v for q, v in k.items() if q not in ('room', 'hall', 'temple', 'dry')}


class Band:
    """One stretch of music with its own reverb tails, so that a cut can really be a cut. Times are film seconds, g is in dB."""
    def __init__(s, name, start, end, tail=6., choke=None, post=None, wet=0.):
        s.name, s.t0, s.choke, s.post, s.wet = name, start - 1.5, choke, post, wet; s.n = N(end + tail - s.t0); s.B = {}; s.r = rng('band', name); s.k = 0; s.vol = 0.; s.tight = 1.; s.push = 0.; s.holes = []
        # vol: fader in dB for everything added from here on; tight: factor on the ring of the big drums; push: seconds the band leans ahead of the beat;
        # holes: [(t0, t1)] film seconds in which the whole band is cut dead, rooms included

    def buf(s, fam, bus): return s.B.setdefault((fam, bus), np.zeros((s.n, 2)))

    def add(s, chair, x, t, g=0., p=None, lead=0., dry=0., **sends):
        """Seat a sound: x mono or stereo, t = film time of its sync point, which lies `lead` seconds into x. p pans (mono) or balances (stereo)."""
        fam, lev, sd = CHAIR[chair]; sd = {**sd, **sends}; x = pan(x, p or 0.) * math.sqrt(.5) if x.ndim == 1 else (x if not p else x * np.array([math.cos((p + 1) * math.pi / 4), math.sin((p + 1) * math.pi / 4)]) * math.sqrt(2)); i = int(round((t - lead - s.t0) * SR)); a, b = max(0, i), min(s.n, i + len(x)); s.k += 1
        if b <= a: return
        for bus, q in (('dry', dry), *((k, v + s.wet * (k != 'room')) for k, v in sd.items() if v is not None)): s.buf(fam, bus)[a:b] += x[a - i:b - i] * float(db(lev + g + q + s.vol))

    def jit(s, ms=3.): return float(s.r.normal(0, ms * .001))
    def late(s, ms, sd=2.):
        """Habit of a player in seconds: the leader (0) is on the frame, the others follow and never anticipate, so that a blow has a front edge and a body."""
        return max(0., ms + float(s.r.normal(0, sd if ms else .6))) * .001 + s.push

    # --- percussion.  In every method below, room= hall= temple= dry= (dB) override the chair's sends; other keywords reach the instrument.
    def od(s, t, v=.9, f0=52., n=1, g=0., p=0., **k):
        e, k = sends(k); k['t60'] = k.get('t60', 1.75) * s.tight
        for i in range(n): s.add('odaiko', odaiko(min(1., v * s.r.uniform(.95, 1.03)), f0 * (1, 1.07, .93)[i % 3], (s.name, s.k), **k), t + s.late((0, 7, 13)[i % 3]), g - 4.2 * (n > 1), p + (0, -.35, .35)[i % 3], **e)
    def ng(s, t, v=.8, who=0, g=0., **k): e, k = sends(k); k['t60'] = k.get('t60', .62) * s.tight; f, p = NAG[who % 4]; s.add('nagado', nagado(min(1., v * s.r.uniform(.93, 1.05)), f, (s.name, s.k), **k), t + s.late((0, 6, 11, 17)[who % 4]), g, p, **e)
    def ngs(s, t, v=.9, n=4, g=0., **k): [s.ng(t, v, i, g - 4.5, **k) for i in range(n)]
    def sh(s, t, v=.6, who=0, g=0., jit=2., **k): e, k = sends(k); f, p = SHI[who % 3]; s.add('shime', shime(min(1., v * s.r.uniform(.92, 1.06)), f, (s.name, s.k), **k), t + s.late((0, 4, 7)[who % 3] + (5 if v < .36 else 0), jit), g, p, **e)
    def ka(s, t, v=.6, who=0, g=0.): s.add('ka', ka(v * s.r.uniform(.9, 1.08), s.k, (700., 760., 655., 820.)[who % 4]), t + s.late((0, 5, 8, 12)[who % 4]), g, NAG[who % 4][1])
    def hy(s, t, v=.8, g=0., p=.1, **e): s.add('hyoshigi', hyoshigi(v, s.k), t, g, p, **e)
    def kn(s, t, v=.4, open_=True, g=0., p=-.42): s.add('kane', kane(v, s.k % 5, open_), t + s.jit(3), g, p)
    def ch(s, t, v=.5, dur=1.6, g=0., choke=None, **e): s.add('chappa', np.stack([chappa(v, dur, 1, choke), chappa(v, dur, 2, choke)], 1) * .8, t, g, **e)
    def tt(s, t, v=.8, dur=8., g=0., rev=None, **k):
        """Tam-tam; rev = seconds of it played backwards, ending at t."""
        e, k = sends(k); x = np.stack([tamtam(v, dur, 3, **k), tamtam(v, dur, 4, **k)], 1) * .8
        if rev: x = fade(x[:N(rev)][::-1] * (np.linspace(0, 1, N(rev)) ** 1.6)[:, None], .02, .006)
        s.add('tamtam', x, t, g, lead=rev or 0., **e)
    def sub(s, t, v=.8, g=0., **k): k['t60'] = k.get('t60', 1.5) * s.tight; s.add('sub', subboom(v, **k), t, g)
    def bell(s, t, v=.6, f0=73.42, dur=12., g=0., p=.12, **k): e, k = sends(k); s.add('bonsho', bonsho(v, f0, dur, s.k, **k), t, g, p, **e)
    def rin(s, t, p_='A6', v=.5, dur=8., g=0., p=0., **k): e, k = sends(k); s.add('rin', rin(v, hz(p_), dur, s.k, **k), t, g, p, **e)
    def shout(s, t, w='ha', v=.8, p='D4', dur=.18, men=7, g=0.): s.add('shout', kakegoe(w, v, p, dur, men, s.k), t, g)

    def pat(s, t0, pattern, fn, step=3., v=1.):
        """Rhythm as text: X accent, x stroke, o ghost, . rest; `step` frames per character. fn(time, velocity, index)."""
        for i, c in enumerate(pattern.replace(' ', '').replace('|', '')):
            if c != '.': fn(t0 + i * step * F1, v * dict(X=1., x=.72, o=.46)[c], i)

    # --- plucked
    def sm(s, t, p, v=.8, both=True, g=0., style='bachi', dur=.55, **k):
        """Two shamisen left and right (or one), never quite together."""
        e, k = sends(k)
        for w in ((0, 1) if both else (s.k % 2,)): s.add('shamisen', shamisen(p, min(1., v * s.r.uniform(.94, 1.05)), dur, (s.name, s.k, w), style=style, **k), t + s.late((0, 7)[w] + (8 if style == 'sukui' else 0)), g - 3. * both, (-.46, .46)[w], **e)
    def kt(s, t, p, v=.6, g=0., pan_=None, **k): e, k = sends(k); x, l = koto(p, v, seed=(s.name, s.k), **k); s.add('koto', x, t + s.jit(1.5), g, .28 + .02 * (midi(p) - 66) if pan_ is None else pan_, l, **e)
    def bw(s, t, p, v=.9, g=0., **k): e, k = sends(k); s.add('biwa', biwa(p, v, seed=s.k, **k), t, g, -.18, **e)
    def pz(s, t, p, v=.6, g=0., kind='cello', n=3, **k):
        e, k = sends(k)
        for i in range(n): s.add('pizz', pizz(p, v * s.r.uniform(.9, 1.08), (s.name, s.k), kind, **k), t + abs(s.jit(5)) * (i > 0), g - 3.5 * (n > 1), (.30, .05, .5)[i % 3], **e)

    # --- winds, bows, voices
    def sk(s, t, notes, end, g=0., p=-.12, **k): e, k = sends(k); x, l = shaku(notes, end, seed=(s.name, s.k), **k); s.add('shaku', x, t, g, p, l, **e)
    def br(s, t, p, dur, v=.8, g=0., chair='brass', **k): e, k = sends(k); s.add(chair, brass(p, dur, v, seed=(s.name, s.k), **k), t, g, **e)
    def hn(s, t, p, dur, v=.8, g=0., **k): s.br(t, p, dur, v, g, 'horns', **{**dict(players=5, seats=(-.6, .05), bell='horn', vib=5., att=.05, rel=.2), **k})
    def st(s, t, p, dur, v=.5, g=0., **k): e, k = sends(k); s.add('strings', bowed(p, dur, v, seed=(s.name, s.k), **k), t, g, **e)
    def bs(s, t, p, dur, v=.7, g=0., **k): e, k = sends(k); s.add('bass', bowed(p, dur, v, seed=(s.name, s.k), body='bass', **{**dict(players=6, seats=(-.10, .34), vib=5., att=.03, rel=.12, noise=.7, spread=5.), **k}), t, g, **e)       # contrabasses: the floor under everything, nearly dry
    def cg(s, t, p, v=.6, g=0., dur=.085, body='cello', players=6, **k): s.add('chug', bowed(p, dur, v, players=players, seed=(s.name, s.k), att=.010, rel=.085, vib=0., body=body, noise=1.6, **{**dict(seats=(.05, .7)), **k}), t + s.late(5), g)
    def cv(s, t, p, dur, v=.4, g=0., **k): e, k = sends(k); s.add('choir', choir(p, dur, v, seed=(s.name, s.k), **k), t, g, **e)

    def render(s):
        """-> dict family -> stereo, all rooms applied, cut applied."""
        out = {}
        for f in FAM:
            y = s.B.get((f, 'dry'), np.zeros((s.n, 2))).copy()
            for h in HALLS:
                b = s.B.get((f, h))
                if b is None: continue
                if f.startswith('percussion') and h != 'room': b = hp(b, 110, 2)                              # the big rooms never hear the bottom of the drums: thunder, not mud
                if f.startswith('plucked') and h == 'hall': b = b + .16 * conv(b, zither_halo())[:s.n]
                y += reverb(b, h)[:s.n]
            out[f] = y
        if s.holes:
            e = np.ones(s.n); q = tt(s.n) + s.t0
            for t0, t1 in s.holes: e *= 1 - np.clip((q - t0 + .006) / .020, 0, 1) * np.clip((t1 - .0015 - q) / .004, 0, 1)
            for y in out.values(): y *= (np.sin(e * np.pi / 2) ** 2)[:, None]
        if s.post: out = {f: s.post(y, s) for f, y in out.items()}
        if s.choke:
            t, d = s.choke; e = np.clip(1 - (tt(s.n) + s.t0 - (t - d)) / d, 0, 1); e = np.sin(e * np.pi / 2) ** 2
            for y in out.values(): y *= e[:, None]
        return {f: fade(y, 0, .2) for f, y in out.items()}                                                    # whatever still rings at the end of the buffer leaves quietly


def lowpass_ride(pts):
    """Post effect: 24 dB/oct lowpass whose cutoff follows (film s, Hz) points, linear in octaves. How the world sounds from below the surface."""
    def go(x, b): p = np.array(pts, float); fc = 2 ** np.interp(tt(len(x)) + b.t0, p[:, 0], np.log2(p[:, 1])); return svf(svf(x, fc, .56), fc, 1.05) if np.abs(x).max() > 0 else x
    return go


# ======================================================================================================================
#  s01-s03   dawn
# ======================================================================================================================
def dawn():
    """One flute asks (s01), the title answers with the whole tune (s02), and the pond supplies the third note (s03). One rhythm from here to the last frame: four equal steps and a landing."""
    S = Band('dawn', 0, fr('s04'), choke=(fr('s04') + .10, .22)); a, b, c = (lambda q, s_=s_: fr(s_, q) for s_ in ('s01', 's02', 's03'))
    # out of black: squat, leap ... and the leap stays in the air until his silhouette stands in the light (f84). Nobody accompanies him, nobody answers. Then only the sea.
    S.sk(a(10), [(0, 'D4', .54, dict(scoop=190, att=.20, sw=.07, air=3)), (26 / 24, 'A4', .62, dict(glide=.10, sw=.10, yuri=(50, .40), dec=.30))], 75 / 24, g=0, tail=.55, temple=-9)
    # the answer, in one breath: D (f48) A (f69) Bb as the ink opens (f90) A (f111), and he lifts his breath for the red seal: D (f132). s21 will stamp the same way
    S.sk(b(48), [(0, 'D4', .60, dict(scoop=150, att=.12, sw=.05)), (21 / 24, 'A4', .62, dict(sw=.06)), (42 / 24, 'Bb4', .72, dict(glide=.12, vib=14, vd=.35, vr=5., sw=.05)), (63 / 24, 'A4', .56, dict(sw=0., dec=.45))], 81.5 / 24, g=2, tail=.10, hall=-11, temple=-14)
    S.sk(b(132.4), [(0, 'D4', .57, dict(scoop=50, att=.08, yuri=(62, .32), sw=.08, dec=.35))], 54 / 24, g=2, lead=.03, tail=.5, temple=-10)
    # bloom: the whole scale as one chord (Eb maj7 #11), then Gm9, then home on open fifths. The chords move with the tune
    for i, p in enumerate(('Eb3', 'Bb3', 'D4', 'G4', 'A4', 'Bb4', 'D5', 'G5', 'A5')): S.kt(b(77.5 + 1.42 * i), p, .28 + .035 * i, g=-1.5, temple=-9, ring=1.1)
    S.kt(b(90), 'Bb5', .56, temple=-6); S.kt(b(90), 'Eb3', .55, temple=-9); S.kt(b(100.5), 'G4', .34, temple=-7); S.kt(b(111), 'G3', .44, temple=-8); S.kt(b(111), 'D5', .30, temple=-7); S.kt(b(121.5), 'Bb4', .32, temple=-6); S.kt(b(133), 'D3', .48, g=-1, temple=-7); S.kt(b(134.2), 'A3', .38, g=-1, temple=-7); S.kt(b(153), 'D5', .30, temple=-5); S.kt(b(163.5), 'A5', .27, temple=-4)
    S.st(b(84), ['Eb2', 'Bb2', 'G3', 'Bb2', 'D4', 'G3'], (112 - 84) / 24, .50, players=14, env=[(0, .3), (.35, 1), (1.3, .8)], bright=-.1, att=.32, rel=.8, vib=18); S.st(b(109), ['G2', 'D3', 'Bb3', 'D3', 'A3'], (131 - 109) / 24, .42, players=12, att=.35, rel=.8, bright=-.3, vib=16); S.st(b(129), ['D2', 'A2', 'D3', 'A2'], (b(192) - b(129)), .36, players=10, env=[(0, 1), (1.6, .75), (2.6, .2)], att=.2, rel=1.2, bright=-.5, vib=10)
    S.bs(b(86), 'Eb2', (112 - 86) / 24, .42, g=-4, att=.25, rel=.7, env=[(0, .5), (.3, 1), (1.1, .7)]); S.bs(b(111), 'G1', (130 - 111) / 24, .40, g=-4, att=.25, rel=.7); S.bs(b(131), 'D2', 2.4, .40, g=-4, att=.12, rel=1.3, env=[(0, 1), (2.4, .35)])
    S.od(b(90), .42, 46., t60=2.4, hall=-6, dry=-3); S.tt(b(90), .30, 7., g=-7, rev=1.3); S.tt(b(90), .34, 8., g=-6); S.rin(b(90), 'D6', .34, 9., g=-1, p=-.3); S.bell(b(132), .40, 73.42, 12., g=-3, temple=-5, hall=None, dry=-6); S.od(b(132), .40, 44., g=1, t60=2.2, stick=.05, slap=.08, hall=-6, dry=-3)
    # s03: D, A, [the drop], A, D. He leaves a hole for the third note and the pond fills it; the koto only colours the ring
    S.sk(c(12), [(0, 'D4', .40, dict(scoop=140, att=.16)), (1.0, 'A4', .47, dict(sw=.06, vib=12, vd=.4, vr=4.7, dec=.35))], 45 / 24, g=2, air=1.2, tail=.35, temple=-7)
    S.kt(c(60.4), 'Bb4', .62, harm=2, g=4., temple=-3, hall=-9, dur=5., pan_=.42, bright=1.4)
    S.sk(c(84), [(0, 'A4', .44, dict(scoop=70, att=.12, sw=.03)), (1.0, 'D4', .44, dict(yuri=(54, .36), sw=.03, air=3, dec=.3))], 55 / 24, g=2, air=1.2, tail=.35, temple=-7); return S


# ======================================================================================================================
#  s04-s05   tremor
# ======================================================================================================================
def motto(S, t, note, v, dur, g=0., men=7, env=None, growl=0., biwa_=True, drum=True, **k):
    """The enemy's two notes, F and D: one for each stick. Low brass in octaves, biwa and a drum tuned to the note, in unison; nobody else may stand in that register while they speak."""
    m = midi(note); S.br(t, [m, m + 12, m], dur, v, g=g + 2, players=men, env=env or [(0, .72), (.10, 1.), (dur, .55)], growl=growl, att=.025, **{**dict(rel=.25), **k})
    if biwa_: S.bw(t, note, min(1., v + .15), g=g - 1.5, dur=1.8)
    if drum: S.od(t, min(1., v + .12), hz(m - 12), g=g, t60=1.9); S.add('nagado', nagado(min(1., v + .05), hz(m), (S.name, S.k), t60=.8), t + S.late(6), g - 2.5, -.2)


def tremor():
    S = Band('tremor', fr('s04'), fr('s05', 20), tail=.6, choke=(fr('s05', 20) + .012, .030)); a, b = (lambda q: fr('s04', q)), (lambda q: fr('s05', q)); L = b(20) - a(3)
    # two footfalls, two notes: F ... D. The last quarter of the film will need them (s20: four tines, F F F D)
    motto(S, a(0), 'F2', .60, .92, g=1.5, env=[(0, .5), (.16, 1.), (.92, .30)], rel=.12); motto(S, a(24), 'D2', .74, 1.5, g=2.5, men=8, env=[(0, .55), (.16, 1.), (1.5, .22)], rel=.5); S.od(a(24), .9, 47., g=-2, t60=2.2, hall=-6)
    fan = [[(0, 62 + .5 * i), (L * .45, 63 + .8 * i), (L * .8, 64.5 + 1.25 * i), (L + .1, 67 + 1.75 * i)] for i in range(14)]                       # fourteen players leave a cluster and never agree again; they start above the two notes and stay out of their way
    S.st(a(3), fan, L + .1, .95, g=0, players=14, trem=12.5, env=[(0, .08), (L * .5, .34), (L * .85, .8), (L, 1.05)], bright=.2, pont=.45, att=.5, rel=.05, body='viola', vib=0, seats=(-.9, .9))
    S.cv(a(30), [[(0, 57 + i), (.7, 57.5 + 1.1 * i), (1.65, 61 + 1.6 * i)] for i in range(8)], b(20) - a(30) + .05, .72, singers=14, vowel=((0, 'u'), (.8, 'o'), (1.6, 'a')), env=[(0, .15), (.7, .45), (1.58, 1.1)], att=.5, rel=.05, seats=(-.9, .9), g=1); S.add('fx', riser(b(20) - b(0) + .3, 160, 3800, seed=4), b(20), -3, lead=b(20) - b(0) + .3)
    for i, q in enumerate((0, 7, 13, 17.5)): S.od(b(q), .42 + .09 * i, 50., g=-6, t60=.8)
    return S


# ======================================================================================================================
#  s05 f22 - s07 f60   the eye, the descent, the draw
# ======================================================================================================================
def descent():
    S = Band('descent', fr('s05', 22), fr('s07', 60), tail=.6, choke=(fr('s07', 60) + .012, .036)); e, a, b = (lambda q: fr('s05', q)), (lambda q: fr('s06', q)), (lambda q: fr('s07', q))
    # sting: the lid snaps open
    t = e(22); S.sm(t, 'D5', .95, dur=.9); S.sm(t, 'Eb5', .92, dur=.9); S.kt(t, 'A5', .80); S.kt(t, 'Bb5', .80, pan_=-.3); S.bw(t, 'D2', .95, g=1.); S.od(t, .82, 52., g=-3)
    S.st(t, ['A5', 'Bb5', 'D6', 'Eb6'], .13, .95, g=1, players=12, body='violin', pont=.8, att=.008, rel=.22, vib=0, bright=.6); S.st(t + .10, ['Eb6', 'D6'], e(47) - t, .20, players=6, body='violin', pont=.6, att=.05, rel=.8, vib=5, g=-7); S.rin(t, 'Bb6', .5, 5., g=-3)
    S.br(e(34), ['D2', 'D3'], a(2) - e(34), .62, g=-2, players=6, growl=.25, env=[(0, .15), (a(0) - e(34), 1.)], att=.2, rel=.25)
    # s06: enormous slow steps, two lines of brass that ARE the two sticks: they sink toward one note from both sides, close on F (clack), close on D (clack), then open like jaws
    for q, v in ((0, .84), (24, .60), (36, .44), (48, .82), (60, .52)): S.od(a(q), v, 48., n=2, t60=2.0)
    for q, v in ((21, .42), (45, .5), (57, .38), (66, .55), (69, .66), (84, .5), (90, .56), (93, .70), (108, .7), (111, .6), (114, .72), (117, .84)): S.ngs(a(q), v, 3 if v < .6 else 4, g=1)
    for q, v in ((72, .90), (96, 1.), (120, 1.)): S.ngs(a(q), v, 4)
    d = 63 / 24; S.br(a(8), [[(0, 'D4'), (d * .5, 'Bb3'), (d, 'Gb3')], [(0, 'Ab3'), (d * .5, 'G3'), (d, 'E3')]], d, .86, g=5.5, players=8, env=[(0, .18), (d * .6, .62), (d, 1.)], growl=.18, att=.5, rel=.04)
    motto(S, a(72), 'F2', .86, 23.2 / 24, g=2.5, men=9, env=[(0, 1.), (.16, .72), (.35, .74), (.95, 1.)], growl=.12, rel=.04); motto(S, a(96), 'D2', .98, 23.2 / 24, g=3.5, men=10, env=[(0, 1.), (.18, .74), (.35, .76), (.95, 1.05)], growl=.16, rel=.04); S.od(a(96), 1., 46., g=-1, t60=2.2); S.od(a(120), 1., 46., n=3, t60=2.2); S.tt(a(120), .85, 5., g=-5)
    w = 23.5 / 24; S.br(a(120), [[(0, 'D3'), (.12, 'D3'), (.80, 'Ab3')], [(0, 'D3'), (.12, 'D3'), (.80, 'D4')], [(0, 'D3'), (.12, 'D3'), (.80, 'Ab2')], 'D2', [(0, 'D2'), (.12, 'D2'), (.8, 'A1')]], w, 1., g=2.5, players=11, growl=.28, env=[(0, 1), (.35, .72), (w, 1.08)], att=.02, rel=.10, seats=(-.7, .7))
    S.bs(a(24), 'D1', 1.9, .55, g=-3, att=.5, env=[(0, .3), (1.9, 1.)]); S.bs(a(72), ['F1', 'F2'], .92, .74, g=-2, trem=11.); S.bs(a(96), ['D1', 'D2'], .92, .88, g=-1, trem=11.); S.bs(a(120), [[(0, 'D2'), (.12, 'D2'), (.80, 'A1')], [(0, 'D1'), (.12, 'D1'), (.80, 'D1')]], .97, .95, trem=11.)
    S.st(a(74), ['D4', 'Eb4', 'Ab4', 'A4', 'D5', 'Eb5'], a(120) - a(74), .80, g=0, players=16, trem=11.5, env=[(0, .15), (.9, .45), (1.9, 1.05)], pont=.45, att=.8, rel=.06, body='viola', seats=(-.85, .85)); S.st(a(120), [[(0, 'D4'), (.9, 'Eb6')], [(0, 'Eb4'), (.95, 'A5')], [(0, 'D3'), (.9, 'Ab2')], [(0, 'D2'), (.9, 'A1')]], w, 1., g=1, players=16, trem=13.5, pont=.4, att=.02, rel=.06, env=[(0, .8), (w, 1.1)], body='viola', seats=(-.9, .9))
    S.add('fx', endless(a(120) - a(0), -1, .15, center=2.6) * curve(N(a(120) - a(0)), [(0, 0), (1.5, .5), (4.9, 1), (5., 0)])[:, None], a(0), -2)
    # the motif in splinters, thrown between instruments, wrong notes and all
    S.sk(a(13), [(0, 'D4', .5, dict(scoop=120, att=.05)), (.27, 'A4', .72, dict(mura=.5))], .60, g=0, tail=.15); 
    S.sk(a(53), [(0, 'Bb4', .78, dict(scoop=90, mura=.5, att=.05, bend=[(0, 0), (.22, 0), (.62, -200)]))], .62, g=0, p=.25, tail=.15); S.bw(a(84), 'A2', .85, bend=[(0, 60), (.3, 0), (.6, -100)]); S.sk(a(85), [(0, 'A5', 1.0, dict(scoop=300, mura=.9, att=.03, bend=[(0, 0), (.2, 0), (.42, -350)]))], .38, g=-5, p=-.3, tail=.12); S.kt(a(108), 'Eb4', .75, g=-2, dur=.9, bend=[(0, 0), (.1, 0), (.4, -100)]); S.kt(a(108), 'D4', .75, g=-2, dur=.9, pan_=-.3)
    # s07: an oroshi: strokes that fall over each other until they are a sound, then nothing at all
    t, d, k = 0., 6.2, 0
    while t < 59.3:
        q = t / 60; v = .20 + .62 * q ** 1.3; v *= (1.22 if k % 4 == 0 else 1.) * (.80 if 19 < t < 23 else 1.); S.sh(b(t), min(1., v), k % 2, g=1. + 2.5 * q, jit=1.6); S.sh(b(t + d * .5), v * .66, 2, g=-1 + 2.5 * q, jit=2.) if t > 26 else None; t += d; d = max(1.42, d * .925); k += 1
    for q, v in ((0, .5), (12, .34), (24, .58), (36, .42), (48, .7), (54, .62)): S.od(b(q), v, 48., t60=1.5, g=-1)
    S.st(b(0), ['D2', 'A2', 'D3', 'Eb3'], 2.52, .95, g=1.5, players=14, trem=13., env=[(0, .18), (1.3, .42), (2.5, 1.12)], att=.1, rel=.04, pont=.2, seats=(-.8, .8)); S.st(b(20), [[(0, 'A4'), (.8, 'A4'), (1.66, 'D6')], [(0, 'Bb4'), (.8, 'Bb4'), (1.66, 'Eb6')]], 1.67, .66, players=12, body='violin', trem=14., env=[(0, .1), (.6, .35), (1.66, 1.1)], pont=.7, att=.4, rel=.04, g=-1)
    S.br(b(28), ['D2', 'A2', 'D3', 'Eb3'], 32 / 24, 1., g=2, players=9, env=[(0, .12), (.7, .36), (1.33, 1.1)], att=.3, rel=.04, growl=.15); S.cv(b(30), ['D3', 'A3', 'Eb4'], 30 / 24, .7, singers=10, vowel=((0, 'u'), (1.2, 'a')), env=[(0, .2), (1.25, 1.1)], att=.4, rel=.04); S.tt(b(60), .8, 4., g=-3, rev=1.35); S.add('fx', riser(1.7, 220, 6000, seed=7), b(60), 0, lead=1.7); return S


# ======================================================================================================================
#  s07 f84 - s11   the fight, 120 BPM, twelve frames to the beat
# ======================================================================================================================
RIFF = dict(D=('D3', 'A3', 'Bb3', 'A3', 'D4'), Eb=('Eb3', 'Bb3', 'A3', 'Bb3', 'Eb4'), G=('G3', 'D4', 'Eb4', 'D4', 'G4'), A=('A3', 'D4', 'Eb4', 'D4', 'A4'))      # the motif on each root, squeezed into a sixteenth-note cell


def launch_chord(dur=2.6, g=1.):
    """The chord he jumps from (s11 f100). Also the thing that gets frozen in s12."""
    return mix(brass(['D2', 'A2', 'D3', 'A3', 'D4'], dur, 1., players=10, seed='launch', env=[(0, 1), (dur, .9)], att=.02) * .7, bowed(['D4', 'A4', 'D5', 'A5', 'D6'], dur, 1., players=16, seed='launch', trem=14., body='violin', att=.02, seats=(-.9, .9)) * .9, choir(['D4', 'A4', 'D5'], dur, .95, singers=14, seed='launch', vowel=((0, 'a'),), att=.06, size=1.08, seats=(-.9, .9)) * 1.5) * g


def fight():
    """Twelve frames to the beat, blows in 3+3+2. Between two blows there is NOTHING: every hole in the list is cut dead, rooms included, right before the next blow. The blows are graded,
    two men on the first stab and all of them only on the fourth; the 40 Hz drum is kept for the slam and the leap. Over it one screaming flute sings the tune in giant notes."""
    S = Band('fight', fr('s07', 84), fr('s12', 34), tail=.4, wet=-5., post=lambda x, b: tape_stop(x, fr('s12', 0) - b.t0, .95, 1.25)); z, a, b, c, d = (lambda q, s_=s_: fr(s_, q) for s_ in ('s07', 's08', 's09', 's10', 's11')); S.tight = .62
    S.holes = [(a(6), a(12)), (b(3), b(12)), (b(31), b(36)), (b(55), b(60)), (b(79), b(84)), (c(6), c(12)), (c(21), c(24)), (c(33), c(36)), (c(45), c(48)), (d(0), d(6)), (d(57), d(60)), (d(78), d(84)), (d(97.6), d(100))]
    def B(t, v, men=4, g=0., deep=False): S.od(t, v, 50., n=1 + (men > 2), g=g, t60=1.3); S.ngs(t, v, men, g=g + 1); deep and S.od(t, v, 40., t60=1.8, g=g + 2)                                    # the ensemble's fist
    def scream(t, p, frames, g=0., v=1.04, sc=170, **o): S.sk(t, [(0, p, v, dict(scoop=sc, mura=.55, att=.035, sw=.04, dec=.9, **o))], frames / 24, g=g - 5.5, tail=.07, tone=1.7, rough=.10); S.hn(t, [midi(p) - 12, midi(p) - 24, midi(p) - 12], frames / 24 - .02, .96, g=g + .5, players=6, att=.025, rel=.08, bloom=.03)       # nohkan and horns, three octaves of one note
    # --- after the kero: one silk string slammed on wood, alone; then the band; then a hole for the falling sticks; then the slam
    S.bw(z(84), 'D2', 1., g=6., dur=1.6); S.bw(z(84) + .016, 'A2', .95, g=3., dur=1.4); S.bw(z(84) + .030, 'D3', .95, g=2.5, dur=1.2); S.od(z(84), .86, 50., g=1, t60=1.5)
    B(a(0), .90, 3, -1.); S.br(a(0), ['D2', 'D3', 'A2'], .22, .92, g=.5, players=8, att=.014); S.bs(a(0), 'D2', .24, .9); S.sm(a(0), 'D3', .9)
    # --- s08: SLAM, then weightless: twelve sixteenths up and over, and above them the tune in five equal steps, landing with his feet
    B(a(12), .96, 4, -1.5, True); S.br(a(12), ['D2', 'A2', 'D3', 'D4'], .36, .97, g=0, players=10, att=.012, env=[(0, 1), (.36, .6)]); S.shout(a(14.5), 'ya', .9, 'D4', .24, g=0); S.bs(a(12), ['D2', 'D1'], .9, .95, env=[(0, 1), (.25, .7), (.9, .10)])
    for i, (p, v) in enumerate(zip(('D4', 'G4', 'A4', 'Bb4', 'D5', 'Eb5', 'D5', 'Bb4', 'A4', 'G4', 'Eb4', 'D4'), (.62, .68, .74, .80, .88, .98, .86, .76, .70, .72, .80, .95))): S.sm(a(15 + 3 * i), p, v, dur=.42, g=1, style='bachi' if i % 2 == 0 or i > 9 else 'sukui')
    S.sk(a(12.5), [(0, 'D5', .80, dict(scoop=240, att=.05)), (8.5 / 24, 'A5', .88, {}), (17.5 / 24, 'Bb5', .98, dict(glide=.05)), (26.5 / 24, 'A5', .84, {}), (35.5 / 24, 'D5', .80, dict(glide=.07, dec=.5))], 1.72, g=-2.5, tail=.12)
    S.pat(a(42), 'xX', lambda t, v, i: S.ng(t, v * .7, i))
    # landing on the rim, a semitone off balance; the skid
    B(a(48), .80, 2, -2.); S.br(a(48), ['Eb2', 'Bb2', 'Eb3'], .22, .88, g=-1, players=7, att=.014); S.bs(a(48), 'Eb2', .30, .8, g=-1); S.sm(a(50), 'Eb4', .9, dur=.42, g=1, bend=[(0, 0), (.05, 0), (.34, -620)]); S.shout(a(54), 'ho', .6, 'A3', .14, g=-3)
    S.ngs(a(60), .78, 2); [S.sm(a(q), p, v, dur=.3) for q, p, v in ((60, 'A3', .85), (63, 'A3', .45), (66, 'Bb3', .72), (69, 'A3', .85))]; S.ng(a(66), .5, 1); S.ngs(a(69), .7, 2)
    # --- s09: four stabs. D ... A ... Bb ... A, one giant note on each; under it the blows and one answer from the shamisen
    S.ng(b(0), .85, 0); S.sm(b(0), 'D3', .95, dur=.3)
    for n, (q, root, bass, top, ch, men, v, g) in enumerate(((12, 'D', 'D2', 'D5', ('D2', 'A2', 'D3'), 2, .84, -3.5), (36, 'Eb', 'Eb2', 'A5', ('Eb2', 'Bb2', 'Eb3'), 2, .88, -2.5), (60, 'G', 'G1', 'Bb5', ('G2', 'D3', 'G3'), 3, .93, -1.), (84, 'A', 'A1', 'A5', ('A2', 'Eb3', 'A3'), 4, 1., .5))):
        half = n == 3; r5 = RIFF[root]; B(b(q), v, men, g); S.br(b(q), list(ch), .22, v, g=g + 1, players=8, att=.012); S.bs(b(q), bass, .30, v, g=g, env=[(0, 1), (.12, .75), (.30, .45)]); S.sm(b(q), r5[0], v, dur=.26, g=g + 1); S.sm(b(q), midi(r5[0]) + 12, v, both=False, dur=.24, g=g - 2)
        for o, w in ((9, .74), (18, .84)):
            if half and o > 9: break
            S.ngs(b(q + o), v * w, min(men, 3), g=g - 3); S.br(b(q + o), list(ch), .085, v * w, g=g - 4, players=6, att=.012, rel=.06); S.sm(b(q + o), r5[2] if o == 9 else r5[4], v * w, dur=.22, g=g)
        if not half: S.sm(b(q + 12), r5[3], .68, dur=.20, g=g - 1); S.sm(b(q + 15), r5[1], .42, dur=.18, g=g - 1, style='sukui')                                                              # the answer
        [S.sh(b(q + j), .27, i % 2, g=-3) for i, j in enumerate((3, 6, 15) if not half else (3, 6))]                                                                                           # ghosts
        scream(b(q + .4), top, 17.4 if not half else 18., g=(-1.5, -1., 0., 3.)[n], yuri=((34, .5) if half else 0))
        if n in (0, 2): S.shout(b(q + 12.3), ('yo', '', 'sei')[n], .74 + .06 * n, ('A3', '', 'D4')[n], .15, g=-2)
    S.st(b(96), [[(0, 'A5'), (.45, 'D4')], [(0, 'Eb5'), (.45, 'A3')]], .46, .62, g=-3, players=10, body='violin', trem=15, att=.01, rel=.06, env=[(0, 1), (.46, .35)]); S.sm(b(96), 'A4', .88, dur=.5, bend=[(0, 0), (.04, 0), (.42, -1100)])       # the sweep passes over: everything ducks
    S.pat(b(108), 'xxXx', lambda t, v, i: S.ngs(t, v * (.62 + .08 * i), 2)); [S.sm(b(108 + 3 * i), p, .66 + .08 * i, dur=.3) for i, p in enumerate(('A3', 'Bb3', 'D4', 'Eb4'))]
    # --- s10: three parries, each a step higher; the tune lands on the first of them, late and an octave up. Two notes from the shamisen, a hole, the next blow. Then the lock.
    S.ng(c(0), .80, 0); S.sm(c(0), 'D3', .9, dur=.25); S.ng(c(3), .45, 1)
    for n, (q, ch, top, ans, men, v, g) in enumerate(((12, ('D2', 'A2', 'D3'), 'D6', ('A4', 'Bb4'), 2, .88, -2.), (24, ('Eb2', 'Bb2', 'Eb3'), 'Eb5', ('Bb4', 'D5'), 3, .94, -.8), (36, ('G2', 'D3', 'G3'), 'G5', ('D5', 'Eb5'), 4, 1., .5))):
        B(c(q), v, men, g); S.br(c(q), list(ch), .18, v, g=g + 1, players=9, att=.011); S.bs(c(q), (ch[0], 'Eb2', 'G1')[n], .24, v, g=g); S.sm(c(q), midi(ch[2]) + 12, v, dur=.2, g=g)
        if n: S.hn(c(q), [midi(top) - 12, top], .20, .95, g=2, att=.02, rel=.08)
        else: scream(c(q + .4), 'D6', 8.3, g=0., sc=230)
        for i, p in enumerate(ans): S.sm(c(q + 3 + 3 * i), p, (.66, .80)[i], dur=.20)
    B(c(48), .97, 4, 0.); S.shout(c(49), 'ha', .9, 'D4', .2, g=0); S.bs(c(48), ['D2', 'D1', 'Eb2'], 1., .95, trem=15., env=[(0, 1), (.15, .45), (1., 1.05)], rel=.04); S.br(c(48), ['D2', 'D3', 'Eb3', 'A2'], 1., .95, g=0, players=10, growl=.42, env=[(0, 1), (.15, .45), (.95, 1.06)], att=.014, rel=.04)
    S.st(c(48), [[(0, 'D4'), (1., 'A4')], [(0, 'Eb4'), (1., 'Bb4')], [(0, 'A4'), (1., 'Eb5')], [(0, 'D3'), (1., 'D3')]], 1., .95, players=16, trem=15., body='viola', pont=.45, env=[(0, .35), (1., 1.1)], att=.02, rel=.04, seats=(-.9, .9)); S.pat(c(49.5), 'x' * 15, lambda t, v, i: S.sm(t, 'Eb5' if i % 4 < 2 else 'D5', .34 + .042 * i, dur=.16, g=-1), 1.5); S.pat(c(60), 'xxxx', lambda t, v, i: S.ngs(t, .52 + .10 * i, 3))
    # --- s11: he lands on the stick. Then up: wood and shamisen alone, and one more family every beat, leaning ahead of the beat like he does
    B(d(6), .74, 2, -4.); S.ka(d(6), .95, 0, g=3); S.ka(d(6), .95, 2, g=3); S.sm(d(6), 'D3', .8, dur=.3); S.push = -.0065
    for n, (q, bass, nt) in enumerate(((12, 'D2', ('D4', 'A4', 'Bb4', 'A4')), (24, 'Eb2', ('Eb4', 'Bb4', 'D5', 'Bb4')), (36, 'G2', ('G4', 'D5', 'Eb5', 'D5')), (48, 'A2', ('A4', 'Eb5', 'G5', 'Eb5')))):
        for i, p in enumerate(nt):
            t = d(q + 3 * i); S.sm(t, p, (.92, .62, .84, .68)[i] * (.88 + .04 * n), dur=.21, g=(1.5, .5, 0, 0)[n]); n == 0 and S.ka(t, (.95, .46, .72, .54)[i], i, g=6.)                                                       # f12: wood and silk
            if n > 0 and i != 1: S.ng(t, (.86, 0, .56, .70)[i] * (.86 + .05 * n), (0, 0, 1, 2)[i], g=1); i == 0 and S.od(t, .60 + .08 * n, 52., t60=.8, g=-2)                                                                     # f24: skins
            if n > 1: S.cg(t, [midi(bass), midi(bass) + 12], (.86, .50, .72, .60)[i], g=0); i == 0 and S.bs(t, midi(bass) - 12, .24, .80 + .05 * n)                                                                            # f36: low strings
            if n > 2 and i in (0, 2, 3): S.br(t, ['A2', 'Eb3', 'A3'], .10, (.92, 0, .78, .86)[i], g=-1, players=7, att=.012, rel=.06)                                                                                          # f48: brass
    S.push = 0.; B(d(60), .97, 4, 0.); S.bs(d(60), 'Bb1', .40, .95, env=[(0, 1), (.2, .6), (.4, .3)]); S.br(d(60), ['Bb2', 'G3', 'Bb3', 'D4'], .20, .98, g=1, players=9, att=.012); S.hn(d(60), ['Bb4', 'Bb3'], .24, .95, g=2, att=.02); S.sm(d(60), 'Bb4', .95); S.shout(d(63), 'ya', .95, 'F4', .22); [(S.ngs(d(q), v, 3), S.sm(d(q), p, v + .15, dur=.3)) for q, v, p in ((66, .55, 'G4'), (69, .70, 'A4'))]
    B(d(72), .84, 3, -2.); S.sm(d(72), 'D5', .9, dur=.25); S.sm(d(75), 'A5', .7, dur=.2); S.br(d(72), ['D2', 'D3', 'A2'], .14, .85, g=-2, players=7, att=.012, rel=.06)
    for i, (p, bs) in enumerate(zip(('D5', 'A5', 'Bb5', 'A5'), ('D3', 'A2', 'Bb2', 'A2'))):                                                        # squat, leap, apex, fall ... each harder than the last
        t = d(84 + 4 * i); v = (.78, .84, .91, .97)[i]; g = (-4.5, -3.6, -2.4, -1.8)[i]; B(t, v, (2, 3, 4, 4)[i], g - .5); S.bs(t, [midi(bs) - 12, midi(bs)], .11, v, g=g, rel=.04); S.br(t, [bs, midi(bs) + 12, midi(p) - 24], .10, v, g=g + 1, players=9, att=.012, rel=.04); S.hn(t, [midi(p) - 12, p], .11, v, g=g + 3.5, att=.016, rel=.05); S.sm(t, midi(p) - 12, v, dur=.2, g=g + 1); S.sm(t, p, v, dur=.2, g=g + 1); S.cg(t, [midi(p), midi(p) - 12], .95, dur=.10, body='violin', players=10, seats=(-.7, .7), g=g + 1)
    # ... a tenth of a second of nothing ... and he does not land
    t = d(100); S.bs(t, ['D2', 'D1'], 2.4, 1., g=3); B(t, 1., 4, 3.5, True); S.ch(t, .9, 2.4, g=4); x = launch_chord(2.4); S.add('horns', x, t, 6.); S.hn(t, ['D5', 'D4', 'D3'], 2.4, 1., g=6, players=8, att=.014, bloom=.02)
    S.sk(t, [(0, 'D6', 1.1, dict(scoop=500, mura=.9, att=.03, yuri=(60, .25)))], 2.2, g=0, tone=1.7, rough=.1); S.st(t, [[(0, 'D5'), (.83, 'A5'), (2., 'D6')], [(0, 'A5'), (.83, 'D6'), (2., 'A6')]], 2.3, .9, players=12, body='violin', trem=15, att=.02, g=1); S.pat(t + .25, 'x.x.x.x.x.x.x.', lambda q, v, i: S.ngs(q, .55, 3)); return S


# ======================================================================================================================
#  s12   bullet time
# ======================================================================================================================
def snap_hit(S, t, v=1.):
    S.od(t, v, 48., n=3, t60=1.4); S.ngs(t, v); S.br(t, ['D2', 'Ab2', 'D3', 'Eb3', 'A3'], .17, 1., g=2, players=11, att=.010, rel=.10); S.shout(t + .012, 'ha', .9, 'D4', .13, g=0); S.st(t, ['D3', 'Eb3', 'Ab4', 'A4', 'D5', 'Eb5'], .10, 1., players=14, body='viola', pont=.5, att=.006, rel=.12, vib=0, seats=(-.8, .8)); S.cg(t, ['D2', 'D3'], .95, dur=.12)


def bullet():
    """Time stops: one chord, D G A, hung in the air like the droplets. Everything here, room included, is spliced off by the snap."""
    a = lambda q: fr('s12', q); S = Band('bullet', a(0), a(100), tail=.1, choke=(a(100) + .004, .006)); L = a(99.9) - a(0)
    # the frozen instant of the leap, stretched; strings and voices breathe over it
    e = [(0, 0), (.25, .8), (1.6, 1), (3.3, .85), (L, .55)]; S.add('strings', freeze(launch_chord(.7)[N(.12):N(.55)], L + .1, .30, 1) * curve(N(L + .1), e)[:, None], a(0), -10.5, temple=-7)
    S.st(a(2), ['G3', 'D4', 'A4', 'D5', 'G4', 'A5'], L - .1, .42, g=1, players=18, body='violin', att=.8, rel=.05, env=[(0, .5), (1.2, .8), (2.6, .7), (L, 1.)], bright=-.3, vib=8, seats=(-.95, .95), temple=-8)
    S.cv(a(3), ['D4', 'G4', 'A4', 'D5'], L - .2, .40, g=0, singers=14, vowel=((0, 'u'), (2.4, 'u'), (L, 'a')), env=[(0, .4), (1.2, .8), (3., .7), (L - .2, 1.15)], att=.9, rel=.05, size=1.12, seats=(-.95, .95), temple=-7)
    r = rng('drops'); T = 6.
    while T < 97: p = r.choice(['D6', 'A5', 'G5', 'D5', 'A6', 'G6', 'D6', 'Eb6'] if T > 46 else ['D6', 'A5', 'G5', 'D5', 'A6', 'G6']); S.kt(a(T), p, r.uniform(.24, .44), g=3, temple=-3, dur=3.5, pan_=r.uniform(-.8, .8)); T += r.uniform(1.6, 5.2) * (1 if T < 60 else .7)
    # the taiko go on, but time has become thick
    for q, v in ((1, .90), (24, .60), (48, .78), (72, .60)): x = odaiko(v, 33., ('slow', q), t60=3.4, tc=.011, glide=.35, gt=.20, slap=.02, stick=0, top=700); S.add('odaiko', lp(x, 420, 1), a(q), -1, 0, temple=-10)
    S.rin(a(48), 'D6', .60, 6., p=-.5, temple=-3); S.rin(a(50), 'Eb6', .50, 6., p=.5, temple=-3); S.rin(a(55), 'A6', .42, 6., p=.0, temple=-3); S.rin(a(6), 'A6', .34, 6., p=.6, temple=-3)
    # the inhale: the blow that is about to land, backwards; two lines (two sticks) closing on one note
    H = Band('_', 2, 4, tail=1.); snap_hit(H, 2.); y = sum(H.render().values())[N(1.5):N(3.2)]; S.add('fx', reverse_swell(y, 'hall', 2.1, .9), a(100), -2.5, lead=2.1, hall=None); S.tt(a(100), .9, 5., g=-7, rev=1.9); S.add('fx', riser(1.9, 140, 7000, seed=12, power=3.), a(100), 1.5, lead=1.9)
    w = 46 / 24; S.st(a(54), [[(0, 'D6'), (w * .6, 'A5'), (w, 'Ab4')], [(0, 'A5'), (w * .6, 'Eb5'), (w, 'Ab4')], [(0, 'D3'), (w * .6, 'A3'), (w, 'G4')], [(0, 'A2'), (w * .6, 'D3'), (w, 'G3')]], w - .01, .90, g=-1., players=18, body='viola', trem=15., pont=.35, att=.5, rel=.02, env=[(0, .08), (w * .5, .30), (w * .8, .62), (w, 1.15)], seats=(-.95, .95)); S.br(a(64), [[(0, 'D2'), (1.5, 'Ab2')], [(0, 'D4'), (1.5, 'A3')]], 1.49, .9, players=8, growl=.2, env=[(0, .1), (.8, .30), (1.5, 1.1)], att=.4, rel=.02); return S


def snap():
    """... and the sticks shut."""
    t = fr('s12', 100); S = Band('snap', t, fr('s13'), tail=.3, choke=(fr('s13') + .10, .30)); snap_hit(S, t); S.od(t, 1., 38., t60=1.9, g=2); S.hy(t, 1., g=3); S.hy(t + .006, .9, g=1, p=-.3); return S


# ======================================================================================================================
#  s13   caught
# ======================================================================================================================
def caught():
    S = Band('caught', fr('s13'), fr('s14'), tail=2.); a = lambda q: fr('s13', q); dry = dict(room=-8, hall=-17)
    S.sk(a(8), [(0, 'D5', .56, dict(scoop=60, att=.05, bend=[(0, 0), (.06, 40), (.24, 690), (.36, 720), (.45, 700)], vib=55, vd=.24, vr=8.5))], .46, g=0, tail=.10, **dry)                                # squeezed: first the rubber speaks, then the note comes out at the top
    for q, p, v in ((21, 'D3', .60), (24, 'Eb3', .52), (30, 'D3', .56), (33, 'Ab2', .62)): S.pz(a(q), p, v, g=1); S.kt(a(q), midi(p) + 12, v * .8, g=-4, mute=.09, room=-9, hall=-18, pan_=-.25)          # tiptoe
    S.sk(a(36.6), [(0, 'A5', .60, dict(scoop=30, att=.04, bend=[(0, 0), (.05, 0), (.44, -1950)], vib=70, vd=.02, vr=9.))], .455, g=-1, p=.15, tail=.05, **dry)                                              # the katana leaves his hand: down, down (the plop is not ours)
    for q, p, v in ((58, 'D3', .50), (60, 'Eb3', .56)): S.pz(a(q), p, v, g=1); S.kt(a(q), midi(p) + 12, v * .75, g=-5, mute=.07, room=-9, hall=-18, pan_=-.25)
    S.holes = [(a(63.5), a(68.9))]                                                                                                                                                                          # the flick belongs to the lacquer, and after it a beat of nothing: he has not noticed yet
    S.sk(a(69), [(0, 'D6', .70, dict(scoop=0, att=.03, bend=[(0, 0), (.06, 60), (.28, -500), (.61, -2450)], vib=60, vd=.05, vr=7.5, sw=-.12))], .62, g=-1.5, p=.25, tail=.05, room=-8, hall=-9)            # ... now he has. The splash is not ours either
    S.st(a(86), ['D2', 'D3'], a(96) - a(86) + .1, .5, players=8, trem=11, env=[(0, .1), (.40, 1.)], att=.2, rel=.05, g=-2); return S


# ======================================================================================================================
#  s14-s16   the theft, the deep, the breach
# ======================================================================================================================
def theft():
    S = Band('theft', fr('s14'), fr('s15', 4), tail=.3, choke=(fr('s15', 8), .28), post=lowpass_ride([(0, 21000), (fr('s15') - .02, 21000), (fr('s15') + .075, 520), (fr('s15', 40), 330), (99, 330)])); a = lambda q: fr('s14', q)
    S.st(a(0), ['D3', 'Eb3', 'D4'], .98, .8, players=14, trem=12, env=[(0, .4), (.95, 1.05)], att=.05, rel=.05); S.od(a(8), .92, 46., n=2, t60=1.6); S.ngs(a(18), .6, 2); S.ngs(a(21), .78, 3)
    # the enemy's F, held, while the floor under it sinks a semitone: F over D (D minor), F over D flat (B flat minor). Then, under water, his other note: D
    for n, (q, ln, ch, hi) in enumerate(((24, 23.7, ('D2', 'D3', 'A3'), ('D4', 'A4', 'D5')), (48, 23.8, ('Db2', 'Db3', 'Bb3'), ('Db4', 'Bb4', 'Db5')))):
        d = ln / 24; S.bs(a(q), [ch[0], midi(ch[0]) - 12], d, .95, trem=12., env=[(0, 1), (.3, .75), (d, .95)]); S.br(a(q), [ch[0], ch[1], ch[2], 'F3'], d, .94, g=1, players=8, att=.022, rel=.10, env=[(0, 1), (.3, .72), (d, .95)], seats=(-.7, .7))
        S.br(a(q), ['F3', 'F4', 'F3'], d, 1., g=4.5, players=7, att=.022, rel=.10, env=[(0, 1), (.3, .84), (d, 1.05)], growl=.10); S.hn(a(q), ['F4', 'F5'], d, .98, g=4.5, att=.03, rel=.10); S.st(a(q), [ch[1], *hi], d, .90, g=-1, players=16, trem=12, att=.03, rel=.1, seats=(-.85, .85), env=[(0, .9), (.3, .7), (d, 1.05)])
        S.od(a(q), 1., 46., n=3, t60=1.8); S.ngs(a(q), 1.); n and S.bw(a(q), 'F2', 1., g=2)
    motto(S, a(72), 'D2', .95, .5, g=3)
    for q, v in ((36, .60), (42, .64), (45, .78), (60, .66), (66, .66), (69, .86)): S.ngs(a(q), v, 3 if v < .7 else 4); S.od(a(q), v * .8, 50., g=-3, t60=1.)
    return S


def under():
    """Beneath the surface: a heart, a hum, and one koto remembering the tune. Nothing else."""
    S = Band('under', fr('s15'), fr('s16', 6), tail=2., choke=(fr('s16', 6) + .01, .05)); a = lambda q: fr('s15', q); low = lambda x, f=240: lp(x, f, 2)
    for q, v in ((22, .54), (27.5, .40), (42, .56), (47.5, .42), (62, .58), (67.5, .42), (82, .66), (87.5, .50), (97, .54), (107, .78), (111, .60), (118, .85), (121.5, .66)): S.add('odaiko', low(odaiko(v, 47., ('heart', q), t60=.5, tc=.012, glide=.10, slap=0, body=0)), a(q), 3.5, 0, hall=-12)       # the heart beats between the notes, not on them
    S.add('choir', lp(choir(['D3', 'A3', 'D3', 'A3'], 5.0, .40, singers=12, vowel=((0, 'm'), (3.2, 'u'), (5., 'o')), env=[(0, .5), (2.2, .55), (3.2, .7), (4.1, .95), (5., 1.05)], att=1.4, rel=.2, seed='deep'), 900, 1), a(6), 4, temple=-4)
    # D (f12) A (f32) Bb (f52, pushed up from A by the left hand, it nearly does not make it) A (f72, his eyes open) ... and D when the hand closes on the hilt (f96)
    # The middle three are one string, so each stroke stops the last; the low D is damped before it can drown them
    for q, p, v, g, bn, stop, room in ((12, 'D4', .74, 3.5, None, 20.6, -11), (32, 'A4', .78, 6., None, 17.5, -19), (52, 'A4', .82, 8.5, [(0, 0), (.05, 0), (.19, 100), (3, 100)], 18.6, -15), (72, 'A4', .78, 4.5, None, None, -7), (96, 'D4', .92, 0., None, None, -4)):       # room: the A must have left it before the Bb comes
        x, l = koto(p, v, seed=('deep', q), bend=bn, ring=1.2, vib=(.5, 7, 4.2), mute=stop and stop / 24, bright=1.1, wood=1.3); S.add('koto', lp(wobble(x, 6., .8, q), 4200, 1), a(q), 9 + g, -.05, l, temple=room, hall=room - 4)
    x, l = koto('D3', .90, seed='grab', ring=1.2); S.add('koto', lp(x, 2400, 1), a(96), 8, -.05, l, temple=-2, hall=-9); S.add('odaiko', low(odaiko(.95, 42., 'grab', t60=2.0), 500), a(96), 1, temple=-8); return S


def breach():
    """The tune once more, in five equal steps of a man standing up: D is a blow and a bare unison; A and Bb belong to the voices and one flute; A is a breath drawn by the whole orchestra;
    then it stops, and only his cry stands in the hole (it is a D). The last note goes up, and the F sharp under it is the first of the film."""
    S = Band('breach', fr('s15', 70), fr('s17'), tail=.2, choke=(fr('s17') + .006, .016), post=lowpass_ride([(0, 260), (fr('s15', 72), 260), (fr('s15', 98), 620), (fr('s15', 114), 2600), (fr('s16', 5), 16000), (fr('s16', 6), 22000), (99, 22000)])); a, b = (lambda q: fr('s15', q)), (lambda q: fr('s16', q)); T = b(6); L = T - a(84); S.holes = [(b(66), b(72))]
    # rising through the water: the filter opens as the light comes closer
    S.st(a(84), [[(0, 'D3'), (.7, 'D3'), (L, 'D5')], [(0, 'A2'), (.7, 'A2'), (L, 'A4')], [(0, 'D2'), (L, 'D3')], [(0, 'A3'), (.7, 'A3'), (L, 'Eb5')]], L, 1., players=18, trem=13., att=.6, rel=.03, env=[(0, .12), (.7, .4), (L, 1.1)], seats=(-.9, .9)); S.cv(a(96), [[(0, 'D3'), (.4, 'D3'), (1.25, 'D4')], [(0, 'A3'), (.4, 'A3'), (1.25, 'A4')]], T - a(96), .8, singers=14, vowel=((0, 'u'), (1.2, 'a')), env=[(0, .2), (1.2, 1.1)], att=.4, rel=.03); S.br(a(98), ['D2', 'A2', 'D3'], T - a(98), .95, players=8, env=[(0, .15), (1.15, 1.05)], att=.3, rel=.03)
    t = 98.; d = 4.
    while t < 125.4: S.sh(a(t), .25 + .6 * (t - 98) / 28, int(t) % 2, jit=1.5); t += d; d = max(1.45, d * .90)
    S.pat(a(114), 'x.x.xxxx', lambda q, v, i: S.ngs(q, .5 + .05 * i, 4), 1.5); S.tt(T, .95, 5., g=-3, rev=1.7); S.add('fx', riser(1.6, 200, 7500, seed=15), T, 1, lead=1.6)
    # f6  D: one blow, one note in four octaves, and it only falls
    e = [(0, 1), (.12, .78), (.40, .46), (.66, .22)]; S.od(b(6), 1., 46., n=3, t60=1.5); S.od(b(6), 1., 38., t60=1.9, g=2); S.ngs(b(6), 1.); S.tt(b(6), .9, 5., g=-5); S.ch(b(6), .75, 1.6, g=-2)
    S.br(b(6), ['D2', 'D3', 'D3'], .62, 1., g=1, players=9, att=.02, rel=.20, env=e); S.hn(b(6), ['D4', 'D3'], .62, .95, g=2, att=.02, rel=.2, env=e); S.st(b(6), ['D3', 'D4', 'D5'], .62, .95, g=0, players=18, att=.02, rel=.2, env=e, seats=(-.9, .9)); S.bs(b(6), ['D1', 'D2'], .62, 1., rel=.2, env=e); S.sk(b(6), [(0, 'D5', .85, dict(scoop=260, mura=.5, att=.05, dec=.5))], .60, g=-1, tail=.12)
    # f22.5 A, f39 Bb: people. Men on D and A below, women above, the mouth opening from 'o' to 'a'; and the flute over them, alone. D open, then E flat major: the Neapolitan, the light before the light
    # f55.5 A: everybody breathes in (A7 without its third), and is cut off
    sg = [(0, 'o'), (.30, 'o'), (.85, 'a'), (1.5, 'a')]; m1, m2 = 16.5 / 24, 33 / 24
    S.cv(b(22.5), [[(0, 'D3'), (m1 - .03, 'D3'), (m1 + .03, 'Eb3')], [(0, 'A3'), (m1 - .03, 'A3'), (m1 + .03, 'Bb3')], [(0, 'D3'), (m1 - .03, 'D3'), (m1 + .03, 'G3')]], m2 - .02, .86, g=5.5, singers=15, vowel=sg, att=.09, rel=.10, size=1., seats=(-.8, .5), env=[(0, .94), (.5, .92), (m1, .95), (m2, 1.08)], effort=.7, vib=16)
    S.cv(b(22.5), [[(0, 'A4'), (m1 - .03, 'A4'), (m1 + .03, 'Bb4')], [(0, 'D4'), (m1 - .03, 'D4'), (m1 + .03, 'Eb4')], [(0, 'D4'), (m1 - .03, 'D4'), (m1 + .03, 'G4')]], m2 - .02, .84, g=5., singers=15, vowel=sg, att=.09, rel=.10, size=1.12, seats=(-.5, .8), env=[(0, .94), (.5, .92), (m1, .95), (m2, 1.08)], effort=.5, vib=20)
    S.sk(b(22.5), [(0, 'A5', .80, dict(scoop=160, att=.06, sw=.05)), (m1, 'Bb5', .92, dict(glide=.08, vib=20, vd=.25, sw=.05)), (m2, 'A5', 1.0, dict(sw=.12, dec=1.))], 43.5 / 24, g=4., tail=.03)
    q = 10.5 / 24; up = [(0, .22), (q * .5, .5), (q, 1.12)]; S.st(b(55.5), ['A4', 'D5', 'G5', 'A5', 'A3', 'D4'], q, 1., g=1, players=20, trem=15., att=.03, rel=.02, env=up, seats=(-.95, .95)); S.br(b(55.5), ['A2', 'A3', 'D3', 'G3'], q, 1., g=1, players=11, att=.03, rel=.02, env=up); S.hn(b(55.5), ['A4', 'A3'], q, 1., g=3, att=.03, rel=.02, env=up); S.bs(b(55.5), ['A1', 'A2'], q, 1., rel=.02, env=up); S.cv(b(55.5), ['A3', 'D4', 'A4', 'D3'], q, .95, g=4, singers=18, att=.05, rel=.02, env=[(0, .8), (q, 1.1)], effort=.7); S.pat(b(55.5), 'xxxxxxx', lambda t, v, i: S.ngs(t, .30 + .10 * i, 4), 1.5)
    # f66-f72: nothing. His voice.  f72  D: home, from the bottom of the basses to the top of the violins, an octave wider than anything before
    t = b(72); d = 24.6 / 24; f = [(0, 1), (.18, .90), (.6, .95), (d, 1.12)]; S.vol = 2.
    S.br(t, ['D2', 'A2', 'D3', 'F#3', 'A3', 'D3'], d, 1., g=2.5, players=12, att=.012, rel=.05, env=f, seats=(-.7, .7)); S.br(t, ['F#4', 'D4', 'A4'], d, 1., g=1.5, players=9, att=.012, rel=.05, env=f, seats=(-.3, .8)); S.hn(t, ['F#4', 'D4', 'F#4', 'A3'], d, 1., g=5.5, players=8, att=.016, rel=.05, env=f, bloom=.02)
    S.st(t, ['D5', 'F#5', 'A5', 'D6', 'F#6', 'D6'], d, 1., g=3, players=24, body='violin', att=.014, rel=.05, vib=26, bright=.4, seats=(-.95, .95), env=f); S.st(t, ['D3', 'A3', 'D4', 'F#4', 'A4'], d, 1., g=1, players=16, att=.014, rel=.05, bright=.3, seats=(-.9, .9), env=f); S.bs(t, ['D2', 'D1', 'D1'], d, 1., g=2.5, rel=.05, env=[(0, 1), (.3, .85), (d, 1.05)])
    S.cv(t, ['D3', 'A3', 'F#4', 'D4', 'A4', 'D5', 'F#5'], d, .96, g=4, singers=24, att=.03, rel=.05, size=1.06, effort=.8, seats=(-.95, .95), env=f); S.od(t, 1., 46., n=3, t60=1.7, g=1.5); S.od(t, 1., 38., t60=2.2, g=3); S.ngs(t, 1., g=1); S.sub(t, 1., g=0); S.tt(t, 1., 6., g=-3); S.ch(t, .95, 2.4, g=2); S.bell(t, 1., 73.42, 6., g=1, hall=-7)
    S.sk(t, [(0, 'D6', 1.1, dict(scoop=300, mura=.5, att=.03, yuri=(50, .30), sw=.06, dec=1.))], 1.1, g=0, tone=1.4); [S.rin(b(72 + 2 * i), p, .55, 5., g=0, p=x) for i, (p, x) in enumerate((('D6', -.5), ('A6', .5), ('F#6', .1), ('D7', -.2)))]
    S.pat(b(78), 'x' * 12, lambda q, v, i: S.ngs(q, .44 + .045 * i, 4), 1.5)
    for i, p in enumerate(('D4', 'A4', 'D5', 'F#5', 'A5', 'D6', 'A5', 'F#5', 'A5', 'D6', 'F#6', 'A6')): S.kt(b(72 + 2 * i), p, .60 + .025 * i, g=0, dur=1.5)
    return S


# ======================================================================================================================
#  s17-s18   the cut, the wait
# ======================================================================================================================
def silence():
    """One bell, and it is bronze: the clang of the strike dies in half a second, then the two halves of the bowl breathe against each other, four breaths before his feet touch down.
    Then air, and just before the click even the air stops."""
    S = Band('silence', fr('s17'), fr('s18', 95), tail=.2, choke=(fr('s18', 93.5), .5)); a, b = (lambda q: fr('s17', q)), (lambda q: fr('s18', q))
    x = rin(.75, hz('A6'), 7., 3, soft=.8, t60=.62, split=1.8, side=.5, bronze=1.); S.add('rin', x, a(0), -2.5, .08, temple=-7); n = N(b(93) - b(2)); r = rng('air'); y = np.stack([shaped(n, r, (80, -30), (250, -6), (600, 0), (1400, -7), (4000, -16), (12000, -34)) for _ in range(2)], 1) * curve(n, [(0, 0), (1.4, 1.), (2.6, .7), (3.79, 1.)])[:, None] * .011; S.add('fx', y, b(2), 0, hall=-10)
    return S


# ======================================================================================================================
#  s18 f120 - s20   the crash, the bowl, the fork
# ======================================================================================================================
def home():
    """The crash is wood and water and needs no music. When it has bounced, one low bell says where we are. Then the tune comes home, and the whole film waits for him to swallow."""
    S = Band('home', fr('s18', 130), fr('s20', 120), tail=.4, choke=(fr('s20', 120) + .004, .012)); z, a, b = (lambda q: fr('s18', q)), (lambda q: fr('s19', q)), (lambda q: fr('s20', q))
    S.bell(z(140), .85, 73.42, 9., g=3, hall=-9, temple=-8); S.od(z(140), .74, 40., t60=2.6, g=2, stick=.05, slap=.08, hall=-7)
    # s19: D major at last, spoken quietly. The plagal cadence (G minor to D) is the oldest way of saying "home"; the dominant that hangs in the air while he slurps is the oldest way of saying "wait"
    S.st(z(146), ['D2', 'A2', 'D3', 'F#3'], a(29) - z(146), .40, players=14, att=1.2, rel=.7, bright=-.4, vib=16, g=0); S.st(a(27), ['F#2', 'A2', 'D3', 'A3'], .85, .38, players=12, att=.3, rel=.6, bright=-.4, vib=16); S.st(a(45), ['G2', 'D3', 'Bb3', 'G3'], .72, .42, players=12, att=.22, rel=.6, bright=-.3, vib=18)
    S.st(a(61), ['A2', 'D3', 'G3', 'A3'], a(108) - a(61), .36, players=12, att=.25, rel=.35, bright=-.4, vib=14, env=[(0, 1), (.7, .8), (1.3, .62), (1.95, .85)])                                                   # A7 without its third, held under the slurp
    # squat, leap (he bows on it, f30), apex, fall ... and he stops
    S.sk(a(14), [(0, 'D4', .46, dict(scoop=130, att=.13, sw=.04)), (16 / 24, 'A4', .54, dict(sw=.05)), (32 / 24, 'Bb4', .60, dict(glide=.12, sw=.04)), (48 / 24, 'A4', .52, dict(sw=.02, dec=.45))], 62.5 / 24, g=3.5, air=1.05, tail=.35, hall=-11, temple=-15)
    for q, p, v in ((6, 'D3', .50), (14, 'A3', .42), (22, 'F#4', .46), (30, 'F#3', .46), (38, 'D4', .40), (46, 'G3', .50), (54, 'D4', .42), (62, 'A3', .48), (70, 'G4', .40)): S.kt(a(q), p, v, g=0., temple=-12, ring=.55, dur=2.6)
    for i, (q, p) in enumerate(zip((84, 88, 91.5, 94.6, 97.3, 99.7, 101.8, 103.7), ('A3', 'D4', 'E4', 'G4', 'A4', 'D5', 'E5', 'G5'))): S.kt(a(q), p, .24 + .014 * i, g=-6.5, dur=1.2)                         # the noodle goes up; so does the koto, and hangs on the seventh
    # f110: ... land. The last note of the tune and the chord of home, together, in the one quiet moment between the slurp and the gulp
    S.sk(a(110), [(0, 'D4', .58, dict(scoop=45, att=.05, sw=.05, yuri=(52, .34), dec=.4))], 40 / 24, g=4., air=1.05, lead=.03, tail=.45, temple=-9)
    S.st(a(109), ['D2', 'A2', 'F#3', 'A3', 'D3'], b(19) - a(109), .46, g=1, players=16, att=.10, rel=.05, bright=-.3, vib=16, env=[(0, 1), (.9, .8), (1.5, .55), (2.6, .7)]); S.bs(a(110), 'D2', 1.4, .45, g=-2, att=.06, rel=.6, env=[(0, 1), (1.4, .4)]); S.bell(a(110), .40, 73.42, 7., g=-1, temple=-6, hall=None, dry=-6)
    for i, p in enumerate(('D3', 'A3', 'D4', 'F#4', 'A4')): S.kt(a(110) + .022 * max(0, i - 1), p, .60 - .02 * i, g=2, temple=-9)
    S.pz(a(114), 'D3', .50, g=0); S.pz(a(114), 'A2', .40, g=0); S.kt(a(122), 'F#5', .46, temple=-6, g=1); S.kt(a(122), 'A3', .34, temple=-9, g=0); S.kt(a(130), 'A5', .40, temple=-5, g=1); S.kt(a(137), 'D5', .32, temple=-6, g=0)                                                    # F sharp, D: his answer to the enemy's F, D
    S.vol = 4.
    # s20: once more, cheerfully ... D A Bb ... and the metal rings. The A sags, the landing misses by a semitone.
    S.kt(b(0), 'D4', .60, g=2); S.kt(b(0), 'D3', .48, g=2); S.kt(b(6), 'A4', .62, g=2); S.kt(b(12), 'Bb4', .66, g=2); S.kt(b(18), 'A4', .66, g=3, bend=[(0, 0), (.06, 0), (.30, -70), (.48, -165), (1.2, -190)]); S.kt(b(27), 'Eb4', .66, g=3, bend=[(0, 30), (.10, 0), (.45, -45), (.8, -85), (1.6, -110)], vib=(.15, 26, 6.)); S.kt(b(27), 'D3', .44, g=0, bend=[(0, 0), (.5, -60), (1.2, -90)])
    w = .9; S.st(b(18), [[(0, 'D3'), (.7, 'Eb3'), (w, 'Eb3')], [(0, 'F#3'), (.7, 'F3'), (w, 'F3')], [(0, 'A3'), (.7, 'Ab3'), (w, 'Ab3')], [(0, 'D2'), (.7, 'D2'), (w, 'D2')]], b(35.5) - b(18), .50, players=15, att=.06, rel=.03, vib=6, env=[(0, .6), (.4, .6), (.72, .8)], pont=.25, bright=-.2, seats=(-.85, .85))
    # four tines, four notes: G G G E flat. F F F D. Three shorts and a long that is really long; the second long note is the enemy's own (s04, s06)
    for q, p, ln, v in ((36, 'G', 2.0, .82), (40, 'G', 2.0, .86), (44, 'G', 2.0, .90), (48, 'Eb', 20.4, .97), (72, 'F', 2.0, .88), (76, 'F', 2.0, .92), (80, 'F', 2.0, .95), (84, 'D', 11., 1.)):
        lng = ln > 5; d = ln / 24; e = None if not lng else ([(0, 1), (.14, .80), (d, .62)] if q == 48 else [(0, 1), (d, .30)]); k = dict(att=.010, rel=.030 if not lng else (.06 if q == 48 else .6), env=e, **({} if lng else dict(hall=-19)))
        t_ = b(q) - (.004 if lng else .024 if q == 36 else .016)                                                                                       # bows and lips need a moment to speak: they start early so that the note is on the frame
        S.st(t_, [p + '4', p + '3', p + '4', p + '5'], d, v, g=3.5, players=20, bright=.5, noise=1.5, vib=0 if not lng else 12, body='viola', seats=(-.9, .9), **k); S.hn(t_, [p + '4', p + '3'], d, v, g=4.5, players=7, **k); S.br(t_, [p + '3', p + '2', p + '3'], d, v, g=0, players=8, growl=.15 if lng else 0, **k); S.bs(t_, [p + '2', p + '1'], d, v * .95, g=-1, **k)
        S.ngs(b(q), v * (.86 if lng else .60 if q > 36 else .80), 4 if lng else 2, g=0 if lng else -1.5); lng and S.od(b(q), v * .92, 48., g=-1, t60=1.6)
    S.bell(b(84), .55, 73.42, 6., g=-3)
    # the shime: not a sound while the fork speaks its first four notes; then one ... one ... one one oneoneone ... and stop
    t, d, k = 56., 9.2, 0
    while t < 119.2: q = (t - 24) / 96; v = .28 + .57 * q ** 1.6; v *= .50 if 84 < t < 97 else .75 if 70 < t < 84 else 1.; S.sh(b(t), min(.95, v), k % 2, g=2.5, jit=.8); S.sh(b(t), v * .7, 2, g=-1, jit=2) if t > 98 else None; S.hy(b(t), .20 + .45 * (q - .72) / .28, g=-5, p=.45) if t > 98 else None; t += d; d = max(1.28, d * .888); k += 1
    L = 21.6 / 24; S.st(b(98), ['D2', 'Eb2', 'D3', 'Ab3'], L, .95, players=14, trem=14., env=[(0, .15), (L, 1.1)], att=.2, rel=.02, pont=.3); S.br(b(100), ['D2', 'D3', 'Ab3'], 19.6 / 24, .95, players=8, env=[(0, .12), (.8, 1.05)], att=.2, rel=.02, growl=.2); S.add('fx', riser(.92, 260, 6500, seed=20), b(119.8), -1, lead=.92); S.pat(b(108), 'x.xxxxxx', lambda q, v, i: S.ngs(q, .42 + .06 * i, 4), 1.5); return S


# ======================================================================================================================
#  s21   to be continued
# ======================================================================================================================
def last():
    """While the brush writes, one dry koto plays the tune, so that somebody goes home humming it: D, A, Bb, A ... and the seal is the last note: one drum, one bell, D. Everything above 1 kHz is over before he speaks (f72)."""
    S = Band('last', fr('s21', 6), fr('s21', 96), tail=.1, choke=(fr('s21', 96), 1.15)); a = lambda q: fr('s21', q); t = a(54)
    for q, p, v, stop in ((8, 'D4', .60, 20), (19.5, 'A4', .64, 12), (31, 'Bb4', .72, 12), (42.5, 'A4', .62, 10.6)): S.kt(a(q), p, v, g=6.5, pan_=.05, room=-14, hall=-22, mute=stop / 24, wood=1.2)
    S.kt(t, 'D4', .74, g=5, pan_=.05, room=-14, hall=-14); S.kt(t, 'D3', .62, g=3, pan_=.05, room=-14, hall=-14); S.od(t, .95, 44., n=2, t60=2.2, g=1, stick=.08, slap=.12, temple=-9, hall=-9); S.ngs(t, .7, 3, g=-6); S.bell(t, .85, 73.42, 6., g=2, temple=-5, hall=None); S.tt(t, .45, 5., g=-9, bright=.35); return S


SCENES = dict(dawn=dawn, tremor=tremor, descent=descent, fight=fight, bullet=bullet, snap=snap, caught=caught, theft=theft, under=under, breach=breach, silence=silence, home=home, last=last)
GAIN = -11.                                                                                                        # dB, all scenes, before the master
TRIM = dict(dawn=-3.5, tremor=-1.5, descent=0., fight=1.8, bullet=-1., snap=1.5, caught=1., theft=-.5, under=-6., breach=-1.6, silence=8., home=-2.5, last=-2.5)            # dB per scene


def render_scene(name):
    t = time.time(); S = SCENES[name](); t1 = time.time(); o = S.render(); os.makedirs(PARTS, exist_ok=True); np.savez(os.path.join(PARTS, name + '.npz'), t0=S.t0, **{k: v.astype(np.float32) for k, v in o.items()}); return f'{name:9s} played {t1 - t:5.1f}s  mixed {time.time() - t1:4.1f}s  {S.k} events'


# ======================================================================================================================
#  mix, master, report
# ======================================================================================================================
def assemble():
    """Sum the scenes into the four family stems (before mastering)."""
    st = {f: np.zeros((LEN, 2)) for f in FAM}
    for nm in SCENES:
        z = np.load(os.path.join(PARTS, nm + '.npz')); i = int(round(float(z['t0']) * SR))
        for f in FAM: x = z[f]; a, b = max(0, i), min(LEN, i + len(x)); st[f][a:b] += x[a - i:b - i] * float(db(TRIM[nm]))
    return st


WIDTH = dict(percussion=2., plucked=3., winds=2.5, pads=4.5)                                                       # dB of extra side signal between 220 Hz and 1.8 kHz (above, the arrival-time differences are wide enough); the mono fold-down does not change


def widen(x, g, lo=220., hi=1800., floor=85.):
    """More side signal between lo and hi, none at all below `floor`: the bottom octave stands in the middle, like on a lacquer."""
    m, d = x.mean(1, keepdims=True), (x[:, :1] - x[:, 1:]) / 2; d = hp(d, floor, 2); d = d + lp(hp(d, lo, 1), hi, 1) * float(db(g) - 1); return np.concatenate([m + d, m - d], 1)


def master(st, gain=GAIN, ceiling=-1.2):
    """Linear EQ on every stem, a soft clip on the drums, then one common gain curve (bus glue x true-peak limiter), so that the four stems still add up to the master exactly."""
    for f in FAM: st[f] = widen(hp(st[f], 25, 2) * float(db(gain)), WIDTH[f])
    st['percussion'] = peq(st['percussion'], ('bell', 2600, -1.5, .7), ('hi', 6500, 2., .7)); st['plucked'] = peq(st['plucked'], ('bell', 2900, -3.5, .75)); st['winds'] = peq(st['winds'], ('bell', 2700, -1.5, .8), ('hi', 7000, 1.5, .7)); st['pads'] = peq(st['pads'], ('bell', 300, -1.5, .7), ('hi', 7000, 2., .7))
    d = st['percussion']; e = np.abs(d).max(1); k = np.where(e > .5, (.5 + .42 * np.tanh((e - .5) / .42)) / np.maximum(e, 1e-9), 1.); st['percussion'] = d * k[:, None]
    x = sum(st.values()); g1 = glue(x); y = x * g1[:, None]; g2 = limiter(y, ceiling); g = (g1 * g2)[:, None]; return x * g, {f: v * g for f, v in st.items()}, g1, g2


def section_table(x, st=None):
    rows = []
    for s, _, mood in TL.SHOTS:
        a, b = int(fr(s) * SR), int(fr(s, TL.DUR[s]) * SR); y = x[a:b]; L = lufs(y); M = lufs_blocks(y); c, o = third_octaves(y); k = lambda lo, hi: 10 * np.log10(np.sum(10 ** (o[(c >= lo) & (c < hi)] / 10)) + 1e-20); r = dict(shot=s, lufs=round(L, 1), momentary_max=round(float(M.max()), 1), peak_db=round(float(todb(np.abs(y).max())), 1), low=round(k(25, 200) - k(25, 18000), 1), mid=round(k(200, 1000) - k(25, 18000), 1), presence=round(k(1000, 4000) - k(25, 18000), 1), air=round(k(4000, 18000) - k(25, 18000), 1), corr=round(float(np.corrcoef(y[:, 0], y[:, 1])[0, 1]) if y.std() > 1e-7 else 1., 2))
        if st: r.update({f[:4]: round(lufs(st[f][a:b]), 1) for f in FAM})
        rows.append(r)
    return rows


HITS = dict(s02=(90, 132), s04=(0, 24), s05=(22,), s06=(0, 72, 96, 120), s07=(84,), s08=(0, 12, 48, 60), s09=(12, 36, 60, 84), s10=(12, 24, 36, 48), s11=(6, 12, 24, 36, 48, 60, 72, 84, 88, 92, 96, 100), s12=(100,), s13=(24,), s14=(8, 24, 48, 72),
            s15=(12, 32, 52, 72, 96), s16=(6, 72), s18=(140,), s19=(110, 114, 122), s20=(0, 6, 12, 36, 40, 44, 48, 72, 76, 80, 84), s21=(8, 19.5, 31, 42.5, 54))        # frames where the score itself must speak
SILENT = dict(s13=(66, 84), s18=(120,))                                                                                                        # locked cues it leaves to the effects on purpose: the flick, the splash, the crash
HOLES = (('s05', 21, 21.8), ('s07', 63, 83.7), ('s08', 6.6, 11.7), ('s09', 3.6, 11.7), ('s09', 31.6, 35.7), ('s09', 55.6, 59.7), ('s09', 79.6, 83.7), ('s10', 6.6, 11.7), ('s10', 21.6, 23.7), ('s10', 33.6, 35.7), ('s10', 45.6, 47.7), ('s11', 57.6, 59.7), ('s11', 78.6, 83.7), ('s11', 98.2, 99.7),
         ('s13', 64.2, 68.6), ('s16', 66.6, 71.7), ('s18', 96, 119.8), ('s21', .5, 7.5))                                                     # ... and where it must not
SOLOS = (('winds', 's01', 14, 34, 'D4'), ('winds', 's01', 40, 62, 'A4'), ('winds', 's02', 51, 67, 'D4'), ('winds', 's02', 72, 88, 'A4'), ('winds', 's02', 94, 109, 'Bb4'), ('winds', 's02', 114, 127, 'A4'), ('winds', 's02', 136, 150, 'D4'), ('winds', 's03', 16, 34, 'D4'), ('winds', 's03', 40, 54, 'A4'), ('winds', 's03', 88, 106, 'A4'), ('winds', 's03', 111, 120, 'D4'),
         ('plucked', 's15', 14, 30, 'D4'), ('plucked', 's15', 34, 50, 'A4'), ('plucked', 's15', 61, 70, 'Bb4'), ('plucked', 's15', 75, 92, 'A4'), ('winds', 's19', 18, 28, 'D4'), ('winds', 's19', 34, 44, 'A4'), ('winds', 's19', 51, 60, 'Bb4'), ('winds', 's19', 66, 74, 'A4'), ('winds', 's19', 113, 124, 'D4'), ('percussion', 's17', 4, 40, 'A6'),
         ('plucked', 's21', 9, 18, 'D4'), ('plucked', 's21', 21, 30, 'A4'), ('plucked', 's21', 33, 41, 'Bb4'), ('plucked', 's21', 44, 52, 'A4'))


def onset(x, t):
    """(error in ms, jump in dB) of the attack nearest to t: where the broadband envelope is halfway, in dB, between the level before and the peak after."""
    a = int((t - .08) * SR); y = x[max(0, a):a + int(.16 * SR)]; y = hp(np.pad(y, ((max(0, -a), 0), (0, 0))), 60, 1); w = N(.0012); e = 10 * np.log10(np.convolve((y ** 2).sum(1), np.ones(w) / w, 'same') + 1e-10); z = N(.08); pre = np.percentile(e[z - N(.05):z - N(.010)], 70); k = z - N(.014); post = e[k:z + N(.045)].max(); i = np.where(e[k:] > (pre + post) / 2)[0]
    return (float((k + i[0] - z) / SR * 1000), float(post - pre)) if post - pre > 2.5 else (float('nan'), float(post - pre))


def checks(x, st):
    """Everything that can go wrong without a listener noticing until it is too late."""
    out = []; say = lambda *a: (out.append(' '.join(str(q) for q in a)), print(*a)); E = [(f'{s}:{f}', *onset(x, fr(s, f))) for s, v in HITS.items() for f in v]; er = np.array([abs(e[1]) for e in E if np.isfinite(e[1])])
    say(f'cue sync: {len(er)}/{len(E)} attacks found, mean |error| {er.mean():.1f} ms, worst {er.max():.1f} ms'); say('   ' + '  '.join(f'{n} {e:+.0f}ms/{j:.0f}dB' for n, e, j in E))
    say('locked cues left to the effects on purpose: ' + '  '.join(f'{s}:{f}' for s, v in SILENT.items() for f in v))
    say('holes, peak dBFS: ' + '  '.join(f"{s} f{a:g}-{b:g}: {float(todb(np.abs(x[int(fr(s, a) * SR):int(fr(s, b) * SR)]).max())):.0f}" for s, a, b in HOLES)); o = []
    for fam, s, a, b, p in SOLOS:
        y = st[fam][int(fr(s, a) * SR):int(fr(s, b) * SR)].mean(1); f0 = hz(p); T, F = pitch_track(bp(y, f0 * .75, f0 * 1.35, 3), f0 * .8, f0 * 1.25, win=.05); F = F[np.isfinite(F)]; o.append(f'{s}:{a} {p} {float(np.median(cents(F, f0))):+.0f}c' if len(F) > 4 else f'{s}:{a} {p} ?')
    say('solo tuning, hall included: ' + '  '.join(o)); d = np.diff(hp(st['winds'] + st['pads'], 9000, 2).sum(1)); w = 240; m = len(d) // w; pk = np.abs(d[:m * w]).reshape(m, w).max(1); from_ = np.array([np.median(pk[max(0, i - 8):i + 9]) for i in range(m)]); sus = [i * w / SR for i in np.where((pk > 14 * from_ + 1e-5) & (pk > 2e-3))[0]]; hit = [fr(s, f) for s, v in HITS.items() for f in v]
    say('isolated high-frequency spikes (candidate clicks) in the sustained families, away from the hits: ' + (', '.join(f'{t:.3f}' for t in sus if min(abs(t - h) for h in hit) > .03)[:400] or 'none')); mono = lufs(np.repeat(x.mean(1)[:, None], 2, 1)); say(f'DC {np.abs(x.mean(0)).max():.1e}, stereo correlation {np.corrcoef(x[:, 0], x[:, 1])[0, 1]:.2f}, mono fold-down {mono - lufs(x):+.1f} LU, below 100 Hz correlation {np.corrcoef(*lp(x, 100, 4).T)[0, 1]:.2f}')
    a, b = int(fr("s08") * SR), int(fr("s12") * SR); say(f'fight s08-s11 {lufs(x[a:b]):.1f} LUFS; stems sum to the master within {float(todb(np.abs(sum(st.values()) - x).max())):.0f} dB'); return out


def picture(path, x, st, t0, t1, lo=35., w=1900):
    """One stretch of film: spectrogram, loudness (momentary / short-term), family levels, cue lines, shot names."""
    F = Fig(w, 980); a, b = int(t0 * SR), min(LEN, int(t1 * SR)); cu = [(f / 24, n) for f, n, *_ in TL.cues() if t0 <= f / 24 <= t1]; sh = [(TL.START[q] / 24, q) for q in TL.START if t0 - 1e-6 <= TL.START[q] / 24 <= t1]
    F.spec((60, 30, w - 80, 420), x[a:b], f'{t0:.1f} - {t1:.1f} s', lo=lo, rng_=(-78, 0), nfft=4096 if t1 - t0 > 12 else 2048); F.x = (t0, t1); F.marks([c[0] for c in cu], [c[1] for c in cu], (90, 170, 220), rows=6); F.marks([q[0] for q in sh], None, (255, 255, 255)); [F.text(F.px(q) + 3, 432, n, 13, (255, 255, 255)) for q, n in sh]
    F.axes((60, 500, w - 80, 190), (t0, t1), (-60, -5), 'loudness: momentary (400 ms), 100 ms fine (grey)', yt=[-60, -50, -40, -30, -20, -16, -10], xt=[q for q, _ in sh]); pad = np.zeros((N(.2), 2)); y = np.concatenate([x[max(0, a - N(.2)):a] if a else pad, x[a:b], x[b:b + N(.2)] if b < LEN else pad])
    f = lufs_blocks(y, .1, .02); F.line(t0 - .2 + .05 + np.arange(len(f)) * .02, f, (95, 95, 105)); m = lufs_blocks(y, .4, .05); F.line(t0 + np.arange(len(m)) * .05, m, 0, 2); F.marks([q[0] for q in sh], None, (120, 120, 120)); F.marks([c[0] for c in cu], None, (60, 90, 110))
    F.axes((60, 740, w - 80, 190), (t0, t1), (-65, -10), 'families, 200 ms loudness', yt=[-60, -50, -40, -30, -20, -10], xt=[q for q, _ in sh])
    for i, k in enumerate(FAM): v = lufs_blocks(st[k][a:b], .2, .04); F.line(t0 + .1 + np.arange(len(v)) * .04, v, i); F.text(300 + 140 * i, 722, k, 13, F.COL[i])
    F.marks([q[0] for q in sh], None, (120, 120, 120)); F.marks([c[0] for c in cu], None, (60, 90, 110)); F.save(path)


def load_mix(): return sf.read(os.path.join(OUT, 'stem_score.wav'))[0], {f: sf.read(os.path.join(WORK, f'score_{f}.wav'))[0] for f in FAM}


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    names = [a for a in argv if a in SCENES] or (list(SCENES) if not {'--master', '--report'} & set(argv) else [])
    if '--report' not in argv: names += [n for n in SCENES if n not in names and not os.path.exists(os.path.join(PARTS, n + '.npz'))]
    if names:
        for h in HALLS: hall_ir(h)
        t = time.time(); names.sort(key=lambda n: -dict(fight=20, breach=8, home=7, descent=6, dawn=5, theft=4, bullet=4).get(n, 1))
        if len(names) == 1: print(render_scene(names[0]))
        else:
            with ProcessPoolExecutor(min(4, len(names))) as ex: [print(q, flush=True) for q in ex.map(render_scene, names)]
        print(f'rendered in {time.time() - t:.1f}s')
    if '--report' not in argv:
        x, st, g1, g2 = master(assemble()); os.makedirs(WORK, exist_ok=True); sf.write(os.path.join(OUT, 'stem_score.wav'), x.astype(np.float32), SR, subtype='FLOAT'); [sf.write(os.path.join(WORK, f'score_{f}.wav'), st[f].astype(np.float32), SR, subtype='FLOAT') for f in FAM]
        print(f'master: {lufs(x):.1f} LUFS, true peak {true_peak(x):.2f} dBTP, glue max {todb(g1.min()):.1f} dB, limiter max {todb(g2.min()):.1f} dB (more than 3 dB for {np.mean(g2 < .708) * LEN / SR:.2f}s)')
        rows = section_table(x, st); print(' '.join(f'{k[:6]:>6s}' for k in rows[0])); [print(' '.join(f'{str(v):>6s}' for v in r.values())) for r in rows]; json.dump(rows, open(os.path.join(WORK, 'sections.json'), 'w'), indent=1); checks(x, st)
    else:
        x, st = load_mix(); checks(x, st); [picture(os.path.join(WORK, f'report_{i + 1}.png'), x, st, a, b) for i, (a, b) in enumerate(((0, 33), (33, 61), (61, 98)))]


if __name__ == '__main__': main(sys.argv[1:])
