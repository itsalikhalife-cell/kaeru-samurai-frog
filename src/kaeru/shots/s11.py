"""s11 Up the stick (120 f). "So I will come to you." He beats the stick down onto the lip and jumps on it (f6), sprints up it like a bridge into the sky; the lens flies ahead of him and looks back down:
the bowl shrinks to a glowing coin. f30 he makes the mistake of looking down. f60 he hurdles the second stick that comes scraping down the first; from there on it is pure joy, arms wide like a child on a wall.
f96 both feet on the very end, f100 a frog's leap into the storm, blade overhead, black against the lightning.
The bridge is one straight line pivoting on the lip; everything he does is laid out along it: s = cm from its tip, n = up from the lacquer, r = to his right (kitchen side, where the lens is)."""
import math
import sys
import numpy as np
from .. import anim as A, core as C, poses as PO, props, rig as R
SHOT = dict(id='s11', dur=120, mood='fight')
Q = 1.6                                                                                             # size of the enemy, the same in s10
LAND, HURDLE, PLANT, LAUNCH = 6, 60, 96, 100
STEPS = ((9.5, 'R'), (13., 'L'), (16.75, 'R'), (20.1, 'L'), (23.5, 'R'), (26.9, 'L'), (30.25, 'R'), (34.25, 'L'), (38.5, 'R'), (42.5, 'L'), (46., 'R'), (49.4, 'L'), (52.75, 'R'), (64.75, 'L'), (66.75, 'R'), (70.75, 'L'), (74.6, 'R'), (78.4, 'L'), (82.1, 'R'), (85.75, 'L'), (89.4, 'R'), (93., 'L'))      # every footfall, measured on the lacquer
EVENTS = [(3, 'clack', dict(what='the stick slaps down on the lip', power=.7, pos=(-.35, -10.3, 8.2))), (LAND, 'land_wood', dict(pos=(-2.9, -12., 11.8))), (10, 'run_wood', dict(until=96)), (48, 'scrape', dict(until=64, what='stick b scrapes down stick a, sparks')),
          (HURDLE, 'hurdle', dict(off=55.4, on=64.75)), (PLANT, 'step', dict(foot='B', power=1.3, what='both feet on the very end')), (LAUNCH, 'launch', {}), (102, 'thunder', dict(power=1.)), (107, 'thunder', dict(power=.9))] + [(f, 'step', dict(foot=g)) for f, g in STEPS]
HEAD = A.norm([-.699, -.359, 0.]); RIGHT = np.cross(HEAD, [0, 0, 1.])                                 # where the bridge leads (s10's stick), and his right hand side
DIR = A.norm(HEAD * math.cos(math.radians(43)) + np.array([0, 0, math.sin(math.radians(43))]))         # mean direction, for the speed lines
TV, HEADUP = -17., 28.                                                                              # lean of the runner against the vertical, chin up
S0, S1 = 5.0, 47.1                                                                                  # lands here, leaves from here (the stick is 48 long)
LIP = np.array([-.35, -math.sqrt(10.3 ** 2 - .35 ** 2), 7.94])                                        # centre of the round lip under the stick


# ---- his way up: speed along the stick -> place and stride -----------------------------------------------------------------------------
_v = A.Track([(6, .10), (9, .06, 'io'), (11, .30, 'io'), (17, .50, 'io'), (29, .50), (33, .40, 'io'), (40, .42, 'io'), (46, .50, 'io'), (55, .50), (64, .50), (66, .40, 'out'), (72, .52, 'io'), (90, .54), (95.6, .40, 'io'), (96, 0., 'out')])
_F = np.arange(6, 96.01, .125); _S = np.concatenate([[0], np.cumsum([_v(f + .0625) for f in _F[:-1]])]) * .125; _K = (S1 - S0) / _S[-1]
def s_at(f): return float(np.interp(f, _F, S0 + _S * _K))


STRIDE = A.Track([(6, 1.05), (20, 1.2, 'io'), (66, 1.2), (74, 1.42, 'io'), (90, 1.36), (95, 1.1, 'io')])
_T = np.concatenate([[0], np.cumsum([_v(f + .0625) * _K / (2.89 * STRIDE(f + .0625)) for f in _F[:-1]])]) * .125
def turns(f): return float(np.interp(f, _F, _T))


def mix(P, T, w):
    """Blend pose P towards the channels of T."""
    if w <= 0: return P
    for k, x in T.items():
        b = P.get(k, R.NEUTRAL.get(k, 0.)); P[k] = A.slerp_dir(b, x, w) if k in A.PoseTrack.DIRS or k in ('handL_fwd', 'handL_palm') else np.asarray(b, float) + (np.asarray(x, float) - np.asarray(b, float)) * w if hasattr(x, '__len__') else b + (x - b) * w
    return P


FLY = dict(hip=(0, 0, 0), hip_rot=(10, 6, 0), torso=(8, 6, 0), head=(-14, -6, 0), footL=(.22, -.35, .30), footR=(-.26, .80, .10), footL_rot=(-6, 0, 0), footR_rot=(54, 0, 0), heelL=0., heelR=0., handL=(.86, -.62, .66), fistL=0., gripL=0., sw_pos=(-1.10, -.06, .30), sw_dir=(-.60, .62, .50), sw_edge=(-.3, -.4, -.8))
SQUAT = dict(hip=(-.03, .17, -.39), hip_rot=(13, 9, 0), torso=(22, 8, 0), head=(-34, -10, 0), footL=(.12, -.39, 0), footR=(-.12, .20, 0), footL_rot=(0, 26, 0), footR_rot=(0, -40, 0), kneeL=53., kneeR=70., heelL=0., heelR=3., handL=(.62, -.92, -.20), fistL=.05, gripL=0., sw_pos=(-1.12, .12, .16), sw_dir=(-.52, .80, .30), sw_edge=(-.2, 0, -1))
OVER = dict(hip=(0, 0, .06), hip_rot=(16, -10, 0), torso=(20, 10, 0), head=(-30, 0, 0), footL=(.18, -1.16, .50), footR=(-.62, .50, .52), footL_rot=(-26, 0, 0), footR_rot=(40, -40, 0), heelL=0., heelR=0., kneeR=30., handL=(1.02, -.86, .30), fistL=0., gripL=0., sw_pos=(-1.26, .04, .34), sw_dir=(-.66, .62, .42), sw_edge=(-.3, -.3, -.9))
WINGS = dict(handL=(1.52, -.34, .86), fistL=0., sw_pos=(-1.46, -.30, .80), sw_dir=(-.80, .10, .60), sw_edge=(-.3, -.3, -.9), elbowL=0.)      # arms thrown up and out: the front seat of a roller coaster
COIL = dict(hip=(0, .34, -.32), hip_rot=(9, 0, 0), torso=(22, 5, 0), head=(-36, -5, 0), footL=(.25, -.01, 0), footR=(-.23, .04, 0), footL_rot=(0, 38, 0), footR_rot=(0, -38, 0), kneeL=76., kneeR=73., heelL=12., heelR=14., gripL=1., handL=(.3, -.8, -.4), sw_pos=(-.69, -.68, .13), sw_dir=(-.36, .78, .10), sw_edge=(-.1, 0, -1), squash=.90)      # a frog about to jump: knees wide, haunches low
LEAP = dict(hip=(0, 0, .06), hip_rot=(-6, 0, 0), torso=(-12, 0, 0), head=(-22, -20, 0), footL=(.30, .62, -.46), footR=(-.32, .40, -.40), footL_rot=(76, 8, 0), footR_rot=(72, -8, 0), heelL=0., heelR=0., gripL=1., handL=(.4, -.7, .9), sw_pos=(-.05, -1.28, .80), sw_dir=(-.10, .36, .93), sw_edge=(0, -.93, .36), elbowL=-20., elbowR=-36., squash=1.10)
HANG = dict(hip=(0, 0, .04), hip_rot=(2, 0, 0), torso=(-19, -5, -1), head=(-25, -32, 0), footL=(.24, -1.05, .60), footR=(-.28, 1.02, -.18), footL_rot=(-24, 6, 0), footR_rot=(66, -8, -45), gripL=1., sw_pos=(.03, -1.42, 1.30), sw_dir=(0, .58, .81), sw_edge=(0, -.81, .58), shL=(-.05, -.06, .11), shR=(-.01, -.22, .07), elbowL=-38., elbowR=-62., squash=1.05)      # blade back over his crest, both fists in front of the chin and never in the open mouth, one knee high, the other leg still pushing, his face turned to us
SPEAR = dict(hip=(0, 0, .06), hip_rot=(-8, 0, 0), torso=(-10, 0, 0), head=(-34, -12, 0), footL=(.24, .46, -.44), footR=(-.30, .30, -.34), footL_rot=(74, 0, 0), footR_rot=(70, 0, 0), gripL=1., sw_pos=(0, -1.20, 1.25), sw_dir=(0, -.10, .99), sw_edge=(0, -.99, -.10), elbowL=10., elbowR=10., squash=1.08)      # and everything goes forward into one line: this is how s12 finds him


def euler(M):
    """(pitch, yaw, roll) of a rotation, the inverse of rig.pyr."""
    g = math.degrees; return (g(math.asin(A.clamp(M[2, 1], -1, 1))), g(math.atan2(-M[0, 1], M[1, 1])), g(math.atan2(-M[2, 0], M[2, 2])))


def soles(P, q, M, n):
    """Seen from his root, in world axes: the middle of his ten toes, and how far his lowest bit of sole reaches along n."""
    k = np.array([q ** -.5, q ** -.5, q]); F = np.array([[M @ ((np.asarray(P['foot' + t], float) + R.pyr(P[f'foot{t}_rot']) @ np.array([0, y, 0])) * k) for y in (.10, -.40, -.84)] for t in 'LR']); return F[:, 2].mean(0), float((F @ n).min())


def act(sk):
    """The performance. sk = the baked sticks: his feet live on the real lacquer. `tip` is the lean of his body against the vertical (+ = forward), whatever the bridge does."""
    P0 = np.array([2.105, -10.083, 8.2]); Y0 = R.rz(-112.)                                             # where s10 leaves him
    def bridge(f, s): p, n = sk.surface('a', f, s); fw = sk.axis('a', f); return p, np.stack([np.cross(-fw, n), -fw, n], 1)
    pt = A.PoseTrack(dict(tip=-20., fly=1., squat=0., over=0., wings=0., coil=0., leap=0., hang=0., spear=0., brow=1., squint=.35, pupil=.60, blink=0., mouth=.10, smile=-.2, cheeks=0., squash=1., look_y=0., look_p=0., tilt=0., roll=0.))
    # -- landing
    pt.move(2.5, 6, 'in', fly=0., squat=1.); pt.move(5.6, 7.4, 'out', squash=.84, cheeks=.4); pt.move(8, 10.5, 'io', squash=1.04, cheeks=0.); pt.move(8, 11.5, 'io', squat=0.); pt.move(10.5, 14, 'io', squash=1.); pt.move(5, 7, 'out', blink=.35); pt.move(7.4, 9, 'io', blink=0.)
    pt.move(3, 8, 'io', tip=-12.); pt.move(8, 14, 'io', tip=TV); pt.move(9, 11, 'out', mouth=.30); pt.move(14, 20, 'io', mouth=.12)
    # -- do not look down
    pt.move(28, 32, 'io', look_y=-30., look_p=10.); pt.move(29.5, 32, 'out', blink=-.25, brow=-.8, squint=0., pupil=.40, mouth=.28, smile=-.5); pt.move(31, 35, 'io', wings=.75, tip=TV - 10., roll=7.); pt.move(35, 38.5, 'io', roll=-6.); pt.move(38.5, 42, 'io', roll=0.)
    pt.move(38, 43, 'io', look_y=0., look_p=0.); pt.move(40, 46, 'io', brow=.35, blink=0., squint=.10, pupil=.75, smile=.65, mouth=.18, cheeks=.10); pt.move(42, 48, 'io', wings=0., tip=TV)
    # -- hurdle
    pt.move(51, 56, 'io', look_p=20.); pt.move(61, 66, 'io', look_p=0.); pt.move(49, 52, 'out', brow=1., squint=.15, blink=-.10, pupil=.50, smile=-.1, mouth=.10); pt.move(52, 55, 'io', squash=.90); pt.move(55, 57, 'out', squash=1.08); pt.move(54.6, 58, 'io', over=1.); pt.move(61.5, 65, 'io', over=0.); pt.move(60, 64, 'io', squash=1.)
    pt.move(55, 58, 'out', mouth=.55, smile=.3); pt.move(64.6, 66.4, 'out', squash=.88); pt.move(66.4, 70, 'io', squash=1.)
    # -- joy
    pt.move(63, 68, 'io', brow=-.15, squint=.12, blink=-.05, pupil=.85, smile=1., mouth=.55, cheeks=.25); pt.move(67, 73, 'io', wings=1., tip=TV - 6.); pt.move(74, 78, 'io', roll=11.); pt.move(80, 85, 'io', roll=-11.); pt.move(85, 90, 'io', roll=0.); pt.move(76, 79, 'io', squint=.55, mouth=.70); pt.move(82, 86, 'io', squint=.12, mouth=.50)
    # -- the end of the bridge
    pt.move(82.5, 87.5, 'io', wings=0.); pt.move(88, 92, 'io', brow=.9, squint=.30, pupil=.60, smile=.2, mouth=.15, cheeks=0.); pt.move(92.5, 96, 'io', coil=.75, tip=-8.); pt.move(96, 97.8, 'io', coil=1., tip=-4.); pt.move(97.8, 100.2, 'in', coil=0., leap=1.); pt.move(98, 101, 'io', tip=28., mouth=.12, brow=1., squint=.25); pt.move(102.6, 105.4, 'io', mouth=1.); pt.move(99, 100.6, 'out', squash=1.14); pt.move(101, 108, 'io', squash=1.03); pt.move(100.6, 104.6, 'io', hang=1.); pt.move(110.5, 122, 'io', spear=1.); pt.move(101, 108, 'io', tip=34.); pt.move(109, 122, 'io', tip=56.); pt.move(115, 122, 'io', mouth=.55)
    hold = {}; air = A.Track([(100, 0.), (124, 16.5, 'out3')]); COM = np.array([0, -.1, 1.35]); up_way = A.norm(HEAD * .50 + np.array([0, 0, .87]))
    def pose(f):
        T = pt.at(f); s = s_at(f); W = {k: T.pop(k) for k in ('tip', 'fly', 'squat', 'over', 'wings', 'coil', 'leap', 'hang', 'spear', 'look_y', 'look_p', 'tilt', 'roll')}; p, B = bridge(min(f, LAUNCH), s); n = B[:, 2]
        ph = turns(f) + .62; J = PO.run(ph, stride=STRIDE(f), lift=.52); P = {**R.NEUTRAL, **J}; s_, b_ = math.sin(math.tau * (ph + .12)), math.cos(2 * math.tau * (ph - .06))
        P['handL'] = np.array([1.08, -.40 + .62 * s_, .06 + .26 * abs(s_)]); P['fistL'] = .45; P['sw_pos'] = np.array([-1.16, -.10 - .20 * s_, .06 + .06 * b_]); P['sw_dir'] = A.norm([-.74, .60 - .10 * s_, .30 + .07 * b_]); P['sw_edge'] = np.array([-.2, -.1, -1.])      # arms wide enough to be seen past that head: left pumps, right holds the blade out and back over the gold
        for t, x in (('L', .10), ('R', -.10)): P['foot' + t] = np.array(P['foot' + t], float) * [0, 1, 1] + [x, 0, 0]                                     # one foot before the other on the top line
        mix(P, SQUAT, W['squat']); mix(P, FLY, W['fly']); mix(P, OVER, W['over']); mix(P, WINGS, W['wings']); mix(P, COIL, W['coil']); mix(P, LEAP, W['leap']); mix(P, HANG, W['hang']); mix(P, SPEAR, W['spear'])
        if 97 < f < 102: g = math.sin(math.pi * (f - 97) / 5.) ** 2; P['sw_pos'] = np.asarray(P['sw_pos'], float) + np.array([-.55, -.10, .10]) * g; P['sw_dir'] = A.norm(np.asarray(P['sw_dir'], float) + np.array([-.9, 0, .3]) * g)      # the blade comes up round his right side, not through his head
        q = T.pop('squash') * P.pop('squash', 1.); el = math.degrees(math.asin(A.clamp(B[2, 1] * -1, -1, 1))); lean = W['tip'] + el; Rl = R.rx(lean); Rt = B @ Rl @ R.ry(W['roll'])
        # the feet belong to the stick, not to the leaning body: undo lean and squash for them while he stands on it
        grounded = (1 - W['fly']) * (1 - W['leap']); k = np.array([q ** .5, q ** .5, 1 / q])
        U = R.slerp_R(np.eye(3), (Rl @ R.ry(W['roll'])).T, grounded)
        for t in 'LR': a = np.asarray(P['foot' + t], float); b = (U @ a) * k; P['foot' + t] = a + (b - a) * grounded; P[f'foot{t}_rot'] = euler(U @ R.pyr(P[f'foot{t}_rot']))
        hop = 1.80 * math.sin(math.pi * A.clamp((f - 55.2) / 9.6)) ** .9 if 55.2 < f < 64.8 else 0.
        pos = p + n * hop
        if f < LAND: u = (f + 1.) / 7.; pl, Bl = bridge(LAND, S0); pos = A.lerp(P0 + [0, 0, .2], pl, u) + np.array([0, 0, 1.7 * 4 * u * (1 - u)]); Rt = R.slerp_R(Y0 @ R.rx(14.), Bl @ Rl, A.ease('io', u))
        if f >= PLANT:                                                                                                                      # the legs push him off: the toes stay where they are until f100
            toe, low = soles(P, q, Rt, n)
            if f == PLANT: hold['toe'] = toe
            elif 'toe' not in hold: pose(PLANT)
            d = hold['toe'] - toe; pos = pos + (d - n * (d @ n)) - n * low
            if f == LAUNCH: hold['com'] = pos + Rt @ COM
            elif f > LAUNCH:                                                                                                            # from here on he is a stone: his middle flies, the limbs move round it
                if 'com' not in hold: pose(LAUNCH)
                pos = hold['com'] - Rt @ COM + up_way * air(f)
        P['pos'], P['R'], P['squash'] = pos, Rt, q
        P['head'] = np.asarray(P['head'], float) + [W['look_p'] - HEADUP * (1 - W['leap']), W['look_y'], W['tilt'] - .5 * W['roll']]
        P.update({k_: T[k_] for k_ in ('brow', 'squint', 'pupil', 'blink', 'mouth', 'smile', 'cheeks')}); P['sheathed'] = 0.; P['gripR'] = 1.; P['throat'] = .15 * (.5 + .5 * math.sin(f * 1.1))
        # the glance down: the bowl itself lies 138 to 154 degrees behind him, no eye gets there (both hit their stop, squint apart, and the back of the ball shows). He looks past the lens, low and to his right, which on the screen is at the bowl; there and back the look sinks under the lens, never through it
        w_ = A.ramp(f, 28, 31) * (1 - A.ramp(f, 38, 42)); past = pos + np.array([0, 0, 2.7]) + (HEAD * .605 + RIGHT * .715 + np.array([0, 0, .335])) * 22.
        ahead = p + DIR * 11 + n * 3.0; g_ = ahead + (past - ahead) * w_ - np.array([0, 0, (6. if f < 34 else 14.) * w_ * (1 - w_)]); bx = sk.point('b', f, 2.4); g_ = g_ + (bx - g_) * A.ramp(f, 48, 51) * (1 - A.ramp(f, 54, 58)); g_ = g_ + (pos + HEAD * 9 + np.array([0, 0, 13.]) - g_) * A.ramp(f, 94, 98); P['gaze'], P['gaze_w'] = g_, 1.
        P['wind'] = -DIR * 170 * A.ramp(f, 4, 14) + np.array([0, 0, 40.]); return P
    return pose


def aim(eye, P, uv, lens, roll):
    """The point the lens must look at so that world point P lands at uv (-1..1) in the picture."""
    P, eye = np.asarray(P, float), np.asarray(eye, float); d = P - eye; dist = np.linalg.norm(d); fw = d / dist; h = 18. / lens
    for _ in range(8):
        M = C.look_at(eye, eye + fw, roll); q = M[:3, :3].T @ d; x, y = -q[0] / q[2] / h, -q[1] / q[2] / h * (2560 / 1072); fw = A.norm(fw + M[:3, 0] * (x - uv[0]) * h * .9 + M[:3, 1] * (y - uv[1]) * h * (1072 / 2560) * .9)
    return eye + fw * dist


def build(S):
    st = S.stage(); st.place('HASHI_BOX', (-52., -27.5, 0)); ram = S.ramen()                          # the box of chopsticks where s08 and s09 have it: seen from above it reads as a black hand
    # -- the enemy: a is the bridge, resting on the lip; it dips under him, and somebody up there swings and lifts it to shake him off. b comes scraping down it ----------------
    el = A.Track([(-2, 37.6), (2.8, 36.4, 'in'), (6, 36.6), (8, 35.2, 'out'), (12, 36.8, 'io'), (64, 41.5, 'io'), (66.5, 40.6, 'out'), (96, 45.6, 'io'), (98.4, 44.8, 'io'), (99.6, 44.8), (101, 43.2, 'out'), (104, 46.4, 'io'), (108, 45.4, 'io')])
    swing_a = A.Track([(62, 0.), (71, 4.5, 'io'), (81, -4., 'io'), (92, 0., 'io')]); sway = lambda f: .45 * float(A.noise1(f * .16, 3)) * A.ramp(f, 10, 20) + swing_a(f)
    tilt = A.Track([(-2, 1.), (3, 0., 'in'), (4.2, .10, 'out'), (5.4, 0., 'in')])                    # the tip falls on the lip, bounces once
    def axis(f): e = math.radians(el(f)); return HEAD * math.cos(e) + np.array([0, 0, math.sin(e)])
    def bar(f):
        d = axis(f); n = np.cross(RIGHT, d); n = A.norm(n if n[2] > 0 else -n); d = A.norm(d + RIGHT * math.sin(math.radians(sway(f)))); rest = LIP + n * (.26 + .455) - d * .9; t = tilt(f); return rest + (np.array([.522, -9.862, 10.248]) - rest) * t if f < 3 else rest + np.array([0, 0, 1.2 * t]), d
    xb = A.Track([(34, 60.), (47.5, 34.5, 'io'), (57.5, s_at(57.5) + .15, 'lin'), (63.5, 20., 'lin'), (74, 6., 'lin')])                          # b scrapes down a: cm from a's tip
    def stk(f):
        t, d = bar(f); n = A.norm(np.cross(np.cross(d, [0, 0, 1.]), d)); n = n if n[2] > 0 else -n
        x = xb(f); up = A.Track([(34, 5.), (45.5, 0., 'io'), (64, 0.), (120, 60., 'in')])(f)
        bd = A.norm(-RIGHT * .93 + d * .28 + n * .22); c = t + d * x + n * (props.stick_h(x / Q) * Q + .43 + up); return dict(a=(t, d, props.flat_roll(d)), b=(c - bd * 2.4, bd, props.flat_roll(bd, n)))
    sk = S.sticks(stk); sk.rescale(Q); fr = S.frog(act(sk))
    plates = dict(L=A.Track([(99, -6.2), (104, 58., 'io'), (107, 60., 'io')]), R=A.Track([(98, 7.4), (103.5, 60., 'io'), (107, 60.6, 'io')]))      # his shoulder plates follow the great blow in five frames; the rig alone throws them up in one
    for q in 'LR': fr.plate(q, lambda f, a, q=q: plates[q](f) if plates[q].K[0][0] <= f <= 107 else a)
    # -- the lens flies ahead of him and looks back down; at the end it lets him pass and sees him leave -----------------------------------------------------
    # OFF: where the lens is, seen from the place under his feet: along the stick, up from it, to his right. AT: where his head sits in the picture.
    sp = lambda *k: A.Track([(f, v, 'spline') for f, v in k]); Z = np.array([0, 0, 1.]); hz = lambda h, z, r: ((h + z) * .7071, (z - h) * .7071, r)
    off = sp((-4, (9.8, 2.6, 4.4)), (4, (8.6, 2.6, 3.6)), (12, (8.0, 2.8, 2.8)), (22, (7.4, 3.0, 2.4)), (34, (7.0, 3.6, 2.2)), (46, (7.4, 3.0, 3.0)), (60, (5.8, 1.8, 6.0)), (72, (6.8, 3.0, 3.1)), (84, (6.8, 3.4, 2.6)), (94, (6.4, 3.0, 4.0)), (104, (6.4, 3.0, 4.0)))
    at = sp((-4, (-.02, -.05)), (3, (.08, .00)), (8, (.12, .16)), (12, (.12, .15)), (33, (.10, .08)), (42, (.12, .15)), (50, (.16, .20)), (60, (.10, .28)), (72, (.16, .18)), (82, (.16, .20)), (90, (.02, .16)), (96, (-.14, .02)), (99.4, (-.20, -.08)), (102, (-.10, .09)), (108, (-.02, .05)), (123, (.10, .16)))
    lens = sp((-4, 27.), (6, 26.), (20, 23.), (34, 20.), (60, 18.5), (84, 17.), (92, 19.), (99, 23.), (106, 26.), (123, 27.)); roll = sp((-4, -5.), (10, -7.), (34, 6.), (60, -5.), (84, 8.), (99, -3.), (123, -7.))
    smooth = lambda f: float(np.mean([s_at(A.clamp(f + k, 6, 96)) for k in range(-5, 6)]))
    hd = np.array([fr.world('head', f, (0, -.3, 2.6)) for f in range(120)])
    def calm(f, sg=2.2): w = np.exp(-(np.arange(-9, 10) / sg) ** 2); return sum(a * hd[int(A.clamp(f + k, 0, 119))] for k, a in zip(range(-9, 10), w / w.sum()))
    pane = sp((94, (-3., -105., 14.)), (102, (-6., -105., 20.)), (112, (-6., -105., 38.)), (123, (-6., -105., 44.))); far = sp((94, 10.5), (100, 11.8), (108, 12.8), (123, 15.2)); swing = A.Track([(83, 0.), (96.5, 1., 'io')])      # the clean middle pane of the storm window stays behind him
    def eye(f):
        q = A.clamp(f, 0, 119); g = A.clamp(f, 6, 99); p, n = sk.surface('a', g, smooth(f)); o = off(f); e = p + sk.axis('a', g) * o[0] + n * o[1] + RIGHT * o[2]; w = swing(f)
        if w > 0: c = calm(q, 4.5) - [0, 0, .9]; e = A.lerp(e, c + A.norm(c - pane(f)) * far(f), w)
        return e
    touch = calm(8, 1.5); look = lambda f: A.lerp(touch, calm(A.clamp(f, 0, 119), 1.6), .62 + .38 * A.ramp(f, 4, 10)) if f < 10 else calm(A.clamp(f, 0, 119), 2.2 - 1.5 * A.ramp(f, 90, 96))                      # the lens waits where he is going to land
    S.camera(eye, lambda f: aim(eye(f), look(f), at(f), lens(f), roll(f)), lens=lens, focus=lambda f: fr.world('head', max(0, min(119, f)), (0, -.5, 2.8)), fstop=A.Track([(0, .5), (60, .5), (76, 1.1, 'io'), (90, 1.1), (99, .9, 'io')]), roll=roll, shake=[(3, .5), (6, .9), (65, .6), (100, .3)], handheld=.8)
    if '--raw' in sys.argv or S.mode in ('check', 'fast'): return
    # -- effects
    import bpy
    from mathutils import Matrix
    from .. import fx
    S.crisp(3, obs=list(sk.ob.values())); S.finish(fx=False); ks = list(range(-1, 121)); cl = lambda f: min(max(f, 0), 119); chest = lambda f: fr.world('chest', cl(f), (0, 0, 1.7))
    fx.speed_lines(8, 97, chest, DIR, n=46, alpha=.14); fx.sword_trail(fr, 98, 99, length=3., gain=.45, width=.26); fx.steam(0, 119, 1., frog=fr, shot=S)
    rub = lambda f: sk.surface('a', cl(f), xb(f))[0]; along = lambda f: sk.axis('a', cl(f)); near = lambda f: .45 * float(np.linalg.norm(rub(f) - S.cam_M[f][:3, 3]))
    from .s09 import ride                                                                            # the racing lens does not drag the sparks sideways into strips of gold paper
    ride(S, fx.sparks('scrape', (48, 64), rub, lambda f: -.75 * along(f) + sk.surface('a', cl(f), xb(f))[1] * .55, 210, power=.62, spread=26., life=.24, near=(near(57), 2 * near(57)), light=.25, seed=2), 47, 75)
    for k in ('SLASH_L', 'SLASH_R', 'RIM_R'):                                                        # the blue window in an orange yolk is lilac, raw meat: no window in the two eggs
        q = st.lights[k].light_linking.receiver_collection
        if q is not None: [(q.objects.link(o), setattr(q.collection_objects[-1].light_linking, 'link_state', 'EXCLUDE')) for o in (ram.ob['EGG_A'], ram.ob['EGG_B']) if o.name not in q.objects]
    # -- light: the bowl becomes a glowing coin while the room under him falls into the dark; at the launch every lamp in front of him goes out and the storm goes on
    def card(name, pos, to, size, color, objs):
        L = bpy.data.lights.new(name, 'AREA'); L.shape = 'DISK'; L.size = size; L.color = color; o = bpy.data.objects.new(name, L); st.co.objects.link(o); o.matrix_world = Matrix(C.look_at(pos, to).tolist()); o.visible_camera = o.visible_glossy = False
        c = bpy.data.collections.new('LL_' + name); [c.objects.link(q) for q in objs]; o.light_linking.receiver_collection = c; return L
    coin = card('L_COIN', (0, 0, 27.), (0, 0, 6.7), 15., (1., .60, .26), [q for q in ram.ob.values() if getattr(q, 'type', '') == 'MESH']); C.bake_curve(coin, 'energy', 0, ks, [5200. * A.ramp(f, 24, 74) for f in ks])
    for name, k, seat in (('L_DEEP', 5., False), ('L_DEEP_SEAT', 2.5, True)):                          # the floor of the bar far below him: he is high up, and we feel it; dark again before the storm. The leather of the stools gets half of it, or it is a pink disc beside his hand
        deep = card(name, (-40., -95., 60.), (-10., -50., -95.), 50., (.16, .48, .80), [q for q in st._sub('room').objects if q.type == 'MESH' and (q.name == 'ROOM_tint') == seat]); C.bake_curve(deep, 'energy', 0, ks, [220000. * (k + (1 - k) * A.ramp(f, 84, 94)) for f in ks])
    # the road under his feet: a long warm card that only his stick sees, always near its mirror angle, so that one clean line of light runs along the lacquer from his toes towards the lens
    L = bpy.data.lights.new('L_ROAD', 'AREA'); L.shape = 'RECTANGLE'; L.size, L.size_y, L.color = 2., 46., (1., .78, .52); o = bpy.data.objects.new('L_ROAD', L); st.co.objects.link(o); o.visible_camera = False; c = bpy.data.collections.new('LL_ROAD'); c.objects.link(sk.ob['a']); o.light_linking.receiver_collection = c; Ms = []
    for f in ks:
        g = cl(f); d = sk.axis('a', g); p, n = sk.surface('a', g, smooth(g) + 2.5); v = A.norm(S.cam_M[g][:3, 3] - p); m = A.norm(v - d * (v @ d)); u = np.cross(d, m); u = u if u @ RIGHT < 0 else -u; m = A.norm(m * math.cos(math.radians(38)) + u * math.sin(math.radians(38))); Ms.append(C.look_at(p + (2 * (m @ v) * m - v) * 30., p, up=d))
    C.bake_matrix(o, ks, np.array(Ms)); C.bake_curve(L, 'energy', 0, ks, [3000. * A.ramp(f, 2, 7) * (1 - A.ramp(f, 46, 56)) for f in ks])
    # his blade above the pond (f5-48) and in the dip (f67-87): a lamp in it is a blank white bar, dark wood in it a brown thread. Steel is a cool card that nothing but the blade sees, at its mirror angle, as in s10, much weaker
    L = bpy.data.lights.new('L_BLADE', 'AREA'); L.shape = 'RECTANGLE'; L.size, L.size_y, L.color = 5.4, 15.6, (.70, .85, 1.); o = bpy.data.objects.new('L_BLADE', L); st.co.objects.link(o); o.visible_camera = False; c = bpy.data.collections.new('LL_BLADE'); c.objects.link(fr.sword); o.light_linking.receiver_collection = c; Ms = []
    for f in ks: K = fr.out['sword'][cl(f) - fr.f0]; m = K[:3, 3] + K[:3, 2] * 1.6; v = A.norm(S.cam_M[cl(f)][:3, 3] - m); n = K[:3, 1]; Ms.append(C.look_at(m + (2 * (n @ v) * n - v) * 18., m, up=K[:3, 2]))
    C.bake_matrix(o, ks, np.array(Ms)); C.bake_curve(L, 'energy', 0, ks, [1400. * (A.ramp(f, 4, 8) * (1 - A.ramp(f, 45, 49)) + A.ramp(f, 66, 70) * (1 - A.ramp(f, 84, 88))) for f in ks])
    # two strokes, f102 and f107, and no third: what flickers in between stays under a tenth of full white (flash safety, tools/flash.py; the plan's own lightning of f100 is taken out, only its breath of light under the jump is kept); the second one dies slowly, so he hangs there black against it
    strokes = lambda f: 0. if f < 100 else float(np.interp(f, range(100, 107), (.27, .11, 1., .48, .25, .32, .20))) if f < 107 else .95 * math.exp(-(f - 107) / 2.2)
    [st.add.get(k, []).clear() for k in ('st_flash', 'BOLT.W')]; st.lightning(102, 0., seed=4); [st._layer(st.add, k, lambda q, a=a: a * strokes(q)) for k, a in (('st_flash', 3.9), ('BOLT.W', 161200.))]; st.set(KEY__W=260., KICK__W=160., KICK2__W=220., LAMP__W=200., BAR__W=4000., FILL__W=40., GLINT__W=0., f=(95, 101))
    # -- the storm behind the glass: rain lit from behind, and the bolt he jumps at (same strokes as the lamp)
    def glow(name, color, k, shape=None):
        m = C.Mat(name); v = m.node('Value'); C.bake_curve(m.mat.node_tree, f'nodes["{v.n.name}"].outputs[0].default_value', 0, ks, [k * strokes(f) for f in ks]); q = v['Value']; e = m.node('Emission', Color=color, Strength=q if shape is None else m.math('MULTIPLY', q, shape(m))); m.mat.cycles.emission_sampling = 'NONE'
        if shape is None: m.surface(e['Emission'])
        else: a = m.nt.nodes.new('ShaderNodeAddShader'); m.nt.links.new(m.node('BsdfTransparent')['BSDF'], a.inputs[0]); m.nt.links.new(e['Emission'], a.inputs[1]); m.surface(a.outputs[0])
        return m.mat
    def halo(m):                                                                                                   # rain lit through: a wide glow behind him and a tight one along the bolt
        P = m.node('SeparateXYZ', Vector=m.node('NewGeometry')['Position']); sq = lambda v, w: m.math('POWER', 2.718, m.math('MULTIPLY', m.math('MULTIPLY', v, v), -1. / w ** 2)); mul, add = lambda a, b: m.math('MULTIPLY', a, b), lambda a, b: m.math('ADD', a, b)
        wide = mul(sq(add(P['X'], 28.), 46.), sq(add(P['Z'], -36.), 34.)); line = sq(add(P['X'], add(37., mul(add(97., mul(P['Z'], -1.)), .2376))), 7.); return add(add(mul(wide, .80), mul(line, .55)), .07)
    Y = -104.5; veil = C.mesh_obj('STORM', [(-126, Y, -22), (126, Y, -22), (126, Y, 93), (-126, Y, 93)], [(0, 1, 2, 3)], None, glow('storm', (.34, .58, 1.), 1.7, halo), smooth=False)
    rng = np.random.default_rng(12)
    def crack(p, q, amp, n=5):
        P = [np.array(p, float), np.array(q, float)]
        for i in range(n): P = [x for a, b in zip(P[:-1], P[1:]) for x in (a, (a + b) / 2 + rng.normal(0, amp * (1 + .22 * i) * np.linalg.norm(b - a), 2) * [1, .4])] + [P[-1]]
        return np.array(P)
    trunk = np.concatenate([crack(a, b, .10)[:-1] for a, b in (((-37, 97), (-46, 66)), ((-46, 66), (-39, 44)), ((-39, 44), (-55, 22)), ((-55, 22), (-61, -4)))]); V, F, o = [], [], 0
    limbs = [(trunk, .24)]
    for i, d in ((.10, (9, -14)), (.22, (-17, -15)), (.33, (-9, -8)), (.38, (9, -17)), (.50, (15, -13)), (.62, (-18, -9)), (.70, (8, -9)), (.80, (13, -15))):
        r_ = trunk[int(i * len(trunk))]; t_ = crack(r_, r_ + np.array(d), .13, 4); limbs.append((t_, .10)); k_ = t_[len(t_) // 2]; limbs.append((crack(k_, k_ + np.array(d)[::-1] * [-.35, -.35] * np.sign([d[0] * d[1], 1.]) + [0, -5], .13, 3), .055))
    for P, r in limbs:
        v, fc, _ = C.tube(np.stack([P[:, 0], np.full(len(P), Y + .4), P[:, 1]], 1), r * np.linspace(1., .4, len(P)), 6); V.append(v); F += [tuple(int(i) + o for i in q) for q in fc]; o += len(v)
    bolt = C.mesh_obj('BOLT_MESH', np.concatenate(V), F, None, glow('bolt', (.74, .86, 1.), 60.), smooth=True)
    for q, on in ((veil, range(102, 118)), (bolt, (102, 103, 105, 107, 108))): q.visible_diffuse = q.visible_shadow = False; C.bake_visible(q, ks, [f in on for f in ks])
    C.bake_curve(S.sc, 'render.motion_blur_shutter', 0, ks, [.05 if f in (102, 103, 105, 107, 108) else .5 for f in ks], 'CONSTANT')                 # lightning freezes what it lights, like a strobe
    st.set(RIM_L__W=15000., RIM_R__W=7000., f=(106, 115))
