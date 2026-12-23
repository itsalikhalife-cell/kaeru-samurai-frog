"""Pose library. Each entry only lists channels that differ from rig.NEUTRAL. Combine with {**POSE['kamae'], 'mouth': 1}."""
import math
import numpy as np
from .rig import NEUTRAL
from . import anim as A

_ = dict
POSE = {
    'stand': _(hip=(0, 0, -.04), torso=(2, 0, 0), handL=(.80, -.22, -.60), handR=(-.80, -.22, -.60)),
    # cross-legged meditation; the root sits on the ground, sword sheathed, hands in the lap
    'meditate': _(hip=(0, .06, -.60), torso=(3, 0, 0), head=(6, 0, 0), footL=(-.10, -.52, .02), footR=(.14, -.74, .02), footL_rot=(0, -78, 0), footR_rot=(0, 78, 0), kneeL=38, kneeR=38,
                  handL=(.24, -.66, -.60), handR=(-.24, -.68, -.58), handL_fwd=(-1, -.15, 0), handL_palm=(0, 0, 1), handL_aim=1., handR_fwd=(1, -.15, 0), handR_palm=(0, 0, 1), handR_aim=1., fistL=.18, fistR=.18, blink=1., smile=.15),
    # hand on the hilt, weight low, about to draw
    'iai': _(hip=(0, .05, -.30), hip_rot=(8, 14, 0), torso=(14, 16, 0), head=(-12, -24, 0), footL=(.56, .50, 0), footR=(-.46, -.42, 0), footL_rot=(0, 24, 0), gripR=1., gripSaya=1., sheathed=1., draw=0., brow=.8, squint=.35),
    # chudan: blade centred, aimed at the enemy's eyes
    'kamae': _(hip=(0, .02, -.18), hip_rot=(3, -8, 0), torso=(5, -4, 0), head=(-4, 10, 0), footL=(.46, .46, 0), footR=(-.40, -.36, 0), heelL=16, sheathed=0., gripL=1., gripR=1., sw_pos=(0, -1.02, -.16), sw_dir=(0, -.72, .69), sw_edge=(0, -.69, -.72), brow=.7, squint=.25),
    # jodan: overhead, ready to cut down
    'jodan': _(hip=(0, .02, -.10), torso=(-8, 0, 0), head=(4, 0, 0), footL=(.44, .44, 0), footR=(-.42, -.40, 0), sheathed=0., gripL=1., gripR=1., sw_pos=(0, -.98, 1.34), sw_dir=(.05, .74, .67), sw_edge=(0, -.67, .74), elbowL=-28, elbowR=-28, brow=.9, squint=.3),
    # hasso: blade upright beside the head
    'hasso': _(hip=(0, .02, -.16), hip_rot=(2, -20, 0), torso=(4, -16, 0), head=(-2, 32, 0), footL=(.50, -.36, 0), footR=(-.46, .44, 0), sheathed=0., gripL=1., gripR=1., sw_pos=(-.74, -.80, .42), sw_dir=(-.22, .16, .96), sw_edge=(0, -1, .1), brow=.8, squint=.3),
    # waki: blade hidden low behind, coiled for a rising cut
    'waki': _(hip=(0, .02, -.34), hip_rot=(8, -26, 0), torso=(12, -26, 0), head=(-10, 48, 0), footL=(.54, -.46, 0), footR=(-.50, .54, 0), heelR=18, sheathed=0., gripL=1., gripR=1., sw_pos=(-.66, -.62, -.52), sw_dir=(-.45, .86, -.22), sw_edge=(-.2, -.1, -1), brow=1., squint=.4),
    # follow-through of a downward / a rising diagonal cut
    'cut_down': _(hip=(0, -.10, -.42), hip_rot=(12, 10, 0), torso=(24, 12, 0), head=(-26, -14, 0), footL=(.44, .74, 0), footR=(-.42, -.62, 0), heelL=34, sheathed=0., gripL=1., gripR=1., sw_pos=(.10, -.92, -.62), sw_dir=(.25, -.90, -.36), sw_edge=(.1, .33, -.94), brow=1., mouth=.5),
    'cut_up': _(hip=(0, -.06, .02), hip_rot=(-4, 22, 0), torso=(-8, 24, 0), head=(-2, -32, 0), footL=(.44, .52, 0), footR=(-.44, -.50, 0), heelL=30, sheathed=0., gripL=.0, gripR=1., handL=(.95, .30, -.10), sw_pos=(.55, -.92, .85), sw_dir=(.62, -.30, .72), sw_edge=(.55, -.45, .70), brow=1., mouth=.5),
    'cut_side': _(hip=(0, -.04, -.40), hip_rot=(6, 30, 0), torso=(8, 32, 0), head=(-6, -44, 0), footL=(.60, .56, 0), footR=(-.56, -.52, 0), heelL=26, sheathed=0., gripL=0., gripR=1., handL=(.90, .55, -.05), sw_pos=(.80, -.74, .10), sw_dir=(.95, -.12, .10), sw_edge=(.1, .98, 0), brow=1.),
    # hard block, blade flat and high, both arms bracing
    'block': _(hip=(0, .10, -.38), torso=(-6, 0, 0), head=(-16, 0, 0), footL=(.62, .34, 0), footR=(-.62, -.10, 0), sheathed=0., gripL=0., gripR=1., handL=(.86, -.96, .98), handL_fwd=(0, -.4, .9), handL_palm=(0, -1, -.3), handL_aim=1., fistL=.1, sw_pos=(-.72, -.98, .92), sw_dir=(.98, 0, .12), sw_edge=(0, -.5, .86), brow=1., squint=.6, mouth=.35),
    # airborne
    'crouch': _(hip=(0, .06, -.52), hip_rot=(16, 0, 0), torso=(18, 0, 0), head=(-26, 0, 0), handL=(.74, .30, -.62), handR=(-.74, .30, -.62), heelL=20, heelR=20),
    'leap': _(hip_rot=(18, 0, 0), torso=(4, 0, 0), head=(-22, 0, 0), footL=(.62, 1.05, -.26), footR=(-.62, 1.15, -.34), footL_rot=(66, 10, 0), footR_rot=(66, -10, 0), handL=(.96, -.56, .34), handR=(-.96, -.56, .34), pivot=1.2),
    'tuck': _(hip_rot=(30, 0, 0), torso=(26, 0, 0), head=(8, 0, 0), footL=(.52, -.30, .62), footR=(-.52, -.30, .62), footL_rot=(24, 6, 0), footR_rot=(24, -6, 0), pivot=1.3),
    'land': _(hip=(0, .08, -.62), hip_rot=(16, 0, 0), torso=(24, 0, 0), head=(-34, 0, 0), footL=(.72, .10, 0), footR=(-.72, .10, 0), squash=.88),
    # three-point superhero landing, sword held out behind
    'hero_land': _(hip=(0, .16, -.58), hip_rot=(24, 0, 0), torso=(26, 12, 0), head=(-34, -10, 0), footL=(.66, -.42, 0), footR=(-.60, .72, 0), heelR=52, sheathed=0., gripR=1., sw_pos=(-1.02, .10, .10), sw_dir=(-.72, .60, .34), sw_edge=(-.3, 0, -1), handL=(.36, -.98, -.74), handL_fwd=(0, -1, -.1), handL_palm=(0, 0, -1), handL_aim=1., fistL=.05, brow=1., squint=.3),
    'fall': _(hip_rot=(-18, 0, 0), torso=(-16, 0, 6), head=(-12, 10, 0), footL=(.70, -.42, .45), footR=(-.52, -.70, .30), footL_rot=(-26, 0, 0), footR_rot=(-10, 0, 0), handL=(1.02, -.40, .62), handR=(-1.05, -.30, .55), fistL=0., fistR=0., mouth=.7, brow=-.8, pivot=1.3),
    'pinched': _(hip_rot=(0, 0, 0), torso=(0, 0, 0), footL=(.42, -.14, .10), footR=(-.42, -.02, .02), footL_rot=(38, 0, 0), footR_rot=(44, 0, 0), handL=(.98, -.44, .18), handR=(-.98, -.44, .18), fistL=0., fistR=0., mouth=.5, brow=-1., cheeks=1., blink=-.25, pupil=.45, pivot=1.3),
    'bow': _(hip=(0, .16, -.06), hip_rot=(26, 0, 0), torso=(28, 0, 0), head=(12, 0, 0), handL=(.52, -.52, -.62), handR=(-.52, -.52, -.62), blink=1.),
    'sit': _(hip=(0, .04, -.62), footL=(.42, -.86, .02), footR=(-.42, -.86, .02), kneeL=-14, kneeR=-14, footL_rot=(-12, 8, 0), footR_rot=(-12, -8, 0), handL=(.62, -.50, -.50), handR=(-.62, -.50, -.50), smile=.5),
}
FACE = {'calm': _(blink=1., brow=0., smile=.15), 'alert': _(blink=0., brow=.2, squint=0., pupil=.7), 'fierce': _(brow=1., squint=.45, pupil=.6, smile=-.4), 'cry': _(brow=1., squint=.2, mouth=1., smile=-.2, pupil=.5),
        'shock': _(brow=-1., blink=-.25, squint=0., pupil=.4, mouth=.45), 'happy': _(brow=-.2, squint=.75, smile=1.), 'deadpan': _(brow=0., blink=.38, squint=.1, smile=-.15, pupil=.9), 'strain': _(brow=1., blink=.55, squint=.9, smile=-1., cheeks=.35)}


def full(name): return {**NEUTRAL, **POSE[name]}


def run(phase, stride=1.15, lift=.42, sword='trail'):
    """Run-cycle layer at `phase` (one full two-step cycle per 1.0). Use as a pose; advance pos so that distance per cycle ~= 2*stride."""
    P = {}; tau = 2 * math.pi
    for t, o in (('L', 0.), ('R', .5)):
        u = (phase + o) % 1.; g = 1 if t == 'L' else -1
        if u < .36: k = u / .36; y = -stride * .52 + stride * 1.04 * k; z = 0.; hp = 0. if k < .55 else 46 * ((k - .55) / .45); fp = -14 * (1 - min(1, k * 4))
        else: k = (u - .36) / .64; y = stride * .52 - stride * 1.04 * A.ease('io', k); z = lift * math.sin(math.pi * k) ** .85 * (1.25 - .5 * k); hp = 46 * (1 - A.ease('out', min(1, k * 2.2))); fp = 58 * math.sin(math.pi * min(1, k * 1.35)) * (1 - k) - 14 * k
        P['foot' + t] = (.27 * g, y + .05, z); P['heel' + t] = hp; P[f'foot{t}_rot'] = (fp, -8 * g, 0)
    b = math.cos(2 * tau * (phase - .06)); s = math.sin(tau * (phase + .12)); P.update(hip=(0, -.04, -.20 - .085 * b), hip_rot=(16, 13 * s, 4 * s), torso=(15, -24 * s, -3 * s), head=(-26, 11 * s, 0), pivot=0.)
    P.update(handL=(.72, -.36 + .52 * s, -.16 + .14 * abs(s)), handR=(-.72, -.36 - .52 * s, -.16 + .14 * abs(s)), fistL=.9, fistR=.9)
    if sword == 'trail': P.update(sheathed=0., gripR=1., sw_pos=(-.86, .06, -.22), sw_dir=(-.34, .92, .12 + .05 * b), sw_edge=(0, -.12, -1))
    return P
