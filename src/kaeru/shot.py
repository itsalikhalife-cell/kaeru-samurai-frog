"""ShotContext: everything a shot file needs. A shot module defines SHOT, build(S) and EVENTS; src/render.py drives it.

    def build(S):
        S.stage('fight')                                    # set + light rig (Stage)
        S.ramen()                                           # bowl, broth, toppings
        frog = S.frog(pt)                                   # bakes a PoseTrack over the shot; returns FrogRig
        sticks = S.sticks(fn)                               # bakes chopsticks; fn(f)->dict(aim, frm, open, roll)
        S.camera(eye=Track, target=Track, lens=35, focus=Track_or_fn, fstop=.12, roll=0, shake=[(12, 1.0)])
Everything is optional; missing assets fall back to simple stand-ins so blocking can start early."""
import math, os
import bpy
import numpy as np
from mathutils import Matrix
from . import core as C, anim as A, rig as R, poses as PO, timeline as TL


def _fn(x):
    """Constant, Track or function -> function of frame."""
    if callable(x): return x
    return lambda f: x


HELMET = {f's{i:02d}' for i in range(2, 14)}                    # he wears the kabuto until it is knocked off in s13; from s15 on only the red headband

WET = dict(s15=1., s16=1., s18=.8, s19=.35, s20=.30)                # default wetness per shot (frog.wet(x) overrides it)

class Shot:
    def __init__(s, sid):
        s.id, s.dur, s.mood = sid, TL.DUR[sid], TL.MOOD[sid]; s.f0, s.f1 = 0, s.dur - 1; s.sc = bpy.context.scene; s.sc.frame_start, s.sc.frame_end = 0, s.dur - 1; s._ramen = s._frog = s._sticks = s._stage = None; s.time = lambda f: float(f); s.mode, s.finished = 'wb', False

    # -- assets --------------------------------------------------------------------------------------------------------------
    def have(s, name):
        """Is the real asset there? Previews fall back to a stand-in (loudly); a final render must never contain one."""
        ok = os.path.exists(os.path.join(C.ASSETS, name + '.blend'))
        if not ok:
            if getattr(s, 'mode', None) == 'final': raise FileNotFoundError(f'final render without the real asset: {name}.blend')
            print(f'[{s.id}] !! {name}.blend is missing: a STAND-IN is used', flush=True)
        return ok

    def stage(s, mood=None, **kw):
        mood = mood or s.mood
        if s.have('stage'):
            from .stage import Stage
            s._stage = Stage.load(mood, **kw)
        else:
            V, F = np.array([(-150, -60, 0), (150, -60, 0), (150, 60, 0), (-150, 60, 0)]), [(0, 1, 2, 3)]; C.mesh_obj('counter', V, F, None, C.simple_mat('counter', (.10, .045, .02), .3))
            warm = mood in ('calm', 'victory', 'heroic', 'fork')
            for n, p, e, c, z in (('key', (14, 22, 26), 9000 if warm else 4500, (1, .62, .30), 8), ('rim', (-16, -20, 20), 3500 if warm else 9000, (.45, .75, 1), 8), ('fill', (0, -30, 30), 900, (.8, .85, 1), 20)):
                l = bpy.data.lights.new(n, 'AREA'); l.energy = e; l.color = c; l.size = z; o = C.link(bpy.data.objects.new(n, l)); o.matrix_world = Matrix(C.look_at(p, (0, 0, 7)).tolist())
        return s._stage

    def ramen(s):
        if s.have('ramen'):
            from .ramen import Ramen
            s._ramen = Ramen.load()
        else:
            class P: pass
            r = P(); a = np.linspace(0, 2 * np.pi, 13)[:-1]; lip = [(C.BOWL_RIM_R + C.BOWL_LIP_R * math.cos(t), C.BOWL_RIM_Z - C.BOWL_LIP_R + C.BOWL_LIP_R * math.sin(t)) for t in np.linspace(-.3, math.pi + .3, 10)]
            r.bowl = C.mesh_obj('BOWL', *C.revolve([(0, .9), (4, 1.), (4.2, 0), (4.6, 0), (4.8, 1.1), (8.2, 3.2), (9.9, 6.2)] + lip + [(9.4, 6.4), (7.6, 3.6), (4, 1.6), (0, 1.4)], 128)[:2], None, C.simple_mat('bowl', (.82, .76, .64), .25)); r.broth = C.mesh_obj('BROTH', *C.revolve([(q, C.BROTH_Z) for q in np.linspace(0, C.BROTH_R, 80)], 160)[:2], None, C.simple_mat('broth', (.55, .24, .04), .08))
            r.pad = C.mesh_obj('PAD', *C.revolve([(0, .0), (C.PAD_R * .95, 0), (C.PAD_R, -.1), (C.PAD_R, -.4), (C.PAD_R * .9, -.5), (0, -.5)], 40)[:2], None, C.simple_mat('pad', (.92, .86, .82), .4)); r.pad.location = (*C.PAD_POS, C.PAD_TOP); r.floaters, r.toppings, r.noodles = [], {}, None
            for n, p, z, c in (('EGG', (5.2, .6, 6.9), 1.9, (.9, .5, .1)), ('EGG2', (4.2, 3.8, 6.9), 1.8, (.9, .5, .1)), ('CH', (-5.2, 1.2, 6.6), 2.4, (.4, .16, .08)), ('NEST', (0, 1.6, 6.2), 2.6, (.85, .65, .28)), ('NORI', (-1, 7.4, 7.5), 2.4, (.01, .03, .015))):
                u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 24, endpoint=False), np.linspace(0, np.pi, 13)); V = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v) * (.12 if n == 'NORI' else 1), np.cos(v) * (.5 if n != 'NORI' else 1.2)], -1).reshape(-1, 3) * z; F = [(i * 24 + j, (i + 1) * 24 + j, (i + 1) * 24 + (j + 1) % 24, i * 24 + (j + 1) % 24) for i in range(12) for j in range(24)]; r.toppings[n] = C.mesh_obj(n, V + np.array(p), F, None, C.simple_mat(n, c, .4))
            r.show_nest = lambda on: None; s._ramen = r
        return s._ramen

    def frog(s, pose=None, wind=None, asset='frog'):
        asset = os.environ.get('FROG', asset) if asset == 'frog' else asset; s.have(asset); s._frog = R.FrogRig.load(asset)                     # FROG=frog_B tools/bl ... auditions another frog
        s._frog.wear_helmet(s.id in HELMET)
        if s.have('katana'): from . import props; y = props.equip(s._frog)[1]; [c.objects.unlink(y) for c in list(y.users_collection)]; s._frog.coll.objects.link(y)      # the hero katana and scabbard, and a draw that follows the curve of the blade
        if pose is not None: s._frog.bake(pose, s.f0, s.f1, wind)
        s._frog.wet(WET.get(s.id, 0.))
        return s._frog

    def helmet(s, fn, start=None):
        """The kabuto on its own: fn(f) -> 4x4 world matrix of its middle (+Z up, facing -Y); rig.mat4(rig.pyr((pitch, yaw, roll)), position) builds one, frog.helmet_matrix(f) is the worn one.
        With a frog in the shot, start = the frame on which it leaves his head. Works without a frog too (it floats alone in s14)."""
        if s._frog: return s._frog.loose_helmet(fn, s.f0, s.f1, start)
        if not s.have('frog'): return []
        c = C.load_asset('frog'); fr = list(range(s.f0 - 1, s.f1 + 2)); k = [o for o in c.all_objects if o.name.startswith(R.FrogRig.HELMET_PARTS)]; o = R.loose_parts(k, R.FrogRig.HELMET, c, fr, fn)
        for x in list(c.all_objects):
            if x not in o: bpy.data.objects.remove(x, do_unlink=True)
        return o

    def sticks(s, fn=None):
        if s.have('sticks'):
            from .props import Sticks
            s._sticks = Sticks.load(); s._sticks.bake(fn, s.f0 - 1, s.f1 + 1) if fn else None
        else: s._sticks = ProxySticks(); s._sticks.bake(fn, s.f0 - 1, s.f1 + 1) if fn else None
        return s._sticks

    # -- camera ---------------------------------------------------------------------------------------------------------------
    def camera(s, eye, target, lens=50., focus=None, fstop=.14, roll=0., shake=(), handheld=.0, name='CAM', ratio=1.6):
        """eye/target/lens/focus/fstop/roll: constant, Track or fn(f). focus = world point (default: the target).
        shake = [(frame, amplitude)] impact shakes (1.0 = a heavy hit); handheld = continuous drift amplitude (0.3 subtle)."""
        eye, target, lens, fs, roll = map(_fn, (eye, target, lens, fstop, roll)); foc = _fn(focus) if focus is not None else target
        cd = bpy.data.cameras.new(name); cam = C.link(bpy.data.objects.new(name, cd)); s.sc.camera = cam; cd.sensor_width = 36.; cd.clip_start = .05; cd.clip_end = 2000; cd.dof.use_dof = True; cd.dof.aperture_ratio = ratio; cd.dof.aperture_blades = 0
        fr = list(range(s.f0 - 1, s.f1 + 2)); Ms, L, D, N = [], [], [], []
        for f in fr:
            e, t = np.array(eye(f), float), np.array(target(f), float); d = np.linalg.norm(t - e); amp = sum(a * A.pulse(f, g, .5, 9) for g, a in shake); k = d * .012
            j = lambda q, sp: float(A.noise1(f * sp, q)); e = e + np.array([j(1, .9), j(2, .9), j(3, .9)]) * amp * k + np.array([j(4, .045), j(5, .04), j(6, .05)]) * handheld * k; t = t + np.array([j(7, .8), j(8, .8), j(9, .85)]) * amp * k * 1.6 + np.array([j(10, .05), j(11, .045), j(12, .05)]) * handheld * k * .7
            Ms.append(C.look_at(e, t, roll(f) + amp * 1.1 * j(13, .8))); L.append(lens(f)); D.append(max(.2, float(np.dot(np.array(foc(f), float) - e, -Ms[-1][:3, 2])))); N.append(fs(f))
        C.bake_matrix(cam, fr, np.array(Ms)); C.bake_curve(cd, 'lens', 0, fr, L); C.bake_curve(cd, 'dof.focus_distance', 0, fr, D); C.bake_curve(cd, 'dof.aperture_fstop', 0, fr, N); s.cam, s.cam_M, s.cam_lens = cam, dict(zip(fr, Ms)), dict(zip(fr, L)); return cam

    def finish(s, fluid=True, fx=True, light=True, gain=1., **kw):
        """Last line of build(S): fluids, then effects, then lights (in that order: each reads what came before). Extra keywords go to fluid.wire (power=, seed=...).
        Turn a department off (fluid=False ...) when your shot calls its functions itself. Returns dict(fluid={...}, fx={...})."""
        import time; t, o = time.time(), {}; s.finished = True
        if fluid and s._ramen is not None: from . import fluid as FL; o['fluid'] = FL.wire(s, **kw); print(f'[{s.id}] fluids {time.time() - t:.1f}s', flush=True); t = time.time()
        if s.id == 's16' and s._stage is not None and s._frog is not None: s._stage.red_moon(s.cam, s._frog, hold=72)            # the haze in front of the moon needs the moon first
        if fx: from . import fx as FX; o['fx'] = FX.dress(s, gain); print(f'[{s.id}] effects {", ".join(o["fx"])} {time.time() - t:.1f}s', flush=True)
        if light and s._stage is not None: s._stage.apply(s)
        return o

    def crisp(s, *frames, obs=None, lead=.27):
        """Contact frames that are dead sharp. The shutter opens a quarter of a frame early, so whatever still travels into its contact pose is smeared on the very frame of the hit.
        Here everything arrives `lead` frames early and waits: the frame before smears a little more, the hit itself is a clean picture. Default: both sticks and the frog with his sword.
        Call it last, right before S.finish() (rescale() and bake() write new curves and would wipe it)."""
        obs = obs if obs is not None else [*(getattr(s._sticks, 'ob', None) or {}).values(), *([s._frog.arm, s._frog.sword] if s._frog is not None else [])]
        for o in obs:
            if o is None or o.animation_data is None or o.animation_data.action is None: continue
            for fc in C._bag(o).fcurves:
                if fc.data_path.startswith('hide'): continue
                for f, v in [(f, fc.evaluate(f)) for f in frames]: fc.keyframe_points.insert(f - lead, v, options={'FAST'}).interpolation = 'LINEAR'
                fc.update()

    def ndc(s, p, f):
        """Where a world point lands in frame f: x,y in -1..1 (inside the picture) and depth. Use it to prove your framing."""
        M = s.cam_M[int(f)]; q = M[:3, :3].T @ (np.asarray(p, float) - M[:3, 3]); w = -q[2]; h = 18. / s.cam_lens[int(f)]; return np.array([q[0] / (w * h), q[1] / (w * h) * (2560 / 1072), w])


class ProxySticks:
    """Minimal stand-in with the same interface as props.Sticks (bake and queries)."""
    L = 30.
    def __init__(s):
        m = C.simple_mat('stick', (.02, .02, .022), .15); r = C.simple_mat('stickr', (.55, .03, .02), .2); s.ob = {}; z = np.linspace(0, s.L, 24)
        for k in 'ab': o = C.mesh_obj('STICK_' + k.upper(), *C.tube(np.stack([z * 0, z * 0, z], 1), np.array([s.radius(x) for x in z]), 14)[:2], None, m); o.data.materials.append(r); [setattr(p, 'material_index', 1) for p in o.data.polygons if p.center.z < 9]; s.ob[k] = o

    @staticmethod
    def radius(d): return .25 + (.625 - .25) * min(1., max(0., d / 30.)) ** .8

    def bake(s, fn, f0, f1):
        s.fr = list(range(int(f0), int(f1) + 1)); s.M = {'a': [], 'b': []}
        for f in s.fr:
            p = fn(f)
            if 'a' in p: ax = {k: (np.array(p[k][0], float), A.norm(p[k][1])) for k in 'ab'}
            else:
                aim, frm = np.array(p['aim'], float), np.array(p['frm'], float); d = A.norm(frm - aim); u = np.cross(d, [0, 0, 1.]); u = A.norm(u) if np.linalg.norm(u) > 1e-3 else np.array([1., 0, 0]); u = R.axis_rot(d, p.get('roll', 0.)) @ u; w = np.cross(d, u); h = math.radians(p.get('open', 0.)) / 2; pv = aim + d * 24.; ax = {}
                for k, g in (('a', 1), ('b', -1)): q = R.axis_rot(w, math.degrees(h) * g); dd = q @ d; ax[k] = (pv + u * g * s.radius(24) - dd * 24. + u * g * (s.radius(0) - s.radius(24)) * max(0, 1 - h * 12), dd)
            for k in 'ab':
                t, d = ax[k]; x = np.cross([0, 1., 0], d); x = A.norm(x) if np.linalg.norm(x) > 1e-3 else np.array([1., 0, 0]); s.M[k].append(R.mat4(np.stack([x, np.cross(d, x), d], 1), t))
        for k in 'ab': C.bake_matrix(s.ob[k], s.fr, np.array(s.M[k]))
        return s

    def _m(s, k, f): return s.M[k][int(np.clip(int(f) - s.fr[0], 0, len(s.fr) - 1))]
    def tip(s, k, f): return s._m(k, f)[:3, 3].copy()
    def axis(s, k, f): return s._m(k, f)[:3, 2].copy()
    def point(s, k, f, d): return s.tip(k, f) + s.axis(k, f) * d
