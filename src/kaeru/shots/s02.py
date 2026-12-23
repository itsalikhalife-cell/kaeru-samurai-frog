"""s02 The bowl (192 f). The same flight as s01, on the same clock (t = frame + 120). f0 the crane leaves the water, f10 to f26 the dawn haze swallows the sea; only he and the sun are left in it.
f40 it lifts from the near things to the far ones: the sun is the yolk of an egg, the sea is soup, the bowl steams, a tiny bar stands around it, it is night and it rains.
f84 to f188 the title is brushed over the dark left third. The crane never quite stops."""
import math
import bpy
import numpy as np
from .. import anim as A, core as C, fluid as FL, fx as FX, rig as RG, stage as ST, timeline as TL
from . import s01 as W

SHOT = dict(id='s02', dur=192, mood='calm')
EVENTS = []
MOVING = ((0, 96),)                                      # motion blur while the crane still travels (see s01.setup); after that nothing but steam and rain moves
T0 = TL.START['s02']


def water(S):
    """The sea calms down to soup while nobody can see it: two solved wave fields, cross-faded inside the haze."""
    sea = W.swell(S); rip = FL.Ripples(S.f0, S.f1, calm=.006, pad=True, simmer=.4, time=lambda f: (f + T0) / 24.); rip.solve(); w = np.array([W.ss(f + T0, 144, 158) for f in np.arange(len(rip.H)) + rip.f0], np.float32)[:, None, None]
    for k in ('H', 'Dr', 'Dt'): setattr(rip, k, getattr(sea, k) * (1 - w) + getattr(rip, k) * w)
    return rip


def glass(st, c=(88., 95.), az=65., w=150., z0=-10., z1=95., hx=0., bars=(0., .27, .52, .77, 1.), rails=(2., 63.), name='RAIN_END'):
    """One more rain window, across the view behind the bowl: centre c, looked at along azimuth az; hx = which stretch of the painted street lies behind it."""
    m = bpy.data.materials.get('st_darkwood'); mw = bpy.data.objects['WINDOW_SIDE'].data.materials[0]; h = w / 2; q = C.mesh_obj(name, np.array([(hx - h, 0, z0), (hx + h, 0, z0), (hx + h, 0, z1), (hx - h, 0, z1)], float), [(3, 2, 1, 0)], st.coll, mw, smooth=False); th = math.radians(az + 90.); d = np.array([math.cos(th), math.sin(th)]); V, F = [], []
    def box(x0, x1, a, b, y0=.5, y1=5.): n = len(V); V.extend([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (a, b)]); F.extend([tuple(n + i for i in f) for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))])
    for u in bars: x = hx - h + u * w; box(x - 2.2, x + 2.2, z0, z1)
    for z in rails: box(hx - h, hx + h, z - 1.6, z + 1.6)
    o = C.mesh_obj(name + '_wood', np.array(V, float), F, st.coll, m, smooth=False)
    for k in (q, o): k.rotation_euler = (0, 0, th); k.location = (c[0] - d[0] * hx, c[1] - d[1] * hx, 0); k.visible_diffuse = k.visible_shadow = False
    return q


def noren(S, st, D=18., edge=-.30, w=30., z=(-3., 46.)):
    """The door curtain of the bar. The lens backs out past it: a soft dark edge slides into the left third just as the title is brushed there. D cm in front of the last lens position, its free edge at `edge` of the frame."""
    e, q = W.flight(270); a = math.atan2(q[1] - e[1], q[0] - e[0]); f, r = np.array([math.cos(a), math.sin(a), 0]), np.array([math.sin(a), -math.cos(a), 0]); P = e + f * D + r * edge * D * 18 / W.LENS; nx, nz = 180, 24; u, v = np.meshgrid(np.linspace(0, w, nx), np.linspace(0, 1, nz)); hang = (1 - v)
    dep = (.42 * np.sin(u * 1.9 + .8 * np.sin(u * .43)) + .22 * np.sin(u * 4.3 + 1.7 + hang)) * (.35 + .65 * hang); X = (P * [1, 1, 0])[None, None] - r[None, None] * (u - .10 * dep)[..., None] + f[None, None] * dep[..., None]; X[..., 2] = z[0] + (z[1] - z[0]) * v; F = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(nz - 1) for i in range(nx - 1)]
    m = C.Mat('s02_noren'); c = m.mix(m.maprange(m.node('TexNoise', Vector=m.coord('Object'), Scale=14., Detail=3.)['Fac'], .3, .7), (.012, .020, .050), (.022, .034, .078)); u_ = m.attr('u')['Fac']; warm = m.math('EXPONENT', m.math('MULTIPLY', u_, -.42)); fold = m.attr('fold')['Fac']
    cloth = m.node('AddShader', _0=m.mixshader(.32, m.node('BsdfDiffuse', Color=c)['BSDF'], m.node('BsdfTranslucent', Color=c)['BSDF']), _1=m.node('Emission', Color=m.mix(warm, (.0042, .0072, .0200), (.050, .018, .014)), Strength=fold)['Emission'])[0]; m.surface(m.mixshader(m.maprange(u_, 0., 1.5, smooth=True), m.node('BsdfTransparent')['BSDF'], cloth))
    o = C.mesh_obj('NOREN', X.reshape(-1, 3), F, st.coll, m.mat); C.set_attr(o.data, 'u', u.reshape(-1)); C.set_attr(o.data, 'fold', np.clip(1. - .95 * np.gradient(dep, axis=1) / (w / (nx - 1)), .15, 2.4).reshape(-1)); o.visible_shadow = o.visible_diffuse = o.visible_glossy = False; top = P * [1, 1, 0] + [0, 0, z[1]]; F_ = list(range(S.f0 - 1, S.f1 + 2)); Ms = []
    for g in F_: M = np.eye(4); q = RG.axis_rot(r, .45 * math.sin(g * .083 + 1.) + .2 * math.sin(g * .19)) @ RG.axis_rot(f, .25 * math.sin(g * .061)); M[:3, :3] = q; M[:3, 3] = top - q @ top; Ms.append(M)          # the draught from the door
    C.bake_matrix(o, F_, np.array(Ms))
    for L in st.lights.values():
        k = L.light_linking.receiver_collection
        if k is None: k = L.light_linking.receiver_collection = bpy.data.collections.new('LL_' + L.name)
        if all(q.light_linking.link_state == 'EXCLUDE' for q in k.collection_objects): k.objects.link(o); k.collection_objects[-1].light_linking.link_state = 'EXCLUDE'
    L = st._light('NOREN', 'DISK'); L.data.size, L.data.energy, L.data.color = 14., 260., (1., .34, .10); C.bake_matrix(L, [0], np.array([C.look_at(P + f * 26. + r * 9. + [0, 0, 6. - P[2] + 14.], P + [0, 0, 12. - P[2]])])); st._link(L, [o]); return o


def build(S):
    st = S.stage(); ram = S.ramen(); fr_ = list(range(S.f0 - 1, S.f1 + 2)); on = lambda o, fn: C.bake_curve(o, 'hide_render', 0, fr_, [float(not fn(f + T0)) for f in fr_], interp='CONSTANT')
    move = {'FLOAT_3': (5.5, -5.9), 'FLOAT_4': (6.5, -4.6), 'FLOAT_5': (1.9, -8.3)}                                                                          # as in s03
    for o in ram.floaters:
        if o.name.split('.')[0] in move: o.location[:2] = move[o.name.split('.')[0]]
    rip = water(S); rip.bake(ram); glass(st); noren(S, st); st.place('AKACHOCHIN', (31., 55., 29.), rz=59.5); st.place('HASHI_BOX', (-27., 2., 0.)); st.ob['TRAY'].location[:2] = 28.5, 9.
    D = W.Dawn(S); fr = S.frog(W.pose(S, rip)); D.seat(fr, rip); W.lens(S); D.all(st.coll, ram.coll)

    # -- what may be seen when. Every exchange happens while the haze is solid (t 146 to 156)
    on(D.sky, lambda t: t < 150); on(D.isle, lambda t: t < W.GROW[1])
    for o in [o for o in ram.pad.children_recursive if o.type == 'MESH'] + [ram.pad]: on(o, lambda t: t >= W.GROW[1] or S.mode == 'check')
    for o in D.unseen(st):
        if o is not ram.oil_sea: on(o, lambda t: t >= 150)

    # -- vapour: the steam of the bowl comes out of the haze of the sea
    FX.dress(S, only={'motes'}); sight = lambda k, r: lambda f: (*(W.EGG + A.norm(W.eye(f + T0) - W.EGG) * k), r)          # no sheet of steam may cross the yolk: a clear line from the lens to the egg
    W.veil(S, FX.steam(S.f0, S.f1, 2.0, region=(0., -.4, C.BROTH_Z, 7.4), wind=(.8, .5), frog=fr, shot=S, avoid=[(5.0, .2, 8.0, 1.7), sight(2.6, 1.5), sight(5.2, 1.35), sight(7.8, 1.2)], height=1.8, near=(6., 14.)), lambda t: W.ss(t, W.LIFT, W.LIFT + 26))
    S.finished = True; st.apply(S); BAR = {k: ST.MOODS['calm'][k.replace('__', '.')] for k in W.SEA}; BAR.update(KEY__W=7600., LAMP__W=7600., FILL__W=180., st_window=1.35, st_haze=1.6, st_kitchen=.6, st_lantern=1.15)
    st.set(**W.SEA); st.set(f=(36, 60), **BAR)                                       # the sea light becomes the light of the bar while the haze is thick
    st.set(f=(88, 170), KEY__W=12500., LAMP__W=11500., FILL__W=340., st_window=2., st_kitchen=.9, st_lantern=1.25)          # the eye gets used to the night: up by a third of a stop, unnoticed, towards the light of s03


def setup(S, mode):
    def shutter(sc, *_): sc.render.use_motion_blur = any(a <= sc.frame_current <= b for a, b in MOVING)
    bpy.app.handlers.frame_change_pre.append(shutter)
