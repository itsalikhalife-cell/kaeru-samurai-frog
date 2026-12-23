"""Do his arms run through his own breastplate? Prints the frames, for both arms (about 20 s per shot, no render, writes nothing).

    BL_LIGHT=1 tools/bl tools/armcheck.py s13 [s10 ...]

    ... tools/armcheck.py s07@other/s07.py      the same for another version of a shot file

Reported: elbow more than .10 cm inside the hull of ARMOR_do, more than 30 % of the forearm, or an upper arm that runs through the chest: more than UP of its outer 60 %. Arms that hang at his sides read up to 100 % and .17 cm and are fine; a real fault reads about 90 % and .26 cm: look at pictures above .20 cm. Cure in the pose: shL / shR forward (0, -.4 .. -.5, 0) and elbowL / elbowR (60 to 120), blended with the grip."""
import sys, importlib, importlib.util, time
import bpy, bmesh, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from kaeru import core as C, rig as R
from kaeru.shot import Shot


def geo(o, dg):
    e = o.evaluated_get(dg); me = e.to_mesh(); n = len(me.vertices); v = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', v); v = v.reshape(-1, 3); M = np.array(o.matrix_world); v = v @ M[:3, :3].T + M[:3, 3]; e.to_mesh_clear(); return v


def hull(V):
    bm = bmesh.new(); [bm.verts.new(p) for p in V.tolist()]; bmesh.ops.convex_hull(bm, input=bm.verts); bm.normal_update(); return BVHTree.FromBMesh(bm)


def depth(T, P):
    out = []
    for p in P: q, n, i, d = T.find_nearest(Vector(p)); out.append(d if (Vector(p) - q).dot(n) < 0 else -d)
    return np.array(out)


def rng(fs):
    r = []
    for f in fs:
        if r and f == r[-1][1] + 1: r[-1][1] = f
        else: r.append([f, f])
    return ' '.join(f'{a}-{b}' if a != b else str(a) for a, b in r)


UP = .60                                                    # calibrated on s07: see the numbers printed as 'upper arm inside'
ARGS = sys.argv[sys.argv.index('--') + 1:]; FULL = '--full' in ARGS
for sid in [a for a in ARGS if a != '--full']:
    t0 = time.time(); sid, _, path = sid.partition('@')
    try:
        C.reset()
        if path: sp = importlib.util.spec_from_file_location('kaeru.shots.' + sid, path); mod = importlib.util.module_from_spec(sp); sys.modules['kaeru.shots.' + sid] = mod; sp.loader.exec_module(mod)
        else: sys.modules.pop('kaeru.shots.' + sid, None); mod = importlib.import_module('kaeru.shots.' + sid)
        S = Shot(sid); S.mode = 'check'; mod.build(S); S.finished or S.finish(fx=False, light=False); fr = S._frog; sc = bpy.context.scene
        if fr is None or not getattr(fr, 'out', None): print(f'{sid}: no frog rig'); continue
        do = next((o for o in fr.coll.all_objects if o.name.split('.')[0] == 'ARMOR_do'), None)
        if do is None: print(f'{sid}: no breastplate'); continue
        for o in sc.objects:
            if o.type in ('MESH', 'CURVE', 'CURVES', 'VOLUME', 'POINTCLOUD') and o is not do: o.hide_viewport = True
        raw = fr.out['raw']; f0 = fr.out.get('f0', None); f0 = min(0, f0) if f0 is not None else (S.dur - len(raw)) // 2 * -1 if len(raw) < S.dur else -((len(raw) - S.dur) // 2)
        res = {}; k = np.linspace(0, 1, 21)[:, None]
        for f in range(0, S.dur):
            sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get(); V = geo(do, dg); T = hull(V[::3] if len(V) > 3000 else V)
            for q in 'LR':
                a, b, c = [np.array(fr.world(n + '.' + q, f)) for n in ('uparm', 'loarm', 'hand')]
                a, b, c = [x[:3, 3] if x.ndim == 2 else x for x in (a, b, c)]
                d = depth(T, b + (c - b) * k); u = depth(T, a + (b - a) * (.4 + .6 * k)); res.setdefault(q, []).append((round(float(depth(T, [b])[0]), 3), round(float((d > .05).mean()), 2), round(float(d.max()), 3), round(float((u > .05).mean()), 2), round(float(u.max()), 3)))
        for q in 'LR':
            X = np.array(res[q]); bad = [f for f in range(S.dur) if X[f, 0] > .10 or X[f, 1] > .30]; w = int(np.argmax(X[:, 0]))
            print(f'{sid} {q}: elbow or forearm in the breastplate f {rng(bad) or "-"} | worst elbow {X[w, 0]:+.2f} at f{w}, most forearm inside {X[:, 1].max():.0%} at f{int(np.argmax(X[:, 1]))}   ({time.time() - t0:.0f}s)', flush=True)
            up = [f for f in range(S.dur) if X[f, 3] > UP]; print(f'{sid} {q}: UPPER ARM in the breastplate f {rng(up) or "-"} | most {X[:, 3].max():.0%} at f{int(np.argmax(X[:, 3]))}, deepest {X[:, 4].max():.2f} cm at f{int(np.argmax(X[:, 4]))}', flush=True)
            if FULL: print('   f: upper arm inside % / cm   ' + '  '.join(f'{f}:{X[f, 3] * 100:.0f}/{X[f, 4]:.2f}' for f in range(0, S.dur, 4)), flush=True)
    except Exception as e:
        import traceback; print(sid, 'FAILED', repr(e)); traceback.print_exc()
