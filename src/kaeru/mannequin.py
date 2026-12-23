"""Stand-in frog built only from the skeleton, so shots can be animated before the sculpted frog lands. Run: tools/bl src/kaeru/mannequin.py"""
import sys, json
import numpy as np
from kaeru import core as C, rig as R


def ell(c, r, Rm=None, n=20):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, np.pi, n // 2 + 1)); P = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)], -1).reshape(-1, 3) * r
    if Rm is not None: P = P @ np.asarray(Rm).T
    m = n // 2; F = [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(m) for j in range(n)]; return P + np.asarray(c), F


def build():
    C.reset(); co = C.coll('FROG'); s = R.Solver(); arm = R.FrogRig.make_armature(s, co); arm['solver'] = json.dumps(dict(skel=None, chains=None, hinges=None)); T = s.bone_table()
    m = {k: C.simple_mat('mq_' + k, c, r, mt) for k, (c, r, mt) in dict(skin=((.12, .42, .06), .35, 0), belly=((.75, .72, .42), .5, 0), red=((.55, .03, .02), .3, 0), gold=((.9, .6, .15), .25, 1), white=((.9, .85, .6), .1, 0), black=((.01, .01, .012), .2, 0), steel=((.8, .82, .85), .12, 1), cloth=((.75, .05, .04), .8, 0)).items()}
    def add(name, VF, mat, bone): ob = C.mesh_obj('mq_' + name, VF[0], VF[1], co, m[mat]); R.FrogRig.bind(ob, arm, bone); return ob
    def cap(b, r0, r1, mat): a, c = map(np.asarray, T[b]); V, F, _ = C.tube(np.linspace(a, c, 5), np.linspace(r0, r1, 5), 12); add(b, C.merge([(V, F), ell(a, r0), ell(c, r1)]), mat, b)
    add('hips', ell((0, .04, .98), (.50, .42, .30)), 'red', 'hips'); add('spine', ell((0, .02, 1.22), (.52, .44, .30)), 'belly', 'spine'); add('chest', ell((0, 0, 1.55), (.56, .46, .40)), 'red', 'chest')
    add('head', ell((0, -.10, 2.55), (1.02, .88, .56)), 'skin', 'head'); add('jaw', ell((0, -.18, 2.28), (.92, .76, .26)), 'belly', 'jaw'); add('band', C.merge([ell((0, -.08, 2.80), (.93, .82, .10))]), 'cloth', 'head')
    for t, g in R.SIDES:
        for b, a, c in (('uparm', .15, .13), ('loarm', .13, .10), ('thigh', .24, .17), ('shin', .16, .10), ('foot', .10, .12), ('toes', .11, .07), ('hand', .11, .12), ('fing1', .09, .08), ('fing2', .08, .09), ('thumb', .07, .07)): cap(f'{b}.{t}', a, c, 'skin')
        e = R.mir(s.K['eye'], g); er = s.K['eye_r']; Re = s.rest['eye.' + t][:3, :3]; add('eye.' + t, ell(e, (er,) * 3), 'white', 'eye.' + t); add('iris.' + t, ell(e + Re @ np.array([0, -er * .80, 0]), (.22, .10, .20), Re), 'gold', 'eye.' + t); add('pup.' + t, ell(e + Re @ np.array([0, -er * .90, 0]), (.17, .08, .09), Re), 'black', 'eye.' + t)
        n = 24; u, v = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, np.pi * .55, 10)); L = np.stack([np.cos(u), -np.sin(u) * np.cos(v + 1.25), np.sin(u) * np.sin(v + 1.25)], -1).reshape(-1, 3) * er * 1.07 @ Re.T + e; F = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(9) for j in range(n - 1)]; add('lidU.' + t, (L, F), 'skin', 'lidU.' + t)
    for k, h in s.HG.items():
        p, o = np.array(h['p'], float), np.array(h['out'], float); w = np.cross(o, [0, 0, 1]); V = [p + w * a * .27 + o * (.04 + d) + np.array([0, 0, -z]) for d in (0, .05) for a, z in ((-1, 0), (1, 0), (1.25, .46), (-1.25, .46))]; add(k, (V, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]), 'red', k).data.shade_flat()
    for k, c in s.CH.items():
        for i in range(c['n']):
            b = f'{k}.{i}'; f = s.rest[b]; w = .10 * (1 - .4 * i / c['n']); V = [R.ap(f, (x * w, y * c['seg'] * 1.04, z)) for z in (-.012, .012) for x, y in ((-1, 0), (1, 0), (1, 1), (-1, 1))]; add(b, (V, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]), 'cloth', b).data.shade_flat()
    Y = s.rest['saya']; add('saya', C.tube([Y[:3, 3] + Y[:3, 2] * x for x in np.linspace(0, 2.5, 6)], .07, 10)[:2], 'black', 'saya')
    W = R.SWORD; h = W['half']; z = np.linspace(h, h + W['blade'], 12); V = np.concatenate([np.stack([x + .10 * ((z - h) / W['blade']) ** 2 * -1., np.full(12, y), z], 1) for x, y in ((.07, 0), (0, .018), (-.05, 0), (0, -.018))]); V[[11, 23, 35, 47], 0] = -.13; F = [(k * 12 + i, ((k + 1) % 4) * 12 + i, ((k + 1) % 4) * 12 + i + 1, k * 12 + i + 1) for k in range(4) for i in range(11)]
    sw = C.mesh_obj('KATANA', V, F, co, m['steel'], smooth=False); g_ = C.mesh_obj('mq_tsuka', *C.merge([C.tube([(0, 0, -h), (0, 0, h)], .055, 10)[:2], C.tube([(0, 0, h - .02), (0, 0, h + .03)], .19, 20)[:2]]), co, m['gold']); C.parent(g_, sw)
    C.save_asset('mannequin', co)


if __name__ == '__main__': build()
