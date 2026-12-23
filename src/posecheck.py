"""Fast pose sheet.  tools/bl src/posecheck.py OUT_DIR [asset] [name ...]   Renders each POSE from 3/4 front and side with Workbench."""
import sys, os, math
import numpy as np
from kaeru import core as C, rig as R, poses as PO, anim as A
a = sys.argv[sys.argv.index('--') + 1:]; out = a[0]; asset = a[1] if len(a) > 1 else 'frog'; names = a[2:] or list(PO.POSE) + ['run0', 'run1', 'run2', 'run3', 'run4', 'run5']
import bpy
C.reset(); sc = C.setup_workbench((360, 300)); fr = R.FrogRig.load(asset); V, F = np.array([(-6, -6, 0), (6, -6, 0), (6, 6, 0), (-6, 6, 0)]), [(0, 1, 2, 3)]; C.mesh_obj('g', V, F, None, C.simple_mat('g', (.32, .30, .28)))
P = [PO.run(int(n[3:]) / 6) if n.startswith('run') and n not in PO.POSE else PO.POSE[n] for n in names]; fr.bake(lambda f: P[int(A.clamp(f, 0, len(P) - 1))], 0, len(P) - 1)
cam = bpy.data.cameras.new('c'); cam.lens = 60; co = C.link(bpy.data.objects.new('c', cam)); sc.camera = co; from mathutils import Matrix
os.makedirs(out, exist_ok=True)
for i, n in enumerate(names):
    for v, e in (('a', (-5.2, -9.5, 4.2)), ('b', (11, -1.0, 2.6))): co.matrix_world = Matrix(C.look_at(e, (0, -.05, 1.65)).tolist()); C.render_still(f'{out}/{i:02d}{v}_{n}.jpg', i)
