"""Render a shot.   tools/bl src/render.py SHOT [--mode wb|look|final] [--frames 0-119:4 | 0,12,40] [--out DIR] [--res WxH] [--spp N] [--overwrite]
  wb    Workbench, 640x268, ~0.05 s/frame: check motion and framing        -> build/preview/shots/<shot>/%04d.jpg
  look  Cycles, 1280x536, 40 spp                                           -> build/preview/look/<shot>/%04d.jpg
  final Cycles, 2560x1072 half-float EXR, resumable (existing frames skip) -> build/frames/<shot>/%04d.exr
--sharp (with --mode look) leaves out motion blur: about 45 % cheaper, for checks of light, faces, staging and contact (some shots switch it on again for their fast frames).
Fluids, effects and lights are added with S.finish() after build(S), unless the shot called it itself. --raw leaves them out (bare animation, fastest) in s08 to s11 and s18 to s20; the other shots ignore it.
Per-shot overrides: SHOT['spp'], SHOT['res'], SHOT['bounces'], and an optional function setup(S, mode)."""
import sys, os, time, importlib, json
import bpy
from kaeru import core as C
from kaeru.shot import Shot

a = sys.argv[sys.argv.index('--') + 1:]


def opt(n, d=None, flag=False):
    if n not in a: return d
    i = a.index(n)
    if flag: a.pop(i); return True
    v = a[i + 1]; del a[i:i + 2]; return v


raw = opt('--raw', False, True); sharp = opt('--sharp', False, True); mode = opt('--mode', 'wb'); frames = opt('--frames'); out = opt('--out'); res = opt('--res'); spp = opt('--spp'); over = opt('--overwrite', False, True); sid = a[0]
t0 = time.time(); mod = importlib.import_module('kaeru.shots.' + sid); C.reset(); S = Shot(sid); S.mode = mode; mod.build(S); S.finished or raw or S.finish(); info = getattr(mod, 'SHOT', {}); dur = S.dur; print(f'[{sid}] built in {time.time() - t0:.1f}s, {sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH")} faces', flush=True)
fr = []
for part in (frames or f'0-{dur - 1}').split(','):
    r, _, st = part.partition(':'); lo, _, hi = r.partition('-'); fr += list(range(int(lo), int(hi or lo) + 1, int(st or 1)))
wh = tuple(map(int, res.split('x'))) if res else None
if mode == 'wb': C.setup_workbench(wh or 'anim'); out = out or f'{C.BUILD}/preview/shots/{sid}'; ext = 'jpg'
elif mode == 'look': C.setup_cycles(wh or 'look', int(spp or 40), bounces=info.get('bounces', 8)); out = out or f'{C.BUILD}/preview/look/{sid}'; ext = 'jpg'
else: C.setup_cycles(wh or info.get('res', 'final'), int(spp or info.get('spp', 48)), bounces=info.get('bounces', 8)); out = out or f'{C.BUILD}/frames/{sid}'; ext = 'exr'
if mode == 'final': bpy.context.preferences.addons['cycles'].preferences.kernel_optimization_level = 'FULL'   # kernels compiled for this scene: 6 % faster, same picture (.0015 stops)
if mode == 'final': S.sc.cycles.adaptive_min_samples = 16; S.sc.cycles.adaptive_threshold = .03   # smooth parts may stop early (the automatic minimum lies above 48): 11 % faster, error against 320 spp +1 %; .05 and more leaves blotches
if hasattr(mod, 'setup'): mod.setup(S, mode)
if sharp and mode == 'look': S.sc.render.use_motion_blur = False
os.makedirs(out, exist_ok=True); done = 0; t0 = time.time()
sims = {q: os.path.getsize(q) for q in {os.path.realpath(bpy.path.abspath(m.filepath)) for o in bpy.data.objects for m in o.modifiers if m.type == 'MESH_CACHE'}}


def sims_ok():
    """Every simulation file this scene plays is still there and whole. A missing one would only make its water vanish from the picture, silently."""
    for q, z in sims.items():
        if not os.path.exists(q) or os.path.getsize(q) != z: raise RuntimeError(f'simulation file gone or changed: {q}')
        os.utime(q)


for f in fr:
    p = f'{out}/{f:04d}.{ext}'
    if mode == 'final' and not over and os.path.exists(p) and os.path.getsize(p) > 1000: continue
    q = p + '.part.' + ext; sims_ok(); C.render_still(q, f); sims_ok(); os.replace(q, p); done += 1
print(f'[{sid}] {done} frames in {time.time() - t0:.1f}s -> {out}', flush=True)
