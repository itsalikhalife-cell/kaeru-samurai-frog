#!/usr/bin/env python3
"""Final render queue. Resumable: finished EXRs are skipped, so it can be stopped and restarted at any time.
  tools/farm.py [shot ...] [--workers 2] [--chunk 48] [--res WxH] [--spp N] [--step N] [--out DIR] [--status]
  tools/farm.py --rehearsal [shot ...]      the whole film small and quick (640x268, 16 spp, 3 workers) -> build/rehearsal, then: .venv/bin/python src/post/edit.py --frames build/rehearsal --size 1280x536 --draft --out build/rehearsal.mp4
--share: stand in line for the 3 common slots of tools/bl instead of using slots of its own.  --polite: the same, but only when nothing else is waiting, and in small bites
Pauses while the machine is on battery below 25 % or disk space is under 4 GB. Log: build/farm.log"""
import json, os, re, shutil, subprocess, sys, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, 'src'); sys.dont_write_bytecode = True
from kaeru import timeline as TL
a = sys.argv[1:]


def opt(n, d, t=int):
    if n in a: i = a.index(n); v = a[i + 1]; del a[i:i + 2]; return t(v)
    return d


status, reh, share, polite = '--status' in a, '--rehearsal' in a, '--share' in a or '--polite' in a, '--polite' in a; a = [x for x in a if x not in ('--status', '--rehearsal', '--share', '--polite')]; W, CH, res, spp, step = opt('--workers', 3 if reh else 2), opt('--chunk', 12 if polite else 36 if reh else 48), opt('--res', '640x268' if reh else '', str), opt('--spp', 16 if reh else 0), opt('--step', 1); OUT = opt('--out', 'build/rehearsal' if reh else 'build/frames', str)
shots = a or [s for s, _, m in TL.SHOTS if s not in ('s17', 's21')]; F = lambda s, f: f'{OUT}/{s}/{f:04d}.exr'
ok = lambda p: os.path.exists(p) and os.path.getsize(p) > 1000
todo = {s: [f for f in range(0, TL.DUR[s], step) if not ok(F(s, f))] for s in shots}; total = sum(len(range(0, TL.DUR[s], step)) for s in shots); left = sum(map(len, todo.values()))
if status:
    for s in shots: n = len(range(0, TL.DUR[s], step)); print(f'{s}: {n - len(todo[s])}/{n}')
    print(f'TOTAL {total - left}/{total}'); sys.exit()
log = open('build/farm.log', 'a', buffering=1); lock = threading.Lock(); t0 = time.time(); done = [0]; fails = {}


def say(m):
    with lock: s = time.strftime('%H:%M:%S ') + m; print(s, flush=True); log.write(s + '\n')


jobs = [(s, todo[s][i:i + CH]) for s in shots for i in range(0, len(todo[s]), CH)]; say(f'START {left} of {total} frames, {len(jobs)} jobs, {W} workers')


def healthy():
    b = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True).stdout; m = re.search(r'(\d+)%', b); low = 'Battery Power' in b and m and int(m.group(1)) < 25
    full = shutil.disk_usage('.').free < 4e9; return None if not (low or full) else ('battery low, waiting for power' if low else 'disk nearly full')


def line():
    try: return len(os.listdir('build/.locks/queue_slot'))
    except OSError: return 0


def work():
    while True:
        while polite and jobs and line(): time.sleep(2)
        with lock:
            if not jobs: return
            s, fr = jobs.pop(0)
        w = healthy(); told = False
        while w:
            if not told: say('PAUSED: ' + w); told = True
            time.sleep(30); w = healthy()
        t = time.time(); cmd = ['tools/bl', 'src/render.py', s, '--mode', 'final', '--frames', ','.join(map(str, fr)), '--out', f'{OUT}/{s}'] + (['--res', res] if res else []) + (['--spp', str(spp)] if spp else [])
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, BL_TIMEOUT='7200', **({} if share else dict(BL_SLOTS=str(W + 2))))); miss = [f for f in fr if not ok(F(s, f))]
        with lock: done[0] += len(fr) - len(miss)
        el = time.time() - t0; rate = el / max(1, done[0]); say(f'{s} {fr[0]}-{fr[-1]} {time.time() - t:.0f}s ({(time.time() - t) / len(fr):.1f}s/f) | {done[0]}/{left} | eta {(left - done[0]) * rate / 60:.0f} min')
        if miss:
            k = (s, miss[0]); fails[k] = fails.get(k, 0) + 1; say(f'FAILED {s} frames {miss[:5]}... try {fails[k]}: ' + ' / '.join(r.stdout.strip().splitlines()[-4:])[-600:])
            if fails[k] < 3:
                with lock: jobs.append((s, miss))


T = [threading.Thread(target=work) for _ in range(W)]; [t.start() for t in T]; [t.join() for t in T]; miss = sum(1 for s in shots for f in range(0, TL.DUR[s], step) if not ok(F(s, f))); say(f'FINISHED missing={miss} in {(time.time() - t0) / 60:.1f} min'); sys.exit(1 if miss else 0)
