#!/usr/bin/env python3
"""The final render line: works through the 3D shots for as long as it takes, and can be fed while it runs.
  tools/finals.py            (one instance only; stop it at any time, finished frames stay, a restart carries on)
build/finals.txt          optional; one shot per line, in the order of priority; '#' = comment; a line END = stop as soon as everything above is complete. Without this file: all 3D shots in film order, then stop
build/finals_workers.txt  "1" or "2" jobs at a time (default 1); the word polite behind it = only when nobody else stands in the render line
Existing frames in build/frames are skipped, so to render a frame again delete its EXR. Pauses on battery below 25 % and below 4 GB of free disk space. Log: build/farm.log"""
import fcntl, os, re, shutil, subprocess, sys, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, 'src'); sys.dont_write_bytecode = True
from kaeru import timeline as TL
CH = 24; lock = threading.Lock(); claimed = set(); fails = {}; stop = threading.Event(); told = set(); t0 = time.time(); count = [0]
os.makedirs('build/.locks', exist_ok=True); ALL = '\n'.join([s for s in TL.START if TL.MOOD[s] != 'ink'] + ['END']); one = open('build/.locks/finals', 'w')
try: fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError: sys.exit('finals.py is already running')
log = open('build/farm.log', 'a', buffering=1); F = lambda s, f: f'build/frames/{s}/{f:04d}.exr'


def ok(p):
    try: return os.path.getsize(p) > 1000
    except OSError: return False


def say(m): s = time.strftime('%H:%M:%S ') + m; print(s, flush=True); log.write(s + '\n')


def text(p, d=''):
    try: return open(p).read()
    except OSError: return d


def plan():
    L = [l.split('#')[0].strip() for l in text('build/finals.txt', ALL).splitlines()]; end = 'END' in L; return [s for s in L if s in TL.DUR and TL.MOOD[s] != 'ink'], end


def mode():
    t = text('build/finals_workers.txt', '1').split(); n = next((int(x) for x in t if x.isdigit()), 1); return max(0, min(2, n)), 'polite' in t


def line():
    try: return len(os.listdir('build/.locks/queue_slot'))
    except OSError: return 0


def healthy():
    b = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True).stdout; m = re.search(r'(\d+)%', b); low = 'Battery Power' in b and m and int(m.group(1)) < 25
    return 'battery low, waiting for power' if low else 'disk nearly full' if shutil.disk_usage('.').free < 4e9 else None


def take():
    """The next bite: up to CH missing frames of one shot, neighbours in time. None = nothing to do now."""
    shots, end = plan(); left = 0
    for s in shots:
        miss = [f for f in range(TL.DUR[s]) if not ok(F(s, f))]
        if not miss:
            if s not in told: told.add(s); say(f'COMPLETE {s} ({TL.DUR[s]} frames)')
            continue
        told.discard(s); left += len(miss); free = [f for f in miss if (s, f) not in claimed and fails.get((s, f), 0) < 3]
        if free:
            b = [f for f in free[:CH] if f - free[0] < CH + 8]; claimed.update((s, f) for f in b); return s, b
    if end and not left: stop.set()
    return None


def work(i):
    paused = False
    while not stop.is_set():
        n, pol = mode()
        if i >= n or (pol and line()): time.sleep(3); continue
        w = healthy()
        if w:
            if not paused: say('PAUSED: ' + w); paused = True
            time.sleep(30); continue
        paused = False
        with lock: job = take()
        if not job: time.sleep(5); continue
        s, fr = job; t = time.time(); r = subprocess.run(['tools/bl', 'src/render.py', s, '--mode', 'final', '--frames', ','.join(map(str, fr)), '--out', f'build/frames/{s}'], capture_output=True, text=True, env=dict(os.environ, BL_TIMEOUT='7200'))
        miss = [f for f in fr if not ok(F(s, f))]; d = time.time() - t
        with lock:
            claimed.difference_update((s, f) for f in fr); count[0] += len(fr) - len(miss)
            for f in miss: fails[(s, f)] = fails.get((s, f), 0) + 1
        W = re.search(r'waited (\d+)s', r.stdout or ''); d -= int(W[1]) if W else 0
        say(f'final {s} {fr[0]}-{fr[-1]} {d:.0f}s ({d / len(fr):.1f}s/f' + (f', {W[1]}s in the line' if W else '') + f') | {count[0]} frames in {(time.time() - t0) / 60:.0f} min')
        if miss: say(f'FAILED {s} frames {miss[:6]} try {fails[(s, miss[0])]}' + (' GIVING UP' if fails[(s, miss[0])] >= 3 else '') + ': ' + ' / '.join((r.stdout or '').strip().splitlines()[-4:])[-600:])


say('FINALS start: ' + ' '.join(plan()[0])); T = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(2)]; [t.start() for t in T]
while any(t.is_alive() for t in T): time.sleep(1)
say(f'FINALS finished, {count[0]} frames in {(time.time() - t0) / 60:.1f} min'); sys.exit(1 if any(v >= 3 for v in fails.values()) else 0)
