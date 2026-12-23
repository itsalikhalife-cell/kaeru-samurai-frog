"""Master timeline: shot order, durations, moods, and the locked cue list (frames are LOCAL to the shot). Pure Python, importable anywhere."""
FPS = 24
SHOTS = [  # id, duration in frames, mood
    ('s01', 120, 'calm'), ('s02', 192, 'calm'), ('s03', 144, 'calm'), ('s04', 48, 'dread'), ('s05', 48, 'dread'), ('s06', 144, 'threat'), ('s07', 96, 'threat'),
    ('s08', 72, 'fight'), ('s09', 120, 'fight'), ('s10', 72, 'fight'), ('s11', 120, 'fight'), ('s12', 120, 'fight'), ('s13', 96, 'fight'), ('s14', 72, 'threat'),
    ('s15', 120, 'deep'), ('s16', 96, 'heroic'), ('s17', 48, 'ink'), ('s18', 168, 'victory'), ('s19', 144, 'calm'), ('s20', 120, 'fork'), ('s21', 192, 'ink')]
START, DUR, MOOD, _t = {}, {}, {}, 0
for _i, _d, _m in SHOTS: START[_i] = _t; DUR[_i] = _d; MOOD[_i] = _m; _t += _d
TOTAL = _t                                   # 2352 frames = 98.0 s

# Locked accents. Animation must hit these frames and sound will be placed on them. (shot, local frame, cue, note)
CUES = [
    ('s03', 60, 'drip', 'single drop hits the pond right of the pad'),
    ('s04', 0, 'thump', 'far footfall / impact'), ('s04', 24, 'thump', 'closer'),
    ('s05', 22, 'eye_open', 'lid snaps open'),
    ('s06', 8, 'loom', 'chopsticks enter, long wood creak'), ('s06', 72, 'clack', 'tips strike together'), ('s06', 96, 'clack', 'again, harder'), ('s06', 120, 'spread', 'open like jaws'),
    ('s07', 20, 'tsuba', 'thumb pops the guard'), ('s07', 34, 'draw', 'blade leaves the scabbard over 12 frames, ring sustains'), ('s07', 66, 'kero', 'tiny war cry'),
    ('s08', 0, 'whoosh', 'sticks plunge'), ('s08', 12, 'slam', 'sticks hit the pad, big splash'), ('s08', 14, 'leap', 'somersault'), ('s08', 48, 'land', 'feet on porcelain, skid to f60'),
    ('s09', 12, 'stab', ''), ('s09', 36, 'stab', ''), ('s09', 60, 'stab', ''), ('s09', 84, 'stab', ''), ('s09', 96, 'sweep', 'stick swings overhead, he slides'),
    ('s10', 12, 'parry', ''), ('s10', 24, 'parry', ''), ('s10', 36, 'parry', ''), ('s10', 48, 'lock', 'steel grinding on lacquer to f72'),
    ('s11', 6, 'land_wood', 'lands on the stick'), ('s11', 10, 'run_wood', 'sprint until f96'), ('s11', 60, 'hurdle', 'second stick passes under him'), ('s11', 100, 'launch', 'leaps with a cry'),
    ('s12', 0, 'slowmo', 'time stretches'), ('s12', 48, 'ring', 'blade scrapes both sticks'), ('s12', 100, 'snap', 'time returns, sticks shut'),
    ('s13', 0, 'squeeze', 'rubbery'), ('s13', 36, 'drop_sword', 'katana falls, plop at f48'), ('s13', 52, 'kero', 'winded, tiny'), ('s13', 66, 'flick', ''), ('s13', 84, 'splash', 'he hits the broth, off screen'),
    ('s14', 8, 'plunge', 'sticks into the nest'), ('s14', 24, 'heave', 'noodles rise, streaming until f72'),
    ('s15', 0, 'under', 'world goes muffled'), ('s15', 72, 'eyes_open', ''), ('s15', 96, 'grab', 'hand closes on the hilt'),
    ('s16', 6, 'breach', 'surface explodes'), ('s16', 72, 'raise', 'blade reaches the top, everything rings'),
    ('s17', 0, 'cut', 'white flash then silence; one bell'), ('s17', 10, 'stroke', 'brushstroke crosses the frame f10-f16'),
    ('s18', 6, 'land', 'soft landing on porcelain'), ('s18', 48, 'flick', 'chiburi'), ('s18', 66, 'sheathe', 'blade slides home, f66-f96'), ('s18', 96, 'click', 'guard meets scabbard, dry and alone'), ('s18', 104, 'slide', 'cut sticks begin to slip'), ('s18', 120, 'crash', 'noodles and sticks fall, huge splash'), ('s18', 132, 'clatter', 'wood on counter, bounces'),
    ('s19', 30, 'bow', 'cloth'), ('s19', 78, 'slurp', 'long, joyful, ends f108'), ('s19', 114, 'gulp', ''), ('s19', 122, 'content', 'little sigh'),
    ('s20', 18, 'metal_ring', 'long eerie ring, swells'), ('s20', 36, 'gleam', 'cold light crosses his face'), ('s20', 84, 'stare', 'looks into the lens'), ('s20', 96, 'thp', 'noodle vanishes'), ('s20', 112, 'draw', 'cut off by black at f120'),
    ('s21', 8, 'stroke', 'brush writes until f48'), ('s21', 54, 'stamp', 'red seal'), ('s21', 72, 'kero', 'last word'), ('s21', 144, 'drip', 'the ink frog dives into the black: one drop, then silence')]


def film_frame(shot, f): return START[shot] + f
def cues(): return sorted((START[s] + f, name, s, note) for s, f, name, note in CUES)


if __name__ == '__main__':
    print('total', TOTAL, 'frames', TOTAL / FPS, 's'); [print(f'{i}  start {START[i]:5d}  dur {DUR[i]:4d}  {START[i]/FPS:6.2f}s  {MOOD[i]}') for i, _, _ in SHOTS]
