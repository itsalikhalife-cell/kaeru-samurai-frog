# KAERU 蛙侍: The Last Bowl

A 98-second film about a tiny samurai frog who defends his steaming bowl of ramen from a pair of giant chopsticks. Everything in it is made by the code in this repository.

- **Picture:** 21 scenes, 2352 frames, 2560 x 1072 at 24 fps. Modelled, animated and simulated in Python, path traced with Blender's Cycles. The title, the big cut and the last card are painted by a brush simulation.
- **Sound:** every instrument and every effect is synthesised, from the taiko drums to the frog's voice.
- **No generation models, no downloads:** no image, video or audio generation models, and no downloaded 3D models, textures, samples or sound libraries. Two things were taken from the Mac itself: the shop signs and the small lines of text use macOS fonts, and some tone curves of the synthesised strings and brass were set by measuring the sampled instruments that come with GarageBand. Only those numbers are in the code; no recording is used as sound.

The code was written by Claude Opus 5.6 in Claude Code. The finished videos are too large for GitHub and are not in this repository.

## What is where

| Part | Files | What it does |
|---|---|---|
| Story and timing | `src/kaeru/timeline.py`, [docs/BIBLE.md](docs/BIBLE.md) | 21 scenes at 120 BPM: the blows fall on the beat |
| World | `src/kaeru/` `ramen`, `stage`, `props`, `hero`, `fluid`, `fx` | bowl and noodles, the bar on a stormy night, chopsticks, sword and fork, the frog, broth, steam and sparks |
| Acting | `src/kaeru/` `rig`, `anim`, `poses`, [docs/RIG.md](docs/RIG.md) | the frog's skeleton, animation curves, pose library |
| Shots | `src/kaeru/shots/s01.py` to `s20.py` | one file per 3D shot |
| Ink | `src/post/ink.py`, `ink_frog.py` | the brush simulation |
| Finish | `src/post/grade.py`, `edit.py` | lens, film grain, colour, edit |
| Sound | `src/audio/` `instruments`, `score`, `sfx`, `foley`, `mix` | orchestra, music, effects, their placement, mix |
| Checks | `src/checkshot.py`, `src/post/qc.py`, `tools/` | feet, arms, flicker, missing objects, flashing light |

`frog_A.py` and `frog_C.py` are two earlier designs of the hero. The film uses `hero.py`, which grew out of `frog_B.py`.

## Run it

You need a Mac with Apple silicon, [Blender](https://www.blender.org) 5.1 in `/Applications`, FFmpeg and Python 3.12. A full scene takes 5 to 8 GB of memory.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# build the models: bar, bowl, chopsticks, sword, fork and frog
tools/bl src/kaeru/stage.py
tools/bl src/kaeru/ramen.py
tools/bl src/kaeru/props.py
tools/bl src/kaeru/hero.py

# render one picture to see that it works: build/preview/look/s07/0050.jpg
tools/bl src/render.py s07 --mode look --frames 50
```

`tools/bl` runs a script inside Blender without opening its window. `src/render.py` explains the other modes at the top of the file.

The whole film takes about 11 hours on an M4 Max and about 10 GB of disk space:

```bash
tools/finals.py                              # all 3D shots; can be stopped and started again
.venv/bin/python src/post/ink.py all         # the painted scenes
.venv/bin/python src/audio/score.py          # the music
.venv/bin/python src/audio/mix.py --foley    # the effects and the mix
tools/master.sh                              # grades and cuts the film into out/ and tests it
```

Models, simulations and frames are kept in `build/`, the finished film goes to `out/`.

`tools/reel.py` makes a vertical video that shows the film below the clip that an older model, Claude Opus 4.6, made from the same prompt. It needs that clip as `samurai_frog.mp4` in the main folder, which is not included.
